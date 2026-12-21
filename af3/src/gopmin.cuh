// The grouped outer product's front end in one kernel (chai-1's): LayerNorm of an alignment row's 64 channels, both
// projections (64 -> 64 left, 64 -> 64 right) on the tensor cores, the row's mask, and the group-major f16 layout
// Lg, Rg [g][row][k] the product reads - where there were a float LayerNorm, two TF32 GEMMs over float rows and a layout
// pass (51 ms of chai-1's trunk at 261 tokens x 7,907 rows on an A100; this 1.x ms a call).
// A block is 64 rows: the normed rows f16 in shared memory, their A fragments held; the two weights [k][64] side by
// side as one [64][128] B tile.
#pragma once
namespace gopm {
// (GROUPED false: the plain outer product mean's front end - AlphaFold 3's and Boltz-2's 64 -> 32 + 32 - L and R row-major
// [row][O], masked: its LayerNorm, stacked projection and mask pass in one)
constexpr int CM = 64, K = 8, R = 64, LDA = CM * 2 + 16;
template <int O> constexpr size_t SMEM = (size_t)R * LDA + (size_t)CM * (2 * O * 2 + 16);
template <int O, bool GROUPED>
__global__ void __launch_bounds__(128, 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ wl,
    const half* __restrict__ wr, const float* __restrict__ mask, half* __restrict__ Lg, half* __restrict__ Rg, size_t rows) {
  constexpr int NC = 2 * O, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  cpCommit();
  {  // LayerNorm: two adjacent lanes a row, 32 channels each
    const int lr = threadIdx.x >> 1, hf = threadIdx.x & 1;
    const size_t r = row0 + lr;
    float xv[32], s = 0.f, ss = 0.f;
    const float4* x = reinterpret_cast<const float4*>(msa + (r < rows ? r : 0) * CM + hf * 32);
#pragma unroll
    for (int q = 0; q < 8; ++q) { const float4 v = x[q]; xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w; }
#pragma unroll
    for (int c = 0; c < 32; ++c) { s += xv[c]; ss += xv[c] * xv[c]; }
    s += __shfl_xor_sync(~0u, s, 1); ss += __shfl_xor_sync(~0u, ss, 1);
    const float mean = s / CM, inv = r < rows ? rsqrtf(ss / CM - mean * mean + 1e-5f) : 0.f;
    half2* y = reinterpret_cast<half2*>(As + lr * LDA + hf * 64);
#pragma unroll
    for (int c = 0; c < 32; c += 2) {
      const int ch = hf * 32 + c;
      y[c >> 1] = r < rows ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                               (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                           : __floats2half2_rn(0.f, 0.f);
    }
  }
  cpWait<0>();
  __syncthreads();
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? Lg : Rg) + (GROUPED ? (size_t)(cc / K) * rows * K + (cc % K) : (size_t)cc);
    constexpr int LD = GROUPED ? K : O;
    if (ra < rows) *reinterpret_cast<half2*>(dst + ra * LD) = __floats2half2_rn(acc[nt][0] * ma, acc[nt][1] * ma);
    if (rb < rows) *reinterpret_cast<half2*>(dst + rb * LD) = __floats2half2_rn(acc[nt][2] * mb, acc[nt][3] * mb);
  }
}
inline bool has(int Cm, int o, int k) { return ccMajor() >= 8 && Cm == CM && o == 64 && k == K; }
inline bool hasPlain(int Cm, int o) { return ccMajor() >= 8 && Cm == CM && o == 32; }
inline void run(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                half* Lg, half* Rg, size_t rows) {
  inK<64, true><<<(unsigned)((rows + R - 1) / R), 128, SMEM<64>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, Lg, Rg, rows);
  CK(cudaGetLastError());
}
inline void runPlain(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                     half* L, half* Rr, size_t rows) {
  inK<32, false><<<(unsigned)((rows + R - 1) / R), 128, SMEM<32>, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}

// Transposed FP8 e4m3 front-end for outerProductMean & groupedOuterProduct:
// GROUP_K == 0: produces Lt8[n*O][Sp] and Rt8[n*O][Sp] directly.
// GROUP_K > 0 (Chai-1 grouped OPM, O=64, GROUP_K=8): produces Lt8[G][n*GROUP_K][Sp] and Rt8[G][n*GROUP_K][Sp].
// (scale8 = 4.f covers |v| <= 112.0 with full e4m3 mantissa; zero-padded past S up to Sp).
// Supports CM=64 (!LN_GIVEN or LN_GIVEN) and CM=128 (LN_GIVEN, e.g. Protenix-2 / OpenDDE).
template <int CM8, int O> constexpr size_t SMEM8 = (size_t)R * (CM8 * 2 + 16) + (size_t)CM8 * (2 * O * 2 + 16);
template <int CM8, int O, bool LN_GIVEN, int GROUP_K = 0, bool FUSED = false>
__global__ void __launch_bounds__(128, 4)
inK8(const float* __restrict__ msa, const half* __restrict__ lnIn,
     const float* __restrict__ lnS, const float* __restrict__ lnO,
     const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
     uint8_t* __restrict__ Lt8, uint8_t* __restrict__ Rt8,
     int S, int Sp, int n, float scale8) {
  constexpr int NC = 2 * O, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm;
  unsigned char* Bs = sm + (size_t)R * LDA8;
  const int tok = blockIdx.x, s0 = blockIdx.y * R;
  if constexpr (FUSED) {
    // A final incomplete token group has no R rows for the extra tokens.
    // Zero its unused L rows so the TMA tile is fully initialized.
    if (tok >= n) {
      const int col = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 16;
      const int row = (col / 8) * ((n + 7) / 8) * 64 + (tok / 8) * 64 + (col % 8) * 8 + tok % 8;
      if (s0 + seg < Sp) *reinterpret_cast<uint4*>(Lt8 + (size_t)row * Sp + s0 + seg) = make_uint4(0, 0, 0, 0);
      return;
    }
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if constexpr (LN_GIVEN) {
#pragma unroll
    for (int p = threadIdx.x; p < R * (CM8 / 8); p += 128) {
      const int lr = p / (CM8 / 8), q = p % (CM8 / 8);
      const int s = s0 + lr;
      const size_t r = (size_t)(s < S ? s : 0) * n + tok;
      cpAsync16(As + lr * LDA8 + q * 16, lnIn + r * CM8 + q * 8, s < S);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();
  } else {
    cpCommit();
    constexpr int CH = CM8 / 2;
    const int lr = threadIdx.x >> 1, hf = threadIdx.x & 1;
    const int s = s0 + lr;
    const bool ok = s < S;
    const size_t r = (size_t)(ok ? s : 0) * n + tok;
    float xv[CH], sum = 0.f, ss = 0.f;
    const float4* x = reinterpret_cast<const float4*>(msa + r * CM8 + hf * CH);
#pragma unroll
    for (int q = 0; q < CH / 4; ++q) {
      const float4 v = ok ? x[q] : make_float4(0.f, 0.f, 0.f, 0.f);
      xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w;
    }
#pragma unroll
    for (int c = 0; c < CH; ++c) { sum += xv[c]; ss += xv[c] * xv[c]; }
    sum += __shfl_xor_sync(~0u, sum, 1); ss += __shfl_xor_sync(~0u, ss, 1);
    const float mean = sum / (float)CM8, inv = ok ? rsqrtf(ss / (float)CM8 - mean * mean + 1e-5f) : 0.f;
    half2* y = reinterpret_cast<half2*>(As + lr * LDA8 + hf * CH * 2);
#pragma unroll
    for (int c = 0; c < CH; c += 2) {
      const int ch = hf * CH + c;
      y[c >> 1] = ok ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                         (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                     : __floats2half2_rn(0.f, 0.f);
    }
    cpWait<0>();
    __syncthreads();
  }
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM8 / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  __syncthreads();
  // Stage transposed e4m3 into sT[2][O][80] inside sm (5120 B for O=32, 10240 B for O=64 <= SMEM8)
  constexpr int TSTR = 80;
  uint8_t* sT = sm;
  const int sa = warp * 16 + g, sb = sa + 8;
  const float ma = (s0 + sa < S) ? (__ldg(mask + (size_t)(s0 + sa) * n + tok) * scale8) : 0.f;
  const float mb = (s0 + sb < S) ? (__ldg(mask + (size_t)(s0 + sb) * n + tok) * scale8) : 0.f;
  auto q8 = [](float v) -> uint8_t { __nv_fp8_e4m3 e(v); return *reinterpret_cast<const uint8_t*>(&e); };
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2;
    const int side = c >= O ? 1 : 0, cc = c & (O - 1);
    uint8_t* base = sT + (side * O + cc) * TSTR;
    base[sa]        = q8(acc[nt][0] * ma);
    base[TSTR + sa] = q8(acc[nt][1] * ma);
    base[sb]        = q8(acc[nt][2] * mb);
    base[TSTR + sb] = q8(acc[nt][3] * mb);
  }
  __syncthreads();
  const int colBase = threadIdx.x >> 2, seg = (threadIdx.x & 3) * 16;
  if (s0 + seg < Sp) {
#pragma unroll
    for (int col = colBase; col < O; col += 32) {
      size_t dstRow;
      if constexpr (GROUP_K > 0) {
        const int gg = col / GROUP_K, kk = col % GROUP_K;
        dstRow = (((size_t)gg * n + tok) * GROUP_K + kk) * Sp + s0 + seg;
      } else {
        dstRow = (size_t)(tok * O + col) * Sp + s0 + seg;
      }
      // Fused L packs each eight-token group by channel. R stays token-major.
      size_t left = dstRow;
      if constexpr (FUSED) {
        const int row = (col / 8) * ((n + 7) / 8) * 64 + (tok / 8) * 64 + (col % 8) * 8 + tok % 8;
        left = (size_t)row * Sp + s0 + seg;
      }
      *reinterpret_cast<uint4*>(Lt8 + left) = *reinterpret_cast<const uint4*>(sT + col * TSTR + seg);
      *reinterpret_cast<uint4*>(Rt8 + dstRow) = *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg);
    }
  }
}
inline bool hasPlain8(int Cm, int o, bool lnGiven) {
  return ccMajor() >= 9 && o == 32 && (Cm == 64 || (Cm == 128 && lnGiven));
}
inline bool hasGrouped8(int Cm, int o, int k) {
  return ccMajor() >= 9 && Cm == CM && o == 64 && k == K;
}
inline void runPlain8(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
                      const half* wl, const half* wr, const float* mask,
                      uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, int Cm, float scale8, bool fused = false) {
  const dim3 grid((unsigned)(fused ? ((n + 7) / 8) * 8 : n), (unsigned)((Sp + R - 1) / R));
  if (fused) {
    if (lnIn)
      inK8<64, 32, true, 0, true><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
    else
      inK8<64, 32, false, 0, true><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  } else if (Cm == 128) {
    inK8<128, 32, true><<<grid, 128, SMEM8<128, 32>, STREAM>>>(msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  } else if (lnIn) {
    inK8<64, 32, true><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, lnIn, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  } else {
    inK8<64, 32, false><<<grid, 128, SMEM8<64, 32>, STREAM>>>(msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  }
  CK(cudaGetLastError());
}
inline void runGrouped8(const float* msa, const float* lnS, const float* lnO,
                        const half* wl, const half* wr, const float* mask,
                        uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, float scale8) {
  const dim3 grid((unsigned)n, (unsigned)((Sp + R - 1) / R));
  inK8<64, 64, false, K><<<grid, 128, SMEM8<64, 64>, STREAM>>>(msa, nullptr, lnS, lnO, wl, wr, mask, Lt8, Rt8, S, Sp, n, scale8);
  CK(cudaGetLastError());
}
// WARP 1d1c1f33 layout. Reuse the normalized half input from layerNormDual2.
constexpr int TSTR16 = 64 + 8;  // 72 halfs = 144 B (avoids SMEM bank conflict)
constexpr size_t SMEM16_TRANS =
    (size_t)CM * (64 * 2 + 16)       // Bs: 9216 B
  + (size_t)R * LDA                  // As: 9216 B
  + (size_t)64 * TSTR16 * 2          // sT[64][72] half: 9216 B
  + (size_t)64 * 4 * sizeof(float);  // sMask[64][4]: 1024 B (total = 28672 B)

__global__ void __launch_bounds__(128, 4)
inK16TiledTrans(const half* __restrict__ ln,
                const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
                half* __restrict__ Lcg, half* __restrict__ Rt,
                int S, int Sp, int n, int nPad8) {
  constexpr int O = 32, NC = 64, LDB = NC * 2 + 16, BT = 4;
  const int tok0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM * LDB;
  half* sT = reinterpret_cast<half*>(As + (size_t)R * LDA);
  float* sMask = reinterpret_cast<float*>(sT + (size_t)NC * TSTR16);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;
  const int colBase = tid >> 3, seg = (tid & 7) * 8;

#pragma unroll
  for (int p = tid; p < CM * NC / 8; p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bs + k * LDB + q * 16, (q < 4 ? wl : wr) + (size_t)k * O + (q & 3) * 8, true);
  }
  cpCommit();

#pragma unroll
  for (int r0 = 0; r0 < R; r0 += 32) {
    const int r = r0 + (tid >> 2), t = tid & 3;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? __ldg(mask + (size_t)s * n + tok) : 0.f;
  }
  cpWait<0>();
  __syncthreads();

  const int ntok = min(BT, nPad8 - tok0);
  for (int t = 0; t < ntok; ++t) {
    const int tok = tok0 + t;
    if (tok >= n) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int col = colBase; col < O; col += 16) {
        const int cg = col >> 3, cl = col & 7;
        const int rowL = (tok >> 3) * 64 + cl * 8 + (tok & 7);
        *reinterpret_cast<uint4*>(Lcg + ((size_t)cg * nPad8 * 8 + rowL) * Sp + s0 + seg) = z4;
      }
      continue;
    }
#pragma unroll
    for (int p = tid; p < R * CM / 8; p += 128) {
      const int row = p >> 3, q = p & 7, seq = s0 + row;
      const size_t idx = seq < S ? ((size_t)seq * n + tok) * CM : 0;
      cpAsync16(As + row * LDA + q * 16, ln + idx + q * 8, seq < S);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();

    float acc[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const float ma = sMask[sa * BT + t], mb = sMask[sb_row * BT + t];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      half* b0 = sT + (size_t)c * TSTR16;
      b0[sa]              = __float2half_rn(acc[nt][0] * ma);
      b0[TSTR16 + sa]     = __float2half_rn(acc[nt][1] * ma);
      b0[sb_row]          = __float2half_rn(acc[nt][2] * mb);
      b0[TSTR16 + sb_row] = __float2half_rn(acc[nt][3] * mb);
    }
    __syncthreads();

#pragma unroll
    for (int col = colBase; col < O; col += 16) {
      const int cg = col >> 3, cl = col & 7;
      const int rowL = (tok >> 3) * 64 + cl * 8 + (tok & 7);
      *reinterpret_cast<uint4*>(Lcg + ((size_t)cg * nPad8 * 8 + rowL) * Sp + s0 + seg) =
          *reinterpret_cast<const uint4*>(sT + col * TSTR16 + seg);
      *reinterpret_cast<uint4*>(Rt + (size_t)(tok * O + col) * Sp + s0 + seg) =
          *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR16 + seg);
    }
    if (t + 1 < ntok) __syncthreads();
  }
}

inline void runPlain16Trans(const half* ln,
                            const half* wl, const half* wr, const float* mask,
                            half* Lcg, half* Rt, int S, int Sp, int n, int nPad8) {
  const dim3 grid((unsigned)((nPad8 + 3) / 4), (unsigned)(Sp / 64));
  inK16TiledTrans<<<grid, 128, SMEM16_TRANS, STREAM>>>(ln, wl, wr, mask, Lcg, Rt, S, Sp, n, nPad8);
  CK(cudaGetLastError());
}
}  // namespace gopm

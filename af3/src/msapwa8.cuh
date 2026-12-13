// msapwa8.cuh - the MSA's pair-weighted averaging on one-byte intermediates (an sm_12x card: e4m3 mma.sync, cp.async).
// The f16 path moves [rows, tokens, heads D] five times a block (the v|gate GEMM writes two, pwaK reads two and writes
// one, the output projection reads one): ~8 GB a block at 7,721 rows x 261 tokens of 8 x 32 (Boltz-2), each step at
// the card's memory rate. Here the same steps on bytes (the Hopper agents' msapwa90.cuh is the idea; these are plain
// kernels):
//   vg8K    one block an SM, eight warps over 64 alignment-row tokens: the LayerNorm (or the normed rows given), then
//           warps 0-3 v = ln Wv as e4m3, written TRANSPOSED - v8 [h][s][e][np], the keys j contiguous, the layout the next
//           kernel's B fragments take (the product itself is made transposed: Wv^T's rows as A, the rows as B) - and
//           warps 4-7 sig8 [s][j][heads D] = round(255 sigmoid(ln Wg))
//   pwa8K   out8 [s][i][heads D] = e4m3(os * sig * sum_j w[h][i][j] v[s][j][h D + e]), the weights e4m3 at 256
//   cuBLASLt's FP8 GEMM  msa += out8 Wout
// Neither kernel is bound by its tensor products (removed: no change); both by their bytes' way in and out, so every
// global store is 16 bytes (8 under 8-wide heads) out of shared memory, never two from the accumulators.
#pragma once
namespace pwa8 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204
#define LF_PWA8_DEVICE 1
__device__ __forceinline__ void mma8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
#define LF_PWA8_DEVICE 0
#endif
constexpr int R = 64, KC = 32, N = 256, NT = N / 8, LD8 = KC + 16;
constexpr float WS = 256.f;                 // the weights' e4m3 scale (a softmax's: at most 1)
__device__ __forceinline__ uint32_t e4x2(float a, float b) {      // two e4m3, a in the low byte
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t sig2(float a, float b) {      // two gate bytes, round(255 sigmoid)
  const unsigned x = (unsigned)fmaf(255.f, ::sigmH(a), 0.5f), y = (unsigned)fmaf(255.f, ::sigmH(b), 0.5f);
  return min(x, 255u) | min(y, 255u) << 8;
}
// w [rows][ldw] f16 (its columns from n zero) -> w8 [rows][np] e4m3 at WS, zero from ldw
__global__ void weights8K(const half* __restrict__ w, uint8_t* __restrict__ w8, int rows, int ldw, int np) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int q4 = np / 4;
  const size_t r = e / q4;
  const int j = (int)(e % q4) * 4;
  if (r >= (size_t)rows) return;
  float f[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) { f[u] = j + u < ldw ? __half2float(w[r * ldw + j + u]) * WS : 0.f; }
  *reinterpret_cast<uint32_t*>(w8 + r * np + j) = e4x2(f[0], f[1]) | e4x2(f[2], f[3]) << 16;
}
// The shared memory of vg8K: the rows, Wv^T [WD][CM], Wg [CM][WD], the gate's staging (GC columns a pass)
template <int CM, int WD> struct VgGeo {
  static constexpr int LA = CM * 2 + 16, LDB = WD * 2 + 16, GP = WD > 128 ? WD / 128 : 1, GC = WD / GP, LG = GC + 16;
  static constexpr int MTW = WD / 64, VP = MTW > 2 ? MTW / 2 : 1, RP = 16 * MTW / VP, LT = R + 8;      // (the value warps: MTW row tiles each, staged RP rows a pass)
  static constexpr size_t rows = (size_t)R * LA, wv = (size_t)WD * LA, wg = (size_t)CM * LDB, gs = (size_t)R * LG;
  static constexpr size_t smem = rows + wv + wg + gs;
  static_assert(WD % 64 == 0 && 4 * RP * LT <= R * LA, "the values' staging inside the rows' memory");
};
// msa [S][n][CM] f32 with its LayerNorm's scale and offset, or (LN_GIVEN) ln [S][n][CM] f16. wvt = Wv transposed [WD][CM],
// wg [CM][WD] as stored. v8 at `vs`, the values of a row scaled by its mask where one is given (chai-1's). A block: SB
// alignment rows, the weights staged once.
template <int CM, int WD, int D, bool LN_GIVEN>
__global__ void __launch_bounds__(256, 1) vg8K(const float* __restrict__ msa, const half* __restrict__ ln, const float* __restrict__ lnS,
    const float* __restrict__ lnO, const half* __restrict__ wvt, const half* __restrict__ wg, const float* __restrict__ mask,
    uint8_t* __restrict__ v8, uint8_t* __restrict__ sig8, int S, int n, int np, float vs, int SB) {
#if LF_PWA8_DEVICE
  using G = VgGeo<CM, WD>;
  constexpr int LA = G::LA, LDB = G::LDB, NTG = WD / 8;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm;
  unsigned char* Wv = sm + G::rows;
  unsigned char* Wg = Wv + G::wv;
  unsigned char* Gs = Wg + G::wg;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int p = threadIdx.x; p < WD * CM / 8; p += 256) {
    const int o = p / (CM / 8), q = p % (CM / 8);
    cpAsync16(Wv + o * LA + q * 16, wvt + (size_t)o * CM + q * 8, true);
  }
#pragma unroll
  for (int p = threadIdx.x; p < CM * WD / 8; p += 256) {
    const int k = p / (WD / 8), q = p % (WD / 8);
    cpAsync16(Wg + k * LDB + q * 16, wg + (size_t)k * WD + q * 8, true);
  }
  cpCommit();
  const int s1 = min(S, (int)(blockIdx.x + 1) * SB);
#pragma unroll 1
  for (int s = blockIdx.x * SB; s < s1; ++s) {
#pragma unroll 1
    for (int j0 = 0; j0 < np; j0 += R) {
      if constexpr (LN_GIVEN) {
#pragma unroll
        for (int p = threadIdx.x; p < R * CM / 8; p += 256) {
          const int lr = p / (CM / 8), q = p % (CM / 8), j = j0 + lr;
          const bool ok = j < n;
          cpAsync16(As + lr * LA + q * 16, ln + ((size_t)s * n + (ok ? j : 0)) * CM + q * 8, ok);
        }
        cpCommit();
      } else {
        // four threads a row, CM / 4 channels each
        constexpr int CH = CM / 4;
        const int lr = threadIdx.x >> 2, part = threadIdx.x & 3, j = j0 + lr;
        const bool ok = j < n;
        const float4* x = reinterpret_cast<const float4*>(msa + ((size_t)s * n + (ok ? j : 0)) * CM + part * CH);
        float xv[CH], sum = 0.f, ss = 0.f;
#pragma unroll
        for (int q = 0; q < CH / 4; ++q) {
          const float4 v = ok ? x[q] : make_float4(0.f, 0.f, 0.f, 0.f);
          xv[q * 4] = v.x; xv[q * 4 + 1] = v.y; xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w;
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) { sum += xv[c]; ss += xv[c] * xv[c]; }
        sum += __shfl_xor_sync(~0u, sum, 1); ss += __shfl_xor_sync(~0u, ss, 1);
        sum += __shfl_xor_sync(~0u, sum, 2); ss += __shfl_xor_sync(~0u, ss, 2);
        const float mean = sum / (float)CM, inv = ok ? rsqrtf(ss / (float)CM - mean * mean + 1e-5f) : 0.f;
        half2* y = reinterpret_cast<half2*>(As + lr * LA + part * CH * 2);
#pragma unroll
        for (int c = 0; c < CH; c += 2) {
          const int ch = part * CH + c;
          y[c >> 1] = ok ? __floats2half2_rn((xv[c] - mean) * inv * __ldg(lnS + ch) + __ldg(lnO + ch),
                                             (xv[c + 1] - mean) * inv * __ldg(lnS + ch + 1) + __ldg(lnO + ch + 1))
                         : __floats2half2_rn(0.f, 0.f);
        }
      }
      cpWait<0>();
      __syncthreads();
      if (warp < 4) {
        // the values, transposed: A = Wv^T's 16 output rows, B = the alignment's rows (their channels contiguous)
        float mk[R / 8][2];
#pragma unroll
        for (int nt = 0; nt < R / 8; ++nt) {
          const int j = j0 + nt * 8 + tig * 2;
          mk[nt][0] = vs * (mask && j < n ? mask[(size_t)s * n + j] : 1.f);
          mk[nt][1] = vs * (mask && j + 1 < n ? mask[(size_t)s * n + j + 1] : 1.f);
        }
        float acc[G::MTW][R / 8][4];
#pragma unroll
        for (int m4 = 0; m4 < G::MTW; ++m4) {
          const int mt = warp * G::MTW + m4;
#pragma unroll
          for (int nt = 0; nt < R / 8; ++nt) { acc[m4][nt][0] = 0.f; acc[m4][nt][1] = 0.f; acc[m4][nt][2] = 0.f; acc[m4][nt][3] = 0.f; }
#pragma unroll
          for (int ks = 0; ks < CM / 16; ++ks) {
            uint32_t a[4];
            ldsm4(a, Wv + (mt * 16 + (lane & 15)) * LA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
            for (int nt = 0; nt < R / 8; nt += 2) {
              uint32_t vb[4];
              ldsm4(vb, As + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LA + ks * 32 + ((lane >> 3) & 1) * 16);
              mma16816(acc[m4][nt], a, vb[0], vb[1]); mma16816(acc[m4][nt + 1], a, vb[2], vb[3]);
            }
          }
        }
        __syncthreads();                  // (the rows are read by all eight warps: a value warp's quarter of their memory holds its bytes, RP output rows a pass)
        constexpr int LT = G::LT, RP = G::RP;
        unsigned char* Tw = As + warp * (RP * LT);
#pragma unroll
        for (int ps = 0; ps < G::VP; ++ps) {      // (unrolled: the accumulators stay in registers)
#pragma unroll
          for (int m2 = 0; m2 < RP / 16; ++m2) {
#pragma unroll
            for (int nt = 0; nt < R / 8; ++nt) {
              const float* a4 = acc[ps * (RP / 16) + m2][nt];
              *reinterpret_cast<uint16_t*>(Tw + (m2 * 16 + g) * LT + nt * 8 + tig * 2) = (uint16_t)e4x2(a4[0] * mk[nt][0], a4[1] * mk[nt][1]);
              *reinterpret_cast<uint16_t*>(Tw + (m2 * 16 + g + 8) * LT + nt * 8 + tig * 2) = (uint16_t)e4x2(a4[2] * mk[nt][0], a4[3] * mk[nt][1]);
            }
          }
          __syncwarp();
#pragma unroll
          for (int p = lane; p < RP * (R / 16); p += 32) {
            const int lr = p / (R / 16), q = p % (R / 16);
            const int o = warp * (16 * G::MTW) + ps * RP + lr;
            const unsigned long long lo = *reinterpret_cast<const unsigned long long*>(Tw + lr * LT + q * 16);
            const unsigned long long hi = *reinterpret_cast<const unsigned long long*>(Tw + lr * LT + q * 16 + 8);
            *reinterpret_cast<uint4*>(v8 + ((size_t)((o / D) * S + s) * D + o % D) * np + j0 + q * 16) =
                make_uint4((unsigned)lo, (unsigned)(lo >> 32), (unsigned)hi, (unsigned)(hi >> 32));
          }
          __syncwarp();
        }
      } else {
        const int gw = warp - 4;
        const bool live = j0 + gw * 16 < n;
        float acc[NTG][4];
#pragma unroll
        for (int nt = 0; nt < NTG; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
        for (int ks = 0; ks < (live ? CM / 16 : 0); ++ks) {
          uint32_t a[4];
          ldsm4(a, As + (gw * 16 + (lane & 15)) * LA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
          for (int nt = 0; nt < NTG; nt += 2) {
            uint32_t vb[4];
            ldsm4t(vb, Wg + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
            mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
          }
        }
        __syncthreads();                  // (pairs with the value warps')
        constexpr int GC = G::GC, LG = G::LG;
#pragma unroll
        for (int ps = 0; ps < G::GP; ++ps) {
#pragma unroll
          for (int nt = 0; nt < GC / 8; ++nt) {
            const float* a4 = acc[ps * (GC / 8) + nt];
            *reinterpret_cast<uint16_t*>(Gs + (gw * 16 + g) * LG + nt * 8 + tig * 2) = (uint16_t)sig2(a4[0], a4[1]);
            *reinterpret_cast<uint16_t*>(Gs + (gw * 16 + g + 8) * LG + nt * 8 + tig * 2) = (uint16_t)sig2(a4[2], a4[3]);
          }
          __syncwarp();                   // (a gate warp stores its own 16 rows)
#pragma unroll
          for (int p = lane; p < 16 * (GC / 16); p += 32) {
            const int lr = gw * 16 + p / (GC / 16), q = p % (GC / 16), j = j0 + lr;
            if (j < n) *reinterpret_cast<uint4*>(sig8 + ((size_t)s * n + j) * WD + ps * GC + q * 16) = *reinterpret_cast<const uint4*>(Gs + lr * LG + q * 16);
          }
          __syncwarp();
        }
      }
      __syncthreads();                  // every warp is done with the rows: the next tile's go there
    }
  }
#endif
}
template <int WARPS> constexpr size_t STAGE = (size_t)16 * WARPS * LD8 + (size_t)N * LD8;
// a block: one head, 16 WARPS tokens i, N / D alignment rows - 256 output columns (s, e) - the keys in chunks of 32 (one
// m16n8k32 a tile). The values are staged once a token tile, so the host takes the warps a block (4 to 6) that leave the
// fewest tiles: 261 tokens are five tiles of 64 - the fifth for five rows - and three of 96
template <int WARPS, int D>
__global__ void __launch_bounds__(32 * WARPS, WARPS == 4 ? 3 : 2) pwa8K(const uint8_t* __restrict__ v8, const uint8_t* __restrict__ sig8,
    const uint8_t* __restrict__ w8, uint8_t* __restrict__ out8, int S, int n, int np, int heads, float scale) {
#if LF_PWA8_DEVICE
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, SG = N / D;
  constexpr size_t STAGE = pwa8::STAGE<WARPS>;
  extern __shared__ __align__(16) unsigned char sm[];
  const int it = (n + R - 1) / R;
  const int b = blockIdx.x, h = b % heads, ti = (b / heads) % it, sg = b / (heads * it);
  const int i0 = ti * R, s0 = sg * SG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  auto issue = [&](int k0, int st) {
    unsigned char* dst = sm + st * STAGE;
#pragma unroll
    for (int p = threadIdx.x; p < R * KC / 16; p += NTH) {
      const int r = p / (KC / 16), q = p % (KC / 16);
      const bool ok = i0 + r < n;
      cpAsync16(dst + r * LD8 + q * 16, w8 + ((size_t)h * n + (ok ? i0 + r : 0)) * np + k0 + q * 16, ok);
    }
    unsigned char* db = dst + R * LD8;
#pragma unroll
    for (int p = threadIdx.x; p < N * KC / 16; p += NTH) {
      const int c = p / (KC / 16), q = p % (KC / 16), s = s0 + c / D;
      const bool ok = s < S;
      cpAsync16(db + c * LD8 + q * 16, v8 + ((size_t)(h * S + (ok ? s : 0)) * D + c % D) * np + k0 + q * 16, ok);
    }
    cpCommit();
  };
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int chunks = np / KC;
  const bool live = i0 + warp * 16 < n;
  issue(0, 0);
#pragma unroll 1
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch & 1;
    cpWait<0>();
    __syncthreads();
    if (ch + 1 < chunks) issue((ch + 1) * KC, st ^ 1);
    const unsigned char* As = sm + st * STAGE; const unsigned char* Bs = As + R * LD8;
    if (live) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LD8 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t vb[4];
        ldsm4(vb, Bs + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LD8 + ((lane >> 3) & 1) * 16);
        mma8(acc[nt], a, vb[0], vb[1]); mma8(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
  }
  __syncthreads();                      // (the stages are read: their memory holds the tile's gate bytes, then its output)
  constexpr int LT = N + 16, PB = D >= 16 ? 16 : 8;      // (a piece: 16 bytes of one (s, i, h)'s D, or its 8)
  static_assert((size_t)R * LT <= 2 * STAGE && D % PB == 0, "the output's staging inside the stages");
  const int Wd = heads * D;
#pragma unroll
  for (int p = threadIdx.x; p < R * N / PB; p += NTH) {
    const int r = p / (N / PB), cb = (p % (N / PB)) * PB, s = s0 + cb / D;
    const bool ok = i0 + r < n && s < S;
    const uint8_t* src = sig8 + ((size_t)(ok ? s : 0) * n + (ok ? i0 + r : 0)) * Wd + h * D + cb % D;
    if constexpr (PB == 16) { cpAsync16(sm + r * LT + cb, src, ok); }
    else { *reinterpret_cast<unsigned long long*>(sm + r * LT + cb) = ok ? *reinterpret_cast<const unsigned long long*>(src) : 0ull; }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  if (live) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint16_t* pa = reinterpret_cast<uint16_t*>(sm + (warp * 16 + g) * LT + nt * 8 + tig * 2);
      uint16_t* pb = reinterpret_cast<uint16_t*>(sm + (warp * 16 + g + 8) * LT + nt * 8 + tig * 2);
      const unsigned ga = *pa, gb = *pb;
      *pa = (uint16_t)e4x2(acc[nt][0] * scale * (float)(ga & 255u), acc[nt][1] * scale * (float)(ga >> 8));
      *pb = (uint16_t)e4x2(acc[nt][2] * scale * (float)(gb & 255u), acc[nt][3] * scale * (float)(gb >> 8));
    }
  }
  __syncthreads();
#pragma unroll
  for (int p = threadIdx.x; p < R * N / PB; p += NTH) {
    const int r = p / (N / PB), cb = (p % (N / PB)) * PB, s = s0 + cb / D;
    if (i0 + r < n && s < S) {
      uint8_t* dst = out8 + ((size_t)s * n + i0 + r) * Wd + h * D + cb % D;
      if constexpr (PB == 16) { *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(sm + r * LT + cb); }
      else { *reinterpret_cast<unsigned long long*>(dst) = *reinterpret_cast<const unsigned long long*>(sm + r * LT + cb); }
    }
  }
#endif
}
// (an sm_12x card with the e4m3 tensor instruction; 8 heads of 32 over 64 channels - Boltz-2, Chai-1 - or 8 heads of 8 over
// 64 or 128 - AlphaFold 3, Protenix-2. AF3_PWA8=0 for the f16 path, =32 for the 32-wide heads alone)
inline bool has(int d, int heads, int Cm) {
  static const int env = getenv("AF3_PWA8") ? atoi(getenv("AF3_PWA8")) : 1;
  static const bool on = fp8Tensor() && ccMajor() == 12 && env;
  if (!on || heads != 8) return false;
  return (d == 32 && Cm == 64) || (env != 32 && d == 8 && (Cm == 64 || Cm == 128));
}
template <int CM, int WD, int D, bool LN_GIVEN>
inline void launchVg(const float* msa, const half* ln, const float* lnS, const float* lnO, const half* wvt, const half* wg,
                     const float* mask, uint8_t* v8, uint8_t* sig8, int S, int n, int np, float vs, int SB) {
  static LF_TLS bool attr = false;
  const int bytes = (int)VgGeo<CM, WD>::smem;
  if (!attr) { smemAttr((vg8K<CM, WD, D, LN_GIVEN>), bytes); attr = true; }
  vg8K<CM, WD, D, LN_GIVEN><<<(unsigned)((S + SB - 1) / SB), 256, bytes, STREAM>>>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
}
template <int W, int D>
inline void launchPwa(const uint8_t* v8, const uint8_t* sig8, const uint8_t* w8, uint8_t* out8, int S, int n, int np, int heads, float sc) {
  static LF_TLS bool attr = false;
  const int bytes = (int)(2 * STAGE<W>);
  if (!attr) { smemAttr((pwa8K<W, D>), bytes); attr = true; }
  const size_t nb = (size_t)heads * ((n + 16 * W - 1) / (16 * W)) * ((S + N / D - 1) / (N / D));
  if (nb >= (1ull << 31)) { fprintf(stderr, "pwa8: %zu blocks\n", nb); lfExit(1); }
  pwa8K<W, D><<<(unsigned)nb, 32 * W, bytes, STREAM>>>(v8, sig8, w8, out8, S, n, np, heads, sc);
}
// msa [S][n][Cm] f32 with lnS / lnO, or ln [S][n][Cm] f16 (then msa unread); wvt = Wv transposed [Wd][Cm], wg [Cm][Wd];
// mask (or null) scales a row's values; w [heads][n][ldw] f16. out8 [S][n][Wd] e4m3 at os
inline void run(const float* msa, const half* ln, const float* lnS, const float* lnO, const half* wvt, const half* wg,
                const float* mask, const half* w, int ldw, uint8_t* out8, int S, int n, int heads, int d, int Cm, float vs, float os) {
  static const int SB = getenv("PWA8_SB") ? atoi(getenv("PWA8_SB")) : 4;
  const int np = (n + R - 1) / R * R, Wd = heads * d;
  uint8_t* w8 = scratch<uint8_t>("msaatt.w8", (size_t)heads * n * np);
  uint8_t* v8 = scratch<uint8_t>("msaatt.v8", (size_t)heads * S * d * np);
  uint8_t* sig8 = scratch<uint8_t>("msaatt.sig8", (size_t)S * n * Wd);
  weights8K<<<blocks((size_t)heads * n * (np / 4)), 256, 0, STREAM>>>(w, w8, heads * n, ldw, np);
  if (d == 32) {
    if (ln) launchVg<64, 256, 32, true>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
    else launchVg<64, 256, 32, false>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
  } else if (Cm == 64) {
    if (ln) launchVg<64, 64, 8, true>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
    else launchVg<64, 64, 8, false>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
  } else {
    if (ln) launchVg<128, 64, 8, true>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
    else launchVg<128, 64, 8, false>(msa, ln, lnS, lnO, wvt, wg, mask, v8, sig8, S, n, np, vs, SB);
  }
  if (e8SatOn()) {
    e8Sat("MSA averaging: weights (w8, at 256)", w8, (size_t)heads * n * np); e8Sat("MSA averaging: values (v8)", v8, (size_t)heads * S * d * np);
    // (sig8 is the gate as a byte of 255ths, not an e4m3 operand: a sigmoid at 1 is 255 by design, not counted)
  }
  // the warps a block: the fewest (tiles x bytes staged a tile-chunk: the weights' 32 W rows and the values' 256 columns)
  // (eight warps, one block an SM: 57 ms where six are 26)
  static const int wEnv = getenv("PWA8_WARPS") ? atoi(getenv("PWA8_WARPS")) : 0;
  int W = 4;
  for (int c : {5, 6}) if (((n + 16 * c - 1) / (16 * c)) * (16 + c) < ((n + 16 * W - 1) / (16 * W)) * (16 + W)) W = c;
  if (wEnv >= 4 && wEnv <= 6) W = wEnv;
  const float sc = os / (WS * vs * 255.f);
  if (d == 32) {
    if (W == 5) launchPwa<5, 32>(v8, sig8, w8, out8, S, n, np, heads, sc); else if (W == 6) launchPwa<6, 32>(v8, sig8, w8, out8, S, n, np, heads, sc);
    else launchPwa<4, 32>(v8, sig8, w8, out8, S, n, np, heads, sc);
  } else {
    if (W == 5) launchPwa<5, 8>(v8, sig8, w8, out8, S, n, np, heads, sc); else if (W == 6) launchPwa<6, 8>(v8, sig8, w8, out8, S, n, np, heads, sc);
    else launchPwa<4, 8>(v8, sig8, w8, out8, S, n, np, heads, sc);
  }
  CK(cudaGetLastError());
}
}  // namespace pwa8

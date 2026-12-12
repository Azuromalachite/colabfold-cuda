// msapwa8.cuh - the MSA's pair-weighted averaging on one-byte intermediates (an sm_12x card: e4m3 mma.sync, cp.async).
// The f16 path moves [rows, tokens, heads D] five times a block (the v|gate GEMM writes two, pwaK reads two and writes
// one, the output projection reads one): ~8 GB a block at 7,721 rows x 261 tokens of 8 x 32 (Boltz-2), each step at
// the card's memory rate. Here the same three steps on bytes (the Hopper agents' msapwa90.cuh is the idea; these are
// plain kernels):
//   vg8K<GATE=false>  v = ln Wv as e4m3 at `vs`, written TRANSPOSED - v8 [h][s][e][np], the keys j contiguous, which is
//                     the layout the next kernel's B fragments take (the product itself is made transposed, Wv^T's rows
//                     as A and the alignment's rows as B, so the accumulators are already in that order)
//   vg8K<GATE=true>   sig8 [s][j][heads D] = round(255 sigmoid(ln Wg))
//   pwa8K             out8 [s][i][heads D] = e4m3(os * sig * sum_j w[h][i][j] v[s][j][h D + e]), the weights e4m3 at 256
//   cuBLASLt's FP8 GEMM  msa += out8 Wout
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
constexpr int R = 64, KC = 32, D = 32, N = 256, SG = N / D, NT = N / 8, LD8 = KC + 16;
constexpr float WS = 256.f;                 // the weights' e4m3 scale (a softmax's: at most 1)
__device__ __forceinline__ uint32_t e4x2(float a, float b) {      // two e4m3, a in the low byte
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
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
template <int CM> constexpr int LDA = CM * 2 + 16;
template <int CM, bool GATE> constexpr size_t VG_SMEM =
    (size_t)R * LDA<CM> + (GATE ? (size_t)CM * (N * 2 + 16) : (size_t)N * LDA<CM>);
// ln [S][n][CM] f16. GATE: W [CM][N] as stored, out = sig8. Else W = Wv transposed [N][CM], out = v8 (scale: vs), the
// values of a row whose mask is not 1 scaled by it (chai-1's). A block: SB alignment rows, the weights staged once.
template <int CM, bool GATE>
__global__ void __launch_bounds__(128, 2) vg8K(const half* __restrict__ ln, const half* __restrict__ W, const float* __restrict__ mask,
    uint8_t* __restrict__ out, int S, int n, int np, float scale, int SB) {
#if LF_PWA8_DEVICE
  constexpr int LA = LDA<CM>, LDB = N * 2 + 16;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm;
  unsigned char* Ws = sm + (size_t)R * LA;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  if constexpr (GATE) {
#pragma unroll
    for (int p = threadIdx.x; p < CM * N / 8; p += 128) {
      const int k = p / (N / 8), q = p % (N / 8);
      cpAsync16(Ws + k * LDB + q * 16, W + (size_t)k * N + q * 8, true);
    }
  } else {
#pragma unroll
    for (int p = threadIdx.x; p < N * CM / 8; p += 128) {
      const int o = p / (CM / 8), q = p % (CM / 8);
      cpAsync16(Ws + o * LA + q * 16, W + (size_t)o * CM + q * 8, true);
    }
  }
  cpCommit();
  const int s1 = min(S, (int)(blockIdx.x + 1) * SB);
#pragma unroll 1
  for (int s = blockIdx.x * SB; s < s1; ++s) {
#pragma unroll 1
    for (int j0 = 0; j0 < np; j0 += R) {
#pragma unroll
      for (int p = threadIdx.x; p < R * CM / 8; p += 128) {
        const int lr = p / (CM / 8), q = p % (CM / 8), j = j0 + lr;
        const bool ok = j < n;
        cpAsync16(As + lr * LA + q * 16, ln + ((size_t)s * n + (ok ? j : 0)) * CM + q * 8, ok);
      }
      cpCommit();
      cpWait<0>();
      __syncthreads();
      if constexpr (GATE) {
        {
          const bool live = j0 + warp * 16 < n;
          float acc[NT][4];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
          const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
          for (int ks = 0; ks < (live ? CM / 16 : 0); ++ks) {
            uint32_t a[4];
            ldsm4(a, As + (warp * 16 + (lane & 15)) * LA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
              uint32_t vb[4];
              ldsm4t(vb, Ws + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
              mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
            }
          }
          __syncthreads();                // (every warp has its fragments: the bytes go through the rows' memory, 128 columns a pass)
#pragma unroll
          for (int ps = 0; ps < 2; ++ps) {      // (unrolled: the accumulators stay in registers)
#pragma unroll
            for (int nt = 0; nt < NT / 2; ++nt) {
              const float* a4 = acc[ps * (NT / 2) + nt];
              const unsigned x0 = (unsigned)fmaf(255.f, ::sigmH(a4[0]), 0.5f), y0 = (unsigned)fmaf(255.f, ::sigmH(a4[1]), 0.5f);
              const unsigned x1 = (unsigned)fmaf(255.f, ::sigmH(a4[2]), 0.5f), y1 = (unsigned)fmaf(255.f, ::sigmH(a4[3]), 0.5f);
              *reinterpret_cast<uint16_t*>(As + (warp * 16 + g) * LA + nt * 8 + tig * 2) = (uint16_t)(min(x0, 255u) | min(y0, 255u) << 8);
              *reinterpret_cast<uint16_t*>(As + (warp * 16 + g + 8) * LA + nt * 8 + tig * 2) = (uint16_t)(min(x1, 255u) | min(y1, 255u) << 8);
            }
            __syncthreads();
#pragma unroll
            for (int p = threadIdx.x; p < R * (N / 2) / 16; p += 128) {
              const int lr = p / (N / 32), q = p % (N / 32), j = j0 + lr;
              if (j < n) *reinterpret_cast<uint4*>(out + ((size_t)s * n + j) * N + ps * (N / 2) + q * 16) = *reinterpret_cast<const uint4*>(As + lr * LA + q * 16);
            }
            __syncthreads();
          }
        }
      } else {
        // the transposed product: A = Wv^T's 16 output rows, B = the alignment's rows (their channels contiguous)
        float mk[R / 8][2];
#pragma unroll
        for (int nt = 0; nt < R / 8; ++nt) {
          const int j = j0 + nt * 8 + tig * 2;
          mk[nt][0] = scale * (mask && j < n ? mask[(size_t)s * n + j] : 1.f);
          mk[nt][1] = scale * (mask && j + 1 < n ? mask[(size_t)s * n + j + 1] : 1.f);
        }
        float acc[N / 64][R / 8][4];
#pragma unroll
        for (int m4 = 0; m4 < N / 64; ++m4) {
          const int mt = warp * (N / 64) + m4;
#pragma unroll
          for (int nt = 0; nt < R / 8; ++nt) { acc[m4][nt][0] = 0.f; acc[m4][nt][1] = 0.f; acc[m4][nt][2] = 0.f; acc[m4][nt][3] = 0.f; }
#pragma unroll
          for (int ks = 0; ks < CM / 16; ++ks) {
            uint32_t a[4];
            ldsm4(a, Ws + (mt * 16 + (lane & 15)) * LA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
            for (int nt = 0; nt < R / 8; nt += 2) {
              uint32_t vb[4];
              ldsm4(vb, As + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LA + ks * 32 + ((lane >> 3) & 1) * 16);
              mma16816(acc[m4][nt], a, vb[0], vb[1]); mma16816(acc[m4][nt + 1], a, vb[2], vb[3]);
            }
          }
        }
        __syncthreads();                  // (the rows are read: a warp's quarter of their memory holds 32 output rows of 64 bytes, twice)
        constexpr int LT = R + 8;
        unsigned char* Tw = As + warp * (32 * LT);
        static_assert(4 * 32 * LT <= R * LA, "the staging inside the rows' memory");
#pragma unroll
        for (int ps = 0; ps < 2; ++ps) {
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
#pragma unroll
            for (int nt = 0; nt < R / 8; ++nt) {
              const float* a4 = acc[ps * 2 + m2][nt];
              *reinterpret_cast<uint16_t*>(Tw + (m2 * 16 + g) * LT + nt * 8 + tig * 2) = (uint16_t)e4x2(a4[0] * mk[nt][0], a4[1] * mk[nt][1]);
              *reinterpret_cast<uint16_t*>(Tw + (m2 * 16 + g + 8) * LT + nt * 8 + tig * 2) = (uint16_t)e4x2(a4[2] * mk[nt][0], a4[3] * mk[nt][1]);
            }
          }
          __syncwarp();
#pragma unroll
          for (int p = lane; p < 32 * (R / 16); p += 32) {
            const int lr = p / (R / 16), q = p % (R / 16);
            const int o = (warp * (N / 64) + ps * 2) * 16 + lr;
            const unsigned long long lo = *reinterpret_cast<const unsigned long long*>(Tw + lr * LT + q * 16);
            const unsigned long long hi = *reinterpret_cast<const unsigned long long*>(Tw + lr * LT + q * 16 + 8);
            *reinterpret_cast<uint4*>(out + ((size_t)((o / D) * S + s) * D + o % D) * np + j0 + q * 16) =
                make_uint4((unsigned)lo, (unsigned)(lo >> 32), (unsigned)hi, (unsigned)(hi >> 32));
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
// a block: one head, 16 WARPS tokens i, SG alignment rows - 256 output columns (s, e) - the keys in chunks of 32 (one
// m16n8k32 a tile). The values are staged once a token tile, so the host takes the warps a block (4 to 8) that leave the
// fewest tiles: 261 tokens are five tiles of 64 - the fifth for five rows - and three of 96
template <int WARPS>
__global__ void __launch_bounds__(32 * WARPS, WARPS == 4 ? 3 : 2) pwa8K(const uint8_t* __restrict__ v8, const uint8_t* __restrict__ sig8,
    const uint8_t* __restrict__ w8, uint8_t* __restrict__ out8, int S, int n, int np, int heads, float scale) {
#if LF_PWA8_DEVICE
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS;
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
  constexpr int LT = N + 16;
  static_assert((size_t)R * LT <= 2 * STAGE, "the output's staging inside the stages");
  const int Wd = heads * D;
#pragma unroll
  for (int p = threadIdx.x; p < R * N / 16; p += NTH) {
    const int r = p / (N / 16), q = p % (N / 16), s = s0 + q / (D / 16);
    const bool ok = i0 + r < n && s < S;
    cpAsync16(sm + r * LT + q * 16, sig8 + ((size_t)(ok ? s : 0) * n + (ok ? i0 + r : 0)) * Wd + h * D + (q % (D / 16)) * 16, ok);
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
  for (int p = threadIdx.x; p < R * N / 16; p += NTH) {
    const int r = p / (N / 16), q = p % (N / 16), s = s0 + q / (D / 16);
    if (i0 + r < n && s < S)
      *reinterpret_cast<uint4*>(out8 + ((size_t)s * n + i0 + r) * Wd + h * D + (q % (D / 16)) * 16) = *reinterpret_cast<const uint4*>(sm + r * LT + q * 16);
  }
#endif
}
// (an sm_12x card with the e4m3 tensor instruction, 8 heads of 32 over 64 channels - Boltz-2's shape; AF3_PWA8=0 for the f16 path)
inline bool has(int d, int heads, int Cm) {
  static const bool on = fp8Tensor() && ccMajor() == 12 && !(getenv("AF3_PWA8") && !atoi(getenv("AF3_PWA8")));
  return on && d == D && heads * d == N && Cm == 64;
}
// ln [S][n][Cm] f16; wvt = Wv transposed [N][Cm], wg [Cm][N]; mask (or null) scales a row's values; w [heads][n][ldw] f16.
// out8 [S][n][N] e4m3 at os
inline void run(const half* ln, const half* wvt, const half* wg, const float* mask, const half* w, int ldw,
                uint8_t* out8, int S, int n, int heads, float vs, float os) {
  constexpr int CM = 64;
  static LF_TLS bool attr = false;
  if (!attr) {
    const int bv = (int)VG_SMEM<CM, false>, bg = (int)VG_SMEM<CM, true>;
    smemAttr((vg8K<CM, false>), bv); smemAttr((vg8K<CM, true>), bg);
    const int b4 = (int)(2 * STAGE<4>), b5 = (int)(2 * STAGE<5>), b6 = (int)(2 * STAGE<6>);
    smemAttr(pwa8K<4>, b4); smemAttr(pwa8K<5>, b5); smemAttr(pwa8K<6>, b6); attr = true;
  }
  static const int SB = getenv("PWA8_SB") ? atoi(getenv("PWA8_SB")) : 4;
  const int np = (n + R - 1) / R * R;
  uint8_t* w8 = scratch<uint8_t>("msaatt.w8", (size_t)heads * n * np);
  uint8_t* v8 = scratch<uint8_t>("msaatt.v8", (size_t)heads * S * D * np);
  uint8_t* sig8 = scratch<uint8_t>("msaatt.sig8", (size_t)S * n * N);
  weights8K<<<blocks((size_t)heads * n * (np / 4)), 256, 0, STREAM>>>(w, w8, heads * n, ldw, np);
  vg8K<CM, false><<<(unsigned)((S + SB - 1) / SB), 128, VG_SMEM<CM, false>, STREAM>>>(ln, wvt, mask, v8, S, n, np, vs, SB);
  vg8K<CM, true><<<(unsigned)((S + SB - 1) / SB), 128, VG_SMEM<CM, true>, STREAM>>>(ln, wg, nullptr, sig8, S, n, np, 1.f, SB);
  // the warps a block: the fewest (tiles x bytes staged a tile-chunk: the weights' 32 W rows and the values' 256 columns)
  static const int wEnv = getenv("PWA8_WARPS") ? atoi(getenv("PWA8_WARPS")) : 0;
  int W = 4;
  for (int c : {5, 6}) if (((n + 16 * c - 1) / (16 * c)) * (16 + c) < ((n + 16 * W - 1) / (16 * W)) * (16 + W)) W = c;
  if (wEnv >= 4 && wEnv <= 6) W = wEnv;
  const float sc = os / (WS * vs * 255.f);
  auto go = [&](auto kern, int w, size_t smem) {
    const size_t nb = (size_t)heads * ((n + 16 * w - 1) / (16 * w)) * ((S + SG - 1) / SG);
    if (nb >= (1ull << 31)) { fprintf(stderr, "pwa8: %zu blocks\n", nb); lfExit(1); }
    kern<<<(unsigned)nb, 32 * w, smem, STREAM>>>(v8, sig8, w8, out8, S, n, np, heads, sc);
  };
  // (eight warps, one block an SM: 57 ms where six are 26)
  if (W == 5) go(pwa8K<5>, 5, 2 * STAGE<5>); else if (W == 6) go(pwa8K<6>, 6, 2 * STAGE<6>); else go(pwa8K<4>, 4, 2 * STAGE<4>);
  CK(cudaGetLastError());
}
}  // namespace pwa8

// mx8hyb12_tu.cu - Blackwell (sm_120a / sm_121a) zero-scratch single-pass Hybrid Pair Transition TU.
//   - C=128: hybTrans128K (BM=128, 8w, NC=32, NST=3, 49,152 B -> 2 CTAs/SM, W1=MXFP8 4x, W2=exact BF16->FP32)
//   - C=256: hybTrans256V2K (BM=64, 4x2=8w, NC=16, NST=3, 43,520 B -> 2 CTAs/SM, W1=MXFP8 4x, W2=BF16->FP32 or FP16->FP16)
// Strictly guarded by __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL so 9-arch builds stay 100% clean.
// Zero aliasing qualifiers (overflow/NaN #8085172259), zero TMA / -lcuda, pre-fmaxf !isfinite + var==+Inf + H16/FP16-pair guards.
#include "mx8hyb12.h"
#if LF_MX8_HYBTRANS12
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "pair16.h"

namespace mx8hyb12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8HYB12_DEV 1
static __global__ void __launch_bounds__(32) mx8hyb12ProbeK() {}
#else
#define MX8HYB12_DEV 0
static __global__ void mx8hyb12ProbeK() {}
#endif

using B16 = __nv_bfloat16;
using B162 = __nv_bfloat162;

__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

#if MX8HYB12_DEV
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

// Exact branch-free UE8M0 code e+127 in [1, 253] with amax / 2^e <= 448 (448 = 1.75 * 2^8).
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint32_t packBf2(float a, float b) {
  const B162 v = __floats2bfloat162_rn(a, b);
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
}

__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const __half2 v = __floats2half2_rn(a, b);
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
}

__device__ __forceinline__ bool h2Bad(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
}

__device__ __forceinline__ bool bf2Bad(uint32_t u) {
  return ((u & 0x7F80u) == 0x7F80u) || ((u & 0x7F800000u) == 0x7F800000u);
}

__device__ __forceinline__ float2 ldP2(uint32_t u) {
  P162 v;
  memcpy(&v, &u, 4);
  return p2f(v);
}

__device__ __forceinline__ uint32_t packP2(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
}

__device__ __forceinline__ bool p2Bad(uint32_t u) {
  if constexpr (std::is_same_v<P16, __half>) return h2Bad(u);
  else return bf2Bad(u);
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

template <int NC>
__device__ __forceinline__ int sw64W1(int n, int k) {
  const int kk = k & 63;
  return (k >> 6) * (NC * 64) + n * 64 + ((((kk >> 4) ^ (n >> 1)) & 3) << 4) + (kk & 15);
}

template <int C>
__device__ __forceinline__ int w2Sw(int k, int c) {
  static_assert(C == 128 || C == 256, "C must be 128 or 256");
  return k * C + (c ^ ((k & 7) << 3));
}

__device__ __forceinline__ int swH16(int r, int c) {
  return r * 32 + ((((c >> 3) ^ ((r >> 2) & 1)) << 4) + ((c & 7) << 1));
}

template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                    uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}

__device__ __forceinline__ void mmaBf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mmaF16h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// =================================================================================================
// Weight Packers (overflow/NaN-compliant: elementwise !isfinite strictly BEFORE fmaxf, 0 spills, aliasing-safe)
// =================================================================================================

__global__ void __launch_bounds__(256)
packHyb128K(const half* W1, const half* W2, uint8_t* img, uint32_t* sfW1, int I, unsigned* ovf) {
#if MX8HYB12_DEV
  constexpr int C = 128, NC = 32, STG = 16384;
  const int nch = I / NC;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nch * 96) return;
  const int j = idx / 96, e = idx % 96;
  uint8_t* S = img + (size_t)j * STG;
  if (e < 64) {
    const int isB = e >> 5, nl = e & 31, col = isB * I + j * NC + nl;
    uint32_t word = 0u;
    for (int kb = 0; kb < 4; ++kb) {
      bool nf = false;
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        const float wv = __half2float(W1[(size_t)k * (2 * I) + col]);
        nf |= !isfinite(wv);
      }
      if (nf && ovf) atomicExch(ovf, 1u);
      float am = 0.f;
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        am = fmaxf(am, fabsf(__half2float(W1[(size_t)k * (2 * I) + col])));
      }
      const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
      const float inv = nf ? 0.f : ue8m0Inv(code);
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        const float wv = __half2float(W1[(size_t)k * (2 * I) + col]);
        // poison non-finite weight as E4M3 NaN (0x7Fu) + UE8M0 NaN (0xFFu) for cached reuse!
        S[(isB ? 4096 : 0) + sw64W1<NC>(nl, k)] = !isfinite(wv)
            ? 0x7Fu
            : (uint8_t)__nv_cvt_float_to_fp8(wv * inv, __NV_SATFINITE, __NV_E4M3);
      }
      word |= code << (8 * kb);
    }
    sfW1[(j * 2 + isB) * 32 + (nl & 7) * 4 + (nl >> 3)] = word;
  } else {
    const int k = e - 64;
    uint16_t* dst2 = reinterpret_cast<uint16_t*>(S + 8192);
    bool nf = false;
#pragma unroll 1
    for (int c = 0; c < C; ++c) {
      const float wf = __half2float(W2[(size_t)(j * NC + k) * C + c]);
      const bool elemNf = !isfinite(wf);
      nf |= elemNf;
      uint16_t bits;
      if (elemNf) {
        bits = 0x7FC0u;  // canonical BF16 qNaN (overflow/NaN #8087250918)
      } else {
        const B16 wb = __float2bfloat16_rn(wf);
        memcpy(&bits, &wb, 2);
      }
      dst2[w2Sw<C>(k, c)] = bits;
    }
    if (nf && ovf) atomicExch(ovf, 1u);
  }
#else
  (void)W1; (void)W2; (void)img; (void)sfW1; (void)I; (void)ovf;
#endif
}

template <bool W2_H16>
__global__ void __launch_bounds__(256)
packHyb256K(const half* W1, const half* W2, uint8_t* img, uint2* sfW1, int I, unsigned* ovf) {
#if MX8HYB12_DEV
  constexpr int C = 256, NC = 16, SLOT = 8192, W1_HALF = 4096;
  const int nch = I / NC;
  const int perCh = 3 * NC;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nch * perCh) return;
  const int j = idx / perCh, e = idx % perCh;
  if (e < 2 * NC) {
    const int isB = (e >= NC) ? 1 : 0;
    const int nl = isB ? (e - NC) : e;
    const int col = isB * I + j * NC + nl;
    uint8_t* S1 = img + (size_t)(2 * j) * SLOT + (isB ? W1_HALF : 0);
    uint32_t wLo = 0u, wHi = 0u;
    for (int kb = 0; kb < 8; ++kb) {
      bool nf = false;
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        const float wv = __half2float(W1[(size_t)k * (2 * I) + col]);
        nf |= !isfinite(wv);
      }
      if (nf && ovf) atomicExch(ovf, 1u);
      float am = 0.f;
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        am = fmaxf(am, fabsf(__half2float(W1[(size_t)k * (2 * I) + col])));
      }
      const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
      const float inv = nf ? 0.f : ue8m0Inv(code);
#pragma unroll 1
      for (int k = kb * 32; k < kb * 32 + 32; ++k) {
        const float wv = __half2float(W1[(size_t)k * (2 * I) + col]);
        // poison non-finite weight as E4M3 NaN (0x7Fu) + UE8M0 NaN (0xFFu) for cached reuse!
        S1[sw64W1<NC>(nl, k)] = !isfinite(wv)
            ? 0x7Fu
            : (uint8_t)__nv_cvt_float_to_fp8(wv * inv, __NV_SATFINITE, __NV_E4M3);
      }
      if (kb < 4) wLo |= code << (8 * kb);
      else        wHi |= code << (8 * (kb - 4));
    }
    sfW1[(j * 2 + isB) * NC + (nl & 7) * 2 + (nl >> 3)] = make_uint2(wLo, wHi);
  } else {
    const int k = e - 2 * NC;
    uint16_t* dst2 = reinterpret_cast<uint16_t*>(img + (size_t)(2 * j + 1) * SLOT);
    bool nf = false;
#pragma unroll 1
    for (int c = 0; c < C; ++c) {
      const half wh = W2[(size_t)(j * NC + k) * C + c];
      const float wf = __half2float(wh);
      const bool elemNf = !isfinite(wf);
      nf |= elemNf;
      uint16_t bits;
      if (elemNf) {
        bits = W2_H16 ? 0x7E00u : 0x7FC0u;  // canonical FP16 / BF16 qNaN (overflow/NaN #8087250918)
      } else if constexpr (W2_H16) {
        memcpy(&bits, &wh, 2);
      } else {
        const B16 wb = __float2bfloat16_rn(wf);
        memcpy(&bits, &wb, 2);
      }
      dst2[w2Sw<C>(k, c)] = bits;
    }
    if (nf && ovf) atomicExch(ovf, 1u);
  }
#else
  (void)W1; (void)W2; (void)img; (void)sfW1; (void)I; (void)ovf;
#endif
}

// =================================================================================================
// KERNEL 1: C=128 Single-Pass Hybrid (BM=128, 8w, NC=32, NST=3, 49,152 B -> 2 CTAs/SM, W2=exact BF16)
// Register-trimmed for generous headroom below 128 regs across CUDA 12.8.1 / 13.0.88 / 13.2.78!
// =================================================================================================
__global__ void __launch_bounds__(256, 2)
hybTrans128K(const P16* x, P16* dst,
             const float* lnScale, const float* lnOffset,
             const uint8_t* wimg, const uint32_t* sfW1,
             size_t rows, int I, unsigned* ovf) {
#if MX8HYB12_DEV
  constexpr int C = 128, NC = 32, WARPS = 8, NTH = 256, R = 128, NST = 3;
  constexpr int STG = 16384, OFF_W1A = 0, OFF_W1B = 4096, OFF_W2 = 8192;
  constexpr int XLD = 32, YLD = 32;
  static_assert((size_t)NST * STG == SMEM128_BYTES &&
                (size_t)WARPS * 16 * XLD * 4 + WARPS * 16 * 4 <= 2 * STG, "C128 smem");
  static_assert((size_t)WARPS * 16 * YLD * 4 <= SMEM128_BYTES, "C128 epilogue");

  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const uint32_t sb = su(sm);
  const int nch = I / NC;

  auto issue = [&](int j, int s) {
    const uint8_t* src = wimg + (size_t)j * STG;
    const uint32_t d = sb + (uint32_t)(s * STG);
#pragma unroll
    for (int p = 0; p < STG / (16 * NTH); ++p) {
      const int idx16 = tid + p * NTH;
      cp16(d + (uint32_t)(idx16 * 16), src + idx16 * 16);
    }
  };

  if (0 < nch) issue(0, 0);
  cpCommit();

  bool bad = false;
  uint32_t xa[4][4];
  uint32_t sfaX = 0x7F7F7F7Fu;
  uint32_t liveMask = 0u;
  {
    const size_t pRow0 = (size_t)blockIdx.x * R + (size_t)w * 16;
    if (pRow0 < rows) {
      liveMask = 4u | (((pRow0 + (size_t)g) < rows) ? 1u : 0u) |
                      (((pRow0 + (size_t)(g + 8)) < rows) ? 2u : 0u);
      uint32_t* Xw = reinterpret_cast<uint32_t*>(sm + STG) + w * 16 * XLD;
      uint32_t* sX = reinterpret_cast<uint32_t*>(sm + STG + WARPS * 16 * XLD * 4) + w * 16;
      float sc[4], of[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sc[i] = __ldg(lnScale + 4 * lane + i);
        of[i] = __ldg(lnOffset + 4 * lane + i);
      }
#pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        uint32_t q = 0u, code = 127u;
        const size_t gr = pRow0 + (size_t)r;
        if (gr < rows) {
          const uint2 raw = *reinterpret_cast<const uint2*>(x + gr * (size_t)C + 4 * lane);
          const float2 a0 = ldP2(raw.x);
          const float2 a1 = ldP2(raw.y);
          bad |= !(isfinite(a0.x) && isfinite(a0.y) && isfinite(a1.x) && isfinite(a1.y));
          float s = (a0.x + a0.y) + (a1.x + a1.y);
#pragma unroll
          for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / 128.f);
          const float d0 = a0.x - mean, d1 = a0.y - mean, d2 = a1.x - mean, d3 = a1.y - mean;
          float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
          for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
          bad |= !(isfinite(s) && isfinite(var));
          const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
          const float y0 = fmaf(d0 * rstd, sc[0], of[0]);
          const float y1 = fmaf(d1 * rstd, sc[1], of[1]);
          const float y2 = fmaf(d2 * rstd, sc[2], of[2]);
          const float y3 = fmaf(d3 * rstd, sc[3], of[3]);
          // overflow/NaN: elementwise !isfinite strictly BEFORE fmaxf reduction!
          bad |= !(isfinite(y0) && isfinite(y1) && isfinite(y2) && isfinite(y3));
          float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
          code = ue8m0Of(m);
          const float inv = ue8m0Inv(code);
          q = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
        }
        Xw[r * XLD + (lane ^ ((r & 7) << 2))] = q;
        const uint32_t c0 = __shfl_sync(~0u, code, 0),  c1 = __shfl_sync(~0u, code, 8);
        const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
        if (lane == 0) sX[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
      }
      __syncwarp();
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        xa[kt][0] = Xw[g * XLD + ((8 * kt + t) ^ (g << 2))];
        xa[kt][1] = Xw[(g + 8) * XLD + ((8 * kt + t) ^ (g << 2))];
        xa[kt][2] = Xw[g * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
        xa[kt][3] = Xw[(g + 8) * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
      }
      sfaX = sX[((lane & 1) << 3) + g];
    }
  }

  cpWait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 1; s < NST; ++s) {
    if (s < nch) issue(s, s);
    cpCommit();
  }

  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  int stg = 0;
  for (int j = 0; j < nch; ++j) {
    if (j > 0) {
      cpWait<NST - 2>();
      __syncthreads();
      if (j + NST - 1 < nch) issue(j + NST - 1, stg == 0 ? 2 : stg - 1);
      cpCommit();
    }
    const int curStg = stg;
    stg = (stg == 2) ? 0 : (stg + 1);
    if ((liveMask & 4u) == 0u) continue;
    const uint32_t S = sb + (uint32_t)(curStg * STG);
    const uint32_t w1Base = S + (uint32_t)sw64W1<NC>(lane & 7, (lane >> 3) * 16);
    const int kl = lane & 15, cl = (lane >> 4) * 8;

#pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
      uint32_t pa[4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int nt = ht * 2 + sub;
        float ha[4] = {0.f, 0.f, 0.f, 0.f};
        {
          const uint32_t wa = __ldg(sfW1 + (j * 2 + 0) * 32 + g * 4 + nt);
          uint32_t f[4];
          ldsm4(f, w1Base + (uint32_t)(OFF_W1A + nt * 512));
          mx8<0>(ha, xa[0], f[0], f[1], sfaX, wa);
          mx8<1>(ha, xa[1], f[2], f[3], sfaX, wa);
          ldsm4(f, w1Base + (uint32_t)(OFF_W1A + 2048 + nt * 512));
          mx8<2>(ha, xa[2], f[0], f[1], sfaX, wa);
          mx8<3>(ha, xa[3], f[2], f[3], sfaX, wa);
        }
        float hb[4] = {0.f, 0.f, 0.f, 0.f};
        {
          const uint32_t wb = __ldg(sfW1 + (j * 2 + 1) * 32 + g * 4 + nt);
          uint32_t f[4];
          ldsm4(f, w1Base + (uint32_t)(OFF_W1B + nt * 512));
          mx8<0>(hb, xa[0], f[0], f[1], sfaX, wb);
          mx8<1>(hb, xa[1], f[2], f[3], sfaX, wb);
          ldsm4(f, w1Base + (uint32_t)(OFF_W1B + 2048 + nt * 512));
          mx8<2>(hb, xa[2], f[0], f[1], sfaX, wb);
          mx8<3>(hb, xa[3], f[2], f[3], sfaX, wb);
        }

        const float v0 = siluT(ha[0]) * hb[0], v1 = siluT(ha[1]) * hb[1];
        const float v2 = siluT(ha[2]) * hb[2], v3 = siluT(ha[3]) * hb[3];
        if (liveMask & 1u) bad |= !(isfinite(v0) && isfinite(v1));
        if (liveMask & 2u) bad |= !(isfinite(v2) && isfinite(v3));
        pa[2 * sub + 0] = packBf2(v0, v1);
        pa[2 * sub + 1] = packBf2(v2, v3);
        if (liveMask & 1u) bad |= bf2Bad(pa[2 * sub + 0]);
        if (liveMask & 2u) bad |= bf2Bad(pa[2 * sub + 1]);
        __syncwarp();
      }

      const uint32_t w2S = S + (uint32_t)OFF_W2;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        uint32_t vb[4];
        ldsm4t(vb, w2S + (uint32_t)(2 * w2Sw<C>(ht * 16 + kl, q * 16 + cl)));
        mmaBf16(acc[2 * q],     pa, vb[0], vb[1]);
        mmaBf16(acc[2 * q + 1], pa, vb[2], vb[3]);
      }
      __syncwarp();
    }
  }

  cpWait<0>();
  __syncthreads();
  if ((liveMask & 4u) == 0u) return;

  // ---- Zero-bank-conflict epilogue (supports dst == x and dst != x, BF16 & FP16 pair!) ----
  uint32_t blkId;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(blkId));
  const int wE = (int)(threadIdx.x >> 5), tE = (int)(threadIdx.x & 3);
  const size_t epRow0 = (size_t)blkId * R + (size_t)wE * 16;
  float* Ys = reinterpret_cast<float*>(sm) + wE * 16 * YLD;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * tE) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + g * YLD + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * YLD + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const size_t gr = epRow0 + (size_t)rl;
      if (gr < rows) {
        const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
        uint2* dp = reinterpret_cast<uint2*>(dst + gr * (size_t)C + q * 32 + cl4);
        const uint2 cur = *dp;
        const float2 f0 = ldP2(cur.x), f1 = ldP2(cur.y);
        const float o0 = f0.x + a4.x, o1 = f0.y + a4.y, o2 = f1.x + a4.z, o3 = f1.y + a4.w;
        bad |= !(isfinite(o0) && isfinite(o1) && isfinite(o2) && isfinite(o3));
        const uint32_t p0 = packP2(o0, o1), p1 = packP2(o2, o3);
        // test post-cast 16-bit exponent bits (catches finite FP32 rounding to BF16/FP16 +-Inf!)
        bad |= p2Bad(p0) || p2Bad(p1);
        *dp = make_uint2(p0, p1);
      }
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)wimg; (void)sfW1; (void)rows; (void)I; (void)ovf;
#endif
}

// =================================================================================================
// KERNEL 2: C=256 Single-Pass Hybrid V2 (BM=64, 4x2=8w, NC=16, NST=3, 43,520 B -> 2 CTAs/SM = 16w/SM!)
// Register-trimmed for generous headroom below 128 regs across CUDA 12.8.1 / 13.0.88 / 13.2.78!
// =================================================================================================
template <bool W2_H16>
__global__ void __launch_bounds__(256, 2)
hybTrans256V2K(const P16* x, P16* dst,
               const float* lnScale, const float* lnOffset,
               const uint8_t* wimg, const uint2* sfW1,
               size_t rows, int I, unsigned* ovf) {
#if MX8HYB12_DEV
  constexpr int C = 256, BM = 64, NW = 8, NTH = 256, NC = 16, NST = 3, SLOT = 8192, W1_HALF = 4096;
  constexpr int RING_BYTES = NST * SLOT;  // 24,576
  constexpr int SX_BYTES = BM * 256;      // 16,384
  constexpr int SH_BYTES = BM * 32;       //  2,048
  static_assert((size_t)(RING_BYTES + SX_BYTES + SH_BYTES + BM * 8) == SMEM256_BYTES &&
                SMEM256_BYTES <= 49152, "V2 smem");

  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const uint32_t sb = su(sm);
  const int nch = I / NC;
  const int totalSlots = 2 * nch;

  auto issueSlot = [&](int slotIdx, int s) {
    const uint8_t* src = wimg + (size_t)slotIdx * SLOT;
    const uint32_t d = sb + (uint32_t)(s * SLOT);
#pragma unroll
    for (int p = 0; p < SLOT / (16 * NTH); ++p) {
      const int idx16 = tid + p * NTH;
      cp16(d + (uint32_t)(idx16 * 16), src + idx16 * 16);
    }
  };

#pragma unroll
  for (int s = 0; s < NST - 1; ++s) {
    if (s < totalSlots) issueSlot(s, s);
    cpCommit();
  }

  // ---- Prologue: Exact 2-Pass FP32 LN + pre-rsqrtf & pre-fmaxf !isfinite -> sX [4][64][64] ----
  bool bad = false;
  {
    uint8_t* sX = sm + RING_BYTES;
    uint2* sSfX = reinterpret_cast<uint2*>(sm + RING_BYTES + SX_BYTES + SH_BYTES);
    const size_t blockRow0 = (size_t)blockIdx.x * BM;
    float sc[8], of[8];
    {
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(lnScale + lane * 8));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(lnScale + lane * 8 + 4));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4));
      sc[0] = s0.x; sc[1] = s0.y; sc[2] = s0.z; sc[3] = s0.w;
      sc[4] = s1.x; sc[5] = s1.y; sc[6] = s1.z; sc[7] = s1.w;
      of[0] = o0.x; of[1] = o0.y; of[2] = o0.z; of[3] = o0.w;
      of[4] = o1.x; of[5] = o1.y; of[6] = o1.z; of[7] = o1.w;
    }
    const int kc = lane >> 3, sub8 = lane & 7, ch16 = sub8 >> 1;
#pragma unroll 1
    for (int r = 0; r < BM / NW; ++r) {
      const int rl = warp * (BM / NW) + r;
      const size_t gr = blockRow0 + (size_t)rl;
      const bool liveRow = gr < rows;
      float v[8];
      float sum = 0.f;
      if (liveRow) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + gr * (size_t)C + lane * 8);
        const float2 f0 = ldP2(raw.x), f1 = ldP2(raw.y), f2 = ldP2(raw.z), f3 = ldP2(raw.w);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        bad |= !(isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]) &&
                 isfinite(v[4]) && isfinite(v[5]) && isfinite(v[6]) && isfinite(v[7]));
        sum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 256.f);
      float var = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float d = v[i] - mean;
          var = fmaf(d, d, var);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      if (liveRow) bad |= !(isfinite(sum) && isfinite(var));
      const float rstd = rsqrtf(var * (1.f / 256.f) + 1e-5f);

      float y[8];
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          y[i] = fmaf((v[i] - mean) * rstd, sc[i], of[i]);
          bad |= !isfinite(y[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = 0.f;
      }
      // overflow/NaN: fmaxf strictly AFTER elementwise !isfinite above
      float m = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
      }
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      const uint32_t code = liveRow ? ue8m0Of(m) : 127u;
      const float inv = ue8m0Inv(code);
      const uint32_t qlo = liveRow ? e4x4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv) : 0u;
      const uint32_t qhi = liveRow ? e4x4(y[4] * inv, y[5] * inv, y[6] * inv, y[7] * inv) : 0u;
      const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
      *reinterpret_cast<uint2*>(sX + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);

      const uint32_t c0 = __shfl_sync(~0u, code, 0),  c1 = __shfl_sync(~0u, code, 4);
      const uint32_t c2 = __shfl_sync(~0u, code, 8),  c3 = __shfl_sync(~0u, code, 12);
      const uint32_t c4 = __shfl_sync(~0u, code, 16), c5 = __shfl_sync(~0u, code, 20);
      const uint32_t c6 = __shfl_sync(~0u, code, 24), c7 = __shfl_sync(~0u, code, 28);
      if (lane == 0) {
        sSfX[rl] = make_uint2(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24),
                              c4 | (c5 << 8) | (c6 << 16) | (c7 << 24));
      }
    }
  }
  __syncthreads();

  using AccT = std::conditional_t<W2_H16, uint32_t, float>;
  constexpr int ACC_W = W2_H16 ? 2 : 4;
  AccT acc[16][ACC_W];
#pragma unroll
  for (int i = 0; i < 16; ++i)
#pragma unroll
    for (int k = 0; k < ACC_W; ++k) acc[i][k] = (AccT)0;

  const bool warpLive = ((size_t)blockIdx.x * BM + (size_t)wm * 16) < rows;
  const uint32_t liveMask =
      ((((size_t)blockIdx.x * BM + (size_t)wm * 16 + (size_t)g) < rows) ? 1u : 0u) |
      ((((size_t)blockIdx.x * BM + (size_t)wm * 16 + (size_t)(g + 8)) < rows) ? 2u : 0u);
  const uint2 sfaX = warpLive
      ? reinterpret_cast<const uint2*>(sm + RING_BYTES + SX_BYTES + SH_BYTES)[wm * 16 + g + ((lane & 1) << 3)]
      : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
  const int aRow = wm * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t aOff0 = (uint32_t)(aRow * 64 + ((((lane >> 4)) ^ ((aRow >> 1) & 3)) << 4));
  const uint32_t aOff1 = (uint32_t)(aRow * 64 + (((2 + (lane >> 4)) ^ ((aRow >> 1) & 3)) << 4));
  const uint32_t w1Lane = (uint32_t)sw64W1<NC>(lane & 7, (lane >> 3) * 16);
  const int kl = lane & 15, cl = (lane >> 4) * 8;

  int slotIdx = 0;
  auto acquireSlot = [&]() -> int {
    cpWait<NST - 2>();
    __syncthreads();
    if (slotIdx + NST - 1 < totalSlots) issueSlot(slotIdx + NST - 1, (slotIdx + NST - 1) % NST);
    cpCommit();
    return slotIdx % NST;
  };

  for (int j = 0; j < nch; ++j) {
    // ---- Slot 2*j: W1 (each warp in pair computes 8 of the 16 cols; reuse f[4] -> <=120 regs!) ----
    const int s1 = acquireSlot();
    ++slotIdx;
    if (warpLive) {
      const uint32_t w1S = sb + (uint32_t)(s1 * SLOT) + w1Lane;
      const uint2* sfBase = sfW1 + (j * 2) * NC + g * 2 + wn;
      const uint2 wa = __ldg(sfBase);
      const uint2 wb = __ldg(sfBase + NC);
      float ha[4] = {0.f, 0.f, 0.f, 0.f}, hb[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        uint32_t xr0[4], xr1[4], fa[4], fb[4];
        const uint32_t xBase = sb + (uint32_t)(RING_BYTES + kc * BM * 64);
        ldsm4(xr0, xBase + aOff0);
        ldsm4(xr1, xBase + aOff1);
        const uint32_t kcW = (uint32_t)(kc * NC * 64 + wn * 512);
        ldsm4(fa, w1S + kcW);
        ldsm4(fb, w1S + (uint32_t)W1_HALF + kcW);
        const uint32_t sfA  = (kc < 2) ? sfaX.x : sfaX.y;
        const uint32_t sfWa = (kc < 2) ? wa.x   : wa.y;
        const uint32_t sfWb = (kc < 2) ? wb.x   : wb.y;
        if ((kc & 1) == 0) {
          mx8<0>(ha, xr0, fa[0], fa[1], sfA, sfWa); mx8<1>(ha, xr1, fa[2], fa[3], sfA, sfWa);
          mx8<0>(hb, xr0, fb[0], fb[1], sfA, sfWb); mx8<1>(hb, xr1, fb[2], fb[3], sfA, sfWb);
        } else {
          mx8<2>(ha, xr0, fa[0], fa[1], sfA, sfWa); mx8<3>(ha, xr1, fa[2], fa[3], sfA, sfWa);
          mx8<2>(hb, xr0, fb[0], fb[1], sfA, sfWb); mx8<3>(hb, xr1, fb[2], fb[3], sfA, sfWb);
        }
      }
      const float v0 = siluT(ha[0]) * hb[0], v1 = siluT(ha[1]) * hb[1];
      const float v2 = siluT(ha[2]) * hb[2], v3 = siluT(ha[3]) * hb[3];
      if (liveMask & 1u) bad |= !(isfinite(v0) && isfinite(v1));
      if (liveMask & 2u) bad |= !(isfinite(v2) && isfinite(v3));
      uint32_t pLo, pHi;
      if constexpr (W2_H16) {
        pLo = packH2(v0 * 0.125f, v1 * 0.125f);
        pHi = packH2(v2 * 0.125f, v3 * 0.125f);
        if (liveMask & 1u) bad |= h2Bad(pLo);
        if (liveMask & 2u) bad |= h2Bad(pHi);
      } else {
        pLo = packBf2(v0, v1);
        pHi = packBf2(v2, v3);
        if (liveMask & 1u) bad |= bf2Bad(pLo);
        if (liveMask & 2u) bad |= bf2Bad(pHi);
      }
      uint8_t* sH = sm + RING_BYTES + SX_BYTES;
      *reinterpret_cast<uint32_t*>(sH + swH16(wm * 16 + g,     wn * 8 + 2 * t)) = pLo;
      *reinterpret_cast<uint32_t*>(sH + swH16(wm * 16 + g + 8, wn * 8 + 2 * t)) = pHi;
    }

    // ---- Slot 2*j + 1: W2 (acquireSlot runs __syncthreads() -> sH visible across warp pair!) ----
    const int s2 = acquireSlot();
    ++slotIdx;
    if (warpLive) {
      uint32_t pa[4];
      ldsm4(pa, sb + (uint32_t)(RING_BYTES + SX_BYTES + swH16(aRow, (lane >> 4) * 8)));
      const uint32_t w2S = sb + (uint32_t)(s2 * SLOT);
      const int colBase = wn * 128;
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2S + (uint32_t)(2 * w2Sw<C>(kl, colBase + cl)));
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int cur = q & 1;
        if (q + 1 < 8)
          ldsm4t(vb[cur ^ 1], w2S + (uint32_t)(2 * w2Sw<C>(kl, colBase + (q + 1) * 16 + cl)));
        if constexpr (W2_H16) {
          mmaF16h(acc[2 * q],     pa, vb[cur][0], vb[cur][1]);
          mmaF16h(acc[2 * q + 1], pa, vb[cur][2], vb[cur][3]);
        } else {
          mmaBf16(acc[2 * q],     pa, vb[cur][0], vb[cur][1]);
          mmaBf16(acc[2 * q + 1], pa, vb[cur][2], vb[cur][3]);
        }
      }
    }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;

  // ---- Zero-bank-conflict epilogue (supports dst == x and dst != x, BF16 & FP16 pair!) ----
  const size_t epRow0 = (size_t)blockIdx.x * BM + (size_t)wm * 16;
  const int colStart = wn * 128;
  if constexpr (W2_H16) {
    uint8_t* ws = sm + (size_t)warp * 1024;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int off = ((e8 ^ ((g >> 1) & 3)) << 4) + t * 4;
        *reinterpret_cast<uint32_t*>(ws + g * 64 + off)       = acc[q * 4 + e8][0];
        *reinterpret_cast<uint32_t*>(ws + (g + 8) * 64 + off) = acc[q * 4 + e8][1];
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3);
        const int cl8 = (lane & 7) >> 1;
        const int half8 = lane & 1;
        const int swOff = ((cl8 ^ ((rl >> 1) & 3)) << 4) + half8 * 8;
        const size_t gr = epRow0 + (size_t)rl;
        if (gr < rows) {
          const uint2 hv = *reinterpret_cast<const uint2*>(ws + rl * 64 + swOff);
          if (h2Bad(hv.x) || h2Bad(hv.y)) {
            bad = true;
            continue;
          }
          const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
          const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
          uint2* dp = reinterpret_cast<uint2*>(dst + gr * (size_t)C + colStart + q * 32 + (lane & 7) * 4);
          const uint2 cur = *dp;
          const float2 f0 = ldP2(cur.x), f1 = ldP2(cur.y);
          const float o0 = fmaf(h0.x, 8.f, f0.x), o1 = fmaf(h0.y, 8.f, f0.y);
          const float o2 = fmaf(h1.x, 8.f, f1.x), o3 = fmaf(h1.y, 8.f, f1.y);
          bad |= !(isfinite(o0) && isfinite(o1) && isfinite(o2) && isfinite(o3));
          const uint32_t p0 = packP2(o0, o1), p1 = packP2(o2, o3);
          // test post-cast 16-bit exponent bits (catches finite FP32 rounding to BF16/FP16 +-Inf!)
          bad |= p2Bad(p0) || p2Bad(p1);
          *dp = make_uint2(p0, p1);
        }
      }
      __syncwarp();
    }
  } else {
    float* Ys = reinterpret_cast<float*>(sm) + warp * 16 * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t gr = epRow0 + (size_t)rl;
        if (gr < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + gr * (size_t)C + colStart + q * 32 + cl4);
          const uint2 cur = *dp;
          const float2 f0 = ldP2(cur.x), f1 = ldP2(cur.y);
          const float o0 = f0.x + a4.x, o1 = f0.y + a4.y, o2 = f1.x + a4.z, o3 = f1.y + a4.w;
          bad |= !(isfinite(o0) && isfinite(o1) && isfinite(o2) && isfinite(o3));
          const uint32_t p0 = packP2(o0, o1), p1 = packP2(o2, o3);
          // test post-cast 16-bit exponent bits (catches finite FP32 rounding to BF16/FP16 +-Inf!)
          bad |= p2Bad(p0) || p2Bad(p1);
          *dp = make_uint2(p0, p1);
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)wimg; (void)sfW1; (void)rows; (void)I; (void)ovf;
#endif
}

// =================================================================================================
// Public TU entrypoints
// =================================================================================================
bool ready() {
  cudaFuncAttributes p{}, a{}, b{}, c{};
  if (cudaFuncGetAttributes(&p, mx8hyb12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncGetAttributes(&a, hybTrans128K) != cudaSuccess ||
      cudaFuncGetAttributes(&b, hybTrans256V2K<false>) != cudaSuccess ||
      cudaFuncGetAttributes(&c, hybTrans256V2K<true>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(hybTrans128K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM128_BYTES) != cudaSuccess ||
      cudaFuncSetAttribute(hybTrans256V2K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM256_BYTES) != cudaSuccess ||
      cudaFuncSetAttribute(hybTrans256V2K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM256_BYTES) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packWeights128(const half* W1, const half* W2, uint8_t* img, uint32_t* sfW1,
                    int I, unsigned* ovf, cudaStream_t stream) {
  if (!W1 || !W2 || !img || !sfW1 || I <= 0 || (I % NC128) != 0) return;
  const int n = (I / NC128) * 96;
  packHyb128K<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(W1, W2, img, sfW1, I, ovf);
}

void packWeights256(bool w2H16, const half* W1, const half* W2, uint8_t* img, uint2* sfW1,
                    int I, unsigned* ovf, cudaStream_t stream) {
  if (!W1 || !W2 || !img || !sfW1 || I <= 0 || (I % NC256) != 0) return;
  const int n = (I / NC256) * (3 * NC256);
  const unsigned grid = (unsigned)((n + 255) / 256);
  if (w2H16) packHyb256K<true> <<<grid, 256, 0, stream>>>(W1, W2, img, sfW1, I, ovf);
  else       packHyb256K<false><<<grid, 256, 0, stream>>>(W1, W2, img, sfW1, I, ovf);
}

void launch128(const void* x, void* dst, const float* lnScale, const float* lnOffset,
               const uint8_t* wimg, const uint32_t* sfW1,
               size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  if (!x || !dst || !lnScale || !lnOffset || !wimg || !sfW1 || rows == 0 || I <= 0 || (I % NC128) != 0 ||
      (((uintptr_t)x | (uintptr_t)dst | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15) != 0)
    return;
  const unsigned grid = (unsigned)((rows + 127) / 128);
  hybTrans128K<<<grid, 256, SMEM128_BYTES, stream>>>(
      reinterpret_cast<const P16*>(x), reinterpret_cast<P16*>(dst),
      lnScale, lnOffset, wimg, sfW1, rows, I, ovf);
}

void launch256(bool w2H16, const void* x, void* dst, const float* lnScale, const float* lnOffset,
               const uint8_t* wimg, const uint2* sfW1,
               size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  if (!x || !dst || !lnScale || !lnOffset || !wimg || !sfW1 || rows == 0 || I <= 0 || (I % NC256) != 0 ||
      (((uintptr_t)x | (uintptr_t)dst | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15) != 0)
    return;
  const unsigned grid = (unsigned)((rows + 63) / 64);
  if (w2H16)
    hybTrans256V2K<true><<<grid, 256, SMEM256_BYTES, stream>>>(
        reinterpret_cast<const P16*>(x), reinterpret_cast<P16*>(dst),
        lnScale, lnOffset, wimg, sfW1, rows, I, ovf);
  else
    hybTrans256V2K<false><<<grid, 256, SMEM256_BYTES, stream>>>(
        reinterpret_cast<const P16*>(x), reinterpret_cast<P16*>(dst),
        lnScale, lnOffset, wimg, sfW1, rows, I, ovf);
}

}  // namespace mx8hyb12
#endif

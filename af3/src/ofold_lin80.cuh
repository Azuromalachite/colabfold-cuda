// ofold_lin80.cuh - Ampere+ (sm_80+) Dense Linear Crusher & INT8 IMMA Engine for OFold (--model=ofold).
//
// Five independent compile-time flags (LF_OFOLD_LIN80 on by default, the others off; zero env-var lookups):
//   1. -DLF_OFOLD_LIN80=1         : 16-bit Dense Linear (cublasLt s16816,
//                                   FP16 OPM/PWA, 2x/4x weight concat, folded AdaLN, batched diffusion gates).
//   2. -DLF_OFOLD_LIN80_I8=1      : Native sm_80 INT8 IMMA Engine V1 (per-channel weight cache, dynamic per-row
//                                   quantizer, fused mma.sync.m16n8k32 IMMA GEMM, cublasLt INT8 fallback).
//   3. -DLF_OFOLD_LIN80_I8_V2=1   : Wave-3 1-pass register-cached quantizer + 4-warp INT8 IMMA V2 + gemmPreQuantI8.
//   4. -DLF_OFOLD_LIN80_I8_V3=1   : Wave-4 8-warp double-occupancy INT8 IMMA V3 (fi64Fast, half-warp K=128 quantizer).
//   5. -DLF_OFOLD_TRIMULT80_I8=1  : Wave-4 BF16-safe sm_80 INT8 IMMA TriangleMultiplication contraction
//                                   (post-FP16 bit-exact abs-max triGatePerm8I8 + BF16 intermediate u).
//
// With LF_OFOLD_LIN80, set LF_OFOLD_LIN80_ROUTER=1 to also try the
// three-term TF32 approximation for router logits (off by default).
//
// Portability & Hygiene:
//   - All sm_80 PTX guarded by __CUDA_ARCH__ >= 800 + runtime cudaFuncGetAttributes ptxVersion >= 80 probe.
//   - CUDA 12.8 cudafe++ clean: explicit primitive/CUDA types in every <<<...>>> and cudaFuncGetAttributes.
//   - Zero env-var lookups, no process-exit calls, capture-safe lazy caching (populated on eager warmup pass), FORGET_HOOKS cleanup.
#pragma once

#ifndef LF_OFOLD_LIN80
#define LF_OFOLD_LIN80 1
#endif
#ifndef LF_OFOLD_LIN80_ROUTER
#define LF_OFOLD_LIN80_ROUTER 0
#endif
#ifndef LF_OFOLD_LIN80_I8
#define LF_OFOLD_LIN80_I8 0
#endif
#ifndef LF_OFOLD_LIN80_I8_V2
#define LF_OFOLD_LIN80_I8_V2 0
#endif
#ifndef LF_OFOLD_LIN80_I8_V3
#define LF_OFOLD_LIN80_I8_V3 0
#endif
#ifndef LF_OFOLD_TRIMULT80_I8
#define LF_OFOLD_TRIMULT80_I8 0
#endif
// Wave-8 Move-37: branchless bent-function RHad64 (0x8777788878887888ULL) on all K % 64 == 0 INT8 linears (0 off, 1 on).
#ifndef LF_OFOLD_RHAD64_I8
#define LF_OFOLD_RHAD64_I8 0
#endif

#if LF_OFOLD_LIN80 || LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_TRIMULT80_I8 || LF_OFOLD_RUNTIME_FP8

#define OL80_HAS_I8_V3 (LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_RUNTIME_FP8)
#define OL80_HAS_I8 (LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || OL80_HAS_I8_V3)
#define OL80_HAS_RHAD64 (LF_OFOLD_RHAD64_I8 || LF_OFOLD_RUNTIME_FP8)

#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <utility>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>

namespace ofo {
namespace lin80 {

#define OL80_DEV __device__ __forceinline__

OL80_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OL80_DEV int sw64(int row, int c16) { return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4); }
OL80_DEV float sigmF(float x) { return 1.f / (1.f + expf(-x)); }
OL80_DEV float sigmFast(float x) { return __frcp_rn(1.f + __expf(-x)); }
// Exact zero-I2F int32->float conversion for |n| <= 4,194,304 (100% bit-exact for int8*int8 K <= 256).
OL80_DEV float fi64Fast(int n) { return __uint_as_float(0x4B400000u + (uint32_t)n) - 12582912.f; }
OL80_DEV float siluF(float x) { return x / (1.f + expf(-x)); }
OL80_DEV float ldf1(float v) { return v; }
OL80_DEV float ldf1(half v) { return __half2float(v); }
OL80_DEV float ldf1(__nv_bfloat16 v) { return __bfloat162float(v); }
OL80_DEV uint32_t packH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
OL80_DEV uint32_t q4s8(float a, float b, float c, float d, float s) {
  int i0 = max(-127, min(127, __float2int_rn(a * s)));
  int i1 = max(-127, min(127, __float2int_rn(b * s)));
  int i2 = max(-127, min(127, __float2int_rn(c * s)));
  int i3 = max(-127, min(127, __float2int_rn(d * s)));
  return (uint32_t)(i0 & 0xff) | ((uint32_t)(i1 & 0xff) << 8) |
         ((uint32_t)(i2 & 0xff) << 16) | ((uint32_t)(i3 & 0xff) << 24);
}
OL80_DEV uint32_t q4s8Fast(float a, float b, float c, float d, float s) {
  auto rb = [](float v) -> uint32_t { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}
OL80_DEV uint32_t q4s8Perm(float a, float b, float c, float d, float s) {
  const uint32_t b0 = __float_as_uint(a * s + 12582912.f);
  const uint32_t b1 = __float_as_uint(b * s + 12582912.f);
  const uint32_t b2 = __float_as_uint(c * s + 12582912.f);
  const uint32_t b3 = __float_as_uint(d * s + 12582912.f);
  const uint32_t p01 = __byte_perm(b0, b1, 0x0040);
  const uint32_t p23 = __byte_perm(b2, b3, 0x0040);
  return __byte_perm(p01, p23, 0x5410);
}
OL80_DEV uint32_t halfAbsMaxU16(uint4 v) {
  const uint32_t a0 = v.x & 0x7fff7fffu;
  const uint32_t a1 = v.y & 0x7fff7fffu;
  const uint32_t a2 = v.z & 0x7fff7fffu;
  const uint32_t a3 = v.w & 0x7fff7fffu;
  const uint32_t m0 = max(a0 & 0xffffu, a0 >> 16);
  const uint32_t m1 = max(a1 & 0xffffu, a1 >> 16);
  const uint32_t m2 = max(a2 & 0xffffu, a2 >> 16);
  const uint32_t m3 = max(a3 & 0xffffu, a3 >> 16);
  return max(max(m0, m1), max(m2, m3));
}
OL80_DEV uint2 quantHalf8Perm(uint4 v, float qSc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
  uint2 q;
  q.x = q4s8Perm(f0.x, f0.y, f1.x, f1.y, qSc);
  q.y = q4s8Perm(f2.x, f2.y, f3.x, f3.y, qSc);
  return q;
}
#if OL80_HAS_RHAD64
static constexpr uint64_t kRHad64MaskLin = 0x8777788878887888ULL;
OL80_DEV void rhad64_16x4(float& v0, float& v1, float& v2, float& v3, int sl16, unsigned mask16) {
  const uint32_t m4 = (uint32_t)((kRHad64MaskLin >> (sl16 * 4)) & 0xfu);
  v0 = __uint_as_float(__float_as_uint(v0) ^ ((m4 & 1u) << 31)) * 0.125f;
  v1 = __uint_as_float(__float_as_uint(v1) ^ ((m4 & 2u) << 30)) * 0.125f;
  v2 = __uint_as_float(__float_as_uint(v2) ^ ((m4 & 4u) << 29)) * 0.125f;
  v3 = __uint_as_float(__float_as_uint(v3) ^ ((m4 & 8u) << 28)) * 0.125f;
  float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
  v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
#pragma unroll
  for (int off = 1; off <= 8; off <<= 1) {
    const float p0 = __shfl_xor_sync(mask16, v0, off, 16);
    const float p1 = __shfl_xor_sync(mask16, v1, off, 16);
    const float p2 = __shfl_xor_sync(mask16, v2, off, 16);
    const float p3 = __shfl_xor_sync(mask16, v3, off, 16);
    const bool neg = (sl16 & off) != 0;
    v0 = neg ? (p0 - v0) : (p0 + v0);
    v1 = neg ? (p1 - v1) : (p1 + v1);
    v2 = neg ? (p2 - v2) : (p2 + v2);
    v3 = neg ? (p3 - v3) : (p3 + v3);
  }
}
OL80_DEV void rhad64_8x8(float (&v)[8], int sl8, unsigned mask8) {
  const uint32_t m8 = (uint32_t)((kRHad64MaskLin >> (sl8 * 8)) & 0xffu);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = __uint_as_float(__float_as_uint(v[i]) ^ (((m8 >> i) & 1u) << 31)) * 0.125f;
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
  v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
#pragma unroll
  for (int off = 1; off <= 4; off <<= 1) {
    const bool neg = (sl8 & off) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float peer = __shfl_xor_sync(mask8, v[i], off, 8);
      v[i] = neg ? (peer - v[i]) : (peer + v[i]);
    }
  }
}
#endif
// Adaptive L2 tile mapping: keep bn inner (GM=1) for gridN <= 4 (N <= 512) so all N-tiles share X in L2;
// group GM=8 M-tiles across N for gridN > 4 (N >= 1024) so both X and W stay L2-resident.
OL80_DEV void tileCoords80(int rows, int N, int BM, int BN, int& m0, int& n0) {
  const int gridN = (N + BN - 1) / BN;
  if (gridN <= 4) {
    m0 = (int)blockIdx.y * BM;
    n0 = (int)blockIdx.x * BN;
    return;
  }
  const int gridM = (rows + BM - 1) / BM;
  const int lin = (int)blockIdx.y * gridN + (int)blockIdx.x;
  constexpr int GM = 8;
  const int groupSize = GM * gridN;
  const int gId = lin / groupSize;
  const int firstM = gId * GM;
  const int curGM = min(GM, gridM - firstM);
  const int rem = lin - gId * groupSize;
  m0 = (firstM + (rem % curGM)) * BM;
  n0 = (rem / curGM) * BN;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
OL80_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
OL80_DEV void cp16_sz(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
OL80_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> OL80_DEV void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
OL80_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
OL80_DEV void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
OL80_DEV uint32_t f2tf32(float v) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}
OL80_DEV void splitTf32(float v, uint32_t& hi, uint32_t& lo) {
  hi = f2tf32(v);
  lo = f2tf32(v - __uint_as_float(hi));
}
OL80_DEV void mmaTf32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
OL80_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
OL80_DEV void cp16_sz(uint32_t, const void*, int) { __trap(); }
OL80_DEV void cp_commit() {}
template <int N> OL80_DEV void cp_wait() {}
OL80_DEV void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
OL80_DEV void mmaS8(int (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0; __trap(); }
OL80_DEV uint32_t f2tf32(float) { return 0u; }
OL80_DEV void splitTf32(float, uint32_t& hi, uint32_t& lo) { hi = lo = 0u; }
OL80_DEV void mmaTf32(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// ---------------------------------------------------------------- 1. Three-term TF32-split Router GEMM (sm_80+)
// Computes Y[rows, 64] = X[rows, C] * W[64, C]^T with ~22-bit mantissa accuracy (relRMS ~2e-7 vs FP32 pedantic)
// via 3-term mma.sync.m16n8k8.tf32: (a_hi * b_hi) + (a_hi * b_lo) + (a_lo * b_hi).
// Omitting a_lo * b_lo can change the order of near-tied router scores.
template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32, 4)
routerGemm80K(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
              int rows, int C, int N) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 16;
  constexpr int LDS = BK + 4;  // 20 floats = 80B -> bank-conflict-free across 8 rows
  constexpr int ST = 3;
  constexpr int NTHR = WM * WN * 32;
  constexpr int WARP_M = BM / WM;
  constexpr int WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0, "router tile multiples");

  __shared__ __align__(16) float sA[ST][BM][LDS];
  __shared__ __align__(16) float sB[ST][BN][LDS];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  const int kc = C >> 4;  // C / 16

  auto stage = [&](int st, int kTile) {
    const int kOff = kTile * BK;
    constexpr int A_CHUNKS = BM * (BK / 4);
#pragma unroll
    for (int idx = tid; idx < A_CHUNKS; idx += NTHR) {
      const int r = idx >> 2;
      const int c4 = (idx & 3) << 2;
      const int gr = m0 + r;
      cp16(su32(&sA[st][r][c4]), X + (size_t)(gr < rows ? gr : 0) * (size_t)C + (kOff + c4), gr < rows);
    }
    constexpr int B_CHUNKS = BN * (BK / 4);
#pragma unroll
    for (int idx = tid; idx < B_CHUNKS; idx += NTHR) {
      const int r = idx >> 2;
      const int c4 = (idx & 3) << 2;
      const int gn = n0 + r;
      cp16(su32(&sB[st][r][c4]), W + (size_t)(gn < N ? gn : 0) * (size_t)C + (kOff + c4), gn < N);
    }
    cp_commit();
  };

  float acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) stage(s, s); else cp_commit(); }
  int cur = 0, wr = ST - 1;
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) stage(wr, k + ST - 1);
    else cp_commit();
    wr = (wr + 1 == ST) ? 0 : (wr + 1);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int kBase = kh * 8;
      uint32_t ah[MI][4], al[MI][4];
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int r0 = wm * WARP_M + i * 16 + g;
        splitTf32(sA[cur][r0][kBase + tig], ah[i][0], al[i][0]);
        splitTf32(sA[cur][r0 + 8][kBase + tig], ah[i][1], al[i][1]);
        splitTf32(sA[cur][r0][kBase + tig + 4], ah[i][2], al[i][2]);
        splitTf32(sA[cur][r0 + 8][kBase + tig + 4], ah[i][3], al[i][3]);
      }
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int nr = wn * WARP_N + j * 8 + g;
        uint32_t bh0, bl0, bh1, bl1;
        splitTf32(sB[cur][nr][kBase + tig], bh0, bl0);
        splitTf32(sB[cur][nr][kBase + tig + 4], bh1, bl1);
#pragma unroll
        for (int i = 0; i < MI; ++i) {
          mmaTf32(acc[i][j], ah[i], bh0, bh1);
          mmaTf32(acc[i][j], ah[i], bl0, bl1);
          mmaTf32(acc[i][j], al[i], bh0, bh1);
        }
      }
    }
    cur = (cur + 1 == ST) ? 0 : (cur + 1);
  }
  cp_wait<0>();

#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int r0 = m0 + wm * WARP_M + i * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int c0 = n0 + wn * WARP_N + j * 8 + tig * 2;
      if (c0 + 1 < N) {
        if (r0 < rows) *reinterpret_cast<float2*>(Y + (size_t)r0 * (size_t)N + c0) = make_float2(acc[i][j][0], acc[i][j][1]);
        if (r1 < rows) *reinterpret_cast<float2*>(Y + (size_t)r1 * (size_t)N + c0) = make_float2(acc[i][j][2], acc[i][j][3]);
      } else if (c0 < N) {
        if (r0 < rows) Y[(size_t)r0 * (size_t)N + c0] = acc[i][j][0];
        if (r1 < rows) Y[(size_t)r1 * (size_t)N + c0] = acc[i][j][2];
      }
    }
  }
#else
  (void)X; (void)W; (void)Y; (void)rows; (void)C; (void)N; __trap();
#endif
}
#else
;
#endif

// ---------------------------------------------------------------- 2. Fused Elementwise & Split/Gate Kernels
// Strided bias add on first C columns of [rows, ld] float buffer (for fused QKVg / Qg query bias).
__global__ void __launch_bounds__(256)
addBiasStridedVec4K(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C4, int ld4) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  float4* dst = reinterpret_cast<float4*>(y) + r * (size_t)ld4 + (size_t)c4;
  float4 yv = *dst;
  const float4 bv = reinterpret_cast<const float4*>(b)[c4];
  yv.x += bv.x; yv.y += bv.y; yv.z += bv.z; yv.w += bv.w;
  *dst = yv;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
addBiasStridedScalarK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C, int ld) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  y[r * (size_t)ld + (size_t)c] += b[c];
}
#else
;
#endif

inline void addBiasStrided(float* y, const float* b, size_t rows, int C, int ld) {
  if (!rows || !C || !b) return;
  if ((C & 3) == 0 && (ld & 3) == 0 && ((((uintptr_t)y | (uintptr_t)b) & 15u) == 0)) {
    const int C4 = C >> 2;
    addBiasStridedVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(y, b, rows, C4, ld >> 2);
  } else {
    addBiasStridedScalarK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, b, rows, C, ld);
  }
}

// Fused o * sigmoid(g) -> half where o is contiguous [rows, C] and g is strided [rows, ldG].
__global__ void __launch_bounds__(256)
mulSigStridedToHalfVec4K(half* __restrict__ outH, const float* __restrict__ o, const float* __restrict__ g,
                         size_t rows, int C4, int ldG4) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  const float4 ov = reinterpret_cast<const float4*>(o)[t];
  const float4 gv = reinterpret_cast<const float4*>(g)[r * (size_t)ldG4 + (size_t)c4];
  uint2 u;
  u.x = packH2(ov.x * sigmF(gv.x), ov.y * sigmF(gv.y));
  u.y = packH2(ov.z * sigmF(gv.z), ov.w * sigmF(gv.w));
  reinterpret_cast<uint2*>(outH)[t] = u;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
mulSigStridedToHalfScalarK(half* __restrict__ outH, const float* __restrict__ o, const float* __restrict__ g,
                           size_t rows, int C, int ldG) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  outH[t] = __float2half_rn(o[t] * sigmF(g[r * (size_t)ldG + (size_t)c]));
}
#else
;
#endif

inline void mulSigStridedToHalf(half* outH, const float* o, const float* g, size_t rows, int C, int ldG) {
  if (!rows || !C) return;
  if ((C & 3) == 0 && (ldG & 3) == 0 &&
      ((((uintptr_t)o | (uintptr_t)g) & 15u) == 0) && (((uintptr_t)outH & 7u) == 0)) {
    const int C4 = C >> 2;
    mulSigStridedToHalfVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(outH, o, g, rows, C4, ldG >> 2);
  } else {
    mulSigStridedToHalfScalarK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(outH, o, g, rows, C, ldG);
  }
}

// Fused TriMult 4-way [nr, T, 4*Hm] (half: L, Lg, R, Rg) -> lh & rh [Hm, Tp, Tp] (half) for rows [r0, r0+nr).
// Zero-pads rows [T, Tp) when padTail != 0 and cols [T, Tp).
__global__ void __launch_bounds__(256)
triGatePerm16LRK(half* __restrict__ lh, half* __restrict__ rh, const half* __restrict__ lr4,
                 const float* __restrict__ mask2, int r0, int nr, int T, int Tp, int Hm) 
#if LF_OFOLD_OWN(9)
{
  __shared__ union {
    struct { uint32_t smL[32][33]; uint32_t smR[32][33]; } u32;
    struct { half smL[32][34]; half smR[32][34]; } h16;
  } smu;
  __shared__ float mTile[32];
  const int c0 = (int)blockIdx.x * 32;
  const int dr = (int)blockIdx.y;
  const int r = r0 + dr;
  const int h0 = (int)blockIdx.z * 32;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int stride4 = 4 * Hm;
#if LF_OFOLD_TRIMULT80_I8
  if ((Hm & 3) == 0 && (Tp & 3) == 0 &&
      ((((uintptr_t)lr4 | (uintptr_t)lh | (uintptr_t)rh) & 7u) == 0)) {
    const int tid = (int)threadIdx.y * 32 + (int)threadIdx.x;
    if (tid < 32) {
      const int c = c0 + tid;
      mTile[tid] = (r < T && c < T) ? (mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f) : 0.f;
    }
    __syncthreads();
    const int dc = tid >> 3;
    const int h4 = (tid & 7) << 2;
    const int c = c0 + dc;
    const int hIn = h0 + h4;
    uint2 oL = make_uint2(0u, 0u), oR = make_uint2(0u, 0u);
    if (r < T && dr < nr && c < T && hIn + 4 <= Hm) {
      const size_t base = ((size_t)dr * (size_t)T + (size_t)c) * (size_t)stride4 + (size_t)hIn;
      const float m = mask2 ? mTile[dc] : 1.f;
      const uint2 uL  = *reinterpret_cast<const uint2*>(lr4 + base);
      const uint2 uLg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)Hm);
      const uint2 uR  = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(2 * Hm));
      const uint2 uRg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(3 * Hm));
      const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&uL.x));
      const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&uL.y));
      const float2 lg0 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.x));
      const float2 lg1 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.y));
      oL.x = packH2(l0.x * sigmFast(lg0.x) * m, l0.y * sigmFast(lg0.y) * m);
      oL.y = packH2(l1.x * sigmFast(lg1.x) * m, l1.y * sigmFast(lg1.y) * m);
      const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
      const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
      const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
      const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
      oR.x = packH2(r0f.x * sigmFast(rg0.x) * m, r0f.y * sigmFast(rg0.y) * m);
      oR.y = packH2(r1f.x * sigmFast(rg1.x) * m, r1f.y * sigmFast(rg1.y) * m);
    }
    *reinterpret_cast<uint32_t*>(&smu.h16.smL[dc][h4]) = oL.x;
    *reinterpret_cast<uint32_t*>(&smu.h16.smL[dc][h4 + 2]) = oL.y;
    *reinterpret_cast<uint32_t*>(&smu.h16.smR[dc][h4]) = oR.x;
    *reinterpret_cast<uint32_t*>(&smu.h16.smR[dc][h4 + 2]) = oR.y;
    __syncthreads();
    const int dh = tid >> 3;
    const int c4 = (tid & 7) << 2;
    const int h = h0 + dh;
    const int cOut = c0 + c4;
    if (r < Tp && h < Hm && cOut + 4 <= Tp) {
      uint2 vL, vR;
      const __half2 hL0 = make_half2(smu.h16.smL[c4][dh], smu.h16.smL[c4 + 1][dh]);
      const __half2 hL1 = make_half2(smu.h16.smL[c4 + 2][dh], smu.h16.smL[c4 + 3][dh]);
      vL.x = *reinterpret_cast<const uint32_t*>(&hL0);
      vL.y = *reinterpret_cast<const uint32_t*>(&hL1);
      const __half2 hR0 = make_half2(smu.h16.smR[c4][dh], smu.h16.smR[c4 + 1][dh]);
      const __half2 hR1 = make_half2(smu.h16.smR[c4 + 2][dh], smu.h16.smR[c4 + 3][dh]);
      vR.x = *reinterpret_cast<const uint32_t*>(&hR0);
      vR.y = *reinterpret_cast<const uint32_t*>(&hR1);
      const size_t dstIdx = (size_t)h * P_pad + (size_t)r * (size_t)Tp + (size_t)cOut;
      *reinterpret_cast<uint2*>(lh + dstIdx) = vL;
      *reinterpret_cast<uint2*>(rh + dstIdx) = vR;
    }
    return;
  }
#endif
  auto& smL = smu.u32.smL;
  auto& smR = smu.u32.smR;
  const int tx = (int)threadIdx.x;
  const int ty = (int)threadIdx.y;

  if (ty == 0) {
    const int c = c0 + tx;
    mTile[tx] = (r < T && c < T) ? (mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f) : 0.f;
  }
  __syncthreads();

  const int hIn = h0 + tx;
  const bool rValid = (r < T && dr < nr);
  const bool hValid = (hIn < Hm);
#pragma unroll
  for (int dc = ty; dc < 32; dc += 8) {
    const int c = c0 + dc;
    unsigned short outL = 0u, outR = 0u;
    if (rValid && c < T && hValid) {
      const size_t base = ((size_t)dr * (size_t)T + (size_t)c) * (size_t)stride4 + (size_t)hIn;
      const float m = mask2 ? mTile[dc] : 1.f;
      const float lv = __half2float(lr4[base]) * sigmF(__half2float(lr4[base + (size_t)Hm])) * m;
      const float rv = __half2float(lr4[base + (size_t)(2 * Hm)]) * sigmF(__half2float(lr4[base + (size_t)(3 * Hm)])) * m;
      outL = __half_as_ushort(__float2half_rn(lv));
      outR = __half_as_ushort(__float2half_rn(rv));
    }
    smL[dc][tx] = (uint32_t)outL;
    smR[dc][tx] = (uint32_t)outR;
  }
  __syncthreads();

  const int cOut = c0 + tx;
  if (cOut < Tp && r < Tp) {
#pragma unroll
    for (int dh = ty; dh < 32; dh += 8) {
      const int h = h0 + dh;
      if (h < Hm) {
        const size_t dstIdx = (size_t)h * P_pad + (size_t)r * (size_t)Tp + (size_t)cOut;
        lh[dstIdx] = __ushort_as_half((unsigned short)smL[tx][dh]);
        rh[dstIdx] = __ushort_as_half((unsigned short)smR[tx][dh]);
      }
    }
  }
}
#else
;
#endif

// Fused UpGate SwiGLU from [rows, 2*Hd] half -> [rows, Hd] half (silu(g) * v).
__global__ void __launch_bounds__(256)
swigluHalfSplitVec4K(const half* __restrict__ gv, half* __restrict__ outH, size_t rows, int Hd4) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)Hd4) return;
  const size_t r = t / (size_t)Hd4;
  const int c4 = (int)(t - r * (size_t)Hd4);
  const size_t rowBase = r * (size_t)(2 * Hd4);
  const uint2 gu = reinterpret_cast<const uint2*>(gv)[rowBase + (size_t)c4];
  const uint2 vu = reinterpret_cast<const uint2*>(gv)[rowBase + (size_t)Hd4 + (size_t)c4];
  const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
  const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
  const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
  const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
  uint2 out;
  out.x = packH2(siluF(g01.x) * v01.x, siluF(g01.y) * v01.y);
  out.y = packH2(siluF(g23.x) * v23.x, siluF(g23.y) * v23.y);
  reinterpret_cast<uint2*>(outH)[t] = out;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
swigluHalfSplitScalarK(const half* __restrict__ gv, half* __restrict__ outH, size_t rows, int Hd) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)Hd) return;
  const size_t r = t / (size_t)Hd;
  const int c = (int)(t - r * (size_t)Hd);
  const size_t base = r * (size_t)(2 * Hd) + (size_t)c;
  outH[t] = __float2half_rn(siluF(__half2float(gv[base])) * __half2float(gv[base + (size_t)Hd]));
}
#else
;
#endif

inline void swigluHalfSplit(const half* gv, half* outH, size_t rows, int Hd) {
  if (!rows || !Hd) return;
  if ((Hd & 3) == 0 && ((((uintptr_t)gv | (uintptr_t)outH) & 7u) == 0)) {
    const int Hd4 = Hd >> 2;
    swigluHalfSplitVec4K<<<blocks(rows * (size_t)Hd4), 256, 0, STREAM>>>(gv, outH, rows, Hd4);
  } else {
    swigluHalfSplitScalarK<<<blocks(rows * (size_t)Hd), 256, 0, STREAM>>>(gv, outH, rows, Hd);
  }
}

// Fused gate (sigmoid(a) * b) directly to half for pairWeightedAverage.
__global__ void __launch_bounds__(256)
gateSigToHalfVec4K(half* __restrict__ outH, const float* __restrict__ g, const float* __restrict__ v, size_t n4) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 gv = reinterpret_cast<const float4*>(g)[t];
  const float4 vv = reinterpret_cast<const float4*>(v)[t];
  uint2 u;
  u.x = packH2(sigmF(gv.x) * vv.x, sigmF(gv.y) * vv.y);
  u.y = packH2(sigmF(gv.z) * vv.z, sigmF(gv.w) * vv.w);
  reinterpret_cast<uint2*>(outH)[t] = u;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
gateSigToHalfScalarK(half* __restrict__ outH, const float* __restrict__ g, const float* __restrict__ v, size_t n) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) outH[t] = __float2half_rn(sigmF(g[t]) * v[t]);
}
#else
;
#endif

inline void gateSigToHalf(half* outH, const float* g, const float* v, size_t n) {
  if (!n) return;
  if ((n & 3u) == 0 && (((uintptr_t)outH & 7u) == 0) && ((((uintptr_t)g | (uintptr_t)v) & 15u) == 0)) {
    gateSigToHalfVec4K<<<blocks(n >> 2), 256, 0, STREAM>>>(outH, g, v, n >> 2);
  } else {
    gateSigToHalfScalarK<<<blocks(n), 256, 0, STREAM>>>(outH, g, v, n);
  }
}

// Fused OPM rearrange directly to half: outerH[i, j, h*K + k] = half(O[(i*K+h), (j*K+k)] / (count[i, j] + eps)).
__global__ void __launch_bounds__(256)
opmRearrangeToHalfK(half* __restrict__ outH, const float* __restrict__ O, int ci, int T, int K,
                    const float* __restrict__ count, float eps) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)ci * (size_t)T * (size_t)K * (size_t)K) return;
  const int k = (int)(t % (size_t)K);
  size_t r = t / (size_t)K;
  const int h = (int)(r % (size_t)K);
  r /= (size_t)K;
  const int j = (int)(r % (size_t)T);
  const int i = (int)(r / (size_t)T);
  const float v = O[((size_t)i * (size_t)K + (size_t)h) * ((size_t)T * (size_t)K) + (size_t)j * (size_t)K + (size_t)k];
  outH[t] = __float2half_rn(count ? (v / (count[(size_t)i * (size_t)T + (size_t)j] + eps)) : v);
}
#else
;
#endif

#if LF_OFOLD_FUSE_ELEM
// K=32: one block per (i,j). Eight lanes read one contiguous row of 32 floats.
// The grid supplies i and j, so the inner permutation needs no variable integer divides.
__global__ void __launch_bounds__(256)
opmRearrange32K(uint2* __restrict__ out, const float4* __restrict__ O, int T,
                const float* __restrict__ count, float eps) 
#if LF_OFOLD_OWN(9)
{
  const size_t i = blockIdx.y, j = blockIdx.x;
  const unsigned h = threadIdx.x >> 3, k4 = threadIdx.x & 7;
  const size_t pair = i * T + j;
  const float4 v = O[((i * 32 + h) * T + j) * 8 + k4];
  const float d = count[pair] + eps;
  out[pair * 256 + threadIdx.x] = make_uint2(packH2(v.x / d, v.y / d), packH2(v.z / d, v.w / d));
}
#else
;
#endif
#endif

inline void opmRearrangeToHalf(half* outH, const float* O, int ci, int T, int K, const float* count, float eps) {
#if LF_OFOLD_FUSE_ELEM
  if (K == 32 && ci <= 65535 && count && !((uintptr_t)O & 15u) && !((uintptr_t)outH & 7u)) {
    opmRearrange32K<<<dim3(T, ci), 256, 0, STREAM>>>(
        reinterpret_cast<uint2*>(outH), reinterpret_cast<const float4*>(O), T, count, eps);
    return;
  }
#endif
  opmRearrangeToHalfK<<<blocks((size_t)ci * T * K * K), 256, 0, STREAM>>>(outH, O, ci, T, K, count, eps);
}

// Fused scaleRows + cast-to-half for OPM left/right inputs to gemmTN16 (also splits fused [R, 2*K] half -> lH, rH).
__global__ void __launch_bounds__(256)
scaleSplitToHalfK(half* __restrict__ lH, half* __restrict__ rH, const half* __restrict__ lrH,
                  const float* __restrict__ mm, size_t R, int K) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * (size_t)K) return;
  const size_t row = t / (size_t)K;
  const int k = (int)(t - row * (size_t)K);
  const float s = mm[row];
  const size_t base = row * (size_t)(2 * K) + (size_t)k;
  lH[t] = __float2half_rn(__half2float(lrH[base]) * s);
  rH[t] = __float2half_rn(__half2float(lrH[base + (size_t)K]) * s);
}
#else
;
#endif

#ifndef LF_OFOLD_LIN80_PWA4
#define LF_OFOLD_LIN80_PWA4 0
#endif
#if LF_OFOLD_LIN80_PWA4
// [S,T,H,D] <-> [H,T,S,D] in groups of four channels. On the return
// trip read the batched result directly and apply the gate before packing.
template <bool Gate>
__global__ void __launch_bounds__(256)
pairHead4K(half* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ g,
           unsigned n4, unsigned S, unsigned T, unsigned inner4, unsigned d4) 
#if LF_OFOLD_OWN(9)
{
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const unsigned row = t / inner4, col = t - row * inner4;
  const unsigned s = row / T, i = row - s * T;
  const unsigned h = col / d4, d = col - h * d4;
  const unsigned u = ((h * T + i) * S + s) * d4 + d;
  float4 v = reinterpret_cast<const float4*>(src)[Gate ? u : t];
  if constexpr (Gate) {
    const float4 gate = reinterpret_cast<const float4*>(g)[t];
    v.x = sigmF(gate.x) * v.x; v.y = sigmF(gate.y) * v.y;
    v.z = sigmF(gate.z) * v.z; v.w = sigmF(gate.w) * v.w;
  }
  reinterpret_cast<uint2*>(dst)[Gate ? t : u] = make_uint2(packH2(v.x, v.y), packH2(v.z, v.w));
}
#else
;
#endif
#endif

// 4-axis strided copy directly from float -> half (for pairWeightedAverage bgemm16).
__global__ void __launch_bounds__(256)
perm4ToHalfK(half* __restrict__ dst, const float* __restrict__ src, long long d1, long long d2, long long d3,
             long long s0, long long s1, long long s2, long long s3, size_t n) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const long long i3 = (long long)(t % (size_t)d3);
  long long r = (long long)(t / (size_t)d3);
  const long long i2 = r % d2; r /= d2;
  const long long i1 = r % d1;
  const long long i0 = r / d1;
  dst[t] = __float2half_rn(src[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3]);
}
#else
;
#endif

// Fused y += x * sigmoid(half(g[r % gRows, colOff + c]) + bias[c]) for batched multi-block half gate buffers.
__global__ void __launch_bounds__(256)
mulSigPeriodBiasHalfVec4K(float* __restrict__ y, const float* __restrict__ x, const half* __restrict__ gBase,
                          const float* __restrict__ bias, size_t rows, int C4, size_t gRows, int gStride4) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const size_t r = t / (size_t)C4;
  const int c4 = (int)(t - r * (size_t)C4);
  const uint2 gu = reinterpret_cast<const uint2*>(gBase)[(r % gRows) * (size_t)gStride4 + (size_t)c4];
  const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
  const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
  const float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 yv = reinterpret_cast<const float4*>(y)[t];
  const float4 xv = reinterpret_cast<const float4*>(x)[t];
  yv.x = __fadd_rn(yv.x, __fmul_rn(xv.x, sigmF(g01.x + bv.x)));
  yv.y = __fadd_rn(yv.y, __fmul_rn(xv.y, sigmF(g01.y + bv.y)));
  yv.z = __fadd_rn(yv.z, __fmul_rn(xv.z, sigmF(g23.x + bv.z)));
  yv.w = __fadd_rn(yv.w, __fmul_rn(xv.w, sigmF(g23.y + bv.w)));
  reinterpret_cast<float4*>(y)[t] = yv;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
mulSigPeriodBiasHalfScalarK(float* __restrict__ y, const float* __restrict__ x, const half* __restrict__ gBase,
                            const float* __restrict__ bias, size_t rows, int C, size_t gRows, int gStride) 
#if LF_OFOLD_OWN(9)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t - r * (size_t)C);
  const float gv = __half2float(gBase[(r % gRows) * (size_t)gStride + (size_t)c]) + (bias ? bias[c] : 0.f);
  y[t] = __fadd_rn(y[t], __fmul_rn(x[t], sigmF(gv)));
}
#else
;
#endif

inline void mulSigPeriodBiasHalf(float* y, const float* x, const half* gBase, const float* bias,
                                 size_t rows, int C, size_t gRows, int gStride) {
  if (!rows || !C) return;
  if ((C & 3) == 0 && (gStride & 3) == 0 &&
      ((((uintptr_t)y | (uintptr_t)x) & 15u) == 0) &&
      (((uintptr_t)gBase & 7u) == 0) && (!bias || (((uintptr_t)bias & 15u) == 0))) {
    const int C4 = C >> 2;
    mulSigPeriodBiasHalfVec4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(
        y, x, gBase, bias, rows, C4, gRows, gStride >> 2);
  } else {
    mulSigPeriodBiasHalfScalarK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(
        y, x, gBase, bias, rows, C, gRows, gStride);
  }
}

// Fused LN + AdaLN finish reading strided half* ssBase (for batched multi-block folded-LN AdaLN).
template <class TO, bool MASKED, int K>
__global__ void __launch_bounds__(256)
lnAdaFinishHalfSSRegK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                      const half* __restrict__ ssBase, const float* __restrict__ sb,
                      size_t rows, size_t cRows, int ssStride, float eps) 
#if LF_OFOLD_OWN(9)
{
  constexpr int C = K * 32;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
#pragma unroll
      for (int k = 0; k < K; ++k) yr[lane + k * 32] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float val = xr[lane + k * 32]; xv[k] = val; s += val; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float d = xv[k] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    const float xn = (xv[k] - mu) * inv;
    yr[c] = stf<TO>(sigmF(__half2float(sr[c]) + sb[c]) * xn + __half2float(sr[C + c]));
  }
}
#else
;
#endif

template <class TO, bool MASKED>
__global__ void __launch_bounds__(256)
lnAdaFinishHalfSSGenK(TO* __restrict__ y, const float* __restrict__ x, const float* __restrict__ valid,
                      const half* __restrict__ ssBase, const float* __restrict__ sb,
                      size_t rows, int C, size_t cRows, int ssStride, float eps) 
#if LF_OFOLD_OWN(9)
{
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  TO* yr = y + r * (size_t)C;
  if constexpr (MASKED) {
    if (valid && valid[r] == 0.f) {
      for (int c = lane; c < C; c += 32) yr[c] = stf<TO>(0.f);
      return;
    }
  }
  const float* xr = x + r * (size_t)C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
  for (int c = lane; c < C; c += 32) {
    const float xn = (xr[c] - mu) * inv;
    yr[c] = stf<TO>(sigmF(__half2float(sr[c]) + sb[c]) * xn + __half2float(sr[C + c]));
  }
}
#else
;
#endif

template <int K>
__global__ void __launch_bounds__(256)
lnAdaFinishDualHalfSSRegK(float* __restrict__ yF, half* __restrict__ yH, const float* __restrict__ x,
                          const half* __restrict__ ssBase, const float* __restrict__ sb,
                          size_t rows, size_t cRows, int ssStride, float eps) 
#if LF_OFOLD_OWN(9)
{
  constexpr int C = K * 32;
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  const float* xr = x + r * (size_t)C;
  float xv[K];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float val = xr[lane + k * 32]; xv[k] = val; s += val; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { const float d = xv[k] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
  float* yrF = yF + r * (size_t)C;
  half* yrH = yH + r * (size_t)C;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + k * 32;
    const float out = sigmF(__half2float(sr[c]) + sb[c]) * ((xv[k] - mu) * inv) + __half2float(sr[C + c]);
    yrF[c] = out;
    yrH[c] = __float2half_rn(out);
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256)
lnAdaFinishDualHalfSSGenK(float* __restrict__ yF, half* __restrict__ yH, const float* __restrict__ x,
                          const half* __restrict__ ssBase, const float* __restrict__ sb,
                          size_t rows, int C, size_t cRows, int ssStride, float eps) 
#if LF_OFOLD_OWN(9)
{
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  const float* xr = x + r * (size_t)C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  const half* sr = ssBase + (r % cRows) * (size_t)ssStride;
  float* yrF = yF + r * (size_t)C;
  half* yrH = yH + r * (size_t)C;
  for (int c = lane; c < C; c += 32) {
    const float out = sigmF(__half2float(sr[c]) + sb[c]) * ((xr[c] - mu) * inv) + __half2float(sr[C + c]);
    yrF[c] = out;
    yrH[c] = __float2half_rn(out);
  }
}
#else
;
#endif

inline int adaBlockThreads(size_t rows) { return rows <= 512 ? 32 : (rows <= 2048 ? 64 : 256); }

template <class TO, bool MASKED>
inline void lnAdaFinishHalfSS(TO* y, const float* x, const float* valid, const half* ssBase, const float* sb,
                              size_t rows, int C, size_t cRows, int ssStride, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = adaBlockThreads(rows);
  if (C == 128) { lnAdaFinishHalfSSRegK<TO, MASKED, 4><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 256) { lnAdaFinishHalfSSRegK<TO, MASKED, 8><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 384) { lnAdaFinishHalfSSRegK<TO, MASKED, 12><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 512) { lnAdaFinishHalfSSRegK<TO, MASKED, 16><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 768) { lnAdaFinishHalfSSRegK<TO, MASKED, 24><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, cRows, ssStride, eps); return; }
  lnAdaFinishHalfSSGenK<TO, MASKED><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(y, x, valid, ssBase, sb, rows, C, cRows, ssStride, eps);
}

inline void lnAdaFinishDualHalfSS(float* yF, half* yH, const float* x, const half* ssBase, const float* sb,
                                  size_t rows, int C, size_t cRows, int ssStride, float eps = 1e-5f) {
  if (!rows) return;
  const int bs = adaBlockThreads(rows);
  if (C == 128) { lnAdaFinishDualHalfSSRegK<4><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 256) { lnAdaFinishDualHalfSSRegK<8><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 384) { lnAdaFinishDualHalfSSRegK<12><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 512) { lnAdaFinishDualHalfSSRegK<16><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, cRows, ssStride, eps); return; }
  if (C == 768) { lnAdaFinishDualHalfSSRegK<24><<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, cRows, ssStride, eps); return; }
  lnAdaFinishDualHalfSSGenK<<<blocks(rows * 32, bs), bs, 0, STREAM>>>(yF, yH, x, ssBase, sb, rows, C, cRows, ssStride, eps);
}

// Fold per-block LayerNorm weight w_ln[b, k] into AdaLN projection weight W[b, r, k] -> half W_eff[b, r, k].
// Sets *badFlag = 1 if any product is non-finite or exceeds 32768.0f (so caller falls back cleanly).
__global__ void __launch_bounds__(256)
foldAdaWeightHalfK(const half* __restrict__ wBase, const float* __restrict__ lnBase, half* __restrict__ dst,
                   int nb, int outPerBlk, int in, int* __restrict__ badFlag) 
#if LF_OFOLD_OWN(9)
{
  const size_t total = (size_t)nb * (size_t)outPerBlk * (size_t)in;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int k = (int)(t % (size_t)in);
  const size_t row = t / (size_t)in;
  const int b = (int)(row / (size_t)outPerBlk);
  const float v = __half2float(wBase[t]) * lnBase[(size_t)b * (size_t)in + (size_t)k];
  const uint32_t u = __float_as_uint(v) & 0x7fffffffu;
  if (u >= 0x7f800000u || fabsf(v) > 32768.f) atomicOr(badFlag, 1);
  dst[t] = __float2half_rn(v);
}
#else
;
#endif

// ---------------------------------------------------------------- 3. Native INT8 IMMA Kernels (-DLF_OFOLD_LIN80_I8=1 / -DLF_OFOLD_LIN80_I8_V2=1)
#if OL80_HAS_I8

// Runtime INT8 needs ofoldRuntimeFp8Supported() (cc 80, 86 or 87).
// Keep the separately requested INT8 builds on every card.
static constexpr bool skipRuntimeI8 = LF_NEVER_CC8 && LF_OFOLD_RUNTIME_FP8 &&
    !LF_OFOLD_LIN80_I8 && !LF_OFOLD_LIN80_I8_V2 && !LF_OFOLD_LIN80_I8_V3 && !LF_OFOLD_TRIMULT80_I8;

// One-time per-output-channel weight quantizer: W [N, K] row-major half -> wq [N, K] int8 + wSc [N] float.
// Strict Rule-1 non-finite propagation: uMax >= 0x7f800000u -> wSc[n] = qNaN (0x7fc00000u), wq = 0.
__global__ void __launch_bounds__(256)
packWeightI8K(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc, int N, int K) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const int n = (int)blockIdx.x;
  if (n >= N) return;
  const int tid = (int)threadIdx.x;
  const half* row = W + (size_t)n * (size_t)K;
  uint32_t uMax = 0u;
  for (int k = tid; k < K; k += 256) {
    const float v = __half2float(row[k]);
    uMax = max(uMax, __float_as_uint(v) & 0x7fffffffu);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
  __shared__ uint32_t sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = uMax;
  __syncthreads();
  if (tid < 32) {
    uint32_t v = (tid < 8) ? sm[tid] : 0u;
#pragma unroll
    for (int o = 4; o; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const uint32_t rMaxU = sm[0];
  const bool nonFin = (rMaxU >= 0x7f800000u);
  const bool tiny = (rMaxU <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(rMaxU);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (tid == 0) wSc[n] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  int8_t* dst = wq + (size_t)n * (size_t)K;
  for (int k = tid; k < K; k += 256) {
    dst[k] = ok ? (int8_t)max(-127, min(127, __float2int_rn(__half2float(row[k]) * qSc))) : (int8_t)0;
  }
}
#else
;
#endif

#if OL80_HAS_RHAD64
// One-time RHad64-rotated per-output-channel weight packer (K % 64 == 0; 16 thr/row, 8 rows/CTA, Rule-1 NaN/Inf).
__global__ void __launch_bounds__(128)
packWeightI8RHad64K(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc, int N, int K) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const int tid = (int)threadIdx.x;
  const int sl = tid & 15;
  const int sub = (tid & 31) >> 4;
  const unsigned mask16 = 0xffffu << (sub * 16);
  const int n = (int)blockIdx.x * 8 + (tid >> 4);
  if (n >= N) return;
  const half* row = W + (size_t)n * (size_t)K;
  int8_t* dst = wq + (size_t)n * (size_t)K;
  uint32_t uMax = 0u;
  for (int k0 = 0; k0 < K; k0 += 64) {
    float v0 = __half2float(row[k0 + sl * 4 + 0]);
    float v1 = __half2float(row[k0 + sl * 4 + 1]);
    float v2 = __half2float(row[k0 + sl * 4 + 2]);
    float v3 = __half2float(row[k0 + sl * 4 + 3]);
    rhad64_16x4(v0, v1, v2, v3, sl, mask16);
    uMax = max(uMax, max(max(__float_as_uint(v0) & 0x7fffffffu, __float_as_uint(v1) & 0x7fffffffu),
                         max(__float_as_uint(v2) & 0x7fffffffu, __float_as_uint(v3) & 0x7fffffffu)));
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(mask16, uMax, o, 16));
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (!nonFin) && (uMax > 0x0d800000u);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (sl == 0) wSc[n] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  for (int k0 = 0; k0 < K; k0 += 64) {
    float v0 = __half2float(row[k0 + sl * 4 + 0]);
    float v1 = __half2float(row[k0 + sl * 4 + 1]);
    float v2 = __half2float(row[k0 + sl * 4 + 2]);
    float v3 = __half2float(row[k0 + sl * 4 + 3]);
    rhad64_16x4(v0, v1, v2, v3, sl, mask16);
    *reinterpret_cast<uint32_t*>(dst + k0 + sl * 4) = ok ? q4s8(v0, v1, v2, v3, qSc) : 0u;
  }
}
#else
;
#endif
#endif

// Zero-SMEM 1-warp/row vectorized per-row activation quantizer (half or float -> int8 + float scale).
// Dynamic WARPS_PER_CTA in {1, 2, 4} for >= 85% A100/A30 wave-fill across all M >= 128.
// Strict Rule-1 non-finite propagation: uMax >= 0x7f800000u -> outSc[row] = qNaN, out8 = 0.
// Zero-pads rows [M, Mp) so Mp % 16 == 0 for cublasLtMatmul INT8 compatibility.
template <class TX, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 8)
quantRowI8K(const TX* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc,
            int rows, int padRows, int K, int ldx) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int row = (int)blockIdx.x * WARPS_PER_CTA + warp;
  if (row >= padRows) return;
  int8_t* dstRow = out8 + (size_t)row * (size_t)K;
  if (row >= rows) {
    if (lane == 0) outSc[row] = 0.f;
    if ((K & 7) == 0 && (((uintptr_t)dstRow & 7u) == 0)) {
      uint2* dst8 = reinterpret_cast<uint2*>(dstRow);
      const int n8 = K >> 3;
      for (int i = lane; i < n8; i += 32) dst8[i] = make_uint2(0u, 0u);
    } else {
      for (int k = lane; k < K; k += 32) dstRow[k] = (int8_t)0;
    }
    return;
  }
  const TX* srcRow = x + (size_t)row * (size_t)ldx;
  uint32_t uMax = 0u;
#if OL80_HAS_RHAD64
  if ((K & 63) == 0) {
    const int sub16 = lane >> 4;
    const int sl16 = lane & 15;
    const unsigned mask16 = 0xffffu << (sub16 * 16);
    for (int k0 = sub16 * 64; k0 < K; k0 += 128) {
      float v0 = ldf1(srcRow[k0 + sl16 * 4 + 0]);
      float v1 = ldf1(srcRow[k0 + sl16 * 4 + 1]);
      float v2 = ldf1(srcRow[k0 + sl16 * 4 + 2]);
      float v3 = ldf1(srcRow[k0 + sl16 * 4 + 3]);
      rhad64_16x4(v0, v1, v2, v3, sl16, mask16);
      uMax = max(uMax, max(max(__float_as_uint(v0) & 0x7fffffffu, __float_as_uint(v1) & 0x7fffffffu),
                           max(__float_as_uint(v2) & 0x7fffffffu, __float_as_uint(v3) & 0x7fffffffu)));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
    const bool nonFin = (uMax >= 0x7f800000u);
    const bool ok = (!nonFin) && (uMax > 0x0d800000u);
    const float mx = __uint_as_float(uMax);
    const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
    if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
    const bool alignedDst4 = ((((uintptr_t)dstRow) & 3u) == 0);
    for (int k0 = sub16 * 64; k0 < K; k0 += 128) {
      uint32_t q4 = 0u;
      if (ok) {
        float v0 = ldf1(srcRow[k0 + sl16 * 4 + 0]);
        float v1 = ldf1(srcRow[k0 + sl16 * 4 + 1]);
        float v2 = ldf1(srcRow[k0 + sl16 * 4 + 2]);
        float v3 = ldf1(srcRow[k0 + sl16 * 4 + 3]);
        rhad64_16x4(v0, v1, v2, v3, sl16, mask16);
        q4 = q4s8Perm(v0, v1, v2, v3, qSc);
      }
      int8_t* d4 = dstRow + k0 + sl16 * 4;
      if (alignedDst4) {
        *reinterpret_cast<uint32_t*>(d4) = q4;
      } else {
        d4[0] = (int8_t)(q4 & 0xffu);
        d4[1] = (int8_t)((q4 >> 8) & 0xffu);
        d4[2] = (int8_t)((q4 >> 16) & 0xffu);
        d4[3] = (int8_t)((q4 >> 24) & 0xffu);
      }
    }
    return;
  }
#endif
  if constexpr (std::is_same_v<TX, half>) {
    if ((K & 7) == 0 && (ldx & 7) == 0 && (((uintptr_t)srcRow & 15u) == 0) && (((uintptr_t)dstRow & 7u) == 0)) {
      const uint4* s4 = reinterpret_cast<const uint4*>(srcRow);
      const int n8 = K >> 3;
      for (int i = lane; i < n8; i += 32) {
        const uint4 v = s4[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        uMax = max(uMax, __float_as_uint(f0.x) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f0.y) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f1.x) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f1.y) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f2.x) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f2.y) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f3.x) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f3.y) & 0x7fffffffu);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
      const bool nonFin = (uMax >= 0x7f800000u);
      const bool tiny = (uMax <= 0x0d800000u);
      const bool ok = (!nonFin) && (!tiny);
      const float mx = __uint_as_float(uMax);
      const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
      uint2* dst8 = reinterpret_cast<uint2*>(dstRow);
      for (int i = lane; i < n8; i += 32) {
        if (!ok) { dst8[i] = make_uint2(0u, 0u); continue; }
        const uint4 v = s4[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        uint2 q;
        q.x = q4s8Fast(f0.x, f0.y, f1.x, f1.y, qSc);
        q.y = q4s8Fast(f2.x, f2.y, f3.x, f3.y, qSc);
        dst8[i] = q;
      }
      return;
    }
  } else if constexpr (std::is_same_v<TX, float>) {
    if ((K & 3) == 0 && (ldx & 3) == 0 && (((uintptr_t)srcRow & 15u) == 0) && (((uintptr_t)dstRow & 3u) == 0)) {
      const float4* s4 = reinterpret_cast<const float4*>(srcRow);
      const int n4 = K >> 2;
      for (int i = lane; i < n4; i += 32) {
        const float4 f = s4[i];
        uMax = max(uMax, __float_as_uint(f.x) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f.y) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f.z) & 0x7fffffffu);
        uMax = max(uMax, __float_as_uint(f.w) & 0x7fffffffu);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
      const bool nonFin = (uMax >= 0x7f800000u);
      const bool tiny = (uMax <= 0x0d800000u);
      const bool ok = (!nonFin) && (!tiny);
      const float mx = __uint_as_float(uMax);
      const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
      uint32_t* dst4 = reinterpret_cast<uint32_t*>(dstRow);
      for (int i = lane; i < n4; i += 32) {
        if (!ok) { dst4[i] = 0u; continue; }
        const float4 f = s4[i];
        dst4[i] = q4s8Fast(f.x, f.y, f.z, f.w, qSc);
      }
      return;
    }
  }
  // General unaligned fallback
  for (int k = lane; k < K; k += 32) {
    const float v = ldf1(srcRow[k]);
    uMax = max(uMax, __float_as_uint(v) & 0x7fffffffu);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  for (int k = lane; k < K; k += 32) {
    dstRow[k] = ok ? (int8_t)max(-127, min(127, __float2int_rn(ldf1(srcRow[k]) * qSc))) : (int8_t)0;
  }
}
#else
;
#endif

#if LF_OFOLD_LIN80_I8_V2 || OL80_HAS_I8_V3
// 1-pass register-cached zero-SMEM half->int8 row quantizer for K in {256, 512, 768, 1024}:
// - Reads each row ONCE via coalesced 128-bit uint4 loads (kept in 4..16 registers/lane).
// - Computes exact IEEE-754 half abs-max on uint16 bits (zero H2F in pass 1, uMax16 >= 0x7c00u catches NaN/Inf).
// - Packs 8 int8s into uint2 via __byte_perm for coalesced 64-bit stores.
template <int K_FIXED, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 8)
quantRowI8HalfRegK(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc,
                   int rows, int padRows, int ldx) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  constexpr int N8 = K_FIXED >> 3;
  constexpr int R = N8 >> 5;
  static_assert((K_FIXED % 256) == 0, "K_FIXED must be a multiple of 256");
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int row = (int)blockIdx.x * WARPS_PER_CTA + warp;
  if (row >= padRows) return;
  uint2* dst8 = reinterpret_cast<uint2*>(out8 + (size_t)row * (size_t)K_FIXED);
  if (row >= rows) {
    if (lane == 0) outSc[row] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) dst8[r * 32 + lane] = make_uint2(0u, 0u);
    return;
  }
  const uint4* s4 = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)ldx);
#if OL80_HAS_RHAD64
  const int sl8 = lane & 7;
  const unsigned mask8 = 0xffu << ((lane >> 3) * 8);
  float fv[R][8];
  uint32_t uMax = 0u;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const uint4 v = s4[r * 32 + lane];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    fv[r][0] = f0.x; fv[r][1] = f0.y; fv[r][2] = f1.x; fv[r][3] = f1.y;
    fv[r][4] = f2.x; fv[r][5] = f2.y; fv[r][6] = f3.x; fv[r][7] = f3.y;
    rhad64_8x8(fv[r], sl8, mask8);
#pragma unroll
    for (int i = 0; i < 8; ++i) uMax = max(uMax, __float_as_uint(fv[r][i]) & 0x7fffffffu);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (!nonFin) && (uMax > 0x0d800000u);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      q.x = q4s8Perm(fv[r][0], fv[r][1], fv[r][2], fv[r][3], qSc);
      q.y = q4s8Perm(fv[r][4], fv[r][5], fv[r][6], fv[r][7], qSc);
    }
    dst8[r * 32 + lane] = q;
  }
#else
  uint4 vals[R];
  uint32_t uMax16 = 0u;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = s4[r * 32 + lane];
    uMax16 = max(uMax16, halfAbsMaxU16(vals[r]));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax16 = max(uMax16, __shfl_xor_sync(0xffffffffu, uMax16, o));
  const bool nonFin = (uMax16 >= 0x7c00u);
  const bool ok = (!nonFin) && (uMax16 != 0u);
  const float mx = __half2float(__ushort_as_half((unsigned short)uMax16));
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    dst8[r * 32 + lane] = ok ? quantHalf8Perm(vals[r], qSc) : make_uint2(0u, 0u);
  }
#endif
}
#else
;
#endif

// 1-pass register-cached zero-SMEM float->int8 row quantizer for K in {256, 512, 768}.
template <int K_FIXED, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 8)
quantRowI8FloatRegK(const float* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc,
                    int rows, int padRows, int ldx) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  constexpr int N4 = K_FIXED >> 2;
  constexpr int R = N4 >> 5;
  static_assert((K_FIXED % 128) == 0, "K_FIXED must be a multiple of 128");
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int row = (int)blockIdx.x * WARPS_PER_CTA + warp;
  if (row >= padRows) return;
  uint32_t* dst4 = reinterpret_cast<uint32_t*>(out8 + (size_t)row * (size_t)K_FIXED);
  if (row >= rows) {
    if (lane == 0) outSc[row] = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) dst4[r * 32 + lane] = 0u;
    return;
  }
  const float4* s4 = reinterpret_cast<const float4*>(x + (size_t)row * (size_t)ldx);
  float4 vals[R];
  uint32_t uMax = 0u;
#if OL80_HAS_RHAD64
  const int sl16 = lane & 15;
  const unsigned mask16 = (lane >= 16) ? 0xffff0000u : 0x0000ffffu;
#endif
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = s4[r * 32 + lane];
#if OL80_HAS_RHAD64
    rhad64_16x4(vals[r].x, vals[r].y, vals[r].z, vals[r].w, sl16, mask16);
#endif
    uMax = max(uMax, __float_as_uint(vals[r].x) & 0x7fffffffu);
    uMax = max(uMax, __float_as_uint(vals[r].y) & 0x7fffffffu);
    uMax = max(uMax, __float_as_uint(vals[r].z) & 0x7fffffffu);
    uMax = max(uMax, __float_as_uint(vals[r].w) & 0x7fffffffu);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool tiny = (uMax <= 0x0d800000u);
  const bool ok = (!nonFin) && (!tiny);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    dst4[r * 32 + lane] = ok ? q4s8Perm(vals[r].x, vals[r].y, vals[r].z, vals[r].w, qSc) : 0u;
  }
}
#else
;
#endif

template <int K_FIXED>
inline void launchQuantHalfReg(const half* x, int8_t* out8, float* outSc, int rows, int padRows, int ldx) {
  if (padRows <= 512) {
    quantRowI8HalfRegK<K_FIXED, 1><<<padRows, 32, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else if (padRows <= 1024) {
    quantRowI8HalfRegK<K_FIXED, 2><<<(padRows + 1) / 2, 64, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else {
    quantRowI8HalfRegK<K_FIXED, 4><<<(padRows + 3) / 4, 128, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  }
}

template <int K_FIXED>
inline void launchQuantFloatReg(const float* x, int8_t* out8, float* outSc, int rows, int padRows, int ldx) {
  if (padRows <= 512) {
    quantRowI8FloatRegK<K_FIXED, 1><<<padRows, 32, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else if (padRows <= 1024) {
    quantRowI8FloatRegK<K_FIXED, 2><<<(padRows + 1) / 2, 64, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else {
    quantRowI8FloatRegK<K_FIXED, 4><<<(padRows + 3) / 4, 128, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  }
}

#if OL80_HAS_I8_V3
// 1-pass half-warp (16 lanes x uint4 = 128 halves) zero-SMEM half->int8 row quantizer for K == 128.
// 91% HBM SOL, 26 regs, 0 B SMEM, Rule-1 NaN/Inf propagation (uMax16 >= 0x7c00u -> qNaN).
template <int HW_PER_CTA>
__global__ void __launch_bounds__(HW_PER_CTA * 16, 8)
quantRowI8Half128K(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc,
                   int rows, int padRows, int ldx) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const int hw = (int)(threadIdx.x >> 4);
  const int hl = (int)(threadIdx.x & 15);
  const int row = (int)blockIdx.x * HW_PER_CTA + hw;
  if (row >= padRows) return;
  uint2* dst8 = reinterpret_cast<uint2*>(out8 + (size_t)row * 128u);
  if (row >= rows) {
    if (hl == 0) outSc[row] = 0.f;
    dst8[hl] = make_uint2(0u, 0u);
    return;
  }
  const uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)ldx)[hl];
  const unsigned hwMask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
#if OL80_HAS_RHAD64
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
  float fv[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
  uint32_t uMax = 0u;
  const int sl8 = hl & 7;
  const unsigned mask8 = 0xffu << (((int)(threadIdx.x & 31) >> 3) * 8);
  rhad64_8x8(fv, sl8, mask8);
#pragma unroll
  for (int i = 0; i < 8; ++i) uMax = max(uMax, __float_as_uint(fv[i]) & 0x7fffffffu);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(hwMask, uMax, o));
  const bool nonFin = (uMax >= 0x7f800000u);
  const bool ok = (!nonFin) && (uMax > 0x0d800000u);
  const float mx = __uint_as_float(uMax);
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (hl == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  uint2 q = make_uint2(0u, 0u);
  if (ok) {
    q.x = q4s8Perm(fv[0], fv[1], fv[2], fv[3], qSc);
    q.y = q4s8Perm(fv[4], fv[5], fv[6], fv[7], qSc);
  }
  dst8[hl] = q;
#else
  uint32_t uMax16 = halfAbsMaxU16(xv);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) uMax16 = max(uMax16, __shfl_xor_sync(hwMask, uMax16, o));
  const bool nonFin = (uMax16 >= 0x7c00u);
  const bool ok = (!nonFin) && (uMax16 != 0u);
  const float mx = __half2float(__ushort_as_half((unsigned short)uMax16));
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (hl == 0) outSc[row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  dst8[hl] = ok ? quantHalf8Perm(xv, qSc) : make_uint2(0u, 0u);
#endif
}
#else
;
#endif

inline void launchQuantHalf128(const half* x, int8_t* out8, float* outSc, int rows, int padRows, int ldx) {
  if (padRows <= 1024) {
    quantRowI8Half128K<2><<<(padRows + 1) / 2, 32, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else if (padRows <= 4096) {
    quantRowI8Half128K<4><<<(padRows + 3) / 4, 64, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  } else {
    quantRowI8Half128K<8><<<(padRows + 7) / 8, 128, 0, STREAM>>>(x, out8, outSc, rows, padRows, ldx);
  }
}
#endif  // LF_OFOLD_LIN80_I8_V3
#endif  // LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3

template <class TX>
inline void launchQuantRowI8(const TX* x, int8_t* out8, float* outSc, int rows, int padRows, int K, int ldx) {
#if LF_OFOLD_LIN80_I8_V2 || OL80_HAS_I8_V3
  if constexpr (std::is_same_v<TX, half>) {
    if ((ldx & 7) == 0 && (((uintptr_t)x & 15u) == 0) && (((uintptr_t)out8 & 7u) == 0)) {
#if OL80_HAS_I8_V3
      if (K == 128) { launchQuantHalf128(x, out8, outSc, rows, padRows, ldx); return; }
#endif
      if (K == 256) { launchQuantHalfReg<256>(x, out8, outSc, rows, padRows, ldx); return; }
      if (K == 512) { launchQuantHalfReg<512>(x, out8, outSc, rows, padRows, ldx); return; }
      if (K == 768) { launchQuantHalfReg<768>(x, out8, outSc, rows, padRows, ldx); return; }
      if (K == 1024) { launchQuantHalfReg<1024>(x, out8, outSc, rows, padRows, ldx); return; }
    }
  } else if constexpr (std::is_same_v<TX, float>) {
    if ((ldx & 3) == 0 && (((uintptr_t)x & 15u) == 0) && (((uintptr_t)out8 & 3u) == 0)) {
#if OL80_HAS_I8_V3
      if (K == 128) { launchQuantFloatReg<128>(x, out8, outSc, rows, padRows, ldx); return; }
#endif
      if (K == 256) { launchQuantFloatReg<256>(x, out8, outSc, rows, padRows, ldx); return; }
      if (K == 512) { launchQuantFloatReg<512>(x, out8, outSc, rows, padRows, ldx); return; }
      if (K == 768) { launchQuantFloatReg<768>(x, out8, outSc, rows, padRows, ldx); return; }
    }
  }
#endif
  if (padRows <= 512) {
    quantRowI8K<TX, 1><<<padRows, 32, 0, STREAM>>>(x, out8, outSc, rows, padRows, K, ldx);
  } else if (padRows <= 1024) {
    quantRowI8K<TX, 2><<<(padRows + 1) / 2, 64, 0, STREAM>>>(x, out8, outSc, rows, padRows, K, ldx);
  } else {
    quantRowI8K<TX, 4><<<(padRows + 3) / 4, 128, 0, STREAM>>>(x, out8, outSc, rows, padRows, K, ldx);
  }
}

#if OL80_HAS_I8_V3
// Double-occupancy 8-warp (256-thr) sm_80+ INT8 IMMA GEMM V3 (mma.sync.m16n8k32):
// - 8-warp 128x128 (WM=2, WN=4 -> 64x32 warp tile, MI=4, NJ=4): <= 128 regs, 48 KB SMEM -> 2 CTAs/SM = 16 warps/SM
//   (2x W3B V2 warp occupancy for full latency hiding, 4 IMMAs/LDSM on B, half the wSc loads, 0 B spills!).
// - Also supports 8-warp 128x64 (WM=4, WN=2, 96 regs, 36 KB -> 3 CTAs/SM) and 4-warp 64x64/32x64 (WM=2, WN=2).
// - Exact zero-I2F fi64Fast epilogue when FAST_I2F=true (K <= 256, |acc| <= 4.13M < 2^22), __int2float_rn for K > 256.
// - Bank-conflict-free SMEM-staged 128-bit coalesced epilogue (zero double-rounding for float or HAS_BETA).
// - Strict Rule-1 NaN/Inf propagation (xSc[r] or wSc[c] == qNaN propagates through 0.f * qNaN).
template <int BM, int BN, int WM, int WN, int ST, class TOUT, bool HAS_BETA, bool FAST_I2F, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
ofoldI8Gemm80V3K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
                 const int8_t* __restrict__ wt, const float* __restrict__ wSc,
                 TOUT* __restrict__ out, const float* __restrict__ bias,
                 int rows, int K, int N, int ldy, float beta) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 64;
  constexpr int NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM;
  constexpr int WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  constexpr int ROWS_PER_STEP = NTHR / 4;
  constexpr int NPA = BM / ROWS_PER_STEP;
  constexpr int NPB = BN / ROWS_PER_STEP;
  constexpr uint32_t STEP_SM_BYTES = (uint32_t)(ROWS_PER_STEP * BK);
  static_assert((WM == 2 || WM == 4) && WARP_M % 16 == 0 && WARP_N % 16 == 0, "I8V3 tile multiples");
  static_assert((NJ / 2) % 2 == 0, "even NJ/2 for b[0] loop invariant");
  static_assert(BM % ROWS_PER_STEP == 0 && BN % ROWS_PER_STEP == 0, "exact cp.async row steps");

  __shared__ __align__(16) uint8_t smem[ST * (BM + BN) * BK];
  const uint32_t smBase = su32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;

  int m0, n0;
  tileCoords80(rows, N, BM, BN, m0, n0);

  const int kc = K >> 6;
  const int c16 = tid & 3;
  const int r0 = tid >> 2;
  const uint32_t smA0 = smBase + (uint32_t)sw64(r0, c16);

  const int8_t* gA[NPA];
  int szA[NPA];
#pragma unroll
  for (int p = 0; p < NPA; ++p) {
    const int gr = m0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gr < rows);
    szA[p] = ok ? 16 : 0;
    gA[p] = x + (size_t)(ok ? gr : 0) * (size_t)K + (c16 << 4);
  }
  const int8_t* gB[NPB];
  int szB[NPB];
#pragma unroll
  for (int p = 0; p < NPB; ++p) {
    const int gn = n0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gn < N);
    szB[p] = ok ? 16 : 0;
    gB[p] = wt + (size_t)(ok ? gn : 0) * (size_t)K + (c16 << 4);
  }

  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueAll = [&]() {
    const uint32_t dst = smA0 + wrOff;
#pragma unroll
    for (int p = 0; p < NPA; ++p) {
      cp16_sz(dst + (uint32_t)p * STEP_SM_BYTES, gA[p], szA[p]);
      gA[p] += BK;
    }
#pragma unroll
    for (int p = 0; p < NPB; ++p) {
      cp16_sz(dst + (uint32_t)(BM * BK) + (uint32_t)p * STEP_SM_BYTES, gB[p], szB[p]);
      gB[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);
  asm("" : "+r"(aSm0), "+r"(aSm1), "+r"(bSm0), "+r"(bSm1));

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueAll(); cp_commit(); }

  cp_wait<ST - 2>();
  __syncthreads();

  uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + (uint32_t)(i * 1024));
  ldsm4(b[0], bSm0);

  for (int k = 0; k < kc; ++k) {
    if (k + ST - 1 < kc) issueAll();
    cp_commit();

#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }

    const uint32_t curRd = rdOff;
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;

    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) {
        ldsm4(b[cur ^ 1], bSm1 + curRd + (uint32_t)((jj + 1) * 1024));
      } else if (k + 1 < kc) {
        cp_wait<ST - 2>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[cur ^ 1], bSm0 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int tig = lane & 3;
  constexpr int EP_STRIDE = BN + 8;

  float rSc0[MI], rSc1[MI];
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int gr0 = m0 + wm * WARP_M + i * 16 + g;
    const int gr1 = gr0 + 8;
    rSc0[i] = (gr0 < rows) ? xSc[gr0] : 0.f;
    rSc1[i] = (gr1 < rows) ? xSc[gr1] : 0.f;
  }

  auto i2f = [](int v) -> float {
    if constexpr (FAST_I2F) return fi64Fast(v);
    else return __int2float_rn(v);
  };

  if constexpr (std::is_same_v<TOUT, half> && !HAS_BETA) {
    half* sOut = reinterpret_cast<half*>(smem);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int lc = wn * WARP_N + j * 8 + tig * 2;
      const int gc = n0 + lc;
      const float ws0 = (gc < N) ? wSc[gc] : 0.f;
      const float ws1 = (gc + 1 < N) ? wSc[gc + 1] : 0.f;
      const float b0v = (bias && gc < N) ? bias[gc] : 0.f;
      const float b1v = (bias && gc + 1 < N) ? bias[gc + 1] : 0.f;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int lr0 = wm * WARP_M + i * 16 + g;
        const float v0 = fmaf(i2f(acc[i][j][0]), rSc0[i] * ws0, b0v);
        const float v1 = fmaf(i2f(acc[i][j][1]), rSc0[i] * ws1, b1v);
        const float v2 = fmaf(i2f(acc[i][j][2]), rSc1[i] * ws0, b0v);
        const float v3 = fmaf(i2f(acc[i][j][3]), rSc1[i] * ws1, b1v);
        *reinterpret_cast<__half2*>(sOut + lr0 * EP_STRIDE + lc) = __floats2half2_rn(v0, v1);
        *reinterpret_cast<__half2*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2half2_rn(v2, v3);
      }
    }
    __syncthreads();
    constexpr int TPR = BN / 8;
    constexpr int RPR = NTHR / TPR;
    const int wc8 = (tid & (TPR - 1)) * 8;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc8;
    const bool vecOk = (gc + 8 <= N) && ((ldy & 7) == 0) && (((uintptr_t)out & 15u) == 0);
#pragma unroll
    for (int rr = wr0; rr < BM; rr += RPR) {
      const int gr = m0 + rr;
      if (gr < rows) {
        if (vecOk) {
          *reinterpret_cast<uint4*>(out + (size_t)gr * (size_t)ldy + (size_t)gc) =
              *reinterpret_cast<const uint4*>(sOut + rr * EP_STRIDE + wc8);
        } else {
          const half* srcH = sOut + rr * EP_STRIDE + wc8;
          half* dstH = out + (size_t)gr * (size_t)ldy + (size_t)gc;
#pragma unroll
          for (int u = 0; u < 8; ++u) if (gc + u < N) dstH[u] = srcH[u];
        }
      }
    }
  } else {
    constexpr int HALF_BM = BM / 2;
    constexpr int WM_PER_HALF = WM / 2;
    float* sOutF = reinterpret_cast<float*>(smem);
    constexpr int TPR = BN / 4;
    constexpr int RPR = NTHR / TPR;
    const int wc4 = (tid & (TPR - 1)) * 4;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc4;
    constexpr uintptr_t alignMask = std::is_same_v<TOUT, float> ? 15u : 7u;
    const bool vecOk = (gc + 4 <= N) && ((ldy & 3) == 0) && (((uintptr_t)out & alignMask) == 0);
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
      if (mh > 0) __syncthreads();
      if ((wm / WM_PER_HALF) == mh) {
        const int localWm = wm % WM_PER_HALF;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int lc = wn * WARP_N + j * 8 + tig * 2;
          const int gcj = n0 + lc;
          const float ws0 = (gcj < N) ? wSc[gcj] : 0.f;
          const float ws1 = (gcj + 1 < N) ? wSc[gcj + 1] : 0.f;
          const float b0v = (bias && gcj < N) ? bias[gcj] : 0.f;
          const float b1v = (bias && gcj + 1 < N) ? bias[gcj + 1] : 0.f;
#pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int lr0 = localWm * WARP_M + i * 16 + g;
            const float v0 = fmaf(i2f(acc[i][j][0]), rSc0[i] * ws0, b0v);
            const float v1 = fmaf(i2f(acc[i][j][1]), rSc0[i] * ws1, b1v);
            const float v2 = fmaf(i2f(acc[i][j][2]), rSc1[i] * ws0, b0v);
            const float v3 = fmaf(i2f(acc[i][j][3]), rSc1[i] * ws1, b1v);
            *reinterpret_cast<float2*>(sOutF + lr0 * EP_STRIDE + lc) = make_float2(v0, v1);
            *reinterpret_cast<float2*>(sOutF + (lr0 + 8) * EP_STRIDE + lc) = make_float2(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int rr = wr0; rr < HALF_BM; rr += RPR) {
        const int gr = m0 + mh * HALF_BM + rr;
        if (gr < rows) {
          float4 fv = *reinterpret_cast<const float4*>(sOutF + rr * EP_STRIDE + wc4);
          if (vecOk) {
            if constexpr (std::is_same_v<TOUT, float>) {
              float4* dst = reinterpret_cast<float4*>(out + (size_t)gr * (size_t)ldy + (size_t)gc);
              if constexpr (HAS_BETA) {
                const float4 ov = *dst;
                fv.x += beta * ov.x; fv.y += beta * ov.y; fv.z += beta * ov.z; fv.w += beta * ov.w;
              }
              *dst = fv;
            } else {
              uint2* dst = reinterpret_cast<uint2*>(out + (size_t)gr * (size_t)ldy + (size_t)gc);
              if constexpr (HAS_BETA) {
                const uint2 ou = *dst;
                const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ou.x));
                const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ou.y));
                fv.x += beta * o01.x; fv.y += beta * o01.y; fv.z += beta * o23.x; fv.w += beta * o23.y;
              }
              uint2 u; u.x = packH2(fv.x, fv.y); u.y = packH2(fv.z, fv.w);
              *dst = u;
            }
          } else {
            TOUT* dst = out + (size_t)gr * (size_t)ldy + (size_t)gc;
            const float fArr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              if (gc + u < N) {
                float v = fArr[u];
                if constexpr (HAS_BETA) v += beta * ldf1(dst[u]);
                dst[u] = stf<TOUT>(v);
              }
            }
          }
        }
      }
    }
  }
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)bias; (void)rows; (void)K; (void)N; (void)ldy; (void)beta;
  __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_LIN80_I8_V3

#if LF_OFOLD_LIN80_I8_V2
// High-throughput sm_80+ INT8 IMMA GEMM V2 (mma.sync.m16n8k32):
// - 4-warp (128-thr) 64x64 warp-tile (for 128x128) -> 4.0 IMMAs/LDSM, ~39% IMMA in K-loop, 210 regs, 48 KB SMEM -> 2 CTAs/SM.
// - Single smA0 base + immediate SMEM offsets + pre-clamped pointers -> zero sw64 remat, zero duplicate LDGSTS.
// - Adaptive L2 tile swizzle (GM=1 for N<=512, GM=8 for N>512).
// - Bank-conflict-free SMEM-staged 128-bit coalesced epilogue (eliminates 2x partial-sector write amplification).
// - Strict Rule-1 NaN/Inf propagation (xSc[r] or wSc[c] == qNaN propagates through __int2float_rn(0) * qNaN).
template <int BM, int BN, int WM, int WN, int ST, class TOUT, bool HAS_BETA, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
ofoldI8Gemm80V2K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
                 const int8_t* __restrict__ wt, const float* __restrict__ wSc,
                 TOUT* __restrict__ out, const float* __restrict__ bias,
                 int rows, int K, int N, int ldy, float beta) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 64;
  constexpr int NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM;
  constexpr int WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  constexpr int ROWS_PER_STEP = NTHR / 4;
  constexpr int NPA = BM / ROWS_PER_STEP;
  constexpr int NPB = BN / ROWS_PER_STEP;
  constexpr uint32_t STEP_SM_BYTES = (uint32_t)(ROWS_PER_STEP * BK);
  static_assert(WM == 2 && WARP_M % 16 == 0 && WARP_N % 16 == 0, "I8V2 tile multiples");
  static_assert((NJ / 2) % 2 == 0, "even NJ/2 for b[0] loop invariant");
  static_assert(BM % ROWS_PER_STEP == 0 && BN % ROWS_PER_STEP == 0, "exact cp.async row steps");

  __shared__ __align__(16) uint8_t smem[ST * (BM + BN) * BK];
  const uint32_t smBase = su32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;

  int m0, n0;
  tileCoords80(rows, N, BM, BN, m0, n0);

  const int kc = K >> 6;
  const int c16 = tid & 3;
  const int r0 = tid >> 2;
  const uint32_t smA0 = smBase + (uint32_t)sw64(r0, c16);

  const int8_t* gA[NPA];
  int szA[NPA];
#pragma unroll
  for (int p = 0; p < NPA; ++p) {
    const int gr = m0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gr < rows);
    szA[p] = ok ? 16 : 0;
    gA[p] = x + (size_t)(ok ? gr : 0) * (size_t)K + (c16 << 4);
  }
  const int8_t* gB[NPB];
  int szB[NPB];
#pragma unroll
  for (int p = 0; p < NPB; ++p) {
    const int gn = n0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gn < N);
    szB[p] = ok ? 16 : 0;
    gB[p] = wt + (size_t)(ok ? gn : 0) * (size_t)K + (c16 << 4);
  }

  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueAll = [&]() {
    const uint32_t dst = smA0 + wrOff;
#pragma unroll
    for (int p = 0; p < NPA; ++p) {
      cp16_sz(dst + (uint32_t)p * STEP_SM_BYTES, gA[p], szA[p]);
      gA[p] += BK;
    }
#pragma unroll
    for (int p = 0; p < NPB; ++p) {
      cp16_sz(dst + (uint32_t)(BM * BK) + (uint32_t)p * STEP_SM_BYTES, gB[p], szB[p]);
      gB[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);
  asm("" : "+r"(aSm0), "+r"(aSm1), "+r"(bSm0), "+r"(bSm1));

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueAll(); cp_commit(); }

  cp_wait<ST - 2>();
  __syncthreads();

  uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + (uint32_t)(i * 1024));
  ldsm4(b[0], bSm0);

  for (int k = 0; k < kc; ++k) {
    if (k + ST - 1 < kc) issueAll();
    cp_commit();

#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }

    const uint32_t curRd = rdOff;
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;

    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) {
        ldsm4(b[cur ^ 1], bSm1 + curRd + (uint32_t)((jj + 1) * 1024));
      } else if (k + 1 < kc) {
        cp_wait<ST - 2>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[cur ^ 1], bSm0 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int tig = lane & 3;
  constexpr int EP_STRIDE = BN + 8;

  float rSc0[MI], rSc1[MI];
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int gr0 = m0 + wm * WARP_M + i * 16 + g;
    const int gr1 = gr0 + 8;
    rSc0[i] = (gr0 < rows) ? xSc[gr0] : 0.f;
    rSc1[i] = (gr1 < rows) ? xSc[gr1] : 0.f;
  }

  if constexpr (std::is_same_v<TOUT, half> && !HAS_BETA) {
    half* sOut = reinterpret_cast<half*>(smem);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int lc = wn * WARP_N + j * 8 + tig * 2;
      const int gc = n0 + lc;
      const float ws0 = (gc < N) ? wSc[gc] : 0.f;
      const float ws1 = (gc + 1 < N) ? wSc[gc + 1] : 0.f;
      const float b0v = (bias && gc < N) ? bias[gc] : 0.f;
      const float b1v = (bias && gc + 1 < N) ? bias[gc + 1] : 0.f;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int lr0 = wm * WARP_M + i * 16 + g;
        const float v0 = __int2float_rn(acc[i][j][0]) * (rSc0[i] * ws0) + b0v;
        const float v1 = __int2float_rn(acc[i][j][1]) * (rSc0[i] * ws1) + b1v;
        const float v2 = __int2float_rn(acc[i][j][2]) * (rSc1[i] * ws0) + b0v;
        const float v3 = __int2float_rn(acc[i][j][3]) * (rSc1[i] * ws1) + b1v;
        *reinterpret_cast<__half2*>(sOut + lr0 * EP_STRIDE + lc) = __floats2half2_rn(v0, v1);
        *reinterpret_cast<__half2*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2half2_rn(v2, v3);
      }
    }
    __syncthreads();
    constexpr int TPR = BN / 8;
    constexpr int RPR = NTHR / TPR;
    const int wc8 = (tid & (TPR - 1)) * 8;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc8;
    const bool vecOk = (gc + 8 <= N) && ((ldy & 7) == 0) && (((uintptr_t)out & 15u) == 0);
#pragma unroll
    for (int rr = wr0; rr < BM; rr += RPR) {
      const int gr = m0 + rr;
      if (gr < rows) {
        if (vecOk) {
          *reinterpret_cast<uint4*>(out + (size_t)gr * (size_t)ldy + (size_t)gc) =
              *reinterpret_cast<const uint4*>(sOut + rr * EP_STRIDE + wc8);
        } else {
          const half* srcH = sOut + rr * EP_STRIDE + wc8;
          half* dstH = out + (size_t)gr * (size_t)ldy + (size_t)gc;
#pragma unroll
          for (int u = 0; u < 8; ++u) if (gc + u < N) dstH[u] = srcH[u];
        }
      }
    }
  } else {
    // 2-pass FP32 SMEM epilogue (wm == 0 then wm == 1): zero double-rounding for float or beta != 0!
    float* sOutF = reinterpret_cast<float*>(smem);
    constexpr int TPR = BN / 4;
    constexpr int RPR = NTHR / TPR;
    const int wc4 = (tid & (TPR - 1)) * 4;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc4;
    constexpr uintptr_t alignMask = std::is_same_v<TOUT, float> ? 15u : 7u;
    const bool vecOk = (gc + 4 <= N) && ((ldy & 3) == 0) && (((uintptr_t)out & alignMask) == 0);
#pragma unroll
    for (int mh = 0; mh < WM; ++mh) {
      if (mh > 0) __syncthreads();
      if (wm == mh) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int lc = wn * WARP_N + j * 8 + tig * 2;
          const int gcj = n0 + lc;
          const float ws0 = (gcj < N) ? wSc[gcj] : 0.f;
          const float ws1 = (gcj + 1 < N) ? wSc[gcj + 1] : 0.f;
          const float b0v = (bias && gcj < N) ? bias[gcj] : 0.f;
          const float b1v = (bias && gcj + 1 < N) ? bias[gcj + 1] : 0.f;
#pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int lr0 = i * 16 + g;
            const float v0 = __int2float_rn(acc[i][j][0]) * (rSc0[i] * ws0) + b0v;
            const float v1 = __int2float_rn(acc[i][j][1]) * (rSc0[i] * ws1) + b1v;
            const float v2 = __int2float_rn(acc[i][j][2]) * (rSc1[i] * ws0) + b0v;
            const float v3 = __int2float_rn(acc[i][j][3]) * (rSc1[i] * ws1) + b1v;
            *reinterpret_cast<float2*>(sOutF + lr0 * EP_STRIDE + lc) = make_float2(v0, v1);
            *reinterpret_cast<float2*>(sOutF + (lr0 + 8) * EP_STRIDE + lc) = make_float2(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int rr = wr0; rr < WARP_M; rr += RPR) {
        const int gr = m0 + mh * WARP_M + rr;
        if (gr < rows) {
          float4 fv = *reinterpret_cast<const float4*>(sOutF + rr * EP_STRIDE + wc4);
          if (vecOk) {
            if constexpr (std::is_same_v<TOUT, float>) {
              float4* dst = reinterpret_cast<float4*>(out + (size_t)gr * (size_t)ldy + (size_t)gc);
              if constexpr (HAS_BETA) {
                const float4 ov = *dst;
                fv.x += beta * ov.x; fv.y += beta * ov.y; fv.z += beta * ov.z; fv.w += beta * ov.w;
              }
              *dst = fv;
            } else {
              uint2* dst = reinterpret_cast<uint2*>(out + (size_t)gr * (size_t)ldy + (size_t)gc);
              if constexpr (HAS_BETA) {
                const uint2 ou = *dst;
                const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ou.x));
                const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ou.y));
                fv.x += beta * o01.x; fv.y += beta * o01.y; fv.z += beta * o23.x; fv.w += beta * o23.y;
              }
              uint2 u; u.x = packH2(fv.x, fv.y); u.y = packH2(fv.z, fv.w);
              *dst = u;
            }
          } else {
            TOUT* dst = out + (size_t)gr * (size_t)ldy + (size_t)gc;
            const float fArr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              if (gc + u < N) {
                float v = fArr[u];
                if constexpr (HAS_BETA) v += beta * ldf1(dst[u]);
                dst[u] = stf<TOUT>(v);
              }
            }
          }
        }
      }
    }
  }
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)bias; (void)rows; (void)K; (void)N; (void)ldy; (void)beta;
  __trap();
#endif
}
#else
;
#endif
#endif  // LF_OFOLD_LIN80_I8_V2

// Fused sm_80+ INT8 IMMA GEMM (mma.sync.m16n8k32.row.col.s32.s8.s8.s32) with in-register dequant + bias + beta
// directly to float or half output. Zero int32 HBM buffer, <= 48 KB static SMEM (>= 2 CTAs/SM on sm_80 & sm_86),
// 0 B stack/spills, handles arbitrary odd M and arbitrary N % 16 == 0, K % 64 == 0.
template <int BM, int BN, int WM, int WN, int ST, class TOUT, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
ofoldI8Gemm80K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
               const int8_t* __restrict__ wt, const float* __restrict__ wSc,
               TOUT* __restrict__ out, const float* __restrict__ bias,
               int rows, int K, int N, int ldy, float beta) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 64;
  constexpr int NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM;
  constexpr int WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  constexpr int NP = ((BM + BN) * 4) / NTHR;
  static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile multiples");
  static_assert(((BM + BN) * 4) % NTHR == 0, "exact cp.async pieces");

  __shared__ __align__(16) uint8_t smem[ST * (BM + BN) * BK];
  const uint32_t smBase = su32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;
  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  const int kc = K >> 6;
  const int c16 = tid & 3;

  uint32_t smDst[NP];
  const int8_t* gPtr[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p;
    const int row = piece >> 2;
    smDst[p] = smBase + (uint32_t)sw64(row, c16);
    if (row < BM) {
      const int r = m0 + row;
      valid[p] = (r < rows);
      gPtr[p] = x + (size_t)(valid[p] ? r : 0) * (size_t)K + (c16 << 4);
    } else {
      const int nc = n0 + row - BM;
      valid[p] = (nc < N);
      gPtr[p] = wt + (size_t)(valid[p] ? nc : 0) * (size_t)K + (c16 << 4);
    }
  }

  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueNext = [&]() {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      cp16(smDst[p] + wrOff, gPtr[p], valid[p]);
      gPtr[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  const uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  const uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  const uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  const uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueNext(); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issueNext();
    cp_commit();

    uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
    ldsm4(b[0], bSm0 + rdOff);
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + rdOff + (uint32_t)((jj + 1) * 1024));
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
  }
  cp_wait<0>();

  // In-register dequant + optional bias + optional beta residual + coalesced 2-wide stores.
  // Rule-1 NaN/Inf propagation: if xSc[r] or wSc[c] is qNaN, __int2float_rn(0) * qNaN == qNaN!
  const int g = lane >> 2;
  const int tig = lane & 3;
  float rSc0[MI], rSc1[MI];
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int r0 = m0 + wm * WARP_M + i * 16 + g;
    const int r1 = r0 + 8;
    rSc0[i] = (r0 < rows) ? xSc[r0] : 0.f;
    rSc1[i] = (r1 < rows) ? xSc[r1] : 0.f;
  }
  const bool vecAligned = ((ldy & 1) == 0) &&
                          (std::is_same_v<TOUT, float> ? (((uintptr_t)out & 7u) == 0) : (((uintptr_t)out & 3u) == 0));

#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int c0 = n0 + wn * WARP_N + j * 8 + tig * 2;
    if (c0 >= N) continue;
    const bool hasC1 = (c0 + 1 < N);
    const float ws0 = wSc[c0];
    const float ws1 = hasC1 ? wSc[c0 + 1] : 0.f;
    const float b0 = bias ? bias[c0] : 0.f;
    const float b1 = (bias && hasC1) ? bias[c0 + 1] : 0.f;

#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const int r1 = r0 + 8;
      if (r0 < rows) {
        float v0 = __int2float_rn(acc[i][j][0]) * (rSc0[i] * ws0) + b0;
        float v1 = hasC1 ? (__int2float_rn(acc[i][j][1]) * (rSc0[i] * ws1) + b1) : 0.f;
        TOUT* dst0 = out + (size_t)r0 * (size_t)ldy + (size_t)c0;
        if (beta != 0.f) {
          v0 += beta * ldf1(dst0[0]);
          if (hasC1) v1 += beta * ldf1(dst0[1]);
        }
        if (hasC1 && vecAligned) {
          if constexpr (std::is_same_v<TOUT, float>) {
            *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
          } else {
            *reinterpret_cast<__half2*>(dst0) = __floats2half2_rn(v0, v1);
          }
        } else {
          dst0[0] = stf<TOUT>(v0);
          if (hasC1) dst0[1] = stf<TOUT>(v1);
        }
      }
      if (r1 < rows) {
        float v2 = __int2float_rn(acc[i][j][2]) * (rSc1[i] * ws0) + b0;
        float v3 = hasC1 ? (__int2float_rn(acc[i][j][3]) * (rSc1[i] * ws1) + b1) : 0.f;
        TOUT* dst1 = out + (size_t)r1 * (size_t)ldy + (size_t)c0;
        if (beta != 0.f) {
          v2 += beta * ldf1(dst1[0]);
          if (hasC1) v3 += beta * ldf1(dst1[1]);
        }
        if (hasC1 && vecAligned) {
          if constexpr (std::is_same_v<TOUT, float>) {
            *reinterpret_cast<float2*>(dst1) = make_float2(v2, v3);
          } else {
            *reinterpret_cast<__half2*>(dst1) = __floats2half2_rn(v2, v3);
          }
        } else {
          dst1[0] = stf<TOUT>(v2);
          if (hasC1) dst1[1] = stf<TOUT>(v3);
        }
      }
    }
  }
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)bias; (void)rows; (void)K; (void)N; (void)ldy; (void)beta;
  __trap();
#endif
}
#else
;
#endif

// Vectorized INT32 -> float / half dequant (+ optional bias + optional beta residual) epilogue for cublasLtMatmul INT8.
// Strict Rule-1 NaN/Inf propagation (xSc[r] * wSc[c] propagates qNaN even when int32 acc == 0).
template <class TOUT>
__global__ void __launch_bounds__(256)
dequantI32Vec4K(const int32_t* __restrict__ acc, const float* __restrict__ xSc, const float* __restrict__ wSc,
                const float* __restrict__ bias, TOUT* __restrict__ out, size_t rows, int N4, int ldy4, float beta) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)N4) return;
  const size_t r = t / (size_t)N4;
  const int c4 = (int)(t - r * (size_t)N4);
  const float rs = xSc[r];
  const int4 iv = reinterpret_cast<const int4*>(acc)[t];
  const float4 ws = reinterpret_cast<const float4*>(wSc)[c4];
  float v0 = __int2float_rn(iv.x) * (rs * ws.x);
  float v1 = __int2float_rn(iv.y) * (rs * ws.y);
  float v2 = __int2float_rn(iv.z) * (rs * ws.z);
  float v3 = __int2float_rn(iv.w) * (rs * ws.w);
  if (bias) {
    const float4 bv = reinterpret_cast<const float4*>(bias)[c4];
    v0 += bv.x; v1 += bv.y; v2 += bv.z; v3 += bv.w;
  }
  const size_t outIdx = r * (size_t)ldy4 + (size_t)c4;
  if constexpr (std::is_same_v<TOUT, float>) {
    float4* dst = reinterpret_cast<float4*>(out) + outIdx;
    if (beta != 0.f) {
      const float4 ov = *dst;
      v0 += beta * ov.x; v1 += beta * ov.y; v2 += beta * ov.z; v3 += beta * ov.w;
    }
    *dst = make_float4(v0, v1, v2, v3);
  } else {
    uint2* dst = reinterpret_cast<uint2*>(out) + outIdx;
    if (beta != 0.f) {
      const uint2 ou = *dst;
      const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ou.x));
      const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ou.y));
      v0 += beta * o01.x; v1 += beta * o01.y; v2 += beta * o23.x; v3 += beta * o23.y;
    }
    uint2 u;
    u.x = packH2(v0, v1);
    u.y = packH2(v2, v3);
    *dst = u;
  }
}
#else
;
#endif

template <class TOUT>
__global__ void __launch_bounds__(256)
dequantI32ScalarK(const int32_t* __restrict__ acc, const float* __restrict__ xSc, const float* __restrict__ wSc,
                  const float* __restrict__ bias, TOUT* __restrict__ out, size_t rows, int N, int ldy, float beta) 
#if LF_OFOLD_OWN(9)
{
  if constexpr (skipRuntimeI8) LF_TRAP
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)N) return;
  const size_t r = t / (size_t)N;
  const int c = (int)(t - r * (size_t)N);
  float v = __int2float_rn(acc[t]) * (xSc[r] * wSc[c]) + (bias ? bias[c] : 0.f);
  TOUT* dst = out + r * (size_t)ldy + (size_t)c;
  if (beta != 0.f) v += beta * ldf1(*dst);
  *dst = stf<TOUT>(v);
}
#else
;
#endif

template <class TOUT>
inline void launchDequantI32(const int32_t* acc, const float* xSc, const float* wSc, const float* bias,
                             TOUT* out, size_t rows, int N, int ldy, float beta) {
  if (!rows || !N) return;
  constexpr uintptr_t outAlign = std::is_same_v<TOUT, float> ? 15u : 7u;
  if ((N & 3) == 0 && (ldy & 3) == 0 &&
      ((((uintptr_t)acc | (uintptr_t)wSc) & 15u) == 0) &&
      (!bias || (((uintptr_t)bias & 15u) == 0)) &&
      (((uintptr_t)out & outAlign) == 0)) {
    const int N4 = N >> 2;
    dequantI32Vec4K<TOUT><<<blocks(rows * (size_t)N4), 256, 0, STREAM>>>(acc, xSc, wSc, bias, out, rows, N4, ldy >> 2, beta);
  } else {
    dequantI32ScalarK<TOUT><<<blocks(rows * (size_t)N), 256, 0, STREAM>>>(acc, xSc, wSc, bias, out, rows, N, ldy, beta);
  }
}

#endif  // OL80_HAS_I8

// ---------------------------------------------------------------- 3b. Native sm_80 INT8 IMMA TriMult Contraction (-DLF_OFOLD_TRIMULT80_I8=1)
#if LF_OFOLD_TRIMULT80_I8

// 1-pass register-cached TriGatePerm8I8LROutRegK (outgoing):
// Reads lr4 [nr, T, 4*Hm] ONCE (16 channels = 32B sector per k), computes L & R in registers,
// reduces per-(h,r) absmax (Rule-1 NaN/Inf safe), quantizes and transposes into [Hm, T, Kp] int8 + [Hm, T] scales.
// MAX_S = 16 for T <= 512 (64 regs, 0 B stack/spills), MAX_S = 32 for T <= 1024 (96 regs, 0 B stack/spills).
template <int MAX_S>
__global__ void __launch_bounds__(256, 2)
triGatePerm8I8LROutRegK(int8_t* __restrict__ aI8, float* __restrict__ aSc,
                        int8_t* __restrict__ bI8, float* __restrict__ bSc,
                        const half* __restrict__ lr4, const float* __restrict__ mask2,
                        int r0, int nr, int T, int Kp, int Hm) 
#if LF_OFOLD_OWN(9)
{
  __shared__ uint32_t sMaxL[32][16];
  __shared__ uint32_t sMaxR[32][16];
  __shared__ float sQScL[16];
  __shared__ float sQScR[16];
  __shared__ int8_t smL[32][18];
  __shared__ int8_t smR[32][18];

  const int tid = (int)threadIdx.x;
  const int tx = tid & 7;      // 0..7 -> channels 2*tx, 2*tx+1
  const int ty = tid >> 3;     // 0..31 -> k stride 32
  const int dr = (int)blockIdx.y;
  const int r = r0 + dr;
  const int h0 = (int)blockIdx.x * 16;
  if (dr >= nr || r >= T || h0 >= Hm) return;

  const int stride4 = 4 * Hm;
  const half* rowBase = lr4 + (size_t)dr * (size_t)T * (size_t)stride4 + (size_t)(h0 + 2 * tx);
  const float* mRow = mask2 ? (mask2 + (size_t)r * (size_t)T) : nullptr;

  __half2 regL[MAX_S];
  __half2 regR[MAX_S];
  uint32_t maxL0 = 0u, maxL1 = 0u, maxR0 = 0u, maxR1 = 0u;
#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    const int k = s * 32 + ty;
    if (k < T) {
      const float m = mRow ? mRow[k] : 1.f;
      const half* p = rowBase + (size_t)k * (size_t)stride4;
      const float2 lf  = __half22float2(*reinterpret_cast<const __half2*>(p));
      const float2 lgf = __half22float2(*reinterpret_cast<const __half2*>(p + Hm));
      const float2 rf  = __half22float2(*reinterpret_cast<const __half2*>(p + 2 * Hm));
      const float2 rgf = __half22float2(*reinterpret_cast<const __half2*>(p + 3 * Hm));
      const float l0 = lf.x * sigmFast(lgf.x) * m;
      const float l1 = lf.y * sigmFast(lgf.y) * m;
      const float r0v = rf.x * sigmFast(rgf.x) * m;
      const float r1v = rf.y * sigmFast(rgf.y) * m;
      const __half2 hL = __floats2half2_rn(l0, l1);
      const __half2 hR = __floats2half2_rn(r0v, r1v);
      regL[s] = hL;
      regR[s] = hR;
      const uint32_t uL = *reinterpret_cast<const uint32_t*>(&hL);
      const uint32_t uR = *reinterpret_cast<const uint32_t*>(&hR);
      maxL0 = max(maxL0, uL & 0x7fffu);
      maxL1 = max(maxL1, (uL >> 16) & 0x7fffu);
      maxR0 = max(maxR0, uR & 0x7fffu);
      maxR1 = max(maxR1, (uR >> 16) & 0x7fffu);
    } else {
      regL[s] = __floats2half2_rn(0.f, 0.f);
      regR[s] = __floats2half2_rn(0.f, 0.f);
    }
  }
  sMaxL[ty][2 * tx]     = maxL0;
  sMaxL[ty][2 * tx + 1] = maxL1;
  sMaxR[ty][2 * tx]     = maxR0;
  sMaxR[ty][2 * tx + 1] = maxR1;
  __syncthreads();

  if (tid < 16) {
    uint32_t uL = 0u, uR = 0u;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      uL = max(uL, sMaxL[t][tid]);
      uR = max(uR, sMaxR[t][tid]);
    }
    const bool nfL = (uL >= 0x7c00u), okL = (!nfL) && (uL != 0u);
    const bool nfR = (uR >= 0x7c00u), okR = (!nfR) && (uR != 0u);
    const float fL = __half2float(__ushort_as_half((unsigned short)uL));
    const float fR = __half2float(__ushort_as_half((unsigned short)uR));
    sQScL[tid] = okL ? __fdiv_rn(127.f, fL) : 0.f;
    sQScR[tid] = okR ? __fdiv_rn(127.f, fR) : 0.f;
    const int h = h0 + tid;
    if (h < Hm) {
      aSc[(size_t)h * (size_t)T + (size_t)r] = nfL ? __uint_as_float(0x7fc00000u) : (okL ? fL * (1.f / 127.f) : 0.f);
      bSc[(size_t)h * (size_t)T + (size_t)r] = nfR ? __uint_as_float(0x7fc00000u) : (okR ? fR * (1.f / 127.f) : 0.f);
    }
  }
  __syncthreads();

  const float qL0 = sQScL[2 * tx], qL1 = sQScL[2 * tx + 1];
  const float qR0 = sQScR[2 * tx], qR1 = sQScR[2 * tx + 1];
  const size_t matStride = (size_t)T * (size_t)Kp;
  const int dhOut = tid >> 3;
  const int k4Out = (tid & 7) << 2;
  const int nPadSteps = Kp >> 5;
#pragma unroll
  for (int s = 0; s < MAX_S; ++s) {
    if (s < nPadSteps) {
      const float2 lf = __half22float2(regL[s]);
      const float2 rf = __half22float2(regR[s]);
      smL[ty][2 * tx]     = (qL0 != 0.f) ? (int8_t)(__float_as_uint(lf.x * qL0 + 12582912.f) & 255u) : (int8_t)0;
      smL[ty][2 * tx + 1] = (qL1 != 0.f) ? (int8_t)(__float_as_uint(lf.y * qL1 + 12582912.f) & 255u) : (int8_t)0;
      smR[ty][2 * tx]     = (qR0 != 0.f) ? (int8_t)(__float_as_uint(rf.x * qR0 + 12582912.f) & 255u) : (int8_t)0;
      smR[ty][2 * tx + 1] = (qR1 != 0.f) ? (int8_t)(__float_as_uint(rf.y * qR1 + 12582912.f) & 255u) : (int8_t)0;
      __syncthreads();
      if (tid < 128 && (h0 + dhOut) < Hm) {
        const int kOut = s * 32 + k4Out;
        const uint32_t pL = ((uint32_t)(uint8_t)smL[k4Out][dhOut]) |
                            ((uint32_t)(uint8_t)smL[k4Out + 1][dhOut] << 8) |
                            ((uint32_t)(uint8_t)smL[k4Out + 2][dhOut] << 16) |
                            ((uint32_t)(uint8_t)smL[k4Out + 3][dhOut] << 24);
        const uint32_t pR = ((uint32_t)(uint8_t)smR[k4Out][dhOut]) |
                            ((uint32_t)(uint8_t)smR[k4Out + 1][dhOut] << 8) |
                            ((uint32_t)(uint8_t)smR[k4Out + 2][dhOut] << 16) |
                            ((uint32_t)(uint8_t)smR[k4Out + 3][dhOut] << 24);
        const size_t dstOff = (size_t)(h0 + dhOut) * matStride + (size_t)r * (size_t)Kp + (size_t)kOut;
        *reinterpret_cast<uint32_t*>(aI8 + dstOff) = pL;
        *reinterpret_cast<uint32_t*>(bI8 + dstOff) = pR;
      }
      __syncthreads();
    }
  }
}
#else
;
#endif

// General fallback TriGatePerm8I8LROutGenK for arbitrary T > 1024 (2-pass, 0 B stack/spills).
__global__ void __launch_bounds__(256, 4)
triGatePerm8I8LROutGenK(int8_t* __restrict__ aI8, float* __restrict__ aSc,
                        int8_t* __restrict__ bI8, float* __restrict__ bSc,
                        const half* __restrict__ lr4, const float* __restrict__ mask2,
                        int r0, int nr, int T, int Kp, int Hm) 
#if LF_OFOLD_OWN(9)
{
  __shared__ uint32_t sMaxL[8][32];
  __shared__ uint32_t sMaxR[8][32];
  __shared__ float sQScL[32];
  __shared__ float sQScR[32];
  __shared__ int8_t smL[32][36];
  __shared__ int8_t smR[32][36];
  __shared__ float mTile[32];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int dr = (int)blockIdx.y;
  const int r = r0 + dr;
  const int h0 = (int)blockIdx.x * 32;
  if (dr >= nr || r >= T || h0 >= Hm) return;

  const int stride4 = 4 * Hm;
  const half* rowBase = lr4 + (size_t)dr * (size_t)T * (size_t)stride4 + (size_t)h0;
  const float* mRow = mask2 ? (mask2 + (size_t)r * (size_t)T) : nullptr;
  const bool hValid = (h0 + lane < Hm);

  uint32_t maxL = 0u, maxR = 0u;
  for (int k = warp; k < T; k += 8) {
    if (hValid) {
      const float m = mRow ? mRow[k] : 1.f;
      const half* p = rowBase + (size_t)k * (size_t)stride4 + (size_t)lane;
      const float lv = __half2float(p[0]) * sigmFast(__half2float(p[Hm])) * m;
      const float rv = __half2float(p[2 * Hm]) * sigmFast(__half2float(p[3 * Hm])) * m;
      maxL = max(maxL, __float_as_uint(lv) & 0x7fffffffu);
      maxR = max(maxR, __float_as_uint(rv) & 0x7fffffffu);
    }
  }
  sMaxL[warp][lane] = maxL;
  sMaxR[warp][lane] = maxR;
  __syncthreads();

  if (warp == 0) {
    uint32_t uL = sMaxL[0][lane], uR = sMaxR[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) { uL = max(uL, sMaxL[w][lane]); uR = max(uR, sMaxR[w][lane]); }
    const bool nfL = (uL >= 0x7f800000u), okL = (!nfL) && (uL > 0x0d800000u);
    const bool nfR = (uR >= 0x7f800000u), okR = (!nfR) && (uR > 0x0d800000u);
    const float fL = __uint_as_float(uL), fR = __uint_as_float(uR);
    sQScL[lane] = okL ? __fdiv_rn(127.f, fL) : 0.f;
    sQScR[lane] = okR ? __fdiv_rn(127.f, fR) : 0.f;
    if (hValid) {
      aSc[(size_t)(h0 + lane) * (size_t)T + (size_t)r] = nfL ? __uint_as_float(0x7fc00000u) : (okL ? fL * (1.f / 127.f) : 0.f);
      bSc[(size_t)(h0 + lane) * (size_t)T + (size_t)r] = nfR ? __uint_as_float(0x7fc00000u) : (okR ? fR * (1.f / 127.f) : 0.f);
    }
  }
  __syncthreads();

  const float qL = sQScL[lane], qR = sQScR[lane];
  const size_t matStride = (size_t)T * (size_t)Kp;
  const int dhOut = tid >> 3;
  const int k4Out = (tid & 7) << 2;
  for (int k0 = 0; k0 < Kp; k0 += 32) {
    if (tid < 32) {
      const int k = k0 + tid;
      mTile[tid] = (k < T) ? (mRow ? mRow[k] : 1.f) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int dk = warp; dk < 32; dk += 8) {
      const int k = k0 + dk;
      int8_t iL = 0, iR = 0;
      if (k < T && hValid) {
        const float m = mTile[dk];
        const half* p = rowBase + (size_t)k * (size_t)stride4 + (size_t)lane;
        const float lv = __half2float(p[0]) * sigmFast(__half2float(p[Hm])) * m;
        const float rv = __half2float(p[2 * Hm]) * sigmFast(__half2float(p[3 * Hm])) * m;
        iL = (qL != 0.f) ? (int8_t)(__float_as_uint(lv * qL + 12582912.f) & 255u) : (int8_t)0;
        iR = (qR != 0.f) ? (int8_t)(__float_as_uint(rv * qR + 12582912.f) & 255u) : (int8_t)0;
      }
      smL[dk][lane] = iL;
      smR[dk][lane] = iR;
    }
    __syncthreads();
    const int kOut = k0 + k4Out;
    if ((h0 + dhOut) < Hm && kOut + 4 <= Kp) {
      const uint32_t pL = ((uint32_t)(uint8_t)smL[k4Out][dhOut]) |
                          ((uint32_t)(uint8_t)smL[k4Out + 1][dhOut] << 8) |
                          ((uint32_t)(uint8_t)smL[k4Out + 2][dhOut] << 16) |
                          ((uint32_t)(uint8_t)smL[k4Out + 3][dhOut] << 24);
      const uint32_t pR = ((uint32_t)(uint8_t)smR[k4Out][dhOut]) |
                          ((uint32_t)(uint8_t)smR[k4Out + 1][dhOut] << 8) |
                          ((uint32_t)(uint8_t)smR[k4Out + 2][dhOut] << 16) |
                          ((uint32_t)(uint8_t)smR[k4Out + 3][dhOut] << 24);
      const size_t dstOff = (size_t)(h0 + dhOut) * matStride + (size_t)r * (size_t)Kp + (size_t)kOut;
      *reinterpret_cast<uint32_t*>(aI8 + dstOff) = pL;
      *reinterpret_cast<uint32_t*>(bI8 + dstOff) = pR;
    }
    __syncthreads();
  }
}
#else
;
#endif

// 1-pass register-cached TriGatePerm8I8LRInChunkK (incoming, nr <= 256 per k-chunk):
// Reads lr4 [nr, T, 4*Hm] ONCE, transposes (k=r0+dr, i=col, h) -> aI8/bI8[h, i, r0..r0+nr] with per-chunk scales
// aSc/bSc[chunkIdx, h, i] (Rule-1 NaN/Inf safe, 48 regs, 0 B stack/spills).
__global__ void __launch_bounds__(256, 4)
triGatePerm8I8LRInChunkK(int8_t* __restrict__ aI8, float* __restrict__ aSc,
                         int8_t* __restrict__ bI8, float* __restrict__ bSc,
                         const half* __restrict__ lr4, const float* __restrict__ mask2,
                         int r0, int nr, int T, int Kp, int Hm, int chunkIdx) 
#if LF_OFOLD_OWN(9)
{
  __shared__ uint32_t sMaxL[32][16];
  __shared__ uint32_t sMaxR[32][16];
  __shared__ float sQScL[16];
  __shared__ float sQScR[16];
  __shared__ int8_t smL[32][18];
  __shared__ int8_t smR[32][18];

  const int tid = (int)threadIdx.x;
  const int tx = tid & 7;
  const int ty = tid >> 3;
  const int col = (int)blockIdx.y;
  const int h0 = (int)blockIdx.x * 16;
  if (col >= T || h0 >= Hm) return;

  const int stride4 = 4 * Hm;
  const size_t rowElemStride = (size_t)T * (size_t)stride4;
  const half* colBase = lr4 + (size_t)col * (size_t)stride4 + (size_t)(h0 + 2 * tx);

  __half2 regL[8];
  __half2 regR[8];
  uint32_t maxL0 = 0u, maxL1 = 0u, maxR0 = 0u, maxR1 = 0u;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int dr = s * 32 + ty;
    if (dr < nr) {
      const int r = r0 + dr;
      const float m = mask2 ? mask2[(size_t)r * (size_t)T + (size_t)col] : 1.f;
      const half* p = colBase + (size_t)dr * rowElemStride;
      const float2 lf  = __half22float2(*reinterpret_cast<const __half2*>(p));
      const float2 lgf = __half22float2(*reinterpret_cast<const __half2*>(p + Hm));
      const float2 rf  = __half22float2(*reinterpret_cast<const __half2*>(p + 2 * Hm));
      const float2 rgf = __half22float2(*reinterpret_cast<const __half2*>(p + 3 * Hm));
      const float l0 = lf.x * sigmFast(lgf.x) * m;
      const float l1 = lf.y * sigmFast(lgf.y) * m;
      const float r0v = rf.x * sigmFast(rgf.x) * m;
      const float r1v = rf.y * sigmFast(rgf.y) * m;
      const __half2 hL = __floats2half2_rn(l0, l1);
      const __half2 hR = __floats2half2_rn(r0v, r1v);
      regL[s] = hL;
      regR[s] = hR;
      const uint32_t uL = *reinterpret_cast<const uint32_t*>(&hL);
      const uint32_t uR = *reinterpret_cast<const uint32_t*>(&hR);
      maxL0 = max(maxL0, uL & 0x7fffu);
      maxL1 = max(maxL1, (uL >> 16) & 0x7fffu);
      maxR0 = max(maxR0, uR & 0x7fffu);
      maxR1 = max(maxR1, (uR >> 16) & 0x7fffu);
    } else {
      regL[s] = __floats2half2_rn(0.f, 0.f);
      regR[s] = __floats2half2_rn(0.f, 0.f);
    }
  }
  sMaxL[ty][2 * tx] = maxL0; sMaxL[ty][2 * tx + 1] = maxL1;
  sMaxR[ty][2 * tx] = maxR0; sMaxR[ty][2 * tx + 1] = maxR1;
  __syncthreads();

  if (tid < 16) {
    uint32_t uL = 0u, uR = 0u;
#pragma unroll
    for (int t = 0; t < 32; ++t) { uL = max(uL, sMaxL[t][tid]); uR = max(uR, sMaxR[t][tid]); }
    const bool nfL = (uL >= 0x7c00u), okL = (!nfL) && (uL != 0u);
    const bool nfR = (uR >= 0x7c00u), okR = (!nfR) && (uR != 0u);
    const float fL = __half2float(__ushort_as_half((unsigned short)uL));
    const float fR = __half2float(__ushort_as_half((unsigned short)uR));
    sQScL[tid] = okL ? __fdiv_rn(127.f, fL) : 0.f;
    sQScR[tid] = okR ? __fdiv_rn(127.f, fR) : 0.f;
    if (h0 + tid < Hm) {
      const size_t scOff = ((size_t)chunkIdx * (size_t)Hm + (size_t)(h0 + tid)) * (size_t)T + (size_t)col;
      aSc[scOff] = nfL ? __uint_as_float(0x7fc00000u) : (okL ? fL * (1.f / 127.f) : 0.f);
      bSc[scOff] = nfR ? __uint_as_float(0x7fc00000u) : (okR ? fR * (1.f / 127.f) : 0.f);
    }
  }
  __syncthreads();

  const float qL0 = sQScL[2 * tx], qL1 = sQScL[2 * tx + 1];
  const float qR0 = sQScR[2 * tx], qR1 = sQScR[2 * tx + 1];
  const size_t matStride = (size_t)T * (size_t)Kp;
  const int dhOut = tid >> 3;
  const int k4Out = (tid & 7) << 2;
  const int endK = (r0 + nr == T) ? Kp : (r0 + nr);
  const int nPadSteps = (endK - r0 + 31) >> 5;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (s < nPadSteps) {
      const float2 lf = __half22float2(regL[s]);
      const float2 rf = __half22float2(regR[s]);
      smL[ty][2 * tx]     = (qL0 != 0.f) ? (int8_t)(__float_as_uint(lf.x * qL0 + 12582912.f) & 255u) : (int8_t)0;
      smL[ty][2 * tx + 1] = (qL1 != 0.f) ? (int8_t)(__float_as_uint(lf.y * qL1 + 12582912.f) & 255u) : (int8_t)0;
      smR[ty][2 * tx]     = (qR0 != 0.f) ? (int8_t)(__float_as_uint(rf.x * qR0 + 12582912.f) & 255u) : (int8_t)0;
      smR[ty][2 * tx + 1] = (qR1 != 0.f) ? (int8_t)(__float_as_uint(rf.y * qR1 + 12582912.f) & 255u) : (int8_t)0;
      __syncthreads();
      if (tid < 128 && (h0 + dhOut) < Hm) {
        const int kOut = r0 + s * 32 + k4Out;
        if (kOut + 4 <= endK) {
          const uint32_t pL = ((uint32_t)(uint8_t)smL[k4Out][dhOut]) |
                              ((uint32_t)(uint8_t)smL[k4Out + 1][dhOut] << 8) |
                              ((uint32_t)(uint8_t)smL[k4Out + 2][dhOut] << 16) |
                              ((uint32_t)(uint8_t)smL[k4Out + 3][dhOut] << 24);
          const uint32_t pR = ((uint32_t)(uint8_t)smR[k4Out][dhOut]) |
                              ((uint32_t)(uint8_t)smR[k4Out + 1][dhOut] << 8) |
                              ((uint32_t)(uint8_t)smR[k4Out + 2][dhOut] << 16) |
                              ((uint32_t)(uint8_t)smR[k4Out + 3][dhOut] << 24);
          const size_t dstOff = (size_t)(h0 + dhOut) * matStride + (size_t)col * (size_t)Kp + (size_t)kOut;
          *reinterpret_cast<uint32_t*>(aI8 + dstOff) = pL;
          *reinterpret_cast<uint32_t*>(bI8 + dstOff) = pR;
        }
      }
      __syncthreads();
    }
  }
}
#else
;
#endif

// Native sm_80 INT8 IMMA strided-batched TriMult contraction (single-scale per-row):
// C[b, i, j] = (sum_k A[b, i, k] * B[b, j, k]) * (aSc[b, i] * bSc[b, j]), TOUT in {float, half}.
// 128x128 (WM=2, WN=4, 256 thr, 127 regs, 48 KB SMEM -> 2 CTAs/SM = 16 warps/SM, 0 B spills) &
// 64x64   (WM=2, WN=2, 128 thr,  90 regs, 24 KB SMEM -> 4 CTAs/SM = 16 warps/SM, 0 B spills).
template <int BM, int BN, int WM, int WN, int ST, class TOUT, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
triContract80I8K(const int8_t* __restrict__ A, const float* __restrict__ aSc,
                 const int8_t* __restrict__ B, const float* __restrict__ bSc,
                 TOUT* __restrict__ C, int T, int Kp, int ldc, long long strideC) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 64;
  constexpr int NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM;
  constexpr int WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16;
  constexpr int NJ = WARP_N / 8;
  constexpr int ROWS_PER_STEP = NTHR / 4;
  constexpr int NPA = BM / ROWS_PER_STEP;
  constexpr int NPB = BN / ROWS_PER_STEP;
  constexpr uint32_t STEP_SM_BYTES = (uint32_t)(ROWS_PER_STEP * BK);
  static_assert(WM == 2 && WARP_M % 16 == 0 && WARP_N % 16 == 0, "triContract tile multiples");
  static_assert((NJ / 2) % 2 == 0, "even NJ/2");

  __shared__ __align__(16) uint8_t smem[ST * (BM + BN) * BK];
  const uint32_t smBase = su32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;
  const int bIdx = (int)blockIdx.z;
  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;

  const int8_t* Ab = A + (size_t)bIdx * (size_t)T * (size_t)Kp;
  const int8_t* Bb = B + (size_t)bIdx * (size_t)T * (size_t)Kp;
  const float* aSb = aSc + (size_t)bIdx * (size_t)T;
  const float* bSb = bSc + (size_t)bIdx * (size_t)T;
  TOUT* Cb = C + (size_t)bIdx * (size_t)strideC;

  const int kc = Kp >> 6;
  const int c16 = tid & 3;
  const int r0 = tid >> 2;
  const uint32_t smA0 = smBase + (uint32_t)sw64(r0, c16);

  const int8_t* gA[NPA];
  int szA[NPA];
#pragma unroll
  for (int p = 0; p < NPA; ++p) {
    const int gr = m0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gr < T);
    szA[p] = ok ? 16 : 0;
    gA[p] = Ab + (size_t)(ok ? gr : 0) * (size_t)Kp + (c16 << 4);
  }
  const int8_t* gB[NPB];
  int szB[NPB];
#pragma unroll
  for (int p = 0; p < NPB; ++p) {
    const int gn = n0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gn < T);
    szB[p] = ok ? 16 : 0;
    gB[p] = Bb + (size_t)(ok ? gn : 0) * (size_t)Kp + (c16 << 4);
  }

  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueAll = [&]() {
    const uint32_t dst = smA0 + wrOff;
#pragma unroll
    for (int p = 0; p < NPA; ++p) { cp16_sz(dst + (uint32_t)p * STEP_SM_BYTES, gA[p], szA[p]); gA[p] += BK; }
#pragma unroll
    for (int p = 0; p < NPB; ++p) { cp16_sz(dst + (uint32_t)(BM * BK) + (uint32_t)p * STEP_SM_BYTES, gB[p], szB[p]); gB[p] += BK; }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);
  asm("" : "+r"(aSm0), "+r"(aSm1), "+r"(bSm0), "+r"(bSm1));

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueAll(); cp_commit(); }
  cp_wait<ST - 2>();
  __syncthreads();

  uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + (uint32_t)(i * 1024));
  ldsm4(b[0], bSm0);

  for (int k = 0; k < kc; ++k) {
    if (k + ST - 1 < kc) issueAll();
    cp_commit();
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    const uint32_t curRd = rdOff;
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + curRd + (uint32_t)((jj + 1) * 1024));
      else if (k + 1 < kc) {
        cp_wait<ST - 2>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[cur ^ 1], bSm0 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int tig = lane & 3;
  float rSc0[MI], rSc1[MI];
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int gr0 = m0 + wm * WARP_M + i * 16 + g;
    rSc0[i] = (gr0 < T) ? aSb[gr0] : 0.f;
    rSc1[i] = (gr0 + 8 < T) ? aSb[gr0 + 8] : 0.f;
  }

  if constexpr (std::is_same_v<TOUT, half> || std::is_same_v<TOUT, __nv_bfloat16>) {
    constexpr int EP_STRIDE = BN + 8;
    TOUT* sOut = reinterpret_cast<TOUT*>(smem);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int lc = wn * WARP_N + j * 8 + tig * 2;
      const int gcj = n0 + lc;
      const float ws0 = (gcj < T) ? bSb[gcj] : 0.f;
      const float ws1 = (gcj + 1 < T) ? bSb[gcj + 1] : 0.f;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int lr0 = wm * WARP_M + i * 16 + g;
        const float v0 = __int2float_rn(acc[i][j][0]) * (rSc0[i] * ws0);
        const float v1 = __int2float_rn(acc[i][j][1]) * (rSc0[i] * ws1);
        const float v2 = __int2float_rn(acc[i][j][2]) * (rSc1[i] * ws0);
        const float v3 = __int2float_rn(acc[i][j][3]) * (rSc1[i] * ws1);
        if constexpr (std::is_same_v<TOUT, half>) {
          *reinterpret_cast<__half2*>(sOut + lr0 * EP_STRIDE + lc) = __floats2half2_rn(v0, v1);
          *reinterpret_cast<__half2*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2half2_rn(v2, v3);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(sOut + lr0 * EP_STRIDE + lc) = __floats2bfloat162_rn(v0, v1);
          *reinterpret_cast<__nv_bfloat162*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2bfloat162_rn(v2, v3);
        }
      }
    }
    __syncthreads();
    constexpr int TPR = BN / 8;
    constexpr int RPR = NTHR / TPR;
    const int wc8 = (tid & (TPR - 1)) * 8;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc8;
    const bool vecOk = (gc + 8 <= T) && ((ldc & 7) == 0) && (((uintptr_t)Cb & 15u) == 0);
#pragma unroll
    for (int rr = wr0; rr < BM; rr += RPR) {
      const int gr = m0 + rr;
      if (gr < T) {
        if (vecOk) {
          *reinterpret_cast<uint4*>(Cb + (size_t)gr * (size_t)ldc + (size_t)gc) =
              *reinterpret_cast<const uint4*>(sOut + rr * EP_STRIDE + wc8);
        } else {
          const TOUT* srcH = sOut + rr * EP_STRIDE + wc8;
          TOUT* dstH = Cb + (size_t)gr * (size_t)ldc + (size_t)gc;
#pragma unroll
          for (int u = 0; u < 8; ++u) if (gc + u < T) dstH[u] = srcH[u];
        }
      }
    }
  } else {
    constexpr int EP_STRIDE = BN + 4;
    float* sOutF = reinterpret_cast<float*>(smem);
    constexpr int TPR = BN / 4;
    constexpr int RPR = NTHR / TPR;
    const int wc4 = (tid & (TPR - 1)) * 4;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc4;
    const bool vecOk = (gc + 4 <= T) && ((ldc & 3) == 0) && (((uintptr_t)Cb & 15u) == 0);
#pragma unroll
    for (int mh = 0; mh < WM; ++mh) {
      if (mh > 0) __syncthreads();
      if (wm == mh) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int lc = wn * WARP_N + j * 8 + tig * 2;
          const int gcj = n0 + lc;
          const float ws0 = (gcj < T) ? bSb[gcj] : 0.f;
          const float ws1 = (gcj + 1 < T) ? bSb[gcj + 1] : 0.f;
#pragma unroll
          for (int i = 0; i < MI; ++i) {
            const int lr0 = i * 16 + g;
            *reinterpret_cast<float2*>(sOutF + lr0 * EP_STRIDE + lc) = make_float2(
                __int2float_rn(acc[i][j][0]) * (rSc0[i] * ws0), __int2float_rn(acc[i][j][1]) * (rSc0[i] * ws1));
            *reinterpret_cast<float2*>(sOutF + (lr0 + 8) * EP_STRIDE + lc) = make_float2(
                __int2float_rn(acc[i][j][2]) * (rSc1[i] * ws0), __int2float_rn(acc[i][j][3]) * (rSc1[i] * ws1));
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int rr = wr0; rr < WARP_M; rr += RPR) {
        const int gr = m0 + mh * WARP_M + rr;
        if (gr < T) {
          const float4 fv = *reinterpret_cast<const float4*>(sOutF + rr * EP_STRIDE + wc4);
          if (vecOk) {
            *reinterpret_cast<float4*>(Cb + (size_t)gr * (size_t)ldc + (size_t)gc) = fv;
          } else {
            const float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) if (gc + u < T) Cb[(size_t)gr * (size_t)ldc + (size_t)(gc + u)] = arr[u];
          }
        }
      }
    }
  }
#else
  (void)A; (void)aSc; (void)B; (void)bSc; (void)C; (void)T; (void)Kp; (void)ldc; (void)strideC; __trap();
#endif
}
#else
;
#endif

// Chunked-K (chunkK <= 256) native sm_80 INT8 IMMA strided-batched TriMult contraction for paged incoming TriMult:
// 64x128 (WM=2, WN=4, 256 thr, 122 regs, 36 KB SMEM -> 2 CTAs/SM = 16 warps/SM, 0 B spills, exact fi64Fast!).
template <class TOUT>
__global__ void __launch_bounds__(256, 2)
triContract80I8ChunkK(const int8_t* __restrict__ A, const float* __restrict__ aSc,
                      const int8_t* __restrict__ B, const float* __restrict__ bSc,
                      TOUT* __restrict__ C, int T, int Kp, int ldc, long long strideC, int chunkK) 
#if LF_OFOLD_OWN(9)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64, BN = 128, WM = 2, ST = 3, BK = 64, NTHR = 256;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = 32, WARP_N = 32, MI = 2, NJ = 4, ROWS_PER_STEP = 64, NPB = 2;
  constexpr uint32_t STEP_SM_BYTES = 64 * 64;

  __shared__ __align__(16) uint8_t smem[ST * (BM + BN) * BK];
  const uint32_t smBase = su32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp % WM;
  const int wn = warp / WM;
  const int bIdx = (int)blockIdx.z;
  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;

  const int8_t* Ab = A + (size_t)bIdx * (size_t)T * (size_t)Kp;
  const int8_t* Bb = B + (size_t)bIdx * (size_t)T * (size_t)Kp;
  TOUT* Cb = C + (size_t)bIdx * (size_t)strideC;

  const int kc = Kp >> 6;
  const int chunkSteps = chunkK >> 6;
  const int c16 = tid & 3;
  const int r0 = tid >> 2;
  const uint32_t smA0 = smBase + (uint32_t)sw64(r0, c16);
  const int8_t* gA0 = Ab + (size_t)((m0 + r0 < T) ? (m0 + r0) : 0) * (size_t)Kp + (c16 << 4);
  const int szA0 = (m0 + r0 < T) ? 16 : 0;
  const int8_t* gB[NPB];
  int szB[NPB];
#pragma unroll
  for (int p = 0; p < NPB; ++p) {
    const int gn = n0 + r0 + p * ROWS_PER_STEP;
    const bool ok = (gn < T);
    szB[p] = ok ? 16 : 0;
    gB[p] = Bb + (size_t)(ok ? gn : 0) * (size_t)Kp + (c16 << 4);
  }

  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueAll = [&]() {
    const uint32_t dst = smA0 + wrOff;
    cp16_sz(dst, gA0, szA0);
    gA0 += BK;
#pragma unroll
    for (int p = 0; p < NPB; ++p) { cp16_sz(dst + (uint32_t)(BM * BK) + (uint32_t)p * STEP_SM_BYTES, gB[p], szB[p]); gB[p] += BK; }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int accI[MI][NJ][4];
  float accF[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      accI[i][j][0] = accI[i][j][1] = accI[i][j][2] = accI[i][j][3] = 0;
      accF[i][j][0] = accF[i][j][1] = accF[i][j][2] = accF[i][j][3] = 0.f;
    }

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);
  asm("" : "+r"(aSm0), "+r"(aSm1), "+r"(bSm0), "+r"(bSm1));

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueAll(); cp_commit(); }
  cp_wait<ST - 2>();
  __syncthreads();

  uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
  for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + (uint32_t)(i * 1024));
  ldsm4(b[0], bSm0);

  const int g = lane >> 2;
  const int tig = lane & 3;
  const size_t hmStride = (size_t)gridDim.z * (size_t)T;
  int cStep = 0, cIdx = 0;

  for (int k = 0; k < kc; ++k) {
    if (k + ST - 1 < kc) issueAll();
    cp_commit();
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(accI[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(accI[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    const uint32_t curRd = rdOff;
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = jj & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + curRd + (uint32_t)((jj + 1) * 1024));
      else if (k + 1 < kc) {
        cp_wait<ST - 2>();
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[cur ^ 1], bSm0 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(accI[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(accI[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    ++cStep;
    if (cStep == chunkSteps || k + 1 == kc) {
      const float* aScC = aSc + (size_t)cIdx * hmStride + (size_t)bIdx * (size_t)T;
      const float* bScC = bSc + (size_t)cIdx * hmStride + (size_t)bIdx * (size_t)T;
      float r0s[MI], r1s[MI];
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int gr0 = m0 + wm * WARP_M + i * 16 + g;
        r0s[i] = (gr0 < T) ? aScC[gr0] : 0.f;
        r1s[i] = (gr0 + 8 < T) ? aScC[gr0 + 8] : 0.f;
      }
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int gc = n0 + wn * WARP_N + j * 8 + tig * 2;
        const float w0 = (gc < T) ? bScC[gc] : 0.f;
        const float w1 = (gc + 1 < T) ? bScC[gc + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < MI; ++i) {
          accF[i][j][0] = fmaf(fi64Fast(accI[i][j][0]), r0s[i] * w0, accF[i][j][0]);
          accF[i][j][1] = fmaf(fi64Fast(accI[i][j][1]), r0s[i] * w1, accF[i][j][1]);
          accF[i][j][2] = fmaf(fi64Fast(accI[i][j][2]), r1s[i] * w0, accF[i][j][2]);
          accF[i][j][3] = fmaf(fi64Fast(accI[i][j][3]), r1s[i] * w1, accF[i][j][3]);
          accI[i][j][0] = accI[i][j][1] = accI[i][j][2] = accI[i][j][3] = 0;
        }
      }
      cStep = 0;
      ++cIdx;
    }
  }
  cp_wait<0>();
  __syncthreads();

  if constexpr (std::is_same_v<TOUT, half> || std::is_same_v<TOUT, __nv_bfloat16>) {
    constexpr int EP_STRIDE = BN + 8;
    TOUT* sOut = reinterpret_cast<TOUT*>(smem);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int lc = wn * WARP_N + j * 8 + tig * 2;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int lr0 = wm * WARP_M + i * 16 + g;
        if constexpr (std::is_same_v<TOUT, half>) {
          *reinterpret_cast<__half2*>(sOut + lr0 * EP_STRIDE + lc) = __floats2half2_rn(accF[i][j][0], accF[i][j][1]);
          *reinterpret_cast<__half2*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2half2_rn(accF[i][j][2], accF[i][j][3]);
        } else {
          *reinterpret_cast<__nv_bfloat162*>(sOut + lr0 * EP_STRIDE + lc) = __floats2bfloat162_rn(accF[i][j][0], accF[i][j][1]);
          *reinterpret_cast<__nv_bfloat162*>(sOut + (lr0 + 8) * EP_STRIDE + lc) = __floats2bfloat162_rn(accF[i][j][2], accF[i][j][3]);
        }
      }
    }
    __syncthreads();
    constexpr int TPR = BN / 8;
    constexpr int RPR = NTHR / TPR;
    const int wc8 = (tid & (TPR - 1)) * 8;
    const int wr0 = tid / TPR;
    const int gc = n0 + wc8;
    const bool vecOk = (gc + 8 <= T) && ((ldc & 7) == 0) && (((uintptr_t)Cb & 15u) == 0);
#pragma unroll
    for (int rr = wr0; rr < BM; rr += RPR) {
      const int gr = m0 + rr;
      if (gr < T) {
        if (vecOk) {
          *reinterpret_cast<uint4*>(Cb + (size_t)gr * (size_t)ldc + (size_t)gc) =
              *reinterpret_cast<const uint4*>(sOut + rr * EP_STRIDE + wc8);
        } else {
          const TOUT* srcH = sOut + rr * EP_STRIDE + wc8;
          TOUT* dstH = Cb + (size_t)gr * (size_t)ldc + (size_t)gc;
#pragma unroll
          for (int u = 0; u < 8; ++u) if (gc + u < T) dstH[u] = srcH[u];
        }
      }
    }
  } else {
    constexpr int EP_STRIDE = BN + 4;
    float* sOutF = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int lc = wn * WARP_N + j * 8 + tig * 2;
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        const int lr0 = wm * WARP_M + i * 16 + g;
        *reinterpret_cast<float2*>(sOutF + lr0 * EP_STRIDE + lc) = make_float2(accF[i][j][0], accF[i][j][1]);
        *reinterpret_cast<float2*>(sOutF + (lr0 + 8) * EP_STRIDE + lc) = make_float2(accF[i][j][2], accF[i][j][3]);
      }
    }
    __syncthreads();
    const int wc4 = (tid & 31) * 4;
    const int wr0 = tid >> 5;
    const int gc = n0 + wc4;
    const bool vecOk = (gc + 4 <= T) && ((ldc & 3) == 0) && (((uintptr_t)Cb & 15u) == 0);
    constexpr int RPR_F = NTHR / 32;
#pragma unroll
    for (int rr = wr0; rr < BM; rr += RPR_F) {
      const int gr = m0 + rr;
      if (gr < T) {
        const float4 fv = *reinterpret_cast<const float4*>(sOutF + rr * EP_STRIDE + wc4);
        if (vecOk) {
          *reinterpret_cast<float4*>(Cb + (size_t)gr * (size_t)ldc + (size_t)gc) = fv;
        } else {
          const float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
          for (int u = 0; u < 4; ++u) if (gc + u < T) Cb[(size_t)gr * (size_t)ldc + (size_t)(gc + u)] = arr[u];
        }
      }
    }
  }
#else
  (void)A; (void)aSc; (void)B; (void)bSc; (void)C; (void)T; (void)Kp; (void)ldc; (void)strideC; (void)chunkK; __trap();
#endif
}
#else
;
#endif

// Fused SMEM-tiled transpose [128, Tp, Tp] (TU = half or float) -> LayerNorm -> pre-quantized INT8 [T*T, 128] + scale
// (or half [T*T, 128]). Cuts u HBM traffic in HALF when TU == half, and feeds K=128 output_projection directly!
template <class TU, bool OUT_I8>
__global__ void __launch_bounds__(256, 2)
triTransposeLn128K(const TU* __restrict__ ag, int8_t* __restrict__ outI8, float* __restrict__ outSc,
                   half* __restrict__ outH, int T, int Tp, const float* __restrict__ nw,
                   const float* __restrict__ nb, float eps) 
#if LF_OFOLD_OWN(9)
{
  __shared__ float smem[32][129];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = (int)blockIdx.x * 32;
  const int i = (int)blockIdx.y;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int j = j0 + lane;
  if (j < T) {
    const size_t base = (size_t)i * (size_t)Tp + (size_t)j;
#pragma unroll 4
    for (int h = warp; h < 128; h += 8) smem[lane][h] = ldf1(ag[(size_t)h * P_pad + base]);
  }
  __syncthreads();

  float wk[4], bk[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = lane + 32 * k;
    wk[k] = nw ? nw[c] : 1.f;
    bk[k] = nb ? nb[c] : 0.f;
  }
  const float invH = 1.f / 128.f;
  for (int r = 0; r < 4; ++r) {
    const int jl = warp * 4 + r;
    const int jj = j0 + jl;
    if (jj >= T) continue;
    float v[4];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = smem[jl][lane + 32 * k]; s += v[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mu = s * invH;
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float d = v[k] - mu; var += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv = rsqrtf(var * invH + eps);
    float yv[4];
    uint32_t uMax = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t = (v[k] - mu) * inv;
      if (nw) t *= wk[k];
      if (nb) t += bk[k];
      yv[k] = t;
      if constexpr (OUT_I8) uMax = max(uMax, __float_as_uint(t) & 0x7fffffffu);
    }
    const size_t rowIdx = (size_t)i * (size_t)T + (size_t)jj;
    if constexpr (OUT_I8) {
#pragma unroll
      for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
      const bool nonFin = (uMax >= 0x7f800000u);
      const bool ok = (!nonFin) && (uMax > 0x0d800000u);
      const float mx = __uint_as_float(uMax);
      const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (lane == 0) outSc[rowIdx] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
      int8_t* dst = outI8 + rowIdx * 128u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        dst[lane + 32 * k] = ok ? (int8_t)(__float_as_uint(yv[k] * qSc + 12582912.f) & 255u) : (int8_t)0;
      }
    } else {
      half* dst = outH + rowIdx * 128u;
#pragma unroll
      for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = __float2half_rn(yv[k]);
    }
  }
}
#else
;
#endif

// Batched row quantizer for bgemm16 outgoing hook: [batch, T, T] half -> [batch, T, Kp] int8 + [batch, T] scales.
__global__ void __launch_bounds__(128, 4)
quantBatchedHalfRowsI8K(const half* __restrict__ src, int8_t* __restrict__ out8, float* __restrict__ outSc,
                        int batch, int T, int Kp) 
#if LF_OFOLD_OWN(9)
{
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int row = (int)blockIdx.x * 4 + warp;
  const int b = (int)blockIdx.y;
  if (b >= batch || row >= T) return;
  const half* sRow = src + ((size_t)b * (size_t)T + (size_t)row) * (size_t)T;
  int8_t* dRow = out8 + ((size_t)b * (size_t)T + (size_t)row) * (size_t)Kp;
  uint32_t uMax16 = 0u;
  const int n8 = T >> 3;
  const bool vec = ((T & 7) == 0) && (((uintptr_t)sRow & 15u) == 0);
  if (vec) {
    const uint4* s4 = reinterpret_cast<const uint4*>(sRow);
    for (int i = lane; i < n8; i += 32) uMax16 = max(uMax16, halfAbsMaxU16(s4[i]));
  } else {
    for (int k = lane; k < T; k += 32) uMax16 = max(uMax16, (uint32_t)(__half_as_ushort(sRow[k]) & 0x7fffu));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) uMax16 = max(uMax16, __shfl_xor_sync(0xffffffffu, uMax16, o));
  const bool nonFin = (uMax16 >= 0x7c00u);
  const bool ok = (!nonFin) && (uMax16 != 0u);
  const float mx = __half2float(__ushort_as_half((unsigned short)uMax16));
  const float qSc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (lane == 0) outSc[(size_t)b * (size_t)T + (size_t)row] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  if (vec) {
    const uint4* s4 = reinterpret_cast<const uint4*>(sRow);
    uint2* d8 = reinterpret_cast<uint2*>(dRow);
    const int np8 = Kp >> 3;
    for (int i = lane; i < np8; i += 32) {
      d8[i] = (ok && i < n8) ? quantHalf8Perm(s4[i], qSc) : make_uint2(0u, 0u);
    }
  } else {
    for (int k = lane; k < Kp; k += 32) {
      dRow[k] = (ok && k < T) ? (int8_t)(__float_as_uint(__half2float(sRow[k]) * qSc + 12582912.f) & 255u) : (int8_t)0;
    }
  }
}
#else
;
#endif

// Batched column transpose+quantizer for bgemm16 incoming hook:
// [batch, T, T] half (col-major K) -> [batch, T, Kp] int8 (row-major K) + [batch, T] scales.
__global__ void __launch_bounds__(256, 4)
quantBatchedHalfColsI8K(const half* __restrict__ src, int8_t* __restrict__ out8, float* __restrict__ outSc,
                        int batch, int T, int Kp) 
#if LF_OFOLD_OWN(9)
{
  __shared__ uint32_t sMax[8][32];
  __shared__ float sQSc[32];
  __shared__ int8_t sm[32][36];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col0 = (int)blockIdx.x * 32;
  const int b = (int)blockIdx.y;
  if (b >= batch) return;
  const int col = col0 + lane;
  const bool cValid = (col < T);
  const half* sMat = src + (size_t)b * (size_t)T * (size_t)T;
  int8_t* dMat = out8 + (size_t)b * (size_t)T * (size_t)Kp;

  uint32_t uMax16 = 0u;
  if (cValid) {
    for (int k = warp; k < T; k += 8) {
      uMax16 = max(uMax16, (uint32_t)(__half_as_ushort(sMat[(size_t)k * (size_t)T + (size_t)col]) & 0x7fffu));
    }
  }
  sMax[warp][lane] = uMax16;
  __syncthreads();
  if (warp == 0) {
    uint32_t m = sMax[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = max(m, sMax[w][lane]);
    const bool nonFin = (m >= 0x7c00u);
    const bool ok = (!nonFin) && (m != 0u);
    const float mx = __half2float(__ushort_as_half((unsigned short)m));
    sQSc[lane] = ok ? __fdiv_rn(127.f, mx) : 0.f;
    if (cValid) outSc[(size_t)b * (size_t)T + (size_t)col] = nonFin ? __uint_as_float(0x7fc00000u) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
  __syncthreads();

  const float qSc = sQSc[lane];
  const int dcOut = tid >> 3;
  const int k4Out = (tid & 7) << 2;
  for (int k0 = 0; k0 < Kp; k0 += 32) {
#pragma unroll
    for (int dk = warp; dk < 32; dk += 8) {
      const int k = k0 + dk;
      int8_t qv = 0;
      if (cValid && k < T && qSc != 0.f) {
        qv = (int8_t)(__float_as_uint(__half2float(sMat[(size_t)k * (size_t)T + (size_t)col]) * qSc + 12582912.f) & 255u);
      }
      sm[dk][lane] = qv;
    }
    __syncthreads();
    const int cOut = col0 + dcOut;
    const int kOut = k0 + k4Out;
    if (cOut < T && kOut + 4 <= Kp) {
      const uint32_t pk = ((uint32_t)(uint8_t)sm[k4Out][dcOut]) |
                          ((uint32_t)(uint8_t)sm[k4Out + 1][dcOut] << 8) |
                          ((uint32_t)(uint8_t)sm[k4Out + 2][dcOut] << 16) |
                          ((uint32_t)(uint8_t)sm[k4Out + 3][dcOut] << 24);
      *reinterpret_cast<uint32_t*>(dMat + (size_t)cOut * (size_t)Kp + (size_t)kOut) = pk;
    }
    __syncthreads();
  }
}
#else
;
#endif

#endif  // LF_OFOLD_TRIMULT80_I8

// ---------------------------------------------------------------- 4. Runtime Probes, Caches & cublasLt State
struct Lin80State {
  cublasLtHandle_t lt = nullptr;
  bool hooked = false;
  int devReady[64] = {};   // 0=unchecked, 1=sm80+ ready, -1=unavailable
  int devSms[64] = {};
  int devCc[64] = {};

  // Concatenated half weight cache: (w0, w1, w2, w3, o0, o1, o2, o3, in) -> half*
  using ConcatKey = std::tuple<const half*, const half*, const half*, const half*, int, int, int, int, int>;
  std::map<ConcatKey, const half*> concatCache;
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  // Concatenated QKVg weight cache with power-of-2 prescaled V rows (keyed by vScale float bits).
  using ConcatScaledKey = std::tuple<const half*, const half*, const half*, const half*, int, int, int, int, int, uint32_t>;
  std::map<ConcatScaledKey, const half*> concatScaledCache;
#endif

  // Folded AdaLN weight cache: (wBase, lnBase, nb, outPerBlk, in) -> half* (nullptr if invalid/overflow)
  using FoldKey = std::tuple<const half*, const float*, int, int, int>;
  std::map<FoldKey, const half*> foldCache;

  // FP16 cublasLt s16816 plan cache
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    uint32_t align[4] = {};
    bool ok = false;
    void destroy() {
      if (a) { cublasLtMatrixLayoutDestroy(a); a = nullptr; }
      if (b) { cublasLtMatrixLayoutDestroy(b); b = nullptr; }
      if (c) { cublasLtMatrixLayoutDestroy(c); c = nullptr; }
      if (op) { cublasLtMatmulDescDestroy(op); op = nullptr; }
      ok = false;
    }
  };
  using LtF16Key = std::tuple<int, int, int, bool, int, int, int>;  // (m=N, n=M, k=K, halfOut, lda, ldb, ldc)
  std::map<LtF16Key, LtPlan> f16Plans;

#if OL80_HAS_I8
  struct WeightI8 {
    int8_t* q = nullptr;
    float* sc = nullptr;
    bool ok = false;
  };
  using WI8Key = std::tuple<const half*, int, int>;  // (wH, N, K)
  std::map<WI8Key, WeightI8> wi8Cache;

  using LtI8Key = std::tuple<int, int, int>;  // (m=N, n=Mp, k=K)
  std::map<LtI8Key, LtPlan> i8Plans;
#endif

  std::vector<void*> heldAllocs;

  void ensureHook();

  // Roll back an unpublished entry. Cached pointers stay valid for captured graphs.
  void discardHeld(void* p) {
    auto it = std::find(heldAllocs.begin(), heldAllocs.end(), p);
    if (it == heldAllocs.end()) return;
    CK(cudaFreeAsync(p, STREAM));
    heldAllocs.erase(it);
  }
  void* allocHeld(size_t bytes) {
    ensureHook();
    const size_t need = std::max<size_t>(bytes, 256u);
    void* p = nullptr;
    cudaError_t err = cudaMallocFromPoolAsync(&p, need, heldPool(), STREAM);
    if (err != cudaSuccess) {
      cudaGetLastError();
      if (!capturingNow()) {
#if LF_OFOLD_GRAPH
        tempArena().releaseIdle();
#endif
        trimPool();
        err = cudaMallocFromPoolAsync(&p, need, heldPool(), STREAM);
        if (err != cudaSuccess) cudaGetLastError();
      }
    }
    if (err != cudaSuccess || !p) return nullptr;
    heldAllocs.push_back(p);
    return p;
  }

  bool ensureLt() {
    if (lt) return true;
    if (capturingNow()) return false;
    ensureHook();
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
      lt = nullptr;
      return false;
    }
    return true;
  }

  void clearAll() {
    if (!heldAllocs.empty()) {
      if (!capturingNow()) cudaDeviceSynchronize();
      for (void* p : heldAllocs) cudaFreeAsync(p, STREAM);
      if (!capturingNow()) cudaStreamSynchronize(STREAM);
      heldAllocs.clear();
    }
    concatCache.clear();
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
    concatScaledCache.clear();
#endif
    foldCache.clear();
    for (auto& kv : f16Plans) kv.second.destroy();
    f16Plans.clear();
#if OL80_HAS_I8
    wi8Cache.clear();
    for (auto& kv : i8Plans) kv.second.destroy();
    i8Plans.clear();
#endif
    if (lt) {
      cublasLtDestroy(lt);
      lt = nullptr;
    }
  }
};

inline Lin80State& state() {
  static LF_TLS Lin80State s;
  return s;
}

inline void Lin80State::ensureHook() {
  if (hooked) return;
  hooked = true;
  FORGET_HOOKS.push_back([] { state().clearAll(); });
#if LF_OFOLD_RUNTIME_FP8
  registerOfoldI8ClearHook([] { state().clearAll(); });
#endif
}

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion >= 80 outside capture.
inline bool ready80(int* smsOut = nullptr, int* ccOut = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  auto& st = state();
  if (st.devReady[dev] != 0) {
    if (smsOut) *smsOut = st.devSms[dev];
    if (ccOut) *ccOut = st.devCc[dev];
    return st.devReady[dev] > 0;
  }
  if (capturingNow()) return false;
  cudaDeviceProp pr{};
  if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess || (pr.major * 10 + pr.minor) < 80) {
    st.devReady[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, routerGemm80K<64, 64, 2, 2>) != cudaSuccess || attr.ptxVersion < 80) {
    cudaGetLastError();
    st.devReady[dev] = -1;
    return false;
  }
#if OL80_HAS_I8
  cudaFuncAttributes attrI8{};
#if OL80_HAS_I8_V3
  if (cudaFuncGetAttributes(&attrI8, ofoldI8Gemm80V3K<128, 128, 2, 4, 3, half, false, false, 2>) != cudaSuccess || attrI8.ptxVersion < 80) {
    cudaGetLastError();
    st.devReady[dev] = -1;
    return false;
  }
#elif LF_OFOLD_LIN80_I8_V2
  if (cudaFuncGetAttributes(&attrI8, ofoldI8Gemm80V2K<128, 128, 2, 2, 3, half, false, 2>) != cudaSuccess || attrI8.ptxVersion < 80) {
    cudaGetLastError();
    st.devReady[dev] = -1;
    return false;
  }
#else
  if (cudaFuncGetAttributes(&attrI8, ofoldI8Gemm80K<128, 128, 4, 2, 3, float, 2>) != cudaSuccess || attrI8.ptxVersion < 80) {
    cudaGetLastError();
    st.devReady[dev] = -1;
    return false;
  }
#endif
#endif
#if LF_OFOLD_TRIMULT80_I8
  cudaFuncAttributes attrTri{};
  if (cudaFuncGetAttributes(&attrTri, triContract80I8K<128, 128, 2, 4, 3, float, 2>) != cudaSuccess || attrTri.ptxVersion < 80) {
    cudaGetLastError();
    st.devReady[dev] = -1;
    return false;
  }
#endif
  st.devSms[dev] = pr.multiProcessorCount;
  st.devCc[dev] = pr.major * 10 + pr.minor;
  st.devReady[dev] = 1;
  if (smsOut) *smsOut = st.devSms[dev];
  if (ccOut) *ccOut = st.devCc[dev];
  return true;
}

// ---------------------------------------------------------------- 5. Weight Concatenation & Folded-AdaLN Builders
inline const half* getConcat2Half(const half* w0, int o0, const half* w1, int o1, int in) {
  if (!w0 || !w1 || o0 <= 0 || o1 <= 0 || in <= 0) return nullptr;
  auto& st = state();
  const Lin80State::ConcatKey key{w0, w1, nullptr, nullptr, o0, o1, 0, 0, in};
  auto it = st.concatCache.find(key);
  if (it != st.concatCache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t n0 = (size_t)o0 * (size_t)in;
  const size_t n1 = (size_t)o1 * (size_t)in;
  half* dst = static_cast<half*>(st.allocHeld((n0 + n1) * sizeof(half)));
  if (!dst) return nullptr;
  if (cudaMemcpyAsync(dst, w0, n0 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0, w1, n1 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess) {
    cudaGetLastError();
    st.discardHeld(dst);
    return nullptr;
  }
  st.concatCache.emplace(key, dst);
  return dst;
}

inline const half* getConcat4Half(const half* w0, int o0, const half* w1, int o1,
                                  const half* w2, int o2, const half* w3, int o3, int in) {
  if (!w0 || !w1 || !w2 || !w3 || o0 <= 0 || o1 <= 0 || o2 <= 0 || o3 <= 0 || in <= 0) return nullptr;
  auto& st = state();
  const Lin80State::ConcatKey key{w0, w1, w2, w3, o0, o1, o2, o3, in};
  auto it = st.concatCache.find(key);
  if (it != st.concatCache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t n0 = (size_t)o0 * (size_t)in;
  const size_t n1 = (size_t)o1 * (size_t)in;
  const size_t n2 = (size_t)o2 * (size_t)in;
  const size_t n3 = (size_t)o3 * (size_t)in;
  half* dst = static_cast<half*>(st.allocHeld((n0 + n1 + n2 + n3) * sizeof(half)));
  if (!dst) return nullptr;
  if (cudaMemcpyAsync(dst, w0, n0 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0, w1, n1 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0 + n1, w2, n2 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0 + n1 + n2, w3, n3 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess) {
    cudaGetLastError();
    st.discardHeld(dst);
    return nullptr;
  }
  st.concatCache.emplace(key, dst);
  return dst;
}
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
__global__ void __launch_bounds__(256)
scaleHalfK(half* __restrict__ dst, const half* __restrict__ src, size_t n, float scale)
#if LF_OFOLD_OWN(9)
{
  const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(__half2float(src[i]) * scale);
}
#else
;
#endif

inline const half* getConcat4HalfScaledV(const half* w0, int o0, const half* w1, int o1,
                                         const half* w2, int o2, const half* w3, int o3,
                                         int in, float vScale) {
  if (!w0 || !w1 || !w2 || !w3 || o0 <= 0 || o1 <= 0 || o2 <= 0 || o3 <= 0 || in <= 0) return nullptr;
  uint32_t scaleBits = 0u;
  std::memcpy(&scaleBits, &vScale, sizeof(scaleBits));
  auto& st = state();
  const Lin80State::ConcatScaledKey key{w0, w1, w2, w3, o0, o1, o2, o3, in, scaleBits};
  auto it = st.concatScaledCache.find(key);
  if (it != st.concatScaledCache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t n0 = (size_t)o0 * (size_t)in;
  const size_t n1 = (size_t)o1 * (size_t)in;
  const size_t n2 = (size_t)o2 * (size_t)in;
  const size_t n3 = (size_t)o3 * (size_t)in;
  half* dst = static_cast<half*>(st.allocHeld((n0 + n1 + n2 + n3) * sizeof(half)));
  if (!dst) return nullptr;
  if (cudaMemcpyAsync(dst, w0, n0 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0, w1, n1 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dst + n0 + n1 + n2, w3, n3 * sizeof(half), cudaMemcpyDeviceToDevice, STREAM) != cudaSuccess) {
    cudaGetLastError();
    st.discardHeld(dst);
    return nullptr;
  }
  scaleHalfK<<<blocks(n2, 256), 256, 0, STREAM>>>(dst + n0 + n1, w2, n2, vScale);
  if (cudaGetLastError() != cudaSuccess) {
    st.discardHeld(dst);
    return nullptr;
  }
  st.concatScaledCache.emplace(key, dst);
  return dst;
}
#endif

inline const half* requireConcat2HalfForI8(const half* w0, int o0, const half* w1, int o1, int in) {
  const half* p = getConcat2Half(w0, o0, w1, o1, in);
  if (p) return p;
#if LF_OFOLD_RUNTIME_FP8
  if (useOfoldRuntimeI8()) {
#if LF_OFOLD_GRAPH
    if (capturingNow()) throw ArenaCaptureMiss{};
#endif
    failOfoldI8PackUnavailable("lin80 concat2 weight cache", (size_t)(o0 + o1) * (size_t)in * sizeof(half));
  }
#endif
  return nullptr;
}

inline const half* requireConcat4HalfForI8(const half* w0, int o0, const half* w1, int o1,
                                           const half* w2, int o2, const half* w3, int o3, int in) {
  const half* p = getConcat4Half(w0, o0, w1, o1, w2, o2, w3, o3, in);
  if (p) return p;
#if LF_OFOLD_RUNTIME_FP8
  if (useOfoldRuntimeI8()) {
#if LF_OFOLD_GRAPH
    if (capturingNow()) throw ArenaCaptureMiss{};
#endif
    failOfoldI8PackUnavailable("lin80 concat4 weight cache", (size_t)(o0 + o1 + o2 + o3) * (size_t)in * sizeof(half));
  }
#endif
  return nullptr;
}

inline const half* getFoldedAdaHalf(const half* wBase, const float* lnBase, int nb, int outPerBlk, int in) {
  if (!wBase || !lnBase || nb <= 0 || outPerBlk <= 0 || in <= 0) return nullptr;
  auto& st = state();
  const Lin80State::FoldKey key{wBase, lnBase, nb, outPerBlk, in};
  auto it = st.foldCache.find(key);
  if (it != st.foldCache.end()) return it->second;
  if (capturingNow()) {
#if LF_OFOLD_RUNTIME_FP8 && LF_OFOLD_GRAPH
    if (useOfoldRuntimeI8()) throw ArenaCaptureMiss{};
#endif
    return nullptr;
  }
  const size_t total = (size_t)nb * (size_t)outPerBlk * (size_t)in;
  // Keep the overflow flag in the same allocation. A second pool
  // allocation could fail after we had reserved the entire weight.
  const size_t flagOffset = (total + 1u) & ~size_t(1);  // half elements, aligned for int
  half* dst = static_cast<half*>(st.allocHeld(flagOffset * sizeof(half) + sizeof(int)));
  if (!dst) {
#if LF_OFOLD_RUNTIME_FP8
    if (useOfoldRuntimeI8()) {
      failOfoldI8PackUnavailable("lin80 folded AdaLN weight cache", flagOffset * sizeof(half) + sizeof(int));
    }
#endif
    return nullptr;
  }
  int* dBad = reinterpret_cast<int*>(dst + flagOffset);
  CK(cudaMemsetAsync(dBad, 0, sizeof(int), STREAM));
  foldAdaWeightHalfK<<<blocks(total), 256, 0, STREAM>>>(wBase, lnBase, dst, nb, outPerBlk, in, dBad);
  CK(cudaGetLastError());
  int hBad = 1;
  CK(cudaMemcpyAsync(&hBad, dBad, sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (hBad) st.discardHeld(dst);
  const half* res = (hBad == 0) ? dst : nullptr;
  st.foldCache.emplace(key, res);
  return res;
}

// ---------------------------------------------------------------- 6. FP16 cublasLt s16816 Plan & Router Dispatch
// Forces Ampere multi-stage s16816 (avoiding half-rate s1688 stages_32x1) on K==128/N==128 projections.
// Capture-safe (ws=0, plans built outside capture).
inline bool tryGemm16LtS16816(const half* X, const half* Wt, void* Y, bool halfOut,
                              size_t rows, int in, int out, float beta, int ldx, int ldy, int ldw) {
  if (rows < 1024 || rows > (size_t)INT_MAX) return false;
  if ((in & 15) != 0 || (out & 15) != 0) return false;
  // Target K=128 / N=128 shapes where cuBLAS defaults to s1688 (stages=0), plus wide projections on Ampere.
  if (!(in == 128 || out == 128)) return false;
  if (!ready80()) return false;
  auto& st = state();
  const int m = out, n = (int)rows, k = in;
  const Lin80State::LtF16Key key{m, n, k, halfOut, ldw, ldx, ldy};
  auto it = st.f16Plans.find(key);
  if (it == st.f16Plans.end()) {
    if (capturingNow() || !st.ensureLt()) return false;
    Lin80State::LtPlan pl{};
    const cudaDataType outTy = halfOut ? CUDA_R_16F : CUDA_R_32F;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_16F, k, m, ldw) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.b, CUDA_R_16F, k, n, ldx) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.c, outTy, m, n, ldy) == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        size_t ws = 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t res[16];
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(st.lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 16, res, &got) == CUBLAS_STATUS_SUCCESS) {
          int bestIdx = -1, bestScore = -1;
          for (int i = 0; i < got; ++i) {
            if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
            int algoId = 0, tile = 0, stages = 0, splitk = 0;
            size_t sz = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algoId, sizeof(algoId), &sz);
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
            if (splitk != 1 || stages < 7) continue;
            const int score = (tile == 20 ? 100 : (tile == 18 ? 80 : 50)) + (16 - i);
            if (score > bestScore) { bestScore = score; bestIdx = i; }
          }
          if (bestIdx >= 0) {
            pl.algo = res[bestIdx].algo;
            pl.ok = true;
            const cublasLtMatmulAlgoCapAttributes_t cap[4] = {
                CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES};
            size_t sz = 0;
            for (int c = 0; c < 4; ++c) {
              cublasLtMatmulAlgoCapGetAttribute(&pl.algo, cap[c], &pl.align[c], sizeof(uint32_t), &sz);
            }
          }
        }
        cublasLtMatmulPreferenceDestroy(pref);
      }
    }
    if (!pl.ok) pl.destroy();
    it = st.f16Plans.emplace(key, pl).first;
  }
  const Lin80State::LtPlan& pl = it->second;
  if (!pl.ok) return false;
  auto mis = [](const void* p, uint32_t a) { return a > 1u && ((uintptr_t)p % a) != 0u; };
  if (mis(Wt, pl.align[0]) || mis(X, pl.align[1]) || mis(Y, pl.align[2]) || mis(Y, pl.align[3])) return false;
  const float one = 1.f;
  return cublasLtMatmul(st.lt, pl.op, &one, Wt, pl.a, X, pl.b, &beta, Y, pl.c, Y, pl.c,
                        &pl.algo, nullptr, 0, STREAM) == CUBLAS_STATUS_SUCCESS;
}

// Exact 2-term TF32-split router GEMM dispatch for gemmF32 on datacenter full-rate TF32 GPUs (cc == 80 || cc >= 90,
// where TF32 TC is >= 8x FP32 SIMT; consumer sm_86/sm_89 have half-rate 2x TF32 TC so FP32 SIMT stays faster there).
inline bool tryRouterGemm80(const float* X, const float* Wt, float* Y, size_t rows, int in, int out) {
  if (out != 64 || in < 64 || (in & 15) != 0 || rows < 1000 || rows > 65535u * 64u) return false;
  if ((((uintptr_t)X | (uintptr_t)Wt) & 15u) != 0 || (((uintptr_t)Y) & 7u) != 0) return false;
  int cc = 0;
  if (!ready80(nullptr, &cc)) return false;
  if (!(cc == 80 || cc >= 90)) return false;
  const int M = (int)rows;
  if (M >= 32768) {
    dim3 grid(1, (M + 63) / 64);
    routerGemm80K<64, 64, 2, 2><<<grid, 128, 0, STREAM>>>(X, Wt, Y, M, in, out);
  } else if (M >= 3072) {
    dim3 grid(2, (M + 15) / 16);
    routerGemm80K<16, 32, 1, 2><<<grid, 64, 0, STREAM>>>(X, Wt, Y, M, in, out);
  } else if (M >= 1536) {
    dim3 grid(4, (M + 15) / 16);
    routerGemm80K<16, 16, 1, 1><<<grid, 32, 0, STREAM>>>(X, Wt, Y, M, in, out);
  } else {
    dim3 grid(8, (M + 15) / 16);
    routerGemm80K<16, 8, 1, 1><<<grid, 32, 0, STREAM>>>(X, Wt, Y, M, in, out);
  }
  return true;
}

// FP16-in / FP32-out gemmTN: row-major C (m x n) = A^T B with A (k x m), B (k x n) in half.
inline void gemmTN16(const half* A, const half* B, float* C, int m, int n, int k, int lda, int ldb, int ldc) {
  if (!m || !n || !k) return;
  const float one = 1.f, zero_ = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &one, B, CUDA_R_16F, ldb, A, CUDA_R_16F, lda,
                  &zero_, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---------------------------------------------------------------- 7. Native INT8 IMMA Dispatch (-DLF_OFOLD_LIN80_I8=1 / -DLF_OFOLD_LIN80_I8_V2=1)
#if OL80_HAS_I8

inline bool linI8Enabled() {
#if LF_OFOLD_RUNTIME_FP8
  return useOfoldRuntimeI8();
#elif LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3
  return true;
#else
  return false;
#endif
}

inline bool i8Eligible(size_t rows, int in, int out) {
  if (!linI8Enabled()) return false;
#if LF_OFOLD_MOE_LP
  if (OFOLD_TRUNK_ONLY_I8 && OFOLD_IN_DIFFUSION > 0) return false;
#endif
#if OL80_HAS_I8_V3
  if (rows < 128 || rows > (size_t)INT_MAX || (in % 16 != 0) || (out % 16 != 0)) return false;
  return (in >= 256 && out >= 256) || (in == 128 && out >= 512);
#else
  return rows >= 128 && rows <= (size_t)INT_MAX && in >= 256 && out >= 256 && (in % 16 == 0) && (out % 16 == 0);
#endif
}

inline const Lin80State::WeightI8* getWeightI8(const half* wH, int N, int K) {
  if (!wH || N <= 0 || K <= 0) return nullptr;
  auto& st = state();
  const Lin80State::WI8Key key{wH, N, K};
  auto it = st.wi8Cache.find(key);
  if (it != st.wi8Cache.end()) return it->second.ok ? &it->second : nullptr;
  if (capturingNow()) {
#if LF_OFOLD_RUNTIME_FP8 && LF_OFOLD_GRAPH
    if (useOfoldRuntimeI8()) throw ArenaCaptureMiss{};
#endif
    return nullptr;
  }
  const size_t qBytes = (((size_t)N * (size_t)K) + 255u) & ~size_t(255u);
  const size_t scBytes = (size_t)N * sizeof(float);
  void* slab = st.allocHeld(qBytes + scBytes);
  if (!slab) {
#if LF_OFOLD_RUNTIME_FP8
    if (useOfoldRuntimeI8()) failOfoldI8PackUnavailable("lin80 INT8 weight cache", qBytes + scBytes);
#endif
    return nullptr;
  }
  Lin80State::WeightI8 wi{};
  wi.q = static_cast<int8_t*>(slab);
  wi.sc = reinterpret_cast<float*>(static_cast<uint8_t*>(slab) + qBytes);
  wi.ok = true;
#if OL80_HAS_RHAD64
  if ((K & 63) == 0) {
    packWeightI8RHad64K<<<(N + 7) / 8, 128, 0, STREAM>>>(wH, wi.q, wi.sc, N, K);
  } else
#endif
  packWeightI8K<<<N, 256, 0, STREAM>>>(wH, wi.q, wi.sc, N, K);
  auto ins = st.wi8Cache.emplace(key, wi);
  return &ins.first->second;
}

// Secondary INT8 IMMA backend: cublasLtMatmul (CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I) + vectorized dequantI32K.
// Handles K % 64 != 0 (K % 16 == 0) and non-sm_80 (e.g. sm_75) cards seamlessly.
template <class TOUT>
inline bool runCublasLtI8(const int8_t* x8, const float* xSc, const Lin80State::WeightI8* wi,
                          TOUT* Y, const float* bias, int M, int Mp, int K, int N, int ldy, float beta) {
  auto& st = state();
  const Lin80State::LtI8Key key{N, Mp, K};
  auto it = st.i8Plans.find(key);
  if (it == st.i8Plans.end()) {
    if (capturingNow() || !st.ensureLt()) return false;
    Lin80State::LtPlan pl{};
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_8I, K, N, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.b, CUDA_R_8I, K, Mp, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.c, CUDA_R_32I, N, Mp, N) == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        size_t ws = 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t res[8];
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(st.lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 8, res, &got) == CUBLAS_STATUS_SUCCESS) {
          for (int i = 0; i < got; ++i) {
            if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize == 0) {
              pl.algo = res[i].algo;
              pl.ok = true;
              break;
            }
          }
        }
        cublasLtMatmulPreferenceDestroy(pref);
      }
    }
    if (!pl.ok) pl.destroy();
    it = st.i8Plans.emplace(key, pl).first;
  }
  const Lin80State::LtPlan& pl = it->second;
  if (!pl.ok) return false;
  int32_t* acc = tmp<int32_t>((size_t)Mp * (size_t)N);
  TmpFree<int32_t> accG(acc);
  const int32_t iOne = 1, iZero = 0;
  cublasStatus_t cs = cublasLtMatmul(st.lt, pl.op, &iOne, wi->q, pl.a, x8, pl.b, &iZero,
                                     acc, pl.c, acc, pl.c, &pl.algo, nullptr, 0, STREAM);
  if (cs != CUBLAS_STATUS_SUCCESS) {
    fr(acc);
    return false;
  }
  launchDequantI32<TOUT>(acc, xSc, wi->sc, bias, Y, (size_t)M, N, ldy, beta);
  fr(acc);
  return true;
}

#if LF_OFOLD_LIN80_I8_V2
template <class TOUT, bool HAS_BETA>
inline void launchFusedI8Gemm80V2Impl(const int8_t* x8, const float* xSc, const Lin80State::WeightI8* wi,
                                      TOUT* Y, const float* bias, int M, int K, int N, int ldy, float beta, int sms) {
  const int g128 = ((M + 127) / 128) * ((N + 127) / 128);
  const int g128x64 = ((M + 127) / 128) * ((N + 63) / 64);
  const int g64 = ((M + 63) / 64) * ((N + 63) / 64);
  if (g128 >= 4 * sms) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    ofoldI8Gemm80V2K<128, 128, 2, 2, 3, TOUT, HAS_BETA, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else if (g128x64 >= 4 * sms && M >= 128) {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    ofoldI8Gemm80V2K<128, 64, 2, 2, 3, TOUT, HAS_BETA, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else if (g64 >= 4 * sms) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ofoldI8Gemm80V2K<64, 64, 2, 2, 3, TOUT, HAS_BETA, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    ofoldI8Gemm80V2K<32, 64, 2, 2, 3, TOUT, HAS_BETA, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  }
}
#endif

#if OL80_HAS_I8_V3
template <class TOUT, bool HAS_BETA, bool FAST_I2F>
inline void launchFusedI8Gemm80V3Impl(const int8_t* x8, const float* xSc, const Lin80State::WeightI8* wi,
                                      TOUT* Y, const float* bias, int M, int K, int N, int ldy, float beta, int sms) {
  const int g128 = ((M + 127) / 128) * ((N + 127) / 128);
  const int g128x64 = ((M + 127) / 128) * ((N + 63) / 64);
  const int g64 = ((M + 63) / 64) * ((N + 63) / 64);
  if (g128 >= 4 * sms) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    ofoldI8Gemm80V3K<128, 128, 2, 4, 3, TOUT, HAS_BETA, FAST_I2F, 2><<<grid, 256, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else if (g128x64 >= 4 * sms && M >= 128) {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    ofoldI8Gemm80V3K<128, 64, 4, 2, 3, TOUT, HAS_BETA, FAST_I2F, 2><<<grid, 256, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else if (g64 >= 4 * sms) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ofoldI8Gemm80V3K<64, 64, 2, 2, 3, TOUT, HAS_BETA, FAST_I2F, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    ofoldI8Gemm80V3K<32, 64, 2, 2, 3, TOUT, HAS_BETA, FAST_I2F, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  }
}
#endif

// Primary sm_80+ fused INT8 IMMA kernel launcher (zero int32 HBM buffer, dynamic SM-wave selector).
template <class TOUT>
inline void launchFusedI8Gemm80(const int8_t* x8, const float* xSc, const Lin80State::WeightI8* wi,
                                TOUT* Y, const float* bias, int M, int K, int N, int ldy, float beta, int sms) {
#if OL80_HAS_I8_V3
  if (beta == 0.f) {
    if (K <= 256) launchFusedI8Gemm80V3Impl<TOUT, false, true>(x8, xSc, wi, Y, bias, M, K, N, ldy, 0.f, sms);
    else launchFusedI8Gemm80V3Impl<TOUT, false, false>(x8, xSc, wi, Y, bias, M, K, N, ldy, 0.f, sms);
  } else {
    if (K <= 256) launchFusedI8Gemm80V3Impl<TOUT, true, true>(x8, xSc, wi, Y, bias, M, K, N, ldy, beta, sms);
    else launchFusedI8Gemm80V3Impl<TOUT, true, false>(x8, xSc, wi, Y, bias, M, K, N, ldy, beta, sms);
  }
#elif LF_OFOLD_LIN80_I8_V2
  if (beta == 0.f) launchFusedI8Gemm80V2Impl<TOUT, false>(x8, xSc, wi, Y, bias, M, K, N, ldy, 0.f, sms);
  else launchFusedI8Gemm80V2Impl<TOUT, true>(x8, xSc, wi, Y, bias, M, K, N, ldy, beta, sms);
#else
  const int g128 = ((M + 127) / 128) * ((N + 127) / 128);
  const int g128x64 = ((M + 127) / 128) * ((N + 63) / 64);
  if (g128 >= 2 * sms) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    ofoldI8Gemm80K<128, 128, 4, 2, 3, TOUT, 2><<<grid, 256, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else if (g128x64 >= 2 * sms && M >= 128) {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    ofoldI8Gemm80K<128, 64, 4, 1, 3, TOUT, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  } else {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    ofoldI8Gemm80K<64, 64, 2, 2, 3, TOUT, 2><<<grid, 128, 0, STREAM>>>(
        x8, xSc, wi->q, wi->sc, Y, bias, M, K, N, ldy, beta);
  }
#endif
}

// Public per-row quantizer helper for callers (e.g. PairFuse W3D or multi-GEMM reuse).
template <class TX>
inline void quantizeRowsI8(const TX* X, int8_t* out8, float* outSc, int rows, int padRows, int K, int ldx = 0) {
  if (rows <= 0 || K <= 0) return;
  launchQuantRowI8<TX>(X, out8, outSc, rows, padRows > rows ? padRows : rows, K, ldx ? ldx : K);
}

// Unified INT8 GEMM entry point taking pre-quantized (x8, xSc) — ZERO quantRowI8K overhead!
// Eligible for ALL M >= 128, K >= 256, N >= 256 (including N=512 trunk projections when fused with LN).
template <class TOUT>
inline bool tryLinI8PreQuant(const int8_t* x8, const float* xSc, const half* wH, TOUT* Y,
                             size_t rows, int in, int out, const float* bias = nullptr,
                             float beta = 0.f, int ldy = 0) {
  if (!i8Eligible(rows, in, out)) return false;
  ldy = ldy ? ldy : out;
  const Lin80State::WeightI8* wi = getWeightI8(wH, out, in);
  if (!wi) return false;
  const int M = (int)rows;
  const int Mp = (M + 15) & ~15;
  int sms = 56;
  if ((in & 63) == 0 && ready80(&sms)) {
    launchFusedI8Gemm80<TOUT>(x8, xSc, wi, Y, bias, M, in, out, ldy, beta, sms);
    return true;
  }
  return runCublasLtI8<TOUT>(x8, xSc, wi, Y, bias, M, Mp, in, out, ldy, beta);
}

// Clean public alias for PairFuse W3D / fused LN+quant callers.
template <class TOUT>
inline bool gemmPreQuantI8(const int8_t* xI8, const float* xScale, const half* wH, TOUT* Y,
                           size_t rows, int in, int out, const float* bias = nullptr,
                           float beta = 0.f, int ldy = 0) {
  return tryLinI8PreQuant<TOUT>(xI8, xScale, wH, Y, rows, in, out, bias, beta, ldy);
}

// Dual projection helper sharing a single quantization pass for two weights reading the same X.
template <class TX, class TOUT>
inline bool gemmDualI8(const TX* X, const half* w0, TOUT* Y0, int out0,
                       const half* w1, TOUT* Y1, int out1, size_t rows, int in,
                       int ldx = 0, int ldy0 = 0, int ldy1 = 0) {
  if (!i8Eligible(rows, in, out0) || !i8Eligible(rows, in, out1)) return false;
  ldx = ldx ? ldx : in;
  ldy0 = ldy0 ? ldy0 : out0;
  ldy1 = ldy1 ? ldy1 : out1;
  const Lin80State::WeightI8* wi0 = getWeightI8(w0, out0, in);
  const Lin80State::WeightI8* wi1 = getWeightI8(w1, out1, in);
  if (!wi0 || !wi1) return false;
  int sms = 56;
  const bool useFused80 = ((in & 63) == 0) && ready80(&sms);
  const size_t maxByX = ((size_t)64 << 20) / (size_t)in;
  const int maxOut = std::max(out0, out1);
  const size_t maxByAcc = useFused80 ? rows : (((size_t)32 << 20) / (size_t)maxOut);
  const size_t page = std::max<size_t>(128u, std::min<size_t>(rows, std::min(maxByX, maxByAcc)));
  const int maxPad = ((int)page + 15) & ~15;
  int8_t* x8 = tmp<int8_t>((size_t)maxPad * (size_t)in);
  TmpFree<int8_t> x8G(x8);
  float* xSc = tmpf((size_t)maxPad);
  TmpFree<float> xScG(xSc);
  bool ok = true;
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const int n = (int)std::min(page, rows - r0);
    const int np = (n + 15) & ~15;
    launchQuantRowI8<TX>(X + r0 * (size_t)ldx, x8, xSc, n, np, in, ldx);
    if (useFused80) {
      launchFusedI8Gemm80<TOUT>(x8, xSc, wi0, Y0 + r0 * (size_t)ldy0, nullptr, n, in, out0, ldy0, 0.f, sms);
      launchFusedI8Gemm80<TOUT>(x8, xSc, wi1, Y1 + r0 * (size_t)ldy1, nullptr, n, in, out1, ldy1, 0.f, sms);
    } else {
      if (!runCublasLtI8<TOUT>(x8, xSc, wi0, Y0 + r0 * (size_t)ldy0, nullptr, n, np, in, out0, ldy0, 0.f) ||
          !runCublasLtI8<TOUT>(x8, xSc, wi1, Y1 + r0 * (size_t)ldy1, nullptr, n, np, in, out1, ldy1, 0.f)) {
        ok = false;
        break;
      }
    }
  }
  fr(x8);
  fr(xSc);
  return ok;
}

// Unified INT8 GEMM entry point (quantizes X on the fly, paging for very large rows to bound temp VRAM).
template <class TX, class TOUT>
inline bool tryLinI8(const TX* X, const half* wH, TOUT* Y, size_t rows, int in, int out,
                     const float* bias = nullptr, float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  if (!i8Eligible(rows, in, out)) return false;
  ldx = ldx ? ldx : in;
  ldy = ldy ? ldy : out;
  ldw = ldw ? ldw : in;
  if (ldw != in) return false;

  int sms = 56, cc = 0;
  const bool has80 = ready80(&sms, &cc);
#if LF_OFOLD_LIN80_I8_V2 || OL80_HAS_I8_V3
  // Roofline guard on full-rate datacenter Ampere/Hopper (cc==80 || (cc>=90 && cc!=120) under OL80_HAS_I8_V3; cc==80 || cc>=90 otherwise):
  // For half inputs with large M > 8192 and N < 768, standalone quantRowI8 HBM traffic alone costs ~280/N (>54%)
  // of full-rate FP16 s16816 time, EXCEPT for K == 128 && N >= 512 (under LIN80_I8_V3) where F16V2 is ~23% SOL
  // while half-warp quantRowI8Half128K + 8-warp I8 V3 (fi64Fast) wins 1.55x A100 / 1.92x A30!
  if constexpr (std::is_same_v<TX, half>) {
#if OL80_HAS_I8_V3
    if (has80 && (cc == 80 || (cc >= 90 && cc != 120)) && rows > 8192 && out < 768 && !(in == 128 && out >= 512)) return false;
#else
    if (has80 && (cc == 80 || cc >= 90) && rows > 8192 && out < 768) return false;
#endif
  }
#endif
  const Lin80State::WeightI8* wi = getWeightI8(wH, out, in);
  if (!wi) return false;

  const bool useFused80 = ((in & 63) == 0) && has80;
  // Page rows so x8 (<= 64 MB) and optional int32 acc (<= 128 MB) stay compact.
  const size_t maxByX = ((size_t)64 << 20) / (size_t)in;
  const size_t maxByAcc = useFused80 ? rows : (((size_t)32 << 20) / (size_t)out);
  const size_t page = std::max<size_t>(128u, std::min<size_t>(rows, std::min(maxByX, maxByAcc)));
  const int maxPad = ((int)page + 15) & ~15;
  int8_t* x8 = tmp<int8_t>((size_t)maxPad * (size_t)in);
  TmpFree<int8_t> x8G(x8);
  float* xSc = tmpf((size_t)maxPad);
  TmpFree<float> xScG(xSc);

  bool ok = true;
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const int n = (int)std::min(page, rows - r0);
    const int np = (n + 15) & ~15;
    launchQuantRowI8<TX>(X + r0 * (size_t)ldx, x8, xSc, n, np, in, ldx);
    if (useFused80) {
      launchFusedI8Gemm80<TOUT>(x8, xSc, wi, Y + r0 * (size_t)ldy, bias, n, in, out, ldy, beta, sms);
    } else {
      if (!runCublasLtI8<TOUT>(x8, xSc, wi, Y + r0 * (size_t)ldy, bias, n, np, in, out, ldy, beta)) {
        ok = false;
        break;
      }
    }
  }
  fr(x8);
  fr(xSc);
  return ok;
}

#endif  // OL80_HAS_I8

#if LF_OFOLD_TRIMULT80_I8
// ---------------------------------------------------------------- 7b. Public TriMult INT8 Contraction API (-DLF_OFOLD_TRIMULT80_I8=1)
inline void triGatePermI8LR(int8_t* aI8, float* aSc, int8_t* bI8, float* bSc, const half* lr4,
                            const float* mask2, int r0, int nr, int T, int Kp, int Hm,
                            bool outgoing, int chunkIdx = 0) {
  if (!nr || !T || !Hm) return;
  if (outgoing) {
    if (T <= 512 && (Hm & 15) == 0 && (((uintptr_t)lr4 & 3u) == 0)) {
      triGatePerm8I8LROutRegK<16><<<dim3(Hm / 16, nr), 256, 0, STREAM>>>(aI8, aSc, bI8, bSc, lr4, mask2, r0, nr, T, Kp, Hm);
    } else if (T <= 1024 && (Hm & 15) == 0 && (((uintptr_t)lr4 & 3u) == 0)) {
      triGatePerm8I8LROutRegK<32><<<dim3(Hm / 16, nr), 256, 0, STREAM>>>(aI8, aSc, bI8, bSc, lr4, mask2, r0, nr, T, Kp, Hm);
    } else {
      triGatePerm8I8LROutGenK<<<dim3((Hm + 31) / 32, nr), 256, 0, STREAM>>>(aI8, aSc, bI8, bSc, lr4, mask2, r0, nr, T, Kp, Hm);
    }
  } else {
    for (int off = 0; off < nr; off += 256) {
      const int curNr = std::min(256, nr - off);
      triGatePerm8I8LRInChunkK<<<dim3((Hm + 15) / 16, T), 256, 0, STREAM>>>(
          aI8, aSc, bI8, bSc, lr4 + (size_t)off * (size_t)T * (size_t)(4 * Hm),
          mask2, r0 + off, curNr, T, Kp, Hm, chunkIdx + (off >> 8));
    }
  }
}

template <class TOUT>
inline bool triContractI8(const int8_t* aI8, const float* aSc, const int8_t* bI8, const float* bSc,
                          TOUT* uOut, int T, int Kp, int Hm, int ldc, long long strideC,
                          int chunkK = 0) {
  if (!T || !Hm || (Kp & 63) != 0 || !ready80()) return false;
  if (chunkK > 0 && chunkK < Kp) {
    dim3 grid((T + 127) / 128, (T + 63) / 64, Hm);
    triContract80I8ChunkK<TOUT><<<grid, 256, 0, STREAM>>>(aI8, aSc, bI8, bSc, uOut, T, Kp, ldc, strideC, chunkK);
  } else if (T >= 384) {
    dim3 grid((T + 127) / 128, (T + 127) / 128, Hm);
    triContract80I8K<128, 128, 2, 4, 3, TOUT, 2><<<grid, 256, 0, STREAM>>>(aI8, aSc, bI8, bSc, uOut, T, Kp, ldc, strideC);
  } else {
    dim3 grid((T + 63) / 64, (T + 63) / 64, Hm);
    triContract80I8K<64, 64, 2, 2, 3, TOUT, 3><<<grid, 128, 0, STREAM>>>(aI8, aSc, bI8, bSc, uOut, T, Kp, ldc, strideC);
  }
  return true;
}

template <class TU>
inline void triTransposeLnToI8_128(const TU* ag, int8_t* outI8, float* outSc, int T, int Tp,
                                   const float* nw, const float* nb, float eps = 1e-5f) {
  if (!T) return;
  triTransposeLn128K<TU, true><<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(ag, outI8, outSc, nullptr, T, Tp, nw, nb, eps);
}

template <class TU>
inline void triTransposeLnToHalf_128(const TU* ag, half* outH, int T, int Tp,
                                     const float* nw, const float* nb, float eps = 1e-5f) {
  if (!T) return;
  triTransposeLn128K<TU, false><<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(ag, nullptr, nullptr, outH, T, Tp, nw, nb, eps);
}

// Drop-in hook for ofo::bgemm16 (accelerates ofold_net.cuh::triMult automatically without touching ofold_net.cuh).
inline bool tryTriBgemm16I8(const half* A, const half* B, float* C, int m, int n, int k, int batch,
                            long long sA, long long sB, long long sC, bool transA, bool transB,
                            int lda, int ldb, int ldc) {
  if (m != n || n != k || m < 128 || batch < 64) return false;
  if (!((!transA && transB) || (transA && !transB))) return false;
  const long long P = (long long)m * (long long)m;
  if (sA != P || sB != P || sC != P || lda != m || ldb != m || ldc != m) return false;
  if (!ready80()) return false;
  const int Kp = (m + 63) & ~63;
  const size_t qElems = (size_t)batch * (size_t)m * (size_t)Kp;
  const size_t scElems = (size_t)batch * (size_t)m;
  int8_t* aI8 = tmp<int8_t>(qElems);
  TmpFree<int8_t> aI8G(aI8);
  int8_t* bI8 = tmp<int8_t>(qElems);
  TmpFree<int8_t> bI8G(bI8);
  float* aSc = tmpf(scElems);
  TmpFree<float> aScG(aSc);
  float* bSc = tmpf(scElems);
  TmpFree<float> bScG(bSc);
  if (!transA && transB) {
    dim3 qGrid((m + 3) / 4, batch);
    quantBatchedHalfRowsI8K<<<qGrid, 128, 0, STREAM>>>(A, aI8, aSc, batch, m, Kp);
    quantBatchedHalfRowsI8K<<<qGrid, 128, 0, STREAM>>>(B, bI8, bSc, batch, m, Kp);
  } else {
    dim3 qGrid((m + 31) / 32, batch);
    quantBatchedHalfColsI8K<<<qGrid, 256, 0, STREAM>>>(A, aI8, aSc, batch, m, Kp);
    quantBatchedHalfColsI8K<<<qGrid, 256, 0, STREAM>>>(B, bI8, bSc, batch, m, Kp);
  }
  const bool ok = triContractI8<float>(aI8, aSc, bI8, bSc, C, m, Kp, batch, ldc, sC, 0);
  fr(aI8); fr(bI8); fr(aSc); fr(bSc);
  return ok;
}
#endif  // LF_OFOLD_TRIMULT80_I8

// ---------------------------------------------------------------- 8. Unified Half-Output Dense Linear Helper
// Computes Y[rows, out] (half) = X[rows, in] (half) * W[out, in]^T using INT8 IMMA (if LIN80_I8/I8_V2/I8_V3),
// cublasLt s16816 (if LIN80), or cublasGemmEx FP16->FP16 (CUBLAS_COMPUTE_32F).
inline void gemmHalfOutRaw(const half* X, const half* wH, half* Y, size_t rows, int in, int out,
                           int ldx = 0, int ldy = 0, int ldw = 0) {
  if (!rows || !out) return;
  ldx = ldx ? ldx : in;
  ldy = ldy ? ldy : out;
  ldw = ldw ? ldw : in;
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  if (!EXACT && dmx8::gemmHalfOut(X, wH, Y, rows, in, out, ldx, ldy, ldw)) return;
#endif
#if OL80_HAS_I8
  if (!EXACT && tryLinI8<half, half>(X, wH, Y, rows, in, out, nullptr, 0.f, ldx, ldy, ldw)) return;
#endif
#if LF_OFOLD_LIN80
  if (!EXACT && tryGemm16LtS16816(X, wH, Y, true, rows, in, out, 0.f, ldx, ldy, ldw)) return;
#endif
  const float one = 1.f, zero_ = 0.f;
  const size_t step = (size_t)1 << 30;
  for (size_t r0 = 0; r0 < rows; r0 += step) {
    const int n = (int)std::min(step, rows - r0);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, wH, CUDA_R_16F, ldw,
                    X + r0 * (size_t)ldx, CUDA_R_16F, ldx, &zero_, Y + r0 * (size_t)ldy, CUDA_R_16F, ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

// Unified Float-Output Dense Linear Helper taking a raw const half* weight (e.g. from ConcatHalfCache).
template <class TX>
inline void gemmFloatOutRaw(const TX* X, const half* wH, float* Y, size_t rows, int in, int out,
                            const float* bias = nullptr, float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  if (!rows || !out) return;
  ldx = ldx ? ldx : in;
  ldy = ldy ? ldy : out;
  ldw = ldw ? ldw : in;
#if OL80_HAS_I8
  if (!EXACT && tryLinI8<TX, float>(X, wH, Y, rows, in, out, bias, beta, ldx, ldy, ldw)) return;
#endif
  if constexpr (std::is_same_v<TX, half>) {
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    if (!EXACT && dmx8::gemmHalfToFloat(X, wH, Y, rows, in, out, beta, ldx, ldy, ldw)) {
      if (bias) addBiasStrided(Y, bias, rows, out, ldy);
      return;
    }
#endif
#if LF_OFOLD_LIN80
    if (!EXACT && tryGemm16LtS16816(X, wH, Y, false, rows, in, out, beta, ldx, ldy, ldw)) {
      if (bias) addBiasStrided(Y, bias, rows, out, ldy);
      return;
    }
#endif
    const float one = 1.f;
    const size_t step = (size_t)1 << 30;
    for (size_t r0 = 0; r0 < rows; r0 += step) {
      const int n = (int)std::min(step, rows - r0);
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, wH, CUDA_R_16F, ldw,
                      X + r0 * (size_t)ldx, CUDA_R_16F, ldx, &beta, Y + r0 * (size_t)ldy, CUDA_R_32F, ldy,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (bias) addBiasStrided(Y, bias, rows, out, ldy);
  } else {
    const size_t page = std::max<size_t>(1, std::min<size_t>(rows, ((size_t)64 << 20) / (size_t)in));
    half* xh = tmp<half>(page * (size_t)in);
    TmpFree<half> xhG(xh);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
      toHalfRowsK<TX><<<blocks(n * (size_t)in), 256, 0, STREAM>>>(X + r0 * (size_t)ldx, xh, n, in, ldx);
      gemmFloatOutRaw<half>(xh, wH, Y + r0 * (size_t)ldy, n, in, out, nullptr, beta, in, ldy, ldw);
    }
    fr(xh);
    if (bias) addBiasStrided(Y, bias, rows, out, ldy);
  }
}

}  // namespace lin80
}  // namespace ofo

#undef OL80_HAS_I8_V3
#undef OL80_HAS_I8
#undef OL80_HAS_RHAD64

#endif  // LF_OFOLD_LIN80 || LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_TRIMULT80_I8 || LF_OFOLD_RUNTIME_FP8

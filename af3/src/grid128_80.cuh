// C=128 Grid Attention Input + Output Projections on Ampere INT8 IMMA (sm_80..sm_88 ONLY:
// bf16Kernels() && ccOf() >= 80 && ccOf() < 89 && int8Asked() && PAIR16).
// Gated off on Turing (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120/sm_121).
// Opt-out kill switch: -DLF_GRID128_I8_SM80=0 restores exact verbatim baseline behavior.
//
// Zero-spill register-fused design (net negative persistent VRAM vs Wh(qkvg)+Wh(wb)):
//   1. packGrid128InI8K: packs Wq(128,128), Wk(128,128), Wv(128,128), Wg(128,128) + Wb(128,heads)
//      directly into 64 KB sw32/perm32-ordered int8 Wqkvg + 2 KB sw32 int8 Wb + 528 f32 scales
//      (68.1 KB total vs 132 KB for Wh(qkvg)+Wh(wb) -> saves ~64 KB/layer persistent VRAM).
//   2. gridIn128P8I8K (164 KB sm_80 A100/A30: 77.8 KB SMEM, 8 warps, 2 CTAs/SM = 16 warps/SM):
//      - Persistent SMEM-resident Wqkvg (64 KB) + Wb (2 KB) + sSc/sOf (1 KB) loaded ONCE per CTA.
//      - Zero-Xs direct 4-lane-per-row vectorized LDG.64 FP32 2-pass LN -> register-resident
//        xa[2][4][4] (0 Xs SMEM, 0 LDSM(A), 0 __syncthreads() across the entire tile loop).
//      - Inline pair bias (1..16 heads, swapBias=0/1, coalesced Os + inline [n..stride) zero-pad).
//      - 4.00 IMMA/LDSM QKV/Gate GEMM + zero-SMEM direct STG.128 epilogue with fused gateBias.
//   3. gridIn128S32I8K (100 KB sm_86 fallback: 11.3 KB SMEM, 4 warps, 4 CTAs/SM = 16 warps/SM):
//      - Shares the exact same packed weight buffer (0 B extra VRAM), zero spills, streaming BN=32.
//   4. packGrid128OutI8K + gridOut128I8K (17.4 KB SMEM, 4 warps, 4 CTAs/SM = 16 warps/SM):
//      - Persistent SMEM-resident 16 KB Wout + 512 B wScale + 512 B ob loaded ONCE per CTA.
//      - Zero-Xs direct 4-lane-per-row FP16->S8 quant + zero-Ys perm32 direct LDG.128/STG.128 add.
//      - Prefetches all 4 pair uint4s before quant + IMMA; column direction (TR=true) uses
//        contiguous-pair tile scheduling (pair[j, rStart+rl]) so 2/3 of HBM traffic is sequential.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <type_traits>
#endif
#ifndef LF_GRID128_STANDALONE
#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#endif

#ifndef LF_GRID128_I8_SM80
#define LF_GRID128_I8_SM80 0      // (off: under --fp8 slower than the fused 16-bit kernels of pairfuse80.cuh, FASTER.md)
#endif

namespace grid128_80 {

constexpr int C128 = 128;
constexpr int NQ128 = 512;
constexpr float GR128_LOG2E = 1.4426950408889634074f;
constexpr size_t IN_PACKED_BYTES  = 65536 + 2048 + (512 + 16) * sizeof(float);  // 69,696 B
constexpr size_t OUT_PACKED_BYTES = 16384 + 128 * sizeof(float);                // 16,896 B
constexpr size_t IN_P8_SMEM       = 65536 + 2048 + 1024 + 8 * 16 * 36 * 2;      // 77,824 B (2 blk/SM on 164 KB sm_80)
constexpr size_t IN_S32_SMEM      = 8192 + 2048 + 1024;                         // 11,264 B (4 blk/SM on 100 KB sm_86)
constexpr size_t OUT_SMEM         = 16384 + 1024;                               // 17,408 B (4 blk/SM on 100/164 KB)

__device__ __forceinline__ uint32_t gr128_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gr128_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void gr128_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gr128_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void gr128_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void gr128_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Exact int32->float for |n| < 2^22 (C=128: max |n| = 128 * 127^2 = 2,064,384 < 4,194,304).
__device__ __forceinline__ float gr128_fi128(int n) {
  return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
}

__host__ __device__ __forceinline__ int gr128_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__host__ __device__ __forceinline__ int gr128_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ uint32_t gr128_q4s8(float a, float b, float c, float d, float s) {
  int i0 = max(-127, min(127, __float2int_rn(a * s)));
  int i1 = max(-127, min(127, __float2int_rn(b * s)));
  int i2 = max(-127, min(127, __float2int_rn(c * s)));
  int i3 = max(-127, min(127, __float2int_rn(d * s)));
  return (uint32_t)(i0 & 0xff) | ((uint32_t)(i1 & 0xff) << 8) |
         ((uint32_t)(i2 & 0xff) << 16) | ((uint32_t)(i3 & 0xff) << 24);
}

__device__ __forceinline__ uint32_t gr128_h1NonFinite(half h) {
  return (((uint32_t)__half_as_ushort(h) & 0x7C00u) == 0x7C00u) ? 1u : 0u;
}

__device__ __forceinline__ uint32_t gr128_h2NonFinite(uint32_t u) {
  return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

__device__ __forceinline__ bool gr128_anyNonFinite8(uint4 o) {
  return (gr128_h2NonFinite(o.x) | gr128_h2NonFinite(o.y) |
          gr128_h2NonFinite(o.z) | gr128_h2NonFinite(o.w)) != 0u;
}

template <class PT>
__device__ __forceinline__ float2 gr128_u32ToF2(uint32_t w) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
#else
    (void)w; __trap(); return make_float2(0.f, 0.f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(&w));
  }
}

template <class PT>
__device__ __forceinline__ uint32_t gr128_f2ToU32(float a, float b) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    (void)a; (void)b; __trap(); return 0u;
#endif
  } else {
    half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
  }
}

// ============================================================================
// WEIGHT PACKERS (Zero-copy from raw Wh tensors; 0 B overhead vs Wh(qkvg)+Wh(wb))
// ============================================================================

// Pack Wq(128,128)T, Wk(128,128)T, Wv(128,128)N, Wg(128,128)T -> [16][4][32][32] sw32/perm32 int8 (64 KB)
// + Wb(128,heads)N -> [4][16][32] sw32 int8 (2 KB) + wScale[512] f32 + wbScale[16] f32.
__global__ void packGrid128InI8K(const half* __restrict__ Wq, const half* __restrict__ Wk,
                                 const half* __restrict__ Wv, const half* __restrict__ Wg,
                                 const half* __restrict__ Wb, int heads, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  const int bidx = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  float wv = 0.f;
  int srcCol = 0;
  if (bidx < NQ128) {
    const int t = bidx >> 5, cl = bidx & 31;
    srcCol = t * 32 + gr128_perm32(cl);
    const int sec = srcCol >> 7, c = srcCol & 127;
    if (sec == 0)      wv = __half2float(Wq[(size_t)c * C128 + k]);
    else if (sec == 1) wv = __half2float(Wk[(size_t)c * C128 + k]);
    else if (sec == 2) wv = __half2float(Wv[(size_t)k * C128 + c]);
    else               wv = __half2float(Wg[(size_t)c * C128 + k]);
  } else {
    const int h = bidx - NQ128;
    if (h < heads) wv = __half2float(Wb[(size_t)k * heads + h]);
  }
  __shared__ float mx_[C128];
  mx_[k] = fabsf(wv);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (k < s) mx_[k] = fmaxf(mx_[k], mx_[k + s]);
    __syncthreads();
  }
  const float mx = mx_[0];
  const float sc = (mx > 1e-30f && isfinite(mx)) ? 127.f / mx : 0.f;
  const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(wv * sc)));
  if (bidx < NQ128) {
    const int t = bidx >> 5, cl = bidx & 31, ks = k >> 5, kl = k & 31;
    reinterpret_cast<int8_t*>(out)[((size_t)t * 4 + ks) * 1024 + gr128_sw32(cl, kl & 16) + (kl & 15)] = qv;
    if (k == 0) {
      float* wScale = reinterpret_cast<float*>(out + 65536 + 2048);
      wScale[srcCol] = (mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
    }
  } else {
    const int h = bidx - NQ128, ks = k >> 5, kl = k & 31;
    reinterpret_cast<int8_t*>(out + 65536)[ks * 512 + gr128_sw32(h, kl & 16) + (kl & 15)] = qv;
    if (k == 0) {
      float* wbScale = reinterpret_cast<float*>(out + 65536 + 2048 + NQ128 * sizeof(float));
      wbScale[h] = (mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
    }
  }
}
#else
;
#endif

// Pack Wout(128,128) row-major -> [4][4][32][32] sw32/perm32 int8 (16 KB) + wScale[128] f32.
__global__ void packGrid128OutI8K(const half* __restrict__ Wout, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  const int bidx = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  const int t = bidx >> 5, cl = bidx & 31;
  const int srcCol = t * 32 + gr128_perm32(cl);
  const float wv = __half2float(Wout[(size_t)k * C128 + srcCol]);
  __shared__ float mx_[C128];
  mx_[k] = fabsf(wv);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (k < s) mx_[k] = fmaxf(mx_[k], mx_[k + s]);
    __syncthreads();
  }
  const float mx = mx_[0];
  const float sc = (mx > 1e-30f && isfinite(mx)) ? 127.f / mx : 0.f;
  const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(wv * sc)));
  const int ks = k >> 5, kl = k & 31;
  reinterpret_cast<int8_t*>(out)[((size_t)t * 4 + ks) * 1024 + gr128_sw32(cl, kl & 16) + (kl & 15)] = qv;
  if (k == 0) {
    float* wScale = reinterpret_cast<float*>(out + 16384);
    wScale[srcCol] = (mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
  }
}
#else
;
#endif

// ============================================================================
// ZERO-XS DIRECT 4-LANE REGISTER LN + QUANTIZATION HELPERS
// ============================================================================

template <class PT>
__device__ __forceinline__ float gr128_regLnQuantRow(const PT* __restrict__ pair, size_t srcRow, bool ok,
                                                     const float* __restrict__ sSc, const float* __restrict__ sOf,
                                                     int tig, uint32_t (&qLo)[4], uint32_t (&qHi)[4]) {
  const PT* xp = pair + (ok ? srcRow * C128 : 0);
  uint2 wLo[4], wHi[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    wLo[ks] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + ks * 32 + tig * 4)) : make_uint2(0u, 0u);
    wHi[ks] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + ks * 32 + 16 + tig * 4)) : make_uint2(0u, 0u);
  }
  float s = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    float2 f0 = gr128_u32ToF2<PT>(wLo[ks].x), f1 = gr128_u32ToF2<PT>(wLo[ks].y);
    float2 f2 = gr128_u32ToF2<PT>(wHi[ks].x), f3 = gr128_u32ToF2<PT>(wHi[ks].y);
    s += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
  }
  s += __shfl_xor_sync(~0u, s, 1);
  s += __shfl_xor_sync(~0u, s, 2);
  const float mean = s * (1.f / 128.f);
  float qd = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    float2 f0 = gr128_u32ToF2<PT>(wLo[ks].x), f1 = gr128_u32ToF2<PT>(wLo[ks].y);
    float2 f2 = gr128_u32ToF2<PT>(wHi[ks].x), f3 = gr128_u32ToF2<PT>(wHi[ks].y);
    float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    qd = fmaf(d0, d0, qd); qd = fmaf(d1, d1, qd); qd = fmaf(d2, d2, qd); qd = fmaf(d3, d3, qd);
    qd = fmaf(d4, d4, qd); qd = fmaf(d5, d5, qd); qd = fmaf(d6, d6, qd); qd = fmaf(d7, d7, qd);
  }
  qd += __shfl_xor_sync(~0u, qd, 1);
  qd += __shfl_xor_sync(~0u, qd, 2);
  const float inv = rsqrtf(qd * (1.f / 128.f) + 1e-5f);
  const bool badStat = !isfinite(mean) || !isfinite(qd);
  float v[32]; uint32_t mu = 0;      // (the magnitudes' bits: an integer maximum keeps a NaN, which fmaxf drops)
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cLo = ks * 32 + tig * 4, cHi = cLo + 16;
    float4 sc0 = *reinterpret_cast<const float4*>(sSc + cLo), of0 = *reinterpret_cast<const float4*>(sOf + cLo);
    float4 sc1 = *reinterpret_cast<const float4*>(sSc + cHi), of1 = *reinterpret_cast<const float4*>(sOf + cHi);
    float2 f0 = gr128_u32ToF2<PT>(wLo[ks].x), f1 = gr128_u32ToF2<PT>(wLo[ks].y);
    float2 f2 = gr128_u32ToF2<PT>(wHi[ks].x), f3 = gr128_u32ToF2<PT>(wHi[ks].y);
    const int b = ks * 8;
    v[b+0] = fmaf((f0.x - mean) * inv, sc0.x, of0.x); v[b+1] = fmaf((f0.y - mean) * inv, sc0.y, of0.y);
    v[b+2] = fmaf((f1.x - mean) * inv, sc0.z, of0.z); v[b+3] = fmaf((f1.y - mean) * inv, sc0.w, of0.w);
    v[b+4] = fmaf((f2.x - mean) * inv, sc1.x, of1.x); v[b+5] = fmaf((f2.y - mean) * inv, sc1.y, of1.y);
    v[b+6] = fmaf((f3.x - mean) * inv, sc1.z, of1.z); v[b+7] = fmaf((f3.y - mean) * inv, sc1.w, of1.w);
#pragma unroll
    for (int e = 0; e < 8; ++e) mu = max(mu, __float_as_uint(v[b + e]) & 0x7fffffffu);
  }
  mu = max(mu, __shfl_xor_sync(~0u, mu, 1));
  mu = max(mu, __shfl_xor_sync(~0u, mu, 2));
  const float mx = __uint_as_float(mu);
  const bool bad = badStat || (mu >= 0x7f800000u);      // a row that is not finite stays so: a NaN scale
  const float qs = (ok && !bad && mx > 1e-30f) ? 127.f / mx : 0.f;
  const float rs = ok && bad ? NAN : (ok && mx > 1e-30f) ? mx * (1.f / 127.f) : 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int b = ks * 8;
    qLo[ks] = ok ? gr128_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
    qHi[ks] = ok ? gr128_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs) : 0u;
  }
  return rs;
}

__device__ __forceinline__ float gr128_regHalfQuantRow(const half* __restrict__ gathered, size_t srcRow, bool ok,
                                                       int tig, uint32_t (&qLo)[4], uint32_t (&qHi)[4]) {
  const half* xp = gathered + (ok ? srcRow * C128 : 0);
  uint2 wLo[4], wHi[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    wLo[ks] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + ks * 32 + tig * 4)) : make_uint2(0u, 0u);
    wHi[ks] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + ks * 32 + 16 + tig * 4)) : make_uint2(0u, 0u);
  }
  float v[32]; uint32_t mu = 0;      // (the magnitudes' bits: an integer maximum keeps a NaN, which fmaxf drops)
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wLo[ks].x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wLo[ks].y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wHi[ks].x));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wHi[ks].y));
    const int b = ks * 8;
    v[b+0] = f0.x; v[b+1] = f0.y; v[b+2] = f1.x; v[b+3] = f1.y;
    v[b+4] = f2.x; v[b+5] = f2.y; v[b+6] = f3.x; v[b+7] = f3.y;
#pragma unroll
    for (int e = 0; e < 8; ++e) mu = max(mu, __float_as_uint(v[b + e]) & 0x7fffffffu);
  }
  mu = max(mu, __shfl_xor_sync(~0u, mu, 1));
  mu = max(mu, __shfl_xor_sync(~0u, mu, 2));
  const float mx = __uint_as_float(mu);
  const bool bad = mu >= 0x7f800000u;      // a row that is not finite stays so: a NaN scale
  const float qs = (ok && !bad && mx > 1e-30f) ? 127.f / mx : 0.f;
  const float rs = ok && bad ? NAN : (ok && mx > 1e-30f) ? mx * (1.f / 127.f) : 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int b = ks * 8;
    qLo[ks] = ok ? gr128_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
    qHi[ks] = ok ? gr128_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs) : 0u;
  }
  return rs;
}

// ============================================================================
// GRID-IN KERNEL 1: Persistent Resident 64KB Wq + 2KB Wb (164 KB sm_80: 2 blk/SM = 16w/SM)
// ============================================================================

template <class PT, bool TR>
__global__ void __launch_bounds__(256, 2)
gridIn128P8I8K(const PT* __restrict__ pair, const float* __restrict__ lnScale,
               const float* __restrict__ lnOffset, const uint8_t* __restrict__ packedW,
               const float* __restrict__ gateBias, half* __restrict__ qkvgOut, half* __restrict__ bias,
               int n, int stride, int heads, bool swapBias,
               size_t q0, size_t count, size_t w0, size_t w1, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int LDO = 36;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr128_sm(smem);
  const uint32_t sWbBase = smBase + 65536u;
  float* sSc = reinterpret_cast<float*>(smem + 65536 + 2048);
  float* sOf = sSc + 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  half* myOs = reinterpret_cast<half*>(sOf + 128) + (size_t)warp * 16 * LDO;

  // Cooperative prologue: load ENTIRE 64 KB Wqkvg + 2 KB Wb + 1 KB sSc/sOf ONCE!
  for (int i = tid; i < 4224; i += 256)
    gr128_cp16(smBase + (uint32_t)(i * 16), packedW + (size_t)i * 16, true);
  if (tid < 128) {
    sSc[tid] = lnScale[tid];
    sOf[tid] = lnOffset[tid];
  }
  gr128_cpCommit();
  gr128_cpWait<0>();
  __syncthreads();

  const size_t qEnd = q0 + count;
  const unsigned nu = (unsigned)n;
  auto srcOf = [&](size_t q) -> size_t {
    if constexpr (!TR) return q;
    const unsigned qu = (unsigned)q, rAtt = qu / nu, jAtt = qu - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)gr128_sw32(bRow0, bC16);
  const float* wScale = reinterpret_cast<const float*>(packedW + 65536 + 2048);
  const float* wbScale = wScale + NQ128;
  const size_t totalTiles = (count + 31) / 32;

  for (size_t tile = (size_t)blockIdx.x * 8 + warp; tile < totalTiles; tile += (size_t)gridDim.x * 8) {
    const size_t row0 = q0 + tile * 32;
    const bool needGemm = (row0 < w1) && (row0 + 32 > w0);
    if (!bias && !needGemm) continue;
    const bool full = (row0 + 32 <= qEnd);

    uint32_t xa[2][4][4];
    float rxs[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const size_t qA = row0 + (size_t)(mt * 16 + g);
      const size_t qB = qA + 8;
      const bool okA = full || (qA < qEnd);
      const bool okB = full || (qB < qEnd);
      uint32_t qLo[4], qHi[4];
      rxs[mt][0] = gr128_regLnQuantRow<PT>(pair, okA ? srcOf(qA) : 0, okA, sSc, sOf, tig, qLo, qHi);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) { xa[mt][ks][0] = qLo[ks]; xa[mt][ks][2] = qHi[ks]; }
      rxs[mt][1] = gr128_regLnQuantRow<PT>(pair, okB ? srcOf(qB) : 0, okB, sSc, sOf, tig, qLo, qHi);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) { xa[mt][ks][1] = qLo[ks]; xa[mt][ks][3] = qHi[ks]; }
    }

    if (bias) {
      int bacc[2][2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) bacc[m][nt][e] = 0;
      if (heads <= 8) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t bf[4];
          gr128_ldsm4(bf, sWbBase + (uint32_t)(ks * 512) + ldB0);
          gr128_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
          gr128_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t bf[4];
          gr128_ldsm4(bf, sWbBase + (uint32_t)(ks * 512) + ldB0);
          gr128_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
          gr128_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
          gr128_mmaS8(bacc[0][1], xa[0][ks], bf[2], bf[3]);
          gr128_mmaS8(bacc[1][1], xa[1][ks], bf[2], bf[3]);
        }
      }
      if (swapBias == TR) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int lr0 = mt * 16 + g, lr1 = lr0 + 8;
          const float rs0 = rxs[mt][0] * GR128_LOG2E, rs1 = rxs[mt][1] * GR128_LOG2E;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (nt == 1 && heads <= 8) break;
            const int hBase = nt * 8 + tig * 2;
            const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
            myOs[hBase * LDO + lr0]     = __float2half(gr128_fi128(bacc[mt][nt][0]) * (rs0 * wbs.x));
            myOs[(hBase+1) * LDO + lr0] = __float2half(gr128_fi128(bacc[mt][nt][1]) * (rs0 * wbs.y));
            myOs[hBase * LDO + lr1]     = __float2half(gr128_fi128(bacc[mt][nt][2]) * (rs1 * wbs.x));
            myOs[(hBase+1) * LDO + lr1] = __float2half(gr128_fi128(bacc[mt][nt][3]) * (rs1 * wbs.y));
          }
        }
        __syncwarp();
        const size_t q = row0 + (size_t)lane;
        if (full || q < qEnd) {
          const unsigned qu = (unsigned)q, qa = qu / nu, qb_ = qu - qa * nu;
          const size_t base = (size_t)qa * stride + qb_, hStep = (size_t)n * stride;
          for (int h = 0; h < heads; ++h) {
            const half bv = myOs[h * LDO + lane];
            if (gr128_h1NonFinite(bv) && ovf) atomicExch(ovf, 1u);
            bias[(size_t)h * hStep + base] = bv;
            if (stride > n && qb_ + 1u == nu) {
              half* dstRow = bias + ((size_t)h * n + qa) * stride;
#pragma unroll 1
              for (int pj = n; pj < stride; ++pj) dstRow[pj] = __float2half(0.f);
            }
          }
        }
        __syncwarp();
      } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
          for (int half8 = 0; half8 < 2; ++half8) {
            const size_t q = row0 + (size_t)(mt * 16 + g + half8 * 8);
            if (!full && q >= qEnd) continue;
            const unsigned qu = (unsigned)q, qa = qu / nu, qb_ = qu - qa * nu;
            const unsigned a = TR ? qb_ : qa, b = TR ? qa : qb_;
            const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
            const float rs = rxs[mt][half8] * GR128_LOG2E;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              if (nt == 1 && heads <= 8) break;
              const int hBase = nt * 8 + tig * 2;
              const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
              if (hBase < heads) {
                half* dstRow = bias + ((size_t)hBase * n + bi) * stride;
                const half bv0 = __float2half(gr128_fi128(bacc[mt][nt][half8 * 2 + 0]) * (rs * wbs.x));
                if (gr128_h1NonFinite(bv0) && ovf) atomicExch(ovf, 1u);
                dstRow[bj] = bv0;
                if (stride > n && bj + 1u == nu) {
#pragma unroll 1
                  for (int pj = n; pj < stride; ++pj) dstRow[pj] = __float2half(0.f);
                }
              }
              if (hBase + 1 < heads) {
                half* dstRow = bias + ((size_t)(hBase + 1) * n + bi) * stride;
                const half bv1 = __float2half(gr128_fi128(bacc[mt][nt][half8 * 2 + 1]) * (rs * wbs.y));
                if (gr128_h1NonFinite(bv1) && ovf) atomicExch(ovf, 1u);
                dstRow[bj] = bv1;
                if (stride > n && bj + 1u == nu) {
#pragma unroll 1
                  for (int pj = n; pj < stride; ++pj) dstRow[pj] = __float2half(0.f);
                }
              }
            }
          }
        }
      }
      if (!needGemm) continue;
    }

    const bool wholeWin = full && (row0 >= w0) && (row0 + 32 <= w1);
#pragma unroll 1
    for (int t = 0; t < 16; ++t) {
      int acc[2][4][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;
      const uint32_t tileBase = smBase + (uint32_t)(t * 4096);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t kBase = tileBase + (uint32_t)(ks * 1024) + ldB0;
        uint32_t b0[4], b1[4];
        gr128_ldsm4(b0, kBase);
        gr128_ldsm4(b1, kBase + 512u);
        gr128_mmaS8(acc[0][0], xa[0][ks], b0[0], b0[1]);
        gr128_mmaS8(acc[0][1], xa[0][ks], b0[2], b0[3]);
        gr128_mmaS8(acc[1][0], xa[1][ks], b0[0], b0[1]);
        gr128_mmaS8(acc[1][1], xa[1][ks], b0[2], b0[3]);
        gr128_mmaS8(acc[0][2], xa[0][ks], b1[0], b1[1]);
        gr128_mmaS8(acc[0][3], xa[0][ks], b1[2], b1[3]);
        gr128_mmaS8(acc[1][2], xa[1][ks], b1[0], b1[1]);
        gr128_mmaS8(acc[1][3], xa[1][ks], b1[2], b1[3]);
      }
      const int cStart = t * 32 + tig * 8;
      const float4 wsA = __ldg(reinterpret_cast<const float4*>(wScale + cStart));
      const float4 wsB = __ldg(reinterpret_cast<const float4*>(wScale + cStart + 4));
      const bool hasGb = (gateBias != nullptr) && (t >= 12);
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - 384))) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - 384) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const size_t qA = row0 + (size_t)(mt * 16 + g);
        const size_t qB = qA + 8;
        if (wholeWin || (qA >= w0 && qA < w1 && (full || qA < qEnd))) {
          const float xs = rxs[mt][0];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][0][0]), xs * wsA.x, gbA.x), fmaf(gr128_fi128(acc[mt][0][1]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][1][0]), xs * wsA.z, gbA.z), fmaf(gr128_fi128(acc[mt][1][1]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][2][0]), xs * wsB.x, gbB.x), fmaf(gr128_fi128(acc[mt][2][1]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][3][0]), xs * wsB.z, gbB.z), fmaf(gr128_fi128(acc[mt][3][1]), xs * wsB.w, gbB.w));
          if (gr128_anyNonFinite8(o) && ovf) atomicExch(ovf, 1u);
          *reinterpret_cast<uint4*>(qkvgOut + (qA - w0) * NQ128 + cStart) = o;
        }
        if (wholeWin || (qB >= w0 && qB < w1 && (full || qB < qEnd))) {
          const float xs = rxs[mt][1];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][0][2]), xs * wsA.x, gbA.x), fmaf(gr128_fi128(acc[mt][0][3]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][1][2]), xs * wsA.z, gbA.z), fmaf(gr128_fi128(acc[mt][1][3]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][2][2]), xs * wsB.x, gbB.x), fmaf(gr128_fi128(acc[mt][2][3]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][3][2]), xs * wsB.z, gbB.z), fmaf(gr128_fi128(acc[mt][3][3]), xs * wsB.w, gbB.w));
          if (gr128_anyNonFinite8(o) && ovf) atomicExch(ovf, 1u);
          *reinterpret_cast<uint4*>(qkvgOut + (qB - w0) * NQ128 + cStart) = o;
        }
      }
    }
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)swapBias; (void)q0; (void)count; (void)w0; (void)w1; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// GRID-IN KERNEL 2: Streaming BN=32 Fallback (100 KB sm_86: 11.3 KB SMEM, 4 blk/SM = 16w/SM)
// ============================================================================

template <class PT, bool TR>
__global__ void __launch_bounds__(128, 4)
gridIn128S32I8K(const PT* __restrict__ pair, const float* __restrict__ lnScale,
                const float* __restrict__ lnOffset, const uint8_t* __restrict__ packedW,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut, half* __restrict__ bias,
                int n, int stride, int heads, bool swapBias,
                size_t q0, size_t count, size_t w0, size_t w1, unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr128_sm(smem);
  const uint32_t sWbBase = smBase + 8192u;
  float* sSc = reinterpret_cast<float*>(smem + 8192 + 2048);
  float* sOf = sSc + 128;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t row0 = q0 + (size_t)blockIdx.x * 128;
  const size_t qEnd = q0 + count;
  const bool needGemm = (row0 < w1) && (row0 + 128 > w0);
  if (!bias && !needGemm) return;

  sSc[tid] = lnScale[tid];
  sOf[tid] = lnOffset[tid];
  if (bias) {
    gr128_cp16(sWbBase + (uint32_t)(tid * 16), packedW + 65536 + (size_t)tid * 16, true);
    gr128_cpCommit();
  }
  __syncthreads();

  const unsigned nu = (unsigned)n;
  const bool full = (row0 + 128 <= qEnd);
  auto srcOf = [&](size_t q) -> size_t {
    if constexpr (!TR) return q;
    const unsigned qu = (unsigned)q, rAtt = qu / nu, jAtt = qu - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  uint32_t xa[2][4][4];
  float rxs[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const size_t qA = row0 + (size_t)(warp * 32 + mt * 16 + g);
    const size_t qB = qA + 8;
    const bool okA = full || (qA < qEnd);
    const bool okB = full || (qB < qEnd);
    uint32_t qLo[4], qHi[4];
    rxs[mt][0] = gr128_regLnQuantRow<PT>(pair, okA ? srcOf(qA) : 0, okA, sSc, sOf, tig, qLo, qHi);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { xa[mt][ks][0] = qLo[ks]; xa[mt][ks][2] = qHi[ks]; }
    rxs[mt][1] = gr128_regLnQuantRow<PT>(pair, okB ? srcOf(qB) : 0, okB, sSc, sOf, tig, qLo, qHi);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { xa[mt][ks][1] = qLo[ks]; xa[mt][ks][3] = qHi[ks]; }
  }

  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)gr128_sw32(bRow0, bC16);

  if (bias) {
    gr128_cpWait<0>();
    __syncthreads();
    int bacc[2][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) bacc[m][nt][e] = 0;
    if (heads <= 8) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t bf[4];
        gr128_ldsm4(bf, sWbBase + (uint32_t)(ks * 512) + ldB0);
        gr128_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
        gr128_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t bf[4];
        gr128_ldsm4(bf, sWbBase + (uint32_t)(ks * 512) + ldB0);
        gr128_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
        gr128_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
        gr128_mmaS8(bacc[0][1], xa[0][ks], bf[2], bf[3]);
        gr128_mmaS8(bacc[1][1], xa[1][ks], bf[2], bf[3]);
      }
    }
    __syncthreads();
    constexpr int LDO = 132;
    half* Os = reinterpret_cast<half*>(smem);
    const float* wbScale = reinterpret_cast<const float*>(packedW + 65536 + 2048 + NQ128 * sizeof(float));
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int lr0 = warp * 32 + mt * 16 + g, lr1 = lr0 + 8;
      const float rs0 = rxs[mt][0] * GR128_LOG2E, rs1 = rxs[mt][1] * GR128_LOG2E;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int hBase = nt * 8 + tig * 2;
        const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
        Os[hBase * LDO + lr0]     = __float2half(gr128_fi128(bacc[mt][nt][0]) * (rs0 * wbs.x));
        Os[(hBase+1) * LDO + lr0] = __float2half(gr128_fi128(bacc[mt][nt][1]) * (rs0 * wbs.y));
        Os[hBase * LDO + lr1]     = __float2half(gr128_fi128(bacc[mt][nt][2]) * (rs1 * wbs.x));
        Os[(hBase+1) * LDO + lr1] = __float2half(gr128_fi128(bacc[mt][nt][3]) * (rs1 * wbs.y));
      }
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 4) {
#pragma unroll
      for (int r = lane; r < 128; r += 32) {
        const size_t q = row0 + (size_t)r;
        if (full || q < qEnd) {
          const unsigned qu = (unsigned)q, qa = qu / nu, qb_ = qu - qa * nu;
          const unsigned a = TR ? qb_ : qa, b = TR ? qa : qb_;
          const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
          half* dstRow = bias + ((size_t)h * nu + bi) * stride;
          const half bv = Os[h * LDO + r];
          if (gr128_h1NonFinite(bv) && ovf) atomicExch(ovf, 1u);
          dstRow[bj] = bv;
          if (stride > n && bj + 1u == nu) {
#pragma unroll 1
            for (int pj = n; pj < stride; ++pj) dstRow[pj] = __float2half(0.f);
          }
        }
      }
    }
    if (!needGemm) return;
    __syncthreads();
  }

  auto issueTile = [&](int t, int st) {
    const uint32_t dst = smBase + (uint32_t)(st * 4096 + tid * 16);
    const uint8_t* src = packedW + (size_t)t * 4096 + tid * 16;
    gr128_cp16(dst, src, true);
    gr128_cp16(dst + 2048u, src + 2048, true);
    gr128_cpCommit();
  };
  issueTile(0, 0);

  const float* wScale = reinterpret_cast<const float*>(packedW + 65536 + 2048);
  const bool wholeWin = full && (row0 >= w0) && (row0 + 128 <= w1);
  for (int t = 0; t < 16; ++t) {
    const int st = t & 1;
    gr128_cpWait<0>();
    __syncthreads();
    if (t + 1 < 16) issueTile(t + 1, st ^ 1);
    int acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;
    const uint32_t tileBase = smBase + (uint32_t)(st * 4096);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t kBase = tileBase + (uint32_t)(ks * 1024) + ldB0;
      uint32_t b0[4], b1[4];
      gr128_ldsm4(b0, kBase);
      gr128_ldsm4(b1, kBase + 512u);
      gr128_mmaS8(acc[0][0], xa[0][ks], b0[0], b0[1]);
      gr128_mmaS8(acc[0][1], xa[0][ks], b0[2], b0[3]);
      gr128_mmaS8(acc[1][0], xa[1][ks], b0[0], b0[1]);
      gr128_mmaS8(acc[1][1], xa[1][ks], b0[2], b0[3]);
      gr128_mmaS8(acc[0][2], xa[0][ks], b1[0], b1[1]);
      gr128_mmaS8(acc[0][3], xa[0][ks], b1[2], b1[3]);
      gr128_mmaS8(acc[1][2], xa[1][ks], b1[0], b1[1]);
      gr128_mmaS8(acc[1][3], xa[1][ks], b1[2], b1[3]);
    }
    const int cStart = t * 32 + tig * 8;
    const float4 wsA = __ldg(reinterpret_cast<const float4*>(wScale + cStart));
    const float4 wsB = __ldg(reinterpret_cast<const float4*>(wScale + cStart + 4));
    const bool hasGb = (gateBias != nullptr) && (t >= 12);
    const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - 384))) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - 384) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const size_t qA = row0 + (size_t)(warp * 32 + mt * 16 + g);
      const size_t qB = qA + 8;
      if (wholeWin || (qA >= w0 && qA < w1 && (full || qA < qEnd))) {
        const float xs = rxs[mt][0];
        uint4 o; half2* h = reinterpret_cast<half2*>(&o);
        h[0] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][0][0]), xs * wsA.x, gbA.x), fmaf(gr128_fi128(acc[mt][0][1]), xs * wsA.y, gbA.y));
        h[1] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][1][0]), xs * wsA.z, gbA.z), fmaf(gr128_fi128(acc[mt][1][1]), xs * wsA.w, gbA.w));
        h[2] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][2][0]), xs * wsB.x, gbB.x), fmaf(gr128_fi128(acc[mt][2][1]), xs * wsB.y, gbB.y));
        h[3] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][3][0]), xs * wsB.z, gbB.z), fmaf(gr128_fi128(acc[mt][3][1]), xs * wsB.w, gbB.w));
        if (gr128_anyNonFinite8(o) && ovf) atomicExch(ovf, 1u);
        *reinterpret_cast<uint4*>(qkvgOut + (qA - w0) * NQ128 + cStart) = o;
      }
      if (wholeWin || (qB >= w0 && qB < w1 && (full || qB < qEnd))) {
        const float xs = rxs[mt][1];
        uint4 o; half2* h = reinterpret_cast<half2*>(&o);
        h[0] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][0][2]), xs * wsA.x, gbA.x), fmaf(gr128_fi128(acc[mt][0][3]), xs * wsA.y, gbA.y));
        h[1] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][1][2]), xs * wsA.z, gbA.z), fmaf(gr128_fi128(acc[mt][1][3]), xs * wsA.w, gbA.w));
        h[2] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][2][2]), xs * wsB.x, gbB.x), fmaf(gr128_fi128(acc[mt][2][3]), xs * wsB.y, gbB.y));
        h[3] = __floats2half2_rn(fmaf(gr128_fi128(acc[mt][3][2]), xs * wsB.z, gbB.z), fmaf(gr128_fi128(acc[mt][3][3]), xs * wsB.w, gbB.w));
        if (gr128_anyNonFinite8(o) && ovf) atomicExch(ovf, 1u);
        *reinterpret_cast<uint4*>(qkvgOut + (qB - w0) * NQ128 + cStart) = o;
      }
    }
  }
  gr128_cpWait<0>();
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)swapBias; (void)q0; (void)count; (void)w0; (void)w1; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// GRID-IN EXACT FP32 FALLBACK KERNEL (Device-predicated, CUDA-Graph safe)
// ============================================================================
// Exits immediately on *ovf == 0 (normal path). When INT8 quantization overshoot produces a
// non-finite half in qkvgOut or bias, recomputes every non-finite element in exact FP32 from
// pair + original FP16 weights before attention runs.
template <class PT>
__device__ __forceinline__ void gr128_fp32LnWarp(const PT* __restrict__ pair, size_t srcRow,
                                                 const float* __restrict__ lnScale,
                                                 const float* __restrict__ lnOffset,
                                                 int lane, float (&y)[4]) {
  const int c0 = lane * 4;
  const uint2 u2 = *reinterpret_cast<const uint2*>(pair + srcRow * C128 + c0);
  const float2 f0 = gr128_u32ToF2<PT>(u2.x), f1 = gr128_u32ToF2<PT>(u2.y);
  float s = (f0.x + f0.y) + (f1.x + f1.y);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s * (1.f / 128.f);
  const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
  float qd = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) qd += __shfl_xor_sync(0xffffffffu, qd, o);
  float y0, y1, y2, y3;
  if (__builtin_expect(isfinite(mean) && isfinite(qd), 1)) {
    const float inv = rsqrtf(qd * (1.f / 128.f) + 1e-5f);
    y0 = d0 * inv; y1 = d1 * inv; y2 = d2 * inv; y3 = d3 * inv;
  } else {
    constexpr float INV_C = 1.f / 128.f;
    constexpr float S = 0x1p-72f;
    float s2 = (f0.x * INV_C + f0.y * INV_C) + (f1.x * INV_C + f1.y * INV_C);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    const float ms = s2 * S;
    const float ds0 = fmaf(f0.x, S, -ms), ds1 = fmaf(f0.y, S, -ms);
    const float ds2 = fmaf(f1.x, S, -ms), ds3 = fmaf(f1.y, S, -ms);
    float qs = (ds0 * ds0 + ds1 * ds1) + (ds2 * ds2 + ds3 * ds3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    const float vs = qs * INV_C;
    const float inv = rsqrtf(vs == 0.f ? 1e-5f : vs);
    y0 = ds0 * inv; y1 = ds1 * inv; y2 = ds2 * inv; y3 = ds3 * inv;
  }
  const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + c0));
  const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + c0));
  y[0] = fmaf(y0, sc.x, of.x);
  y[1] = fmaf(y1, sc.y, of.y);
  y[2] = fmaf(y2, sc.z, of.z);
  y[3] = fmaf(y3, sc.w, of.w);
}

template <class PT, bool TR>
__global__ void __launch_bounds__(128, 4)
gridIn128FixupK(const PT* __restrict__ pair, const float* __restrict__ lnScale,
                const float* __restrict__ lnOffset,
                const half* __restrict__ Wq, const half* __restrict__ Wk,
                const half* __restrict__ Wv, const half* __restrict__ Wg,
                const half* __restrict__ Wb, const float* __restrict__ gateBias,
                half* __restrict__ qkvgOut, half* __restrict__ bias,
                int n, int stride, int heads, bool swapBias,
                size_t q0, size_t count, size_t w0, size_t w1,
                const unsigned* __restrict__ ovf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  if (!ovf || *ovf == 0u) return;
  const int warp = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
  const int nWarps = (int)(gridDim.x * 4u);
  const int lane = (int)(threadIdx.x & 31);
  const int k0 = lane * 4;
  const unsigned nu = (unsigned)n;
  const size_t qEnd = q0 + count;
  auto srcOf = [&](size_t q) -> size_t {
    if constexpr (!TR) return q;
    const unsigned qu = (unsigned)q, rAtt = qu / nu, jAtt = qu - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  // 1. Recompute any non-finite elements in qkvgOut [w0, w1)
  const size_t nGemm = (w1 > w0) ? (w1 - w0) : 0;
  for (size_t r = (size_t)warp; r < nGemm; r += (size_t)nWarps) {
    const size_t q = w0 + r;
    if (q < q0 || q >= qEnd) continue;
    const uint4 a0 = *reinterpret_cast<const uint4*>(qkvgOut + r * NQ128 + lane * 16);
    const uint4 a1 = *reinterpret_cast<const uint4*>(qkvgOut + r * NQ128 + lane * 16 + 8);
    if (!__any_sync(0xffffffffu, gr128_anyNonFinite8(a0) || gr128_anyNonFinite8(a1))) continue;
    float y[4];
    gr128_fp32LnWarp<PT>(pair, srcOf(q), lnScale, lnOffset, lane, y);
    for (int col = 0; col < NQ128; ++col) {
      if (!gr128_h1NonFinite(qkvgOut[r * NQ128 + col])) continue;
      const int sec = col >> 7, c = col & 127;
      float w0v, w1v, w2v, w3v;
      if (sec == 2) {
        w0v = __half2float(Wv[(size_t)(k0 + 0) * C128 + c]);
        w1v = __half2float(Wv[(size_t)(k0 + 1) * C128 + c]);
        w2v = __half2float(Wv[(size_t)(k0 + 2) * C128 + c]);
        w3v = __half2float(Wv[(size_t)(k0 + 3) * C128 + c]);
      } else {
        const half* Wp = (sec == 0) ? Wq : (sec == 1) ? Wk : Wg;
        const uint2 u2 = *reinterpret_cast<const uint2*>(Wp + (size_t)c * C128 + k0);
        const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
        const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
        w0v = wf0.x; w1v = wf0.y; w2v = wf1.x; w3v = wf1.y;
      }
      float dot = fmaf(y[0], w0v, fmaf(y[1], w1v, fmaf(y[2], w2v, y[3] * w3v)));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      if (sec == 3 && gateBias) dot += gateBias[c];
      if (lane == 0) qkvgOut[r * NQ128 + col] = __float2half(dot);
    }
  }

  // 2. Recompute any non-finite elements in bias [q0, q0 + count)
  if (bias) {
    for (size_t idx = (size_t)warp; idx < count; idx += (size_t)nWarps) {
      const size_t q = q0 + idx;
      const unsigned qu = (unsigned)q, qa = qu / nu, qb_ = qu - qa * nu;
      const unsigned a = TR ? qb_ : qa, b = TR ? qa : qb_;
      const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
      const bool laneBad = (lane < heads) && (gr128_h1NonFinite(bias[((size_t)lane * nu + bi) * stride + bj]) != 0u);
      unsigned badMask = __ballot_sync(0xffffffffu, laneBad);
      if (!badMask) continue;
      float y[4];
      gr128_fp32LnWarp<PT>(pair, srcOf(q), lnScale, lnOffset, lane, y);
      while (badMask) {
        const int h = __ffs((int)badMask) - 1;
        badMask &= badMask - 1u;
        const float w0v = __half2float(Wb[(size_t)(k0 + 0) * heads + h]);
        const float w1v = __half2float(Wb[(size_t)(k0 + 1) * heads + h]);
        const float w2v = __half2float(Wb[(size_t)(k0 + 2) * heads + h]);
        const float w3v = __half2float(Wb[(size_t)(k0 + 3) * heads + h]);
        float dot = fmaf(y[0], w0v, fmaf(y[1], w1v, fmaf(y[2], w2v, y[3] * w3v)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) bias[((size_t)h * nu + bi) * stride + bj] = __float2half(dot * GR128_LOG2E);
      }
    }
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)Wq; (void)Wk; (void)Wv; (void)Wg; (void)Wb;
  (void)gateBias; (void)qkvgOut; (void)bias; (void)n; (void)stride; (void)heads; (void)swapBias;
  (void)q0; (void)count; (void)w0; (void)w1; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// GRID-OUT KERNEL: Persistent 16KB Wout + Zero-Xs + Zero-Ys + Contiguous-Pair tr=1
// ============================================================================

template <class PT, bool TR>
__global__ void __launch_bounds__(128, 4)
gridOut128I8K(const half* __restrict__ gathered, const uint8_t* __restrict__ packedW,
              const float* __restrict__ ob, PT* __restrict__ pair,
              int n, size_t q0, size_t rows)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr128_sm(smem);
  float* sWs = reinterpret_cast<float*>(smem + 16384);
  float* sOb = sWs + 128;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;

  // Cooperative prologue: load ENTIRE 16 KB Wout + 512 B wScale + 512 B ob ONCE!
  for (int i = tid; i < 1024; i += 128)
    gr128_cp16(smBase + (uint32_t)(i * 16), packedW + (size_t)i * 16, true);
  sWs[tid] = reinterpret_cast<const float*>(packedW + 16384)[tid];
  sOb[tid] = ob ? ob[tid] : 0.f;
  gr128_cpCommit();
  gr128_cpWait<0>();
  __syncthreads();

  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)gr128_sw32(bRow0, bC16);
  const unsigned nu = (unsigned)n;
  const bool pairContig = TR && ((q0 % (size_t)n) == 0) && ((rows % (size_t)n) == 0);
  const unsigned rStart = pairContig ? (unsigned)(q0 / nu) : 0u;
  const unsigned chunkR = pairContig ? (unsigned)(rows / nu) : 1u;
  const size_t totalTiles = (rows + 15) / 16;

  for (size_t tile = (size_t)blockIdx.x * 4 + warp; tile < totalTiles; tile += (size_t)gridDim.x * 4) {
    const size_t p0 = tile * 16;
    const size_t pA = p0 + (size_t)g;
    const size_t pB = pA + 8;
    const bool okA = (pA < rows);
    const bool okB = (pB < rows);
    size_t srcA = 0, srcB = 0, dstA = 0, dstB = 0;
    if constexpr (!TR) {
      srcA = pA; srcB = pB;
      dstA = q0 + pA; dstB = q0 + pB;
    } else if (pairContig) {
      // Contiguous-pair schedule: p = j * chunkR + rl -> pair[j, rStart + rl] is 100% contiguous!
      if (okA) {
        const unsigned pu = (unsigned)pA, j = pu / chunkR, rl = pu - j * chunkR;
        srcA = (size_t)rl * nu + j;
        dstA = (size_t)j * nu + (rStart + rl);
      }
      if (okB) {
        const unsigned pu = (unsigned)pB, j = pu / chunkR, rl = pu - j * chunkR;
        srcB = (size_t)rl * nu + j;
        dstB = (size_t)j * nu + (rStart + rl);
      }
    } else {
      srcA = pA; srcB = pB;
      if (okA) { const unsigned Q = (unsigned)(q0 + pA), a = Q / nu; dstA = (size_t)(Q - a * nu) * nu + a; }
      if (okB) { const unsigned Q = (unsigned)(q0 + pB), a = Q / nu; dstB = (size_t)(Q - a * nu) * nu + a; }
    }

    // Prefetch ALL 4 uint4s of pair residual BEFORE gathered quant + IMMA!
    uint4 pvA[4], pvB[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cStart = t * 32 + tig * 8;
      pvA[t] = okA ? *reinterpret_cast<const uint4*>(pair + dstA * C128 + cStart) : make_uint4(0u, 0u, 0u, 0u);
      pvB[t] = okB ? *reinterpret_cast<const uint4*>(pair + dstB * C128 + cStart) : make_uint4(0u, 0u, 0u, 0u);
    }

    uint32_t xa[4][4];
    uint32_t qLo[4], qHi[4];
    const float rsA = gr128_regHalfQuantRow(gathered, srcA, okA, tig, qLo, qHi);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { xa[ks][0] = qLo[ks]; xa[ks][2] = qHi[ks]; }
    const float rsB = gr128_regHalfQuantRow(gathered, srcB, okB, tig, qLo, qHi);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { xa[ks][1] = qLo[ks]; xa[ks][3] = qHi[ks]; }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      int acc[4][4];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nj][e] = 0;
      const uint32_t tileBase = smBase + (uint32_t)(t * 4096);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t kBase = tileBase + (uint32_t)(ks * 1024) + ldB0;
        uint32_t b0[4], b1[4];
        gr128_ldsm4(b0, kBase);
        gr128_ldsm4(b1, kBase + 512u);
        gr128_mmaS8(acc[0], xa[ks], b0[0], b0[1]);
        gr128_mmaS8(acc[1], xa[ks], b0[2], b0[3]);
        gr128_mmaS8(acc[2], xa[ks], b1[0], b1[1]);
        gr128_mmaS8(acc[3], xa[ks], b1[2], b1[3]);
      }
      const int cStart = t * 32 + tig * 8;
      const float4 wsA = *reinterpret_cast<const float4*>(sWs + cStart);
      const float4 wsB = *reinterpret_cast<const float4*>(sWs + cStart + 4);
      const float4 obA = *reinterpret_cast<const float4*>(sOb + cStart);
      const float4 obB = *reinterpret_cast<const float4*>(sOb + cStart + 4);
      if (okA) {
        const float2 p0 = gr128_u32ToF2<PT>(pvA[t].x), p1 = gr128_u32ToF2<PT>(pvA[t].y);
        const float2 p2 = gr128_u32ToF2<PT>(pvA[t].z), p3 = gr128_u32ToF2<PT>(pvA[t].w);
        uint4 o;
        o.x = gr128_f2ToU32<PT>(p0.x + fmaf(gr128_fi128(acc[0][0]), rsA * wsA.x, obA.x),
                                p0.y + fmaf(gr128_fi128(acc[0][1]), rsA * wsA.y, obA.y));
        o.y = gr128_f2ToU32<PT>(p1.x + fmaf(gr128_fi128(acc[1][0]), rsA * wsA.z, obA.z),
                                p1.y + fmaf(gr128_fi128(acc[1][1]), rsA * wsA.w, obA.w));
        o.z = gr128_f2ToU32<PT>(p2.x + fmaf(gr128_fi128(acc[2][0]), rsA * wsB.x, obB.x),
                                p2.y + fmaf(gr128_fi128(acc[2][1]), rsA * wsB.y, obB.y));
        o.w = gr128_f2ToU32<PT>(p3.x + fmaf(gr128_fi128(acc[3][0]), rsA * wsB.z, obB.z),
                                p3.y + fmaf(gr128_fi128(acc[3][1]), rsA * wsB.w, obB.w));
        *reinterpret_cast<uint4*>(pair + dstA * C128 + cStart) = o;
      }
      if (okB) {
        const float2 p0 = gr128_u32ToF2<PT>(pvB[t].x), p1 = gr128_u32ToF2<PT>(pvB[t].y);
        const float2 p2 = gr128_u32ToF2<PT>(pvB[t].z), p3 = gr128_u32ToF2<PT>(pvB[t].w);
        uint4 o;
        o.x = gr128_f2ToU32<PT>(p0.x + fmaf(gr128_fi128(acc[0][2]), rsB * wsA.x, obA.x),
                                p0.y + fmaf(gr128_fi128(acc[0][3]), rsB * wsA.y, obA.y));
        o.y = gr128_f2ToU32<PT>(p1.x + fmaf(gr128_fi128(acc[1][2]), rsB * wsA.z, obA.z),
                                p1.y + fmaf(gr128_fi128(acc[1][3]), rsB * wsA.w, obA.w));
        o.z = gr128_f2ToU32<PT>(p2.x + fmaf(gr128_fi128(acc[2][2]), rsB * wsB.x, obB.x),
                                p2.y + fmaf(gr128_fi128(acc[2][3]), rsB * wsB.y, obB.y));
        o.w = gr128_f2ToU32<PT>(p3.x + fmaf(gr128_fi128(acc[3][2]), rsB * wsB.z, obB.z),
                                p3.y + fmaf(gr128_fi128(acc[3][3]), rsB * wsB.w, obB.w));
        *reinterpret_cast<uint4*>(pair + dstB * C128 + cStart) = o;
      }
    }
  }
#else
  (void)gathered; (void)packedW; (void)ob; (void)pair; (void)n; (void)q0; (void)rows;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// HOST DISPATCH & WEIGHT CACHES (CUDA-12.8 explicit types, CaptureRelaxed safe)
// ============================================================================
#ifndef LF_GRID128_STANDALONE

inline int deviceSms() {
  static const int sms = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return sms;
}

inline bool eligibleAmpereCard() {
  static const bool ok = bf16Kernels() && ccOf() >= 80 && ccOf() < 89;
  return ok;
}

// Allow single-chunk grid.chain on Ampere when gateBias/outBias are present (e.g. RoseTTAFold3 N=1000):
// both baseline gridInK/gridOutK and grid128_80 natively support gateBias and outBias without Hopper's gridbias90.
inline bool allowBiasChain() {
#if LF_GRID128_I8_SM80
  return eligibleAmpereCard() && !hopperKernels();
#else
  return false;
#endif
}

template <class Fn>
inline void runPackSafe(Fn fn) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    fn(STREAM);
    pdlMarkPack();
  } else {
    ::CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    fn(side);
    CK(cudaStreamSynchronize(side));
  }
}

inline bool usePersistentIn() {
  static const bool p8 = smHolds(2, IN_P8_SMEM);
  return p8;
}

inline bool canRun(int heads, size_t pairs) {
#if LF_GRID128_I8_SM80
  if (!eligibleAmpereCard() || !int8Asked() || !PAIR16) return false;
  if (heads < 1 || heads > 16 || pairs < 16384 || pairs > (size_t)UINT32_MAX) return false;
  const bool inOk = usePersistentIn() || smHolds(4, IN_S32_SMEM);
  return inOk && smHolds(4, OUT_SMEM);
#else
  (void)heads; (void)pairs;
  return false;
#endif
}

inline const uint8_t* getPackedInW(const std::string& pre, int heads) {
  using Key = std::tuple<const half*, const half*, const half*, const half*, const half*, int>;
  static LF_TLS std::map<Key, uint8_t*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { if (kv.second) CK(lfFree(kv.second)); }
      cache.clear();
    });
    hooked = true;
  }
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  const half* Wb = Wh(pre + ".pairBiasProjection");
  Key key{Wq, Wk, Wv, Wg, Wb, heads};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  uint8_t* d = nullptr;
  CK(keptMalloc(&d, IN_PACKED_BYTES));
  runPackSafe([&](cudaStream_t st) {
    packGrid128InI8K<<<(unsigned)(NQ128 + 16), C128, 0, st>>>(Wq, Wk, Wv, Wg, Wb, heads, d);
  });
  return cache[key] = d;
}

inline const uint8_t* getPackedOutW(const std::string& pre) {
  static LF_TLS std::map<const half*, uint8_t*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { if (kv.second) CK(lfFree(kv.second)); }
      cache.clear();
    });
    hooked = true;
  }
  const half* Wo = Wh(pre + ".outputProjection");
  auto it = cache.find(Wo);
  if (it != cache.end()) return it->second;
  uint8_t* d = nullptr;
  CK(keptMalloc(&d, OUT_PACKED_BYTES));
  runPackSafe([&](cudaStream_t st) {
    packGrid128OutI8K<<<C128, C128, 0, st>>>(Wo, d);
  });
  return cache[Wo] = d;
}

template <bool TR>
inline bool ensureInP8Attr() {
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
#if LF_PAIR_FP16
    smemAttr((gridIn128P8I8K<half, TR>), (int)IN_P8_SMEM);
#else
    smemAttr((gridIn128P8I8K<__nv_bfloat16, TR>), (int)IN_P8_SMEM);
#endif
    attr = true;
  }
  return true;
}

inline unsigned* ovfDev() {
  static LF_TLS unsigned* d = nullptr;
  if (!d) {
    if (capturingNow()) return nullptr;
    CK(cudaMalloc(&d, sizeof(unsigned)));
    CK(cudaMemset(d, 0, sizeof(unsigned)));
  }
  return d;
}

inline bool prepare(const std::string& pre, int heads, size_t pairs, bool tr) {
#if LF_GRID128_I8_SM80
  if (!canRun(heads, pairs)) return false;
  if (!ovfDev()) return false;
  if (usePersistentIn() && ((pairs + 255) / 256 >= (size_t)deviceSms())) {
    const bool ok = tr ? ensureInP8Attr<true>() : ensureInP8Attr<false>();
    if (!ok) return false;
  }
  return getPackedInW(pre, heads) != nullptr && getPackedOutW(pre) != nullptr;
#else
  (void)pre; (void)heads; (void)pairs; (void)tr;
  return false;
#endif
}

template <bool TR>
inline void launchIn(const float* pair, const float* sc, const float* of,
                     const uint8_t* pw, const half* Wq, const half* Wk, const half* Wv,
                     const half* Wg, const half* Wb, const float* gateBias,
                     half* qkvgOut, half* bias, int n, int stride, int heads, bool swapBias,
                     size_t q0, size_t count, size_t w0, size_t w1) {
  unsigned* ovf = ovfDev();
  CK(cudaMemsetAsync(ovf, 0, sizeof(unsigned), STREAM));
  const bool runP8 = usePersistentIn() && ((count + 255) / 256 >= (size_t)deviceSms());
  if (runP8) {
    const size_t tiles = (count + 31) / 32;
    const unsigned grid = (unsigned)std::min<size_t>((size_t)deviceSms() * 2, (tiles + 7) / 8);
    if (!grid) return;
#if LF_PAIR_FP16
    gridIn128P8I8K<half, TR><<<grid, 256, IN_P8_SMEM, STREAM>>>(
      reinterpret_cast<const half*>(pair), sc, of, pw, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#else
    gridIn128P8I8K<__nv_bfloat16, TR><<<grid, 256, IN_P8_SMEM, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, pw, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#endif
  } else {
    const unsigned grid = (unsigned)((count + 127) / 128);
    if (!grid) return;
#if LF_PAIR_FP16
    gridIn128S32I8K<half, TR><<<grid, 128, IN_S32_SMEM, STREAM>>>(
      reinterpret_cast<const half*>(pair), sc, of, pw, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#else
    gridIn128S32I8K<__nv_bfloat16, TR><<<grid, 128, IN_S32_SMEM, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, pw, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#endif
  }
  const size_t workRows = bias ? count : ((w1 > w0) ? (w1 - w0) : 0);
  const unsigned fixGrid = (unsigned)std::min<size_t>((size_t)deviceSms() * 4, (workRows + 3) / 4);
  if (fixGrid) {
#if LF_PAIR_FP16
    gridIn128FixupK<half, TR><<<fixGrid, 128, 0, STREAM>>>(
      reinterpret_cast<const half*>(pair), sc, of, Wq, Wk, Wv, Wg, Wb, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#else
    gridIn128FixupK<__nv_bfloat16, TR><<<fixGrid, 128, 0, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, Wq, Wk, Wv, Wg, Wb, gateBias, qkvgOut, bias,
      n, stride, heads, swapBias, q0, count, w0, w1, ovf);
#endif
  }
}

inline void runIn(const float* pair, const std::string& pre, const float* gateBias,
                  half* qkvgOut, half* bias, int n, int stride, int heads,
                  bool tr, bool swapBias, size_t q0, size_t count, size_t w0, size_t w1) {
#if LF_GRID128_I8_SM80
  const uint8_t* pw = getPackedInW(pre, heads);
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  const half* Wb = Wh(pre + ".pairBiasProjection");
  if (tr) launchIn<true>(pair, sc, of, pw, Wq, Wk, Wv, Wg, Wb, gateBias, qkvgOut, bias, n, stride, heads, swapBias, q0, count, w0, w1);
  else    launchIn<false>(pair, sc, of, pw, Wq, Wk, Wv, Wg, Wb, gateBias, qkvgOut, bias, n, stride, heads, swapBias, q0, count, w0, w1);
#else
  (void)pair; (void)pre; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)tr; (void)swapBias;
  (void)q0; (void)count; (void)w0; (void)w1;
#endif
}

template <bool TR>
inline void launchOut(const half* gathered, const uint8_t* pw, const float* ob,
                      float* pair, int n, size_t q0, size_t rows) {
  const size_t tiles = (rows + 15) / 16;
  const unsigned grid = (unsigned)std::min<size_t>((size_t)deviceSms() * 4, (tiles + 3) / 4);
  if (!grid) return;
#if LF_PAIR_FP16
  gridOut128I8K<half, TR><<<grid, 128, OUT_SMEM, STREAM>>>(
    gathered, pw, ob, reinterpret_cast<half*>(pair), n, q0, rows);
#else
  gridOut128I8K<__nv_bfloat16, TR><<<grid, 128, OUT_SMEM, STREAM>>>(
    gathered, pw, ob, reinterpret_cast<__nv_bfloat16*>(pair), n, q0, rows);
#endif
}

inline void runOut(const half* gathered, const std::string& pre, const float* ob,
                   float* pair, int n, size_t q0, size_t rows, bool tr) {
#if LF_GRID128_I8_SM80
  const uint8_t* pw = getPackedOutW(pre);
  if (tr) launchOut<true>(gathered, pw, ob, pair, n, q0, rows);
  else    launchOut<false>(gathered, pw, ob, pair, n, q0, rows);
#else
  (void)gathered; (void)pre; (void)ob; (void)pair; (void)n; (void)q0; (void)rows; (void)tr;
#endif
}

#endif  // LF_GRID128_STANDALONE

}  // namespace grid128_80

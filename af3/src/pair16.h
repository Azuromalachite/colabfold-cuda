// The element type of a pair held in 16 bits (PAIR16, t.p16, TRUNK_PAIR16): the STORAGE of the residual alone. The operands of the
// matrix products read from it keep their own types (bf16, f16, e4m3).
//   LF_PAIR_FP16=1  FP16: 11 significant bits, |x| <= 65,504
//   LF_PAIR_FP16=0  BF16: 8 significant bits, the range of a float (the default)
// Under measurement (build.sh --define=LF_PAIR_FP16=1): without an MSA, bf16's rounding in the first two passes tips OpenBind-0's
// streptavidin into a wrong fold in 34 of 64 exports, FP16's in none (A100). cf-af3 on an Ampere or Ada card only: the
// kernels of the others read bf16 alone, and there such a build runs --f32 and refuses the rest (af3.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef LF_PAIR_FP16
#define LF_PAIR_FP16 0
#endif
#if LF_PAIR_FP16
using P16 = __half; using P162 = __half2;
__host__ __device__ __forceinline__ float2 p2f(P162 v) { return __half22float2(v); }
__host__ __device__ __forceinline__ P162 f2p(float a, float b) { return __floats2half2_rn(a, b); }
__host__ __device__ __forceinline__ float p1f(P16 v) { return __half2float(v); }
__host__ __device__ __forceinline__ P16 f1p(float v) { return __float2half(v); }
#else
using P16 = __nv_bfloat16; using P162 = __nv_bfloat162;
__host__ __device__ __forceinline__ float2 p2f(P162 v) { return __bfloat1622float2(v); }
__host__ __device__ __forceinline__ P162 f2p(float a, float b) { return __floats2bfloat162_rn(a, b); }
__host__ __device__ __forceinline__ float p1f(P16 v) { return __bfloat162float(v); }
__host__ __device__ __forceinline__ P16 f1p(float v) { return __float2bfloat16(v); }
#endif

// Opt-in BF16 storage for the trunk's MSA residual stream t.msa (default-OFF: 0).
// 0 = off; 1 = on under --approx; 2 = on for all --fast folds (exact 16-bit and --approx).
#ifndef LF_MSA_BF16
#define LF_MSA_BF16 0
#endif
#if LF_MSA_BF16 != 0 && LF_MSA_BF16 != 1 && LF_MSA_BF16 != 2
#error "LF_MSA_BF16 must be 0, 1, or 2"
#endif

__host__ __device__ __forceinline__ float* msaRowPtr(float* base, size_t elemOff, bool m16) {
  return m16 ? reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(base) + elemOff) : (base + elemOff);
}
__host__ __device__ __forceinline__ const float* msaRowPtr(const float* base, size_t elemOff, bool m16) {
  return m16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(base) + elemOff) : (base + elemOff);
}

template <class MT>
__device__ __forceinline__ float msaLoad1(const float* base, size_t idx);
template <>
__device__ __forceinline__ float msaLoad1<float>(const float* base, size_t idx) { return __ldg(base + idx); }
template <>
__device__ __forceinline__ float msaLoad1<__nv_bfloat16>(const float* base, size_t idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(base) + idx));
#else
  (void)base; (void)idx; __trap(); return 0.f;
#endif
}

template <class MT>
__device__ __forceinline__ void msaStore1(float* base, size_t idx, float v);
template <>
__device__ __forceinline__ void msaStore1<float>(float* base, size_t idx, float v) { base[idx] = v; }
template <>
__device__ __forceinline__ void msaStore1<__nv_bfloat16>(float* base, size_t idx, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  reinterpret_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(v);
#else
  (void)base; (void)idx; (void)v; __trap();
#endif
}

template <class MT>
__device__ __forceinline__ float4 msaLoad4(const float* base, size_t idx4);
template <>
__device__ __forceinline__ float4 msaLoad4<float>(const float* base, size_t idx4) {
  return __ldg(reinterpret_cast<const float4*>(base) + idx4);
}
template <>
__device__ __forceinline__ float4 msaLoad4<__nv_bfloat16>(const float* base, size_t idx4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(base) + idx4);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
#else
  (void)base; (void)idx4; __trap(); return make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}

template <class MT>
__device__ __forceinline__ void msaStore4(float* base, size_t idx4, float4 v);
template <>
__device__ __forceinline__ void msaStore4<float>(float* base, size_t idx4, float4 v) {
  reinterpret_cast<float4*>(base)[idx4] = v;
}
template <>
__device__ __forceinline__ void msaStore4<__nv_bfloat16>(float* base, size_t idx4, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  reinterpret_cast<uint2*>(base)[idx4] = u;
#else
  (void)base; (void)idx4; (void)v; __trap();
#endif
}

template <class MT>
__device__ __forceinline__ void msaAdd2(float* base, size_t idx2, float a, float b);
template <>
__device__ __forceinline__ void msaAdd2<float>(float* base, size_t idx2, float a, float b) {
  float2* o = reinterpret_cast<float2*>(base) + idx2;
  float2 x = *o; x.x += a; x.y += b; *o = x;
}
template <>
__device__ __forceinline__ void msaAdd2<__nv_bfloat16>(float* base, size_t idx2, float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(base) + idx2;
  float2 x = __bfloat1622float2(*o);
  *o = __floats2bfloat162_rn(x.x + a, x.y + b);
#else
  (void)base; (void)idx2; (void)a; (void)b; __trap();
#endif
}

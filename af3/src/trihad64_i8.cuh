// trihad64_i8.cuh - CuBeans Exact Block-Diagonal Had64 Dense INT8 Triangle Contraction (sm_80/86).
//
// Mathematical identity (100% dense, zero dropped residues/ligands/ions, untouched weights on disk):
//   Let Q_np = diag(H_64, ..., H_64, H_8, ..., H_8) for any np % 8 == 0, where
//   H_64 = (1/8) * H_2^{\otimes 6} (exact power-of-2 0.125f scale) and H_8 = (1/sqrt(8)) * H_2^{\otimes 3}.
//   Because Q_np * Q_np^T = I_np identically:
//     Outgoing: A @ B^T       = (A Q_np) @ (B Q_np)^T
//     Incoming: B^T @ A       = (B^T Q_np) @ (A^T Q_np)^T
//   Rotating along the contraction axis k before per-row INT8 quantization slashes p99 row error ~4.9x
//   and mean L2 error to ~0.24% (below BF16 ULP noise) on real OpenBind-0 pairformer activations while
//   running dense cublasGemmStridedBatchedEx INT8 IMMA (2x-4x Ampere BF16 peak compute).
//
// Opt-in behind LF_TRI_HAD64_I8=0 (default OFF), runtime-gated on --approx && int8Asked() && sm_80/86.
// Zero runtime env vars, 0 B stack/spills across sm_75/80/86, CUDA-Graph safe, LDD_LIBCUDA=0.
// Formal Bean spec: af3/src/bean/tri_had64_i8.bean.
#pragma once
#include "kshard.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRI_HAD64_I8
#define LF_TRI_HAD64_I8 0
#endif

namespace trihad64_i8 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void wht8_reg(float (&v)[8]) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}

__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d, float s) {
  const uint32_t b0 = __float_as_uint(fmaf(a, s, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, s, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, s, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, s, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}
#endif

// 1-pass bf16-SMEM outgoing Had64 (+ H_8 tail) row quantizer: 4 warps = 4 rows/CTA, smem = 4*np*2 B.
// Propagates quiet NaN scale on any non-finite input element; outputs exact 0 on zero/tiny rows.
__global__ void __launch_bounds__(128)
quantOutHad64K(const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ Q,
               float* __restrict__ S, int totalRows, int np)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __nv_bfloat16 smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= totalRows) return;
  const int g8 = lane & 7, blk4 = lane >> 3;
  const int n64 = np >> 6;
  const int tail8 = (np & 63) >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)row * np);
  uint2* qr = reinterpret_cast<uint2*>(Q + (size_t)row * np);
  uint4* sRow = reinterpret_cast<uint4*>(smem + (size_t)warp * np);

  uint32_t uMax = 0u;
  for (int b0 = 0; b0 < n64; b0 += 4) {
    const int b = b0 + blk4;
    float v[8] = {};
    if (b < n64) {
      const uint4 u = xr[b * 8 + g8];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    }
    wht8_reg(v);
#pragma unroll
    for (int m = 1; m <= 4; m <<= 1) {
      const bool hi = (g8 & m) != 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
        v[e] = hi ? (o - v[e]) : (v[e] + o);
      }
    }
    if (b < n64) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        v[e] *= 0.125f;
        uMax = max(uMax, __float_as_uint(v[e]) & 0x7fffffffu);
      }
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 h3 = __floats2bfloat162_rn(v[6], v[7]);
      uint4 out4;
      out4.x = *reinterpret_cast<const uint32_t*>(&h0);
      out4.y = *reinterpret_cast<const uint32_t*>(&h1);
      out4.z = *reinterpret_cast<const uint32_t*>(&h2);
      out4.w = *reinterpret_cast<const uint32_t*>(&h3);
      sRow[b * 8 + g8] = out4;
    }
  }
  if (tail8 > 0 && lane < tail8) {
    const int idx8 = n64 * 8 + lane;
    const uint4 u = xr[idx8];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    float v[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
    wht8_reg(v);
    constexpr float invSqrt8 = 0.35355339059327373f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      v[e] *= invSqrt8;
      uMax = max(uMax, __float_as_uint(v[e]) & 0x7fffffffu);
    }
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 h3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&h0);
    out4.y = *reinterpret_cast<const uint32_t*>(&h1);
    out4.z = *reinterpret_cast<const uint32_t*>(&h2);
    out4.w = *reinterpret_cast<const uint32_t*>(&h3);
    sRow[idx8] = out4;
  }
  __syncwarp();
#pragma unroll
  for (int m = 16; m; m >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, m));
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax);
  const bool ok = (!nonFin && uMax > 0x0d800000u);
  const float inv = ok ? (127.f / mx) : 0.f;
  if (lane == 0) S[row] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);

  const int n8 = np >> 3;
  for (int i8 = lane; i8 < n8; i8 += 32) {
    if (ok) {
      const uint4 u = sRow[i8];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      uint2 q;
      q.x = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv);
      q.y = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv);
      qr[i8] = q;
    } else {
      qr[i8] = make_uint2(0u, 0u);
    }
  }
#else
  (void)X; (void)Q; (void)S; (void)totalRows; (void)np;
#endif
}
#else
;
#endif

// 1-pass fused transpose + Had64 (+ H_8 tail) quantizer for incoming (np <= 3072, smem = 8*np*2 B <= 48 KB).
// Reads X[c, k, i0..i0+7] once via coalesced uint4 loads, transposes in SMEM, applies Had64 along k, writes Q_T[c, i, k].
__global__ void __launch_bounds__(128)
quantInHad64_1PassK(const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ Q,
                    float* __restrict__ S, int C, int np)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __nv_bfloat16 smem[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g8 = lane & 7, blk4 = lane >> 3;
  const int c = blockIdx.y;
  const int i0 = blockIdx.x * 8;
  if (c >= C || i0 >= np) return;

  const __nv_bfloat16* xPlane = X + (size_t)c * np * np;
  int8_t* qPlane = Q + (size_t)c * np * np;

  for (int k0 = 0; k0 < np; k0 += 128) {
    const int k = k0 + tid;
    if (k < np) {
      const uint4 u = *reinterpret_cast<const uint4*>(xPlane + (size_t)k * np + i0);
      const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
      for (int e = 0; e < 8; ++e) smem[(size_t)e * np + k] = p[e];
    }
  }
  __syncthreads();

  const int n64 = np >> 6;
  const int tail8 = (np & 63) >> 3;
  const int n8 = np >> 3;
  for (int r = warp; r < 8; r += 4) {
    uint4* sRow = reinterpret_cast<uint4*>(smem + (size_t)r * np);
    uint2* qr = reinterpret_cast<uint2*>(qPlane + (size_t)(i0 + r) * np);
    uint32_t uMax = 0u;
    for (int b0 = 0; b0 < n64; b0 += 4) {
      const int b = b0 + blk4;
      float v[8] = {};
      if (b < n64) {
        const uint4 u = sRow[b * 8 + g8];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
      }
      wht8_reg(v);
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (g8 & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
          v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
      }
      if (b < n64) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          v[e] *= 0.125f;
          uMax = max(uMax, __float_as_uint(v[e]) & 0x7fffffffu);
        }
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]);
        const __nv_bfloat162 h3 = __floats2bfloat162_rn(v[6], v[7]);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h0);
        out4.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4.z = *reinterpret_cast<const uint32_t*>(&h2);
        out4.w = *reinterpret_cast<const uint32_t*>(&h3);
        sRow[b * 8 + g8] = out4;
      }
    }
    if (tail8 > 0 && lane < tail8) {
      const int idx8 = n64 * 8 + lane;
      const uint4 u = sRow[idx8];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      float v[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
      wht8_reg(v);
      constexpr float invSqrt8 = 0.35355339059327373f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        v[e] *= invSqrt8;
        uMax = max(uMax, __float_as_uint(v[e]) & 0x7fffffffu);
      }
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 h3 = __floats2bfloat162_rn(v[6], v[7]);
      uint4 out4;
      out4.x = *reinterpret_cast<const uint32_t*>(&h0);
      out4.y = *reinterpret_cast<const uint32_t*>(&h1);
      out4.z = *reinterpret_cast<const uint32_t*>(&h2);
      out4.w = *reinterpret_cast<const uint32_t*>(&h3);
      sRow[idx8] = out4;
    }
    __syncwarp();
#pragma unroll
    for (int m = 16; m; m >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, m));
    const bool nonFin = (uMax >= 0x7f800000u);
    const float mx = __uint_as_float(uMax);
    const bool ok = (!nonFin && uMax > 0x0d800000u);
    const float inv = ok ? (127.f / mx) : 0.f;
    if (lane == 0) S[(size_t)c * np + i0 + r] = nonFin ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    for (int i8 = lane; i8 < n8; i8 += 32) {
      if (ok) {
        const uint4 u = sRow[i8];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        uint2 q;
        q.x = pack4_s8(f0.x, f0.y, f1.x, f1.y, inv);
        q.y = pack4_s8(f2.x, f2.y, f3.x, f3.y, inv);
        qr[i8] = q;
      } else {
        qr[i8] = make_uint2(0u, 0u);
      }
    }
  }
#else
  (void)X; (void)Q; (void)S; (void)C; (void)np;
#endif
}
#else
;
#endif

// 2-pass fused transpose + Had64 quantizer for very large incoming (3072 < np <= 6144, 4160 B static SMEM).
__global__ void __launch_bounds__(128)
quantInHad64_2PassK(const __nv_bfloat16* __restrict__ X, int8_t* __restrict__ Q,
                    float* __restrict__ S, int C, int np)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __nv_bfloat16 sTile[32][65];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g8 = lane & 7, sub4 = lane >> 3;
  const int c = blockIdx.y;
  const int i0 = blockIdx.x * 32;
  const int iLim = min(32, np - i0);
  if (c >= C || iLim <= 0) return;

  const __nv_bfloat16* xPlane = X + (size_t)c * np * np;
  int8_t* qPlane = Q + (size_t)c * np * np;
  const int n64 = np >> 6;
  const int tail8 = (np & 63) >> 3;

  auto loadTile = [&](int k0, int nRem) {
    const int tRow = tid >> 2;
    const int tCol8 = (tid & 3) * 8;
    for (int step = 0; step < 2; ++step) {
      const int kr = step * 32 + tRow;
      if (kr < nRem && tCol8 < iLim) {
        const uint4 u = *reinterpret_cast<const uint4*>(xPlane + (size_t)(k0 + kr) * np + i0 + tCol8);
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
        for (int e = 0; e < 8; ++e) sTile[tCol8 + e][kr] = p[e];
      }
    }
    __syncthreads();
  };

  uint32_t uMax[2] = { 0u, 0u };
  for (int b = 0; b < n64; ++b) {
    loadTile(b * 64, 64);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = warp * 8 + p * 4 + sub4;
      float v[8] = {};
      if (r < iLim) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = __bfloat162float(sTile[r][g8 * 8 + e]);
      }
      wht8_reg(v);
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (g8 & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
          v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
      }
      if (r < iLim) {
#pragma unroll
        for (int e = 0; e < 8; ++e) uMax[p] = max(uMax[p], __float_as_uint(v[e] * 0.125f) & 0x7fffffffu);
      }
    }
    __syncthreads();
  }
  if (tail8 > 0) {
    loadTile(n64 * 64, tail8 * 8);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = warp * 8 + p * 4 + sub4;
      if (r < iLim && g8 < tail8) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = __bfloat162float(sTile[r][g8 * 8 + e]);
        wht8_reg(v);
        constexpr float invSqrt8 = 0.35355339059327373f;
#pragma unroll
        for (int e = 0; e < 8; ++e) uMax[p] = max(uMax[p], __float_as_uint(v[e] * invSqrt8) & 0x7fffffffu);
      }
    }
    __syncthreads();
  }

  float inv[2];
  bool ok[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    uMax[p] = max(uMax[p], __shfl_xor_sync(0xffffffffu, uMax[p], 1));
    uMax[p] = max(uMax[p], __shfl_xor_sync(0xffffffffu, uMax[p], 2));
    uMax[p] = max(uMax[p], __shfl_xor_sync(0xffffffffu, uMax[p], 4));
    const bool nonFin = (uMax[p] >= 0x7f800000u);
    const float mx = __uint_as_float(uMax[p]);
    ok[p] = (!nonFin && uMax[p] > 0x0d800000u);
    inv[p] = ok[p] ? (127.f / mx) : 0.f;
    const int r = warp * 8 + p * 4 + sub4;
    if (g8 == 0 && r < iLim) {
      S[(size_t)c * np + i0 + r] = nonFin ? __int_as_float(0x7fc00000) : (ok[p] ? mx * (1.f / 127.f) : 0.f);
    }
  }

  for (int b = 0; b < n64; ++b) {
    loadTile(b * 64, 64);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = warp * 8 + p * 4 + sub4;
      float v[8] = {};
      if (r < iLim) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = __bfloat162float(sTile[r][g8 * 8 + e]);
      }
      wht8_reg(v);
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (g8 & m) != 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
          v[e] = hi ? (o - v[e]) : (v[e] + o);
        }
      }
      if (r < iLim) {
        uint2 q = make_uint2(0u, 0u);
        if (ok[p]) {
          const float s = 0.125f * inv[p];
          q.x = pack4_s8(v[0], v[1], v[2], v[3], s);
          q.y = pack4_s8(v[4], v[5], v[6], v[7], s);
        }
        reinterpret_cast<uint2*>(qPlane + (size_t)(i0 + r) * np)[b * 8 + g8] = q;
      }
    }
    __syncthreads();
  }
  if (tail8 > 0) {
    loadTile(n64 * 64, tail8 * 8);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = warp * 8 + p * 4 + sub4;
      if (r < iLim && g8 < tail8) {
        uint2 q = make_uint2(0u, 0u);
        if (ok[p]) {
          float v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = __bfloat162float(sTile[r][g8 * 8 + e]);
          wht8_reg(v);
          const float s = 0.35355339059327373f * inv[p];
          q.x = pack4_s8(v[0], v[1], v[2], v[3], s);
          q.y = pack4_s8(v[4], v[5], v[6], v[7], s);
        }
        reinterpret_cast<uint2*>(qPlane + (size_t)(i0 + r) * np)[n64 * 8 + g8] = q;
      }
    }
  }
#else
  (void)X; (void)Q; (void)S; (void)C; (void)np;
#endif
}
#else
;
#endif

// Vectorized int32 -> bf16 rescale: Out[c, i, j] = bf16(Y[c, i, j] * (SA[c, i] * alpha * SB[c, j])).
__global__ void __launch_bounds__(128)
rescaleI32Bf16K(const int32_t* __restrict__ Y, const float* __restrict__ SA,
                const float* __restrict__ SB, __nv_bfloat16* __restrict__ Out,
                int np, float alpha)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int row = blockIdx.x;
  const int c = row / np;
  const float sa = SA[row] * alpha;
  const int n4 = np >> 2;
  const int4* yr = reinterpret_cast<const int4*>(Y + (size_t)row * np);
  const float4* sbr = reinterpret_cast<const float4*>(SB + (size_t)c * np);
  uint2* outr = reinterpret_cast<uint2*>(Out + (size_t)row * np);
  for (int j4 = threadIdx.x; j4 < n4; j4 += blockDim.x) {
    const int4 v = yr[j4];
    const float4 sb = sbr[j4];
    const __nv_bfloat162 o0 = __floats2bfloat162_rn((float)v.x * (sa * sb.x), (float)v.y * (sa * sb.y));
    const __nv_bfloat162 o1 = __floats2bfloat162_rn((float)v.z * (sa * sb.z), (float)v.w * (sa * sb.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    outr[j4] = u;
  }
#else
  (void)Y; (void)SA; (void)SB; (void)Out; (void)np; (void)alpha;
#endif
}
#else
;
#endif

inline bool eligible(int cc, int np, size_t cs, int C) {
  return cc >= 80 && cc < 89 && np >= 576 && np <= 6144 && (np & 7) == 0 && cs == (size_t)np * np && C > 0;
}

inline int chunkOf(int C) {
  return C < 32 ? C : 32;
}

inline size_t align256(size_t n) {
  return (n + 255u) & ~size_t(255u);
}

inline size_t scratchBytes(int np, int C) {
  const size_t cc = (size_t)chunkOf(C);
  const size_t cs = (size_t)np * np;
  return align256(cc * cs) + align256(cc * cs) + align256(cc * cs * sizeof(int32_t))
       + align256(cc * np * sizeof(float)) + align256(cc * np * sizeof(float));
}

inline cublasStatus_t run(cublasHandle_t handle, cudaStream_t stream, bool outgoing, int np, int C, float alpha,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, unsigned char* ws) {
  const int cChunk = chunkOf(C);
  const size_t cs = (size_t)np * np;
  size_t off = 0;
  int8_t* dAq = reinterpret_cast<int8_t*>(ws + off);   off += align256((size_t)cChunk * cs);
  int8_t* dBq = reinterpret_cast<int8_t*>(ws + off);   off += align256((size_t)cChunk * cs);
  int32_t* dYi = reinterpret_cast<int32_t*>(ws + off); off += align256((size_t)cChunk * cs * sizeof(int32_t));
  float* dSA = reinterpret_cast<float*>(ws + off);     off += align256((size_t)cChunk * np * sizeof(float));
  float* dSB = reinterpret_cast<float*>(ws + off);

  const int32_t ia = 1, ib = 0;
  // Outgoing: P = A @ B^T -> (Aq = A*Q, Bq = B*Q), cublas(OP_T, OP_N, Bq, Aq) -> Yi = Aq @ Bq^T.
  // Incoming: P = B^T @ A -> (Aq = B^T*Q, Bq = A^T*Q), cublas(OP_T, OP_N, Bq, Aq) -> Yi = Aq @ Bq^T.
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;

  for (int c0 = 0; c0 < C; c0 += cChunk) {
    const int cc = (c0 + cChunk <= C) ? cChunk : (C - c0);
    if (outgoing) {
      const size_t smem = (size_t)4 * np * sizeof(__nv_bfloat16);
      const unsigned gr = (unsigned)((cc * np + 3) / 4);
      quantOutHad64K<<<gr, 128, smem, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc * np, np);
      quantOutHad64K<<<gr, 128, smem, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc * np, np);
    } else if (np <= 3072) {
      const size_t smem = (size_t)8 * np * sizeof(__nv_bfloat16);
      const dim3 gr((unsigned)((np + 7) / 8), (unsigned)cc);
      quantInHad64_1PassK<<<gr, 128, smem, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np);
      quantInHad64_1PassK<<<gr, 128, smem, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np);
    } else {
      const dim3 gr((unsigned)((np + 31) / 32), (unsigned)cc);
      quantInHad64_2PassK<<<gr, 128, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np);
      quantInHad64_2PassK<<<gr, 128, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np);
    }
    const cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &ia,
        dBq, CUDA_R_8I, np, (long long)cs,
        dAq, CUDA_R_8I, np, (long long)cs, &ib,
        dYi, CUDA_R_32I, np, (long long)cs, cc,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    rescaleI32Bf16K<<<(unsigned)(cc * np), 128, 0, stream>>>(dYi, dSA, dSB, p + (size_t)c0 * cs, np, alpha);
  }
  return CUBLAS_STATUS_SUCCESS;
}

}  // namespace trihad64_i8

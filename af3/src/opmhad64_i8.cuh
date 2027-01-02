// Ampere (sm_80..sm_88) Had64 Dense INT8 Outer Product Mean (OPM) Contraction
// (P[(i,c), (j,e)] = down * sum_{s=0}^{S-1} L[s, i, c] * R[s, j, e]).
//
// Targets the FP16 cuBLAS OPM GEMM in af3/src/trunk.cuh (~6.34 s / 224 calls on 5lc8_dimer1334
// at S=2048; works across ALL pair widths C=128..512 and ALL models: OpenBind-0, Boltz-2, AF3,
// Protenix-2, Mol-1, OpenDDE-v2, RosettaFold3):
//   - Default OFF (-DLF_OPM_HAD64_I8=0); enable with --define=LF_OPM_HAD64_I8=1.
//   - Optional orthogonal Q_Sp = diag(H_64, ..., H_64) rotation (--define=LF_OPM_HAD64_ROT=1
//     default when enabled, 0 for raw INT8 ablation): exact 0.125f = 2^-3 scale along zero-padded
//     Sp = ceil(S/64)*64 spreads sparse/spiky MSA row outliers across 64-lane blocks before
//     per-column symmetric INT8 quantization (staged max_abs / 127, retry on invalid range).
//   - 100% sector-coalesced 16-col transpose + Had64 quantizer:
//       * Sp <= 1024: 1-pass (<= 32 KB SMEM, zero intermediate HBM buffer).
//       * Sp >  1024: 2-pass (16 KB SMEM, 6 CTAs/SM, handles any S up to 65536).
//   - cuBLAS INT8 IMMA (CUBLAS_COMPUTE_32I) in BiSub=32 (N=1024) sub-chunks with 128-aligned Mp
//     (only 167 MB Pi32 scratch at n=1334, always hitting cuBLAS's fastest N=1024 IMMA tile!)
//     followed by vectorized int4 -> half4 rescale directly into P for msa80::opmOut80K.
//   - Strictly Ampere (sm_80..sm_88), --fp8 (int8Asked()) + --approx (lfmath::allowApprox()),
//     O == 32, S >= 128, !sharded. 0 B stack / 0 B spills across sm_75/80/86, CUDA-Graph safe,
//     LDD_LIBCUDA=0, explicit {} braces on all if constexpr/else (CUDA 12.2/12.3/12.8+ safe).
//
// Bean spec: af3/src/bean/opm_had64_i8.bean
#pragma once
#include "kshard.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstddef>
#include <cstdint>
#include <algorithm>
#endif

#ifndef LF_OPM_HAD64_I8
#define LF_OPM_HAD64_I8 0
#endif
#ifndef LF_OPM_HAD64_FUSED_OUT
#define LF_OPM_HAD64_FUSED_OUT 0
#endif
#ifndef LF_OPM_HAD64_ROT
#define LF_OPM_HAD64_ROT 1
#endif
#ifndef LF_OPM_HAD64_SR4
#define LF_OPM_HAD64_SR4 0
#endif
#ifndef LF_OPM_HAD64_MIN_S
#define LF_OPM_HAD64_MIN_S 2048
#endif
#ifndef LF_OPM_HAD64_MIN_N
#define LF_OPM_HAD64_MIN_N 256
#endif

namespace opmhad64_i8 {

#if LF_OPM_HAD64_I8 || defined(LF_OPM_HAD64_STANDALONE)

constexpr int OPM_BISUB = 32; // Nsub = 32 * 32 = 1024 (fastest cuBLAS IMMA tile, small Pi32 scratch!)

__device__ __forceinline__ void opm_wht8_reg(float (&v)[8]) {
  auto bf = [](float& a, float& b) { float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}

__device__ __forceinline__ uint32_t opm_pack4_s8(float a, float b, float c, float d, float s) {
  uint32_t b0 = __float_as_uint(__fmaf_rn(a, s, 12582912.f));
  uint32_t b1 = __float_as_uint(__fmaf_rn(b, s, 12582912.f));
  uint32_t b2 = __float_as_uint(__fmaf_rn(c, s, 12582912.f));
  uint32_t b3 = __float_as_uint(__fmaf_rn(d, s, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ float opm_qnan() {
  return __int_as_float(0x7fc00000);
}

// Both packers read half. Rounding the FP32 absolute maximum once gives the
// maximum of those stored halves (RN is monotone). Otherwise a subnormal
// rounding up can turn +145 into byte -111, or a finite peak can stage as Inf.
// Preserve exact zero padding. A nonzero column that disappeared needs a retry.
__device__ __forceinline__ float opmStagedPeak(uint32_t uMax) {
  const float peak = __half2float(__float2half_rn(__uint_as_float(uMax)));
  return uMax && (__float_as_uint(peak) == 0u || __float_as_uint(peak) >= 0x7f800000u)
      ? opm_qnan() : peak;
}

// 1-pass coalesced 16-col transpose + optional Had64 + INT8 quantizer for Sp <= 1024.
// X[S, M] row-major half (M % 16 == 0), Q[Mp, Sp] row-major int8, Sc[Mp] float.
// SMEM = 16 * Sp * 2 B (<= 32 KB at Sp = 1024).
template <bool USE_HAD64>
__global__ void __launch_bounds__(256)
opmHad64Quant1PassK(const half* __restrict__ X, int8_t* __restrict__ Q,
                    float* __restrict__ Sc, int S, int Sp, int M, int Mp)
#if LF_OWN(3)
{
  extern __shared__ half smem[];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g8 = lane & 7, blk4 = lane >> 3;
  const int c0 = (int)blockIdx.x * 16;
  if (c0 >= Mp) return;

  const int n8 = Sp >> 3;
  if (c0 >= M) {
    for (int r = warp; r < 16 && (c0 + r) < Mp; r += 8) {
      if (lane == 0) Sc[c0 + r] = 0.f;
      uint2* qr = reinterpret_cast<uint2*>(Q + (size_t)(c0 + r) * (size_t)Sp);
      for (int i8 = lane; i8 < n8; i8 += 32) qr[i8] = make_uint2(0u, 0u);
    }
    return;
  }

  // Step 1: 100% sector-coalesced 32-byte loads (2 threads/row x 128 rows/iter)
  const int half8 = tid & 1;
  const int sRel  = tid >> 1;
  const half z = __float2half(0.f);
  for (int s0 = 0; s0 < Sp; s0 += 128) {
    const int s = s0 + sRel;
    if (s < Sp) {
      const int rBase = half8 * 8;
      if (s < S) {
        const uint4 u = *reinterpret_cast<const uint4*>(X + (size_t)s * (size_t)M + c0 + rBase);
        const half* p = reinterpret_cast<const half*>(&u);
#pragma unroll
        for (int e = 0; e < 8; ++e) smem[(size_t)(rBase + e) * (size_t)Sp + s] = p[e];
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) smem[(size_t)(rBase + e) * (size_t)Sp + s] = z;
      }
    }
  }
  __syncthreads();

  // Step 2: 8 warps x 2 rows = 16 rows, optional Had64 + bit-max + symmetric INT8 quant
  const int n64 = Sp >> 6;
  for (int r = warp; r < 16; r += 8) {
    uint4* sRow = reinterpret_cast<uint4*>(smem + (size_t)r * (size_t)Sp);
    uint2* qr   = reinterpret_cast<uint2*>(Q + (size_t)(c0 + r) * (size_t)Sp);
    uint32_t uMax = 0u;
    if constexpr (USE_HAD64) {
      for (int b0 = 0; b0 < n64; b0 += 4) {
        const int b = b0 + blk4;
        float v[8] = {};
        if (b < n64) {
          const uint4 u = sRow[b * 8 + g8];
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
          v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
          v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        }
        opm_wht8_reg(v);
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
          const half2 h0 = __floats2half2_rn(v[0], v[1]);
          const half2 h1 = __floats2half2_rn(v[2], v[3]);
          const half2 h2 = __floats2half2_rn(v[4], v[5]);
          const half2 h3 = __floats2half2_rn(v[6], v[7]);
          uint4 out4;
          out4.x = *reinterpret_cast<const uint32_t*>(&h0);
          out4.y = *reinterpret_cast<const uint32_t*>(&h1);
          out4.z = *reinterpret_cast<const uint32_t*>(&h2);
          out4.w = *reinterpret_cast<const uint32_t*>(&h3);
          sRow[b * 8 + g8] = out4;
        }
      }
      __syncwarp();
    } else {
      for (int i8 = lane; i8 < n8; i8 += 32) {
        const uint4 u = sRow[i8];
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        uMax = max(uMax, max(__float_as_uint(f0.x) & 0x7fffffffu, __float_as_uint(f0.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f1.x) & 0x7fffffffu, __float_as_uint(f1.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f2.x) & 0x7fffffffu, __float_as_uint(f2.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f3.x) & 0x7fffffffu, __float_as_uint(f3.y) & 0x7fffffffu));
      }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, m));
    const float mx = opmStagedPeak(uMax);
    const bool ok = uMax && __float_as_uint(mx) < 0x7f800000u;
    const float inv = ok ? __fdiv_rn(127.f, mx) : 0.f;
    if (lane == 0) Sc[c0 + r] = mx * (1.f / 127.f);
    for (int i8 = lane; i8 < n8; i8 += 32) {
      if (ok) {
        const uint4 u = sRow[i8];
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        uint2 q;
        q.x = opm_pack4_s8(f0.x, f0.y, f1.x, f1.y, inv);
        q.y = opm_pack4_s8(f2.x, f2.y, f3.x, f3.y, inv);
        qr[i8] = q;
      } else {
        qr[i8] = make_uint2(0u, 0u);
      }
    }
  }
}
#else
;
#endif

// 2-pass coalesced quantizer for Sp > 1024 (constant 16 KB SMEM, handles ANY S up to 65536!).
// Pass 1: Grid = (M / 16, (Sp + 511) / 512), 16 cols x up to 512 S-rows per CTA.
template <bool USE_HAD64>
__global__ void __launch_bounds__(256)
opmHad64Pass1K(const half* __restrict__ X, half* __restrict__ H, uint32_t* __restrict__ uMaxArr,
               int S, int Sp, int M)
#if LF_OWN(3)
{
  __shared__ half smem[16 * 512];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane & 7, blk4 = lane >> 3;
  const int c0 = (int)blockIdx.x * 16;
  const int sBase = (int)blockIdx.y * 512;
  if (c0 >= M || sBase >= Sp) return;
  const int sLen = min(512, Sp - sBase); // always a multiple of 64!
  const int n64Slice = sLen >> 6;
  const int n8Slice  = sLen >> 3;

  const int half8 = tid & 1, sRel = tid >> 1;
  const half z = __float2half(0.f);
  for (int sOff = 0; sOff < sLen; sOff += 128) {
    const int sLoc = sOff + sRel;
    if (sLoc < sLen) {
      const int s = sBase + sLoc;
      const int rBase = half8 * 8;
      if (s < S) {
        const uint4 u = *reinterpret_cast<const uint4*>(X + (size_t)s * (size_t)M + c0 + rBase);
        const half* p = reinterpret_cast<const half*>(&u);
#pragma unroll
        for (int e = 0; e < 8; ++e) smem[(rBase + e) * 512 + sLoc] = p[e];
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) smem[(rBase + e) * 512 + sLoc] = z;
      }
    }
  }
  __syncthreads();

  for (int r = warp; r < 16; r += 8) {
    uint4* sRow = reinterpret_cast<uint4*>(smem + r * 512);
    uint4* hRow = reinterpret_cast<uint4*>(H + (size_t)(c0 + r) * (size_t)Sp + sBase);
    uint32_t uMax = 0u;
    if constexpr (USE_HAD64) {
      for (int b0 = 0; b0 < n64Slice; b0 += 4) {
        const int b = b0 + blk4;
        float v[8] = {};
        if (b < n64Slice) {
          const uint4 u = sRow[b * 8 + g8];
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
          v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
          v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        }
        opm_wht8_reg(v);
#pragma unroll
        for (int m = 1; m <= 4; m <<= 1) {
          const bool hi = (g8 & m) != 0;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
          }
        }
        if (b < n64Slice) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            v[e] *= 0.125f;
            uMax = max(uMax, __float_as_uint(v[e]) & 0x7fffffffu);
          }
          const half2 h0 = __floats2half2_rn(v[0], v[1]);
          const half2 h1 = __floats2half2_rn(v[2], v[3]);
          const half2 h2 = __floats2half2_rn(v[4], v[5]);
          const half2 h3 = __floats2half2_rn(v[6], v[7]);
          uint4 out4;
          out4.x = *reinterpret_cast<const uint32_t*>(&h0);
          out4.y = *reinterpret_cast<const uint32_t*>(&h1);
          out4.z = *reinterpret_cast<const uint32_t*>(&h2);
          out4.w = *reinterpret_cast<const uint32_t*>(&h3);
          hRow[b * 8 + g8] = out4;
        }
      }
    } else {
      for (int i8 = lane; i8 < n8Slice; i8 += 32) {
        const uint4 u = sRow[i8];
        hRow[i8] = u;
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
        uMax = max(uMax, max(__float_as_uint(f0.x) & 0x7fffffffu, __float_as_uint(f0.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f1.x) & 0x7fffffffu, __float_as_uint(f1.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f2.x) & 0x7fffffffu, __float_as_uint(f2.y) & 0x7fffffffu));
        uMax = max(uMax, max(__float_as_uint(f3.x) & 0x7fffffffu, __float_as_uint(f3.y) & 0x7fffffffu));
      }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, m));
    if (lane == 0) atomicMax(uMaxArr + c0 + r, uMax);
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256)
opmHad64Pass2K(const half* __restrict__ H, const uint32_t* __restrict__ uMaxArr,
               int8_t* __restrict__ Q, float* __restrict__ Sc, int Sp, int M, int Mp)
#if LF_OWN(3)
{
  const int r = (int)blockIdx.x;
  if (r >= Mp) return;
  const int n8 = Sp >> 3;
  uint2* qr = reinterpret_cast<uint2*>(Q + (size_t)r * (size_t)Sp);
  if (r >= M) {
    if (threadIdx.x == 0) Sc[r] = 0.f;
    for (int i8 = (int)threadIdx.x; i8 < n8; i8 += blockDim.x) qr[i8] = make_uint2(0u, 0u);
    return;
  }
  const uint32_t uMax = uMaxArr[r];
  const float mx = opmStagedPeak(uMax);
  const bool ok = uMax && __float_as_uint(mx) < 0x7f800000u;
  const float inv = ok ? __fdiv_rn(127.f, mx) : 0.f;
  if (threadIdx.x == 0) Sc[r] = mx * (1.f / 127.f);
  const uint4* hr = reinterpret_cast<const uint4*>(H + (size_t)r * (size_t)Sp);
  for (int i8 = (int)threadIdx.x; i8 < n8; i8 += blockDim.x) {
    if (ok) {
      const uint4 u = hr[i8];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
      uint2 q;
      q.x = opm_pack4_s8(f0.x, f0.y, f1.x, f1.y, inv);
      q.y = opm_pack4_s8(f2.x, f2.y, f3.x, f3.y, inv);
      qr[i8] = q;
    } else {
      qr[i8] = make_uint2(0u, 0u);
    }
  }
}
#else
;
#endif

// Vectorized int32 -> half rescale: P[r, c] = half(Pi32[r, c] * (SL[r] * down * SR[c]))
// Supports 128-padded Pi32 stride Mp while writing exact unpadded M = n * O columns to P.
__global__ void __launch_bounds__(256)
opmRescaleI32ToHalfK(const int32_t* __restrict__ Pi32, const float* __restrict__ SL,
                     const float* __restrict__ SR, half* __restrict__ P,
                     int rows, int M, int Mp, float down, unsigned* ovf = nullptr)
#if LF_OWN(3)
{
  const int r = (int)blockIdx.x;
  if (r >= rows) return;
  const float sl = SL[r] * down;
  const int c4 = M >> 2;
  const int4* yr = reinterpret_cast<const int4*>(Pi32 + (size_t)r * (size_t)Mp);
  const float4* sr = reinterpret_cast<const float4*>(SR);
  uint2* outr = reinterpret_cast<uint2*>(P + (size_t)r * (size_t)M);
  unsigned bad = 0;
  for (int j4 = (int)threadIdx.x; j4 < c4; j4 += blockDim.x) {
    const int4 v = yr[j4];
    const float4 s = sr[j4];
    const half2 o0 = __floats2half2_rn((float)v.x * (sl * s.x), (float)v.y * (sl * s.y));
    const half2 o1 = __floats2half2_rn((float)v.z * (sl * s.z), (float)v.w * (sl * s.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&o0);
    u.y = *reinterpret_cast<const uint32_t*>(&o1);
    outr[j4] = u;
    // Includes NaN scales from either operand and overflow rounding the result.
    bad |= ((u.x & 0x7c007c00u) + 0x04000400u) | ((u.y & 0x7c007c00u) + 0x04000400u);
  }
  if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0) && !(threadIdx.x & 31))
    atomicExch(ovf, 1u);
}
#else
;
#endif

#if LF_OPM_HAD64_SR4
// Each sub-chunk has a multiple of 32 rows. Share the four right scales
// across four rows, splitting the columns to keep small prefixes parallel.
__global__ void __launch_bounds__(256)
opmRescale4RowsK(const int32_t* __restrict__ Pi32, const float* __restrict__ SL,
                 const float* __restrict__ SR, half* __restrict__ P,
                 int M, int Mp, float down, unsigned* ovf)
#if LF_OWN(3)
{
  const int r = 4 * (int)blockIdx.x;
  const float4 l = reinterpret_cast<const float4*>(SL)[blockIdx.x];
  const float sl[4] = {l.x * down, l.y * down, l.z * down, l.w * down};
  const int c4 = M >> 2;
  const int4* yr = reinterpret_cast<const int4*>(Pi32 + (size_t)r * Mp);
  uint2* outr = reinterpret_cast<uint2*>(P + (size_t)r * M);
  unsigned bad = 0;
  for (int j4 = blockIdx.y * blockDim.x + threadIdx.x; j4 < c4; j4 += gridDim.y * blockDim.x) {
    const float4 s = reinterpret_cast<const float4*>(SR)[j4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int4 v = yr[(size_t)i * (Mp >> 2) + j4];
      const half2 o0 = __floats2half2_rn((float)v.x * (sl[i] * s.x), (float)v.y * (sl[i] * s.y));
      const half2 o1 = __floats2half2_rn((float)v.z * (sl[i] * s.z), (float)v.w * (sl[i] * s.w));
      const uint2 u = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
      outr[(size_t)i * c4 + j4] = u;
      bad |= ((u.x & 0x7c007c00u) + 0x04000400u) | ((u.y & 0x7c007c00u) + 0x04000400u);
    }
  }
  if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0) && !(threadIdx.x & 31))
    atomicExch(ovf, 1u);
}
#else
;
#endif
#endif

#endif  // LF_OPM_HAD64_I8 || LF_OPM_HAD64_STANDALONE

#ifndef LF_OPM_HAD64_STANDALONE

#if LF_OPM_HAD64_I8
// Private across the output projection. Keep this outside the shared "opm." family.
constexpr const char* workKey = "opm8.work";
#endif

struct Plan {
  bool active = false;
  int n = 0, O = 0, S = 0, Sp = 0, M = 0, Mp = 0, NpadL = 0;
  int8_t* Lq = nullptr;
  int8_t* Rq = nullptr;
  float*  SL = nullptr;
  float*  SR = nullptr;
  int32_t* Pi32 = nullptr;
  unsigned* ovf = nullptr;
#if LF_OPM_HAD64_I8
  int tileRow0 = -OPM_BISUB;  // first token row of the current Pi32 tile, local to this contraction
#endif
};

inline Plan prepare(const half* L, const half* R, int n, int O, int S, int qlo, int qhi, bool isSharded) {
  Plan p{};
#if LF_OPM_HAD64_I8
  if (isSharded || qlo != 0 || qhi != n || O != 32 || S < LF_OPM_HAD64_MIN_S || n < LF_OPM_HAD64_MIN_N) return p;
  // Even 65536 products of (-128)*(-128) fit in int32. Keep the padded dimensions in int too.
  if (S <= 0 || S > 65536 || n <= 0 || n > (0x7fffffff - OPM_BISUB * O) / O) return p;
  if (SCRATCH_NS || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !lfmath::allowApprox()) return p;
  if (!L || !R || (((uintptr_t)L | (uintptr_t)R) & 15u)) return p;
  if (!int8Asked() || !bf16Kernels()) return p;  // int8Asked also checks 80 <= cc < 89 and the build
  const int M = n * O;

  const int Sp = (S + 63) & ~63;
  const int Mp = (M + 127) & ~127;
  // Pad L rows with +nSub guard rows so rOff + nSub <= NpadL for ANY i0 < n (even non-multiple-of-32 Bi!)
  const int nSub = OPM_BISUB * O;
  const int NpadL = M + nSub;

  // One private allocation: a failed optional request must leave the ordinary GEMM viable.
  // Both quantizers finish on STREAM before the first GEMM overwrites the temporary H/U.
  // M is a multiple of 32 and Sp of 64, so all views are at least 128-byte aligned.
  constexpr const char* key = workKey;
  const size_t qBytes = ((size_t)NpadL + Mp) * Sp;
  const size_t scBytes = ((size_t)NpadL + Mp) * sizeof(float);
  const size_t hBytes = Sp > 1024 ? (size_t)M * Sp * sizeof(half) : 0;
  const size_t tmpBytes = hBytes ? hBytes + (size_t)M * sizeof(uint32_t) : 0;
  const size_t gemmBytes = (size_t)nSub * Mp * sizeof(int32_t);
  const size_t workBytes = std::max(tmpBytes, gemmBytes);
  const size_t bytes = qBytes + scBytes + workBytes;
  if (capturingNow()) {
    // Only a successful eager prepare holds this private key and warms pvOvfDev.
    auto held = SCRATCH.find(key);
    if (!fl90::PV_HACC_USED || held == SCRATCH.end() || !held->second.first || held->second.second < bytes) return p;
  }
  if (!leverForScratch(key, {{key, bytes}})) return p;
  int8_t* work = scratch<int8_t>(key, bytes, false);
  if (!work) {
    LEVERS[key].taken = false;
    SCRATCH_ASKED.erase(key);  // don't retry a refused allocation in sizeScratchForCapture
    return p;
  }
  p.ovf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.n = n; p.O = O; p.S = S; p.Sp = Sp; p.M = M; p.Mp = Mp; p.NpadL = NpadL;
  p.Lq = work;
  p.Rq = work + (size_t)NpadL * Sp;
  p.Pi32 = reinterpret_cast<int32_t*>(work + qBytes);
  p.SL = reinterpret_cast<float*>(work + qBytes + workBytes);
  p.SR = p.SL + NpadL;

  constexpr bool ROT = (LF_OPM_HAD64_ROT != 0);
  if (Sp <= 1024) {
    const size_t smem = (size_t)16 * (size_t)Sp * sizeof(half);
    opmHad64Quant1PassK<ROT><<<(unsigned)(NpadL / 16), 256, smem, STREAM>>>(L, p.Lq, p.SL, S, Sp, M, NpadL);
    opmHad64Quant1PassK<ROT><<<(unsigned)(Mp / 16),    256, smem, STREAM>>>(R, p.Rq, p.SR, S, Sp, M, Mp);
  } else {
    half* tmpH = reinterpret_cast<half*>(work + qBytes);
    uint32_t* tmpU = reinterpret_cast<uint32_t*>(work + qBytes + hBytes);
    const dim3 g1((unsigned)(M / 16), (unsigned)((Sp + 511) / 512));
    CK(cudaMemsetAsync(tmpU, 0, (size_t)M * sizeof(uint32_t), STREAM));
    opmHad64Pass1K<ROT><<<g1, 256, 0, STREAM>>>(L, tmpH, tmpU, S, Sp, M);
    opmHad64Pass2K<<<(unsigned)NpadL, 256, 0, STREAM>>>(tmpH, tmpU, p.Lq, p.SL, Sp, M, NpadL);
    CK(cudaMemsetAsync(tmpU, 0, (size_t)M * sizeof(uint32_t), STREAM));
    opmHad64Pass1K<ROT><<<g1, 256, 0, STREAM>>>(R, tmpH, tmpU, S, Sp, M);
    opmHad64Pass2K<<<(unsigned)Mp, 256, 0, STREAM>>>(tmpH, tmpU, p.Rq, p.SR, Sp, M, Mp);
  }
  p.active = true;
  return p;
#else
  (void)L; (void)R; (void)n; (void)O; (void)S; (void)qlo; (void)qhi; (void)isSharded;
  return p;
#endif
}

#if LF_OPM_HAD64_I8
// Both output paths consume each tile on STREAM before cuBLAS overwrites it.
template <class Emit>
inline void runTiles(Plan& p, int i0, int bi, Emit&& emit) {
  const int32_t ia = 1, ib = 0;
  const int nSub = OPM_BISUB * p.O; // 1024
  // The previous GEMM computed all 32 rows, even where its output chunk
  // ended early. Output projection reads P and leaves Pi32 intact. Consume
  // the overlap before the next GEMM on STREAM, only if it saves a whole
  // GEMM and thus pays for the prefix rescale without adding a launch.
  const int overlap = p.tileRow0 + OPM_BISUB - i0;
  const int needed = (bi - 1) % OPM_BISUB + 1;
  int j0 = 0;
  if (overlap >= needed && overlap < OPM_BISUB) {
    j0 = std::min(bi, overlap);
    emit(0, j0, OPM_BISUB - overlap);
  }
  for (; j0 < bi; j0 += OPM_BISUB) {
    const int sub = std::min(OPM_BISUB, bi - j0);
    const int rOff = (i0 + j0) * p.O;
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, p.Mp, nSub, p.Sp, &ia,
                    p.Rq, CUDA_R_8I, p.Sp,
                    p.Lq + (size_t)rOff * (size_t)p.Sp, CUDA_R_8I, p.Sp,
                    &ib, p.Pi32, CUDA_R_32I, p.Mp,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    p.tileRow0 = i0 + j0;
    emit(j0, sub, 0);
  }
}
#endif

inline void runChunk(Plan& p, int i0, int bi, float down, half* P) {
#if LF_OPM_HAD64_I8
  auto rescale = [&](int j0, int sub, int skip) {
#if LF_OPM_HAD64_SR4
    const int groups = sub * p.O / 4;
    // Match the original full tile's 1024 blocks when there are enough columns.
    const int stripes = std::min((p.M + 1023) / 1024, (1024 + groups - 1) / groups);
    opmRescale4RowsK<<<dim3(groups, stripes), 256, 0, STREAM>>>(
        p.Pi32 + (size_t)skip * p.O * p.Mp, p.SL + (i0 + j0) * p.O, p.SR,
        P + (size_t)j0 * p.O * p.M, p.M, p.Mp, down, p.ovf);
#else
    opmRescaleI32ToHalfK<<<(unsigned)(sub * p.O), 256, 0, STREAM>>>(
        p.Pi32 + (size_t)skip * p.O * p.Mp, p.SL + (i0 + j0) * p.O, p.SR,
        P + (size_t)j0 * p.O * p.M, sub * p.O, p.M, p.Mp, down, p.ovf);
#endif
  };
  runTiles(p, i0, bi, rescale);
#else
  (void)p; (void)i0; (void)bi; (void)down; (void)P;
#endif
}

#endif  // LF_OPM_HAD64_STANDALONE

}  // namespace opmhad64_i8

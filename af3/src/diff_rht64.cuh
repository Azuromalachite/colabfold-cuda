// Ada (sm_89) INT8 IMMA denoiser path with 64-pt Rademacher-Hadamard transform (LF_DIFF_I8_RHT64).
//
// Modes (compile-time LF_DIFF_I8_RHT64):
//   0 : OFF (default)
//   1 : enabled when fp8Tensor() && !--no-fp8 && --approx=1
//   2 : enabled when fp8Tensor() && !--no-fp8 (any --approx)
//
// Models (compile-time LF_DIFF_I8_RHT64_MODELS):
//   1 Boltz-2, 2 Protenix-2, 4 OpenBind-0, 8 Mol-1, 16 RosettaFold3, 32 the others.
//   Default 63 enables all non-Chai-1 models when LF_DIFF_I8_RHT64 > 0.
//
// Scale mode (compile-time LF_DIFF_I8_RHT64_KFULL):
//   1 (default) : K_GRP=K (768 for QKVg/Out/UpSw, 1536 for Down) with 128x128 ST=3 8-warp IMMA
//                 and fused AdaLN -> RHT64 (K=768).
//   0 (fallback): K_GRP=128 exact FP32 group rescale with 128x64 ST=3 8-warp IMMA.
#pragma once
#include "kshard.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#ifndef LF_DIFF_I8_RHT64
#define LF_DIFF_I8_RHT64 0
#endif
#if LF_DIFF_I8_RHT64 < 0 || LF_DIFF_I8_RHT64 > 2
#error "LF_DIFF_I8_RHT64 must be 0, 1, or 2"
#endif
#ifndef LF_DIFF_I8_RHT64_MODELS
#define LF_DIFF_I8_RHT64_MODELS 63
#endif
#if LF_DIFF_I8_RHT64_MODELS < 0 || LF_DIFF_I8_RHT64_MODELS > 63
#error "LF_DIFF_I8_RHT64_MODELS must be in 0..63"
#endif

namespace diff_rht64 {
#if LF_DIFF_I8_RHT64
#ifndef LF_DIFF_I8_RHT64_KFULL
#define LF_DIFF_I8_RHT64_KFULL 1
#endif

static constexpr uint64_t RHAD64_SIGN = 0x965a3c69a5c3695aULL;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t su32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void imma16832(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int sw64b(int r, int c16) {
  return (r << 6) + ((c16 ^ ((r >> 1) & 3)) << 4);
}
__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d, float invSc) {
  const uint32_t b0 = __float_as_uint(fmaf(a, invSc, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, invSc, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, invSc, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, invSc, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}
__device__ __forceinline__ uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float siluF(float x) {
  return x / (1.f + __expf(-x));
}
// Exact orthonormal 64-pt Rademacher-Had64 on 8 contiguous lanes (lane & 7 holds elements [(lane&7)*8 .. +7]).
__device__ __forceinline__ void rht64_lane8(float (&v)[8], int lane) {
  const int sub = lane & 7;
  const uint32_t sbyte = (uint32_t)((RHAD64_SIGN >> (sub * 8)) & 0xffu);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if ((sbyte >> j) & 1u) v[j] = -v[j];
  }
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
#pragma unroll
  for (int mask = 1; mask <= 4; mask <<= 1) {
    const bool hi = (sub & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float o = __shfl_xor_sync(0xffffffffu, v[j], mask);
      v[j] = hi ? (o - v[j]) : (v[j] + o);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= 0.125f;
}
__device__ __forceinline__ unsigned grp16MaxBits(unsigned u) {
#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) u = max(u, __shfl_xor_sync(0xffffffffu, u, mask));
  return u;
}
__device__ __forceinline__ unsigned warpMaxBits(unsigned u) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) u = max(u, __shfl_xor_sync(0xffffffffu, u, mask));
  return u;
}
#endif

// ---- v3 K_GRP=K (768 or 1536) fast single-scale quantizer & weight packer ----
template <int K_FIXED>
__global__ void __launch_bounds__(256)
quantRowRht64FixedK(const half* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ Sc, int rows)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 8 + warp;
  if (row >= rows) return;
  constexpr int NCH = K_FIXED >> 8;
  const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)row * K_FIXED);
  uint2* qr = reinterpret_cast<uint2*>(Q + (size_t)row * K_FIXED);
  float fv[NCH][8];
  unsigned bits = 0u;
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const uint4 u = xr[(c << 5) + lane];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    fv[c][0] = f0.x; fv[c][1] = f0.y; fv[c][2] = f1.x; fv[c][3] = f1.y;
    fv[c][4] = f2.x; fv[c][5] = f2.y; fv[c][6] = f3.x; fv[c][7] = f3.y;
    rht64_lane8(fv[c], lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[c][j]) & 0x7fffffffu);
  }
  const unsigned peak = warpMaxBits(bits);
  const bool bad = peak >= 0x7f800000u;
  const float mx = bad ? 0.f : __uint_as_float(peak);
  const bool ok = !bad && mx > 1e-30f;
  const float invSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) Sc[row] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      q.x = pack4_s8(fv[c][0], fv[c][1], fv[c][2], fv[c][3], invSc);
      q.y = pack4_s8(fv[c][4], fv[c][5], fv[c][6], fv[c][7], invSc);
    }
    qr[(c << 5) + lane] = q;
  }
#endif
}
#else
;
#endif

template <int K_FIXED>
__global__ void __launch_bounds__(256)
packWeightRht64FullK(const half* __restrict__ W, int8_t* __restrict__ W8, float* __restrict__ WSc,
                     int N, int swigluMode, int I)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int outCol = (int)blockIdx.x * 8 + warp;
  if (outCol >= N) return;
  const int srcCol = (swigluMode == 1) ? ((outCol & 1) ? (I + (outCol >> 1)) : (outCol >> 1))
                   : (swigluMode == 2) ? (((outCol % 96) / 32) * I + (outCol / 96) * 32 + (outCol & 31))
                   : outCol;
  constexpr int NCH = K_FIXED >> 8;
  uint2* wr = reinterpret_cast<uint2*>(W8 + (size_t)outCol * K_FIXED);
  float fv[NCH][8];
  unsigned bits = 0u;
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const int kBase = (c << 8) + (lane << 3);
#pragma unroll
    for (int j = 0; j < 8; ++j) fv[c][j] = __half2float(W[(size_t)(kBase + j) * N + srcCol]);
    rht64_lane8(fv[c], lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[c][j]) & 0x7fffffffu);
  }
  const unsigned peak = warpMaxBits(bits);
  const bool bad = peak >= 0x7f800000u;
  const float mx = bad ? 0.f : __uint_as_float(peak);
  const bool ok = !bad && mx > 1e-30f;
  const float invSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) WSc[outCol] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    uint2 q = make_uint2(0u, 0u);
    if (ok) {
      q.x = pack4_s8(fv[c][0], fv[c][1], fv[c][2], fv[c][3], invSc);
      q.y = pack4_s8(fv[c][4], fv[c][5], fv[c][6], fv[c][7], invSc);
    }
    wr[(c << 5) + lane] = q;
  }
#endif
}
#else
;
#endif

// ---- v3 K_GRP=K 128x128 ST=3 8-warp IMMA (118 regs, 0 B stack, 2 CTAs/SM, 0 inner-loop I2F) ----
static constexpr int SMEM_STAGE_128 = 16384;
static constexpr int SMEM_GEMM_128_ST3 = 3 * SMEM_STAGE_128; // 49,152 B

template <bool SWIGLU2>
__global__ void __launch_bounds__(256, 2)
diffRht64KFull_128x128K(const int8_t* __restrict__ A, const float* __restrict__ ASc,
                        const int8_t* __restrict__ B, const float* __restrict__ BSc,
                        half* __restrict__ Out, int rows, int K, int N, int ldy, float alpha)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int BM = 128, BN = 128, ST = 3;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wy = warp >> 1, wx = warp & 1;
  const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
  const int nK64 = K >> 6;

  int32_t d[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) d[mi][ni][e] = 0;

  const int ldRowA0 = tid >> 2, ldC16 = tid & 3, ldRowA1 = ldRowA0 + 64;
  const int sAOff0 = sw64b(ldRowA0, ldC16), sAOff1 = sw64b(ldRowA1, ldC16);
  const int sBOff0 = 8192 + sAOff0, sBOff1 = 8192 + sAOff1;
  const int8_t* gA0 = A + (size_t)min(m0 + ldRowA0, rows - 1) * K + (ldC16 << 4);
  const int8_t* gA1 = A + (size_t)min(m0 + ldRowA1, rows - 1) * K + (ldC16 << 4);
  const int8_t* gB0 = B + (size_t)(n0 + ldRowA0) * K + (ldC16 << 4);
  const int8_t* gB1 = B + (size_t)(n0 + ldRowA1) * K + (ldC16 << 4);

  auto issueStage = [&](int st, int k64) {
    uint8_t* base = smem + st * SMEM_STAGE_128;
    const size_t koff = (size_t)k64 << 6;
    cp16(su32(base + sAOff0), gA0 + koff);
    cp16(su32(base + sAOff1), gA1 + koff);
    cp16(su32(base + sBOff0), gB0 + koff);
    cp16(su32(base + sBOff1), gB1 + koff);
    cpCommit();
  };

  const int lr = lane & 15, bLaneC = lane >> 4;
  const int aOffK0[2]  = { sw64b(wy * 32 + lr, bLaneC),     sw64b(wy * 32 + 16 + lr, bLaneC) };
  const int aOffK32[2] = { sw64b(wy * 32 + lr, bLaneC + 2), sw64b(wy * 32 + 16 + lr, bLaneC + 2) };
  const int bOffK0[4]  = { 8192 + sw64b(wx * 64 +  0 + lr, bLaneC),
                           8192 + sw64b(wx * 64 + 16 + lr, bLaneC),
                           8192 + sw64b(wx * 64 + 32 + lr, bLaneC),
                           8192 + sw64b(wx * 64 + 48 + lr, bLaneC) };
  const int bOffK32[4] = { 8192 + sw64b(wx * 64 +  0 + lr, bLaneC + 2),
                           8192 + sw64b(wx * 64 + 16 + lr, bLaneC + 2),
                           8192 + sw64b(wx * 64 + 32 + lr, bLaneC + 2),
                           8192 + sw64b(wx * 64 + 48 + lr, bLaneC + 2) };
  issueStage(0, 0);
  if (nK64 > 1) issueStage(1, 1);

  for (int k64 = 0; k64 < nK64; ++k64) {
    if (k64 + 2 < nK64) { issueStage((k64 + 2) % ST, k64 + 2); cpWait<1>(); }
    else cpWait<0>();
    __syncthreads();
    const uint32_t sbase = su32(smem + (k64 % ST) * SMEM_STAGE_128);
    uint32_t af0[2][4], af1[2][4], bf0[4][4], bf1[4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) ldsm4(af0[mi], sbase + aOffK0[mi]);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) ldsm4(bf0[nb], sbase + bOffK0[nb]);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) ldsm4(af1[mi], sbase + aOffK32[mi]);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) ldsm4(bf1[nb], sbase + bOffK32[nb]);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        imma16832(d[mi][nb * 2 + 0], af0[mi], bf0[nb][0], bf0[nb][2]);
        imma16832(d[mi][nb * 2 + 1], af0[mi], bf0[nb][1], bf0[nb][3]);
      }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        imma16832(d[mi][nb * 2 + 0], af1[mi], bf1[nb][0], bf1[nb][2]);
        imma16832(d[mi][nb * 2 + 1], af1[mi], bf1[nb][1], bf1[nb][3]);
      }
    __syncthreads();
  }
  cpWait<0>();

  const int rInM = lane >> 2, cInN = (lane & 3) << 1;
  const int sr0 = min(m0 + wy * 32 + rInM, rows - 1);
  const int sr1 = min(m0 + wy * 32 + rInM + 8, rows - 1);
  const int sr2 = min(m0 + wy * 32 + 16 + rInM, rows - 1);
  const int sr3 = min(m0 + wy * 32 + 16 + rInM + 8, rows - 1);
  const float au0 = __ldg(&ASc[sr0]) * (SWIGLU2 ? 1.f : alpha);
  const float au1 = __ldg(&ASc[sr1]) * (SWIGLU2 ? 1.f : alpha);
  const float au2 = __ldg(&ASc[sr2]) * (SWIGLU2 ? 1.f : alpha);
  const float au3 = __ldg(&ASc[sr3]) * (SWIGLU2 ? 1.f : alpha);
  float bSc0[8], bSc1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int c0 = n0 + wx * 64 + ni * 8 + cInN;
    bSc0[ni] = __ldg(&BSc[c0]);
    bSc1[ni] = __ldg(&BSc[c0 + 1]);
  }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = m0 + wy * 32 + mi * 16 + rInM, r1 = r0 + 8;
    const float ra = (mi == 0) ? au0 : au2, rb = (mi == 0) ? au1 : au3;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float b0 = bSc0[ni], b1 = bSc1[ni];
      const float s0 = ra * b0, s1 = ra * b1, s2 = rb * b0, s3 = rb * b1;
      if constexpr (SWIGLU2) {
        const int outC = (n0 + wx * 64 + ni * 8 + cInN) >> 1;
        if (r0 < rows) Out[(size_t)r0 * ldy + outC] = __float2half_rn(siluF((float)d[mi][ni][0] * s0) * ((float)d[mi][ni][1] * s1));
        if (r1 < rows) Out[(size_t)r1 * ldy + outC] = __float2half_rn(siluF((float)d[mi][ni][2] * s2) * ((float)d[mi][ni][3] * s3));
      } else {
        const int c0 = n0 + wx * 64 + ni * 8 + cInN;
        if (r0 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r0 * ldy + c0) = packH2((float)d[mi][ni][0] * s0, (float)d[mi][ni][1] * s1);
        if (r1 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r1 * ldy + c0) = packH2((float)d[mi][ni][2] * s2, (float)d[mi][ni][3] * s3);
      }
    }
  }
#endif
}
#else
;
#endif

// ---- v2 K_GRP=128 fallback kernels (preserved behind LF_DIFF_I8_RHT64_KFULL=0) ----
__global__ void __launch_bounds__(256)
quantRowRht64_128K(const half* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ Sc, int rows, int K)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 8 + warp;
  if (row >= rows) return;
  const int nGrp = K >> 7, grpInWarp = lane >> 4, n256 = K >> 8;
  const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)row * K);
  uint2* qr = reinterpret_cast<uint2*>(Q + (size_t)row * K);
  float* sr = Sc + (size_t)row * nGrp;
  for (int c = 0; c < n256; ++c) {
    const int i = (c << 5) + lane;
    const uint4 u = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
    rht64_lane8(fv, lane);
    unsigned bits = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[j]) & 0x7fffffffu);
    const unsigned peak = grp16MaxBits(bits);
    const bool bad = peak >= 0x7f800000u;
    const float mx = bad ? 0.f : __uint_as_float(peak);
    const bool ok = !bad && mx > 1e-30f;
    const float invSc = ok ? (127.f / mx) : 0.f;
    uint2 q = make_uint2(0u, 0u);
    if (ok) { q.x = pack4_s8(fv[0], fv[1], fv[2], fv[3], invSc); q.y = pack4_s8(fv[4], fv[5], fv[6], fv[7], invSc); }
    qr[i] = q;
    if ((lane & 15) == 0) sr[(c << 1) + grpInWarp] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
  if (nGrp & 1) {
    const int baseI = n256 << 5;
    const int i = baseI + (lane < 16 ? lane : 0);
    const uint4 u = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
    rht64_lane8(fv, lane);
    unsigned bits = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[j]) & 0x7fffffffu);
    const unsigned peak = grp16MaxBits(bits);
    if (lane < 16) {
      const bool bad = peak >= 0x7f800000u;
      const float mx = bad ? 0.f : __uint_as_float(peak);
      const bool ok = !bad && mx > 1e-30f;
      const float invSc = ok ? (127.f / mx) : 0.f;
      uint2 q = make_uint2(0u, 0u);
      if (ok) { q.x = pack4_s8(fv[0], fv[1], fv[2], fv[3], invSc); q.y = pack4_s8(fv[4], fv[5], fv[6], fv[7], invSc); }
      qr[baseI + lane] = q;
      if (lane == 0) sr[nGrp - 1] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  }
#endif
}
#else
;
#endif

__global__ void __launch_bounds__(256)
packWeightRht64_128K(const half* __restrict__ W, int8_t* __restrict__ W8, float* __restrict__ WSc,
                     int K, int N, bool swiglu2, int I)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int outCol = (int)blockIdx.x * 8 + warp;
  if (outCol >= N) return;
  const int srcCol = swiglu2 ? ((outCol & 1) ? (I + (outCol >> 1)) : (outCol >> 1)) : outCol;
  const int nGrp = K >> 7, n256 = K >> 8;
  uint2* wr = reinterpret_cast<uint2*>(W8 + (size_t)outCol * K);
  float* sr = WSc + (size_t)outCol * nGrp;
  for (int c = 0; c < n256; ++c) {
    const int kBase = (c << 8) + (lane << 3);
    float fv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) fv[j] = __half2float(W[(size_t)(kBase + j) * N + srcCol]);
    rht64_lane8(fv, lane);
    unsigned bits = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[j]) & 0x7fffffffu);
    const unsigned peak = grp16MaxBits(bits);
    const bool bad = peak >= 0x7f800000u;
    const float mx = bad ? 0.f : __uint_as_float(peak);
    const bool ok = !bad && mx > 1e-30f;
    const float invSc = ok ? (127.f / mx) : 0.f;
    uint2 q = make_uint2(0u, 0u);
    if (ok) { q.x = pack4_s8(fv[0], fv[1], fv[2], fv[3], invSc); q.y = pack4_s8(fv[4], fv[5], fv[6], fv[7], invSc); }
    wr[(c << 5) + lane] = q;
    if ((lane & 15) == 0) sr[(c << 1) + (lane >> 4)] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
  }
  if (nGrp & 1) {
    const int kBase = (n256 << 8) + ((lane < 16 ? lane : 0) << 3);
    float fv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) fv[j] = __half2float(W[(size_t)(kBase + j) * N + srcCol]);
    rht64_lane8(fv, lane);
    unsigned bits = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) bits = max(bits, __float_as_uint(fv[j]) & 0x7fffffffu);
    const unsigned peak = grp16MaxBits(bits);
    if (lane < 16) {
      const bool bad = peak >= 0x7f800000u;
      const float mx = bad ? 0.f : __uint_as_float(peak);
      const bool ok = !bad && mx > 1e-30f;
      const float invSc = ok ? (127.f / mx) : 0.f;
      uint2 q = make_uint2(0u, 0u);
      if (ok) { q.x = pack4_s8(fv[0], fv[1], fv[2], fv[3], invSc); q.y = pack4_s8(fv[4], fv[5], fv[6], fv[7], invSc); }
      wr[(n256 << 5) + lane] = q;
      if (lane == 0) sr[nGrp - 1] = bad ? __int_as_float(0x7fc00000) : (ok ? mx * (1.f / 127.f) : 0.f);
    }
  }
#endif
}
#else
;
#endif

static constexpr int SMEM_STAGE_64 = 12288;
static constexpr int SMEM_GEMM_64_ST3 = 3 * SMEM_STAGE_64;

template <bool SWIGLU2>
__global__ void __launch_bounds__(256, 2)
diffRht64Gemm128x64_8wK(const int8_t* __restrict__ A, const float* __restrict__ ASc,
                        const int8_t* __restrict__ B, const float* __restrict__ BSc,
                        half* __restrict__ Out, int rows, int K, int N, int ldy, float alpha)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int BM = 128, BN = 64, ST = 3;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wy = warp >> 1, wx = warp & 1;
  const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
  const int nK64 = K >> 6, nGrp = K >> 7;
  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;
  const int ldRowA0 = tid >> 2, ldC16 = tid & 3, ldRowA1 = ldRowA0 + 64;
  const int sAOff0 = sw64b(ldRowA0, ldC16), sAOff1 = sw64b(ldRowA1, ldC16), sBOff0 = 8192 + sAOff0;
  const int8_t* gA0 = A + (size_t)min(m0 + ldRowA0, rows - 1) * K + (ldC16 << 4);
  const int8_t* gA1 = A + (size_t)min(m0 + ldRowA1, rows - 1) * K + (ldC16 << 4);
  const int8_t* gB0 = B + (size_t)(n0 + ldRowA0) * K + (ldC16 << 4);
  auto issueStage = [&](int st, int k64) {
    uint8_t* base = smem + st * SMEM_STAGE_64; const size_t koff = (size_t)k64 << 6;
    cp16(su32(base + sAOff0), gA0 + koff); cp16(su32(base + sAOff1), gA1 + koff); cp16(su32(base + sBOff0), gB0 + koff); cpCommit();
  };
  const int lr = lane & 15, bLaneC = lane >> 4;
  const int aOffK0[2]  = { sw64b(wy * 32 + lr, bLaneC), sw64b(wy * 32 + 16 + lr, bLaneC) };
  const int aOffK32[2] = { sw64b(wy * 32 + lr, bLaneC + 2), sw64b(wy * 32 + 16 + lr, bLaneC + 2) };
  const int bOffK0[2]  = { 8192 + sw64b(wx * 32 + lr, bLaneC), 8192 + sw64b(wx * 32 + 16 + lr, bLaneC) };
  const int bOffK32[2] = { 8192 + sw64b(wx * 32 + lr, bLaneC + 2), 8192 + sw64b(wx * 32 + 16 + lr, bLaneC + 2) };
  issueStage(0, 0); if (nK64 > 1) issueStage(1, 1);
  int32_t d[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) d[mi][ni][e] = 0;
  const int rInM = lane >> 2, cInN = (lane & 3) << 1;
  const int sr0 = min(m0 + wy * 32 + rInM, rows - 1), sr1 = min(m0 + wy * 32 + rInM + 8, rows - 1);
  const int sr2 = min(m0 + wy * 32 + 16 + rInM, rows - 1), sr3 = min(m0 + wy * 32 + 16 + rInM + 8, rows - 1);
  for (int k64 = 0; k64 < nK64; ++k64) {
    if (k64 + 2 < nK64) { issueStage((k64 + 2) % ST, k64 + 2); cpWait<1>(); }
    else cpWait<0>();
    __syncthreads();
    const uint32_t sbase = su32(smem + (k64 % ST) * SMEM_STAGE_64);
    uint32_t af0[2][4], af1[2][4], bf0[2][4], bf1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) ldsm4(af0[mi], sbase + aOffK0[mi]);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) ldsm4(bf0[nb], sbase + bOffK0[nb]);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) ldsm4(af1[mi], sbase + aOffK32[mi]);
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) ldsm4(bf1[nb], sbase + bOffK32[nb]);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        imma16832(d[mi][nb * 2 + 0], af0[mi], bf0[nb][0], bf0[nb][2]);
        imma16832(d[mi][nb * 2 + 1], af0[mi], bf0[nb][1], bf0[nb][3]);
      }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        imma16832(d[mi][nb * 2 + 0], af1[mi], bf1[nb][0], bf1[nb][2]);
        imma16832(d[mi][nb * 2 + 1], af1[mi], bf1[nb][1], bf1[nb][3]);
      }
    if ((k64 & 1) == 1) {
      const int g = k64 >> 1;
      const float as0 = __ldg(&ASc[(size_t)sr0 * nGrp + g]), as1 = __ldg(&ASc[(size_t)sr1 * nGrp + g]);
      const float as2 = __ldg(&ASc[(size_t)sr2 * nGrp + g]), as3 = __ldg(&ASc[(size_t)sr3 * nGrp + g]);
      float bs[8];
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int col0 = n0 + wx * 32 + nb * 16 + cInN;
        bs[nb * 4 + 0] = __ldg(&BSc[(size_t)(col0 + 0) * nGrp + g]);
        bs[nb * 4 + 1] = __ldg(&BSc[(size_t)(col0 + 1) * nGrp + g]);
        bs[nb * 4 + 2] = __ldg(&BSc[(size_t)(col0 + 8) * nGrp + g]);
        bs[nb * 4 + 3] = __ldg(&BSc[(size_t)(col0 + 9) * nGrp + g]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const float ra = (mi == 0) ? as0 : as2, rb = (mi == 0) ? as1 : as3;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const float b0 = bs[ni * 2 + 0], b1 = bs[ni * 2 + 1];
          acc[mi][ni][0] = fmaf(__int2float_rn(d[mi][ni][0]), ra * b0, acc[mi][ni][0]);
          acc[mi][ni][1] = fmaf(__int2float_rn(d[mi][ni][1]), ra * b1, acc[mi][ni][1]);
          acc[mi][ni][2] = fmaf(__int2float_rn(d[mi][ni][2]), rb * b0, acc[mi][ni][2]);
          acc[mi][ni][3] = fmaf(__int2float_rn(d[mi][ni][3]), rb * b1, acc[mi][ni][3]);
          d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0;
        }
      }
    }
    __syncthreads();
  }
  cpWait<0>();
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = m0 + wy * 32 + mi * 16 + rInM, r1 = r0 + 8;
    if constexpr (SWIGLU2) {
      for (int ni = 0; ni < 4; ++ni) {
        const int outC = (n0 + wx * 32 + ni * 8 + cInN) >> 1;
        if (r0 < rows) Out[(size_t)r0 * ldy + outC] = __float2half_rn(siluF(acc[mi][ni][0]) * acc[mi][ni][1]);
        if (r1 < rows) Out[(size_t)r1 * ldy + outC] = __float2half_rn(siluF(acc[mi][ni][2]) * acc[mi][ni][3]);
      }
    } else {
      for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n0 + wx * 32 + ni * 8 + cInN;
        if (r0 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r0 * ldy + c0) = packH2(acc[mi][ni][0] * alpha, acc[mi][ni][1] * alpha);
        if (r1 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r1 * ldy + c0) = packH2(acc[mi][ni][2] * alpha, acc[mi][ni][3] * alpha);
      }
    }
  }
#endif
}
#else
;
#endif


// ---- v4 fused 3-branch SwiGLU (Boltz-2): gated [rows, I] = ((silu(X Wa) * (X Wb)) * (X Wu)) ----
// BM=128, BN=96 (32a+32b+32u), WM=8, WN=1 (256 threads, 16 rows x 96 cols per warp), ST=3 (43,008 B <= 48 KB -> 2 CTAs/SM).
// Eliminates [rows, 3*I] FP16 intermediate & 4,800 swigluK<half,true,1536,false> launches (~1.05 s/fold at L=1000).
static constexpr int SMEM_STAGE_SW3 = (128 + 96) * 64;   // 14,336 B
static constexpr int SMEM_GEMM_SW3_ST3 = 3 * SMEM_STAGE_SW3; // 43,008 B

__global__ void __launch_bounds__(256, 2)
diffRht64KFull_Swiglu3_128x96K(const int8_t* __restrict__ A, const float* __restrict__ ASc,
                               const int8_t* __restrict__ B, const float* __restrict__ BSc,
                               half* __restrict__ Out, int rows, int K, int N, int I)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int BM = 128, BN = 96, ST = 3;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
  const int nK64 = K >> 6;

  int32_t d[12][4];
#pragma unroll
  for (int ni = 0; ni < 12; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) d[ni][e] = 0;

  const int ldRow0 = tid >> 2, ldC16 = tid & 3, ldRow1 = ldRow0 + 64;
  const int sAOff0 = sw64b(ldRow0, ldC16), sAOff1 = sw64b(ldRow1, ldC16);
  const int sBOff0 = 8192 + sw64b(ldRow0, ldC16);
  const int sBOff1 = (ldRow0 < 32) ? (8192 + sw64b(ldRow1, ldC16)) : 0;
  const int8_t* gA0 = A + (size_t)min(m0 + ldRow0, rows - 1) * K + (ldC16 << 4);
  const int8_t* gA1 = A + (size_t)min(m0 + ldRow1, rows - 1) * K + (ldC16 << 4);
  const int8_t* gB0 = B + (size_t)(n0 + ldRow0) * K + (ldC16 << 4);
  const int8_t* gB1 = (ldRow0 < 32) ? (B + (size_t)(n0 + ldRow1) * K + (ldC16 << 4)) : nullptr;

  auto issueStage = [&](int st, int k64) {
    uint8_t* base = smem + st * SMEM_STAGE_SW3;
    const size_t koff = (size_t)k64 << 6;
    cp16(su32(base + sAOff0), gA0 + koff);
    cp16(su32(base + sAOff1), gA1 + koff);
    cp16(su32(base + sBOff0), gB0 + koff);
    if (gB1) cp16(su32(base + sBOff1), gB1 + koff);
    cpCommit();
  };

  const int lr = lane & 15, bLaneC = lane >> 4;
  const int aOffK0  = sw64b(warp * 16 + lr, bLaneC);
  const int aOffK32 = sw64b(warp * 16 + lr, bLaneC + 2);
  int bOffK0[6], bOffK32[6];
#pragma unroll
  for (int nb = 0; nb < 6; ++nb) {
    bOffK0[nb]  = 8192 + sw64b(nb * 16 + lr, bLaneC);
    bOffK32[nb] = 8192 + sw64b(nb * 16 + lr, bLaneC + 2);
  }

  issueStage(0, 0);
  if (nK64 > 1) issueStage(1, 1);

  for (int k64 = 0; k64 < nK64; ++k64) {
    if (k64 + 2 < nK64) { issueStage((k64 + 2) % ST, k64 + 2); cpWait<1>(); }
    else cpWait<0>();
    __syncthreads();
    const uint32_t sbase = su32(smem + (k64 % ST) * SMEM_STAGE_SW3);
    uint32_t af0[4], af1[4], bf[2][4];
    ldsm4(af0, sbase + aOffK0);
    ldsm4(bf[0], sbase + bOffK0[0]);
#pragma unroll
    for (int nb = 0; nb < 6; ++nb) {
      if (nb + 1 < 6) {
        ldsm4(bf[(nb + 1) & 1], sbase + bOffK0[nb + 1]);
      } else {
        ldsm4(af1, sbase + aOffK32);
        ldsm4(bf[0], sbase + bOffK32[0]);
      }
      imma16832(d[nb * 2 + 0], af0, bf[nb & 1][0], bf[nb & 1][2]);
      imma16832(d[nb * 2 + 1], af0, bf[nb & 1][1], bf[nb & 1][3]);
    }
#pragma unroll
    for (int nb = 0; nb < 6; ++nb) {
      const int cur = nb & 1;
      if (nb + 1 < 6) ldsm4(bf[cur ^ 1], sbase + bOffK32[nb + 1]);
      imma16832(d[nb * 2 + 0], af1, bf[cur][0], bf[cur][2]);
      imma16832(d[nb * 2 + 1], af1, bf[cur][1], bf[cur][3]);
    }
    __syncthreads();
  }
  cpWait<0>();

  const int rInM = lane >> 2, cInN = (lane & 3) << 1;
  const int r0 = m0 + warp * 16 + rInM, r1 = r0 + 8;
  const float au0 = __ldg(&ASc[min(r0, rows - 1)]);
  const float au1 = __ldg(&ASc[min(r1, rows - 1)]);
  const int outTileC = (int)blockIdx.x * 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int na = n0 + j * 8 + cInN;
    const float sa0 = __ldg(&BSc[na]),      sa1 = __ldg(&BSc[na + 1]);
    const float sb0 = __ldg(&BSc[na + 32]), sb1 = __ldg(&BSc[na + 33]);
    const float su0 = __ldg(&BSc[na + 64]), su1 = __ldg(&BSc[na + 65]);
    const float a0 = (float)d[j][0] * (au0 * sa0), a1 = (float)d[j][1] * (au0 * sa1);
    const float a2 = (float)d[j][2] * (au1 * sa0), a3 = (float)d[j][3] * (au1 * sa1);
    const float b0 = (float)d[j + 4][0] * (au0 * sb0), b1 = (float)d[j + 4][1] * (au0 * sb1);
    const float b2 = (float)d[j + 4][2] * (au1 * sb0), b3 = (float)d[j + 4][3] * (au1 * sb1);
    const float u0 = (float)d[j + 8][0] * (au0 * su0), u1 = (float)d[j + 8][1] * (au0 * su1);
    const float u2 = (float)d[j + 8][2] * (au1 * su0), u3 = (float)d[j + 8][3] * (au1 * su1);
    const int oc = outTileC + j * 8 + cInN;
    if (r0 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r0 * I + oc) = packH2((siluF(a0) * b0) * u0, (siluF(a1) * b1) * u1);
    if (r1 < rows) *reinterpret_cast<uint32_t*>(Out + (size_t)r1 * I + oc) = packH2((siluF(a2) * b2) * u2, (siluF(a3) * b3) * u3);
  }
#else
  (void)A; (void)ASc; (void)B; (void)BSc; (void)Out; (void)rows; (void)K; (void)N; (void)I;
#endif
}
#else
;
#endif

inline bool ensureSmem(bool allowSet = false) {
  static LF_TLS int probedDev = -1;
  static LF_TLS bool ok = false;
  static LF_TLS bool smemSet = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (probedDev != dev) {
    probedDev = dev;
    ok = false;
    smemSet = false;
    cudaFuncAttributes a[5];
    if (cudaFuncGetAttributes(&a[0], diffRht64KFull_128x128K<false>) == cudaSuccess &&
        cudaFuncGetAttributes(&a[1], diffRht64KFull_128x128K<true>) == cudaSuccess &&
        cudaFuncGetAttributes(&a[2], diffRht64Gemm128x64_8wK<false>) == cudaSuccess &&
        cudaFuncGetAttributes(&a[3], diffRht64Gemm128x64_8wK<true>) == cudaSuccess &&
        cudaFuncGetAttributes(&a[4], diffRht64KFull_Swiglu3_128x96K) == cudaSuccess) {
      ok = true;
      for (int i = 0; i < 5; ++i) {
        if ((a[i].binaryVersion != 0 && a[i].binaryVersion < 80) || a[i].ptxVersion < 80 || a[i].numRegs <= 4) ok = false;
      }
    } else {
      cudaGetLastError();
    }
  }
  if (!ok) return false;
  if (!smemSet) {
    if (!allowSet) return false;
    if (cudaFuncSetAttribute(diffRht64KFull_128x128K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GEMM_128_ST3) != cudaSuccess ||
        cudaFuncSetAttribute(diffRht64KFull_128x128K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GEMM_128_ST3) != cudaSuccess ||
        cudaFuncSetAttribute(diffRht64Gemm128x64_8wK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GEMM_64_ST3) != cudaSuccess ||
        cudaFuncSetAttribute(diffRht64Gemm128x64_8wK<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GEMM_64_ST3) != cudaSuccess ||
        cudaFuncSetAttribute(diffRht64KFull_Swiglu3_128x96K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_GEMM_SW3_ST3) != cudaSuccess) {
      cudaGetLastError();
      ok = false;
      return false;
    }
    smemSet = true;
  }
  return true;
}

inline void launchQuant(const half* X, int8_t* Q, float* Sc, int rows, int K, cudaStream_t stream = 0) {
#if LF_DIFF_I8_RHT64_KFULL
  if (K == 768) { quantRowRht64FixedK<768><<<(unsigned)((rows + 7) / 8), 256, 0, stream>>>(X, Q, Sc, rows); return; }
  if (K == 1536) { quantRowRht64FixedK<1536><<<(unsigned)((rows + 7) / 8), 256, 0, stream>>>(X, Q, Sc, rows); return; }
#endif
  quantRowRht64_128K<<<(unsigned)((rows + 7) / 8), 256, 0, stream>>>(X, Q, Sc, rows, K);
}
inline void launchPackW(const half* W, int8_t* W8, float* WSc, int K, int N, int swigluMode = 0, int I = 0, cudaStream_t stream = 0) {
#if LF_DIFF_I8_RHT64_KFULL
  if (K == 768) { packWeightRht64FullK<768><<<(unsigned)((N + 7) / 8), 256, 0, stream>>>(W, W8, WSc, N, swigluMode, I); return; }
  if (K == 1536) { packWeightRht64FullK<1536><<<(unsigned)((N + 7) / 8), 256, 0, stream>>>(W, W8, WSc, N, swigluMode, I); return; }
#endif
  packWeightRht64_128K<<<(unsigned)((N + 7) / 8), 256, 0, stream>>>(W, W8, WSc, K, N, swigluMode == 1, I);
}
#if LF_DIFF_I8_RHT64_KFULL
inline void launchSwiglu3(const int8_t* A, const float* ASc, const int8_t* B, const float* BSc,
                          half* Out, int rows, int K, int N, int I, cudaStream_t stream = 0) {
  if (!ensureSmem(false)) return;
  const dim3 grid((unsigned)(N / 96), (unsigned)((rows + 127) / 128));
  diffRht64KFull_Swiglu3_128x96K<<<grid, 256, SMEM_GEMM_SW3_ST3, stream>>>(A, ASc, B, BSc, Out, rows, K, N, I);
}
#endif
template <bool SWIGLU2 = false>
inline void launchGemm(const int8_t* A, const float* ASc, const int8_t* B, const float* BSc,
                       half* Out, int rows, int K, int N, int ldy = 0, float alpha = 1.f, cudaStream_t stream = 0) {
  if (!ensureSmem(false)) return;
  if (ldy <= 0) ldy = SWIGLU2 ? (N / 2) : N;
#if LF_DIFF_I8_RHT64_KFULL
  if (K == 768 || K == 1536) {
    const dim3 grid((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
    diffRht64KFull_128x128K<SWIGLU2><<<grid, 256, SMEM_GEMM_128_ST3, stream>>>(A, ASc, B, BSc, Out, rows, K, N, ldy, alpha);
    return;
  }
#endif
  const dim3 grid((unsigned)(N / 64), (unsigned)((rows + 127) / 128));
  diffRht64Gemm128x64_8wK<SWIGLU2><<<grid, 256, SMEM_GEMM_64_ST3, stream>>>(A, ASc, B, BSc, Out, rows, K, N, ldy, alpha);
}
#endif

}  // namespace diff_rht64

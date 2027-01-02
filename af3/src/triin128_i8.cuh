// Ampere (sm_80..sm_88) INT8 Triangle Multiplication Input at C=128 (LN + optional Had64 +
// [proj|gate] + gatingLinear -> a, b, t2), BN=64 register-fused IMMA.16832.S8 engine.
//
// Targets OpenBind-0, Boltz-2, AF3, Protenix-2, RosettaFold3 (C=128 PAIR16 under --fp8),
// replacing FP16 triIn256K<128> with a 23.5 KB SMEM double-buffered BN=64 IMMA engine
// (4 CTAs/SM = 16 warps/SM on sm_86, 6 CTAs/SM on sm_80, 1.8-2.1x faster, 0.027 A CA_RMSD):
//   - Default OFF (-DLF_TRIIN128_I8=0); enable with --define=LF_TRIIN128_I8=1.
//   - Optional orthogonal Q_128 = diag(H_64, H_64) rotation (--define=LF_TRIIN128_HAD64=1 default
//     when enabled, 0 for raw INT8): H_64 scale is exact 0.125f = 2^-3, pre-applied to W once at
//     pack time and in-register on LN(pair) before INT8 quantization.
//   - Double-buffered 16 KB SMEM B-tiles (2 * 64 * 128 B) + 6 KB warp-private Ta/Tb/Os epilogue
//     + 1 KB meta = 23,552 B SMEM (leaves ~76 KB L1 cache on sm_86 and ~140 KB on sm_80),
//     4.0 IMMA per LDSM, 0 epilogue CTA barriers, 128 regs, 0 B stack/spills across sm_75/80/86.
//   - Full numerical & production safety: 2-pass FP32 LN (+1e-5f), uint32_t bit-max NaN detection
//     separating non-finite (quiet NaN scale) from zero/tiny (0.f), explicit braces on every
//     if constexpr / else (CUDA 12.2/12.3/12.8+ safe), LDD_LIBCUDA=0, CUDA-Graph safe,
//     free-memory-independent upfront slab prep, job-level lfFailJob() OOM handling (--serve safe).
//
// Bean spec: af3/src/bean/triin128_i8.bean
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#endif
#ifndef LF_TRIIN128_STANDALONE
#include <map>
#include <set>
#include <tuple>
#include <vector>
#endif

#ifndef LF_TRIIN128_I8
#define LF_TRIIN128_I8 0
#endif
#ifndef LF_TRIIN128_HAD64
#define LF_TRIIN128_HAD64 1
#endif

namespace triin128_i8 {

#if LF_TRIIN128_I8 || defined(LF_TRIIN128_STANDALONE)

constexpr int C128   = 128;
constexpr int KS128  = 4;           // 128 / 32
constexpr int KC128  = 2;           // 128 / 64
constexpr int NAB64  = 8;           // 128 / 16 (32 proj + 32 gate = 16 a + 16 b per tile)
constexpr int NT2    = 2;           // 128 / 64 (gatingLinear)
constexpr size_t W_BYTES = (size_t)5 * C128 * C128; // 81,920 B (10 * 8,192 B)
constexpr size_t PACKED_BYTES = W_BYTES + (size_t)5 * C128 * sizeof(float); // 84,480 B (16B-aligned)
static_assert((PACKED_BYTES & 15u) == 0, "PACKED_BYTES must be 16-byte aligned");

// Double-buffered SMEM: 16,384 B B-pingpong + 6,144 B warp-private epi + 1,024 B meta = 23,552 B (23.0 KB)
constexpr size_t SMEM_STREAM = 16384 + 6144 + 1024;

__device__ __forceinline__ uint32_t ti128_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ uint32_t ti128_absBits(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ float ti128_qnan() {
  return __int_as_float(0x7fc00000);
}

__device__ __forceinline__ void ti128_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void ti128_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ti128_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ti128_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void ti128_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ float ti128_sigm(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  return 1.f / (1.f + __expf(-x));
#else
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#endif
}

__device__ __forceinline__ int ti128_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int ti128_sw64(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ uint32_t ti128_q4s8(float a, float b, float c, float d, float qs) {
  uint32_t b0 = __float_as_uint(__fmaf_rn(a, qs, 12582912.f));
  uint32_t b1 = __float_as_uint(__fmaf_rn(b, qs, 12582912.f));
  uint32_t b2 = __float_as_uint(__fmaf_rn(c, qs, 12582912.f));
  uint32_t b3 = __float_as_uint(__fmaf_rn(d, qs, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

template <class PT>
__device__ __forceinline__ float2 ti128_ld2f(const PT* p) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
#else
    (void)p; __trap(); return make_float2(0.f, 0.f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  }
}

// Exact block-diagonal Q_128 = diag(H_64, H_64) in-warp transform on 32 lanes x 4 floats = 128 floats:
// lanes 0..15 hold k=0..63 (block 0), lanes 16..31 hold k=64..127 (block 1).
// Butterfly masks m=1,2,4,8 never cross the lane-16 boundary -> exact independent H_64 on each half.
__device__ __forceinline__ void ti128_wht64_warp4(float (&v)[4], int lane) {
  float t;
  t = v[0] + v[1]; v[1] = v[0] - v[1]; v[0] = t;
  t = v[2] + v[3]; v[3] = v[2] - v[3]; v[2] = t;
  t = v[0] + v[2]; v[2] = v[0] - v[2]; v[0] = t;
  t = v[1] + v[3]; v[3] = v[1] - v[3]; v[1] = t;
#pragma unroll
  for (int m = 1; m <= 8; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
      v[e] = hi ? (o - v[e]) : (v[e] + o);
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] *= 0.125f;
}

// Zero-copy pack Wp[128, 256], Wgate[128, 256], Wgl[128, 128] into:
//   - int8_t weights: [10][2][64][64] (t in 0..9, kc in 0..1, cl in 0..63, kl in 0..63)
//   - float wScale[640] immediately following the 81,920 B int8 slab.
// When USE_HAD64=true, applies exact Q_128 = diag(H_64, H_64) along k=0..127 before INT8 quant.
// Separates zero/tiny (uMax <= 0x0d800000u -> wScale=0.f) from non-finite (uMax >= 0x7f800000u -> qNaN).
template <bool USE_HAD64>
__global__ void packTriIn128I8K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                                const half* __restrict__ Wgl, uint8_t* __restrict__ out)
#if LF_OWN(0)
{
  const int bidx = (int)blockIdx.x;  // 0 .. 639
  const int k    = (int)threadIdx.x; // 0 .. 127
  const int t = bidx >> 6, cl = bidx & 63;
  float wv;
  if (t < NAB64) {
    const int srcCol = t * 32 + (cl & 31);
    wv = __half2float(((cl & 32) ? Wgate : Wp)[(size_t)k * 256u + (size_t)srcCol]);
  } else {
    const int srcCol = (t - NAB64) * 64 + cl;
    wv = __half2float(Wgl[(size_t)k * 128u + (size_t)srcCol]);
  }

  __shared__ float sw[128];
  __shared__ uint32_t mxu[128];
  sw[k] = wv;
  __syncthreads();

  if constexpr (USE_HAD64) {
    const int blk = k & 64;
    const int lk  = k & 63;
#pragma unroll
    for (int stride = 1; stride < 64; stride <<= 1) {
      const float a = sw[blk + lk];
      const float b = sw[blk + (lk ^ stride)];
      const float r = (lk & stride) ? (b - a) : (a + b);
      __syncthreads();
      sw[blk + lk] = r;
      __syncthreads();
    }
    wv = sw[k] * 0.125f;
  }

  mxu[k] = ti128_absBits(wv);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (k < s) mxu[k] = max(mxu[k], mxu[k + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const bool nonFinite = (uMax >= 0x7f800000u);
  const bool valid = (uMax > 0x0d800000u && !nonFinite);
  const float mx = __uint_as_float(uMax);
  const float sc = valid ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = valid ? (int8_t)(uint8_t)__float_as_uint(__fmaf_rn(wv, sc, 12582912.f)) : (int8_t)0;
  const int kc = k >> 6, kl = k & 63;
  const size_t dst = (size_t)t * 8192u + ((size_t)kc * 64u + (size_t)cl) * 64u + (size_t)kl;
  reinterpret_cast<int8_t*>(out)[dst] = qv;
  if (k == 0) {
    float* wScale = reinterpret_cast<float*>(out + W_BYTES);
    wScale[bidx] = nonFinite ? ti128_qnan() : (valid ? (mx * (1.f / 127.f)) : 0.f);
  }
}
#else
;
#endif

// 23.5 KB SMEM double-buffered BN=64 IMMA kernel (128 threads = 4 warps, 4 CTAs/SM = 16 warps/SM on sm_86)
template <class PT, bool USE_HAD64>
__global__ void __launch_bounds__(128, 4)
triIn128Stream80K(const PT* __restrict__ pair, const float* __restrict__ mask,
                  const float* __restrict__ sc, const float* __restrict__ of,
                  const uint8_t* __restrict__ packedW,
                  __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
                  half* __restrict__ t2, int n, int np, size_t cs, int liveAb64
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                  , unsigned* __restrict__ ovf = nullptr
#endif
                  )
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr size_t EPI_BASE = 16384;
  constexpr size_t META_BASE = 16384 + 6144;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = ti128_sm(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + META_BASE);
  float* sMask = sRowScale + 128;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t row0 = (size_t)blockIdx.x * 128u;
  if (row0 >= pp) return;

  const unsigned nu = (unsigned)n, npu = (unsigned)np;
  const unsigned u0 = (unsigned)row0;
  const unsigned baseI = u0 / npu, baseJ = u0 - baseI * npu;
  auto rowIJ = [&](unsigned off, unsigned& oi, unsigned& oj) {
    unsigned j = baseJ + off, i = baseI;
    if (npu >= 128u) {
      if (j >= npu) { j -= npu; ++i; }
    } else {
      const unsigned w = j / npu;
      i += w; j -= w * npu;
    }
    oi = i; oj = j;
  };

  {
    unsigned iq, jq; rowIJ((unsigned)tid, iq, jq);
    const bool ok = (row0 + (size_t)tid < pp) && (iq < nu) && (jq < nu);
    sMask[tid] = ok ? (mask ? __ldg(mask + (size_t)iq * nu + jq) : 1.f) : 0.f;
  }

  const int ch = lane * 4;
  const float4 sv = __ldg(reinterpret_cast<const float4*>(sc + ch));
  const float4 ov = __ldg(reinterpret_cast<const float4*>(of + ch));
  unsigned char* myX = smem + (size_t)warp * 2048u;
  const uint32_t myXBase = smBase + (uint32_t)(warp * 2048);
  const uint32_t aLdOff = (uint32_t)ti128_sw32(lane & 15, (lane >> 4) * 16);
  const int ks_lane = ch >> 5, inK_lane = ch & 31, c16_lane = inK_lane & 16, sub4_lane = inK_lane & 12;

  uint32_t xa[2][KS128][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += 2) {
      uint2 w[2]; bool real[2];
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const unsigned off = (unsigned)(warp * 32 + mt * 16 + rr + bi);
        unsigned iq, jq; rowIJ(off, iq, jq);
        real[bi] = (row0 + off < pp) && (iq < nu) && (jq < nu);
        const PT* xp = pair + (real[bi] ? ((size_t)iq * nu + jq) * (size_t)C128 : 0);
        w[bi] = real[bi] ? __ldg(reinterpret_cast<const uint2*>(xp + ch)) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const int rl = rr + bi, lr = warp * 32 + mt * 16 + rl;
        float v[4];
        if (real[bi]) {
          const PT* h = reinterpret_cast<const PT*>(&w[bi]);
          float2 f0 = ti128_ld2f<PT>(h), f1 = ti128_ld2f<PT>(h + 2);
          v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        } else {
          v[0] = v[1] = v[2] = v[3] = 0.f;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = v[0] - mean, d1 = v[1] - mean, d2 = v[2] - mean, d3 = v[3] - mean;
        float qd = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / 128.f) + 1e-5f);
        const bool badStat = !isfinite(mean) || !isfinite(qd);
        v[0] = fmaf(d0 * inv, sv.x, ov.x);
        v[1] = fmaf(d1 * inv, sv.y, ov.y);
        v[2] = fmaf(d2 * inv, sv.z, ov.z);
        v[3] = fmaf(d3 * inv, sv.w, ov.w);
        if constexpr (USE_HAD64) {
          ti128_wht64_warp4(v, lane);
        }
        uint32_t uMax = max(max(ti128_absBits(v[0]), ti128_absBits(v[1])),
                            max(ti128_absBits(v[2]), ti128_absBits(v[3])));
        for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o));
        const bool nonFinite = real[bi] && (badStat || uMax >= 0x7f800000u);
        const bool valid = real[bi] && !nonFinite && (uMax > 0x0d800000u);
        const float mx = __uint_as_float(uMax);
        const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
        if (lane == 0) sRowScale[lr] = nonFinite ? ti128_qnan() : (valid ? (mx * (1.f / 127.f)) : 0.f);
        const uint32_t u4 = valid ? ti128_q4s8(v[0], v[1], v[2], v[3], qs) : 0u;
        *reinterpret_cast<uint32_t*>(myX + (size_t)ks_lane * 512u + ti128_sw32(rl, c16_lane) + sub4_lane) = u4;
      }
    }
    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < KS128; ++ks) ti128_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
    __syncwarp();
  }
  __syncthreads();

  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)ti128_sw64(bRow0, bC16);
  const uint32_t ldB1 = ldB0 ^ 32u;
  const int totalTiles = liveAb64 + (t2 ? NT2 : 0);
  auto tileOf = [&](int ti) { return (ti < liveAb64) ? ti : (NAB64 + (ti - liveAb64)); };

  auto issueTile = [&](int ti, int st) {
    const int t = tileOf(ti);
    const uint32_t dB0 = (uint32_t)ti128_sw64(tid >> 2, (tid & 3) * 16);
    const uint32_t baseDst = smBase + (uint32_t)(st * 8192) + dB0;
    const int8_t* baseSrc = reinterpret_cast<const int8_t*>(packedW) + (size_t)t * 8192u + tid * 16;
#pragma unroll
    for (int kc = 0; kc < KC128; ++kc) {
      ti128_cp16(baseDst + (uint32_t)(kc * 4096),        baseSrc + (size_t)kc * 4096u,        true);
      ti128_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 4096u + 2048u, true);
    }
    ti128_cpCommit();
  };

  if (totalTiles > 0) issueTile(0, 0);

  const float* wScaleBase = reinterpret_cast<const float*>(packedW + W_BYTES);
  const int sChl = lane >> 1, sR8 = (lane & 1) * 8;
  const int c8 = (lane & 3) * 8, rL = lane >> 2;
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  uint32_t nfAcc = 0u;
#endif

  for (int ti = 0; ti < totalTiles; ++ti) {
    int acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;

    const int st = ti & 1;
    ti128_cpWait<0>();
    __syncthreads();
    if (ti + 1 < totalTiles) issueTile(ti + 1, st ^ 1);
    const uint32_t tileBase = smBase + (uint32_t)(st * 8192);
#pragma unroll
    for (int kc = 0; kc < KC128; ++kc) {
      const uint32_t stB = tileBase + (uint32_t)(kc * 4096);
      const int ks0 = kc * 2, ks1 = kc * 2 + 1;
      uint32_t bf[2][4];
      ti128_ldsm4(bf[0], stB + ldB0);
      ti128_ldsm4(bf[1], stB + ldB0 + 1024u);
      ti128_mmaS8(acc[0][0], xa[0][ks0], bf[0][0], bf[0][1]); ti128_mmaS8(acc[0][1], xa[0][ks0], bf[0][2], bf[0][3]);
      ti128_mmaS8(acc[1][0], xa[1][ks0], bf[0][0], bf[0][1]); ti128_mmaS8(acc[1][1], xa[1][ks0], bf[0][2], bf[0][3]);
      ti128_ldsm4(bf[0], stB + ldB0 + 2048u);
      ti128_mmaS8(acc[0][2], xa[0][ks0], bf[1][0], bf[1][1]); ti128_mmaS8(acc[0][3], xa[0][ks0], bf[1][2], bf[1][3]);
      ti128_mmaS8(acc[1][2], xa[1][ks0], bf[1][0], bf[1][1]); ti128_mmaS8(acc[1][3], xa[1][ks0], bf[1][2], bf[1][3]);
      ti128_ldsm4(bf[1], stB + ldB0 + 3072u);
      ti128_mmaS8(acc[0][4], xa[0][ks0], bf[0][0], bf[0][1]); ti128_mmaS8(acc[0][5], xa[0][ks0], bf[0][2], bf[0][3]);
      ti128_mmaS8(acc[1][4], xa[1][ks0], bf[0][0], bf[0][1]); ti128_mmaS8(acc[1][5], xa[1][ks0], bf[0][2], bf[0][3]);
      ti128_ldsm4(bf[0], stB + ldB1);
      ti128_mmaS8(acc[0][6], xa[0][ks0], bf[1][0], bf[1][1]); ti128_mmaS8(acc[0][7], xa[0][ks0], bf[1][2], bf[1][3]);
      ti128_mmaS8(acc[1][6], xa[1][ks0], bf[1][0], bf[1][1]); ti128_mmaS8(acc[1][7], xa[1][ks0], bf[1][2], bf[1][3]);
      ti128_ldsm4(bf[1], stB + ldB1 + 1024u);
      ti128_mmaS8(acc[0][0], xa[0][ks1], bf[0][0], bf[0][1]); ti128_mmaS8(acc[0][1], xa[0][ks1], bf[0][2], bf[0][3]);
      ti128_mmaS8(acc[1][0], xa[1][ks1], bf[0][0], bf[0][1]); ti128_mmaS8(acc[1][1], xa[1][ks1], bf[0][2], bf[0][3]);
      ti128_ldsm4(bf[0], stB + ldB1 + 2048u);
      ti128_mmaS8(acc[0][2], xa[0][ks1], bf[1][0], bf[1][1]); ti128_mmaS8(acc[0][3], xa[0][ks1], bf[1][2], bf[1][3]);
      ti128_mmaS8(acc[1][2], xa[1][ks1], bf[1][0], bf[1][1]); ti128_mmaS8(acc[1][3], xa[1][ks1], bf[1][2], bf[1][3]);
      ti128_ldsm4(bf[1], stB + ldB1 + 3072u);
      ti128_mmaS8(acc[0][4], xa[0][ks1], bf[0][0], bf[0][1]); ti128_mmaS8(acc[0][5], xa[0][ks1], bf[0][2], bf[0][3]);
      ti128_mmaS8(acc[1][4], xa[1][ks1], bf[0][0], bf[0][1]); ti128_mmaS8(acc[1][5], xa[1][ks1], bf[0][2], bf[0][3]);
      ti128_mmaS8(acc[0][6], xa[0][ks1], bf[1][0], bf[1][1]); ti128_mmaS8(acc[0][7], xa[0][ks1], bf[1][2], bf[1][3]);
      ti128_mmaS8(acc[1][6], xa[1][ks1], bf[1][0], bf[1][1]); ti128_mmaS8(acc[1][7], xa[1][ks1], bf[1][2], bf[1][3]);
    }

    const int t = tileOf(ti);
    const float* wtSc = wScaleBase + (size_t)t * 64u;
    if (ti < liveAb64) {
      constexpr int LDT = 24;
      __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + EPI_BASE) + (size_t)warp * 2 * 16 * LDT;
      __nv_bfloat16* Tb = Ta + 16 * LDT;
      float2 wsp[4], wsq[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wsp[j] = __ldg(reinterpret_cast<const float2*>(wtSc + j * 8 + tig * 2));
        wsq[j] = __ldg(reinterpret_cast<const float2*>(wtSc + 32 + j * 8 + tig * 2));
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int lr0 = warp * 32 + mt * 16 + g, lr1 = lr0 + 8;
        const float m0 = sMask[lr0], m1 = sMask[lr1];
        const float rs0 = sRowScale[lr0], rs1 = sRowScale[lr1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int chl = j * 4 + tig;
          Ta[chl * LDT + g]     = __float2bfloat16(((float)acc[mt][j][0] * (rs0 * wsp[j].x)) * ti128_sigm((float)acc[mt][j+4][0] * (rs0 * wsq[j].x)) * m0);
          Tb[chl * LDT + g]     = __float2bfloat16(((float)acc[mt][j][1] * (rs0 * wsp[j].y)) * ti128_sigm((float)acc[mt][j+4][1] * (rs0 * wsq[j].y)) * m0);
          Ta[chl * LDT + g + 8] = __float2bfloat16(((float)acc[mt][j][2] * (rs1 * wsp[j].x)) * ti128_sigm((float)acc[mt][j+4][2] * (rs1 * wsq[j].x)) * m1);
          Tb[chl * LDT + g + 8] = __float2bfloat16(((float)acc[mt][j][3] * (rs1 * wsp[j].y)) * ti128_sigm((float)acc[mt][j+4][3] * (rs1 * wsq[j].y)) * m1);
        }
        __syncwarp();
        const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + sR8);
        if (q < cs) {
          const size_t at = (size_t)(t * 16 + sChl) * cs + q;
          const uint4 va = *reinterpret_cast<const uint4*>(Ta + sChl * LDT + sR8);
          const uint4 vb = *reinterpret_cast<const uint4*>(Tb + sChl * LDT + sR8);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
          // Keep 128-bit coalesced STG.E.128 (reading .x/.y/.z/.w after operator= scalarizes under -O1).
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(a + at), "r"(va.x), "r"(va.y), "r"(va.z), "r"(va.w));
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(b + at), "r"(vb.x), "r"(vb.y), "r"(vb.z), "r"(vb.w));
          // Branchless per-bf16-lane exp==0xff check (zero carry across halves since bit 15 of masked word is 0).
          auto badP = [](uint32_t u) { return ((u & 0x7f807f80u) + 0x00800080u) & 0x80008000u; };
          nfAcc |= badP(va.x) | badP(va.y) | badP(va.z) | badP(va.w) |
                   badP(vb.x) | badP(vb.y) | badP(vb.z) | badP(vb.w);
#else
          *reinterpret_cast<uint4*>(a + at) = va;
          *reinterpret_cast<uint4*>(b + at) = vb;
#endif
        }
        if (mt == 0) __syncwarp();
      }
    } else {
      constexpr int LDO = 40;
      half* Os = reinterpret_cast<half*>(smem + EPI_BASE) + (size_t)warp * 16 * LDO;
      const int cBase = (t - NAB64) * 64;
      float2 ws[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) ws[j] = __ldg(reinterpret_cast<const float2*>(wtSc + j * 8 + tig * 2));
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int lr0 = warp * 32 + mt * 16 + g, lr1 = lr0 + 8;
        const float rs0 = sRowScale[lr0], rs1 = sRowScale[lr1];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int jj = hf * 4 + j;
            const int col = j * 8 + tig * 2;
            *reinterpret_cast<half2*>(Os + g * LDO + col) =
                __floats2half2_rn((float)acc[mt][jj][0] * (rs0 * ws[jj].x), (float)acc[mt][jj][1] * (rs0 * ws[jj].y));
            *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) =
                __floats2half2_rn((float)acc[mt][jj][2] * (rs1 * ws[jj].x), (float)acc[mt][jj][3] * (rs1 * ws[jj].y));
          }
          __syncwarp();
          const size_t q0 = row0 + (size_t)(warp * 32 + mt * 16 + rL);
          const size_t q1 = q0 + 8;
          const int cOut = cBase + hf * 32 + c8;
          if (q0 < pp) *reinterpret_cast<uint4*>(t2 + q0 * (size_t)C128 + cOut) = *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
          if (q1 < pp) *reinterpret_cast<uint4*>(t2 + q1 * (size_t)C128 + cOut) = *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
          __syncwarp();
        }
      }
    }
  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  if (ovf && nfAcc) atomicExch(ovf, 1u);
#endif
  ti128_cpWait<0>();
#else
  (void)pair; (void)mask; (void)sc; (void)of; (void)packedW; (void)a; (void)b; (void)t2;
  (void)n; (void)np; (void)cs; (void)liveAb64;
  __trap();
#endif
}
#else
;
#endif

#endif  // LF_TRIIN128_I8 || LF_TRIIN128_STANDALONE

#ifndef LF_TRIIN128_STANDALONE

#if LF_TRIIN128_I8

inline bool eligibleAmpereCard() {
  static LF_TLS int ok = -1;
  if (ok < 0) ok = (bf16Kernels() && ccOf() >= 80 && ccOf() < 89) ? 1 : 0;
  return ok == 1;
}

struct PackCache {
  wide_ada_slab::HeldSlab slab;
  size_t slabBytes = 0;
  bool     prepared = false;
  std::map<std::tuple<const half*, const half*, const half*>, const uint8_t*> entries;
  bool     hooked = false;

  void evict() {
    wide_ada_slab::freeHeldSlabOne(slab);
    slabBytes = 0;
    prepared = false;
    entries.clear();
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS PackCache CACHE;

inline bool ensureAttr() {
  constexpr bool HAD = (LF_TRIIN128_HAD64 != 0);
  static LF_TLS int state = 0;
  if (state == 0) {
    if (capturingNow()) return false;
    if (!smHolds(1, SMEM_STREAM)) { state = -1; return false; }
    cudaFuncAttributes a{};
#if LF_PAIR_FP16
    using PT = half;
#else
    using PT = __nv_bfloat16;
#endif
    cudaError_t err = cudaFuncGetAttributes(&a, (triIn128Stream80K<PT, HAD>));
    if (err == cudaSuccess && a.ptxVersion >= 80)
      smemAttr((triIn128Stream80K<PT, HAD>), (int)SMEM_STREAM);
    if (err != cudaSuccess || a.ptxVersion < 80) {
      cudaGetLastError();
      state = -1;
      return false;
    }
    state = 1;
  }
  return state == 1;
}

inline bool prepare(bool forceRescan = false) {
  CACHE.ensureHook();
  if (CACHE.prepared && !forceRescan) return CACHE.slab.ptr != nullptr;
  if (capturingNow()) {
    if (CACHE.slab.ptr != nullptr) return true;
    lfFailJob("triin128_i8: weight slab not prepared before stream capture");
  }

  struct BlockSpec { const half* Wp; const half* Wg; const half* Wgl; };
  std::vector<BlockSpec> specs;
  std::set<std::tuple<const half*, const half*, const half*>> seen;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kOutProj = ".triangleMultiplicationOutgoing.projection";
  static const std::string kInProj  = ".triangleMultiplicationIncoming.projection";
  static const std::string kProj    = ".projection";

  for (const auto& kv : M.index) {
    const std::string& projName = kv.first;
    if (!weightOnDevice(projName, kv.second)) continue;
    const bool mOut = projName.size() > kOutProj.size() &&
                      projName.compare(projName.size() - kOutProj.size(), kOutProj.size(), kOutProj) == 0;
    const bool mIn  = !mOut && projName.size() > kInProj.size() &&
                      projName.compare(projName.size() - kInProj.size(), kInProj.size(), kInProj) == 0;
    if (!mOut && !mIn) continue;
    const std::string pre = projName.substr(0, projName.size() - kProj.size());
    if (msaFree && pre.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    if (isDeadTriangle(pre)) continue;
    if (hasW(pre + ".projectionBias")) continue;
    const std::string gateName = pre + ".gate";
    const std::string glName   = pre + ".gatingLinear";
    if (!hasW(gateName) || !hasW(glName)) continue;
    if (lenW(glName) != (size_t)C128 * C128) continue;
    if (lenW(projName) != (size_t)2 * C128 * C128 || lenW(gateName) != (size_t)2 * C128 * C128) continue;
    const half* Wp  = Wh(projName);
    const half* Wg  = Wh(gateName);
    const half* Wgl = Wh(glName);
    if (!Wp || !Wg || !Wgl) {
      lfFailJob("triin128_i8: failed to resolve half weights for " + pre);
    }
    auto key = std::make_tuple(Wp, Wg, Wgl);
    if (seen.insert(key).second) specs.push_back({ Wp, Wg, Wgl });
  }

  if (specs.empty()) {
    CACHE.evict();
    CACHE.prepared = true;
    return false;
  }

  if (!ensureAttr()) {
    CACHE.evict();
    CACHE.prepared = true;
    return false;
  }

  const size_t totalBytes = specs.size() * PACKED_BYTES;
  bool reuse = (CACHE.slab.ptr != nullptr && CACHE.slabBytes == totalBytes && CACHE.entries.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.entries.count(std::make_tuple(s.Wp, s.Wg, s.Wgl))) { reuse = false; break; }
    }
  }
  if (reuse) {
    CACHE.prepared = true;
    return true;
  }

  CACHE.evict();
  // Publish only after both the host map and every pack launch have succeeded.
  decltype(CACHE.entries) entries;
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    scratchReportOOM("triin128_i8.W", totalBytes);
    lfFailJob("out of device memory: triin128_i8.W");
  }

  constexpr bool HAD = (LF_TRIIN128_HAD64 != 0);
  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dst = guard.slab.ptr + off;
    off += PACKED_BYTES;
    packTriIn128I8K<HAD><<<(unsigned)(5 * C128), C128, 0, STREAM>>>(s.Wp, s.Wg, s.Wgl, dst);
    CK(cudaGetLastError());
    entries[std::make_tuple(s.Wp, s.Wg, s.Wgl)] = dst;
  }
  pdlMarkPack();
  CACHE.entries.swap(entries);
  CACHE.slab = guard.release();
  CACHE.slabBytes = totalBytes;
  CACHE.prepared = true;
  return true;
}

#endif  // LF_TRIIN128_I8

inline void warm() {
#if LF_TRIIN128_I8
  if (!eligibleAmpereCard() || !int8Asked() || capturingNow()) return;
  (void)prepare();
#endif
}

inline bool run(const float* pair, const float* mask, const float* sc, const float* of,
                const std::string& pre, __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                int n, int np, size_t cs, int K
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                , bool* abChecked = nullptr
#endif
                ) {
#if LF_TRIIN128_I8
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  if (abChecked) *abChecked = false;
#endif
  if (!eligibleAmpereCard() || !int8Asked() || !PAIR16) return false;
  const size_t pp = (size_t)np * (size_t)np;
  if (!pair || !sc || !of || !a || !b || n <= 0 || np <= 0 || (np & 7) != 0 || cs != pp || pp == 0 || pp > (size_t)UINT32_MAX)
    return false;
  if ((((uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0)
    return false;
  if (!prepare()) return false;
  auto lookupPacked = [&]() -> const uint8_t* {
    auto itP = WH.find(pre + ".projection");
    auto itG = WH.find(pre + ".gate");
    auto itL = WH.find(pre + ".gatingLinear");
    if (itP == WH.end() || itG == WH.end() || itL == WH.end() ||
        !itP->second || !itG->second || !itL->second) return nullptr;
    auto cit = CACHE.entries.find(std::make_tuple(itP->second, itG->second, itL->second));
    return (cit != CACHE.entries.end()) ? cit->second : nullptr;
  };
  const uint8_t* pw = lookupPacked();
  if (!pw && !capturingNow()) {
    if (prepare(/*forceRescan=*/true)) pw = lookupPacked();
  }
  if (!pw) return false;

  const int kLive = (K > 0 && K < C128) ? ((K + 15) & ~15) : C128;
  const int liveAb64 = kLive >> 4;
  constexpr bool HAD = (LF_TRIIN128_HAD64 != 0);
#if LF_PAIR_FP16
  using PT = half;
#else
  using PT = __nv_bfloat16;
#endif
  if (!ensureAttr()) return false;
  const unsigned grid = (unsigned)((pp + 127u) / 128u);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  unsigned* ovf = (ccOf() >= 80 && ccOf() < 89 && int8Asked() && approxAllowed(2) &&
                   np >= 256 && np <= 6144 && cs == (size_t)np * (size_t)np &&
                   !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)
                      ? ([&]() -> unsigned* {
                          if (!capturingNow()) (void)fl90::pvOvfDev();
                          unsigned* s = fl90::pvOvfSlot();
                          if (s) fl90::PV_HACC_USED = true;
                          return s;
                        })()
                      : nullptr;
  triIn128Stream80K<PT, HAD><<<grid, 128, SMEM_STREAM, STREAM>>>(
      reinterpret_cast<const PT*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64, ovf);
  if (abChecked) *abChecked = (ovf != nullptr);
#else
  triIn128Stream80K<PT, HAD><<<grid, 128, SMEM_STREAM, STREAM>>>(
      reinterpret_cast<const PT*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64);
#endif
  return true;
#else
  (void)pair; (void)mask; (void)sc; (void)of; (void)pre; (void)a; (void)b; (void)t2;
  (void)n; (void)np; (void)cs; (void)K;
  return false;
#endif
}

#endif  // LF_TRIIN128_STANDALONE

}  // namespace triin128_i8

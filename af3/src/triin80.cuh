// Wide-pair Triangle Multiplication Input (LN + [proj|gate] + gatingLinear -> a, b, t2)
// on Ampere INT8 Tensor Cores (sm_80..sm_88 ONLY: bf16Kernels() && ccOf() >= 80 && ccOf() < 89).
// Gated off on Turing (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120).
//
// Default OFF (-DLF_TRIIN80_I8=0) pending FoldBench accuracy verification; enable with
// --define=LF_TRIIN80_I8=1 (and optional --define=LF_TRIIN80_MIN_C=320). Ampere sm_80..sm_88 + --fp8 ONLY.
//
// Replaces ef2/src/trii8.cuh's NC=16 (32-col/step, 2 CTA barriers/step) triInI8K for wide widths
// C in {320, 384, 448, 512} (C >= LF_TRIIN80_MIN_C, default 320: mol1 & opendde_v2; C=256 excluded)
// under --fp8 with a BN=64 register-fused IMMA.16832.S8 engine:
//   - Zero-copy packTriIn80I8K<C>: quantizes Wp, Wgate, Wgl directly from Wh(...) into ONE
//     contiguous heldPool() slab (skips triInTiles -> saves up to 270 MB VRAM on OpenDDE-v2).
//   - Free-memory-independent dispatch: decided purely by (model, shape, card) so a fold's bytes
//     never vary with card occupancy or resident-server history. An eager allocation failure
//     fails the current job. A cold slab request during capture is fatal. Changing the block
//     list evicts any prior slab before allocating the replacement.
//   - Direct 16B-vectorized 2-pass FP32 LN -> uint32_t bit-max NaN/Inf-propagating (NaN scale on
//     non-finite weight columns or live rows; 0.0 on zero/tiny values and padding rows) + IEEE
//     __fdiv_rn/__fmaf_rn quantization -> warp-private int8 Xs -> register-resident xa[2][KS][4].
//   - BN=64 output tile = 32 proj + 32 gate (16 a-ch + 16 b-ch) per step (2x wider than triInI8K,
//     half the steps) + 6 KB warp-private Ta/Tb/Os epilogue using __syncwarp() (0 epilogue CTA barriers).
//   - WHOLE_K=true (double-buffered 128*C + 7 KB SMEM -> 3/2/2/2 CTAs/SM on 164 KB sm_80 A100/A30,
//     1 BAR.SYNC per 64 output cols) + WHOLE_K=false fallback (continuous 4-stage BK=64 cp.async,
//     23..33 KB SMEM -> 3/2/2/2 CTAs/SM on 100 KB sm_86).
//   - Respects live::planes (K <= C) via liveAb64 = ceil(K / 16) (skips dead planes end-to-end).
//   - 0 B stack / 0 B spills across sm_75..sm_120a, CUDA-12.8 explicit types, graph-capture safe.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#endif
#ifndef LF_TRIIN80_STANDALONE
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#endif

#ifndef LF_TRIIN80_I8
#define LF_TRIIN80_I8 0
#endif
#ifndef LF_TRIIN80_MIN_C
#define LF_TRIIN80_MIN_C 320
#endif

namespace triin80 {

#if LF_TRIIN80_I8 || defined(LF_TRIIN80_STANDALONE)

enum : size_t {
  EPI_BYTES  = 6144,  // 4 warps * 2 * 16 ch * 24 rows * 2 B (a/b) > 4 warps * 16 * 40 * 2 B (t2)
  META_BYTES = 1024   // sRowScale[128] (512 B) + sMask[128] (512 B), persistent across all phases
};

__host__ __device__ constexpr bool supportedC(int C) {
  return C == 320 || C == 384 || C == 448 || C == 512;
}

template <int C> __host__ __device__ constexpr int minBlocks() { return C <= 320 ? 3 : 2; }

template <int C, bool WHOLE_K> __host__ __device__ constexpr size_t smemBytes() {
  if constexpr (WHOLE_K) {
    return (size_t)128 * (size_t)C + EPI_BYTES + META_BYTES;
  } else {
    constexpr size_t p1 = (size_t)64 * (size_t)C;
    constexpr size_t p2 = (size_t)16384 + EPI_BYTES;
    return (p1 > p2 ? p1 : p2) + META_BYTES;
  }
}

__host__ __device__ constexpr size_t packedBytes(int C) {
  // [5*C/64][C/64][64][64] int8 weights + [5*C] float per-col inverse scales
  return (size_t)5 * (size_t)C * (size_t)C + (size_t)5 * (size_t)C * sizeof(float);
}

static_assert((packedBytes(320) & 15u) == 0 && (packedBytes(384) & 15u) == 0 &&
              (packedBytes(448) & 15u) == 0 && (packedBytes(512) & 15u) == 0,
              "packedBytes(C) must be 16-byte aligned for contiguous slab entries");

__device__ __forceinline__ uint32_t ti80_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ uint32_t ti80_absBits(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ float ti80_qnan() {
  return __int_as_float(0x7fc00000);
}

__device__ __forceinline__ void ti80_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void ti80_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ti80_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ti80_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void ti80_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ float ti80_sigm(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  return 1.f / (1.f + __expf(-x));
#else
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#endif
}

__device__ __forceinline__ int ti80_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int ti80_sw64(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

// IEEE round-to-nearest quantize of 4 finite floats to packed s8x4 (caller gates valid with bit-max & __fdiv_rn).
__device__ __forceinline__ uint32_t ti80_q4s8(float a, float b, float c, float d, float qs) {
  auto rb = [qs](float v) -> uint32_t {
    return __float_as_uint(__fmaf_rn(v, qs, 12582912.f)) & 255u;
  };
  return rb(a) | (rb(b) << 8) | (rb(c) << 16) | (rb(d) << 24);
}

template <class PT>
__device__ __forceinline__ float2 ti80_ld2f(const PT* p) {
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

// Zero-copy pack Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] directly into:
//   - int8_t weights: [5*C/64][C/64][64][64]
//       t in [0, C/16): cl 0..31 = Wp[k, t*32 + cl], cl 32..63 = Wgate[k, t*32 + (cl - 32)]
//       t in [C/16, 5*C/64): cl 0..63 = Wgl[k, (t - C/16)*64 + cl]
//   - float wScale[5*C] immediately following the int8 slab.
// Keeps "zero/tiny" (uMax <= 0x0d800000u -> wScale = 0.f) strictly separate from "not finite"
// (uMax >= 0x7f800000u -> wScale = NaN) so broken weights propagate NaN to outputs instead of
// silently turning a broken gate column into sigmoid(0) = 0.5 across served jobs.
template <int C>
__global__ void packTriIn80I8K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                               const half* __restrict__ Wgl, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  static_assert(supportedC(C), "wide C in {320, 384, 448, 512}");
  constexpr int NAB64 = C / 16;
  const int bidx = (int)blockIdx.x;  // 0 .. 5*C - 1
  const int k = (int)threadIdx.x;    // 0 .. C - 1
  const int t = bidx >> 6, cl = bidx & 63;
  float wv;
  if (t < NAB64) {
    const int srcCol = t * 32 + (cl & 31);
    wv = __half2float(((cl & 32) ? Wgate : Wp)[(size_t)k * (size_t)(2 * C) + (size_t)srcCol]);
  } else {
    const int srcCol = (t - NAB64) * 64 + cl;
    wv = __half2float(Wgl[(size_t)k * (size_t)C + (size_t)srcCol]);
  }
  __shared__ uint32_t mxu[C];
  mxu[k] = ti80_absBits(wv);
  __syncthreads();
  for (int s = C; s > 1;) {
    const int h = (s + 1) >> 1;
    if (k < s - h) mxu[k] = max(mxu[k], mxu[k + h]);
    __syncthreads();
    s = h;
  }
  const uint32_t uMax = mxu[0];
  const bool nonFinite = (uMax >= 0x7f800000u);
  const bool valid = (uMax > 0x0d800000u && !nonFinite);
  const float mx = __uint_as_float(uMax);
  const float sc = valid ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = valid ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;
  const int kc = k >> 6, kl = k & 63;
  const size_t dst = (size_t)t * (size_t)64 * (size_t)C + ((size_t)kc * 64 + cl) * 64 + kl;
  reinterpret_cast<int8_t*>(out)[dst] = qv;
  if (k == 0) {
    float* wScale = reinterpret_cast<float*>(out + (size_t)5 * (size_t)C * (size_t)C);
    wScale[bidx] = nonFinite ? ti80_qnan() : (valid ? (mx * (1.f / 127.f)) : 0.f);
  }
}
#else
;
#endif

template <int C, class PT, bool WHOLE_K>
__global__ void __launch_bounds__(128, minBlocks<C>())
triInI8RegFused80K(const PT* __restrict__ pair, const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const uint8_t* __restrict__ packedW,
                   __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
                   half* __restrict__ t2, int n, int np, size_t cs, int liveAb64)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  static_assert(supportedC(C), "wide C in {320, 384, 448, 512}");
  constexpr int KS = C / 32, KC = C / 64;
  constexpr int NAB64 = C / 16;
  constexpr int NT2 = C / 64;
  constexpr int WARP_X = 16 * C;
  constexpr size_t EPI_BASE = WHOLE_K ? (size_t)128 * (size_t)C : (size_t)16384;
  constexpr size_t META_BASE = smemBytes<C, WHOLE_K>() - META_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = ti80_sm(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + META_BASE);
  float* sMask = sRowScale + 128;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t row0 = (size_t)blockIdx.x * 128;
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

  // Phase 1: 16B-vectorized 2-pass FP32 LN -> bit-max quant (NaN scale on non-finite live rows,
  // 0.0 on zero/tiny live rows and padding rows) -> warp-private Xs -> xa[2][KS][4].
  uint32_t xa[2][KS][4];
  unsigned char* myX = smem + (size_t)warp * WARP_X;
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLdOff = (uint32_t)ti80_sw32(lane & 15, (lane >> 4) * 16);

  // Preload 128-row masks into persistent SMEM sMask[0..127] (1 thread per row, frees 4 regs/thread in GEMM).
  {
    unsigned iq, jq; rowIJ((unsigned)tid, iq, jq);
    const bool ok = (row0 + (size_t)tid < pp) && (iq < nu) && (jq < nu);
    sMask[tid] = ok ? (mask ? __ldg(mask + (size_t)iq * nu + jq) : 1.f) : 0.f;
  }

  if constexpr (C % 256 == 0) {
    // C == 512: V8 = 2, B = 2 (32 lanes x 16 elems = 512 elems per row)
    constexpr int V8 = C / 256;
    constexpr int B = 2;
    float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
    for (int it = 0; it < V8; ++it) {
      const int ch = (lane + 32 * it) * 8, bi = it * 8;
      float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
      float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
      sv[bi+0]=s0.x; sv[bi+1]=s0.y; sv[bi+2]=s0.z; sv[bi+3]=s0.w;
      sv[bi+4]=s1.x; sv[bi+5]=s1.y; sv[bi+6]=s1.z; sv[bi+7]=s1.w;
      ov[bi+0]=o0.x; ov[bi+1]=o0.y; ov[bi+2]=o0.z; ov[bi+3]=o0.w;
      ov[bi+4]=o1.x; ov[bi+5]=o1.y; ov[bi+6]=o1.z; ov[bi+7]=o1.w;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += B) {
        uint4 w[B][V8];
        bool real[B];
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const unsigned off = (unsigned)(warp * 32 + mt * 16 + rr + bi);
          unsigned iq, jq; rowIJ(off, iq, jq);
          real[bi] = (row0 + off < pp) && (iq < nu) && (jq < nu);
          const PT* xp = pair + (real[bi] ? ((size_t)iq * nu + jq) * (size_t)C : 0);
#pragma unroll
          for (int it = 0; it < V8; ++it)
            w[bi][it] = real[bi] ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const int rl = rr + bi, lr = warp * 32 + mt * 16 + rl;
          float v[V8 * 8], s = 0.f;
          if (real[bi]) {
#pragma unroll
            for (int it = 0; it < V8; ++it) {
              const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                float2 f = ti80_ld2f<PT>(h + 2 * e);
                v[it * 8 + 2 * e] = f.x; v[it * 8 + 2 * e + 1] = f.y;
                s += f.x + f.y;
              }
            }
          } else {
#pragma unroll
            for (int k = 0; k < V8 * 8; ++k) v[k] = 0.f;
          }
          for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / (float)C);
          float qd = 0.f;
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) { float d = v[k] - mean; qd += d * d; }
          for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
          const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
          const bool badStat = !isfinite(mean) || !isfinite(qd);
          uint32_t uMax = 0u;
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) {
            v[k] = fmaf((v[k] - mean) * inv, sv[k], ov[k]);
            uMax = max(uMax, ti80_absBits(v[k]));
          }
          for (int o = 16; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o));
          const bool nonFinite = real[bi] && (badStat || uMax >= 0x7f800000u);
          const bool valid = real[bi] && !nonFinite && (uMax > 0x0d800000u);
          const float mx = __uint_as_float(uMax);
          const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
          const float rs = nonFinite ? ti80_qnan() : (valid ? (mx * (1.f / 127.f)) : 0.f);
          if (lane == 0) sRowScale[lr] = rs;
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const int ch = (lane + 32 * it) * 8, b0 = it * 8;
            uint2 o2;
            o2.x = valid ? ti80_q4s8(v[b0+0], v[b0+1], v[b0+2], v[b0+3], qs) : 0u;
            o2.y = valid ? ti80_q4s8(v[b0+4], v[b0+5], v[b0+6], v[b0+7], qs) : 0u;
            const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
            *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + ti80_sw32(rl, c16) + sub8) = o2;
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ti80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  } else {
    // C in {320, 384, 448}: stream sc/of via __ldg (frees 40..56 regs -> C=320 fits <= 168 regs = 3 CTAs/SM!)
    constexpr int V4 = C / 64;
    const int sub = lane >> 4, l16 = lane & 15;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += 4) {
        uint2 w[2][V4];
        bool real[2];
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          const unsigned off = (unsigned)(warp * 32 + mt * 16 + rr + bi * 2 + sub);
          unsigned iq, jq; rowIJ(off, iq, jq);
          real[bi] = (row0 + off < pp) && (iq < nu) && (jq < nu);
          const PT* xp = pair + (real[bi] ? ((size_t)iq * nu + jq) * (size_t)C : 0);
#pragma unroll
          for (int it = 0; it < V4; ++it)
            w[bi][it] = real[bi] ? __ldg(reinterpret_cast<const uint2*>(xp + (l16 + 16 * it) * 4)) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          const int rl = rr + bi * 2 + sub, lr = warp * 32 + mt * 16 + rl;
          float v[V4 * 4], s = 0.f;
          if (real[bi]) {
#pragma unroll
            for (int it = 0; it < V4; ++it) {
              const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
              float2 f0 = ti80_ld2f<PT>(h), f1 = ti80_ld2f<PT>(h + 2);
              v[it*4+0]=f0.x; v[it*4+1]=f0.y; v[it*4+2]=f1.x; v[it*4+3]=f1.y;
              s += f0.x + f0.y + f1.x + f1.y;
            }
          } else {
#pragma unroll
            for (int k = 0; k < V4 * 4; ++k) v[k] = 0.f;
          }
          for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o, 16);
          const float mean = __fdiv_rn(s, (float)C);
          float qd = 0.f;
#pragma unroll
          for (int k = 0; k < V4 * 4; ++k) { float d = v[k] - mean; qd += d * d; }
          for (int o = 8; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o, 16);
          const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
          const bool badStat = !isfinite(mean) || !isfinite(qd);
          uint32_t uMax = 0u;
#pragma unroll
          for (int it = 0; it < V4; ++it) {
            const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
            const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
            v[b0+0] = fmaf((v[b0+0] - mean) * inv, s0.x, o0.x);
            v[b0+1] = fmaf((v[b0+1] - mean) * inv, s0.y, o0.y);
            v[b0+2] = fmaf((v[b0+2] - mean) * inv, s0.z, o0.z);
            v[b0+3] = fmaf((v[b0+3] - mean) * inv, s0.w, o0.w);
#pragma unroll
            for (int e = 0; e < 4; ++e) uMax = max(uMax, ti80_absBits(v[b0+e]));
          }
          for (int o = 8; o; o >>= 1) uMax = max(uMax, __shfl_xor_sync(~0u, uMax, o, 16));
          const bool nonFinite = real[bi] && (badStat || uMax >= 0x7f800000u);
          const bool valid = real[bi] && !nonFinite && (uMax > 0x0d800000u);
          const float mx = __uint_as_float(uMax);
          const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
          const float rs = nonFinite ? ti80_qnan() : (valid ? (mx * (1.f / 127.f)) : 0.f);
          if (l16 == 0) sRowScale[lr] = rs;
#pragma unroll
          for (int it = 0; it < V4; ++it) {
            const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
            const uint32_t u4 = valid ? ti80_q4s8(v[b0+0], v[b0+1], v[b0+2], v[b0+3], qs) : 0u;
            const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub4 = inK & 12;
            *reinterpret_cast<uint32_t*>(myX + (size_t)ks * 512 + ti80_sw32(rl, c16) + sub4) = u4;
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ti80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  }

  __syncthreads();

  // Phase 2: BN=64 IMMA.16832.S8 GEMM (4.00 IMMA/LDSM, 0 LDSM(A), 0 epilogue __syncthreads).
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC16 = ((lane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)ti80_sw64(bRow0, bC16);

  const int totalTiles = liveAb64 + (t2 ? NT2 : 0);
  auto tileOf = [&](int ti) { return (ti < liveAb64) ? ti : (NAB64 + (ti - liveAb64)); };

  auto issueTileWhole = [&](int ti, int st) {
    const int t = tileOf(ti);
    const int pTid = (int)threadIdx.x;
    const uint32_t dB0 = (uint32_t)ti80_sw64(pTid >> 2, (pTid & 3) * 16);
    const uint32_t baseDst = smBase + (uint32_t)(st * (64 * C)) + dB0;
    const int8_t* baseSrc = reinterpret_cast<const int8_t*>(packedW) + (size_t)t * (64 * C) + pTid * 16;
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      ti80_cp16(baseDst + (uint32_t)(kc * 4096),        baseSrc + (size_t)kc * 4096,        true);
      ti80_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 4096 + 2048, true);
    }
    ti80_cpCommit();
  };

  int sTi = 0, sKc = 0, sStep = 0;
  auto issueNext = [&]() {
    if (sTi < totalTiles) {
      const int t = tileOf(sTi);
      const int pTid = (int)threadIdx.x;
      const uint32_t dB0 = (uint32_t)ti80_sw64(pTid >> 2, (pTid & 3) * 16);
      const uint32_t dst = smBase + (uint32_t)((sStep & 3) * 4096) + dB0;
      const int8_t* src = reinterpret_cast<const int8_t*>(packedW) + (size_t)t * (64 * C) + (size_t)sKc * 4096 + pTid * 16;
      ti80_cp16(dst, src, true);
      ti80_cp16(dst + 2048u, src + 2048, true);
      if (++sKc == KC) { sKc = 0; ++sTi; }
    }
    ++sStep;
    ti80_cpCommit();
  };

  if constexpr (WHOLE_K) {
    if (totalTiles > 0) issueTileWhole(0, 0);
  } else {
    issueNext(); issueNext(); issueNext();
  }

  auto runSlice = [&](uint32_t stB, int ks0, int ks1, int (&acc)[2][8][4]) {
    const uint32_t ldB1 = ldB0 ^ 32u;
    if constexpr (C == 320) {
      // 8-register overlapped double-buffered bf[2][4] keeps C=320 <= 168 regs (3 CTAs/SM!) with 0 B spills.
      uint32_t bf[2][4];
      ti80_ldsm4(bf[0], stB + ldB0);
      ti80_ldsm4(bf[1], stB + ldB0 + 1024u);
      ti80_mmaS8(acc[0][0], xa[0][ks0], bf[0][0], bf[0][1]); ti80_mmaS8(acc[0][1], xa[0][ks0], bf[0][2], bf[0][3]);
      ti80_mmaS8(acc[1][0], xa[1][ks0], bf[0][0], bf[0][1]); ti80_mmaS8(acc[1][1], xa[1][ks0], bf[0][2], bf[0][3]);
      ti80_ldsm4(bf[0], stB + ldB0 + 2048u);
      ti80_mmaS8(acc[0][2], xa[0][ks0], bf[1][0], bf[1][1]); ti80_mmaS8(acc[0][3], xa[0][ks0], bf[1][2], bf[1][3]);
      ti80_mmaS8(acc[1][2], xa[1][ks0], bf[1][0], bf[1][1]); ti80_mmaS8(acc[1][3], xa[1][ks0], bf[1][2], bf[1][3]);
      ti80_ldsm4(bf[1], stB + ldB0 + 3072u);
      ti80_mmaS8(acc[0][4], xa[0][ks0], bf[0][0], bf[0][1]); ti80_mmaS8(acc[0][5], xa[0][ks0], bf[0][2], bf[0][3]);
      ti80_mmaS8(acc[1][4], xa[1][ks0], bf[0][0], bf[0][1]); ti80_mmaS8(acc[1][5], xa[1][ks0], bf[0][2], bf[0][3]);
      ti80_ldsm4(bf[0], stB + ldB1);
      ti80_mmaS8(acc[0][6], xa[0][ks0], bf[1][0], bf[1][1]); ti80_mmaS8(acc[0][7], xa[0][ks0], bf[1][2], bf[1][3]);
      ti80_mmaS8(acc[1][6], xa[1][ks0], bf[1][0], bf[1][1]); ti80_mmaS8(acc[1][7], xa[1][ks0], bf[1][2], bf[1][3]);
      ti80_ldsm4(bf[1], stB + ldB1 + 1024u);
      ti80_mmaS8(acc[0][0], xa[0][ks1], bf[0][0], bf[0][1]); ti80_mmaS8(acc[0][1], xa[0][ks1], bf[0][2], bf[0][3]);
      ti80_mmaS8(acc[1][0], xa[1][ks1], bf[0][0], bf[0][1]); ti80_mmaS8(acc[1][1], xa[1][ks1], bf[0][2], bf[0][3]);
      ti80_ldsm4(bf[0], stB + ldB1 + 2048u);
      ti80_mmaS8(acc[0][2], xa[0][ks1], bf[1][0], bf[1][1]); ti80_mmaS8(acc[0][3], xa[0][ks1], bf[1][2], bf[1][3]);
      ti80_mmaS8(acc[1][2], xa[1][ks1], bf[1][0], bf[1][1]); ti80_mmaS8(acc[1][3], xa[1][ks1], bf[1][2], bf[1][3]);
      ti80_ldsm4(bf[1], stB + ldB1 + 3072u);
      ti80_mmaS8(acc[0][4], xa[0][ks1], bf[0][0], bf[0][1]); ti80_mmaS8(acc[0][5], xa[0][ks1], bf[0][2], bf[0][3]);
      ti80_mmaS8(acc[1][4], xa[1][ks1], bf[0][0], bf[0][1]); ti80_mmaS8(acc[1][5], xa[1][ks1], bf[0][2], bf[0][3]);
      ti80_mmaS8(acc[0][6], xa[0][ks1], bf[1][0], bf[1][1]); ti80_mmaS8(acc[0][7], xa[0][ks1], bf[1][2], bf[1][3]);
      ti80_mmaS8(acc[1][6], xa[1][ks1], bf[1][0], bf[1][1]); ti80_mmaS8(acc[1][7], xa[1][ks1], bf[1][2], bf[1][3]);
    } else {
      uint32_t bf[4][4];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) ti80_ldsm4(bf[nj], stB + ldB0 + (uint32_t)(nj * 1024));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        ti80_mmaS8(acc[0][2*nj],     xa[0][ks0], bf[nj][0], bf[nj][1]);
        ti80_mmaS8(acc[0][2*nj + 1], xa[0][ks0], bf[nj][2], bf[nj][3]);
        ti80_mmaS8(acc[1][2*nj],     xa[1][ks0], bf[nj][0], bf[nj][1]);
        ti80_mmaS8(acc[1][2*nj + 1], xa[1][ks0], bf[nj][2], bf[nj][3]);
      }
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) ti80_ldsm4(bf[nj], stB + ldB1 + (uint32_t)(nj * 1024));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        ti80_mmaS8(acc[0][2*nj],     xa[0][ks1], bf[nj][0], bf[nj][1]);
        ti80_mmaS8(acc[0][2*nj + 1], xa[0][ks1], bf[nj][2], bf[nj][3]);
        ti80_mmaS8(acc[1][2*nj],     xa[1][ks1], bf[nj][0], bf[nj][1]);
        ti80_mmaS8(acc[1][2*nj + 1], xa[1][ks1], bf[nj][2], bf[nj][3]);
      }
    }
  };

  int curStep = 0;
  for (int ti = 0; ti < totalTiles; ++ti) {
    int acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;

    if constexpr (WHOLE_K) {
      // Wait for buffer `st` AND barrier so all warps have finished reading buffer `st ^ 1`
      // from iteration `ti - 1` before issuing tile `ti + 1` into `st ^ 1` (zero WAR race).
      const int st = ti & 1;
      ti80_cpWait<0>();
      __syncthreads();
      if (ti + 1 < totalTiles) issueTileWhole(ti + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(st * (64 * C));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        runSlice(tileBase + (uint32_t)(kc * 4096), kc * 2, kc * 2 + 1, acc);
      }
    } else {
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        // Wait for slot `curStep & 3` AND barrier so all warps finished reading slot `(curStep + 3) & 3`
        // before `issueNext()` overwrites it (zero WAR race across the 4-slot ring).
        ti80_cpWait<2>();
        __syncthreads();
        issueNext();
        const uint32_t stB = smBase + (uint32_t)((curStep & 3) * 4096);
        ++curStep;
        runSlice(stB, kc * 2, kc * 2 + 1, acc);
      }
    }

    const int t = tileOf(ti);
    const float* wtSc = reinterpret_cast<const float*>(packedW + (size_t)5 * (size_t)C * (size_t)C) + (size_t)t * 64;
    if (ti < liveAb64) {
      // Compact 6 KB warp-private Ta/Tb: 4 warps * 2 * 16 ch * 24 rows * 2 B = 6,144 B (1 mt = 16 rows at a time).
      constexpr int LDT = 24;
      __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + EPI_BASE) + (size_t)warp * 2 * 16 * LDT;
      __nv_bfloat16* Tb = Ta + 16 * LDT;
      float2 wsp[4], wsq[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wsp[j] = __ldg(reinterpret_cast<const float2*>(wtSc + j * 8 + tig * 2));
        wsq[j] = __ldg(reinterpret_cast<const float2*>(wtSc + 32 + j * 8 + tig * 2));
      }
      const int sChl = lane >> 1, sR8 = (lane & 1) * 8;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int lr0 = warp * 32 + mt * 16 + g, lr1 = lr0 + 8;
        const float m0 = sMask[lr0], m1 = sMask[lr1];
        const float rs0 = sRowScale[lr0], rs1 = sRowScale[lr1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int chl = j * 4 + tig;
          const float p0 = (float)acc[mt][j][0] * (rs0 * wsp[j].x);
          const float p1 = (float)acc[mt][j][1] * (rs0 * wsp[j].y);
          const float p2 = (float)acc[mt][j][2] * (rs1 * wsp[j].x);
          const float p3 = (float)acc[mt][j][3] * (rs1 * wsp[j].y);
          const float g0 = (float)acc[mt][j+4][0] * (rs0 * wsq[j].x);
          const float g1 = (float)acc[mt][j+4][1] * (rs0 * wsq[j].y);
          const float g2 = (float)acc[mt][j+4][2] * (rs1 * wsq[j].x);
          const float g3 = (float)acc[mt][j+4][3] * (rs1 * wsq[j].y);
          Ta[chl * LDT + g]     = __float2bfloat16(p0 * ti80_sigm(g0) * m0);
          Tb[chl * LDT + g]     = __float2bfloat16(p1 * ti80_sigm(g1) * m0);
          Ta[chl * LDT + g + 8] = __float2bfloat16(p2 * ti80_sigm(g2) * m1);
          Tb[chl * LDT + g + 8] = __float2bfloat16(p3 * ti80_sigm(g3) * m1);
        }
        __syncwarp();
        const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + sR8);
        if (q < cs) {
          const size_t at = (size_t)(t * 16 + sChl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + sChl * LDT + sR8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + sChl * LDT + sR8);
        }
        if (mt == 0) __syncwarp();
      }
    } else {
      // Compact 5 KB warp-private Os (2x 32-col halves, LDO = 40): 4 warps * 16 * 40 * 2 B = 5,120 B <= 6,144 B.
      constexpr int LDO = 40;
      half* Os = reinterpret_cast<half*>(smem + EPI_BASE) + (size_t)warp * 16 * LDO;
      const int cBase = (t - NAB64) * 64;
      const int c8 = (lane & 3) * 8, rL = lane >> 2;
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
          if (q0 < pp)
            *reinterpret_cast<uint4*>(t2 + q0 * (size_t)C + cOut) = *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
          if (q1 < pp)
            *reinterpret_cast<uint4*>(t2 + q1 * (size_t)C + cOut) = *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
          __syncwarp();
        }
      }
    }
  }
  ti80_cpWait<0>();
#else
  (void)pair; (void)mask; (void)sc; (void)of; (void)packedW; (void)a; (void)b; (void)t2;
  (void)n; (void)np; (void)cs; (void)liveAb64;
  __trap();
#endif
}
#else
;
#endif

#endif  // LF_TRIIN80_I8 || LF_TRIIN80_STANDALONE

#ifndef LF_TRIIN80_STANDALONE

#if LF_TRIIN80_I8

inline bool eligibleAmpereCard() {
  static LF_TLS int ok = -1;
  if (ok < 0) ok = (bf16Kernels() && ccOf() >= 80 && ccOf() < 89) ? 1 : 0;
  return ok == 1;
}

inline int deviceSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    sms = v;
  }
  return sms;
}

// Explicit 63% two-block wave threshold matching ef2/src/trii8.cuh:244-248
// (verified by @s2-m for the np=176/208 precision boundary).
template <int C>
inline bool wavesFilled(size_t pp) {
  const size_t blks = (pp + 127) / 128;
  const size_t sms = (size_t)deviceSms();
  const size_t per = 2 * sms;
  const size_t waves = (blks + per - 1) / per;
  return blks * 100 >= waves * per * 63;
}

template <int C>
inline bool useWholeK() {
  static LF_TLS int ok = -1;
  if (ok < 0) ok = smHolds(minBlocks<C>(), smemBytes<C, true>()) ? 1 : 0;
  return ok == 1;
}

inline bool allocHeldPack(uint8_t*& p, size_t bytes, bool& fromPool) {
  p = nullptr;
  fromPool = false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) {
    cudaGetLastError();
    trimPool();
    e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) { fromPool = true; return true; }
  cudaGetLastError();
  if (keptMalloc(&p, bytes) == cudaSuccess) { fromPool = false; return true; }
  cudaGetLastError();
  p = nullptr;
  return false;
}

struct PackCache {
  uint8_t* slab = nullptr;
  size_t   slabBytes = 0;
  bool     fromPool = false;
  bool     prepared = false;
  std::map<std::tuple<const half*, const half*, const half*, int>, const uint8_t*> entries;
  bool     hooked = false;

  void evict() {
    if (slab) {
      if (fromPool) {
        CK(cudaFreeAsync(slab, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(slab));
      }
      slab = nullptr;
      ++MEM_GEN;
    }
    slabBytes = 0;
    fromPool = false;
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

template <int C, bool WHOLE_K>
inline bool ensureAttr() {
  constexpr size_t smem = smemBytes<C, WHOLE_K>();
  static LF_TLS int state = 0;  // 0 = unchecked, 1 = ready, -1 = unavailable
  if (state == 0) {
    if (capturingNow()) return false;
    if (!smHolds(1, smem)) { state = -1; return false; }
    cudaFuncAttributes a{};
#if LF_PAIR_FP16
    cudaError_t err = cudaFuncGetAttributes(&a, (triInI8RegFused80K<C, half, WHOLE_K>));
    if (err == cudaSuccess && a.ptxVersion >= 80)
      smemAttr((triInI8RegFused80K<C, half, WHOLE_K>), (int)smem);
#else
    cudaError_t err = cudaFuncGetAttributes(&a, (triInI8RegFused80K<C, __nv_bfloat16, WHOLE_K>));
    if (err == cudaSuccess && a.ptxVersion >= 80)
      smemAttr((triInI8RegFused80K<C, __nv_bfloat16, WHOLE_K>), (int)smem);
#endif
    if (err != cudaSuccess || a.ptxVersion < 80) {
      cudaGetLastError();
      state = -1;
      return false;
    }
    state = 1;
  }
  return state == 1;
}

inline bool ensureAttrForC(int C) {
  switch (C) {
    case 320: return useWholeK<320>() ? ensureAttr<320, true>() : ensureAttr<320, false>();
    case 384: return useWholeK<384>() ? ensureAttr<384, true>() : ensureAttr<384, false>();
    case 448: return useWholeK<448>() ? ensureAttr<448, true>() : ensureAttr<448, false>();
    case 512: return useWholeK<512>() ? ensureAttr<512, true>() : ensureAttr<512, false>();
    default:  return false;
  }
}

// Free-memory-independent slab preparation for all eligible wide C >= LF_TRIIN80_MIN_C
// triangleMultiplication blocks in M.index. Decided solely by (model, shape, card) so output
// bytes never depend on card occupancy or prior served jobs:
//   - Reuses the resident slab in O(1) when the block set is unchanged (0 repacks, 0 allocs).
//   - Evicts any stale slab BEFORE allocating a new contiguous heldPool() slab so peak VRAM
//     never holds old and new slabs simultaneously.
//   - Treats a refused allocation as a job-level OOM error (scratchReportOOM + lfFailJob) instead
//     of silently falling back to differently rounded arithmetic or terminating --serve.
inline bool prepareTriIn(bool forceRescan = false) {
  CACHE.ensureHook();
  if (CACHE.prepared && !forceRescan) return CACHE.slab != nullptr;
  if (!lfOutsideCapture(STREAM)) {
    if (CACHE.slab != nullptr) return true;
    lfStreamFatal("triin80: weight slab not prepared before stream capture");
  }

  struct BlockSpec {
    const half* Wp  = nullptr;
    const half* Wg  = nullptr;
    const half* Wgl = nullptr;
    int C = 0;
  };
  std::vector<BlockSpec> specs;
  std::set<std::tuple<const half*, const half*, const half*, int>> seen;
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
    if (hasW(pre + ".projectionBias")) continue;  // biased triangles take the unfused path
    const std::string gateName = pre + ".gate";
    const std::string glName   = pre + ".gatingLinear";
    if (!hasW(gateName) || !hasW(glName)) continue;
    const size_t glLen = lenW(glName);
    int C = 0;
    for (int cand : { 320, 384, 448, 512 }) {
      if (cand >= LF_TRIIN80_MIN_C && (size_t)cand * (size_t)cand == glLen) { C = cand; break; }
    }
    if (C == 0) continue;
    if (lenW(projName) != (size_t)2 * (size_t)C * (size_t)C ||
        lenW(gateName) != (size_t)2 * (size_t)C * (size_t)C) continue;
    const half* Wp  = Wh(projName);
    const half* Wg  = Wh(gateName);
    const half* Wgl = Wh(glName);
    if (!Wp || !Wg || !Wgl)
      lfFailJob("triin80: failed to resolve half weights for " + pre);
    auto key = std::make_tuple(Wp, Wg, Wgl, C);
    if (seen.insert(key).second) specs.push_back({ Wp, Wg, Wgl, C });
  }

  if (specs.empty()) {
    CACHE.evict();
    CACHE.prepared = true;
    return false;
  }

  // Pre-warm smemAttr/ptxVersion check for every width in this model outside graph capture
  // (e.g. models with multiple wide widths like mol1 C=320 trunk + C=448 confidence head).
  for (const auto& s : specs) {
    if (!ensureAttrForC(s.C)) {
      CACHE.evict();
      CACHE.prepared = true;
      return false;
    }
  }

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += packedBytes(s.C);

  bool reuse = (CACHE.slab != nullptr && CACHE.slabBytes == totalBytes && CACHE.entries.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.entries.count(std::make_tuple(s.Wp, s.Wg, s.Wgl, s.C))) { reuse = false; break; }
    }
  }
  if (reuse) {
    CACHE.prepared = true;
    return true;
  }

  // Evict any prior slab BEFORE allocating the replacement so old and new slabs never coexist.
  CACHE.evict();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldPack(slab, totalBytes, fromPool)) {
    scratchReportOOM("triin80.i8W", totalBytes);
    lfFailJob("triin80: out of device memory");
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dst = slab + off;
    off += packedBytes(s.C);
    switch (s.C) {
      case 320: packTriIn80I8K<320><<<(unsigned)(5 * 320), 320, 0, STREAM>>>(s.Wp, s.Wg, s.Wgl, dst); break;
      case 384: packTriIn80I8K<384><<<(unsigned)(5 * 384), 384, 0, STREAM>>>(s.Wp, s.Wg, s.Wgl, dst); break;
      case 448: packTriIn80I8K<448><<<(unsigned)(5 * 448), 448, 0, STREAM>>>(s.Wp, s.Wg, s.Wgl, dst); break;
      case 512: packTriIn80I8K<512><<<(unsigned)(5 * 512), 512, 0, STREAM>>>(s.Wp, s.Wg, s.Wgl, dst); break;
      default: break;
    }
    CACHE.entries[std::make_tuple(s.Wp, s.Wg, s.Wgl, s.C)] = dst;
  }
  pdlMarkPack();
  CACHE.slab = slab;
  CACHE.slabBytes = totalBytes;
  CACHE.fromPool = fromPool;
  CACHE.prepared = true;
  return true;
}

#endif  // LF_TRIIN80_I8

template <int C>
inline bool run(const float* pair, const float* mask, const float* sc, const float* of,
                const std::string& pre, __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                int n, int np, size_t cs, int K) {
#if LF_TRIIN80_I8
  static_assert(supportedC(C), "wide C in {320, 384, 448, 512}");
  if constexpr (C < LF_TRIIN80_MIN_C) return false;
  if (!eligibleAmpereCard() || !int8Asked() || !PAIR16) return false;
  const size_t pp = (size_t)np * (size_t)np;
  if (!pair || !sc || !of || !a || !b || n <= 0 || np <= 0 || (np & 7) != 0 || cs != pp || pp == 0 || pp > (size_t)UINT32_MAX)
    return false;
  if ((((uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0)
    return false;
  if (!smHolds(minBlocks<C>(), smemBytes<C, false>())) return false;
  if (!wavesFilled<C>(pp)) return false;
  const bool whole = useWholeK<C>();
  const bool attrOk = whole ? ensureAttr<C, true>() : ensureAttr<C, false>();
  if (!attrOk) return false;
  if (!prepareTriIn()) return false;
  auto lookupPacked = [&]() -> const uint8_t* {
    auto itP = WH.find(pre + ".projection");
    auto itG = WH.find(pre + ".gate");
    auto itL = WH.find(pre + ".gatingLinear");
    if (itP == WH.end() || itG == WH.end() || itL == WH.end() ||
        !itP->second || !itG->second || !itL->second) return nullptr;
    auto cit = CACHE.entries.find(std::make_tuple(itP->second, itG->second, itL->second, C));
    return (cit != CACHE.entries.end()) ? cit->second : nullptr;
  };
  const uint8_t* pw = lookupPacked();
  if (!pw && !capturingNow()) {
    if (prepareTriIn(/*forceRescan=*/true)) pw = lookupPacked();
  }
  if (!pw) return false;
  const int kLive = (K > 0 && K < C) ? ((K + 15) & ~15) : C;
  const int liveAb64 = kLive >> 4;
  const unsigned grid = (unsigned)((pp + 127) / 128);
  if (whole) {
    constexpr size_t smem = smemBytes<C, true>();
#if LF_PAIR_FP16
    triInI8RegFused80K<C, half, true><<<grid, 128, smem, STREAM>>>(
        reinterpret_cast<const half*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64);
#else
    triInI8RegFused80K<C, __nv_bfloat16, true><<<grid, 128, smem, STREAM>>>(
        reinterpret_cast<const __nv_bfloat16*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64);
#endif
  } else {
    constexpr size_t smem = smemBytes<C, false>();
#if LF_PAIR_FP16
    triInI8RegFused80K<C, half, false><<<grid, 128, smem, STREAM>>>(
        reinterpret_cast<const half*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64);
#else
    triInI8RegFused80K<C, __nv_bfloat16, false><<<grid, 128, smem, STREAM>>>(
        reinterpret_cast<const __nv_bfloat16*>(pair), mask, sc, of, pw, a, b, t2, n, np, cs, liveAb64);
#endif
  }
  return true;
#else
  (void)pair; (void)mask; (void)sc; (void)of; (void)pre; (void)a; (void)b; (void)t2;
  (void)n; (void)np; (void)cs; (void)K;
  return false;
#endif
}

#endif  // LF_TRIIN80_STANDALONE

}  // namespace triin80

// tri_jlm0.cuh - CuBeans-verified Strided JL-M0 (s=8, r=8) Exact Cumulative-Energy
// Dead-Channel Pruning for Triangle Multiplication (sm_80..sm_88, default OFF).
//
// Zero layer indices, zero human heuristics, zero token merging, zero host sync, CUDA-Graph safe.
// Uses deterministic Rademacher sign hash (zero HBM table read, bitwise deterministic).
// Runs BEFORE quantOut/quantIn on BOTH INT4 (trimul_mx_rhad64_i4) and INT8 (trimul_mx_rhad64):
//   - Dead channels skip quantOut + quantIn + triMx (only fast zero-store on P[c]).
//   - Safe because CenterNorm normalizes across all C=128 channels.
//   - Non-finite checking covers sampled rows/columns only; unsampled non-finites
//     in a pruned channel are not scanned by this strided sketch.
// Formal Bean specs: af3/src/bean/tri_jlm0_step1.bean, af3/src/bean/tri_jlm0_step2.bean.
#pragma once
#ifndef LF_TRI_JLM0
#define LF_TRI_JLM0 0
#endif
#ifndef LF_TRI_JLM0_EPS_MILLI
#define LF_TRI_JLM0_EPS_MILLI 50
#endif
#ifndef LF_TRI_JLM0_GRAM
#define LF_TRI_JLM0_GRAM 0
#endif
#if LF_TRI_JLM0 != 0 && LF_TRI_JLM0 != 1
#error "LF_TRI_JLM0 must be 0 or 1"
#endif
#if LF_TRI_JLM0_GRAM != 0 && LF_TRI_JLM0_GRAM != 16 && LF_TRI_JLM0_GRAM != 32
#error "LF_TRI_JLM0_GRAM must be 0, 16, or 32"
#endif

#if LF_TRI_JLM0 && (defined(LF_AF3_MAIN_TU) || defined(LF_TRI_JLM0_STANDALONE))
#ifndef LF_TRI_JLM0_STANDALONE
#include "kshard.h"
#else
#define LF_OWN(n) 1
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tri_jlm0 {

constexpr int STRIDE = 8;

__device__ __forceinline__ float radSign(int k, int r) {
  // Mix k and r jointly before a 32-bit avalanche so the (ms x 8) sign matrix
  // has full column rank 8 instead of factoring into row(k) * col(r).
  uint32_t h = (uint32_t)k * 0x9e3779b1u + (uint32_t)r * 0x85ebca77u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  h ^= (h >> 16);
  return (h & 0x80000000u) ? -0.35355339f : 0.35355339f; // +-1/sqrt(8)
}

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

inline size_t scratchBytes(int np, int C) {
#if LF_TRI_JLM0_GRAM > 0
  (void)np;
  return align256((size_t)C * sizeof(float)) +
         align256((size_t)C * sizeof(unsigned)) +
         256u;  // dDead[C] padded to 256 B (no uOut scratch buffer)
#else
  return align256((size_t)C * 8u * (size_t)np * sizeof(float)) +
         align256((size_t)C * sizeof(float)) +
         align256((size_t)C * sizeof(unsigned)) +
         256u; // dDead[C] padded to 256 B
#endif
}

#if LF_TRI_JLM0_GRAM > 0
// Opt-in deterministic ranking heuristic (NOT an unbiased random estimator):
// single-kernel, coalesced uint4 row-major Gram-trace energy estimate with no intermediate
// projection buffer (1,280 B scratch at C=128).
//   OUT: e[c] = sum_{p,q} (A[c, r_p, :] . B[c, r_q, :])^2                           (PSD >= 0)
//   IN : e[c] = sum_{p,q} (A[c, r_p, :] . A[c, r_q, :])*(B[c, r_p, :] . B[c, r_q, :]) (PSD >= 0)
// Golden-ratio Weyl rows (0 duplicates for all N in [256, 6144]) reduce fixed-grid period-32
// aliasing (fixes N=256 across all 32 shifts for M=16/32; specific lengths such as np=2304/3728
// can still split 8/8 mod 32).
// Full non-finite coverage of skipped channels relies on the upstream producer's stored-bf16 ovf check
// (gated via abChecked in tricontract.cuh); sampled-row check below is defense-in-depth.
#ifndef LF_TRI_JLM0_STANDALONE
inline unsigned* producerOvfSlot(int np, size_t cs, int C) {
  if (ccOf() < 80 || ccOf() >= 89 || !int8Asked() || !approxAllowed(2)) return nullptr;
  if (np < 256 || np > 6144 || cs != (size_t)np * (size_t)np || C <= 0 || C > 128) return nullptr;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* ovf = fl90::pvOvfSlot();
  if (ovf) fl90::PV_HACC_USED = true;
  return ovf;
}
#endif

__device__ __forceinline__ int gramWeylRow(int p, int N) {
  const uint32_t h = (uint32_t)(p + 1) * 2654435761u;
  return (int)(((uint64_t)h * (uint64_t)(uint32_t)N) >> 32);
}

__device__ __forceinline__ bool gramBf16Bad(uint32_t pair) {
  return ((pair & 0x7f80u) == 0x7f80u) || (((pair >> 16) & 0x7f80u) == 0x7f80u);
}

template <int M, bool OUT>
__global__ void __launch_bounds__(256)
gramEstK(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
         float* __restrict__ eOut, unsigned* __restrict__ nfOut, int np)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* ac = A + (size_t)c * cs;
  const __nv_bfloat16* bc = B + (size_t)c * cs;
  constexpr int KTILE = 256;
  constexpr int SM_STRIDE = KTILE / 2 + 1;  // 129 words: avoids 16/32-way bank conflicts across rows
  __shared__ uint32_t smA[M][SM_STRIDE];
  __shared__ uint32_t smB[M][SM_STRIDE];
  __shared__ float smG[M][M];
  __shared__ float smG2[OUT ? 1 : M][OUT ? 1 : M];
  __shared__ int smNF;
  if (tid == 0) smNF = 0;
  for (int idx = tid; idx < M * M; idx += 256) {
    smG[idx / M][idx % M] = 0.f;
    if constexpr (!OUT) smG2[idx / M][idx % M] = 0.f;
  }
  __syncthreads();
  int nf = 0;
  for (int k0 = 0; k0 < np; k0 += KTILE) {
    const int kLen = (k0 + KTILE <= np) ? KTILE : (np - k0);
    const int kVec = kLen >> 3;
    for (int idx = tid; idx < M * (KTILE / 8); idx += 256) {
      const int p = idx / (KTILE / 8);
      const int v = idx % (KTILE / 8);
      const int row = gramWeylRow(p, np);
      const int col = k0 + (v << 3);
      uint4 ua = make_uint4(0u, 0u, 0u, 0u), ub = make_uint4(0u, 0u, 0u, 0u);
      if (v < kVec) {
        const __nv_bfloat16* pa = ac + (size_t)row * (size_t)np + col;
        const __nv_bfloat16* pb = bc + (size_t)row * (size_t)np + col;
        if ((((uintptr_t)pa | (uintptr_t)pb) & 15u) == 0u) {
          ua = *reinterpret_cast<const uint4*>(pa);
          ub = *reinterpret_cast<const uint4*>(pb);
        } else {
          __nv_bfloat16* ta = reinterpret_cast<__nv_bfloat16*>(&ua);
          __nv_bfloat16* tb = reinterpret_cast<__nv_bfloat16*>(&ub);
#pragma unroll
          for (int j = 0; j < 8; ++j) { ta[j] = pa[j]; tb[j] = pb[j]; }
        }
      } else if (col < np) {
        __nv_bfloat16* ta = reinterpret_cast<__nv_bfloat16*>(&ua);
        __nv_bfloat16* tb = reinterpret_cast<__nv_bfloat16*>(&ub);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (col + j < np) {
            ta[j] = ac[(size_t)row * (size_t)np + col + j];
            tb[j] = bc[(size_t)row * (size_t)np + col + j];
          }
        }
      }
      if (gramBf16Bad(ua.x) || gramBf16Bad(ua.y) || gramBf16Bad(ua.z) || gramBf16Bad(ua.w) ||
          gramBf16Bad(ub.x) || gramBf16Bad(ub.y) || gramBf16Bad(ub.z) || gramBf16Bad(ub.w)) nf = 1;
      smA[p][v * 4 + 0] = ua.x; smA[p][v * 4 + 1] = ua.y; smA[p][v * 4 + 2] = ua.z; smA[p][v * 4 + 3] = ua.w;
      smB[p][v * 4 + 0] = ub.x; smB[p][v * 4 + 1] = ub.y; smB[p][v * 4 + 2] = ub.z; smB[p][v * 4 + 3] = ub.w;
    }
    __syncthreads();
    const int kPairs = (kLen + 1) >> 1;
    for (int idx = tid; idx < M * M; idx += 256) {
      const int p = idx / M, q = idx % M;
      if constexpr (OUT) {
        float s = 0.f;
        for (int kp = 0; kp < kPairs; ++kp) {
          const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smA[p][kp]));
          const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smB[q][kp]));
          s = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, s));
        }
        smG[p][q] += s;
      } else {
        if (p <= q) {
          float sa = 0.f, sb = 0.f;
          for (int kp = 0; kp < kPairs; ++kp) {
            const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smA[p][kp]));
            const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smA[q][kp]));
            const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smB[p][kp]));
            const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smB[q][kp]));
            sa = fmaf(fa0.x, fa1.x, fmaf(fa0.y, fa1.y, sa));
            sb = fmaf(fb0.x, fb1.x, fmaf(fb0.y, fb1.y, sb));
          }
          smG[p][q] += sa;
          smG2[p][q] += sb;
        }
      }
    }
    __syncthreads();
  }
  if (nf) atomicExch(&smNF, 1);
  __syncthreads();
  double e = 0.0;
  for (int idx = tid; idx < M * M; idx += 256) {
    const int p = idx / M, q = idx % M;
    if constexpr (OUT) {
      const float v = smG[p][q];
      e += (double)v * (double)v;
    } else {
      if (p <= q) {
        const float w = (p == q) ? 1.f : 2.f;
        e += (double)w * (double)smG[p][q] * (double)smG2[p][q];
      }
    }
  }
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  __shared__ double smE[8];
  if (lane == 0) smE[warp] = e;
  __syncthreads();
  if (tid == 0) {
    double t = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) t += smE[w];
    const bool bad = (smNF != 0) || !isfinite(t) || t < 0.0;
    eOut[c] = bad ? -1.f : (float)t;
    nfOut[c] = bad ? 1u : 0u;
  }
}
#else
;
#endif
#endif  // LF_TRI_JLM0_GRAM > 0

// Step 1 (outgoing): u[c, r, j] = sum_{ks} B[c, ks*8, j] * radSign(ks, r)
// 100% coalesced along j for A @ B^T.
__global__ void __launch_bounds__(256)
jlM0Step1OutK(const __nv_bfloat16* __restrict__ B, float* __restrict__ uOut,
              unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.y;
  const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
  if (j >= np) return;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* bc = B + (size_t)c * cs + j;
  float acc[8] = {};
  int nf = 0;
  for (int ks = 0; ks < ms; ++ks) {
    const float bv = __bfloat162float(bc[(size_t)(ks * STRIDE) * np]);
    if (!isfinite(bv)) nf = 1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(bv, radSign(ks, r), acc[r]);
  }
  const size_t uBase = ((size_t)c * 8u) * (size_t)np + j;
  #pragma unroll
  for (int r = 0; r < 8; ++r) uOut[uBase + (size_t)r * np] = acc[r];
  if (nf) atomicExch(&nfOut[c], 1u);
}
#else
;
#endif

// Step 1 (incoming): u[c, r, j] = sum_{ks} A[c, j, ks*8] * radSign(ks, r)
// Samples the column axis of A to match B^T @ A. One warp per row j for
// stride-16B coalesced reads across consecutive ks.
__global__ void __launch_bounds__(256)
jlM0Step1InK(const __nv_bfloat16* __restrict__ A, float* __restrict__ uOut,
             unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j = (int)blockIdx.x * 8 + warp;
  if (j >= np) return;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* row = A + (size_t)c * cs + (size_t)j * np;
  float acc[8] = {};
  int nf = 0;
  for (int ks = lane; ks < ms; ks += 32) {
    const float av = __bfloat162float(row[ks * STRIDE]);
    if (!isfinite(av)) nf = 1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, radSign(ks, r), acc[r]);
  }
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    acc[r] = v;
  }
  nf = __any_sync(0xffffffffu, nf);
  if (lane == 0) {
    const size_t uBase = ((size_t)c * 8u) * (size_t)np + j;
    #pragma unroll
    for (int r = 0; r < 8; ++r) uOut[uBase + (size_t)r * np] = acc[r];
    if (nf) atomicExch(&nfOut[c], 1u);
  }
}
#else
;
#endif

// Step 2 (outgoing): v[c, r, is] = sum_j A[c, is*8, j] * u[c, r, j] -> e[c] = sum v^2
__global__ void __launch_bounds__(256)
jlM0Step2OutK(const __nv_bfloat16* __restrict__ A, const float* __restrict__ uIn,
              float* __restrict__ eOut, unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.x;
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* ac = A + (size_t)c * cs;
  const float* uc = uIn + (size_t)c * 8u * (size_t)np;
  double eSum = 0.0;
  int nf = (tid == 0 && nfOut[c]) ? 1 : 0;
  for (int is = warp; is < ms; is += 8) {
    const __nv_bfloat16* row = ac + (size_t)(is * STRIDE) * np;
    float acc[8] = {};
    for (int j = lane; j < np; j += 32) {
      const float av = __bfloat162float(row[j]);
      if (!isfinite(av)) nf = 1;
      #pragma unroll
      for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, uc[(size_t)r * np + j], acc[r]);
    }
    double rE = 0.0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      float v = acc[r];
      #pragma unroll
      for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0) { if (!isfinite(v)) nf = 1; rE += (double)v * (double)v; }
    }
    if (lane == 0) eSum += rE;
  }
  __shared__ double smE[8];
  __shared__ int smNF[8];
  if (lane == 0) { smE[warp] = eSum; smNF[warp] = nf; }
  __syncthreads();
  if (tid == 0) {
    double tE = 0.0; int tNF = nfOut[c] ? 1 : 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tE += smE[w]; tNF |= smNF[w]; }
    eOut[c] = (tNF || !isfinite(tE)) ? -1.0f : (float)tE;
    nfOut[c] = (unsigned)tNF;
  }
}
#else
;
#endif

// Step 2 (incoming): v[c, r, is] = sum_j A[c, j, is*8] * u[c, r, j] (broadcast u across threads!)
__global__ void __launch_bounds__(256)
jlM0Step2InK(const __nv_bfloat16* __restrict__ A, const float* __restrict__ uIn,
             float* __restrict__ eOut, unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* ac = A + (size_t)c * cs;
  const float* uc = uIn + (size_t)c * 8u * (size_t)np;
  double eSum = 0.0;
  int nf = (tid == 0 && nfOut[c]) ? 1 : 0;
  for (int is = tid; is < ms; is += 256) {
    const int col = is * STRIDE;
    float acc[8] = {};
    for (int j = 0; j < np; ++j) {
      const float av = __bfloat162float(ac[(size_t)j * np + col]);
      if (!isfinite(av)) nf = 1;
      #pragma unroll
      for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, uc[(size_t)r * np + j], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (!isfinite(acc[r])) nf = 1;
      eSum += (double)acc[r] * (double)acc[r];
    }
  }
  __shared__ double smE[256];
  __shared__ int smNF[256];
  smE[tid] = eSum; smNF[tid] = nf;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) { smE[tid] += smE[tid + s]; smNF[tid] |= smNF[tid + s]; }
    __syncthreads();
  }
  if (tid == 0) {
    const double tE = smE[0];
    const int tNF = smNF[0] | (nfOut[c] ? 1 : 0);
    eOut[c] = (tNF || !isfinite(tE)) ? -1.0f : (float)tE;
    nfOut[c] = (unsigned)tNF;
  }
}
#else
;
#endif

// Step 3: Exact cumulative-energy marker <<<1, 128>>> (C <= 128).
// Also clears nfOut[tid] = 0 for the next call (zero per-call cudaMemsetAsync!).
__global__ void __launch_bounds__(128)
jlM0MarkCumK(const float* __restrict__ eIn, unsigned* __restrict__ nfInOut,
             uint8_t* __restrict__ deadOut, int C, float eps2)
#if LF_OWN(3)
{
  __shared__ float smE[128];
  __shared__ int smIdx[128];
  const int tid = (int)threadIdx.x;
  float ev = (tid < C) ? eIn[tid] : INFINITY;
  int bad = (tid < C) ? (nfInOut[tid] || !isfinite(ev) || ev < 0.f) : 0;
  if (tid < C) nfInOut[tid] = 0u;
  if (__syncthreads_or(bad)) {
    if (tid < C) deadOut[tid] = 0u;
    return;
  }
  smE[tid] = (tid < C) ? ev : INFINITY;
  smIdx[tid] = tid;
  __syncthreads();
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const bool asc = ((tid & k) == 0);
        const float a = smE[tid], b = smE[ixj];
        if ((asc && a > b) || (!asc && a < b)) {
          smE[tid] = b; smE[ixj] = a;
          const int ia = smIdx[tid], ib = smIdx[ixj];
          smIdx[tid] = ib; smIdx[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    double tot = 0.0;
    for (int i = 0; i < C; ++i) tot += (double)smE[i];
    if (!(tot > 0.0) || !isfinite(tot)) {
      for (int i = 0; i < C; ++i) deadOut[i] = 0u;
      return;
    }
    const double cap = (double)eps2 * tot;
    double run = 0.0;
    for (int i = 0; i < C; ++i) {
      if (run + (double)smE[i] <= cap && i + 1 < C) {
        run += (double)smE[i];
        deadOut[smIdx[i]] = 1u;
      } else {
        deadOut[smIdx[i]] = 0u;
      }
    }
  }
}
#else
;
#endif

// Returns pointer to dDead[C] inside ws (CUDA-Graph safe, zero host sync).
inline uint8_t* run(cudaStream_t stream, bool outgoing, int np, int C,
                    const __nv_bfloat16* a, const __nv_bfloat16* b,
                    unsigned char* ws) {
  if (C <= 0 || C > 128 || np <= 0) return nullptr;
#if LF_TRI_JLM0_GRAM > 0
  size_t off = 0;
  float* dE     = reinterpret_cast<float*>(ws + off);    off += align256((size_t)C * sizeof(float));
  unsigned* dNF = reinterpret_cast<unsigned*>(ws + off); off += align256((size_t)C * sizeof(unsigned));
  uint8_t* dDead = reinterpret_cast<uint8_t*>(ws + off);
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;
  const float eps = (float)LF_TRI_JLM0_EPS_MILLI * 0.001f;
  if (outgoing) gramEstK<LF_TRI_JLM0_GRAM, true><<<(unsigned)C, 256, 0, stream>>>(srcA, srcB, dE, dNF, np);
  else          gramEstK<LF_TRI_JLM0_GRAM, false><<<(unsigned)C, 256, 0, stream>>>(srcA, srcB, dE, dNF, np);
  jlM0MarkCumK<<<1, 128, 0, stream>>>(dE, dNF, dDead, C, eps * eps);
  return dDead;
#else
  const int ms = (np + STRIDE - 1) / STRIDE;
  size_t off = 0;
  float* dU     = reinterpret_cast<float*>(ws + off);    off += align256((size_t)C * 8u * (size_t)np * sizeof(float));
  float* dE     = reinterpret_cast<float*>(ws + off);    off += align256((size_t)C * sizeof(float));
  unsigned* dNF = reinterpret_cast<unsigned*>(ws + off); off += align256((size_t)C * sizeof(unsigned));
  uint8_t* dDead = reinterpret_cast<uint8_t*>(ws + off);
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;
  const float eps = (float)LF_TRI_JLM0_EPS_MILLI * 0.001f;
  cudaMemsetAsync(dNF, 0, (size_t)C * sizeof(unsigned), stream);
  if (outgoing) {
    jlM0Step1OutK<<<dim3((unsigned)((np + 255) / 256), (unsigned)C), 256, 0, stream>>>(srcB, dU, dNF, np, ms);
    jlM0Step2OutK<<<(unsigned)C, 256, 0, stream>>>(srcA, dU, dE, dNF, np, ms);
  } else {
    jlM0Step1InK<<<dim3((unsigned)((np + 7) / 8), (unsigned)C), 256, 0, stream>>>(srcB, dU, dNF, np, ms);
    jlM0Step2InK<<<(unsigned)C, 256, 0, stream>>>(srcA, dU, dE, dNF, np, ms);
  }
  jlM0MarkCumK<<<1, 128, 0, stream>>>(dE, dNF, dDead, C, eps * eps);
  return dDead;
#endif
}

}  // namespace tri_jlm0
#endif  // LF_TRI_JLM0

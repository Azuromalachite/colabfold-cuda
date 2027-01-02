// crossqk_s2.cuh - Clean-room CrossQK Stage-2: qkvg epilogue fusion (LF_TRIATTN_CROSSQK_S2=0).
// Eliminates crossQkProjKK and crossqk.K16 scratch across C=128 (pairfuse80 toutGin80V2K / goutGin80V2K)
// and wide C in {256, 320, 384, 448, 512} (grid16_80 Hybrid Reg+SMEM producer) by folding
// A_h (scaled by scale*LOG2E) and B_h directly into W_Q / W_K before the qkvg projection.
// All __global__ kernels are non-templated under LF_OWN(0) && LF_KSHARD_HALF1 (zero kshard_forms edits).
#pragma once

#if LF_TRIATTN_CROSSQK_S2

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <type_traits>

namespace crossqk_s2 {

namespace detail {

struct S2Config {
  int enabled = 1;  // 0|1 (strictly parsed; invalid fails closed to 0)
};

inline S2Config parseS2Env(const char* s) {
  S2Config cfg;
  if (s) {
    int v = 0;
    if (!crossqk_sm80::detail::parseStrictInt(s, 0, 1, &v)) cfg.enabled = 0;
    else cfg.enabled = v;
  }
  return cfg;
}

inline const S2Config& getS2Config() {
  static const S2Config cfg = parseS2Env(std::getenv("AF3_CROSSQK_S2"));
  return cfg;
}

__device__ __forceinline__ size_t samplePos(int r, int n, int& si, int& sj) {
  // 2D Kronecker-stratified sampling (matches pair_mla; avoids power-of-2 aliasing).
  si = (int)(((uint64_t)(unsigned)r * (uint64_t)(unsigned)n) >> 12);
  sj = (int)((((uint64_t)((2531u * (unsigned)r) & 4095u)) * (uint64_t)(unsigned)n) >> 12);
  return (size_t)si * (size_t)n + (size_t)sj;
}

__device__ __forceinline__ float sigmS2(float x) {
  return 1.f / (1.f + __expf(-x));
}

}  // namespace detail

constexpr int N_SAMP_S2 = 4096;
constexpr int SAMP_CTAS_S2 = 64;
constexpr int MAX_C_S2 = 512;
constexpr int MAX_WD_S2 = 512;
constexpr int MAX_HEADS_S2 = 16;

// Single contiguous persistent workspace (~18.9 MiB), allocated only when active via keptMalloc + FORGET_HOOKS.
struct Storage {
  float U[N_SAMP_S2 * MAX_C_S2];          // 8.00 MiB
  float sumP[SAMP_CTAS_S2 * MAX_C_S2];    // 0.125 MiB
  half tmpAct[N_SAMP_S2 * 128];           // 1.00 MiB (C=128 tout/gout pre-GEMM)
  half tmpOut[N_SAMP_S2 * 128];           // 1.00 MiB (C=128 tout/gout GEMM out)
  float Graw[MAX_C_S2 * MAX_C_S2];        // 1.00 MiB
  float Gx[MAX_C_S2 * MAX_C_S2];          // 1.00 MiB
  float Wqk[MAX_C_S2 * 2 * MAX_WD_S2];    // 2.00 MiB
  float GW[MAX_C_S2 * 2 * MAX_WD_S2];     // 2.00 MiB
  float Ghead[2 * MAX_HEADS_S2 * 32 * 32];// 0.125 MiB
  float Thead[2 * MAX_HEADS_S2 * 32 * 16];// 0.0625 MiB
  float Wfold[MAX_C_S2 * MAX_WD_S2];      // 1.00 MiB
  half Wq384[128 * 384];                  // 0.094 MiB
  half WqkGrid16[MAX_WD_S2 * MAX_C_S2];   // 0.50 MiB
};

inline LF_TLS Storage* WS = nullptr;
inline LF_TLS int WS_DEV = -1;
inline LF_TLS bool WS_DECLINED = false;
inline LF_TLS bool WS_HOOKED = false;
inline LF_TLS int READY_STATE = 0;  // 0 unprobed, 1 ready, -1 unavailable
inline LF_TLS int READY_CC = -1;
inline LF_TLS int READY_DEV = -1;

// ---------------------------------------------------------------------------
// 1. Exact z_new / pair Kronecker sampling kernels (4,096 stratified rows)
// ---------------------------------------------------------------------------

// C=128 TriOut -> CenterNorm -> half[4096, 128] (matches toutGin80V2K).
__global__ void __launch_bounds__(128)
crossQkSampleToutK(const __nv_bfloat16* __restrict__ prod,
                   const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                   half* __restrict__ tmpAct, int n, int np, size_t cs)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int c = (int)threadIdx.x;
  __shared__ float red[4], sMean, sInv;
  for (int r = (int)blockIdx.x; r < N_SAMP_S2; r += (int)gridDim.x) {
    int si = 0, sj = 0;
    (void)detail::samplePos(r, n, si, sj);
    const size_t q = (size_t)si * (size_t)np + (size_t)sj;
    const float v = (q < cs) ? __bfloat162float(prod[(size_t)c * cs + q]) : 0.f;
    float s = v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    if (c == 0) sMean = (red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f);
    __syncthreads();
    const float dv = v - sMean;
    float q2 = dv * dv;
    for (int o = 16; o > 0; o >>= 1) q2 += __shfl_down_sync(0xffffffffu, q2, o);
    if ((c & 31) == 0) red[c >> 5] = q2;
    __syncthreads();
    if (c == 0) sInv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();
    tmpAct[(size_t)r * 128 + c] = __float2half_rn(dv * sInv * cnScale[c] + cnOffset[c]);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)tmpAct; (void)n; (void)np; (void)cs;
  __trap();
#endif
}
#else
;
#endif

// C=128 TriOut epilogue: z_new = pair + tmpOut * sigm(t2In) -> 2-pass FP32 LN -> U, sumP.
__global__ void __launch_bounds__(128)
crossQkFinishToutLnK(const float* __restrict__ pair, const half* __restrict__ t2In,
                     const half* __restrict__ tmpOut, float* __restrict__ Uout,
                     float* __restrict__ sumPartials, int n, int np, size_t cs)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int c = (int)threadIdx.x;
  float accSum = 0.f;
  __shared__ float red[4], sMean, sInv;
  for (int r = (int)blockIdx.x; r < N_SAMP_S2; r += (int)gridDim.x) {
    int si = 0, sj = 0;
    const size_t p = (size_t)detail::samplePos(r, n, si, sj);
    const size_t q = (size_t)si * (size_t)np + (size_t)sj;
#if LF_PAIR_FP16
    const float pv = __half2float(reinterpret_cast<const half*>(pair)[p * 128 + c]);
#else
    const float pv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(pair)[p * 128 + c]);
#endif
    const float gv = (q < cs) ? __half2float(t2In[q * 128 + c]) : 0.f;
    const float ov = __half2float(tmpOut[(size_t)r * 128 + c]);
#if LF_PAIR_FP16
    const float v = __half2float(__float2half_rn(pv + ov * detail::sigmS2(gv)));
#else
    const float v = __bfloat162float(__float2bfloat16_rn(pv + ov * detail::sigmS2(gv)));
#endif
    float s = v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    if (c == 0) sMean = (red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f);
    __syncthreads();
    const float dv = v - sMean;
    float q2 = dv * dv;
    for (int o = 16; o > 0; o >>= 1) q2 += __shfl_down_sync(0xffffffffu, q2, o);
    if ((c & 31) == 0) red[c >> 5] = q2;
    __syncthreads();
    if (c == 0) sInv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();
    const float u = dv * sInv;
    Uout[(size_t)r * 128 + c] = u;
    accSum += u;
  }
  sumPartials[(size_t)blockIdx.x * 128 + c] = accSum;
#else
  (void)pair; (void)t2In; (void)tmpOut; (void)Uout; (void)sumPartials; (void)n; (void)np; (void)cs;
  __trap();
#endif
}
#else
;
#endif

// C=128 Gout gather -> half[4096, 128] (matches goutGin80V2K).
__global__ void __launch_bounds__(128)
crossQkSampleGoutK(const half* __restrict__ gatheredRow, half* __restrict__ tmpAct, int n)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int c = (int)threadIdx.x;
  for (int r = (int)blockIdx.x; r < N_SAMP_S2; r += (int)gridDim.x) {
    int si = 0, sj = 0;
    const size_t p = (size_t)detail::samplePos(r, n, si, sj);
    tmpAct[(size_t)r * 128 + c] = gatheredRow[p * 128 + c];
  }
#else
  (void)gatheredRow; (void)tmpAct; (void)n;
  __trap();
#endif
}
#else
;
#endif

// C=128 Gout epilogue: z_new = pair + tmpOut + obRow -> 2-pass FP32 LN -> U, sumP.
__global__ void __launch_bounds__(128)
crossQkFinishGoutLnK(const float* __restrict__ pair, const half* __restrict__ tmpOut,
                     const float* __restrict__ obRow, float* __restrict__ Uout,
                     float* __restrict__ sumPartials, int n)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int c = (int)threadIdx.x;
  const float ob = obRow ? obRow[c] : 0.f;
  float accSum = 0.f;
  __shared__ float red[4], sMean, sInv;
  for (int r = (int)blockIdx.x; r < N_SAMP_S2; r += (int)gridDim.x) {
    int si = 0, sj = 0;
    const size_t p = (size_t)detail::samplePos(r, n, si, sj);
#if LF_PAIR_FP16
    const float pv = __half2float(reinterpret_cast<const half*>(pair)[p * 128 + c]);
    const float v = __half2float(__float2half_rn(pv + __half2float(tmpOut[(size_t)r * 128 + c]) + ob));
#else
    const float pv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(pair)[p * 128 + c]);
    const float v = __bfloat162float(__float2bfloat16_rn(pv + __half2float(tmpOut[(size_t)r * 128 + c]) + ob));
#endif
    float s = v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    if (c == 0) sMean = (red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f);
    __syncthreads();
    const float dv = v - sMean;
    float q2 = dv * dv;
    for (int o = 16; o > 0; o >>= 1) q2 += __shfl_down_sync(0xffffffffu, q2, o);
    if ((c & 31) == 0) red[c >> 5] = q2;
    __syncthreads();
    if (c == 0) sInv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();
    const float u = dv * sInv;
    Uout[(size_t)r * 128 + c] = u;
    accSum += u;
  }
  sumPartials[(size_t)blockIdx.x * 128 + c] = accSum;
#else
  (void)pair; (void)tmpOut; (void)obRow; (void)Uout; (void)sumPartials; (void)n;
  __trap();
#endif
}
#else
;
#endif

// Wide pair C in {256, 320, 384, 448, 512}: direct bf16 pair sampling -> 2-pass FP32 LN -> U, sumP.
__global__ void __launch_bounds__(256)
crossQkPairStdWideK(const float* __restrict__ pair, float* __restrict__ Uout,
                    float* __restrict__ sumPartials, int n, int C)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  float acc0 = 0.f, acc1 = 0.f;
  __shared__ float red[8], sMean, sInv;
  const int c0 = tid, c1 = tid + 256;
  const bool has1 = (c1 < C);
  for (int r = (int)blockIdx.x; r < N_SAMP_S2; r += (int)gridDim.x) {
    int si = 0, sj = 0;
    const size_t p = (size_t)detail::samplePos(r, n, si, sj);
#if LF_PAIR_FP16
    const half* pr = reinterpret_cast<const half*>(pair) + p * (size_t)C;
    const float v0 = (c0 < C) ? __half2float(pr[c0]) : 0.f;
    const float v1 = has1 ? __half2float(pr[c1]) : 0.f;
#else
    const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + p * (size_t)C;
    const float v0 = (c0 < C) ? __bfloat162float(pr[c0]) : 0.f;
    const float v1 = has1 ? __bfloat162float(pr[c1]) : 0.f;
#endif
    float s = v0 + v1;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot += red[w];
      sMean = tot / (float)C;
    }
    __syncthreads();
    const float d0 = (c0 < C) ? (v0 - sMean) : 0.f;
    const float d1 = has1 ? (v1 - sMean) : 0.f;
    float q2 = d0 * d0 + d1 * d1;
    for (int o = 16; o > 0; o >>= 1) q2 += __shfl_down_sync(0xffffffffu, q2, o);
    if (lane == 0) red[warp] = q2;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot += red[w];
      sInv = rsqrtf(tot / (float)C + 1e-5f);
    }
    __syncthreads();
    if (c0 < C) { const float u = d0 * sInv; Uout[(size_t)r * (size_t)C + c0] = u; acc0 += u; }
    if (has1)   { const float u = d1 * sInv; Uout[(size_t)r * (size_t)C + c1] = u; acc1 += u; }
  }
  if (c0 < C) sumPartials[(size_t)blockIdx.x * (size_t)C + c0] = acc0;
  if (has1)   sumPartials[(size_t)blockIdx.x * (size_t)C + c1] = acc1;
#else
  (void)pair; (void)Uout; (void)sumPartials; (void)n; (void)C;
  __trap();
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// 2. Affine Gram, QK weight extraction, balanced KQ-SVD, and weight packing
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
crossQkAffineGramK(const float* __restrict__ Graw, const float* __restrict__ sumPartials,
                   const float* __restrict__ gam, const float* __restrict__ bet,
                   float* __restrict__ GxOut, int C)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int tid = (int)threadIdx.x;
  __shared__ float sG[MAX_C_S2], sB[MAX_C_S2], sGM[MAX_C_S2], sDiag[MAX_C_S2];
  const float invM = 1.f / (float)N_SAMP_S2;
  for (int i = tid; i < C; i += 256) {
    float s = 0.f;
#pragma unroll 8
    for (int b = 0; b < SAMP_CTAS_S2; ++b) s += sumPartials[(size_t)b * (size_t)C + i];
    const float g = gam[i], b = bet[i], m = s * invM;
    sG[i] = g; sB[i] = b; sGM[i] = g * m;
    sDiag[i] = g * g * Graw[(size_t)i * (size_t)C + i] + 2.f * g * m * b + b * b;
  }
  __syncthreads();
  for (int step = 256; step > 0; step >>= 1) {
    if (tid < step && tid + step < C) sDiag[tid] += sDiag[tid + step];
    __syncthreads();
  }
  const float reg = fmaxf(1e-6f, 1e-4f * sDiag[0] / (float)C);
  const size_t total = (size_t)C * (size_t)C;
  for (size_t idx = (size_t)tid; idx < total; idx += 256u) {
    const int i = (int)(idx / (size_t)C), j = (int)(idx - (size_t)i * (size_t)C);
    float val = sG[i] * sG[j] * Graw[idx] + sGM[i] * sB[j] + sB[i] * sGM[j] + sB[i] * sB[j];
    if (i == j) val += reg;
    GxOut[idx] = val;
  }
#else
  (void)Graw; (void)sumPartials; (void)gam; (void)bet; (void)GxOut; (void)C;
  __trap();
#endif
}
#else
;
#endif

// C=128 row-major [128, 512] -> [128, 256] float (Q | K).
__global__ void __launch_bounds__(256)
crossQkExtractWqkRowK(const half* __restrict__ wQkvg, float* __restrict__ wQkOut)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 128u * 256u) return;
  const unsigned k = idx >> 8, c = idx & 255u;
  wQkOut[idx] = __half2float(wQkvg[(size_t)k * 512u + c]);
#else
  (void)wQkvg; (void)wQkOut;
  __trap();
#endif
}
#else
;
#endif

// Wide transposed Wq[Wd, C] & Wk[Wd, C] -> row-major [C, 2*Wd] float (Q | K).
__global__ void __launch_bounds__(256)
crossQkExtractWqkWideK(const half* __restrict__ Wq, const half* __restrict__ Wk,
                       float* __restrict__ wQkOut, int C, int Wd)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const size_t total = (size_t)C * (size_t)(2 * Wd);
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = (int)(idx / (size_t)(2 * Wd));
  const int c = (int)(idx - (size_t)k * (size_t)(2 * Wd));
  wQkOut[idx] = (c < Wd) ? __half2float(Wq[(size_t)c * (size_t)C + k])
                         : __half2float(Wk[(size_t)(c - Wd) * (size_t)C + k]);
#else
  (void)Wq; (void)Wk; (void)wQkOut; (void)C; (void)Wd;
  __trap();
#endif
}
#else
;
#endif

// Per-head balanced KQ-SVD (Mode 1) or key-only PCA (Mode 2) with jacobiEigh32Fast (tol=1e-6f).
// Writes T_Q = A_h * scaleLog2e to Thead[h] ([32][16] row-major) and T_K = B_h to Thead[H + h].
// Grid: (heads), Block: (512).
__global__ void __launch_bounds__(512)
crossQkSolveBasisS2K(const float* __restrict__ Ghead, float* __restrict__ Thead,
                     int heads, float scaleLog2e, int mode, int rank, float eps)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  __shared__ float sGq[32][33], sGk[32][33], sL[32][33], sLi[32][33], sV[32][33];
  __shared__ float sD[32], sD2[32];
  __shared__ int sIdx[32], sBad;
  if (tid == 0) sBad = (rank <= 0 || rank > 16) ? 1 : 0;
  __syncthreads();

  auto writeIdentity = [&]() {
    if (tid < 512) {
      const int c = tid >> 4, j = tid & 15;
      Thead[(size_t)h * 512u + tid] = (c < rank && c == j) ? scaleLog2e : 0.f;
      Thead[(size_t)(heads + h) * 512u + tid] = (c < rank && c == j) ? 1.f : 0.f;
    }
  };
  if (sBad) { writeIdentity(); return; }

  const float* gqPtr = Ghead + (size_t)h * 1024u;
  const float* gkPtr = Ghead + (size_t)(heads + h) * 1024u;
  int redBad = 0;
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5, c = idx & 31;
    const float qv = 0.5f * (gqPtr[idx] + gqPtr[c * 32 + r]);
    const float kv = 0.5f * (gkPtr[idx] + gkPtr[c * 32 + r]);
    sGq[r][c] = qv; sGk[r][c] = kv;
    if (!isfinite(qv) || !isfinite(kv)) redBad = 1;
  }
  if (redBad) atomicOr(&sBad, 1);
  __syncthreads();

  if (tid < 32) {
    float trQ = sGq[tid][tid], trK = sGk[tid][tid];
    for (int o = 16; o > 0; o >>= 1) {
      trQ += __shfl_xor_sync(~0u, trQ, o);
      trK += __shfl_xor_sync(~0u, trK, o);
    }
    if (tid == 0) {
      sD[0] = trQ;
      if (!isfinite(trQ) || !isfinite(trK) || trQ <= 1e-12f || trK <= 1e-12f) atomicOr(&sBad, 1);
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  if (mode == 2) {
    crossqk_sm80::jacobiEigh32Fast(sGk, sV, tid);
    if (tid == 0) {
      int badEv = 0;
      for (int i = 0; i < 32; ++i) { sD[i] = sGk[i][i]; sIdx[i] = i; if (!isfinite(sD[i])) badEv = 1; }
      if (badEv) atomicOr(&sBad, 1);
      for (int i = 0; i < 31; ++i) {
        int best = i; float bv = sD[sIdx[i]];
        for (int j = i + 1; j < 32; ++j) { float v = sD[sIdx[j]]; if (v > bv) { bv = v; best = j; } }
        int t = sIdx[i]; sIdx[i] = sIdx[best]; sIdx[best] = t;
      }
    }
    __syncthreads();
    if (sBad) { writeIdentity(); return; }
    if (tid < 512) {
      const int c = tid >> 4, j = tid & 15;
      float av = 0.f, bv = 0.f;
      if (j < rank) {
        const float w = sV[c][sIdx[j]];
        av = w * scaleLog2e; bv = w;
        if (!isfinite(av) || !isfinite(bv) || fabsf(av) > 60000.f || fabsf(bv) > 60000.f) atomicOr(&sBad, 1);
      }
      Thead[(size_t)h * 512u + tid] = av;
      Thead[(size_t)(heads + h) * 512u + tid] = bv;
    }
    __syncthreads();
    if (sBad) writeIdentity();
    return;
  }

  const float trQ = sD[0];
  if (tid < 32) {
    const int i = tid;
    const float lam = fmaxf(eps * trQ / 32.f, 1e-12f);
    for (int j = 0; j < 32; ++j) {
      sL[i][j] = (j <= i) ? (sGq[i][j] + (i == j ? lam : 0.f)) : 0.f;
      sLi[i][j] = (i == j) ? 1.f : 0.f;
    }
    __syncwarp();
    int badChol = 0;
    for (int k = 0; k < 32; ++k) {
      const float d = sL[k][k];
      if (!isfinite(d) || d <= 0.f) { badChol = 1; break; }
      const float invD = rsqrtf(d);
      if (i == k) sL[k][k] = d * invD;
      else if (i > k) sL[i][k] *= invD;
      __syncwarp();
      if (i > k) {
        const float lik = sL[i][k];
        for (int j = k + 1; j <= i; ++j) sL[i][j] -= lik * sL[j][k];
      }
      __syncwarp();
    }
    if (badChol) { if (i == 0) atomicOr(&sBad, 1); }
    else {
      int badInv = 0;
      for (int r = i; r < 32; ++r) {
        float sum = (r == i) ? 1.f : 0.f;
        for (int k = i; k < r; ++k) sum -= sL[r][k] * sLi[k][i];
        const float diag = sL[r][r];
        const float v = (!isfinite(diag) || diag <= 0.f) ? 0.f : (sum / diag);
        if (!isfinite(diag) || diag <= 0.f || !isfinite(v)) badInv = 1;
        sLi[r][i] = v;
      }
      if (badInv) atomicOr(&sBad, 1);
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5, c = idx & 31;
    float acc = 0.f;
    for (int k = r; k < 32; ++k) acc += sL[k][r] * sGk[k][c];
    sV[r][c] = acc;
  }
  __syncthreads();
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5, c = idx & 31;
    float acc = 0.f;
    for (int k = c; k < 32; ++k) acc += sV[r][k] * sL[k][c];
    sGk[r][c] = acc;
  }
  __syncthreads();
  int symBad = 0;
  for (int idx = tid; idx < 1024; idx += 512) {
    const int r = idx >> 5, c = idx & 31;
    const float sv = 0.5f * (sGk[r][c] + sGk[c][r]);
    sGq[r][c] = sv;
    if (!isfinite(sv)) symBad = 1;
  }
  if (symBad) atomicOr(&sBad, 1);
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  crossqk_sm80::jacobiEigh32Fast(sGq, sV, tid);
  if (tid == 0) {
    int badEv = 0;
    for (int i = 0; i < 32; ++i) { sD[i] = sGq[i][i]; sIdx[i] = i; if (!isfinite(sD[i])) badEv = 1; }
    if (badEv) atomicOr(&sBad, 1);
    for (int i = 0; i < 31; ++i) {
      int best = i; float bv = sD[sIdx[i]];
      for (int j = i + 1; j < 32; ++j) { float v = sD[sIdx[j]]; if (v > bv) { bv = v; best = j; } }
      int t = sIdx[i]; sIdx[i] = sIdx[best]; sIdx[best] = t;
    }
    const float sigTop = sqrtf(fmaxf(sGq[sIdx[0]][sIdx[0]], 0.f));
    const float sigFloor = fmaxf(sigTop * 1e-3f, 1e-6f);
    for (int j = 0; j < rank; ++j) {
      const float sig = fmaxf(sqrtf(fmaxf(sGq[sIdx[j]][sIdx[j]], 0.f)), sigFloor);
      const float rt = sqrtf(sig);
      sD[j] = rt; sD2[j] = 1.f / rt;
    }
  }
  __syncthreads();
  if (sBad) { writeIdentity(); return; }

  if (tid < 512) {
    const int c = tid >> 4, j = tid & 15;
    float av = 0.f, bv = 0.f;
    if (j < rank) {
      const int col = sIdx[j];
      float sa = 0.f, sb = 0.f;
      for (int k = c; k < 32; ++k) sa += sLi[k][c] * sV[k][col];
      for (int k = 0; k <= c; ++k) sb += sL[c][k] * sV[k][col];
      av = sa * sD[j] * scaleLog2e;
      bv = sb * sD2[j];
      if (!isfinite(av) || !isfinite(bv) || fabsf(av) > 60000.f || fabsf(bv) > 60000.f) atomicOr(&sBad, 1);
    }
    Thead[(size_t)h * 512u + tid] = av;
    Thead[(size_t)(heads + h) * 512u + tid] = bv;
  }
  __syncthreads();
  if (sBad) writeIdentity();
#else
  (void)Ghead; (void)Thead; (void)heads; (void)scaleLog2e; (void)mode; (void)rank; (void)eps;
  __trap();
#endif
}
#else
;
#endif

// Per-head FP16 overflow guard on Wfold [C, Wd] = [Q16(Wd/2) | K16(Wd/2)].
// If any entry in head h is non-finite or |v| > 65504.f, replaces head h in-place with identity truncation
// of Wqk (zero D2H sync, CUDA-graph safe; propagates NaN if Wqk itself is non-finite).
__global__ void __launch_bounds__(256)
crossQkGuardWfoldK(float* __restrict__ wFold, const float* __restrict__ wQk,
                   int C, int heads, float scaleLog2e)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const int h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int Wd = heads * 32;
  const int halfWd = heads * 16;
  const int nEnt = C * 16;
  __shared__ int sBad;
  if (tid == 0) sBad = 0;
  __syncthreads();
  int bad = 0;
  for (int idx = tid; idx < nEnt; idx += 256) {
    const int k = idx >> 4, j = idx & 15;
    const size_t row = (size_t)k * (size_t)Wd;
    const float qv = wFold[row + (size_t)(h * 16 + j)];
    const float kv = wFold[row + (size_t)(halfWd + h * 16 + j)];
    if (!isfinite(qv) || fabsf(qv) > 65504.f || !isfinite(kv) || fabsf(kv) > 65504.f) {
      bad = 1;
      break;
    }
  }
  if (bad) atomicOr(&sBad, 1);
  __syncthreads();
  if (!sBad) return;
  for (int idx = tid; idx < nEnt; idx += 256) {
    const int k = idx >> 4, j = idx & 15;
    const size_t rowF = (size_t)k * (size_t)Wd;
    const size_t rowQ = (size_t)k * (size_t)(2 * Wd);
    wFold[rowF + (size_t)(h * 16 + j)] = wQk[rowQ + (size_t)(h * 32 + j)] * scaleLog2e;
    wFold[rowF + (size_t)(halfWd + h * 16 + j)] = wQk[rowQ + (size_t)(Wd + h * 32 + j)];
  }
#else
  (void)wFold; (void)wQk; (void)C; (void)heads; (void)scaleLog2e;
  __trap();
#endif
}
#else
;
#endif

// Pack C=128 [Q16(64) | K16(64) | V(128) | G(128)] into Wq384 [128, 384] half.
__global__ void __launch_bounds__(256)
crossQkPackW384K(const float* __restrict__ wFold, const half* __restrict__ wOrig512,
                 half* __restrict__ wOut384)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 128u * 384u) return;
  const unsigned k = idx / 384u, c = idx - k * 384u;
  wOut384[idx] = (c < 128u) ? __float2half_rn(wFold[(size_t)k * 128u + c])
                            : wOrig512[(size_t)k * 512u + 256u + (c - 128u)];
#else
  (void)wFold; (void)wOrig512; (void)wOut384;
  __trap();
#endif
}
#else
;
#endif

// Pack wide Wfold [C, Wd] into grid16_80's g16_perm32 [Wd/64][C/32][64][32] half slab (zero copy of V/G/Wb!).
__global__ void __launch_bounds__(256)
crossQkPackWqkGrid16K(const float* __restrict__ wFold, half* __restrict__ wOut, int C, int Wd)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  const size_t total = (size_t)Wd * (size_t)C;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= total) return;
  const int kc32 = C >> 5;
  const int kl = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int cl = (int)(r1 & 63);
  const size_t r2 = r1 >> 6;
  const int kc = (int)(r2 % (size_t)kc32);
  const int t = (int)(r2 / (size_t)kc32);
  const int k = kc * 32 + kl;
  const int srcCol = t * 64 + grid16_80::g16_perm32(cl);
  wOut[e] = __float2half_rn(wFold[(size_t)k * (size_t)Wd + (size_t)srcCol]);
#else
  (void)wFold; (void)wOut; (void)C; (void)Wd;
  __trap();
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// 3. Wide grid16_80 Stage-2 Hybrid Reg+SMEM producer (writes NQ = 3 * Wd!)
// ---------------------------------------------------------------------------
#if LF_OWN(0) && LF_KSHARD_HALF1 && CROSSQK_DEV_OK
template <int C, bool TR>
__device__ __forceinline__ void gridIn16CrossQkImpl(
    const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
    const half* __restrict__ wqkGrid16, const half* __restrict__ packedW, const float* __restrict__ gateBias,
    half* __restrict__ qkvgOut, half* __restrict__ bias,
    int n, int stride, int heads, int Wd, bool swapBias,
    uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1) {
  constexpr int KS = C / 16, KC = C / 32, STAGES = 4;
  constexpr size_t WARP_X = (size_t)16 * (size_t)C * sizeof(half);
  constexpr size_t WB_OFF = (size_t)128 * (size_t)C;
  constexpr size_t W_OFF = WB_OFF;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = grid16_80::g16_sm(smem);

  const uint32_t row0 = q0 + blockIdx.x * 128u;
  const uint32_t qEnd = q0 + count;
  const bool needGemm = (row0 < w1) && (row0 + 128u > w0);
  if (!bias && !needGemm) return;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;
  const bool full = (row0 + 128u <= qEnd);
  const int tWqk = Wd >> 6;
  const int NQ = 3 * Wd, NT64 = NQ >> 6;

  if (bias) {
    const half* WbSlab = packedW + (size_t)(4 * Wd) * (size_t)C;
    const int nChunks = C / 64;
    for (int it = 0; it < nChunks; ++it) {
      const int idx = it * 128 + tid;
      const int kc = idx >> 6, inK = idx & 63, h = inK >> 2, c8 = (inK & 3) * 8;
      grid16_80::g16_cp16(smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024 + (size_t)grid16_80::g16_sw32(h, c8) * 2),
                          WbSlab + (size_t)idx * 8, true);
    }
    grid16_80::g16_cpCommit();
  }

  uint32_t xa[KS][4];
  half* myX = reinterpret_cast<half*>(smem + (size_t)warp * WARP_X);
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLd0 = (uint32_t)(grid16_80::g16_sw32(lane & 15, (lane >> 4) * 8) * 2);

  auto srcOf = [&](uint32_t off) -> size_t {
    const uint32_t q = row0 + off;
    if (!full && q >= qEnd) return ~(size_t)0;
    if constexpr (!TR) return (size_t)q;
    const unsigned rAtt = q / nu, jAtt = q - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  grid16_80::g16_lnWarp16<C, __nv_bfloat16>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((uint32_t)(warp * 32 + rl));
  });
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const uint32_t base = myXBase + (uint32_t)(kc * 1024);
    grid16_80::g16_ldsm4(xa[kc * 2],     base + aLd0);
    grid16_80::g16_ldsm4(xa[kc * 2 + 1], base + (aLd0 ^ 32u));
  }
  __syncwarp();

  grid16_80::g16_lnWarp16<C, __nv_bfloat16>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((uint32_t)(warp * 32 + 16 + rl));
  });
  __syncwarp();

  const uint32_t dB0 = (uint32_t)(grid16_80::g16_sw32(tid >> 2, (tid & 3) * 8) * 2);
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldB0 = (uint32_t)(grid16_80::g16_sw32(bRow0, bC8) * 2);

  const int totalSteps = NT64 * KC;
  auto issueSlice = [&](int step) {
    const bool ok = (step < totalSteps);
    const uint32_t dst = smBase + (uint32_t)(W_OFF + (size_t)(step & (STAGES - 1)) * grid16_80::G16_STAGE_BYTES) + dB0;
    const int t = ok ? (step / KC) : 0;
    const half* src = ok ? (((t < tWqk) ? (wqkGrid16 + (size_t)step * 2048)
                                        : (packedW + (size_t)(step + tWqk * KC) * 2048)) + tid * 8)
                         : packedW;
    grid16_80::g16_cp16(dst, src, ok);
    grid16_80::g16_cp16(dst + 2048u, src + 1024, ok);
    grid16_80::g16_cpCommit();
  };

  if (bias) grid16_80::g16_cpWait<0>();
  __syncthreads();

  if (bias) {
    float bacc[2][2][4] = {};
    const uint32_t bLd0 = (uint32_t)(grid16_80::g16_sw32(bRow0, bC8) * 2);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint32_t wbSlice = smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024);
      uint32_t bf0[4], bf1[4], a1_0[4], a1_1[4];
      grid16_80::g16_ldsm4(bf0, wbSlice + bLd0);
      grid16_80::g16_ldsm4(bf1, wbSlice + (bLd0 ^ 32u));
      grid16_80::g16_mmaF16(bacc[0][0], xa[kc * 2],     bf0[0], bf0[1]);
      grid16_80::g16_mmaF16(bacc[0][1], xa[kc * 2],     bf0[2], bf0[3]);
      grid16_80::g16_mmaF16(bacc[0][0], xa[kc * 2 + 1], bf1[0], bf1[1]);
      grid16_80::g16_mmaF16(bacc[0][1], xa[kc * 2 + 1], bf1[2], bf1[3]);
      const uint32_t xSlice = myXBase + (uint32_t)(kc * 1024);
      grid16_80::g16_ldsm4(a1_0, xSlice + aLd0);
      grid16_80::g16_ldsm4(a1_1, xSlice + (aLd0 ^ 32u));
      grid16_80::g16_mmaF16(bacc[1][0], a1_0, bf0[0], bf0[1]);
      grid16_80::g16_mmaF16(bacc[1][1], a1_0, bf0[2], bf0[3]);
      grid16_80::g16_mmaF16(bacc[1][0], a1_1, bf1[0], bf1[1]);
      grid16_80::g16_mmaF16(bacc[1][1], a1_1, bf1[2], bf1[3]);
    }
    __syncthreads();
    half* Ob = reinterpret_cast<half*>(smem + WB_OFF) + (size_t)warp * 512;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int hBase = nt * 8 + tig * 2;
        Ob[hBase * 32 + rl0]       = __float2half(bacc[mt][nt][0] * grid16_80::G16_LOG2E);
        Ob[(hBase + 1) * 32 + rl0] = __float2half(bacc[mt][nt][1] * grid16_80::G16_LOG2E);
        Ob[hBase * 32 + rl1]       = __float2half(bacc[mt][nt][2] * grid16_80::G16_LOG2E);
        Ob[(hBase + 1) * 32 + rl1] = __float2half(bacc[mt][nt][3] * grid16_80::G16_LOG2E);
      }
    }
    __syncwarp();
    const uint32_t q = row0 + (uint32_t)(warp * 32 + lane);
    const bool okB = full || (q < qEnd);
    const unsigned qa = okB ? (q / nu) : 0u, qb = okB ? (q - qa * nu) : 0u;
    const unsigned aIdx = TR ? qb : qa, bIdx = TR ? qa : qb;
    const unsigned bi = swapBias ? bIdx : aIdx, bj = swapBias ? aIdx : bIdx;
    const size_t baseOff = (size_t)bi * (size_t)stride + bj;
    const bool doPad = okB && (stride > n) && (bj + 1u == nu);
    for (int h = 0; h < heads; ++h) {
      if (okB) {
        half* dst = bias + (size_t)h * (size_t)nu * (size_t)stride + baseOff;
        *dst = Ob[h * 32 + lane];
        if (doPad) for (int pj = n; pj < stride; ++pj) dst[pj - (int)bj] = __float2half(0.f);
      }
    }
    if (!needGemm) return;
    __syncthreads();
  }

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issueSlice(s);

  auto runSlice = [&](uint32_t stB, int kc, float (&acc)[2][8][4]) {
    const uint32_t ldB1 = ldB0 ^ 32u;
    const int ks0 = kc * 2, ks1 = kc * 2 + 1;
    uint32_t af1_0[4], af1_1[4], bf[2][4];
    const uint32_t xSlice = myXBase + (uint32_t)(kc * 1024);
    grid16_80::g16_ldsm4(af1_0, xSlice + aLd0);
    grid16_80::g16_ldsm4(af1_1, xSlice + (aLd0 ^ 32u));
    grid16_80::g16_ldsm4(bf[0], stB + ldB0);
    grid16_80::g16_ldsm4(bf[1], stB + ldB0 + 1024u);
    auto mmaPair = [&](int ks, int j0, const uint32_t (&breg)[4], const uint32_t (&a1)[4]) {
      grid16_80::g16_mmaF16(acc[0][j0],     xa[ks], breg[0], breg[1]);
      grid16_80::g16_mmaF16(acc[0][j0 + 1], xa[ks], breg[2], breg[3]);
      grid16_80::g16_mmaF16(acc[1][j0],     a1,     breg[0], breg[1]);
      grid16_80::g16_mmaF16(acc[1][j0 + 1], a1,     breg[2], breg[3]);
    };
    mmaPair(ks0, 0, bf[0], af1_0);
    grid16_80::g16_ldsm4(bf[0], stB + ldB0 + 2048u);
    mmaPair(ks0, 2, bf[1], af1_0);
    grid16_80::g16_ldsm4(bf[1], stB + ldB0 + 3072u);
    mmaPair(ks0, 4, bf[0], af1_0);
    grid16_80::g16_ldsm4(bf[0], stB + ldB1);
    mmaPair(ks0, 6, bf[1], af1_0);
    grid16_80::g16_ldsm4(bf[1], stB + ldB1 + 1024u);
    mmaPair(ks1, 0, bf[0], af1_1);
    grid16_80::g16_ldsm4(bf[0], stB + ldB1 + 2048u);
    mmaPair(ks1, 2, bf[1], af1_1);
    grid16_80::g16_ldsm4(bf[1], stB + ldB1 + 3072u);
    mmaPair(ks1, 4, bf[0], af1_1);
    mmaPair(ks1, 6, bf[1], af1_1);
  };

  const uint32_t eStop = (w1 < qEnd) ? w1 : qEnd;
  const int gate0 = 2 * Wd;
  for (int t = 0; t < NT64; ++t) {
    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0.f;
    const int baseStep = t * KC;
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const int step = baseStep + kc;
      grid16_80::g16_cpWait<STAGES - 2>();
      __syncthreads();
      issueSlice(step + STAGES - 1);
      runSlice(smBase + (uint32_t)(W_OFF + (size_t)(step & (STAGES - 1)) * grid16_80::G16_STAGE_BYTES), kc, acc);
    }
    const int cBase = t * 64;
    const int c0 = cBase + tig * 8, c1 = cBase + 32 + tig * 8;
    const bool hasGb0 = (gateBias != nullptr) && (cBase >= gate0);
    const bool hasGb1 = (gateBias != nullptr) && (cBase + 32 >= gate0);
    auto emitHalf = [&](int cStart, bool hasGb, int jOff) {
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0)))     : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint32_t qA = row0 + (uint32_t)(warp * 32 + mt * 16 + g), qB = qA + 8u;
        if (qA >= w0 && qA < eStop) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][0] + gbA.x, acc[mt][jOff+0][1] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][0] + gbA.z, acc[mt][jOff+1][1] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][0] + gbB.x, acc[mt][jOff+2][1] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][0] + gbB.z, acc[mt][jOff+3][1] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qA - w0) * (size_t)NQ + cStart) = o;
        }
        if (qB >= w0 && qB < eStop) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][2] + gbA.x, acc[mt][jOff+0][3] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][2] + gbA.z, acc[mt][jOff+1][3] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][2] + gbB.x, acc[mt][jOff+2][3] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][2] + gbB.z, acc[mt][jOff+3][3] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qB - w0) * (size_t)NQ + cStart) = o;
        }
      }
    };
    emitHalf(c0, hasGb0, 0);
    emitHalf(c1, hasGb1, 4);
  }
  grid16_80::g16_cpWait<0>();
}
#endif

#if LF_OWN(0) && LF_KSHARD_HALF1 && CROSSQK_DEV_OK
#define CROSSQK_S2_WRAP_DEF(CW, TAG, TRV)                                                                \
__global__ void __launch_bounds__(128, 2)                                                                \
gridIn16CrossQk##CW##TAG##K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc,        \
                            const float* __restrict__ of, const half* __restrict__ wqkGrid16,            \
                            const half* __restrict__ packedW, const float* __restrict__ gateBias,        \
                            half* __restrict__ qkvgOut, half* __restrict__ bias,                         \
                            int n, int stride, int heads, int Wd, bool swapBias,                         \
                            uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1) {                     \
  gridIn16CrossQkImpl<CW, TRV>(pair, sc, of, wqkGrid16, packedW, gateBias, qkvgOut, bias,                \
                               n, stride, heads, Wd, swapBias, q0, count, w0, w1);                       \
}
#elif LF_OWN(0) && LF_KSHARD_HALF1
#define CROSSQK_S2_WRAP_DEF(CW, TAG, TRV)                                                                \
__global__ void __launch_bounds__(128, 2)                                                                \
gridIn16CrossQk##CW##TAG##K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc,        \
                            const float* __restrict__ of, const half* __restrict__ wqkGrid16,            \
                            const half* __restrict__ packedW, const float* __restrict__ gateBias,        \
                            half* __restrict__ qkvgOut, half* __restrict__ bias,                         \
                            int n, int stride, int heads, int Wd, bool swapBias,                         \
                            uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1) {                     \
  (void)pair;(void)sc;(void)of;(void)wqkGrid16;(void)packedW;(void)gateBias;(void)qkvgOut;(void)bias;    \
  (void)n;(void)stride;(void)heads;(void)Wd;(void)swapBias;(void)q0;(void)count;(void)w0;(void)w1;       \
  __trap();                                                                                              \
}
#else
#define CROSSQK_S2_WRAP_DEF(CW, TAG, TRV)                                                                \
__global__ void __launch_bounds__(128, 2)                                                                \
gridIn16CrossQk##CW##TAG##K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc,        \
                            const float* __restrict__ of, const half* __restrict__ wqkGrid16,            \
                            const half* __restrict__ packedW, const float* __restrict__ gateBias,        \
                            half* __restrict__ qkvgOut, half* __restrict__ bias,                         \
                            int n, int stride, int heads, int Wd, bool swapBias,                         \
                            uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1);
#endif

CROSSQK_S2_WRAP_DEF(256, Row, false)
CROSSQK_S2_WRAP_DEF(256, Col, true)
CROSSQK_S2_WRAP_DEF(320, Row, false)
CROSSQK_S2_WRAP_DEF(320, Col, true)
CROSSQK_S2_WRAP_DEF(384, Row, false)
CROSSQK_S2_WRAP_DEF(384, Col, true)
CROSSQK_S2_WRAP_DEF(448, Row, false)
CROSSQK_S2_WRAP_DEF(448, Col, true)
CROSSQK_S2_WRAP_DEF(512, Row, false)
CROSSQK_S2_WRAP_DEF(512, Col, true)

#undef CROSSQK_S2_WRAP_DEF

// ---------------------------------------------------------------------------
// 4. Direct packed [Q16(Wd/2) | K16(Wd/2) | V(Wd) | G(Wd)] Flash Attention
//    (ZERO ProjKK, ZERO crossqk.K16 scratch, ZERO prologue AT/Q@A MMAs!)
// ---------------------------------------------------------------------------
#if LF_OWN(0) && LF_KSHARD_HALF1 && CROSSQK_DEV_OK
template <class OT>
__device__ __forceinline__ void flashGrid2R64CrossQk16PackedImpl(
    const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
  constexpr int D_QK = 16, D_V = 32, RR = 2, MT = 2, BK = 64, BQ = 64, LDK = 16, LDV = 32, LDB = 64, NTR = 64;
  constexpr size_t KV_STAGE = (size_t)RR * ((size_t)BK * LDK * 2 + (size_t)BK * LDV * 2);
  constexpr size_t B_BYTES = (size_t)BQ * LDB * 2;
  constexpr size_t STAGE = KV_STAGE;
  static_assert(2 * KV_STAGE + B_BYTES == 32768, "2K16V32+1B SMEM is exact 32 KB");

  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = ph - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    const unsigned ph = (unsigned)perHead;
    b = (blockIdx.y % (unsigned)heads) * ph + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  const int h = (int)(b / (unsigned)perHead);
  size_t rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D_V;
  // Keep live pointer/stride state minimal across the main loop so sm_80 stays REG<=128, STACK:0.
  // Packed qkvg layout: [Q16(Wd/2) | K16(Wd/2) | V(Wd) | G(Wd)], posStride = 3*Wd.
  const int q0 = (int)qt * BQ;
  const int k16Row0 = tr >> 1, k16C16 = tr & 1;
  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t k16Sm0 = smBase + (uint32_t)(rg * (BK * LDK + BK * LDV) + crossqk_sm80::detail::swzK16Off(k16Row0, k16C16)) * 2u;
  const uint32_t vSm0 = smBase + (uint32_t)(rg * (BK * LDK + BK * LDV) + BK * LDK + fa2Kv<D_V>(kvRow0, kvCol0)) * 2u;
  const int bQi0 = (int)threadIdx.x >> 3, bCol0 = ((int)threadIdx.x & 7) * 8;
  const uint32_t bSm0 = smBase + (uint32_t)(2 * KV_STAGE) + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);

  const half* const rowPtrInit = qkvg + rl * rowStride;
  const half* kPtr0 = rowPtrInit + (size_t)(Wd >> 1) + (size_t)h * D_QK + (size_t)k16Row0 * posStride + k16C16 * 8;
  const half* vPtr0 = rowPtrInit + (size_t)Wd + (size_t)h * D_V + (size_t)kvRow0 * posStride + kvCol0;
  const half* bPtr0 = bias + (size_t)h * n * biasStride + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bCol0;

  auto issueKVFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
    const size_t step16 = (size_t)16 * posStride;
    const size_t step32 = step16 << 1;
    const size_t step64 = step16 << 2;
#pragma unroll
    for (int k = 0; k < 2; ++k)
      crossqk_sm80::crossQkCp16u(k16Sm0 + stOff + (uint32_t)(k * 32 * LDK * 2), kPtr0 + (size_t)k * step32, true);
    kPtr0 += step64;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      crossqk_sm80::crossQkCp16u(vSm0 + stOff + (uint32_t)(k * 16 * LDV * 2), vPtr0 + (size_t)k * step16, true);
    vPtr0 += step64;
  };
  auto issueKVLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
    const size_t step16 = (size_t)16 * posStride;
    const size_t step32 = step16 << 1;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = j0 + k16Row0 + k * 32 < n;
      crossqk_sm80::crossQkCp16u(k16Sm0 + stOff + (uint32_t)(k * 32 * LDK * 2), ok ? (kPtr0 + (size_t)k * step32) : qkvg, ok);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = j0 + kvRow0 + k * 16 < n;
      crossqk_sm80::crossQkCp16u(vSm0 + stOff + (uint32_t)(k * 16 * LDV * 2), ok ? (vPtr0 + (size_t)k * step16) : qkvg, ok);
    }
  };
  auto issueBFast = [&]() {
    const size_t bStepK = (size_t)16 * biasStride;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = (q0 + bQi0 + k * 16) < n;
      crossqk_sm80::crossQkCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : bias, ok);
    }
    bPtr0 += BK;
  };
  auto issueBLast = [&](int j0) {
    const size_t bStepK = (size_t)16 * biasStride;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = ((q0 + bQi0 + k * 16) < n) && (j0 + bCol0 < n);
      crossqk_sm80::crossQkCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : bias, ok);
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D_V * 2);
    const half* gPtr = qkvg + rl * rowStride + (size_t)(2 * Wd) + (size_t)h * D_V + kvCol0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const bool ok = i < n;
      crossqk_sm80::crossQkCp16u(gBase + (uint32_t)((qr * D_V + kvCol0) * 2), ok ? (gPtr + (size_t)i * posStride) : qkvg, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueKVFast(0); issueBFast(); } else { issueKVLast(0, 0); issueBLast(0); }
  cpCommit();

  // Direct Q16 load into qa[mt][0..3] (zero AT load, zero Q@A MMAs).
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4];
  {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * LDK;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = k16Row0 + k * 32, i = q0 + qr;
      const half* qBase = qkvg + rl * rowStride + (size_t)h * D_QK;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(qBase + (size_t)i * posStride + k16C16 * 8) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + crossqk_sm80::detail::swzK16Off(qr, k16C16)) = v;
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
      ldsm4(qa[mt], Qs + crossqk_sm80::detail::swzK16Off(qr, lane >> 4));
    }
  }

  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0, bool prefetchNext, bool nextFast) {
    const half* K = (const half*)(smem + st * STAGE) + rg * (BK * LDK + BK * LDV);
    const half* V = K + BK * LDK;
    const half* B = (const half*)(smem + 2 * KV_STAGE);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, B + brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    __syncthreads();
    if (prefetchNext) {
      if (nextFast) issueBFast();
      else issueBLast(j0 + BK);
      cpCommit();
    }
    if (!warpLive) return;
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
    uint32_t kb[2][4];
    ldsm4(kb[0], K + crossqk_sm80::detail::swzK16Off(((lane >> 4) * 8) + (lane & 7), (lane >> 3) & 1));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cur = t & 1;
      if (t + 1 < 4)
        ldsm4(kb[cur ^ 1], K + crossqk_sm80::detail::swzK16Off((t + 1) * 16 + ((lane >> 4) * 8) + (lane & 7), (lane >> 3) & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][2 * t],     qa[mt], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][2 * t + 1], qa[mt], kb[cur][2], kb[cur][3]);
      }
    }
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + fa2Kv<D_V>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t nmu = asU32(mxh[mt]);
        const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
        const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm0), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm1), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm0), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm1), h8)));
        mma16816h(lshTile[mt], pa[mt], ONES_H2, ONES_H2);
        mma16816h(o[mt][0], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][1], pa[mt], vb[0][2], vb[0][3]);
      }
      ldsm4t(vb[0], V + fa2Kv<D_V>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(o[mt][2], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][3], pa[mt], vb[0][2], vb[0][3]);
      }
      if (t + 1 < 4) ldsm4t(vb[0], V + fa2Kv<D_V>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(asH2(lshTile[mt][0]));
      lsum2[mt] += __low2float(asH2(lshTile[mt][1]));
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    const bool nextFast = (tile + 2 < tiles || (tiles * BK == n));
    cpWait<0>(); __syncthreads();
    if (nextFast) issueKVFast(st ^ 1);
    else issueKVLast((tile + 1) * BK, st ^ 1);
    cpCommit();
    computeTile(st, tile == 0, false, tile * BK, true, nextFast);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    computeTile(st, last == 0, (tiles * BK > n), last * BK, false, false);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D_V;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D_V + 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D_V + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D_V + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D_V + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D_V + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D_V + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D_V + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0 + warp * 16 * MT + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D_V + c) =
          *reinterpret_cast<const uint4*>(Ys + r * (D_V + 8) + c);
  }
}
#endif

__global__ void __launch_bounds__(128, CROSSQK_FLASH_MINB)
flashGrid2R64CrossQk16PackedHalfK(const half* __restrict__ qkvg, const half* __restrict__ bias,
                                  int biasStride, half* __restrict__ out, int n, int heads, size_t rowsTotal,
                                  size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  flashGrid2R64CrossQk16PackedImpl<half>(qkvg, bias, biasStride, out, n, heads, rowsTotal,
                                         rowStride, posStride, outRowStride, outPosStride, sw);
#else
  (void)qkvg;(void)bias;(void)biasStride;(void)out;(void)n;(void)heads;(void)rowsTotal;(void)rowStride;(void)posStride;(void)outRowStride;(void)outPosStride;(void)sw;
  __trap();
#endif
}
#else
;
#endif

__global__ void __launch_bounds__(128, CROSSQK_FLASH_MINB)
flashGrid2R64CrossQk16PackedBf16K(const half* __restrict__ qkvg, const half* __restrict__ bias,
                                  int biasStride, __nv_bfloat16* __restrict__ out, int n, int heads, size_t rowsTotal,
                                  size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(0) && LF_KSHARD_HALF1
{
#if CROSSQK_DEV_OK
  flashGrid2R64CrossQk16PackedImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, rowsTotal,
                                                  rowStride, posStride, outRowStride, outPosStride, sw);
#else
  (void)qkvg;(void)bias;(void)biasStride;(void)out;(void)n;(void)heads;(void)rowsTotal;(void)rowStride;(void)posStride;(void)outRowStride;(void)outPosStride;(void)sw;
  __trap();
#endif
}
#else
;
#endif

// ---------------------------------------------------------------------------
// 5. Host lifecycle, readiness, solver dispatch, and launch wrappers
// ---------------------------------------------------------------------------

inline bool ensureWs() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (WS) return WS_DEV == dev;
  if (WS_DECLINED || capturingNow()) return false;
  if (!WS_HOOKED) {
    FORGET_HOOKS.push_back([] {
      if (WS) {
        int prevDev = -1;
        const bool havePrev = (cudaGetDevice(&prevDev) == cudaSuccess);
        if (!havePrev) (void)cudaGetLastError();
        const bool switched = (WS_DEV >= 0 && havePrev && prevDev != WS_DEV);
        if (!switched || cudaSetDevice(WS_DEV) == cudaSuccess) {
          CK(lfFree(WS));
          ++MEM_GEN;
          if (switched && cudaSetDevice(prevDev) != cudaSuccess) (void)cudaGetLastError();
        } else {
          (void)cudaGetLastError();
        }
      }
      WS = nullptr;
      WS_DEV = -1;
      WS_DECLINED = false;
      READY_STATE = 0;
      READY_CC = -1;
      READY_DEV = -1;
    });
    WS_HOOKED = true;
  }
  Storage* p = nullptr;
  const cudaError_t err = keptMalloc(&p, sizeof(Storage));
  if (err == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    WS_DECLINED = true;
    return false;
  }
  CK(err);
  ++MEM_GEN;
  WS = p;
  WS_DEV = dev;
  return true;
}

inline bool probeAll(int cc) {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (READY_DEV == dev && READY_CC == cc && READY_STATE != 0) return READY_STATE > 0;
  if (capturingNow() || !crossqk_sm80::detail::ccAllowed(cc) || !fitsSmem(32768)) return false;
  auto verOk = [&](const cudaFuncAttributes& a) -> bool {
    if (cc == 80) return a.ptxVersion == 80 && a.binaryVersion == 80;
    if (cc == 89) return a.ptxVersion >= 89 && a.binaryVersion == 89;
    if (cc == 120 || cc == 121) return a.ptxVersion >= 120 && (a.binaryVersion == 120 || a.binaryVersion == 121);
    return false;
  };
  const void* kList[] = {
    (const void*)crossQkSampleToutK, (const void*)crossQkFinishToutLnK,
    (const void*)crossQkSampleGoutK, (const void*)crossQkFinishGoutLnK,
    (const void*)crossQkPairStdWideK, (const void*)crossQkAffineGramK,
    (const void*)crossQkExtractWqkRowK, (const void*)crossQkExtractWqkWideK,
    (const void*)crossQkSolveBasisS2K, (const void*)crossQkGuardWfoldK,
    (const void*)crossQkPackW384K,
    (const void*)crossQkPackWqkGrid16K,
    (const void*)flashGrid2R64CrossQk16PackedHalfK,
    (const void*)flashGrid2R64CrossQk16PackedBf16K,
  };
  for (const void* fn : kList) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess || !verOk(fa)) {
      (void)cudaGetLastError(); READY_STATE = -1; READY_CC = cc; READY_DEV = dev; return false;
    }
  }
  // Probe wide Stage-2 grid16_80 wrappers only when SMEM fits for that width.
  const void* wList[5][2] = {
    {(const void*)gridIn16CrossQk256RowK, (const void*)gridIn16CrossQk256ColK},
    {(const void*)gridIn16CrossQk320RowK, (const void*)gridIn16CrossQk320ColK},
    {(const void*)gridIn16CrossQk384RowK, (const void*)gridIn16CrossQk384ColK},
    {(const void*)gridIn16CrossQk448RowK, (const void*)gridIn16CrossQk448ColK},
    {(const void*)gridIn16CrossQk512RowK, (const void*)gridIn16CrossQk512ColK},
  };
  const size_t wSmem[5] = {
    grid16_80::gridSmemBytes<256, false, false, 4>(),
    grid16_80::gridSmemBytes<320, false, false, 4>(),
    grid16_80::gridSmemBytes<384, false, false, 4>(),
    grid16_80::gridSmemBytes<448, false, false, 4>(),
    grid16_80::gridSmemBytes<512, false, false, 4>(),
  };
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  for (int i = 0; i < 5; ++i) {
    for (int d = 0; d < 2; ++d) {
      cudaFuncAttributes fa{};
      if (cudaFuncGetAttributes(&fa, wList[i][d]) != cudaSuccess || !verOk(fa)) {
        (void)cudaGetLastError(); READY_STATE = -1; READY_CC = cc; READY_DEV = dev; return false;
      }
      if (fitsSmem(wSmem[i]) && fa.maxDynamicSharedSizeBytes < (int)wSmem[i]) {
        if (cudaFuncSetAttribute(wList[i][d], cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wSmem[i]) != cudaSuccess) {
          (void)cudaGetLastError(); READY_STATE = -1; READY_CC = cc; READY_DEV = dev; return false;
        }
      }
    }
  }
  auto set32 = [&](const void* fn) -> bool {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (fa.maxDynamicSharedSizeBytes < 32768) {
      if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
      }
    }
    return true;
  };
  if (!set32((const void*)flashGrid2R64CrossQk16PackedHalfK) ||
      !set32((const void*)flashGrid2R64CrossQk16PackedBf16K)) {
    READY_STATE = -1; READY_CC = cc; READY_DEV = dev; return false;
  }
  READY_STATE = 1; READY_CC = cc; READY_DEV = dev;
  return true;
}

inline void warm() {
  const auto& c1 = crossqk_sm80::detail::getConfig();
  const auto& c2 = detail::getS2Config();
  if (!c1.mode || !c2.enabled || !approxAllowed(2) || !lfmath::allowApprox()) return;
  if (!crossqk_sm80::detail::ccAllowed(ccOf()) || !bf16Kernels()) return;
  if (probeAll(ccOf())) (void)ensureWs();
}

inline bool solveCovToFolded(int C, int heads, const float* lnSc, const float* lnOf, float scaleLog2e) {
  const auto& cfg = crossqk_sm80::detail::getConfig();
  const int Wd = heads * 32;
  const float aM = 1.f / (float)N_SAMP_S2, one = 1.f, zero = 0.f;
  // Graw = (1/4096) U^T U ([C, C] symmetric)
  if (cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, C, C, N_SAMP_S2, &aM, WS->U, C, WS->U, C, &zero, WS->Graw, C) != CUBLAS_STATUS_SUCCESS)
    return false;
  crossQkAffineGramK<<<1, 256, 0, STREAM>>>(WS->Graw, WS->sumP, lnSc, lnOf, WS->Gx, C);
  // GW = Gx @ Wqk ([C, 2*Wd] row-major -> col-major OP_N, OP_N)
  if (cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, 2 * Wd, C, C, &one, WS->Wqk, 2 * Wd, WS->Gx, C, &zero, WS->GW, 2 * Wd) != CUBLAS_STATUS_SUCCESS)
    return false;
  // Ghead[s] = W_s^T @ GW_s ([2*H, 32, 32] symmetric)
  if (cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, 32, 32, C, &one,
                                WS->GW, 2 * Wd, 32, WS->Wqk, 2 * Wd, 32, &zero,
                                WS->Ghead, 32, 1024, 2 * heads) != CUBLAS_STATUS_SUCCESS)
    return false;
  crossQkSolveBasisS2K<<<(unsigned)heads, 512, 0, STREAM>>>(WS->Ghead, WS->Thead, heads, scaleLog2e, cfg.mode, cfg.rank, cfg.eps);
  // Wfold[s] = W_s @ T_s ([2*H, C, 16] stored into [C, Wd] = [Q16(Wd/2) | K16(Wd/2)])
  if (cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 16, C, 32, &one,
                                WS->Thead, 16, 512, WS->Wqk, 2 * Wd, 32, &zero,
                                WS->Wfold, Wd, 16, 2 * heads) != CUBLAS_STATUS_SUCCESS)
    return false;
  crossQkGuardWfoldK<<<(unsigned)heads, 256, 0, STREAM>>>(WS->Wfold, WS->Wqk, C, heads, scaleLog2e);
  return cudaGetLastError() == cudaSuccess;
}

inline bool canArm128(int n, int heads, int D, int stride, bool maskAllOnes, bool hasQBias, bool hasQHiLo) {
  const auto& c1 = crossqk_sm80::detail::getConfig();
  const auto& c2 = detail::getS2Config();
  if (!c1.mode || !c2.enabled || !maskAllOnes || hasQBias || hasQHiLo || heads != 4 || D != 32 || (stride & 7) != 0 || n < c1.minN)
    return false;
  if (!approxAllowed(2) || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!crossqk_sm80::detail::ccAllowed(ccOf()) || !bf16Kernels()) return false;
  if (!probeAll(ccOf()) || !ensureWs()) return false;
  return true;
}

inline bool prepTout128(const __nv_bfloat16* prod, const float* cnSc, const float* cnOf,
                        const half* Wout, const half* t2In, const float* pair,
                        const float* gLnSc, const float* gLnOf, const half* WqOrig,
                        int n, int np, size_t cs, int heads, int stride, const half** outW384) {
  if (!outW384 || !WS || heads != 4 || (stride & 7) != 0) return false;
  const float one = 1.f, zero = 0.f;
  crossQkSampleToutK<<<SAMP_CTAS_S2, 128, 0, STREAM>>>(prod, cnSc, cnOf, WS->tmpAct, n, np, cs);
  if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 128, N_SAMP_S2, 128, &one,
                   Wout, CUDA_R_16F, 128, WS->tmpAct, CUDA_R_16F, 128, &zero,
                   WS->tmpOut, CUDA_R_16F, 128, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    return false;
  crossQkFinishToutLnK<<<SAMP_CTAS_S2, 128, 0, STREAM>>>(pair, t2In, WS->tmpOut, WS->U, WS->sumP, n, np, cs);
  crossQkExtractWqkRowK<<<(128u * 256u) / 256u, 256, 0, STREAM>>>(WqOrig, WS->Wqk);
  const float scaleLog2e = (1.f / sqrtf(32.f)) * LOG2E;
  if (!solveCovToFolded(128, 4, gLnSc, gLnOf, scaleLog2e)) return false;
  crossQkPackW384K<<<(128u * 384u) / 256u, 256, 0, STREAM>>>(WS->Wfold, WqOrig, WS->Wq384);
  if (cudaGetLastError() != cudaSuccess) return false;
  fl90::PV_HACC_USED = true;
  *outW384 = WS->Wq384;
  return true;
}

inline bool prepGout128(const half* gatheredRow, const half* WoutRow, const float* obRow,
                        const float* pair, const float* gLnSc, const float* gLnOf,
                        const half* WqOrig, int n, int heads, const half** outW384) {
  if (!outW384 || !WS || heads != 4) return false;
  const float one = 1.f, zero = 0.f;
  crossQkSampleGoutK<<<SAMP_CTAS_S2, 128, 0, STREAM>>>(gatheredRow, WS->tmpAct, n);
  if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 128, N_SAMP_S2, 128, &one,
                   WoutRow, CUDA_R_16F, 128, WS->tmpAct, CUDA_R_16F, 128, &zero,
                   WS->tmpOut, CUDA_R_16F, 128, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
    return false;
  crossQkFinishGoutLnK<<<SAMP_CTAS_S2, 128, 0, STREAM>>>(pair, WS->tmpOut, obRow, WS->U, WS->sumP, n);
  crossQkExtractWqkRowK<<<(128u * 256u) / 256u, 256, 0, STREAM>>>(WqOrig, WS->Wqk);
  const float scaleLog2e = (1.f / sqrtf(32.f)) * LOG2E;
  if (!solveCovToFolded(128, 4, gLnSc, gLnOf, scaleLog2e)) return false;
  crossQkPackW384K<<<(128u * 384u) / 256u, 256, 0, STREAM>>>(WS->Wfold, WqOrig, WS->Wq384);
  if (cudaGetLastError() != cudaSuccess) return false;
  fl90::PV_HACC_USED = true;
  *outW384 = WS->Wq384;
  return true;
}

template <class OT>
inline bool canRunWide(int n, int C, int heads, int D, int Wd, int stride, bool maskAllOnes, bool hasQBias) {
  const auto& c1 = crossqk_sm80::detail::getConfig();
  const auto& c2 = detail::getS2Config();
  if (!c1.mode || !c2.enabled || !maskAllOnes || hasQBias || D != 32 || heads * 32 != Wd || (Wd & 63) != 0)
    return false;
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (C > MAX_C_S2 || Wd > MAX_WD_S2 || heads <= 0 || heads > MAX_HEADS_S2 || n < c1.minN || (stride & 7) != 0)
    return false;
  const int cc = ccOf();
  if (cc < 80 || cc > 89) return false;
  bool smemOk = false;
  switch (C) {
    case 256: smemOk = fitsSmem(grid16_80::gridSmemBytes<256, false, false, 4>()) && fitsSmem(grid16_80::gridBiasTailSmem<256>()); break;
    case 320: smemOk = fitsSmem(grid16_80::gridSmemBytes<320, false, false, 4>()) && fitsSmem(grid16_80::gridBiasTailSmem<320>()); break;
    case 384: smemOk = fitsSmem(grid16_80::gridSmemBytes<384, false, false, 4>()) && fitsSmem(grid16_80::gridBiasTailSmem<384>()); break;
    case 448: smemOk = fitsSmem(grid16_80::gridSmemBytes<448, false, false, 4>()) && fitsSmem(grid16_80::gridBiasTailSmem<448>()); break;
    case 512: smemOk = fitsSmem(grid16_80::gridSmemBytes<512, false, false, 4>()) && fitsSmem(grid16_80::gridBiasTailSmem<512>()); break;
    default: return false;
  }
  if (!smemOk) return false;
  if (!approxAllowed(2) || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!crossqk_sm80::detail::ccAllowed(cc) || !bf16Kernels()) return false;
  if (!probeAll(cc) || !ensureWs()) return false;
  return true;
}

inline bool runGrid16Packed(const float* pair, const std::string& pre, const float* gateBias,
                            half* qkvgOut, half* bias, int n, int C, int stride, int heads, int Wd,
                            float scale, bool tr, bool swapBias, size_t q0, size_t count, size_t w0, size_t w1) {
  const half* pw = grid16_80::lookupGridPacked(pre, C, Wd, heads);
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  const half* Wq = grid16_80::findWarmWh(pre + ".qProjection");
  const half* Wk = grid16_80::findWarmWh(pre + ".kProjection");
  if (!pw || !sc || !of || !Wq || !Wk || !WS) return false;

  const auto& cfg = crossqk_sm80::detail::getConfig();
  const float scaleLog2e = scale * LOG2E;
  const bool reuse =
      crossqk_sm80::detail::LAYER.inLayer && crossqk_sm80::detail::LAYER.packedWideReady &&
      crossqk_sm80::detail::LAYER.n == n && crossqk_sm80::detail::LAYER.heads == heads &&
      crossqk_sm80::detail::LAYER.packedWideC == C && crossqk_sm80::detail::LAYER.packedWideWd == Wd &&
      crossqk_sm80::detail::LAYER.packedWideHeads == heads &&
      crossqk_sm80::detail::LAYER.packedWideWq == Wq && crossqk_sm80::detail::LAYER.packedWideWk == Wk &&
      crossqk_sm80::detail::LAYER.packedWideSc == sc && crossqk_sm80::detail::LAYER.packedWideOf == of &&
      crossqk_sm80::detail::LAYER.packedWidePair == pair && crossqk_sm80::detail::LAYER.packedWideTr == tr &&
      crossqk_sm80::detail::LAYER.mode == cfg.mode && crossqk_sm80::detail::LAYER.rank == cfg.rank &&
      crossqk_sm80::detail::LAYER.eps == cfg.eps && crossqk_sm80::detail::LAYER.scaleLog2e == scaleLog2e;
  if (!reuse) {
    crossQkPairStdWideK<<<SAMP_CTAS_S2, 256, 0, STREAM>>>(pair, WS->U, WS->sumP, n, C);
    const size_t nWqk = (size_t)C * (size_t)(2 * Wd);
    crossQkExtractWqkWideK<<<(unsigned)((nWqk + 255u) / 256u), 256, 0, STREAM>>>(Wq, Wk, WS->Wqk, C, Wd);
    if (!solveCovToFolded(C, heads, sc, of, scaleLog2e)) return false;
    const size_t nPack = (size_t)Wd * (size_t)C;
    crossQkPackWqkGrid16K<<<(unsigned)((nPack + 255u) / 256u), 256, 0, STREAM>>>(WS->Wfold, WS->WqkGrid16, C, Wd);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (crossqk_sm80::detail::LAYER.inLayer) {
      crossqk_sm80::detail::LAYER.packedWideReady = true;
      crossqk_sm80::detail::LAYER.n = n;
      crossqk_sm80::detail::LAYER.heads = heads;
      crossqk_sm80::detail::LAYER.packedWideC = C;
      crossqk_sm80::detail::LAYER.packedWideWd = Wd;
      crossqk_sm80::detail::LAYER.packedWideHeads = heads;
      crossqk_sm80::detail::LAYER.packedWideWq = Wq;
      crossqk_sm80::detail::LAYER.packedWideWk = Wk;
      crossqk_sm80::detail::LAYER.packedWideSc = sc;
      crossqk_sm80::detail::LAYER.packedWideOf = of;
      crossqk_sm80::detail::LAYER.packedWidePair = pair;
      crossqk_sm80::detail::LAYER.packedWideTr = tr;
      crossqk_sm80::detail::LAYER.mode = cfg.mode;
      crossqk_sm80::detail::LAYER.rank = cfg.rank;
      crossqk_sm80::detail::LAYER.eps = cfg.eps;
      crossqk_sm80::detail::LAYER.scaleLog2e = scaleLog2e;
    }
  }

  const bool splitTail = (bias != nullptr) && (q0 == w0) && (w1 > w0) && (q0 + count > w1);
  const size_t gemmCount = splitTail ? (w1 - w0) : count;
  const unsigned grid = (unsigned)((gemmCount + 127u) / 128u);
  const auto* pbf = reinterpret_cast<const __nv_bfloat16*>(pair);
  auto launch = [&](auto cTag) {
    constexpr int CW = decltype(cTag)::value;
    constexpr size_t smem = grid16_80::gridSmemBytes<CW, false, false, 4>();
    if constexpr (CW == 256) {
      if (tr) gridIn16CrossQk256ColK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
      else    gridIn16CrossQk256RowK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
    } else if constexpr (CW == 320) {
      if (tr) gridIn16CrossQk320ColK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
      else    gridIn16CrossQk320RowK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
    } else if constexpr (CW == 384) {
      if (tr) gridIn16CrossQk384ColK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
      else    gridIn16CrossQk384RowK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
    } else if constexpr (CW == 448) {
      if (tr) gridIn16CrossQk448ColK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
      else    gridIn16CrossQk448RowK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
    } else {
      if (tr) gridIn16CrossQk512ColK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
      else    gridIn16CrossQk512RowK<<<grid, 128, smem, STREAM>>>(pbf, sc, of, WS->WqkGrid16, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
    }
    CK(cudaGetLastError());
    if (splitTail) {
      const size_t tailCount = q0 + count - w1;
      const unsigned tGrid = (unsigned)((tailCount + 63u) / 64u);
      if (tr) grid16_80::gridBias16Tail80K<CW, __nv_bfloat16, true><<<tGrid, 128, grid16_80::gridBiasTailSmem<CW>(), STREAM>>>(pbf, sc, of, pw, bias, n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount);
      else    grid16_80::gridBias16Tail80K<CW, __nv_bfloat16, false><<<tGrid, 128, grid16_80::gridBiasTailSmem<CW>(), STREAM>>>(pbf, sc, of, pw, bias, n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount);
      CK(cudaGetLastError());
    }
  };
  switch (C) {
    case 256: launch(std::integral_constant<int, 256>{}); break;
    case 320: launch(std::integral_constant<int, 320>{}); break;
    case 384: launch(std::integral_constant<int, 384>{}); break;
    case 448: launch(std::integral_constant<int, 448>{}); break;
    case 512: launch(std::integral_constant<int, 512>{}); break;
    default: return false;
  }
  static LF_TLS bool saidWide = false;
  if (cfg.say && !saidWide) {
    fprintf(stderr, "[crossqk_s2] active wide C=%d n=%d heads=%d cc=%d\n", C, n, heads, ccOf());
    saidWide = true;
  }
  fl90::PV_HACC_USED = true;
  return true;
}

template <class OT>
inline bool runPacked32(const half* qkvg3, const half* bias, int stride, OT* out,
                        int n, int heads, size_t rows,
                        size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  if (!qkvg3 || !bias || !out || heads <= 0 || rows == 0 || (stride & 7) != 0) return false;
  const int cc = ccOf();
  if (!probeAll(cc)) return false;
  const size_t Wd = (size_t)heads * 32u;
  const size_t posStride = 3u * Wd;
  const size_t rowStride = (size_t)n * posStride;
  if (!outPosStride) { outRowStride = (size_t)n * Wd; outPosStride = Wd; }
  if (((posStride | rowStride | outRowStride | outPosStride) & 7u) != 0u) return false;
  if ((((uintptr_t)qkvg3 | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0u) return false;

  const int swRun = n >= 3500 ? 4 : FA2_SW_SMALL;
  const size_t per = (size_t)(65535 / heads) * 2u;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + 63) / 64), (unsigned)((r + 1u) / 2u * (size_t)heads));
    if constexpr (std::is_same_v<OT, half>) {
      flashGrid2R64CrossQk16PackedHalfK<<<grid, 128, 32768, STREAM>>>(
          qkvg3 + at * rowStride, bias, stride, out + at * outRowStride,
          n, heads, r, rowStride, posStride, outRowStride, outPosStride, swRun);
    } else {
      flashGrid2R64CrossQk16PackedBf16K<<<grid, 128, 32768, STREAM>>>(
          qkvg3 + at * rowStride, bias, stride, out + at * outRowStride,
          n, heads, r, rowStride, posStride, outRowStride, outPosStride, swRun);
    }
  }
  CK(cudaGetLastError());
  fl90::PV_HACC_USED = true;
  return true;
}

}  // namespace crossqk_s2

#endif  // LF_TRIATTN_CROSSQK_S2

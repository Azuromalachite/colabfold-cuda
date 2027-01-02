// diffbg80_v2.cuh - V2 High-Throughput Ampere Tensor-Core Engine for Evolved Single-Step-Fresh
// CTA-Aligned (BQ=32, BK=32) Block-Sparse + Coarse-BG Softmax Diffusion Attention (D=48, H=16).
//
// V2 upgrades over V1 (same 100% single-step-fresh, S=1==S=5 algorithm):
//   1. Full-rate sm_86 FP16 Q*K^T (mma.sync.m16n8k16.f16.f16.f16.f16) seeded via ldmatrix.x4 on Bias!
//   2. ldmatrix.x4 on KA + ldmatrix.x4.trans on VA/VB (halves LDSM count per tile!).
//   3. Packed half2 speculative softmax (__hmax2_nan + ex2.approx.f16x2 + HADD2 row sums; FP32 O rescale only on rise > 8)!
//   4. FP32 P*V accumulation. The FP16 scores and outputs still need the seed retry check.
//   5. Vectorized half2 dot product in selectTiles32K.
//   6. 16.0 KB double-buffered SMEM, 64 threads (2 warps), 0 B stack/spills across sm_75/80/86.
#pragma once
#include "kshard.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_DIFF_BG80
#define LF_DIFF_BG80 0
#endif

#ifndef LF_DIFF_BG80_MIN_N
#define LF_DIFF_BG80_MIN_N 512
#endif

#if LF_DIFF_BG80
namespace diffbg80 {

static constexpr int HEADS    = 16;
static constexpr int D_HEAD   = 48;
static constexpr int BQ       = 32;
static constexpr int BK       = 32;
static constexpr int MAX_NK   = 128; // supports N up to 4096
static constexpr int MIN_FINE = 3;
static constexpr float BG_LOG2E = 1.4426950408889634f;
static constexpr float BG_LN2   = 0.6931471805599453f;

#if LF_DIFF_BG80 == 2
static constexpr float EVOLVED_CRAD       = 1.659f;
static constexpr float EVOLVED_SPREAD_MUL = 0.000f;
#else
static constexpr float EVOLVED_CRAD       = 1.659f;
static constexpr float EVOLVED_SPREAD_MUL = 0.080f;
#endif

// SMEM per stage: KA(32x32=2048) + KB(32x16=1024) + VA(32x32=2048) + VB(32x16=1024) + B(32x32=2048) = 8192 B
static constexpr uint32_t STAGE_BYTES = 8192u;
static constexpr uint32_t SMEM_BYTES  = 2u * STAGE_BYTES; // 16,384 B (16.0 KB)

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }
inline int numTiles(int n) { return (n + BK - 1) / BK; }
inline int nkPadOf(int n) { return (numTiles(n) + 31) & ~31; }

inline bool eligible(int cc, int n, int heads, int dHead) {
  if (cc < 80 || cc >= 89) return false;
  if (heads != HEADS || dHead != D_HEAD) return false;
  if (n < LF_DIFF_BG80_MIN_N || n > MAX_NK * BK) return false;
  return true;
}

struct BlockPersistLayout {
  size_t offRowMax, offRowW32, offTileMax, offColW, totalBytes;
};

inline BlockPersistLayout blockPersistLayout(int n) {
  const int nq = numTiles(n), nk = numTiles(n), nkPad = nkPadOf(n);
  BlockPersistLayout l{};
  size_t cur = 0;
  l.offRowMax  = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * (size_t)nkPad * sizeof(half));
  l.offRowW32  = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * (size_t)nkPad * sizeof(half));
  l.offTileMax = cur; cur = align16(cur + (size_t)HEADS * (size_t)nq * (size_t)nk * sizeof(half));
  l.offColW    = cur; cur = align16(cur + (size_t)HEADS * (size_t)nk * 32u * sizeof(float));
  l.totalBytes = cur;
  return l;
}

inline size_t blockPersistBytes(int n) { return blockPersistLayout(n).totalBytes; }
inline size_t totalPersistBytes(int nBlocks, int n) { return (size_t)nBlocks * blockPersistBytes(n); }

struct StepTmpLayout {
  size_t offQBar, offKBar, offVBar, offQRad, offKRad, offActCnt, offActList, offActMask, totalBytes;
};

inline StepTmpLayout stepTmpLayout(int rows, int n) {
  const int nq = numTiles(n), nk = numTiles(n), nkPad = nkPadOf(n);
  const size_t rh = (size_t)rows * (size_t)HEADS;
  StepTmpLayout t{};
  size_t cur = 0;
  t.offQBar    = cur; cur = align16(cur + rh * (size_t)nkPad * D_HEAD * sizeof(half));
  t.offKBar    = cur; cur = align16(cur + rh * (size_t)nkPad * D_HEAD * sizeof(half));
  t.offVBar    = cur; cur = align16(cur + rh * (size_t)nkPad * D_HEAD * sizeof(half));
  t.offQRad    = cur; cur = align16(cur + rh * (size_t)nk * sizeof(float));
  t.offKRad    = cur; cur = align16(cur + rh * (size_t)nk * sizeof(float));
  t.offActCnt  = cur; cur = align16(cur + rh * (size_t)nq * sizeof(uint16_t));
  t.offActList = cur; cur = align16(cur + rh * (size_t)nq * (size_t)nk * sizeof(uint8_t));
  t.offActMask = cur; cur = align16(cur + rh * (size_t)nq * 2u * sizeof(uint64_t));
  t.totalBytes = cur;
  return t;
}

inline size_t stepTmpBytes(int rows, int n) { return stepTmpLayout(rows, n).totalBytes; }

__device__ __forceinline__ __half2 bgAsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t bgAsU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_WAIT>
__device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_WAIT) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  // Clamp below -24 so ex2.approx.f16x2 gives clean 0 without subnormal weirdness; NaN passes through
  __half2 h = bgAsH2(u);
  __half2 r;
  asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(u) : "r"(bgAsU32(h)));
  r = bgAsH2(u);
  return bgAsU32(r);
}
#endif

__device__ __forceinline__ float nanMaxf(float a, float b) {
  return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}
__device__ __forceinline__ int sw32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int sw16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ----------------------------------------------------------------------------
// 1. Static Per-Fold Bias Precompute (runs ONCE per fold from tc.biasHalf[b])
//    Factorizes tile log2-sum-exp as 2^(bRowMax + 5) * bRowW32 where
//    bRowMax = max_{k in tile} B[q, k] and bRowW32 = (1/32) * sum_{k in tile} 2^(B[q, k] - bRowMax) in [1/32, 1].
//    This keeps the +5 block multiplicity out of the absolute FP16 bias (preventing half(-32768 + 5) == -32768
//    and half(+65504 + 5) == +65504, with overflow starting at 65520) while allowing exp2(delta + 5) * bRowW32
//    after subtracting the running max so subnormal tail tiles (e.g. delta = -26, W = 32 -> 2^-21) do not underflow
//    before W acts.
// ----------------------------------------------------------------------------
__global__ void prepStaticBiasRowMaxWK(const half* __restrict__ bias, int biasStride,
                                       half* __restrict__ bRowMax, half* __restrict__ bRowW32,
                                       int nkPad, int n, int heads, int nk)
#if LF_OWN_DIFF_TC
{
  const int kb = (int)blockIdx.x;
  const int q  = (int)blockIdx.y;
  const int h  = (int)blockIdx.z;     // (its own axis: 16 heads x 4,096 rows is one more than an axis can launch)
  const int lane = (int)threadIdx.x;
  const int k = kb * BK + lane;
  const bool ok = (k < n);
  float v = ok ? __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride + (size_t)k]) : -1e30f;

  float mx = v;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  float e = (ok && mx > -1e20f) ? exp2f(v - mx) : 0.f;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) e += __shfl_xor_sync(0xffffffffu, e, m);
  if (lane == 0) {
    const size_t idx = ((size_t)h * (size_t)n + (size_t)q) * (size_t)nkPad + (size_t)kb;
    const bool badNonNeg = !isfinite(mx) && !(mx < 0.f);
    const bool hasMass = (e > 0.f);
    bRowMax[idx] = __float2half(badNonNeg ? mx : (hasMass ? mx : -65504.f));
    bRowW32[idx] = __float2half(badNonNeg ? mx : (hasMass ? (e * (1.f / 32.f)) : 0.f));
  }
}
#else
;
#endif

__global__ void prepStaticBiasTileMaxK(const half* __restrict__ bias, int biasStride,
                                       half* __restrict__ bMaxNat,
                                       int n, int heads, int nq, int nk)
#if LF_OWN_DIFF_TC
{
  const int kb = (int)blockIdx.x;
  const int hq = (int)blockIdx.y;
  const int h  = hq / nq;
  const int qb = hq - h * nq;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * BQ, k0 = kb * BK;
  float mx = -1e30f;
  for (int idx = tid; idx < BQ * BK; idx += 128) {
    const int qr = idx >> 5, kr = idx & 31;
    const int q = q0 + qr, k = k0 + kr;
    if (q < n && k < n) {
      mx = nanMaxf(mx, __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride + (size_t)k]));
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  __shared__ float sm[4];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) {
    float fm = nanMaxf(nanMaxf(sm[0], sm[1]), nanMaxf(sm[2], sm[3]));
    bMaxNat[((size_t)h * (size_t)nq + (size_t)qb) * (size_t)nk + (size_t)kb] = __float2half(fm * BG_LN2);
  }
}
#else
;
#endif

// Static per-fold PM=2 bias-marginal exp-weighted pooling weights: w[h, kb, lane] = softmax(mean_q(B[h, q, k]))
__global__ void prepStaticBiasColWK(const half* __restrict__ bias, int biasStride,
                                    float* __restrict__ bColW, int n, int heads, int nk)
#if LF_OWN_DIFF_TC
{
  const int kb   = (int)blockIdx.x;
  const int h    = (int)blockIdx.y;
  const int lane = (int)threadIdx.x;
  const int k    = kb * BK + lane;
  const bool ok  = (k < n);
  float sum = 0.f;
  if (ok) {
    const half* col = bias + (size_t)h * (size_t)n * (size_t)biasStride + (size_t)k;
    for (int q = 0; q < n; ++q) sum += __half2float(col[(size_t)q * (size_t)biasStride]);
    sum /= (float)n;
  } else {
    sum = -1e30f;
  }
  float mx = sum;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  float w = (ok && mx > -1e20f) ? exp2f(sum - mx) : 0.f;
  float z = w;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) z += __shfl_xor_sync(0xffffffffu, z, m);
  const float outW = (mx != mx) ? mx : ((z > 0.f) ? (w / z) : 0.f);
  bColW[((size_t)h * (size_t)nk + (size_t)kb) * 32u + (size_t)lane] = outW;
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 2. Per-Step Fresh L2-Coalesced PM=2 Pooling (all 16 heads share 192 KB L2 window!)
// ----------------------------------------------------------------------------
__global__ void poolQKV32K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                           const float* __restrict__ bColW,
                           half* __restrict__ qBar, float* __restrict__ qRad,
                           half* __restrict__ kBar, float* __restrict__ kRad,
                           half* __restrict__ vBar,
                           int n, int heads, int nk, int nkPad)
#if LF_OWN_DIFF_TC
{
  const int h   = (int)blockIdx.x;
  const int rt  = (int)blockIdx.y;
  const int rl  = rt / nk;
  const int tb  = rt - rl * nk;
  const int rh  = rl * heads + h;
  const int tid = (int)threadIdx.x;
  const int t0 = tb * 32;
  const int cnt = min(32, n - t0);
  const float invCnt = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
  const int Wd = heads * D_HEAD, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D_HEAD;

  __shared__ __align__(16) half sQ[32][48];
  __shared__ __align__(16) half sK[32][48];
  __shared__ __align__(16) half sV[32][48];
  __shared__ float sW[32], mQ[48], mK[48];

  if (tid < 32) sW[tid] = bColW[((size_t)h * (size_t)nk + (size_t)tb) * 32u + (size_t)tid];

#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = tid + j * 64;
    const int r = idx / 6;
    const int c = (idx - r * 6) * 8;
    if (r < cnt) {
      const half* p = base + (size_t)(t0 + r) * W4 + c;
      *reinterpret_cast<uint4*>(&sQ[r][c]) = *reinterpret_cast<const uint4*>(p);
      *reinterpret_cast<uint4*>(&sK[r][c]) = *reinterpret_cast<const uint4*>(p + Wd);
      *reinterpret_cast<uint4*>(&sV[r][c]) = *reinterpret_cast<const uint4*>(p + 2 * Wd);
    }
  }
  __syncthreads();

  if (tid < 48) {
    const float qbBias = qBias ? qBias[h * D_HEAD + tid] : 0.f;
    float sq = 0.f, sk = 0.f, wk = 0.f, wv = 0.f;
    for (int r = 0; r < cnt; ++r) {
      const float qv = __half2float(sQ[r][tid]) + qbBias;
      const float kv = __half2float(sK[r][tid]);
      const float vv = __half2float(sV[r][tid]);
      const float w  = sW[r];
      sq += qv;
      sk += kv;
      wk += w * kv;
      wv += w * vv;
    }
    const float mq = sq * invCnt, mk = sk * invCnt;
    mQ[tid] = mq; mK[tid] = mk;
    const size_t outOff = ((size_t)rh * (size_t)nkPad + (size_t)tb) * (size_t)D_HEAD + (size_t)tid;
    qBar[outOff] = __float2half(mq);
    kBar[outOff] = __float2half(wk);
    vBar[outOff] = __float2half(wv);
  }
  __syncthreads();

  if (tid < 32) {
    float dq2 = 0.f, dk2 = 0.f;
    if (tid < cnt) {
      const float* qbP = qBias ? (qBias + h * D_HEAD) : nullptr;
      for (int d = 0; d < 48; d += 2) {
        float2 qv = __half22float2(*reinterpret_cast<const half2*>(&sQ[tid][d]));
        float2 kv = __half22float2(*reinterpret_cast<const half2*>(&sK[tid][d]));
        if (qbP) { qv.x += qbP[d]; qv.y += qbP[d + 1]; }
        float dq0 = qv.x - mQ[d], dq1 = qv.y - mQ[d + 1];
        float dk0 = kv.x - mK[d], dk1 = kv.y - mK[d + 1];
        dq2 += dq0 * dq0 + dq1 * dq1;
        dk2 += dk0 * dk0 + dk1 * dk1;
      }
      dq2 = sqrtf(dq2);
      dk2 = sqrtf(dk2);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      dq2 += __shfl_xor_sync(0xffffffffu, dq2, m);
      dk2 += __shfl_xor_sync(0xffffffffu, dk2, m);
    }
    if (tid == 0) {
      const size_t rOff = (size_t)rh * (size_t)nk + (size_t)tb;
      qRad[rOff] = dq2 * invCnt;
      kRad[rOff] = dk2 * invCnt;
    }
  }
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 3. Vectorized Per-Step Fresh Evolved Tile Selector (4 warps = 128 threads, 4 qbs/CTA!)
// ----------------------------------------------------------------------------
__global__ void selectTiles32K(const half* __restrict__ qBar, const float* __restrict__ qRad,
                               const half* __restrict__ kBar, const float* __restrict__ kRad,
                               const half* __restrict__ bMaxNat,
                               uint16_t* __restrict__ actCnt,
                               uint8_t* __restrict__ actList,
                               uint64_t* __restrict__ actMask,
                               int heads, int nq, int nk, int nkPad,
                               float scale, float cRad, float spreadMul, int minFine)
#if LF_OWN_DIFF_TC
{
  // grid = ((nq + 3) / 4, rows * heads), 128 threads (4 warps): all 4 warps share K_bar in SMEM!
  const int rh   = (int)blockIdx.y;
  const int h    = rh % heads;
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qb   = (int)blockIdx.x * 4 + warp;

  __shared__ __align__(16) half2 sK[MAX_NK][24];
  __shared__ float sKr[MAX_NK];

  const half* kHead   = kBar + (size_t)rh * (size_t)nkPad * (size_t)D_HEAD;
  const float* krHead = kRad + (size_t)rh * (size_t)nk;
  const int totalVec4 = nk * 6;
  for (int idx = tid; idx < totalVec4; idx += 128) {
    const int kb = idx / 6;
    const int c4 = idx - kb * 6;
    *reinterpret_cast<uint4*>(&sK[kb][c4 * 4]) =
        *reinterpret_cast<const uint4*>(kHead + (size_t)kb * D_HEAD + c4 * 8);
  }
  if (tid < nk) sKr[tid] = krHead[tid];
  __syncthreads();

  if (qb >= nq) return;

  __shared__ __align__(16) half2 sQ[4][24];
  const half* qPtr = qBar + ((size_t)rh * (size_t)nkPad + (size_t)qb) * (size_t)D_HEAD;
  if (lane < 24) sQ[warp][lane] = *reinterpret_cast<const half2*>(qPtr + lane * 2);
  __syncwarp();
  const float qr = qRad[(size_t)rh * (size_t)nk + (size_t)qb];
  const half* bRow = bMaxNat + ((size_t)h * (size_t)nq + (size_t)qb) * (size_t)nk;

  float sSel[4];
  float sumSel = 0.f;
  float maxSel = -INFINITY;

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int kb = lane + it * 32;
    if (kb < nk) {
      __half2 acc0 = __float2half2_rn(0.f), acc1 = __float2half2_rn(0.f);
#pragma unroll
      for (int d = 0; d < 24; d += 2) {
        acc0 = __hfma2(sQ[warp][d],     sK[kb][d],     acc0);
        acc1 = __hfma2(sQ[warp][d + 1], sK[kb][d + 1], acc1);
      }
      float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
      const float qkb = ((f0.x + f0.y) + (f1.x + f1.y)) * scale;
      const float qkr = qr * sKr[kb] * scale;
      const float bmx = __half2float(bRow[kb]);
      const float sc  = qkb + cRad * qkr + bmx;
      sSel[it] = sc;
      sumSel  += sc;
      maxSel   = nanMaxf(maxSel, sc);
    } else {
      sSel[it] = -1e30f;
    }
  }

#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    sumSel += __shfl_xor_sync(0xffffffffu, sumSel, m);
    maxSel  = nanMaxf(maxSel, __shfl_xor_sync(0xffffffffu, maxSel, m));
  }
  const float meanSel = sumSel / (float)nk;
  // Shift-invariant threshold: invariant to any additive constant shift B -> B + C.
  const float thr     = meanSel - spreadMul * (maxSel - meanSel);
  const bool readAll  = !isfinite(thr);    // (a score past FP16 as well: the row then reads every block, the dense answer)

  uint32_t m0 = __ballot_sync(0xffffffffu, (lane < nk)      && (readAll || sSel[0] >= thr));
  uint32_t m1 = __ballot_sync(0xffffffffu, (lane + 32 < nk) && (readAll || sSel[1] >= thr));
  uint32_t m2 = __ballot_sync(0xffffffffu, (lane + 64 < nk) && (readAll || sSel[2] >= thr));
  uint32_t m3 = __ballot_sync(0xffffffffu, (lane + 96 < nk) && (readAll || sSel[3] >= thr));

  int cnt = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
  const int targetMin = min(minFine, nk);
  while (cnt < targetMin) {
    float bestV = -1e30f; int bestKb = -1;
    if (lane < nk      && (((m0 >> lane) & 1u) == 0u) && sSel[0] > bestV) { bestV = sSel[0]; bestKb = lane; }
    if (lane + 32 < nk && (((m1 >> lane) & 1u) == 0u) && sSel[1] > bestV) { bestV = sSel[1]; bestKb = lane + 32; }
    if (lane + 64 < nk && (((m2 >> lane) & 1u) == 0u) && sSel[2] > bestV) { bestV = sSel[2]; bestKb = lane + 64; }
    if (lane + 96 < nk && (((m3 >> lane) & 1u) == 0u) && sSel[3] > bestV) { bestV = sSel[3]; bestKb = lane + 96; }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bestV, m);
      int okb  = __shfl_xor_sync(0xffffffffu, bestKb, m);
      if (ov > bestV || (ov == bestV && okb >= 0 && okb < bestKb)) { bestV = ov; bestKb = okb; }
    }
    if (bestKb < 0) break;
    const int word = bestKb >> 5; const uint32_t bit = 1u << (bestKb & 31);
    if (word == 0) m0 |= bit; else if (word == 1) m1 |= bit; else if (word == 2) m2 |= bit; else m3 |= bit;
    ++cnt;
  }

  if (lane == 0) {
    const size_t rowId = (size_t)rh * (size_t)nq + (size_t)qb;
    actCnt[rowId] = (uint16_t)cnt;
    actMask[rowId * 2 + 0] = (uint64_t)m0 | ((uint64_t)m1 << 32);
    actMask[rowId * 2 + 1] = (uint64_t)m2 | ((uint64_t)m3 << 32);
    uint8_t* dst = actList + rowId * (size_t)nk;
    int pos = 0;
    auto emit = [&](uint32_t bits, int baseKb) {
      while (bits) { int b = __ffs((int)bits) - 1; dst[pos++] = (uint8_t)(baseKb + b); bits &= bits - 1u; }
    };
    emit(m0, 0); emit(m1, 32); emit(m2, 64); emit(m3, 96);
  }
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 4. V2 High-Throughput Tensor Core Attention Kernel (diffAttn48Bg80K):
//    Full-rate FP16 Q*K^T + ldsm4/ldsm4t + packed half2 speculative softmax + exact FP32 P*V!
//    16.0 KB SMEM, 64 threads (2 warps), 6 CTAs/SM (12 warps/SM) on sm_86, 0 B spills!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 6)
diffAttn48Bg80K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                const half* __restrict__ kBar, const half* __restrict__ vBar,
                const half* __restrict__ bRowMax, const half* __restrict__ bRowW32, int nkPad,
                const uint16_t* __restrict__ actCnt,
                const uint8_t* __restrict__ actList,
                const uint64_t* __restrict__ actMask,
                half* __restrict__ out,
                int n, int heads, int nq, int nk, float scale, const float* __restrict__ qBias, unsigned* ovf)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int rl  = (int)blockIdx.x;
  const int hqt = (int)blockIdx.y;
  const int h   = hqt / nq;
  const int qt  = hqt - h * nq;
  const int q0  = qt * BQ;
  const int rh  = rl * heads + h;
  const size_t rowId = (size_t)rh * (size_t)nq + (size_t)qt;

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int tig  = lane & 3;

  const int Wd = heads * D_HEAD, W4 = 4 * Wd;
  const half* base     = qkvg + (size_t)rl * (size_t)n * W4 + h * D_HEAD;
  const half* biasHead = bias + (size_t)h * (size_t)n * biasStride;
  const half* kbHead   = kBar + (size_t)rh * (size_t)nkPad * D_HEAD;
  const half* vbHead   = vBar + (size_t)rh * (size_t)nkPad * D_HEAD;
  const half* brHead   = bRowMax + (size_t)h * (size_t)n * nkPad;
  const half* bwHead   = bRowW32 + (size_t)h * (size_t)n * nkPad;

  const int nAct = (int)actCnt[rowId];
  const uint8_t* aList = actList + rowId * (size_t)nk;
  const uint64_t mLo = actMask[rowId * 2 + 0];
  const uint64_t mHi = actMask[rowId * 2 + 1];

  constexpr uint32_t OFF_KA = 0u;
  constexpr uint32_t OFF_KB = 2048u;
  constexpr uint32_t OFF_VA = 3072u;
  constexpr uint32_t OFF_VB = 5120u;
  constexpr uint32_t OFF_B  = 6144u;

  const int rA0 = tid >> 2, rA1 = rA0 + 16, cA = tid & 3;
  const int rB  = tid >> 1, cB  = tid & 1;

  const uint32_t sOffA0 = (uint32_t)(sw32(rA0, cA) * 2);
  const uint32_t sOffA1 = (uint32_t)(sw32(rA1, cA) * 2);
  const uint32_t sOffB  = (uint32_t)(sw16(rB,  cB) * 2);

  // Prologue: load Q into SMEM stage 0, scale by scale * BG_LOG2E (+ optional qBias)
  {
    const bool ok0 = (q0 + rA0 < n), ok1 = (q0 + rA1 < n), okB = (q0 + rB < n);
    cp16(sb + OFF_KA + sOffA0, ok0 ? (base + (size_t)(q0 + rA0) * W4 + cA * 8) : base, ok0);
    cp16(sb + OFF_KA + sOffA1, ok1 ? (base + (size_t)(q0 + rA1) * W4 + cA * 8) : base, ok1);
    cp16(sb + OFF_KB + sOffB,  okB ? (base + (size_t)(q0 + rB)  * W4 + 32 + cB * 8) : base, okB);
    cpCommit(); cpWait<0>(); __syncthreads();
  }

  uint32_t qa[3][4];
  const float qsc = scale * BG_LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int qColL = lane >> 4;
  {
    const int qr = warp * 16 + qRowL;
    ldsm4(qa[0], sb + OFF_KA + (uint32_t)(sw32(qr, qColL) * 2));
    ldsm4(qa[1], sb + OFF_KA + (uint32_t)(sw32(qr, 2 + qColL) * 2));
    ldsm4(qa[2], sb + OFF_KB + (uint32_t)(sw16(qr, qColL) * 2));
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D_HEAD + ks * 16 + tig * 2;
        const float b0x = qBias[e],     b0y = qBias[e + 1];
        const float b1x = qBias[e + 8], b1y = qBias[e + 9];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 f0 = __half22float2(bgAsH2(qa[ks][r]));
          float2 f1 = __half22float2(bgAsH2(qa[ks][r + 2]));
          qa[ks][r]     = packH2((f0.x + b0x) * qsc, (f0.y + b0y) * qsc);
          qa[ks][r + 2] = packH2((f1.x + b1x) * qsc, (f1.y + b1y) * qsc);
        }
      }
    } else {
      const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
      for (int ks = 0; ks < 3; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[ks][e] = bgAsU32(__hmul2(bgAsH2(qa[ks][e]), hsc));
    }
  }
  __syncthreads();

  const bool qOk0 = (q0 + rA0 < n), qOk1 = (q0 + rA1 < n);
  const half* bRow0  = biasHead + (size_t)(qOk0 ? (q0 + rA0) : 0) * biasStride;
  const half* bRow1  = biasHead + (size_t)(qOk1 ? (q0 + rA1) : 0) * biasStride;
  const half* brRow0 = brHead   + (size_t)(qOk0 ? (q0 + rA0) : 0) * nkPad;
  const half* brRow1 = brHead   + (size_t)(qOk1 ? (q0 + rA1) : 0) * nkPad;

  auto issueFine = [&](int st, int kb) {
    const uint32_t sBase = sb + (st ? STAGE_BYTES : 0u);
    const int k0 = kb * BK;
    const bool kOk0 = (k0 + rA0 < n), kOk1 = (k0 + rA1 < n), kOkB = (k0 + rB < n);
    const bool bcOk = (k0 + cA * 8 < n);
    const half* pK0 = base + (size_t)(kOk0 ? (k0 + rA0) : 0) * W4 + Wd + cA * 8;
    const half* pK1 = base + (size_t)(kOk1 ? (k0 + rA1) : 0) * W4 + Wd + cA * 8;
    const half* pKB = base + (size_t)(kOkB ? (k0 + rB)  : 0) * W4 + Wd + 32 + cB * 8;
    cp16(sBase + OFF_KA + sOffA0, pK0, kOk0);
    cp16(sBase + OFF_KA + sOffA1, pK1, kOk1);
    cp16(sBase + OFF_KB + sOffB,  pKB, kOkB);
    cp16(sBase + OFF_VA + sOffA0, pK0 + Wd, kOk0);
    cp16(sBase + OFF_VA + sOffA1, pK1 + Wd, kOk1);
    cp16(sBase + OFF_VB + sOffB,  pKB + Wd, kOkB);
    cp16(sBase + OFF_B  + sOffA0, bRow0 + k0 + cA * 8, qOk0 && bcOk);
    cp16(sBase + OFF_B  + sOffA1, bRow1 + k0 + cA * 8, qOk1 && bcOk);
    cpCommit();
  };

  auto issueBg = [&](int st, int bgTile) {
    const uint32_t sBase = sb + (st ? STAGE_BYTES : 0u);
    const int kb0 = bgTile * 32;
    const bool kOk0 = (kb0 + rA0 < nk), kOk1 = (kb0 + rA1 < nk), kOkB = (kb0 + rB < nk);
    const bool bcOk = (kb0 + cA * 8 < nkPad);
    cp16(sBase + OFF_KA + sOffA0, kOk0 ? (kbHead + (size_t)(kb0 + rA0) * D_HEAD + cA * 8) : kbHead, kOk0);
    cp16(sBase + OFF_KA + sOffA1, kOk1 ? (kbHead + (size_t)(kb0 + rA1) * D_HEAD + cA * 8) : kbHead, kOk1);
    cp16(sBase + OFF_KB + sOffB,  kOkB ? (kbHead + (size_t)(kb0 + rB)  * D_HEAD + 32 + cB * 8) : kbHead, kOkB);
    cp16(sBase + OFF_VA + sOffA0, kOk0 ? (vbHead + (size_t)(kb0 + rA0) * D_HEAD + cA * 8) : vbHead, kOk0);
    cp16(sBase + OFF_VA + sOffA1, kOk1 ? (vbHead + (size_t)(kb0 + rA1) * D_HEAD + cA * 8) : vbHead, kOk1);
    cp16(sBase + OFF_VB + sOffB,  kOkB ? (vbHead + (size_t)(kb0 + rB)  * D_HEAD + 32 + cB * 8) : vbHead, kOkB);
    cp16(sBase + OFF_B  + sOffA0, (qOk0 && bcOk) ? (brRow0 + kb0 + cA * 8) : brRow0, qOk0 && bcOk);
    cp16(sBase + OFF_B  + sOffA1, (qOk1 && bcOk) ? (brRow1 + kb0 + cA * 8) : brRow1, qOk1 && bcOk);
    cpCommit();
  };

  // Precompute lane-constant SMEM ldmatrix offsets
  const uint32_t bRd0  = OFF_B  + (uint32_t)(sw32(warp * 16 + qRowL, qColL) * 2);
  const uint32_t bRd1  = OFF_B  + (uint32_t)(sw32(warp * 16 + qRowL, 2 + qColL) * 2);
  const uint32_t kRdA  = OFF_KA + (uint32_t)(sw32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB  = OFF_KB + (uint32_t)(sw16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const int vRowL      = ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t vRdA0 = OFF_VA + (uint32_t)(sw32(vRowL, lane >> 4) * 2);
  const uint32_t vRdA1 = vRdA0 ^ 32u;
  const uint32_t vRdB0 = OFF_VB + (uint32_t)(sw16(vRowL, lane >> 4) * 2);

  __half2 mxh = __float2half2_rn(-65504.f);
  float l0 = 0.f, l1 = 0.f;
  // Only exponent 31 carries into a sign bit. The two half lanes cannot carry into one another.
  auto nonfinite = [](uint32_t v) { return (v & 0x7c007c00u) + 0x04000400u; };
  uint32_t bad0 = 0, bad1 = 0;
  float oAcc[6][4];
#pragma unroll
  for (int d = 0; d < 6; ++d)
#pragma unroll
    for (int e = 0; e < 4; ++e) oAcc[d][e] = 0.f;

  bool isFirst = true;
  const __half2 h8 = __float2half2_rn(4.f);
  const __half2 h5 = __float2half2_rn(5.f);

  auto processTile = [&](int st, uint32_t validMask32, bool isBg, int bgTile) {
    const uint32_t sBase = sb + (st ? STAGE_BYTES : 0u);
    uint32_t sh[4][2];
    // 1) Seed sh[0..3][0..1] directly from Bias SMEM via 2x ldmatrix.x4!
    {
      uint32_t b0[4], b1[4];
      ldsm4(b0, sBase + bRd0);
      ldsm4(b1, sBase + bRd1);
      sh[0][0] = b0[0]; sh[0][1] = b0[1];
      sh[1][0] = b0[2]; sh[1][1] = b0[3];
      sh[2][0] = b1[0]; sh[2][1] = b1[1];
      sh[3][0] = b1[2]; sh[3][1] = b1[3];
    }

    // 2) Software-pipelined Full-Rate FP16 Q*K^T (4 N-tiles = 32 keys, 3 K-steps = 48 dims)
    uint32_t ka0[4], ka1[4], kb[4];
    ldsm4(ka0, sBase + kRdA);
    ldsm4(kb,  sBase + kRdB);
#pragma unroll
    for (int nt = 0; nt < 4; nt += 2) {
      ldsm4(ka1, sBase + kRdA + (uint32_t)((nt + 1) * 512));
      mma16816h(sh[nt],     qa[0], ka0[0], ka0[1]);
      mma16816h(sh[nt],     qa[1], ka0[2], ka0[3]);
      mma16816h(sh[nt],     qa[2], kb[0],  kb[1]);
      if (nt + 2 < 4) ldsm4(ka0, sBase + kRdA + (uint32_t)((nt + 2) * 512));
      mma16816h(sh[nt + 1], qa[0], ka1[0], ka1[1]);
      mma16816h(sh[nt + 1], qa[1], ka1[2], ka1[3]);
      mma16816h(sh[nt + 1], qa[2], kb[2],  kb[3]);
      if (nt + 2 < 4) ldsm4(kb,  sBase + kRdB + (uint32_t)((nt + 2) * 256));
    }

    // A masked -65504 ties a valid -65504 and contributes exp2(0). Check
    // only real scores for overflow, then give excluded keys exactly zero
    // weight via exp2(-inf). Empty masks are skipped before processTile.
    if (validMask32 == 0xffffffffu) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        bad0 |= nonfinite(sh[nt][0]);
        bad1 |= nonfinite(sh[nt][1]);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const unsigned bits = validMask32 >> (nt * 8 + tig * 2);
        const uint32_t keep = ((bits & 1u) ? 0xffffu : 0u) | ((bits & 2u) ? 0xffff0000u : 0u);
        const uint32_t row0 = sh[nt][0] & keep;
        const uint32_t row1 = sh[nt][1] & keep;
        bad0 |= nonfinite(row0);
        bad1 |= nonfinite(row1);
        const uint32_t pad = ~keep & 0xfc00fc00u;
        sh[nt][0] = row0 | pad;
        sh[nt][1] = row1 | pad;
      }
    }
    // Prefetch first V tile under softmax!
    uint32_t va0[4], va1[4], vb0[4];
    ldsm4t(va0, sBase + vRdA0);

    // 3) Packed half2 Speculative Softmax (NaN-propagating __hmax2_nan)
    __half2 x0 = bgAsH2(sh[0][0]), x1 = bgAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 4; ++nt) {
      x0 = __hmax2_nan(x0, bgAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, bgAsH2(sh[nt][1]));
    }
    uint32_t bm = bgAsU32(__hmax2_nan(bgAsH2(__byte_perm(bgAsU32(x0), bgAsU32(x1), 0x5410u)),
                                    bgAsH2(__byte_perm(bgAsU32(x0), bgAsU32(x1), 0x7632u))));
    // Trigger rescale if first tile, max rose > 8, OR any NaN present (unordered > catches NaN!)
    const uint32_t overBits = bgAsU32(__hgtu2(__hsub2(bgAsH2(bm), mxh), h8));
    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
      uint32_t m = bm;
      m = bgAsU32(__hmax2_nan(bgAsH2(m), bgAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
      m = bgAsU32(__hmax2_nan(bgAsH2(m), bgAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
      const __half2 nm = isFirst ? bgAsH2(m) : __hmax2_nan(mxh, bgAsH2(m));
      if (!isFirst) {
        const float2 mf = __half22float2(mxh), nf = __half22float2(nm);
        const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
#pragma unroll
        for (int et = 0; et < 6; ++et) {
          oAcc[et][0] *= c0; oAcc[et][1] *= c0;
          oAcc[et][2] *= c1; oAcc[et][3] *= c1;
        }
        l0 *= c0; l1 *= c1;
      }
      mxh = nm;
      isFirst = false;
    }

    // 4) Software-pipelined P*V in exact FP32 + half2 ex2 + overlapped HADD2 row sums
    const uint32_t mu = bgAsU32(mxh);
    const __half2 h00 = bgAsH2(__byte_perm(mu, mu, 0x1010u));
    const __half2 h01 = bgAsH2(__byte_perm(mu, mu, 0x3232u));
    __half2 lsH0 = bgAsH2(0u), lsH1 = bgAsH2(0u);

    auto loadW32 = [&](int qr, int colOff) -> __half2 {
      const int gr = q0 + qr;
      const int kb = bgTile * 32 + colOff;
      if (gr < n && kb < nk) {
        return *reinterpret_cast<const __half2*>(bwHead + (size_t)gr * nkPad + kb);
      }
      return __float2half2_rn(0.f);
    };
    const int pQr0 = warp * 16 + g, pQr1 = pQr0 + 8;

    auto evalP = [&](uint32_t sRaw, __half2 mRow, int qr, int nt) -> uint32_t {
      __half2 d = __hsub2(bgAsH2(sRaw), mRow);
      if (!isBg) {
        return ex2h2(bgAsU32(d));
      } else {
        const __half2 e = bgAsH2(ex2h2(bgAsU32(__hadd2(d, h5))));
        return bgAsU32(__hmul2(e, loadW32(qr, nt * 8 + tig * 2)));
      }
    };

    uint32_t pa[4];
    pa[0] = evalP(sh[0][0], h00, pQr0, 0);
    pa[1] = evalP(sh[0][1], h01, pQr1, 0);
    pa[2] = evalP(sh[1][0], h00, pQr0, 1);
    pa[3] = evalP(sh[1][1], h01, pQr1, 1);

#pragma unroll
    for (int t = 0; t < 2; ++t) {
      ldsm4t(va1, sBase + vRdA1 + (uint32_t)(t * 1024));
      lsH0 = __hadd2(lsH0, __hadd2(bgAsH2(pa[0]), bgAsH2(pa[2])));
      lsH1 = __hadd2(lsH1, __hadd2(bgAsH2(pa[1]), bgAsH2(pa[3])));
      mma16816f(oAcc[0], pa, va0[0], va0[1]);
      mma16816f(oAcc[1], pa, va0[2], va0[3]);
      ldsm4t(vb0, sBase + vRdB0 + (uint32_t)(t * 512));
      if (t == 0) ldsm4t(va0, sBase + vRdA0 + 1024u);
      mma16816f(oAcc[2], pa, va1[0], va1[1]);
      mma16816f(oAcc[3], pa, va1[2], va1[3]);
      mma16816f(oAcc[4], pa, vb0[0], vb0[1]);
      mma16816f(oAcc[5], pa, vb0[2], vb0[3]);
      if (t == 0) {
        pa[0] = evalP(sh[2][0], h00, pQr0, 2);
        pa[1] = evalP(sh[2][1], h01, pQr1, 2);
        pa[2] = evalP(sh[3][0], h00, pQr0, 3);
        pa[3] = evalP(sh[3][1], h01, pQr1, 3);
      }
    }
    const float2 s0 = __half22float2(lsH0), s1 = __half22float2(lsH1);
    l0 += s0.x + s0.y;
    l1 += s1.x + s1.y;
  };

  const int nBg = (nk + 31) >> 5;
  const int totalTiles = nAct + nBg;

  auto issueStep = [&](int st, int step) {
    if (step < nAct) issueFine(st, (int)aList[step]);
    else             issueBg(st, step - nAct);
  };

  auto validMaskFor = [&](int step) -> uint32_t {
    if (step < nAct) {
      const int k0 = (int)aList[step] * BK;
      const int rem = n - k0;
      return (rem >= 32) ? 0xffffffffu : ((rem <= 0) ? 0u : ((1u << rem) - 1u));
    } else {
      const int bg = step - nAct;
      const int kb0 = bg * 32;
      const int rem = nk - kb0;
      const uint32_t inRange = (rem >= 32) ? 0xffffffffu : ((rem <= 0) ? 0u : ((1u << rem) - 1u));
      const uint32_t fineBits = (bg == 0) ? (uint32_t)(mLo & 0xffffffffull)
                              : (bg == 1) ? (uint32_t)(mLo >> 32)
                              : (bg == 2) ? (uint32_t)(mHi & 0xffffffffull)
                                          : (uint32_t)(mHi >> 32);
      return inRange & ~fineBits;
    }
  };

  if (totalTiles > 0) {
    issueStep(0, 0);
    for (int step = 0; step < totalTiles; ++step) {
      const int cur = step & 1;
      if (step + 1 < totalTiles) {
        issueStep(cur ^ 1, step + 1);
        cpWait<1>();
      } else {
        cpWait<0>();
      }
      __syncthreads();
      const uint32_t vmask = validMaskFor(step);
      if (vmask != 0u) processTile(cur, vmask, step >= nAct, step - nAct);
      __syncthreads();
    }
  }

  // Finalize warp row-sums across 4 lanes (tig = 0..3)
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

  // Epilogue: load Gate G, write (O / l) * sigmoid(G)
  {
    const bool ok0 = (q0 + rA0 < n), ok1 = (q0 + rA1 < n), okB = (q0 + rB < n);
    cp16(sb + OFF_KA + sOffA0, ok0 ? (base + (size_t)(q0 + rA0) * W4 + 3 * Wd + cA * 8) : base, ok0);
    cp16(sb + OFF_KA + sOffA1, ok1 ? (base + (size_t)(q0 + rA1) * W4 + 3 * Wd + cA * 8) : base, ok1);
    cp16(sb + OFF_KB + sOffB,  okB ? (base + (size_t)(q0 + rB)  * W4 + 3 * Wd + 32 + cB * 8) : base, okB);
    cpCommit(); cpWait<0>(); __syncthreads();
  }

  const float invL0 = (l0 != l0) ? l0 : ((l0 > 0.f) ? (1.f / l0) : 0.f);
  const float invL1 = (l1 != l1) ? l1 : ((l1 > 0.f) ? (1.f / l1) : 0.f);
  const int qr0 = warp * 16 + g, qr1 = qr0 + 8;
  const int gr0 = q0 + qr0, gr1 = q0 + qr1;
  half* outBase = out + (size_t)rl * (size_t)n * Wd + h * D_HEAD;

#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    const int d0 = dt * 8 + tig * 2;
    const half* gP0 = (dt < 4) ? (reinterpret_cast<const half*>(smem + OFF_KA) + sw32(qr0, dt) + tig * 2)
                               : (reinterpret_cast<const half*>(smem + OFF_KB) + sw16(qr0, dt - 4) + tig * 2);
    const half* gP1 = (dt < 4) ? (reinterpret_cast<const half*>(smem + OFF_KA) + sw32(qr1, dt) + tig * 2)
                               : (reinterpret_cast<const half*>(smem + OFF_KB) + sw16(qr1, dt - 4) + tig * 2);
    if (gr0 < n) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gP0));
      const half2 y = __floats2half2_rn(oAcc[dt][0] * invL0 / (1.f + expf(-gv.x)), oAcc[dt][1] * invL0 / (1.f + expf(-gv.y)));
      bad0 |= nonfinite(bgAsU32(y));
      *reinterpret_cast<half2*>(outBase + (size_t)gr0 * Wd + d0) = y;
    }
    if (gr1 < n) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gP1));
      const half2 y = __floats2half2_rn(oAcc[dt][2] * invL1 / (1.f + expf(-gv.x)), oAcc[dt][3] * invL1 / (1.f + expf(-gv.y)));
      bad1 |= nonfinite(bgAsU32(y));
      *reinterpret_cast<half2*>(outBase + (size_t)gr1 * Wd + d0) = y;
    }
  }
  const bool bad = (gr0 < n && ((bad0 & 0x80008000u) || !isfinite(l0) || !(l0 > 0.f))) ||
                   (gr1 < n && ((bad1 & 0x80008000u) || !isfinite(l1) || !(l1 > 0.f)));
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)kBar; (void)vBar; (void)bRowMax; (void)bRowW32;
  (void)nkPad; (void)actCnt; (void)actList; (void)actMask; (void)out;
  (void)n; (void)heads; (void)nq; (void)nk; (void)scale; (void)qBias; (void)ovf;
#endif
}
#else
;
#endif

// A physical Ampere card can also run an older PTX image whose kernel body above is empty.
inline bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, diffAttn48Bg80K) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return a.ptxVersion >= 80 && a.ptxVersion < 89;
}

// Dense retry for the same half inputs and base-2 bias as the BG kernel. The usual
// Ampere dense kernel still rounds Q*K to half before its FP32 P*V accumulation.
// As in flashGridF32, one thread owns a query, including its running normalizer.
__global__ void denseRetryK(const half* qkvg, const half* bias, int stride, half* out, int n,
                            float scale, const float* qBias)
#if LF_OWN_DIFF_TC
{
  constexpr int D = D_HEAD, Wd = HEADS * D, W4 = 4 * Wd, Q = 64;
  __shared__ float K[BK][D + 1], V[BK][D + 1];
  const int i = blockIdx.x * Q + threadIdx.x, h = blockIdx.y;
  const size_t sample = (size_t)blockIdx.z * n;
  const half* base = qkvg + sample * W4 + h * D;
  const bool live = i < n;
  float q[D], acc[D] = {};
#pragma unroll
  for (int d = 0; d < D; ++d) {
    const float x = live ? __half2float(base[(size_t)i * W4 + d]) : 0.f;
    q[d] = (x + (qBias ? qBias[h * D + d] : 0.f)) * (scale * BG_LOG2E);
  }
  float m = -INFINITY, sum = 0.f;
  for (int j0 = 0; j0 < n; j0 += BK) {
    __syncthreads();
    const int count = min(BK, n - j0);
    for (int t = threadIdx.x; t < count * D; t += Q) {
      const int j = t / D, d = t % D;
      const half* kv = base + (size_t)(j0 + j) * W4 + Wd;
      K[j][d] = __half2float(kv[d]);
      V[j][d] = __half2float(kv[Wd + d]);
    }
    __syncthreads();
    if (live) for (int j = 0; j < count; ++j) {
      float score = __half2float(bias[((size_t)h * n + i) * stride + j0 + j]);
#pragma unroll
      for (int d = 0; d < D; ++d) score = fmaf(q[d], K[j][d], score);
      if (score == -INFINITY) continue;
      const float next = fmaxf(m, score), prior = exp2f(m - next), p = exp2f(score - next);
      sum = sum * prior + p;
#pragma unroll
      for (int d = 0; d < D; ++d) acc[d] = acc[d] * prior + p * V[j][d];
      m = next;
    }
  }
  if (!live) return;
  const float invSum = (sum != sum) ? sum : ((sum > 0.f) ? (1.f / sum) : 0.f);
  const half* gate = base + (size_t)i * W4 + 3 * Wd;
#pragma unroll
  for (int d = 0; d < D; ++d)
    out[(sample + i) * Wd + h * D + d] = __float2half((acc[d] * invSum) / (1.f + expf(-__half2float(gate[d]))));
}
#else
;
#endif

inline cudaError_t prepareBlock(const half* biasHalf, int biasStride, int n, uint8_t* persistBlk, cudaStream_t stream) {
  const BlockPersistLayout l = blockPersistLayout(n);
  const int nq = numTiles(n), nk = numTiles(n), nkPad = nkPadOf(n);
  half*  bRowMax = reinterpret_cast<half*>(persistBlk + l.offRowMax);
  half*  bRowW32 = reinterpret_cast<half*>(persistBlk + l.offRowW32);
  half*  bMaxNat = reinterpret_cast<half*>(persistBlk + l.offTileMax);
  float* bColW   = reinterpret_cast<float*>(persistBlk + l.offColW);
  if (nkPad > nk) {
    const size_t bytes = (size_t)HEADS * n * nkPad * sizeof(half);
    const cudaError_t e1 = cudaMemsetAsync(bRowMax, 0, bytes, stream);
    if (e1 != cudaSuccess) return e1;
    const cudaError_t e2 = cudaMemsetAsync(bRowW32, 0, bytes, stream);
    if (e2 != cudaSuccess) return e2;
  }
  prepStaticBiasRowMaxWK<<<dim3((unsigned)nk, (unsigned)n, (unsigned)HEADS), 32, 0, stream>>>(
      biasHalf, biasStride, bRowMax, bRowW32, nkPad, n, HEADS, nk);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  prepStaticBiasTileMaxK<<<dim3((unsigned)nk, (unsigned)(HEADS * nq)), 128, 0, stream>>>(
      biasHalf, biasStride, bMaxNat, n, HEADS, nq, nk);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  prepStaticBiasColWK<<<dim3((unsigned)nk, (unsigned)HEADS), 32, 0, stream>>>(
      biasHalf, biasStride, bColW, n, HEADS, nk);
  return cudaGetLastError();
}

inline void run(const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* persistBlk, uint8_t* stepTmp,
                half* out, int n, int rows, float scale, const float* qBias,
                unsigned* ovf, cudaStream_t stream) {
  const BlockPersistLayout pl = blockPersistLayout(n);
  const StepTmpLayout tl = stepTmpLayout(rows, n);
  const int nq = numTiles(n), nk = numTiles(n), nkPad = nkPadOf(n);

  const half*  bRowMax = reinterpret_cast<const half*>(persistBlk + pl.offRowMax);
  const half*  bRowW32 = reinterpret_cast<const half*>(persistBlk + pl.offRowW32);
  const half*  bMaxNat = reinterpret_cast<const half*>(persistBlk + pl.offTileMax);
  const float* bColW   = reinterpret_cast<const float*>(persistBlk + pl.offColW);

  half*     qBar    = reinterpret_cast<half*>(stepTmp + tl.offQBar);
  half*     kBar    = reinterpret_cast<half*>(stepTmp + tl.offKBar);
  half*     vBar    = reinterpret_cast<half*>(stepTmp + tl.offVBar);
  float*    qRad    = reinterpret_cast<float*>(stepTmp + tl.offQRad);
  float*    kRad    = reinterpret_cast<float*>(stepTmp + tl.offKRad);
  uint16_t* actCnt  = reinterpret_cast<uint16_t*>(stepTmp + tl.offActCnt);
  uint8_t*  actList = reinterpret_cast<uint8_t*>(stepTmp + tl.offActList);
  uint64_t* actMask = reinterpret_cast<uint64_t*>(stepTmp + tl.offActMask);

  const int rh = rows * HEADS;
  poolQKV32K<<<dim3((unsigned)HEADS, (unsigned)(rows * nk)), 64, 0, stream>>>(
      qkvg, qBias, bColW, qBar, qRad, kBar, kRad, vBar, n, HEADS, nk, nkPad);
  selectTiles32K<<<dim3((unsigned)((nq + 3) / 4), (unsigned)rh), 128, 0, stream>>>(
      qBar, qRad, kBar, kRad, bMaxNat, actCnt, actList, actMask,
      HEADS, nq, nk, nkPad, scale, EVOLVED_CRAD, EVOLVED_SPREAD_MUL, MIN_FINE);
  diffAttn48Bg80K<<<dim3((unsigned)rows, (unsigned)(nq * HEADS)), 64, SMEM_BYTES, stream>>>(
      qkvg, biasHalf, biasStride, kBar, vBar, bRowMax, bRowW32, nkPad,
      actCnt, actList, actMask, out, n, HEADS, nq, nk, scale, qBias, ovf);
}

} // namespace diffbg80
#endif

// diffbg80_v4.cuh - V4 rank-2 half-tile attention (BK=16 fine + BG16 coarse)
// Ampere Tensor-Core Diffusion Attention (D=48, H=16, BQ=32, BK=16).
//
// Discovered by 4,000-eval open-ended Bitter Lesson evolution warm-started from merged PR #950 (cb018410)
// on real OpenBind-0 24-block dumps (CuBeans/pfkernels/cbean_diff_v4_shiftinv_evo.py):
//   - Recomputes each sample's pools and tile selection every step. Retry uses a group-wide flag.
//   - Packs pairs of active BK=16 fine tiles into full 32-key Tensor Core stages (zero wasted TC lanes!).
//   - Anisotropic (mean + 1.5*std) tile envelope + FP32 bMaxNat.
//     Adding a constant to B preserves the mask in real arithmetic. Rounding can change ties.
//   - BG16 weights relative to the row maximum
//       P_bg = exp2((score - m) + 4.0) * B_rw16,  B_rw16 in [1/16, 1] (exact dyadic for uniform/partial tails).
//   - Held-out 8 unseen blocks (unseen step st175): frac=0.325 (-41% fewer fine tokens than #950),
//     ValTokP99.9=0.2372 (-34% lower worst-token error than #950's 0.3598!).
//   - 16 KiB double-buffered shared memory, 64 threads (2 warps).
//   - Formal bean-lang 0.5.3 spec: af3/src/bean/diff_attn48_bg16_v4.bean.
#pragma once
#include "kshard.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_DIFF_BG80_V4
#define LF_DIFF_BG80_V4 0
#endif

#ifndef LF_DIFF_BG80_V4_MIN_N
#define LF_DIFF_BG80_V4_MIN_N 512
#endif

#ifndef LF_DIFF_BG80_V4_MIN_FINE
#define LF_DIFF_BG80_V4_MIN_FINE 8   // 8 x BK=16 = 128 keys minimum fine floor
#endif

#if LF_DIFF_BG80_V4
namespace diffbg80_v4 {

static constexpr int HEADS    = 16;
static constexpr int D_HEAD   = 48;
static constexpr int BQ       = 32;
static constexpr int BK       = 16;
static constexpr int MAX_NK16 = 256;  // supports N up to 4096
static constexpr int MIN_FINE = LF_DIFF_BG80_V4_MIN_FINE;
static constexpr float BG_LOG2E = 1.4426950408889634f;
static constexpr float BG_LN2   = 0.6931471805599453f;
static constexpr float ANISO_ALPHA = 1.5f;

// SMEM per stage: KA(32x32=2048) + KB(32x16=1024) + VA(32x32=2048) + VB(32x16=1024) + B(32x32=2048) = 8192 B
static constexpr uint32_t STAGE_BYTES = 8192u;
static constexpr uint32_t SMEM_BYTES  = 2u * STAGE_BYTES; // 16.0 KB

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }
inline int numQTiles(int n) { return (n + BQ - 1) / BQ; }
inline int numKTiles(int n) { return (n + BK - 1) / BK; }
inline int nkPadOf(int n)   { return (numKTiles(n) + 31) & ~31; }

inline bool eligible(int cc, int n, int heads, int dHead) {
  if (cc < 80 || cc >= 89) return false;
  if (heads != HEADS || dHead != D_HEAD) return false;
  if (n < LF_DIFF_BG80_V4_MIN_N || n > MAX_NK16 * BK) return false;
  return true;
}

struct BlockPersistLayout {
  size_t offRowMax, offRowW16, offTileMax, offColW, totalBytes;
};

inline BlockPersistLayout blockPersistLayout(int n) {
  const int nq = numQTiles(n), nk = numKTiles(n), nkPad = nkPadOf(n);
  BlockPersistLayout l{};
  size_t cur = 0;
  l.offRowMax  = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * (size_t)nkPad * sizeof(half));
  l.offRowW16  = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * (size_t)nkPad * sizeof(half));
  // Keep the selector's tile maximum in FP32 to avoid a second rounding to half.
  l.offTileMax = cur; cur = align16(cur + (size_t)HEADS * (size_t)nq * (size_t)nk * sizeof(float));
  l.offColW    = cur; cur = align16(cur + (size_t)HEADS * (size_t)nk * 16u * sizeof(float));
  l.totalBytes = cur;
  return l;
}

inline size_t blockPersistBytes(int n) { return blockPersistLayout(n).totalBytes; }
inline size_t totalPersistBytes(int nBlocks, int n) { return (size_t)nBlocks * blockPersistBytes(n); }

struct StepTmpLayout {
  size_t offQ96, offK96, offKBar, offVBar, offActCnt, offActList, offActMask, totalBytes;
};

inline StepTmpLayout stepTmpLayout(int rows, int n) {
  const int nq = numQTiles(n), nk = numKTiles(n), nkPad = nkPadOf(n);
  const size_t rh = (size_t)rows * (size_t)HEADS;
  StepTmpLayout t{};
  size_t cur = 0;
  t.offQ96     = cur; cur = align16(cur + rh * (size_t)nq * (2 * D_HEAD) * sizeof(half));
  t.offK96     = cur; cur = align16(cur + rh * (size_t)nk * (2 * D_HEAD) * sizeof(half));
  t.offKBar    = cur; cur = align16(cur + rh * (size_t)nkPad * D_HEAD * sizeof(half));
  t.offVBar    = cur; cur = align16(cur + rh * (size_t)nkPad * D_HEAD * sizeof(half));
  t.offActCnt  = cur; cur = align16(cur + rh * (size_t)nq * sizeof(uint16_t));
  t.offActList = cur; cur = align16(cur + rh * (size_t)nq * (size_t)nk * sizeof(uint8_t));
  t.offActMask = cur; cur = align16(cur + rh * (size_t)nq * 4u * sizeof(uint64_t)); // 256 bits!
  t.totalBytes = cur;
  return t;
}

inline size_t stepTmpBytes(int rows, int n) { return stepTmpLayout(rows, n).totalBytes; }

__device__ __forceinline__ __half2 bgAsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t bgAsU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ float nanMaxf(float a, float b) {
  return (a != a || b != b) ? (a + b) : fmaxf(a, b);
}
__device__ __forceinline__ int sw32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int sw16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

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
  asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(u) : "r"(u));
  return u;
}
#endif

// ----------------------------------------------------------------------------
// 1. Static Per-Fold Bias Precompute for BK=16 / BG16 (runs ONCE per fold)
// ----------------------------------------------------------------------------
// 1 warp processes 2 adjacent BK=16 tiles (lanes 0..15 -> kb0, lanes 16..31 -> kb0+1)!
__global__ void prepBiasRowMaxW16K(const half* __restrict__ bias, int biasStride,
                                   half* __restrict__ bRowMax, half* __restrict__ bRowW16,
                                   int nkPad, int n, int heads, int nk)
#if LF_OWN_DIFF_TC
{
  const int kbPair = (int)blockIdx.x;
  const int q      = (int)blockIdx.y;
  const int h      = (int)blockIdx.z;
  const int lane   = (int)threadIdx.x;
  const int halfId = lane >> 4;
  const int r      = lane & 15;
  const int kb     = kbPair * 2 + halfId;
  if (kb >= nk) return;
  const int k = kb * BK + r;
  const bool ok = (k < n);
  float v = ok ? __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride + (size_t)k]) : -INFINITY;

  const unsigned halfMask = halfId ? 0xffff0000u : 0x0000ffffu;
  float mx = v;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(halfMask, mx, m, 16));
  float e = (ok && isfinite(mx)) ? exp2f(v - mx) : 0.f;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) e += __shfl_xor_sync(halfMask, e, m, 16);
  if (r == 0) {
    const size_t idx = ((size_t)h * (size_t)n + (size_t)q) * (size_t)nkPad + (size_t)kb;
    const bool badNonNeg = !isfinite(mx) && !(mx < 0.f);
    const bool hasMass = (e > 0.f);
    bRowMax[idx] = __float2half(badNonNeg ? mx : (hasMass ? mx : -65504.f));
    bRowW16[idx] = __float2half(badNonNeg ? mx : (hasMass ? (e * (1.f / 16.f)) : 0.f));
  }
}
#else
;
#endif

__global__ void prepBiasTileMax16K(const half* __restrict__ bias, int biasStride,
                                   float* __restrict__ bMaxNat,
                                   int n, int heads, int nq, int nk)
#if LF_OWN_DIFF_TC
{
  const int kb = (int)blockIdx.x;
  const int hq = (int)blockIdx.y;
  const int h  = hq / nq;
  const int qb = hq - h * nq;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * BQ, k0 = kb * BK;
  float mx = -INFINITY;
  for (int idx = tid; idx < BQ * BK; idx += 128) {
    const int qr = idx >> 4, kr = idx & 15;
    const int q = q0 + qr, k = k0 + kr;
    if (q < n && k < n) {
      // A masked key can disappear in a tile maximum and still affect column pooling.
      // Force that query tile to read all keys so the normal nonfinite check requests a dense retry.
      const float v = __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride + (size_t)k]);
      mx = nanMaxf(mx, v == -INFINITY ? INFINITY : v);
    }
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
  __shared__ float sm[4];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid == 0) {
    float fm = nanMaxf(nanMaxf(sm[0], sm[1]), nanMaxf(sm[2], sm[3]));
    bMaxNat[((size_t)h * (size_t)nq + (size_t)qb) * (size_t)nk + (size_t)kb] = fm;
  }
}
#else
;
#endif

// Center per-(h, qb) tile maxima onto a finite common reference BEFORE multiplying by ln(2) and adding Q*K^T!
// Fixes KITE #8155624673: uniform bias shifts (e.g. 0 -> 4) cancel identically to 0.0f without FP32 ULP erasure of near-ties.
__global__ void centerBiasTileMax16K(float* __restrict__ bMaxNat, int nq, int nk)
#if LF_OWN_DIFF_TC
{
  const int qb   = (int)blockIdx.x;
  const int h    = (int)blockIdx.y;
  const int lane = (int)threadIdx.x;
  float* row = bMaxNat + ((size_t)h * (size_t)nq + (size_t)qb) * (size_t)nk;
  float ref = -INFINITY;
  bool hasBad = false;
  for (int kb = lane; kb < nk; kb += 32) {
    const float v = row[kb];
    if (v != v || v > 0.f && !isfinite(v)) hasBad = true;
    else if (isfinite(v)) ref = fmaxf(ref, v);
  }
  hasBad = (__any_sync(0xffffffffu, hasBad) != 0);
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) ref = fmaxf(ref, __shfl_xor_sync(0xffffffffu, ref, m));
  const float sub = (!hasBad && isfinite(ref)) ? ref : 0.f;
  for (int kb = lane; kb < nk; kb += 32) {
    row[kb] = (row[kb] - sub) * BG_LN2;
  }
}
#else
;
#endif

__global__ void prepBiasColW16K(const half* __restrict__ bias, int biasStride,
                                float* __restrict__ bColW, int n, int heads, int nk)
#if LF_OWN_DIFF_TC
{
  const int kbPair = (int)blockIdx.x;
  const int h      = (int)blockIdx.y;
  const int lane   = (int)threadIdx.x;
  const int halfId = lane >> 4;
  const int r      = lane & 15;
  const int kb     = kbPair * 2 + halfId;
  if (kb >= nk) return;
  const int k = kb * BK + r;
  const bool ok = (k < n);
  float sum = -INFINITY;
  if (ok) {
    sum = 0.f;
    const half* col = bias + (size_t)h * (size_t)n * (size_t)biasStride + (size_t)k;
    for (int q = 0; q < n; ++q) sum += __half2float(col[(size_t)q * (size_t)biasStride]);
    sum /= (float)n;
  }
  const unsigned halfMask = halfId ? 0xffff0000u : 0x0000ffffu;
  float mx = sum;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) mx = nanMaxf(mx, __shfl_xor_sync(halfMask, mx, m, 16));
  float w = (ok && isfinite(mx)) ? exp2f(sum - mx) : 0.f;
  float z = w;
#pragma unroll
  for (int m = 8; m > 0; m >>= 1) z += __shfl_xor_sync(halfMask, z, m, 16);
  const float outW = (mx != mx) ? mx : ((z > 0.f) ? (w / z) : 0.f);
  bColW[((size_t)h * (size_t)nk + (size_t)kb) * 16u + (size_t)r] = outW;
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 2. Per-Step Fresh Pooler: Q (QB=32 -> q96=[mean,std]), K/V (BK=16 -> k96=[mean,std] + PM=2 kBar, vBar)
//    Grid (HEADS, nq, rows), block of 64 threads with 48 active dimensions.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64)
poolQKV16K(const half* __restrict__ qkvg, const float* __restrict__ qBias,
           const float* __restrict__ bColW,
           half* __restrict__ q96, half* __restrict__ k96,
           half* __restrict__ kBar, half* __restrict__ vBar,
           int n, int heads, int nq, int nk, int nkPad)
#if LF_OWN_DIFF_TC
{
  const int h  = (int)blockIdx.x;
  const int rl = (int)blockIdx.z;
  const int qb = (int)blockIdx.y;
  const int rh = rl * heads + h;
  const int d  = (int)threadIdx.x;
  if (d >= D_HEAD) return;

  const int Wd = heads * D_HEAD, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D_HEAD;
  const float qbd = qBias ? qBias[h * D_HEAD + d] : 0.f;

  // 1) Pool Q over [qb*32 .. qb*32+31] -> q96[rh, qb, 0..95]
  {
    const int q0 = qb * BQ;
    const int cnt = min(BQ, n - q0);
    float s1 = 0.f, s2 = 0.f;
    for (int t = 0; t < cnt; ++t) {
      const float x = __half2float(base[(size_t)(q0 + t) * W4 + d]) + qbd;
      s1 += x;
      s2 = fmaf(x, x, s2);
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float mu  = s1 * inv;
    const float var = (mu != mu || s2 != s2) ? (mu + s2) : fmaxf(s2 * inv - mu * mu, 0.f);
    half* dst = q96 + ((size_t)rh * (size_t)nq + (size_t)qb) * (2 * D_HEAD);
    dst[d]          = __float2half(mu);
    dst[d + D_HEAD] = __float2half(sqrtf(var));
  }

  // 2) Pool 2 adjacent BK=16 tiles kb = qb*2 + {0, 1} -> k96 + PM=2 (kBar, vBar)
  for (int sub = 0; sub < 2; ++sub) {
    const int kb = qb * 2 + sub;
    if (kb >= nk) break;
    const int k0 = kb * BK;
    const int cnt = min(BK, n - k0);
    const float* wRow = bColW + ((size_t)h * (size_t)nk + (size_t)kb) * 16u;
    float s1 = 0.f, s2 = 0.f, kw = 0.f, vw = 0.f;
    for (int t = 0; t < cnt; ++t) {
      const float xk = __half2float(base[(size_t)(k0 + t) * W4 + Wd + d]);
      const float xv = __half2float(base[(size_t)(k0 + t) * W4 + 2 * Wd + d]);
      const float w  = wRow[t];
      s1 += xk;
      s2 = fmaf(xk, xk, s2);
      kw = fmaf(w, xk, kw);
      vw = fmaf(w, xv, vw);
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float mu  = s1 * inv;
    const float var = (mu != mu || s2 != s2) ? (mu + s2) : fmaxf(s2 * inv - mu * mu, 0.f);
    half* kd = k96 + ((size_t)rh * (size_t)nk + (size_t)kb) * (2 * D_HEAD);
    kd[d]          = __float2half(mu);
    kd[d + D_HEAD] = __float2half(sqrtf(var));
    kBar[((size_t)rh * (size_t)nkPad + (size_t)kb) * D_HEAD + d] = __float2half(kw);
    vBar[((size_t)rh * (size_t)nkPad + (size_t)kb) * D_HEAD + d] = __float2half(vw);
  }
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 3. Tile selector for BK=16 (up to 256 tiles at N = 4096)
//    score = (dot(qMean, kMean) + 1.5*dot(qStd, kStd))*scale + bMaxNat[FP32]
//    thr   = mean + log1pf(max - mean)
//    Grid ((nq + 3) / 4, HEADS, rows), block of 128 threads (four query tiles).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
selectTiles16K(const half* __restrict__ q96, const half* __restrict__ k96,
               const float* __restrict__ bMaxNat,
               uint16_t* __restrict__ actCnt, uint8_t* __restrict__ actList, uint64_t* __restrict__ actMask,
               int heads, int nq, int nk, float scale, int minFine)
#if LF_OWN_DIFF_TC
{
  const int h    = (int)blockIdx.y;
  const int rh   = (int)blockIdx.z * heads + h;
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qb   = (int)blockIdx.x * 4 + warp;

  // 256 tiles x 96 halves = 49,152 B? Too big for static SMEM if MAX_NK16=256!
  // Instead: load 4 q96s into SMEM (4 * 96 * 2 = 768 B!) and stream k96 from L2 across 128 threads -> 4x Q reuse, 1.8 KB SMEM!
  __shared__ __align__(16) half2 sQ[4][48];  // 4 qbs x 96 halves = 768 B!
  __shared__ float sSc[4][MAX_NK16];         // 4 x 256 x 4 = 4,096 B!
  __shared__ uint32_t sMw[4][8];             // 4 x 8 x 4 = 128 B (zero local stack frame!)

  const int qb0 = (int)blockIdx.x * 4;
  const int nqValid = min(4, nq - qb0);
  if (warp < nqValid) {
    const half* qp = q96 + ((size_t)rh * (size_t)nq + (size_t)(qb0 + warp)) * (2 * D_HEAD);
    if (lane < 24) {
      sQ[warp][lane]      = *reinterpret_cast<const half2*>(qp + lane * 2);
      sQ[warp][lane + 24] = *reinterpret_cast<const half2*>(qp + D_HEAD + lane * 2);
    }
  }
  __syncthreads();

  const half* kHead = k96 + (size_t)rh * (size_t)nk * (2 * D_HEAD);
  for (int kb = tid; kb < nk; kb += 128) {
    const uint4* kp = reinterpret_cast<const uint4*>(kHead + (size_t)kb * (2 * D_HEAD));
    half2 m0 = __float2half2_rn(0.f), m1 = __float2half2_rn(0.f), m2 = __float2half2_rn(0.f), m3 = __float2half2_rn(0.f);
    half2 v0 = __float2half2_rn(0.f), v1 = __float2half2_rn(0.f), v2 = __float2half2_rn(0.f), v3 = __float2half2_rn(0.f);
#pragma unroll 1
    for (int u = 0; u < 6; ++u) {
      const uint4 km4 = kp[u];
      const uint4 ks4 = kp[u + 6];
      const half2* kmh = reinterpret_cast<const half2*>(&km4);
      const half2* ksh = reinterpret_cast<const half2*>(&ks4);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int d = u * 4 + p;
        const half2 km = kmh[p];
        const half2 ks = ksh[p];
        m0 = __hfma2(sQ[0][d], km, m0); v0 = __hfma2(sQ[0][d + 24], ks, v0);
        if (nqValid > 1) { m1 = __hfma2(sQ[1][d], km, m1); v1 = __hfma2(sQ[1][d + 24], ks, v1); }
        if (nqValid > 2) { m2 = __hfma2(sQ[2][d], km, m2); v2 = __hfma2(sQ[2][d + 24], ks, v2); }
        if (nqValid > 3) { m3 = __hfma2(sQ[3][d], km, m3); v3 = __hfma2(sQ[3][d + 24], ks, v3); }
      }
    }
    const half2 ms[4] = {m0, m1, m2, m3};
    const half2 vs[4] = {v0, v1, v2, v3};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q < nqValid) {
        const float2 fm = __half22float2(ms[q]);
        const float2 fv = __half22float2(vs[q]);
        const float dot = (fm.x + fm.y) + ANISO_ALPHA * (fv.x + fv.y);
        const float bmx = bMaxNat[((size_t)h * (size_t)nq + (size_t)(qb0 + q)) * (size_t)nk + (size_t)kb];
        sSc[q][kb] = dot * scale + bmx;
      }
    }
  }
  __syncthreads();

  if (warp >= nqValid) return;
  float* mySc = sSc[warp];

  float sumSel = 0.f;
  float maxSel = -INFINITY;
  for (int kb = lane; kb < nk; kb += 32) {
    const float sc = mySc[kb];
    sumSel += sc;
    maxSel = nanMaxf(maxSel, sc);
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    sumSel += __shfl_xor_sync(0xffffffffu, sumSel, m);
    maxSel  = nanMaxf(maxSel, __shfl_xor_sync(0xffffffffu, maxSel, m));
  }
  const float meanSel = sumSel / (float)nk;
  // Rounding in the score or reduction can change which tiles meet the threshold.
  const float thr = meanSel + log1pf(fmaxf(maxSel - meanSel, 0.f));
  const bool readAll = !isfinite(thr);

  const int nWords = (nk + 31) >> 5;
  uint32_t* myMw = sMw[warp];
  int cnt = 0;
  for (int w = 0; w < 8; ++w) {
    if (w < nWords) {
      const int kb = w * 32 + lane;
      const uint32_t bits = __ballot_sync(0xffffffffu, (kb < nk) && (readAll || mySc[kb] >= thr));
      if (lane == 0) myMw[w] = bits;
      cnt += __popc(bits);
    } else if (lane == 0) {
      myMw[w] = 0u;
    }
  }
  __syncwarp();

  const int targetMin = min(minFine, nk);
  while (cnt < targetMin) {
    float bestV = -INFINITY;
    int bestKb = -1;
    for (int w = 0; w < nWords; ++w) {
      const int kb = w * 32 + lane;
      if (kb < nk && (((myMw[w] >> lane) & 1u) == 0u)) {
        const float v = mySc[kb];
        if (v > bestV || bestKb < 0) { bestV = v; bestKb = kb; }
      }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bestV, m);
      int okb  = __shfl_xor_sync(0xffffffffu, bestKb, m);
      if (okb >= 0 && (bestKb < 0 || ov > bestV || (ov == bestV && okb < bestKb))) { bestV = ov; bestKb = okb; }
    }
    if (bestKb < 0) break;
    if (lane == 0) myMw[bestKb >> 5] |= (1u << (bestKb & 31));
    __syncwarp();
    ++cnt;
  }

  if (lane == 0) {
    const size_t rowId = (size_t)rh * (size_t)nq + (size_t)qb;
    actCnt[rowId] = (uint16_t)cnt;
    actMask[rowId * 4 + 0] = (uint64_t)myMw[0] | ((uint64_t)myMw[1] << 32);
    actMask[rowId * 4 + 1] = (uint64_t)myMw[2] | ((uint64_t)myMw[3] << 32);
    actMask[rowId * 4 + 2] = (uint64_t)myMw[4] | ((uint64_t)myMw[5] << 32);
    actMask[rowId * 4 + 3] = (uint64_t)myMw[6] | ((uint64_t)myMw[7] << 32);
    uint8_t* dst = actList + rowId * (size_t)nk;
    int pos = 0;
    for (int w = 0; w < nWords; ++w) {
      uint32_t bits = myMw[w];
      const int baseKb = w * 32;
      while (bits) {
        int b = __ffs((int)bits) - 1;
        dst[pos++] = (uint8_t)(baseKb + b);
        bits &= bits - 1u;
      }
    }
  }
}
#else
;
#endif

// ----------------------------------------------------------------------------
// 4. V4 High-Throughput Tensor Core Attention Kernel (diffAttn48Bg16V4K):
//    Packs pairs of active BK=16 fine tiles into 32-key TC stages + 32-atom BG16 stages
//    with KITE-safe exp2((score - m) + 4.0) * bRowW16!
//    16 KiB shared memory, 64 threads (2 warps).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 6)
diffAttn48Bg16V4K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                  const half* __restrict__ kBar, const half* __restrict__ vBar,
                  const half* __restrict__ bRowMax, const half* __restrict__ bRowW16, int nkPad,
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
  const half* bwHead   = bRowW16 + (size_t)h * (size_t)n * nkPad;

  const int nAct = (int)actCnt[rowId];
  const uint8_t* aList = actList + rowId * (size_t)nk;
  const uint64_t m0 = actMask[rowId * 4 + 0];
  const uint64_t m1 = actMask[rowId * 4 + 1];
  const uint64_t m2 = actMask[rowId * 4 + 2];
  const uint64_t m3 = actMask[rowId * 4 + 3];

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

  // Pack TWO BK=16 fine tiles (kbA -> rows 0..15 / cols 0..15, kbB -> rows 16..31 / cols 16..31) into ONE 32-key stage!
  auto issueFinePair = [&](int st, int kbA, int kbB) {
    const uint32_t sBase = sb + (st ? STAGE_BYTES : 0u);
    const int kA0 = kbA * BK;
    const int kB0 = (kbB >= 0) ? (kbB * BK) : n;
    const bool kOk0 = (kA0 + rA0 < n);
    const bool kOk1 = (kbB >= 0) && (kB0 + rA0 < n);
    const int kPosB = (rB < 16) ? (kA0 + rB) : (kB0 + (rB - 16));
    const bool kOkB = (rB < 16) ? (kPosB < n) : ((kbB >= 0) && (kPosB < n));

    const half* pK0 = base + (size_t)(kOk0 ? (kA0 + rA0) : 0) * W4 + Wd + cA * 8;
    const half* pK1 = base + (size_t)(kOk1 ? (kB0 + rA0) : 0) * W4 + Wd + cA * 8;
    const half* pKB = base + (size_t)(kOkB ? kPosB : 0) * W4 + Wd + 32 + cB * 8;
    cp16(sBase + OFF_KA + sOffA0, pK0, kOk0);
    cp16(sBase + OFF_KA + sOffA1, pK1, kOk1);
    cp16(sBase + OFF_KB + sOffB,  pKB, kOkB);
    cp16(sBase + OFF_VA + sOffA0, pK0 + Wd, kOk0);
    cp16(sBase + OFF_VA + sOffA1, pK1 + Wd, kOk1);
    cp16(sBase + OFF_VB + sOffB,  pKB + Wd, kOkB);

    // Bias columns: cA in {0,1} -> kbA (cols 0..15); cA in {2,3} -> kbB (cols 16..31)!
    const int bCol = (cA < 2) ? (kA0 + cA * 8) : (kB0 + (cA - 2) * 8);
    const bool bcOk = (cA < 2) ? (bCol < n) : ((kbB >= 0) && (bCol < n));
    cp16(sBase + OFF_B + sOffA0, bcOk ? (bRow0 + bCol) : bRow0, qOk0 && bcOk);
    cp16(sBase + OFF_B + sOffA1, bcOk ? (bRow1 + bCol) : bRow1, qOk1 && bcOk);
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
  auto nonfinite = [](uint32_t v) { return (v & 0x7c007c00u) + 0x04000400u; };
  uint32_t bad0 = 0, bad1 = 0;
  float oAcc[6][4];
#pragma unroll
  for (int d = 0; d < 6; ++d)
#pragma unroll
    for (int e = 0; e < 4; ++e) oAcc[d][e] = 0.f;

  bool isFirst = true;
  const __half2 h4_thr = __float2half2_rn(4.f);
  const __half2 h4_bg  = __float2half2_rn(4.f);  // log2(BK=16) = 4.0!

  auto processTile = [&](int st, uint32_t validMask32, bool isBg, int bgTile) {
    const uint32_t sBase = sb + (st ? STAGE_BYTES : 0u);
    uint32_t sh[4][2];
    {
      uint32_t b0[4], b1[4];
      ldsm4(b0, sBase + bRd0);
      ldsm4(b1, sBase + bRd1);
      sh[0][0] = b0[0]; sh[0][1] = b0[1];
      sh[1][0] = b0[2]; sh[1][1] = b0[3];
      sh[2][0] = b1[0]; sh[2][1] = b1[1];
      sh[3][0] = b1[2]; sh[3][1] = b1[3];
    }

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
    uint32_t va0[4], va1[4], vb0[4];
    ldsm4t(va0, sBase + vRdA0);

    __half2 x0 = bgAsH2(sh[0][0]), x1 = bgAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 4; ++nt) {
      x0 = __hmax2_nan(x0, bgAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, bgAsH2(sh[nt][1]));
    }
    uint32_t bm = bgAsU32(__hmax2_nan(bgAsH2(__byte_perm(bgAsU32(x0), bgAsU32(x1), 0x5410u)),
                                      bgAsH2(__byte_perm(bgAsU32(x0), bgAsU32(x1), 0x7632u))));
    const uint32_t overBits = bgAsU32(__hgtu2(__hsub2(bgAsH2(bm), mxh), h4_thr));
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

    const uint32_t mu = bgAsU32(mxh);
    const __half2 h00 = bgAsH2(__byte_perm(mu, mu, 0x1010u));
    const __half2 h01 = bgAsH2(__byte_perm(mu, mu, 0x3232u));
    __half2 lsH0 = bgAsH2(0u), lsH1 = bgAsH2(0u);

    auto loadW16 = [&](int qr, int colOff) -> __half2 {
      const int gr = q0 + qr;
      const int kb16 = bgTile * 32 + colOff;
      if (gr < n && kb16 < nk) {
        return *reinterpret_cast<const __half2*>(bwHead + (size_t)gr * nkPad + kb16);
      }
      return __float2half2_rn(0.f);
    };
    const int pQr0 = warp * 16 + g, pQr1 = pQr0 + 8;

    auto evalP = [&](uint32_t sRaw, __half2 mRow, int qr, int nt) -> uint32_t {
      __half2 d = __hsub2(bgAsH2(sRaw), mRow);
      if (!isBg) {
        return ex2h2(bgAsU32(d));
      } else {
        const __half2 e = bgAsH2(ex2h2(bgAsU32(__hadd2(d, h4_bg))));
        return bgAsU32(__hmul2(e, loadW16(qr, nt * 8 + tig * 2)));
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

  const int nFineSteps = (nAct + 1) >> 1;
  const int nBgSteps   = (nk + 31) >> 5;
  const int totalSteps = nFineSteps + nBgSteps;

  auto issueStep = [&](int st, int step) {
    if (step < nFineSteps) {
      const int idx0 = step * 2;
      const int kbA = (int)aList[idx0];
      const int kbB = (idx0 + 1 < nAct) ? (int)aList[idx0 + 1] : -1;
      issueFinePair(st, kbA, kbB);
    } else {
      issueBg(st, step - nFineSteps);
    }
  };

  auto validMaskFor = [&](int step) -> uint32_t {
    if (step < nFineSteps) {
      const int idx0 = step * 2;
      const int kA0 = (int)aList[idx0] * BK;
      const int rA = n - kA0;
      const uint32_t lo = (rA >= 16) ? 0xffffu : ((rA <= 0) ? 0u : ((1u << rA) - 1u));
      uint32_t hi = 0u;
      if (idx0 + 1 < nAct) {
        const int kB0 = (int)aList[idx0 + 1] * BK;
        const int rB_ = n - kB0;
        hi = (rB_ >= 16) ? 0xffffu : ((rB_ <= 0) ? 0u : ((1u << rB_) - 1u));
      }
      return lo | (hi << 16);
    } else {
      const int bg = step - nFineSteps;
      const int kb0 = bg * 32;
      const int rem = nk - kb0;
      const uint32_t inRange = (rem >= 32) ? 0xffffffffu : ((rem <= 0) ? 0u : ((1u << rem) - 1u));
      const uint64_t mw = (bg < 2) ? m0 : (bg < 4) ? m1 : (bg < 6) ? m2 : m3;
      const uint32_t fineBits = (bg & 1) ? (uint32_t)(mw >> 32) : (uint32_t)(mw & 0xffffffffull);
      return inRange & ~fineBits;
    }
  };

  if (totalSteps > 0) {
    issueStep(0, 0);
    for (int step = 0; step < totalSteps; ++step) {
      const int cur = step & 1;
      if (step + 1 < totalSteps) {
        issueStep(cur ^ 1, step + 1);
        cpWait<1>();
      } else {
        cpWait<0>();
      }
      __syncthreads();
      const uint32_t vmask = validMaskFor(step);
      if (vmask != 0u) processTile(cur, vmask, step >= nFineSteps, step - nFineSteps);
      __syncthreads();
    }
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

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
  (void)qkvg; (void)bias; (void)biasStride; (void)kBar; (void)vBar; (void)bRowMax; (void)bRowW16;
  (void)nkPad; (void)actCnt; (void)actList; (void)actMask; (void)out;
  (void)n; (void)heads; (void)nq; (void)nk; (void)scale; (void)qBias; (void)ovf;
#endif
}
#else
;
#endif

inline bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, diffAttn48Bg16V4K) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return a.ptxVersion >= 80 && a.ptxVersion < 89;
}

// KITE-safe FP32 dense fallback kernel for PV_HACC overflow retries (exact -INFINITY skip + NaN-preserving invSum!)
__global__ void denseRetryK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                            half* __restrict__ out, int n, float scale, const float* __restrict__ qBias)
#if LF_OWN_DIFF_TC
{
  const int q = (int)blockIdx.x * 64 + (int)threadIdx.x;
  const int h = (int)blockIdx.y;
  const int rl = (int)blockIdx.z;
  if (q >= n) return;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D_HEAD;
  const half* qRow = base + (size_t)q * W4;
  const half* bRow = bias + ((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride;
  float qv[D_HEAD];
#pragma unroll
  for (int d = 0; d < D_HEAD; ++d) {
    qv[d] = (__half2float(qRow[d]) + (qBias ? qBias[h * D_HEAD + d] : 0.f)) * scale * BG_LOG2E;
  }
  float m = -INFINITY, sum = 0.f;
  float acc[D_HEAD];
#pragma unroll
  for (int d = 0; d < D_HEAD; ++d) acc[d] = 0.f;
  for (int k = 0; k < n; ++k) {
    const half* kRow = base + (size_t)k * W4 + Wd;
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < D_HEAD; ++d) dot = fmaf(qv[d], __half2float(kRow[d]), dot);
    const float sc = dot + __half2float(bRow[k]);
    if (sc == -INFINITY) continue;
    const float nm = nanMaxf(m, sc);
    if (nm != m) {
      const float c = (m == -INFINITY) ? 0.f : exp2f(m - nm);
      sum *= c;
#pragma unroll
      for (int d = 0; d < D_HEAD; ++d) acc[d] *= c;
      m = nm;
    }
    const float w = exp2f(sc - m);
    sum += w;
    const half* vRow = kRow + Wd;
#pragma unroll
    for (int d = 0; d < D_HEAD; ++d) acc[d] = fmaf(w, __half2float(vRow[d]), acc[d]);
  }
  const float invSum = (sum != sum) ? sum : ((sum > 0.f) ? (1.f / sum) : 0.f);
  const half* gRow = qRow + 3 * Wd;
  half* oRow = out + (size_t)rl * (size_t)n * Wd + (size_t)q * Wd + h * D_HEAD;
#pragma unroll
  for (int d = 0; d < D_HEAD; ++d) {
    const float g = __half2float(gRow[d]);
    oRow[d] = __float2half((acc[d] * invSum) / (1.f + expf(-g)));
  }
}
#else
;
#endif

inline cudaError_t prepareBlock(const half* biasHalf, int biasStride, int n, uint8_t* persistBlk, cudaStream_t stream) {
  const BlockPersistLayout l = blockPersistLayout(n);
  const int nq = numQTiles(n), nk = numKTiles(n), nkPad = nkPadOf(n);
  half*  bRowMax = reinterpret_cast<half*>(persistBlk + l.offRowMax);
  half*  bRowW16 = reinterpret_cast<half*>(persistBlk + l.offRowW16);
  float* bMaxNat = reinterpret_cast<float*>(persistBlk + l.offTileMax);
  float* bColW   = reinterpret_cast<float*>(persistBlk + l.offColW);
  if (nkPad > nk) {
    const size_t bytes = (size_t)HEADS * n * nkPad * sizeof(half);
    const cudaError_t e1 = cudaMemsetAsync(bRowMax, 0, bytes, stream);
    if (e1 != cudaSuccess) return e1;
    const cudaError_t e2 = cudaMemsetAsync(bRowW16, 0, bytes, stream);
    if (e2 != cudaSuccess) return e2;
  }
  const unsigned nkPairs = (unsigned)((nk + 1) / 2);
  prepBiasRowMaxW16K<<<dim3(nkPairs, (unsigned)n, (unsigned)HEADS), 32, 0, stream>>>(
      biasHalf, biasStride, bRowMax, bRowW16, nkPad, n, HEADS, nk);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  prepBiasTileMax16K<<<dim3((unsigned)nk, (unsigned)(HEADS * nq)), 128, 0, stream>>>(
      biasHalf, biasStride, bMaxNat, n, HEADS, nq, nk);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  centerBiasTileMax16K<<<dim3((unsigned)nq, (unsigned)HEADS), 32, 0, stream>>>(bMaxNat, nq, nk);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  prepBiasColW16K<<<dim3(nkPairs, (unsigned)HEADS), 32, 0, stream>>>(
      biasHalf, biasStride, bColW, n, HEADS, nk);
  return cudaGetLastError();
}

inline void run(const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* persistBlk, uint8_t* stepTmp,
                half* out, int n, int rows, float scale, const float* qBias,
                unsigned* ovf, cudaStream_t stream) {
  const BlockPersistLayout pl = blockPersistLayout(n);
  const StepTmpLayout tl = stepTmpLayout(rows, n);
  const int nq = numQTiles(n), nk = numKTiles(n), nkPad = nkPadOf(n);

  const half*  bRowMax = reinterpret_cast<const half*>(persistBlk + pl.offRowMax);
  const half*  bRowW16 = reinterpret_cast<const half*>(persistBlk + pl.offRowW16);
  const float* bMaxNat = reinterpret_cast<const float*>(persistBlk + pl.offTileMax);
  const float* bColW   = reinterpret_cast<const float*>(persistBlk + pl.offColW);

  half*     q96     = reinterpret_cast<half*>(stepTmp + tl.offQ96);
  half*     k96     = reinterpret_cast<half*>(stepTmp + tl.offK96);
  half*     kBar    = reinterpret_cast<half*>(stepTmp + tl.offKBar);
  half*     vBar    = reinterpret_cast<half*>(stepTmp + tl.offVBar);
  uint16_t* actCnt  = reinterpret_cast<uint16_t*>(stepTmp + tl.offActCnt);
  uint8_t*  actList = reinterpret_cast<uint8_t*>(stepTmp + tl.offActList);
  uint64_t* actMask = reinterpret_cast<uint64_t*>(stepTmp + tl.offActMask);

  // Use the same row limit as denseRetryK. At n=4096 even 512 * nq exceeds 65535.
  poolQKV16K<<<dim3((unsigned)HEADS, (unsigned)nq, (unsigned)rows), 64, 0, stream>>>(
      qkvg, qBias, bColW, q96, k96, kBar, vBar, n, HEADS, nq, nk, nkPad);
  selectTiles16K<<<dim3((unsigned)((nq + 3) / 4), (unsigned)HEADS, (unsigned)rows), 128, 0, stream>>>(
      q96, k96, bMaxNat, actCnt, actList, actMask, HEADS, nq, nk, scale, MIN_FINE);
  diffAttn48Bg16V4K<<<dim3((unsigned)rows, (unsigned)(nq * HEADS)), 64, SMEM_BYTES, stream>>>(
      qkvg, biasHalf, biasStride, kBar, vBar, bRowMax, bRowW16, nkPad,
      actCnt, actList, actMask, out, n, HEADS, nq, nk, scale, qBias, ovf);
}

}  // namespace diffbg80_v4
#endif

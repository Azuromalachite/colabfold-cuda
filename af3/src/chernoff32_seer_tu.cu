// chernoff32_seer_tu.cu - Anisotropic Box-Chernoff + Log-Sum-Exp Bias + Log-Value-RMS
// native BK=32 selector and 3-stage sparse attention kernel for sm_80/sm_86/sm_89/sm_120/sm_121.
// Empty TU when LF_CHERNOFF32_SEER == 0.
#include "chernoff32_seer.h"
#if LF_CHERNOFF32_SEER
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif

namespace chernoff32_seer {

static_assert(SMEM == 49152 && (size_t)MINB * (SMEM + 1024) <= 101376, "fits sm_80/86/89/12x dynamic SMEM for 2 CTAs/SM");
static_assert((size_t)WARPS * RR * 16 * 64 <= 2 * STAGE, "epilogue Os fits stages");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || \
                               __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define CH32_DEV 1
#else
#define CH32_DEV 0
#endif

#if CH32_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t asU32(__nv_bfloat162 b) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&b)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ bool isNonFiniteHalf(half h) { return (__half_as_ushort(h) & 0x7C00u) == 0x7C00u; }
__device__ __forceinline__ bool isNonFiniteFloat(float f) { return (__float_as_uint(f) & 0x7F800000u) == 0x7F800000u; }

__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpAsync16A(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ __half2 f2h2_rd(float x) {
  const __half h = __float2half_rd(x);
  return __half2(h, h);
}
__device__ __forceinline__ int fa2Kv32(int row, int col) {
  return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ int bSwz(int row, int c8) {
  return (c8 ^ ((row >> 1) & 3)) * 8;
}
#endif

// Kernel 1: Single-pass per-row Q/K box statistics (mean + half-width) and log2(||V||_rms).
// Grid: (Tq, rows, (runH + 3) / 4), Block: 128 (4 warps; 1 warp per active head, 32 lanes = 32 dims).
__global__ void __launch_bounds__(128, 4) chernoff32StatsK(
    const half* __restrict__ qkvg, int n, int rows, int heads, int runH,
    int Tq, int Tk, int tileK, float qScaleLog2E, const float* __restrict__ qBias,
    size_t rowStride, size_t posStride,
    half* __restrict__ qMean, half* __restrict__ qHw,
    half* __restrict__ kMean, half* __restrict__ kHw,
    half* __restrict__ logV) {
#if CH32_DEV
  const int qt = (int)blockIdx.x;
  const int row = (int)blockIdx.y;
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int h = (int)blockIdx.z * 4 + warp;
  if (qt >= Tq || row >= rows || h >= runH) return;

  const int Wd = heads * 32;
  const int Wrun = runH * 32;
  const int subTiles = BQ / tileK;
  const half* rowBase = qkvg + (size_t)row * rowStride + (size_t)(h * 32 + lane);
  const float qb = qBias ? qBias[h * 32 + lane] : 0.f;
  bool badQ = qBias ? isNonFiniteFloat(qb) : false;

  float qSum = 0.f, qMin = 1e30f, qMax = -1e30f;
  int qCnt = 0;

  for (int s = 0; s < subTiles; ++s) {
    const int kt = qt * subTiles + s;
    if (kt >= Tk) break;
    const int j0 = kt * tileK;
    const int j1 = min(n, j0 + tileK);
    float kSum = 0.f, kMin = 1e30f, kMax = -1e30f;
    float vSq = 0.f;
    bool badK = false, badV = false;
    int kCnt = 0;

    for (int j = j0; j < j1; j += LF_CHERNOFF32_SEER_STRIDE) {
      const half* p = rowBase + (size_t)j * posStride;
      const half qh = p[0];
      const half kh = p[Wd];
      const half vh = p[2 * Wd];
      if (isNonFiniteHalf(qh)) badQ = true;
      if (isNonFiniteHalf(kh)) badK = true;
      if (isNonFiniteHalf(vh)) badV = true;
      const float qf = __half2float(qh) + qb;
      const float kf = __half2float(kh);
      const float vf = __half2float(vh);
      qSum += qf; qMin = fminf(qMin, qf); qMax = fmaxf(qMax, qf);
      kSum += kf; kMin = fminf(kMin, kf); kMax = fmaxf(kMax, kf);
      vSq = fmaf(vf, vf, vSq);
      ++kCnt;
    }
    qCnt += kCnt;

    const float invK = 1.f / fmaxf((float)kCnt, 1.f);
    const size_t kOutOff = ((size_t)row * (size_t)Tk + (size_t)kt) * (size_t)Wrun + (size_t)(h * 32 + lane);
    if (badK) {
      const half qnan = __ushort_as_half(0x7E00u);
      kMean[kOutOff] = qnan;
      kHw[kOutOff]   = qnan;
    } else {
      kMean[kOutOff] = __float2half_rn(kSum * invK);
      kHw[kOutOff]   = __float2half_rn(0.5f * (kMax - kMin));
    }

    const bool anyBadV = __any_sync(0xffffffffu, badV);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vSq += __shfl_xor_sync(0xffffffffu, vSq, o);
    if (lane == 0) {
      const size_t vOutOff = ((size_t)row * (size_t)Tk + (size_t)kt) * (size_t)runH + (size_t)h;
      if (anyBadV || isNonFiniteFloat(vSq)) {
        logV[vOutOff] = __ushort_as_half(0x7E00u);
      } else {
        logV[vOutOff] = __float2half_rn(0.5f * LOG2E * logf(fmaxf(vSq * invK, 1e-12f)));
      }
    }
  }

  const float invQ = 1.f / fmaxf((float)qCnt, 1.f);
  const size_t qOutOff = ((size_t)row * (size_t)Tq + (size_t)qt) * (size_t)Wrun + (size_t)(h * 32 + lane);
  if (badQ) {
    const half qnan = __ushort_as_half(0x7E00u);
    qMean[qOutOff] = qnan;
    qHw[qOutOff]   = qnan;
  } else {
    qMean[qOutOff] = __float2half_rn((qSum * invQ) * qScaleLog2E);
    qHw[qOutOff]   = __float2half_rn((0.5f * (qMax - qMin)) * qScaleLog2E);
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)heads; (void)runH; (void)Tq; (void)Tk; (void)tileK;
  (void)qScaleLog2E; (void)qBias; (void)rowStride; (void)posStride;
  (void)qMean; (void)qHw; (void)kMean; (void)kHw; (void)logV;
#endif
}

// Kernel 2: Exact base-2 tile Log-Sum-Exp of pair bias[h, q0..q0+128, k0..k0+tileK].
// Grid: (Tq, Tk, runH), Block: 128 (4 warps; 32 lanes = key cols).
__global__ void __launch_bounds__(128, 4) chernoff32BiasLseK(
    const half* __restrict__ bias, int n, int stride, int Tq, int Tk, int tileK,
    float* __restrict__ bLse) {
#if CH32_DEV
  const int qt = (int)blockIdx.x;
  const int kt = (int)blockIdx.y;
  const int h = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q0 = qt * BQ;
  const int k0 = kt * tileK;
  const int qCnt = min(BQ, n - q0);
  const int kCnt = min(tileK, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;

  float mx = -1e30f;
  bool bad = false;
  for (int ql = warp; ql < qCnt; ql += 4) {
    const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
    if (lane < kCnt) {
      const half v = row[lane];
      if (isNonFiniteHalf(v)) bad = true;
      else mx = fmaxf(mx, __half2float(v));
    }
    if (tileK == 64 && lane + 32 < kCnt) {
      const half v = row[lane + 32];
      if (isNonFiniteHalf(v)) bad = true;
      else mx = fmaxf(mx, __half2float(v));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int warpBad = __any_sync(0xffffffffu, bad) ? 1 : 0;

  __shared__ float sMx[4];
  __shared__ int sBad[4];
  if (lane == 0) {
    sMx[warp] = mx;
    sBad[warp] = warpBad;
  }
  __syncthreads();

  const bool anyBad = (sBad[0] | sBad[1] | sBad[2] | sBad[3]) != 0;
  if (anyBad) {
    if (tid == 0) bLse[((size_t)h * (size_t)Tq + (size_t)qt) * (size_t)Tk + (size_t)kt] = __int_as_float(0x7FC00000);
    return;
  }

  const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
  float sum = 0.f;
  for (int ql = warp; ql < qCnt; ql += 4) {
    const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
    if (lane < kCnt) sum += exp2f(__half2float(row[lane]) - mAll);
    if (tileK == 64 && lane + 32 < kCnt) sum += exp2f(__half2float(row[lane + 32]) - mAll);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);

  __shared__ float sSum[4];
  if (lane == 0) sSum[warp] = sum;
  __syncthreads();

  if (tid == 0) {
    const float tot = sSum[0] + sSum[1] + sSum[2] + sSum[3];
    const float invArea = 1.f / fmaxf((float)(qCnt * kCnt), 1.f);
    bLse[((size_t)h * (size_t)Tq + (size_t)qt) * (size_t)Tk + (size_t)kt] =
        mAll + log2f(fmaxf(tot * invArea, 1e-30f));
  }
#else
  (void)bias; (void)n; (void)stride; (void)Tq; (void)Tk; (void)tileK; (void)bLse;
#endif
}

// Kernel 3: Per-(rg2, head) Anisotropic Box-Chernoff + B_LSE + log2||V||_rms selector.
// Computes peak-normalized relative score S_pair(qt, kt) = max_{r in {r0, r1}} (U(r, qt, kt) - max_k' U(r, qt, k'))
// so neither row of the RR=2 CTA is starved, selects Top-K key tiles, and pins query-own, row-own, and short chains.
// Grid: (rg2, runH), Block: 64 (2 warps; 21 KiB static SMEM).
__global__ void __launch_bounds__(64, 4) chernoff32MaskK(
    int n, int rows, int rowBase, int Tq, int Tk, int tileK, int runH, int topK, uint64_t chainFloor,
    const half* __restrict__ qMean, const half* __restrict__ qHw,
    const half* __restrict__ kMean, const half* __restrict__ kHw,
    const half* __restrict__ logV, const float* __restrict__ bLse,
    uint64_t* __restrict__ itemMask) {
#if CH32_DEV
  const int g = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = g * 2;
  const int r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
  const int Wrun = runH * 32;
  const int hOff = h * 32;
  const uint64_t fullM = (Tk >= 64) ? ~0ull : ((1ull << Tk) - 1ull);
  const int kWant = min(max(topK, 4), Tk);
  const size_t bHeadBase = (size_t)h * (size_t)Tq * (size_t)Tk;
  const size_t maskBase = ((size_t)g * (size_t)runH + (size_t)h) * (size_t)Tq;

  __shared__ __align__(4) half sQm[32][34];
  __shared__ __align__(4) half sQh[32][34];
  __shared__ __align__(4) half sKm[64][34];
  __shared__ __align__(4) half sKh[64][34];
  __shared__ float sLv[64];
  __shared__ float sRel[32][64];

  auto loadRow = [&](int r) -> bool {
    bool badLocal = false;
    const int qTot = Tq * 32;
    const size_t qRowBase = (size_t)r * (size_t)Tq * (size_t)Wrun + (size_t)hOff;
    for (int idx = tid; idx < qTot; idx += 64) {
      const int qt = idx >> 5, d = idx & 31;
      const size_t off = qRowBase + (size_t)qt * (size_t)Wrun + (size_t)d;
      const half vm = qMean[off];
      const half vh = qHw[off];
      if (isNonFiniteHalf(vm) || isNonFiniteHalf(vh)) badLocal = true;
      sQm[qt][d] = vm;
      sQh[qt][d] = vh;
    }
    const int kTot = Tk * 32;
    const size_t kRowBase = (size_t)r * (size_t)Tk * (size_t)Wrun + (size_t)hOff;
    for (int idx = tid; idx < kTot; idx += 64) {
      const int kt = idx >> 5, d = idx & 31;
      const size_t off = kRowBase + (size_t)kt * (size_t)Wrun + (size_t)d;
      const half vm = kMean[off];
      const half vh = kHw[off];
      if (isNonFiniteHalf(vm) || isNonFiniteHalf(vh)) badLocal = true;
      sKm[kt][d] = vm;
      sKh[kt][d] = vh;
    }
    if (tid < Tk) {
      const half lv = logV[((size_t)r * (size_t)Tk + (size_t)tid) * (size_t)runH + (size_t)h];
      if (isNonFiniteHalf(lv)) badLocal = true;
      sLv[tid] = __half2float(lv);
    }
    return __syncthreads_or(badLocal) != 0;
  };

  auto scoreTile = [&](int qt, int kt, bool& badS) -> float {
    if (kt >= Tk) return -1e30f;
    const half2* qM2 = reinterpret_cast<const half2*>(&sQm[qt][0]);
    const half2* qH2 = reinterpret_cast<const half2*>(&sQh[qt][0]);
    const half2* kM2 = reinterpret_cast<const half2*>(&sKm[kt][0]);
    const half2* kH2 = reinterpret_cast<const half2*>(&sKh[kt][0]);
    float dot = 0.f, lin = 0.f, box = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 qm = __half22float2(qM2[d]);
      const float2 qh = __half22float2(qH2[d]);
      const float2 km = __half22float2(kM2[d]);
      const float2 kh = __half22float2(kH2[d]);
      dot = fmaf(qm.x, km.x, fmaf(qm.y, km.y, dot));
      lin = fmaf(fabsf(qm.x), kh.x, fmaf(qh.x, fabsf(km.x), lin));
      lin = fmaf(fabsf(qm.y), kh.y, fmaf(qh.y, fabsf(km.y), lin));
      box = fmaf(qh.x, kh.x, fmaf(qh.y, kh.y, box));
    }
    const float bl = bLse[bHeadBase + (size_t)qt * (size_t)Tk + (size_t)kt];
    const float u = fmaf(0.5f, lin, fmaf(0.25f, box, dot)) + bl + sLv[kt];
    if (isNonFiniteFloat(u)) {
      badS = true;
      return 1e30f;
    }
    return u;
  };

  const bool bad0 = loadRow(r0);
  if (!bad0 && kWant < Tk) {
    for (int qt = warp; qt < Tq; qt += 2) {
      bool badS = false;
      const float u0 = scoreTile(qt, lane, badS);
      const float u1 = scoreTile(qt, lane + 32, badS);
      const bool anyBad = __any_sync(0xffffffffu, badS);
      if (anyBad) {
        sRel[qt][lane] = __int_as_float(0x7FC00000);
        sRel[qt][lane + 32] = __int_as_float(0x7FC00000);
      } else {
        float mx = fmaxf(u0, u1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        sRel[qt][lane] = (lane < Tk) ? (u0 - mx) : -1e30f;
        sRel[qt][lane + 32] = (lane + 32 < Tk) ? (u1 - mx) : -1e30f;
      }
    }
  }
  __syncthreads();

  const bool hasSecond = (r1 != r0);
  bool bad1 = false;
  if (hasSecond && !bad0 && kWant < Tk) {
    bad1 = loadRow(r1);
  }
  const bool denseGroup = bad0 || bad1 || (kWant >= Tk);

  const int kRow0 = (rowBase + r0) / tileK;
  const int kRow1 = (rowBase + r1) / tileK;
  const uint64_t rowPin = (1ull << kRow0) | (1ull << kRow1);

  for (int qt = warp; qt < Tq; qt += 2) {
    uint64_t m = 0ull;
    if (denseGroup) {
      m = fullM;
    } else {
      float rem0 = sRel[qt][lane];
      float rem1 = sRel[qt][lane + 32];
      bool badS = isNonFiniteFloat(rem0) || isNonFiniteFloat(rem1);
      if (hasSecond) {
        const float u0 = scoreTile(qt, lane, badS);
        const float u1 = scoreTile(qt, lane + 32, badS);
        if (!__any_sync(0xffffffffu, badS)) {
          float mx = fmaxf(u0, u1);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          if (lane < Tk) rem0 = fmaxf(rem0, u0 - mx);
          if (lane + 32 < Tk) rem1 = fmaxf(rem1, u1 - mx);
        }
      }
      if (__any_sync(0xffffffffu, badS)) {
        m = fullM;
      } else {
        for (int sel = 0; sel < kWant; ++sel) {
          float bestV = (rem1 > rem0) ? rem1 : rem0;
          int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
            if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
          }
          if (bestV <= -1e29f) break;
          m |= (1ull << bestI);
          if (lane == bestI) rem0 = -1e30f;
          if (lane + 32 == bestI) rem1 = -1e30f;
        }
        // Pin query's own overlapping key tiles (exact diagonal protection).
        const int qStart = qt * BQ;
        const int qLast = min(n - 1, qStart + BQ - 1);
        const int kStart = qStart / tileK;
        const int kEnd = qLast / tileK;
        for (int kt = kStart; kt <= kEnd; ++kt) m |= (1ull << kt);
        m = (m | rowPin | chainFloor) & fullM;
        if (__popcll(m) < min(3, Tk)) m = (m | 7ull) & fullM;
      }
    }
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }
#else
  (void)n; (void)rows; (void)rowBase; (void)Tq; (void)Tk; (void)tileK; (void)runH; (void)topK; (void)chainFloor;
  (void)qMean; (void)qHw; (void)kMean; (void)kHw; (void)logV; (void)bLse; (void)itemMask;
#endif
}

// Kernel 4: Native BK=32 3-stage 48 KB SMEM sparse pair attention (BQ=128, RR=2, 2 CTAs/SM = 16 warps/SM).
// Maps 1-to-1 onto per-(rg2, h, qt128) bitmask with zero row-union and zero query-tile-union dilution.
template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flashGrid2RL2Chernoff32K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                          OT* __restrict__ out, int n, int heads, int runH, float scale, const float* __restrict__ qBias,
                          size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                          int sw, unsigned* __restrict__ pvOvf,
                          const uint64_t* __restrict__ itemMask, int Tq, int Tk, int mode64, size_t rg2Off) {
#if CH32_DEV
  constexpr int D = 32, LDK = 32, LDB = BK, NTR = WARPS * 32;
  constexpr float SPEC_RISE = LF_SPEC_RISE16;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out, size_t& rg2Out) {
    const size_t perHead = (rowsTotal + RR - 1) / RR;
    size_t b, qt;
    if (sw > 0) {
      const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
      const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
      const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
      b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
    } else if (sw < 0) {
      b = ((size_t)blockIdx.y % (size_t)runH) * perHead + (size_t)blockIdx.y / (size_t)runH; qt = blockIdx.x;
    } else { b = blockIdx.y; qt = blockIdx.x; }
    hOut = (int)(b / perHead);
    const size_t locPair = b % perHead;
    rg2Out = rg2Off + locPair;
    rlOut = locPair * RR + rg;
    liveOut = rlOut < rowsTotal;
    if (!liveOut) rlOut = rowsTotal - 1;
    q0Out = (int)qt * BQ;
  };

  size_t kvBaseOff, bBaseOff0, rg2Blk;
  uint32_t kDst0, bDst0;
  bool bOk0, bOk1, warpLive;
  int hBlk, q0Blk;
  uint32_t qa[MT][2][4];
  {
    int h, q0; size_t rl, rg2v; bool live;
    decodeBlock(h, rl, live, q0, rg2v);
    hBlk = h; q0Blk = q0; rg2Blk = rg2v;
    const int Wd = heads * D;
    const size_t baseOff = rl * rowStride + (size_t)(h * D);
    const int jj = tr >> 2, kc = (tr & 3) * 8;
    kvBaseOff = baseOff + (size_t)jj * posStride + (size_t)(Wd + kc);
    kDst0 = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(jj, kc) * 2);
    const int qi0 = tid >> 2, c8 = tid & 3;
    bDst0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + (qi0 * LDB + bSwz(qi0, c8)) * 2);
    const int bLiveRows = n - (q0 + qi0);
    bOk0 = 0 < bLiveRows;
    bOk1 = 64 < bLiveRows;
    bBaseOff0 = ((size_t)h * (size_t)n + (size_t)(q0 + qi0)) * (size_t)biasStride + (size_t)(c8 * 8);

    warpLive = (q0 + warp * 16 * MT) < n;
    const half* base = qkvg + baseOff;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e); qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  const int Wd = heads * D;
  const size_t kvStep = (size_t)BK * posStride;
  const size_t bRowStep64 = (size_t)64 * (size_t)biasStride;

  auto issueTile = [&](int t32, uint32_t soff) {
    const int j0 = t32 * BK;
    const size_t kvOff = kvBaseOff + (size_t)t32 * kvStep;
    const size_t bOff0 = bBaseOff0 + (size_t)t32 * BK;
    if (j0 + BK <= n) {
      const half* kp = qkvg + kvOff;
      cpAsync16A(kDst0 + soff, kp);
      cpAsync16A(kDst0 + soff + (uint32_t)(BK * LDK * 2), kp + Wd);
      cpAsync16(bDst0 + soff, bOk0 ? (bias + bOff0) : bias, bOk0);
      cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), bOk1 ? (bias + bOff0 + bRowStep64) : bias, bOk1);
    } else {
      const bool kOk = (j0 + (tr >> 2)) < n;
      cpAsync16(kDst0 + soff, kOk ? (qkvg + kvOff) : qkvg, kOk);
      cpAsync16(kDst0 + soff + (uint32_t)(BK * LDK * 2), kOk ? (qkvg + kvOff + Wd) : qkvg, kOk);
      const bool jOk = (j0 + (tid & 3) * 8) < n;
      const bool ok0 = bOk0 && jOk, ok1 = bOk1 && jOk;
      cpAsync16(bDst0 + soff, ok0 ? (bias + bOff0) : bias, ok0);
      cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), ok1 ? (bias + bOff0 + bRowStep64) : bias, ok1);
    }
    cpCommit();
  };

  const int qt = q0Blk >> 7;
  const uint64_t fullM = (Tk >= 64) ? ~0ull : ((1ull << Tk) - 1ull);
  uint64_t mBits = itemMask[(rg2Blk * (size_t)runH + (size_t)hBlk) * (size_t)Tq + (size_t)qt] & fullM;
  if (mBits == 0ull) mBits = fullM;

  struct Tile32Iter {
    uint64_t rem;
    int cur64, half, tiles32;
    bool use64;
    __device__ __forceinline__ int next() {
      if (!use64) {
        if (rem == 0ull) return -1;
        const int t = __ffsll(rem) - 1;
        rem &= rem - 1ull;
        return (t < tiles32) ? t : -1;
      }
      if (half == 0) {
        half = 1;
        const int tOdd = cur64 * 2 + 1;
        if (tOdd < tiles32) return tOdd;
      }
      if (rem == 0ull) return -1;
      cur64 = __ffsll(rem) - 1;
      rem &= rem - 1ull;
      half = 0;
      const int tEven = cur64 * 2;
      return (tEven < tiles32) ? tEven : -1;
    }
  } it{mBits, 0, 1, (n + BK - 1) / BK, mode64 != 0};

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE;
  int tCur = it.next();
  int tNxt = it.next();
  issueTile(tCur, S0);
  if (tNxt >= 0) issueTile(tNxt, S1);

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum[MT][4] = {};
  __half2 hn[MT][2], mxThr[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vCol0 = (lane >> 4) * 8;
  const uint32_t kLdBase  = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(lane & 7, (lane >> 3) * 8) * 2);
  const uint32_t vLdBase0 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, vCol0) * 2);
  const uint32_t vLdBase2 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, 16 + vCol0) * 2);
  const uint32_t bLdBase0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, bCAdd)) * 2);
  const uint32_t bLdBase2 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, 2 + bCAdd)) * 2);

  auto runTile = [&](int tTile, uint32_t soff, uint32_t nxtSoff, bool hasNext, int tPref,
                     auto firstTag, auto partialTag) {
    constexpr bool FIRST = decltype(firstTag)::value;
    constexpr bool PARTIAL = decltype(partialTag)::value;
    if (hasNext) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (warpLive) {
      const int liveKeys = PARTIAL ? (n - tTile * BK) : BK;
      uint32_t sh[MT][BK / 8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mOff = (uint32_t)(mt * 16 * LDB * 2);
        uint32_t r4[4];
        ldsm4(r4, bLdBase0 + soff + mOff);
        sh[mt][0][0] = r4[0]; sh[mt][0][1] = r4[1]; sh[mt][1][0] = r4[2]; sh[mt][1][1] = r4[3];
        if constexpr (!PARTIAL) {
          ldsm4(r4, bLdBase2 + soff + mOff);
          sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
        } else {
          if (16 < liveKeys) {
            ldsm4(r4, bLdBase2 + soff + mOff);
            sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
          } else {
            sh[mt][2][0] = sh[mt][2][1] = sh[mt][3][0] = sh[mt][3][1] = 0xFC00FC00u;
          }
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], kLdBase + soff);
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        if constexpr (PARTIAL) { if (nt * 8 >= liveKeys) continue; }
        const int cur = nt & 1;
        if (nt + 1 < BK / 8 && (!PARTIAL || (nt + 1) * 8 < liveKeys))
          ldsm4(kb[cur ^ 1], kLdBase + soff + (uint32_t)((nt + 1) * 8 * 32 * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 x0_[MT], x1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          if (!PARTIAL || nt * 8 < liveKeys) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        }
        x0_[mt] = x0; x1_[mt] = x1;
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], vLdBase0 + soff);
      if constexpr (FIRST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
          float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
        }
      } else {
        uint32_t anyMask = 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          anyMask |= asU32(__hgt2(x0_[mt], mxThr[mt][0]));
          anyMask |= asU32(__hgt2(x1_[mt], mxThr[mt][1]));
        }
        if (__any_sync(~0u, anyMask != 0u)) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
            float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum[mt][0] *= c0; lsum[mt][2] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
            mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        if constexpr (PARTIAL) { if (t * 16 >= liveKeys) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], vLdBase2 + soff + (uint32_t)(t * 16 * 32 * 2));
          else if (t + 1 < BK / 16 && (!PARTIAL || (t + 1) * 16 < liveKeys))
            ldsm4t(vb[cur ^ 1], vLdBase0 + soff + (uint32_t)((t + 1) * 16 * 32 * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816_lsum4(lsum[mt], pa[mt], ONES_H2, ONES_H2);
      }
    }
    if (tPref >= 0) issueTile(tPref, nxtSoff);
  };

  // Since __ffsll visits tiles in strictly ascending order, only the final tile (tNxt < 0)
  // can ever be partial (tCur * BK + BK > n). Peel first + interior full tiles branchlessly!
  if (tNxt < 0) {
    if ((tCur + 1) * BK <= n) runTile(tCur, S0, S0, false, -1, std::true_type{}, std::false_type{});
    else                      runTile(tCur, S0, S0, false, -1, std::true_type{}, std::true_type{});
  } else {
    int tPref = it.next();
    runTile(tCur, S0, (uint32_t)(2 * STAGE), true, tPref, std::true_type{}, std::false_type{});
    tCur = tNxt;
    tNxt = tPref;
    int st = 1;
    while (tNxt >= 0) {
      tPref = it.next();
      const uint32_t soff = (uint32_t)st * (uint32_t)STAGE;
      const int nxtSt = (st == 0) ? 2 : (st - 1);
      runTile(tCur, soff, (uint32_t)nxtSt * (uint32_t)STAGE, true, tPref, std::false_type{}, std::false_type{});
      tCur = tNxt;
      tNxt = tPref;
      st = (st == 2) ? 0 : (st + 1);
    }
    const uint32_t lastSoff = (uint32_t)st * (uint32_t)STAGE;
    if ((tCur + 1) * BK <= n) runTile(tCur, lastSoff, 0u, false, -1, std::false_type{}, std::false_type{});
    else                      runTile(tCur, lastSoff, 0u, false, -1, std::false_type{}, std::true_type{});
  }

  __syncthreads();
  int h, q0; size_t rl, rg2v; bool live;
  decodeBlock(h, rl, live, q0, rg2v);
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][2]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      OT2 z0, z1;
      if constexpr (NOGATE) {
        z0 = cv(f0.x * inv0, f0.y * inv0);
        z1 = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const half* base = qkvg + rl * rowStride + h * D;
        const int e = et * 8 + tig * 2;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        z0 = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        z1 = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (i0 < n) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (i1 < n) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 4; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)runH;
  (void)scale; (void)qBias; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
  (void)itemMask; (void)Tq; (void)Tk; (void)mode64; (void)rg2Off;
#endif
}

static bool checkAttr(const void* fn, int cc, int minThr, size_t dynSmem, size_t maxOptin) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool archOk = (cc == 80) ? (a.binaryVersion == 80 && a.ptxVersion == 80)
                    : (cc == 86) ? (a.binaryVersion == 86 && a.ptxVersion == 86)
                    : (cc == 89) ? (a.binaryVersion == 89 && a.ptxVersion >= 89)
                    : ((cc == 120 || cc == 121) && a.ptxVersion >= 120);
  if (!archOk || a.numRegs <= 4 || a.maxThreadsPerBlock < minThr) return false;
  if ((size_t)a.sharedSizeBytes + dynSmem > maxOptin) return false;
  if (dynSmem > 0) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dynSmem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool ready(int cc, bool capturing) {
  if (!supportedCc(cc)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int8_t> state[64]{};
  const int8_t cur = state[dev].load(std::memory_order_acquire);
  if (cur != 0) return cur > 0;
  if (capturing) return false;
  int maxOptin = 0;
  if (cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      maxOptin < (int)SMEM) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }
  const size_t lim = (size_t)maxOptin;
  const bool ok =
      checkAttr((const void*)chernoff32StatsK, cc, 128, 0, lim) &&
      checkAttr((const void*)chernoff32BiasLseK, cc, 128, 0, lim) &&
      checkAttr((const void*)chernoff32MaskK, cc, 64, 0, lim) &&
      checkAttr((const void*)flashGrid2RL2Chernoff32K<half, false>, cc, 256, SMEM, lim) &&
      checkAttr((const void*)flashGrid2RL2Chernoff32K<half, true>, cc, 256, SMEM, lim) &&
      checkAttr((const void*)flashGrid2RL2Chernoff32K<__nv_bfloat16, false>, cc, 256, SMEM, lim);
  state[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

static bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (!a || !b || aBytes == 0 || bBytes == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  if (aBytes > UINTPTR_MAX - a0 || bBytes > UINTPTR_MAX - b0) return true;
  return (a0 < b0 + bBytes) && (b0 < a0 + aBytes);
}

static bool mulAddSpanBytes(size_t rows, size_t rowStride, int n, size_t posStride,
                            size_t tailElems, size_t elemBytes, size_t& outBytes) {
  if (rows == 0 || n <= 0 || elemBytes == 0) return false;
  const size_t r1 = rows - 1u;
  const size_t n1 = (size_t)(n - 1);
  if (r1 > 0 && rowStride > SIZE_MAX / r1) return false;
  const size_t t0 = r1 * rowStride;
  if (n1 > 0 && posStride > SIZE_MAX / n1) return false;
  const size_t t1 = n1 * posStride;
  if (t0 > SIZE_MAX - t1) return false;
  const size_t t01 = t0 + t1;
  if (t01 > SIZE_MAX - tailElems) return false;
  const size_t elems = t01 + tailElems;
  if (elems > SIZE_MAX / elemBytes) return false;
  outBytes = elems * elemBytes;
  return true;
}

static const uint64_t* buildMask(const half* qkvg, const half* bias, int biasStride,
                                 int n, int heads, int runH, size_t rows,
                                 float scale, const float* qBias, size_t rowStride, size_t posStride,
                                 cudaStream_t stream, int& outTq, int& outTk, int& outTileK) {
  auto& m = meta();
  const int tileK = tileKFor(n);
  const int Tq = (n + BQ - 1) / BQ;
  const int Tk = (n + tileK - 1) / tileK;
  const int rg2 = ((int)rows + 1) / 2;
  outTq = Tq; outTk = Tk; outTileK = tileK;
  if (maskSaturated(n, CHAIN_FLOOR_MASK)) {
    clearBLse();
    return nullptr;
  }
  constexpr float LOG2E_H = 1.4426950408889634f;
  chernoff32StatsK<<<dim3((unsigned)Tq, (unsigned)rows, (unsigned)((runH + 3) / 4)), 128, 0, stream>>>(
      qkvg, n, (int)rows, heads, runH, Tq, Tk, tileK, scale * LOG2E_H, qBias,
      rowStride, posStride, m.qMean, m.qHw, m.kMean, m.kHw, m.logV);
  if (cudaGetLastError() != cudaSuccess) return nullptr;

  if (ROW_BASE == 0 || m.bLseBias == nullptr || m.bLseBias != bias ||
      m.bLseN != n || m.bLseH < runH || m.bLseStride != biasStride || m.bLseTileK != tileK) {
    chernoff32BiasLseK<<<dim3((unsigned)Tq, (unsigned)Tk, (unsigned)runH), 128, 0, stream>>>(
        bias, n, biasStride, Tq, Tk, tileK, m.bLse);
    if (cudaGetLastError() != cudaSuccess) return nullptr;
    m.bLseBias = bias; m.bLseN = n; m.bLseH = runH; m.bLseStride = biasStride; m.bLseTileK = tileK;
  }

  chernoff32MaskK<<<dim3((unsigned)rg2, (unsigned)runH), 64, 0, stream>>>(
      n, (int)rows, ROW_BASE, Tq, Tk, tileK, runH, effectiveTopK(n), CHAIN_FLOOR_MASK,
      m.qMean, m.qHw, m.kMean, m.kHw, m.logV, m.bLse, m.itemMask);
  if (cudaGetLastError() != cudaSuccess) return nullptr;
  return m.itemMask;
}

template <class OT, bool NOGATE>
static bool launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  const auto& m = meta();
  if (!qkvg || !bias || !out || !pvOvf || !m.qMean || !m.itemMask) return false;
  if (n < 1 || n > m.maxN || tileKFor(n) != m.maxTileK) return false;
  if (heads <= 0 || heads > m.maxH || heads * 32 > m.maxW) return false;
  if (rows == 0 || rows > (size_t)n || ROW_BASE < 0 || ROW_BASE > n - (int)rows) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if (((rowStride | posStride | outRowStride | outPosStride) & 7u) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
  if (qBias && ((uintptr_t)qBias & 3u) != 0) return false;
  const int runH = (liveHeads > 0 && liveHeads < heads) ? liveHeads : heads;
  if (runH <= 0) return false;

  const size_t Wd = (size_t)heads * 32u;
  size_t outBytes = 0, qkvBytes = 0;
  if (!mulAddSpanBytes(rows, outRowStride, n, outPosStride, Wd, sizeof(OT), outBytes) ||
      !mulAddSpanBytes(rows, rowStride, n, posStride, 4u * Wd, sizeof(half), qkvBytes))
    return false;
  const size_t biasBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  const size_t qBiasBytes = qBias ? (Wd * sizeof(float)) : 0u;
  const size_t metaBytes = metaBytesFor(m.maxN, m.maxW);
  if (rangesOverlap(out, outBytes, qkvg, qkvBytes) ||
      rangesOverlap(out, outBytes, bias, biasBytes) ||
      rangesOverlap(out, outBytes, qBias, qBiasBytes) ||
      rangesOverlap(out, outBytes, pvOvf, sizeof(unsigned)) ||
      rangesOverlap(out, outBytes, m.qMean, metaBytes))
    return false;

  int Tq = 0, Tk = 0, tileK = 32;
  const uint64_t* mask = buildMask(qkvg, bias, biasStride, n, heads, runH, rows,
                                   scale, qBias, rowStride, posStride, stream, Tq, Tk, tileK);
  if (!mask) return false;
  const int swRun = (runH < heads && sw < 0) ? 0 : sw;
  const int mode64 = (tileK == 64) ? 1 : 0;
  const size_t per = ((size_t)(65535 / runH) * RR) & ~(size_t)1;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)Tq, (unsigned)(((r + RR - 1) / RR) * (size_t)runH));
    flashGrid2RL2Chernoff32K<OT, NOGATE><<<grid, 32 * WARPS * RR, SMEM, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
        n, heads, runH, scale, qBias, r, rowStride, posStride, outRowStride, outPosStride,
        swRun, pvOvf, mask, Tq, Tk, mode64, at >> 1);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}

bool launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (nogate)
    return launchImpl<half, true>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows,
                                  rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
  return launchImpl<half, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows,
                                 rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

bool launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  return launchImpl<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows,
                                          rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

}  // namespace chernoff32_seer
#endif

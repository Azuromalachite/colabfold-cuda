// Separate translation unit for Hopper D=64 SeerAttention selectors (Chai-1, IntelliFold-2, OFold, RosettaFold-3).
// Omitted by --models= when no named model has 64-wide heads (UNITS['d64']), and empty in LF_AF2_ONLY.
#include "af2_only.h"
#if !LF_AF2_ONLY_ON
#include "flash90_4x4_common.cuh"
#define LF_SEER_KERNEL_TU 1
#include "seer_meta.cuh"
#undef LF_SEER_KERNEL_TU
#if LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0)
#include "flash90_seer_common.cuh"

namespace seer {
#if LF_FL64_SEER != 0
// D64 16-bit mean selector only. 1 = paired loads and a packed finite
// check (WARP C363), 2 = wide selector's exact warp reductions.
#ifndef LF_FL64_SEER_FAST
#define LF_FL64_SEER_FAST 0
#endif
#if LF_FL64_SEER_FAST < 0 || LF_FL64_SEER_FAST > 3
#error "LF_FL64_SEER_FAST must be 0, 1, 2 or 3"
#endif
// D=64 64-tile SeerAttention selector (Chai-1: H=4, D=64, W=256, 16-bit and 8-bit):
// computes per-(rg4, head) 64-dim tile means directly from qkvg in 16.25 KiB SMEM (0 qMean/kMean HBM),
// then selects top-K + row-diagonal + !hasFullTile(c) chain floor with dense NaN/Inf fallback.
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, int JSTRIDE, bool QK32 = false>
#else
template <bool F8, int JSTRIDE>
#endif
__global__ void __launch_bounds__(256, 3) seerD64MeanMaskK(
    const half* __restrict__ qkvg,
#if LF_FL64_SEER_H8
    int n, int rows, int chunkRow0, int tiles, int heads, int topK, uint32_t spDiag,
#else
    int n, int rows, int chunkRow0, int tiles, int topK, uint32_t spDiag,
#endif
    uint64_t chainFloor, float qScale,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
#if LF_BILINEAR_QK_D32 == 0
  constexpr bool QK32 = false;
#endif
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4);
#if LF_FL64_SEER_H8
  const size_t W = (size_t)heads * 64u;
  const size_t jStrideH = QK32 ? (3u * W) : (4u * W), jStrideB = 8u * W;
#else
  constexpr size_t W = 256u; // 4 heads * D=64
  constexpr size_t jStrideH = QK32 ? (3u * W) : (4u * W), jStrideB = 8u * W;
#endif
  const size_t rowStrideH = (size_t)n * jStrideH;
  const size_t rowStrideB = (size_t)n * jStrideB;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  __shared__ half sQ[MAX_TILES16][64];
  // A warp reads the same channel from consecutive key tiles. Offset each row by one extra bank.
  __shared__ half sK[MAX_TILES16][64 + 2];
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq0 = 0.f, sq1 = 0.f, sk0 = 0.f, sk1 = 0.f;
    int cnt = 0;
#if LF_FL64_SEER_FAST & 1
    // Every row, token and head stride is even in halves. Keep the
    // scalar loop for unaligned inputs. Only the channel ownership changes.
    if (!F8 && (reinterpret_cast<uintptr_t>(qkvg) & 3u) == 0u) {
      const int d = 2 * lane;
      uint32_t bad = 0u;
      if (!QK32 || lane < 16) {
#if LF_FL64_SEER_H8
        constexpr size_t hStr = QK32 ? 32u : 64u;
        const size_t kGap = QK32 ? 128u : W;
#else
        constexpr size_t hStr = QK32 ? 32u : 64u, kGap = QK32 ? 128u : W;
#endif
        for (int r = r0; r < rEnd; ++r) {
          const size_t off = (size_t)r * rowStrideH + (size_t)h * hStr + d;
#pragma unroll 4
          for (int j = jStart; j < jEnd; ++j) {
            const half* p = qkvg + off + (size_t)j * jStrideH;
            const uint32_t q = *reinterpret_cast<const uint32_t*>(p);
            const uint32_t k = *reinterpret_cast<const uint32_t*>(p + kGap);
            // Even tokens skipped by the mean must force dense on NaN/Inf.
            bad |= fl90::expCarry2_4(q) | fl90::expCarry2_4(k);
            if ((j - jStart) % JSTRIDE != 0) continue;
            const float2 qf = __half22float2(asH2(q)), kf = __half22float2(asH2(k));
            sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
          }
        }
        badInput |= (bad & 0x80008000u) != 0u;
        const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
#if LF_FL64_SEER_H8
        const half hq0 = __float2half_rn(sq0 * (inv * qScale));
        const half hq1 = __float2half_rn(sq1 * (inv * qScale));
        const half hk0 = __float2half_rn(sk0 * inv);
        const half hk1 = __float2half_rn(sk1 * inv);
        if (!isfinite(__half2float(hq0)) || !isfinite(__half2float(hq1)) ||
            !isfinite(__half2float(hk0)) || !isfinite(__half2float(hk1))) { badInput = true; }
        sQ[t][d]     = hq0;
        sQ[t][d + 1] = hq1;
        sK[t][d]     = hk0;
        sK[t][d + 1] = hk1;
#else
        sQ[t][d]     = __float2half_rn(sq0 * (inv * qScale));
        sQ[t][d + 1] = __float2half_rn(sq1 * (inv * qScale));
        sK[t][d]     = __float2half_rn(sk0 * inv);
        sK[t][d + 1] = __float2half_rn(sk1 * inv);
#endif
      }
      continue;
    }
#endif
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
      // Unselected K tiles still need to trigger the dense fallback.
      for (int j = jStart; j < jEnd; ++j) {
        float q0v, q1v, k0v, k1v;
        if constexpr (F8) {
          const size_t bOff = rOffB + (size_t)j * jStrideB + (size_t)h * 64u + (size_t)lane;
          q0v = e4m3ToF(qkvgB[bOff]);
          q1v = e4m3ToF(qkvgB[bOff + 32u]);
          k0v = e4m3ToF(qkvgB[bOff + 2u * W]);
          k1v = e4m3ToF(qkvgB[bOff + 2u * W + 32u]);
        } else if constexpr (QK32) {
          const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane;
          q0v = __half2float(qkvg[hOff]);
          q1v = 0.f;
          k0v = __half2float(qkvg[hOff + 128u]);
          k1v = 0.f;
        } else {
          const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * 64u + (size_t)lane;
          q0v = __half2float(qkvg[hOff]);
          q1v = __half2float(qkvg[hOff + 32u]);
          k0v = __half2float(qkvg[hOff + W]);
          k1v = __half2float(qkvg[hOff + W + 32u]);
        }
        if (!isfinite(q0v) || !isfinite(q1v) || !isfinite(k0v) || !isfinite(k1v)) { badInput = true; }
        if ((j - jStart) % JSTRIDE != 0) continue;
        sq0 += q0v; sq1 += q1v; sk0 += k0v; sk1 += k1v; ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
#if LF_FL64_SEER_H8
    const half hq0 = __float2half_rn(sq0 * (inv * qScale));
    const half hq1 = __float2half_rn(sq1 * (inv * qScale));
    const half hk0 = __float2half_rn(sk0 * inv);
    const half hk1 = __float2half_rn(sk1 * inv);
    if (!isfinite(__half2float(hq0)) || !isfinite(__half2float(hq1)) ||
        !isfinite(__half2float(hk0)) || !isfinite(__half2float(hk1))) { badInput = true; }
    sQ[t][lane]      = hq0;
    sQ[t][lane + 32] = hq1;
    sK[t][lane]      = hk0;
    sK[t][lane + 32] = hk1;
#else
    sQ[t][lane]      = __float2half_rn(sq0 * (inv * qScale));
    sQ[t][lane + 32] = __float2half_rn(sq1 * (inv * qScale));
    sK[t][lane]      = __float2half_rn(sk0 * inv);
    sK[t][lane + 32] = __float2half_rn(sk1 * inv);
#endif
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
#if LF_FL64_SEER_H8
  const size_t maskBase = seer_d64::meanMaskSlot((uint32_t)g, h, heads, 0);
#else
  const size_t maskBase = (size_t)(g * 4 + h) * (size_t)MAX_TILES16;
#endif
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
    constexpr int ND = QK32 ? 32 : 64;
#pragma unroll
    for (int d = 0; d < ND; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
#if LF_FL64_SEER_H8
    return (isfinite(dot) && isfinite(bm) && bm < 1e29f) ? (dot + bm) : 1e30f;
#else
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
#endif
  };
  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
    } else {
#if LF_FL64_SEER_FAST & 2
      if constexpr (!F8) {
        // score maps nonfinite inputs to the dense sentinel. Order the
        // remaining FP32 values as unsigned keys, tying both signed zeros.
        auto ordered = [](float x) {
          unsigned u = __float_as_uint(x);
          if (u == 0x80000000u) u = 0u;
          return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };
        unsigned rem0 = ordered(scoreTile(qt, lane)), rem1 = ordered(scoreTile(qt, lane + 32));
#pragma unroll 1
        for (int sel = 0; sel < kWant; ++sel) {
          const unsigned best = __reduce_max_sync(~0u, max(rem0, rem1));
          if (best >= ordered(1e29f)) { m = fullM; break; }
          if (best <= ordered(-1e29f)) break;
          // Keep all score bits. Ties go to the smallest tile, including
          // when both of this lane's candidates have the winning score.
          const int idx = rem0 == best ? lane : rem1 == best ? lane + 32 : 64;
          const int bestI = __reduce_min_sync(~0u, idx);
          m |= 1ull << bestI;
          if (lane == bestI) rem0 = 0u;
          if (lane + 32 == bestI) rem1 = 0u;
        }
      } else
#endif
      {
        float rem0 = scoreTile(qt, lane);
        float rem1 = scoreTile(qt, lane + 32);
        for (int sel = 0; sel < kWant; ++sel) {
          float bestV = (rem1 > rem0) ? rem1 : rem0;
          int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
            if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
          }
          if (bestV >= 1e29f) { m = fullM; break; }
          if (bestV <= -1e29f) break;
          m |= (1ull << bestI);
          if (lane == bestI) rem0 = -1e30f;
          if (lane + 32 == bestI) rem1 = -1e30f;
        }
      }
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
#if LF_FL64_SEER_H8
    spBuf[3] = (uint32_t)heads;
#else
    spBuf[3] = 4u;
#endif
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)topK;
#if LF_FL64_SEER_H8
  (void)heads;
#endif
  (void)spDiag; (void)chainFloor; (void)qScale; (void)bMax; (void)spBuf;
#endif
}
#if LF_FL64_SEER_JOINT != 0
// Fresh-every-call joint per-(2-row, 2-query-tile) softmax-mass selector for D=64 stream64x2x2K (Chai-1 H=4 / IntelliFold-2 H=8, D=64).
// Stores per-rg2 item masks in the existing [maxRg4][heads][64] spBuf64 slot layout as sub*32 + qi (buf[0]==5u).
#if LF_BILINEAR_QK_D32 != 0
template <bool F8, int JSTRIDE, int MAX_T, bool QK32 = false>
#else
template <bool F8, int JSTRIDE, int MAX_T>
#endif
__global__ void __launch_bounds__(256, MAX_T <= 32 ? 4 : 3) seerD64JointMaskK(
    const half* __restrict__ qkvg,
#if LF_FL64_SEER_H8
    int n, int rows, int chunkRow0, int tiles, int heads, uint32_t spDiag,
#else
    int n, int rows, int chunkRow0, int tiles, uint32_t spDiag,
#endif
    uint64_t chainFloor, float qScale,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
#if LF_BILINEAR_QK_D32 == 0
  constexpr bool QK32 = false;
#endif
  const int sg = (int)blockIdx.x, h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = sg * 2, rEnd = min(rows, r0 + 2);
#if LF_FL64_SEER_H8
  const size_t W = (size_t)heads * 64u;
  const size_t jStrideH = QK32 ? (3u * W) : (4u * W), jStrideB = 8u * W;
#else
  constexpr size_t W = 256u; // 4 heads * D=64
  constexpr size_t jStrideH = QK32 ? (3u * W) : (4u * W), jStrideB = 8u * W;
#endif
  const size_t rowStrideH = (size_t)n * jStrideH;
  const size_t rowStrideB = (size_t)n * jStrideB;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  __shared__ __align__(4) half sQ[MAX_T][64];
  __shared__ __align__(4) half sK[MAX_T][64 + 2];
  __shared__ float sW[MAX_T][MAX_T];
  __shared__ uint32_t sBad;
  if (tid == 0) sBad = 0u;
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq0 = 0.f, sq1 = 0.f, sk0 = 0.f, sk1 = 0.f;
    int cnt = 0;
#if !LF_FL64_SEER_SCAN && !LF_FL64_SEER_H8
    constexpr int NS = (JSTRIDE >= 16) ? ((64 / JSTRIDE) > 0 ? (64 / JSTRIDE) : 1) : 4;
#pragma unroll 1
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
#pragma unroll 1
      for (int j0 = jStart; j0 < jEnd; j0 += NS * JSTRIDE) {
        if constexpr (F8) {
          uint16_t qp[NS], kp[NS];
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            const int j = j0 + i * JSTRIDE;
            qp[i] = 0u; kp[i] = 0u;
            if (j < jEnd) {
              const size_t bOff = rOffB + (size_t)j * jStrideB + (size_t)h * 64u + (size_t)(2 * lane);
              qp[i] = *reinterpret_cast<const uint16_t*>(qkvgB + bOff);
              kp[i] = *reinterpret_cast<const uint16_t*>(qkvgB + bOff + 2u * W);
            }
          }
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            if (j0 + i * JSTRIDE < jEnd) {
              uint32_t qh2, kh2;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(qh2) : "h"(qp[i]));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(kh2) : "h"(kp[i]));
              const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qh2));
              const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&kh2));
              if (!isfinite(qf.x) || !isfinite(qf.y) || !isfinite(kf.x) || !isfinite(kf.y)) badInput = true;
              sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
            }
          }
        } else if (!QK32 || lane < 16) {
          constexpr size_t hStr = QK32 ? 32u : 64u, kGap = QK32 ? 128u : W;
          half2 qp[NS], kp[NS];
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            const int j = j0 + i * JSTRIDE;
            if (j < jEnd) {
              const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * hStr + (size_t)(2 * lane);
              qp[i] = *reinterpret_cast<const half2*>(qkvg + hOff);
              kp[i] = *reinterpret_cast<const half2*>(qkvg + hOff + kGap);
            }
          }
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            if (j0 + i * JSTRIDE < jEnd) {
              const float2 qf = __half22float2(qp[i]);
              const float2 kf = __half22float2(kp[i]);
              if (!isfinite(qf.x) || !isfinite(qf.y) || !isfinite(kf.x) || !isfinite(kf.y)) badInput = true;
              sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
            }
          }
        }
      }
    }
#else
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
      for (int j = jStart; j < jEnd; ++j) {
        float2 qf, kf;
        if constexpr (F8) {
          const size_t bOff = rOffB + (size_t)j * jStrideB + (size_t)h * 64u + (size_t)(2 * lane);
          const uint16_t qp = *reinterpret_cast<const uint16_t*>(qkvgB + bOff);
          const uint16_t kp = *reinterpret_cast<const uint16_t*>(qkvgB + bOff + 2u * W);
          uint32_t qh2, kh2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(qh2) : "h"(qp));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(kh2) : "h"(kp));
          qf = __half22float2(*reinterpret_cast<const half2*>(&qh2));
          kf = __half22float2(*reinterpret_cast<const half2*>(&kh2));
        } else if constexpr (QK32) {
          if (lane < 16) {
            const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)(2 * lane);
            qf = __half22float2(*reinterpret_cast<const half2*>(qkvg + hOff));
            kf = __half22float2(*reinterpret_cast<const half2*>(qkvg + hOff + 128u));
          } else {
            qf = make_float2(0.f, 0.f); kf = make_float2(0.f, 0.f);
          }
        } else {
          const size_t hOff = rOffH + (size_t)j * jStrideH + (size_t)h * 64u + (size_t)(2 * lane);
          qf = __half22float2(*reinterpret_cast<const half2*>(qkvg + hOff));
          kf = __half22float2(*reinterpret_cast<const half2*>(qkvg + hOff + W));
        }
        if (!isfinite(qf.x) || !isfinite(qf.y) || !isfinite(kf.x) || !isfinite(kf.y)) badInput = true;
        if ((j - jStart) % JSTRIDE != 0) continue;
        sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
      }
    }
#endif
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float scQ = inv * qScale;
#if LF_FL64_SEER_H8
    const half2 hq = __floats2half2_rn(sq0 * scQ, sq1 * scQ);
    const half2 hk = __floats2half2_rn(sk0 * inv, sk1 * inv);
    const float2 hqf = __half22float2(hq), hkf = __half22float2(hk);
    if (!isfinite(hqf.x) || !isfinite(hqf.y) || !isfinite(hkf.x) || !isfinite(hkf.y)) badInput = true;
    reinterpret_cast<half2*>(&sQ[t][0])[lane] = hq;
    reinterpret_cast<half2*>(&sK[t][0])[lane] = hk;
#else
    reinterpret_cast<half2*>(&sQ[t][0])[lane] = __floats2half2_rn(sq0 * scQ, sq1 * scQ);
    reinterpret_cast<half2*>(&sK[t][0])[lane] = __floats2half2_rn(sk0 * inv, sk1 * inv);
#endif
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const uint32_t g4 = (uint32_t)(sg >> 1), sub = (uint32_t)(sg & 1);
#if LF_FL64_SEER_H8
  const size_t maskBase = seer_d64::jointMaskSlot(g4, h, heads, sub, 0u);
#else
  const size_t maskBase = (((size_t)g4 * 4u + (size_t)h) << 6) + ((size_t)sub << 5);
#endif
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int nq = (tiles + 1) >> 1;

  if (!denseGroup) {
    auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
      if (kt >= tiles) return -1e30f;
      const half2* qP = reinterpret_cast<const half2*>(&sQ[qt][0]);
      const half2* kP = reinterpret_cast<const half2*>(&sK[kt][0]);
      float dot = 0.f;
      constexpr int ND2 = QK32 ? 16 : 32;
#pragma unroll
      for (int d = 0; d < ND2; ++d) {
        const float2 qf = __half22float2(qP[d]);
        const float2 kf = __half22float2(kP[d]);
        dot = fmaf(qf.x, kf.x, dot);
        dot = fmaf(qf.y, kf.y, dot);
      }
      const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
#if LF_FL64_SEER_H8
      return (isfinite(dot) && isfinite(bm) && bm < 1e29f) ? (dot + bm) : 1e30f;
#else
      return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
#endif
    };
    for (int qt = warp; qt < tiles; qt += 8) {
      const float s0 = scoreTile(qt, lane);
      float s1 = -1e30f;
      if constexpr (MAX_T > 32) { s1 = scoreTile(qt, lane + 32); }
      float rowMax = (MAX_T > 32 && s1 > s0) ? s1 : s0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffffu, rowMax, o));
      }
      if (rowMax >= 1e29f) {
        if (lane == 0) atomicOr(&sBad, 1u);
      }
      const float w0 = (lane < tiles) ? exp2f(s0 - rowMax) : 0.f;
      float w1 = 0.f;
      if constexpr (MAX_T > 32) {
        w1 = (lane + 32 < tiles) ? exp2f(s1 - rowMax) : 0.f;
      }
      float rowSum = w0 + w1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        rowSum += __shfl_xor_sync(0xffffffffu, rowSum, o);
      }
      const float invS = (rowSum > 0.f && isfinite(rowSum)) ? (1.f / rowSum) : 0.f;
      if (invS == 0.f && lane == 0) atomicOr(&sBad, 1u);
      if (lane < tiles) sW[qt][lane] = w0 * invS;
      if constexpr (MAX_T > 32) {
        if (lane + 32 < tiles) sW[qt][lane + 32] = w1 * invS;
      }
    }
    __syncthreads();
  }

  const bool bad = denseGroup || (sBad != 0u);
  uint64_t basePinned = chainFloor & fullM;
  if (spDiag & 2u) {
    const int rt0 = (chunkRow0 + r0) >> 6;
    if (rt0 < tiles) basePinned |= (1ull << rt0);
    const int rt1 = (chunkRow0 + rEnd - 1) >> 6;
    if (rt1 < tiles) basePinned |= (1ull << rt1);
  }
  if (pinLast) basePinned |= (1ull << (tiles - 1));
  const int kMin = min(max(minKeep, 3), tiles);
  const int kMax = min(max(maxKeep, kMin), tiles);

  for (int qi = warp; qi < nq; qi += 8) {
    uint64_t selected;
    if (bad || kMin >= tiles) {
      selected = fullM;
    } else {
      const int qt0 = 2 * qi;
      const bool two = (qt0 + 1 < tiles);
      float w0 = 0.f, w1 = 0.f;
      if (lane < tiles) {
        w0 = two ? 0.5f * (sW[qt0][lane] + sW[qt0 + 1][lane]) : sW[qt0][lane];
      }
      if constexpr (MAX_T > 32) {
        if (lane + 32 < tiles) {
          w1 = two ? 0.5f * (sW[qt0][lane + 32] + sW[qt0 + 1][lane + 32]) : sW[qt0][lane + 32];
        }
      }
      selected = basePinned;
      int nSel = __popcll(selected);
      const bool p0 = (lane < tiles) && (((selected >> lane) & 1ull) != 0ull);
      float mass = p0 ? w0 : 0.f;
      float rem0 = (lane < tiles && !p0) ? w0 : -1.f;
      float rem1 = -1.f;
      if constexpr (MAX_T > 32) {
        const bool p1 = (lane + 32 < tiles) && (((selected >> (lane + 32)) & 1ull) != 0ull);
        if (p1) mass += w1;
        rem1 = (lane + 32 < tiles && !p1) ? w1 : -1.f;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        mass += __shfl_xor_sync(0xffffffffu, mass, o);
      }
      while (nSel < tiles && nSel < kMax) {
        const uint32_t k0 = (rem0 >= 0.f) ? (__float_as_uint(rem0) + 1u) : 0u;
        uint32_t kMaxU = k0;
        uint32_t k1 = 0u;
        if constexpr (MAX_T > 32) {
          k1 = (rem1 >= 0.f) ? (__float_as_uint(rem1) + 1u) : 0u;
          if (k1 > kMaxU) kMaxU = k1;
        }
        const uint32_t bestU = __reduce_max_sync(0xffffffffu, kMaxU);
        if (bestU == 0u) break;
        const float bestV = __uint_as_float(bestU - 1u);
        if (nSel >= kMin && mass >= massFloor && bestV * (float)tiles < thr) break;
        const uint32_t b0 = __ballot_sync(0xffffffffu, k0 == bestU);
        int bestI;
        if constexpr (MAX_T > 32) {
          if (b0 != 0u) { bestI = __ffs((int)b0) - 1; }
          else { bestI = 32 + __ffs((int)__ballot_sync(0xffffffffu, k1 == bestU)) - 1; }
        } else {
          bestI = __ffs((int)b0) - 1;
        }
        selected |= (1ull << bestI);
        mass += bestV;
        ++nSel;
        if (lane == bestI) rem0 = -1.f;
        if constexpr (MAX_T > 32) {
          if (lane + 32 == bestI) rem1 = -1.f;
        }
      }
      if (__popcll(selected) < 3) selected = (selected | 7ull) & fullM;
    }
    if (lane == 0) itemMask[maskBase + (size_t)qi] = selected;
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = 5u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
#if LF_FL64_SEER_H8
    spBuf[3] = (uint32_t)heads;
#else
    spBuf[3] = 4u;
#endif
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)spDiag;
#if LF_FL64_SEER_H8
  (void)heads;
#endif
  (void)chainFloor; (void)qScale; (void)massFloor; (void)thr; (void)minKeep;
  (void)maxKeep; (void)pinLast; (void)bMax; (void)spBuf;
#endif
}
#endif
#if LF_FL64_SEER_H8
cudaError_t launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                    int stride, int heads, int topK, uint64_t chainFloor,
                                    bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream
#if LF_BILINEAR_QK_D32 != 0
                                    , bool qk32
#endif
                                    ) {
  if (!qkvg || !bias || !bMax || !spBuf || n < 1 || n > MAX_N16 || stride < n ||
      rows < 1 || rows > n || chunkRow0 < 0 || chunkRow0 > n - rows ||
      !seer_d64::headsValid(heads)) return cudaErrorInvalidValue;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16)
    return cudaErrorInvalidValue;
#if LF_BILINEAR_QK_D32 != 0
  if (qk32 && heads != 4) return cudaErrorInvalidValue;
#endif
  if (chunkRow0 == 0) {
    launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
    const cudaError_t bErr = cudaGetLastError();
    if (bErr != cudaSuccess) return bErr;
  }
  constexpr int jStride = (LF_FL64_SEER_STRIDE > 0) ? LF_FL64_SEER_STRIDE : 1;
#if LF_FL64_SEER_JOINT != 0
  const int rg2 = (rows + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL64_SEER_JOINT_F;
  const float thr = 0.01f * (float)LF_FL64_SEER_JOINT_T;
  const bool pinLast = ((n & 63) != 0);
#if LF_BILINEAR_QK_D32 != 0
  if (!f8 && qk32) {
    if (tiles <= 32) {
      seerD64JointMaskK<false, jStride, 32, true><<<dim3((unsigned)rg2, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else {
      seerD64JointMaskK<false, jStride, 64, true><<<dim3((unsigned)rg2, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
    }
    (void)topK;
    return cudaGetLastError();
  }
#endif
  auto launchJ = [&](auto f8Tag, auto maxTTag) {
    seerD64JointMaskK<decltype(f8Tag)::value, jStride, decltype(maxTTag)::value><<<dim3((unsigned)rg2, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
  };
  if (f8) {
    if (tiles <= 32) launchJ(std::true_type{}, std::integral_constant<int, 32>{});
    else             launchJ(std::true_type{}, std::integral_constant<int, 64>{});
  } else {
    if (tiles <= 32) launchJ(std::false_type{}, std::integral_constant<int, 32>{});
    else             launchJ(std::false_type{}, std::integral_constant<int, 64>{});
  }
  (void)topK;
  return cudaGetLastError();
#else
#if LF_BILINEAR_QK_D32 != 0
  if (!f8 && qk32) {
    seerD64MeanMaskK<false, jStride, true><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, 2u, chainFloor, qScale, bMax, spBuf);
    return cudaGetLastError();
  }
#endif
  if (f8) {
    seerD64MeanMaskK<true, jStride><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, 2u, chainFloor, qScale, bMax, spBuf);
  } else {
    seerD64MeanMaskK<false, jStride><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, 2u, chainFloor, qScale, bMax, spBuf);
  }
  return cudaGetLastError();
#endif
}
#else
void launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                             int stride, int heads, int topK, uint64_t chainFloor,
                             bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream
#if LF_BILINEAR_QK_D32 != 0
                             , bool qk32
#endif
                             ) {
  if (!qkvg || !bias || !bMax || !spBuf || n < 1 || n > MAX_N16 || stride < n ||
      rows < 1 || rows > n || chunkRow0 < 0 || chunkRow0 > n - rows || heads != 4) return;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (chunkRow0 == 0) {
    launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  }
  constexpr int jStride = (LF_FL64_SEER_STRIDE > 0) ? LF_FL64_SEER_STRIDE : 1;
#if LF_FL64_SEER_JOINT != 0
  const int rg2 = (rows + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL64_SEER_JOINT_F;
  const float thr = 0.01f * (float)LF_FL64_SEER_JOINT_T;
  const bool pinLast = ((n & 63) != 0);
#if LF_BILINEAR_QK_D32 != 0
  if (!f8 && qk32) {
    if (tiles <= 32) {
      seerD64JointMaskK<false, jStride, 32, true><<<dim3((unsigned)rg2, 4u), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else {
      seerD64JointMaskK<false, jStride, 64, true><<<dim3((unsigned)rg2, 4u), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
    }
    (void)topK;
    return;
  }
#endif
  auto launchJ = [&](auto f8Tag, auto maxTTag) {
    seerD64JointMaskK<decltype(f8Tag)::value, jStride, decltype(maxTTag)::value><<<dim3((unsigned)rg2, 4u), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL64_SEER_JOINT_MIN_K, LF_FL64_SEER_JOINT_MAX_K, pinLast, bMax, spBuf);
  };
  if (f8) {
    if (tiles <= 32) launchJ(std::true_type{}, std::integral_constant<int, 32>{});
    else             launchJ(std::true_type{}, std::integral_constant<int, 64>{});
  } else {
    if (tiles <= 32) launchJ(std::false_type{}, std::integral_constant<int, 32>{});
    else             launchJ(std::false_type{}, std::integral_constant<int, 64>{});
  }
  (void)topK;
  return;
#endif
#if LF_BILINEAR_QK_D32 != 0
  if (!f8 && qk32) {
    seerD64MeanMaskK<false, jStride, true><<<dim3(rg4, 4), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
    return;
  }
#endif
  if (f8) {
    seerD64MeanMaskK<true, jStride><<<dim3(rg4, 4), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
  } else {
    seerD64MeanMaskK<false, jStride><<<dim3(rg4, 4), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, topK, 2u, chainFloor, qScale, bMax, spBuf);
  }
}
#endif
#endif
#if LF_FL64_SEER8 != 0
// Fresh-every-call joint per-item softmax-mass selector for packed-key 8-bit D=64 d64v8::stream64x4x2K<true> (Chai-1, H=4, D=64).
// Reads Q from q8 ([n][n][2*W]) and 64B-swizzled K from kvPack ([rg2][KT][heads][16384]).
// Writes exact item masks into spBuf64 [maxRg4][heads][64] (buf[0]==6u): sub*16 + qi for quads/triple, slot 32 for PAIR (kind==2).
template <int JSTRIDE, int MAX_T, bool PAIR_HF>
__global__ void __launch_bounds__(256, MAX_T <= 32 ? 4 : 3) seerD64Pack8JointMaskK(
    const uint8_t* __restrict__ q8,
    const uint8_t* __restrict__ kvPack,
#if LF_FL64_SEER_H8
    int n, int tiles, int heads, uint32_t spDiag, uint64_t chainFloor, float qScale,
#else
    int n, int tiles, uint32_t spDiag, uint64_t chainFloor, float qScale,
#endif
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int blkIdx = (int)blockIdx.x, h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg2 = (n + 1) >> 1;
  constexpr int N_HF = PAIR_HF ? 2 : 1;
  const int nLiveHf = PAIR_HF ? ((2 * blkIdx + 1 < rg2) ? 2 : 1) : 1;
#if LF_FL64_SEER_H8
  const size_t W = (size_t)heads * 64u;
  const size_t qJStride = 2u * W;
#else
  constexpr size_t W = 256u; // 4 heads * D=64
  constexpr size_t qJStride = 2u * W;
#endif
  const size_t qRowStride = (size_t)n * qJStride;

  __shared__ __align__(4) half sQ[MAX_T][64];
  __shared__ __align__(4) half sK[MAX_T][64 + 2];
  using SW_T = std::conditional_t<(MAX_T > 32 && PAIR_HF), half, float>;
  __shared__ SW_T sW[N_HF][MAX_T][MAX_T];
  __shared__ uint32_t sBad[N_HF];
  if (tid < N_HF) sBad[tid] = 0u;
  __syncthreads();

  const int gran4 = lane >> 3;
  const int sub16 = (lane & 7) << 1;

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int sg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const int r0 = sg * 2, rEnd = min(n, r0 + 2);
    bool badInput = false;
    for (int t = warp; t < tiles; t += 8) {
      const int jStart = t * 64, jEnd = min(n, jStart + 64), tLen = jEnd - jStart;
#if LF_FL64_SEER_H8
      const size_t kBlkBase = (((size_t)sg * (size_t)tiles + (size_t)t) * (size_t)heads + (size_t)h) * 16384u;
#else
      const size_t kBlkBase = (((size_t)sg * (size_t)tiles + (size_t)t) * 4u + (size_t)h) * 16384u;
#endif
      float sq0 = 0.f, sq1 = 0.f, sk0 = 0.f, sk1 = 0.f;
      int cnt = 0;
#if !LF_FL64_SEER8_SCAN && !LF_FL64_SEER_H8
      constexpr int NS = (JSTRIDE >= 16) ? ((64 / JSTRIDE) > 0 ? (64 / JSTRIDE) : 1) : 4;
#pragma unroll 1
      for (int r = r0; r < rEnd; ++r) {
        const size_t qOffR = (size_t)r * qRowStride + (size_t)h * 64u + (size_t)(2 * lane);
        const uint8_t* kBaseR = kvPack + kBlkBase + (size_t)(r & 1) * 4096u;
#pragma unroll 1
        for (int s0 = 0; s0 < tLen; s0 += NS * JSTRIDE) {
          uint16_t qp[NS], kp[NS];
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            const int sr = s0 + i * JSTRIDE;
            qp[i] = 0u; kp[i] = 0u;
            if (sr < tLen) {
              qp[i] = *reinterpret_cast<const uint16_t*>(q8 + qOffR + (size_t)(jStart + sr) * qJStride);
              const int swzOff = (((gran4 ^ ((sr >> 1) & 3)) << 4) + sub16);
              kp[i] = *reinterpret_cast<const uint16_t*>(kBaseR + (size_t)sr * 64u + (size_t)swzOff);
            }
          }
#pragma unroll
          for (int i = 0; i < NS; ++i) {
            if (s0 + i * JSTRIDE < tLen) {
              uint32_t qh2, kh2;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(qh2) : "h"(qp[i]));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(kh2) : "h"(kp[i]));
              const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qh2));
              const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&kh2));
              if (!isfinite(qf.x) || !isfinite(qf.y) || !isfinite(kf.x) || !isfinite(kf.y)) badInput = true;
              sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
            }
          }
        }
      }
#else
      for (int r = r0; r < rEnd; ++r) {
        const size_t qOffR = (size_t)r * qRowStride + (size_t)h * 64u + (size_t)(2 * lane);
        const uint8_t* kBaseR = kvPack + kBlkBase + (size_t)(r & 1) * 4096u;
        for (int sr = 0; sr < tLen; ++sr) {
          const uint16_t qp = *reinterpret_cast<const uint16_t*>(q8 + qOffR + (size_t)(jStart + sr) * qJStride);
          const int swzOff = (((gran4 ^ ((sr >> 1) & 3)) << 4) + sub16);
          const uint16_t kp = *reinterpret_cast<const uint16_t*>(kBaseR + (size_t)sr * 64u + (size_t)swzOff);
          uint32_t qh2, kh2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(qh2) : "h"(qp));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(kh2) : "h"(kp));
          const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&qh2));
          const float2 kf = __half22float2(*reinterpret_cast<const half2*>(&kh2));
          if (!isfinite(qf.x) || !isfinite(qf.y) || !isfinite(kf.x) || !isfinite(kf.y)) badInput = true;
          if (sr % JSTRIDE != 0) continue;
          sq0 += qf.x; sq1 += qf.y; sk0 += kf.x; sk1 += kf.y; ++cnt;
        }
      }
#endif
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      const float scQ = inv * qScale;
#if LF_FL64_SEER_H8
      const half2 hq = __floats2half2_rn(sq0 * scQ, sq1 * scQ);
      const half2 hk = __floats2half2_rn(sk0 * inv, sk1 * inv);
      const float2 hqf = __half22float2(hq), hkf = __half22float2(hk);
      if (!isfinite(hqf.x) || !isfinite(hqf.y) || !isfinite(hkf.x) || !isfinite(hkf.y)) badInput = true;
      reinterpret_cast<half2*>(&sQ[t][0])[lane] = hq;
      reinterpret_cast<half2*>(&sK[t][0])[lane] = hk;
#else
      reinterpret_cast<half2*>(&sQ[t][0])[lane] = __floats2half2_rn(sq0 * scQ, sq1 * scQ);
      reinterpret_cast<half2*>(&sK[t][0])[lane] = __floats2half2_rn(sk0 * inv, sk1 * inv);
#endif
    }
    const bool denseHf = __syncthreads_or(badInput) != 0;
    if (denseHf) {
      if (tid == 0) sBad[hf] = 1u;
    } else {
      auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
        if (kt >= tiles) return -1e30f;
        const half2* qP = reinterpret_cast<const half2*>(&sQ[qt][0]);
        const half2* kP = reinterpret_cast<const half2*>(&sK[kt][0]);
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
          const float2 qf = __half22float2(qP[d]);
          const float2 kf = __half22float2(kP[d]);
          dot = fmaf(qf.x, kf.x, dot);
          dot = fmaf(qf.y, kf.y, dot);
        }
        const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
#if LF_FL64_SEER_H8
        return (isfinite(dot) && isfinite(bm) && bm < 1e29f) ? (dot + bm) : 1e30f;
#else
        return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
#endif
      };
      for (int qt = warp; qt < tiles; qt += 8) {
        const float s0 = scoreTile(qt, lane);
        float s1 = -1e30f;
        if constexpr (MAX_T > 32) { s1 = scoreTile(qt, lane + 32); }
        float rowMax = (MAX_T > 32 && s1 > s0) ? s1 : s0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffffu, rowMax, o));
        }
        if (rowMax >= 1e29f && lane == 0) atomicOr(&sBad[hf], 1u);
        const float w0 = (lane < tiles) ? exp2f(s0 - rowMax) : 0.f;
        float w1 = 0.f;
        if constexpr (MAX_T > 32) {
          w1 = (lane + 32 < tiles) ? exp2f(s1 - rowMax) : 0.f;
        }
        float rowSum = w0 + w1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          rowSum += __shfl_xor_sync(0xffffffffu, rowSum, o);
        }
        const float invS = (rowSum > 0.f && isfinite(rowSum)) ? (1.f / rowSum) : 0.f;
        if (invS == 0.f && lane == 0) atomicOr(&sBad[hf], 1u);
        if (lane < tiles) {
          if constexpr (std::is_same_v<SW_T, half>) { sW[hf][qt][lane] = __float2half_rn(w0 * invS); }
          else { sW[hf][qt][lane] = w0 * invS; }
        }
        if constexpr (MAX_T > 32) {
          if (lane + 32 < tiles) {
            if constexpr (std::is_same_v<SW_T, half>) { sW[hf][qt][lane + 32] = __float2half_rn(w1 * invS); }
            else { sW[hf][qt][lane + 32] = w1 * invS; }
          }
        }
      }
    }
    __syncthreads();
  }

  auto loadW = [&](int hf, int qt, int kt) __attribute__((always_inline)) -> float {
    if constexpr (std::is_same_v<SW_T, half>) { return __half2float(sW[hf][qt][kt]); }
    else { return sW[hf][qt][kt]; }
  };

  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int rem = tiles & 3;
  const int trip = (rem == 3 || rem == 1) ? 1 : 0;
  const int quads = (rem == 1 ? tiles - 5 : tiles - rem) >> 2;
  const int rowItems = quads + trip;
  const int totalItems = PAIR_HF ? (nLiveHf * rowItems + 1) : rowItems;
  const int kMin = min(max(minKeep, 3), tiles);
  const int kMax = min(max(maxKeep, kMin), tiles);

  for (int it = warp; it < totalItems; it += 8) {
    const bool isPair = PAIR_HF && (it == nLiveHf * rowItems);
    const int hf = isPair ? 0 : (PAIR_HF ? (it / rowItems) : 0);
    const int qi = isPair ? 0 : (PAIR_HF ? (it - hf * rowItems) : it);
    const int sg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const uint32_t g4 = (uint32_t)(sg >> 1);
    const uint32_t sub = (uint32_t)(sg & 1);
    const uint32_t slot = isPair ? 32u : ((sub << 4) | (uint32_t)qi);
    const bool bad = isPair ? ((sBad[0] | (nLiveHf > 1 ? sBad[1] : 0u)) != 0u) : (sBad[hf] != 0u);

    uint64_t selected;
    if (bad || kMin >= tiles) {
      selected = fullM;
    } else {
      float w0 = 0.f, w1 = 0.f;
      if (isPair) {
        const int qt0 = tiles - 2;
        const float invN = (nLiveHf > 1) ? 0.25f : 0.5f;
        if (lane < tiles) {
          float s = loadW(0, qt0, lane) + loadW(0, qt0 + 1, lane);
          if (nLiveHf > 1) s += loadW(1, qt0, lane) + loadW(1, qt0 + 1, lane);
          w0 = s * invN;
        }
        if constexpr (MAX_T > 32) {
          if (lane + 32 < tiles) {
            float s = loadW(0, qt0, lane + 32) + loadW(0, qt0 + 1, lane + 32);
            if (nLiveHf > 1) s += loadW(1, qt0, lane + 32) + loadW(1, qt0 + 1, lane + 32);
            w1 = s * invN;
          }
        }
      } else {
        const int qt0 = 4 * qi;
        const int kind = (qi < quads) ? 4 : 3;
        const float invK = (kind == 4) ? 0.25f : (1.f / 3.f);
        if (lane < tiles) {
          float s = loadW(hf, qt0, lane) + loadW(hf, qt0 + 1, lane) + loadW(hf, qt0 + 2, lane);
          if (kind == 4) s += loadW(hf, qt0 + 3, lane);
          w0 = s * invK;
        }
        if constexpr (MAX_T > 32) {
          if (lane + 32 < tiles) {
            float s = loadW(hf, qt0, lane + 32) + loadW(hf, qt0 + 1, lane + 32) + loadW(hf, qt0 + 2, lane + 32);
            if (kind == 4) s += loadW(hf, qt0 + 3, lane + 32);
            w1 = s * invK;
          }
        }
      }

      uint64_t pinned = chainFloor & fullM;
      if (spDiag & 2u) {
        const int rLo = isPair ? (4 * blkIdx) : (2 * sg);
        const int rHi = isPair ? min(n, 4 * blkIdx + 4) - 1 : min(n, 2 * sg + 2) - 1;
        const int rt0 = rLo >> 6, rt1 = rHi >> 6;
        if (rt0 < tiles) pinned |= (1ull << rt0);
        if (rt1 < tiles) pinned |= (1ull << rt1);
      }
      if (pinLast) pinned |= (1ull << (tiles - 1));

      selected = pinned;
      int nSel = __popcll(selected);
      const bool p0 = (lane < tiles) && (((selected >> lane) & 1ull) != 0ull);
      float mass = p0 ? w0 : 0.f;
      float rem0 = (lane < tiles && !p0) ? w0 : -1.f;
      float rem1 = -1.f;
      if constexpr (MAX_T > 32) {
        const bool p1 = (lane + 32 < tiles) && (((selected >> (lane + 32)) & 1ull) != 0ull);
        if (p1) mass += w1;
        rem1 = (lane + 32 < tiles && !p1) ? w1 : -1.f;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        mass += __shfl_xor_sync(0xffffffffu, mass, o);
      }
      while (nSel < tiles && nSel < kMax) {
        const uint32_t k0 = (rem0 >= 0.f) ? (__float_as_uint(rem0) + 1u) : 0u;
        uint32_t kMaxU = k0;
        uint32_t k1 = 0u;
        if constexpr (MAX_T > 32) {
          k1 = (rem1 >= 0.f) ? (__float_as_uint(rem1) + 1u) : 0u;
          if (k1 > kMaxU) kMaxU = k1;
        }
        const uint32_t bestU = __reduce_max_sync(0xffffffffu, kMaxU);
        if (bestU == 0u) break;
        const float bestV = __uint_as_float(bestU - 1u);
        if (nSel >= kMin && mass >= massFloor && bestV * (float)tiles < thr) break;
        const uint32_t b0 = __ballot_sync(0xffffffffu, k0 == bestU);
        int bestI;
        if constexpr (MAX_T > 32) {
          if (b0 != 0u) { bestI = __ffs((int)b0) - 1; }
          else { bestI = 32 + __ffs((int)__ballot_sync(0xffffffffu, k1 == bestU)) - 1; }
        } else {
          bestI = __ffs((int)b0) - 1;
        }
        selected |= (1ull << bestI);
        mass += bestV;
        ++nSel;
        if (lane == bestI) rem0 = -1.f;
        if constexpr (MAX_T > 32) {
          if (lane + 32 == bestI) rem1 = -1.f;
        }
      }
      if (__popcll(selected) < 3) selected = (selected | 7ull) & fullM;
    }
#if LF_FL64_SEER_H8
    if (lane == 0) itemMask[seer_d64::pack8MaskSlot(g4, h, heads, slot)] = selected;
#else
    if (lane == 0) itemMask[(((size_t)g4 * 4u + (size_t)h) << 6) + (size_t)slot] = selected;
#endif
  }
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = 6u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
#if LF_FL64_SEER_H8
    spBuf[3] = (uint32_t)heads;
#else
    spBuf[3] = 4u;
#endif
    spBuf[4] = 0u;
    spBuf[5] = (uint32_t)n;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)q8; (void)kvPack; (void)n; (void)tiles; (void)spDiag; (void)chainFloor;
#if LF_FL64_SEER_H8
  (void)heads;
#endif
  (void)qScale; (void)massFloor; (void)thr; (void)minKeep; (void)maxKeep;
  (void)pinLast; (void)bMax; (void)spBuf;
#endif
}
#if LF_FL64_SEER_H8
cudaError_t launchD64Pack8JointSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                          int n, int stride, int heads, uint64_t chainFloor,
                                          float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  if (!q8 || !kvPack || !bias || !bMax || !spBuf ||
      n < 1 || n > MAX_N16 || stride < n || !seer_d64::headsValid(heads))
    return cudaErrorInvalidValue;
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  const int rg2 = (n + 1) / 2;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16)
    return cudaErrorInvalidValue;
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  const cudaError_t bErr = cudaGetLastError();
  if (bErr != cudaSuccess) return bErr;
  constexpr int jStride = (LF_FL64_SEER8_STRIDE > 0) ? LF_FL64_SEER8_STRIDE : 1;
  const float massFloor = 0.01f * (float)LF_FL64_SEER8_JOINT_F;
  const float thr = 0.01f * (float)LF_FL64_SEER8_JOINT_T;
  const bool pinLast = ((n & 63) != 0);
  const int rem = tiles & 3;
  const bool needPair = (rem == 1 || rem == 2);
  const int g4Cnt = (rg2 + 1) / 2;
  auto launchP = [&](auto maxTTag, auto pairTag) {
    constexpr bool PF = decltype(pairTag)::value;
    const unsigned gx = (unsigned)(PF ? g4Cnt : rg2);
    seerD64Pack8JointMaskK<jStride, decltype(maxTTag)::value, PF><<<dim3(gx, (unsigned)heads), 256, 0, stream>>>(
        q8, kvPack, n, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL64_SEER8_JOINT_MIN_K, LF_FL64_SEER8_JOINT_MAX_K, pinLast, bMax, spBuf);
  };
  if (tiles <= 32) {
    if (needPair) launchP(std::integral_constant<int, 32>{}, std::true_type{});
    else          launchP(std::integral_constant<int, 32>{}, std::false_type{});
  } else {
    if (needPair) launchP(std::integral_constant<int, 64>{}, std::true_type{});
    else          launchP(std::integral_constant<int, 64>{}, std::false_type{});
  }
  return cudaGetLastError();
}
#else
void launchD64Pack8JointSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                   int n, int stride, int heads, uint64_t chainFloor,
                                   float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  if (!q8 || !kvPack || !bias || !bMax || !spBuf ||
      n < 1 || n > MAX_N16 || stride < n || heads != 4) return;
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  const int rg2 = (n + 1) / 2;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  constexpr int jStride = (LF_FL64_SEER8_STRIDE > 0) ? LF_FL64_SEER8_STRIDE : 1;
  const float massFloor = 0.01f * (float)LF_FL64_SEER8_JOINT_F;
  const float thr = 0.01f * (float)LF_FL64_SEER8_JOINT_T;
  const bool pinLast = ((n & 63) != 0);
  const int rem = tiles & 3;
  const bool needPair = (rem == 1 || rem == 2);
  const int g4Cnt = (rg2 + 1) / 2;
  auto launchP = [&](auto maxTTag, auto pairTag) {
    constexpr bool PF = decltype(pairTag)::value;
    const unsigned gx = (unsigned)(PF ? g4Cnt : rg2);
    seerD64Pack8JointMaskK<jStride, decltype(maxTTag)::value, PF><<<dim3(gx, 4u), 256, 0, stream>>>(
        q8, kvPack, n, tiles, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL64_SEER8_JOINT_MIN_K, LF_FL64_SEER8_JOINT_MAX_K, pinLast, bMax, spBuf);
  };
  if (tiles <= 32) {
    if (needPair) launchP(std::integral_constant<int, 32>{}, std::true_type{});
    else          launchP(std::integral_constant<int, 32>{}, std::false_type{});
  } else {
    if (needPair) launchP(std::integral_constant<int, 64>{}, std::true_type{});
    else          launchP(std::integral_constant<int, 64>{}, std::false_type{});
  }
}
#endif
#endif

}  // namespace seer
#endif
#endif

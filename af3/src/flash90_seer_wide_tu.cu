// Separate translation unit for Hopper wide-pair (8-bit/16-bit) and OFold SeerAttention selectors.
// Omitted by --models= when no named model has wide pairs >= 256 (UNITS['wide']); always linked in cf-af2.
#include "af2_only.h"
#include "flash90_4x4_common.cuh"
#define LF_SEER_KERNEL_TU 1
#define LF_SEER_WIDE_TU 1
#include "seer_meta.cuh"
#undef LF_SEER_WIDE_TU
#undef LF_SEER_KERNEL_TU
#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif
#if LF_FL_SP_SEER != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER_ON || LF_AF2_SP || LF_AF2_MSA16_SP_ON || LF_AF2_MSA8_SP_ON || (defined(LF_AF2_SEER_SM12) && LF_AF2_SEER_SM12)) && LF_FL_SEER_MEAN64
#include "flash90_seer_common.cuh"
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
#include "ofold_spatt_bridge.h"
#endif

namespace seer {
#if LF_FL8_SEER_WIDE
#if LF_FL_SEER_WIDE_JOINT
// Wide 8-bit joint per-item selector (Mol-1 H=10/14, Protenix-2 H=8, OpenDDE H=12, OpenDDE-v2 H=16).
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
template <int MAX_T, bool PAIR_HF, int PEAK = LF_FL8_SEER_WIDE_PEAK, class FloorT = WideFloor>
__global__ void __launch_bounds__(JointCTA<MAX_T>::threads, JointCTA<MAX_T>::minBlocks) seerWideJointMaskK(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, const float* __restrict__ bMax,
    int n,
#if LF_AF2_MSA8_SP_ON
    int rows,
#endif
    int tiles, int heads, uint32_t spDiag, const __grid_constant__ FloorT chainFloor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    uint32_t* __restrict__ spBuf) {
#else
template <int MAX_T, bool PAIR_HF>
__global__ void __launch_bounds__(JointCTA<MAX_T>::threads, JointCTA<MAX_T>::minBlocks) seerWideJointMaskK(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, const float* __restrict__ bMax,
#if LF_AF2_MSA8_SP_ON
    int n, int rows, int tiles, int heads, uint32_t spDiag, const __grid_constant__ WideFloor chainFloor,
#else
    int n, int tiles, int heads, uint32_t spDiag, const __grid_constant__ WideFloor chainFloor,
#endif
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    uint32_t* __restrict__ spBuf) {
#endif
#if LF_FL90
  const int blkIdx = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
#if LF_AF2_MSA8_SP_ON
  const int rg4 = (rows + 3) >> 2;
#else
  const int rg4 = (n + 3) >> 2;
#endif
  constexpr int N_HF = PAIR_HF ? 2 : 1;
  const int nLiveHf = PAIR_HF ? ((2 * blkIdx + 1 < rg4) ? 2 : 1) : 1;
  const int W = heads * 32;
  const int sub = lane >> 2;        // 0..7 (8 tokens in parallel)
  const int c8 = (lane & 3) * 8;    // 0, 8, 16, 24 (8-byte coalesced uint2)

  __shared__ __align__(4) half sQ[MAX_T][32];
  __shared__ __align__(4) half sK[MAX_T][34];
  __shared__ float sW[N_HF][MAX_T][JointCTA<MAX_T>::cols];
  __shared__ uint32_t sBad[N_HF];

  if (tid < N_HF) { sBad[tid] = 0u; }
  __syncthreads();

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const int r0 = rg * 4;
    bool badInput = false;
    constexpr int step = LF_FL8_SEER_WIDE_ALL ? 1 : 2;
#pragma unroll 1
    for (int t = warp; t < tiles; t += JointCTA<MAX_T>::warps) {
      const int len = min(64, n - t * 64);
      float aq[8]{}, ak[8]{};
      int cnt = 0;
#pragma unroll 1
      for (int rr = 0; rr < 4; ++rr) {
        const int r = r0 + rr;
#if LF_AF2_MSA8_SP_ON
        if (r >= rows) { break; }
#else
        if (r >= n) { break; }
#endif
        const uint8_t* qr = q8 + ((size_t)r * (size_t)n + (size_t)(t * 64)) * (size_t)(2 * W) + (size_t)h * 32u + (size_t)c8;
        const uint8_t* kr = kv + (((size_t)rg * (size_t)tiles + (size_t)t) * (size_t)heads + (size_t)h) * 16384u + (size_t)rr * 2048u;
#pragma unroll 1
        for (int tok = (LF_FL8_SEER_WIDE_ALL ? 0 : (rr & 1)) + sub * step; tok < len; tok += 8 * step, ++cnt) {
          const uint2 qv = __ldg(reinterpret_cast<const uint2*>(qr + (size_t)tok * (size_t)(2 * W)));
          const uint2 kw = __ldg(reinterpret_cast<const uint2*>(kr + (size_t)tok * 32u + (size_t)(c8 ^ ((tok & 4) << 2))));
          float f0, f1, f2, f3;
          unpackE4m3x4ToF(qv.x, f0, f1, f2, f3);
          aq[0] += f0; aq[1] += f1; aq[2] += f2; aq[3] += f3;
          unpackE4m3x4ToF(qv.y, f0, f1, f2, f3);
          aq[4] += f0; aq[5] += f1; aq[6] += f2; aq[7] += f3;
          unpackE4m3x4ToF(kw.x, f0, f1, f2, f3);
          ak[0] += f0; ak[1] += f1; ak[2] += f2; ak[3] += f3;
          unpackE4m3x4ToF(kw.y, f0, f1, f2, f3);
          ak[4] += f0; ak[5] += f1; ak[6] += f2; ak[7] += f3;
        }
      }
#pragma unroll
      for (int o = 4; o <= 16; o <<= 1) {
        cnt += __shfl_xor_sync(~0u, cnt, o);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          aq[e] += __shfl_xor_sync(~0u, aq[e], o);
          ak[e] += __shfl_xor_sync(~0u, ak[e], o);
        }
      }
      if (sub == 0) {
        const float inv = 1.f / (float)max(cnt, 1);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (!isfinite(aq[e]) || !isfinite(ak[e])) { badInput = true; }
          sQ[t][c8 + e] = __float2half_rn(aq[e] * inv);
          sK[t][c8 + e] = __float2half_rn(ak[e] * inv);
        }
      }
    }
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
      jointPhaseB<MAX_T>(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad);
    }
    __syncthreads();
  }

#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
  jointPhaseC<MAX_T, PAIR_HF, PEAK>(
#else
  jointPhaseC<MAX_T, PAIR_HF, LF_FL8_SEER_WIDE_PEAK>(
#endif
      blkIdx, h,
#if LF_AF2_MSA8_SP_ON
      rows,
#else
      n,
#endif
      0, rg4, nLiveHf, tiles, heads, spDiag, chainFloor,
      massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, false, true, false,
      sW, sBad, spBuf);
#else
#if LF_AF2_MSA8_SP_ON
  (void)q8; (void)kv; (void)bMax; (void)n; (void)rows; (void)tiles; (void)heads; (void)spDiag; (void)chainFloor;
#else
  (void)q8; (void)kv; (void)bMax; (void)n; (void)tiles; (void)heads; (void)spDiag; (void)chainFloor;
#endif
  (void)massFloor; (void)thr; (void)minKeep; (void)maxKeep; (void)pinLast; (void)spBuf;
#endif
}
#endif
#ifndef LF_FL8_SEER_WIDE_8B
#define LF_FL8_SEER_WIDE_8B 0
#endif
constexpr int WIDE_TILE_WARPS = LF_FL8_SEER_WIDE_8B ? 2 : 1;
constexpr int WIDE_WARPS = 8 * WIDE_TILE_WARPS;
// Reads the packed keys and queries of four rows themselves (ginw90ManyK writes both), so the wide input projection needs no change.
// One or two warps per tile. Split channels only, preserving the token
// order within a channel and the block-wide nonfinite fallback.
__global__ void __launch_bounds__(32 * WIDE_WARPS, 1) seerWideMaskK(
    const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kv, const float* __restrict__ bMax,
#if LF_AF2_MSA8_SP_ON
    int n, int rows, int tiles, int heads, int topK, uint32_t spDiag, uint64_t chainFloor, uint32_t* __restrict__ spBuf) {
#else
    int n, int tiles, int heads, int topK, uint64_t chainFloor, uint32_t* __restrict__ spBuf) {
#endif
#if LF_FL90
  extern __shared__ __align__(16) half wideS[];
  const int g = blockIdx.x, W = heads * 32, KP = W + 2;   // (the keys' rows a word apart in the banks: 32 lanes read 32 tiles at once)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  half* const sQ = wideS;
  half* const sK = wideS + tiles * W;
  constexpr int V = 16 / WIDE_TILE_WARPS;
  const int span = W / WIDE_TILE_WARPS;
  const int col = (warp % WIDE_TILE_WARPS) * span + lane * V;
  auto load = [](const uint8_t* p) {
#if LF_FL8_SEER_WIDE_8B
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_uint4(u.x, u.y, 0u, 0u);
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
  };
  bool bad = false;
#pragma unroll 1
  for (int t = warp / WIDE_TILE_WARPS; t < tiles; t += WIDE_WARPS / WIDE_TILE_WARPS) {
    if (lane * V >= span) continue;
    const int len = min(64, n - t * 64);
    float aq[V]{}, ak[V]{};
    int cnt = 0;
#pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
      const int r = 4 * g + rr;
#if LF_AF2_MSA8_SP_ON
      if (r >= rows) break;
#else
      if (r >= n) break;
#endif
      const uint8_t* qr = q8 + ((size_t)r * n + t * 64) * (size_t)(2 * W) + col;
      const uint8_t* kr = kv + (((size_t)g * tiles + t) * heads + (col >> 5)) * 16384u + rr * 2048;
      constexpr int step = LF_FL8_SEER_WIDE_ALL ? 1 : 2;
#pragma unroll 1
      for (int tok = LF_FL8_SEER_WIDE_ALL ? 0 : (rr & 1); tok < len; tok += step, ++cnt) {
        const uint4 qv = load(qr + (size_t)tok * (2 * W));
        // Each group of four tokens swaps the two 16-byte halves of K.
        const uint4 kw = load(kr + tok * 32 + ((col & 31) ^ ((tok & 4) << 2)));
        auto add = [](float (&a)[V], const uint4& v) {
          const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
          for (int i = 0; i < V / 4; ++i) {
            float f0, f1, f2, f3;
            unpackE4m3x4ToF(w[i], f0, f1, f2, f3);
            a[4 * i] += f0; a[4 * i + 1] += f1; a[4 * i + 2] += f2; a[4 * i + 3] += f3;
          }
        };
        add(aq, qv); add(ak, kw);
      }
    }
    const float inv = 1.f / (float)max(cnt, 1);
#pragma unroll
    for (int e = 0; e < V; ++e) {
      if (!isfinite(aq[e]) || !isfinite(ak[e])) bad = true;
      sQ[t * W + col + e] = __float2half_rn(aq[e] * inv);
      sK[t * KP + col + e] = __float2half_rn(ak[e] * inv);
    }
  }
  const bool dense = __syncthreads_or(bad) != 0;
  uint64_t* const out = reinterpret_cast<uint64_t*>(spBuf + 16) + (size_t)g * heads * MAX_TILES16;
  const uint64_t fullM = tiles >= 64 ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
#pragma unroll 1
  for (int it = warp; it < heads * tiles; it += WIDE_WARPS) {
    const int h = it / tiles, qt = it - h * tiles;
    uint64_t m = 0ull;
    if (dense || kWant >= tiles) {
      m = fullM;
    } else {
      auto score = [&](int kt) -> float {
        if (kt >= tiles) return -1e30f;
        const half* a = sQ + qt * W + h * 32;
        const half* b = sK + kt * KP + h * 32;
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) dot = fmaf(__half2float(a[d]), __half2float(b[d]), dot);
        const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
        return (isfinite(dot) && isfinite(bm)) ? dot + bm : 1e30f;
      };
#if LF_FL8_SEER_WIDE_REDUX
      // score maps nonfinite inputs to the dense sentinel. Order the
      // remaining FP32 values as unsigned keys, tying both signed zeros.
      auto ordered = [](float x) {
        unsigned u = __float_as_uint(x);
        if (u == 0x80000000u) u = 0u;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      };
      unsigned rem0 = ordered(score(lane)), rem1 = ordered(score(lane + 32));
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
#else
      float rem0 = score(lane), rem1 = score(lane + 32);
#pragma unroll 1
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = rem1 > rem0 ? rem1 : rem0;
        int bestI = rem1 > rem0 ? lane + 32 : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(~0u, bestV, o);
          const int oi = __shfl_xor_sync(~0u, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        if (bestV >= 1e29f) { m = fullM; break; }   // (a value that is no number: every key tile)
        if (bestV <= -1e29f) break;
        m |= 1ull << bestI;
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
#endif
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    }
    if (lane == 0) out[h * MAX_TILES16 + qt] = m;
  }
  if (g == 0 && tid == 0) {
#if LF_AF2_MSA8_SP_ON
    spBuf[0] = 3u; spBuf[1] = spDiag; spBuf[2] = (uint32_t)tiles; spBuf[3] = (uint32_t)heads;
#else
    spBuf[0] = 3u; spBuf[1] = 2u; spBuf[2] = (uint32_t)tiles; spBuf[3] = (uint32_t)heads;
#endif
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
#if LF_AF2_MSA8_SP_ON
  (void)q8; (void)kv; (void)bMax; (void)n; (void)rows; (void)tiles; (void)heads; (void)topK; (void)spDiag; (void)chainFloor; (void)spBuf;
#else
  (void)q8; (void)kv; (void)bMax; (void)n; (void)tiles; (void)heads; (void)topK; (void)chainFloor; (void)spBuf;
#endif
#endif
}
#if LF_AF2_MSA8_SP_ON
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          WideFloor chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream,
                          int rows, bool rectRows) {
  const int effRows = (rows > 0) ? rows : n;
  if (!q8 || !kv || !bias || !bMax || !spBuf || n < 1 || n > MAX_N16 || stride < n ||
      effRows < 1 || effRows > MAX_RG4_16 * 4 || heads < 1 || heads > MAX_H) return;
  const int tiles = (n + 63) / 64;
  const int rg4 = (effRows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  const uint32_t spDiag = rectRows ? 0u : 2u;
#if LF_FL_SEER_WIDE_JOINT
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  const int g8Cnt = (rg4 + 1) / 2;
  const int last = ((n - 1) & 63) + 1;
  const float massFloor = 0.01f * (float)LF_FL8_SEER_WIDE_JOINT_F;
  const float thr = 0.01f * (float)LF_FL8_SEER_WIDE_JOINT_T;
  const bool pinLast = (last <= 48);
  const bool needPair = jointNeedPair(tiles, rg4, false);
#if LF_FL_SEER_JOINT_4W & 2
  if (tiles <= 16 && !needPair) {
    seerWideJointMaskK<16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n, effRows, tiles, heads, spDiag, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else if (tiles <= 16) {
    seerWideJointMaskK<16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n, effRows, tiles, heads, spDiag, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerWideJointMaskK<32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, effRows, tiles, heads, spDiag, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else if (tiles <= 32) {
    seerWideJointMaskK<32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, effRows, tiles, heads, spDiag, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else {
    seerWideJointMaskK<64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, effRows, tiles, heads, spDiag, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  }
  (void)topK;
  return;
#endif
  static LF_TLS bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(seerWideMaskK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)MAX_TILES16 * (MAX_H * 64 + 2) * sizeof(half)));
    if (e != cudaSuccess) { fprintf(stderr, "seer: %s\n", cudaGetErrorString(e)); exit(1); }
    attr = true;
  }
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  seerWideMaskK<<<rg4, 32 * WIDE_WARPS, (size_t)tiles * (heads * 64 + 2) * sizeof(half), stream>>>(
      q8, kv, bMax, n, effRows, tiles, heads, topK, spDiag, fixedFloor(chainFloor), spBuf);
}
#else
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          WideFloor chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
#if LF_FL_SEER_WIDE_JOINT
  const int rg4 = (n + 3) / 4;
  if (heads < 1 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  const int g8Cnt = (rg4 + 1) / 2;
  const int last = ((n - 1) & 63) + 1;
  const float massFloor = 0.01f * (float)LF_FL8_SEER_WIDE_JOINT_F;
  const float thr = 0.01f * (float)LF_FL8_SEER_WIDE_JOINT_T;
  const bool pinLast = (last <= 48);
  const bool needPair = jointNeedPair(tiles, rg4, false);
#if LF_FL_SEER_JOINT_4W & 2
  if (tiles <= 16 && !needPair) {
    seerWideJointMaskK<16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else if (tiles <= 16) {
    seerWideJointMaskK<16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerWideJointMaskK<32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else if (tiles <= 32) {
    seerWideJointMaskK<32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  } else {
    seerWideJointMaskK<64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n, tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL8_SEER_WIDE_JOINT_MAX_K, pinLast, spBuf);
  }
  (void)topK;
  return;
#endif
  static LF_TLS bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(seerWideMaskK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((size_t)MAX_TILES16 * (MAX_H * 64 + 2) * sizeof(half)));
    if (e != cudaSuccess) { fprintf(stderr, "seer: %s\n", cudaGetErrorString(e)); exit(1); }
    attr = true;
  }
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  seerWideMaskK<<<(n + 3) / 4, 32 * WIDE_WARPS, (size_t)tiles * (heads * 64 + 2) * sizeof(half), stream>>>(
      q8, kv, bMax, n, tiles, heads, topK, fixedFloor(chainFloor), spBuf);
}
#endif  // LF_AF2_MSA8_SP_ON
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
void launchWide8SafeSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads,
                               seer_wide_safe::ChainFloorSpec chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads <= 4 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL_SEER_WIDE_SAFE_F;
  const float thr = 0.01f * (float)LF_FL_SEER_WIDE_SAFE_T;
  const bool pinLast = seer_wide_safe::pinTailFor(n, true);
  const bool needPair = jointNeedPair(tiles, rg4, false);
  constexpr int kPeak = LF_FL_SEER_WIDE_SAFE_PEAK;
  using FloorT = seer_wide_safe::ChainFloorSpec;
#if LF_FL_SEER_JOINT_4W & 2
  if (tiles <= 16 && !needPair) {
    seerWideJointMaskK<16, false, kPeak, FloorT><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n,
#if LF_AF2_MSA8_SP_ON
        n,  // This AF3 selector always uses a square grid.
#endif
        tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, spBuf);
  } else if (tiles <= 16) {
    seerWideJointMaskK<16, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        q8, kv, bMax, n,
#if LF_AF2_MSA8_SP_ON
        n,  // This AF3 selector always uses a square grid.
#endif
        tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerWideJointMaskK<32, false, kPeak, FloorT><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n,
#if LF_AF2_MSA8_SP_ON
        n,  // This AF3 selector always uses a square grid.
#endif
        tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, spBuf);
  } else if (tiles <= 32) {
    seerWideJointMaskK<32, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n,
#if LF_AF2_MSA8_SP_ON
        n,  // This AF3 selector always uses a square grid.
#endif
        tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, spBuf);
  } else {
    seerWideJointMaskK<64, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        q8, kv, bMax, n,
#if LF_AF2_MSA8_SP_ON
        n,  // This AF3 selector always uses a square grid.
#endif
        tiles, heads, 2u, chainFloor,
        massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, spBuf);
  }
}
#endif
#endif

#if LF_FL16_SEER_WIDE != 0
// Wide gated 16-bit 64-tile SeerAttention selector (heads in 5..16, D=32, whole or chunked):
// computes per-(rg4, head) tile means directly from qkvg in 8.25 KiB SMEM (zero qMean/kMean HBM),
// then selects top-K + row-diagonal + !hasFullTile(c) chain floor with dense NaN/Inf fallback.
// LF_FL16_SEER_SCAN 1: every Q and K value is read and checked for a non-finite one. 0: only the tokens that make the means (one in
// JSTRIDE), eight reads in flight. The same means and masks for finite input, at a quarter of the traffic.
#ifndef LF_FL16_SEER_SCAN
#define LF_FL16_SEER_SCAN 0
#endif
template <bool QBYTES, int JSTRIDE>
__global__ void __launch_bounds__(256, 4) seerGated16MeanMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int heads, int topK, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4);
  const size_t W = (size_t)heads * 32u;
  const size_t jStrideH = 4u * W, rowStrideH = (size_t)n * jStrideH;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  const size_t jStrideB = 8u * W, rowStrideB = (size_t)n * jStrideB;
  __shared__ half sQ[MAX_TILES16][32];
  // A warp reads the same channel from consecutive key tiles. Offset each row by one extra bank.
  __shared__ half sK[MAX_TILES16][32 + 2];
  bool badInput = false;
  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq = 0.f, sk = 0.f;
    int cnt = 0;
#if !LF_FL16_SEER_SCAN
    constexpr int NS = JSTRIDE >= 8 ? 64 / JSTRIDE : 8;   // (reads in flight: 16 spill)
    static_assert(64 % (NS * JSTRIDE) == 0, "the sampled tokens of a tile");
#pragma unroll 1
    for (int r = r0; r < rEnd; ++r)
#pragma unroll 1
    for (int j0 = jStart; j0 < jEnd; j0 += NS * JSTRIDE) {
      const size_t rOffH = (size_t)r * rowStrideH, rOffB = (size_t)r * rowStrideB;
      float qv[NS], kv[NS];
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        const int j = j0 + i * JSTRIDE;
        qv[i] = kv[i] = 0.f;
        if (j < jEnd) {
          kv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          if constexpr (QBYTES) qv[i] = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
          else                  qv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
        }
      }
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        if (j0 + i * JSTRIDE < jEnd) {
          if (!isfinite(qv[i]) || !isfinite(kv[i])) badInput = true;
          sq += qv[i]; sk += kv[i]; ++cnt;
        }
      }
    }
#else
    for (int r = r0; r < rEnd; ++r) {
      const size_t rOffH = (size_t)r * rowStrideH;
      const size_t rOffB = (size_t)r * rowStrideB;
      // Scan every input for nonfinite values. Only the original stride
      // contributes to the means, in the same order.
      for (int j = jStart; j < jEnd; ++j) {
        const float kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
        float qv;
        if constexpr (QBYTES) {
          qv = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
        } else {
          qv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
        }
        if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
        if ((j - jStart) % JSTRIDE != 0) continue;
        sq += qv; sk += kv; ++cnt;
      }
    }
#endif
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    sQ[t][lane] = __float2half_rn(sq * (inv * qScale));
    sK[t][lane] = __float2half_rn(sk * inv);
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * heads + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
#if LF_FL16_SEER_GROUPS
  __shared__ uint64_t picked[MAX_TILES16];
#endif
  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
    } else {
#if LF_FL16_SEER_WIDE_REDUX
      const int inactive = meanScoreKey(-1e30f);
      int rem0 = meanScoreKey(scoreTile(qt, lane)), rem1 = meanScoreKey(scoreTile(qt, lane + 32));
      for (int sel = 0; sel < kWant; ++sel) {
        const int best = __reduce_max_sync(~0u, max(rem0, rem1));
        if (best >= meanScoreKey(1e29f)) { m = fullM; break; }
        if (best <= meanScoreKey(-1e29f)) break;
        const int bestI = __reduce_min_sync(~0u, rem0 == best ? lane : (rem1 == best ? lane + 32 : 64));
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = inactive;
        if (lane + 32 == bestI) rem1 = inactive;
      }
#else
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
#endif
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
#if LF_FL16_SEER_GROUPS
    if (lane == 0) picked[qt] = m;
#else
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
#endif
  }
#if LF_FL16_SEER_GROUPS
  // The row pin is shared across every query in this group. Storing it
  // on both halves of a PAIR8 also handles a chunk spanning a boundary.
  __syncthreads();
  using Groups = fl90::Wide16Groups;
  if (tid <= Groups::PAIR) {
    const int q = Groups::start(tiles, tid);
    const int width = tid == Groups::PAIR ? 2 : (tid >= Groups::TRIP ? 3 : 4);
    if (q >= 0 && q + width <= tiles) {
      uint64_t m = picked[q] | picked[q + 1];
      if (width >= 3) m |= picked[q + 2];
      if (width == 4) m |= picked[q + 3];
      if (spDiag & 2u) {
        const int first = (chunkRow0 + r0) >> 6, last = (chunkRow0 + rEnd - 1) >> 6;
        m |= (1ull << first) | (1ull << last);
        if (spDiag & 8u) {
          if (first > 0) m |= 1ull << (first - 1);
          if (last + 1 < tiles) m |= 1ull << (last + 1);
        }
      }
      itemMask[maskBase + tid] = m;
    }
  }
#endif
  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
#if LF_FL16_SEER_GROUPS
    spBuf[0] = Groups::TAG;
#else
    spBuf[0] = 3u;
#endif
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)heads; (void)topK;
  (void)spDiag; (void)chainFloor; (void)qScale; (void)bMax; (void)spBuf;
#endif
}
#if LF_FL_SEER_WIDE_JOINT
// Wide 16-bit joint per-item selector (Mol-1, Protenix-2, OpenDDE, OpenDDE-v2; supports chunked rows & QBYTES).
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
template <bool QBYTES, int JSTRIDE, int MAX_T, bool PAIR_HF, int PEAK = 0, class FloorT = uint64_t>
__global__ void __launch_bounds__(JointCTA<MAX_T>::threads, JointCTA<MAX_T>::minBlocks) seerGated16JointMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int heads, uint32_t spDiag,
    const __grid_constant__ FloorT chainFloor, float qScale,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#else
template <bool QBYTES, int JSTRIDE, int MAX_T, bool PAIR_HF>
__global__ void __launch_bounds__(JointCTA<MAX_T>::threads, JointCTA<MAX_T>::minBlocks) seerGated16JointMaskK(
    const half* __restrict__ qkvg,
    int n, int rows, int chunkRow0, int tiles, int heads, uint32_t spDiag,
    uint64_t chainFloor, float qScale,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf) {
#endif
#if LF_FL90
  const int blkIdx = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg4 = (rows + 3) >> 2;
  constexpr int N_HF = PAIR_HF ? 2 : 1;
  const int nLiveHf = PAIR_HF ? ((2 * blkIdx + 1 < rg4) ? 2 : 1) : 1;
  const size_t W = (size_t)heads * 32u;
  const size_t jStrideH = 4u * W, rowStrideH = (size_t)n * jStrideH;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);
  const size_t jStrideB = 8u * W, rowStrideB = (size_t)n * jStrideB;

  __shared__ __align__(4) half sQ[MAX_T][32];
  __shared__ __align__(4) half sK[MAX_T][34];
  __shared__ float sW[N_HF][MAX_T][JointCTA<MAX_T>::cols];
  __shared__ uint32_t sBad[N_HF];

  if (tid < N_HF) { sBad[tid] = 0u; }
  __syncthreads();

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const int r0 = rg * 4, rEnd = min(rows, r0 + 4);
    bool badInput = false;
    for (int t = warp; t < tiles; t += JointCTA<MAX_T>::warps) {
      const int jStart = t * 64, jEnd = min(n, jStart + 64);
      float sq = 0.f, sk = 0.f;
      int cnt = 0;
#if !LF_FL16_SEER_SCAN
      constexpr int NS = JSTRIDE >= 8 ? 64 / JSTRIDE : 8;   // (reads in flight: 16 spill)
      static_assert(64 % (NS * JSTRIDE) == 0, "the sampled tokens of a tile");
#pragma unroll 1
      for (int r = r0; r < rEnd; ++r)
#pragma unroll 1
      for (int j0 = jStart; j0 < jEnd; j0 += NS * JSTRIDE) {
        const size_t rOffH = (size_t)r * rowStrideH, rOffB = (size_t)r * rowStrideB;
        float qv[NS], kv[NS];
#pragma unroll
        for (int i = 0; i < NS; ++i) {
          const int j = j0 + i * JSTRIDE;
          qv[i] = kv[i] = 0.f;
          if (j < jEnd) {
            kv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
            if constexpr (QBYTES) { qv[i] = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]); }
            else                  { qv[i] = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]); }
          }
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
          if (j0 + i * JSTRIDE < jEnd) {
            if (!isfinite(qv[i]) || !isfinite(kv[i])) { badInput = true; }
            sq += qv[i]; sk += kv[i]; ++cnt;
          }
        }
      }
#else
      for (int r = r0; r < rEnd; ++r) {
        const size_t rOffH = (size_t)r * rowStrideH;
        const size_t rOffB = (size_t)r * rowStrideB;
        for (int j = jStart; j < jEnd; ++j) {
          const float kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          float qv;
          if constexpr (QBYTES) {
            qv = e4m3ToF(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
          } else {
            qv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
          }
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          if ((j - jStart) % JSTRIDE != 0) { continue; }
          sq += qv; sk += kv; ++cnt;
        }
      }
#endif
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      sQ[t][lane] = __float2half_rn(sq * (inv * qScale));
      sK[t][lane] = __float2half_rn(sk * inv);
    }
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
      jointPhaseB<MAX_T>(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad);
    }
    __syncthreads();
  }

  const bool noPair = (LF_FL16_SEER_NOPAIR != 0) && ((tiles & 3) == 2);
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
  jointPhaseC<MAX_T, PAIR_HF, PEAK>(blkIdx, h, rows, chunkRow0, rg4, nLiveHf, tiles, heads, spDiag, chainFloor,
                                    massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, true, false, noPair,
                                    sW, sBad, spBuf);
#else
  jointPhaseC<MAX_T, PAIR_HF>(blkIdx, h, rows, chunkRow0, rg4, nLiveHf, tiles, heads, spDiag, chainFloor,
                              massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, true, false, noPair,
                              sW, sBad, spBuf);
#endif
#else
  (void)qkvg; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)heads; (void)spDiag;
  (void)chainFloor; (void)qScale; (void)massFloor; (void)thr; (void)minKeep; (void)maxKeep;
  (void)pinLast; (void)bMax; (void)spBuf;
#endif
}
#endif
#if LF_AF2_MSA16_SP_ON
#define LF_WIDE16_JOINT_DIAG (rectRows ? 0u : 2u)
#define LF_WIDE16_MEAN_DIAG  (rectRows ? 1u : 2u)
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream,
                                bool rectRows) {
  if (!qkvg || !bias || !bMax || !spBuf || n < 1 || n > MAX_N16 || stride < n ||
      rows < 1 || rows > MAX_RG4_16 * 4 || heads <= 4 || heads > MAX_H) return;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
#else
#define LF_WIDE16_JOINT_DIAG 2u
#define LF_WIDE16_MEAN_DIAG  2u
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  if (!qkvg || !bias || !bMax || !spBuf || n < 1 || n > MAX_N16 || stride < n ||
      rows < 1 || rows > n || chunkRow0 < 0 || chunkRow0 > n - rows ||
      heads <= 4 || heads > MAX_H) return;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
#endif
  if (chunkRow0 == 0) {
    launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  }
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
#if LF_FL_SEER_WIDE_JOINT
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_F;
  const float thr       = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_T;
  const bool pinLast    = ((n & 63) != 0);
  const bool noPair     = (LF_FL16_SEER_NOPAIR != 0) && ((tiles & 3) == 2);
  const bool needPair   = jointNeedPair(tiles, rg4, noPair);
  auto launchG16 = [&](auto qbTag) {
    constexpr bool QB = decltype(qbTag)::value;
#if LF_FL_SEER_JOINT_4W & 4
    if (tiles <= 16 && !needPair) {
      seerGated16JointMaskK<QB, jStride, 16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, LF_WIDE16_JOINT_DIAG, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else if (tiles <= 16) {
      seerGated16JointMaskK<QB, jStride, 16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, LF_WIDE16_JOINT_DIAG, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else
#endif
    if (tiles <= 32 && !needPair) {
      seerGated16JointMaskK<QB, jStride, 32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, LF_WIDE16_JOINT_DIAG, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else if (tiles <= 32) {
      seerGated16JointMaskK<QB, jStride, 32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, LF_WIDE16_JOINT_DIAG, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
    } else {
      seerGated16JointMaskK<QB, jStride, 64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, LF_WIDE16_JOINT_DIAG, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
    }
  };
  if (qBytes) { launchG16(std::true_type{}); }
  else        { launchG16(std::false_type{}); }
  (void)topK;
  return;
#endif
  if (qBytes) {
    seerGated16MeanMaskK<true, jStride><<<dim3(rg4, heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, LF_WIDE16_MEAN_DIAG, chainFloor, qScale, bMax, spBuf);
  } else {
    seerGated16MeanMaskK<false, jStride><<<dim3(rg4, heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, topK, LF_WIDE16_MEAN_DIAG, chainFloor, qScale, bMax, spBuf);
  }
}
#undef LF_WIDE16_JOINT_DIAG
#undef LF_WIDE16_MEAN_DIAG
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
void launchWide16SafeSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, seer_wide_safe::ChainFloorSpec chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (heads <= 4 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (chunkRow0 == 0) {
    launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  }
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL_SEER_WIDE_SAFE_F;
  const float thr       = 0.01f * (float)LF_FL_SEER_WIDE_SAFE_T;
  const bool pinLast    = seer_wide_safe::pinTailFor(n, false);
  const bool noPair     = (LF_FL16_SEER_NOPAIR != 0) && ((tiles & 3) == 2);
  const bool needPair   = jointNeedPair(tiles, rg4, noPair);
  constexpr int kPeak   = LF_FL_SEER_WIDE_SAFE_PEAK;
  using FloorT          = seer_wide_safe::ChainFloorSpec;
  auto launchG16 = [&](auto qbTag) {
    constexpr bool QB = decltype(qbTag)::value;
#if LF_FL_SEER_JOINT_4W & 4
    if (tiles <= 16 && !needPair) {
      seerGated16JointMaskK<QB, jStride, 16, false, kPeak, FloorT><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, bMax, spBuf);
    } else if (tiles <= 16) {
      seerGated16JointMaskK<QB, jStride, 16, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, bMax, spBuf);
    } else
#endif
    if (tiles <= 32 && !needPair) {
      seerGated16JointMaskK<QB, jStride, 32, false, kPeak, FloorT><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, bMax, spBuf);
    } else if (tiles <= 32) {
      seerGated16JointMaskK<QB, jStride, 32, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, bMax, spBuf);
    } else {
      seerGated16JointMaskK<QB, jStride, 64, true, kPeak, FloorT><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
          qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
          massFloor, thr, LF_FL_SEER_WIDE_SAFE_MIN_K, LF_FL_SEER_WIDE_SAFE_MAX_K, pinLast, bMax, spBuf);
    }
  };
  if (qBytes) { launchG16(std::true_type{}); }
  else        { launchG16(std::false_type{}); }
}
#endif
#endif

}  // namespace seer

#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT && LF_FL_SP_SEER != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER_ON || LF_AF2_SP) && LF_FL_SEER_MEAN64 && LF_FL16_SEER_WIDE != 0 && LF_FL_SEER_WIDE_JOINT != 0
namespace seer {
bool ofold16SelectorReadyTU() {
#if defined(LF_BUILD_NO_FL90_TAILS) && LF_BUILD_NO_FL90_TAILS
  return false;
#else
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
  if (!biasMaxTile16ReadyTU()) return false;
  cudaFuncAttributes aSel{};
  if (cudaFuncGetAttributes(&aSel, seerGated16JointMaskK<false, jStride, 32, false>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return (aSel.ptxVersion >= 90 || aSel.binaryVersion >= 90);
#endif
}

void launchOfold16JointSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                  int stride, int heads, uint64_t chainFloor, float qScale, bool computeBias,
                                  float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (heads < 1 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (computeBias) {
    launchBiasMaxTile16TU(bias, n, stride, tiles, heads, bMax, stream);
  }
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_F;
  const float thr       = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_T;
  const bool pinLast    = ((n & 63) != 0);
  const bool noPair     = (LF_FL16_SEER_NOPAIR != 0) && ((tiles & 3) == 2);
  const bool needPair   = jointNeedPair(tiles, rg4, noPair);
#if LF_FL_SEER_JOINT_4W & 4
  if (tiles <= 16 && !needPair) {
    seerGated16JointMaskK<false, jStride, 16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else if (tiles <= 16) {
    seerGated16JointMaskK<false, jStride, 16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerGated16JointMaskK<false, jStride, 32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else if (tiles <= 32) {
    seerGated16JointMaskK<false, jStride, 32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else {
    seerGated16JointMaskK<false, jStride, 64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  }
}
}  // namespace seer
#endif

#endif

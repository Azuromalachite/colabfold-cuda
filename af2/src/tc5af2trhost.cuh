// tc5af2trhost.cuh - Host dispatchers and capture-safe exact-FP16 weight caches for B200 (sm_100a)
// AlphaFold 2 MSA (C=256, I=1024) and Pair (C=128, I=512) transitions (LF_TC5_AF2_TRANS).
// Included inside af2/src/evoformer.cuh ONLY when LF_TC5_AF2_TRANS && defined(LF_FLASH90_LINKED).
// Zero -lcuda; all TMA maps are pre-encoded atomically before launching so any failure falls back untouched.
#pragma once
#include "tc5af2tr.h"

#if LF_TC5_AF2_TRANS && defined(LF_FLASH90_LINKED)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace tc5af2tr {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    CaptureRelaxed scope;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

inline bool tryMap3(CUtensorMap& m, CUtensorMapDataType t, const void* p,
                    std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                    std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
  auto enc = tc5a::encoder();
  if (!enc) return false;
  const cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult r = enc(&m, t, 3u, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// Per-thread exact-FP16 packed weight caches (keyed by (prefix, ptr)) + MSA capture-warmth trackers,
// cleared via lfFree in FORGET_HOOKS.
struct CacheState {
  std::map<std::pair<std::string, const half*>, half*> w1Msa;
  std::map<std::pair<std::string, const half*>, half*> w1Pair;
  std::map<std::pair<std::string, const half*>, half*> w2Pair;
  std::vector<half*> slabs;
  size_t slabUsed = 0, slabSize = 0;
  std::set<std::pair<std::string, const half*>> msaW2Warm;
  std::set<std::pair<std::string, const float*>> msaB2Warm;
  std::set<size_t> msaRcWarm;
  size_t msaMhCap = 0;
};

inline CacheState& cacheState() {
  static LF_TLS CacheState st;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : st.slabs) CK(lfFree(p));
      st.slabs.clear();
      st.slabUsed = st.slabSize = 0;
      st.w1Msa.clear();
      st.w1Pair.clear();
      st.w2Pair.clear();
      st.msaW2Warm.clear();
      st.msaB2Warm.clear();
      st.msaRcWarm.clear();
      st.msaMhCap = 0;
    });
    hooked = true;
  }
  return st;
}

inline half* allocWeightSlab(CacheState& st, size_t elems) {
  const size_t need = (elems + 127u) / 128u * 128u;
  if (st.slabs.empty() || st.slabUsed + need > st.slabSize) {
    half* sl = nullptr;
    const size_t allocElems = std::max(need, (size_t)1 << 21);  // 4 MB slabs
    if (keptMalloc(&sl, allocElems * sizeof(half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    st.slabs.push_back(sl);
    st.slabSize = allocElems;
    st.slabUsed = 0;
  }
  half* d = st.slabs.back() + st.slabUsed;
  st.slabUsed += need;
  return d;
}

inline const half* w1MsaPacked(const std::string& key, const half* w1) {
  CacheState& st = cacheState();
  const auto k = std::make_pair(key, w1);
  auto it = st.w1Msa.find(k);
  if (it != st.w1Msa.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* d = allocWeightSlab(st, (size_t)256 * 1024);
  if (!d) return nullptr;
  packW1Msa256Launch(w1, d, STREAM);
  pdlMarkPack();
  return st.w1Msa[k] = d;
}

inline const half* w1PairPacked(const std::string& key, const half* w1) {
  CacheState& st = cacheState();
  const auto k = std::make_pair(key, w1);
  auto it = st.w1Pair.find(k);
  if (it != st.w1Pair.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* d = allocWeightSlab(st, (size_t)128 * 512);
  if (!d) return nullptr;
  packW1Pair128Launch(w1, d, STREAM);
  pdlMarkPack();
  return st.w1Pair[k] = d;
}

inline const half* w2PairPacked(const std::string& key, const half* w2) {
  CacheState& st = cacheState();
  const auto k = std::make_pair(key, w2);
  auto it = st.w2Pair.find(k);
  if (it != st.w2Pair.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* d = allocWeightSlab(st, (size_t)512 * 128);
  if (!d) return nullptr;
  packW2Pair128Launch(w2, d, STREAM);
  pdlMarkPack();
  return st.w2Pair[k] = d;
}

// 1-pass 0-scratch B200 Pair Transition (C=128, I=512, ReLU+bias, in-place BF16).
inline bool runPair(const std::string& key, __nv_bfloat16* x, size_t rows, const float* lnS, const float* lnO,
                    const half* w1, const half* w2, const float* b1, const float* b2) {
  const int sms = devSms();
  if (!ready() || sms < 2 || !x || !lnS || !lnO || !w1 || !w2 || !b1 || !b2 ||
      rows == 0 || rows > (size_t)(INT_MAX - 256) || (((uintptr_t)x & 15u) != 0u))
    return false;
  const half* w1p = w1PairPacked(key, w1);
  const half* w2p = w2PairPacked(key, w2);
  if (!w1p || !w2p || ((((uintptr_t)w1p | (uintptr_t)w2p) & 15u) != 0u)) return false;
  CUtensorMap mX{}, mW1{}, mW2{};
  if (!tryMap3(mX, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x,
               { 128u, (uint64_t)rows, 1u }, { 128u * 2u, (uint64_t)rows * 128u * 2u },
               { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  if (!tryMap3(mW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1p,
               { 128u, 256u, 2u }, { 128u * 2u, 256u * 128u * 2u },
               { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  if (!tryMap3(mW2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w2p,
               { 128u, 128u, 4u }, { 128u * 2u, 128u * 128u * 2u },
               { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  return launchPair1P(mX, mW1, mW2, x, lnS, lnO, b1, b2, (int)rows, sms, STREAM);
}

// 2-pass L2-chunked B200 MSA Transition (C=256, I=1024, ReLU+bias, in-place BF16, optional emitted BF16 LN).
inline bool runMsa(const std::string& key, __nv_bfloat16* x, const __nv_bfloat16* emitted, size_t rows,
                   const float* lnS, const float* lnO,
                   const half* w1, const half* w2, const float* b1, const float* b2) {
  const int sms = devSms();
  if (!ready() || sms < 2 || !x || !w1 || !w2 || !b1 || !b2 || (!emitted && (!lnS || !lnO)) ||
      rows == 0 || rows > (size_t)(INT_MAX - 256) || (((uintptr_t)x & 15u) != 0u) ||
      (emitted && (((uintptr_t)emitted & 15u) != 0u)))
    return false;
  const int ncl = std::max(1, sms / 2);
  const size_t wave = (size_t)256 * (size_t)ncl;
  size_t chunkR = std::max(wave, (((size_t)96 << 20) / ((size_t)1024 * 2u) / wave) * wave);
  if (AF2_TIGHT) {
    while (chunkR > wave && !roomFor(std::min(rows, chunkR) * 1024u * 2u, { "ftr.tc5mh" })) chunkR -= wave;
    if (!roomFor(std::min(rows, chunkR) * 1024u * 2u, { "ftr.tc5mh" })) {
      const size_t minChk = std::min(rows, (size_t)16384u);
      if (!roomFor(minChk * 1024u * 2u, { "ftr.tc5mh" })) return false;
      chunkR = minChk;
    }
  }
  const size_t mhRows = std::min(rows, chunkR);
  const half* w1p = w1MsaPacked(key, w1);
  if (!w1p || (((uintptr_t)w1p & 15u) != 0u)) return false;

  CacheState& st = cacheState();
  const auto kW2 = std::make_pair(key, w2);
  const auto kB2 = std::make_pair(key, b2);
  const bool cap = capturingNow();
  if (cap) {
    if (!st.msaW2Warm.count(kW2) || !st.msaB2Warm.count(kB2) || st.msaMhCap < mhRows) return false;
    for (size_t r0 = 0; r0 < rows; r0 += chunkR) {
      if (!st.msaRcWarm.count(std::min(chunkR, rows - r0))) return false;
    }
  }

  __nv_bfloat16* mh = scratch<__nv_bfloat16>("ftr.tc5mh", mhRows * 1024u);
  if (!mh || (((uintptr_t)mh & 15u) != 0u)) return false;

  CUtensorMap mW1{};
  if (!tryMap3(mW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1p,
               { 256u, 1024u, 1u }, { 256u * 2u, 1024u * 256u * 2u },
               { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;

  struct Chunk { CUtensorMap mXin, mHst; size_t r0, rc; };
  std::vector<Chunk> chunks;
  chunks.reserve((rows + chunkR - 1u) / chunkR);
  for (size_t r0 = 0; r0 < rows; r0 += chunkR) {
    const size_t rc = std::min(chunkR, rows - r0);
    const __nv_bfloat16* xin = emitted ? (emitted + r0 * 256u) : (x + r0 * 256u);
    Chunk ch{};
    ch.r0 = r0; ch.rc = rc;
    if (!tryMap3(ch.mXin, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xin,
                 { 256u, (uint64_t)rc, 1u }, { 256u * 2u, (uint64_t)rc * 256u * 2u },
                 { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
      return false;
    if (!tryMap3(ch.mHst, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, mh,
                 { 1024u, (uint64_t)rc, 1u }, { 1024u * 2u, (uint64_t)rc * 1024u * 2u },
                 { 32u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B))
      return false;
    chunks.push_back(ch);
  }

  const void* w2bf = msaWeight<__nv_bfloat16>(w2, (size_t)1024 * 256);
  const bool doLn = (emitted == nullptr);
  for (const Chunk& ch : chunks) {
    if (!launchMsaUp(ch.mXin, mW1, ch.mHst, lnS, lnO, b1, (int)ch.rc, doLn, sms, STREAM)) return false;
    ltGemm(mh, w2bf, x + ch.r0 * 256u, false, ch.rc, 1024, 256, b2, false, 1.f, 0, 0, true);
  }
  if (!cap) {
    st.msaW2Warm.insert(kW2);
    st.msaB2Warm.insert(kB2);
    st.msaMhCap = std::max(st.msaMhCap, mhRows);
    for (const Chunk& ch : chunks) st.msaRcWarm.insert(ch.rc);
  }
  return true;
}

}  // namespace tc5af2tr
#endif

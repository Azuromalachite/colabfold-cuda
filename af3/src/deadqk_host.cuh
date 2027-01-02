// deadqk_host.cuh - Dynamic weight-load dead-QK head detection & exact head permutation.
// Included ONLY in LF_AF3_MAIN_TU when LF_DEAD_QK_HEADS == 1. Zero device kernels in this header.
#pragma once
#include "deadqk.h"
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace deadqk {

struct HeadInfo {
  int totalHeads = 0;
  int liveHeads = 0;
  int seg = -1;
};

inline LF_TLS std::map<std::string, HeadInfo> HEAD_INFO;
inline LF_TLS int MAX_DEAD_HEADS = 0;       // max dead heads across any layer in HEAD_INFO (fixed scratch sizing for CUDA Graphs)
inline LF_TLS int LIVE_HEADS_LIMIT = 0;     // 0 = all heads; >0 = run only [0, LIVE_HEADS_LIMIT) in live attention kernel
inline LF_TLS bool LIVE_HEADS_HONORED = false;

// Private P buffers have no shared scratch family. A capture must use
// already-sized storage. An eager miss can still run full attention if
// this optional allocation fails, provided no live head has launched.
inline bool hasProbabilityRoom(const std::string& name, size_t bytes) {
  const auto it = SCRATCH.find(SCRATCH_NS ? SCRATCH_NS + name : heldAs(name));
  return it != SCRATCH.end() && it->second.first && it->second.second >= bytes;
}

template <class T>
inline T* probabilityBuffer(const char* name, size_t count, bool capturing) {
  if (capturing && !hasProbabilityRoom(name, count * sizeof(T))) return nullptr;
  return scratch<T>(name, count, /*fatal=*/false);
}

struct LiveHeadsScope {
  int prevLimit;
  bool prevHonored;
  explicit LiveHeadsScope(int limit)
      : prevLimit(LIVE_HEADS_LIMIT), prevHonored(LIVE_HEADS_HONORED) {
    LIVE_HEADS_LIMIT = limit;
    LIVE_HEADS_HONORED = false;
  }
  bool honored() const { return LIVE_HEADS_HONORED; }
  ~LiveHeadsScope() {
    LIVE_HEADS_LIMIT = prevLimit;
    LIVE_HEADS_HONORED = prevHonored;
  }
};

inline int liveHeadsOf(const std::string& pre, int heads) {
  auto it = HEAD_INFO.find(pre);
  if (it == HEAD_INFO.end() || it->second.totalHeads != heads) return heads;
  auto e = M.index.find(pre + ".qProjection");
  if (e == M.index.end() || e->second.seg != it->second.seg) return heads;
  return it->second.liveHeads;
}

inline int activeHeads(int heads) {
  if (LIVE_HEADS_LIMIT > 0 && LIVE_HEADS_LIMIT < heads) {
    LIVE_HEADS_HONORED = true;
    return LIVE_HEADS_LIMIT;
  }
  return heads;
}

// Dynamically scan segment `seg` for pair-attention layers with exact-zero FP16 W_Q[h] == 0 or W_K[h] == 0,
// and permute heads in place so [0, liveHeads) are live and [liveHeads, H) are dead-QK.
// Runs before scanZeroWeights(seg) and warmSegmentHalf(seg) so all derived weights inherit the permutation.
// Note: HEAD_INFO is model-name-keyed (not device-pointer-keyed), so it is NOT cleared by FORGET_HOOKS
// (which runs right before compactWeights(0) and before the first fold). Stale entries are pruned on reload.
LF_ONCE_T void orderHeads(int seg, bool f32)
#if LF_BODY_T
{
  for (auto it = HEAD_INFO.begin(); it != HEAD_INFO.end();) {
    auto e = M.index.find(it->first + ".qProjection");
    if (e == M.index.end() || e->second.seg != it->second.seg || it->second.seg == seg) it = HEAD_INFO.erase(it);
    else ++it;
  }
  MAX_DEAD_HEADS = 0;
  for (const auto& [k, info] : HEAD_INFO) MAX_DEAD_HEADS = std::max(MAX_DEAD_HEADS, info.totalHeads - info.liveHeads);
  LIVE_HEADS_LIMIT = 0;
  LIVE_HEADS_HONORED = false;
  if (f32) {
#if LF_DEAD_QK_LOG
    fprintf(stderr, "dead-QK heads: seg %d, skipped f32\n", seg);
#endif
    return;
  }

  auto entry = [&](const std::string& k) -> const Entry* {
    auto it = M.index.find(k);
    return (it != M.index.end() && it->second.seg == seg && it->second.kind == 't' &&
            it->second.devOffset != Model::DROPPED) ? &it->second : nullptr;
  };

  struct Layer { std::string pre; int C, H, D; bool hasGateBias; size_t at; };
  std::vector<Layer> layers;
  size_t totalHeads = 0;
  const std::string suffix = ".pairBiasProjection";
  for (const auto& [name, eb] : M.index) {
    if (name.size() <= suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0 || !entry(name))
      continue;
    const std::string pre = name.substr(0, name.size() - suffix.size());
    if (!M.has(pre + ".heads") || !M.has(pre + ".dimension")) continue;
    const int H = (int)M.meta(pre + ".heads");
    const int D = (int)M.meta(pre + ".dimension");
    if (D != 32 || H < 2 || H > 32) continue;
    // Exact zero-QK collapse requires zero Q/K biases and standard un-biased pair bias.
    if (entry(pre + ".qProjectionBias") || entry(pre + ".kProjectionBias") ||
        entry(pre + ".vProjectionBias") || entry(pre + ".pairBiasProjectionBias")) continue;
    const Entry* eLn = entry(pre + ".actNormScale");
    if (!eLn || eLn->length == 0) continue;
    const int C = (int)eLn->length;
    const size_t Wd = (size_t)H * (size_t)D;
    if (eb.length != (size_t)C * (size_t)H) continue;
    const Entry *eQ = entry(pre + ".qProjection"), *eK = entry(pre + ".kProjection"),
                *eV = entry(pre + ".vProjection"), *eG = entry(pre + ".gatingQuery"),
                *eO = entry(pre + ".outputProjection");
    if (!eQ || !eK || !eV || !eG || !eO) continue;
    if (eQ->length != Wd * C || eK->length != Wd * C || eV->length != C * Wd ||
        eG->length != Wd * C || eO->length != Wd * C) continue;
    const Entry* eGb = entry(pre + ".gatingQueryBias");
    if (eGb && eGb->length != Wd) continue;
    layers.push_back({pre, C, H, D, eGb != nullptr, totalHeads});
    totalHeads += (size_t)H;
  }
  if (layers.empty()) {
#if LF_DEAD_QK_LOG
    fprintf(stderr, "dead-QK heads: seg %d, no eligible layers\n", seg);
#endif
    return;
  }

  int* dFlags = nullptr;
  CK(keptMalloc(&dFlags, 2 * totalHeads * sizeof(int)));
  CK(cudaMemsetAsync(dFlags, 0, 2 * totalHeads * sizeof(int), STREAM));
  for (const Layer& l : layers) {
    launchScanHeads(M.dev(l.pre + ".qProjection"), l.H, l.D, l.C, dFlags + l.at, STREAM);
    launchScanHeads(M.dev(l.pre + ".kProjection"), l.H, l.D, l.C, dFlags + totalHeads + l.at, STREAM);
  }
  std::vector<int> hFlags(2 * totalHeads, 0);
  CK(cudaMemcpyAsync(hFlags.data(), dFlags, 2 * totalHeads * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(dFlags));

  size_t maxMatElems = 0;
  int maxH = 0;
  std::vector<std::pair<const Layer*, std::vector<int>>> toReorder;
  size_t totalDeadFound = 0;
  for (const Layer& l : layers) {
    std::vector<int> liveIdx, deadIdx;
    for (int h = 0; h < l.H; ++h) {
      const bool qNz = hFlags[l.at + h] != 0;
      const bool kNz = hFlags[totalHeads + l.at + h] != 0;
      if (qNz && kNz) liveIdx.push_back(h);
      else deadIdx.push_back(h);
    }
    if (deadIdx.empty()) continue;
    totalDeadFound += deadIdx.size();
    const int liveH = (int)liveIdx.size();
    HEAD_INFO[l.pre] = HeadInfo{l.H, liveH, seg};
    MAX_DEAD_HEADS = std::max(MAX_DEAD_HEADS, (int)deadIdx.size());
    std::vector<int> perm;
    perm.reserve(l.H);
    perm.insert(perm.end(), liveIdx.begin(), liveIdx.end());
    perm.insert(perm.end(), deadIdx.begin(), deadIdx.end());
    bool isIdentity = true;
    for (int h = 0; h < l.H; ++h) if (perm[h] != h) { isIdentity = false; break; }
    if (!isIdentity) {
      toReorder.emplace_back(&l, std::move(perm));
      maxMatElems = std::max(maxMatElems, (size_t)l.H * (size_t)l.D * (size_t)l.C);
      maxH = std::max(maxH, l.H);
    }
  }

  if (!toReorder.empty()) {
    float* tmp = nullptr;
    int* dPerm = nullptr;
    CK(keptMalloc(&tmp, maxMatElems * sizeof(float)));
    CK(keptMalloc(&dPerm, (size_t)maxH * sizeof(int)));
    for (const auto& [lp, perm] : toReorder) {
      const Layer& l = *lp;
      const size_t Wd = (size_t)l.H * (size_t)l.D;
      const size_t matElems = Wd * (size_t)l.C;
      CK(cudaMemcpyAsync(dPerm, perm.data(), (size_t)l.H * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      // Head-major [H, D * C]: qProjection, kProjection, gatingQuery, outputProjection
      for (const char* part : {".qProjection", ".kProjection", ".gatingQuery", ".outputProjection"}) {
        float* w = const_cast<float*>(M.dev(l.pre + part));
        launchPermuteHeadMajor(w, tmp, dPerm, l.H, (size_t)l.D * (size_t)l.C, STREAM);
        CK(cudaMemcpyAsync(w, tmp, matElems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      }
      // Channel-major [C, H, D]: vProjection
      {
        float* wv = const_cast<float*>(M.dev(l.pre + ".vProjection"));
        launchPermuteChannelHead(wv, tmp, dPerm, l.C, l.H, l.D, STREAM);
        CK(cudaMemcpyAsync(wv, tmp, matElems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      }
      // Channel-major [C, H, 1]: pairBiasProjection
      {
        const size_t bElems = (size_t)l.C * (size_t)l.H;
        float* wb = const_cast<float*>(M.dev(l.pre + ".pairBiasProjection"));
        launchPermuteChannelHead(wb, tmp, dPerm, l.C, l.H, 1, STREAM);
        CK(cudaMemcpyAsync(wb, tmp, bElems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      }
      // Optional gatingQueryBias [H, D]
      if (l.hasGateBias) {
        float* gb = const_cast<float*>(M.dev(l.pre + ".gatingQueryBias"));
        launchPermuteHeadMajor(gb, tmp, dPerm, l.H, (size_t)l.D, STREAM);
        CK(cudaMemcpyAsync(gb, tmp, Wd * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      }
      CK(cudaStreamSynchronize(STREAM));
    }
    CK(cudaFree(tmp));
    CK(cudaFree(dPerm));
  }

  // Prime device kernel readiness attributes outside any graph capture.
  if (totalDeadFound > 0) {
    const int cc = ccOf();
    (void)ready16(cc);
    (void)ready8(cc);
  }
#if LF_DEAD_QK_LOG
  // HEAD_INFO also retains other loaded segments for graph scratch sizing.
  // Keep all reported counts local to the segment just scanned.
  size_t deadLayers = 0;
  int segmentMax = 0;
  for (const auto& kv : HEAD_INFO) {
    const HeadInfo& info = kv.second;
    if (info.seg != seg) continue;
    ++deadLayers;
    segmentMax = std::max(segmentMax, info.totalHeads - info.liveHeads);
  }
  fprintf(stderr, "dead-QK heads: seg %d, %zu/%zu dead heads across %zu/%zu eligible layers "
                  "(%zu reordered, maxDead=%d, scratchMax=%d)\n",
          seg, totalDeadFound, totalHeads, deadLayers, layers.size(), toReorder.size(), segmentMax, MAX_DEAD_HEADS);
#endif
}
#else
;
#endif

template <class OT>
inline void launchPv16(const half* qkvg, const half* P, int pStride, OT* out,
                       int liveHeads, int nDead, int n, int heads, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       unsigned* pvOvf, cudaStream_t stream) {
  if constexpr (std::is_same_v<OT, half>)
    launchPv16Half(qkvg, P, pStride, out, liveHeads, nDead, n, heads, rows,
                   rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
  else
    launchPv16Bf16(qkvg, P, pStride, out, liveHeads, nDead, n, heads, rows,
                   rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
}

}  // namespace deadqk
#endif

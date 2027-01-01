// LF_PARK_ESM2=2's own decision: whether a Chai-1 job that fits beside the live ESM2 tower parks it anyway.
// af3.cu includes this only in that build. Host arithmetic with no CUDA header, so that
// tests/af3_park_esm2_proactive_test.cpp runs the same functions.
//
// 🔴 DECIDE BEFORE THE FIT IS COMMITTED. foldFits and deepMsaFits commit SHORT_PAIR_OWN, pairKeeps16, DEEP_MSA_FLOOR and
// the deep-MSA clamp for the room they are given. A park withdrawn after them leaves the parked tower's answers on a fold
// whose tower stays live. So target_feat's preflight is asked here first, and a park it declines never happened: the job
// goes through the checks exactly as under LF_PARK_ESM2=1.
#pragma once
#include <algorithm>
#include <cstddef>

namespace parkesm2 {

struct ProactiveJob {
  bool fitsLive = false;            // (a job that does not fit live is LF_PARK_ESM2=1's, in either mode)
  bool embeddingsOnly = false, loadEmbeddings = false;
  bool fast = false, pair16 = false, pairFp32 = false;
  bool hopper = false, groupedOuterProduct = false;
  int cc = 0, pairChannels = 0, tokens = 0, recycles = 0;
};
constexpr bool proactiveEligible(int mode, const ProactiveJob& j) {
  return mode == 2 && j.fitsLive && !j.embeddingsOnly && !j.loadEmbeddings && j.recycles >= 5 && j.tokens >= 1200 &&
         j.fast && j.pair16 && !j.pairFp32 && j.pairChannels == 256 && !j.hopper && j.cc != 100 && j.groupedOuterProduct;
}

// What target_feat holds beside the live tower: the input's upload, ESM2's rows and its longest chain, the atom encoder.
struct TargetFeatStage {
  size_t pendingInput = 0, esmTotalRes = 0, esmMaxChain = 0, spare = 0;
  int tokens = 0, towerChannels = 0, towerFfn = 0;
};
// (the same sum as the preflight of a REQUIRED park in af3.cu, before buildTargetFeat: change the two together)
constexpr double targetFeatNeed(const TargetFeatStage& s) {
  const double N = (double)(s.esmMaxChain + 2);
  const double C = (double)s.towerChannels, F = (double)s.towerFfn;
  const double esmRowsEmb = ((double)std::max<size_t>(1, s.esmTotalRes) + (double)s.tokens) * C * 4.0;
  const double esmChainAct = N * (6.0 * C * 4.0 + F * 4.0 + std::max(C, F) * 2.0) + N * N * 4.0;
  const double atomAndW16 = (double)s.tokens * 65536.0 + (double)(size_t(128) << 20);
  return (double)s.pendingInput + esmRowsEmb + esmChainAct + atomAndW16 + (double)s.spare;
}
// freeNow is measured as the tower stands. A server that parked it for an earlier job reads its bytes as free, so they
// are taken off: a cold process and a warm one answer alike.
constexpr bool targetFeatFitsLive(const TargetFeatStage& s, size_t freeNow, size_t parkedBytes) {
  return !(targetFeatNeed(s) > (double)(freeNow > parkedBytes ? freeNow - parkedBytes : 0));
}

// For an eligible job: a lever must flip, and target_feat, which reads the tower, must fit beside it.
constexpr bool parksProactively(bool leverFlip, const TargetFeatStage& s, size_t freeNow, size_t parkedBytes) {
  return leverFlip && targetFeatFitsLive(s, freeNow, parkedBytes);
}

}  // namespace parkesm2

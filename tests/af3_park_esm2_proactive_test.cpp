// Host unit test for LF_PARK_ESM2=2's decision (af3/src/park_esm2_policy.h). No CUDA headers. Build & run:
//   g++ -std=c++17 -O2 tests/af3_park_esm2_proactive_test.cpp -o /tmp/t && /tmp/t
//
// The decisions are the production functions. What follows them in af3.cu - foldFits and deepMsaFits committing
// SHORT_PAIR_OWN, pairKeeps16 and the deep-MSA clamp - needs a card, so commitFit() below is a MODEL of those lines, in
// their order, with the sizes made up. The order this replaced (withdraw the park after the commit) is modelled too, as
// the control: the regression case must tell the two apart.
#include "../af3/src/park_esm2_policy.h"

#include <cstdint>
#include <cstdio>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

constexpr size_t MB = 1000000, GB = 1000 * MB;
constexpr size_t TOWER = 2830 * MB;        // ESM2 3B in int8
constexpr size_t RESERVE = size_t(1) << 30;

constexpr parkesm2::ProactiveJob chaiJob() {
  parkesm2::ProactiveJob j;
  j.fitsLive = true; j.fast = true; j.pair16 = true; j.groupedOuterProduct = true;
  j.cc = 89; j.pairChannels = 256; j.tokens = 1400; j.recycles = 10;
  return j;
}
constexpr parkesm2::TargetFeatStage stageOf(size_t maxChain) {
  parkesm2::TargetFeatStage s;
  s.pendingInput = 300 * MB; s.spare = RESERVE;
  s.esmTotalRes = maxChain; s.esmMaxChain = maxChain;
  s.tokens = 1400; s.towerChannels = 2560; s.towerFfn = 10240;
  return s;
}
constexpr size_t SHORT_CHAIN = 700, LONG_CHAIN = 34350;     // (the long one cropped to the job's tokens: titin)

// ---- compile-time: modes 0 and 1 never park proactively, and mode 2 does for this job
static_assert(!parkesm2::proactiveEligible(0, chaiJob()), "LF_PARK_ESM2=0 must never park proactively");
static_assert(!parkesm2::proactiveEligible(1, chaiJob()), "LF_PARK_ESM2=1 is fit-only");
static_assert(parkesm2::proactiveEligible(2, chaiJob()), "LF_PARK_ESM2=2 takes the plain Chai-1 job");

// ---- the card, and the model of af3.cu's fit commit
struct Card {
  size_t freeNow, liveBytes, parkedBytes;
};
constexpr Card cold(size_t freeLive) { return { freeLive, TOWER, 0 }; }
constexpr Card priorParked(size_t freeLive) { return { freeLive + TOWER, 0, TOWER }; }

struct Committed {
  bool willPark = false;
  size_t parkExtra = 0, shortPairOwn = 0;
  bool pairKeeps16 = false, deepClamped = false;
  size_t deepClampVal = 0, deepFloor = 0;
  bool operator==(const Committed& o) const {
    return willPark == o.willPark && parkExtra == o.parkExtra && shortPairOwn == o.shortPairOwn &&
           pairKeeps16 == o.pairKeeps16 && deepClamped == o.deepClamped && deepClampVal == o.deepClampVal &&
           deepFloor == o.deepFloor;
  }
};

// Sizes chosen so that at 10 GB free beside the live tower both answers differ with the tower's 2.83 GB.
constexpr size_t PAIR_ORDINARY = 10500 * MB, MSA_ROWS = 2 * GB, DEEP_ORDINARY = 9500 * MB, DEEP_FLOOR = 777 * MB;

void unpark(Card& c) {
  c.freeNow -= c.parkedBytes;
  c.liveBytes += c.parkedBytes;
  c.parkedBytes = 0;
}

Committed commitFit(Card& c, bool willPark) {
  if (!willPark) unpark(c);
  Committed s;
  s.willPark = willPark;
  s.parkExtra = willPark ? c.liveBytes : 0;
  const size_t freeFit = c.freeNow + s.parkExtra;
  s.shortPairOwn = freeFit - RESERVE;                         // shortPairRoomHere, kept from its first ask
  s.pairKeeps16 = PAIR_ORDINARY > s.shortPairOwn;             // pairStays16 with keep16 false: short of room
  const size_t left = freeFit - MSA_ROWS;                     // computeDeepMsaPlan
  s.deepClamped = left < DEEP_ORDINARY;
  if (s.deepClamped) s.shortPairOwn = std::min(s.shortPairOwn, left);
  else s.deepFloor = DEEP_FLOOR;
  s.deepClampVal = s.deepClamped ? s.shortPairOwn : 0;
  return s;
}

// af3.cu's order: the whole decision, then the commit.
Committed fold(int mode, Card c, const parkesm2::ProactiveJob& job, bool leverFlip, const parkesm2::TargetFeatStage& stage) {
  bool willPark = !job.fitsLive;
  if (parkesm2::proactiveEligible(mode, job) &&
      parkesm2::parksProactively(leverFlip, stage, c.freeNow, c.parkedBytes)) willPark = true;
  return commitFit(c, willPark);
}

// f767c058a's order: park on the flip, commit, then withdraw the park and only forget SHORT_PAIR_OWN.
Committed foldWithdrawingLate(Card c, const parkesm2::ProactiveJob& job, bool leverFlip, const parkesm2::TargetFeatStage& stage) {
  const bool parked = parkesm2::proactiveEligible(2, job) && leverFlip;
  Committed s = commitFit(c, parked);
  if (parked && !parkesm2::targetFeatFitsLive(stage, c.freeNow, c.parkedBytes)) {
    s.willPark = false;
    s.shortPairOwn = 0;
  }
  return s;
}

void testNeed() {
  // By hand at 1,400 tokens and a 34,350-residue chain: rows 366,080,000 + chain 4,221,173,760 + 4,720,239,616
  // + atoms and the 128 MiB matrix 225,968,128 + input 300,000,000 + spare 1,073,741,824
  constexpr size_t need = 10907203328u;
  const parkesm2::TargetFeatStage s = stageOf(LONG_CHAIN);
  check(parkesm2::targetFeatNeed(s) == (double)need, "target_feat's need matches the sum by hand");
  check(parkesm2::targetFeatFitsLive(s, need, 0), "exactly enough fits");
  check(!parkesm2::targetFeatFitsLive(s, need - 1, 0), "one byte short does not");
}

void testNormalPark() {
  for (const Card c : { cold(10 * GB), priorParked(10 * GB) }) {
    const Committed s = fold(2, c, chaiJob(), true, stageOf(SHORT_CHAIN));
    check(s.willPark, "a lever flip that target_feat allows parks");
    check(s.parkExtra == c.liveBytes, "the live tower's bytes are the credit, none where it is parked already");
    check(s.shortPairOwn == 10 * GB + TOWER - RESERVE, "the parked room is committed");
    check(!s.pairKeeps16 && !s.deepClamped && s.deepClampVal == 0 && s.deepFloor == DEEP_FLOOR, "the parked fit is committed");
  }
  const Committed stay = fold(2, cold(10 * GB), chaiJob(), false, stageOf(SHORT_CHAIN));
  check(!stay.willPark && stay == fold(1, cold(10 * GB), chaiJob(), false, stageOf(SHORT_CHAIN)), "no flip, no park");
  for (int mode : { 0, 1 })
    check(!fold(mode, cold(10 * GB), chaiJob(), true, stageOf(SHORT_CHAIN)).willPark, "modes 0 and 1 ignore the flip");
}

void expectFitOnly(const parkesm2::ProactiveJob& j, const char* what) {
  check(!parkesm2::proactiveEligible(2, j), what);
  const Committed s = fold(2, cold(10 * GB), j, true, stageOf(SHORT_CHAIN));
  check(s == fold(1, cold(10 * GB), j, true, stageOf(SHORT_CHAIN)), what);
  check(s.willPark == !j.fitsLive, what);
}

void testExclusions() {
  parkesm2::ProactiveJob j = chaiJob(); j.pairFp32 = true; expectFitOnly(j, "--pair-precision=fp32 stays fit-only");
  j = chaiJob(); j.cc = 100; expectFitOnly(j, "sm_100 stays fit-only");
  j = chaiJob(); j.pair16 = false; expectFitOnly(j, "an f32 pair stays fit-only");
  j = chaiJob(); j.fast = false; expectFitOnly(j, "--f32 stays fit-only");
  j = chaiJob(); j.hopper = true; expectFitOnly(j, "Hopper stays fit-only");
  j = chaiJob(); j.embeddingsOnly = true; expectFitOnly(j, "--embeddings-only stays fit-only");
  j = chaiJob(); j.loadEmbeddings = true; expectFitOnly(j, "a loaded pair stays fit-only");
  j = chaiJob(); j.groupedOuterProduct = false; expectFitOnly(j, "another family stays fit-only");
  j = chaiJob(); j.pairChannels = 128; expectFitOnly(j, "another pair width stays fit-only");
  j = chaiJob(); j.tokens = 1199; expectFitOnly(j, "under 1,200 tokens stays fit-only");
  j = chaiJob(); j.recycles = 4; expectFitOnly(j, "under 5 recycles stays fit-only");
  j = chaiJob(); j.fitsLive = false; expectFitOnly(j, "a job that does not fit live is mode 1's required park");
}

// The regression: the preflight declines, where the live and the parked fit differ in the clamp AND in pairKeeps16.
void testDeclinedByTargetFeat() {
  const parkesm2::TargetFeatStage stage = stageOf(LONG_CHAIN);
  for (const Card c : { cold(10 * GB), priorParked(10 * GB) }) {
    const Committed live = fold(1, c, chaiJob(), true, stage);
    Card p = c;
    const Committed parked = commitFit(p, true);
    check(live.pairKeeps16 != parked.pairKeeps16, "the case: pairKeeps16 differs");
    check(live.deepClamped && !parked.deepClamped, "the case: only the live fit clamps");
    check(!parkesm2::targetFeatFitsLive(stage, c.freeNow, c.parkedBytes), "the case: target_feat does not fit");

    const Committed got = fold(2, c, chaiJob(), true, stage);
    check(!got.willPark, "declined: the tower stays");
    check(got.parkExtra == 0, "declined: no parking credit");
    check(got.shortPairOwn == live.shortPairOwn, "declined: SHORT_PAIR_OWN is mode 1's");
    check(got.pairKeeps16 == live.pairKeeps16, "declined: pairKeeps16 is mode 1's");
    check(got.deepClamped && got.deepClampVal == live.deepClampVal && got.deepClampVal == 8 * GB, "declined: the live clamp is committed");
    check(got == live, "declined: every committed value is mode 1's");

    const Committed late = foldWithdrawingLate(c, chaiJob(), true, stage);
    check(!late.willPark && late.pairKeeps16 != live.pairKeeps16 && late.deepClampVal != live.deepClampVal,
          "the control: withdrawn after the commit, the parked answers are left behind");
  }
}

// A cold process and a server whose last job parked the tower answer alike, on both sides of the line.
void testColdAndServed() {
  for (size_t chain : { SHORT_CHAIN, size_t(8000), size_t(20000), LONG_CHAIN }) {
    const parkesm2::TargetFeatStage s = stageOf(chain);
    const size_t need = (size_t)parkesm2::targetFeatNeed(s);
    for (size_t freeLive : { need - 1, need, need + 1, need + TOWER }) {
      const Card a = cold(freeLive), b = priorParked(freeLive);
      const bool fits = parkesm2::targetFeatFitsLive(s, a.freeNow, a.parkedBytes);
      check(fits == (freeLive >= need), "cold: the line is the need");
      check(fits == parkesm2::targetFeatFitsLive(s, b.freeNow, b.parkedBytes), "served: the same answer as cold");
    }
  }
  check(!parkesm2::targetFeatFitsLive(stageOf(SHORT_CHAIN), TOWER - 1, TOWER), "less free than the parked tower is no room, not a wrap");
}

}  // namespace

int main() {
  testNeed();
  testNormalPark();
  testExclusions();
  testDeclinedByTargetFeat();
  testColdAndServed();
  if (gFail) {
    std::fprintf(stderr, "af3_park_esm2_proactive_test: %d failure(s)\n", gFail);
    return 1;
  }
  std::printf("af3_park_esm2_proactive_test: PASS\n");
  return 0;
}

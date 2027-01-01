// Standalone C++17 host unit tests for af3/src/seer_wide_safe.h (LF_FL_SEER_WIDE_SAFE).
// Build & run (all switch states):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SEER_WIDE_SAFE=0 af3/test_seer_wide_safe.cpp -o /tmp/test_seer_wide_safe_off && /tmp/test_seer_wide_safe_off
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SEER_WIDE_SAFE=1 af3/test_seer_wide_safe.cpp -o /tmp/test_seer_wide_safe_on && /tmp/test_seer_wide_safe_on
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SEER_WIDE_SAFE=1 -DLF_FL_SEER_WIDE_SAFE_ENV=1 af3/test_seer_wide_safe.cpp -o /tmp/test_seer_wide_safe_env && /tmp/test_seer_wide_safe_env

#include "src/seer_wide_safe.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond) do {                                                                 \
  if (!(cond)) {                                                                         \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
    std::exit(1);                                                                        \
  }                                                                                      \
} while (0)

using namespace seer_wide_safe;

static int popcnt64(uint64_t x) {
  return popcount64(x);
}

static void testCompileDefaultsAndEnv() {
#if LF_FL_SEER_WIDE_SAFE == 0
  CHECK(!compileEnabled());
  CHECK(!enabled());
  CHECK(!traceEnabled());
#else
  CHECK(compileEnabled());
#endif
  CHECK(SKIP_BLOCKS == 4);
  CHECK(MASS_FLOOR_PCT == 75);
  CHECK(THR_PCT == 60);
  CHECK(MIN_K == 4);
  CHECK(MAX_K == 64);
  CHECK(PEAK_MODE == 2);
  CHECK(CHAIN_RESCUE);
  CHECK(MIN_N == 900);
  CHECK(MIN_N16 == 961);
  CHECK(MAX_N == 4096);

  // parseEnvFlag edge cases (fail-closed, whitespace-trimming, case-insensitive tokens)
  auto checkParse = [](const char* raw, bool defVal, bool expVal, bool expInv) {
    bool inv = false;
    CHECK(parseEnvFlag(raw, defVal, &inv) == expVal);
    CHECK(inv == expInv);
  };
  checkParse(nullptr, true, true, false);
  checkParse(nullptr, false, false, false);
  checkParse("0", true, false, false);
  checkParse("00", true, false, false);
  checkParse(" 000", true, false, false);
  checkParse("0 ", true, false, false);
  checkParse("-0", true, false, false);
  checkParse("+0", true, false, false);
  checkParse("false", true, false, false);
  checkParse("FALSE", true, false, false);
  checkParse(" off ", true, false, false);
  checkParse("no", true, false, false);
  checkParse("disable", true, false, false);
  checkParse("1", false, true, false);
  checkParse(" 1 ", false, true, false);
  checkParse("true", false, true, false);
  checkParse("on", false, true, false);
  checkParse("yes", false, true, false);
  checkParse("  +42", false, true, false);
  checkParse("-1", false, true, false);
  checkParse("99999999999999999999999999", false, true, false);
  // Empty / whitespace / hex / trailing junk MUST fail closed with invalid=true.
  checkParse("", true, false, true);
  checkParse("   ", true, false, true);
  checkParse("0x0", true, false, true);
  checkParse("1foo", true, false, true);
  checkParse("abc", true, false, true);

#if LF_FL_SEER_WIDE_SAFE != 0
  // Live readEnvFlag + stderr diagnostic check on unrecognized values
  auto checkRead = [](const char* val, bool expVal, bool expWarn) {
    if (val) setenv("AF3_SEER_WIDE_SAFE", val, 1);
    else unsetenv("AF3_SEER_WIDE_SAFE");
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    const bool got = readEnvFlag("AF3_SEER_WIDE_SAFE", true, tmp);
    std::rewind(tmp);
    char buf[256]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    CHECK(got == expVal);
    if (expWarn) {
      CHECK(nRead > 0 && std::strstr(buf, "failing closed") != nullptr);
    } else {
      CHECK(nRead == 0);
    }
  };
  checkRead(nullptr, true, false);
  checkRead("0", false, false);
  checkRead("0 ", false, false);
  checkRead("false", false, false);
  checkRead("1", true, false);
  checkRead("0x0", false, true);
  checkRead("1foo", false, true);
  unsetenv("AF3_SEER_WIDE_SAFE");

  // Process-once latch: unset before first latch, then verify later setenv does not change it.
  unsetenv("AF3_SEER_WIDE_SAFE");
  unsetenv("AF3_SEER_WIDE_SAFE_TRACE");
  const bool latchedEn = enabled();
  const bool latchedTr = traceEnabled();
  CHECK(latchedEn);
  CHECK(!latchedTr);
  setenv("AF3_SEER_WIDE_SAFE", "0", 1);
  setenv("AF3_SEER_WIDE_SAFE_TRACE", "1", 1);
  CHECK(enabled() == latchedEn);
  CHECK(traceEnabled() == latchedTr);
  unsetenv("AF3_SEER_WIDE_SAFE");
  unsetenv("AF3_SEER_WIDE_SAFE_TRACE");
#endif
}

static void testModelAllowlistAndProtenixUntouched() {
  // Allowed models ONLY
  CHECK(classifyModel("mol1") == Model::Mol1);
  CHECK(classifyModel("opendde") == Model::OpenDDE);
  CHECK(classifyModel("opendde_v2") == Model::OpenDDEv2);

  CHECK(expectedHeads(Model::Mol1) == 10);
  CHECK(expectedHeads(Model::OpenDDE) == 12);
  CHECK(expectedHeads(Model::OpenDDEv2) == 16);
  CHECK(expectedHeads(Model::None) == 0);

  CHECK(expectedChannels(Model::Mol1) == 320);
  CHECK(expectedTrunkChannels(Model::Mol1) == 448);
  CHECK(trunkChannelsMatch(Model::Mol1, 448));
  CHECK(trunkChannelsMatch(Model::Mol1, 320));
  CHECK(!trunkChannelsMatch(Model::Mol1, 256));
  CHECK(!trunkChannelsMatch(Model::Mol1, 384));

  CHECK(expectedChannels(Model::OpenDDE) == 384);
  CHECK(expectedTrunkChannels(Model::OpenDDE) == 384);
  CHECK(trunkChannelsMatch(Model::OpenDDE, 384));
  CHECK(!trunkChannelsMatch(Model::OpenDDE, 512));

  CHECK(expectedChannels(Model::OpenDDEv2) == 512);
  CHECK(expectedTrunkChannels(Model::OpenDDEv2) == 512);
  CHECK(trunkChannelsMatch(Model::OpenDDEv2, 512));
  CHECK(!trunkChannelsMatch(Model::OpenDDEv2, 384));

  // All other models MUST be rejected (bit-exact untouched)
  const char* rejected[] = {
      nullptr, "", "protenix2", "protenix1", "openbind0", "boltz2",
      "rosettafold3", "chai1", "intellifold2", "af3", "openfold3",
      "helixfold3", "ofold", "mol1_v2", "opendde_v3", "MOL1",
  };
  for (const char* m : rejected) {
    CHECK(classifyModel(m) == Model::None);
  }
}

static void testJobGateAndPassSchedule() {
  auto makeValid = [](Model m, bool is8Bit, int n, int trunkC) {
    JobGate g{};
    g.model = m;
    g.is8Bit = is8Bit;
    g.runtimeOn = true;
    g.fast = true;
    g.cc = 90;
    g.hopperKernels = true;
    g.allowApprox = true;
    g.approx2 = true;
    g.spatt = true;
    g.n = n;
    g.C = trunkC;
    g.pairHeads = expectedHeads(m);
    g.pairDim = 32;
    g.sharded = false;
    g.recycleTolerance = 0;
    g.pvHaccOff = false;
    g.pvHaccHold = false;
    g.pv8tRefused = false;
    g.lastPass = 9;
    g.flSpLimit = 9;
    g.hasAsymId = true;
    g.asymLen = (size_t)n;
    g.vScaleOk = true;
    return g;
  };

  // Mol-1 H=10 (8-bit N=900..4096, 16-bit N=961..4096)
  CHECK(jobEligible(makeValid(Model::Mol1, true, 900, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, true, 1400, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, true, 4096, 448)));
  CHECK(!jobEligible(makeValid(Model::Mol1, true, 899, 448)));
  CHECK(!jobEligible(makeValid(Model::Mol1, true, 4097, 448)));
  CHECK(!jobEligible(makeValid(Model::Mol1, false, 960, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, false, 961, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, false, 1600, 448)));

  // OpenDDE H=12 & OpenDDE-v2 H=16
  CHECK(jobEligible(makeValid(Model::OpenDDE, true, 1000, 384)));
  CHECK(jobEligible(makeValid(Model::OpenDDE, false, 1000, 384)));
  CHECK(jobEligible(makeValid(Model::OpenDDEv2, true, 1000, 512)));
  CHECK(jobEligible(makeValid(Model::OpenDDEv2, false, 1000, 512)));

  // Gate rejections: arch, precision, flags, metadata mismatch, sharding, overflow
  {
    auto g = makeValid(Model::Mol1, true, 1000, 448);
    g.runtimeOn = false;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::Mol1, true, 1000, 448);
    g.cc = 80;
    CHECK(!jobEligible(g));
    g.cc = 89;
    CHECK(!jobEligible(g));
    g.cc = 100;
    CHECK(!jobEligible(g));
    g.cc = 120;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::Mol1, true, 1000, 448);
    g.spatt = false;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::Mol1, true, 1000, 448);
    g.approx2 = false;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::Mol1, true, 1000, 448);
    g.pairHeads = 14;  // Mol-1 MSA heads, not Pairformer H=10
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.pairDim = 64;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.sharded = true;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.recycleTolerance = 1;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.pvHaccOff = true;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.hasAsymId = false;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.asymLen = 999;
    CHECK(!jobEligible(g));
  }
  {
    auto g = makeValid(Model::OpenDDE, true, 1000, 384);
    g.lastPass = 0;
    CHECK(!jobEligible(g));
  }

  // Final pass ALWAYS dense
  for (int lastPass : {1, 3, 9}) {
    for (int p = 0; p < lastPass; ++p) {
      CHECK(passEligible(p, lastPass, lastPass));
    }
    CHECK(!passEligible(lastPass, lastPass, lastPass));
    CHECK(!passEligible(lastPass, lastPass, lastPass + 5));
    CHECK(!passEligible(-1, lastPass, lastPass));
  }
}

static void testPairformerOnlyBlockFilter() {
  int blk = -99;
  // Early blocks 0..3 MUST be dense (skipB=4)
  CHECK(!blockEligible("trunk.pairformerBlocks.0", 4, &blk) && blk == 0);
  CHECK(!blockEligible("trunk.pairformerBlocks.1.pairAttention1", 4, &blk) && blk == 1);
  CHECK(!blockEligible("trunk.pairformerBlocks.2.pairAttention2", 4, &blk) && blk == 2);
  CHECK(!blockEligible("trunk.pairformerBlocks.3", 4, &blk) && blk == 3);

  // Blocks >= 4 MUST be eligible
  CHECK(blockEligible("trunk.pairformerBlocks.4", 4, &blk) && blk == 4);
  CHECK(blockEligible("trunk.pairformerBlocks.4.pairAttention1", 4, &blk) && blk == 4);
  CHECK(blockEligible("trunk.pairformerBlocks.47.pairAttention2", 4, &blk) && blk == 47);

  // MSA, template, refiner, confidence, malformed prefixes MUST be dense
  const char* densePrefixes[] = {
      nullptr,
      "",
      "trunk.msaBlocks.0",
      "trunk.msaBlocks.4.pairAttention1",
      "trunk.template.blocks.0",
      "trunk.template.blocks.4",
      "trunk.template.blocks.4~c128",
      "refiner.blocks.0",
      "refiner.blocks.4",
      "structural.blocks.4",
      "confidence.blocks.0",
      "confidence.blocks.4",
      "trunk.pairformerBlocks.04",
      "trunk.pairformerBlocks.-4",
      "trunk.pairformerBlocks.4x",
      "trunk.pairformerBlocks.",
  };
  for (const char* p : densePrefixes) {
    CHECK(!blockEligible(p, 4, &blk));
  }
}

static void testBufLayoutAndPinTail() {
  for (int h : {10, 12, 16}) {
    for (int n : {900, 961, 1000, 1200, 1400, 1600, 2048, 4096}) {
      const auto l8 = wide8BufLayout(n, h);
      const auto l16 = wide16BufLayout(n, h);
      CHECK(l8.valid && l16.valid);
      CHECK(l8.totalBytes == l16.totalBytes);
      CHECK(l8.bMaxBytes == (size_t)h * 64u * 64u * sizeof(float));
      CHECK((l8.bMaxBytes % 64u) == 0u);
      CHECK(l8.spBufBytes == 64u + (size_t)((n + 3) / 4) * (size_t)h * 64u * sizeof(uint64_t));
    }
  }
  CHECK(!wideBufLayout(0, 10).valid);
  CHECK(!wideBufLayout(4097, 10).valid);
  CHECK(!wideBufLayout(1000, 4).valid);
  CHECK(!wideBufLayout(1000, 17).valid);

  // Consumer-matched tail pinning
  CHECK(pinTailFor(961, true));    // last = 1 <= 48
  CHECK(pinTailFor(1000, true));   // last = 40 <= 48
  CHECK(pinTailFor(1008, true));   // last = 48 <= 48
  CHECK(!pinTailFor(1009, true));  // last = 49 > 48
  CHECK(!pinTailFor(1024, true));  // last = 64 > 48

  CHECK(pinTailFor(961, false));   // 961 % 64 != 0
  CHECK(pinTailFor(1009, false));  // 1009 % 64 != 0
  CHECK(!pinTailFor(1024, false)); // 1024 % 64 == 0
}

static void testChainFloorSpecInvarianceAndOverflow() {
  // 1) Single-chain target: no full-chain rescue needed; partial tail tile does not pin whole chain
  {
    std::vector<int> asym(1000, 7);
    const auto cf = buildChainFloor(asym.data(), (int)asym.size());
    CHECK(cf.pinned == 0ull);
    CHECK(cf.count == 0);
  }

  // 2) Multi-chain complex (3 full chains + 1 short ligand chain):
  //    check invariance to arbitrary asym_id relabeling!
  {
    const int n = 1024;  // 16 tiles
    std::vector<int> asymA(n, 0), asymB(n, 0);
    // Chain 1: tiles 0..4 (320 tok), Chain 2: tiles 5..9 (320 tok),
    // Chain 3: tiles 10..14 (320 tok), Short ligand: tokens 960..979 (tile 15 mixed with Chain 3)
    for (int i = 0; i < 320; ++i) { asymA[i] = 1; asymB[i] = 900; }
    for (int i = 320; i < 640; ++i) { asymA[i] = 2; asymB[i] = -50; }
    for (int i = 640; i < 960; ++i) { asymA[i] = 3; asymB[i] = 42; }
    for (int i = 960; i < 980; ++i) { asymA[i] = 4; asymB[i] = 777; }
    for (int i = 980; i < 1024; ++i) { asymA[i] = 3; asymB[i] = 42; }

    const auto cfA = buildChainFloor(asymA.data(), n);
    const auto cfB = buildChainFloor(asymB.data(), n);
    // Tile 15 is touched by short ligand (no full tile) -> pinned in both!
    CHECK(cfA.pinned == (1ull << 15));
    CHECK(cfB.pinned == (1ull << 15));
    CHECK(cfA.count == 3 && cfB.count == 3);
    // The SET of full-chain masks must be identical despite reversed asym_id ordering!
    uint64_t unionA = 0, unionB = 0;
    for (int i = 0; i < 3; ++i) { unionA |= cfA.mask[i]; unionB |= cfB.mask[i]; }
    CHECK(unionA == unionB);
    CHECK(unionA == ((1ull << 15) - 1ull));
    for (int i = 0; i < 3; ++i) {
      bool found = false;
      for (int j = 0; j < 3; ++j) {
        if (cfA.mask[i] == cfB.mask[j]) found = true;
      }
      CHECK(found);
    }
  }

  // 3) Overflow (> CAP=16 full chains): conservative order-independent pinning fail-safe
  {
    const int nChains = 20;
    const int n = nChains * 64;  // 1280 tokens, 20 tiles
    std::vector<int> asym1(n), asym2(n);
    for (int c = 0; c < nChains; ++c) {
      for (int k = 0; k < 64; ++k) {
        asym1[c * 64 + k] = c + 1;
        asym2[c * 64 + k] = 1000 - c * 17;
      }
    }
    const auto cf1 = buildChainFloor(asym1.data(), n);
    const auto cf2 = buildChainFloor(asym2.data(), n);
    CHECK(cf1.count == 0 && cf2.count == 0);
    const uint64_t all20 = (1ull << 20) - 1ull;
    CHECK(cf1.pinned == all20);
    CHECK(cf2.pinned == all20);
  }
}

static void testWidePeakAndChainRescueSelectorRef() {
  const int tiles = 16;
  const uint64_t fullM = (1ull << tiles) - 1ull;

  // A) WIDE_PEAK=2 (max-over-QT) rescues a sharp single-QT peak diluted under mean-over-QT (peakMode=0)
  {
    std::vector<float> scores((size_t)tiles * (size_t)tiles, 0.f);
    // Work item covers q0=0..3 (4 query tiles):
    // QTs 0, 1, 2 strongly attend to tiles {0, 1, 2, 3}
    // QT 3 has a sharp interface peak on distant tile 12 (+5.5 logits) and moderate weight on {0..3}
    for (int qt = 0; qt < 3; ++qt) {
      for (int kt = 0; kt < tiles; ++kt) scores[qt * tiles + kt] = -6.f;
      scores[qt * tiles + 0] = 3.0f;
      scores[qt * tiles + 1] = 2.8f;
      scores[qt * tiles + 2] = 2.6f;
      scores[qt * tiles + 3] = 2.4f;
    }
    for (int kt = 0; kt < tiles; ++kt) scores[3 * tiles + kt] = -6.f;
    scores[3 * tiles + 12] = 2.0f;
    scores[3 * tiles + 0] = 1.6f;
    scores[3 * tiles + 1] = 1.5f;
    scores[3 * tiles + 2] = 1.4f;

    ChainFloorSpec emptyFloor{};
    // With tight F=75, T=80, maxK=5: check peakMode=2 ranks tile 12 ahead of background and includes it
    const uint64_t mPeak2 = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, emptyFloor,
        75, 60, 4, 64, false, 2, true);
    CHECK(((mPeak2 >> 12) & 1ull) == 1ull);
    CHECK(popcnt64(mPeak2) >= 4);
  }

  // B) ChainFloorSpec best-tile rescue: Chain B has low overall attention mass,
  //    so F/T omits all of Chain B's tiles, and ChainFloorSpec rescues Chain B's best tile (tile 11).
  {
    std::vector<float> scores((size_t)tiles * (size_t)tiles, -8.f);
    for (int qt = 0; qt < 4; ++qt) {
      scores[qt * tiles + 0] = 4.0f;
      scores[qt * tiles + 1] = 3.5f;
      scores[qt * tiles + 2] = 3.0f;
      scores[qt * tiles + 3] = 2.5f;
      // Chain B spans tiles 8..15; tile 11 is clearly best within Chain B (-4.0 vs -8.0)
      scores[qt * tiles + 11] = -4.0f;
    }
    ChainFloorSpec cf{};
    cf.pinned = 0ull;
    cf.count = 2;
    cf.mask[0] = 0x00ffull;  // Chain A: tiles 0..7
    cf.mask[1] = 0xff00ull;  // Chain B: tiles 8..15

    const uint64_t mNoRescue = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf, 75, 60, 4, 64, false, 2, false);
    CHECK((mNoRescue & cf.mask[1]) == 0ull);

    const uint64_t mRescued = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf, 75, 60, 4, 64, false, 2, true);
    CHECK((mRescued & cf.mask[1]) == (1ull << 11));
    CHECK(popcnt64(mRescued) == popcnt64(mNoRescue) + 1);
  }

  // C) Order-invariance of selectJointMaskRef under asym_id relabeling
  {
    std::vector<float> scores((size_t)tiles * (size_t)tiles, -5.f);
    for (int qt = 0; qt < 4; ++qt) {
      scores[qt * tiles + 0] = 4.f;
      scores[qt * tiles + 1] = 3.f;
      scores[qt * tiles + 6] = -1.f;
      scores[qt * tiles + 13] = -2.f;
    }
    ChainFloorSpec cf1{}, cf2{};
    cf1.count = 3;
    cf1.mask[0] = 0x000full; cf1.mask[1] = 0x00f0ull; cf1.mask[2] = 0xff00ull;
    cf2.count = 3;
    cf2.mask[0] = 0xff00ull; cf2.mask[1] = 0x000full; cf2.mask[2] = 0x00f0ull;

    const uint64_t m1 = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf1, 75, 60, 4, 64, false, 2, true);
    const uint64_t m2 = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf2, 75, 60, 4, 64, false, 2, true);
    CHECK(m1 == m2);
    CHECK((m1 & 0x00f0ull) == (1ull << 6));
    CHECK((m1 & 0xff00ull) == (1ull << 13));
  }

  // D) minK / maxK bounds & non-finite all-ones (fullM) fail-safe
  {
    std::vector<float> scores((size_t)tiles * (size_t)tiles, -10.f);
    for (int qt = 0; qt < 4; ++qt) scores[qt * tiles + 0] = 10.f;
    ChainFloorSpec cf{};
    const uint64_t mMin = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf, 75, 60, 4, 64, false, 2, true);
    CHECK(popcnt64(mMin) >= 4);

    // NaN triggers fullM
    scores[2 * tiles + 7] = std::numeric_limits<float>::quiet_NaN();
    const uint64_t mNan = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf, 75, 60, 4, 64, false, 2, true);
    CHECK(mNan == fullM);

    // +Inf triggers fullM
    scores[2 * tiles + 7] = std::numeric_limits<float>::infinity();
    const uint64_t mInf = selectJointMaskRef(
        scores.data(), tiles, 0, 4, 0, 4, 0, 2u, cf, 75, 60, 4, 64, false, 2, true);
    CHECK(mInf == fullM);
  }
}

static void testTraceAccountingAndExceptionSafeRAII() {
  resetState();
  CHECK(!STATE.active);

  // 1) Normal lifecycle: eager pass 0 + captured pass 1 + 7 replays + OOM capture abort + dense last pass
  {
    ChainFloorSpec cf{};
    cf.pinned = (1ull << 15);
    cf.count = 2;
    cf.mask[0] = 0x00ffull;
    cf.mask[1] = 0x7f00ull;

    JobScope scope(false);
    beginJob(Model::Mol1, true, 1000, 10, cf);
    CHECK(STATE.active && STATE.model == Model::Mol1 && STATE.heads == 10 && STATE.is8Bit);

    // Pass 0 eager: 88 sparse, 16 dense
    for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
    for (int i = 0; i < 16; ++i) recordDense(STATE.capturing);

    // Aborted capture (simulates cudaErrorMemoryAllocation on cudaGraphInstantiate): must NOT count!
    {
      CaptureScope cap;
      CHECK(STATE.capturing);
      for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
      for (int i = 0; i < 16; ++i) recordDense(STATE.capturing);
    }
    CHECK(!STATE.capturing);
    onGraphDestroy();
    CHECK(STATE.trace.totalSparse() == 88);
    CHECK(STATE.trace.totalDense() == 16);

    // Real capture + 8 graph launches (passes 1..8)
    {
      CaptureScope cap;
      for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
      for (int i = 0; i < 16; ++i) recordDense(STATE.capturing);
    }
    for (int p = 1; p <= 8; ++p) onGraphLaunch();
    onGraphDestroy();

    // Pass 9 (lastPass) eager dense: 104 dense, 0 sparse
    for (int i = 0; i < 104; ++i) recordDense(STATE.capturing);

    CHECK(STATE.trace.totalSparse() == 9ull * 88ull);
    CHECK(STATE.trace.totalDense() == 9ull * 16ull + 104ull);
    CHECK(STATE.trace.totalCalls() == 9ull * 88ull + 9ull * 16ull + 104ull);

    // Emit trace to a temporary FILE* and verify all required fields
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    emitTrace(tmp);
    std::rewind(tmp);
    char buf[512]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    CHECK(nRead > 0);
    const std::string line(buf, nRead);
    CHECK(line.find("[FL_SEER_WIDE_SAFE_TRACE]") != std::string::npos);
    CHECK(line.find("model=mol1") != std::string::npos);
    CHECK(line.find("mode=8b") != std::string::npos);
    CHECK(line.find("H=10") != std::string::npos);
    CHECK(line.find("skipB=4") != std::string::npos);
    CHECK(line.find("F=75 T=60 minK=4") != std::string::npos);
    CHECK(line.find("chainFloors=2") != std::string::npos);
    CHECK(line.find("pinned=1") != std::string::npos);
    CHECK(line.find("sparse=792") != std::string::npos);
    CHECK(line.find("dense=248") != std::string::npos);

    scope.finish(nullptr);
    CHECK(!STATE.active);
  }

  // 2) Exception unwinding inside CaptureScope & JobScope: both destructors noexcept and restore clean state
  bool caught = false;
  try {
    JobScope scope(true);
    ChainFloorSpec cf{};
    beginJob(Model::OpenDDEv2, false, 1200, 16, cf);
    CHECK(STATE.active && !STATE.is8Bit && STATE.heads == 16);
    {
      CaptureScope cap;
      CHECK(STATE.capturing);
      recordSparse(STATE.capturing);
      throw std::runtime_error("simulated lfFailJob during graph capture");
    }
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught);
  CHECK(!STATE.active);
  CHECK(!STATE.capturing);
  CHECK(STATE.model == Model::None);
  CHECK(STATE.heads == 0);
  CHECK(STATE.trace.totalCalls() == 0);

  // 3) PLUMB PR #2085 pre-commit throw simulation: TLS remains completely untouched when throw precedes beginJob
  bool preCommitCaught = false;
  try {
    JobScope scope(false);
    // Simulate M.i("batch.asymId") / lfMalloc throwing before beginJob
    throw std::bad_alloc();
  } catch (const std::bad_alloc&) {
    preCommitCaught = true;
  }
  CHECK(preCommitCaught);
  CHECK(!STATE.active);
  CHECK(STATE.model == Model::None);
}

int main() {
  testCompileDefaultsAndEnv();
  testModelAllowlistAndProtenixUntouched();
  testJobGateAndPassSchedule();
  testPairformerOnlyBlockFilter();
  testBufLayoutAndPinTail();
  testChainFloorSpecInvarianceAndOverflow();
  testWidePeakAndChainRescueSelectorRef();
  testTraceAccountingAndExceptionSafeRAII();
  std::printf("PASS: test_seer_wide_safe (LF_FL_SEER_WIDE_SAFE=%d, ENV=%d, mode=%s)\n",
              LF_FL_SEER_WIDE_SAFE, LF_FL_SEER_WIDE_SAFE_ENV,
              LF_FL_SEER_WIDE_SAFE ? "opt-in-ON" : "default-OFF");
  return 0;
}

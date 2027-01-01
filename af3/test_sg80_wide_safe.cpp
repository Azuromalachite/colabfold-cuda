// Standalone C++17 host unit tests for af3/src/sg80_wide_safe.h (LF_SPARSE_GRID80_WIDE_SAFE).
// Build & run (all three switch states):
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_SPARSE_GRID80_WIDE_SAFE=0 af3/test_sg80_wide_safe.cpp -o /tmp/test_sg80_wide_safe_off && /tmp/test_sg80_wide_safe_off
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_SPARSE_GRID80_WIDE_SAFE=1 af3/test_sg80_wide_safe.cpp -o /tmp/test_sg80_wide_safe_on && /tmp/test_sg80_wide_safe_on
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_SPARSE_GRID80_WIDE_SAFE=1 -DLF_SPARSE_GRID80_WIDE_SAFE_ENV=1 af3/test_sg80_wide_safe.cpp -o /tmp/test_sg80_wide_safe_env && /tmp/test_sg80_wide_safe_env

#include "src/sg80_wide_safe.h"

#include <algorithm>
#include <cfloat>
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

using namespace sg80_wide_safe;

static bool containsBlock(const std::vector<int32_t>& v, int32_t kb) {
  return std::find(v.begin(), v.end(), kb) != v.end();
}

static void testCompileDefaultsAndQrougerEnv() {
#if LF_SPARSE_GRID80_WIDE_SAFE == 0
  CHECK(!compileEnabled());
  // Default-OFF must make zero getenv calls and stay false even if env vars are set.
  setenv("AF3_SG80_WIDE_SAFE", "1", 1);
  setenv("AF3_SG80_WIDE_SAFE_TRACE", "1", 1);
  CHECK(!enabled());
  CHECK(!traceEnabled());
  unsetenv("AF3_SG80_WIDE_SAFE");
  unsetenv("AF3_SG80_WIDE_SAFE_TRACE");
#elif LF_SPARSE_GRID80_WIDE_SAFE_ENV == 0
  CHECK(compileEnabled());
  CHECK(!envEnabled());
  // Pure compile-time ON (_ENV=0): ZERO std::getenv calls; env vars MUST be ignored!
  setenv("AF3_SG80_WIDE_SAFE", "0", 1);
  setenv("AF3_SG80_WIDE_SAFE_TRACE", "1", 1);
  CHECK(enabled());
  CHECK(!traceEnabled());
  unsetenv("AF3_SG80_WIDE_SAFE");
  unsetenv("AF3_SG80_WIDE_SAFE_TRACE");
#else
  CHECK(compileEnabled());
  CHECK(envEnabled());
#endif

  CHECK(SKIP_BLOCKS == 4);
  CHECK(MIN_N == 900);
  CHECK(MAX_N == 4096);
  CHECK(LONG_MIN_N == 1537);
  CHECK(K_BASE == 128 && NK_KEEP_BASE == 16);
  CHECK(K_LONG == 192 && NK_KEEP_LONG == 24);
  CHECK(ALLOW_SM86);
  CHECK(CHAIN_RESCUE);
  CHECK(std::fabs(PEAK_ALPHA - 0.40f) < 1e-6f);
  CHECK(std::fabs(ANISO_WEIGHT - 0.65f) < 1e-6f);

  // Strict fail-closed Qrouger env parser (13+ truth-table rows)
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
  checkParse("disabled", true, false, false);
  checkParse("1", false, true, false);
  checkParse(" 1 ", false, true, false);
  checkParse("true", false, true, false);
  checkParse("TRUE", false, true, false);
  checkParse("on", false, true, false);
  checkParse("yes", false, true, false);
  checkParse("enable", false, true, false);
  checkParse("enabled", false, true, false);
  checkParse("  +42", false, true, false);
  checkParse("-1", false, true, false);
  checkParse("99999999999999999999999999", false, true, false);
  // Empty / whitespace / hex / trailing junk / bare sign MUST fail closed with invalid=true.
  checkParse("", true, false, true);
  checkParse("   ", true, false, true);
  checkParse("\t\n ", true, false, true);
  checkParse("0x0", true, false, true);
  checkParse("0x1", true, false, true);
  checkParse("1foo", true, false, true);
  checkParse("abc", true, false, true);
  checkParse("+", true, false, true);
  checkParse("-", true, false, true);

#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0
  // Live readEnvFlag + tmpfile stderr warning check (only when _ENV=1)
  auto checkRead = [](const char* val, bool expVal, bool expWarn) {
    if (val) setenv("AF3_SG80_WIDE_SAFE", val, 1);
    else unsetenv("AF3_SG80_WIDE_SAFE");
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    const bool got = readEnvFlag("AF3_SG80_WIDE_SAFE", true, tmp);
    std::rewind(tmp);
    char buf[256]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    CHECK(got == expVal);
    if (expWarn) {
      CHECK(nRead > 0 && std::strstr(buf, "[SG80_WIDE_SAFE]") != nullptr &&
            std::strstr(buf, "failing closed") != nullptr);
    } else {
      CHECK(nRead == 0);
    }
  };
  checkRead(nullptr, true, false);
  checkRead("0", false, false);
  checkRead("0 ", false, false);
  checkRead("false", false, false);
  checkRead("1", true, false);
  checkRead("", false, true);
  checkRead("   ", false, true);
  checkRead("0x0", false, true);
  checkRead("1foo", false, true);
  checkRead("abc", false, true);
  unsetenv("AF3_SG80_WIDE_SAFE");

  // Process-once latch: unset before first latch, then verify later setenv does not change it.
  unsetenv("AF3_SG80_WIDE_SAFE");
  unsetenv("AF3_SG80_WIDE_SAFE_TRACE");
  const bool latchedEn = enabled();
  const bool latchedTr = traceEnabled();
  CHECK(latchedEn);
  CHECK(!latchedTr);
  setenv("AF3_SG80_WIDE_SAFE", "0", 1);
  setenv("AF3_SG80_WIDE_SAFE_TRACE", "1", 1);
  CHECK(enabled() == latchedEn);
  CHECK(traceEnabled() == latchedTr);
  unsetenv("AF3_SG80_WIDE_SAFE");
  unsetenv("AF3_SG80_WIDE_SAFE_TRACE");
#endif
}

static void testStrictModelAllowlistAndUntouchedControls() {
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

  const char* untouched[] = {
      nullptr, "", "protenix2", "protenix1", "openbind0", "boltz2",
      "rosettafold3", "chai1", "intellifold2", "ofold", "af3",
      "openfold3", "helixfold3", "mol1_v2", "opendde_v3", "MOL1", "OpenDDE",
  };
  for (const char* m : untouched) {
    CHECK(classifyModel(m) == Model::None);
  }
}

static void testJobGateArchAndDenseLastPassGraphSplit() {
  CHECK(archEligible(80));
  CHECK(archEligible(86));
  CHECK(!archEligible(70));
  CHECK(!archEligible(75));
  CHECK(!archEligible(89));
  CHECK(!archEligible(90));
  CHECK(!archEligible(100));
  CHECK(!archEligible(120));

  auto makeValid = [](Model m, int cc, int n, int trunkC) {
    JobGate g{};
    g.model = m;
    g.runtimeOn = true;
    g.fast = true;
    g.f32 = false;
    g.cc = cc;
    g.allowApprox = true;
    g.approx2 = true;
    g.spatt = true;
    g.stockWideOn = false;
    g.n = n;
    g.C = trunkC;
    g.pairHeads = expectedHeads(m);
    g.pairDim = 32;
    g.sharded = false;
    g.recycleTolerance = 0.0;
    g.pvHaccOff = false;
    g.pvHaccHold = false;
    g.lastPass = 9;
    g.hasAsymId = true;
    g.asymLen = (size_t)n;
    g.ready = true;
    return g;
  };

  CHECK(jobEligible(makeValid(Model::Mol1, 80, 900, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, 86, 1400, 448)));
  CHECK(jobEligible(makeValid(Model::Mol1, 80, 4096, 448)));
  CHECK(!jobEligible(makeValid(Model::Mol1, 80, 899, 448)));
  CHECK(!jobEligible(makeValid(Model::Mol1, 80, 4097, 448)));

  CHECK(jobEligible(makeValid(Model::OpenDDE, 80, 1000, 384)));
  CHECK(jobEligible(makeValid(Model::OpenDDE, 86, 2048, 384)));
  CHECK(jobEligible(makeValid(Model::OpenDDEv2, 80, 1000, 512)));
  CHECK(jobEligible(makeValid(Model::OpenDDEv2, 86, 4096, 512)));

  // Rejections
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.runtimeOn = false; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.f32 = true; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.fast = false; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 89, 1000, 448); CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 90, 1000, 448); CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.spatt = false; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.approx2 = false; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.stockWideOn = true; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::Mol1, 80, 1000, 448); g.pairHeads = 14; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.pairDim = 64; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.sharded = true; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.recycleTolerance = 0.5; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.pvHaccOff = true; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.pvHaccHold = true; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.lastPass = 0; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.hasAsymId = false; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.asymLen = 999; CHECK(!jobEligible(g)); }
  { auto g = makeValid(Model::OpenDDE, 80, 1000, 384); g.ready = false; CHECK(!jobEligible(g)); }

  // Pass schedule: lastPass ALWAYS dense, including graph split simulation
  CHECK(!passEligible(0, 0));
  for (int lastPass : {1, 3, 9}) {
    bool hasGraph = false;
    bool graphSparse = false;
    int graphSplits = 0;
    bool prevPassActive = false;
    for (int pass = 0; pass <= lastPass; ++pass) {
      const bool want = passEligible(pass, lastPass);
      CHECK(want == (pass < lastPass));
      if (pass == 0) {
        prevPassActive = want;
      } else if (want != prevPassActive) {
        if (hasGraph) {
          hasGraph = false;
          ++graphSplits;
        }
        prevPassActive = want;
      }
      if (pass == 0) {
        // eager sparse
        CHECK(prevPassActive);
      } else if (pass == lastPass) {
        // dense eager lastPass: MUST NOT replay a sparse-captured graph!
        CHECK(!prevPassActive);
        CHECK(!hasGraph);
      } else {
        if (!hasGraph) {
          hasGraph = true;
          graphSparse = prevPassActive;
        }
        CHECK(hasGraph && graphSparse);
      }
    }
    if (lastPass >= 3) CHECK(graphSplits == 1);
  }
}

static void testPairformerOnlyBlockFilterAndCallGate() {
  int blk = -99;
  CHECK(!blockEligible("trunk.pairformerBlocks.0", 4, &blk) && blk == 0);
  CHECK(!blockEligible("trunk.pairformerBlocks.1.pairAttention1", 4, &blk) && blk == 1);
  CHECK(!blockEligible("trunk.pairformerBlocks.2.pairAttention2", 4, &blk) && blk == 2);
  CHECK(!blockEligible("trunk.pairformerBlocks.3", 4, &blk) && blk == 3);
  CHECK(isPairformerBlock("trunk.pairformerBlocks.0.pairAttention1"));
  CHECK(isPairformerBlock("trunk.pairformerBlocks.3.pairAttention2"));

  CHECK(blockEligible("trunk.pairformerBlocks.4", 4, &blk) && blk == 4);
  CHECK(blockEligible("trunk.pairformerBlocks.4.pairAttention1", 4, &blk) && blk == 4);
  CHECK(blockEligible("trunk.pairformerBlocks.47.pairAttention2", 4, &blk) && blk == 47);

  const char* densePrefixes[] = {
      nullptr,
      "",
      "trunk.msaBlocks.0",
      "trunk.msaBlocks.4.pairAttention1",
      "trunk.msaBlocks.10.pairAttention2",
      "trunk.template.blocks.0",
      "trunk.template.blocks.4",
      "refiner.blocks.0",
      "refiner.blocks.4.pairAttention1",
      "structural.blocks.4.pairAttention2",
      "structural.refine.blocks.4.pairAttention1",
      "confidence.blocks.0",
      "confidence.blocks.4.pairAttention1",
      "ddeConfidence.blocks.4.pairAttention1",
      "trunk.pairformerBlocks.04",
      "trunk.pairformerBlocks.-4",
      "trunk.pairformerBlocks.4x",
      "trunk.pairformerBlocks.",
  };
  for (const char* p : densePrefixes) {
    CHECK(!blockEligible(p, 4, &blk));
    CHECK(!isPairformerBlock(p));
  }

  // eligibleCall end-to-end check
  resetState();
  auto emptyFloor = makeEmptyChainFloor();
  beginJob(Model::Mol1, 1000, 10, 16, emptyFloor);
  CHECK(STATE.active && !STATE.passActive);
  // passActive=false (lastPass) -> rejected
  CHECK(!eligibleCall(80, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.4.pairAttention1"));
  setPassActive(true);
  // Pairformer block >= 4 on sm_80 / sm_86 -> accepted
  CHECK(eligibleCall(80, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.4.pairAttention1"));
  CHECK(eligibleCall(86, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.47.pairAttention2"));
  // Early blocks 0..3 -> rejected
  CHECK(!eligibleCall(80, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.3.pairAttention1"));
  // Mol-1 MSA H=14 C=448 -> rejected
  CHECK(!eligibleCall(80, 1000, 448, 14, 32, 1000, "trunk.msaBlocks.4.pairAttention1"));
  // OpenDDE 2x structural refiner (n=2000 != STATE.n) -> rejected
  CHECK(!eligibleCall(80, 2000, 320, 10, 32, 2000, "trunk.pairformerBlocks.4.pairAttention1"));
  // Non-Ampere cc -> rejected
  CHECK(!eligibleCall(89, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.4.pairAttention1"));
  CHECK(!eligibleCall(90, 1000, 320, 10, 32, 1000, "trunk.pairformerBlocks.4.pairAttention1"));
  resetState();
}

static void testBufLayoutGeometry() {
  for (int h : {10, 12, 16}) {
    for (int n : {900, 961, 1000, 1536, 1537, 2048, 4096}) {
      for (int nkKeep : {16, 24}) {
        const auto l = safeBufLayout(n, (size_t)n, h, nkKeep);
        CHECK(l.valid);
        CHECK((l.offQenv % 16u) == 0u);
        CHECK((l.offQbad % 16u) == 0u);
        CHECK((l.offKenv % 16u) == 0u);
        CHECK((l.offKbad % 16u) == 0u);
        CHECK((l.offBqavg % 16u) == 0u);
        CHECK((l.offBqmax % 16u) == 0u);
        CHECK((l.offBidx % 16u) == 0u);
        CHECK((l.totalBytes % 16u) == 0u);
        CHECK(l.offQenv < l.offQbad);
        CHECK(l.offQbad < l.offKenv);
        CHECK(l.offKenv < l.offKbad);
        CHECK(l.offKbad < l.offBqavg);
        CHECK(l.offBqavg < l.offBqmax);
        CHECK(l.offBqmax < l.offBidx);
        CHECK(l.offBidx < l.totalBytes);
      }
    }
  }
  CHECK(!safeBufLayout(0, 0, 10, 16).valid);
  CHECK(!safeBufLayout(4097, 4097, 10, 16).valid);
  CHECK(!safeBufLayout(1000, 1000, 17, 16).valid);
  CHECK(!safeBufLayout(1000, 1000, 10, 12).valid);
}

static void testChainFloorInvarianceTieringAndOverflow() {
  // 1) Single chain -> no full-chain rescue needed; base K=128 (N<=1536), K_LONG=192 (N>=1537)
  {
    std::vector<int> asym(1000, 7);
    const auto cf = buildChainFloor(asym.data(), (int)asym.size());
    CHECK(cf.overflow == 0u);
    CHECK(cf.chainCount == 0);
    CHECK(cf.pinnedCount == 0);
    CHECK(cf.totalChains == 1);
    CHECK(chooseNkKeep(1000, cf) == 16);
    CHECK(chooseNkKeep(1536, cf) == 16);
    CHECK(chooseNkKeep(1537, cf) == 24);
    CHECK(chooseNkKeep(4096, cf) == 24);
  }

  // 2) Multi-chain complex (3 full chains + 1-token metal ion + 3-token boundary ligand):
  //    verify BYTE-FOR-BYTE identical ChainFloorSpec under arbitrary asymId relabeling!
  {
    const int n = 1000;  // 125 BK=8 blocks
    std::vector<int> asymA(n, 0), asymB(n, 0);
    // Chain 1: tokens 0..319 (pure blocks 0..39)
    // Chain 2: tokens 320..639 (pure blocks 40..79)
    // Chain 3: tokens 640..991 (pure blocks 80..123)
    // Block 124 (tokens 992..999): 1-token metal ion (992), 3-token cofactor (993..995), Chain 3 tail (996..999)
    for (int i = 0; i < 320; ++i) { asymA[i] = 1; asymB[i] = 900; }
    for (int i = 320; i < 640; ++i) { asymA[i] = 2; asymB[i] = -50; }
    for (int i = 640; i < 992; ++i) { asymA[i] = 3; asymB[i] = 42; }
    asymA[992] = 4; asymB[992] = 777;
    for (int i = 993; i < 996; ++i) { asymA[i] = 5; asymB[i] = -999; }
    for (int i = 996; i < 1000; ++i) { asymA[i] = 3; asymB[i] = 42; }

    const auto cfA = buildChainFloor(asymA.data(), n);
    const auto cfB = buildChainFloor(asymB.data(), n);
    CHECK(std::memcmp(&cfA, &cfB, sizeof(ChainFloorSpec)) == 0);
    CHECK(cfA.overflow == 0u);
    CHECK(cfA.chainCount == 3);
    CHECK(cfA.pinnedCount == 1);
    CHECK(((cfA.pinned[124 >> 6] >> (124 & 63)) & 1ull) == 1ull);
    CHECK(cfA.blockChain[0] == 0 && cfA.blockChain[39] == 0);
    CHECK(cfA.blockChain[40] == 1 && cfA.blockChain[79] == 1);
    CHECK(cfA.blockChain[80] == 2 && cfA.blockChain[123] == 2);
    CHECK(cfA.blockChain[124] == ChainFloorSpec::NO_CHAIN);
    CHECK(chooseNkKeep(n, cfA) == 16);
  }

  // 3) High chain count (13 full chains at N=1000): 4+1+13 = 18 > 16 -> promotes to NK_KEEP=24!
  {
    const int n = 1040;  // 13 chains x 80 tokens = 1040
    std::vector<int> asym(n);
    for (int c = 0; c < 13; ++c) {
      for (int k = 0; k < 80; ++k) asym[c * 80 + k] = c + 1;
    }
    const auto cf = buildChainFloor(asym.data(), n);
    CHECK(cf.overflow == 0u);
    CHECK(cf.chainCount == 13);
    CHECK(chooseNkKeep(n, cf) == 24);
  }

  // 4) Overflow (> CAP=16 full chains): order-independent pinning fail-safe + dense fallback!
  {
    const int nChains = 20;
    const int n = nChains * 48;  // 960 tokens, 120 BK=8 blocks (6 pure blocks per chain)
    std::vector<int> asym1(n), asym2(n);
    for (int c = 0; c < nChains; ++c) {
      for (int k = 0; k < 48; ++k) {
        asym1[c * 48 + k] = c + 1;
        asym2[c * 48 + k] = 5000 - c * 113;
      }
    }
    const auto cf1 = buildChainFloor(asym1.data(), n);
    const auto cf2 = buildChainFloor(asym2.data(), n);
    CHECK(std::memcmp(&cf1, &cf2, sizeof(ChainFloorSpec)) == 0);
    CHECK(cf1.overflow == 1u);
    CHECK(cf1.chainCount == 0);
    CHECK(cf1.pinnedCount == 120);
    CHECK(chooseNkKeep(n, cf1) == 0);  // dense fail-safe!
  }
}

static void testOddRowLigandVisibilityMutationAndAttentionParity() {
  // Mutation test proving ALL-8-row peak-preserving pooling rescues an odd-row single-token
  // ligand where stock stride-2 pooling is 100% blind!
  const int B = 8;
  const int N = 960;           // 120 BK=8 blocks, 30 QB=32 query blocks
  const int nkBlk = N / BK;    // 120
  const int nkKeep = 16;       // K=128
  const float scale = 1.0f / std::sqrt((float)HEAD_DIM);
  const int qb = 0;            // queries 0..31 (diag blocks 0..3)
  const int pocketKb = 85;     // distant binding pocket at tokens 680..687
  const int oddRow = 3;        // ODD row inside RB=8 group [0..7] (skipped by stride-2!)

  // qkv layout: [B, N, 3, D]
  std::vector<float> qkv((size_t)B * (size_t)N * 3u * HEAD_DIM, 0.f);
  auto at = [&](int b, int t, int slot, int d) -> float& {
    return qkv[(((size_t)b * (size_t)N + (size_t)t) * 3u + (size_t)slot) * HEAD_DIM + (size_t)d];
  };

  // Protein rows (all rows except oddRow, plus background tokens on oddRow):
  // Q on channel 0 = +2.0; K on channel 0 = +2.5 for blocks 0..19, -0.5 elsewhere.
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < N; ++t) {
      at(b, t, 0, 0) = 2.0f;
      at(b, t, 1, 0) = (t < 20 * BK) ? 2.5f : -0.5f;
      at(b, t, 2, 0) = 0.25f;
      at(b, t, 2, 1) = 0.0f;
    }
  }

  // Single-token ligand on ODD row (b = 3), query token q = 5:
  // Strongly aligned along orthogonal channel d = 7 with distant pocket block kb = 85 (tokens 680..687)!
  at(oddRow, 5, 0, 0) = 0.0f;
  at(oddRow, 5, 0, 7) = 10.0f;
  for (int k = pocketKb * BK; k < (pocketKb + 1) * BK; ++k) {
    at(oddRow, k, 1, 0) = 0.0f;
    at(oddRow, k, 1, 7) = 10.0f;
    at(oddRow, k, 2, 1) = 1.0f;  // distinct ligand value signal
  }

  // Flat zero bias so Q*K alone drives selection of the distant pocket.
  std::vector<float> biasNat((size_t)N * (size_t)N, 0.f);
  std::vector<float> bQavg, bQmax;
  aggBiasRef(biasNat.data(), N, qb, bQavg, bQmax);

  const ChainFloorSpec emptyFloor = makeEmptyChainFloor();

  // 1) Stock stride-2 mutation baseline: oddRow=3 is NEVER read -> pocketKb=85 MUST be missed!
  PoolBlockStats qStride2{};
  std::vector<PoolBlockStats> kStride2;
  poolQkStride2Ref(qkv.data(), B, N, 0, qb, qStride2, kStride2);
  const auto selStride2 = selectSafeWideBlocksRef(
      qStride2, kStride2, bQavg, bQmax, qb, nkBlk, nkKeep, scale, emptyFloor, true);
  CHECK(!selStride2.forceDense);
  CHECK((int)selStride2.blkIdx.size() == nkKeep);
  CHECK(!containsBlock(selStride2.blkIdx, pocketKb));  // proves stride-2 misses odd-row ligand!

  // 2) Safe all-8-row peak-preserving pooler: pocketKb=85 MUST be rescued!
  PoolBlockStats qAll{};
  std::vector<PoolBlockStats> kAll;
  poolQkAllRowsRef(qkv.data(), B, N, 0, qb, qAll, kAll);
  const auto selAll = selectSafeWideBlocksRef(
      qAll, kAll, bQavg, bQmax, qb, nkBlk, nkKeep, scale, emptyFloor, true);
  CHECK(!selAll.forceDense && !selAll.nonFinite);
  CHECK((int)selAll.blkIdx.size() == nkKeep);
  CHECK(containsBlock(selAll.blkIdx, pocketKb));  // proves all-8-row rescues odd-row ligand!
  // Diag [0..3] and tail [nkBlk-1] must also be pinned, strictly ascending
  for (int d = 0; d < 4; ++d) CHECK(containsBlock(selAll.blkIdx, d));
  CHECK(containsBlock(selAll.blkIdx, nkBlk - 1));
  for (size_t i = 1; i < selAll.blkIdx.size(); ++i) CHECK(selAll.blkIdx[i - 1] < selAll.blkIdx[i]);

  // 3) Sparse vs Dense Attention Parity on oddRow=3, q=5 AND even row b=0, q=5!
  std::vector<int32_t> allBlocks((size_t)nkBlk);
  for (int kb = 0; kb < nkBlk; ++kb) allBlocks[(size_t)kb] = kb;

  float denseOdd[HEAD_DIM]{}, sparseAllOdd[HEAD_DIM]{}, sparseStride2Odd[HEAD_DIM]{};
  attentionRowQueryRef(qkv.data(), biasNat.data(), N, oddRow, 5, scale, allBlocks, denseOdd);
  attentionRowQueryRef(qkv.data(), biasNat.data(), N, oddRow, 5, scale, selAll.blkIdx, sparseAllOdd);
  attentionRowQueryRef(qkv.data(), biasNat.data(), N, oddRow, 5, scale, selStride2.blkIdx, sparseStride2Odd);

  // Stride-2 completely loses the ligand's V[1] signal (~1.0 -> 0.0)!
  CHECK(std::fabs(denseOdd[1] - 1.0f) < 1e-4f);
  CHECK(std::fabs(sparseStride2Odd[1] - denseOdd[1]) > 0.99f);
  // All-8-row matches exact dense attention to < 1e-4!
  for (int d = 0; d < HEAD_DIM; ++d) {
    CHECK(std::fabs(sparseAllOdd[d] - denseOdd[d]) < 1e-4f);
  }
}

static void testChainRescueAndNonFiniteFailSafe() {
  const int B = 8;
  const int N = 960;           // 120 BK=8 blocks
  const int nkBlk = N / BK;    // 120
  const int nkKeep = 16;
  const float scale = 1.0f / std::sqrt((float)HEAD_DIM);
  const int qb = 0;

  // 2-chain complex: Chain A = blocks 0..59 (tokens 0..479), Chain B = blocks 60..119 (tokens 480..959)
  std::vector<int> asym(N);
  for (int i = 0; i < 480; ++i) asym[i] = 10;
  for (int i = 480; i < N; ++i) asym[i] = 20;
  const auto cf = buildChainFloor(asym.data(), N);
  CHECK(cf.chainCount == 2 && cf.overflow == 0u);

  // Note: tail block 119 belongs to Chain B, so use 3 chains where Chain B (blocks 40..79)
  // does NOT contain diag (0..3) or tail (119)!
  std::vector<int> asym3(N);
  for (int i = 0; i < 320; ++i) asym3[i] = 10;      // Chain 0: blocks 0..39 (has diag)
  for (int i = 320; i < 640; ++i) asym3[i] = 20;    // Chain 1: blocks 40..79 (neither diag nor tail!)
  for (int i = 640; i < N; ++i) asym3[i] = 30;      // Chain 2: blocks 80..119 (has tail)
  const auto cf3 = buildChainFloor(asym3.data(), N);
  CHECK(cf3.chainCount == 3 && cf3.overflow == 0u);

  std::vector<float> qkv((size_t)B * (size_t)N * 3u * HEAD_DIM, 0.f);
  std::vector<float> biasNat((size_t)N * (size_t)N, -8.f);
  // Make blocks 0..25 (all in Chain 0) strongly favored (+4.0), and within Chain 1 make block 57 best (-2.0 vs -8.0).
  for (int q = 0; q < QB; ++q) {
    for (int k = 0; k < 26 * BK; ++k) biasNat[(size_t)q * (size_t)N + (size_t)k] = 4.0f;
    for (int k = 57 * BK; k < 58 * BK; ++k) biasNat[(size_t)q * (size_t)N + (size_t)k] = -2.0f;
  }

  PoolBlockStats qSt{};
  std::vector<PoolBlockStats> kSt;
  poolQkAllRowsRef(qkv.data(), B, N, 0, qb, qSt, kSt);
  std::vector<float> bQavg, bQmax;
  aggBiasRef(biasNat.data(), N, qb, bQavg, bQmax);

  // Without chain rescue: Chain 1 (blocks 40..79) gets ZERO blocks!
  const auto noRes = selectSafeWideBlocksRef(
      qSt, kSt, bQavg, bQmax, qb, nkBlk, nkKeep, scale, cf3, false);
  bool anyChain1NoRes = false;
  for (int32_t kb : noRes.blkIdx) {
    if (kb >= 40 && kb < 80) anyChain1NoRes = true;
  }
  CHECK(!anyChain1NoRes);

  // With ChainFloorSpec rescue: Chain 1's best block (kb=57) is guaranteed retained!
  const auto withRes = selectSafeWideBlocksRef(
      qSt, kSt, bQavg, bQmax, qb, nkBlk, nkKeep, scale, cf3, true);
  CHECK(!withRes.forceDense && !withRes.nonFinite);
  CHECK((int)withRes.blkIdx.size() == nkKeep);
  CHECK(containsBlock(withRes.blkIdx, 57));

  // Verify finiteOrdKey monotonicity & reserve 0xFFFFFFFFu for non-finite
  const float vals[] = {-FLT_MAX, -100.f, -1.f, -0.0f, 0.0f, 1e-6f, 1.f, 100.f, FLT_MAX};
  CHECK(finiteOrdKey(-0.0f) == finiteOrdKey(0.0f));
  for (size_t i = 1; i < sizeof(vals) / sizeof(vals[0]); ++i) {
    if (vals[i - 1] < vals[i]) CHECK(finiteOrdKey(vals[i - 1]) < finiteOrdKey(vals[i]));
  }
  CHECK(finiteOrdKey(FLT_MAX) < 0xFFFFFFFFu);

  // Non-finite fail-safe tests: NaN in Q, K, V (on an odd row!), and Bias MUST trigger forceDense!
  auto at = [&](std::vector<float>& buf, int b, int t, int slot, int d) -> float& {
    return buf[(((size_t)b * (size_t)N + (size_t)t) * 3u + (size_t)slot) * HEAD_DIM + (size_t)d];
  };
  // (a) NaN in odd-row V of unselected block kb = 95
  {
    auto qkvBad = qkv;
    at(qkvBad, 5, 95 * BK + 2, 2, 11) = std::numeric_limits<float>::quiet_NaN();
    PoolBlockStats qbSt{};
    std::vector<PoolBlockStats> kbSt;
    poolQkAllRowsRef(qkvBad.data(), B, N, 0, qb, qbSt, kbSt);
    CHECK(kbSt[95].bad);
    const auto r = selectSafeWideBlocksRef(qbSt, kbSt, bQavg, bQmax, qb, nkBlk, nkKeep, scale, cf3, true);
    CHECK(r.nonFinite && r.forceDense && (int)r.blkIdx.size() == nkBlk);
  }
  // (b) +Inf in odd-row K
  {
    auto qkvBad = qkv;
    at(qkvBad, 7, 70 * BK + 1, 1, 3) = std::numeric_limits<float>::infinity();
    PoolBlockStats qbSt{};
    std::vector<PoolBlockStats> kbSt;
    poolQkAllRowsRef(qkvBad.data(), B, N, 0, qb, qbSt, kbSt);
    CHECK(kbSt[70].bad);
    const auto r = selectSafeWideBlocksRef(qbSt, kbSt, bQavg, bQmax, qb, nkBlk, nkKeep, scale, cf3, true);
    CHECK(r.nonFinite && r.forceDense && (int)r.blkIdx.size() == nkBlk);
  }
  // (c) NaN in Q
  {
    auto qkvBad = qkv;
    at(qkvBad, 1, 4, 0, 0) = std::numeric_limits<float>::quiet_NaN();
    PoolBlockStats qbSt{};
    std::vector<PoolBlockStats> kbSt;
    poolQkAllRowsRef(qkvBad.data(), B, N, 0, qb, qbSt, kbSt);
    CHECK(qbSt.bad);
    const auto r = selectSafeWideBlocksRef(qbSt, kbSt, bQavg, bQmax, qb, nkBlk, nkKeep, scale, cf3, true);
    CHECK(r.nonFinite && r.forceDense && (int)r.blkIdx.size() == nkBlk);
  }
  // (d) NaN in Bias
  {
    auto bBad = biasNat;
    bBad[12 * N + 800] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> avgBad, maxBad;
    aggBiasRef(bBad.data(), N, qb, avgBad, maxBad);
    const auto r = selectSafeWideBlocksRef(qSt, kSt, avgBad, maxBad, qb, nkBlk, nkKeep, scale, cf3, true);
    CHECK(r.nonFinite && r.forceDense && (int)r.blkIdx.size() == nkBlk);
  }
}

static void testTraceAccountingAndPlumbExceptionSafeRAII() {
  resetState();
  CHECK(!STATE.active);

  // 1) Normal 10-pass fold lifecycle (pass 0 eager, OOM aborted capture, real capture + 8 replays, dense lastPass)
  {
    std::vector<int> asym(1000, 1);
    for (int i = 500; i < 996; ++i) asym[i] = 2;
    for (int i = 996; i < 1000; ++i) asym[i] = 3;  // short 4-token ligand -> pinned
    const auto cf = buildChainFloor(asym.data(), 1000);
    CHECK(cf.chainCount == 2 && cf.pinnedCount == 1);

    JobScope scope(false);
    beginJob(Model::Mol1, 1000, 10, 16, cf);
    CHECK(STATE.active && STATE.model == Model::Mol1 && STATE.heads == 10 && STATE.nkKeep == 16);

    // Pass 0 eager: 44*2 = 88 sparse, 4*2 = 8 densePf, 8 denseOther (e.g. MSA/template)
    setPassActive(true);
    for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
    for (int i = 0; i < 8; ++i) recordDensePairformer(STATE.capturing);
    for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);

    // Aborted capture (OOM on cudaGraphInstantiate): MUST NOT count!
    {
      CaptureScope cap;
      CHECK(STATE.capturing);
      for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDensePairformer(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);
    }
    CHECK(!STATE.capturing);
    onGraphDestroy();
    CHECK(STATE.trace.totalSparse() == 88);
    CHECK(STATE.trace.totalDensePairformer() == 8);
    CHECK(STATE.trace.totalDenseOther() == 8);

    // Real capture + 8 launches (passes 1..8)
    {
      CaptureScope cap;
      for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDensePairformer(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);
    }
    for (int p = 1; p <= 8; ++p) onGraphLaunch();
    onGraphDestroy();

    // Pass 9 (lastPass) dense eager: 0 sparse, 48*2 = 96 densePf, 8 denseOther
    setPassActive(false);
    for (int i = 0; i < 96; ++i) recordDensePairformer(STATE.capturing);
    for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);

    CHECK(STATE.trace.totalSparse() == 9ull * 88ull);
    CHECK(STATE.trace.eagerSparse == 88ull);
    CHECK(STATE.trace.replayedSparse == 8ull * 88ull);
    CHECK(STATE.trace.totalDensePairformer() == 9ull * 8ull + 96ull);
    CHECK(STATE.trace.eagerDensePf == 8ull + 96ull);
    CHECK(STATE.trace.replayedDensePf == 8ull * 8ull);
    CHECK(STATE.trace.totalDenseOther() == 10ull * 8ull);
    CHECK(STATE.trace.eagerDenseOther == 2ull * 8ull);
    CHECK(STATE.trace.replayedDenseOther == 8ull * 8ull);

    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    emitTrace(tmp);
    std::rewind(tmp);
    char buf[512]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    CHECK(nRead > 0);
    const std::string line(buf, nRead);
    CHECK(line.find("[SG80_WIDE_SAFE_TRACE]") != std::string::npos);
    CHECK(line.find("model=mol1") != std::string::npos);
    CHECK(line.find("n=1000") != std::string::npos);
    CHECK(line.find("H=10") != std::string::npos);
    CHECK(line.find("K=128") != std::string::npos);
    CHECK(line.find("skipB=4") != std::string::npos);
    CHECK(line.find("chainFloors=2") != std::string::npos);
    CHECK(line.find("pinned=1") != std::string::npos);
    CHECK(line.find("sparse=792") != std::string::npos);
    CHECK(line.find("eagerSparse=88") != std::string::npos);
    CHECK(line.find("replayedSparse=704") != std::string::npos);
    CHECK(line.find("densePf=168") != std::string::npos);
    CHECK(line.find("eagerDensePf=104") != std::string::npos);
    CHECK(line.find("replayedDensePf=64") != std::string::npos);
    CHECK(line.find("denseOther=80") != std::string::npos);
    CHECK(line.find("eagerDenseOther=16") != std::string::npos);
    CHECK(line.find("replayedDenseOther=64") != std::string::npos);

    scope.finish(nullptr);
    CHECK(!STATE.active);
    CHECK(!STATE.passActive);
  }

  // 1b) Permanent-eager fallback after graphRefused=true (mirrors af3.cu:2763-2797 on
  //     cudaErrorMemoryAllocation during cudaGraphInstantiate): pass 0 eager, pass 1 capture
  //     refused -> onGraphDestroy() + pass 1 rerun eagerly, passes 2..8 stay permanently eager,
  //     pass 9 (lastPass) dense eager. Total sparse matches 792, but eager/replayed split is 792/0.
  {
    ChainFloorSpec cf = makeEmptyChainFloor();
    cf.chainCount = 2;
    cf.pinnedCount = 1;

    JobScope scope(false);
    beginJob(Model::Mol1, 1000, 10, 16, cf);

    auto runEagerSparsePass = []() {
      for (int i = 0; i < 88; ++i) recordSparse(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDensePairformer(STATE.capturing);
      for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);
    };

    // Pass 0 eager
    setPassActive(true);
    runEagerSparsePass();

    // Pass 1 capture attempt -> cudaGraphInstantiate returns cudaErrorMemoryAllocation ->
    // graphRefused=true, onGraphDestroy(), rerun pass 1 eagerly (and never capture again).
    {
      CaptureScope cap;
      CHECK(STATE.capturing);
      runEagerSparsePass();
    }
    CHECK(!STATE.capturing);
    onGraphDestroy();
    runEagerSparsePass();  // pass 1 eager fallback

    // Passes 2..8 stay permanently eager (graphRefused=true, zero graph launches)
    for (int p = 2; p <= 8; ++p) runEagerSparsePass();

    // Pass 9 (lastPass) dense eager
    setPassActive(false);
    for (int i = 0; i < 96; ++i) recordDensePairformer(STATE.capturing);
    for (int i = 0; i < 8; ++i) recordDenseOther(STATE.capturing);

    CHECK(STATE.trace.totalSparse() == 792ull);
    CHECK(STATE.trace.eagerSparse == 792ull);
    CHECK(STATE.trace.replayedSparse == 0ull);
    CHECK(STATE.trace.totalDensePairformer() == 168ull);
    CHECK(STATE.trace.eagerDensePf == 168ull);
    CHECK(STATE.trace.replayedDensePf == 0ull);
    CHECK(STATE.trace.totalDenseOther() == 80ull);
    CHECK(STATE.trace.eagerDenseOther == 80ull);
    CHECK(STATE.trace.replayedDenseOther == 0ull);

    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    emitTrace(tmp);
    std::rewind(tmp);
    char buf[512]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    CHECK(nRead > 0);
    const std::string line(buf, nRead);
    CHECK(line.find("sparse=792") != std::string::npos);
    CHECK(line.find("eagerSparse=792") != std::string::npos);
    CHECK(line.find("replayedSparse=0") != std::string::npos);
    CHECK(line.find("densePf=168") != std::string::npos);
    CHECK(line.find("eagerDensePf=168") != std::string::npos);
    CHECK(line.find("replayedDensePf=0") != std::string::npos);
    CHECK(line.find("denseOther=80") != std::string::npos);
    CHECK(line.find("eagerDenseOther=80") != std::string::npos);
    CHECK(line.find("replayedDenseOther=0") != std::string::npos);

    scope.finish(nullptr);
    CHECK(!STATE.active);
    CHECK(!STATE.passActive);
  }

  // 2) Mid-fold / mid-capture exception unwinding: noexcept destructors restore clean TLS state
  bool midCaught = false;
  try {
    JobScope scope(true);
    beginJob(Model::OpenDDEv2, 1600, 16, 24, makeEmptyChainFloor());
    setPassActive(true);
    CHECK(STATE.active && STATE.passActive && STATE.heads == 16 && STATE.nkKeep == 24);
    {
      CaptureScope cap;
      CHECK(STATE.capturing);
      recordSparse(STATE.capturing);
      throw std::runtime_error("simulated lfFailJob during capture");
    }
  } catch (const std::runtime_error&) {
    midCaught = true;
  }
  CHECK(midCaught);
  CHECK(!STATE.active);
  CHECK(!STATE.passActive);
  CHECK(!STATE.capturing);
  CHECK(STATE.model == Model::None);
  CHECK(STATE.heads == 0);
  CHECK(STATE.trace.totalCalls() == 0);

  // 3) PLUMB pre-commit exception simulation: throw before beginJob leaves TLS completely clean
  bool preCaught = false;
  try {
    JobScope scope(false);
    // Simulate throwing in M.i("batch.asymId") / buildChainFloor / FORGET_HOOKS.push_back before beginJob
    throw std::bad_alloc();
  } catch (const std::bad_alloc&) {
    preCaught = true;
  }
  CHECK(preCaught);
  CHECK(!STATE.active);
  CHECK(!STATE.passActive);
  CHECK(STATE.model == Model::None);
}

int main() {
  testCompileDefaultsAndQrougerEnv();
  testStrictModelAllowlistAndUntouchedControls();
  testJobGateArchAndDenseLastPassGraphSplit();
  testPairformerOnlyBlockFilterAndCallGate();
  testBufLayoutGeometry();
  testChainFloorInvarianceTieringAndOverflow();
  testOddRowLigandVisibilityMutationAndAttentionParity();
  testChainRescueAndNonFiniteFailSafe();
  testTraceAccountingAndPlumbExceptionSafeRAII();
  const char* mode = (LF_SPARSE_GRID80_WIDE_SAFE == 0)
      ? "default-OFF"
      : (LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0 ? "opt-in-ON+ENV" : "opt-in-ON");
  std::printf("PASS: test_sg80_wide_safe (LF_SPARSE_GRID80_WIDE_SAFE=%d, LF_SPARSE_GRID80_WIDE_SAFE_ENV=%d, mode=%s)\n",
              LF_SPARSE_GRID80_WIDE_SAFE, LF_SPARSE_GRID80_WIDE_SAFE_ENV, mode);
  return 0;
}

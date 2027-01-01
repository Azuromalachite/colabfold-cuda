// Standalone C++17 host unit test for OFold Block-Sparse TriAttn policy (ofold_spatt.h).
// Build & run (all switch states):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_OFOLD_SPATT=0 af3/test_ofold_spatt.cpp -o /tmp/test_ofold_spatt_off && /tmp/test_ofold_spatt_off
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_OFOLD_SPATT=1 af3/test_ofold_spatt.cpp -o /tmp/test_ofold_spatt_on && /tmp/test_ofold_spatt_on
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_OFOLD_SPATT=1 -DLF_OFOLD_SPATT_ENV=1 af3/test_ofold_spatt.cpp -o /tmp/test_ofold_spatt_env && /tmp/test_ofold_spatt_env
#undef NDEBUG
#include "src/ofold_spatt.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ofo::spatt;

static void testDefaultMacroAndConstants() {
#if LF_OFOLD_SPATT == 0
  assert(runtimeOptOut());
  assert(!traceEnabled());
  assert(runtimeMinTOverride() == 0);
#endif
  static_assert(LF_OFOLD_SPATT == 0 || LF_OFOLD_SPATT == 1, "LF_OFOLD_SPATT must be 0 or 1");
  static_assert(DEFAULT_MIN_T_HOPPER == 577, "Hopper default min T");
  static_assert(DEFAULT_MIN_T_AMPERE == 600, "Ampere default min T");
  static_assert(HARD_MIN_T_HOPPER == 577, "Hopper hard min T");
  static_assert(HARD_MIN_T_AMPERE == 193, "Ampere hard min T");
  static_assert(MAX_T == 4096, "64-tile max T");
  static_assert(SKIP_BLOCKS == 2, "blocks 0..1 dense");
  static_assert(MIN_CHUNK_ROWS == 64, "chunk tail floor");
  static_assert(QUANTUM_HOPPER == 4, "Hopper rg4 alignment");
  static_assert(QUANTUM_AMPERE == 8, "Ampere WIDE_RB alignment");
  assert(chunkQuantum(Backend::HopperSeer16) == 4);
  assert(chunkQuantum(Backend::AmpereWide80) == 8);
  assert(chunkQuantum(Backend::None) == 1);
}

static void testBackendSelection() {
  assert(selectBackend(90, true, false) == Backend::HopperSeer16);
  assert(selectBackend(90, true, true) == Backend::HopperSeer16);
  assert(selectBackend(90, false, true) == Backend::None);
  assert(selectBackend(80, false, true) == Backend::AmpereWide80);
  assert(selectBackend(86, false, true) == Backend::AmpereWide80);
  assert(selectBackend(80, true, false) == Backend::None);
  assert(selectBackend(89, true, true) == Backend::None);
  assert(selectBackend(100, true, true) == Backend::None);
  assert(selectBackend(120, true, true) == Backend::None);
  assert(selectBackend(75, true, true) == Backend::None);
}

static void testJobEligibilityAndMinT() {
  // Hopper default minT = 577
  assert(!isJobEligible(Backend::HopperSeer16, 261, true, false, true, false, false, 4));
  assert(!isJobEligible(Backend::HopperSeer16, 512, true, false, true, false, false, 4));
  assert(!isJobEligible(Backend::HopperSeer16, 576, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::HopperSeer16, 577, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::HopperSeer16, 600, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::HopperSeer16, 1000, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::HopperSeer16, 1400, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::HopperSeer16, 4096, true, false, true, false, false, 4));
  assert(!isJobEligible(Backend::HopperSeer16, 4097, true, false, true, false, false, 4));

  // Hopper minT override cannot undercut hard floor 577 (streamRows16_4x4K fl16QwgMinN)
  assert(effectiveMinT(Backend::HopperSeer16, 0) == 577);
  assert(effectiveMinT(Backend::HopperSeer16, 261) == 577);
  assert(effectiveMinT(Backend::HopperSeer16, 700) == 700);
  assert(!isJobEligible(Backend::HopperSeer16, 261, true, false, true, false, false, 4, 261));
  assert(!isJobEligible(Backend::HopperSeer16, 650, true, false, true, false, false, 4, 700));
  assert(isJobEligible(Backend::HopperSeer16, 700, true, false, true, false, false, 4, 700));

  // Ampere default minT = 600, override clamped to hard floor 193
  assert(!isJobEligible(Backend::AmpereWide80, 261, true, false, true, false, false, 4));
  assert(!isJobEligible(Backend::AmpereWide80, 599, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::AmpereWide80, 600, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::AmpereWide80, 1000, true, false, true, false, false, 4));
  assert(isJobEligible(Backend::AmpereWide80, 1400, true, false, true, false, false, 4));
  assert(effectiveMinT(Backend::AmpereWide80, 100) == 193);
  assert(effectiveMinT(Backend::AmpereWide80, 261) == 261);
  assert(isJobEligible(Backend::AmpereWide80, 261, true, false, true, false, false, 4, 261));

  // Strict safety gates
  assert(!isJobEligible(Backend::HopperSeer16, 1000, false, false, true, false, false, 4));  // masked token
  assert(!isJobEligible(Backend::HopperSeer16, 1000, true, true, true, false, false, 4));    // --f32 exact
  assert(!isJobEligible(Backend::HopperSeer16, 1000, true, false, false, false, false, 4));  // no --approx=2 --spatt
  assert(!isJobEligible(Backend::HopperSeer16, 1000, true, false, true, true, false, 4));    // OFOLD_SPATT=0 opt-out
  assert(!isJobEligible(Backend::HopperSeer16, 1000, true, false, true, false, true, 4));    // ovfDisabled
  assert(!isJobEligible(Backend::HopperSeer16, 1000, true, false, true, false, false, 1));   // single pass -> dense
  assert(!isJobEligible(Backend::None, 1000, true, false, true, false, false, 4));           // no backend
}

static void testStackBlockAndPassPolicy() {
  // Pairformer-only: template, MSA, and confidence stacks ALWAYS dense
  assert(isPairformerStack("pairformer_stack/"));
  assert(!isPairformerStack("confidence_pairformer_stack/"));
  assert(!isPairformerStack("template_embedder/pairformer_stack/"));
  assert(!isPairformerStack("msa_trunk/blocks/"));
  assert(!isPairformerStack(nullptr));
  assert(!isPairformerStack(""));

  // skipB = 2: blocks 0, 1 dense; 2..31 sparse
  assert(!isBlockSparseEligible("pairformer_stack/", 0));
  assert(!isBlockSparseEligible("pairformer_stack/", 1));
  for (int b = 2; b < 32; ++b) {
    assert(isBlockSparseEligible("pairformer_stack/", b));
    assert(!isBlockSparseEligible("confidence_pairformer_stack/", b));
  }

  // Final pass ALWAYS dense
  assert(!isPassSparseEligible(0, 1));
  assert(isPassSparseEligible(0, 2));
  assert(!isPassSparseEligible(1, 2));
  assert(isPassSparseEligible(0, 4));
  assert(isPassSparseEligible(1, 4));
  assert(isPassSparseEligible(2, 4));
  assert(!isPassSparseEligible(3, 4));
  assert(!isPassSparseEligible(-1, 4));
  assert(!isPassSparseEligible(4, 4));
  for (int p = 0; p < 9; ++p) assert(isPassSparseEligible(p, 10));
  assert(!isPassSparseEligible(9, 10));
}

static void testChunkAlignmentAndTailFallback() {
  const int lengths[] = {577, 600, 601, 641, 768, 1000, 1025, 1400, 1536, 2000, 2688};
  const Backend backends[] = {Backend::HopperSeer16, Backend::AmpereWide80};

  for (Backend b : backends) {
    const int q = chunkQuantum(b);
    for (int T : lengths) {
      const int maxR = maxChunkRowsBound(T);
      const int step = alignChunkStep(T, maxR, q);
      assert(step > 0 && step <= maxR && step <= T);
      if (maxR >= MIN_CHUNK_ROWS && maxR < T) {
        assert(step % q == 0);
      }
      int covered = 0;
      for (int b0 = 0; b0 < T; b0 += step) {
        const int nb = std::min(step, T - b0);
        covered += nb;
        const bool ok = isChunkEligible(b, T, b0, nb);
        if (nb >= MIN_CHUNK_ROWS) {
          assert(ok);
          assert(b0 % q == 0);
          assert((nb % q == 0) || (b0 + nb == T));
        } else {
          // Any tail < 64 cleanly fails eligibility and falls back to dense ofoldFlash80
          assert(!ok);
        }
      }
      assert(covered == T);
    }
  }

  // Verify T=600, 1000, 1400 have 0 dense tail fallbacks on both Hopper and Ampere
  for (Backend b : backends) {
    const int q = chunkQuantum(b);
    for (int T : {600, 1000, 1400}) {
      const int step = alignChunkStep(T, maxChunkRowsBound(T), q);
      for (int b0 = 0; b0 < T; b0 += step) {
        const int nb = std::min(step, T - b0);
        assert(isChunkEligible(b, T, b0, nb));
      }
    }
  }

  // Explicit unaligned / short tail rejections
  assert(!isChunkEligible(Backend::HopperSeer16, 1000, 2, 128));    // b0 % 4 != 0
  assert(!isChunkEligible(Backend::AmpereWide80, 1000, 4, 128));    // b0 % 8 != 0
  assert(!isChunkEligible(Backend::HopperSeer16, 1000, 0, 63));     // nb < 64
  assert(!isChunkEligible(Backend::AmpereWide80, 1000, 960, 40));   // tail nb < 64
  assert(!isChunkEligible(Backend::HopperSeer16, 1000, 0, 66));     // non-final nb % 4 != 0
  assert(isChunkEligible(Backend::HopperSeer16, 1002, 936, 66));    // final slice >= 64, b0 % 4 == 0
  assert(!isChunkEligible(Backend::AmpereWide80, 1000, 0, 68));     // non-final nb % 8 != 0
  assert(isChunkEligible(Backend::AmpereWide80, 1004, 936, 68));    // final slice >= 64, b0 % 8 == 0
}

static void testGraphKeySeparation() {
  int dummyA = 0, dummyB = 0;
  GraphKeyFields sparsePass{true, true, (int)Backend::HopperSeer16, &dummyA, &dummyB};
  GraphKeyFields denseFinalPass{false, true, 0, nullptr, nullptr};
  GraphKeyFields maskedTokens{true, false, (int)Backend::HopperSeer16, &dummyA, &dummyB};
  GraphKeyFields amperePass{true, true, (int)Backend::AmpereWide80, &dummyA, &dummyB};
  GraphKeyFields movedScratch{true, true, (int)Backend::HopperSeer16, &dummyB, &dummyB};

  assert(sparsePass == sparsePass);
  assert(sparsePass != denseFinalPass);
  assert(sparsePass != maskedTokens);
  assert(sparsePass != amperePass);
  assert(sparsePass != movedScratch);
}

static void testMultiChainFloor() {
  // Single long chain (T = 640): every tile is full & unmixed -> floor mask = 0
  {
    std::vector<int> ch(640, 0);
    assert(computeChainFloorMask(ch.data(), (int)ch.size()) == 0ull);
  }
  // Long chain A (tokens 0..599) + short ligand chain B (tokens 600..615):
  // Chain B lies inside tile 9 (tokens 576..639) with no full 64-token tile -> pin bit 9
  {
    std::vector<int> ch(616, 0);
    for (int i = 600; i < 616; ++i) ch[i] = 1;
    assert(computeChainFloorMask(ch.data(), (int)ch.size()) == (1ull << 9));
  }
  // Short chain straddling tile boundary (tokens 56..71 spans tiles 0 and 1): both tiles pinned
  {
    std::vector<int> ch(640, 0);
    for (int i = 56; i < 72; ++i) ch[i] = 7;
    assert(computeChainFloorMask(ch.data(), (int)ch.size()) == ((1ull << 0) | (1ull << 1)));
  }
  // Two chains, each with a full unmixed tile: chain 0 has tiles 0..1 (128 tok), chain 1 has tiles 2..3 (128 tok)
  {
    std::vector<int> ch(256, 0);
    for (int i = 128; i < 256; ++i) ch[i] = 1;
    assert(computeChainFloorMask(ch.data(), (int)ch.size()) == 0ull);
  }
  // T = 4096 boundary: short chain at the very end (tokens 4090..4095 -> tile 63, bit 63 safe!)
  {
    std::vector<int> ch(4096, 0);
    for (int i = 4090; i < 4096; ++i) ch[i] = 2;
    assert(computeChainFloorMask(ch.data(), (int)ch.size()) == (1ull << 63));
  }
  // Null / out-of-range guards
  assert(computeChainFloorMask(nullptr, 640) == 0ull);
  assert(computeChainFloorMask(nullptr, 0) == 0ull);
}

static void testVScaleAndSizing() {
  for (int T : {577, 600, 1000, 1400, 2048}) {
    assert(hopperVScale(T) == 1.0f / 32.0f);
    assert(hopperOutScale(T) == 32.0f);
    assert(hopperVScale(T) * hopperOutScale(T) == 1.0f);
  }
  for (int T : {2049, 3000, 4096}) {
    assert(hopperVScale(T) == 1.0f / 64.0f);
    assert(hopperOutScale(T) == 64.0f);
    assert(hopperVScale(T) * hopperOutScale(T) == 1.0f);
  }

  // Hopper scratch layout: 256B aligned, non-overlapping, exact bMax=64KiB & spBuf64<=2.1MiB
  assert(hopperBMaxBytes(4) == 65536u);
  for (int T : {577, 600, 1000, 1400, 4096}) {
    const HopperLayout hl = hopperLayout(T, 4);
    assert(hl.offOvf == 0u);
    assert((hl.offBMax & 255u) == 0u && hl.offBMax >= sizeof(unsigned));
    assert((hl.offSpBuf & 255u) == 0u && hl.offSpBuf >= hl.offBMax + hopperBMaxBytes(4));
    assert((hl.totalBytes & 255u) == 0u && hl.totalBytes >= hl.offSpBuf + hopperSpBufBytes(T, 4));
    assert(hl.totalBytes <= (size_t)3 << 20);  // compact <= 3 MiB even at T=4096!
  }

  // Ampere scratch layout: 256B aligned, non-overlapping, reasonable footprint
  for (int T : {600, 1000, 1400, 2048}) {
    const int maxR = maxChunkRowsBound(T);
    const size_t mb = ampereWideMetaBytesEstimate(T, maxR, 4, 16);
    assert(mb > 0u);
    const AmpereLayout al = ampereLayout(mb);
    assert(al.offOvf == 0u);
    assert((al.offMeta & 255u) == 0u && al.offMeta >= sizeof(unsigned));
    assert((al.totalBytes & 255u) == 0u && al.totalBytes >= al.offMeta + mb);
    assert(al.totalBytes <= (size_t)16 << 20);
  }
}

static void testEnvSwitchesAndLatch() {
  auto checkBool = [](const char* raw, bool defVal, bool expVal, bool expInv) {
    bool inv = false;
    assert(parseEnvBool(raw, defVal, &inv) == expVal);
    assert(inv == expInv);
  };
  checkBool(nullptr, true, true, false);
  checkBool(nullptr, false, false, false);
  checkBool("0", true, false, false);
  checkBool("00", true, false, false);
  checkBool(" 0", true, false, false);
  checkBool("0 ", true, false, false);
  checkBool("-0", true, false, false);
  checkBool("false", true, false, false);
  checkBool("FALSE", true, false, false);
  checkBool(" off ", true, false, false);
  checkBool("no", true, false, false);
  checkBool("disable", true, false, false);
  checkBool("1", false, true, false);
  checkBool(" 1 ", false, true, false);
  checkBool("true", false, true, false);
  checkBool("on", false, true, false);
  checkBool("yes", false, true, false);
  checkBool("", true, false, true);
  checkBool("   ", true, false, true);
  checkBool("0x0", true, false, true);
  checkBool("1foo", true, false, true);
  checkBool("abc", true, false, true);

  auto checkMinT = [](const char* raw, int expVal, bool expInv) {
    bool inv = false;
    assert(parseEnvMinT(raw, &inv) == expVal);
    assert(inv == expInv);
  };
  checkMinT(nullptr, 0, false);
  checkMinT("600", 600, false);
  checkMinT(" 1024 ", 1024, false);
  checkMinT("4096", 4096, false);
  checkMinT("4097", 0, true);
  checkMinT("0", 0, true);
  checkMinT("-10", 0, true);
  checkMinT("", 0, true);
  checkMinT("600x", 0, true);

  // Verify stderr warning fires on malformed values and stays silent on valid values.
  auto checkReadWarn = [](const char* val, bool expVal, bool expWarn) {
    if (val) setenv("OFOLD_SPATT", val, 1);
    else unsetenv("OFOLD_SPATT");
    FILE* tmp = std::tmpfile();
    assert(tmp != nullptr);
    const bool got = readEnvBool("OFOLD_SPATT", true, tmp);
    std::rewind(tmp);
    char buf[256]{};
    const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
    std::fclose(tmp);
    assert(got == expVal);
    if (expWarn) {
      assert(nRead > 0 && std::strstr(buf, "failing closed") != nullptr);
    } else {
      assert(nRead == 0);
    }
  };
  checkReadWarn(nullptr, true, false);
  checkReadWarn("0 ", false, false);
  checkReadWarn("false", false, false);
  checkReadWarn("0x0", false, true);
  checkReadWarn("", false, true);
  unsetenv("OFOLD_SPATT");

#if LF_OFOLD_SPATT == 1
  unsetenv("OFOLD_SPATT");
  unsetenv("OFOLD_SPATT_TRACE");
  unsetenv("OFOLD_SPATT_MIN_T");
  assert(!runtimeOptOut());
  assert(!traceEnabled());
  assert(runtimeMinTOverride() == 0);
  // Process-once latch: subsequent setenv does not alter latched runtime flags.
  setenv("OFOLD_SPATT", "0", 1);
  setenv("OFOLD_SPATT_TRACE", "1", 1);
  setenv("OFOLD_SPATT_MIN_T", "900", 1);
  assert(!runtimeOptOut());
  assert(!traceEnabled());
  assert(runtimeMinTOverride() == 0);
  unsetenv("OFOLD_SPATT");
  unsetenv("OFOLD_SPATT_TRACE");
  unsetenv("OFOLD_SPATT_MIN_T");
#endif
}

int main() {
  testDefaultMacroAndConstants();
  testEnvSwitchesAndLatch();
  testBackendSelection();
  testJobEligibilityAndMinT();
  testStackBlockAndPassPolicy();
  testChunkAlignmentAndTailFallback();
  testGraphKeySeparation();
  testMultiChainFloor();
  testVScaleAndSizing();
  std::printf("PASS: test_ofold_spatt (LF_OFOLD_SPATT=%d, ENV=%d, mode=%s)\n",
              LF_OFOLD_SPATT, LF_OFOLD_SPATT_ENV,
              LF_OFOLD_SPATT ? "opt-in-ON" : "default-OFF");
  return 0;
}

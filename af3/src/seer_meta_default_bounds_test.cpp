// Pure-CPU regression test for default-branch (#else: LF_AF2_MSA16_SP=0, LF_FL64_SEER_H8=0)
// bounds and signed integer overflow guards in af3/src/seer_meta.cuh.
//
// Build & run on pure CPU (no CUDA toolkit or external stubs required):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iaf3/src af3/src/seer_meta_default_bounds_test.cpp -o /tmp/seer_meta_default_bounds_test && /tmp/seer_meta_default_bounds_test
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -Iaf3/src af3/src/seer_meta_default_bounds_test.cpp -o /tmp/seer_meta_default_bounds_test_asan && /tmp/seer_meta_default_bounds_test_asan

#ifndef LF_SEER_META_HOST_TEST
#define LF_SEER_META_HOST_TEST 1
#endif
#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL_SP_PASSES
#define LF_FL_SP_PASSES 1
#endif
#ifndef LF_AF2_MSA16_SP
#define LF_AF2_MSA16_SP 0
#endif
#ifndef LF_FL16_SEER_WIDE
#define LF_FL16_SEER_WIDE 1
#endif
#ifndef LF_FL64_SEER_H8
#define LF_FL64_SEER_H8 0
#endif
#ifndef LF_FL64_SEER8
#define LF_FL64_SEER8 1
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>

#ifndef __CUDACC__
struct SeerHostTestHalf {
  uint16_t bits;
};
using half = SeerHostTestHalf;
using cudaStream_t = void*;
using cudaError_t = int;
inline constexpr cudaError_t cudaSuccess = 0;
#endif

#include "seer_meta.cuh"

static_assert(LF_AF2_MSA16_SP_ON == 0, "must exercise default LF_AF2_MSA16_SP_ON == 0 branch");
static_assert(LF_FL64_SEER_H8 == 0, "must exercise default LF_FL64_SEER_H8 == 0 branch");

namespace seer {

struct TuCounts {
  int wide16 = 0;
  int d64Mean = 0;
  int d64Pack8 = 0;
  int lastN = 0;
  int lastRows = 0;
  int lastChunkRow0 = 0;
};

inline TuCounts gTu{};

void launchWide16MeanSelectorTU(const half*, const half*, int n, int rows, int chunkRow0,
                                int, int, int, uint64_t,
                                bool, float, float*, uint32_t*, cudaStream_t) {
  ++gTu.wide16;
  gTu.lastN = n;
  gTu.lastRows = rows;
  gTu.lastChunkRow0 = chunkRow0;
}

void launchD64MeanSelectorTU(const half*, const half*, int n, int rows, int chunkRow0,
                             int, int, int, uint64_t,
                             bool, float, float*, uint32_t*, cudaStream_t) {
  ++gTu.d64Mean;
  gTu.lastN = n;
  gTu.lastRows = rows;
  gTu.lastChunkRow0 = chunkRow0;
}

void launchD64Pack8JointSelectorTU(const uint8_t*, const uint8_t*, const half*,
                                   int n, int, int, uint64_t,
                                   float, float*, uint32_t*, cudaStream_t) {
  ++gTu.d64Pack8;
  gTu.lastN = n;
}

}  // namespace seer

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL seer_meta_default_bounds_test: %s\n", msg);
    ++gFails;
  }
}

}  // namespace

int main() {
  constexpr int kIntMax = std::numeric_limits<int>::max();
  constexpr int kIntMin = std::numeric_limits<int>::min();

  half qkvgBuf[16]{};
  half biasBuf[16]{};
  uint8_t q8Buf[16]{};
  uint8_t kvPackBuf[16]{};
  float bMaxBuf[16]{};
  uint32_t spBuf[32]{};
  cudaStream_t stream = nullptr;

  // --- 1. launchWide16MeanSelector (default LF_AF2_MSA16_SP_ON == 0) ---
  {
    auto resetWide = [&](bool biasReady = true, int maxRg4 = 256, int maxH = 8) {
      auto& m = seer::metaDev16Wide();
      m = seer::MetaBuf16Wide{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = maxRg4;
      m.maxH = maxH;
      m.biasReady = biasReady;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow bypass: chunkRow0 = INT_MAX, rows = 1 wraps chunkRow0 + rows to INT_MIN <= n!
    resetWide(true);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1, kIntMax, 1024, 8, false, 1.f, stream),
          "wide16 rejects chunkRow0 == INT_MAX, rows == 1 (signed sum overflow)");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 64, 961, 1024, 8, false, 1.f, stream),
          "wide16 rejects chunkRow0 == n - rows + 1");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 64, -1, 1024, 8, false, 1.f, stream),
          "wide16 rejects chunkRow0 < 0");
    check(seer::gTu.wide16 == 0, "wide16 did not call TU on chunkRow0 overflow/OOB");

    // Signed overflow in (rows + 3) / 4 before validation.
    resetWide(true);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows == INT_MAX without (rows + 3) signed overflow");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax - 2, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows == INT_MAX - 2 without (rows + 3) signed overflow");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1025, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows > n");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 0, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows == 0");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 0, 4, 0, 1024, 8, false, 1.f, stream, 0),
          "wide16 rejects n == 0 even when minN == 0");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, -100, 4, 0, 1024, 8, false, 1.f, stream, -200),
          "wide16 rejects negative n even when minN <= 0");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, kIntMin, 4, 0, 1024, 8, false, 1.f, stream, kIntMin),
          "wide16 rejects n == INT_MIN");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, seer::MAX_N16 + 1, 4, 0, seer::MAX_N16 + 1, 8, false, 1.f, stream),
          "wide16 rejects n == MAX_N16 + 1");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 192, 4, 0, 192, 8, false, 1.f, stream, 1),
          "wide16 rejects tiles < 4 (n == 192)");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 960, 4, 0, 960, 8, false, 1.f, stream),
          "wide16 rejects n < minN (960 < 961)");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1023, 8, false, 1.f, stream),
          "wide16 rejects stride < n");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "wide16 rejects heads <= 4");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, seer::MAX_H + 1, false, 1.f, stream),
          "wide16 rejects heads > MAX_H");
    check(!seer::launchWide16MeanSelector(nullptr, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects null qkvg");
    check(!seer::launchWide16MeanSelector(qkvgBuf, nullptr, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects null bias");
    check(seer::gTu.wide16 == 0, "wide16 zero TU calls across all invalid arg cases");

    // Metadata capacity bounds: maxRg4 and maxH out-of-range guards.
    resetWide(true, 0, 8);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects m.maxRg4 < 1");
    resetWide(true, seer::MAX_RG4_16 + 1, 8);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects m.maxRg4 > MAX_RG4_16");
    resetWide(true, 255, 8);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1024, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rg4 > m.maxRg4");
    resetWide(true, 256, 4);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 5, false, 1.f, stream),
          "wide16 rejects m.maxH <= 4");
    resetWide(true, 256, seer::MAX_H + 1);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects m.maxH > MAX_H");
    resetWide(true, 256, 6);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects heads > m.maxH");
    check(seer::gTu.wide16 == 0, "wide16 zero TU calls across all invalid meta cases");

    // Valid whole, boundary, and tail-chunk launches still pass.
    resetWide(false, seer::MAX_RG4_16, seer::MAX_H);
    check(seer::launchWide16MeanSelector(qkvgBuf, biasBuf, seer::MAX_N16, seer::MAX_N16, 0, seer::MAX_N16, seer::MAX_H, false, 1.f, stream),
          "wide16 accepts valid MAX_N16 / MAX_H boundary launch");
    check(seer::gTu.wide16 == 1 && seer::gTu.lastN == seer::MAX_N16 && seer::gTu.lastRows == seer::MAX_N16,
          "wide16 MAX_N16 launch forwarded exact args");

    resetWide(false, 256, 8);
    check(seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 193, 193, 0, 193, 8, false, 1.f, stream, 1),
          "wide16 accepts tiles == 4 boundary (n == 193)");
    check(seer::gTu.wide16 == 1 && seer::gTu.lastN == 193,
          "wide16 tiles == 4 launch forwarded exact n");

    resetWide(true);
    check(seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 64, 960, 1024, 8, false, 1.f, stream),
          "wide16 accepts valid tail-chunk launch");
    check(seer::gTu.wide16 == 1 && seer::gTu.lastRows == 64 && seer::gTu.lastChunkRow0 == 960,
          "wide16 tail-chunk launch forwarded exact args");
  }

  // --- 2. launchD64MeanSelector (default LF_FL64_SEER_H8 == 0) ---
  {
    auto resetD64 = [&](bool biasReady = true, int maxRg4 = 256) {
      auto& m = seer::metaDevD64();
      m = seer::MetaBufD64{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = maxRg4;
      m.biasReady = biasReady;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow bypass: chunkRow0 = INT_MAX, rows = 1 wraps chunkRow0 + rows to INT_MIN <= n!
    resetD64(true);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1, kIntMax, 1024, 4, false, 1.f, stream),
          "d64Mean rejects chunkRow0 == INT_MAX, rows == 1 (signed sum overflow)");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 64, 961, 1024, 4, false, 1.f, stream),
          "d64Mean rejects chunkRow0 == n - rows + 1");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 64, -1, 1024, 4, false, 1.f, stream),
          "d64Mean rejects chunkRow0 < 0");
    check(seer::gTu.d64Mean == 0, "d64Mean did not call TU on chunkRow0 overflow/OOB");

    // Signed overflow in (rows + 3) / 4 before validation.
    resetD64(true);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows == INT_MAX without (rows + 3) signed overflow");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax - 2, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows == INT_MAX - 2 without (rows + 3) signed overflow");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1025, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows > n");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 0, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows == 0");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 0, 4, 0, 1024, 4, false, 1.f, stream, 0),
          "d64Mean rejects n == 0 even when minN == 0");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, -100, 4, 0, 1024, 4, false, 1.f, stream, -200),
          "d64Mean rejects negative n even when minN <= 0");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, seer::MAX_N16 + 1, 4, 0, seer::MAX_N16 + 1, 4, false, 1.f, stream),
          "d64Mean rejects n == MAX_N16 + 1");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 192, 4, 0, 192, 4, false, 1.f, stream, 1),
          "d64Mean rejects tiles < 4 (n == 192)");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 960, 4, 0, 960, 4, false, 1.f, stream),
          "d64Mean rejects n < minN (960 < 961)");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1023, 4, false, 1.f, stream),
          "d64Mean rejects stride < n");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "d64Mean rejects heads != 4");
    check(!seer::launchD64MeanSelector(nullptr, biasBuf, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects null qkvg");
    check(!seer::launchD64MeanSelector(qkvgBuf, nullptr, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects null bias");
    check(seer::gTu.d64Mean == 0, "d64Mean zero TU calls across all invalid arg cases");

    // Metadata capacity bounds: maxRg4 out-of-range guards.
    resetD64(true, 0);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects m.maxRg4 < 1");
    resetD64(true, seer::MAX_RG4_16 + 1);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects m.maxRg4 > MAX_RG4_16");
    resetD64(true, 255);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1024, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rg4 > m.maxRg4");
    check(seer::gTu.d64Mean == 0, "d64Mean zero TU calls across all invalid meta cases");

    // Valid whole, boundary, and tail-chunk launches still pass.
    resetD64(false, seer::MAX_RG4_16);
    check(seer::launchD64MeanSelector(qkvgBuf, biasBuf, seer::MAX_N16, seer::MAX_N16, 0, seer::MAX_N16, 4, false, 1.f, stream),
          "d64Mean accepts valid MAX_N16 boundary launch");
    check(seer::gTu.d64Mean == 1 && seer::gTu.lastN == seer::MAX_N16 && seer::gTu.lastRows == seer::MAX_N16,
          "d64Mean MAX_N16 launch forwarded exact args");

    resetD64(false, 256);
    check(seer::launchD64MeanSelector(qkvgBuf, biasBuf, 193, 193, 0, 193, 4, false, 1.f, stream, 1),
          "d64Mean accepts tiles == 4 boundary (n == 193)");
    check(seer::gTu.d64Mean == 1 && seer::gTu.lastN == 193,
          "d64Mean tiles == 4 launch forwarded exact n");

    resetD64(true);
    check(seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 64, 960, 1024, 4, false, 1.f, stream),
          "d64Mean accepts valid tail-chunk launch");
    check(seer::gTu.d64Mean == 1 && seer::gTu.lastRows == 64 && seer::gTu.lastChunkRow0 == 960,
          "d64Mean tail-chunk launch forwarded exact args");
  }

  // --- 3. launchD64Pack8JointSelector (default LF_FL64_SEER_H8 == 0) ---
  {
    auto resetP8 = [&](int maxRg4 = 256) {
      auto& m = seer::metaDevD64();
      m = seer::MetaBufD64{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = maxRg4;
      m.biasReady = true;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow in (n + 3) / 4 before n > MAX_N16 check.
    resetP8();
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, kIntMax, kIntMax, 4, 1.f, stream),
          "d64Pack8 rejects n == INT_MAX without (n + 3) signed overflow");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, kIntMax - 2, kIntMax - 2, 4, 1.f, stream),
          "d64Pack8 rejects n == INT_MAX - 2 without (n + 3) signed overflow");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 0, 1024, 4, 1.f, stream, 0),
          "d64Pack8 rejects n == 0 even when minN == 0");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, -100, 1024, 4, 1.f, stream, -200),
          "d64Pack8 rejects negative n even when minN <= 0");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, seer::MAX_N16 + 1, seer::MAX_N16 + 1, 4, 1.f, stream),
          "d64Pack8 rejects n == MAX_N16 + 1");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 192, 192, 4, 1.f, stream, 1),
          "d64Pack8 rejects tiles < 4 (n == 192)");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 960, 960, 4, 1.f, stream),
          "d64Pack8 rejects n < minN (960 < 961)");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1023, 4, 1.f, stream),
          "d64Pack8 rejects stride < n");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1024, 8, 1.f, stream),
          "d64Pack8 rejects heads != 4");
    check(!seer::launchD64Pack8JointSelector(nullptr, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null q8");
    check(!seer::launchD64Pack8JointSelector(q8Buf, nullptr, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null kvPack");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, nullptr, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null bias");
    check(seer::gTu.d64Pack8 == 0, "d64Pack8 zero TU calls across all invalid arg cases");

    // Metadata capacity bounds: maxRg4 out-of-range guards.
    resetP8(0);
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects m.maxRg4 < 1");
    resetP8(seer::MAX_RG4_16 + 1);
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects m.maxRg4 > MAX_RG4_16");
    resetP8(255);
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects rg4 > m.maxRg4");
    check(seer::gTu.d64Pack8 == 0, "d64Pack8 zero TU calls across all invalid meta cases");

    // Valid boundary and normal calls succeed.
    resetP8(seer::MAX_RG4_16);
    check(seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, seer::MAX_N16, seer::MAX_N16, 4, 1.f, stream),
          "d64Pack8 accepts valid MAX_N16 boundary launch");
    check(seer::gTu.d64Pack8 == 1 && seer::gTu.lastN == seer::MAX_N16,
          "d64Pack8 MAX_N16 launch forwarded exact n");

    resetP8(256);
    check(seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 193, 193, 4, 1.f, stream, 1),
          "d64Pack8 accepts tiles == 4 boundary (n == 193)");
    check(seer::gTu.d64Pack8 == 1 && seer::gTu.lastN == 193,
          "d64Pack8 tiles == 4 launch forwarded exact n");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", gFails);
    return 1;
  }
  std::puts("PASS seer_meta_default_bounds_test");
  return 0;
}

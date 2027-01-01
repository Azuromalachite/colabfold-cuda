// Pure-CPU regression test for default-branch (#else: LF_AF2_MSA16_SP=0, LF_FL64_SEER_H8=0)
// bounds and signed integer overflow guards in af3/src/seer_meta.cuh.
//
// Build & run on pure CPU (with a minimal CUDA stub dir providing cuda.h / cuda_fp16.h / cuda_fp8.h):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I<cuda_stub_dir> -Iaf3/src af3/src/seer_meta_default_bounds_test.cpp -o /tmp/seer_meta_default_bounds_test && /tmp/seer_meta_default_bounds_test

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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#endif
#include "seer_meta.cuh"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>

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
    auto resetWide = [&](bool biasReady = true) {
      auto& m = seer::metaDev16Wide();
      m = seer::MetaBuf16Wide{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = 256;
      m.maxH = 8;
      m.biasReady = biasReady;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow bypass: chunkRow0 = INT_MAX, rows = 1 wraps chunkRow0 + rows to INT_MIN <= n!
    resetWide(true);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1, kIntMax, 1024, 8, false, 1.f, stream),
          "wide16 rejects chunkRow0 == INT_MAX, rows == 1 (signed sum overflow)");
    check(seer::gTu.wide16 == 0, "wide16 did not call TU on chunkRow0 overflow");

    // Signed overflow in (rows + 3) / 4 before validation.
    resetWide(true);
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows == INT_MAX without (rows + 3) signed overflow");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax - 2, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows == INT_MAX - 2 without (rows + 3) signed overflow");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1025, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects rows > n");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, -100, 4, 0, 1024, 8, false, 1.f, stream, -200),
          "wide16 rejects negative n even when minN <= 0");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, kIntMin, 4, 0, 1024, 8, false, 1.f, stream, kIntMin),
          "wide16 rejects n == INT_MIN");
    check(!seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1023, 8, false, 1.f, stream),
          "wide16 rejects stride < n");
    check(!seer::launchWide16MeanSelector(nullptr, biasBuf, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects null qkvg");
    check(!seer::launchWide16MeanSelector(qkvgBuf, nullptr, 1024, 4, 0, 1024, 8, false, 1.f, stream),
          "wide16 rejects null bias");
    check(seer::gTu.wide16 == 0, "wide16 zero TU calls across all invalid cases");

    // Valid whole and tail-chunk launches still pass.
    resetWide(false);
    check(seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 1024, 0, 1024, 8, false, 1.f, stream),
          "wide16 accepts valid whole launch");
    check(seer::gTu.wide16 == 1 && seer::gTu.lastN == 1024 && seer::gTu.lastRows == 1024 && seer::gTu.lastChunkRow0 == 0,
          "wide16 whole launch forwarded exact args");

    resetWide(true);
    check(seer::launchWide16MeanSelector(qkvgBuf, biasBuf, 1024, 64, 960, 1024, 8, false, 1.f, stream),
          "wide16 accepts valid tail-chunk launch");
    check(seer::gTu.wide16 == 1 && seer::gTu.lastRows == 64 && seer::gTu.lastChunkRow0 == 960,
          "wide16 tail-chunk launch forwarded exact args");
  }

  // --- 2. launchD64MeanSelector (default LF_FL64_SEER_H8 == 0) ---
  {
    auto resetD64 = [&](bool biasReady = true) {
      auto& m = seer::metaDevD64();
      m = seer::MetaBufD64{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = 256;
      m.biasReady = biasReady;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow bypass: chunkRow0 = INT_MAX, rows = 1 wraps chunkRow0 + rows to INT_MIN <= n!
    resetD64(true);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1, kIntMax, 1024, 4, false, 1.f, stream),
          "d64Mean rejects chunkRow0 == INT_MAX, rows == 1 (signed sum overflow)");
    check(seer::gTu.d64Mean == 0, "d64Mean did not call TU on chunkRow0 overflow");

    // Signed overflow in (rows + 3) / 4 before validation.
    resetD64(true);
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows == INT_MAX without (rows + 3) signed overflow");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, kIntMax - 2, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows == INT_MAX - 2 without (rows + 3) signed overflow");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1025, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects rows > n");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, -100, 4, 0, 1024, 4, false, 1.f, stream, -200),
          "d64Mean rejects negative n even when minN <= 0");
    check(!seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 4, 0, 1023, 4, false, 1.f, stream),
          "d64Mean rejects stride < n");
    check(!seer::launchD64MeanSelector(nullptr, biasBuf, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects null qkvg");
    check(!seer::launchD64MeanSelector(qkvgBuf, nullptr, 1024, 4, 0, 1024, 4, false, 1.f, stream),
          "d64Mean rejects null bias");
    check(seer::gTu.d64Mean == 0, "d64Mean zero TU calls across all invalid cases");

    // Valid whole and tail-chunk launches still pass.
    resetD64(false);
    check(seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 1024, 0, 1024, 4, false, 1.f, stream),
          "d64Mean accepts valid whole launch");
    check(seer::gTu.d64Mean == 1 && seer::gTu.lastN == 1024 && seer::gTu.lastRows == 1024,
          "d64Mean whole launch forwarded exact args");

    resetD64(true);
    check(seer::launchD64MeanSelector(qkvgBuf, biasBuf, 1024, 64, 960, 1024, 4, false, 1.f, stream),
          "d64Mean accepts valid tail-chunk launch");
    check(seer::gTu.d64Mean == 1 && seer::gTu.lastRows == 64 && seer::gTu.lastChunkRow0 == 960,
          "d64Mean tail-chunk launch forwarded exact args");
  }

  // --- 3. launchD64Pack8JointSelector (default LF_FL64_SEER_H8 == 0) ---
  {
    auto resetP8 = [&]() {
      auto& m = seer::metaDevD64();
      m = seer::MetaBufD64{};
      m.bMax = bMaxBuf;
      m.spBuf64 = spBuf;
      m.maxRg4 = 256;
      m.biasReady = true;
      seer::gTu = seer::TuCounts{};
    };

    // Signed overflow in (n + 3) / 4 before n > MAX_N16 check.
    resetP8();
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, kIntMax, kIntMax, 4, 1.f, stream),
          "d64Pack8 rejects n == INT_MAX without (n + 3) signed overflow");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, kIntMax - 2, kIntMax - 2, 4, 1.f, stream),
          "d64Pack8 rejects n == INT_MAX - 2 without (n + 3) signed overflow");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, -100, 1024, 4, 1.f, stream, -200),
          "d64Pack8 rejects negative n even when minN <= 0");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1023, 4, 1.f, stream),
          "d64Pack8 rejects stride < n");
    check(!seer::launchD64Pack8JointSelector(nullptr, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null q8");
    check(!seer::launchD64Pack8JointSelector(q8Buf, nullptr, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null kvPack");
    check(!seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, nullptr, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 rejects null bias");
    check(seer::gTu.d64Pack8 == 0, "d64Pack8 zero TU calls across all invalid cases");

    // Valid call succeeds.
    resetP8();
    check(seer::launchD64Pack8JointSelector(q8Buf, kvPackBuf, biasBuf, 1024, 1024, 4, 1.f, stream),
          "d64Pack8 accepts valid launch");
    check(seer::gTu.d64Pack8 == 1 && seer::gTu.lastN == 1024,
          "d64Pack8 valid launch forwarded exact n");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", gFails);
    return 1;
  }
  std::puts("PASS seer_meta_default_bounds_test");
  return 0;
}

// Pure-CPU regression test for grid-y size_t wraparound and signed int NK/grid.x overflow
// in af2/src/af2flash8_12.h, af2/src/af2flash8_12host.cuh, and af2/src/af2flash8_12_tu.cu.
//
// Build & run on pure CPU (no CUDA headers, no -lcudart, no GPU):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I. -Iaf2/src af2/src/af2flash8_12_bounds_test.cpp -o /tmp/af2flash8_12_bounds_test && /tmp/af2flash8_12_bounds_test
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -I. -Iaf2/src af2/src/af2flash8_12_bounds_test.cpp -o /tmp/af2flash8_12_bounds_test && /tmp/af2flash8_12_bounds_test

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#ifndef LF_AF2_FLASH8_12_NO_CUDA_HEADERS
#define LF_AF2_FLASH8_12_NO_CUDA_HEADERS 1
#endif
#ifndef LF_AF2_FLASH8_12
#define LF_AF2_FLASH8_12 1
#endif
#ifndef LF_AF2_FLASH8_128_SM12
#define LF_AF2_FLASH8_128_SM12 1
#endif
#ifndef LF_AF2_FLASH8_RR6_SM12
#define LF_AF2_FLASH8_RR6_SM12 1
#endif
#ifndef LF_GATE_OUT_SM12
#define LF_GATE_OUT_SM12 1
#endif
#ifndef LF_AF2_GRID12
#define LF_AF2_GRID12 0
#endif
#ifndef LF_FLASH8H_SM12
#define LF_FLASH8H_SM12 0
#endif
#ifndef LF_FP8_ATTN
#define LF_FP8_ATTN 0
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

#if LF_AF2_FLASH8_12_NO_CUDA_HEADERS
struct half { uint16_t bits = 0; };
using cudaStream_t = void*;
#ifndef AF2GRID12_ADA
#define AF2GRID12_ADA 0
#endif
namespace af2grid12 {
inline int gCachedReadyCalls = 0;
inline bool gDeviceLookupAvailable = true;

template <class Probe>
inline int cachedReady(Probe probe) {
  ++gCachedReadyCalls;
  if (!gDeviceLookupAvailable) return 0;
  return probe();
}
}  // namespace af2grid12
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace go12 {
struct GateOut12 {
  bool in = false;
  bool att = false;
  bool out = false;
};
inline GateOut12 GATE_OUT12{};
}  // namespace go12

namespace tc5a {
inline bool gReady = false;
inline bool ready() { return gReady; }
}  // namespace tc5a

inline int gCc = 120;
inline bool gFitsSmem = true;
inline int gFitsSmemCalls = 0;
inline bool gReady = true;
inline bool gReady128 = true;
inline cudaStream_t STREAM = nullptr;
inline std::vector<std::function<void()>> FORGET_HOOKS;

inline int ccOf() { return gCc; }
inline bool fitsSmem(size_t) {
  ++gFitsSmemCalls;
  return gFitsSmem;
}
inline bool flash8Spec(int, int) { return false; }

#include "af2flash8_12host.cuh"

namespace af2flash8 {

struct LaunchRecord {
  int calls = 0;
  int calls128 = 0;
  int callsRR6 = 0;
  int lastN = 0;
  int lastNK = 0;
  int lastHeads = 0;
  size_t lastRows = 0;
  int lastSw = 0;
};

inline LaunchRecord gRec{};

bool ready(int) { return gReady; }

void launch(const half*, const uint8_t*, const uint8_t*,
            const half*, int, half*,
            int n, int NK, int heads, size_t rows, int sw, bool, cudaStream_t) {
  ++gRec.calls;
  gRec.lastN = n;
  gRec.lastNK = NK;
  gRec.lastHeads = heads;
  gRec.lastRows = rows;
  gRec.lastSw = sw;
}

#if LF_AF2_FLASH8_128_SM12
bool ready128(int) { return gReady128; }

void launch128(const half*, const uint8_t*, const uint8_t*,
               const half*, int, half*,
               int n, int NK, int heads, size_t rows, int sw, bool, cudaStream_t) {
  ++gRec.calls128;
  gRec.lastN = n;
  gRec.lastNK = NK;
  gRec.lastHeads = heads;
  gRec.lastRows = rows;
  gRec.lastSw = sw;
}
#endif

#if LF_AF2_FLASH8_RR6_SM12
inline bool gReadyRR6 = false;
bool readyRR6(int) { return gReadyRR6; }
void launchRR6(const half*, const uint8_t*, const uint8_t*,
               const half*, int, half*,
               int n, int NK, int heads, size_t rows, int sw, bool, cudaStream_t) {
  ++gRec.callsRR6;
  gRec.lastN = n;
  gRec.lastNK = NK;
  gRec.lastHeads = heads;
  gRec.lastRows = rows;
  gRec.lastSw = sw;
}
#endif

}  // namespace af2flash8

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL af2flash8_12_bounds_test: %s\n", msg);
    ++gFails;
  }
}

void resetState() {
  for (auto& fn : FORGET_HOOKS) fn();
  go12::GATE_OUT12 = go12::GateOut12{};
  go12::GATE_OUT12.in = true;
  tc5a::gReady = false;
  gCc = 120;
  gFitsSmem = true;
  gFitsSmemCalls = 0;
  gReady = true;
  gReady128 = true;
#if LF_AF2_FLASH8_RR6_SM12
  af2flash8::gReadyRR6 = false;
#endif
#if LF_AF2_FLASH8_12_NO_CUDA_HEADERS
  af2grid12::gCachedReadyCalls = 0;
  af2grid12::gDeviceLookupAvailable = true;
#endif
  af2flash8::gRec = af2flash8::LaunchRecord{};
}

void checkZeroDeviceQueries(const char* what) {
  check(gFitsSmemCalls == 0, what);
#if LF_AF2_FLASH8_12_NO_CUDA_HEADERS
  check(af2grid12::gCachedReadyCalls == 0, what);
#endif
}

}  // namespace

int main() {
  const size_t kSizeMax = std::numeric_limits<size_t>::max();
  constexpr int kIntMax = std::numeric_limits<int>::max();
  constexpr int kIntMin = std::numeric_limits<int>::min();

  const size_t wrapRows[] = {
      kSizeMax,
      kSizeMax - 1u,
      kSizeMax - 2u,
      kSizeMax - 3u,
      (kSizeMax / 4u) + 1u,
      65533u,  // 16384 * 4 == 65536 > 65535
  };

  // =========================================================================
  // Part 1: Pure host arithmetic bounds helpers (no device / dispatch layer).
  // =========================================================================
  check(af2flash8::maxValidRows(4) == 65532u, "maxValidRows(4) == 65532");
  check(af2flash8::maxValidRows(1) == 262140u, "maxValidRows(1) == 262140");
  check(af2flash8::maxValidRows(0) == 0u, "maxValidRows(0) == 0");
  check(af2flash8::maxValidRows(-4) == 0u, "maxValidRows(-4) == 0");
  check(af2flash8::maxValidRows(65536) == 0u, "maxValidRows(65536) == 0");

  // 1a. validateRunDims(): grid.y size_t wraparound + signed int NK overflow.
  for (size_t badRows : wrapRows) {
    af2flash8::RunDims dims{111, 222};
    check(!af2flash8::validateRunDims(256, 4, badRows, 256, dims),
          "validateRunDims must reject overflowing/out-of-range rows");
    check(dims.nk == 111 && dims.sw == 222,
          "validateRunDims must not mutate out on rejected rows");
  }
  {
    af2flash8::RunDims dims{};
    check(af2flash8::validateRunDims(256, 4, 65532u, 256, dims) &&
          dims.nk == 256 && dims.sw == 0,
          "validateRunDims must accept exact boundary rows == 65532");
  }

  {
    const int nOvfAligned8 = kIntMax - 55;  // 0x7fffffc8, multiple of 8
    const int nOvfMin = kIntMax - 62;       // 0x7fffffc1, smallest n with ceil64(n) > INT_MAX
    const int maxStride8 = kIntMax & ~7;    // 0x7ffffff8
    for (int badN : {nOvfMin, nOvfAligned8, maxStride8}) {
      af2flash8::RunDims dims{333, 444};
      check(!af2flash8::validateRunDims(badN, 4, 4, maxStride8, dims),
            "validateRunDims must reject n whose NK exceeds INT_MAX");
      check(dims.nk == 333 && dims.sw == 444,
            "validateRunDims must not mutate out on overflowing NK");
    }

    const int nMaxValid = kIntMax - 63;  // 0x7fffffc0, largest n with ceil64(n) <= INT_MAX
    af2flash8::RunDims dims{};
    check(af2flash8::validateRunDims(nMaxValid, 4, 4, nMaxValid, dims) &&
          dims.nk == nMaxValid && dims.sw == 4,
          "validateRunDims must accept n == INT_MAX - 63 with exact NK and sw == 4");

    af2flash8::RunDims d3499{};
    check(af2flash8::validateRunDims(3499, 4, 4, 3504, d3499) &&
          d3499.nk == 3520 && d3499.sw == 0,
          "validateRunDims n=3499 computes NK=3520, sw=0");

    af2flash8::RunDims d3500{};
    check(af2flash8::validateRunDims(3500, 4, 4, 3504, d3500) &&
          d3500.nk == 3520 && d3500.sw == 4,
          "validateRunDims n=3500 computes NK=3520, sw=4");

    af2flash8::RunDims rej{7, 9};
    check(!af2flash8::validateRunDims(255, 4, 4, 256, rej), "validateRunDims rejects n < 256");
    check(!af2flash8::validateRunDims(256, 4, 0, 256, rej), "validateRunDims rejects rows == 0");
    check(!af2flash8::validateRunDims(256, 8, 4, 256, rej), "validateRunDims rejects heads != 4");
    check(!af2flash8::validateRunDims(256, 0, 4, 256, rej), "validateRunDims rejects heads == 0");
    check(!af2flash8::validateRunDims(256, -4, 4, 256, rej), "validateRunDims rejects heads < 0");
    check(!af2flash8::validateRunDims(256, 4, 4, 248, rej), "validateRunDims rejects stride < n");
    check(!af2flash8::validateRunDims(256, 4, 4, 260, rej), "validateRunDims rejects unaligned stride");
    check(rej.nk == 7 && rej.sw == 9, "validateRunDims rejections keep out unchanged");
  }

  // 1b. computeGrid(): shared by launch() (BQ=64) and launch128() (BQ_128=128) in af2flash8_12_tu.cu.
  for (int bq : {af2flash8::BQ, af2flash8::BQ_128}) {
    for (size_t badRows : wrapRows) {
      af2flash8::LaunchGrid g{17u, 19u};
      check(!af2flash8::computeGrid(256, 4, badRows, bq, g),
            "computeGrid must reject overflowing/out-of-range rows");
      check(g.x == 17u && g.y == 19u, "computeGrid must not mutate out on rejected rows");
    }

    af2flash8::LaunchGrid gBad{23u, 29u};
    check(!af2flash8::computeGrid(0, 4, 4, bq, gBad), "computeGrid rejects n == 0");
    check(!af2flash8::computeGrid(-1, 4, 4, bq, gBad), "computeGrid rejects n < 0");
    check(!af2flash8::computeGrid(kIntMin, 4, 4, bq, gBad), "computeGrid rejects n == INT_MIN");
    check(!af2flash8::computeGrid(256, 4, 0, bq, gBad), "computeGrid rejects rows == 0");
    check(!af2flash8::computeGrid(256, 0, 4, bq, gBad), "computeGrid rejects heads == 0");
    check(!af2flash8::computeGrid(256, -1, 4, bq, gBad), "computeGrid rejects heads < 0");
    check(!af2flash8::computeGrid(256, kIntMin, 4, bq, gBad), "computeGrid rejects heads == INT_MIN");
    check(!af2flash8::computeGrid(256, 65536, 1, bq, gBad), "computeGrid rejects heads > 65535");
    check(!af2flash8::computeGrid(256, 1, 262141u, bq, gBad), "computeGrid rejects heads=1 rows=262141");
    check(!af2flash8::computeGrid(256, 1, kSizeMax, bq, gBad), "computeGrid rejects heads=1 rows=SIZE_MAX");
    check(gBad.x == 23u && gBad.y == 29u, "computeGrid rejections keep out unchanged");
  }
  {
    af2flash8::LaunchGrid g{};
    check(!af2flash8::computeGrid(256, 4, 4, 0, g), "computeGrid rejects bq == 0");
    check(!af2flash8::computeGrid(256, 4, 4, -64, g), "computeGrid rejects bq < 0");

    // Exact grid.y boundaries and rounding for heads=4 and heads=1.
    check(af2flash8::computeGrid(256, 4, 65532u, af2flash8::BQ, g) && g.x == 4u && g.y == 65532u,
          "computeGrid exact boundary heads=4 rows=65532 -> gy=65532");
    check(af2flash8::computeGrid(256, 1, 262140u, af2flash8::BQ, g) && g.x == 4u && g.y == 65535u,
          "computeGrid exact boundary heads=1 rows=262140 -> gy=65535");
    check(af2flash8::computeGrid(256, 4, 1u, af2flash8::BQ, g) && g.y == 4u,
          "computeGrid rows=1 -> gy=4");
    check(af2flash8::computeGrid(256, 4, 4u, af2flash8::BQ, g) && g.y == 4u,
          "computeGrid rows=4 -> gy=4");
    check(af2flash8::computeGrid(257, 4, 5u, af2flash8::BQ, g) && g.x == 5u && g.y == 8u,
          "computeGrid n=257 rows=5 -> gx=5 gy=8");

    // Signed int overflow in (n + BQ - 1) / BQ and (n + BQ_128 - 1) / BQ_128 at n == INT_MAX.
    check(af2flash8::computeGrid(kIntMax, 4, 4u, af2flash8::BQ, g) &&
          g.x == 33554432u && g.y == 4u,
          "computeGrid(INT_MAX, BQ=64) computes exact gx=33554432 without signed overflow");
    check(af2flash8::computeGrid(kIntMax, 4, 4u, af2flash8::BQ_128, g) &&
          g.x == 16777216u && g.y == 4u,
          "computeGrid(INT_MAX, BQ_128=128) computes exact gx=16777216 without signed overflow");
    check(af2flash8::computeGrid(kIntMax - 63, 4, 4u, af2flash8::BQ, g) && g.x == 33554431u,
          "computeGrid(INT_MAX - 63, BQ=64) computes exact gx=33554431");
    check(af2flash8::computeGrid(kIntMax - 127, 4, 4u, af2flash8::BQ_128, g) && g.x == 16777215u,
          "computeGrid(INT_MAX - 127, BQ_128=128) computes exact gx=16777215");
  }

  // =========================================================================
  // Part 2: End-to-end af2flash8::run() host dispatcher checks.
  // =========================================================================
  alignas(16) half qkvgBuf[16]{};
  alignas(16) uint8_t k8Buf[16]{};
  alignas(16) uint8_t vt8Buf[16]{};
  alignas(16) half biasBuf[16]{};
  alignas(16) half outBuf[16]{};

  // Positive-control precondition gate: refuse to report a pass if valid inputs are blocked
  // downstream (e.g. missing GPU when built without host stubs), preventing vacuous negative passes.
  {
    resetState();
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, 4, true);
    if (!ok || af2flash8::gRec.calls != 1 || af2flash8::gRec.calls128 != 0 ||
        af2flash8::gRec.lastNK != 256 || af2flash8::gRec.lastSw != 0 ||
        !go12::GATE_OUT12.att || gFitsSmemCalls != 1
#if LF_AF2_FLASH8_12_NO_CUDA_HEADERS
        || af2grid12::gCachedReadyCalls != 1
#endif
    ) {
      std::fprintf(stderr,
                   "FAIL af2flash8_12_bounds_test: positive controls unavailable "
                   "(canonical valid run() failed; refusing vacuous negative checks)\n");
      return 1;
    }
  }

#if LF_AF2_FLASH8_12_NO_CUDA_HEADERS
  // Confirm blocked device lookup rejects valid sizes AFTER reaching cachedReady(), so
  // gCachedReadyCalls == 0 on invalid sizes proves rejection happened at the arithmetic guard.
  {
    resetState();
    af2grid12::gDeviceLookupAvailable = false;
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, 4, true);
    check(!ok && af2flash8::gRec.calls == 0 && gFitsSmemCalls == 1 &&
          af2grid12::gCachedReadyCalls == 1,
          "blocked device lookup must fail at cachedReady() after fitsSmem()");
  }
#endif

  // 2a. size_t wraparound bypass on grid.y <= 65535u guard.
  for (size_t badRows : wrapRows) {
    resetState();
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, badRows, true);
    check(!ok, "run() must reject overflowing/out-of-range rows");
    check(af2flash8::gRec.calls == 0 && af2flash8::gRec.calls128 == 0,
          "rejected rows must not invoke launch/launch128");
    check(!go12::GATE_OUT12.att, "rejected rows must not set GATE_OUT12.att");
    checkZeroDeviceQueries("rejected rows must fail before fitsSmem()/cachedReady()");
  }

  // Exact grid.y boundary: rows = (65535 / 4) * 4 = 65532 -> grid.y = 65532 <= 65535.
  resetState();
  {
    const size_t maxValidRows = (65535u / 4u) * (size_t)af2flash8::RR;
    check(maxValidRows == 65532u, "maxValidRows for heads=4, RR=4 is 65532");
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, maxValidRows, true);
    check(ok, "run() must accept exact boundary rows == 65532");
    check(af2flash8::gRec.calls == 1 && af2flash8::gRec.lastRows == maxValidRows,
          "boundary rows == 65532 must invoke launch() once");
    check(go12::GATE_OUT12.att, "accepted run() must set GATE_OUT12.att");
  }

  // 2b. Signed int overflow UB in NK = (n + 63) / 64 * 64.
  {
    const int nOvfAligned8 = kIntMax - 55;
    const int nOvfMin = kIntMax - 62;
    const int maxStride8 = kIntMax & ~7;
    for (int badN : {nOvfMin, nOvfAligned8, maxStride8}) {
      resetState();
      const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, maxStride8, outBuf,
                                     badN, 4, 4, true);
      check(!ok, "run() must reject n whose NK exceeds INT_MAX without signed overflow UB");
      check(af2flash8::gRec.calls == 0 && af2flash8::gRec.calls128 == 0,
            "overflowing NK must not invoke launch/launch128");
      checkZeroDeviceQueries("overflowing NK must fail before fitsSmem()/cachedReady()");
    }

    const int nMaxValid = kIntMax - 63;
    resetState();
    gReady128 = false;
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, nMaxValid, outBuf,
                                   nMaxValid, 4, 4, true);
    check(ok, "run() must accept n == INT_MAX - 63 (exact NK == INT_MAX - 63)");
    check(af2flash8::gRec.calls == 1 && af2flash8::gRec.lastNK == nMaxValid && af2flash8::gRec.lastSw == 4,
          "n == INT_MAX - 63 must pass exact NK and sw == 4 to launch()");
  }

#if LF_AF2_FLASH8_RR6_SM12
  {
    using namespace af2flash8;
    LaunchGrid g{};
    check(computeGrid(3505, 4, 25, BQ_RR6, g, RR_RR6) && g.x == 28 && g.y == 20,
          "RR6 covers the last partial query tile and the fifth row group");
    check(computeGrid(kIntMax - 63, 4, 98298u, BQ_RR6, g, RR_RR6) &&
          g.x == 16777216u && g.y == 65532u, "RR6 grid at both arithmetic limits");
    check(!computeGrid(3505, 4, 98299u, BQ_RR6, g, RR_RR6) &&
          !computeGrid(3505, 4, kSizeMax, BQ_RR6, g, RR_RR6), "RR6 rejects excess rows");
    resetState();
    gReadyRR6 = true;
    check(run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 3520, outBuf, 3505, 4, 25, true) &&
          gRec.callsRR6 == 1 && !gRec.calls && !gRec.calls128 &&
          gRec.lastNK == 3520 && gRec.lastSw == 4, "ready RR6 takes precedence over ready128");
  }
#endif

  // 2c. Standard launch & launch128 dispatch and basic argument rejections stay intact.
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 1024, outBuf,
                                   1024, 4, 1024, true);
    check(ok && af2flash8::gRec.calls128 == 1 && af2flash8::gRec.calls == 0 &&
          af2flash8::gRec.lastNK == 1024 && af2flash8::gRec.lastSw == 0,
          "n=1024 on sm_120 with ready128 routes to launch128");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 3504, outBuf,
                                   3500, 4, 64, true);
    check(ok && af2flash8::gRec.calls128 == 1 && af2flash8::gRec.calls == 0 &&
          af2flash8::gRec.lastNK == 3520 && af2flash8::gRec.lastSw == 4,
          "n=3500 on sm_120 with ready128 routes to launch128 with NK=3520, sw=4");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   255, 4, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "n < 256 rejected");
    checkZeroDeviceQueries("n < 256 must fail before fitsSmem()/cachedReady()");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, 0, true);
    check(!ok && af2flash8::gRec.calls == 0, "rows == 0 rejected");
    checkZeroDeviceQueries("rows == 0 must fail before fitsSmem()/cachedReady()");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 8, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "heads != 4 rejected");
    checkZeroDeviceQueries("heads != 4 must fail before fitsSmem()/cachedReady()");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 248, outBuf,
                                   256, 4, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "stride < n rejected");
    checkZeroDeviceQueries("stride < n must fail before fitsSmem()/cachedReady()");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 260, outBuf,
                                   256, 4, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "unaligned stride rejected");
    checkZeroDeviceQueries("unaligned stride must fail before fitsSmem()/cachedReady()");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", gFails);
    return 1;
  }
  std::puts("PASS af2flash8_12_bounds_test");
  return 0;
}

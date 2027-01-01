// Pure-CPU regression test for grid-y size_t wraparound and signed int NK overflow
// in af2/src/af2flash8_12host.cuh and af2/src/af2flash8_12_tu.cu.
//
// Build & run on pure CPU (with a minimal stub dir providing cuda_runtime.h / cuda_fp16.h / cuda_fp8.h):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I<cuda_stub_dir> -Iaf2/src af2/src/af2flash8_12_bounds_test.cpp -o /tmp/af2flash8_12_bounds_test && /tmp/af2flash8_12_bounds_test

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#ifndef LF_AF2_FLASH8_12
#define LF_AF2_FLASH8_12 1
#endif
#ifndef LF_AF2_FLASH8_128_SM12
#define LF_AF2_FLASH8_128_SM12 1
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
inline bool gReady = true;
inline bool gReady128 = true;
inline cudaStream_t STREAM = nullptr;
inline std::vector<std::function<void()>> FORGET_HOOKS;

inline int ccOf() { return gCc; }
inline bool fitsSmem(size_t) { return gFitsSmem; }
inline bool flash8Spec(int, int) { return false; }

#include "af2flash8_12host.cuh"

namespace af2flash8 {

struct LaunchRecord {
  int calls = 0;
  int calls128 = 0;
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
  gReady = true;
  gReady128 = true;
  af2flash8::gRec = af2flash8::LaunchRecord{};
}

}  // namespace

int main() {
  alignas(16) half qkvgBuf[16]{};
  alignas(16) uint8_t k8Buf[16]{};
  alignas(16) uint8_t vt8Buf[16]{};
  alignas(16) half biasBuf[16]{};
  alignas(16) half outBuf[16]{};

  const size_t kSizeMax = std::numeric_limits<size_t>::max();
  constexpr int kIntMax = std::numeric_limits<int>::max();

  // 1. size_t wraparound bypass on grid.y <= 65535u guard.
  //    Before the fix, ((rows + 3) / 4) * 4 wrapped to 0 <= 65535u for rows >= SIZE_MAX - 2.
  const size_t wrapRows[] = {
      kSizeMax,
      kSizeMax - 1u,
      kSizeMax - 2u,
      kSizeMax - 3u,
      (kSizeMax / 4u) + 1u,
      65533u,  // 16384 * 4 == 65536 > 65535
  };
  for (size_t badRows : wrapRows) {
    resetState();
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, badRows, true);
    check(!ok, "run() must reject overflowing/out-of-range rows");
    check(af2flash8::gRec.calls == 0 && af2flash8::gRec.calls128 == 0,
          "rejected rows must not invoke launch/launch128");
    check(!go12::GATE_OUT12.att, "rejected rows must not set GATE_OUT12.att");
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

  // 2. Signed int overflow UB in NK = (n + 63) / 64 * 64.
  //    n = INT_MAX - 55 (2147483592) is divisible by 8 (passes stride >= n && (stride & 7) == 0),
  //    yet n + 63 overflows signed int and true ceil64(n) = 2^31 > INT_MAX.
  {
    const int nOvfAligned8 = kIntMax - 55;  // 0x7fffffc8, multiple of 8
    const int nOvfMin = kIntMax - 62;       // 0x7fffffc1, smallest n with ceil64(n) > INT_MAX
    const int maxStride8 = kIntMax & ~7;    // 0x7ffffff8
    for (int badN : {nOvfMin, nOvfAligned8, maxStride8}) {
      resetState();
      const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, maxStride8, outBuf,
                                     badN, 4, 4, true);
      check(!ok, "run() must reject n whose NK exceeds INT_MAX without signed overflow UB");
      check(af2flash8::gRec.calls == 0 && af2flash8::gRec.calls128 == 0,
            "overflowing NK must not invoke launch/launch128");
    }

    // Largest n whose NK fits in signed int: n = INT_MAX - 63 = 0x7fffffc0 (multiple of 64 and 8).
    const int nMaxValid = kIntMax - 63;
    resetState();
    gReady128 = false;
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, nMaxValid, outBuf,
                                   nMaxValid, 4, 4, true);
    check(ok, "run() must accept n == INT_MAX - 63 (exact NK == INT_MAX - 63)");
    check(af2flash8::gRec.calls == 1 && af2flash8::gRec.lastNK == nMaxValid && af2flash8::gRec.lastSw == 4,
          "n == INT_MAX - 63 must pass exact NK and sw == 4 to launch()");
  }

  // 3. Standard launch & launch128 dispatch and basic argument rejections stay intact.
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 1024, outBuf,
                                   1024, 4, 1024, true);
    check(ok && af2flash8::gRec.calls128 == 1 && af2flash8::gRec.calls == 0 &&
          af2flash8::gRec.lastNK == 1024,
          "n=1024 on sm_120 with ready128 routes to launch128");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   255, 4, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "n < 256 rejected");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 4, 0, true);
    check(!ok && af2flash8::gRec.calls == 0, "rows == 0 rejected");
  }
  resetState();
  {
    const bool ok = af2flash8::run(qkvgBuf, k8Buf, vt8Buf, biasBuf, 256, outBuf,
                                   256, 8, 4, true);
    check(!ok && af2flash8::gRec.calls == 0, "heads != 4 rejected");
  }

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", gFails);
    return 1;
  }
  std::puts("PASS af2flash8_12_bounds_test");
  return 0;
}

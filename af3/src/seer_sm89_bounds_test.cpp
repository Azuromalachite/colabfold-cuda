// Pure-CPU regression test for null-base pointer fabrication, invalid (n, C) validation,
// and size_t overflow handling in af3/src/seer_sm89.h.
//
// Build & run on pure CPU (with -I/usr/local/cuda/include or a minimal CUDA header stub dir):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -DLF_SEER_SM89=1 -I<cuda_inc_or_stub_dir> -Iaf3/src af3/src/seer_sm89_bounds_test.cpp -o /tmp/seer_sm89_bounds_test && /tmp/seer_sm89_bounds_test

#ifndef LF_SEER_SM89
#define LF_SEER_SM89 1
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

#include "seer_sm89.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL seer_sm89_bounds_test: %s\n", msg);
    ++gFails;
  }
}

bool metaIsEmpty(const seer_sm89::MetaBuf& m) {
  return m.qMean == nullptr && m.kMean == nullptr && m.bMax == nullptr &&
         m.itemMask == nullptr && m.maxN == 0 && m.maxT == 0 &&
         m.maxW == 0 && m.maxH == 0 && m.maxRG4 == 0;
}

size_t refBytes(int n, int C) {
  const auto a256 = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
  const size_t T = (size_t)((n + 63) / 64);
  const size_t H = (size_t)(C / 32);
  const size_t RG4 = (size_t)((n + 3) / 4);
  const size_t qk = a256((size_t)n * T * (size_t)C * sizeof(half));
  const size_t bm = a256(H * T * T * sizeof(float));
  const size_t mk = a256(RG4 * H * T * sizeof(uint64_t));
  return 2u * qk + bm + mk;
}

}  // namespace

int main() {
  constexpr int kIntMax = std::numeric_limits<int>::max();
  constexpr int kIntMin = std::numeric_limits<int>::min();

  std::vector<uint8_t> validBacking(refBytes(1024, 128) + 256u, 0u);
  const uintptr_t validAddr =
      (reinterpret_cast<uintptr_t>(validBacking.data()) + 255u) & ~uintptr_t(255u);
  uint8_t* dummyBuf = reinterpret_cast<uint8_t*>(validAddr);

  // 1. bindMeta(nullptr, 1024, 128) must NOT fabricate bogus non-null low-address pointers
  //    that allow canLaunchShape() / canLaunch() to return true.
  seer_sm89::SPARSE_PASS = true;
  seer_sm89::ARMED = true;
  seer_sm89::ROW_BASE = 0;
  seer_sm89::bindMeta(nullptr, 1024, 128);
  check(metaIsEmpty(seer_sm89::meta()), "bindMeta(nullptr, 1024, 128) leaves meta empty");
  check(!seer_sm89::canLaunchShape(1024, 4, 4),
        "canLaunchShape must return false after bindMeta(nullptr, ...)");
  check(!seer_sm89::canLaunch(1024, 4, 4),
        "canLaunch must return false after bindMeta(nullptr, ...)");

  // 2. Invalid n and C must return 0 from metaBytesFor() and reset meta on bindMeta().
  struct BadCase {
    int n;
    int C;
    const char* label;
  };
  const BadCase badCases[] = {
      {0, 128, "n == 0"},
      {-1, 128, "n == -1"},
      {kIntMin, 128, "n == INT_MIN"},
      {LF_SEER_SM89_MAX_N + 1, 128, "n > LF_SEER_SM89_MAX_N"},
      {kIntMax, 128, "n == INT_MAX"},
      {1024, 0, "C == 0"},
      {1024, -32, "C == -32"},
      {1024, kIntMin, "C == INT_MIN"},
      {1024, 16, "C < 32"},
      {1024, 31, "C == 31"},
      {1024, 33, "C % 32 != 0 (33)"},
      {1024, 129, "C % 32 != 0 (129)"},
      {1024, kIntMax, "C == INT_MAX (not multiple of 32)"},
  };
  for (const auto& tc : badCases) {
    // First populate valid state to confirm failed bindMeta wipes stale state.
    seer_sm89::bindMeta(dummyBuf, 1024, 128);
    check(seer_sm89::canLaunchShape(1024, 4, 4), "precondition: valid bindMeta succeeded");
    check(seer_sm89::metaBytesFor(tc.n, tc.C) == 0u, tc.label);
    seer_sm89::bindMeta(dummyBuf, tc.n, tc.C);
    check(metaIsEmpty(seer_sm89::meta()), tc.label);
    check(!seer_sm89::canLaunchShape(1024, 4, 4), tc.label);
  }

  // Re-binding nullptr after valid bindMeta must also wipe stale state.
  seer_sm89::bindMeta(dummyBuf, 1024, 128);
  seer_sm89::bindMeta(nullptr, 1024, 128);
  check(metaIsEmpty(seer_sm89::meta()), "re-binding nullptr wipes prior valid meta");
  check(!seer_sm89::canLaunchShape(1024, 4, 4), "canLaunchShape false after nullptr re-bind");

  // 3. maskSaturated must handle non-positive and INT_MAX inputs without signed overflow UB.
  seer_sm89::CHAIN_FLOOR_MASK = 0ull;
  check(!seer_sm89::maskSaturated(0), "maskSaturated(0) == false");
  check(!seer_sm89::maskSaturated(-1), "maskSaturated(-1) == false");
  check(!seer_sm89::maskSaturated(kIntMin), "maskSaturated(INT_MIN) == false");
  check(!seer_sm89::maskSaturated(kIntMax), "maskSaturated(INT_MAX) == false when floor is 0");
  seer_sm89::CHAIN_FLOOR_MASK = ~0ull;
  check(seer_sm89::maskSaturated(4096), "maskSaturated(4096) == true when floor is all-ones");
  seer_sm89::CHAIN_FLOOR_MASK = 0ull;

  // 4. Valid production shapes retain exact byte counts, 256-byte aligned sections, and launchability.
  const struct ValidCase { int n; int C; } validCases[] = {
      {900, 128},
      {901, 128},
      {1024, 128},
      {4096, 128},
      {4096, 256},
      {4096, 320},
  };
  for (const auto& vc : validCases) {
    const size_t want = refBytes(vc.n, vc.C);
    const size_t got = seer_sm89::metaBytesFor(vc.n, vc.C);
    check(got == want && got > 0u, "metaBytesFor matches exact production byte count");
  }

  // Allocate a real buffer for (1024, 128) and verify pointer offsets stay inside [0, totalBytes).
  {
    const int n = 1024, C = 128;
    const size_t total = seer_sm89::metaBytesFor(n, C);
    std::vector<uint8_t> backing(total + 256u, 0u);
    const uintptr_t addr = (reinterpret_cast<uintptr_t>(backing.data()) + 255u) & ~uintptr_t(255u);
    auto* base = reinterpret_cast<uint8_t*>(addr);
    seer_sm89::bindMeta(base, n, C);
    const auto& m = seer_sm89::meta();
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(base);
    const uintptr_t pQ = reinterpret_cast<uintptr_t>(m.qMean);
    const uintptr_t pK = reinterpret_cast<uintptr_t>(m.kMean);
    const uintptr_t pB = reinterpret_cast<uintptr_t>(m.bMax);
    const uintptr_t pM = reinterpret_cast<uintptr_t>(m.itemMask);
    check(pQ == p0 && pQ < pK && pK < pB && pB < pM && pM < p0 + total,
          "bound section pointers are strictly ordered within allocated buffer");
    check(((pQ | pK | pB | pM) & 255u) == 0u, "all bound section pointers are 256-byte aligned");
    check(m.maxN == n && m.maxT == 16 && m.maxW == C && m.maxH == 4 && m.maxRG4 == 256,
          "bound meta dimensions exact");
    check(seer_sm89::canLaunchShape(n, 4, 4), "canLaunchShape true for valid bound buffer");
    check(seer_sm89::canLaunch(n, 4, 4), "canLaunch true for valid bound buffer");
    check(!seer_sm89::canLaunchShape(n, 5, 4), "canLaunchShape rejects heads > maxH");
    check(!seer_sm89::canLaunchShape(n, 4, (size_t)n + 1u), "canLaunchShape rejects rows > n");
  }

  // Cleanup thread-local state.
  seer_sm89::SPARSE_PASS = false;
  seer_sm89::ARMED = false;
  seer_sm89::meta() = seer_sm89::MetaBuf{};

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", gFails);
    return 1;
  }
  std::puts("PASS seer_sm89_bounds_test");
  return 0;
}

// Host-side C++17 unit tests for bioemu2/src/s2q90_policy.h (both switch states).
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I. -DLF_BE2_S2Q_SM90=0 bioemu2/test_s2q90.cpp -o /tmp/test_s2q90_off && /tmp/test_s2q90_off
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I. -DLF_BE2_S2Q_SM90=1 bioemu2/test_s2q90.cpp -o /tmp/test_s2q90_on && /tmp/test_s2q90_on
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <vector>

#include "bioemu2/src/s2q90_policy.h"

#define CHECK(cond) do { \
  if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    std::exit(1); \
  } \
} while (0)

using namespace be2_s2q90;

static void testSmemAndAlignment() {
  CHECK(S2Q90_THREADS == 256);
  CHECK(S2Q90_BM == 64);
  CHECK(S2Q90_BN == 128);
  CHECK(S2Q90_BK == 64);
  CHECK(S2Q90_K == 128);
  CHECK(S2Q90_AS_STAGE_BYTES == 8192u);
  CHECK(S2Q90_WS_STAGE_BYTES == 16384u);
  CHECK(S2Q90_SMEM_BYTES == 50176u);
  CHECK(S2Q90_SMEM_BYTES * 3u <= S2Q90_H100_MAX_SMEM);
  CHECK(s2q90PackedBytes(1792) == (size_t)3584 * 128 * 2u);
  CHECK(s2q90PackedBytes(3584) == (size_t)7168 * 128 * 2u);
  CHECK(s2q90PackedBytes(0) == 0u);
  CHECK(s2q90PackedBytes(-8) == 0u);
}

static void testSwizzleBijectionAndZeroBankConflicts() {
  // Check SW128B bijection on [128, 64] half tile and bank-conflict-free 16B access.
  std::vector<int> seen(128 * 64, 0);
  for (int row = 0; row < 128; ++row) {
    std::set<int> rowBanks;
    for (int c8 = 0; c8 < 8; ++c8) {
      const int idx = s2q90Swz128Half(row, c8);
      CHECK(idx >= row * 64 && idx + 8 <= (row + 1) * 64);
      for (int k = 0; k < 8; ++k) seen[idx + k]++;
      const int bankGroup = ((idx * 2) / 16) % 8;
      rowBanks.insert(bankGroup);
    }
    CHECK(rowBanks.size() == 8u);
  }
  for (int v : seen) CHECK(v == 1);

  // Check column-wise bank spread across 8 consecutive rows for a fixed c8.
  for (int c8 = 0; c8 < 8; ++c8) {
    std::set<int> colBanks;
    for (int row = 0; row < 8; ++row) {
      const int idx = s2q90Swz128Half(row, c8);
      colBanks.insert(((idx * 2) / 16) % 8);
    }
    CHECK(colBanks.size() == 8u);
  }
}

static void testWrPermBijectionAndWgmmaEpilogueMapping() {
  for (int I : {64, 256, 1792, 3584}) {
    const int W2 = 2 * I;
    std::vector<int> seen(W2, 0);
    for (int row = 0; row < W2; ++row) {
      const int wr = s2q90WrPerm(row);
      CHECK(wr >= 0 && wr < W2);
      seen[wr]++;
    }
    for (int v : seen) CHECK(v == 1);
  }

  // Verify exact wgmma.m64n64k16 accumulator register mapping -> stock interleaved-4 layout:
  // For each (wg in 0..1, blk in 0..1, tig in 0..3), the 8 accumulated outputs
  // d[b+0], d[b+1], d[b+4], d[b+5] (gate a0..a3) and d[b+8], d[b+9], d[b+12], d[b+13] (val b0..b3)
  // must correspond to consecutive stock rows col + {0,1,2,3} (fc1) and col + {4,5,6,7} (fc2),
  // where col = wg*64 + blk*32 + tig*8.
  for (int wg = 0; wg < 2; ++wg) {
    for (int blk = 0; blk < 2; ++blk) {
      for (int tig = 0; tig < 4; ++tig) {
        const int col = wg * 64 + blk * 32 + tig * 8;
        const int colBase = wg * 64 + blk * 32;
        const int wgmmaCols[8] = {
          colBase + 0 * 8 + tig * 2 + 0,  // d[b+0]  -> a0
          colBase + 0 * 8 + tig * 2 + 1,  // d[b+1]  -> a1
          colBase + 1 * 8 + tig * 2 + 0,  // d[b+4]  -> a2
          colBase + 1 * 8 + tig * 2 + 1,  // d[b+5]  -> a3
          colBase + 2 * 8 + tig * 2 + 0,  // d[b+8]  -> b0
          colBase + 2 * 8 + tig * 2 + 1,  // d[b+9]  -> b1
          colBase + 3 * 8 + tig * 2 + 0,  // d[b+12] -> b2
          colBase + 3 * 8 + tig * 2 + 1,  // d[b+13] -> b3
        };
        for (int k = 0; k < 8; ++k) {
          const int wr = s2q90WrPerm(wgmmaCols[k]);
          CHECK(wr == col + k);
          const int isFc2 = (wr >> 2) & 1;
          const int srcRow = ((wr >> 3) << 2) | (wr & 3);
          CHECK(isFc2 == (k >= 4 ? 1 : 0));
          CHECK(srcRow == (col / 2) + (k & 3));
        }
      }
    }
  }
}

static void testDispatchBoundsAndGrid() {
  // Valid BioEmu-2 shapes (I=1792 real weights, I=3584, I=256).
  CHECK(s2q90CanLaunch(544, 544, 68, 1792));
  CHECK(s2q90CanLaunch(5 * 576, 576, 68, 1792));
  CHECK(s2q90CanLaunch(5 * 4832, 4832, 600, 1792));
  CHECK(s2q90CanLaunch(5 * 7264, 7264, 900, 1792));
  CHECK(s2q90CanLaunch(73, 73, 9, 256));  // arbitrary tail N % 64 != 0

  CHECK(s2q90GridX(1792) == 28);
  CHECK(s2q90GridX(3584) == 56);
  CHECK(s2q90GridY(1) == 1u);
  CHECK(s2q90GridY(64) == 1u);
  CHECK(s2q90GridY(65) == 2u);
  CHECK(s2q90GridY(5 * 4832) == 378u);

  // Max grid boundary: 65535 * 64 = 4,194,240 rows fits; +1 overflows grid.y.
  CHECK(s2q90CanLaunch((size_t)65535 * 64u, 64, 8, 1792));
  CHECK(!s2q90CanLaunch((size_t)65535 * 64u + 1u, 64, 8, 1792));

  // Invalid dimensions rejected cleanly.
  CHECK(!s2q90CanLaunch(0, 64, 8, 1792));
  CHECK(!s2q90CanLaunch(64, 0, 8, 1792));
  CHECK(!s2q90CanLaunch(64, 64, 0, 1792));
  CHECK(!s2q90CanLaunch(64, 64, 8, 0));
  CHECK(!s2q90CanLaunch(64, 64, 8, 60));          // (2*I) % 128 != 0
  CHECK(!s2q90CanLaunch(64, 64, 8, 64 * 65536));  // gx > 65535
}

static void testEpilogueReferenceAndNonFinitePropagation() {
  auto silu = [](float x) -> float {
    return x * (0.5f * std::tanh(0.5f * x) + 0.5f);
  };
  auto eval = [&](float ax, float ux, float vx, float bx,
                  float ay, float uy, float vy, float by,
                  float sx, float sy) -> float {
    const float g = ax + sx * ux + sy * vx + bx;
    const float v = ay + sx * uy + sy * vy + by;
    return silu(g) * (v * (1.f / 64.f));
  };
  const float r = eval(1.5f, 0.25f, -0.5f, 0.1f, 2.0f, 0.5f, 0.25f, -0.2f, 1.2f, 0.8f);
  CHECK(std::isfinite(r));
  CHECK(std::fabs(r - (silu(1.5f + 1.2f * 0.25f + 0.8f * (-0.5f) + 0.1f) *
                       ((2.0f + 1.2f * 0.5f + 0.8f * 0.25f - 0.2f) / 64.f))) < 1e-6f);

  // NaN propagation (PLUMB Rule #1).
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  CHECK(std::isnan(eval(qnan, 0.1f, 0.1f, 0.1f, 1.0f, 0.1f, 0.1f, 0.1f, 1.f, 1.f)));
  CHECK(std::isnan(eval(1.0f, qnan, 0.1f, 0.1f, 1.0f, 0.1f, 0.1f, 0.1f, 1.f, 1.f)));
  CHECK(std::isnan(eval(1.0f, 0.1f, 0.1f, 0.1f, qnan, 0.1f, 0.1f, 0.1f, 1.f, 1.f)));
}

int main() {
  static_assert(LF_BE2_S2Q_SM90 == 0 || LF_BE2_S2Q_SM90 == 1, "LF_BE2_S2Q_SM90 must be 0 or 1");
  testSmemAndAlignment();
  testSwizzleBijectionAndZeroBankConflicts();
  testWrPermBijectionAndWgmmaEpilogueMapping();
  testDispatchBoundsAndGrid();
  testEpilogueReferenceAndNonFinitePropagation();
  std::printf("PASS: test_s2q90 (LF_BE2_S2Q_SM90=%d, mode=%s)\n",
              LF_BE2_S2Q_SM90, LF_BE2_S2Q_SM90 ? "opt-in-ON" : "default-OFF");
  return 0;
}

// Pure C++17 host unit tests for BioEmu-2's Hopper (sm_90a) fused WGMMA SwiGLU
// transition accelerator (LF_BE2_GLU_SM90).
//
// Build & run in ALL THREE switch states:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_GLU_SM90=0 -I. bioemu2/test_glu90.cpp -o /tmp/test_glu90_off && /tmp/test_glu90_off
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_GLU_SM90=1 -I. bioemu2/test_glu90.cpp -o /tmp/test_glu90_on  && /tmp/test_glu90_on
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_GLU_SM90=1 -DLF_BE2_GLU_SM90_ENV=1 -I. bioemu2/test_glu90.cpp -o /tmp/test_glu90_env && /tmp/test_glu90_env
#undef NDEBUG

#ifndef LF_BE2_GLU_SM90
#define LF_BE2_GLU_SM90 0
#endif
#if LF_BE2_GLU_SM90 == 0
// Switched off, glu90.h must compile cleanly with ZERO CUDA headers and leave LF_BE2_GLU_SM90 == 0.
#include "bioemu2/src/glu90.h"
static_assert(LF_BE2_GLU_SM90 == 0, "LF_BE2_GLU_SM90=0 must stay 0");
#elif LF_BE2_GLU_SM90 != 1
#error "LF_BE2_GLU_SM90 must be 0 or 1"
#endif

#include "bioemu2/src/glu90_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond) do { \
  if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    std::exit(1); \
  } \
} while (0)

using namespace be2_glu90;

namespace {

// IEEE-754 binary16 round-to-nearest-even matching __float2half_rn / __half2float.
uint16_t floatToHalfBits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xffu;
  const uint32_t mant = x & 0x7fffffu;
  if (exp == 0xffu) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
    uint16_t qnan = static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    if ((qnan & 0x03ffu) == 0u) qnan |= 1u;
    return qnan;
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfBit = 1u << (shift - 1);
    const uint32_t roundUp = (rem > halfBit || (rem == halfBit && (h & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (h + roundUp));
  }
  const uint32_t h = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  const uint32_t roundUp = (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ? 1u : 0u;
  const uint32_t res = (static_cast<uint32_t>(e) << 10) + h + roundUp;
  if (res >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | res);
}

float halfBitsToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

float fastSiluHost(float x) {
  const float t = std::tanh(0.5f * x);
  return x * (0.5f * t + 0.5f);
}

void testLayoutsAndOccupancy() {
  static_assert(LayK128_64x64::NTHR == 128 && LayK128_64x64::MIN_BLOCKS == 4 && LayK128_64x64::TOTAL_B == 49152u);
  static_assert(LayK128_128x64::NTHR == 256 && LayK128_128x64::MIN_BLOCKS == 2 && LayK128_128x64::TOTAL_B == 65536u);
  static_assert(LayK128_128x128::NTHR == 512 && LayK128_128x128::MIN_BLOCKS == 1 && LayK128_128x128::TOTAL_B == 98304u);
  static_assert(LayGen_64x64::NTHR == 128 && LayGen_64x64::MIN_BLOCKS == 3 && LayGen_64x64::TOTAL_B == 73728u);
  static_assert(LayGen_128x64::NTHR == 256 && LayGen_128x64::MIN_BLOCKS == 2 && LayGen_128x64::TOTAL_B == 98304u);
  static_assert(LayGen_128x128::NTHR == 512 && LayGen_128x128::MIN_BLOCKS == 1 && LayGen_128x128::TOTAL_B == 147456u);
  static_assert(MAX_SMEM_BYTES == 147456u);

  CHECK(LayK128_64x64::TOTAL_B * 4 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));
  CHECK(LayK128_128x64::TOTAL_B * 2 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));
  CHECK(LayK128_128x128::TOTAL_B * 1 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));
  CHECK(LayGen_64x64::TOTAL_B * 3 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));
  CHECK(LayGen_128x64::TOTAL_B * 2 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));
  CHECK(LayGen_128x128::TOTAL_B * 1 <= static_cast<uint32_t>(HOPPER_MAX_SMEM));

  // Verify WGMMA SW128B descriptor fields & zero carry across all stages and K-steps.
  CHECK(WGMMA_DESC_SW128_HI == 0x40000040u);
  for (uint32_t st = 0; st < 3u; ++st) {
    const uint32_t stByte = st * LayGen_128x128::STAGE_B;
    for (uint32_t tileOff : {0u, 8192u, LayGen_128x128::SA_B, LayGen_128x128::SA_B + 8192u,
                             LayGen_128x128::SA_B + LayGen_128x128::SB_B,
                             LayGen_128x128::SA_B + LayGen_128x128::SB_B + 8192u}) {
      const uint32_t addr = stByte + tileOff;
      CHECK((addr % 1024u) == 0u);
      const uint32_t loBase = wgmmaDescSw128Lo(tileOff);
      const uint32_t loSum = loBase + (stByte >> 4);
      CHECK(loSum == wgmmaDescSw128Lo(addr));
      for (uint32_t kOff : {0u, 32u, 64u, 96u}) {
        const uint32_t kLo = loSum + (kOff >> 4);
        CHECK((kLo & 0x3fffu) == (((addr + kOff) >> 4) & 0x3fffu));
        CHECK((kLo >> 16) == 1u);
      }
      const uint64_t full = wgmmaDescSw128(addr);
      CHECK(((full >> 62) & 3ull) == 1ull);
      CHECK(((full >> 32) & 0x3fffull) == 64ull);
      CHECK(((full >> 16) & 0x3fffull) == 1ull);
    }
  }
}

void testSwizzle128BijectionAndBanks() {
  std::vector<int> seen(128 * 128, 0);
  for (uint32_t row = 0; row < 128u; ++row) {
    std::set<uint32_t> rowBankGroups;
    for (uint32_t c16 = 0; c16 < 8u; ++c16) {
      const uint32_t off = swz128Chunk16(row, c16);
      CHECK(off == swz128Byte(row, c16 * 16u));
      CHECK(off >= row * 128u && off + 16u <= (row + 1u) * 128u);
      for (uint32_t b = 0; b < 16u; ++b) {
        CHECK(swz128Byte(row, c16 * 16u + b) == off + b);
        ++seen[off + b];
      }
      rowBankGroups.insert((off / 16u) % 8u);
    }
    CHECK(rowBankGroups.size() == 8u);
  }
  for (int v : seen) CHECK(v == 1);

  for (uint32_t c16 = 0; c16 < 8u; ++c16) {
    std::set<uint32_t> colBankGroups;
    for (uint32_t row = 0; row < 8u; ++row) {
      colBankGroups.insert((swz128Chunk16(row, c16) / 16u) % 8u);
    }
    CHECK(colBankGroups.size() == 8u);
  }
}

void testInterleaved4WeightLayoutAndPassStride() {
  // Ground-truth interleave4ToHalfK row mapping for I up to 3584.
  for (int I : {64, 256, 512, 1536, 1792, 2688, 3072, 3584}) {
    std::vector<int> seen(2 * I, 0);
    for (int n = 0; n < I; ++n) {
      const int g = n / 4;
      const int l = n % 4;
      const int expectedW1 = g * 8 + l;
      const int expectedW2 = g * 8 + 4 + l;
      const int gotW1 = interleaved4W1Row(n);
      const int gotW2 = interleaved4W2Row(n);
      CHECK(gotW1 == expectedW1);
      CHECK(gotW2 == expectedW2);
      CHECK(gotW2 == gotW1 + 4);
      ++seen[gotW1];
      ++seen[gotW2];
    }
    for (int v : seen) CHECK(v == 1);
  }

  // Verify constant pass stride 2 * R_STEP across all 3 R_STEP values (16, 32, 64).
  for (int rStep : {16, 32, 64}) {
    for (int n0 : {0, 64, 128, 512, 1792}) {
      for (int r0 = 0; r0 < rStep; ++r0) {
        const int baseW1 = interleaved4W1Row(n0 + r0);
        for (int p = 0; p < 4; ++p) {
          const int n = n0 + r0 + p * rStep;
          CHECK(interleaved4W1Row(n) == baseW1 + p * 2 * rStep);
          CHECK(interleaved4W2Row(n) == baseW1 + p * 2 * rStep + 4);
        }
      }
    }
  }
}

void testEpilogueSwizzleBijectionAndZeroBankConflicts() {
  for (uint32_t bn : {64u, 128u}) {
    const uint32_t bm = (bn == 128u) ? 128u : 128u;
    std::vector<int> seen(bm * bn, 0);

    // 1. Writer bank-conflict check across all 32 lanes of a warp for every (wgM, wgN, warp, j, halfRow).
    const uint32_t nWgN = bn / 64u;
    for (uint32_t wgM = 0; wgM < bm / 64u; ++wgM) {
      for (uint32_t wgN = 0; wgN < nWgN; ++wgN) {
        for (uint32_t warp = 0; warp < 4u; ++warp) {
          for (uint32_t j = 0; j < 8u; ++j) {
            std::set<uint32_t> banksA, banksB;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
              const uint32_t gq = lane >> 2;
              const uint32_t t = lane & 3u;
              const uint32_t rA = wgM * 64u + warp * 16u + gq;
              const uint32_t rB = rA + 8u;
              const uint32_t idxA0 = epiSwzHalf(rA, bn, wgN * 64u, j, t, 0u);
              const uint32_t idxA1 = epiSwzHalf(rA, bn, wgN * 64u, j, t, 1u);
              const uint32_t idxB0 = epiSwzHalf(rB, bn, wgN * 64u, j, t, 0u);
              const uint32_t idxB1 = epiSwzHalf(rB, bn, wgN * 64u, j, t, 1u);
              CHECK(idxA1 == idxA0 + 1u && idxB1 == idxB0 + 1u);
              ++seen[idxA0]; ++seen[idxA1];
              ++seen[idxB0]; ++seen[idxB1];
              banksA.insert((idxA0 * 2u / 4u) % 32u);
              banksB.insert((idxB0 * 2u / 4u) % 32u);
            }
            CHECK(banksA.size() == 32u);
            CHECK(banksB.size() == 32u);
          }
        }
      }
    }
    for (int v : seen) CHECK(v == 1);

    // 2. Reader LDS.128 bank-conflict check across 8 consecutive chunks in any row/subN.
    for (uint32_t r = 0; r < bm; ++r) {
      for (uint32_t subN = 0; subN < bn; subN += 64u) {
        std::set<uint32_t> banks;
        for (uint32_t j = 0; j < 8u; ++j) {
          const uint32_t jSwz = j ^ (r & 7u);
          const uint32_t smemHalf = r * bn + subN + (jSwz << 3);
          const uint32_t baseBank = (smemHalf * 2u / 4u) % 32u;
          for (uint32_t b = 0; b < 4u; ++b) banks.insert((baseBank + b) % 32u);
        }
        CHECK(banks.size() == 32u);
      }
    }
  }
}

void testWgmmaAccBijection() {
  std::vector<int> seen(64 * 64, 0);
  for (int tid = 0; tid < 128; ++tid) {
    for (int reg = 0; reg < 32; ++reg) {
      const WgmmaCoord c = wgmmaAccCoord(tid, reg);
      CHECK(c.row >= 0 && c.row < 64 && c.col >= 0 && c.col < 64);
      ++seen[c.row * 64 + c.col];
    }
  }
  for (int v : seen) CHECK(v == 1);
}

void testCtaSwizzleBijection() {
  const std::vector<std::pair<int, int>> grids = {
    {1, 1}, {1, 8}, {8, 1}, {1, 24}, {24, 1},
    {4, 3}, {7, 7}, {8, 8}, {9, 7}, {7, 9},
    {12, 24}, {14, 24}, {24, 24}, {28, 3}, {48, 3},
    {56, 36}, {2, 189}, {4, 284}, {21, 24}, {31, 19}
  };
  for (auto [gridN, gridM] : grids) {
    std::vector<int> seen(static_cast<size_t>(gridM) * static_cast<size_t>(gridN), 0);
    for (int by = 0; by < gridM; ++by) {
      for (int bx = 0; bx < gridN; ++bx) {
        const TileCoord tc = swizzleTile(bx, by, gridN, gridM);
        CHECK(tc.tileM >= 0 && tc.tileM < gridM);
        CHECK(tc.tileN >= 0 && tc.tileN < gridN);
        ++seen[static_cast<size_t>(tc.tileM) * static_cast<size_t>(gridN) + static_cast<size_t>(tc.tileN)];
      }
    }
    for (int v : seen) CHECK(v == 1);
  }
}

void testPolicyEligibilityAndBioEmu2Shapes() {
  // Architecture gating: strictly Hopper sm_90 (cc 9.0).
  CHECK(eligibleDeviceCC(9, 0));
  CHECK(!eligibleDeviceCC(8, 0));
  CHECK(!eligibleDeviceCC(8, 6));
  CHECK(!eligibleDeviceCC(8, 9));
  CHECK(!eligibleDeviceCC(7, 5));
  CHECK(!eligibleDeviceCC(10, 0));
  CHECK(!eligibleDeviceCC(12, 0));
  CHECK(!eligibleDeviceCC(9, 1));

  // Alignment helper.
  CHECK(isAligned16Addr(0u));
  CHECK(isAligned16Addr(256u));
  CHECK(!isAligned16Addr(2u));
  CHECK(!isAligned16Addr(8u));

  // Real BioEmu-2 narrow memory-bound shapes across T = 68, 256, 600, 900 (S=5).
  // 1. atom_block/transition (C=128) — H100 silicon-verified 1.46x-1.88x wins
  CHECK(selectTile(2880, 128, 256) == TileKind::K128_64x64);     // T=68, 2x: 92<132 -> 64x64 (180 CTAs)
  CHECK(selectTile(2880, 128, 512) == TileKind::K128_128x64);    // T=68, 4x: 184 CTAs
  CHECK(selectTile(10400, 128, 256) == TileKind::K128_128x64);   // T=256, 2x: 328 CTAs (128x128 would be 164<264)
  CHECK(selectTile(10400, 128, 512) == TileKind::K128_128x128);  // T=256, 4x: 328>=264
  CHECK(selectTile(24160, 128, 256) == TileKind::K128_128x128);  // T=600, 2x: 378>=264
  CHECK(selectTile(24160, 128, 512) == TileKind::K128_128x128);  // T=600, 4x: 756>=264
  CHECK(selectTile(36320, 128, 512) == TileKind::K128_128x128);  // T=900, 4x: 1136>=264

  // 2. pairwise_conditioner (C=256) — H100 silicon-verified 1.18x-1.48x wins
  CHECK(selectTile(64,    256, 256)  == TileKind::Gen_64x64);    // small rows boundary
  CHECK(selectTile(1024,  256, 512)  == TileKind::Gen_64x64);    // 64<132 -> 64x64 (128 CTAs)
  CHECK(selectTile(2048,  256, 1024) == TileKind::Gen_128x64);   // 256>=132, 128x128 would be 128<264
  CHECK(selectTile(4624,  256, 1024) == TileKind::Gen_128x128);  // T=68: 296>=264
  CHECK(selectTile(65536, 256, 1024) == TileKind::Gen_128x128);  // T=256: 4096>=264

  // 3. Wide compute-bound transitions (C=768 token_block, C=896 q_to_s_mixer) MUST be rejected
  //    so they stay on stock cuBLASLt (H100 ablation: C=768 +34.8ms, C=896 +31.0ms).
  CHECK(selectTile(340,  768, 1536) == TileKind::None);
  CHECK(selectTile(340,  768, 3072) == TileKind::None);
  CHECK(selectTile(1280, 768, 3072) == TileKind::None);
  CHECK(selectTile(3000, 768, 3072) == TileKind::None);
  CHECK(selectTile(4500, 768, 3072) == TileKind::None);
  CHECK(selectTile(340,  896, 1792) == TileKind::None);
  CHECK(selectTile(1280, 896, 1792) == TileKind::None);
  CHECK(selectTile(3000, 896, 1792) == TileKind::None);
  CHECK(selectTile(4500, 896, 3584) == TileKind::None);
  // Other untested C values MUST also be rejected.
  CHECK(selectTile(1024, 64,   256) == TileKind::None);
  CHECK(selectTile(1024, 192,  256) == TileKind::None);
  CHECK(selectTile(1024, 384,  512) == TileKind::None);
  CHECK(selectTile(1024, 512, 1024) == TileKind::None);
  CHECK(selectTile(1024, 1024, 2048) == TileKind::None);

  // Non-multiple-of-128 I (e.g. I=192, 320): must NEVER pick 128x128, picks 64x64 or 128x64 cleanly.
  CHECK(selectTile(30000, 128, 192) == TileKind::K128_128x64);
  CHECK(selectTile(30000, 256, 320) == TileKind::Gen_128x64);
  CHECK(selectTile(64,    128, 192) == TileKind::K128_64x64);
  CHECK(selectTile(64,    256, 192) == TileKind::Gen_64x64);

  // Site bitmask gating (C128 vs C256).
  CHECK(GLU90_ALL_SITES == 3u);
  CHECK(selectTile(24160, 128, 512,  SITE_BIT_C128) != TileKind::None);
  CHECK(selectTile(4624,  256, 1024, SITE_BIT_C128) == TileKind::None);
  CHECK(selectTile(4624,  256, 1024, SITE_BIT_C256) != TileKind::None);
  CHECK(selectTile(24160, 128, 512,  SITE_BIT_C256) == TileKind::None);
  CHECK(selectTile(3000,  768, 3072, GLU90_ALL_SITES) == TileKind::None);
  CHECK(selectTile(3000,  896, 1792, GLU90_ALL_SITES) == TileKind::None);
  CHECK(selectTile(24160, 128, 512,  0u) == TileKind::None);

  // Grid boundary, rows < 64 tail floor, and invalid shapes.
  CHECK(selectTile(0,   128, 256) == TileKind::None);
  CHECK(selectTile(1,   128, 256) == TileKind::None);  // rows < 64 rejected
  CHECK(selectTile(17,  256, 256) == TileKind::None);  // rows < 64 rejected
  CHECK(selectTile(63,  128, 256) == TileKind::None);  // rows < 64 rejected
  CHECK(selectTile(64,  128, 256) == TileKind::K128_64x64);
  CHECK(selectTile(128, 32,  256) == TileKind::None);  // C != 128/256
  CHECK(selectTile(128, 96,  256) == TileKind::None);  // C % 64 != 0
  CHECK(selectTile(128, 128, 32)  == TileKind::None);  // I < 64
  CHECK(selectTile(128, 128, 96)  == TileKind::None);  // I % 64 != 0
  CHECK(selectTile(static_cast<size_t>(MAX_GRID_DIM) * 128u, 128, 256) != TileKind::None);
  CHECK(selectTile(static_cast<size_t>(MAX_GRID_DIM) * 128u + 1u, 128, 256) == TileKind::None);
  CHECK(selectTile(128, 128, MAX_GRID_DIM * 64) != TileKind::None);
  CHECK(selectTile(128, 128, (MAX_GRID_DIM + 1) * 64) == TileKind::None);
  // Rows > 65535*64 (exceeds 64x64 gridY) must safely select 128x64 instead of 64x64 even if I=64.
  const size_t hugeRows = static_cast<size_t>(MAX_GRID_DIM) * 64u + 128u;
  CHECK(selectTile(hugeRows, 128, 64) == TileKind::K128_128x64);
  const GridSpec gsHuge = gridSpecForTile(TileKind::K128_128x64, hugeRows, 64);
  CHECK(gsHuge.gridY <= static_cast<unsigned>(MAX_GRID_DIM) && gsHuge.gridX == 1u);
}

// End-to-end CPU simulation of glu90UpK128K / glu90UpGenK:
//   - Packs fc1/fc2 into exact interleaved-4 half w12 mirror (matching interleave4ToHalfK)
//   - Simulates CTA swizzle, cp.async SW128B loads (with zero-fill on OOB rows),
//     WGMMA m64n64k16 FP32 accumulation (per warpgroup, per lane, per register),
//     fastSilu(gate) * (up / 64) epilogue, bank-conflict-free SMEM staging, and uint4 stores
//   - Compares bit-for-bit against direct FP32-accumulated SwiGLU reference!
template <int BM, int BN, int STAGES>
void simulateAndVerifyTile(size_t rows, int C, int I, uint32_t seed, bool injectNonFinite = false) {
  using L = Glu90Layout<BM, BN, STAGES>;
  CHECK((C % 64) == 0 && (I % BN) == 0);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> distX(-1.5f, 1.5f);
  std::uniform_real_distribution<float> distW(-0.25f, 0.25f);

  std::vector<uint16_t> xH(rows * static_cast<size_t>(C));
  std::vector<uint16_t> w1H(static_cast<size_t>(I) * static_cast<size_t>(C));
  std::vector<uint16_t> w2H(static_cast<size_t>(I) * static_cast<size_t>(C));
  for (auto& v : xH) v = floatToHalfBits(distX(rng));
  for (auto& v : w1H) v = floatToHalfBits(distW(rng));
  for (auto& v : w2H) v = floatToHalfBits(distW(rng));

  if (injectNonFinite && rows >= 3u) {
    // Row 0: NaN in x[0, 0]; Row 1: +Inf in x[1, 0] with positive weight; Row 2: -Inf in x[2, 0].
    xH[0] = floatToHalfBits(std::numeric_limits<float>::quiet_NaN());
    xH[static_cast<size_t>(C)] = floatToHalfBits(std::numeric_limits<float>::infinity());
    xH[2u * static_cast<size_t>(C)] = floatToHalfBits(-std::numeric_limits<float>::infinity());
    for (int n = 0; n < I; ++n) {
      w1H[static_cast<size_t>(n) * static_cast<size_t>(C)] = floatToHalfBits(0.5f);
      w2H[static_cast<size_t>(n) * static_cast<size_t>(C)] = floatToHalfBits(0.5f);
    }
  }

  // Pack interleaved-4 w12 exactly as interleave4ToHalfK does.
  std::vector<uint16_t> w12H(static_cast<size_t>(2 * I) * static_cast<size_t>(C));
  for (int g = 0; g < I / 4; ++g) {
    for (int l = 0; l < 4; ++l) {
      for (int k = 0; k < C; ++k) {
        w12H[(static_cast<size_t>(8 * g + l)) * static_cast<size_t>(C) + static_cast<size_t>(k)] =
            w1H[(static_cast<size_t>(4 * g + l)) * static_cast<size_t>(C) + static_cast<size_t>(k)];
        w12H[(static_cast<size_t>(8 * g + 4 + l)) * static_cast<size_t>(C) + static_cast<size_t>(k)] =
            w2H[(static_cast<size_t>(4 * g + l)) * static_cast<size_t>(C) + static_cast<size_t>(k)];
      }
    }
  }

  // Direct FP32-accumulated reference.
  std::vector<uint16_t> gRef(rows * static_cast<size_t>(I), 0u);
  for (size_t r = 0; r < rows; ++r) {
    for (int n = 0; n < I; ++n) {
      float a = 0.f, b = 0.f;
      for (int k = 0; k < C; ++k) {
        const float xv = halfBitsToFloat(xH[r * static_cast<size_t>(C) + static_cast<size_t>(k)]);
        a += xv * halfBitsToFloat(w1H[static_cast<size_t>(n) * static_cast<size_t>(C) + static_cast<size_t>(k)]);
        b += xv * halfBitsToFloat(w2H[static_cast<size_t>(n) * static_cast<size_t>(C) + static_cast<size_t>(k)]);
      }
      gRef[r * static_cast<size_t>(I) + static_cast<size_t>(n)] =
          floatToHalfBits(fastSiluHost(a) * (b * (1.f / 64.f)));
    }
  }

  // Simulated kernel output initialized with sentinel to verify no OOB/missed writes.
  const uint16_t sentinel = 0x5a5au;
  std::vector<uint16_t> gOut(rows * static_cast<size_t>(I), sentinel);

  const int gridN = I / BN;
  const int gridM = static_cast<int>((rows + static_cast<size_t>(BM) - 1u) / static_cast<size_t>(BM));
  const int kc = C / BK;
  std::vector<uint8_t> smem(L::TOTAL_B, 0u);

  for (int by = 0; by < gridM; ++by) {
    for (int bx = 0; bx < gridN; ++bx) {
      const TileCoord tc = swizzleTile(bx, by, gridN, gridM);
      const size_t m0 = static_cast<size_t>(tc.tileM) * static_cast<size_t>(BM);
      const int n0 = tc.tileN * BN;

      // Per-thread accumulator registers across all NTHR threads of the CTA.
      std::vector<std::array<float, 32>> gateAcc(L::NTHR);
      std::vector<std::array<float, 32>> upAcc(L::NTHR);
      for (int tid = 0; tid < L::NTHR; ++tid) {
        gateAcc[tid].fill(0.f);
        upAcc[tid].fill(0.f);
      }

      // K-stage loop matching ring SMEM SW128B load + WGMMA m64n64k16.
      for (int k = 0; k < kc; ++k) {
        const uint32_t stByte = static_cast<uint32_t>(k % STAGES) * L::STAGE_B;
        const size_t kOff = static_cast<size_t>(k) * static_cast<size_t>(BK);

        // Simulated cp.async.cg.shared.global 16B loads into SW128B SMEM.
        for (int tid = 0; tid < L::NTHR; ++tid) {
          const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
          const uint32_t c16 = static_cast<uint32_t>(tid & 7);
          const size_t c8 = static_cast<size_t>(c16) << 3;
          const uint32_t dBase = swz128Chunk16(r0, c16);
          const uint32_t dA = stByte + dBase;
          const uint32_t dB1 = dA + L::SA_B;
          const uint32_t dB2 = dB1 + L::SB_B;
          const uint32_t passB = static_cast<uint32_t>(L::R_STEP * 128);

          for (int p = 0; p < L::PA; ++p) {
            const size_t r = m0 + static_cast<size_t>(r0) + static_cast<size_t>(p * L::R_STEP);
            uint16_t* dst = reinterpret_cast<uint16_t*>(smem.data() + dA + static_cast<uint32_t>(p) * passB);
            if (r < rows) {
              std::memcpy(dst, &xH[r * static_cast<size_t>(C) + kOff + c8], 16u);
            } else {
              std::memset(dst, 0, 16u);
            }
          }

          const int wRow0 = interleaved4W1Row(n0 + static_cast<int>(r0));
          for (int p = 0; p < L::PB; ++p) {
            const size_t w1Row = static_cast<size_t>(wRow0 + p * 2 * L::R_STEP);
            const size_t w2Row = w1Row + 4u;
            std::memcpy(smem.data() + dB1 + static_cast<uint32_t>(p) * passB,
                        &w12H[w1Row * static_cast<size_t>(C) + kOff + c8], 16u);
            std::memcpy(smem.data() + dB2 + static_cast<uint32_t>(p) * passB,
                        &w12H[w2Row * static_cast<size_t>(C) + kOff + c8], 16u);
          }
        }

        // Simulated SS-mode wgmma.mma_async.m64n64k16 reading SW128B SMEM.
        for (int tid = 0; tid < L::NTHR; ++tid) {
          const int wg = tid >> 7;
          const int tidInWg = tid & 127;
          const int wgM = (BM == 128) ? ((BN == 128) ? (wg >> 1) : wg) : 0;
          const int wgN = (BN == 128) ? (wg & 1) : 0;
          const uint32_t aBase = stByte + static_cast<uint32_t>(wgM) * 8192u;
          const uint32_t b1Base = stByte + L::SA_B + static_cast<uint32_t>(wgN) * 8192u;
          const uint32_t b2Base = stByte + L::SA_B + L::SB_B + static_cast<uint32_t>(wgN) * 8192u;

          for (int reg = 0; reg < 32; ++reg) {
            const WgmmaCoord wc = wgmmaAccCoord(tidInWg, reg);
            float ga = gateAcc[tid][reg];
            float ua = upAcc[tid][reg];
            for (int kk = 0; kk < BK; ++kk) {
              const uint32_t offA = aBase + swz128Byte(static_cast<uint32_t>(wc.row), static_cast<uint32_t>(kk * 2));
              const uint32_t offB1 = b1Base + swz128Byte(static_cast<uint32_t>(wc.col), static_cast<uint32_t>(kk * 2));
              const uint32_t offB2 = b2Base + swz128Byte(static_cast<uint32_t>(wc.col), static_cast<uint32_t>(kk * 2));
              uint16_t ah = 0, b1h = 0, b2h = 0;
              std::memcpy(&ah, smem.data() + offA, 2u);
              std::memcpy(&b1h, smem.data() + offB1, 2u);
              std::memcpy(&b2h, smem.data() + offB2, 2u);
              const float av = halfBitsToFloat(ah);
              ga += av * halfBitsToFloat(b1h);
              ua += av * halfBitsToFloat(b2h);
            }
            gateAcc[tid][reg] = ga;
            upAcc[tid][reg] = ua;
          }
        }
      }

      // Simulated epilogue -> swizzled SMEM staging -> coalesced uint4 global store.
      uint16_t* epiH = reinterpret_cast<uint16_t*>(smem.data());
      constexpr float invS = 1.f / 64.f;
      for (int tid = 0; tid < L::NTHR; ++tid) {
        const int wg = tid >> 7;
        const int wgM = (BM == 128) ? ((BN == 128) ? (wg >> 1) : wg) : 0;
        const int wgN = (BN == 128) ? (wg & 1) : 0;
        const int warpInWg = (tid >> 5) & 3;
        const int lane = tid & 31;
        const int gq = lane >> 2;
        const int t = lane & 3;
        const uint32_t rA = static_cast<uint32_t>(wgM * 64 + warpInWg * 16 + gq);
        const uint32_t rB = rA + 8u;
        const uint32_t nBase = static_cast<uint32_t>(wgN * 64);
        for (uint32_t j = 0; j < 8u; ++j) {
          const float v0 = fastSiluHost(gateAcc[tid][4u * j + 0u]) * (upAcc[tid][4u * j + 0u] * invS);
          const float v1 = fastSiluHost(gateAcc[tid][4u * j + 1u]) * (upAcc[tid][4u * j + 1u] * invS);
          const float v2 = fastSiluHost(gateAcc[tid][4u * j + 2u]) * (upAcc[tid][4u * j + 2u] * invS);
          const float v3 = fastSiluHost(gateAcc[tid][4u * j + 3u]) * (upAcc[tid][4u * j + 3u] * invS);
          epiH[epiSwzHalf(rA, static_cast<uint32_t>(BN), nBase, j, static_cast<uint32_t>(t), 0u)] = floatToHalfBits(v0);
          epiH[epiSwzHalf(rA, static_cast<uint32_t>(BN), nBase, j, static_cast<uint32_t>(t), 1u)] = floatToHalfBits(v1);
          epiH[epiSwzHalf(rB, static_cast<uint32_t>(BN), nBase, j, static_cast<uint32_t>(t), 0u)] = floatToHalfBits(v2);
          epiH[epiSwzHalf(rB, static_cast<uint32_t>(BN), nBase, j, static_cast<uint32_t>(t), 1u)] = floatToHalfBits(v3);
        }
      }

      constexpr int VPR = BN / 8;
      constexpr int TOT_V = BM * VPR;
      constexpr int VPR_SHIFT = (BN == 128) ? 4 : 3;
      constexpr int VPR_MASK = VPR - 1;
      for (int tid = 0; tid < L::NTHR; ++tid) {
        for (int q = tid; q < TOT_V; q += L::NTHR) {
          const uint32_t r = static_cast<uint32_t>(q >> VPR_SHIFT);
          const uint32_t jAll = static_cast<uint32_t>(q & VPR_MASK);
          const size_t rowG = m0 + static_cast<size_t>(r);
          if (rowG < rows) {
            const uint32_t subN = jAll & ~7u;
            const uint32_t j = jAll & 7u;
            const uint32_t jSwz = j ^ (r & 7u);
            const uint32_t smemHalf = r * static_cast<uint32_t>(BN) + ((subN | jSwz) << 3);
            std::memcpy(&gOut[rowG * static_cast<size_t>(I) + static_cast<size_t>(n0) + (static_cast<size_t>(jAll) << 3)],
                        &epiH[smemHalf], 16u);
          }
        }
      }
    }
  }

  for (size_t idx = 0; idx < gOut.size(); ++idx) {
    const float refF = halfBitsToFloat(gRef[idx]);
    const float outF = halfBitsToFloat(gOut[idx]);
    if (std::isnan(refF)) {
      CHECK(std::isnan(outF));
    } else if (std::isinf(refF)) {
      CHECK(std::isinf(outF) && std::signbit(refF) == std::signbit(outF));
    } else {
      CHECK(gOut[idx] == gRef[idx]);
    }
  }
}

void testEndToEndKernelSimulation() {
  // All 6 tile variants across M-tails (1, 17, 63, 65, 127, 129, 137) and multiple C/I shapes.
  simulateAndVerifyTile<64,  64,  2>(1,   128, 64,  101u);
  simulateAndVerifyTile<64,  64,  2>(63,  128, 128, 102u);
  simulateAndVerifyTile<64,  64,  2>(65,  128, 192, 103u);
  simulateAndVerifyTile<128, 64,  2>(127, 128, 192, 104u);
  simulateAndVerifyTile<128, 64,  2>(129, 128, 128, 105u);
  simulateAndVerifyTile<128, 128, 2>(137, 128, 256, 106u);

  simulateAndVerifyTile<64,  64,  3>(17,  64,  64,  201u);   // kc == 1 edge case!
  simulateAndVerifyTile<64,  64,  3>(71,  192, 192, 202u);   // kc == 3
  simulateAndVerifyTile<128, 64,  3>(131, 256, 192, 203u);   // kc == 4
  simulateAndVerifyTile<128, 128, 3>(135, 256, 256, 204u);   // kc == 4, 4 WGs

  // NaN / +Inf / -Inf propagation through WGMMA + fastSiluF + half2 packing.
  simulateAndVerifyTile<64,  64,  2>(5,   128, 64,  301u, true);
  simulateAndVerifyTile<128, 128, 3>(5,   192, 128, 302u, true);
}

#if LF_BE2_GLU_SM90_ENV
std::string readTmpFile(FILE* f) {
  std::fflush(f);
  std::rewind(f);
  std::string out;
  char buf[256];
  size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0u) {
    out.append(buf, n);
  }
  return out;
}

void testEnvSwitchAndLatch() {
  struct BoolCase {
    const char* raw;
    bool defVal;
    bool expectVal;
    bool expectWarn;
  };
  const BoolCase boolCases[] = {
    {nullptr,     true,  true,  false},  // unset default-ON
    {nullptr,     false, false, false},  // unset default-OFF
    {"0",         true,  false, false},
    {"1",         false, true,  false},
    {"  1 \t\n",  false, true,  false},  // whitespace trim
    {"\t0\r\n",   true,  false, false},
    {"+0",        true,  false, false},
    {"-0",        true,  false, false},
    {"000",       true,  false, false},
    {"+1",        false, true,  false},
    {"-1",        false, true,  false},
    {"42",        false, true,  false},
    {"true",      false, true,  false},
    {"TRUE",      false, true,  false},
    {"  TrUe  ",  false, true,  false},
    {"false",     true,  false, false},
    {"FALSE",     true,  false, false},
    {"on",        false, true,  false},
    {"OFF",       true,  false, false},
    {"YeS",       false, true,  false},
    {"nO",        true,  false, false},
    {"Enable",    false, true,  false},
    {"DISABLE",   true,  false, false},
    // Present-but-empty or unrecognized MUST fail closed (false) + emit warning!
    {"",          true,  false, true},
    {"   \t\n ",  true,  false, true},
    {"0x0",       true,  false, true},
    {"0x1",       true,  false, true},
    {"1foo",      true,  false, true},
    {"abc",       true,  false, true},
    {"1.0",       true,  false, true},
    {"+",         true,  false, true},
    {"-",         true,  false, true},
    {"99999999999999999999999999999", true, false, true},  // int64 overflow
  };
  for (const auto& c : boolCases) {
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    const bool got = parseEnvBool(c.raw, c.defVal, "BE2_GLU_SM90", tmp);
    const std::string warn = readTmpFile(tmp);
    std::fclose(tmp);
    CHECK(got == c.expectVal);
    if (c.expectWarn) {
      CHECK(!warn.empty());
      CHECK(warn.find("BE2_GLU_SM90") != std::string::npos);
    } else {
      CHECK(warn.empty());
    }
  }

  // Mask parser (BE2_GLU_SM90_SITES): valid 0..15, empty/negative/hex/out-of-range fail closed (0) + warning.
  struct MaskCase {
    const char* raw;
    uint32_t defVal;
    uint32_t maxVal;
    uint32_t expectVal;
    bool expectWarn;
  };
  const MaskCase maskCases[] = {
    {nullptr,   15u, 15u, 15u, false},
    {"0",       15u, 15u,  0u, false},
    {"1",       15u, 15u,  1u, false},
    {"  7 \t",  15u, 15u,  7u, false},
    {"+15",     15u, 15u, 15u, false},
    {"",        15u, 15u,  0u, true},
    {"   ",     15u, 15u,  0u, true},
    {"-1",      15u, 15u,  0u, true},
    {"16",      15u, 15u,  0u, true},
    {"0xf",     15u, 15u,  0u, true},
    {"1foo",    15u, 15u,  0u, true},
    {"9",        3u,  3u,  0u, true},  // single digit > maxVal (unsigned underflow regression check!)
    {"99999999999999999999", 15u, 15u, 0u, true},
  };
  for (const auto& c : maskCases) {
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    const uint32_t got = parseEnvMask(c.raw, c.defVal, c.maxVal, "BE2_GLU_SM90_SITES", tmp);
    const std::string warn = readTmpFile(tmp);
    std::fclose(tmp);
    CHECK(got == c.expectVal);
    if (c.expectWarn) {
      CHECK(!warn.empty());
      CHECK(warn.find("BE2_GLU_SM90_SITES") != std::string::npos);
    } else {
      CHECK(warn.empty());
    }
  }

  // Process-once latch verification (mirrors enabled() in glu90_tu.cu).
  CHECK(setenv("BE2_GLU_SM90_TEST_LATCH", "  off  ", 1) == 0);
  auto latchedFn = []() -> bool {
    static const bool v = parseEnvBool(std::getenv("BE2_GLU_SM90_TEST_LATCH"), true,
                                       "BE2_GLU_SM90_TEST_LATCH", nullptr);
    return v;
  };
  CHECK(latchedFn() == false);
  CHECK(setenv("BE2_GLU_SM90_TEST_LATCH", "1", 1) == 0);
  CHECK(latchedFn() == false);  // must remain latched!
  CHECK(unsetenv("BE2_GLU_SM90_TEST_LATCH") == 0);
}
#endif  // LF_BE2_GLU_SM90_ENV

}  // namespace

int main() {
  testLayoutsAndOccupancy();
  testSwizzle128BijectionAndBanks();
  testInterleaved4WeightLayoutAndPassStride();
  testEpilogueSwizzleBijectionAndZeroBankConflicts();
  testWgmmaAccBijection();
  testCtaSwizzleBijection();
  testPolicyEligibilityAndBioEmu2Shapes();
  testEndToEndKernelSimulation();
#if LF_BE2_GLU_SM90_ENV
  testEnvSwitchAndLatch();
#endif

  const char* mode = (LF_BE2_GLU_SM90 == 0) ? "default-OFF"
                   : (LF_BE2_GLU_SM90_ENV == 0) ? "opt-in-ON-compile-only"
                                                : "opt-in-ON+env-ablation";
  std::printf("PASS: test_glu90 (LF_BE2_GLU_SM90=%d, LF_BE2_GLU_SM90_ENV=%d, mode=%s)\n",
              LF_BE2_GLU_SM90, LF_BE2_GLU_SM90_ENV, mode);
  return 0;
}

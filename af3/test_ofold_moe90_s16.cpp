// Pure C++17 triple-state host unit tests for Wave-19A OFold Hopper compact YbS16 MoE (LF_OFOLD_MOE90_S16).
// Tests:
//   - All 3 compile states: 0/0 (default OFF), 1/0 (compile-time ON, 0 getenv), 1/1 (runtime env latch)
//   - DownS16SmemLayout SMEM/occupancy invariants (<= 128 KiB, zero carveout churn)
//   - Exhaustive epiDownS16SwzIdx / epiDownS16LoadOff bijection & 0-bank-conflict checks
//   - Exact perRow reduction and page growth across Pair (512->256), Token (768->384), Atom (128->64), Narrow (192->64)
//   - Bit-exact host simulation of groupedDown90S16K (WGMMA thread layout + 4-lane quad shuffle + magic +12582912.f
//     pack + swizzled SMEM) vs groupedDown80F16S16W6K and FP32 combine reference across odd/boundary row counts,
//     all-zero rows, tiny subnormals, large peaks (no FP16 overflow), mixed-range 64-col groups, padding rows, NaN/Inf
//   - Fail-closed env parser and lock-free process-once latch
//
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_ofold_moe90_s16.cpp -o /tmp/t && /tmp/t
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_OFOLD_MOE90_S16=1 af3/test_ofold_moe90_s16.cpp -o /tmp/t && /tmp/t
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_OFOLD_MOE90_S16=1 -DLF_OFOLD_MOE90_S16_ENV=1 af3/test_ofold_moe90_s16.cpp -o /tmp/t && /tmp/t
#undef NDEBUG
#include "src/ofold_moe90_policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

using namespace ofo::moe90;

#if LF_OFOLD_MOE90_S16
namespace {

uint32_t floatToBits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float bitsToFloat(uint32_t u) {
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint32_t absBitsRef(float v) {
  return floatToBits(v) & 0x7fffffffu;
}

// Exact bit-accurate host mirror of packS16x2_90 (magic +12582912.f RN-even + __byte_perm).
int16_t packS16OneMagic(float x) {
  const float clamped = std::fmin(S16_MAX_Q, std::fmax(-S16_MAX_Q, x));
  const float shifted = clamped + 12582912.f;
  const uint32_t bits = floatToBits(shifted);
  return static_cast<int16_t>(bits & 0xffffu);
}

uint32_t packS16x2Magic(float a, float b) {
  const uint32_t b0 = floatToBits(std::fmin(S16_MAX_Q, std::fmax(-S16_MAX_Q, a)) + 12582912.f);
  const uint32_t b1 = floatToBits(std::fmin(S16_MAX_Q, std::fmax(-S16_MAX_Q, b)) + 12582912.f);
  return (b0 & 0xffffu) | ((b1 & 0xffffu) << 16);
}

void testSmemLayoutsAndOccupancy() {
  static_assert(DownS16_128x128Layout::NTHR == 256 && DownS16_128x128Layout::MIN_BLOCKS == 2);
  static_assert(DownS16_128x128Layout::TOTAL_B == Down128x128Layout::TOTAL_B);
  static_assert(DownS16_128x128Layout::TOTAL_B == 98816u && DownS16_128x128Layout::TOTAL_B <= 131072u);
  static_assert(DownS16_128x128Layout::NG64 == 2);
  static_assert(DownS16_128x128Layout::EPI_S16_B == 32768u && DownS16_128x128Layout::EPI_SC_B == 1024u);
  static_assert(DownS16_128x128Layout::EPI_TOTAL_B == 33792u && DownS16_128x128Layout::EPI_TOTAL_B <= DownS16_128x128Layout::RING_B);

  static_assert(DownS16_64x128Layout::NTHR == 128 && DownS16_64x128Layout::MIN_BLOCKS == 3);
  static_assert(DownS16_64x128Layout::TOTAL_B == Down64x128Layout::TOTAL_B);
  static_assert(DownS16_64x128Layout::TOTAL_B == 73984u && DownS16_64x128Layout::TOTAL_B <= 131072u);
  static_assert(DownS16_64x128Layout::NG64 == 2);
  static_assert(DownS16_64x128Layout::EPI_S16_B == 16384u && DownS16_64x128Layout::EPI_SC_B == 512u);

  static_assert(DownS16_64x64Layout::NTHR == 128 && DownS16_64x64Layout::MIN_BLOCKS == 4);
  static_assert(DownS16_64x64Layout::TOTAL_B == Down64x64Layout::TOTAL_B);
  static_assert(DownS16_64x64Layout::TOTAL_B == 49408u && DownS16_64x64Layout::TOTAL_B <= 131072u);
  static_assert(DownS16_64x64Layout::NG64 == 1);
  static_assert(DownS16_64x64Layout::EPI_S16_B == 8192u && DownS16_64x64Layout::EPI_SC_B == 256u);
}

template <int BM, int BN>
void testEpilogueSwizzleAndBankConflicts() {
  using L = DownS16SmemLayout<BM, BN, 3>;
  constexpr int NG64 = L::NG64;
  constexpr int NWG = L::NWG;

  // 1. Verify WGMMA store -> swizzled epiS16 is a complete bijection onto [0 .. BM*BN - 1].
  std::vector<int> epi(static_cast<size_t>(BM) * static_cast<size_t>(BN), -1);
  for (int wg = 0; wg < NWG; ++wg) {
    for (int tidInWg = 0; tidInWg < 128; ++tidInWg) {
      const int warpInWg = (tidInWg >> 5) & 3;
      const int lane = tidInWg & 31;
      const int g = lane >> 2;
      const int t = lane & 3;
      const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16 + g);
      const uint32_t rB = rA + 8u;
      for (int grp = 0; grp < NG64; ++grp) {
        for (uint32_t jj = 0; jj < 8u; ++jj) {
          const int j = grp * 8 + static_cast<int>(jj);
          const WgmmaCoord c0 = wgmmaAccCoord(tidInWg, 4 * j + 0);
          const WgmmaCoord c1 = wgmmaAccCoord(tidInWg, 4 * j + 1);
          const WgmmaCoord c2 = wgmmaAccCoord(tidInWg, 4 * j + 2);
          const WgmmaCoord c3 = wgmmaAccCoord(tidInWg, 4 * j + 3);
          assert(wg * 64 + c0.row == static_cast<int>(rA));
          assert(wg * 64 + c1.row == static_cast<int>(rA));
          assert(wg * 64 + c2.row == static_cast<int>(rB));
          assert(wg * 64 + c3.row == static_cast<int>(rB));
          assert(c1.col == c0.col + 1 && c3.col == c2.col + 1 && c0.col == c2.col);
          assert(c0.col == grp * 64 + static_cast<int>(jj) * 8 + t * 2);

          const uint32_t iA0 = epiDownS16SwzIdx(rA, BN, static_cast<uint32_t>(grp), jj, static_cast<uint32_t>(t), 0u);
          const uint32_t iA1 = epiDownS16SwzIdx(rA, BN, static_cast<uint32_t>(grp), jj, static_cast<uint32_t>(t), 1u);
          const uint32_t iB0 = epiDownS16SwzIdx(rB, BN, static_cast<uint32_t>(grp), jj, static_cast<uint32_t>(t), 0u);
          const uint32_t iB1 = epiDownS16SwzIdx(rB, BN, static_cast<uint32_t>(grp), jj, static_cast<uint32_t>(t), 1u);
          assert(iA1 == iA0 + 1u && iB1 == iB0 + 1u);
          assert((iA0 & 1u) == 0u && (iB0 & 1u) == 0u);  // 4-byte aligned for uint32_t store
          assert(epi[iA0] == -1 && epi[iA1] == -1 && epi[iB0] == -1 && epi[iB1] == -1);
          epi[iA0] = static_cast<int>(rA) * BN + c0.col;
          epi[iA1] = static_cast<int>(rA) * BN + c1.col;
          epi[iB0] = static_cast<int>(rB) * BN + c2.col;
          epi[iB1] = static_cast<int>(rB) * BN + c3.col;
        }
      }
    }
  }
  for (int v : epi) assert(v >= 0);

  // 2. Verify STS.32 bank conflicts = 0 for every warp, grp, jj, on both rA and rB.
  for (int wg = 0; wg < NWG; ++wg) {
    for (int warpInWg = 0; warpInWg < 4; ++warpInWg) {
      for (int grp = 0; grp < NG64; ++grp) {
        for (uint32_t jj = 0; jj < 8u; ++jj) {
          std::set<uint32_t> banksA, banksB;
          for (int lane = 0; lane < 32; ++lane) {
            const uint32_t g = static_cast<uint32_t>(lane >> 2);
            const uint32_t t = static_cast<uint32_t>(lane & 3);
            const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16) + g;
            const uint32_t rB = rA + 8u;
            const uint32_t bA = (epiDownS16SwzIdx(rA, BN, static_cast<uint32_t>(grp), jj, t, 0u) * 2u / 4u) & 31u;
            const uint32_t bB = (epiDownS16SwzIdx(rB, BN, static_cast<uint32_t>(grp), jj, t, 0u) * 2u / 4u) & 31u;
            banksA.insert(bA);
            banksB.insert(bB);
          }
          assert(banksA.size() == 32u && banksB.size() == 32u);
        }
      }
    }
  }

  // 3. Verify uint4 LDS.128 recovers exact linear (r, c .. c+7) with 0 bank conflicts per 8-thread wavefront.
  constexpr int VPR = BN / 8;
  for (uint32_t r = 0; r < static_cast<uint32_t>(BM); ++r) {
    for (uint32_t grp = 0; grp < static_cast<uint32_t>(NG64); ++grp) {
      std::set<uint32_t> banks;
      for (uint32_t jj = 0; jj < 8u; ++jj) {
        const uint32_t j = grp * 8u + jj;
        const uint32_t off = epiDownS16LoadOff(r, BN, j);
        assert((off * 2u) % 16u == 0u);
        const uint32_t baseBank = (off * 2u / 4u) & 31u;
        for (uint32_t k = 0; k < 4u; ++k) banks.insert((baseBank + k) & 31u);
        const int c = static_cast<int>(j << 3);
        for (int b = 0; b < 8; ++b) {
          assert(epi[off + static_cast<uint32_t>(b)] == static_cast<int>(r) * BN + c + b);
        }
      }
      assert(banks.size() == 32u);
    }
  }
  assert(VPR == NG64 * 8);

  // 4. Verify epiSc store (t==0) & read (tid < BM) have 0 bank conflicts.
  for (int wg = 0; wg < NWG; ++wg) {
    for (int warpInWg = 0; warpInWg < 4; ++warpInWg) {
      for (int grp = 0; grp < NG64; ++grp) {
        std::set<uint32_t> banksA, banksB;
        for (int g = 0; g < 8; ++g) {
          const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16 + g);
          const uint32_t rB = rA + 8u;
          banksA.insert((rA * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)) & 31u);
          banksB.insert((rB * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)) & 31u);
        }
        assert(banksA.size() == 8u && banksB.size() == 8u);
      }
    }
  }
  if constexpr (BN == 128) {
    for (int hw = 0; hw < BM / 16; ++hw) {
      std::set<uint32_t> banks;
      for (int k = 0; k < 16; ++k) {
        const uint32_t idx = static_cast<uint32_t>((hw * 16 + k) * 2);
        banks.insert(idx & 31u);
        banks.insert((idx + 1u) & 31u);
      }
      assert(banks.size() == 32u);
    }
  }
}

void testPageGrowthAndPolicy() {
  // Pair MoE (C=512, Hd=256), V3 path (hasXph=true) at T=600 (P=360,000).
  const MoePagePlan pairF32 = computeMoePagePlan(360000u, 512, 256, false, true);
  const MoePagePlan pairS16 = computeMoePagePlan(360000u, 512, 256, true, true);
  assert(pairF32.perRow == 19032u && pairF32.page == 9457u);
  assert(pairS16.perRow == 12088u && pairS16.page == 15572u);
  const size_t pagesF32 = (360000u + pairF32.page - 1u) / pairF32.page;
  const size_t pagesS16 = (360000u + pairS16.page - 1u) / pairS16.page;
  assert(pagesF32 == 39u && pagesS16 == 24u);

  // Pair MoE (C=512, Hd=256), Direct-Half path (hasXph=false).
  const MoePagePlan pairHalfF32 = computeMoePagePlan(360000u, 512, 256, false, false);
  const MoePagePlan pairHalfS16 = computeMoePagePlan(360000u, 512, 256, true, false);
  assert(pairHalfF32.perRow == 18008u && pairHalfF32.page == 9994u);
  assert(pairHalfS16.perRow == 11064u && pairHalfS16.page == 17013u);

  // Token MoE (C=768, Hd=384), V3 path.
  const MoePagePlan tokF32 = computeMoePagePlan(65536u, 768, 384, false, true);
  const MoePagePlan tokS16 = computeMoePagePlan(65536u, 768, 384, true, true);
  assert(tokF32.perRow == 28504u && tokF32.page == 5940u);
  assert(tokS16.perRow == 18088u && tokS16.page == 10046u);

  // Atom MoE (C=128, Hd=64), V3 path.
  const MoePagePlan atomF32 = computeMoePagePlan(65536u, 128, 64, false, true);
  const MoePagePlan atomS16 = computeMoePagePlan(65536u, 128, 64, true, true);
  assert(atomF32.perRow == 4824u && atomF32.page == 16384u);
  assert(atomS16.perRow == 3088u && atomS16.page == 32768u);

  // Verify actual allocated scratch stays within 192 MiB budget across all OFold MoE shapes.
  const std::array<std::pair<int, int>, 5> shapes = {{{512, 256}, {768, 384}, {384, 192}, {128, 64}, {192, 64}}};
  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  for (auto [C, Hd] : shapes) {
    const MoePagePlan pl = computeMoePagePlan(1000000u, C, Hd, true, true);
    assert(pl.page > 0u);
    const int maxBm = chooseDownS16BmHopper(pl.page, C, Hd);
    assert(maxBm == 64 || maxBm == 128);
    assert(chooseDownBnHopper(maxBm, C) != 0);
    const size_t maxSlots = ((pl.page * S16_TOPK + static_cast<size_t>(S16_NE) * maxBm + maxBm - 1u) / maxBm) * maxBm;
    const size_t maxTileCap = (pl.page * S16_TOPK + static_cast<size_t>(S16_NE) * 16u + 15u) / 16u;
    const size_t maxNumN = static_cast<size_t>((C + 63) / 64);
    const size_t iBytes = (align64(static_cast<size_t>(3 * S16_NE + 1) + maxTileCap) +
                           align64(pl.page * S16_TOPK) + align64(maxSlots)) * 4u;
    const size_t fBytes = (align64(pl.page * S16_TOPK) + align64(maxSlots * maxNumN)) * 4u;
    const size_t s16Bytes = align64(maxSlots * static_cast<size_t>(C)) * 2u;
    const size_t hBytes = (align64(pl.page * static_cast<size_t>(C)) +
                           align64(std::max(pl.page * static_cast<size_t>(Hd), maxSlots * static_cast<size_t>(Hd)))) * 2u;
    assert(iBytes + fBytes + s16Bytes + hBytes <= S16_SCRATCH_CAP);
  }

  // Eligibility & monotonic BM checks (including tiny tail pages np < 192).
  assert(eligibleDownS16Call(192u, 512, 256, true));
  assert(eligibleDownS16Call(360000u, 768, 384, true));
  assert(eligibleDownS16Call(1000u, 128, 64, true));
  assert(eligibleDownS16Call(1000u, 192, 64, true));
  assert(!eligibleDownS16Call(191u, 512, 256, true));   // T=68 Token MoE (P=68) excluded
  assert(!eligibleDownS16Call(68u, 768, 384, true));
  assert(!eligibleDownS16Call(1000u, 512, 256, false)); // misaligned W3 excluded
  assert(!eligibleDownS16Call(1000u, 64, 32, true));    // fusedSmall excluded
  assert(!eligibleDownS16Call(1000u, 64, 16, true));    // fusedSmall excluded
  assert(!eligibleDownS16Call(1000u, 96, 64, true));    // C % 64 != 0 excluded
  assert(!eligibleDownS16Call(1000u, 512, 32, true));   // Hd % 64 != 0 excluded

  for (auto [C, Hd] : shapes) {
    int prev = 0;
    for (size_t np : {size_t(1), size_t(7), size_t(63), size_t(64), size_t(191), size_t(192),
                      size_t(1500), size_t(3500), size_t(3501), size_t(15572)}) {
      const int bm = chooseDownS16BmHopper(np, C, Hd);
      assert(bm == 64 || bm == 128);
      assert(bm >= prev);
      const int bn = chooseDownBnHopper(bm, C);
      assert(bn == ((C % 128 == 0) ? 128 : 64));
      assert(eligibleDownShape(bm, C, Hd, 64u));
      prev = bm;
    }
  }
}

// Host bit-accurate simulation of groupedDown90S16K epilogue (WGMMA thread ownership +
// 4-lane quad shuffle reduction + packS16x2_90 + swizzled SMEM + uint4 store + yScale store).
template <int BM, int BN>
void simGroupedDown90S16Tile(const float* tileAcc, int N, int n0, int tile,
                             const int* slotPos, int16_t* outS16, float* yScale) {
  using L = DownS16SmemLayout<BM, BN, 3>;
  constexpr int NG64 = L::NG64;
  constexpr int NWG = L::NWG;

  std::vector<int> rows(BM);
  for (int r = 0; r < BM; ++r) rows[r] = slotPos[tile * BM + r];

  // Collect per-thread WGMMA register files acc[tid][BN/2].
  constexpr int ACC_N = BN / 2;
  std::vector<std::array<float, ACC_N>> regAcc(L::NTHR);
  for (int tid = 0; tid < L::NTHR; ++tid) {
    const int wg = (BM == 128) ? (tid >> 7) : 0;
    const int tidInWg = tid & 127;
    for (int rIdx = 0; rIdx < ACC_N; ++rIdx) {
      const WgmmaCoord c = wgmmaAccCoord(tidInWg, rIdx);
      regAcc[tid][rIdx] = tileAcc[(wg * 64 + c.row) * BN + c.col];
    }
  }

  std::vector<int16_t> epiS16(static_cast<size_t>(BM) * static_cast<size_t>(BN), 0);
  std::vector<float> epiSc(static_cast<size_t>(BM) * static_cast<size_t>(NG64), 0.f);

  // Per-warp 4-lane quad reduction + pack into swizzled epiS16 + epiSc.
  for (int wg = 0; wg < NWG; ++wg) {
    for (int warpInWg = 0; warpInWg < 4; ++warpInWg) {
      for (int grp = 0; grp < NG64; ++grp) {
        // Compute local muA, muB for all 32 lanes.
        uint32_t muA[32], muB[32];
        for (int lane = 0; lane < 32; ++lane) {
          const int tid = wg * 128 + warpInWg * 32 + lane;
          uint32_t a = 0u, b = 0u;
          for (int jj = 0; jj < 8; ++jj) {
            const int j = grp * 8 + jj;
            a = std::max(a, std::max(absBitsRef(regAcc[tid][4 * j + 0]), absBitsRef(regAcc[tid][4 * j + 1])));
            b = std::max(b, std::max(absBitsRef(regAcc[tid][4 * j + 2]), absBitsRef(regAcc[tid][4 * j + 3])));
          }
          muA[lane] = a;
          muB[lane] = b;
        }
        // __shfl_xor_sync(..., 1) then __shfl_xor_sync(..., 2).
        uint32_t tmpA[32], tmpB[32];
        for (int lane = 0; lane < 32; ++lane) {
          tmpA[lane] = std::max(muA[lane], muA[lane ^ 1]);
          tmpB[lane] = std::max(muB[lane], muB[lane ^ 1]);
        }
        for (int lane = 0; lane < 32; ++lane) {
          muA[lane] = std::max(tmpA[lane], tmpA[lane ^ 2]);
          muB[lane] = std::max(tmpB[lane], tmpB[lane ^ 2]);
        }
        for (int lane = 0; lane < 32; ++lane) {
          const int tid = wg * 128 + warpInWg * 32 + lane;
          const uint32_t g = static_cast<uint32_t>(lane >> 2);
          const uint32_t t = static_cast<uint32_t>(lane & 3);
          const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16) + g;
          const uint32_t rB = rA + 8u;

          const bool badA = (muA[lane] >= S16_INF_BITS);
          const float mxA = bitsToFloat(muA[lane]);
          const bool finA = (!badA) && (muA[lane] > S16_MIN_ABS_BITS);
          const float invSA = finA ? (S16_MAX_Q / mxA) : 0.f;
          const float scA = badA ? bitsToFloat(S16_QNAN_BITS) : (finA ? (mxA * (1.f / S16_MAX_Q)) : 0.f);

          const bool badB = (muB[lane] >= S16_INF_BITS);
          const float mxB = bitsToFloat(muB[lane]);
          const bool finB = (!badB) && (muB[lane] > S16_MIN_ABS_BITS);
          const float invSB = finB ? (S16_MAX_Q / mxB) : 0.f;
          const float scB = badB ? bitsToFloat(S16_QNAN_BITS) : (finB ? (mxB * (1.f / S16_MAX_Q)) : 0.f);

          if (t == 0u) {
            epiSc[rA * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)] = scA;
            epiSc[rB * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)] = scB;
          }
          for (uint32_t jj = 0; jj < 8u; ++jj) {
            const int j = grp * 8 + static_cast<int>(jj);
            const uint32_t qA = finA ? packS16x2Magic(regAcc[tid][4 * j + 0] * invSA, regAcc[tid][4 * j + 1] * invSA) : 0u;
            const uint32_t qB = finB ? packS16x2Magic(regAcc[tid][4 * j + 2] * invSB, regAcc[tid][4 * j + 3] * invSB) : 0u;
            const uint32_t idxA = epiDownS16SwzIdx(rA, BN, static_cast<uint32_t>(grp), jj, t, 0u);
            const uint32_t idxB = epiDownS16SwzIdx(rB, BN, static_cast<uint32_t>(grp), jj, t, 0u);
            epiS16[idxA + 0u] = static_cast<int16_t>(qA & 0xffffu);
            epiS16[idxA + 1u] = static_cast<int16_t>((qA >> 16) & 0xffffu);
            epiS16[idxB + 0u] = static_cast<int16_t>(qB & 0xffffu);
            epiS16[idxB + 1u] = static_cast<int16_t>((qB >> 16) & 0xffffu);
          }
        }
      }
    }
  }

  // Coalesced uint4 global store + yScale global store.
  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  const size_t tileSlotBase = static_cast<size_t>(tile) * static_cast<size_t>(BM);
  for (int q = 0; q < TOT_V; ++q) {
    const uint32_t r = static_cast<uint32_t>(q / VPR);
    const uint32_t j = static_cast<uint32_t>(q % VPR);
    const int c = static_cast<int>(j << 3);
    if (rows[r] >= 0 && n0 + c < N) {
      const uint32_t off = epiDownS16LoadOff(r, BN, j);
      for (int b = 0; b < 8; ++b) {
        outS16[(tileSlotBase + static_cast<size_t>(r)) * static_cast<size_t>(N) + static_cast<size_t>(n0 + c + b)] =
            epiS16[off + static_cast<uint32_t>(b)];
      }
    }
  }
  const int numG64 = N >> 6;
  const int g64Base = n0 >> 6;
  for (int r = 0; r < BM; ++r) {
    if (rows[r] >= 0) {
      const size_t s = tileSlotBase + static_cast<size_t>(r);
      for (int grp = 0; grp < NG64; ++grp) {
        yScale[s * static_cast<size_t>(numG64) + static_cast<size_t>(g64Base + grp)] =
            epiSc[static_cast<size_t>(r) * static_cast<size_t>(NG64) + static_cast<size_t>(grp)];
      }
    }
  }
}

// Reference Ampere groupedDown80F16S16W6K quantization for bit-exact parity check.
void refAmpereS16Quant(const float* srcRow, int N, int16_t* dstS16, float* dstScale) {
  const int numG64 = N >> 6;
  for (int g = 0; g < numG64; ++g) {
    uint32_t mu = 0u;
    for (int c = 0; c < 64; ++c) mu = std::max(mu, absBitsRef(srcRow[g * 64 + c]));
    const bool bad = (mu >= S16_INF_BITS);
    const float mx = bitsToFloat(mu);
    const bool fin = (!bad) && (mu > S16_MIN_ABS_BITS);
    const float invS = fin ? (S16_MAX_Q / mx) : 0.f;
    dstScale[g] = bad ? bitsToFloat(S16_QNAN_BITS) : (fin ? (mx * (1.f / S16_MAX_Q)) : 0.f);
    for (int c = 0; c < 64; ++c) {
      dstS16[g * 64 + c] = fin ? packS16OneMagic(srcRow[g * 64 + c] * invS) : static_cast<int16_t>(0);
    }
  }
}

// Exact host mirror of combine80S16W6K<SUB_W, 64>.
void simCombine80S16(float* out, const int16_t* Ys16, const float* yScale,
                     const int* posSlot, const float* wsel, const float* valid,
                     size_t P, int C) {
  const int numG64 = (C + 63) / 64;
  for (size_t p = 0; p < P; ++p) {
    if (valid && valid[p] == 0.f) {
      for (int c = 0; c < C; ++c) out[p * static_cast<size_t>(C) + static_cast<size_t>(c)] = 0.f;
      continue;
    }
    for (int c = 0; c < C; ++c) {
      const int g64 = c >> 6;
      float acc = 0.f;
      for (int k = 0; k < S16_TOPK; ++k) {
        const int s = posSlot[p * S16_TOPK + static_cast<size_t>(k)];
        if (s >= 0) {
          const float wEff = wsel[p * S16_TOPK + static_cast<size_t>(k)] *
                             yScale[static_cast<size_t>(s) * static_cast<size_t>(numG64) + static_cast<size_t>(g64)];
          acc = std::fma(wEff, static_cast<float>(Ys16[static_cast<size_t>(s) * static_cast<size_t>(C) + static_cast<size_t>(c)]), acc);
        }
      }
      out[p * static_cast<size_t>(C) + static_cast<size_t>(c)] += acc;
    }
  }
}

void testRoundingTiesToEven() {
  assert(std::fesetround(FE_TONEAREST) == 0);
  const float vals[] = {-32768.5f, -32767.5f, -32767.0f, -32766.5f, -2.5f, -1.5f, -0.5f, -0.0f,
                        0.0f, 0.5f, 1.5f, 2.5f, 32766.5f, 32767.0f, 32767.5f, 40000.0f};
  for (float v : vals) {
    const float c = std::fmin(32767.f, std::fmax(-32767.f, v));
    const int16_t expected = static_cast<int16_t>(std::rint(c));
    const int16_t got = packS16OneMagic(v);
    assert(got == expected);
  }
}

void testEndToEndParityAndEdgeCases() {
  std::mt19937 rng(20270101u);
  std::normal_distribution<float> dist(0.f, 2.5f);

  // 1. Test across C in {128, 192, 512, 768} and odd/boundary row counts P.
  const int channels[] = {128, 192, 512, 768};
  const size_t rowCounts[] = {1u, 7u, 63u, 64u, 65u, 127u, 129u, 3000u};

  for (int C : channels) {
    const int numG64 = C >> 6;
    for (size_t P : rowCounts) {
      // For small P exercise BM=64; for P=3000 exercise BM=128 (if C%128==0) and BM=64 (if C==192).
      const int bm = (P >= 129u && (C % 128 == 0)) ? 128 : 64;
      const int bn = chooseDownBnHopper(bm, C);
      assert(bn == 64 || bn == 128);

      // Build routed slots with realistic padding (-1) slots interleaved at end of each tile.
      const size_t totalActive = P * S16_TOPK;
      const size_t nTiles = (totalActive + static_cast<size_t>(bm) - 1u) / static_cast<size_t>(bm) + 1u;
      const size_t totalSlots = nTiles * static_cast<size_t>(bm);

      std::vector<int> slotPos(totalSlots, -1);
      std::vector<int> posSlot(P * S16_TOPK, -1);
      std::vector<float> wsel(P * S16_TOPK, 0.f);
      std::vector<float> valid(P, 1.f);

      size_t cursor = 0u;
      for (size_t p = 0; p < P; ++p) {
        if (p % 17u == 5u) {
          valid[p] = 0.f;
          continue;
        }
        float wsum = 0.f;
        for (int k = 0; k < S16_TOPK; ++k) {
          const float w = 0.1f + 0.13f * static_cast<float>((p + static_cast<size_t>(k)) % 7u);
          wsel[p * S16_TOPK + static_cast<size_t>(k)] = w;
          wsum += w;
        }
        for (int k = 0; k < S16_TOPK; ++k) {
          wsel[p * S16_TOPK + static_cast<size_t>(k)] /= wsum;
          // Leave occasional padding holes to test rows[r] == -1 handling.
          if ((cursor % static_cast<size_t>(bm)) == static_cast<size_t>(bm - 1) && (p & 1u)) ++cursor;
          if (cursor >= totalSlots) break;
          slotPos[cursor] = static_cast<int>(p);
          posSlot[p * S16_TOPK + static_cast<size_t>(k)] = static_cast<int>(cursor);
          ++cursor;
        }
      }

      // Generate FP32 Down outputs per slot, including mixed dynamic ranges per 64-col group.
      std::vector<float> Yf32(totalSlots * static_cast<size_t>(C), 0.f);
      for (size_t s = 0; s < totalSlots; ++s) {
        if (slotPos[s] < 0) continue;
        for (int g = 0; g < numG64; ++g) {
          const float scaleMult = (g & 1) ? 1e-2f : 1e2f;
          for (int c = 0; c < 64; ++c) {
            Yf32[s * static_cast<size_t>(C) + static_cast<size_t>(g * 64 + c)] = dist(rng) * scaleMult;
          }
        }
      }

      // Fill sentinel values in output buffers to verify slotPos==-1 padding rows are NEVER overwritten.
      constexpr int16_t kSentinelS16 = static_cast<int16_t>(0x5a5a);
      const float kSentinelSc = -98765.25f;
      std::vector<int16_t> outS16(totalSlots * static_cast<size_t>(C), kSentinelS16);
      std::vector<float> yScale(totalSlots * static_cast<size_t>(numG64), kSentinelSc);

      const int nDn = C / bn;
      std::vector<float> tileBuf(static_cast<size_t>(bm) * static_cast<size_t>(bn));
      for (size_t t = 0; t < nTiles; ++t) {
        for (int nt = 0; nt < nDn; ++nt) {
          const int n0 = nt * bn;
          for (int r = 0; r < bm; ++r) {
            const size_t s = t * static_cast<size_t>(bm) + static_cast<size_t>(r);
            for (int c = 0; c < bn; ++c) {
              tileBuf[static_cast<size_t>(r) * static_cast<size_t>(bn) + static_cast<size_t>(c)] =
                  (slotPos[s] >= 0) ? Yf32[s * static_cast<size_t>(C) + static_cast<size_t>(n0 + c)] : 0.f;
            }
          }
          if (bm == 128) {
            simGroupedDown90S16Tile<128, 128>(tileBuf.data(), C, n0, static_cast<int>(t), slotPos.data(), outS16.data(), yScale.data());
          } else if (bn == 128) {
            simGroupedDown90S16Tile<64, 128>(tileBuf.data(), C, n0, static_cast<int>(t), slotPos.data(), outS16.data(), yScale.data());
          } else {
            simGroupedDown90S16Tile<64, 64>(tileBuf.data(), C, n0, static_cast<int>(t), slotPos.data(), outS16.data(), yScale.data());
          }
        }
      }

      // Bit-exact check vs Ampere groupedDown80F16S16W6K reference + padding-slot preservation.
      std::vector<int16_t> refRowS16(static_cast<size_t>(C));
      std::vector<float> refRowSc(static_cast<size_t>(numG64));
      for (size_t s = 0; s < totalSlots; ++s) {
        if (slotPos[s] < 0) {
          for (int c = 0; c < C; ++c) assert(outS16[s * static_cast<size_t>(C) + static_cast<size_t>(c)] == kSentinelS16);
          for (int g = 0; g < numG64; ++g) assert(yScale[s * static_cast<size_t>(numG64) + static_cast<size_t>(g)] == kSentinelSc);
          continue;
        }
        refAmpereS16Quant(&Yf32[s * static_cast<size_t>(C)], C, refRowS16.data(), refRowSc.data());
        for (int c = 0; c < C; ++c) {
          assert(outS16[s * static_cast<size_t>(C) + static_cast<size_t>(c)] == refRowS16[static_cast<size_t>(c)]);
        }
        for (int g = 0; g < numG64; ++g) {
          assert(floatToBits(yScale[s * static_cast<size_t>(numG64) + static_cast<size_t>(g)]) ==
                 floatToBits(refRowSc[static_cast<size_t>(g)]));
        }
      }

      // End-to-end combine80S16W6K vs FP32 combine reference.
      std::vector<float> sharedOut(P * static_cast<size_t>(C));
      for (float& v : sharedOut) v = dist(rng);
      std::vector<float> outRef = sharedOut;
      std::vector<float> outGot = sharedOut;

      for (size_t p = 0; p < P; ++p) {
        if (valid[p] == 0.f) {
          for (int c = 0; c < C; ++c) outRef[p * static_cast<size_t>(C) + static_cast<size_t>(c)] = 0.f;
          continue;
        }
        for (int c = 0; c < C; ++c) {
          float acc = 0.f;
          for (int k = 0; k < S16_TOPK; ++k) {
            const int s = posSlot[p * S16_TOPK + static_cast<size_t>(k)];
            if (s >= 0) {
              acc += wsel[p * S16_TOPK + static_cast<size_t>(k)] * Yf32[static_cast<size_t>(s) * static_cast<size_t>(C) + static_cast<size_t>(c)];
            }
          }
          outRef[p * static_cast<size_t>(C) + static_cast<size_t>(c)] += acc;
        }
      }
      simCombine80S16(outGot.data(), outS16.data(), yScale.data(), posSlot.data(), wsel.data(), valid.data(), P, C);

      double err2 = 0.0, ref2 = 0.0;
      for (size_t i = 0; i < outRef.size(); ++i) {
        const size_t p = i / static_cast<size_t>(C);
        if (valid[p] == 0.f) {
          assert(outGot[i] == 0.f && outRef[i] == 0.f);
        }
        const double d = static_cast<double>(outGot[i]) - static_cast<double>(outRef[i]);
        err2 += d * d;
        ref2 += static_cast<double>(outRef[i]) * static_cast<double>(outRef[i]);
      }
      const double rl2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
      assert(rl2 < 5e-5);
    }
  }

  // 2. Extreme edge cases on a 64x128 tile: all-zero, tiny subnormals, threshold boundary,
  //    giant FP32 peaks (> FP16 max 65504), +Inf, -Inf, qNaN, -qNaN, isolated to specific 64-col groups.
  constexpr int BM = 64, BN = 128;
  std::vector<int> slotPos(BM, 0);
  for (int r = 0; r < BM; ++r) slotPos[r] = r;
  slotPos[63] = -1;  // padding row

  std::vector<float> tileAcc(BM * BN, 0.f);
  // Row 0: exact zeros (both groups).
  // Row 1: tiny subnormals below threshold 2^-100 (0x0d800000u).
  for (int c = 0; c < 64; ++c) tileAcc[1 * BN + c] = 1e-38f;
  tileAcc[1 * BN + 64] = bitsToFloat(S16_MIN_ABS_BITS);  // exact threshold -> flushed to 0
  // Row 2: just above threshold (0x0d800001u) -> must quantize cleanly without Inf invScale.
  tileAcc[2 * BN + 3] = bitsToFloat(S16_MIN_ABS_BITS + 1u);
  tileAcc[2 * BN + 67] = -bitsToFloat(S16_MIN_ABS_BITS + 100u);
  // Row 3: giant FP32 peaks (well above FP16 max 65504, no overflow!) + mixed tiny second group.
  tileAcc[3 * BN + 0] = 1.25e30f;
  tileAcc[3 * BN + 17] = -6.25e29f;
  tileAcc[3 * BN + 64] = 1.5e-5f;
  tileAcc[3 * BN + 99] = -7.5e-6f;
  // Row 4: +Inf in group 0, finite in group 1 -> group 0 gets qNaN scale & 0 q, group 1 stays finite!
  tileAcc[4 * BN + 19] = std::numeric_limits<float>::infinity();
  tileAcc[4 * BN + 65] = 4.25f;
  // Row 5: -Inf in group 1, finite in group 0.
  tileAcc[5 * BN + 7] = -3.5f;
  tileAcc[5 * BN + 127] = -std::numeric_limits<float>::infinity();
  // Row 6: qNaN in group 0, finite in group 1.
  tileAcc[6 * BN + 42] = std::numeric_limits<float>::quiet_NaN();
  tileAcc[6 * BN + 88] = 12.5f;
  // Row 7: -qNaN in group 1, finite in group 0.
  tileAcc[7 * BN + 11] = 8.0f;
  tileAcc[7 * BN + 70] = -std::numeric_limits<float>::quiet_NaN();

  std::vector<int16_t> outS16(BM * BN, static_cast<int16_t>(0x3333));
  std::vector<float> yScale(BM * 2, -123.f);
  simGroupedDown90S16Tile<BM, BN>(tileAcc.data(), BN, 0, 0, slotPos.data(), outS16.data(), yScale.data());

  // Row 0 & Row 1: exact 0 scale and 0 quantized values.
  for (int r : {0, 1}) {
    assert(yScale[r * 2 + 0] == 0.f && yScale[r * 2 + 1] == 0.f);
    for (int c = 0; c < BN; ++c) assert(outS16[r * BN + c] == 0);
  }
  // Row 2: finite positive scales and +-32767 peaks.
  assert(std::isfinite(yScale[2 * 2 + 0]) && yScale[2 * 2 + 0] > 0.f && outS16[2 * BN + 3] == 32767);
  assert(std::isfinite(yScale[2 * 2 + 1]) && yScale[2 * 2 + 1] > 0.f && outS16[2 * BN + 67] == -32767);
  // Row 3: giant FP32 values recovered accurately; tiny group 1 preserved with full 15-bit precision!
  assert(std::isfinite(yScale[3 * 2 + 0]) && outS16[3 * BN + 0] == 32767);
  assert(std::fabs(static_cast<float>(outS16[3 * BN + 0]) * yScale[3 * 2 + 0] - 1.25e30f) / 1.25e30f < 1e-4f);
  assert(std::fabs(static_cast<float>(outS16[3 * BN + 17]) * yScale[3 * 2 + 0] - (-6.25e29f)) / 6.25e29f < 1e-4f);
  assert(outS16[3 * BN + 64] == 32767);
  assert(std::fabs(static_cast<float>(outS16[3 * BN + 99]) * yScale[3 * 2 + 1] - (-7.5e-6f)) / 7.5e-6f < 1e-4f);
  // Rows 4..7: exact qNaN scale propagation confined strictly to affected 64-col group!
  assert(floatToBits(yScale[4 * 2 + 0]) == S16_QNAN_BITS && outS16[4 * BN + 19] == 0);
  assert(std::isfinite(yScale[4 * 2 + 1]) && outS16[4 * BN + 65] == 32767);
  assert(std::isfinite(yScale[5 * 2 + 0]) && outS16[5 * BN + 7] == -32767);
  assert(floatToBits(yScale[5 * 2 + 1]) == S16_QNAN_BITS && outS16[5 * BN + 127] == 0);
  assert(floatToBits(yScale[6 * 2 + 0]) == S16_QNAN_BITS && outS16[6 * BN + 42] == 0);
  assert(std::isfinite(yScale[6 * 2 + 1]) && outS16[6 * BN + 88] == 32767);
  assert(std::isfinite(yScale[7 * 2 + 0]) && outS16[7 * BN + 11] == 32767);
  assert(floatToBits(yScale[7 * 2 + 1]) == S16_QNAN_BITS && outS16[7 * BN + 70] == 0);
  // Padding row 63 untouched.
  assert(yScale[63 * 2 + 0] == -123.f && yScale[63 * 2 + 1] == -123.f && outS16[63 * BN + 0] == static_cast<int16_t>(0x3333));

  // Verify combine80S16W6K turns qNaN scale * 0 int16 into NaN output in group 0, leaving group 1 finite!
  std::vector<float> combOut(BN, 1.0f);
  int posSlotOne[S16_TOPK] = {4, -1, -1, -1, -1, -1, -1};
  float wselOne[S16_TOPK] = {1.0f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  simCombine80S16(combOut.data(), outS16.data(), yScale.data(), posSlotOne, wselOne, nullptr, 1u, BN);
  for (int c = 0; c < 64; ++c) assert(std::isnan(combOut[c]));
  for (int c = 64; c < 128; ++c) assert(std::isfinite(combOut[c]));
  assert(std::fabs(combOut[65] - 5.25f) < 1e-3f);
}

void testEnvParserAndLatch() {
  // Valid true tokens (including surrounding ASCII whitespace & mixed case).
  static_assert(parseS16EnvValue(nullptr) == true);
  static_assert(parseS16EnvValue("") == true);
  static_assert(parseS16EnvValue("   \t\r\n ") == true);
  static_assert(parseS16EnvValue("1") == true);
  static_assert(parseS16EnvValue(" 1 ") == true);
  static_assert(parseS16EnvValue("true") == true);
  static_assert(parseS16EnvValue("TRUE") == true);
  static_assert(parseS16EnvValue(" TrUe\t") == true);
  static_assert(parseS16EnvValue("on") == true);
  static_assert(parseS16EnvValue("ON") == true);
  static_assert(parseS16EnvValue("yes") == true);
  static_assert(parseS16EnvValue("YeS") == true);

  // Valid false tokens.
  static_assert(parseS16EnvValue("0") == false);
  static_assert(parseS16EnvValue(" 0\n") == false);
  static_assert(parseS16EnvValue("false") == false);
  static_assert(parseS16EnvValue("FALSE") == false);
  static_assert(parseS16EnvValue("off") == false);
  static_assert(parseS16EnvValue("Off") == false);
  static_assert(parseS16EnvValue("no") == false);
  static_assert(parseS16EnvValue("NO") == false);

  // Fail-closed invalid tokens.
  static_assert(parseS16EnvValue("2") == false);
  static_assert(parseS16EnvValue("-1") == false);
  static_assert(parseS16EnvValue("10") == false);
  static_assert(parseS16EnvValue("0x1") == false);
  static_assert(parseS16EnvValue("1x") == false);
  static_assert(parseS16EnvValue("truee") == false);
  static_assert(parseS16EnvValue("enable") == false);
  static_assert(parseS16EnvValue("garbage") == false);

#if LF_OFOLD_MOE90_S16_ENV
  const char* kTestVar = "LF_OFOLD_MOE90_S16_UNIT_TEST_VAR";
  // 1. Unset -> true, and process-once latch ignores subsequent mutation to "0".
  assert(unsetenv(kTestVar) == 0);
  S16EnvLatch latchUnset;
  assert(latchUnset.get(kTestVar) == true);
  assert(setenv(kTestVar, "0", 1) == 0);
  assert(latchUnset.get(kTestVar) == true);  // latched!

  // 2. "0" -> false, and process-once latch ignores subsequent mutation to "1".
  S16EnvLatch latchOff;
  assert(latchOff.get(kTestVar) == false);
  assert(setenv(kTestVar, "1", 1) == 0);
  assert(latchOff.get(kTestVar) == false);  // latched!

  // 3. Invalid token -> fail closed (false), and stays latched even after setting "1".
  assert(setenv(kTestVar, "not_a_bool", 1) == 0);
  S16EnvLatch latchBad;
  assert(latchBad.get(kTestVar) == false);
  assert(setenv(kTestVar, "1", 1) == 0);
  assert(latchBad.get(kTestVar) == false);  // latched!

  // 4. Explicit "yes" -> true.
  assert(setenv(kTestVar, "  YeS ", 1) == 0);
  S16EnvLatch latchYes;
  assert(latchYes.get(kTestVar) == true);

  assert(unsetenv(kTestVar) == 0);
#else
  static_assert(s16EnvEnabled() == true);
#endif
}

}  // namespace
#endif  // LF_OFOLD_MOE90_S16

int main() {
  std::printf("switch_state: LF_OFOLD_MOE90_S16=%d LF_OFOLD_MOE90_S16_ENV=%d\n",
              LF_OFOLD_MOE90_S16, LF_OFOLD_MOE90_S16_ENV);
#if LF_OFOLD_MOE90_S16
  testSmemLayoutsAndOccupancy();
  testEpilogueSwizzleAndBankConflicts<128, 128>();
  testEpilogueSwizzleAndBankConflicts<64, 128>();
  testEpilogueSwizzleAndBankConflicts<64, 64>();
  testPageGrowthAndPolicy();
  testRoundingTiesToEven();
  testEndToEndParityAndEdgeCases();
  testEnvParserAndLatch();
  std::printf("PASS: test_ofold_moe90_s16 (SMEM/occupancy, 0-bank-conflict swizzle, page growth, "
              "bit-exact S16 parity C in {128,192,512,768} & odd P, edge cases, NaN/Inf, fail-closed env latch)\n");
#else
  static_assert(LF_OFOLD_MOE90_S16 == 0);
  std::printf("PASS: test_ofold_moe90_s16 (OFF state verified: LF_OFOLD_MOE90_S16=%d LF_OFOLD_MOE90_S16_ENV=%d)\n",
              LF_OFOLD_MOE90_S16, LF_OFOLD_MOE90_S16_ENV);
#endif
  return 0;
}

// Standalone triple-state C++17 host unit test for BioEmu-2's Hopper (sm_90a)
// fused post-attention atom-stream WGMMA kernel (LF_BE2_FUSED_OUT_SM90).
//
// Compile & run across all three switch states:
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror bioemu2/test_be2_fused_out90.cpp -o test0 && ./test0
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_FUSED_OUT_SM90=1 bioemu2/test_be2_fused_out90.cpp -o test1 && ./test1
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_FUSED_OUT_SM90=1 -DLF_BE2_FUSED_OUT_SM90_ENV=1 bioemu2/test_be2_fused_out90.cpp -o test2 && ./test2

#ifndef LF_BE2_FUSED_OUT_SM90
#define LF_BE2_FUSED_OUT_SM90 0
#endif

#if LF_BE2_FUSED_OUT_SM90 != 0 && LF_BE2_FUSED_OUT_SM90 != 1
#error "LF_BE2_FUSED_OUT_SM90 must be 0 or 1"
#endif

#include "src/be2fusedout90_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int gChecks = 0;

void check(bool cond, const char* msg) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

// IEEE-754 binary16 round-to-nearest-even (exact software model of __float2half_rn).
uint16_t floatToFp16Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xffu;
  const uint32_t frac = u & 0x7fffffu;
  if (exp == 0xffu) {
    if (frac == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
    uint16_t nanPayload = static_cast<uint16_t>(frac >> 13);
    if (nanPayload == 0u) nanPayload = 1u;
    return static_cast<uint16_t>(sign | 0x7c00u | nanPayload);
  }
  int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    uint32_t m = frac | 0x800000u;
    int shift = 14 - e;
    uint32_t mant = m >> shift;
    uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (mant & 1u))) ++mant;
    return static_cast<uint16_t>(sign | mant);
  }
  uint32_t mant = frac >> 13;
  uint32_t rem = frac & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
    ++mant;
    if (mant == 0x400u) {
      mant = 0u;
      ++e;
      if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | mant);
}

float fp16BitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t frac = h & 0x3ffu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (frac == 0u) {
      u = sign;
    } else {
      uint32_t m = frac;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7f800000u | (frac << 13);
    if (frac != 0u && (u & 0x7fffffu) == 0u) u |= 1u;
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float roundFp16(float x) {
  return fp16BitsToFloat(floatToFp16Bits(x));
}

float clampHalfRef(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}

float siluRef(float x) {
  return x / (1.f + std::exp(-x));
}

void testLayoutsAndSwizzles() {
  using namespace be2_fused_out90;

  // V2 3-slot W + 2-slot G ping-pong SMEM layout: 80 KiB/CTA, 2 CTAs/SM = 160 KiB/SM (<= 164 KiB carveout).
  check(LayPost64::HH_K0_OFF == 0u,      "HH_K0_OFF == 0");
  check(LayPost64::HH_K1_OFF == 8192u,   "HH_K1_OFF == 8 KiB");
  check(LayPost64::G0_OFF    == 16384u,  "G0_OFF == 16 KiB");
  check(LayPost64::G1_OFF    == 24576u,  "G1_OFF == 24 KiB");
  check(LayPost64::W0_OFF    == 32768u,  "W0_OFF == 32 KiB");
  check(LayPost64::W1_OFF    == 49152u,  "W1_OFF == 48 KiB");
  check(LayPost64::W2_OFF    == 65536u,  "W2_OFF == 64 KiB");
  check(LayPost64::TOTAL_B   == 81920u,  "LayPost64 TOTAL_B == 80 KiB");
  check(MAX_SMEM_BYTES       == 81920u,  "MAX_SMEM_BYTES == 80 KiB");
  check((LayPost64::TOTAL_B + 1024u) * LayPost64::MIN_BLOCKS == 165888u,
        "2 CTAs/SM = 162 KiB/SM (<= 164 KiB Hopper carveout)");

  // WGMMA descriptor encoding (including 1 KiB static SMEM offset on sm_90a).
  check(WGMMA_DESC_SW128_HI == ((1024u >> 4) | (1u << 30)), "WGMMA SW128_HI encoding");
  check(wgmmaDescSw128Lo(1024u) == ((1024u >> 4) | (1u << 16)), "WGMMA desc lo at 1 KiB");
  check(wgmmaDescSw128Lo(1024u + LayPost64::W2_OFF) ==
            ((((1024u + LayPost64::W2_OFF) >> 4) & 0x3fffu) | (1u << 16)),
        "WGMMA desc lo at 1KiB + W2_OFF");
  check((wgmmaDescSw128(1024u + LayPost64::G1_OFF) >> 32) == WGMMA_DESC_SW128_HI, "WGMMA desc64 hi");

  // Exact bijection of wgmmaAccCoord128 over all 64 x 128 = 8,192 matrix entries.
  std::vector<int> hit(64 * 128, 0);
  for (int tid = 0; tid < 128; ++tid) {
    for (int reg = 0; reg < 64; ++reg) {
      const WgmmaCoord c = wgmmaAccCoord128(tid, reg);
      check(c.row >= 0 && c.row < 64 && c.col >= 0 && c.col < 128, "wgmmaAccCoord128 in bounds");
      ++hit[c.row * 128 + c.col];
    }
  }
  for (int v : hit) check(v == 1, "wgmmaAccCoord128 covers every (row,col) exactly once");

  // Verify every quad of 4 lanes holds all 128 columns of its two rows (rA and rB = rA + 8).
  for (int warp = 0; warp < 4; ++warp) {
    for (int gq = 0; gq < 8; ++gq) {
      const int rA = warp * 16 + gq;
      const int rB = rA + 8;
      std::array<int, 128> colHitA{};
      std::array<int, 128> colHitB{};
      for (int t = 0; t < 4; ++t) {
        const int tid = warp * 32 + gq * 4 + t;
        for (int reg = 0; reg < 64; ++reg) {
          const WgmmaCoord c = wgmmaAccCoord128(tid, reg);
          check(c.row == rA || c.row == rB, "quad owns only rA and rB");
          if (c.row == rA) ++colHitA[c.col];
          else ++colHitB[c.col];
        }
      }
      for (int c = 0; c < 128; ++c) {
        check(colHitA[c] == 1 && colHitB[c] == 1, "quad covers all 128 columns for rA and rB");
      }
    }
  }

  // Verify SWIZZLE_128B write (from WGMMA register layout) == SWIZZLE_128B read (from cp.async chunks)
  // AND verify 0-way shared memory bank conflicts across every 32-lane warp store.
  for (int r = 0; r < 64; ++r) {
    std::array<int, 64> seen{};
    for (uint32_t j = 0; j < 8u; ++j) {
      for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t h0 = swz128Half(static_cast<uint32_t>(r), j, t, 0u);
        const uint32_t h1 = swz128Half(static_cast<uint32_t>(r), j, t, 1u);
        const uint32_t expectedBase = swz128Chunk16(static_cast<uint32_t>(r), j) >> 1;
        check(h0 == expectedBase + 2u * t && h1 == expectedBase + 2u * t + 1u,
              "swz128Half matches swz128Chunk16 byte layout");
        const uint32_t local = h0 - static_cast<uint32_t>(r) * 64u;
        check(local + 1u < 64u, "swz128Half local offset in bounds");
        ++seen[local];
        ++seen[local + 1u];
      }
    }
    for (int v : seen) check(v == 1, "swz128Half row bijection");
  }
  for (uint32_t j = 0; j < 8u; ++j) {
    std::array<int, 32> bankHits{};
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t gq = lane >> 2;
      const uint32_t t = lane & 3u;
      const uint32_t hIdx = swz128Half(gq, j, t, 0u);
      const uint32_t bank = (hIdx * 2u / 4u) & 31u;
      ++bankHits[bank];
    }
    for (int b : bankHits) check(b == 1, "swz128Half 0-way bank conflict across warp");
  }

  // Verify interleaved-4 W12 indexing equivalence used in loadW12.
  for (int ci = 0; ci < 512; ci += 64) {
    for (int rCopy = 0; rCopy < 16; ++rCopy) {
      const int w12RowBase = interleaved4W1Row(rCopy);
      for (int p = 0; p < 4; ++p) {
        const int n = ci + rCopy + p * 16;
        const int fastRow = 2 * ci + w12RowBase + p * 32;
        check(fastRow == interleaved4W1Row(n), "loadW12 fastRow == interleaved4W1Row(n)");
        check(fastRow + 4 == interleaved4W2Row(n), "loadW12 fastRow+4 == interleaved4W2Row(n)");
      }
    }
  }
}

void testDispatchPolicyAndArchGates() {
  using namespace be2_fused_out90;

  // Hopper-only CC gate (sm_90 only; excludes Volta/Turing/Ampere/Ada/Blackwell).
  check(!eligibleDeviceCC(7, 0),  "sm_70 excluded");
  check(!eligibleDeviceCC(7, 5),  "sm_75 excluded");
  check(!eligibleDeviceCC(8, 0),  "sm_80 excluded");
  check(!eligibleDeviceCC(8, 6),  "sm_86 excluded");
  check(!eligibleDeviceCC(8, 9),  "sm_89 excluded");
  check(eligibleDeviceCC(9, 0),   "sm_90 eligible");
  check(!eligibleDeviceCC(10, 0), "sm_100 excluded");
  check(!eligibleDeviceCC(12, 0), "sm_120 excluded");

  // MIN_ROWS = 8192 wave-utilization gate (T=68 6mrr stays bit-exact on stock; T>=256 S=5 accelerated).
  check(MIN_ROWS == 8192u, "MIN_ROWS == 8192");
  check(!eligiblePostShape(0,     128, 512, 128), "rows==0 rejected");
  check(!eligiblePostShape(2880,  128, 512, 128), "T68 S=5 (2880 rows) rejected -> bit-exact stock");
  check(!eligiblePostShape(8191,  128, 512, 128), "8191 rows rejected");
  check(eligiblePostShape(8192,   128, 512, 128), "8192 rows accepted");
  check(eligiblePostShape(10400,  128, 512, 128), "T256 S=5 (10400 rows) accepted");
  check(eligiblePostShape(24160,  128, 512, 128), "T600 S=5 (24160 rows) accepted");
  check(eligiblePostShape(36320,  128, 512, 128), "T900 S=5 (36320 rows) accepted");
  check(!eligiblePostShape(static_cast<size_t>(MAX_GRID_DIM) * 64u + 1u, 128, 512, 128),
        "grid overflow rejected");

  // Width discrimination: D == 128 atom stream accepted; C=256 / C=768 / C=896 rejected.
  check(!eligiblePostShape(24160, 768, 3072, 768), "C=768 token rejected");
  check(!eligiblePostShape(65536, 256, 1024, 256), "C=256 pair rejected");
  check(!eligiblePostShape(24160, 896, 1792, 128), "C=896 mixer rejected");
  check(!eligiblePostShape(24160, 128, 512,  256), "Co != 128 rejected");
  check(!eligiblePostShape(24160, 128, 500,  128), "I % 64 != 0 rejected");

  // Explicit minRows=1 shape validity check for odd M unit coverage.
  for (size_t r : {1u, 17u, 63u, 64u, 65u, 68u, 340u, 3000u}) {
    check(eligiblePostShape(r, 128, 512, 128, 1u), "odd M structurally eligible when minRows=1");
  }

  // LaunchSpec checks.
  const LaunchSpec p65 = postLaunchSpec(65u);
  check(p65.gridX == 2u && p65.bm == 64 && p65.threads == 128 && p65.smemBytes == LayPost64::TOTAL_B,
        "postLaunchSpec rows=65");
  const LaunchSpec p24160 = postLaunchSpec(24160u);
  check(p24160.gridX == 378u && p24160.smemBytes == 81920u, "postLaunchSpec T600 S=5");
  check(postLaunchSpec(0u).gridX == 0u, "postLaunchSpec rows=0");

  // Pointer alignment helpers.
  check(isAligned16Addr(0x1000u) && !isAligned16Addr(0x1008u), "isAligned16Addr");
  check(isAligned8Addr(0x1008u) && !isAligned8Addr(0x1004u), "isAligned8Addr");
}

// Exact software simulation of V2 postMegaAtom128K including explicit 3-slot W0/W1/W2 ring,
// 2-slot G0/G1 ping-pong, cp.async FIFO queue depth verification, and WGMMA overlap invariants!
void simulatePostMegaV2(const std::vector<uint16_t>& hhIn,
                        const std::vector<uint16_t>& wO,
                        std::vector<float>& x,
                        const std::vector<float>& cond,
                        const int* map,
                        const std::vector<uint16_t>& w12,
                        const std::vector<uint16_t>& w3,
                        float* tOut,
                        size_t rows, int I,
                        const int* stepIdxBatch, int stepLayer, size_t condStride) {
  using namespace be2_fused_out90;
  constexpr int BM = 64;
  constexpr int D = 128;
  constexpr int LDC = 768;
  const size_t condBaseOff = stepIdxBatch
      ? (static_cast<size_t>(stepLayer) * static_cast<size_t>(stepIdxBatch[1]) +
         static_cast<size_t>(stepIdxBatch[0])) * condStride
      : 0u;
  const float* condPtr = cond.data() + condBaseOff;

  auto readSwz = [](const std::vector<uint16_t>& tile, int r, int c) -> float {
    const uint32_t c16 = static_cast<uint32_t>(c >> 3);
    const uint32_t swzHalf = (swz128Chunk16(static_cast<uint32_t>(r), c16) >> 1) + static_cast<uint32_t>(c & 7);
    return fp16BitsToFloat(tile[swzHalf]);
  };
  auto loadW12Slot = [&](std::vector<uint16_t>& slot, int ci, int kOff) {
    std::fill(slot.begin(), slot.end(), 0u);
    for (int n = 0; n < 64; ++n) {
      const int r1 = interleaved4W1Row(ci + n);
      const int r2 = interleaved4W2Row(ci + n);
      for (int c16 = 0; c16 < 8; ++c16) {
        const uint32_t h1 = swz128Chunk16(static_cast<uint32_t>(n), static_cast<uint32_t>(c16)) >> 1;
        const uint32_t h2 = swz128Chunk16(static_cast<uint32_t>(64 + n), static_cast<uint32_t>(c16)) >> 1;
        for (int k = 0; k < 8; ++k) {
          slot[h1 + k] = w12[static_cast<size_t>(r1) * D + kOff + c16 * 8 + k];
          slot[h2 + k] = w12[static_cast<size_t>(r2) * D + kOff + c16 * 8 + k];
        }
      }
    }
  };
  auto loadW3Slot = [&](std::vector<uint16_t>& slot, int ci) {
    std::fill(slot.begin(), slot.end(), 0u);
    for (int n = 0; n < 128; ++n) {
      for (int c16 = 0; c16 < 8; ++c16) {
        const uint32_t h = swz128Chunk16(static_cast<uint32_t>(n), static_cast<uint32_t>(c16)) >> 1;
        for (int k = 0; k < 8; ++k) {
          slot[h + k] = w3[static_cast<size_t>(n) * static_cast<size_t>(I) + ci + c16 * 8 + k];
        }
      }
    }
  };
  auto mma64x128 = [&](std::vector<float>& acc, const std::vector<uint16_t>& aTile,
                       const std::vector<uint16_t>& bTile, bool accumulate) {
    for (int r = 0; r < BM; ++r) {
      for (int n = 0; n < 128; ++n) {
        float sum = accumulate ? acc[r * 128 + n] : 0.f;
        for (int k = 0; k < 64; ++k) sum += readSwz(aTile, r, k) * readSwz(bTile, n, k);
        acc[r * 128 + n] = sum;
      }
    }
  };

  const size_t gridX = (rows + static_cast<size_t>(BM) - 1u) / static_cast<size_t>(BM);
  for (size_t bx = 0; bx < gridX; ++bx) {
    const size_t m0 = bx * static_cast<size_t>(BM);
    std::vector<uint16_t> hhK0(BM * 64u, 0u), hhK1(BM * 64u, 0u);
    std::vector<uint16_t> g0(BM * 64u, 0u), g1(BM * 64u, 0u);
    std::vector<uint16_t> W0(128u * 64u, 0u), W1(128u * 64u, 0u), W2(128u * 64u, 0u);

    // Phase 1: proj_o
    for (int r = 0; r < BM; ++r) {
      if (m0 + static_cast<size_t>(r) < rows) {
        for (int c16 = 0; c16 < 8; ++c16) {
          const uint32_t h = swz128Chunk16(static_cast<uint32_t>(r), static_cast<uint32_t>(c16)) >> 1;
          for (int k = 0; k < 8; ++k) {
            hhK0[h + k] = hhIn[(m0 + static_cast<size_t>(r)) * D + c16 * 8 + k];
            hhK1[h + k] = hhIn[(m0 + static_cast<size_t>(r)) * D + 64 + c16 * 8 + k];
          }
        }
      }
    }
    for (int n = 0; n < 128; ++n) {
      for (int c16 = 0; c16 < 8; ++c16) {
        const uint32_t h = swz128Chunk16(static_cast<uint32_t>(n), static_cast<uint32_t>(c16)) >> 1;
        for (int k = 0; k < 8; ++k) {
          W0[h + k] = wO[n * D + c16 * 8 + k];
          W1[h + k] = wO[n * D + 64 + c16 * 8 + k];
        }
      }
    }
    std::vector<float> work(BM * D, 0.f);
    mma64x128(work, hhK0, W0, false);
    mma64x128(work, hhK1, W1, true);

    // Phase 1B: adaLnGatedAdd + prologue prefetch of W0(0), W1(0), W2(0)
    int cpPending = 0;
    loadW12Slot(W0, 0, 0);  ++cpPending;
    loadW12Slot(W1, 0, 64); ++cpPending;
    loadW3Slot(W2, 0);      ++cpPending;
    check(cpPending == 3, "prologue cpPending == 3");

    std::fill(hhK0.begin(), hhK0.end(), 0u);
    std::fill(hhK1.begin(), hhK1.end(), 0u);
    for (int r = 0; r < BM; ++r) {
      const size_t row = m0 + static_cast<size_t>(r);
      if (row >= rows) continue;
      const size_t cr = map ? static_cast<size_t>(map[row]) : row;
      const float* crP = condPtr + cr * LDC;
      float laneSum[4] = {0.f, 0.f, 0.f, 0.f};
      for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < 16; ++j) {
          const int col = j * 8 + t * 2;
          const float v0 = x[row * D + col + 0] + crP[256 + col + 0] * work[r * D + col + 0];
          const float v1 = x[row * D + col + 1] + crP[256 + col + 1] * work[r * D + col + 1];
          x[row * D + col + 0] = v0;
          x[row * D + col + 1] = v1;
          work[r * D + col + 0] = v0;
          work[r * D + col + 1] = v1;
          laneSum[t] += v0 + v1;
        }
      }
      const float mean = ((laneSum[0] + laneSum[1]) + (laneSum[2] + laneSum[3])) * (1.f / 128.f);
      float laneVar[4] = {0.f, 0.f, 0.f, 0.f};
      for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < 16; ++j) {
          const int col = j * 8 + t * 2;
          const float d0 = work[r * D + col + 0] - mean;
          const float d1 = work[r * D + col + 1] - mean;
          laneVar[t] += d0 * d0 + d1 * d1;
        }
      }
      const float inv = 1.f / std::sqrt(((laneVar[0] + laneVar[1]) + (laneVar[2] + laneVar[3])) * (1.f / 128.f) + 1e-5f);
      for (uint32_t j = 0; j < 8u; ++j) {
        for (uint32_t t = 0; t < 4u; ++t) {
          const int col0 = static_cast<int>(j * 8u + t * 2u);
          const int col1 = col0 + 64;
          const uint32_t hOff = swz128Half(static_cast<uint32_t>(r), j, t, 0u);
          hhK0[hOff + 0u] = floatToFp16Bits(clampHalfRef((work[r * D + col0 + 0] - mean) * inv * (1.f + crP[384 + col0 + 0]) + crP[512 + col0 + 0]));
          hhK0[hOff + 1u] = floatToFp16Bits(clampHalfRef((work[r * D + col0 + 1] - mean) * inv * (1.f + crP[384 + col0 + 1]) + crP[512 + col0 + 1]));
          hhK1[hOff + 0u] = floatToFp16Bits(clampHalfRef((work[r * D + col1 + 0] - mean) * inv * (1.f + crP[384 + col1 + 0]) + crP[512 + col1 + 0]));
          hhK1[hOff + 1u] = floatToFp16Bits(clampHalfRef((work[r * D + col1 + 1] - mean) * inv * (1.f + crP[384 + col1 + 1]) + crP[512 + col1 + 1]));
        }
      }
    }

    // cp_wait<2>() -> W0 ready; cpQ = [W1(0), W2(0)]
    cpPending = std::min(cpPending, 2);
    check(cpPending == 2, "entering loop cpPending == 2");

    // Phase 2: Exact V2 3-slot W0/W1/W2 + 2-slot G0/G1 overlapped weight-prefetch loop
    std::vector<float> tAcc(BM * D, 0.f);
    const int kChunks = I >> 6;
    for (int it = 0; it < kChunks; ++it) {
      const int ci = it << 6;
      const bool hasNext = (it + 1 < kChunks);
      auto& gCur = (it & 1) ? g1 : g0;

      // 1) fc12_k0(it)
      check(cpPending == 2, "Step 1 invariant cpPending == 2");
      mma64x128(work, hhK0, W0, false);

      // 2) cp_wait<1> -> W1 ready -> fc12_k1(it)
      cpPending = 1;
      mma64x128(work, hhK1, W1, true);

      // 3) wgmma_wait<1> -> W0 free -> prefetch W0(it+1)
      if (hasNext) {
        loadW12Slot(W0, ci + 64, 0);
        ++cpPending;
      }

      // 4) wgmma_wait<0> -> work ready, W1 free -> prefetch W1(it+1)
      if (hasNext) {
        loadW12Slot(W1, ci + 64, 64);
        ++cpPending;
      }

      // 5) SwiGLU/64 -> gCur
      for (int r = 0; r < BM; ++r) {
        for (uint32_t j = 0; j < 8u; ++j) {
          for (uint32_t t = 0; t < 4u; ++t) {
            const int c = static_cast<int>(j * 8u + t * 2u);
            const uint32_t hOff = swz128Half(static_cast<uint32_t>(r), j, t, 0u);
            gCur[hOff + 0u] = floatToFp16Bits(siluRef(work[r * 128 + c + 0]) * (work[r * 128 + 64 + c + 0] * (1.f / 64.f)));
            gCur[hOff + 1u] = floatToFp16Bits(siluRef(work[r * 128 + c + 1]) * (work[r * 128 + 64 + c + 1] * (1.f / 64.f)));
          }
        }
      }

      // 6) cp_wait<2> (or <0>) -> W2 ready -> unconditional fc3(it)
      check(cpPending == (hasNext ? 3 : 1), "Step 6 cpPending exact");
      cpPending = hasNext ? 2 : 0;
      mma64x128(tAcc, gCur, W2, true);

      // 7) wgmma_wait<0> -> W2 free -> prefetch W2(it+1), cp_wait<2> -> W0(it+1) ready
      if (hasNext) {
        loadW3Slot(W2, ci + 64);
        ++cpPending;
        check(cpPending == 3, "Step 7 pre-wait cpPending == 3");
        cpPending = 2;
      }
    }
    check(cpPending == 0, "loop exit cpPending == 0");

    // Phase 3: epilogue
    for (int r = 0; r < BM; ++r) {
      const size_t row = m0 + static_cast<size_t>(r);
      if (row >= rows) continue;
      if (tOut) {
        for (int c = 0; c < D; ++c) tOut[row * D + c] = 64.f * tAcc[r * D + c];
      } else {
        const size_t cr = map ? static_cast<size_t>(map[row]) : row;
        const float* crP = condPtr + cr * LDC;
        for (int c = 0; c < D; ++c) x[row * D + c] += crP[640 + c] * (64.f * tAcc[r * D + c]);
      }
    }
  }
}

void testExactParityAndEdgeCases() {
  using namespace be2_fused_out90;
  constexpr int D = 128;
  constexpr int LDC = 768;
  std::mt19937 rng(20270101u);
  std::normal_distribution<float> nd(0.f, 0.35f);

  struct PostCase { size_t rows; int I; bool useMap; bool hasTOut; bool useStep; };
  const PostCase postCases[] = {
      {1,    64,  true,  true,  false},
      {17,   128, false, true,  false},
      {63,   256, true,  false, false},
      {64,   512, true,  true,  true},
      {65,   512, true,  true,  true},
      {68,   128, false, false, false},
      {340,  512, true,  true,  true},
      {3000, 64,  true,  false, true},
  };

  for (const auto& tc : postCases) {
    const size_t nCondRows = tc.useMap ? std::max<size_t>(7u, tc.rows / 3u + 2u) : tc.rows;
    const int stepLayers = tc.useStep ? 3 : 1;
    const int stepBatch = tc.useStep ? 4 : 1;
    const int stepLayer = tc.useStep ? 2 : 0;
    const int stepIdx = tc.useStep ? 3 : 0;
    const size_t condStride = nCondRows * LDC;
    const size_t condBlocks = static_cast<size_t>(stepLayers * stepBatch);

    std::vector<uint16_t> hhIn(tc.rows * D);
    for (auto& v : hhIn) v = floatToFp16Bits(nd(rng));
    std::vector<uint16_t> wO(D * D);
    for (auto& v : wO) v = floatToFp16Bits(nd(rng) * 0.25f);
    std::vector<float> w1F(static_cast<size_t>(tc.I) * D), w2F(static_cast<size_t>(tc.I) * D);
    for (auto& v : w1F) v = roundFp16(nd(rng) * 0.25f);
    for (auto& v : w2F) v = roundFp16(nd(rng) * 0.25f);
    std::vector<uint16_t> w12(static_cast<size_t>(2 * tc.I) * D, 0u);
    for (int n = 0; n < tc.I; ++n) {
      const int r1 = interleaved4W1Row(n);
      const int r2 = interleaved4W2Row(n);
      for (int c = 0; c < D; ++c) {
        w12[static_cast<size_t>(r1) * D + c] = floatToFp16Bits(w1F[static_cast<size_t>(n) * D + c]);
        w12[static_cast<size_t>(r2) * D + c] = floatToFp16Bits(w2F[static_cast<size_t>(n) * D + c]);
      }
    }
    std::vector<uint16_t> w3(static_cast<size_t>(D) * static_cast<size_t>(tc.I));
    for (auto& v : w3) v = floatToFp16Bits(nd(rng) * 0.25f);

    std::vector<float> cond(condBlocks * condStride);
    for (auto& v : cond) v = nd(rng) * 0.3f;
    std::vector<int> map(tc.rows);
    for (size_t r = 0; r < tc.rows; ++r) map[r] = static_cast<int>(r % nCondRows);

    constexpr size_t CANARY = 16u;
    constexpr float SENTINEL = -777.25f;
    std::vector<float> xRef(tc.rows * D + CANARY, SENTINEL);
    for (size_t i = 0; i < tc.rows * D; ++i) xRef[i] = nd(rng);
    std::vector<float> xGot = xRef;
    std::vector<float> tRef(tc.rows * D + CANARY, SENTINEL);
    std::vector<float> tGot = tRef;

    const int stepPair[2] = {stepIdx, stepBatch};
    const int* stepPtr = tc.useStep ? stepPair : nullptr;
    const int* mapPtr = tc.useMap ? map.data() : nullptr;

    const float* condActive = cond.data() +
        (tc.useStep ? (static_cast<size_t>(stepLayer * stepBatch + stepIdx) * condStride) : 0u);
    for (size_t r = 0; r < tc.rows; ++r) {
      const size_t cr = tc.useMap ? static_cast<size_t>(map[r]) : r;
      const float* crP = condActive + cr * LDC;
      std::array<float, D> xn{};
      float sum = 0.f;
      for (int n = 0; n < D; ++n) {
        double h = 0.0;
        for (int k = 0; k < D; ++k) h += static_cast<double>(fp16BitsToFloat(hhIn[r * D + k])) * fp16BitsToFloat(wO[n * D + k]);
        xn[n] = xRef[r * D + n] + crP[256 + n] * static_cast<float>(h);
        xRef[r * D + n] = xn[n];
        sum += xn[n];
      }
      const float mean = sum / 128.f;
      float var = 0.f;
      for (int n = 0; n < D; ++n) var += (xn[n] - mean) * (xn[n] - mean);
      const float inv = 1.f / std::sqrt(var / 128.f + 1e-5f);
      std::array<float, D> hhMid{};
      for (int n = 0; n < D; ++n) {
        hhMid[n] = roundFp16(clampHalfRef((xn[n] - mean) * inv * (1.f + crP[384 + n]) + crP[512 + n]));
      }
      std::vector<float> g(static_cast<size_t>(tc.I));
      for (int i = 0; i < tc.I; ++i) {
        double g0 = 0.0, u0 = 0.0;
        for (int k = 0; k < D; ++k) {
          g0 += static_cast<double>(hhMid[k]) * w1F[static_cast<size_t>(i) * D + k];
          u0 += static_cast<double>(hhMid[k]) * w2F[static_cast<size_t>(i) * D + k];
        }
        g[i] = roundFp16(siluRef(static_cast<float>(g0)) * (static_cast<float>(u0) / 64.f));
      }
      for (int n = 0; n < D; ++n) {
        double acc = 0.0;
        for (int i = 0; i < tc.I; ++i) acc += static_cast<double>(g[i]) * fp16BitsToFloat(w3[static_cast<size_t>(n) * tc.I + i]);
        const float tv = 64.f * static_cast<float>(acc);
        if (tc.hasTOut) tRef[r * D + n] = tv;
        else xRef[r * D + n] += crP[640 + n] * tv;
      }
    }

    simulatePostMegaV2(hhIn, wO, xGot, cond, mapPtr, w12, w3, tc.hasTOut ? tGot.data() : nullptr,
                       tc.rows, tc.I, stepPtr, stepLayer, condStride);

    float maxXErr = 0.f, maxTErr = 0.f;
    for (size_t i = 0; i < tc.rows * D; ++i) {
      maxXErr = std::max(maxXErr, std::fabs(xGot[i] - xRef[i]));
      if (tc.hasTOut) maxTErr = std::max(maxTErr, std::fabs(tGot[i] - tRef[i]));
    }
    if (tc.hasTOut) {
      check(maxXErr < 1e-5f, "postMegaV2 x (attn residual) parity < 1e-5");
      check(maxTErr < 2e-3f, "postMegaV2 tOut parity < 2e-3");
    } else {
      check(maxXErr < 2e-3f, "postMegaV2 x (attn + mlp residual) parity < 2e-3");
    }
    for (size_t c = 0; c < CANARY; ++c) {
      check(xGot[tc.rows * D + c] == SENTINEL, "postMegaV2 x canary untouched");
      check(tGot[tc.rows * D + c] == SENTINEL, "postMegaV2 tOut canary untouched");
    }
  }

  // Live NaN / Inf propagation check (Rule 1: clampHalf must never swallow NaN).
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    check(std::isnan(clampHalfRef(qnan)), "clampHalf preserves NaN");
    check(clampHalfRef(pinf) == 65504.f && clampHalfRef(-pinf) == -65504.f, "clampHalf saturates Inf");

    const size_t rows = 5u;
    const int I = 128;
    std::vector<uint16_t> hhIn(rows * D, floatToFp16Bits(0.1f));
    std::vector<uint16_t> wO(D * D, floatToFp16Bits(0.05f));
    std::vector<uint16_t> w12(static_cast<size_t>(2 * I) * D, floatToFp16Bits(0.05f));
    std::vector<uint16_t> w3(static_cast<size_t>(D) * I, floatToFp16Bits(0.05f));
    std::vector<float> cond(rows * LDC, 0.25f);
    std::vector<float> x(rows * D, 0.2f);
    std::vector<float> tOut(rows * D, 0.f);
    x[2 * D + 13] = qnan;  // Poison row 2 only
    simulatePostMegaV2(hhIn, wO, x, cond, nullptr, w12, w3, tOut.data(), rows, I, nullptr, 0, 0u);
    check(std::isnan(x[2 * D + 13]) && std::isnan(tOut[2 * D + 0]), "NaN propagates on poisoned row 2");
    check(std::isfinite(tOut[0 * D + 0]) && std::isfinite(tOut[4 * D + 0]), "Neighbor rows remain finite");
  }
}

void testServeMultiJobSafety() {
  using namespace be2_fused_out90;
  // Simulate --serve running 68 -> 256 -> 600 -> 900 -> 68:
  // T=68 stays on stock (< MIN_ROWS=8192), T>=256 S=5 runs postMegaV2, zero cross-job state leakage.
  const size_t seq[] = {576u * 5u, 2080u * 5u, 4832u * 5u, 7264u * 5u, 576u * 5u};
  const bool expect[] = {false, true, true, true, false};
  for (size_t i = 0; i < 5u; ++i) {
    check(eligiblePostShape(seq[i], 128, 512, 128) == expect[i], "serve multi-job stateless dispatch");
  }
}

#if LF_BE2_FUSED_OUT_SM90_ENV
void testFailClosedEnvParser() {
  using namespace be2_fused_out90;
  check(parseEnvBool(nullptr, true) == true, "env bool null -> default true");
  check(parseEnvBool("", false) == false, "env bool empty -> default false");
  check(parseEnvBool("0", true) == false, "env bool '0' -> false");
  check(parseEnvBool("1", false) == true, "env bool '1' -> true");
  check(parseEnvBool("2", true) == false, "env bool '2' fails closed");
  check(parseEnvBool("true", true) == false, "env bool 'true' fails closed");
  check(parseEnvBool("yes", true) == false, "env bool 'yes' fails closed");
  check(parseEnvBool(" 1", true) == false, "env bool leading space fails closed");
  check(parseEnvBool("1 ", true) == false, "env bool trailing space fails closed");
}
#endif

}  // namespace

int main() {
  std::printf("SWITCH LF_BE2_FUSED_OUT_SM90=%d LF_BE2_FUSED_OUT_SM90_ENV=%d\n",
              LF_BE2_FUSED_OUT_SM90, LF_BE2_FUSED_OUT_SM90_ENV);
  testLayoutsAndSwizzles();
  testDispatchPolicyAndArchGates();
  testExactParityAndEdgeCases();
  testServeMultiJobSafety();
#if LF_BE2_FUSED_OUT_SM90_ENV
  testFailClosedEnvParser();
#endif
  std::printf("PASS test_be2_fused_out90 (%d checks)\n", gChecks);
  return 0;
}

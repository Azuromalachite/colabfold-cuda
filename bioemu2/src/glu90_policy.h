// Pure C++17 layout, swizzle, tile policy, and optional diagnostic env-switch parsing
// for BioEmu-2's Hopper (sm_90a) fused WGMMA SwiGLU transition accelerator (LF_BE2_GLU_SM90).
// Zero CUDA runtime/device dependencies so host unit tests validate every invariant directly.
#pragma once

#ifndef LF_BE2_GLU_SM90_ENV
#define LF_BE2_GLU_SM90_ENV 0
#endif

#if LF_BE2_GLU_SM90_ENV != 0 && LF_BE2_GLU_SM90_ENV != 1
#error "LF_BE2_GLU_SM90_ENV must be 0 or 1"
#endif

#include <cstddef>
#include <cstdint>
#include <limits>

#if LF_BE2_GLU_SM90_ENV
#include <cstdio>
#include <cstring>
#endif

namespace be2_glu90 {

#ifdef __CUDACC__
#define BE2_GLU90_HD __host__ __device__
#else
#define BE2_GLU90_HD
#endif

// Hopper sm_90a WGMMA tile and hardware constants.
static constexpr int BK = 64;                    // 64 halves = 128 B/row (exact SWIZZLE_128B row width)
static constexpr int SWZ128_ALIGN = 1024;        // Required base alignment for SWIZZLE_128B matrix_base_offset=0
static constexpr int HOPPER_MAX_SMEM = 232448;   // 227 KiB opt-in SMEM per SM on H100/H200/GH200
static constexpr int MAX_GRID_DIM = 65535;
static constexpr int H100_SMS = 132;
static constexpr int CTA_SWIZZLE_GROUP_M = 8;

// Site-class bitmask for optional diagnostic ablation (LF_BE2_GLU_SM90_ENV=1).
// Restricted to H100-verified winning narrow memory-bound transitions (C == 128, C == 256);
// wide compute-bound transitions (C == 768 token_block, C == 896 q_to_s_mixer) stay on cuBLASLt.
static constexpr uint32_t SITE_BIT_C128 = 1u << 0;  // C == 128 (atom_block, msa)
static constexpr uint32_t SITE_BIT_C256 = 1u << 1;  // C == 256 (pairwise_conditioner)
static constexpr uint32_t GLU90_ALL_SITES = SITE_BIT_C128 | SITE_BIT_C256;  // 3

enum class TileKind : uint8_t {
  None = 0,
  K128_64x64 = 1,
  K128_128x64 = 2,
  K128_128x128 = 3,
  Gen_64x64 = 4,
  Gen_128x64 = 5,
  Gen_128x128 = 6,
};

// Compile-time SMEM and thread layout descriptor for fused SwiGLU WGMMA kernels.
// Zero static __shared__ vars are used so dynSmem starts at SMEM offset 0 (1024B-aligned).
template <int BM_, int BN_, int STAGES_>
struct Glu90Layout {
  static_assert(BM_ == 64 || BM_ == 128, "Glu90Layout BM must be 64 or 128");
  static_assert(BN_ == 64 || BN_ == 128, "Glu90Layout BN must be 64 or 128");
  static_assert(!(BM_ == 64 && BN_ == 128), "BM=64 always pairs with BN=64");
  static_assert(STAGES_ == 2 || STAGES_ == 3, "Glu90Layout STAGES must be 2 or 3");

  static constexpr int BM = BM_;
  static constexpr int BN = BN_;
  static constexpr int STAGES = STAGES_;
  static constexpr int NWG = (BM / 64) * (BN / 64);      // 1 (64x64), 2 (128x64), or 4 (128x128)
  static constexpr int NTHR = NWG * 128;                 // 128, 256, or 512
  static constexpr int MIN_BLOCKS = (NWG == 4) ? 1 : ((NWG == 2) ? 2 : ((STAGES == 2) ? 4 : 3));
  static constexpr int R_STEP = NTHR / 8;                // 8 threads per 128B row (16B cp.async each)
  static constexpr int PA = BM / R_STEP;
  static constexpr int PB = BN / R_STEP;

  static constexpr uint32_t SA_B = static_cast<uint32_t>(BM * BK * 2);
  static constexpr uint32_t SB_B = static_cast<uint32_t>(BN * BK * 2);
  static constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  static constexpr uint32_t RING_B = static_cast<uint32_t>(STAGES) * STAGE_B;
  static constexpr uint32_t EPI_B = static_cast<uint32_t>(BM * BN * 2);
  static constexpr uint32_t TOTAL_B = RING_B;

  static_assert(R_STEP >= 16 && (R_STEP % 8) == 0, "R_STEP must preserve (row & 7) swizzle and 4-row interleave");
  static_assert((BM % R_STEP) == 0 && (BN % R_STEP) == 0, "tile height must divide cleanly by R_STEP");
  static_assert((SA_B % SWZ128_ALIGN) == 0 && (SB_B % SWZ128_ALIGN) == 0, "sub-tiles must be 1024B aligned");
  static_assert((STAGE_B % SWZ128_ALIGN) == 0, "stage stride must be 1024B aligned");
  static_assert(EPI_B <= RING_B, "epilogue staging must fit inside ring SMEM");
  static_assert(((RING_B - 16u) >> 4) <= 0x3fffu, "all SMEM ring addresses must fit 14-bit WGMMA start_addr");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "Glu90Layout exceeds Hopper opt-in SMEM budget for target occupancy");
  static_assert(NTHR * MIN_BLOCKS * 128 <= 65536 || MIN_BLOCKS == 3,
                "register ceiling must stay >= 128 regs/thread (0 spills)");
};

using LayK128_64x64   = Glu90Layout<64,  64,  2>;  // 128t, 4 blk/SM,  48 KiB -> 192 KiB/SM
using LayK128_128x64  = Glu90Layout<128, 64,  2>;  // 256t, 2 blk/SM,  64 KiB -> 128 KiB/SM
using LayK128_128x128 = Glu90Layout<128, 128, 2>;  // 512t, 1 blk/SM,  96 KiB ->  96 KiB/SM
using LayGen_64x64    = Glu90Layout<64,  64,  3>;  // 128t, 3 blk/SM,  72 KiB -> 216 KiB/SM
using LayGen_128x64   = Glu90Layout<128, 64,  3>;  // 256t, 2 blk/SM,  96 KiB -> 192 KiB/SM
using LayGen_128x128  = Glu90Layout<128, 128, 3>;  // 512t, 1 blk/SM, 144 KiB -> 144 KiB/SM

static constexpr uint32_t MAX_SMEM_BYTES = LayGen_128x128::TOTAL_B;  // 147,456 B (144 KiB)

// SWIZZLE_128B byte offset within an [R, 64] half (128B/row) K-major matrix.
BE2_GLU90_HD constexpr uint32_t swz128Byte(uint32_t row, uint32_t colB) noexcept {
  return row * 128u + ((((colB >> 4) ^ (row & 7u)) << 4) | (colB & 15u));
}

// SWIZZLE_128B byte offset for 16-byte chunk c16 in [0..7] of row.
BE2_GLU90_HD constexpr uint32_t swz128Chunk16(uint32_t row, uint32_t c16) noexcept {
  return row * 128u + ((c16 ^ (row & 7u)) << 4);
}

// Bank-conflict-free half index in epilogue staging [BM, BN] (half), BN in {64, 128}.
// subN in {0, 64}, chunk j in [0..7] (8 halves = 16B), pair t in [0..3] (2 halves = 4B), sub b in [0..1].
BE2_GLU90_HD constexpr uint32_t epiSwzHalf(uint32_t row, uint32_t bn, uint32_t subN,
                                           uint32_t j, uint32_t t, uint32_t b = 0u) noexcept {
  return row * bn + subN + (((j ^ (row & 7u)) << 3) + (t << 1) + b);
}

// WGMMA K-major SWIZZLE_128B descriptor encoding (LBO=16, SBO=1024, swizzle=1, matrix_base_offset=0).
static constexpr uint32_t WGMMA_DESC_SW128_HI = (1024u >> 4) | (1u << 30);

BE2_GLU90_HD constexpr uint32_t wgmmaDescSw128Lo(uint32_t smemByteAddr) noexcept {
  return ((smemByteAddr >> 4) & 0x3fffu) | (1u << 16);
}

BE2_GLU90_HD constexpr uint64_t wgmmaDescSw128(uint32_t smemByteAddr) noexcept {
  return static_cast<uint64_t>(wgmmaDescSw128Lo(smemByteAddr)) |
         (static_cast<uint64_t>(WGMMA_DESC_SW128_HI) << 32);
}

// PTX ISA 9.7.14.5.5 accumulator coordinate mapping for wgmma.mma_async.m64n64k16.f32.f16.f16.
// tidInWg in [0..127], regIdx in [0..31].
struct WgmmaCoord {
  int row;
  int col;
};

BE2_GLU90_HD constexpr WgmmaCoord wgmmaAccCoord(int tidInWg, int regIdx) noexcept {
  const int warp = (tidInWg >> 5) & 3;
  const int lane = tidInWg & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int j = regIdx >> 2;
  const int sub = regIdx & 3;
  const int row = warp * 16 + g + ((sub >= 2) ? 8 : 0);
  const int col = j * 8 + t * 2 + (sub & 1);
  return {row, col};
}

// BioEmu-2 interleaved-4 weight mirror layout ([I/4, 2, 4, C] half, produced by interleave4ToHalfK):
//   group g = n / 4, lane l = n % 4 -> fc1[n] is at row (8*g + l), fc2[n] is at row (8*g + 4 + l).
BE2_GLU90_HD constexpr int interleaved4W1Row(int n) noexcept {
  return ((n & ~3) << 1) | (n & 3);
}

BE2_GLU90_HD constexpr int interleaved4W2Row(int n) noexcept {
  return interleaved4W1Row(n) + 4;
}

// 2D L2-cache-friendly CTA rasterization swizzle over dim3(gridN, gridM).
// Groups up to CTA_SWIZZLE_GROUP_M consecutive M-tiles so concurrent CTAs broadcast W12 tiles
// and reuse X tiles inside H100's 50 MB L2 cache. Exact bijection onto [0, gridM) x [0, gridN).
struct TileCoord {
  int tileM;
  int tileN;
};

BE2_GLU90_HD constexpr TileCoord swizzleTile(int bx, int by, int gridN, int gridM) noexcept {
  constexpr uint64_t kIntMax = 0x7fffffffu;
  if (gridM < CTA_SWIZZLE_GROUP_M || gridN < 2 ||
      static_cast<uint64_t>(gridM) * static_cast<uint64_t>(gridN) > kIntMax) {
    return {by, bx};
  }
  const int pid = by * gridN + bx;
  const int numInGroup = CTA_SWIZZLE_GROUP_M * gridN;
  const int groupId = pid / numInGroup;
  const int firstM = groupId * CTA_SWIZZLE_GROUP_M;
  const int remM = gridM - firstM;
  const int groupSizeM = (remM < CTA_SWIZZLE_GROUP_M) ? remM : CTA_SWIZZLE_GROUP_M;
  const int rem = pid - groupId * numInGroup;
  return {firstM + (rem % groupSizeM), rem / groupSizeM};
}

BE2_GLU90_HD constexpr bool isAligned16Addr(uintptr_t addr) noexcept {
  return (addr & 15u) == 0u;
}

BE2_GLU90_HD inline bool isAligned16Ptr(const void* p) noexcept {
  return isAligned16Addr(reinterpret_cast<uintptr_t>(p));
}

BE2_GLU90_HD constexpr uint32_t siteBitForC(int C) noexcept {
  if (C == 128) return SITE_BIT_C128;
  if (C == 256) return SITE_BIT_C256;
  return 0u;
}

BE2_GLU90_HD constexpr bool eligibleDeviceCC(int major, int minor) noexcept {
  return major == 9 && minor == 0;
}

BE2_GLU90_HD constexpr bool eligibleShape(size_t rows, int C, int I,
                                          uint32_t siteMask = GLU90_ALL_SITES) noexcept {
  if (rows < 64u || I < 64 || (I % 64) != 0) return false;
  const uint32_t sbit = siteBitForC(C);
  if (sbit == 0u || (siteMask & sbit) == 0u) return false;
  const size_t n64 = static_cast<size_t>(I / 64);
  const size_t m128 = (rows + 127u) / 128u;
  if (n64 == 0u || n64 > static_cast<size_t>(MAX_GRID_DIM)) return false;
  if (m128 == 0u || m128 > static_cast<size_t>(MAX_GRID_DIM)) return false;
  return true;
}

// Select optimal Hopper tile shape (64x64 / 128x64 / 128x128) and pipeline (K128 vs Gen).
// - Uses 64x64 when rows <= 64 or 128x64 underfills H100's 132 SMs (while 64x64 fits gridY <= 65535).
// - Uses 128x128 (4 WGs, 85.3 FLOP/B CTA AI) when I % 128 == 0 and >= 2 full waves (264 CTAs) exist.
// - Otherwise uses 128x64 (2 WGs, 2 CTAs/SM = 4 WGs/SM, 64.0 FLOP/B CTA AI).
BE2_GLU90_HD constexpr TileKind selectTile(size_t rows, int C, int I,
                                           uint32_t siteMask = GLU90_ALL_SITES) noexcept {
  if (!eligibleShape(rows, C, I, siteMask)) return TileKind::None;
  const bool isK128 = (C == 128);
  const size_t n64 = static_cast<size_t>(I / 64);
  const size_t m64 = (rows + 63u) / 64u;
  const size_t m128 = (rows + 127u) / 128u;
  const bool can64 = (m64 <= static_cast<size_t>(MAX_GRID_DIM));
  if (can64 && (rows <= 64u || (m128 * n64 < static_cast<size_t>(H100_SMS) && m64 > m128))) {
    return isK128 ? TileKind::K128_64x64 : TileKind::Gen_64x64;
  }
  if ((I % 128) == 0) {
    const size_t n128 = static_cast<size_t>(I / 128);
    if (m128 * n128 >= static_cast<size_t>(2 * H100_SMS)) {
      return isK128 ? TileKind::K128_128x128 : TileKind::Gen_128x128;
    }
  }
  return isK128 ? TileKind::K128_128x64 : TileKind::Gen_128x64;
}

struct GridSpec {
  unsigned gridX;  // N tiles
  unsigned gridY;  // M tiles
  int bm;
  int bn;
  int threads;
  uint32_t smemBytes;
};

BE2_GLU90_HD constexpr GridSpec gridSpecForTile(TileKind kind, size_t rows, int I) noexcept {
  switch (kind) {
    case TileKind::K128_64x64:
      return {static_cast<unsigned>(I / 64), static_cast<unsigned>((rows + 63u) / 64u),
              64, 64, LayK128_64x64::NTHR, LayK128_64x64::TOTAL_B};
    case TileKind::K128_128x64:
      return {static_cast<unsigned>(I / 64), static_cast<unsigned>((rows + 127u) / 128u),
              128, 64, LayK128_128x64::NTHR, LayK128_128x64::TOTAL_B};
    case TileKind::K128_128x128:
      return {static_cast<unsigned>(I / 128), static_cast<unsigned>((rows + 127u) / 128u),
              128, 128, LayK128_128x128::NTHR, LayK128_128x128::TOTAL_B};
    case TileKind::Gen_64x64:
      return {static_cast<unsigned>(I / 64), static_cast<unsigned>((rows + 63u) / 64u),
              64, 64, LayGen_64x64::NTHR, LayGen_64x64::TOTAL_B};
    case TileKind::Gen_128x64:
      return {static_cast<unsigned>(I / 64), static_cast<unsigned>((rows + 127u) / 128u),
              128, 64, LayGen_128x64::NTHR, LayGen_128x64::TOTAL_B};
    case TileKind::Gen_128x128:
      return {static_cast<unsigned>(I / 128), static_cast<unsigned>((rows + 127u) / 128u),
              128, 128, LayGen_128x128::NTHR, LayGen_128x128::TOTAL_B};
    default:
      return {0u, 0u, 0, 0, 0, 0u};
  }
}

#undef BE2_GLU90_HD

#if LF_BE2_GLU_SM90_ENV
// ============================================================================
// Strict runtime env-switch parsers (opt-in diagnostic builds only: LF_BE2_GLU_SM90_ENV=1)
// ============================================================================
inline bool isAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline char asciiLower(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool eqAsciiLower(const char* s, size_t n, const char* lit) noexcept {
  const size_t m = std::strlen(lit);
  if (n != m) return false;
  for (size_t i = 0; i < n; ++i) {
    if (asciiLower(s[i]) != lit[i]) return false;
  }
  return true;
}

// Parse a strict boolean env var:
//   - Unset (raw == nullptr): returns defaultVal silently.
//   - Trims leading & trailing ASCII whitespace.
//   - Accepts case-insensitive: true/false, on/off, yes/no, enable/disable.
//   - Accepts strict signed base-10 integers fitting in int64_t (0 -> false, nonzero -> true).
//   - Present-but-empty or unrecognized/overflowing values FAIL CLOSED (return false) and emit a warning.
inline bool parseEnvBool(const char* raw, bool defaultVal, const char* name, FILE* warnOut) noexcept {
  if (!raw) return defaultVal;
  const char* b = raw;
  while (*b && isAsciiSpace(*b)) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && isAsciiSpace(e[-1])) --e;
  const size_t n = static_cast<size_t>(e - b);
  if (n == 0u) {
    if (warnOut) {
      std::fprintf(warnOut, "[be2_glu90] warning: %s is set but empty; failing closed (disabled)\n",
                   name ? name : "<env>");
    }
    return false;
  }
  if (eqAsciiLower(b, n, "true") || eqAsciiLower(b, n, "on") ||
      eqAsciiLower(b, n, "yes")  || eqAsciiLower(b, n, "enable")) {
    return true;
  }
  if (eqAsciiLower(b, n, "false") || eqAsciiLower(b, n, "off") ||
      eqAsciiLower(b, n, "no")    || eqAsciiLower(b, n, "disable")) {
    return false;
  }
  size_t i = 0u;
  bool neg = false;
  if (b[0] == '+' || b[0] == '-') {
    neg = (b[0] == '-');
    i = 1u;
  }
  if (i < n) {
    bool allDigits = true;
    uint64_t acc = 0u;
    const uint64_t lim = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ull)
                             : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    bool overflow = false;
    for (; i < n; ++i) {
      const char ch = b[i];
      if (ch < '0' || ch > '9') {
        allDigits = false;
        break;
      }
      const uint64_t d = static_cast<uint64_t>(ch - '0');
      if (acc > (lim - d) / 10ull) {
        overflow = true;
      } else {
        acc = acc * 10ull + d;
      }
    }
    if (allDigits && !overflow) {
      return acc != 0ull;
    }
  }
  if (warnOut) {
    std::fprintf(warnOut, "[be2_glu90] warning: unrecognized %s='%s'; failing closed (disabled)\n",
                 name ? name : "<env>", raw);
  }
  return false;
}

// Parse a strict non-negative base-10 integer bitmask env var in [0, maxVal]:
//   - Unset (raw == nullptr): returns defaultVal silently.
//   - Present-but-empty, negative, non-base-10, overflowing, or > maxVal: FAILS CLOSED (0u) + warning.
inline uint32_t parseEnvMask(const char* raw, uint32_t defaultVal, uint32_t maxVal,
                             const char* name, FILE* warnOut) noexcept {
  if (!raw) return defaultVal;
  const char* b = raw;
  while (*b && isAsciiSpace(*b)) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && isAsciiSpace(e[-1])) --e;
  const size_t n = static_cast<size_t>(e - b);
  if (n == 0u) {
    if (warnOut) {
      std::fprintf(warnOut, "[be2_glu90] warning: %s is set but empty; failing closed (0)\n",
                   name ? name : "<env>");
    }
    return 0u;
  }
  size_t i = (b[0] == '+') ? 1u : 0u;
  if (i < n) {
    bool allDigits = true;
    uint64_t acc = 0u;
    bool overflow = false;
    for (; i < n; ++i) {
      const char ch = b[i];
      if (ch < '0' || ch > '9') {
        allDigits = false;
        break;
      }
      const uint64_t d = static_cast<uint64_t>(ch - '0');
      if (d > static_cast<uint64_t>(maxVal) || acc > (static_cast<uint64_t>(maxVal) - d) / 10ull) {
        overflow = true;
      } else {
        acc = acc * 10ull + d;
      }
    }
    if (allDigits && !overflow && acc <= static_cast<uint64_t>(maxVal)) {
      return static_cast<uint32_t>(acc);
    }
  }
  if (warnOut) {
    std::fprintf(warnOut, "[be2_glu90] warning: unrecognized %s='%s' (expected 0..%u); failing closed (0)\n",
                 name ? name : "<env>", raw, maxVal);
  }
  return 0u;
}
#endif  // LF_BE2_GLU_SM90_ENV

}  // namespace be2_glu90

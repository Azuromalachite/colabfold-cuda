// Pure C++17 policy, layout, swizzle, and WGMMA mapping definitions for Wave-12C (LF_OFOLD_MOE90).
// Zero CUDA runtime/device dependencies so host unit tests can validate every invariant directly.
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef LF_OFOLD_MOE90_S16
#define LF_OFOLD_MOE90_S16 1
#endif
#if LF_OFOLD_MOE90_S16 != 0 && LF_OFOLD_MOE90_S16 != 1
#error "LF_OFOLD_MOE90_S16 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE90_S16_ENV
#define LF_OFOLD_MOE90_S16_ENV 0
#endif
#if LF_OFOLD_MOE90_S16_ENV != 0 && LF_OFOLD_MOE90_S16_ENV != 1
#error "LF_OFOLD_MOE90_S16_ENV must be 0 or 1"
#endif
#if LF_OFOLD_MOE90_S16 && LF_OFOLD_MOE90_S16_ENV
#include <atomic>
#include <cstdlib>
#endif

namespace ofo {
namespace moe90 {

#ifdef __CUDACC__
#define LF_MOE90_HD __host__ __device__
#else
#define LF_MOE90_HD
#endif

// Hopper sm_90a WGMMA grouped MoE tile and ring constants.
static constexpr int BK = 64;             // 64 halves = 128 B/row (exact SWIZZLE_128B row width)
static constexpr int ST = 3;              // 3-stage cp.async + WGMMA pipeline ring
static constexpr int BN_UP = 64;          // Up+Gate+SiLU N-tile (m64n64k16 x2 accumulators)
static constexpr int BN_DN_WIDE = 128;    // Down N-tile when C % 128 == 0 (m64n128k16)
static constexpr int BN_DN_NARROW = 64;   // Down N-tile when C % 64 == 0 && C % 128 != 0 (m64n64k16)
static constexpr int SWZ128_ALIGN = 1024; // Required base alignment for SWIZZLE_128B matrix_base_offset=0
static constexpr int HOPPER_MAX_SMEM = 232448;  // 227 KiB opt-in SMEM per SM on H100/H200
static constexpr int MAX_GRID_DIM = 65535;
static constexpr size_t MIN_NP_FOR_BM64 = 192u;
static constexpr size_t MIN_NP_FOR_SHARED_BM64 = 1500u;

// Compile-time SMEM layout descriptor for groupedUp90K<BM, BN, ST>.
template <int BM, int BN = BN_UP, int STAGES = ST>
struct UpSmemLayout {
  static_assert(BM == 64 || BM == 128, "UpSmemLayout BM must be 64 or 128");
  static_assert(BN == 64, "UpSmemLayout BN must be 64");
  static_assert(STAGES == 3, "UpSmemLayout STAGES must be 3");

  static constexpr int NTHR = (BM == 128) ? 256 : 128;
  static constexpr int NWG = NTHR / 128;
  static constexpr int MIN_BLOCKS = (BM == 128) ? 2 : 3;
  static constexpr int R_STEP = NTHR / 8;  // 8 threads per 128B row (16B each)
  static constexpr int PA = BM / R_STEP;
  static constexpr int PB = BN / R_STEP;

  static constexpr uint32_t SA_B = static_cast<uint32_t>(BM * BK * 2);
  static constexpr uint32_t SB_B = static_cast<uint32_t>(BN * BK * 2);
  static constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  static constexpr uint32_t RING_B = static_cast<uint32_t>(STAGES) * STAGE_B;
  static constexpr uint32_t ROWS_OFF = RING_B;
  static constexpr uint32_t ROWS_B = static_cast<uint32_t>(BM * 4);
  static constexpr uint32_t TOTAL_B = RING_B + ROWS_B;
  static constexpr uint32_t EPI_B = static_cast<uint32_t>(BM * BN * 2);

  static_assert(R_STEP % 8 == 0, "R_STEP must preserve (row & 7) swizzle lane across passes");
  static_assert(BM % R_STEP == 0 && BN % R_STEP == 0, "tile height must divide cleanly by R_STEP");
  static_assert(SA_B % SWZ128_ALIGN == 0 && SB_B % SWZ128_ALIGN == 0, "sub-tiles must be 1024B aligned");
  static_assert(STAGE_B % SWZ128_ALIGN == 0, "stage stride must be 1024B aligned");
  static_assert(EPI_B <= RING_B, "epilogue staging must not overlap rows[BM] at RING_B");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "UpSmemLayout exceeds Hopper SMEM budget for target occupancy");
};

// Compile-time SMEM layout descriptor for groupedDown90K<BM, BN, ST>.
template <int BM, int BN, int STAGES = ST>
struct DownSmemLayout {
  static_assert(BM == 64 || BM == 128, "DownSmemLayout BM must be 64 or 128");
  static_assert(BN == 64 || BN == 128, "DownSmemLayout BN must be 64 or 128");
  static_assert(!(BM == 128 && BN == 64), "BM=128 Down always uses BN=128");
  static_assert(STAGES == 3, "DownSmemLayout STAGES must be 3");

  static constexpr int NTHR = (BM == 128) ? 256 : 128;
  static constexpr int NWG = NTHR / 128;
  static constexpr int MIN_BLOCKS = (BM == 128) ? 2 : ((BN == 128) ? 3 : 4);
  static constexpr int R_STEP = NTHR / 8;
  static constexpr int PA = BM / R_STEP;
  static constexpr int PB = BN / R_STEP;

  static constexpr uint32_t SA_B = static_cast<uint32_t>(BM * BK * 2);
  static constexpr uint32_t SB_B = static_cast<uint32_t>(BN * BK * 2);
  static constexpr uint32_t STAGE_B = SA_B + SB_B;
  static constexpr uint32_t RING_B = static_cast<uint32_t>(STAGES) * STAGE_B;
  static constexpr uint32_t ROWS_OFF = RING_B;
  static constexpr uint32_t ROWS_B = static_cast<uint32_t>(BM * 4);
  static constexpr uint32_t TOTAL_B = RING_B + ROWS_B;

  // Bank-conflict-free float epilogue staging: (BN + 8) mod 32 == 8 gives 0 conflicts on st.shared.v2.f32
  // and keeps every row 16-byte aligned for coalesced float4 ld.shared.v4.f32 + STG.128.
  static constexpr int EPI_LD = BN + 8;
  static constexpr uint32_t EPI_B = static_cast<uint32_t>(BM * EPI_LD * 4);

  static_assert(R_STEP % 8 == 0, "R_STEP must preserve (row & 7) swizzle lane across passes");
  static_assert(BM % R_STEP == 0 && BN % R_STEP == 0, "tile height must divide cleanly by R_STEP");
  static_assert(SA_B % SWZ128_ALIGN == 0 && SB_B % SWZ128_ALIGN == 0, "sub-tiles must be 1024B aligned");
  static_assert(STAGE_B % SWZ128_ALIGN == 0, "stage stride must be 1024B aligned");
  static_assert((EPI_LD * 4) % 16 == 0 && (EPI_LD % 32) == 8, "EPI_LD must be 16B aligned with +8 bank skew");
  static_assert(EPI_B <= RING_B, "epilogue staging must not overlap rows[BM] at RING_B");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "DownSmemLayout exceeds Hopper SMEM budget for target occupancy");
};

// Instantiate and verify all supported layouts at compile time.
using Up128x64Layout = UpSmemLayout<128, 64, 3>;
using Up64x64Layout = UpSmemLayout<64, 64, 3>;
using Down128x128Layout = DownSmemLayout<128, 128, 3>;
using Down64x128Layout = DownSmemLayout<64, 128, 3>;
using Down64x64Layout = DownSmemLayout<64, 64, 3>;

// SWIZZLE_128B byte offset within an [R, 64] half (128B/row) K-major matrix.
LF_MOE90_HD constexpr uint32_t swz128Byte(uint32_t row, uint32_t colB) noexcept {
  return row * 128u + ((((colB >> 4) ^ (row & 7u)) << 4) | (colB & 15u));
}

// SWIZZLE_128B byte offset for 16-byte chunk c16 in [0..7] of row r.
LF_MOE90_HD constexpr uint32_t swz128Chunk16(uint32_t row, uint32_t c16) noexcept {
  return row * 128u + ((c16 ^ (row & 7u)) << 4);
}

// Bank-conflict-free half index in groupedUp epilogue staging [BM, 64] (half).
// Chunk j in [0..7] (8 halves = 16B), pair t in [0..3] (2 halves = 4B), sub b in [0..1].
LF_MOE90_HD constexpr uint32_t epiUpSwzHalf(uint32_t row, uint32_t j, uint32_t t, uint32_t b = 0u) noexcept {
  return row * 64u + (((j ^ (row & 7u)) << 3) + (t << 1) + b);
}

// WGMMA K-major SWIZZLE_128B descriptor encoding (LBO=16, SBO=1024, swizzle=1, matrix_base_offset=0).
// Valid for any 1024B-aligned matrix base plus intra-row K-step byte offset in {0, 32, 64, 96}.
static constexpr uint32_t WGMMA_DESC_SW128_HI = (1024u >> 4) | (1u << 30);

LF_MOE90_HD constexpr uint32_t wgmmaDescSw128Lo(uint32_t smemByteAddr) noexcept {
  return ((smemByteAddr >> 4) & 0x3fffu) | (1u << 16);
}

LF_MOE90_HD constexpr uint64_t wgmmaDescSw128(uint32_t smemByteAddr) noexcept {
  return static_cast<uint64_t>(wgmmaDescSw128Lo(smemByteAddr)) |
         (static_cast<uint64_t>(WGMMA_DESC_SW128_HI) << 32);
}

// PTX ISA 9.7.14.5.5 accumulator coordinate mapping for wgmma.mma_async.m64nNk16.f32.f16.f16.
// tidInWg in [0..127], regIdx in [0 .. N/2 - 1].
struct WgmmaCoord {
  int row;
  int col;
};

LF_MOE90_HD constexpr WgmmaCoord wgmmaAccCoord(int tidInWg, int regIdx) noexcept {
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

LF_MOE90_HD constexpr bool isAligned16Addr(uintptr_t addr) noexcept {
  return (addr & 15u) == 0u;
}

LF_MOE90_HD inline bool isAligned16Ptr(const void* p) noexcept {
  return isAligned16Addr(reinterpret_cast<uintptr_t>(p));
}

// Hopper BM policy: matches chooseBM80 for small-MoE (C=64) and large pages (BM=128),
// and promotes medium/Token-MoE pages (np >= 192 with C%64==0 && Hd%64==0) to BM=64 so
// WGMMA runs on both Pair MoE (512->256) and Token MoE (768->384) while remaining monotonic in np.
LF_MOE90_HD constexpr int chooseBmHopper(size_t np, int C, int Hd) noexcept {
  if (C == 64 && (Hd == 16 || Hd == 32)) return (np <= 1024u) ? 16 : 64;
  if (np > 3500u && (C % 128 == 0) && (Hd % 64 == 0)) return 128;
  if (np >= MIN_NP_FOR_BM64 && (C % 64 == 0) && (Hd % 64 == 0)) return 64;
  if (np <= 512u) return 16;
  if (np <= 1500u || (Hd % 64 != 0)) return 32;
  return 64;
}

LF_MOE90_HD constexpr int chooseSharedBmHopper(size_t np, int C, int Hd) noexcept {
  if (Hd % 64 != 0) return (np <= 512u) ? 16 : 32;
  if (np >= 8192u && (C % 128 == 0)) return 128;
  if (np >= MIN_NP_FOR_SHARED_BM64 && (C % 64 == 0)) return 64;
  if (np >= 1500u) return 32;
  return 16;
}

LF_MOE90_HD constexpr int chooseDownBnHopper(int bm, int N) noexcept {
  if (bm == 128) return (N > 0 && (N % 128) == 0) ? BN_DN_WIDE : 0;
  if (bm == 64) {
    if (N > 0 && (N % 128) == 0) return BN_DN_WIDE;
    if (N > 0 && (N % 64) == 0) return BN_DN_NARROW;
  }
  return 0;
}

LF_MOE90_HD constexpr bool eligibleUpShape(int bm, int N, int K, unsigned tiles) noexcept {
  if (bm != 64 && bm != 128) return false;
  if (N < 64 || (N % 64) != 0) return false;
  if (K < 64 || (K % 64) != 0) return false;
  if (tiles > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  if (static_cast<unsigned>(N / BN_UP) > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  return true;
}

LF_MOE90_HD constexpr bool eligibleDownShape(int bm, int N, int K, unsigned tiles) noexcept {
  const int bn = chooseDownBnHopper(bm, N);
  if (bn == 0) return false;
  if (K < 64 || (K % 64) != 0) return false;
  if (tiles > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  if (static_cast<unsigned>(N / bn) > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  return true;
}

#if LF_OFOLD_MOE90_S16
// Exact 16-bit compact YbS16 (int16_t + per-64-col float yScale) constants matching combine80S16W6K.
static constexpr int S16_GRP = 64;
static constexpr uint32_t S16_MIN_ABS_BITS = 0x0d800000u;  // 2^-100: prevents 32767.f / mx overflow
static constexpr uint32_t S16_INF_BITS = 0x7f800000u;
static constexpr uint32_t S16_QNAN_BITS = 0x7fc00000u;
static constexpr float S16_MAX_Q = 32767.f;
static constexpr size_t S16_SCRATCH_CAP = static_cast<size_t>(192) << 20;
static constexpr size_t S16_MAX_BY_L2 = 32768u;
static constexpr int S16_NE = 64;
static constexpr int S16_TOPK = 7;

// Compile-time SMEM layout descriptor for groupedDown90S16K<BM, BN, ST>.
// Reuses the exact same SMEM footprint (<= 128 KiB) and occupancy as DownSmemLayout<BM, BN, ST>.
template <int BM, int BN, int STAGES = ST>
struct DownS16SmemLayout {
  using Base = DownSmemLayout<BM, BN, STAGES>;
  static constexpr int NTHR = Base::NTHR;
  static constexpr int NWG = Base::NWG;
  static constexpr int MIN_BLOCKS = Base::MIN_BLOCKS;
  static constexpr int R_STEP = Base::R_STEP;
  static constexpr int PA = Base::PA;
  static constexpr int PB = Base::PB;

  static constexpr uint32_t SA_B = Base::SA_B;
  static constexpr uint32_t SB_B = Base::SB_B;
  static constexpr uint32_t STAGE_B = Base::STAGE_B;
  static constexpr uint32_t RING_B = Base::RING_B;
  static constexpr uint32_t ROWS_OFF = Base::ROWS_OFF;
  static constexpr uint32_t ROWS_B = Base::ROWS_B;
  static constexpr uint32_t TOTAL_B = Base::TOTAL_B;

  // Swizzled int16_t staging [BM, BN] followed by per-64-col float scales [BM, BN / 64].
  static constexpr int NG64 = BN / S16_GRP;
  static constexpr uint32_t EPI_S16_B = static_cast<uint32_t>(BM * BN * 2);
  static constexpr uint32_t EPI_SC_B = static_cast<uint32_t>(BM * NG64 * 4);
  static constexpr uint32_t EPI_TOTAL_B = EPI_S16_B + EPI_SC_B;

  static_assert(BN % S16_GRP == 0 && (NG64 == 1 || NG64 == 2), "BN must be 64 or 128");
  static_assert(EPI_S16_B % 16u == 0u, "epiSc base must be 16-byte aligned");
  static_assert(EPI_TOTAL_B <= RING_B, "S16 epilogue staging must not overlap rows[BM] at RING_B");
  static_assert(TOTAL_B <= 131072u, "DownS16SmemLayout must stay <= 128 KiB");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "DownS16SmemLayout exceeds Hopper SMEM budget for target occupancy");
};

using DownS16_128x128Layout = DownS16SmemLayout<128, 128, 3>;
using DownS16_64x128Layout = DownS16SmemLayout<64, 128, 3>;
using DownS16_64x64Layout = DownS16SmemLayout<64, 64, 3>;

// Bank-conflict-free int16_t index in groupedDown90S16 epilogue staging [BM, BN].
// grp in [0 .. BN/64 - 1], jj in [0..7] (8 int16 = 16B), t in [0..3] (2 int16 = 4B), b in [0..1].
LF_MOE90_HD constexpr uint32_t epiDownS16SwzIdx(uint32_t row, uint32_t bn, uint32_t grp,
                                                uint32_t jj, uint32_t t, uint32_t b = 0u) noexcept {
  return row * bn + grp * 64u + (((jj ^ (row & 7u)) << 3) + (t << 1) + b);
}

// Matching 16-byte uint4 load offset in int16_t elements for row r and 8-element chunk j in [0 .. BN/8 - 1].
LF_MOE90_HD constexpr uint32_t epiDownS16LoadOff(uint32_t row, uint32_t bn, uint32_t j) noexcept {
  return row * bn + ((j & ~7u) << 3) + (((j & 7u) ^ (row & 7u)) << 3);
}

// Preflight eligibility for compact YbS16 Down on Hopper (all OFold Pair/Token/Atom MoE shapes).
LF_MOE90_HD constexpr bool eligibleDownS16Call(size_t P, int C, int Hd, bool w3Aligned16) noexcept {
  if (!w3Aligned16) return false;
  if (P < MIN_NP_FOR_BM64) return false;
  if (C < 64 || (C % 64) != 0) return false;
  if (Hd < 64 || (Hd % 64) != 0) return false;
  if (static_cast<unsigned>(C / 64) > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  return true;
}

// Monotonic BM for compact YbS16 Down: always 64 or 128 (128 only when C % 128 == 0), so even
// a tiny tail page (np < 192) on a multi-page call dispatches cleanly on Hopper WGMMA.
LF_MOE90_HD constexpr int chooseDownS16BmHopper(size_t np, int C, int Hd) noexcept {
  const int bm = chooseBmHopper(np, C, Hd);
  return (bm < 64) ? 64 : bm;
}

// Exact page-budget planner matching moeSwiglu80V3 (hasXph=true) and moeSwiglu80F16Half (hasXph=false).
struct MoePagePlan {
  size_t fixed;
  size_t perRow;
  size_t maxByL2;
  size_t page;
};

LF_MOE90_HD constexpr MoePagePlan computeMoePagePlan(size_t P, int C, int Hd,
                                                     bool useS16, bool hasXph) noexcept {
  const size_t c = static_cast<size_t>(C);
  const size_t hd = static_cast<size_t>(Hd);
  const size_t maxNumN = static_cast<size_t>((C + 63) / 64);
  const size_t xphB = hasXph ? (2u * c) : 0u;
  const size_t fixed = useS16
      ? (8192u + static_cast<size_t>(S16_NE + 1) * 128u * (4u + 2u * c + 4u * maxNumN + 2u * hd))
      : (8192u + static_cast<size_t>(S16_NE + 1) * 128u * (4u + 4u * c + 2u * hd));
  const size_t perRow = useS16
      ? (4u * (2u * static_cast<size_t>(S16_TOPK) + 1u)
         + 4u * (static_cast<size_t>(S16_TOPK) + static_cast<size_t>(S16_TOPK) * maxNumN)
         + xphB + 2u * static_cast<size_t>(S16_TOPK) * (hd + c))
      : (4u * (2u * static_cast<size_t>(S16_TOPK) + 1u)
         + 4u * (static_cast<size_t>(S16_TOPK) + static_cast<size_t>(S16_TOPK) * c)
         + xphB + 2u * static_cast<size_t>(S16_TOPK) * hd);
  const size_t maxByL2 = useS16 ? S16_MAX_BY_L2 : 16384u;
  if (fixed >= S16_SCRATCH_CAP || perRow == 0u || perRow > S16_SCRATCH_CAP - fixed) {
    return {fixed, perRow, maxByL2, 0u};
  }
  const size_t byCap = (S16_SCRATCH_CAP - fixed) / perRow;
  const size_t lim = (byCap < maxByL2) ? byCap : maxByL2;
  const size_t pLim = (P < lim) ? P : lim;
  return {fixed, perRow, maxByL2, (pLim > 0u) ? pLim : 1u};
}

// Fail-closed ASCII boolean env parser (zero heap allocations, zero locale dependence).
// Unset or whitespace-only -> true (compiled default ON when LF_OFOLD_MOE90_S16=1).
// "1"/"true"/"on"/"yes" (case-insensitive) -> true; "0"/"false"/"off"/"no" -> false; anything else -> false.
namespace detail {

constexpr bool isAsciiSpace(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

constexpr unsigned char toAsciiLower(unsigned char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c - 'A' + 'a') : c;
}

constexpr bool eqLowerLiteral(const char* b, size_t len, const char* lit, size_t litLen) noexcept {
  if (len != litLen) return false;
  for (size_t i = 0; i < len; ++i) {
    if (toAsciiLower(static_cast<unsigned char>(b[i])) != static_cast<unsigned char>(lit[i])) return false;
  }
  return true;
}

}  // namespace detail

inline constexpr bool parseS16EnvValue(const char* raw) noexcept {
  if (!raw) return true;
  const char* b = raw;
  while (*b && detail::isAsciiSpace(static_cast<unsigned char>(*b))) ++b;
  if (!*b) return true;
  const char* e = b;
  while (*e) ++e;
  while (e > b && detail::isAsciiSpace(static_cast<unsigned char>(*(e - 1)))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (detail::eqLowerLiteral(b, len, "1", 1) ||
      detail::eqLowerLiteral(b, len, "true", 4) ||
      detail::eqLowerLiteral(b, len, "on", 2) ||
      detail::eqLowerLiteral(b, len, "yes", 3)) {
    return true;
  }
  if (detail::eqLowerLiteral(b, len, "0", 1) ||
      detail::eqLowerLiteral(b, len, "false", 5) ||
      detail::eqLowerLiteral(b, len, "off", 3) ||
      detail::eqLowerLiteral(b, len, "no", 2)) {
    return false;
  }
  return false;  // Fail closed on any invalid token.
}

#if LF_OFOLD_MOE90_S16_ENV
// Lock-free process-once atomic latch (constant-initialized, trivial dtor: 0 pthread_mutex, 0 __cxa_atexit).
struct S16EnvLatch {
  std::atomic<int> state{0};  // 0 = uninitialized, 1 = enabled, -1 = disabled

  bool get(const char* varName = "LF_OFOLD_MOE90_S16") noexcept {
    const int cached = state.load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    const bool en = parseS16EnvValue(std::getenv(varName));
    int expected = 0;
    if (!state.compare_exchange_strong(expected, en ? 1 : -1,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
      return expected > 0;
    }
    return en;
  }
};

inline bool s16EnvEnabled() noexcept {
  static S16EnvLatch latch;
  return latch.get();
}
#else
inline constexpr bool s16EnvEnabled() noexcept { return true; }
#endif  // LF_OFOLD_MOE90_S16_ENV
#endif  // LF_OFOLD_MOE90_S16

#undef LF_MOE90_HD

}  // namespace moe90
}  // namespace ofo

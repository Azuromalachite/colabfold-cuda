// Pure C++17 layout, swizzle, tile policy, and optional diagnostic env-switch parsing
// for BioEmu-2's Hopper (sm_90a) fused post-attention atom-stream WGMMA kernel
// (LF_BE2_FUSED_OUT_SM90). Zero CUDA runtime/device dependencies so host unit tests
// validate every invariant directly.
#pragma once

#ifndef LF_BE2_FUSED_OUT_SM90_ENV
#define LF_BE2_FUSED_OUT_SM90_ENV 0
#endif

#if LF_BE2_FUSED_OUT_SM90_ENV != 0 && LF_BE2_FUSED_OUT_SM90_ENV != 1
#error "LF_BE2_FUSED_OUT_SM90_ENV must be 0 or 1"
#endif

#include <cstddef>
#include <cstdint>

#if LF_BE2_FUSED_OUT_SM90_ENV
#include <cstdio>
#endif

namespace be2_fused_out90 {

#ifdef __CUDACC__
#define BE2_FO90_HD __host__ __device__
#else
#define BE2_FO90_HD
#endif

// Hopper sm_90a WGMMA tile and hardware constants.
static constexpr int D_ATOM = 128;               // Atom stream width (4 heads x 32 dims)
static constexpr int BK = 64;                    // 64 halves = 128 B/row (SWIZZLE_128B row width)
static constexpr int SWZ128_ALIGN = 1024;        // Base alignment for SWIZZLE_128B matrix_base_offset=0
static constexpr int HOPPER_MAX_SMEM = 232448;   // 227 KiB opt-in SMEM per SM on H100/H200/GH200
static constexpr int MAX_GRID_DIM = 65535;
// Minimum atom rows for dispatch (>= 128 CTAs of BM=64 -> >= 0.97 full wave on H100's 132 SMs).
// Keeps small targets (e.g. T=68, S=5 -> 2,880 rows = 45 CTAs) bit-exact on stock cuBLASLt,
// while accelerating T >= 256, S=5 (>= 10,400 rows).
static constexpr size_t MIN_ROWS = 8192u;

// Compile-time SMEM and thread layout for post-attention 4-op fused Hopper WGMMA kernel:
//   hhIn [64, 128] -> proj_o(128->128) -> x += gate_a * h -> hhMid = adaLN(x)
//   -> 3-slot weight ring (W0=W12_k0, W1=W12_k1, W2=W3) + 2-slot gSmem ping-pong (G0/G1):
//        cp.async weight prefetching overlaps with fc1|fc2 and fc3 WGMMA (each iteration waits
//        for fc3 before the loop backedge so zero GMMA accumulators cross the backedge)
//   -> tOut = 64 * tAcc (or x += gate_m * (64 * tAcc) when tOut == nullptr).
// Total dynamic SMEM = 80 KiB/CTA -> 2 CTAs/SM = 160 KiB/SM (+ 2 KiB static <= 164 KiB carveout).
struct PostMegaLayout64 {
  static constexpr int BM = 64;
  static constexpr int NWG = 1;
  static constexpr int NTHR = 128;
  static constexpr int MIN_BLOCKS = 2;  // 2 CTAs/SM => 256 threads/SM, 255 regs/thr ceiling
  static constexpr int R_STEP = 16;     // 128 threads / 8 chunks per row
  static constexpr int PA = 4;          // 64 / 16
  static constexpr int PW64 = 4;        // 64 / 16
  static constexpr int PW128 = 8;       // 128 / 16

  static constexpr uint32_t HH_TILE_B = static_cast<uint32_t>(BM * BK * 2);   // [64, 64] half = 8 KiB
  static constexpr uint32_t G_TILE_B  = static_cast<uint32_t>(BM * BK * 2);   // [64, 64] half = 8 KiB
  static constexpr uint32_t W_STAGE_B = static_cast<uint32_t>(128 * BK * 2);  // [128, 64] half = 16 KiB

  static constexpr uint32_t HH_K0_OFF = 0u;                         //  0 KiB
  static constexpr uint32_t HH_K1_OFF = HH_K0_OFF + HH_TILE_B;      //  8 KiB
  static constexpr uint32_t G0_OFF    = HH_K1_OFF + HH_TILE_B;      // 16 KiB
  static constexpr uint32_t G1_OFF    = G0_OFF    + G_TILE_B;       // 24 KiB
  static constexpr uint32_t W0_OFF    = G1_OFF    + G_TILE_B;       // 32 KiB (W12 k=0..63 / wO k=0..63)
  static constexpr uint32_t W1_OFF    = W0_OFF    + W_STAGE_B;      // 48 KiB (W12 k=64..127 / wO k=64..127)
  static constexpr uint32_t W2_OFF    = W1_OFF    + W_STAGE_B;      // 64 KiB (W3 chunk)
  static constexpr uint32_t TOTAL_B   = W2_OFF    + W_STAGE_B;      // 80 KiB (81,920 B)

  static_assert((R_STEP % 8) == 0 && R_STEP >= 16, "R_STEP must preserve (row & 7) swizzle");
  static_assert((BM % R_STEP) == 0 && (64 % R_STEP) == 0 && (128 % R_STEP) == 0,
                "tile dimensions must divide cleanly by R_STEP");
  static_assert((HH_K1_OFF % SWZ128_ALIGN) == 0 && (G0_OFF % SWZ128_ALIGN) == 0 &&
                (G1_OFF % SWZ128_ALIGN) == 0 && (W0_OFF % SWZ128_ALIGN) == 0 &&
                (W1_OFF % SWZ128_ALIGN) == 0 && (W2_OFF % SWZ128_ALIGN) == 0,
                "all SMEM tiles must be 1024B aligned for SWIZZLE_128B");
  static_assert(((TOTAL_B + SWZ128_ALIGN - 16u) >> 4) <= 0x3fffu,
                "all SMEM addresses (including 1 KiB static SMEM) must fit 14-bit WGMMA start_addr");
  static_assert(static_cast<int>(TOTAL_B + SWZ128_ALIGN) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "PostMegaLayout64 exceeds Hopper SMEM budget for 2 CTAs/SM");
  static_assert(NTHR * MIN_BLOCKS == 256, "PostMegaLayout64 targets 2 WGs/SM (255 regs/thread)");
};

using LayPost64 = PostMegaLayout64;
static constexpr uint32_t MAX_SMEM_BYTES = LayPost64::TOTAL_B;  // 81,920 B (80 KiB)

// SWIZZLE_128B byte offset for 16-byte chunk c16 in [0..7] of row in an [R, 64] half K-major tile.
BE2_FO90_HD constexpr uint32_t swz128Chunk16(uint32_t row, uint32_t c16) noexcept {
  return row * 128u + ((c16 ^ (row & 7u)) << 4);
}

// SWIZZLE_128B half index inside an [R, 64] half K-major tile for 8-half chunk j in [0..7],
// pair t in [0..3], sub-element b in [0..1].
BE2_FO90_HD constexpr uint32_t swz128Half(uint32_t row, uint32_t j, uint32_t t, uint32_t b = 0u) noexcept {
  return row * 64u + (((j ^ (row & 7u)) << 3) + (t << 1) + b);
}

// WGMMA K-major SWIZZLE_128B descriptor encoding (LBO=16, SBO=1024, swizzle=1, matrix_base_offset=0).
static constexpr uint32_t WGMMA_DESC_SW128_HI = (1024u >> 4) | (1u << 30);

BE2_FO90_HD constexpr uint32_t wgmmaDescSw128Lo(uint32_t smemByteAddr) noexcept {
  return ((smemByteAddr >> 4) & 0x3fffu) | (1u << 16);
}

BE2_FO90_HD constexpr uint64_t wgmmaDescSw128(uint32_t smemByteAddr) noexcept {
  return static_cast<uint64_t>(wgmmaDescSw128Lo(smemByteAddr)) |
         (static_cast<uint64_t>(WGMMA_DESC_SW128_HI) << 32);
}

// PTX ISA 9.7.14.5.5 accumulator coordinate mapping for wgmma.mma_async.m64n128k16.f32.f16.f16.
// tidInWg in [0..127], regIdx in [0..63].
struct WgmmaCoord {
  int row;
  int col;
};

BE2_FO90_HD constexpr WgmmaCoord wgmmaAccCoord128(int tidInWg, int regIdx) noexcept {
  const int warp = (tidInWg >> 5) & 3;
  const int lane = tidInWg & 31;
  const int gq = lane >> 2;
  const int t = lane & 3;
  const int j = regIdx >> 2;
  const int sub = regIdx & 3;
  const int row = warp * 16 + gq + ((sub >= 2) ? 8 : 0);
  const int col = j * 8 + t * 2 + (sub & 1);
  return {row, col};
}

// BioEmu-2 interleaved-4 weight mirror layout ([I/4, 2, 4, C] half, produced by interleave4ToHalfK):
//   group g = n / 4, lane l = n % 4 -> fc1[n] is at row (8*g + l), fc2[n] is at row (8*g + 4 + l).
BE2_FO90_HD constexpr int interleaved4W1Row(int n) noexcept {
  return ((n & ~3) << 1) | (n & 3);
}

BE2_FO90_HD constexpr int interleaved4W2Row(int n) noexcept {
  return interleaved4W1Row(n) + 4;
}

BE2_FO90_HD constexpr bool isAligned16Addr(uintptr_t addr) noexcept {
  return (addr & 15u) == 0u;
}

BE2_FO90_HD constexpr bool isAligned8Addr(uintptr_t addr) noexcept {
  return (addr & 7u) == 0u;
}

BE2_FO90_HD inline bool isAligned16Ptr(const void* p) noexcept {
  return isAligned16Addr(reinterpret_cast<uintptr_t>(p));
}

BE2_FO90_HD inline bool isAligned8Ptr(const void* p) noexcept {
  return isAligned8Addr(reinterpret_cast<uintptr_t>(p));
}

BE2_FO90_HD constexpr bool eligibleDeviceCC(int major, int minor) noexcept {
  return major == 9 && minor == 0;
}

BE2_FO90_HD constexpr bool eligiblePostShape(size_t rows, int D, int I, int Co,
                                             size_t minRows = MIN_ROWS) noexcept {
  if (rows == 0u || rows < minRows || D != D_ATOM || Co != D_ATOM) return false;
  if (I < 64 || (I % 64) != 0) return false;
  const size_t m64 = (rows + 63u) / 64u;
  if (m64 == 0u || m64 > static_cast<size_t>(MAX_GRID_DIM)) return false;
  return true;
}

struct LaunchSpec {
  unsigned gridX;
  int bm;
  int threads;
  uint32_t smemBytes;
};

BE2_FO90_HD constexpr LaunchSpec postLaunchSpec(size_t rows) noexcept {
  if (rows == 0u) return {0u, 0, 0, 0u};
  const size_t m64 = (rows + 63u) / 64u;
  if (m64 > static_cast<size_t>(MAX_GRID_DIM)) return {0u, 0, 0, 0u};
  return {static_cast<unsigned>(m64), LayPost64::BM, LayPost64::NTHR, LayPost64::TOTAL_B};
}

// Pure C++17 strict fail-closed env parsing (compiled ONLY under LF_BE2_FUSED_OUT_SM90_ENV=1).
#if LF_BE2_FUSED_OUT_SM90_ENV
inline bool parseEnvBool(const char* raw, bool defaultVal,
                         const char* varName = nullptr, FILE* warnOut = nullptr) noexcept {
  if (!raw || raw[0] == '\0') return defaultVal;
  if (raw[0] == '0' && raw[1] == '\0') return false;
  if (raw[0] == '1' && raw[1] == '\0') return true;
  if (warnOut && varName) {
    std::fprintf(warnOut, "[be2_fused_out90] invalid %s='%s' (expected '0' or '1'); failing closed to 0\n",
                 varName, raw);
  }
  return false;
}
#endif

}  // namespace be2_fused_out90

// Pure C++17 compile-time geometry, swizzle, permutation, and dispatch policy
// for BioEmu-2's Hopper (sm_90a) WGMMA s2qAtomSwiglu accelerator (LF_BE2_S2Q_SM90).
#pragma once
#include <cstddef>
#include <cstdint>

#ifndef LF_BE2_S2Q_SM90
#define LF_BE2_S2Q_SM90 1
#endif
#if LF_BE2_S2Q_SM90 != 0 && LF_BE2_S2Q_SM90 != 1
#error "LF_BE2_S2Q_SM90 must be 0 or 1"
#endif
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BE2_S2Q_SM90
#undef LF_BE2_S2Q_SM90
#define LF_BE2_S2Q_SM90 0
#endif

namespace be2_s2q90 {

constexpr int S2Q90_THREADS = 256;       // 2 Hopper warpgroups (128 threads/WG)
constexpr int S2Q90_MIN_BLKS = 2;        // 72 regs -> 3 CTAs/SM runtime occupancy on H100
constexpr int S2Q90_BM = 64;             // shared A tile across both WGs
constexpr int S2Q90_BN = 128;            // 64 output cols per WG (wgmma.m64n64k16)
constexpr int S2Q90_BK = 64;             // 2-stage K=128 pipeline (BK=64 per stage)
constexpr int S2Q90_K = 128;             // atom-side input channels (cols 768..895 of C=896)
constexpr int S2Q90_STAGES = 2;

constexpr size_t S2Q90_AS_STAGE_BYTES = (size_t)S2Q90_BM * S2Q90_BK * 2u;    // 8,192 B
constexpr size_t S2Q90_WS_STAGE_BYTES = (size_t)S2Q90_BN * S2Q90_BK * 2u;    // 16,384 B
constexpr size_t S2Q90_META_BYTES = (size_t)S2Q90_BM * 16u;                  // 1,024 B
constexpr size_t S2Q90_SMEM_BYTES =
    S2Q90_STAGES * (S2Q90_AS_STAGE_BYTES + S2Q90_WS_STAGE_BYTES) + S2Q90_META_BYTES;  // 50,176 B

constexpr size_t S2Q90_H100_MAX_SMEM = 228u * 1024u;
constexpr int S2Q90_MAX_GRID = 65535;

static_assert(S2Q90_K == S2Q90_STAGES * S2Q90_BK, "K=128 must equal 2 * BK");
static_assert(S2Q90_THREADS == 256, "2 Hopper warpgroups");
static_assert(S2Q90_AS_STAGE_BYTES % 1024u == 0u, "As stages must be 1024B-aligned for SW128B");
static_assert(S2Q90_WS_STAGE_BYTES % 1024u == 0u, "Ws stages must be 1024B-aligned for SW128B");
static_assert((S2Q90_WS_STAGE_BYTES / 2u) % 1024u == 0u, "WG1 Ws half must be 1024B-aligned");
static_assert(S2Q90_SMEM_BYTES == 50176u, "Expected 50,176 B dynamic SMEM");
static_assert(S2Q90_SMEM_BYTES * 3u <= S2Q90_H100_MAX_SMEM, "3 CTAs/SM must fit in 228 KiB SMEM");

#ifdef __CUDACC__
#define BE2_S2Q90_HD __host__ __device__
#else
#define BE2_S2Q90_HD
#endif

// SW128B K-major SMEM swizzle for [ROWS, 64] f16 tiles (c8 in [0..7], 8 halves = 16 B per chunk).
BE2_S2Q90_HD constexpr int s2q90Swz128Half(int row, int c8) {
  return row * S2Q90_BK + ((c8 ^ (row & 7)) << 3);
}

// Column permutation for pre-packed w12Atom[2*I, 128] so each wgmma.m64n64k16
// 32-column block maps each thread's 4 pairs (d[b+0..1], d[b+4..5], d[b+8..9], d[b+12..13])
// directly onto one contiguous 8-half [a0..a3 (fc1 gate), b0..b3 (fc2 val)] epilogue group.
BE2_S2Q90_HD constexpr int s2q90WrPerm(int row) {
  const int blk = row & ~31;
  const int loc = row & 31;
  const int slot = (loc >> 1) & 3;
  const int q = loc >> 3;
  const int lo = loc & 1;
  return blk + slot * 8 + q * 2 + lo;
}

#undef BE2_S2Q90_HD

constexpr size_t s2q90PackedBytes(int I) {
  return (I > 0) ? ((size_t)2 * (size_t)I * (size_t)S2Q90_K * 2u) : 0u;
}

constexpr int s2q90GridX(int I) {
  return (I > 0) ? ((2 * I) / S2Q90_BN) : 0;
}

constexpr size_t s2q90GridY(size_t rCount) {
  return (rCount > 0u) ? ((rCount + (size_t)S2Q90_BM - 1u) / (size_t)S2Q90_BM) : 0u;
}

constexpr bool s2q90CanLaunch(size_t rCount, int N, int T, int I) {
  if (rCount == 0u || N <= 0 || T <= 0 || I <= 0) return false;
  if ((I & 7) != 0) return false;
  if ((2 * I) % S2Q90_BN != 0) return false;
  const int gx = s2q90GridX(I);
  const size_t gy = s2q90GridY(rCount);
  return gx > 0 && gx <= S2Q90_MAX_GRID && gy > 0u && gy <= (size_t)S2Q90_MAX_GRID;
}

}  // namespace be2_s2q90

// flash_d16_sp.h - Opt-in Mode-2 D=16 block-sparse MSA & Template attention
// for Ampere (sm_80/sm_86/sm_87), Ada (sm_89), and GeForce Blackwell (sm_120/sm_121):
// trunk.template.blocks, trunk.msaBlocks, and eligible D=16 pair-attention blocks (--approx=2 --spatt).
//
// Strict default-OFF, --approx=2 --spatt, zero getenv(), --serve safety, & PLUMB determinism contract:
//   - LF_FLASH_D16_SP=0 (default): 0 bytes preprocessed in flash_d16_sp.h & flash_d16_sp_tu.cu;
//     0 preprocessed diff in flash.cuh, pairtrack.cuh, and af3.cu vs origin/faster (6adea1f1).
//   - LF_FLASH_D16_SP_ENV=0 (default): zero std::getenv() calls even when LF_FLASH_D16_SP=1.
//     Set -DLF_FLASH_D16_SP_ENV=1 to opt into AF3_FLASH_D16_SP_* runtime overrides.
//   - Strict --approx=2 --spatt gating: requires sparseAllowed() && approxAllowed(2) && lfmath::allowApprox().
//     Without --spatt, flash_d16_sp NEVER fires (100% byte-exact vs stock).
//   - Deterministic transactional pre-capture allocation (2.25 MiB total: bMax 256 KiB + spBuf 2.00 MiB for
//     MAX_SLICE_ROWS=256 x MAX_HEADS=16): rolls back bMax if spBuf fails and reports per-job failure via
//     lfFailJob() (keeping --serve alive; never silently flipping sparse <-> dense on OOM).
//   - Explicit staged launch error propagation: launchBiasMax / launchSelectMasks / launchHalfSp / launchBf16Sp
//     return cudaError_t without swallowing errors; any stage failure halts immediately before downstream launches
//     and propagates via lfFailJob() (unwound cleanly through lfCaptureJobGraph + noexcept RAII guards).
//   - Whole vs forced-chunked bit-exact invariance & low-VRAM safety: MAX_SLICE_ROWS=256 (multiple of 16 and RR=2),
//     low-VRAM R < RR (R == 1 when chunked) or odd glo skips flash_d16_sp for the whole gridAttention block
//     without ever raising R; chunked R >= RR rounds down via R &= ~(RR - 1); rows >= 1 supported through
//     flashGridD16SpK so every global row pair {2k, min(2k+1, n-1)} receives identical masks & outputs.
//   - Full-row NaN/+Inf visibility: biasMaxTile64K scans every (h, q, k) in [0, n) x [0, n), and
//     spSelectMask64D16K checks every (row, h, j, d) of Q, K, V, and qBias across all [0, n)
//     (even when jStride > 1), failing closed to dense on any NaN/+Inf while preserving -Inf masks.
//
// Non-duplicate scope:
//   - Disjoint from Hopper sm_90a N5-MSATmpl (fl90::use) and B200 sm_100a N6f (tc5attn2)
//     via cc >= 80 && cc != 90 && cc != 100.
//
// Block skipping:
//   - trunk.template.blocks.<k> defaults to LF_FLASH_D16_SP_TMPL_SKIP_B=0 (matching
//     flash90_kern.cuh & N5-MSATmpl, because AF3/Boltz-2/OpenBind-0/Protenix/RF3/Chai-1 template
//     stacks have 2 blocks: blocks.0 and blocks.1; final trunk pass stays 100% dense).
//   - trunk.msaBlocks.<k> and trunk.pairformerBlocks.<k> default to LF_FLASH_D16_SP_SKIP_B=2
//     (leading blocks 0 and 1 stay dense on every pass).
#pragma once

#ifndef LF_FLASH_D16_SP
#define LF_FLASH_D16_SP 0
#endif

#ifndef LF_FLASH_D16_SP_ENV
#define LF_FLASH_D16_SP_ENV 0
#endif

#ifndef LF_FLASH_D16_SP_MIN_N
#define LF_FLASH_D16_SP_MIN_N 769
#endif

#ifndef LF_FLASH_D16_SP_MAX_N
#define LF_FLASH_D16_SP_MAX_N 4096
#endif

#ifndef LF_FLASH_D16_SP_MASS_PCT
#define LF_FLASH_D16_SP_MASS_PCT 96
#endif

#ifndef LF_FLASH_D16_SP_MIN_K
#define LF_FLASH_D16_SP_MIN_K 3
#endif

#ifndef LF_FLASH_D16_SP_DIAG
#define LF_FLASH_D16_SP_DIAG 7
#endif

#ifndef LF_FLASH_D16_SP_SKIP_B
#define LF_FLASH_D16_SP_SKIP_B 2
#endif

#ifndef LF_FLASH_D16_SP_TMPL_SKIP_B
#define LF_FLASH_D16_SP_TMPL_SKIP_B 0
#endif

#ifndef LF_FLASH_D16_SP_SHORT
#define LF_FLASH_D16_SP_SHORT 128
#endif

#ifndef LF_FLASH_D16_SP_PASSES
#define LF_FLASH_D16_SP_PASSES -1
#endif

#ifndef LF_FLASH_D16_SP_APPROX
#define LF_FLASH_D16_SP_APPROX 2
#endif

#ifndef LF_FLASH_D16_SP_SEL
#define LF_FLASH_D16_SP_SEL 0
#endif

#ifndef LF_FLASH_D16_SP_POOL
#define LF_FLASH_D16_SP_POOL 0
#endif

#ifndef LF_FLASH_D16_SP_STRIDE
#define LF_FLASH_D16_SP_STRIDE 1
#endif

#if LF_FLASH_D16_SP != 0 || defined(LF_FLASH_D16_SP_HOST_TEST)

#ifndef LF_TLS
#define LF_TLS thread_local
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <unistd.h>

#if LF_FLASH_D16_SP_ENV != 0
#include <cstdlib>
#endif

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define LF_FLASH_D16_SP_HD __host__ __device__
#else
#define LF_FLASH_D16_SP_HD
#endif

#if LF_FLASH_D16_SP != 0
static_assert(LF_FLASH_D16_SP_MIN_K >= 3 && LF_FLASH_D16_SP_MIN_K <= 64,
              "LF_FLASH_D16_SP_MIN_K must be in [3, 64]");
static_assert(LF_FLASH_D16_SP_MAX_N <= 4096,
              "LF_FLASH_D16_SP_MAX_N must be <= 4096 (64-bit tile masks)");
static_assert(LF_FLASH_D16_SP_MIN_N >= 769 && LF_FLASH_D16_SP_MIN_N <= LF_FLASH_D16_SP_MAX_N,
              "LF_FLASH_D16_SP_MIN_N must be in [769, LF_FLASH_D16_SP_MAX_N]");
static_assert(LF_FLASH_D16_SP_MASS_PCT >= 1 && LF_FLASH_D16_SP_MASS_PCT <= 100,
              "LF_FLASH_D16_SP_MASS_PCT must be in [1, 100]");
static_assert(LF_FLASH_D16_SP_SKIP_B >= 0, "LF_FLASH_D16_SP_SKIP_B must be >= 0");
static_assert(LF_FLASH_D16_SP_TMPL_SKIP_B >= 0, "LF_FLASH_D16_SP_TMPL_SKIP_B must be >= 0");
static_assert(LF_FLASH_D16_SP_SHORT >= 0, "LF_FLASH_D16_SP_SHORT must be >= 0");
static_assert(LF_FLASH_D16_SP_APPROX >= 2, "LF_FLASH_D16_SP_APPROX must be >= 2 (--approx=2 --spatt)");
static_assert(LF_FLASH_D16_SP_SEL == 0 && LF_FLASH_D16_SP_POOL == 0,
              "N6j flash_d16_sp requires fresh-per-call SEL=0 and POOL=0");
#endif

namespace flash_d16_sp {

inline constexpr int WARPS = 2;
inline constexpr int MT = 2;
inline constexpr int RR = 2;
inline constexpr int RG = 2;
inline constexpr int BQ = 64;
inline constexpr int TILE_K = 64;
inline constexpr int SUB_BK = 32;
inline constexpr int D = 16;
inline constexpr int MIN_N_HARD = 769;
inline constexpr int MAX_N = 4096;
inline constexpr int MAX_TILES = 64;
inline constexpr int MAX_HEADS = 16;
// Fixed bounded row-slice quantum (multiple of 16 and RR=2) for deterministic 2.25 MiB selector VRAM
// and whole-vs-chunked bit-exact invariance.
inline constexpr int MAX_SLICE_ROWS = 256;
static_assert(RR > 0 && (RR & (RR - 1)) == 0, "RR must be a positive power of 2");
static_assert(MAX_SLICE_ROWS > 0 && (MAX_SLICE_ROWS % 16) == 0 && (MAX_SLICE_ROWS % RR) == 0,
              "MAX_SLICE_ROWS must be a positive multiple of 16 and RR");

inline constexpr size_t KV_BYTES = (size_t)SUB_BK * D * 2;                    // 1,024 B per rg (K or V)
inline constexpr size_t B_BYTES = (size_t)BQ * SUB_BK * 2;                    // 4,096 B (shared across RR=2)
inline constexpr size_t STAGE_BYTES = 2 * (size_t)RR * KV_BYTES + B_BYTES;    // 8,192 B
inline constexpr size_t SMEM_BYTES = 2 * STAGE_BYTES;                         // 16,384 B (16 KB)
inline constexpr uint32_t SP_MAGIC = 0x4E364A31u;                             // "N6J1"
inline constexpr size_t HEADER_U32 = 16;
inline constexpr size_t HEADER_U64 = 8;

struct Policy {
  bool enabled = (LF_FLASH_D16_SP != 0);
  bool envOverrides = (LF_FLASH_D16_SP_ENV != 0);
  int minN = LF_FLASH_D16_SP_MIN_N;
  int maxN = LF_FLASH_D16_SP_MAX_N;
  int skipB = LF_FLASH_D16_SP_SKIP_B;
  int tmplSkipB = LF_FLASH_D16_SP_TMPL_SKIP_B;
  int passes = LF_FLASH_D16_SP_PASSES;
  int massPct = LF_FLASH_D16_SP_MASS_PCT;
  int minK = LF_FLASH_D16_SP_MIN_K;
  int diag = LF_FLASH_D16_SP_DIAG;
  int shortChain = LF_FLASH_D16_SP_SHORT;
  int approx = LF_FLASH_D16_SP_APPROX;
  int selMode = LF_FLASH_D16_SP_SEL;
  int poolMode = LF_FLASH_D16_SP_POOL;
  int jStride = LF_FLASH_D16_SP_STRIDE;
};

#if LF_FLASH_D16_SP != 0 && LF_FLASH_D16_SP_ENV != 0
inline void envIntOverride(const char* name, int& dst) {
  if (const char* v = std::getenv(name)) {
    if (*v) dst = std::atoi(v);
  }
}
#endif

inline Policy resolvePolicy() {
  Policy p{};
#if LF_FLASH_D16_SP != 0 && LF_FLASH_D16_SP_ENV != 0
  int en = p.enabled ? 1 : 0;
  envIntOverride("AF3_FLASH_D16_SP", en);
  p.enabled = (en != 0);
  envIntOverride("AF3_FLASH_D16_SP_MIN_N", p.minN);
  envIntOverride("AF3_FLASH_D16_SP_MAX_N", p.maxN);
  envIntOverride("AF3_FLASH_D16_SP_SKIP_B", p.skipB);
  envIntOverride("AF3_FLASH_D16_SP_TMPL_SKIP_B", p.tmplSkipB);
  envIntOverride("AF3_FLASH_D16_SP_PASSES", p.passes);
  envIntOverride("AF3_FLASH_D16_SP_MASS_PCT", p.massPct);
  envIntOverride("AF3_FLASH_D16_SP_MIN_K", p.minK);
  envIntOverride("AF3_FLASH_D16_SP_DIAG", p.diag);
  envIntOverride("AF3_FLASH_D16_SP_SHORT", p.shortChain);
  envIntOverride("AF3_FLASH_D16_SP_APPROX", p.approx);
  envIntOverride("AF3_FLASH_D16_SP_STRIDE", p.jStride);
#endif
  p.maxN = std::max(MIN_N_HARD, std::min(MAX_N, p.maxN));
  p.minN = std::max(MIN_N_HARD, std::min(p.minN, p.maxN));
  p.skipB = std::max(0, p.skipB);
  p.tmplSkipB = std::max(0, p.tmplSkipB);
  p.massPct = std::max(1, std::min(100, p.massPct));
  p.minK = std::max(3, std::min(MAX_TILES, p.minK));
  p.diag = std::max(0, p.diag);
  p.shortChain = std::max(0, p.shortChain);
  p.approx = std::max(2, p.approx);
  p.jStride = std::max(1, p.jStride);
  p.selMode = 0;
  p.poolMode = 0;
  return p;
}

inline const Policy& policy() {
  static const Policy p = resolvePolicy();
  return p;
}

inline constexpr int tilesFor(int n) {
  return n <= 0 ? 0 : (int)(((int64_t)n + TILE_K - 1) / TILE_K);
}
inline constexpr int subTilesFor(int n) {
  return n <= 0 ? 0 : (int)(((int64_t)n + SUB_BK - 1) / SUB_BK);
}

// Matches trunk.template.blocks.<k>. (idx >= tmplSkipB, default 0 for 2-block template stacks),
// trunk.msaBlocks.<k>. (idx >= skipB, default 2), and trunk.pairformerBlocks.<k>. (idx >= skipB, default 2),
// while rejecting confidence., ddeConfidence., diffusion., and unnumbered prefixes.
inline bool isEligibleBlock(const char* pre, int skipB = policy().skipB,
                            int tmplSkipB = policy().tmplSkipB) {
  if (!pre) return false;
  if (std::strncmp(pre, "confidence.", 11) == 0 ||
      std::strncmp(pre, "ddeConfidence.", 14) == 0 ||
      std::strncmp(pre, "diffusion.", 10) == 0) {
    return false;
  }
  const char* p = nullptr;
  int minIdx = skipB;
  constexpr char kMsa[] = "trunk.msaBlocks.";
  constexpr size_t kMsaLen = sizeof(kMsa) - 1;
  constexpr char kTmpl[] = "trunk.template.blocks.";
  constexpr size_t kTmplLen = sizeof(kTmpl) - 1;
  constexpr char kPair[] = "trunk.pairformerBlocks.";
  constexpr size_t kPairLen = sizeof(kPair) - 1;
  if (std::strncmp(pre, kMsa, kMsaLen) == 0) {
    p = pre + kMsaLen;
    minIdx = skipB;
  } else if (std::strncmp(pre, kTmpl, kTmplLen) == 0) {
    p = pre + kTmplLen;
    minIdx = tmplSkipB;
  } else if (std::strncmp(pre, kPair, kPairLen) == 0) {
    p = pre + kPairLen;
    minIdx = skipB;
  } else {
    return false;
  }
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  constexpr int kMax = std::numeric_limits<int>::max();
  while (*p >= '0' && *p <= '9') {
    const int digit = *p - '0';
    idx = (idx > (kMax - digit) / 10) ? kMax : (idx * 10 + digit);
    ++p;
  }
  return (*p == '\0' || *p == '.') && idx >= minIdx;
}

// Pass schedule: final trunk pass (pass == lastPass) is always dense.
inline int passLimit(int lastPass, int passesCfg = policy().passes) {
  if (lastPass <= 0 || passesCfg == 0) return 0;
  if (passesCfg < 0) return lastPass;
  return std::min(passesCfg, lastPass);
}

inline bool passIsSparse(int pass, int lastPass, int passesCfg = policy().passes) {
  return pass >= 0 && pass < passLimit(lastPass, passesCfg);
}

// SHORT=128 chain floor: any chain with total tokens < shortChain OR without any complete unmixed
// 64-token tile has all of its touched TILE_K=64 key tiles pinned in the returned uint64_t mask.
inline uint64_t computeChainFloorMask(const int* asymId, int n, int shortChain = policy().shortChain) {
  if (!asymId || n <= 0 || n > MAX_N) return 0ull;
  const int tiles = tilesFor(n);
  if (tiles > MAX_TILES) return 0ull;
  struct ChainInfo {
    int count = 0;
    uint64_t mask = 0ull;
    bool full = false;
  };
  std::map<int, ChainInfo> chains;
  for (int j0 = 0; j0 < n; j0 += TILE_K) {
    const int j1 = std::min(n, j0 + TILE_K);
    bool same = (j1 == j0 + TILE_K);
    for (int j = j0; j < j1; ++j) {
      auto& ci = chains[asymId[j]];
      ++ci.count;
      ci.mask |= (1ull << (j0 / TILE_K));
      if (asymId[j] != asymId[j0]) same = false;
    }
    if (same) chains[asymId[j0]].full = true;
  }
  uint64_t floorMask = 0ull;
  for (const auto& kv : chains) {
    const auto& ci = kv.second;
    if (!ci.full || (shortChain > 0 && ci.count < shortChain)) {
      floorMask |= ci.mask;
    }
  }
  return floorMask;
}

LF_FLASH_D16_SP_HD inline constexpr uint64_t fullMaskForTiles(int tiles) {
  return tiles <= 0 ? 0ull : (tiles >= 64 ? ~0ull : ((1ull << tiles) - 1ull));
}

// Union per-(row, head, qt64) masks across {rg0, min(rg0 + 1, rgCount - 1)} per BQ=64 CTA (RG=2).
// Fails closed to fullMask if invalid or empty.
LF_FLASH_D16_SP_HD inline uint64_t unionQt64Mask(const uint64_t* rowHeadMasks, int rgCount, int heads, int nk,
                                                 int rg0, int h, int qt64) {
  const uint64_t fullM = fullMaskForTiles(nk);
  if (!rowHeadMasks || nk <= 0 || nk > MAX_TILES || heads <= 0 || heads > MAX_HEADS ||
      rgCount <= 0 || rg0 < 0 || rg0 >= rgCount || h < 0 || h >= heads || qt64 < 0 || qt64 >= nk) {
    return fullM;
  }
  const int rg1 = (rg0 + 1 < rgCount) ? (rg0 + 1) : (rgCount - 1);
  const size_t base0 = ((size_t)rg0 * (size_t)heads + (size_t)h) * (size_t)MAX_TILES;
  const size_t base1 = ((size_t)rg1 * (size_t)heads + (size_t)h) * (size_t)MAX_TILES;
  uint64_t m = (rowHeadMasks[base0 + (size_t)qt64] | rowHeadMasks[base1 + (size_t)qt64]) & fullM;
  return m ? m : fullM;
}

// Chunk-row alignment contract shared by pairtrack.cuh and host fixtures:
// - If glo (starting global row) is not aligned to RR=2, skip flash_d16_sp for the whole block
//   (leaving R untouched) so chunks never split an RR=2 row pair or mix sparse/dense.
// - If chunking (R < n) and R < RR (e.g. low-VRAM cap R == 1), NEVER raise R above the memory
//   budget: skip flash_d16_sp for the whole block and leave R untouched so every chunk runs dense.
// - If chunking (R < n) and R >= RR, round R DOWN to a multiple of RR=2 (R &= ~(RR - 1)).
// Returns true if flash_d16_sp stays active for this gridAttention block, false to skip the block.
inline bool alignChunkRows(size_t& R, size_t n, int glo = 0) noexcept {
  if ((glo & (RR - 1)) != 0) return false;
  if (R < n) {
    if (R < (size_t)RR) return false;
    R &= ~(size_t)(RR - 1);
  }
  return true;
}

inline constexpr size_t bMaxBytes() {
  return (size_t)MAX_HEADS * (size_t)MAX_TILES * (size_t)MAX_TILES * sizeof(float);
}

inline constexpr size_t spBufWords(int rows, int heads) {
  if (rows <= 0 || heads <= 0) return HEADER_U32;
  constexpr size_t kWordsPerRowHead = (size_t)MAX_TILES * 2u;
  constexpr size_t kMaxRowHeads =
      (std::numeric_limits<size_t>::max() - HEADER_U32) / kWordsPerRowHead;
  if ((size_t)rows > kMaxRowHeads / (size_t)heads) return 0u;
  return HEADER_U32 + ((size_t)rows * (size_t)heads) * kWordsPerRowHead;
}

inline constexpr size_t spBufBytes(int rows, int heads) {
  const size_t words = spBufWords(rows, heads);
  if (words == 0u || words > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) return 0u;
  return words * sizeof(uint32_t);
}

inline constexpr size_t spBufFixedBytes() {
  return spBufBytes(MAX_SLICE_ROWS, MAX_HEADS);
}

inline constexpr size_t fixedVramBytes() {
  return bMaxBytes() + spBufFixedBytes();
}

inline constexpr size_t selectorVramBytes(int rows, int heads) {
  const int sr = rows < MAX_SLICE_ROWS ? rows : MAX_SLICE_ROWS;
  const int sh = heads < MAX_HEADS ? heads : MAX_HEADS;
  return bMaxBytes() + spBufBytes(sr > 0 ? sr : 0, sh > 0 ? sh : 0);
}

// Disjoint from Hopper sm_90a (N5-MSATmpl) and B200 sm_100a (N6f tc5attn2).
inline bool archSupported(int cc) { return cc >= 80 && cc != 90 && cc != 100; }

// Strict Batch-49+ --approx=2 --spatt policy gate:
// requires spattAllowed (sparseAllowed()), allowApprox (lfmath::allowApprox()), and approxLevel >= max(2, pol.approx).
inline bool jobPolicyEligible(bool fast, bool f32, bool spattAllowed, bool allowApprox, int approxLevel,
                              int cc, bool archReady, bool sharded, int recycleTol,
                              int n, int lastPass, const Policy& pol = policy()) {
  if (!pol.enabled || !fast || f32 || !spattAllowed || !allowApprox) return false;
  if (approxLevel < 2 || approxLevel < pol.approx) return false;
  if (!archSupported(cc) || !archReady || sharded || recycleTol > 0) return false;
  if (n < pol.minN || n > pol.maxN) return false;
  return passLimit(lastPass, pol.passes) > 0;
}

// Accepts any rows >= 1 so forced-chunked tail chunks (< 32 rows) stay on flashGridD16SpK
// (preserving whole-vs-chunked bit-exact invariance across all chunk sizes).
inline bool callEligible(int n, int heads, int d, size_t rows, int stride,
                         bool hasBias, bool hasMask, bool hasQhi, bool gateOutIn,
                         const Policy& pol = policy()) {
  if (!pol.enabled || !hasBias || hasMask || hasQhi || gateOutIn || d != D) return false;
  if (heads < 1 || heads > MAX_HEADS || rows < 1) return false;
  if (n < pol.minN || n > pol.maxN || stride < n || (stride & 7) != 0) return false;
  const int tiles = tilesFor(n);
  return tiles >= 4 && tiles <= MAX_TILES && pol.minK <= tiles;
}

// Analytical Ampere (A100 sm_80) / Ada (RTX 4090 sm_89) / GeForce Blackwell (RTX 5090 sm_120)
// speedup and VRAM model for BQ=64, BK=32, RR=2, D=16 replacing dense flashGrid2RRun<16, 2, 48, 2, 2>.
struct PerfEstimate {
  double denseBytes = 0.0;
  double sparseAttnBytes = 0.0;
  double selectorBytes = 0.0;
  double denseTflops = 0.0;
  double sparseAttnTflops = 0.0;
  double keepFrac = 1.0;
  double selectorFracBytes = 0.0;
  double speedup = 1.0;
  double a100DenseMs = 0.0;
  double a100SparseMs = 0.0;
  double rtx4090DenseMs = 0.0;
  double rtx4090SparseMs = 0.0;
  double rtx5090DenseMs = 0.0;
  double rtx5090SparseMs = 0.0;
  size_t vramBytes = 0;
};

inline PerfEstimate estimatePerf(int n, int heads, double avgActiveTiles64) {
  PerfEstimate e{};
  if (n <= 0 || n > MAX_N || heads <= 0 || !std::isfinite(avgActiveTiles64)) return e;
  const int tiles = tilesFor(n);
  if (tiles <= 0) return e;
  const double active = std::max(3.0, std::min((double)tiles, avgActiveTiles64));
  e.keepFrac = active / (double)tiles;
  const double nqBlocks = (double)((n + BQ - 1) / BQ);
  const double rgBlocks = (double)((n + RR - 1) / RR);
  const double kvDenseBytes = (double)n * nqBlocks * (double)heads * (double)n * (double)D * 4.0;
  const double biasDenseBytes = rgBlocks * (double)heads * (double)n * (double)n * 2.0;
  e.denseBytes = kvDenseBytes + biasDenseBytes;
  const double biasSelBytes = (double)heads * (double)n * (double)n * 2.0;
  // Selector scans Q, K, and V (3 * D * 2 B per token/head) for full non-finite visibility.
  const double qkvSelBytes = (double)n * (double)n * (double)heads * (double)D * 6.0;
  e.selectorBytes = biasSelBytes + qkvSelBytes;
  e.selectorFracBytes = e.selectorBytes / std::max(1.0, e.denseBytes);
  e.sparseAttnBytes = e.denseBytes * e.keepFrac;
  e.denseTflops = (64.0 * (double)heads * (double)n * (double)n * (double)n) * 1e-12;
  e.sparseAttnTflops = e.denseTflops * e.keepFrac;
  e.speedup = 1.0 / (e.keepFrac + e.selectorFracBytes);
  auto callMs = [&](double effTflopsPerSec, double effBwBytesPerSec, double& denseOut, double& sparseOut) {
    const double denseFlops = e.denseTflops * 1e12;
    const double denseT = std::max(denseFlops / effTflopsPerSec, e.denseBytes / effBwBytesPerSec) * 1e3;
    const double selT = (e.selectorBytes / effBwBytesPerSec) * 1e3;
    denseOut = denseT;
    sparseOut = denseT * e.keepFrac + selT;
  };
  // Effective sustained FP16->FP32 MMA TFLOP/s & HBM/GDDR bandwidths for D=16 grid attention:
  //   A100 SXM (sm_80):   ~180 TFLOP/s, 1.55 TB/s
  //   RTX 4090 (sm_89):   ~115 TFLOP/s, 0.85 TB/s
  //   RTX 5090 (sm_120):  ~155 TFLOP/s, 1.50 TB/s
  callMs(180e12, 1.55e12, e.a100DenseMs, e.a100SparseMs);
  callMs(115e12, 0.85e12, e.rtx4090DenseMs, e.rtx4090SparseMs);
  callMs(155e12, 1.50e12, e.rtx5090DenseMs, e.rtx5090SparseMs);
  e.vramBytes = fixedVramBytes();
  return e;
}

#if !defined(LF_FLASH_D16_SP_TU_ONLY)
struct State {
  bool passActive = false;
  bool blockOk = false;
  int row0 = 0;
  uint64_t chainFloor = 0ull;
  float* bMax = nullptr;
  uint32_t* spBuf = nullptr;
  bool hooked = false;

  void resetJob() noexcept {
    passActive = false;
    blockOk = false;
    row0 = 0;
    chainFloor = 0ull;
  }
};

inline LF_TLS State STATE{};

inline void resetJobState() noexcept { STATE.resetJob(); }

// Transactional fixed-buffer allocator shared by flash.cuh and host fixtures:
// - If buffers are missing during CUDA graph capture, reports a per-job failure without allocating.
// - Allocates bMax (256 KiB) then spBuf (2.00 MiB); if spBuf fails after bMax succeeds, immediately
//   frees bMax and leaves both pointers null before invoking the per-job failure callback.
template <class ErrT, class AllocFn, class FreeFn, class ClearErrFn, class FailOomFn, class FailErrFn>
inline void prepareBuffersImpl(State& st, bool capturing, ErrT okVal, ErrT oomVal,
                               AllocFn&& allocFn, FreeFn&& freeFn, ClearErrFn&& clearErrFn,
                               FailOomFn&& failOomFn, FailErrFn&& failErrFn) {
  if (st.bMax != nullptr && st.spBuf != nullptr) return;
  if (capturing) {
    failErrFn(okVal, "flash_d16_sp: selector buffers missing during CUDA graph capture");
    return;
  }
  // Enforce all-or-nothing invariant before allocating.
  if (st.bMax != nullptr) {
    float* p = st.bMax;
    st.bMax = nullptr;
    (void)freeFn(p);
  }
  if (st.spBuf != nullptr) {
    uint32_t* p = st.spBuf;
    st.spBuf = nullptr;
    (void)freeFn(p);
  }
  float* nb = nullptr;
  uint32_t* ns = nullptr;
  ErrT err = allocFn(&nb, bMaxBytes());
  if (err != okVal || nb == nullptr) {
    if (err == okVal) err = oomVal;
    nb = nullptr;
  } else {
    err = allocFn(&ns, spBufFixedBytes());
    if (err != okVal || ns == nullptr) {
      if (err == okVal) err = oomVal;
      ns = nullptr;
      clearErrFn(err);
      (void)freeFn(nb);
      nb = nullptr;
    }
  }
  if (err != okVal) {
    clearErrFn(err);
    if (err == oomVal) {
      failOomFn(fixedVramBytes());
    } else {
      failErrFn(err, "flash_d16_sp: selector buffer allocation failed");
    }
    return;
  }
  st.bMax = nb;
  st.spBuf = ns;
}

// Staged launch driver shared by flash.cuh and host fixtures:
// Checks the returned error after EVERY stage (biasMax -> selectMasks -> consumer); any failure
// stops immediately before launching downstream stages or subsequent row slices.
template <class ErrT, class BiasMaxFn, class SelectFn, class ConsumerFn, class CheckFn>
inline bool runStagedLaunch(size_t rows, int row0, ErrT okVal, const char* consumerStage,
                            BiasMaxFn&& biasMaxFn, SelectFn&& selectFn,
                            ConsumerFn&& consumerFn, CheckFn&& checkFn) {
  constexpr size_t kIntMax = (size_t)std::numeric_limits<int>::max();
  if (row0 < 0) return false;
  if (rows > 0 && (rows - 1u) > kIntMax - (size_t)row0) return false;
  const ErrT bErr = biasMaxFn();
  if (bErr != okVal) {
    checkFn(bErr, "biasMaxTile64K");
    return false;
  }
  for (size_t at = 0; at < rows; ) {
    const size_t r = std::min<size_t>((size_t)MAX_SLICE_ROWS, rows - at);
    if (at > kIntMax - (size_t)row0) return false;
    const ErrT sErr = selectFn(at, r, row0 + (int)at);
    if (sErr != okVal) {
      checkFn(sErr, "spSelectMask64D16K");
      return false;
    }
    const ErrT cErr = consumerFn(at, r);
    if (cErr != okVal) {
      checkFn(cErr, consumerStage);
      return false;
    }
    at += r;
  }
  return true;
}

struct GridScope {
  bool prevBlockOk;
  int prevRow0;
  explicit GridScope(bool ok) noexcept : prevBlockOk(STATE.blockOk), prevRow0(STATE.row0) {
    STATE.blockOk = ok;
    STATE.row0 = 0;
  }
  ~GridScope() noexcept {
    STATE.blockOk = prevBlockOk;
    STATE.row0 = prevRow0;
  }
  GridScope(const GridScope&) = delete;
  GridScope& operator=(const GridScope&) = delete;
};

// Unwinding-safe RAII job guard: resets TLS job flags noexcept without calling
// cudaDeviceSynchronize() or CK() during stack unwinding (trunkGraph is owned by
// GraphExecGuard in af3.cu; bMax/spBuf are kept and freed via FORGET_HOOKS when idle).
struct FlashD16SpGuard {
  bool active = false;

  FlashD16SpGuard() noexcept = default;
  explicit FlashD16SpGuard(bool active_) noexcept : active(active_) {}
  ~FlashD16SpGuard() noexcept {
    if (!active) return;
    resetJobState();
  }
  FlashD16SpGuard(const FlashD16SpGuard&) = delete;
  FlashD16SpGuard& operator=(const FlashD16SpGuard&) = delete;
};
#endif  // !LF_FLASH_D16_SP_TU_ONLY

#if defined(__CUDACC__) && LF_FLASH_D16_SP != 0
#if defined(LF_BUILD_NO_FLASH_D16_SP) && LF_BUILD_NO_FLASH_D16_SP
inline void warm() {}
inline bool ready(bool = false) { return false; }

inline cudaError_t launchBiasMax(const half*, int, int, int, float*, cudaStream_t) {
  std::fprintf(stderr, "Error: flash_d16_sp::launchBiasMax called in build without eligible sm_8x/103/110/12x image\n");
  std::fflush(stderr);
  _exit(1);
}

inline cudaError_t launchSelectMasks(const half*, const float*, int, int, int,
                                     int, float, const float*, uint64_t,
                                     int, int, uint32_t, int,
                                     uint32_t*, cudaStream_t) {
  std::fprintf(stderr, "Error: flash_d16_sp::launchSelectMasks called in build without eligible sm_8x/103/110/12x image\n");
  std::fflush(stderr);
  _exit(1);
}

inline cudaError_t launchSelector(const half*, const half*, int, int, int, int,
                                  int, float, const float*, uint64_t,
                                  int, int, uint32_t, int,
                                  float*, uint32_t*, cudaStream_t) {
  std::fprintf(stderr, "Error: flash_d16_sp::launchSelector called in build without eligible sm_8x/103/110/12x image\n");
  std::fflush(stderr);
  _exit(1);
}

inline cudaError_t launchHalfSp(const half*, const half*, int, half*,
                                int, int, float, const float*, size_t,
                                size_t, size_t, size_t, size_t,
                                int, const uint64_t*, cudaStream_t) {
  std::fprintf(stderr, "Error: flash_d16_sp::launchHalfSp called in build without eligible sm_8x/103/110/12x image\n");
  std::fflush(stderr);
  _exit(1);
}

inline cudaError_t launchBf16Sp(const half*, const half*, int, __nv_bfloat16*,
                                int, int, float, const float*, size_t,
                                size_t, size_t, size_t, size_t,
                                int, const uint64_t*, cudaStream_t) {
  std::fprintf(stderr, "Error: flash_d16_sp::launchBf16Sp called in build without eligible sm_8x/103/110/12x image\n");
  std::fflush(stderr);
  _exit(1);
}
#else
void warm();
bool ready(bool capturing = false);

cudaError_t launchBiasMax(const half* bias, int stride, int n, int heads, float* bMax, cudaStream_t stream);

cudaError_t launchSelectMasks(const half* qkvg, const float* bMax, int n, int heads, int rows,
                              int row0, float scale, const float* qBias, uint64_t chainFloor,
                              int massPct, int minK, uint32_t spDiag, int jStride,
                              uint32_t* spBuf, cudaStream_t stream);

cudaError_t launchSelector(const half* qkvg, const half* bias, int stride, int n, int heads, int rows,
                           int row0, float scale, const float* qBias, uint64_t chainFloor,
                           int massPct, int minK, uint32_t spDiag, int jStride,
                           float* bMax, uint32_t* spBuf, cudaStream_t stream);

cudaError_t launchHalfSp(const half* qkvg, const half* bias, int biasStride, half* out,
                         int n, int heads, float scale, const float* qBias, size_t rows,
                         size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, const uint64_t* spMasks, cudaStream_t stream);

cudaError_t launchBf16Sp(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                         int n, int heads, float scale, const float* qBias, size_t rows,
                         size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, const uint64_t* spMasks, cudaStream_t stream);
#endif
#endif

}  // namespace flash_d16_sp

#endif  // LF_FLASH_D16_SP != 0 || defined(LF_FLASH_D16_SP_HOST_TEST)

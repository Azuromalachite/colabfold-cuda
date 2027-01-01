// OFold Block-Sparse Triangle Attention Policy & Layout Helpers (LF_OFOLD_SPATT=0 default-OFF).
//
// Pure C++17 header (zero CUDA headers required) so both CUDA drivers and standalone host tests
// share the exact same eligibility, block/pass policy, chunk alignment, multi-chain floor,
// scratch sizing, and CUDA-graph key separation logic.
//
// Semantics (strict opt-in, zero Level-3 coarse pooling):
//   - Compile-time gate: -DLF_OFOLD_SPATT=1 (default 0; 0 preprocessed diff in existing files when OFF).
//   - Runtime gate: activates ONLY when user explicitly passes --approx=2 --spatt (not --f32,
//     not OFOLD_SPATT=0), all tokens are live (allTokLive == true), T is in [minT, 4096],
//     totalPasses >= 2, and backend device code is probed ready outside capture.
//   - Pairformer-only safe sparsity:
//       * Only "pairformer_stack/" (Template Pair Stack, MSA Pair, Confidence Pairformer stay 100% dense).
//       * Early blocks 0..(SKIP_BLOCKS-1) stay dense (SKIP_BLOCKS = 2; blocks 2..nb-1 sparse).
//       * Final recycle pass (passIdx == totalPasses - 1) is 100% DENSE.
//   - Backends:
//       * Hopper (sm_90a, cc == 90): 16-bit SeerAttention (seerGated16JointMaskK + streamRows16_4x4K
//         GATED=true SPARSE=true + in-place BF16->FP16 conversion with FP16 overflow detection).
//       * Ampere (sm_80 / sm_86, cc == 80 || cc == 86): sparsegrid80::launchWideF16 (H=4, D=32,
//         direct gated FP16 output with overflow detection).
#pragma once

#ifndef LF_OFOLD_SPATT
#define LF_OFOLD_SPATT 0
#endif
#if LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif

// Unconditionally default-OFF: normal -DLF_OFOLD_SPATT=1 builds make 0 std::getenv() calls.
// Opt in explicitly via -DLF_OFOLD_SPATT_ENV=1 for same-binary A/B or trace diagnostics.
#ifndef LF_OFOLD_SPATT_ENV
#define LF_OFOLD_SPATT_ENV 0
#endif
#if LF_OFOLD_SPATT_ENV != 0 && LF_OFOLD_SPATT_ENV != 1
#error "LF_OFOLD_SPATT_ENV must be 0 or 1"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>

namespace ofo {
namespace spatt {

enum class Backend : int {
  None = 0,
  HopperSeer16 = 1,
  AmpereWide80 = 2,
};

// Architecture & algorithm bounds.
constexpr int DEFAULT_MIN_T_HOPPER = 577;  // streamRows16_4x4K fl16QwgMinN = 577 (tiles >= 10)
constexpr int DEFAULT_MIN_T_AMPERE = 600;  // sparsegrid80 wide default min N
constexpr int HARD_MIN_T_HOPPER = 577;     // below 577 streamRows16_4x4K ignores spBuf (dense)
constexpr int HARD_MIN_T_AMPERE = 193;     // requires T > 128 + 64 (nkKeep=16 < nkBlk)
constexpr int MAX_T = 4096;                // 64-bit tile mask ceiling (64 * 64)
constexpr int SKIP_BLOCKS = 2;             // blocks 0, 1 stay dense; 2..nb-1 sparse
constexpr int MIN_CHUNK_ROWS = 64;         // tail slices < 64 fall back cleanly to dense
constexpr int QUANTUM_HOPPER = 4;          // Hopper rg4 = 4-row Seer selector group
constexpr int QUANTUM_AMPERE = 8;          // Ampere WIDE_RB = 8-row sparsegrid80 group
constexpr int HEADS = 4;                   // OFold Pairformer TriAttn heads
constexpr int HEAD_DIM = 32;               // OFold Pairformer TriAttn head dim
constexpr int INNER = HEADS * HEAD_DIM;    // 128
constexpr int CHANNEL_Z = 512;             // OFold Pairformer pair width
constexpr int SEER_TILE = 64;              // 64 tokens per Seer tile
constexpr int SEER_MAX_TILES = 64;         // MAX_T / SEER_TILE

inline const char* backendName(Backend b) {
  switch (b) {
    case Backend::HopperSeer16: return "hopper_seer16";
    case Backend::AmpereWide80: return "ampere_wide80";
    default: return "none";
  }
}

inline int chunkQuantum(Backend b) {
  switch (b) {
    case Backend::HopperSeer16: return QUANTUM_HOPPER;
    case Backend::AmpereWide80: return QUANTUM_AMPERE;
    default: return 1;
  }
}

inline int defaultMinT(Backend b) {
  switch (b) {
    case Backend::HopperSeer16: return DEFAULT_MIN_T_HOPPER;
    case Backend::AmpereWide80: return DEFAULT_MIN_T_AMPERE;
    default: return 0;
  }
}

inline int hardMinT(Backend b) {
  switch (b) {
    case Backend::HopperSeer16: return HARD_MIN_T_HOPPER;
    case Backend::AmpereWide80: return HARD_MIN_T_AMPERE;
    default: return 0;
  }
}

inline int effectiveMinT(Backend b, int minTOverride) {
  if (b == Backend::None) return 0;
  const int hard = hardMinT(b);
  if (minTOverride <= 0) return defaultMinT(b);
  if (minTOverride < hard) return hard;
  if (minTOverride > MAX_T) return MAX_T;
  return minTOverride;
}

inline Backend selectBackend(int cc, bool hopperReady, bool ampereReady) {
  if (cc == 90 && hopperReady) return Backend::HopperSeer16;
  if ((cc == 80 || cc == 86) && ampereReady) return Backend::AmpereWide80;
  return Backend::None;
}

// Strict Pairformer-only scope: Template Pair Stack, MSA Pair, and Confidence Pairformer stay dense.
inline bool isPairformerStack(const char* prefix) {
  return prefix != nullptr && std::strcmp(prefix, "pairformer_stack/") == 0;
}

// Final recycle pass (passIdx == totalPasses - 1) is ALWAYS 100% dense.
inline bool isPassSparseEligible(int passIdx, int totalPasses) {
  return totalPasses >= 2 && passIdx >= 0 && passIdx < totalPasses - 1;
}

// Early blocks 0..(skipBlocks - 1) stay dense; blocks skipBlocks..nb-1 may run sparse.
inline bool isBlockSparseEligible(const char* prefix, int blockIdx, int skipBlocks = SKIP_BLOCKS) {
  return isPairformerStack(prefix) && blockIdx >= skipBlocks;
}

inline bool isJobEligible(Backend b, int T, bool allTokLive, bool exact, bool spattEnabled,
                          bool runtimeDisabled, bool ovfDisabled, int totalPasses,
                          int minTOverride = 0) {
  if (b == Backend::None) return false;
  if (exact || !spattEnabled || runtimeDisabled || ovfDisabled) return false;
  if (!allTokLive || totalPasses < 2) return false;
  const int minT = effectiveMinT(b, minTOverride);
  return T >= minT && T <= MAX_T;
}

// Multi-chain tile floor matching AF3 (af3.cu): pin every 64-token tile touched by a chain that
// does not possess at least one whole, unmixed 64-token tile (e.g., short peptides, ligands, ions).
inline uint64_t computeChainFloorMask(const int* chainIds, int T) {
  if (!chainIds || T <= 0 || T > MAX_T) return 0ull;
  struct ChainTiles {
    uint64_t mask = 0ull;
    uint64_t full = 0ull;
  };
  std::map<int, ChainTiles> chains;
  for (int j0 = 0; j0 < T; j0 += SEER_TILE) {
    const int j1 = std::min(T, j0 + SEER_TILE);
    const uint64_t bit = 1ull << (j0 / SEER_TILE);
    bool same = (j1 == j0 + SEER_TILE);
    const int c0 = chainIds[j0];
    for (int j = j0; j < j1; ++j) {
      chains[chainIds[j]].mask |= bit;
      if (chainIds[j] != c0) same = false;
    }
    if (same) chains[c0].full |= bit;
  }
  uint64_t pinned = 0ull;
  for (const auto& kv : chains) {
    if (kv.second.full == 0ull) pinned |= kv.second.mask;
  }
  return pinned;
}

// Compute a quantum-aligned chunk row step <= min(T, rowsMax) that distributes slices evenly
// and avoids leaving a sparse-ineligible tail (< MIN_CHUNK_ROWS) whenever mathematically avoidable.
inline int alignChunkStep(int T, int rowsMax, int quantum) {
  if (T <= 0 || rowsMax <= 0) return 0;
  if (rowsMax >= T) return T;
  if (quantum <= 1) return rowsMax;
  const int cap = (rowsMax / quantum) * quantum;
  if (cap < MIN_CHUNK_ROWS) return rowsMax;  // budget too small for sparse chunks -> dense fallback

  const int baseSlices = (T + cap - 1) / cap;
  auto stepFor = [&](int slices) -> int {
    const int raw = (T + slices - 1) / slices;
    int aligned = ((raw + quantum - 1) / quantum) * quantum;
    if (aligned > cap) aligned = cap;
    return aligned;
  };

  int best = stepFor(baseSlices);
  auto tailOf = [&](int step) -> int {
    if (step <= 0) return 0;
    const int rem = T % step;
    return rem == 0 ? step : rem;
  };

  if (tailOf(best) >= MIN_CHUNK_ROWS) return best;

  // Try increasing slice count so the last chunk grows >= MIN_CHUNK_ROWS without exceeding cap.
  const int maxSlices = std::min(T / MIN_CHUNK_ROWS + 1, baseSlices + 8);
  for (int s = baseSlices + 1; s <= maxSlices; ++s) {
    const int cand = stepFor(s);
    if (cand < MIN_CHUNK_ROWS) break;
    if (tailOf(cand) >= MIN_CHUNK_ROWS) return cand;
  }
  return best;
}

// Per-slice alignment and length guard. Any tail slice < MIN_CHUNK_ROWS or unaligned start
// returns false and falls back cleanly to dense ofoldFlash80.
inline bool isChunkEligible(Backend b, int T, int b0, int nb) {
  if (b == Backend::None || T <= 0 || b0 < 0 || nb < MIN_CHUNK_ROWS) return false;
  if (b0 > T || nb > T - b0) return false;
  const int q = chunkQuantum(b);
  if ((b0 % q) != 0) return false;
  return ((nb % q) == 0) || (b0 + nb == T);
}

// Exact power-of-2 V prescaling required by Hopper streamRows16_4x4K (p.outSc >= 16.f).
inline float hopperVScale(int T) { return (T > 2048) ? (1.0f / 64.0f) : (1.0f / 32.0f); }
inline float hopperOutScale(int T) { return (T > 2048) ? 64.0f : 32.0f; }

// Exact upper bound on chunk rows across pairUpdateCore80's triAttnStart (84 MiB) and triAttnEnd (64 MiB).
inline int maxChunkRowsBound(int T) {
  if (T <= 0) return 0;
  const size_t denom = (size_t)T * (size_t)CHANNEL_Z;
  const size_t maxR = ((size_t)84 << 20) / denom;
  return (int)std::max<size_t>(1u, std::min<size_t>((size_t)T, maxR));
}

// Strict 64-bit (size_t) alignment and scratch layout calculations (zero 32-bit overflow).
inline size_t align256(size_t n) {
  if (n > std::numeric_limits<size_t>::max() - 255u) return std::numeric_limits<size_t>::max();
  return (n + 255u) & ~size_t(255u);
}

inline size_t align16(size_t n) {
  if (n > std::numeric_limits<size_t>::max() - 15u) return std::numeric_limits<size_t>::max();
  return (n + 15u) & ~size_t(15u);
}

inline size_t hopperBMaxBytes(int heads = HEADS) {
  if (heads <= 0) return 0u;
  return (size_t)heads * (size_t)SEER_MAX_TILES * (size_t)SEER_MAX_TILES * sizeof(float);
}

inline size_t hopperSpBufBytes(int maxRows, int heads = HEADS) {
  if (maxRows <= 0 || heads <= 0) return 0u;
  const size_t rg4 = ((size_t)maxRows + 3u) / 4u;
  const size_t header = 16u * sizeof(uint32_t);
  const size_t masks = rg4 * (size_t)heads * (size_t)SEER_MAX_TILES * sizeof(uint64_t);
  return header + masks;
}

struct HopperLayout {
  size_t offOvf = 0;
  size_t offBMax = 0;
  size_t offSpBuf = 0;
  size_t totalBytes = 0;
};

inline HopperLayout hopperLayout(int maxRows, int heads = HEADS) {
  HopperLayout l{};
  size_t cur = 0u;
  l.offOvf = cur;
  cur = align256(cur + sizeof(unsigned));
  l.offBMax = cur;
  cur = align256(cur + hopperBMaxBytes(heads));
  l.offSpBuf = cur;
  cur = align256(cur + hopperSpBufBytes(maxRows, heads));
  l.totalBytes = cur;
  return l;
}

struct AmpereLayout {
  size_t offOvf = 0;
  size_t offMeta = 0;
  size_t totalBytes = 0;
};

inline AmpereLayout ampereLayout(size_t metaBytes) {
  AmpereLayout l{};
  size_t cur = 0u;
  l.offOvf = cur;
  cur = align256(cur + sizeof(unsigned));
  l.offMeta = cur;
  cur = align256(cur + metaBytes);
  l.totalBytes = cur;
  return l;
}

// Host-side mirror of sparsegrid80::layoutWideFor for unit testing 64-bit sizing bounds.
inline size_t ampereWideMetaBytesEstimate(int T, int maxRows, int heads = HEADS, int nkKeep = 16) {
  if (T <= 0 || maxRows <= 0 || heads <= 0 || nkKeep <= 0) return 0u;
  const size_t G = ((size_t)maxRows + (size_t)QUANTUM_AMPERE - 1u) / (size_t)QUANTUM_AMPERE;
  const size_t H = (size_t)heads;
  const size_t nqBlk = ((size_t)T + 31u) / 32u;
  const size_t nkBlk = ((size_t)T + 7u) / 8u;
  size_t cur = 0u;
  cur = align16(cur + G * H * nqBlk * (size_t)HEAD_DIM * sizeof(float));  // Q_blk
  cur = align16(cur + G * H * nqBlk * sizeof(float));                     // q_rad
  cur = align16(cur + G * H * nkBlk * (size_t)HEAD_DIM * sizeof(float));  // K_blk
  cur = align16(cur + G * H * nkBlk * sizeof(float));                     // k_rad
  cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));                 // b_lse
  cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));                 // b_mean
  cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));                 // b_pm
  cur = align16(cur + G * H * nqBlk * (size_t)nkKeep * sizeof(int32_t));  // BlkIdx
  return cur;
}

// Embedded inside TrunkV2Key and TrunkGraphKey so sparse passes (0..passes-2) and the dense
// final pass (passes-1) NEVER collide in the CUDA graph cache.
struct GraphKeyFields {
  bool passActive = false;
  bool allTokLive = false;
  int backend = 0;
  const void* scratch = nullptr;
  const void* ovf = nullptr;

  bool operator==(const GraphKeyFields& o) const {
    return passActive == o.passActive && allTokLive == o.allTokLive &&
           backend == o.backend && scratch == o.scratch && ovf == o.ovf;
  }
  bool operator!=(const GraphKeyFields& o) const { return !(*this == o); }
};

struct TraceStats {
  int totalPasses = 0;
  int sparsePasses = 0;
  int densePasses = 0;
  uint64_t sparseChunks = 0;
  uint64_t denseChunks = 0;
  uint64_t sparseHopper = 0;
  uint64_t sparseAmpere = 0;
  uint64_t denseEarlyBlocks = 0;
  uint64_t denseFinalPass = 0;
  uint64_t denseFallbackTail = 0;
  uint64_t ovfRetries = 0;
};

inline bool asciiEqIgnoreCase(const char* s, size_t n, const char* lit) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (lit[i] == '\0') return false;
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
    if (c != static_cast<unsigned char>(lit[i])) return false;
  }
  return lit[n] == '\0';
}

// Fail-closed boolean env parser:
//   - raw == nullptr (unset): returns defVal (*invalidOut = false).
//   - Trims leading & trailing ASCII whitespace.
//   - Accepts 0/1, true/false, on/off, yes/no, enable/disable (case-insensitive)
//     and strict base-10 integers (0 -> false, non-zero -> true).
//   - Empty/whitespace-only or unrecognized values set *invalidOut = true and FAIL CLOSED (false).
inline bool parseEnvBool(const char* raw, bool defVal, bool* invalidOut = nullptr) noexcept {
  if (invalidOut) *invalidOut = false;
  if (!raw) return defVal;
  auto isSpace = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
  };
  const char* b = raw;
  while (*b && isSpace(static_cast<unsigned char>(*b))) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && isSpace(static_cast<unsigned char>(*(e - 1)))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (len == 0u) {
    if (invalidOut) *invalidOut = true;
    return false;
  }
  if (asciiEqIgnoreCase(b, len, "false") || asciiEqIgnoreCase(b, len, "off") ||
      asciiEqIgnoreCase(b, len, "no") || asciiEqIgnoreCase(b, len, "disable") ||
      asciiEqIgnoreCase(b, len, "disabled")) {
    return false;
  }
  if (asciiEqIgnoreCase(b, len, "true") || asciiEqIgnoreCase(b, len, "on") ||
      asciiEqIgnoreCase(b, len, "yes") || asciiEqIgnoreCase(b, len, "enable") ||
      asciiEqIgnoreCase(b, len, "enabled")) {
    return true;
  }
  size_t i = 0;
  if (b[i] == '+' || b[i] == '-') ++i;
  if (i == len) {
    if (invalidOut) *invalidOut = true;
    return false;
  }
  bool anyNonZero = false;
  for (; i < len; ++i) {
    if (b[i] < '0' || b[i] > '9') {
      if (invalidOut) *invalidOut = true;
      return false;
    }
    if (b[i] != '0') anyNonZero = true;
  }
  return anyNonZero;
}

inline bool readEnvBool(const char* name, bool defVal, FILE* warnOut = stderr) noexcept {
  const char* raw = std::getenv(name);
  bool invalid = false;
  const bool val = parseEnvBool(raw, defVal, &invalid);
  if (invalid && warnOut) {
    std::fprintf(warnOut, "[OFOLD_SPATT] warning: unrecognized %s=\"%s\"; failing closed (disabled)\n",
                 name, raw);
  }
  return val;
}

inline int parseEnvMinT(const char* raw, bool* invalidOut = nullptr) noexcept {
  if (invalidOut) *invalidOut = false;
  if (!raw) return 0;
  auto isSpace = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
  };
  const char* b = raw;
  while (*b && isSpace(static_cast<unsigned char>(*b))) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && isSpace(static_cast<unsigned char>(*(e - 1)))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (len == 0u) {
    if (invalidOut) *invalidOut = true;
    return 0;
  }
  long val = 0;
  for (size_t i = 0; i < len; ++i) {
    if (b[i] < '0' || b[i] > '9') {
      if (invalidOut) *invalidOut = true;
      return 0;
    }
    val = val * 10 + (b[i] - '0');
    if (val > MAX_T) {
      if (invalidOut) *invalidOut = true;
      return 0;
    }
  }
  if (val <= 0) {
    if (invalidOut) *invalidOut = true;
    return 0;
  }
  return static_cast<int>(val);
}

inline int readEnvMinT(const char* name, FILE* warnOut = stderr) noexcept {
  const char* raw = std::getenv(name);
  bool invalid = false;
  const int val = parseEnvMinT(raw, &invalid);
  if (invalid && warnOut) {
    std::fprintf(warnOut, "[OFOLD_SPATT] warning: invalid %s=\"%s\"; ignoring override (using default minT)\n",
                 name, raw);
  }
  return val;
}

// Runtime opt-out and diagnostics: active ONLY when both LF_OFOLD_SPATT=1 and LF_OFOLD_SPATT_ENV=1.
// Normal -DLF_OFOLD_SPATT=1 builds make 0 std::getenv() calls (pure compile-time control).
inline bool runtimeOptOut() noexcept {
#if LF_OFOLD_SPATT == 0
  return true;
#elif LF_OFOLD_SPATT_ENV == 0
  return false;
#else
  static const bool optOut = !readEnvBool("OFOLD_SPATT", true);
  return optOut;
#endif
}

inline bool traceEnabled() noexcept {
#if LF_OFOLD_SPATT == 0 || LF_OFOLD_SPATT_ENV == 0
  return false;
#else
  static const bool on = readEnvBool("OFOLD_SPATT_TRACE", false);
  return on;
#endif
}

inline int runtimeMinTOverride() noexcept {
#if LF_OFOLD_SPATT == 0 || LF_OFOLD_SPATT_ENV == 0
  return 0;
#else
  static const int minT = readEnvMinT("OFOLD_SPATT_MIN_T");
  return minT;
#endif
}

}  // namespace spatt
}  // namespace ofo

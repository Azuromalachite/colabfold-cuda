// seer_wide_safe.h - Pure C++17 policy, chain-floor rescue spec, buffer geometry,
// runtime state/RAII guards, and host reference selector for safe opt-in Hopper
// (sm_90a) Wide SeerAttention on Mol-1 (H=10), OpenDDE (H=12), and OpenDDE-v2
// (H=16) under --approx=2 --spatt (LF_FL_SEER_WIDE_SAFE=0).
//
// Design invariants:
//   - Compile-time default-OFF: LF_FL_SEER_WIDE_SAFE=0 produces 0 preprocessed code
//     difference across host, sm_90a, sm_80, and LF_AF2_ONLY=1 (cf-af2).
//   - Strict model allowlist: ONLY mol1 (H=10, C=320 Pairformer / C=448 trunk),
//     opendde (H=12, C=384), and opendde_v2 (H=16, C=512). Protenix-2, OpenBind-0,
//     Boltz-2, RoseTTAFold3, Chai-1, IntelliFold-2, and all other models remain
//     100% bit-exact untouched.
//   - Accuracy-preserving policy (fixes Mol-1's earlier -0.0048 6-seed FoldBench dip):
//       * Pairformer-only (skips MSA, template, 2x refiner, confidence blocks)
//       * Leading SKIP_B=4 Pairformer blocks dense (blocks 0..3)
//       * Final trunk pass 100% dense (pass < lastPass)
//       * WIDE_PEAK=2 max-over-QT ranking (both 8-bit and 16-bit)
//       * ChainFloorSpec (CAP=16, order-independent overflow fail-safe) per-chain
//         best-tile rescue across multi-chain complexes (both 8-bit and 16-bit)
//       * Safer retention: F=75%, T=60, minK=4, maxK=64 + consumer tail pinning
//       * Non-finite score all-ones (fullM) dense fail-safe
//   - Runtime controls (active only when LF_FL_SEER_WIDE_SAFE=1):
//       * AF3_SEER_WIDE_SAFE=0       -> bit-exact runtime opt-out vs cf-af3-off
//       * AF3_SEER_WIDE_SAFE_TRACE=1 -> exact sparse/dense launch counts + policy
//   - Exception safety (PLUMB PR #2085 rule):
//       * Never publish device pointers or CHAIN_FLOOR_MASK into TLS before all
//         potentially throwing host ops (FORGET_HOOKS, M.i("batch.asymId"),
//         std::map, lfMalloc) succeed; commit noexcept into TLS, clean up via
//         noexcept RAII + FORGET_HOOKS for --serve / --batch.
#pragma once
#ifndef LF_ONCE_P
#define LF_ONCE_P inline
#define LF_BODY_P 1
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <type_traits>
#include <vector>

#ifndef LF_FL_SEER_WIDE_SAFE
#define LF_FL_SEER_WIDE_SAFE 0
#endif
#if LF_FL_SEER_WIDE_SAFE != 0 && LF_FL_SEER_WIDE_SAFE != 1
#error "LF_FL_SEER_WIDE_SAFE must be 0 or 1"
#endif

// Unconditionally default-OFF: normal -DLF_FL_SEER_WIDE_SAFE=1 builds make 0 std::getenv() calls.
// Opt in explicitly via -DLF_FL_SEER_WIDE_SAFE_ENV=1 for same-binary A/B or trace diagnostics.
#ifndef LF_FL_SEER_WIDE_SAFE_ENV
#define LF_FL_SEER_WIDE_SAFE_ENV 0
#endif
#if LF_FL_SEER_WIDE_SAFE_ENV != 0 && LF_FL_SEER_WIDE_SAFE_ENV != 1
#error "LF_FL_SEER_WIDE_SAFE_ENV must be 0 or 1"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_SKIP_B
#define LF_FL_SEER_WIDE_SAFE_SKIP_B 4
#endif
#if LF_FL_SEER_WIDE_SAFE_SKIP_B < 0 || LF_FL_SEER_WIDE_SAFE_SKIP_B > 48
#error "LF_FL_SEER_WIDE_SAFE_SKIP_B must be in 0..48"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_F
#define LF_FL_SEER_WIDE_SAFE_F 75
#endif
#if LF_FL_SEER_WIDE_SAFE_F < 1 || LF_FL_SEER_WIDE_SAFE_F > 100
#error "LF_FL_SEER_WIDE_SAFE_F must be in 1..100"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_T
#define LF_FL_SEER_WIDE_SAFE_T 60
#endif
#if LF_FL_SEER_WIDE_SAFE_T < 0 || LF_FL_SEER_WIDE_SAFE_T > 500
#error "LF_FL_SEER_WIDE_SAFE_T must be in 0..500"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_MIN_K
#define LF_FL_SEER_WIDE_SAFE_MIN_K 4
#endif
#if LF_FL_SEER_WIDE_SAFE_MIN_K < 3 || LF_FL_SEER_WIDE_SAFE_MIN_K > 64
#error "LF_FL_SEER_WIDE_SAFE_MIN_K must be in 3..64"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_MAX_K
#define LF_FL_SEER_WIDE_SAFE_MAX_K 64
#endif
#if LF_FL_SEER_WIDE_SAFE_MAX_K < LF_FL_SEER_WIDE_SAFE_MIN_K || LF_FL_SEER_WIDE_SAFE_MAX_K > 64
#error "LF_FL_SEER_WIDE_SAFE_MAX_K must be in MIN_K..64"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_PEAK
#define LF_FL_SEER_WIDE_SAFE_PEAK 2
#endif
#if LF_FL_SEER_WIDE_SAFE_PEAK < 0 || LF_FL_SEER_WIDE_SAFE_PEAK > 2
#error "LF_FL_SEER_WIDE_SAFE_PEAK must be 0, 1, or 2"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_CHAINS
#define LF_FL_SEER_WIDE_SAFE_CHAINS 1
#endif
#if LF_FL_SEER_WIDE_SAFE_CHAINS != 0 && LF_FL_SEER_WIDE_SAFE_CHAINS != 1
#error "LF_FL_SEER_WIDE_SAFE_CHAINS must be 0 or 1"
#endif

#ifndef LF_FL_SEER_WIDE_SAFE_MIN_N
#define LF_FL_SEER_WIDE_SAFE_MIN_N 900
#endif
#ifndef LF_FL_SEER_WIDE_SAFE_MIN_N16
#define LF_FL_SEER_WIDE_SAFE_MIN_N16 961
#endif
#ifndef LF_FL_SEER_WIDE_SAFE_MAX_N
#define LF_FL_SEER_WIDE_SAFE_MAX_N 4096
#endif
#if LF_FL_SEER_WIDE_SAFE_MIN_N < 700 || LF_FL_SEER_WIDE_SAFE_MIN_N > LF_FL_SEER_WIDE_SAFE_MAX_N || LF_FL_SEER_WIDE_SAFE_MAX_N > 4096
#error "LF_FL_SEER_WIDE_SAFE_MIN_N/MAX_N must satisfy 700 <= MIN_N <= MAX_N <= 4096"
#endif
#if LF_FL_SEER_WIDE_SAFE_MIN_N16 < 700 || LF_FL_SEER_WIDE_SAFE_MIN_N16 > LF_FL_SEER_WIDE_SAFE_MAX_N
#error "LF_FL_SEER_WIDE_SAFE_MIN_N16 must satisfy 700 <= MIN_N16 <= MAX_N"
#endif

// Match common.cuh / tu_common.cuh / seer_meta.cuh default (empty unless -DLF_TLS=thread_local).
// Keeping identical LF_TLS across all TUs prevents thread_local vs non-thread_local ODR mismatch.
#ifndef LF_TLS
#define LF_TLS
#endif

namespace seer_wide_safe {

static constexpr int MAX_H = 16;
static constexpr int HEAD_DIM = 32;
static constexpr int TILE_SZ = 64;
static constexpr int MIN_N = LF_FL_SEER_WIDE_SAFE_MIN_N;
static constexpr int MIN_N16 = LF_FL_SEER_WIDE_SAFE_MIN_N16;
static constexpr int MAX_N = LF_FL_SEER_WIDE_SAFE_MAX_N;
static constexpr int MAX_TILES = 64;
static constexpr int MAX_RG4 = 1024;
static constexpr int HEADER_U32 = 16;
static constexpr int SKIP_BLOCKS = LF_FL_SEER_WIDE_SAFE_SKIP_B;
static constexpr int MASS_FLOOR_PCT = LF_FL_SEER_WIDE_SAFE_F;
static constexpr int THR_PCT = LF_FL_SEER_WIDE_SAFE_T;
static constexpr int MIN_K = LF_FL_SEER_WIDE_SAFE_MIN_K;
static constexpr int MAX_K = LF_FL_SEER_WIDE_SAFE_MAX_K;
static constexpr int PEAK_MODE = LF_FL_SEER_WIDE_SAFE_PEAK;
static constexpr bool CHAIN_RESCUE = (LF_FL_SEER_WIDE_SAFE_CHAINS != 0);
static constexpr size_t DEFAULT_STATIC_SMEM_BYTES = 49152u;
static constexpr size_t HOPPER_MAX_SMEM_BYTES = 232448u;

enum class Model : uint8_t {
  None = 0,
  Mol1 = 1,
  OpenDDE = 2,
  OpenDDEv2 = 3,
};

inline constexpr bool compileEnabled() noexcept {
  return LF_FL_SEER_WIDE_SAFE != 0;
}

inline bool asciiEqIgnoreCase(const char* s, size_t n, const char* lit) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (lit[i] == '\0') return false;
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
    if (c != static_cast<unsigned char>(lit[i])) return false;
  }
  return lit[n] == '\0';
}

// Parse an optional boolean env switch with fail-closed semantics:
//   - e == nullptr (unset): returns defaultVal (*invalidOut = false).
//   - Trims leading & trailing ASCII whitespace.
//   - Accepts 0/1, true/false, on/off, yes/no, enable/disable (case-insensitive)
//     and strict base-10 integers (0 -> false, non-zero -> true).
//   - Present-but-empty or unrecognized values set *invalidOut = true and FAIL CLOSED
//     (return false) so a malformed kill switch never silently leaves the kernel active.
inline bool parseEnvFlag(const char* e, bool defaultVal, bool* invalidOut = nullptr) noexcept {
  if (invalidOut) *invalidOut = false;
  if (!e) return defaultVal;
  auto isSpace = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
  };
  const char* b = e;
  while (*b && isSpace(static_cast<unsigned char>(*b))) ++b;
  const char* end = b + std::strlen(b);
  while (end > b && isSpace(static_cast<unsigned char>(*(end - 1)))) --end;
  const size_t len = static_cast<size_t>(end - b);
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

inline bool readEnvFlag(const char* name, bool defaultVal, FILE* warnOut = stderr) noexcept {
  const char* raw = std::getenv(name);
  bool invalid = false;
  const bool val = parseEnvFlag(raw, defaultVal, &invalid);
  if (invalid && warnOut) {
    std::fprintf(warnOut, "[FL_SEER_WIDE_SAFE] warning: unrecognized %s=\"%s\"; failing closed (disabled)\n",
                 name, raw);
  }
  return val;
}

// Runtime opt-out: active ONLY when both LF_FL_SEER_WIDE_SAFE=1 and LF_FL_SEER_WIDE_SAFE_ENV=1.
// Normal -DLF_FL_SEER_WIDE_SAFE=1 builds make 0 std::getenv() calls (pure compile-time control).
inline bool enabled() noexcept {
#if LF_FL_SEER_WIDE_SAFE == 0
  return false;
#elif LF_FL_SEER_WIDE_SAFE_ENV == 0
  return true;
#else
  static const bool v = readEnvFlag("AF3_SEER_WIDE_SAFE", true);
  return v;
#endif
}

// Runtime diagnostic trace: active ONLY when both LF_FL_SEER_WIDE_SAFE=1 and LF_FL_SEER_WIDE_SAFE_ENV=1.
inline bool traceEnabled() noexcept {
#if LF_FL_SEER_WIDE_SAFE == 0 || LF_FL_SEER_WIDE_SAFE_ENV == 0
  return false;
#else
  static const bool v = readEnvFlag("AF3_SEER_WIDE_SAFE_TRACE", false);
  return v;
#endif
}

// Strict model allowlist: ONLY mol1 (H=10), opendde (H=12), and opendde_v2 (H=16).
// Leaves protenix2, openbind0, boltz2, rosettafold3, chai1, intellifold2, and all others untouched.
inline Model classifyModel(const char* name) noexcept {
  if (!name) return Model::None;
  if (std::strcmp(name, "mol1") == 0) return Model::Mol1;
  if (std::strcmp(name, "opendde") == 0) return Model::OpenDDE;
  if (std::strcmp(name, "opendde_v2") == 0) return Model::OpenDDEv2;
  return Model::None;
}

inline constexpr int expectedHeads(Model m) noexcept {
  switch (m) {
    case Model::Mol1:      return 10;
    case Model::OpenDDE:   return 12;
    case Model::OpenDDEv2: return 16;
    default:               return 0;
  }
}

inline constexpr int expectedChannels(Model m) noexcept {
  return expectedHeads(m) * HEAD_DIM;
}

// Mol-1 carries C=448 in the outer MSA trunk and narrows to C=320 (H=10, D=32) inside
// trunk.pairformerBlocks.*; OpenDDE (384) and OpenDDE-v2 (512) match both.
inline constexpr int expectedTrunkChannels(Model m) noexcept {
  switch (m) {
    case Model::Mol1:      return 448;
    case Model::OpenDDE:   return 384;
    case Model::OpenDDEv2: return 512;
    default:               return 0;
  }
}

inline constexpr bool trunkChannelsMatch(Model m, int C) noexcept {
  return m != Model::None && (C == expectedTrunkChannels(m) || C == expectedChannels(m));
}

inline constexpr const char* modelName(Model m) noexcept {
  switch (m) {
    case Model::Mol1:      return "mol1";
    case Model::OpenDDE:   return "opendde";
    case Model::OpenDDEv2: return "opendde_v2";
    default:               return "none";
  }
}

inline constexpr int minNFor(bool is8Bit) noexcept {
  return is8Bit ? MIN_N : MIN_N16;
}

// Match consumer tail-tile pinning:
//   - 8-bit streamRows8_4x4K pins tiles-1 for LAST < 64 (last <= 48).
//   - 16-bit streamRows16_4x4K pins tiles-1 whenever (n & 63) != 0.
inline constexpr bool pinTailFor(int n, bool is8Bit) noexcept {
  if (n <= 0) return false;
  const int last = ((n - 1) & 63) + 1;
  return is8Bit ? (last <= 48) : ((n & 63) != 0);
}

struct JobGate {
  Model model = Model::None;
  bool is8Bit = true;
  bool runtimeOn = false;
  bool fast = false;
  int cc = 0;
  bool hopperKernels = false;
  bool allowApprox = false;
  bool approx2 = false;
  bool spatt = false;
  int n = 0;
  int C = 0;
  int pairHeads = 0;
  int pairDim = HEAD_DIM;
  bool sharded = false;
  int recycleTolerance = 0;
  bool pvHaccOff = false;
  bool pvHaccHold = false;
  bool pv8tRefused = false;
  int lastPass = 0;
  int flSpLimit = 0;
  bool hasAsymId = false;
  size_t asymLen = 0;
  bool vScaleOk = true;
};

inline bool jobEligible(const JobGate& g) noexcept {
  if (!g.runtimeOn || g.model == Model::None) return false;
  if (!g.fast || g.cc != 90 || !g.hopperKernels) return false;
  if (!g.allowApprox || !g.approx2 || !g.spatt) return false;
  const int minN = minNFor(g.is8Bit);
  if (g.n < minN || g.n > MAX_N) return false;
  const int tiles = (g.n + TILE_SZ - 1) / TILE_SZ;
  if (tiles < 4 || tiles > MAX_TILES) return false;
  const int h = expectedHeads(g.model);
  if (h <= 4 || h > MAX_H) return false;
  if (!trunkChannelsMatch(g.model, g.C)) return false;
  if (g.pairHeads != h || g.pairDim != HEAD_DIM) return false;
  if (g.sharded || g.recycleTolerance > 0) return false;
  if (g.pvHaccOff || g.pvHaccHold || g.pv8tRefused) return false;
  if (g.lastPass <= 0 || g.flSpLimit <= 0) return false;
  if (!g.hasAsymId || g.asymLen != (size_t)g.n) return false;
  if (!g.vScaleOk) return false;
  return true;
}

// Final trunk pass (pass == lastPass) is ALWAYS 100% dense.
inline constexpr bool passEligible(int pass, int lastPass, int flSpLimit) noexcept {
  return pass >= 0 && lastPass > 0 && pass < lastPass && pass < flSpLimit;
}

// Strictly matches trunk Pairformer blocks at index >= skipBlocks:
//   "trunk.pairformerBlocks.<k>"
//   "trunk.pairformerBlocks.<k>.<sub...>"
// Rejects blocks 0..(skipBlocks-1), trunk.msaBlocks.*, trunk.template.blocks.*,
// refiner.blocks.* (OpenDDE/OpenDDE-v2 2x structural refiner), confidence.blocks.*,
// negative / non-canonical leading-zero / malformed prefixes.
inline bool blockEligible(const char* pre, int skipBlocks = SKIP_BLOCKS, int* blkOut = nullptr) noexcept {
  if (blkOut) *blkOut = -1;
  if (!pre || skipBlocks < 0) return false;
  constexpr char kPref[] = "trunk.pairformerBlocks.";
  constexpr size_t kPrefLen = sizeof(kPref) - 1;
  if (std::strncmp(pre, kPref, kPrefLen) != 0) return false;
  const char* p = pre + kPrefLen;
  if (*p < '0' || *p > '9') return false;
  if (p[0] == '0' && p[1] >= '0' && p[1] <= '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    if (idx > 100000) return false;
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  if (*p != '\0' && *p != '.') return false;
  if (blkOut) *blkOut = idx;
  return idx >= skipBlocks;
}

// Exact device buffer sizing for H in {10, 12, 16} and N in [900, 4096].
struct BufLayout {
  size_t bMaxBytes = 0;
  size_t spBufBytes = 0;
  size_t totalBytes = 0;
  int tiles = 0;
  int rg4 = 0;
  int heads = 0;
  bool valid = false;
};

inline BufLayout wideBufLayout(int n, int heads) noexcept {
  BufLayout l{};
  if (n < 1 || n > MAX_N || heads <= 4 || heads > MAX_H) return l;
  l.tiles = (n + TILE_SZ - 1) / TILE_SZ;
  l.rg4 = (n + 3) / 4;
  l.heads = heads;
  l.bMaxBytes = (size_t)heads * (size_t)MAX_TILES * (size_t)MAX_TILES * sizeof(float);
  l.spBufBytes = (size_t)HEADER_U32 * sizeof(uint32_t) +
                 (size_t)l.rg4 * (size_t)heads * (size_t)MAX_TILES * sizeof(uint64_t);
  l.totalBytes = l.bMaxBytes + l.spBufBytes;
  l.valid = (l.tiles <= MAX_TILES && l.rg4 <= MAX_RG4 && (l.bMaxBytes % 64u) == 0u);
  return l;
}

inline BufLayout wide8BufLayout(int n, int heads) noexcept {
  return wideBufLayout(n, heads);
}

inline BufLayout wide16BufLayout(int n, int heads) noexcept {
  return wideBufLayout(n, heads);
}

// Static SMEM footprint of seerWideJointMaskK / seerGated16JointMaskK (independent of H).
inline constexpr size_t jointSelectorSmemBytes(int maxT, bool pairHf) noexcept {
  const size_t cols = (maxT < 32) ? 32u : (size_t)maxT;
  const size_t nHf = pairHf ? 2u : 1u;
  const size_t sQ = (size_t)maxT * 32u * sizeof(uint16_t);
  const size_t sK = (size_t)maxT * 34u * sizeof(uint16_t);
  const size_t sW = nHf * (size_t)maxT * cols * sizeof(float);
  const size_t sBad = nHf * sizeof(uint32_t);
  return sQ + sK + sW + sBad;
}

static_assert(jointSelectorSmemBytes(16, false) == 4164u, "MAX_T=16 single-half SMEM");
static_assert(jointSelectorSmemBytes(16, true) == 6216u, "MAX_T=16 paired-half SMEM");
static_assert(jointSelectorSmemBytes(32, false) == 8324u, "MAX_T=32 single-half SMEM");
static_assert(jointSelectorSmemBytes(32, true) == 12424u, "MAX_T=32 paired-half SMEM");
static_assert(jointSelectorSmemBytes(64, false) == 24836u, "MAX_T=64 single-half SMEM");
static_assert(jointSelectorSmemBytes(64, true) == 41224u, "MAX_T=64 paired-half SMEM");
static_assert(jointSelectorSmemBytes(64, true) <= DEFAULT_STATIC_SMEM_BYTES,
              "Wide joint selector static SMEM must fit 48 KiB default");

// Trivially copyable, graph-safe per-chain floor & best-tile rescue specification
// passed by value via __grid_constant__ to both 8-bit and 16-bit wide joint selectors.
//   - pinned: bitmask of tiles belonging to short/mixed-only chains (no pure 64-tok tile),
//             unconditionally forced into every work item's mask (matches FL16_CHAIN_FLOOR_MASK).
//   - mask[0..count-1]: for each multi-chain complex with 2 <= nFullChains <= CAP, the pure
//             64-token tile bitmask of each full chain. After F/T selection, if a chain has
//             zero selected tiles in m, its highest-scoring tile is rescued.
//   - Overflow fail-safe (> CAP full chains): conservatively pins ALL full-chain tiles into
//             pinned and sets count = 0, guaranteeing order-invariance and zero dropped chains.
struct ChainFloorSpec {
  static constexpr int CAP = 16;
  uint64_t pinned;
  uint64_t mask[CAP];
  int count;
};
static_assert(std::is_trivially_copyable_v<ChainFloorSpec>,
              "ChainFloorSpec must be trivially copyable for __grid_constant__");
static_assert(std::is_standard_layout_v<ChainFloorSpec>,
              "ChainFloorSpec must be standard layout");
static_assert(sizeof(ChainFloorSpec) <= 256u,
              "ChainFloorSpec must stay compact in kernel parameter space");

inline int popcount64(uint64_t x) noexcept {
  int c = 0;
  while (x) {
    x &= (x - 1ull);
    ++c;
  }
  return c;
}

// Build ChainFloorSpec from batch.asymId[0..n-1].
// Pure host function (may allocate std::map): ALWAYS invoke before publishing any
// TLS state or allocating device memory (PLUMB PR #2085 exception-safety rule).
inline ChainFloorSpec buildChainFloor(const int* asymId, int n) {
  ChainFloorSpec out{};
  if (!asymId || n <= 0 || n > MAX_N) return out;
  struct ChainTiles {
    uint64_t touched = 0ull;
    uint64_t full = 0ull;
  };
  std::map<int, ChainTiles> chains;
  for (int j0 = 0; j0 < n; j0 += TILE_SZ) {
    const int tileIdx = j0 / TILE_SZ;
    if (tileIdx >= MAX_TILES) break;
    const uint64_t bit = 1ull << tileIdx;
    const int j1 = std::min(n, j0 + TILE_SZ);
    bool same = (j1 == j0 + TILE_SZ);
    const int firstId = asymId[j0];
    for (int j = j0; j < j1; ++j) {
      chains[asymId[j]].touched |= bit;
      if (asymId[j] != firstId) same = false;
    }
    if (same) chains[firstId].full |= bit;
  }
  int nFullChains = 0;
  for (const auto& kv : chains) {
    if (!kv.second.full) {
      out.pinned |= kv.second.touched;
    } else {
      ++nFullChains;
    }
  }
  if (nFullChains >= 2) {
    if (nFullChains <= ChainFloorSpec::CAP) {
      for (const auto& kv : chains) {
        if (!kv.second.full) continue;
        out.mask[out.count++] = kv.second.full;
      }
    } else {
      // Conservative order-independent fail-safe when > CAP full chains exist.
      for (const auto& kv : chains) {
        if (kv.second.full) out.pinned |= kv.second.full;
      }
      out.count = 0;
    }
  }
  return out;
}

// Exact eager + CUDA-graph capture/replay sparse & dense call accounting.
struct TraceState {
  uint64_t eagerSparse = 0;
  uint64_t capturedSparse = 0;
  uint64_t replayedSparse = 0;
  uint64_t eagerDense = 0;
  uint64_t capturedDense = 0;
  uint64_t replayedDense = 0;

  void reset() noexcept {
    eagerSparse = 0;
    capturedSparse = 0;
    replayedSparse = 0;
    eagerDense = 0;
    capturedDense = 0;
    replayedDense = 0;
  }
  void recordSparse(bool capturing) noexcept {
    if (capturing) ++capturedSparse;
    else ++eagerSparse;
  }
  void recordDense(bool capturing) noexcept {
    if (capturing) ++capturedDense;
    else ++eagerDense;
  }
  void beginCapture() noexcept {
    capturedSparse = 0;
    capturedDense = 0;
  }
  void onGraphLaunch() noexcept {
    replayedSparse += capturedSparse;
    replayedDense += capturedDense;
  }
  void onGraphDestroy() noexcept {
    capturedSparse = 0;
    capturedDense = 0;
  }
  uint64_t totalSparse() const noexcept { return eagerSparse + replayedSparse; }
  uint64_t totalDense() const noexcept { return eagerDense + replayedDense; }
  uint64_t totalCalls() const noexcept { return totalSparse() + totalDense(); }
};

struct RuntimeState {
  bool active = false;
  bool capturing = false;
  bool is8Bit = true;
  Model model = Model::None;
  int n = 0;
  int heads = 0;
  ChainFloorSpec chainFloor{};
  TraceState trace{};
};

inline LF_TLS RuntimeState STATE{};

inline void resetState() noexcept {
  STATE = RuntimeState{};
}

// Strictly noexcept TLS commit called ONLY after all throwing ops & allocations succeed.
inline void beginJob(Model m, bool is8Bit, int n, int heads, const ChainFloorSpec& floor) noexcept {
  STATE = RuntimeState{};
  const int minN = minNFor(is8Bit);
  STATE.active = (m != Model::None && n >= minN && n <= MAX_N && heads > 4 && heads <= MAX_H);
  STATE.is8Bit = is8Bit;
  STATE.model = m;
  STATE.n = n;
  STATE.heads = heads;
  STATE.chainFloor = floor;
}

inline void recordSparse(bool capturing) noexcept {
  if (STATE.active) STATE.trace.recordSparse(capturing);
}

inline void recordDense(bool capturing) noexcept {
  if (STATE.active) STATE.trace.recordDense(capturing);
}

inline void onGraphLaunch() noexcept {
  if (STATE.active) STATE.trace.onGraphLaunch();
}

inline void onGraphDestroy() noexcept {
  STATE.trace.onGraphDestroy();
}

inline void emitTrace(FILE* out = stderr) noexcept {
  if (!out || !STATE.active) return;
  std::fprintf(
      out,
      "[FL_SEER_WIDE_SAFE_TRACE] model=%s mode=%s n=%d H=%d skipB=%d "
      "F=%d T=%d minK=%d maxK=%d peak=%d chainFloors=%d pinned=%d sparse=%llu dense=%llu\n",
      modelName(STATE.model),
      STATE.is8Bit ? "8b" : "16b",
      STATE.n,
      STATE.heads,
      SKIP_BLOCKS,
      MASS_FLOOR_PCT,
      THR_PCT,
      MIN_K,
      MAX_K,
      PEAK_MODE,
      STATE.chainFloor.count,
      popcount64(STATE.chainFloor.pinned),
      (unsigned long long)STATE.trace.totalSparse(),
      (unsigned long long)STATE.trace.totalDense());
}

struct CaptureScope {
  bool prev = false;
  CaptureScope() noexcept : prev(STATE.capturing) {
    STATE.capturing = true;
    STATE.trace.beginCapture();
  }
  CaptureScope(const CaptureScope&) = delete;
  CaptureScope& operator=(const CaptureScope&) = delete;
  ~CaptureScope() noexcept { STATE.capturing = prev; }
};
static_assert(std::is_nothrow_destructible_v<CaptureScope>,
              "CaptureScope destructor must be noexcept");

struct JobScope {
  bool traceOut = false;
  bool finished = false;
  explicit JobScope(bool emitOnFinish = false) noexcept : traceOut(emitOnFinish) {}
  JobScope(const JobScope&) = delete;
  JobScope& operator=(const JobScope&) = delete;
  void finish(FILE* out = stderr) noexcept {
    if (!finished) {
      finished = true;
      if (traceOut && STATE.active) emitTrace(out);
      resetState();
    }
  }
  ~JobScope() noexcept {
    if (!finished) {
      finished = true;
      resetState();
    }
  }
};
static_assert(std::is_nothrow_destructible_v<JobScope>,
              "JobScope destructor must be noexcept");

// Pure C++17 host reference implementation mirroring GPU jointPhaseB + jointPhaseC:
//   - scores[qt * tiles + kt]: FP32 logit (dot(qMean[qt], kMean[kt]) + bMax[qt, kt])
//   - Any non-finite score or >= 1e29f triggers all-ones (fullM) fail-safe.
//   - peakMode: 0 = mean over QT, 1 = mean + post-F/T per-QT non-diag peak pin, 2 = max-over-QT.
//   - chainRescue: when true, applies ChainFloorSpec per-chain best-tile rescue after F/T.
LF_ONCE_P uint64_t selectJointMaskRef(
    const float* scores, int tiles, int q0, int width,
    int rowStart, int rowEnd, int chunkRow0,
    uint32_t spDiag, const ChainFloorSpec& floor,
    int massFloorPct, int thrPct, int minKeep, int maxKeep,
    bool pinLast, int peakMode, bool chainRescue)
#if LF_BODY_P
{
  if (tiles < 1 || tiles > MAX_TILES) return 0ull;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  if (!scores || q0 < 0 || width < 1 || q0 + width > tiles) return fullM;

  // Phase B: per-QT log2 softmax with strict non-finite fail-safe.
  std::vector<float> sW((size_t)width * (size_t)tiles, 0.f);
  bool bad = false;
  for (int qi = 0; qi < width; ++qi) {
    const float* row = scores + (size_t)(q0 + qi) * (size_t)tiles;
    float mx = -1e30f;
    for (int kt = 0; kt < tiles; ++kt) {
      const float s = row[kt];
      if (!std::isfinite(s) || s >= 1e29f) {
        bad = true;
        break;
      }
      if (s > mx) mx = s;
    }
    if (bad) break;
    float z = 0.f;
    for (int kt = 0; kt < tiles; ++kt) {
      const float s = row[kt];
      const float e = (s > -1e20f && mx > -1e20f) ? std::exp2(s - mx) : 0.f;
      sW[(size_t)qi * (size_t)tiles + (size_t)kt] = e;
      z += e;
    }
    if (!(z > 0.f) || !std::isfinite(z)) {
      bad = true;
      break;
    }
    const float invZ = 1.f / z;
    for (int kt = 0; kt < tiles; ++kt) {
      sW[(size_t)qi * (size_t)tiles + (size_t)kt] *= invZ;
    }
  }
  const float massFloor = 0.01f * (float)massFloorPct;
  const float thr = 0.01f * (float)thrPct;
  if (bad || massFloor >= 1.f) return fullM;

  // Phase C: QT aggregation (mean vs max-over-QT).
  std::vector<float> p((size_t)tiles, 0.f);
  for (int qi = 0; qi < width; ++qi) {
    for (int kt = 0; kt < tiles; ++kt) {
      const float w = sW[(size_t)qi * (size_t)tiles + (size_t)kt];
      if (peakMode == 2) {
        if (w > p[(size_t)kt]) p[(size_t)kt] = w;
      } else {
        p[(size_t)kt] += w;
      }
    }
  }
  float pSum = 0.f;
  for (int kt = 0; kt < tiles; ++kt) pSum += p[(size_t)kt];
  if (pSum > 0.f && std::isfinite(pSum)) {
    const float invS = 1.f / pSum;
    for (int kt = 0; kt < tiles; ++kt) p[(size_t)kt] *= invS;
  } else {
    const float uni = 1.f / (float)tiles;
    for (int kt = 0; kt < tiles; ++kt) p[(size_t)kt] = uni;
  }

  auto keyOf = [](float v) -> uint32_t {
    if (v <= 0.f) return 1u;
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u + 1u;
  };

  uint64_t fMask = floor.pinned | (pinLast ? (1ull << (tiles - 1)) : 0ull);
  if ((spDiag & 2u) && rowEnd > rowStart) {
    const int first = (chunkRow0 + rowStart) >> 6;
    const int last = (chunkRow0 + rowEnd - 1) >> 6;
    if (first >= 0 && first < tiles) fMask |= (1ull << first);
    if (last >= 0 && last < tiles) fMask |= (1ull << last);
    if (spDiag & 8u) {
      if (first > 0 && first - 1 < tiles) fMask |= (1ull << (first - 1));
      if (last + 1 >= 0 && last + 1 < tiles) fMask |= (1ull << (last + 1));
    }
  }

  const int kMin = std::min(std::max(minKeep, 3), tiles);
  const int kMax = std::min(std::max(maxKeep, kMin), tiles);
  uint64_t m = fMask & fullM;
  float kept = 0.f;
  for (int kt = 0; kt < tiles; ++kt) {
    if ((m >> kt) & 1ull) kept += p[(size_t)kt];
  }
  while ((kept < massFloor || popcount64(m) < kMin || thr > 0.f) && popcount64(m) < kMax && m != fullM) {
    uint32_t bestK = 0u;
    int bestI = -1;
    for (int kt = 0; kt < tiles; ++kt) {
      if ((m >> kt) & 1ull) continue;
      const uint32_t k = keyOf(p[(size_t)kt]);
      if (k > bestK) {
        bestK = k;
        bestI = kt;
      }
    }
    if (bestK == 0u || bestI < 0) break;
    const float bestV = p[(size_t)bestI];
    if (thr > 0.f && kept >= massFloor && popcount64(m) >= kMin && bestV * (float)tiles < thr) break;
    m |= (1ull << bestI);
    if (bestV > 0.f) kept += bestV;
  }
  if (popcount64(m) < 3) m = (m | 7ull) & fullM;

  // Per-chain best-tile rescue (ChainFloorSpec).
  if (chainRescue) {
    for (int c = 0; c < floor.count && m != fullM; ++c) {
      const uint64_t keys = floor.mask[c] & fullM;
      if (!keys || (m & keys)) continue;
      if (!(keys & (keys - 1ull))) {
        m |= keys;
        continue;
      }
      uint32_t bestK = 0u;
      int bestI = -1;
      for (int kt = 0; kt < tiles; ++kt) {
        if (!((keys >> kt) & 1ull)) continue;
        const uint32_t k = keyOf(p[(size_t)kt]);
        if (k > bestK) {
          bestK = k;
          bestI = kt;
        }
      }
      if (bestI >= 0) m |= (1ull << bestI);
    }
  }

  // Optional mode-1 post-F/T per-QT non-diagonal peak pin.
  if (peakMode == 1 && m != fullM) {
    for (int qi = 0; qi < width; ++qi) {
      const int qt = q0 + qi;
      uint32_t bestK = 0u;
      int bestI = -1;
      for (int kt = 0; kt < tiles; ++kt) {
        if (kt == qt) continue;
        const float v = sW[(size_t)qi * (size_t)tiles + (size_t)kt];
        if (v <= 0.f) continue;
        const uint32_t k = keyOf(v);
        if (k > bestK) {
          bestK = k;
          bestI = kt;
        }
      }
      if (bestI >= 0) m |= (1ull << bestI);
    }
  }

  return m & fullM;
}
#else
;
#endif

}  // namespace seer_wide_safe

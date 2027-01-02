// sg80_wide_safe.h - Pure C++17 policy, chain-floor rescue spec, buffer geometry,
// runtime state/RAII guards, and host reference selector for safe opt-in Ampere
// (sm_80 / sm_86) Wide Sparse Grid Attention on Mol-1 (H=10), OpenDDE (H=12),
// and OpenDDE-v2 (H=16) under --approx=2 --spatt (LF_SPARSE_GRID80_WIDE_SAFE=0).
//
// Design invariants:
//   - Compile-time default-OFF: LF_SPARSE_GRID80_WIDE_SAFE=0 produces 0 preprocessed
//     code difference across host, sm_80, sm_90a, and LF_AF2_ONLY=1 (cf-af2).
//   - Strict model allowlist: ONLY mol1 (H=10, C=320 Pairformer / C=448 trunk),
//     opendde (H=12, C=384), and opendde_v2 (H=16, C=512). Protenix-2, OpenBind-0,
//     Boltz-2, RoseTTAFold3, Chai-1, IntelliFold-2, OFold, and all other models
//     remain 100% bit-exact untouched.
//   - Accuracy-preserving policy (fixes all 5 stock root causes):
//       1) Pairformer-only block filter: strictly trunk.pairformerBlocks.<k>
//          (never Mol-1 H=14 MSA blocks, template, OpenDDE 2x structural refiner,
//          or confidence head).
//       2) Leading SKIP_B=4 Pairformer blocks dense (blocks 0..3).
//       3) Final recycle pass (pass == lastPass) 100% dense with clean CUDA graph
//          split (never replaying a sparse-captured graph on lastPass).
//       4) All-8-row peak-preserving anisotropic Q/K/V pooling (fixes stride-2
//          odd-row blindness so single-token ligands/metals on odd rows are never
//          invisible) + exact per-query-normalized bias avg/peak (b_qavg, b_qmax).
//       5) ChainFloorSpec (CAP=16, canonical order-independent overflow fail-safe)
//          per-chain best-block rescue + query diagonal & tail-block pinning +
//          strict non-finite fail-safe (pvOvf + priority/dense fallback).
//   - Pure compile-time control by default (ZERO std::getenv calls, ZERO exit
//     printers, ZERO per-launch mutexes even when LF_SPARSE_GRID80_WIDE_SAFE=1).
//   - Optional diagnostic/test env switches gated strictly behind default-OFF
//     LF_SPARSE_GRID80_WIDE_SAFE_ENV=0 (must be explicitly set to 1 to read env):
//       * AF3_SG80_WIDE_SAFE=0       -> bit-exact runtime opt-out vs default-OFF
//       * AF3_SG80_WIDE_SAFE_TRACE=1 -> exact sparse/dense call counts + policy
//   - Exception safety:
//       * Complete all potentially throwing host ops (FORGET_HOOKS, M.i("batch.asymId"),
//         std::map, pvOvf pre-alloc) into locals before noexcept TLS commit; clean up
//         via noexcept RAII + FORGET_HOOKS for --serve / --batch mixed-target folds.
#pragma once
#ifndef LF_ONCE_O
#define LF_ONCE_O inline
#define LF_BODY_O 1
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <type_traits>
#include <vector>

#ifndef LF_SPARSE_GRID80_WIDE_SAFE
#define LF_SPARSE_GRID80_WIDE_SAFE 0
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && LF_SPARSE_GRID80_WIDE_SAFE != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE must be 0 or 1"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_ENV
#define LF_SPARSE_GRID80_WIDE_SAFE_ENV 0
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0 && LF_SPARSE_GRID80_WIDE_SAFE_ENV != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE_ENV must be 0 or 1"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B
#define LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B 4
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B < 0 || LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B > 48
#error "LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B must be in 0..48"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_MIN_N
#define LF_SPARSE_GRID80_WIDE_SAFE_MIN_N 900
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SAFE_MAX_N
#define LF_SPARSE_GRID80_WIDE_SAFE_MAX_N 4096
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_MIN_N < 600 || LF_SPARSE_GRID80_WIDE_SAFE_MIN_N > LF_SPARSE_GRID80_WIDE_SAFE_MAX_N || LF_SPARSE_GRID80_WIDE_SAFE_MAX_N > 4096
#error "LF_SPARSE_GRID80_WIDE_SAFE_MIN_N/MAX_N must satisfy 600 <= MIN_N <= MAX_N <= 4096"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_K
#define LF_SPARSE_GRID80_WIDE_SAFE_K 128
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_K != 128 && LF_SPARSE_GRID80_WIDE_SAFE_K != 192
#error "LF_SPARSE_GRID80_WIDE_SAFE_K must be 128 or 192"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_K_LONG
#define LF_SPARSE_GRID80_WIDE_SAFE_K_LONG 192
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_K_LONG != 128 && LF_SPARSE_GRID80_WIDE_SAFE_K_LONG != 192
#error "LF_SPARSE_GRID80_WIDE_SAFE_K_LONG must be 128 or 192"
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_K_LONG < LF_SPARSE_GRID80_WIDE_SAFE_K
#error "LF_SPARSE_GRID80_WIDE_SAFE_K_LONG must be >= LF_SPARSE_GRID80_WIDE_SAFE_K"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N
#define LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N 1537
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N < LF_SPARSE_GRID80_WIDE_SAFE_MIN_N || LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N > 4097
#error "LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N must be in MIN_N..4097"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_SM86
#define LF_SPARSE_GRID80_WIDE_SAFE_SM86 1
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_SM86 != 0 && LF_SPARSE_GRID80_WIDE_SAFE_SM86 != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE_SM86 must be 0 or 1"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_CHAINS
#define LF_SPARSE_GRID80_WIDE_SAFE_CHAINS 1
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_CHAINS != 0 && LF_SPARSE_GRID80_WIDE_SAFE_CHAINS != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE_CHAINS must be 0 or 1"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM
#define LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM 400
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM < 0 || LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM > 1000
#error "LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM must be in 0..1000"
#endif

#ifndef LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM
#define LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM 650
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM < 0 || LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM > 2000
#error "LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM must be in 0..2000"
#endif

// Match common.cuh / tu_common.cuh default (empty unless -DLF_TLS=thread_local).
// Keeping identical LF_TLS across all TUs prevents thread_local vs non-thread_local ODR mismatch.
#ifndef LF_TLS
#define LF_TLS
#endif

namespace sg80_wide_safe {

static constexpr int MAX_H = 16;
static constexpr int HEAD_DIM = 32;
static constexpr int QB = 32;
static constexpr int BK = 8;
static constexpr int RB = 8;
static constexpr int MAX_NK_BLK = 512;  // supports up to N = 4096 tokens
static constexpr int MIN_N = LF_SPARSE_GRID80_WIDE_SAFE_MIN_N;
static constexpr int MAX_N = LF_SPARSE_GRID80_WIDE_SAFE_MAX_N;
static constexpr int LONG_MIN_N = LF_SPARSE_GRID80_WIDE_SAFE_LONG_MIN_N;
static constexpr int SKIP_BLOCKS = LF_SPARSE_GRID80_WIDE_SAFE_SKIP_B;
static constexpr int K_BASE = LF_SPARSE_GRID80_WIDE_SAFE_K;
static constexpr int K_LONG = LF_SPARSE_GRID80_WIDE_SAFE_K_LONG;
static constexpr int NK_KEEP_BASE = K_BASE / BK;  // 16 or 24
static constexpr int NK_KEEP_LONG = K_LONG / BK;  // 16 or 24
static constexpr bool ALLOW_SM86 = (LF_SPARSE_GRID80_WIDE_SAFE_SM86 != 0);
static constexpr bool CHAIN_RESCUE = (LF_SPARSE_GRID80_WIDE_SAFE_CHAINS != 0);
static constexpr float PEAK_ALPHA = 0.001f * (float)LF_SPARSE_GRID80_WIDE_SAFE_PEAK_PM;
static constexpr float ANISO_WEIGHT = 0.001f * (float)LF_SPARSE_GRID80_WIDE_SAFE_ANISO_PM;
static constexpr float BIAS_PEAK_PENALTY = 1.5f;

enum class Model : uint8_t {
  None = 0,
  Mol1 = 1,
  OpenDDE = 2,
  OpenDDEv2 = 3,
};

inline constexpr bool compileEnabled() noexcept {
  return LF_SPARSE_GRID80_WIDE_SAFE != 0;
}

inline constexpr bool envEnabled() noexcept {
  return LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0;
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

#if LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0
inline bool readEnvFlag(const char* name, bool defaultVal, FILE* warnOut = stderr) noexcept {
  const char* raw = std::getenv(name);
  bool invalid = false;
  const bool val = parseEnvFlag(raw, defaultVal, &invalid);
  if (invalid && warnOut) {
    std::fprintf(warnOut, "[SG80_WIDE_SAFE] warning: unrecognized %s=\"%s\"; failing closed (disabled)\n",
                 name, raw);
  }
  return val;
}
#endif

// Pure compile-time control by default (ZERO std::getenv() calls when _ENV == 0,
// even when LF_SPARSE_GRID80_WIDE_SAFE == 1). When _ENV == 1 (explicit test builds),
// AF3_SG80_WIDE_SAFE is latched once per process (unset inherits ON, 0/false/invalid fails closed).
#if LF_SPARSE_GRID80_WIDE_SAFE == 0
inline constexpr bool enabled() noexcept { return false; }
#elif LF_SPARSE_GRID80_WIDE_SAFE_ENV == 0
inline constexpr bool enabled() noexcept { return true; }
#else
inline bool enabled() noexcept {
  static const bool v = readEnvFlag("AF3_SG80_WIDE_SAFE", true);
  return v;
}
#endif

// Optional diagnostic trace (ZERO std::getenv() calls when OFF or _ENV == 0).
// When _ENV == 1, AF3_SG80_WIDE_SAFE_TRACE is latched once per process (default false).
#if LF_SPARSE_GRID80_WIDE_SAFE == 0 || LF_SPARSE_GRID80_WIDE_SAFE_ENV == 0
inline constexpr bool traceEnabled() noexcept { return false; }
#else
inline bool traceEnabled() noexcept {
  static const bool v = readEnvFlag("AF3_SG80_WIDE_SAFE_TRACE", false);
  return v;
}
#endif

// Strict Ampere device gate: sm_80 (A100/A30) and optionally sm_86 (RTX 30/A10G/A40).
// Never Ada (sm_89), Hopper (sm_90), Blackwell (sm_100/120), Turing (sm_75), or Volta (sm_70).
inline constexpr bool archEligible(int cc) noexcept {
  return cc == 80 || (ALLOW_SM86 && cc == 86);
}

// Strict model allowlist: ONLY mol1 (H=10), opendde (H=12), and opendde_v2 (H=16).
// Protenix-2, OpenBind-0, Boltz-2, RoseTTAFold3, Chai-1, IntelliFold-2, OFold, and all
// other models remain 100% bit-exact untouched.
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

// Final trunk pass (pass == lastPass) is ALWAYS 100% dense.
inline constexpr bool passEligible(int pass, int lastPass) noexcept {
  return pass >= 0 && lastPass > 0 && pass < lastPass;
}

// Strictly matches trunk Pairformer blocks at index >= skipBlocks:
//   "trunk.pairformerBlocks.<k>"
//   "trunk.pairformerBlocks.<k>.<sub...>"
// Rejects blocks 0..(skipBlocks-1), trunk.msaBlocks.*, trunk.template.blocks.*,
// refiner.blocks.* / structural.* (OpenDDE/OpenDDE-v2 2x structural refiner),
// confidence.blocks.* / ddeConfidence.*, leading-zero / negative / malformed prefixes.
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

inline bool isPairformerBlock(const char* pre, int* blkOut = nullptr) noexcept {
  return blockEligible(pre, 0, blkOut);
}

inline int popcount64(uint64_t x) noexcept {
  int c = 0;
  while (x) {
    x &= (x - 1ull);
    ++c;
  }
  return c;
}

// Trivially copyable, graph-safe per-chain floor & best-BK=8-block rescue specification
// passed by value to wide_safe_topk_k (592 bytes, well inside CUDA kernel param limits).
//   - pinned[0..7]: bitmask of BK=8 blocks touched by short/mixed-only chains that do not
//                   occupy any pure 8-token block (e.g. 1-token metal ions, cofactors,
//                   tiny boundary ligands). Unconditionally retained in every work item.
//   - blockChain[0..511]: for multi-chain complexes with 2 <= nFullChains <= CAP, the
//                   canonical full-chain index [0..chainCount-1] (assigned in ascending
//                   first-appearance block order so relabeling asymId yields byte-identical
//                   ChainFloorSpec!) for each pure 8-token block, or NO_CHAIN (0xFF).
//   - overflow: true when > CAP full chains exist. Conservatively sets pinned on ALL
//               full-chain blocks, sets chainCount = 0, and triggers order-independent
//               dense fallback in chooseNkKeep / jobEligible.
struct ChainFloorSpec {
  static constexpr int CAP = 16;
  static constexpr int MAX_BLOCKS = MAX_NK_BLK;
  static constexpr int MASK_WORDS = MAX_BLOCKS / 64;  // 8
  static constexpr uint8_t NO_CHAIN = 0xFFu;

  uint64_t pinned[MASK_WORDS];
  uint8_t blockChain[MAX_BLOCKS];
  int chainCount;
  int pinnedCount;
  int totalChains;
  uint8_t overflow;
  uint8_t pad[3];
};
static_assert(std::is_trivially_copyable_v<ChainFloorSpec>,
              "ChainFloorSpec must be trivially copyable for kernel parameter passing");
static_assert(std::is_standard_layout_v<ChainFloorSpec>,
              "ChainFloorSpec must be standard layout");
static_assert(sizeof(ChainFloorSpec) <= 640u,
              "ChainFloorSpec must remain compact in kernel parameter space");

inline ChainFloorSpec makeEmptyChainFloor() noexcept {
  ChainFloorSpec out{};
  for (int w = 0; w < ChainFloorSpec::MASK_WORDS; ++w) out.pinned[w] = 0ull;
  for (int b = 0; b < ChainFloorSpec::MAX_BLOCKS; ++b) out.blockChain[b] = ChainFloorSpec::NO_CHAIN;
  out.chainCount = 0;
  out.pinnedCount = 0;
  out.totalChains = 0;
  out.overflow = 0u;
  out.pad[0] = out.pad[1] = out.pad[2] = 0u;
  return out;
}

// Build ChainFloorSpec from batch.asymId[0..n-1] at BK=8 block granularity.
// Pure host function (may allocate std::map/std::vector): ALWAYS invoke into a local
// variable BEFORE committing any state into TLS (PLUMB exception-safety rule).
// Canonicalization: full-chain IDs 0..chainCount-1 are assigned in ascending order of
// each chain's first pure BK=8 block index, making the entire struct byte-for-byte
// invariant to arbitrary bijective relabeling of asymId.
LF_ONCE_O ChainFloorSpec buildChainFloor(const int* asymId, int n)
#if LF_BODY_O
{
  ChainFloorSpec out = makeEmptyChainFloor();
  if (!asymId || n <= 0 || n > MAX_N) return out;

  const int nkBlk = (n + BK - 1) / BK;
  struct ChainRec {
    uint64_t touched[ChainFloorSpec::MASK_WORDS] = {};
    uint64_t pure[ChainFloorSpec::MASK_WORDS] = {};
    int firstPure = ChainFloorSpec::MAX_BLOCKS;
    bool hasPure = false;
  };
  std::map<int, ChainRec> chains;

  for (int kb = 0; kb < nkBlk; ++kb) {
    const int j0 = kb * BK;
    const int j1 = std::min(n, j0 + BK);
    const int w = kb >> 6;
    const uint64_t bit = 1ull << (kb & 63);
    const int firstId = asymId[j0];
    bool same = (j1 == j0 + BK);
    for (int j = j0; j < j1; ++j) {
      chains[asymId[j]].touched[w] |= bit;
      if (asymId[j] != firstId) same = false;
    }
    if (same) {
      auto& rec = chains[firstId];
      rec.pure[w] |= bit;
      if (!rec.hasPure) {
        rec.hasPure = true;
        rec.firstPure = kb;
      }
    }
  }

  out.totalChains = (int)chains.size();

  // Pin every block touched by a short/mixed-only chain (no pure BK=8 block).
  std::vector<const ChainRec*> fullChains;
  fullChains.reserve(chains.size());
  for (const auto& kv : chains) {
    if (!kv.second.hasPure) {
      for (int w = 0; w < ChainFloorSpec::MASK_WORDS; ++w) {
        out.pinned[w] |= kv.second.touched[w];
      }
    } else {
      fullChains.push_back(&kv.second);
    }
  }

  // Canonical order by first pure BK=8 block index (invariant to asymId values).
  std::sort(fullChains.begin(), fullChains.end(), [](const ChainRec* a, const ChainRec* b) {
    return a->firstPure < b->firstPure;
  });

  const int nFull = (int)fullChains.size();
  if (nFull >= 2) {
    if (nFull <= ChainFloorSpec::CAP) {
      out.chainCount = nFull;
      for (int c = 0; c < nFull; ++c) {
        const ChainRec& rec = *fullChains[(size_t)c];
        for (int kb = 0; kb < nkBlk; ++kb) {
          if ((rec.pure[kb >> 6] >> (kb & 63)) & 1ull) {
            out.blockChain[kb] = static_cast<uint8_t>(c);
          }
        }
      }
    } else {
      // Conservative order-independent fail-safe when > CAP full chains exist:
      // mark all full-chain blocks pinned, chainCount = 0, overflow = 1 -> dense fallback.
      out.overflow = 1u;
      out.chainCount = 0;
      for (const ChainRec* rec : fullChains) {
        for (int w = 0; w < ChainFloorSpec::MASK_WORDS; ++w) {
          out.pinned[w] |= rec->pure[w];
        }
      }
    }
  }

  int pinCnt = 0;
  for (int w = 0; w < ChainFloorSpec::MASK_WORDS; ++w) pinCnt += popcount64(out.pinned[w]);
  out.pinnedCount = pinCnt;
  return out;
}
#else
;
#endif

// Conservative upper bound on mandatory blocks per query block (diag[<=4] + tail[1] + pinned + rescued chains).
inline constexpr int maxMandatoryBlocks(const ChainFloorSpec& floor) noexcept {
  return 4 + 1 + floor.pinnedCount + (CHAIN_RESCUE ? floor.chainCount : 0);
}

// Choose NK_KEEP in {NK_KEEP_BASE (16 = K=128), NK_KEEP_LONG (24 = K=192)}, or 0 (dense fallback).
// Guarantees:
//   - Overflow (> CAP full chains) ALWAYS returns 0 (order-independent dense fail-safe).
//   - Every pinned short-chain block + diag (<=4) + tail (1) + per-chain best block fits
//     strictly within the returned NK_KEEP without ever dropping a chain.
//   - Promotes NK_KEEP_BASE -> NK_KEEP_LONG when high chain count requires > NK_KEEP_BASE
//     mandatory slots; returns 0 (dense) if even NK_KEEP_LONG is saturated or >= nkBlk.
inline constexpr int chooseNkKeep(int n, const ChainFloorSpec& floor) noexcept {
  if (n < MIN_N || n > MAX_N) return 0;
  if (floor.overflow != 0u) return 0;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk <= 0 || nkBlk > MAX_NK_BLK) return 0;
  int nk = (n >= LONG_MIN_N) ? NK_KEEP_LONG : NK_KEEP_BASE;
  const int need = maxMandatoryBlocks(floor);
  if (need > nk && need <= NK_KEEP_LONG) nk = NK_KEEP_LONG;
  if (need > nk) return 0;
  if (nk >= nkBlk || n <= nk * BK + 64) return 0;
  return nk;
}

struct JobGate {
  Model model = Model::None;
  bool runtimeOn = false;
  bool fast = false;
  bool f32 = false;
  int cc = 0;
  bool allowApprox = false;
  bool approx2 = false;
  bool spatt = false;
  bool stockWideOn = false;
  int n = 0;
  int C = 0;
  int pairHeads = 0;
  int pairDim = HEAD_DIM;
  bool sharded = false;
  double recycleTolerance = 0.0;
  bool pvHaccOff = false;
  bool pvHaccHold = false;
  int lastPass = 0;
  bool hasAsymId = false;
  size_t asymLen = 0;
  bool ready = false;
};

inline bool jobEligible(const JobGate& g) noexcept {
  if (!g.runtimeOn || g.model == Model::None) return false;
  if (!g.fast || g.f32 || !archEligible(g.cc)) return false;
  if (!g.allowApprox || !g.approx2 || !g.spatt) return false;
  if (g.stockWideOn) return false;
  if (g.n < MIN_N || g.n > MAX_N) return false;
  const int h = expectedHeads(g.model);
  if (h <= 4 || h > MAX_H) return false;
  if (!trunkChannelsMatch(g.model, g.C)) return false;
  if (g.pairHeads != h || g.pairDim != HEAD_DIM) return false;
  if (g.sharded || g.recycleTolerance > 0.0) return false;
  if (g.pvHaccOff || g.pvHaccHold) return false;
  if (g.lastPass <= 0) return false;
  if (!g.hasAsymId || g.asymLen != (size_t)g.n) return false;
  if (!g.ready) return false;
  return true;
}

inline constexpr size_t align16(size_t bytes) noexcept {
  return (bytes + 15u) & ~size_t(15u);
}

// Pure host metadata buffer geometry matching sparsegrid80::layoutWideSafe.
struct BufLayout {
  size_t offQenv = 0;
  size_t offQbad = 0;
  size_t offKenv = 0;
  size_t offKbad = 0;
  size_t offBqavg = 0;
  size_t offBqmax = 0;
  size_t offBidx = 0;
  size_t totalBytes = 0;
  int nqBlk = 0;
  int nkBlk = 0;
  int heads = 0;
  int nkKeep = 0;
  bool valid = false;
};

inline BufLayout safeBufLayout(int n, size_t rows, int heads, int nkKeep) noexcept {
  BufLayout l{};
  if (n < 1 || n > MAX_N || heads < 4 || heads > MAX_H) return l;
  if (nkKeep != 16 && nkKeep != 24) return l;
  const size_t G = (rows + RB - 1u) / RB;
  const size_t H = (size_t)heads;
  l.nqBlk = (n + QB - 1) / QB;
  l.nkBlk = (n + BK - 1) / BK;
  l.heads = heads;
  l.nkKeep = nkKeep;
  size_t cur = 0;
  l.offQenv  = cur; cur = align16(cur + G * H * (size_t)l.nqBlk * (2u * HEAD_DIM) * 2u);
  l.offQbad  = cur; cur = align16(cur + G * H * (size_t)l.nqBlk * sizeof(uint8_t));
  l.offKenv  = cur; cur = align16(cur + G * H * (size_t)l.nkBlk * (2u * HEAD_DIM) * 2u);
  l.offKbad  = cur; cur = align16(cur + G * H * (size_t)l.nkBlk * sizeof(uint8_t));
  l.offBqavg = cur; cur = align16(cur + H * (size_t)l.nqBlk * (size_t)l.nkBlk * sizeof(float));
  l.offBqmax = cur; cur = align16(cur + H * (size_t)l.nqBlk * (size_t)l.nkBlk * sizeof(float));
  l.offBidx  = cur; cur = align16(cur + G * H * (size_t)l.nqBlk * (size_t)nkKeep * sizeof(int32_t));
  l.totalBytes = cur;
  l.valid = (l.nkBlk <= MAX_NK_BLK && (l.totalBytes % 16u) == 0u);
  return l;
}

// Exact eager + CUDA-graph capture/replay call accounting.
struct TraceState {
  uint64_t eagerSparse = 0;
  uint64_t capturedSparse = 0;
  uint64_t replayedSparse = 0;
  uint64_t eagerDensePf = 0;
  uint64_t capturedDensePf = 0;
  uint64_t replayedDensePf = 0;
  uint64_t eagerDenseOther = 0;
  uint64_t capturedDenseOther = 0;
  uint64_t replayedDenseOther = 0;

  void reset() noexcept {
    eagerSparse = capturedSparse = replayedSparse = 0;
    eagerDensePf = capturedDensePf = replayedDensePf = 0;
    eagerDenseOther = capturedDenseOther = replayedDenseOther = 0;
  }
  void recordSparse(bool capturing) noexcept {
    if (capturing) ++capturedSparse;
    else ++eagerSparse;
  }
  void recordDensePairformer(bool capturing) noexcept {
    if (capturing) ++capturedDensePf;
    else ++eagerDensePf;
  }
  void recordDenseOther(bool capturing) noexcept {
    if (capturing) ++capturedDenseOther;
    else ++eagerDenseOther;
  }
  void beginCapture() noexcept {
    capturedSparse = 0;
    capturedDensePf = 0;
    capturedDenseOther = 0;
  }
  void onGraphLaunch() noexcept {
    replayedSparse += capturedSparse;
    replayedDensePf += capturedDensePf;
    replayedDenseOther += capturedDenseOther;
  }
  void onGraphDestroy() noexcept {
    capturedSparse = 0;
    capturedDensePf = 0;
    capturedDenseOther = 0;
  }
  uint64_t totalSparse() const noexcept { return eagerSparse + replayedSparse; }
  uint64_t totalDensePairformer() const noexcept { return eagerDensePf + replayedDensePf; }
  uint64_t totalDenseOther() const noexcept { return eagerDenseOther + replayedDenseOther; }
  uint64_t totalDense() const noexcept { return totalDensePairformer() + totalDenseOther(); }
  uint64_t totalCalls() const noexcept { return totalSparse() + totalDense(); }
};

struct RuntimeState {
  bool active = false;
  bool passActive = false;
  bool capturing = false;
  Model model = Model::None;
  int n = 0;
  int heads = 0;
  int nkKeep = 0;
  ChainFloorSpec chainFloor = makeEmptyChainFloor();
  TraceState trace{};
};

inline LF_TLS RuntimeState STATE{};

inline void resetState() noexcept {
  STATE = RuntimeState{};
}

// Strictly noexcept TLS commit called ONLY after all throwing ops & pre-allocations succeed.
inline void beginJob(Model m, int n, int heads, int nkKeep, const ChainFloorSpec& floor) noexcept {
  STATE = RuntimeState{};
  const bool ok = (m != Model::None && n >= MIN_N && n <= MAX_N &&
                   heads == expectedHeads(m) && (nkKeep == 16 || nkKeep == 24) &&
                   floor.overflow == 0u);
  if (!ok) return;
  STATE.active = true;
  STATE.passActive = false;
  STATE.capturing = false;
  STATE.model = m;
  STATE.n = n;
  STATE.heads = heads;
  STATE.nkKeep = nkKeep;
  STATE.chainFloor = floor;
}

inline void setPassActive(bool on) noexcept {
  STATE.passActive = STATE.active && on;
}

inline bool eligibleCall(int cc, int n, int C, int heads, int d, size_t rows, const char* pre) noexcept {
  if (!STATE.active || !STATE.passActive) return false;
  if (!archEligible(cc)) return false;
  if (n != STATE.n || heads != STATE.heads || C != heads * HEAD_DIM || d != HEAD_DIM || rows == 0u) return false;
  if (STATE.nkKeep != 16 && STATE.nkKeep != 24) return false;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk > MAX_NK_BLK || STATE.nkKeep >= nkBlk) return false;
  return blockEligible(pre, SKIP_BLOCKS);
}

inline void recordSparse(bool capturing) noexcept {
  if (STATE.active) STATE.trace.recordSparse(capturing);
}

inline void recordDensePairformer(bool capturing) noexcept {
  if (STATE.active) STATE.trace.recordDensePairformer(capturing);
}

inline void recordDenseOther(bool capturing) noexcept {
  if (STATE.active) STATE.trace.recordDenseOther(capturing);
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
      "[SG80_WIDE_SAFE_TRACE] model=%s n=%d H=%d K=%d skipB=%d "
      "chainFloors=%d pinned=%d "
      "sparse=%llu eagerSparse=%llu replayedSparse=%llu "
      "densePf=%llu eagerDensePf=%llu replayedDensePf=%llu "
      "denseOther=%llu eagerDenseOther=%llu replayedDenseOther=%llu\n",
      modelName(STATE.model),
      STATE.n,
      STATE.heads,
      STATE.nkKeep * BK,
      SKIP_BLOCKS,
      STATE.chainFloor.chainCount,
      STATE.chainFloor.pinnedCount,
      (unsigned long long)STATE.trace.totalSparse(),
      (unsigned long long)STATE.trace.eagerSparse,
      (unsigned long long)STATE.trace.replayedSparse,
      (unsigned long long)STATE.trace.totalDensePairformer(),
      (unsigned long long)STATE.trace.eagerDensePf,
      (unsigned long long)STATE.trace.replayedDensePf,
      (unsigned long long)STATE.trace.totalDenseOther(),
      (unsigned long long)STATE.trace.eagerDenseOther,
      (unsigned long long)STATE.trace.replayedDenseOther);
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

// ===========================================================================
// Pure C++17 Host Reference Implementation (mirrors all 3 GPU selector kernels
// + sparse attention parity for standalone host unit testing)
// ===========================================================================

inline uint32_t finiteOrdKey(float sc) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &sc, sizeof(u));
  if (u == 0x80000000u) u = 0u;  // canonicalize -0.0f -> +0.0f
  const uint32_t k = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
  return (k == 0xFFFFFFFFu) ? 0xFFFFFFFEu : k;
}

struct PoolBlockStats {
  float mean[HEAD_DIM] = {};
  float env[HEAD_DIM] = {};
  bool bad = false;
};

// Reference all-8-row shifted-moment mean + peak-preserving envelope pooler
// (mirrors wide_safe_pool_qk_k). Checks Q, K, and V across ALL rows [b0, b1).
// qkv layout: [B, N, 3, D] where 0=Q, 1=K, 2=V.
inline void poolQkAllRowsRef(
    const float* qkv, int B, int N, int b0, int qb,
    PoolBlockStats& qOut, std::vector<PoolBlockStats>& kOut) {
  const int b1 = std::min(B, b0 + RB);
  const int nRows = std::max(0, b1 - b0);
  const int nkBlk = (N + BK - 1) / BK;
  qOut = PoolBlockStats{};
  kOut.assign((size_t)nkBlk, PoolBlockStats{});

  auto at = [&](int b, int t, int slot, int d) -> float {
    return qkv[(((size_t)b * (size_t)N + (size_t)t) * 3u + (size_t)slot) * HEAD_DIM + (size_t)d];
  };

  // Pool every K block (all nRows rows x up to BK tokens).
  for (int kb = 0; kb < nkBlk; ++kb) {
    const int k0 = kb * BK;
    const int k1 = std::min(N, k0 + BK);
    const int nTok = std::max(0, k1 - k0);
    const int nSamples = nRows * nTok;
    PoolBlockStats st{};
    if (nSamples > 0) {
      for (int d = 0; d < HEAD_DIM; ++d) {
        float k0v = 0.f, s1 = 0.f, s2 = 0.f, kMin = 0.f, kMax = 0.f;
        bool first = true;
        for (int b = b0; b < b1; ++b) {
          for (int t = k0; t < k1; ++t) {
            const float kv = at(b, t, 1, d);
            const float vv = at(b, t, 2, d);
            if (!std::isfinite(kv) || !std::isfinite(vv)) st.bad = true;
            if (first) {
              k0v = kv; kMin = kv; kMax = kv;
              first = false;
            } else {
              const float dk = kv - k0v;
              s1 += dk;
              s2 += dk * dk;
              if (kv < kMin) kMin = kv;
              if (kv > kMax) kMax = kv;
            }
          }
        }
        const float inv = 1.f / (float)nSamples;
        const float off = s1 * inv;
        const float mu = k0v + off;
        const float var = std::max(0.f, s2 * inv - off * off);
        const float stdv = std::sqrt(var);
        const float peak = PEAK_ALPHA * (kMax - kMin);
        const float env = std::max(stdv, peak);
        if (!std::isfinite(mu) || !std::isfinite(env)) st.bad = true;
        st.mean[d] = mu;
        st.env[d] = env;
      }
    }
    kOut[(size_t)kb] = st;
  }

  // Pool Q block qb (all nRows rows x up to QB tokens).
  const int q0 = qb * QB;
  const int q1 = std::min(N, q0 + QB);
  const int qTok = std::max(0, q1 - q0);
  const int qSamples = nRows * qTok;
  if (qSamples > 0) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      float q0v = 0.f, s1 = 0.f, s2 = 0.f, qMin = 0.f, qMax = 0.f;
      bool first = true;
      for (int b = b0; b < b1; ++b) {
        for (int t = q0; t < q1; ++t) {
          const float qv = at(b, t, 0, d);
          if (!std::isfinite(qv)) qOut.bad = true;
          if (first) {
            q0v = qv; qMin = qv; qMax = qv;
            first = false;
          } else {
            const float dq = qv - q0v;
            s1 += dq;
            s2 += dq * dq;
            if (qv < qMin) qMin = qv;
            if (qv > qMax) qMax = qv;
          }
        }
      }
      const float inv = 1.f / (float)qSamples;
      const float off = s1 * inv;
      const float mu = q0v + off;
      const float var = std::max(0.f, s2 * inv - off * off);
      const float stdv = std::sqrt(var);
      const float peak = PEAK_ALPHA * (qMax - qMin);
      const float env = std::max(stdv, peak);
      if (!std::isfinite(mu) || !std::isfinite(env)) qOut.bad = true;
      qOut.mean[d] = mu;
      qOut.env[d] = env;
    }
  }
}

// Stock stride-2 pooler (even rows only: b = b0, b0+2, ...) kept purely as a host
// mutation baseline to prove odd-row ligands are invisible under stride-2 and rescued
// under poolQkAllRowsRef.
LF_ONCE_O void poolQkStride2Ref(
    const float* qkv, int B, int N, int b0, int qb,
    PoolBlockStats& qOut, std::vector<PoolBlockStats>& kOut)
#if LF_BODY_O
{
  const int b1 = std::min(B, b0 + RB);
  const int nRows = (b1 > b0) ? ((b1 - b0 + 1) >> 1) : 0;
  const int nkBlk = (N + BK - 1) / BK;
  qOut = PoolBlockStats{};
  kOut.assign((size_t)nkBlk, PoolBlockStats{});

  auto at = [&](int b, int t, int slot, int d) -> float {
    return qkv[(((size_t)b * (size_t)N + (size_t)t) * 3u + (size_t)slot) * HEAD_DIM + (size_t)d];
  };

  for (int kb = 0; kb < nkBlk; ++kb) {
    const int k0 = kb * BK;
    const int k1 = std::min(N, k0 + BK);
    const int nSamples = nRows * std::max(0, k1 - k0);
    PoolBlockStats st{};
    if (nSamples > 0) {
      for (int d = 0; d < HEAD_DIM; ++d) {
        float sum = 0.f;
        for (int b = b0; b < b1; b += 2) {
          for (int t = k0; t < k1; ++t) {
            const float kv = at(b, t, 1, d);
            if (!std::isfinite(kv)) st.bad = true;
            sum += kv;
          }
        }
        const float mu = sum / (float)nSamples;
        float vsum = 0.f;
        for (int b = b0; b < b1; b += 2) {
          for (int t = k0; t < k1; ++t) {
            const float dk = at(b, t, 1, d) - mu;
            vsum += dk * dk;
          }
        }
        st.mean[d] = mu;
        st.env[d] = std::sqrt(vsum / (float)nSamples);
      }
    }
    kOut[(size_t)kb] = st;
  }

  const int q0 = qb * QB;
  const int q1 = std::min(N, q0 + QB);
  const int qSamples = nRows * std::max(0, q1 - q0);
  if (qSamples > 0) {
    for (int d = 0; d < HEAD_DIM; ++d) {
      float sum = 0.f;
      for (int b = b0; b < b1; b += 2) {
        for (int t = q0; t < q1; ++t) {
          const float qv = at(b, t, 0, d);
          if (!std::isfinite(qv)) qOut.bad = true;
          sum += qv;
        }
      }
      const float mu = sum / (float)qSamples;
      float vsum = 0.f;
      for (int b = b0; b < b1; b += 2) {
        for (int t = q0; t < q1; ++t) {
          const float dq = at(b, t, 0, d) - mu;
          vsum += dq * dq;
        }
      }
      qOut.mean[d] = mu;
      qOut.env[d] = std::sqrt(vsum / (float)qSamples);
    }
  }
}
#else
;
#endif

// Reference exact per-query-normalized bias aggregator (mirrors wide_safe_agg_bias_k).
// biasNat[q * N + k] is natural-log pair bias for one head.
inline void aggBiasRef(
    const float* biasNat, int N, int qb,
    std::vector<float>& bQavg, std::vector<float>& bQmax) {
  const int nkBlk = (N + BK - 1) / BK;
  const int q0 = qb * QB;
  const int q1 = std::min(N, q0 + QB);
  const int qCnt = std::max(0, q1 - q0);
  bQavg.assign((size_t)nkBlk, 0.f);
  bQmax.assign((size_t)nkBlk, 0.f);
  if (qCnt == 0) return;

  std::vector<float> rowLse((size_t)qCnt, 0.f);
  bool anyBad = false;
  for (int qi = 0; qi < qCnt; ++qi) {
    const float* row = biasNat + (size_t)(q0 + qi) * (size_t)N;
    float mx = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < N; ++k) {
      if (!std::isfinite(row[k])) { anyBad = true; break; }
      if (row[k] > mx) mx = row[k];
    }
    if (anyBad || !std::isfinite(mx)) { anyBad = true; break; }
    float esum = 0.f;
    for (int k = 0; k < N; ++k) esum += std::exp(row[k] - mx);
    rowLse[(size_t)qi] = mx + std::log(std::max(esum, 1.f));
  }
  if (anyBad) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::fill(bQavg.begin(), bQavg.end(), qnan);
    std::fill(bQmax.begin(), bQmax.end(), qnan);
    return;
  }

  for (int kb = 0; kb < nkBlk; ++kb) {
    const int k0 = kb * BK;
    const int k1 = std::min(N, k0 + BK);
    float mLp = -std::numeric_limits<float>::infinity();
    std::vector<float> lps((size_t)qCnt, mLp);
    for (int qi = 0; qi < qCnt; ++qi) {
      const float* row = biasNat + (size_t)(q0 + qi) * (size_t)N;
      float bmx = -std::numeric_limits<float>::infinity();
      for (int k = k0; k < k1; ++k) bmx = std::max(bmx, row[k]);
      float bsum = 0.f;
      for (int k = k0; k < k1; ++k) bsum += std::exp(row[k] - bmx);
      const float lp = (bmx + std::log(std::max(bsum, 1.f))) - rowLse[(size_t)qi];
      lps[(size_t)qi] = lp;
      if (lp > mLp) mLp = lp;
    }
    float sumE = 0.f;
    for (int qi = 0; qi < qCnt; ++qi) sumE += std::exp(lps[(size_t)qi] - mLp);
    bQavg[(size_t)kb] = mLp + std::log(sumE / (float)qCnt);
    bQmax[(size_t)kb] = mLp;
  }
}

struct SelectRefResult {
  std::vector<int32_t> blkIdx;
  bool nonFinite = false;
  bool forceDense = false;
};

// Pure C++17 host reference selector mirroring wide_safe_topk_k:
//   - Computes exact anisotropic + peak-bias score for each kb in [0, nkBlk).
//   - Any non-finite Q/K/V/bias/score sets nonFinite = true and forceDense = true
//     (returning all 0..nkBlk-1 blocks as dense fail-safe).
//   - Guarantees diagonal blocks [4*qb..min(nkBlk, 4*qb+4)), tail block nkBlk-1,
//     all floor.pinned short-chain blocks, and best-scoring block for every full
//     chain in ChainFloorSpec (order-independent!).
//   - Fills remaining slots up to nkKeep with highest-scoring remaining blocks
//     (tie-breaking strictly by lowest kb) and returns strictly ascending BlkIdx.
LF_ONCE_O SelectRefResult selectSafeWideBlocksRef(
    const PoolBlockStats& qSt,
    const std::vector<PoolBlockStats>& kSt,
    const std::vector<float>& bQavg,
    const std::vector<float>& bQmax,
    int qb, int nkBlk, int nkKeep, float scale,
    const ChainFloorSpec& floor,
    bool enableChainRescue = CHAIN_RESCUE)
#if LF_BODY_O
{
  SelectRefResult res{};
  if (nkBlk <= 0 || nkBlk > MAX_NK_BLK) return res;

  auto denseAll = [&](bool badFlag) {
    res.nonFinite = badFlag;
    res.forceDense = true;
    res.blkIdx.resize((size_t)nkBlk);
    for (int kb = 0; kb < nkBlk; ++kb) res.blkIdx[(size_t)kb] = kb;
    return res;
  };

  if (floor.overflow != 0u || nkKeep <= 0 || nkKeep >= nkBlk) {
    return denseAll(false);
  }
  if (qSt.bad || (int)kSt.size() != nkBlk || (int)bQavg.size() != nkBlk || (int)bQmax.size() != nkBlk) {
    return denseAll(true);
  }

  std::vector<uint32_t> ord((size_t)nkBlk, 0u);
  bool anyBad = false;
  for (int kb = 0; kb < nkBlk; ++kb) {
    if (kSt[(size_t)kb].bad || !std::isfinite(bQavg[(size_t)kb]) || !std::isfinite(bQmax[(size_t)kb])) {
      anyBad = true;
      break;
    }
    float dot = 0.f;
    float varQk = 0.f;
    for (int d = 0; d < HEAD_DIM; ++d) {
      const float qm = qSt.mean[d], qs = qSt.env[d];
      const float km = kSt[(size_t)kb].mean[d], ks = kSt[(size_t)kb].env[d];
      dot += qm * km;
      const float a = qm * ks, b = qs * km, c = qs * ks;
      varQk += a * a + b * b + c * c;
    }
    const float sig = std::sqrt(std::max(varQk, 0.f)) * scale;
    const float sc = dot * scale + ANISO_WEIGHT * sig +
                     std::max(bQavg[(size_t)kb], bQmax[(size_t)kb] - BIAS_PEAK_PENALTY);
    if (!std::isfinite(sc)) {
      anyBad = true;
      break;
    }
    ord[(size_t)kb] = finiteOrdKey(sc);
  }
  if (anyBad) return denseAll(true);

  std::vector<uint8_t> must((size_t)nkBlk, 0u);
  for (int kb = 0; kb < nkBlk; ++kb) {
    if ((floor.pinned[kb >> 6] >> (kb & 63)) & 1ull) must[(size_t)kb] = 1u;
  }
  for (int d = 0; d < 4; ++d) {
    const int dkb = qb * 4 + d;
    if (dkb >= 0 && dkb < nkBlk) must[(size_t)dkb] = 1u;
  }
  must[(size_t)(nkBlk - 1)] = 1u;

  if (enableChainRescue && floor.chainCount > 0) {
    uint32_t hitChains = 0u;
    for (int kb = 0; kb < nkBlk; ++kb) {
      if (must[(size_t)kb] && floor.blockChain[kb] < (uint8_t)floor.chainCount) {
        hitChains |= (1u << floor.blockChain[kb]);
      }
    }
    for (int c = 0; c < floor.chainCount; ++c) {
      if ((hitChains >> c) & 1u) continue;
      int bestKb = -1;
      uint32_t bestOrd = 0u;
      for (int kb = 0; kb < nkBlk; ++kb) {
        if (floor.blockChain[kb] != (uint8_t)c) continue;
        if (bestKb < 0 || ord[(size_t)kb] > bestOrd) {
          bestOrd = ord[(size_t)kb];
          bestKb = kb;
        }
      }
      if (bestKb >= 0) must[(size_t)bestKb] = 1u;
    }
  }

  int nMust = 0;
  for (int kb = 0; kb < nkBlk; ++kb) nMust += (int)must[(size_t)kb];

  std::vector<uint8_t> taken((size_t)nkBlk, 0u);
  if (nMust <= nkKeep) {
    for (int kb = 0; kb < nkBlk; ++kb) taken[(size_t)kb] = must[(size_t)kb];
    const int kRem = nkKeep - nMust;
    if (kRem > 0) {
      std::vector<int> cand;
      cand.reserve((size_t)(nkBlk - nMust));
      for (int kb = 0; kb < nkBlk; ++kb) {
        if (!must[(size_t)kb]) cand.push_back(kb);
      }
      std::sort(cand.begin(), cand.end(), [&](int a, int b) {
        if (ord[(size_t)a] != ord[(size_t)b]) return ord[(size_t)a] > ord[(size_t)b];
        return a < b;
      });
      for (int i = 0; i < kRem && i < (int)cand.size(); ++i) {
        taken[(size_t)cand[(size_t)i]] = 1u;
      }
    }
  } else {
    // Defensive fallback if invoked directly with nMust > nkKeep.
    std::vector<int> cand;
    for (int kb = 0; kb < nkBlk; ++kb) {
      if (must[(size_t)kb]) cand.push_back(kb);
    }
    std::sort(cand.begin(), cand.end(), [&](int a, int b) {
      if (ord[(size_t)a] != ord[(size_t)b]) return ord[(size_t)a] > ord[(size_t)b];
      return a < b;
    });
    for (int i = 0; i < nkKeep && i < (int)cand.size(); ++i) {
      taken[(size_t)cand[(size_t)i]] = 1u;
    }
  }

  res.blkIdx.reserve((size_t)nkKeep);
  for (int kb = 0; kb < nkBlk; ++kb) {
    if (taken[(size_t)kb]) res.blkIdx.push_back(kb);
  }
  return res;
}
#else
;
#endif

// Reference FP32 attention over a set of selected BK=8 blocks (or all blocks when dense)
// for a single row b and query token q, for host parity testing.
inline void attentionRowQueryRef(
    const float* qkv, const float* biasNat, int N, int b, int q, float scale,
    const std::vector<int32_t>& blkIdx, float out[HEAD_DIM]) {
  auto at = [&](int t, int slot, int d) -> float {
    return qkv[(((size_t)b * (size_t)N + (size_t)t) * 3u + (size_t)slot) * HEAD_DIM + (size_t)d];
  };
  std::vector<int> keys;
  keys.reserve(blkIdx.size() * BK);
  for (int32_t kb : blkIdx) {
    const int k0 = kb * BK;
    const int k1 = std::min(N, k0 + BK);
    for (int k = k0; k < k1; ++k) keys.push_back(k);
  }
  std::vector<float> logits(keys.size(), 0.f);
  float mx = -std::numeric_limits<float>::infinity();
  for (size_t idx = 0; idx < keys.size(); ++idx) {
    const int k = keys[idx];
    float dot = 0.f;
    for (int d = 0; d < HEAD_DIM; ++d) dot += at(q, 0, d) * at(k, 1, d);
    const float l = dot * scale + biasNat[(size_t)q * (size_t)N + (size_t)k];
    logits[idx] = l;
    if (l > mx) mx = l;
  }
  float z = 0.f;
  for (size_t idx = 0; idx < keys.size(); ++idx) {
    logits[idx] = std::exp(logits[idx] - mx);
    z += logits[idx];
  }
  const float invZ = (z > 0.f) ? (1.f / z) : 0.f;
  for (int d = 0; d < HEAD_DIM; ++d) {
    float acc = 0.f;
    for (size_t idx = 0; idx < keys.size(); ++idx) {
      acc += (logits[idx] * invZ) * at(keys[idx], 2, d);
    }
    out[d] = acc;
  }
}

}  // namespace sg80_wide_safe

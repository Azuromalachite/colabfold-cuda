// Pure C++17 dispatch, padding, memory-budget, RAII scope, and fail-closed env policy
// for BioEmu-2 BF16 pair trunk (PAIR16) + Hopper blocks16Hopper.
// Zero CUDA header dependencies so host unit tests compile directly with g++.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

namespace be2_pair16 {

constexpr int C_PAIR = 256;
constexpr int MIN_T = 80;
constexpr int OUTIN16_MIN_T = 350;
constexpr int HOPPER_MIN_SMS = 114;
constexpr int TARGET_TI = 1024;
constexpr size_t RECYCLE_CHUNK_ROWS = size_t(128) << 10;

struct TrunkConfig {
  bool fast = false;
  int T = 0;
  int C = 0;
  int ccMajor = 0;
  int ccMinor = 0;
  int sms = 0;
  bool fused256Fits = false;
  bool fused256Big = false;
  bool bf16Mma = false;
  bool m8Runnable = false;
  bool hopper = false;
  bool fp8TriHopper = false;
  bool fp8Tensor = false;
  bool hasOutIn16 = false;
  int outIn16MinT = OUTIN16_MIN_T;
  bool fitsWhole = true;
  bool envEnabled = true;
};

enum class PairBlockPath {
  Disabled = 0,
  BlockedFused16 = 1,
  HopperBlocks16 = 2,
  Standard16 = 3,
};

inline constexpr const char* pathName(PairBlockPath p) {
  switch (p) {
    case PairBlockPath::Disabled:       return "disabled";
    case PairBlockPath::BlockedFused16: return "blocked_fused16";
    case PairBlockPath::HopperBlocks16: return "hopper_blocks16";
    case PairBlockPath::Standard16:     return "standard16";
  }
  return "unknown";
}

inline constexpr bool canHopperBlocks16(const TrunkConfig& cfg) {
  return cfg.hopper && !cfg.fp8Tensor && cfg.hasOutIn16 &&
         cfg.sms >= HOPPER_MIN_SMS && cfg.outIn16MinT > 0 && cfg.T >= cfg.outIn16MinT;
}

inline constexpr bool usePair16(const TrunkConfig& cfg) {
  if (!(cfg.envEnabled && cfg.fast && cfg.C == C_PAIR && cfg.T >= MIN_T &&
        cfg.bf16Mma && cfg.fused256Fits && cfg.fused256Big && !cfg.m8Runnable)) {
    return false;
  }
  // BioEmu-2 (Boltz-2 weights) is not calibrated for ESMFold2-Fast's hardcoded E4M3/MXFP8 scales
  // on Ada/Blackwell (fp8Tensor) or Hopper (triOutIn8 / triOutTrans8 / triOutG90K<1/3> / transIn90SRK).
  // Under --fp8 on Ada/Blackwell (fp8Tensor=true), stay on untouched stock BF16; under --fp8 on Hopper,
  // enter PAIR16 only when the 100% 16-bit HopperBlocks16 path is supported (if a late block-time
  // roomFor check refuses whole planes, selectBlockPath routes to BlockedFused16 + allowF8=false,
  // never falling through to Standard16 or triOutGated E4M3).
  // (On Ampere sm_80/sm_86, pairBlocksFast16 holds INT8_HELD=true so --fp8 stays on BF16 standard16.)
  if (cfg.fp8Tensor) {
    return false;
  }
  if (cfg.hopper && cfg.fp8TriHopper) {
    return canHopperBlocks16(cfg);
  }
  return true;
}

inline constexpr PairBlockPath selectBlockPath(const TrunkConfig& cfg) {
  if (!usePair16(cfg)) return PairBlockPath::Disabled;
  if (!cfg.fitsWhole) return PairBlockPath::BlockedFused16;
  if (canHopperBlocks16(cfg)) return PairBlockPath::HopperBlocks16;
  return PairBlockPath::Standard16;
}

// Execution-level dispatch rule inside pairBlocksFast16: once fold admission has already committed z
// to BF16 (z16), any late refusal or Disabled result executes BlockedFused16 (never Standard16).
inline constexpr PairBlockPath resolveCommittedBlockPath(const TrunkConfig& cfg) {
  const PairBlockPath p = selectBlockPath(cfg);
  return (p == PairBlockPath::Disabled) ? PairBlockPath::BlockedFused16 : p;
}

inline constexpr bool canFuseTransition(int I, int targetTI = TARGET_TI) {
  return I == targetTI;
}

inline constexpr bool needsTransition2F32(bool hopper, int I = TARGET_TI, int targetTI = TARGET_TI) {
  return !hopper || I != targetTI;
}

inline constexpr int pad8(int T) {
  return T > 0 ? ((T + 7) & ~7) : 0;
}

inline constexpr int pad16(int T) {
  return T > 0 ? ((T + 15) & ~15) : 0;
}

inline constexpr int pad64(int T) {
  return T > 0 ? ((T + 63) & ~63) : 0;
}

inline constexpr bool isFlatOutIn16(int T, int Lp) {
  return T > 0 && Lp == T && ((T & 7) == 0);
}

inline constexpr size_t recycleChunkRows(size_t Pn) {
  return Pn < RECYCLE_CHUNK_ROWS ? Pn : RECYCLE_CHUNK_ROWS;
}

inline constexpr size_t wholeScratchBytes(int T, int C, bool hopper, bool fp8Tensor) {
  if (T <= 0 || C <= 0) return 0;
  const size_t c = (size_t)C;
  if (hopper && !fp8Tensor) {
    const size_t lp16 = (size_t)pad16(T);
    return 3u * lp16 * lp16 * c * 2u;
  }
  if (fp8Tensor) {
    const size_t lp16 = (size_t)pad16(T);
    return 5u * lp16 * lp16 * c;
  }
  const size_t lp8 = (size_t)pad8(T);
  return 5u * lp8 * lp8 * c * 2u;
}

// Exception-safe RAII value scope guard (noexcept restore guarantees PAIR16 / BE2_Z16 never leak).
template <class T>
struct ScopedValue {
  T& target;
  T saved;
  ScopedValue(T& ref, T value) noexcept : target(ref), saved(ref) { target = value; }
  ~ScopedValue() noexcept { target = saved; }
  ScopedValue(const ScopedValue&) = delete;
  ScopedValue& operator=(const ScopedValue&) = delete;
};

// Fail-closed parsers for optional diagnostic environment overrides (only wired when LF_BE2_PAIR16_ENV=1).
enum class EnvToggle { Unset = 0, Disabled = 1, Enabled = 2, Invalid = 3 };

inline EnvToggle parseEnvToggle(const char* val) {
  if (!val || val[0] == '\0') return EnvToggle::Unset;
  if (val[0] == '0' && val[1] == '\0') return EnvToggle::Disabled;
  if (val[0] == '1' && val[1] == '\0') return EnvToggle::Enabled;
  return EnvToggle::Invalid;
}

inline bool envToggleActive(const char* val) {
  const EnvToggle t = parseEnvToggle(val);
  return t == EnvToggle::Unset || t == EnvToggle::Enabled;
}

inline bool envTraceActive(const char* val) {
  return parseEnvToggle(val) == EnvToggle::Enabled;
}

// Strict decimal integer parser for BE2_PAIR16_OUTIN16_MINL in [64, 65536].
// Unset or empty returns fallback with valid=true; any malformed or out-of-range value fails closed (INT_MAX).
inline int parseEnvOutIn16MinT(const char* val, int fallback, bool& valid) {
  if (!val || val[0] == '\0') {
    valid = true;
    return fallback;
  }
  int64_t acc = 0;
  for (size_t i = 0; val[i] != '\0'; ++i) {
    const char ch = val[i];
    if (ch < '0' || ch > '9') {
      valid = false;
      return INT_MAX;
    }
    acc = acc * 10 + (ch - '0');
    if (acc > 65536) {
      valid = false;
      return INT_MAX;
    }
  }
  if (acc < 64) {
    valid = false;
    return INT_MAX;
  }
  valid = true;
  return (int)acc;
}

}  // namespace be2_pair16

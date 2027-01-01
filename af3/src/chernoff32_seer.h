// chernoff32_seer.h - Opt-in Anisotropic Box-Chernoff + Log-Sum-Exp Bias + Log-Value-RMS
// native BK=32 block-sparse pair attention for sm_80/sm_86/sm_89/sm_120/sm_121 (D=32, --approx=2 --spatt).
// Separate translation unit (chernoff32_seer_tu.cu); compiles to nothing when LF_CHERNOFF32_SEER == 0.
#pragma once
#ifndef LF_CHERNOFF32_SEER
#define LF_CHERNOFF32_SEER 0
#endif
#if LF_CHERNOFF32_SEER != 0 && LF_CHERNOFF32_SEER != 1
#error "LF_CHERNOFF32_SEER must be 0 or 1"
#endif
#ifndef LF_CHERNOFF32_SEER_ENV
#define LF_CHERNOFF32_SEER_ENV 0
#endif
#ifndef LF_CHERNOFF32_SEER_MIN_N
#define LF_CHERNOFF32_SEER_MIN_N 512
#endif
#ifndef LF_CHERNOFF32_SEER_MAX_N
#define LF_CHERNOFF32_SEER_MAX_N 4096
#endif
#ifndef LF_CHERNOFF32_SEER_K
#define LF_CHERNOFF32_SEER_K 10
#endif
#ifndef LF_CHERNOFF32_SEER_STRIDE
#define LF_CHERNOFF32_SEER_STRIDE 2
#endif

#if LF_CHERNOFF32_SEER
#ifndef LF_TLS
#define LF_TLS
#endif
#if LF_CHERNOFF32_SEER_ENV != 0 && LF_CHERNOFF32_SEER_ENV != 1
#error "LF_CHERNOFF32_SEER_ENV must be 0 or 1"
#endif
#if LF_CHERNOFF32_SEER_MIN_N < 128
#error "LF_CHERNOFF32_SEER_MIN_N must be >= 128"
#endif
#if LF_CHERNOFF32_SEER_MAX_N > 4096
#error "LF_CHERNOFF32_SEER_MAX_N uses uint64_t mask (<= 64 tiles of 64 tokens)"
#endif
#if LF_CHERNOFF32_SEER_K < 4 || LF_CHERNOFF32_SEER_K > 64
#error "LF_CHERNOFF32_SEER_K must be in [4, 64]"
#endif
#if LF_CHERNOFF32_SEER_STRIDE != 1 && LF_CHERNOFF32_SEER_STRIDE != 2 && LF_CHERNOFF32_SEER_STRIDE != 4
#error "LF_CHERNOFF32_SEER_STRIDE must be 1, 2, or 4"
#endif

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace chernoff32_seer {

constexpr int BQ = 128;
constexpr int BK = 32;
constexpr int RR = 2;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int MINB = 2;
constexpr size_t STAGE = (size_t)RR * 2 * BK * 32 * 2 + (size_t)BQ * BK * 2;
constexpr size_t SMEM = 3 * STAGE;

inline bool runtimeEnabled() {
#if LF_CHERNOFF32_SEER_ENV
  const char* s = std::getenv("LF_CHERNOFF32_SEER");
  if (!s) return true;
  if (s[0] != '1' || s[1] != '\0') return false;
  return true;
#else
  return true;
#endif
}

inline int runtimeTopK() {
#if LF_CHERNOFF32_SEER_ENV
  const char* s = std::getenv("LF_CHERNOFF32_SEER_K");
  if (!s || !*s) return LF_CHERNOFF32_SEER_K;
  if (s[0] < '0' || s[0] > '9') return LF_CHERNOFF32_SEER_K;
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < 4 || v > 64) return LF_CHERNOFF32_SEER_K;
  return (int)v;
#else
  return LF_CHERNOFF32_SEER_K;
#endif
}

inline constexpr int tileKFor(int n) { return (n <= 2048) ? 32 : 64; }

inline int effectiveTopK(int n) {
  const int baseK = runtimeTopK();
  if (tileKFor(n) == 32) return baseK;
  const int halfK = (baseK + 1) / 2;
  return halfK > 4 ? halfK : 4;
}

struct MetaBuf {
  half*     qMean    = nullptr;
  half*     qHw      = nullptr;
  half*     kMean    = nullptr;
  half*     kHw      = nullptr;
  half*     logV     = nullptr;
  float*    bLse     = nullptr;
  uint64_t* itemMask = nullptr;
  int maxN = 0, maxTq = 0, maxTk = 0, maxTileK = 32, maxW = 0, maxH = 0, maxRG2 = 0;
  const half* bLseBias = nullptr;
  int bLseN = 0, bLseH = 0, bLseStride = 0, bLseTileK = 0;
};

inline MetaBuf& meta() {
  static LF_TLS MetaBuf m{};
  return m;
}

inline LF_TLS bool SPARSE_PASS = false;
inline LF_TLS bool ARMED = false;
inline LF_TLS int ROW_BASE = 0;
inline LF_TLS uint64_t CHAIN_FLOOR_MASK = 0ull;

inline void clearBLse() {
  auto& m = meta();
  m.bLseBias = nullptr;
  m.bLseN = 0;
  m.bLseH = 0;
  m.bLseStride = 0;
  m.bLseTileK = 0;
}

inline bool maskSaturated(int n, uint64_t chainFloor) {
  const int tileK = tileKFor(n);
  const int Tk = (n + tileK - 1) / tileK;
  if (Tk <= 0) return true;
  const uint64_t fullM = (Tk >= 64) ? ~0ull : ((1ull << Tk) - 1ull);
  const int kWant = effectiveTopK(n);
  return ((chainFloor & fullM) == fullM) || (kWant >= Tk);
}

struct Scope {
  bool prevArmed;
  int prevRowBase;
  Scope(bool arm, int rowBase) : prevArmed(ARMED), prevRowBase(ROW_BASE) {
    if (rowBase == 0) clearBLse();
    ARMED = arm;
    ROW_BASE = rowBase;
  }
  ~Scope() {
    ARMED = prevArmed;
    ROW_BASE = prevRowBase;
  }
};

inline size_t metaBytesFor(int n, int C) {
  const int tileK = tileKFor(n);
  const int Tq = (n + BQ - 1) / BQ;
  const int Tk = (n + tileK - 1) / tileK;
  const int H = C / 32;
  const int RG2 = (n + 1) / 2;
  auto a256 = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
  const size_t qBytes = a256((size_t)n * (size_t)Tq * (size_t)C * sizeof(half));
  const size_t kBytes = a256((size_t)n * (size_t)Tk * (size_t)C * sizeof(half));
  const size_t vBytes = a256((size_t)n * (size_t)Tk * (size_t)H * sizeof(half));
  const size_t bBytes = a256((size_t)H * (size_t)Tq * (size_t)Tk * sizeof(float));
  const size_t mBytes = a256((size_t)RG2 * (size_t)H * (size_t)Tq * sizeof(uint64_t));
  return 2u * qBytes + 2u * kBytes + vBytes + bBytes + mBytes;
}

inline void bindMeta(void* base, int n, int C) {
  const int tileK = tileKFor(n);
  const int Tq = (n + BQ - 1) / BQ;
  const int Tk = (n + tileK - 1) / tileK;
  const int H = C / 32;
  const int RG2 = (n + 1) / 2;
  auto a256 = [](size_t x) { return (x + 255u) & ~(size_t)255u; };
  const size_t qBytes = a256((size_t)n * (size_t)Tq * (size_t)C * sizeof(half));
  const size_t kBytes = a256((size_t)n * (size_t)Tk * (size_t)C * sizeof(half));
  const size_t vBytes = a256((size_t)n * (size_t)Tk * (size_t)H * sizeof(half));
  const size_t bBytes = a256((size_t)H * (size_t)Tq * (size_t)Tk * sizeof(float));
  auto* p = static_cast<uint8_t*>(base);
  auto& m = meta();
  m.qMean    = reinterpret_cast<half*>(p);
  m.qHw      = reinterpret_cast<half*>(p + qBytes);
  m.kMean    = reinterpret_cast<half*>(p + 2u * qBytes);
  m.kHw      = reinterpret_cast<half*>(p + 2u * qBytes + kBytes);
  m.logV     = reinterpret_cast<half*>(p + 2u * qBytes + 2u * kBytes);
  m.bLse     = reinterpret_cast<float*>(p + 2u * qBytes + 2u * kBytes + vBytes);
  m.itemMask = reinterpret_cast<uint64_t*>(p + 2u * qBytes + 2u * kBytes + vBytes + bBytes);
  m.maxN = n; m.maxTq = Tq; m.maxTk = Tk; m.maxTileK = tileK;
  m.maxW = C; m.maxH = H; m.maxRG2 = RG2;
  clearBLse();
}

inline bool supportedCc(int cc) {
  return cc == 120 || cc == 121 || cc == 89 || cc == 80 || cc == 86;
}

inline bool canLaunchShape(int n, int heads, size_t rows) {
  const auto& m = meta();
  const int tileK = tileKFor(n);
  const int Tk = (n + tileK - 1) / tileK;
  return SPARSE_PASS && m.itemMask != nullptr &&
         n >= LF_CHERNOFF32_SEER_MIN_N && n <= m.maxN && tileK == m.maxTileK &&
         heads > 0 && heads <= m.maxH && heads * 32 <= m.maxW &&
         rows > 0 && rows <= (size_t)n && Tk > effectiveTopK(n) &&
         !maskSaturated(n, CHAIN_FLOOR_MASK);
}

inline bool canLaunch(int n, int heads, size_t rows) {
  return ARMED && canLaunchShape(n, heads, rows) && ROW_BASE >= 0 && ROW_BASE <= n - (int)rows;
}

#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
inline bool ready(int, bool) { return false; }
inline bool launchHalf(bool, const half*, const half*, int, half*,
                       int, int, int, float, const float*, size_t,
                       size_t, size_t, size_t, size_t,
                       int, unsigned*, cudaStream_t) { return false; }
inline bool launchBf16(const half*, const half*, int, __nv_bfloat16*,
                       int, int, int, float, const float*, size_t,
                       size_t, size_t, size_t, size_t,
                       int, unsigned*, cudaStream_t) { return false; }
#else
bool ready(int cc, bool capturing);

// Builds per-(rg2, head, qt128) Anisotropic Box-Chernoff + B_LSE + log2||V||_rms masks
// and runs the native BK=32 3-stage sparse attention kernel for liveHeads <= heads.
bool launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);

bool launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);
#endif

}  // namespace chernoff32_seer
#endif

// dtf16_12host.cuh - host dispatcher and TLS K-major weight-slice cache for
// Blackwell (sm_120a / sm_121a) exact FP16-F32 TMA diffusion GEMMs (dtf16_12_tu.cu).
// Included inside diffusion.cuh when LF_DT_F16_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "dtf16_12.h"
#ifndef LF_CHAI_DIFF_SM12
#define LF_CHAI_DIFF_SM12 1
#endif
#ifndef LF_DT_F16_SM12_MIN_SMS
#define LF_DT_F16_SM12_MIN_SMS 150  // timed on an RTX 5090 (170) and an RTX PRO 6000 (188)
#endif
// (the queries and keys beside 8-bit values: an RTX PRO 6000's diffusion, OpenBind-0, takes 5% less at 2,000 rows and 2% more at 5,000; an RTX 5090's 0.8% less at 2,800)
#ifndef LF_DT_F16_SM12_SLICE_MAX
#define LF_DT_F16_SM12_SLICE_MAX 3000
#endif
#if LF_DT_F16_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <atomic>
#include <climits>
#include <map>
#include <tuple>

namespace dtf16_12 {

inline LF_TLS bool CONCURRENT_FORK = false;
struct ForkGuard {
  bool prev;
  explicit ForkGuard(bool on) : prev(CONCURRENT_FORK) { CONCURRENT_FORK = on; }
  ~ForkGuard() { CONCURRENT_FORK = prev; }
  ForkGuard(const ForkGuard&) = delete;
  ForkGuard& operator=(const ForkGuard&) = delete;
};

inline bool ensureReady() {
  static std::atomic<int> sDevState[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  int st = sDevState[dev].load(std::memory_order_acquire);
  if (st == 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : -1;
    sDevState[dev].store(st, std::memory_order_release);
  }
  return st == 1;
}

#if LF_DT_F16_UP_SM12
inline bool ensureReadyUp() {
  static std::atomic<int> sDevUpState[64]{};
  if (!upRuntimeOn()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  int st = sDevUpState[dev].load(std::memory_order_acquire);
  if (st == 0) {
    if (capturingNow()) return false;
    st = readyUp() ? 1 : -1;
    sDevUpState[dev].store(st, std::memory_order_release);
  }
  return st == 1;
}
#endif

inline bool active() {
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  // (a smaller card keeps the cuBLASLt tiles timed for it, and the shapes where cuBLAS splits k: gemm16LtLinear)
  // (GB10, sm_121a: 48 SMs; other sm_120 cards keep the 150-SM cutoff timed for them)
  if (gemm16Sms() < (cc == 121 ? 48 : LF_DT_F16_SM12_MIN_SMS)) return false;
  if (ptc::f16WeightDropBits(3) != 0) return false;
  if (!fitsSmem(49712u)) return false;
  return true;
}

inline const half* packedSlice(const half* wPtr, int K, int N, int ldw, int colOff) {
  using Key = std::tuple<const half*, int, int, int, int>;
  static LF_TLS std::map<Key, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v) CK(lfFree(v));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, K, N, ldw, colOff};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t bytes = (size_t)N * (size_t)K * sizeof(half);
  if (!roomFor(bytes)) return nullptr;
  half* wt = nullptr;
  if (keptMalloc(&wt, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  packWeightSlice(wPtr, wt, K, N, ldw, colOff, STREAM);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { CK(lfFree(wt)); CK(e); }   // (never keep a copy that was not made)
  pdlMarkPack();
  cache[key] = wt;
  return wt;
}

// Direct slice entry point (used for exact Q+K [0..2*Wd) inside hybrid QKVg with ldw=ldy=4*Wd).
inline bool runSlice(const half* X, const half* wPtr, half* Y, size_t rows, int K, int N,
                     int ldw, int colOff, int ldy, float alpha = 1.f) {
#if LF_DT_F16_WIDE192_SM12
  const bool wide = rows > (size_t)LF_DT_F16_SM12_SLICE_MAX;
  if (wide && (LF_DT_F16_SM12_SLICE_MAX != 3000 || rows > 8192 || colOff != 0 || ldw != ldy ||
               CONCURRENT_FORK || !active() || !wide192Tile((int)rows, N, K, ldy, gemm16Sms()))) return false;
#else
  if (rows > (size_t)LF_DT_F16_SM12_SLICE_MAX) return false;
#endif
  if (!active() || rows < 256 || K <= 0 || (K & 31) != 0 || N < 64 || (N & 7) != 0 ||
      colOff < 0 || ldw < colOff + N || ldy < N || (ldy & 7) != 0 ||
      !X || !wPtr || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(K, ldy))
    return false;
  if (!ensureReady()) return false;
  const int sms = tri90::smCount();
  if (sms <= 0 || (((int)rows + 63) / 64) * ((N + 127) / 128) < (sms * 2) / 3) return false;
  if (CONCURRENT_FORK && (((int)rows + 127) / 128) * ((N + 127) / 128) < 3 * sms) return false;
#if LF_DT_F16_WIDE192_SM12
  if (wide && !wide192Ready()) return false;
#endif
  const half* wt = packedSlice(wPtr, K, N, ldw, colOff);
  if (!wt) return false;
#if LF_DT_F16_WIDE192_SM12
  if (wide) {
    const int tile = launchWide192(X, wt, Y, (int)rows, N, K, ldy, alpha, STREAM);
    if (tile) CK(cudaGetLastError());
    return tile != 0;
  }
#endif
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, ldy, alpha, STREAM);
  if (ran) CK(cudaGetLastError());
  return ran;
}

#if LF_DT_F16_UP_SM12
inline const half* packedUp(const half* wPtr, int K, int I, bool up3) {
  using Key = std::tuple<const half*, int, int, int>;
  static LF_TLS std::map<Key, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v) CK(lfFree(v));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, K, I, up3 ? 1 : 0};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t bytes = (size_t)(up3 ? 3 : 2) * (size_t)I * (size_t)K * sizeof(half);
  if (!roomFor(bytes)) return nullptr;
  half* wt = nullptr;
  if (keptMalloc(&wt, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (up3) packUpSwiglu3(wPtr, wt, K, I, STREAM);
  else     packUpSwiglu2(wPtr, wt, K, I, STREAM);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { CK(lfFree(wt)); CK(e); }
  pdlMarkPack();
  cache[key] = wt;
  return wt;
}

// Fused exact FP16-F32 TMA SwiGLU up-projection (2-way and Boltz-2 3-way).
inline bool runUpSwiglu(const half* X, const std::string& wName, half* Y, size_t rows, int K, int I, bool up3) {
  if (!upRuntimeOn()) return false;
  const int mult = up3 ? 3 : 2;
  if (!active() || rows < 256 || K <= 0 || K > INT_MAX / 2 || (K & 31) != 0 ||
      (up3 ? (I < 32 || I > INT_MAX / 3 || (I & 31) != 0) : (I < 64 || I > INT_MAX / 2 || (I & 63) != 0)) ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(2 * K, I) ||
      lenW(wName) != (size_t)K * (size_t)(mult * I))
    return false;
  const int sms = tri90::smCount();
  if (sms < LF_DT_F16_SM12_MIN_SMS) return false;
  if (!ensureReadyUp()) return false;
  const int minTiles = up3 ? (((int)rows + 95) / 96) * (I / 32)
                           : (((int)rows + 63) / 64) * (I / 64);
  if (minTiles < (sms * 2) / 3) return false;
  const half* wPtr = nullptr;
  auto it = WH.find(wName);
  if (it != WH.end()) {
    wPtr = it->second;
  } else {
    if (capturingNow()) return false;
    const size_t bytes = (size_t)(mult * I) * (size_t)K * sizeof(half);
    if (!roomFor(2u * bytes)) return false;
    wPtr = Wh(wName);
  }
  if (!wPtr) return false;
  const half* wt = packedUp(wPtr, K, I, up3);
  if (!wt) return false;
  const bool ran = up3 ? launchUpSwiglu3(X, wt, Y, (int)rows, I, K, STREAM)
                       : launchUpSwiglu2(X, wt, Y, (int)rows, I, K, STREAM);
  if (ran) CK(cudaGetLastError());
  return ran;
}
#endif

#if LF_CHAI_DIFF_SM12
// Capture-safe readiness + weight-slice warmup check matching run() exact predicates.
inline bool canRun(const half* X, const half* Y, size_t rows, int K, int N, const std::string& wName) {
  if (!active() || rows < 256 || K <= 0 || (K & 31) != 0 || N < 64 || (N & 7) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(K, N) ||
      lenW(wName) != (size_t)K * (size_t)N)
    return false;
  if (!ensureReady()) return false;
  const int sms = tri90::smCount();
  if (sms <= 0 || (((int)rows + 63) / 64) * ((N + 127) / 128) < (sms * 2) / 3) return false;
  if (CONCURRENT_FORK && (((int)rows + 127) / 128) * ((N + 127) / 128) < sms) return false;
  const half* wPtr = nullptr;
  auto it = WH.find(wName);
  if (it != WH.end()) {
    wPtr = it->second;
  } else {
    if (capturingNow()) return false;
    // Check room for both WH[wName] and packedSlice before materializing wName in WH.
    const size_t bytes = (size_t)N * (size_t)K * sizeof(half);
    if (!roomFor(2u * bytes)) return false;
    wPtr = Wh(wName);
  }
  return wPtr && packedSlice(wPtr, K, N, N, 0) != nullptr;
}
#endif

// Named-weight full projection entry point (used inside diffLinear16F<half> for exact FP16-F32).
// Lazy Wh(wName) is called strictly after all shape/arch/readiness guards pass.
inline bool run(const half* X, half* Y, size_t rows, int K, int N, const std::string& wName,
                float alpha = 1.f) {
  if (!active() || rows < 256 || K <= 0 || (K & 31) != 0 || N < 64 || (N & 7) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(K, N) ||
      lenW(wName) != (size_t)K * (size_t)N)
    return false;
  if (!ensureReady()) return false;
  const int sms = tri90::smCount();
  if (sms <= 0 || (((int)rows + 63) / 64) * ((N + 127) / 128) < (sms * 2) / 3) return false;
  if (CONCURRENT_FORK && (((int)rows + 127) / 128) * ((N + 127) / 128) < (LF_CHAI_DIFF_SM12 ? sms : 3 * sms)) return false;
  const half* wPtr = Wh(wName);
  const half* wt = packedSlice(wPtr, K, N, N, 0);
  if (!wt) return false;
  const bool ran = launchGemm(X, wt, Y, (int)rows, N, K, N, alpha, STREAM);
  if (ran) CK(cudaGetLastError());
  return ran;
}

}  // namespace dtf16_12
#endif

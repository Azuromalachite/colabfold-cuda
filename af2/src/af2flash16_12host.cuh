// af2flash16_12host.cuh - Host dispatcher for cf-af2 D=32 FP16-accum attention.
// Included inside af2/src/evoformer.cuh when LF_AF2_FLASH16_12 is enabled.
#pragma once
#include "af2flash16_12.h"
#if LF_AF2_FLASH16_12
#if LF_AF2_FLASH16_8X
#include <atomic>
#endif
#if LF_AF2_FLASH16_8X || LF_AF2_FLASH16_RR4_SM12 || LF_AF2_FLASH16_RR6_SM12
#include <map>
#endif

namespace af2flash16 {

inline bool ensureReady(bool nb, int n, int heads, bool pair) {
#if LF_AF2_FLASH16_8X
  // ccOf() caches one device for the process. A thread can change devices.
  struct State { int cc = 0, st = -1; };
  static LF_TLS std::map<int, State> devices;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  auto& state = devices[dev];
  int& st = state.st;
#else
  static LF_TLS int st = -1;
#endif
  if (st == 0) return false;
  if (st < 0) {
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(STREAM, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
      return false;
  }
#if LF_AF2_FLASH16_8X
  if (!state.cc) {
    int major, minor;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    state.cc = major * 10 + minor;
  }
  const int cc = state.cc;
  if (cc == 120 || cc == 121) {
    if (ccOf() != 120 && ccOf() != 121) return false;
  } else {
    if (!AF2FL16_8X_ARCH(cc * 10) || !FAST || !proc().noFp8 || proc().f32 ||
        fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || int8Asked() || fp8Tensor() || fp8Attn() ||
        FLASH_QHI || fl90::GATE_OUT.in) return false;
#if LF_GATE_OUT_SM12
    if (go12::GATE_OUT12.in) return false;
#endif
    // The biased BK32/BK64 redirects use the process-wide ccOf(). After a
    // device switch leave their FP16 tile sums to the original dispatcher.
    if (ccOf() != cc && !nb) return false;
    if (cc == 86 && !nb) {
      if (LF_FLASH80_V2 && n < 768) return false;
      if (LF_FLASH64_SM80 && n >= 384 && (heads > 4 || n <= 640)) return false;
      if (LF_FLASH80_64K || LF_CERTFLASH80_GRID) return false;
    }
  }
#else
  const int cc = ccOf();
  if (cc != 120 && cc != 121) { st = 0; return false; }
#endif
  if (flashRegStaged() && (pair || cc == 86 || cc == 89)) return false;
  if (!nb) {
#if LF_AF2_FLASH16_8X
    // Only a biased call may choose the device for the process-wide width.
    // A column can warm this device's kernels while that selector is still cold.
    static std::atomic<bool> wideKeysPrimed{false};
    if (!wideKeysPrimed.load(std::memory_order_acquire)) {
      cudaStreamCaptureStatus capture;
      if (cudaStreamIsCapturing(STREAM, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
        return false;
      (void)flash2RWideKeys();
      wideKeysPrimed.store(true, std::memory_order_release);
    }
#endif
    if (flash2RWideKeysFor(n)) return false;
  }
  if (!fitsSmem(nb ? SMEM_NOBIAS : SMEM_BIAS)) return false;
  if (st < 0) st = ready(cc) ? 1 : 0;
  return st == 1;
}

#if LF_AF2_FLASH16_RR4_SM12
inline bool ensureReadyRr4() {
  static LF_TLS std::map<int, int> cache;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second == 1;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hooked;
  const int cc = ccOf();
  const int ok = ((cc == 120 || cc == 121) && fitsSmem(SMEM_BIAS_4) && readyRr4(cc)) ? 1 : 0;
  return cache.emplace(dev, ok).first->second == 1;
}
#endif

#if LF_AF2_FLASH16_RR6_SM12
inline bool ensureReadyRr6() {
  static LF_TLS std::map<int, int> cache;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second == 1;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hooked;
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = major * 10 + minor;
  const int ok = (cc == 120 && fitsSmem(SMEM_BIAS_6) && readyRr6(cc)) ? 1 : 0;
  return cache.emplace(dev, ok).first->second == 1;
}
#endif

template <bool NB, class OT>
inline bool runMsa(const half* qkvg, const half* bias, int stride, OT* out,
                   int n, int heads, size_t rows, float scale,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride) {
  if constexpr (!LF_ACC16) return false;
  if constexpr (!std::is_same_v<OT, __nv_bfloat16> && !std::is_same_v<OT, half>) return false;
  else {
    if (n <= 0 || heads <= 0 || heads > 65535 || rows < 8) return false;
    if (!qkvg || !out) return false;
    if constexpr (!NB) {
      if (!bias || stride < n || (stride & 7) != 0) return false;
      if (((uintptr_t)bias & 15) != 0) return false;
    }
    const size_t W = (size_t)heads * D;
    if (!posStride) {
      rowStride = (size_t)n * 4 * W;
      posStride = 4 * W;
      outRowStride = (size_t)n * W;
      outPosStride = W;
    }
    if (((rowStride | posStride | outRowStride | outPosStride) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)out) & 15) != 0) return false;
    if (!ensureReady(NB, n, heads, false)) return false;
    const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
    if constexpr (NB) {
      if constexpr (std::is_same_v<OT, __nv_bfloat16>)
        launchNoBiasBf16(qkvg, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      else
        launchNoBiasHalf(qkvg, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
    } else {
#if LF_AF2_FLASH16_RR6_SM12
      if (n >= MIN_N_RR6 && rows >= 16 && ensureReadyRr6()) {
        if constexpr (std::is_same_v<OT, __nv_bfloat16>)
          launchBiasBf16Rr6(qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
        else
          launchBiasHalfRr6(false, qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      } else
#endif
#if LF_AF2_FLASH16_RR4_SM12
      if (n >= MIN_N_RR4 && rows >= 16 && ensureReadyRr4()) {
        if constexpr (std::is_same_v<OT, __nv_bfloat16>)
          launchBiasBf16Rr4(qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
        else
          launchBiasHalfRr4(false, qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      } else
#endif
      if constexpr (std::is_same_v<OT, __nv_bfloat16>)
        launchBiasBf16(qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      else
        launchBiasHalf(false, qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
    }
    return true;
  }
}

inline bool runPair(const half* qkvg, const half* bias, int stride, const float* mask,
                    half* out, int n, int heads, int dp, size_t rows, float scale) {
  if constexpr (!LF_ACC16) return false;
  if (dp != D || mask || FLASH_QHI || fl90::GATE_OUT.in) return false;
  if (n <= 0 || heads <= 0 || heads > 65535 || rows < 8) return false;
  if (!qkvg || !bias || !out || stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (!ensureReady(false, n, heads, true)) return false;
  const size_t W = (size_t)heads * D;
  const size_t rs = (size_t)n * 4 * W, ps = 4 * W, ors = (size_t)n * W, ops = W;
  const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
  bool nogate = false;
#if LF_GATE_OUT_SM12
  if (go12::GATE_OUT12.in) nogate = true;
#endif
#if LF_AF2_FLASH16_RR6_SM12
  if (n >= MIN_N_RR6 && rows >= 16 && ensureReadyRr6())
    launchBiasHalfRr6(nogate, qkvg, bias, stride, out, n, heads, scale, rows, rs, ps, ors, ops, sw, STREAM);
  else
#endif
#if LF_AF2_FLASH16_RR4_SM12
  if (n >= MIN_N_RR4 && rows >= 16 && ensureReadyRr4())
    launchBiasHalfRr4(nogate, qkvg, bias, stride, out, n, heads, scale, rows, rs, ps, ors, ops, sw, STREAM);
  else
#endif
  launchBiasHalf(nogate, qkvg, bias, stride, out, n, heads, scale, rows, rs, ps, ors, ops, sw, STREAM);
#if LF_GATE_OUT_SM12
  if (nogate) go12::GATE_OUT12.att = true;
#endif
  return true;
}

}  // namespace af2flash16
#endif

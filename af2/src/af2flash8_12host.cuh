// af2flash8_12host.cuh - Host dispatcher for cf-af2 2-CTA/SM RR=4 FP32-accum FP8 pair attention.
// Included inside af2/src/evoformer.cuh when LF_AF2_FLASH8_12 && LF_GATE_OUT_SM12.
#pragma once
#include "af2flash8_12.h"
#include "af2grid12host.cuh"
#if LF_AF2_FLASH8_12 && LF_GATE_OUT_SM12

namespace af2flash8 {

inline bool ensureReady() {
  return af2grid12::cachedReady([] { return ready(ccOf()) ? 1 : 0; }) != 0;
}

inline bool run(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                const half* bias, int stride, half* out,
                int n, int heads, size_t rows, bool usedQ8) {
  if (!usedQ8 || !Vt8 || !go12::GATE_OUT12.in) return false;
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
  // Leave --approx FP16-accum mode to flash8hSm12Dispatch (unless overflow retry disabled it).
  if (lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && fp8Attn()) return false;
#endif
  if (tc5a::ready()) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121 && !(AF2GRID12_ADA && cc == 89)) return false;
  if (n < 256 || heads != 4 || rows == 0 || stride < n || (stride & 7) != 0) return false;
  if (((rows + (size_t)RR - 1) / (size_t)RR) * (size_t)heads > 65535u) return false;
  if (!qkvg || !K8 || !bias || !out) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  const int NK = (n + 63) / 64 * 64;
  const int sw = (n >= 3500) ? 4 : 0;
  const bool spec = flash8Spec(-1, n);
#if LF_AF2_FLASH8_RR6_SM12
  if (n >= MIN_N_RR6 && (cc == 120 || cc == 121) && fitsSmem(SMEM_RR6) &&
      ((rows + (size_t)RR_RR6 - 1) / (size_t)RR_RR6) * (size_t)heads <= 65535u &&
      af2grid12::cachedReady([] { return readyRR6(ccOf()) ? 1 : 0; }) != 0) {
    launchRR6(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, spec, STREAM);
  } else
#endif
#if LF_AF2_FLASH8_128_SM12
  if (n >= MIN_N_128 && (cc == 120 || cc == 121) && fitsSmem(SMEM_128) &&
      af2grid12::cachedReady([] { return ready128(ccOf()) ? 1 : 0; }) != 0) {
    launch128(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, spec, STREAM);
  } else
#endif
  launch(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, spec, STREAM);
  go12::GATE_OUT12.att = true;
  return true;
}

}  // namespace af2flash8
#endif

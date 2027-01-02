// tc5f16host.cuh - Host dispatchers and exact-FP16 K-major weight cache for B200 (sm_100a) --no-fp8* tcgen05 kernels.
// Included only when LF_TC5_FP16 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "host_once.h"
#include "tc5f16.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace tc5f16 {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) { int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)); }
  return sms;
}

// Lossless K-major weight transpose cache (zero mantissa truncation under both --no-fp8 and --no-fp8 --approx;
// capture-safe via relaxed side stream and freed on FORGET_HOOKS, matching pair_tc5.cuh's kMajor lifecycle).
LF_ONCE_T const half* kMajorExact(const half* w, int K, int N)
#if LF_BODY_T
{
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> made;
  static LF_TLS std::vector<half*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS cudaStream_t side = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : slabs) CK(cudaFreeAsync(p, STREAM));
      slabs.clear(); slabUsed = slabSize = 0; made.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(w, K, N);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  const bool capturing = cap != cudaStreamCaptureStatusNone;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  if (capturing) {
    CK(cudaThreadExchangeStreamCaptureMode(&mode));
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  }
  const size_t need = ((size_t)K * N + 127) / 128 * 128;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl = nullptr;
    slabSize = std::max(need, (size_t)1 << 20);
    CK(keptMalloc(&sl, slabSize * 2));
    slabs.push_back(sl);
    slabUsed = 0;
  }
  half* d = slabs.back() + slabUsed;
  slabUsed += need;
  kMajorExactLaunch(w, d, K, N, capturing ? side : STREAM);
  if (capturing) { CK(cudaStreamSynchronize(side)); CK(cudaThreadExchangeStreamCaptureMode(&mode)); }
  else pdlMarkPack();
  made[key] = d;
  return d;
}
#else
;
#endif

// D=32 unmasked FP16 grid attention on B200 tcgen05 (n >= 512 where flashTc16 cleanly beats flashGrid2R).
inline bool flashTc16Run(const half* qkvg, const half* bias, int stride, half* out, int n,
                         int heads, size_t rows, float scale, const float* qBias) {
  if (!ready() || n < 512 || heads < 1 || heads > 16 || rows == 0 || rows > (size_t)INT_MAX || (stride & 7) != 0) return false;
  if (((uintptr_t)qkvg & 15) || ((uintptr_t)bias & 15) || ((uintptr_t)out & 15)) return false;
  const int W = heads * 32;
  const CUtensorMap mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                    { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                     { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                     { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                     { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  flashTc16Launch(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, devSms(), STREAM);
  return true;
}

// C=128 BF16-pair -> FP16 q/k/v/gate (+ optional bias) input projection on B200 tcgen05 (when kv8 == nullptr).
inline bool gridInTc16Run(bool pair16, const float* pair, const float* lnScale, const float* lnOffset,
                          const half* Wq, const float* qb, half* out, int n, size_t q0, size_t rows, bool tr,
                          const half* Wb, half* bias, int heads, int stride, bool swap,
                          uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi) {
  const size_t wHi = std::min(whi, rows);
  if (!ready() || !pair16 || LF_PAIR_FP16 || kv8 || vt8 || n < 1 || rows == 0 || (bias && (heads < 1 || heads > 16)) ||
      q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo || rows / n > (size_t)INT_MAX) return false;
  if (((uintptr_t)pair & 15) || ((uintptr_t)out & 15)) return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = kMajorExact(Wq, C, NQ);
  const half* WbT = bias ? kMajorExact(Wb, C, 16) : nullptr;
  const uint64_t N = (uint64_t)n, wA = (wHi - wlo) / n;
  const CUtensorMap mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
                                    { tr ? N * C * 2 : (uint64_t)C * 2, tr ? (uint64_t)C * 2 : N * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { (uint64_t)NQ, N, wA },
                                    { (uint64_t)NQ * 2, N * NQ * 2 },
                                    { 32, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  gridInTc16Launch(mp, mo, lnScale, lnOffset, WqT, WbT, bias, n, (int)(q0 / n), (int)(rows / n),
                   (int)(wlo / n), tr, heads, stride, swap, qb ? qb + 3 * C : nullptr, devSms(), STREAM);
  return true;
}

// C=128 BF16-pair -> BF16 a/b planes + FP16 t2 triangle input projection on B200 tcgen05 (cta_group::2).
inline bool triInTc16Run(bool pair16, const float* pair, const float* mask,
                         const float* lnScale, const float* lnOffset,
                         const half* Wp, const half* Wgate, const half* Wg,
                         __nv_bfloat16* aOut, __nv_bfloat16* bOut, half* t2,
                         int n, int np, size_t cs, bool T = false) {
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || n < 1 || np < 8 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (((uintptr_t)pair & 15) || ((uintptr_t)aOut & 15) || ((uintptr_t)bOut & 15) || ((uintptr_t)t2 & 15)) return false;
  constexpr int C = 128, TM = 128;
  const half *WpT = kMajorExact(Wp, C, 2 * C), *WgT = kMajorExact(Wgate, C, 2 * C), *WlT = kMajorExact(Wg, C, C);
  const uint64_t N = (uint64_t)n, NP = (uint64_t)np;
  const CUtensorMap mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
                                    { T ? N * C * 2 : (uint64_t)C * 2, T ? (uint64_t)C * 2 : N * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, NP, NP },
                                    { T ? NP * C * 2 : (uint64_t)C * 2, T ? (uint64_t)C * 2 : NP * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  triInTc16Launch(mp, mt, mask, lnScale, lnOffset, WpT, WgT, WlT, aOut, bOut, n, np, cs, T, sms, STREAM);
  return true;
}

}  // namespace tc5f16

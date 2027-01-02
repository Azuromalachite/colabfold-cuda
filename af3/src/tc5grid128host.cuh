// tc5grid128host.cuh - Host dispatchers and capture-safe exact-FP16 K-major weight cache for B200 (sm_100a)
// cta_group::2 C=128 grid-attention input projections (F8+Vt8 and F16).
// Included inside fusedtriangle.cuh ONLY when LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU). Zero -lcuda;
// pre-encodes all TMA maps before launching so any failure falls back atomically with outputs untouched.
#pragma once
#include "host_once.h"
#include "tc5grid128.h"

#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace tc5grid128 {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    CaptureRelaxed scope;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

inline bool tryMap3(CUtensorMap& m, CUtensorMapDataType t, const void* p,
                    std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                    std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  auto enc = tc5a::encoder();
  if (!enc) return false;
  const cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult r = enc(&m, t, 3u, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// Lossless FP16 K-major transpose cache [K, N] -> [N, K]. Warm hits serve inside CUDA Graph capture with
// zero allocs/syncs; cold misses inside capture return nullptr cleanly (Wh() may still be queued on the
// capturing STREAM). Freed via lfFree in FORGET_HOOKS.
inline const half* kMajorExact(const half* w, int K, int N) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> made;
  static LF_TLS std::vector<half*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : slabs) CK(lfFree(p));
      slabs.clear();
      slabUsed = slabSize = 0;
      made.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(w, K, N);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  const size_t need = ((size_t)K * (size_t)N + 127u) / 128u * 128u;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl = nullptr;
    const size_t allocElems = std::max(need, (size_t)1 << 20);
    if (keptMalloc(&sl, allocElems * sizeof(half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    slabs.push_back(sl);
    slabSize = allocElems;
    slabUsed = 0;
  }
  half* d = slabs.back() + slabUsed;
  slabUsed += need;
  kMajorExactLaunch(w, d, K, N, STREAM);
  pdlMarkPack();
  made[key] = d;
  return d;
}

// C=128 BF16-pair -> FP16 q/gate + E4M3 k + transposed/permuted E4M3 vt8 (default / --fp8 --approx).
inline bool gridInTc2Vt8Run(bool pair16, const float* pair, const float* lnScale, const float* lnOffset,
                            const half* Wq, const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr,
                            const half* Wb, half* bias, int heads, int stride, bool swap,
                            uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi = SIZE_MAX
#if LF_VSMOOTH_SM100
                            , const float* vCorr = nullptr
#endif
                            ) {
  const size_t wHi = std::min(whi, rows);
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || !pair || !lnScale || !lnOffset || !Wq || !out ||
      !kv8 || !vt8 || n < 1 || rows == 0 || (bias && (!Wb || heads < 1 || heads > 16 || stride < n)) ||
      q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo ||
      rows / n > (size_t)INT_MAX || q0 / n + rows / n > (size_t)n)
    return false;
  if (((uintptr_t)pair & 15u) || ((uintptr_t)out & 15u) || ((uintptr_t)kv8 & 15u) || ((uintptr_t)vt8 & 15u))
    return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = kMajorExact(Wq, C, NQ);
  if (!WqT || ((uintptr_t)WqT & 15u)) return false;
  const half* WbT = bias ? kMajorExact(Wb, C, 16) : nullptr;
  if (bias && (!WbT || ((uintptr_t)WbT & 15u))) return false;
  const uint64_t N = (uint64_t)n, wA = (wHi - wlo) / (size_t)n;
  const int NK = (n + 63) / 64 * 64;
  CUtensorMap mp{}, mo{}, mk{};
  if (!tryMap3(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
               { tr ? N * C * 2 : (uint64_t)C * 2, tr ? (uint64_t)C * 2 : N * C * 2 },
               { 64u, (uint32_t)TM, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  if (!tryMap3(mo, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { (uint64_t)NQ, N, wA },
               { (uint64_t)NQ * 2, N * NQ * 2 },
               { 64u, (uint32_t)TM, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  if (!tryMap3(mk, CU_TENSOR_MAP_DATA_TYPE_UINT8, kv8, { (uint64_t)C, N, wA },
               { (uint64_t)C, N * C },
               { 128u, (uint32_t)TM, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  gridInTc2Vt8Launch(mp, mo, mk, lnScale, lnOffset, WqT, WbT, bias, vt8,
                     n, NK, (int)(q0 / n), (int)(rows / n), (int)(wlo / n), (int)wA,
                     tr, heads, stride, swap, gateBias, sms, STREAM
#if LF_VSMOOTH_SM100
                     , vCorr
#endif
                     );
  return true;
}

// C=128 BF16-pair -> FP16 q/k/v/gate (+ optional bias) when kv8 == nullptr (--no-fp8*).
LF_ONCE_T bool gridInTc2F16Run(bool pair16, const float* pair, const float* lnScale, const float* lnOffset,
                            const half* Wq, const float* qb, half* out, int n, size_t q0, size_t rows, bool tr,
                            const half* Wb, half* bias, int heads, int stride, bool swap,
                            uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi)
#if LF_BODY_T
{
  const size_t wHi = std::min(whi, rows);
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || !pair || !lnScale || !lnOffset || !Wq || !out ||
      kv8 || vt8 || n < 1 || rows == 0 || (bias && (!Wb || heads < 1 || heads > 16 || stride < n)) ||
      q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo ||
      rows / n > (size_t)INT_MAX || q0 / n + rows / n > (size_t)n)
    return false;
  if (((uintptr_t)pair & 15u) || ((uintptr_t)out & 15u)) return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = kMajorExact(Wq, C, NQ);
  if (!WqT || ((uintptr_t)WqT & 15u)) return false;
  const half* WbT = bias ? kMajorExact(Wb, C, 16) : nullptr;
  if (bias && (!WbT || ((uintptr_t)WbT & 15u))) return false;
  const uint64_t N = (uint64_t)n, wA = (wHi - wlo) / (size_t)n;
  CUtensorMap mp{}, mo{};
  if (!tryMap3(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
               { tr ? N * C * 2 : (uint64_t)C * 2, tr ? (uint64_t)C * 2 : N * C * 2 },
               { 64u, (uint32_t)TM, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  if (!tryMap3(mo, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { (uint64_t)NQ, N, wA },
               { (uint64_t)NQ * 2, N * NQ * 2 },
               { 64u, (uint32_t)TM, 1u }, CU_TENSOR_MAP_SWIZZLE_128B))
    return false;
  gridInTc2F16Launch(mp, mo, lnScale, lnOffset, WqT, WbT, bias,
                     n, (int)(q0 / n), (int)(rows / n), (int)(wlo / n), (int)wA,
                     tr, heads, stride, swap, qb ? qb + 3 * C : nullptr, sms, STREAM);
  return true;
}
#else
;
#endif

}  // namespace tc5grid128
#endif

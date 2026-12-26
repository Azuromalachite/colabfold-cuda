// tc5af2gridhost.cuh - Host dispatchers and capture-safe prefix-keyed exact-FP16 K-major weight cache for
// B200 (sm_100a) cta_group::2 C=128 AlphaFold 2 grid-attention input (LF_TC5_AF2_GRID).
// Included inside af2/src/evoformer.cuh ONLY when LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED).
// Zero direct libcuda; all TMA maps are pre-encoded atomically before launching so any failure falls back untouched.
#pragma once
#include "tc5af2grid.h"

#if LF_TC5_AF2_GRID && defined(LF_FLASH90_LINKED)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace tc5af2grid {

inline int devSms() {
  static LF_TLS int cachedDev = -1;
  static LF_TLS int sms = 0;
  CaptureRelaxed scope;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (dev != cachedDev || sms <= 0) {
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    cachedDev = dev;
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

// Lossless FP16 -> FP16 K-major transpose cache [K, N] -> [N, K], keyed by (key, ptr, K, N).
// Warm hits serve inside CUDA Graph capture with zero allocs/syncs; cold misses inside capture return
// nullptr cleanly so the caller falls back without racing on capturing STREAM. Freed via lfFree in FORGET_HOOKS.
inline const half* kMajorExact(const std::string& key, const half* w, int K, int N) {
  static LF_TLS std::map<std::tuple<std::string, const half*, int, int>, half*> made;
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
  const auto k = std::make_tuple(key, w, K, N);
  auto it = made.find(k);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  const size_t need = ((size_t)K * (size_t)N + 127u) / 128u * 128u;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl = nullptr;
    const size_t allocElems = std::max(need, (size_t)8 << 20);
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
  made[k] = d;
  return d;
}

// C=128 BF16-pair -> FP16 Q/Gate + E4M3 K + transposed/permuted SW64 TMA Vt8 (default L >= 384).
inline bool gridInTc2Vt8Run(const std::string& key, bool pair16, const float* pair,
                            const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                            half* out, int n, size_t q0, size_t rows, bool tr,
                            const half* Wb, half* bias, int heads, int stride, bool swap,
                            uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi = SIZE_MAX) {
  const size_t wHi = std::min(whi, rows);
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || !pair || !lnScale || !lnOffset || !Wq || !out ||
      !kv8 || !vt8 || n < 384 || n > 1048576 || rows == 0 || (bias && (!Wb || heads < 1 || heads > 16 || stride < n)) ||
      q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo ||
      rows / n > (size_t)INT_MAX || q0 / n + rows / n > (size_t)n)
    return false;
  if (((uintptr_t)pair & 15u) || ((uintptr_t)out & 15u) || ((uintptr_t)kv8 & 15u) || ((uintptr_t)vt8 & 15u))
    return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = kMajorExact(key + "/qkvg", Wq, C, NQ);
  if (!WqT || ((uintptr_t)WqT & 15u)) return false;
  const half* WbT = bias ? kMajorExact(key + "/feat2d", Wb, C, 16) : nullptr;
  if (bias && (!WbT || ((uintptr_t)WbT & 15u))) return false;
  const uint64_t N = (uint64_t)n, wA = (wHi - wlo) / (size_t)n;
  const int NK = (n + 63) / 64 * 64;
  CUtensorMap mp{}, mo{}, mk{}, mvt{};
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
  if (!tryMap3(mvt, CU_TENSOR_MAP_DATA_TYPE_UINT8, vt8, { (uint64_t)NK, 128u, wA },
               { (uint64_t)NK, 128ULL * (uint64_t)NK },
               { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B))
    return false;
  return gridInTc2Vt8Launch(mp, mo, mk, mvt, lnScale, lnOffset, WqT, WbT, bias,
                            n, NK, (int)(q0 / n), (int)(rows / n), (int)(wlo / n), (int)wA,
                            tr, heads, stride, swap, qb ? qb + 3 * C : nullptr, sms, STREAM);
}

// C=128 BF16-pair -> exact FP16 Q/K/V/Gate (+ optional bias) when kv8 == nullptr (--no-fp8 L >= 384).
inline bool gridInTc2F16Run(const std::string& key, bool pair16, const float* pair,
                            const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                            half* out, int n, size_t q0, size_t rows, bool tr,
                            const half* Wb, half* bias, int heads, int stride, bool swap,
                            uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi = SIZE_MAX) {
  const size_t wHi = std::min(whi, rows);
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || !pair || !lnScale || !lnOffset || !Wq || !out ||
      kv8 || vt8 || n < 384 || n > 1048576 || rows == 0 || (bias && (!Wb || heads < 1 || heads > 16 || stride < n)) ||
      q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo ||
      rows / n > (size_t)INT_MAX || q0 / n + rows / n > (size_t)n)
    return false;
  if (((uintptr_t)pair & 15u) || ((uintptr_t)out & 15u)) return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = kMajorExact(key + "/qkvg", Wq, C, NQ);
  if (!WqT || ((uintptr_t)WqT & 15u)) return false;
  const half* WbT = bias ? kMajorExact(key + "/feat2d", Wb, C, 16) : nullptr;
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
  return gridInTc2F16Launch(mp, mo, lnScale, lnOffset, WqT, WbT, bias,
                            n, (int)(q0 / n), (int)(rows / n), (int)(wlo / n), (int)wA,
                            tr, heads, stride, swap, qb ? qb + 3 * C : nullptr, sms, STREAM);
}

// One-pass AF2 dispatcher: guarantees vt8 is cleared on fallback so flash8Run never sees uninitialized vt8.
template <int C>
inline bool tryOnePass(const std::string& key, bool f8, bool pair16, const float* pair,
                       const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                       half* out, int n, size_t rows, bool tr, const half* Wb, half* bias,
                       int heads, int Wp, int stride, uint8_t* kv8, uint8_t*& vt8) {
  if constexpr (C != 128) return false;
  if (!pair16 || LF_PAIR_FP16 || Wp != 128 || n < 384 || !ready()) return false;
  if (f8) {
    if (vt8 && gridInTc2Vt8Run(key, pair16, pair, lnScale, lnOffset, Wq, qb, out, n, 0, rows, tr, Wb, bias, heads, stride, tr, kv8, vt8, 0, rows))
      return true;
    if (!(ccMajor() == 12 && n >= 512)) vt8 = nullptr;
    return false;
  }
  return gridInTc2F16Run(key, pair16, pair, lnScale, lnOffset, Wq, qb, out, n, 0, rows, tr, Wb, bias, heads, stride, tr, kv8, vt8, 0, rows);
}

}  // namespace tc5af2grid
#endif

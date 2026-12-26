// tc5af2attnhost.cuh - Host dispatchers for B200 (sm_100a) exact-16-bit tcgen05 AlphaFold 2 D=32
// attention (MSA Row, MSA Column Stream & n<=512 Resident-KV, and unmasked non-FP8 Pair Attention).
// Included inside af2/src/evoformer.cuh ONLY when LF_TC5_AF2_ATTN && defined(LF_FLASH90_LINKED).
// Zero -lcuda, zero scratch allocations, 100% stateless & capture-safe; all TMA maps pre-encoded atomically.
#pragma once
#include "tc5af2attn.h"

#if LF_TC5_AF2_ATTN && defined(LF_FLASH90_LINKED)
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace tc5af2attn {

inline int devSms() {
  static LF_TLS int cachedDev = -1;
  static LF_TLS int cachedSms = 0;
  CaptureRelaxed scope;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  if (dev == cachedDev && cachedSms > 0) return cachedSms;
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
    (void)cudaGetLastError();
    return 0;
  }
  cachedDev = dev;
  cachedSms = sms;
  return sms;
}

inline bool tryMap3(CUtensorMap& m, CUtensorMapDataType t, const void* p,
                    std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                    std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
  auto enc = tc5a::encoder();
  if (!enc || !p || (((uintptr_t)p & 15u) != 0u)) return false;
  if (dims[0] == 0u || dims[1] == 0u || dims[2] == 0u ||
      dims[0] > (1ULL << 32) || dims[1] > (1ULL << 32) || dims[2] > (1ULL << 32))
    return false;
  if (((strides[0] & 15u) != 0u) || ((strides[1] & 15u) != 0u) ||
      strides[0] >= (1ULL << 40) || strides[1] >= (1ULL << 40))
    return false;
  const cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult r = enc(&m, t, 3u, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

template <class OT>
inline bool tryRow(const half* qkvg, const half* bias, int stride, OT* o,
                   int n, int heads, size_t rows, float scale,
                   size_t rowStride, size_t posStride,
                   size_t outRowStride, size_t outPosStride, float vScale) {
  if (vScale != 1.f || rowStride != 0u || posStride != 0u) return false;
  if (n < 128 || n > INT_MAX || rows < 8u || rows > (size_t)INT_MAX ||
      heads < 1 || heads > 16 || !qkvg || !bias || !o ||
      stride < n || (stride & 7) != 0 || !std::isfinite(scale))
    return false;
  if (!ready()) return false;
  const int sms = devSms();
  if (sms <= 0) return false;
  const uint64_t W = (uint64_t)heads * 32u;
  const size_t ors = outRowStride ? outRowStride : (size_t)n * (size_t)W;
  const size_t ops = outPosStride ? outPosStride : (size_t)W;
  if (((uintptr_t)qkvg & 15u) != 0u || ((uintptr_t)bias & 15u) != 0u || ((uintptr_t)o & 15u) != 0u ||
      (ors & 7u) != 0u || (ops & 7u) != 0u)
    return false;
  CUtensorMap mB{}, mKV{};
  if (!tryMap3(mB, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
               {(uint64_t)n, (uint64_t)n, (uint64_t)heads},
               {(uint64_t)stride * 2u, (uint64_t)n * (uint64_t)stride * 2u},
               {64u, 128u, 1u}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  if (!tryMap3(mKV, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
               {4u * W, (uint64_t)n, (uint64_t)rows},
               {4u * W * 2u, (uint64_t)n * 4u * W * 2u},
               {32u, 64u, 1u}, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE))
    return false;
  if constexpr (std::is_same_v<OT, __nv_bfloat16>)
    return launchRowBf16(mB, mKV, qkvg, o, n, heads, (int)rows, scale, ors, ops, sms, STREAM);
  else
    return launchRowF16(mB, mKV, qkvg, o, n, heads, (int)rows, scale, ors, ops, sms, STREAM);
}

template <class OT>
inline bool tryCol(const half* qkvg, OT* o, int n, int heads, size_t rows, float scale,
                   size_t rowStride, size_t posStride,
                   size_t outRowStride, size_t outPosStride) {
  if (n < 128 || n > INT_MAX || rows < 8u || rows > (size_t)INT_MAX ||
      heads < 1 || heads > 16 || !qkvg || !o || !std::isfinite(scale))
    return false;
  if (!ready()) return false;
  const int sms = devSms();
  if (sms <= 0) return false;
  const size_t W = (size_t)heads * 32u;
  const size_t irs = rowStride ? rowStride : (size_t)n * 4u * W;
  const size_t ips = posStride ? posStride : 4u * W;
  const size_t ors = outRowStride ? outRowStride : (size_t)n * W;
  const size_t ops = outPosStride ? outPosStride : W;
  if (((uintptr_t)qkvg & 15u) != 0u || ((uintptr_t)o & 15u) != 0u ||
      (irs & 7u) != 0u || (ips & 7u) != 0u || (ors & 7u) != 0u || (ops & 7u) != 0u ||
      irs >= (1ULL << 39) || ips >= (1ULL << 39))
    return false;
  CUtensorMap mKV{};
  if (!tryMap3(mKV, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
               {(uint64_t)(4u * W), (uint64_t)n, (uint64_t)rows},
               {(uint64_t)ips * 2u, (uint64_t)irs * 2u},
               {32u, 64u, 1u}, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  // Gate-0 B200 crossover: ResKV (100%-resident KV, 4x less HBM) wins n <= 512 && rows >= 800;
  // Stream (TS=6, L2-resident KV & smooth wave balance) wins smaller rows and n > 512 (e.g. msa5120).
  const bool useResKv = (n <= 512) && (rows >= 800u);
  if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
    return useResKv
        ? launchColResKvBf16(mKV, qkvg, o, n, heads, (int)rows, scale, irs, ips, ors, ops, sms, STREAM)
        : launchColStreamBf16(mKV, qkvg, o, n, heads, (int)rows, scale, irs, ips, ors, ops, sms, STREAM);
  } else {
    return useResKv
        ? launchColResKvF16(mKV, qkvg, o, n, heads, (int)rows, scale, irs, ips, ors, ops, sms, STREAM)
        : launchColStreamF16(mKV, qkvg, o, n, heads, (int)rows, scale, irs, ips, ors, ops, sms, STREAM);
  }
}

}  // namespace tc5af2attn

#endif

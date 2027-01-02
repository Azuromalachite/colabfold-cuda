// tc5attn2host.cuh - Host dispatchers for B200 (sm_100a, tcgen05) Wave-2 attention kernels (LF_TC5_ATTN2).
// Included only when LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "host_once.h"
#include "tc5attn2.h"
#include <array>
#include <climits>
#include <cstdint>
#include <type_traits>

namespace tc5attn2 {

inline LF_TLS bool IN_CONF_HEAD = false;
struct Conf16Scope {
  bool was;
  Conf16Scope() : was(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = was; }
};

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

inline bool ensureReady() {
  static LF_TLS int state = -1;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) {
      initSmemAttrs();
      (void)devSms();
    }
  }
  return state == 1;
}

inline CUtensorMap map3L2(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                          std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                          CUtensorMapSwizzle sw, CUtensorMapL2promotion l2) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "tc5attn2: cuTensorMapEncodeTiled failed (%d)\n", (int)r); lfExit(1); }
  return m;
}

// D=64 direct pair attention (Chai-1 H=4, IntelliFold-2 H=8):
//   - default / --no-fp8* / overflow retry: exact FP16 A2 (R=1, 2 CTAs/SM, 0 vtHK)
//   - --fp8 --approx (LF_TC5_D64_F8):       E4M3 A3 (packKv8D64K + R=3, 0 fp8VtK, KITE pvOvf -> A2 retry)
template <class OT>
bool flashTc64DirectRun(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, const float* qBias,
                               size_t outRowStride, size_t outPosStride) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    if (!ensureReady() || n < 128 || rows < 16 || rows > (size_t)INT_MAX || heads < 1 || heads > 16) return false;
    if ((stride & 7) != 0 || ((outRowStride | outPosStride) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
    const int W = heads * 64;
    const CUtensorMap mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                      { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_TC5_D64_F8
    if (n >= 256 && !IN_CONF_HEAD && fp8Tensor() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
      static LF_TLS unsigned* ovf = nullptr;
      if (!ovf && !capturingNow()) ovf = fl90::pvOvfDev();
      if (ovf) {
        const size_t prs = rows * (size_t)n;
        uint8_t* kv8 = scratch<uint8_t>("attn.tc64.kv8", prs * 2 * (size_t)W);
        uint8_t* k8 = kv8;
        uint8_t* v8 = kv8 + prs * (size_t)W;
        fl90::PV_HACC_USED = true;
        launchPackKv8D64(qkvg, k8, v8, prs, W, ovf, STREAM);
        const CUtensorMap mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, k8,
                                           { (uint64_t)W, (uint64_t)n, (uint64_t)rows },
                                           { (uint64_t)W, (uint64_t)n * W },
                                           { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        const CUtensorMap mv8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8,
                                           { (uint64_t)W, (uint64_t)n, (uint64_t)rows },
                                           { (uint64_t)W, (uint64_t)n * W },
                                           { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        if constexpr (std::is_same_v<OT, half>)
          launchD64F8Half(mb, mk8, mv8, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), ovf, STREAM);
        else
          launchD64F8Bf16(mb, mk8, mv8, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), ovf, STREAM);
        return true;
      }
    }
#endif
    const CUtensorMap mkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                       { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                       { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if constexpr (std::is_same_v<OT, half>)
      launchD64F16Half(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    else
      launchD64F16Bf16(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    return true;
  }
}

// D=48 diffusion token attention (exact FP16, R=1, 2 CTAs/SM, MN-major V 3xSW32, 0 vtHK, n >= 320)
LF_ONCE_T bool flashTcH48Run(const half* qkvg, const half* bias, int stride, half* out,
                          int n, int heads, size_t rows, float scale, const float* qBias)
#if LF_BODY_T
{
  if (!ensureReady() || n < 320 || rows == 0 || rows > (size_t)INT_MAX || heads < 1 || heads > 32) return false;
  if ((stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  const int W = heads * 48;
  const CUtensorMap mb = map3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const CUtensorMap mkv = map3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                 { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                 { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                 { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  launchD48F16(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, devSms(), STREAM);
  return true;
}
#else
;
#endif

// D=16 template/MSA attention (exact FP16, R=3, SB=1, TS=6, MN-major V SW32, n >= 256, rows >= 32)
template <class OT>
bool flashTc16DirectRun(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, const float* qBias,
                               size_t outRowStride, size_t outPosStride) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    if (!ensureReady() || n < 256 || rows < 32 || rows > (size_t)INT_MAX || heads < 1 || heads > 16) return false;
    if ((stride & 7) != 0 || ((outRowStride | outPosStride) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
    const int W = heads * 16;
    const CUtensorMap mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                      { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const CUtensorMap mkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                       { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                       { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                       { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    if constexpr (std::is_same_v<OT, half>)
      launchD16F16Half(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    else
      launchD16F16Bf16(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    return true;
  }
}

// D=32 exact FP16 direct pair attention (wide D=32 models default/--no-fp8*, n >= LF_TC5_D32_MIN_N, rows >= 32)
template <class OT>
inline bool flashTc32DirectRun(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, const float* qBias,
                               size_t outRowStride, size_t outPosStride) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    if (!ensureReady() || n < LF_TC5_D32_MIN_N || rows < 32 || rows > (size_t)INT_MAX || heads < 1 || heads > 16) return false;
    if ((stride & 7) != 0 || ((outRowStride | outPosStride) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
    const int W = heads * 32;
    const CUtensorMap mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                      { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const CUtensorMap mkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                       { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                       { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                       { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
    if constexpr (std::is_same_v<OT, half>)
      launchD32F16Half(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    else
      launchD32F16Bf16(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, outRowStride, outPosStride, devSms(), STREAM);
    return true;
  }
}

#if defined(LF_HOST_UNIT)
#if LF_BODY_T
template bool flashTc64DirectRun<half>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t);
template bool flashTc16DirectRun<half>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t);
#else
extern template bool flashTc64DirectRun<half>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t);
extern template bool flashTc16DirectRun<half>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t);
#endif
#endif
}  // namespace tc5attn2

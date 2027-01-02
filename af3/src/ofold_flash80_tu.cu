// Separate translation unit for OFold Ampere+ FlashAttention kernels (ofold_flash80.cuh).
#include "tu_common.cuh"
#include <atomic>
#include "ofold_attnp.h"
#include "ofold_moe_flags.h"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
[[maybe_unused]] thread_local bool gSparseAllowed = false;
[[maybe_unused]] thread_local void* (*gAllocFn)(size_t) = nullptr;
[[maybe_unused]] thread_local void (*gFreeFn)(void*) = nullptr;
}

#define STREAM gStream

[[maybe_unused]] static inline bool sparseAllowed() {
  return gSparseAllowed;
}

[[maybe_unused]] static inline bool capturingNow() {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(gStream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

[[maybe_unused]] static inline int gemm16Sms() {
  static std::atomic<int> sms[64] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return 108;
  }
  const int cached = sms[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
    sms[dev].store(n, std::memory_order_release);
    return n;
  }
  (void)cudaGetLastError();
  return 108;
}

namespace ofo {

#if LF_OFOLD_MOE_LP
static thread_local bool OFOLD_W6_ATTN = false;
#endif
static thread_local bool OFOLD_RT_FP8_TU = false;
[[maybe_unused]] static inline bool ofoldRtFp8Active() { return OFOLD_RT_FP8_TU; }

static inline int currentDeviceCc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return 0;
  }
  static std::atomic<int> s_cc[64] = {};
  const int cached = s_cc[dev].load(std::memory_order_acquire);
  if (cached > 0) return cached;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const int cc = maj * 10 + min;
  if (cc > 0) s_cc[dev].store(cc, std::memory_order_release);
  return cc;
}

[[maybe_unused]] static inline bool useW6OnDevice(int mode) {
  if (mode == 0) return false;
  const int cc = currentDeviceCc();
  if (mode == 2) return cc == 80 || cc == 86 || cc == 87;
  return cc >= 80;
}

template <class T>
[[maybe_unused]] static inline T* tmp(size_t n) {
  return static_cast<T*>(gAllocFn(n * sizeof(T)));
}

[[maybe_unused]] static inline void fr(void* p) {
  gFreeFn(p);
}

}  // namespace ofo

#define LF_OFOLD_FLASH80_TU 1
#include "ofold_flash80.cuh"

#if LF_OFOLD_FLASH80 || LF_OFOLD_FLASH80_V2
namespace ofoldFlash80 {

bool tu_ready(cudaStream_t stream) {
  gStream = stream;
  return ready();
}

bool tu_tryLaunch(const ofo::AttnP& p, cudaStream_t stream) {
  gStream = stream;
  return tryLaunch(p);
}

#if LF_OFOLD_FLASH80_V2
bool tu_readyV2(cudaStream_t stream, bool w6Attn) {
  gStream = stream;
#if LF_OFOLD_MOE_LP
  ofo::OFOLD_W6_ATTN = w6Attn;
#else
  (void)w6Attn;
#endif
  return readyV2();
}

bool tu_readySparse(cudaStream_t stream) {
  gStream = stream;
#if LF_OFOLD_FLASH80_SPARSE
  return readySparse();
#else
  return false;
#endif
}

bool tu_tryLaunch16(const AttnP16& p, cudaStream_t stream, bool w6Attn, bool rtFp8Active, bool sparseAllow,
                    void* (*allocFn)(size_t), void (*freeFn)(void*)) {
  gStream = stream;
  gSparseAllowed = sparseAllow;
  gAllocFn = allocFn;
  gFreeFn = freeFn;
  ofo::OFOLD_RT_FP8_TU = rtFp8Active;
#if LF_OFOLD_MOE_LP
  ofo::OFOLD_W6_ATTN = w6Attn;
#else
  (void)w6Attn;
#endif
  return tryLaunch16(p);
}

void tu_biasTransposeScaleH(half* dst, const half* src, int B, int Lq, int Lk, int H, int LkPad, cudaStream_t stream) {
  gStream = stream;
  biasTransposeScale(dst, src, B, Lq, Lk, H, LkPad);
}

void tu_biasTransposeScaleF(half* dst, const float* src, int B, int Lq, int Lk, int H, int LkPad, cudaStream_t stream) {
  gStream = stream;
  biasTransposeScale(dst, src, B, Lq, Lk, H, LkPad);
}
#endif

}  // namespace ofoldFlash80
#endif

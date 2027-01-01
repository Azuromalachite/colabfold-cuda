// Separate translation unit for Hopper D=32 resident-bias grid attention kernels (flash90.cuh).
#define LF_FLASH90_TU 1
#define LF_D32_PVOVF 1
#include "af2_only.h"
#include "tu_common.cuh"

static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl3 = true;
thread_local bool gApprox = false;
thread_local unsigned* gPvOvf = nullptr;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return gPdl3; }
static inline bool approxOn() { return gApprox; }
static inline unsigned* d32PvOvf() { return gPvOvf; }
static inline int trunkPdlMask() { return gPdl3 ? (1 << 3) : 0; }

namespace tc5a {
inline decltype(lf_tu::tmaEncoder()) encoder() { return lf_tu::tmaEncoder(); }
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

template <int BIT, class K, class... Args>
static inline void trunkPdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl3, std::forward<Args>(args)...);
}

#include "flash90.cuh"
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
#include "ofold_spatt_bridge.h"
#endif
#if LF_Q16_BYTES == 2
#include "q16bprobe.h"
#endif

namespace fl90 {

void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, size_t irs, size_t ips, unsigned* pvOvf) {
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
#if LF_Q16_BYTES == 2
  qkvg = q16bWiden(qkvg, n, heads, rows, scale);
#endif
  if (irs) {                          // (runStrided)
    if (GATE_OUT.in) { fprintf(stderr, "flash90: a strided grid under GATE_OUT\n"); lfExit(1); }
    if (bf16Out) runR<4, 3, __nv_bfloat16, 1, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
    else runR<4, 3, half, 1, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops, irs, ips);
  } else if (bf16Out) runImpl<__nv_bfloat16, 32>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
  else runImpl<half, 32>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
}

void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
  runGated8Impl<32>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
}

#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
namespace {
struct OfoldSparse16DevCache {
  int ready[64] = {};  // 0 = unchecked, 1 = ready, -1 = unavailable
  int sms[64] = {};
};
inline OfoldSparse16DevCache& ofoldSp16Cache() {
  static LF_TLS OfoldSparse16DevCache c;
  return c;
}
}  // namespace

bool tu_ofoldSparse16Ready() {
#if !LF_AF2_ONLY_ON && LF_FL_SP_SEER != 0 && LF_FL16_SEER_WIDE != 0 && LF_FL_SEER_WIDE_JOINT != 0
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  auto& c = ofoldSp16Cache();
  if (c.ready[dev] != 0) return c.ready[dev] > 0;
  int major = 0, minor = 0, sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      major * 10 + minor != 90 || sms <= 0) {
    (void)cudaGetLastError();
    c.ready[dev] = -1;
    return false;
  }
  cudaFuncAttributes aD32{};
  const bool d32Ok = (cudaFuncGetAttributes(&aD32, flash90K<4, 3, FlOut<half>, 1, 32>) == cudaSuccess) &&
                     (aD32.ptxVersion >= 90 || aD32.binaryVersion >= 90);
  if (!d32Ok) (void)cudaGetLastError();
  const bool ok = d32Ok && (tc5a::encoder() != nullptr) && seer::ofold16SelectorReadyTU();
  c.sms[dev] = sms;
  c.ready[dev] = ok ? 1 : -1;
  return ok;
#else
  return false;
#endif
}

bool tu_runOfoldSparse16(const half* qkvg, const half* bias, int stride, void* outBf16,
                         int n, int heads, size_t rows, int chunkRow0,
                         float scale, float outSc, uint64_t chainFloor, bool computeBias,
                         float* bMax, uint32_t* spBuf, unsigned* pvOvf,
                         cudaStream_t stream, bool usePdl3) {
#if !LF_AF2_ONLY_ON && LF_FL_SP_SEER != 0 && LF_FL16_SEER_WIDE != 0 && LF_FL_SEER_WIDE_JOINT != 0
  if (!qkvg || !bias || !outBf16 || !bMax || !spBuf) return false;
  if (n < 577 || n > seer::MAX_N16 || heads < 1 || heads > seer::MAX_H || rows == 0 || rows > (size_t)n) return false;
  if (chunkRow0 < 0 || chunkRow0 + (int)rows > n || (stride & 7) != 0 || stride < n) return false;
  if (outSc < 16.f || ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)outBf16) & 15u) != 0)) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  auto& c = ofoldSp16Cache();
  if (c.ready[dev] <= 0 || c.sms[dev] <= 0) return false;
  const int sms = c.sms[dev];
  auto enc = tc5a::encoder();
  if (!enc) return false;

  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = true;
  gPvOvf = pvOvf;

  seer::launchOfold16JointSelectorTU(qkvg, bias, n, (int)rows, chunkRow0, stride, heads,
                                     (uint64_t)chainFloor, scale * LOG2E, computeBias,
                                     bMax, spBuf, stream);

  const size_t W = (size_t)heads * 32u;
  Params p{};
  p.out = outBf16;
  p.outRowStride = (size_t)n * W;
  p.outPosStride = W;
  p.n = n;
  p.heads = heads;
  p.rows = (int)rows;
  p.scale = scale;
  p.outSc = outSc;
  p.approx = true;
  p.gate8 = reinterpret_cast<const uint8_t*>(qkvg);
  p.pvOvf = pvOvf;
  p.spBuf = spBuf;
  p.spPrebuilt = true;
  p.spJoint = true;
  p.items = ((n + BQ - 1) / BQ + 3) / 4 * (int)((rows + 3) / 4) * heads;

  const bool rowDefault = (sms >= 132 && n <= 1400) || n <= 1280;
  const bool rowHeads = rowDefault;
  const auto l2 = l2pEnum(rowDefault ? 3 : 1);
  const auto qL2 = l2pEnum(rowDefault ? 3 : 0);
  const auto bL2 = l2pEnum((n > 1024 || (LF_FL_SEER_L2 & 1)) ? 0 : 3);

  const cuuint64_t shapeKV[] = {(uint64_t)W, (uint64_t)n, 4u, (uint64_t)rows};
  const cuuint64_t pitchKV[] = {(uint64_t)4u * W * 2u, (uint64_t)W * 2u, (uint64_t)n * 4u * W * 2u};
  const cuuint32_t boxKV[] = {32u, (uint32_t)BK, 2u, 4u};
  const cuuint32_t step4[] = {1u, 1u, 1u, 1u};
  if (enc(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<half*>(qkvg), shapeKV, pitchKV, boxKV, step4,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }

  const cuuint64_t shapeQ[] = {(uint64_t)4u * W, (uint64_t)n, (uint64_t)rows};
  const cuuint64_t pitchQ[] = {(uint64_t)4u * W * 2u, (uint64_t)n * 4u * W * 2u};
  const cuuint32_t boxQ[] = {32u, 64u, 4u};
  const cuuint32_t step3[] = {1u, 1u, 1u};
  if (enc(&p.mq8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(qkvg), shapeQ, pitchQ, boxQ, step3,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, qL2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }

  const cuuint64_t shapeB[] = {(uint64_t)stride, (uint64_t)n, (uint64_t)heads};
  const cuuint64_t pitchB[] = {(uint64_t)stride * 2u, (uint64_t)n * (uint64_t)stride * 2u};
  const cuuint32_t boxB[] = {64u, 64u, 1u};
  if (enc(&p.mb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(bias), shapeB, pitchB, boxB, step3,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, bL2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
    return false;
  }

  launchStreamRows16_4x4TU(p, sms, (n - 1) % BK + 1, rowHeads, 2, 0, stream, usePdl3);
  return true;
#else
  (void)qkvg; (void)bias; (void)stride; (void)outBf16; (void)n; (void)heads; (void)rows; (void)chunkRow0;
  (void)scale; (void)outSc; (void)chainFloor; (void)computeBias; (void)bMax; (void)spBuf; (void)pvOvf;
  (void)stream; (void)usePdl3;
  return false;
#endif
}
#endif

}  // namespace fl90

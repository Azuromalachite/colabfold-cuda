// Separate translation unit for Hopper D=16 and D=64 grid attention kernels (flash90.cuh).
#define LF_FLASH90_TU 1
#define LF_D16_PVOVF 1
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
static inline unsigned* d16PvOvf() { return gPvOvf; }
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

namespace fl90 {

void tu_run16(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
  if (bf16Out) {
#if LF_AF2_ONLY_ON
    fprintf(stderr, "fl90: D=16 BF16 attention unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
    exit(1);
#else
    runImpl<__nv_bfloat16, 16>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
#endif
  } else {
    runImpl<half, 16>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
  }
}

void tu_run64(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
#if LF_AF2_ONLY_ON
  (void)bf16Out; (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows; (void)scale;
  (void)qBias; (void)ors; (void)ops; (void)stream; (void)usePdl3; (void)approx; (void)pvOvf;
  fprintf(stderr, "fl90: D=64 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
#else
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
  if (bf16Out) runImpl<__nv_bfloat16, 64>(qkvg, bias, stride, static_cast<__nv_bfloat16*>(out), n, heads, rows, scale, qBias, ors, ops);
  else runImpl<half, 64>(qkvg, bias, stride, static_cast<half*>(out), n, heads, rows, scale, qBias, ors, ops);
#endif
}

void tu_runGated8_64(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf) {
#if LF_AF2_ONLY_ON
  (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows; (void)scale;
  (void)ors; (void)ops; (void)outSc; (void)stream; (void)usePdl3; (void)approx; (void)pvOvf;
  fprintf(stderr, "fl90: D=64 gated attention unavailable in LF_AF2_ONLY\n");
  exit(1);
#else
  gStream = stream;
  gPdl3 = usePdl3;
  gApprox = approx;
  gPvOvf = pvOvf;
  runGated8Impl<64>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
#endif
}

}  // namespace fl90

// Separate translation unit for Hopper diffusion token attention kernels (tok90.cuh).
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
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool hopperKernels() { return true; }
inline bool shortTail(int sms) {
  static const int forced = getenv("AF3_FLASH_TAIL") ? atoi(getenv("AF3_FLASH_TAIL")) : -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}

namespace tc5a {
inline lf_tu::TmaEncodeFn encoder() { return lf_tu::tmaEncoder(); }
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#include "flash90_kern.cuh"
#define LF_TOK90_TU 1
#include "tok90.cuh"

namespace tk90 {

void tu_run(bool qkv, const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
            float scale, const float* qBias, float e8, bool biasPre, bool allowHacc, unsigned* pvOvf,
            bool* ranOut, cudaStream_t stream, bool usePdl, bool approx, bool v512,
            const uint8_t* vt8, float vt8Scale, bool* vt8RanOut, const uint8_t* qk8,
            const uint8_t* bias8, int bias8Stride, bool* bias8RanOut) {
  gStream = stream; gPdl = usePdl;
  TOK90_E8 = e8;
  TOK90_BIASPRE = biasPre;
  TOK90_ALLOW_HACC = allowHacc;
  TOK90_APPROX = approx;
  TOK90_V512 = v512;
  TOK90_PVOVF = pvOvf;
  TOK90_VT8 = vt8;
  TOK90_VT8_SCALE = vt8Scale;
  TOK90_VT8_RAN = false;
  TOK90_QK8 = qk8;
  TOK90_BIAS8 = bias8;
  TOK90_BIAS8_STRIDE = bias8Stride;
  TOK90_BIAS8_RAN = false;
  TOK90_RAN = false;
  if (qkv) run<true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else     run<false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  TOK90_VT8 = nullptr; TOK90_VT8_SCALE = 0.f; TOK90_QK8 = nullptr;
  TOK90_BIAS8 = nullptr; TOK90_BIAS8_STRIDE = 0;
  if (ranOut) *ranOut = TOK90_RAN;
  if (vt8RanOut) *vt8RanOut = TOK90_VT8_RAN;
  if (bias8RanOut) *bias8RanOut = TOK90_BIAS8_RAN;
}

}  // namespace tk90

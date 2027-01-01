// Separate translation unit (part 1: FP16 QKV/Out/ZeroY192Out/F16Ct) for Hopper denoiser GEMM kernels.
// Part 2 (FP8, zy8out90, qkvw8, ZeroY192, SpDown, PackColW8/QuantRowE4) lives in denoisegemm90_b_tu.cu.
#define LF_DENOISEGEMM90_TU 1
#define LF_DENOISEGEMM90_PART 1
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return gPdl; }
static inline bool hopperKernels() { return true; }
static inline bool fp8TriHopper() { return true; }
static inline bool fp8Asked90() { return true; }
static inline bool fp8Denoiser() { return true; }

namespace tc5a {
inline lf_tu::TmaEncodeFn encoder() { return lf_tu::tmaEncoder(); }
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#include "denoisegemm90.cuh"
#include "orbit_aggr90.h"
#if LF_ORBIT_AGG90 && !defined(LF_BUILD_NO_H90_ATTN)
#include "orbit_proj90.cuh"
#endif

namespace dgemm90 {

void tu_runF16Qkv(const half* x, const half* wKMajor, half* out, int M, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16Qkv(x, wKMajor, out, M);
}
void tu_runF16QkvChai(const half* x, const half* wKMajor, half* out, int M, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16QkvChai(x, wKMajor, out, M);
}
void tu_runF16Out(const half* x, const half* wKMajor, half* out, int M, float alpha, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16Out(x, wKMajor, out, M, alpha);
}
void tu_launchF16ZeroY192Out(const half* x, const half* wKMajor, half* out, int M, int N, int K, float alpha, bool hacc, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  launchF16ZeroY192Out(x, wKMajor, out, M, N, K, alpha, hacc);
}
void tu_launchF16Ct(int NW, int BM, int ST, int CTA_SM, bool SCALE, int KFIX,
                    const half* x, const half* wKMajor, half* out, int M, int N, int K,
                    float alpha, bool hacc, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  // diffusion.cuh fixes qkvHand at 3 (no 4 x 152) and down152 at 8 (no 5- or 6-stage 1 x 152).
  // ESMFold2 also uses the eight-stage 1 x 152. Keep the unsupported-shape stop below.
  if (NW == 3 && BM == 192 && ST == 4 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<3, 192, 4, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 4 && BM == 224 && ST == 3 && CTA_SM == 1 && !SCALE && KFIX == 768) {
    launchF16Ct<4, 224, 3, 1, false, 768>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 8 && CTA_SM == 1 && !SCALE && KFIX == 1536) {
    launchF16Ct<1, 152, 8, 1, false, 1536>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 1 && BM == 152 && ST == 8 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<1, 152, 8, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 2 && BM == 144 && ST == 6 && CTA_SM == 1 && !SCALE && KFIX == 1536) {
    launchF16Ct<2, 144, 6, 1, false, 1536>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else if (NW == 2 && BM == 144 && ST == 6 && CTA_SM == 1 && !SCALE && KFIX == 0) {
    launchF16Ct<2, 144, 6, 1, false, 0>(x, wKMajor, out, M, N, K, alpha, hacc);
  } else {
    fprintf(stderr, "dgemm90::tu_launchF16Ct unsupported shape (%d,%d,%d,%d,%d,%d)\n", NW, BM, ST, CTA_SM, (int)SCALE, KFIX);
    exit(1);
  }
}

}  // namespace dgemm90

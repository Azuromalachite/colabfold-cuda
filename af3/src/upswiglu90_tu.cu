// Separate translation unit for Hopper SwiGLU up-projection kernels (upswiglu90.cuh).
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }

namespace tc5a {
inline decltype(lf_tu::tmaEncoder()) encoder() { return lf_tu::tmaEncoder(); }
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#define LF_UPSWIGLU90_TU 1
#include "upswiglu90.cuh"

namespace upsw90 {

void tu_run(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPers, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  run(x8, w8, out8, T, K, Hd, scIn, scOut, allowPers);
}

void tu_run3(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  run3(x8, w8, out8, T, K, Hd, scIn, scOut);
}

void tu_launchPersF16(int BN, int ST, const half* x, const half* w, half* out, int T, int K, int Hd, cudaStream_t stream, bool usePdl, bool allowHacc) {
  gStream = stream; gPdl = usePdl;
  if (BN == 192 && ST == 3) launchPersF16<192, 3>(x, w, out, T, K, Hd, allowHacc);
  else launchPersF16<128, 4>(x, w, out, T, K, Hd, allowHacc);
}
void tu_runF16Sp24(const half* x, const half* w, half* outComp, uint32_t* outMeta, int T, int K, int Hd, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16Sp24(x, w, outComp, outMeta, T, K, Hd);
}
void tu_runF16_192x256(const half* x, const half* wPerm32, half* out, int T, int K, int Hd, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16_192x256(x, wPerm32, out, T, K, Hd);
}
void tu_runF16_128x256(const half* x, const half* wPerm32, half* out, int T, int K, int Hd, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runF16_128x256(x, wPerm32, out, T, K, Hd);
}

void tu_runExactCtF16(const half* x, const half* wPlain, half* out, int T, int K, int Hd, bool allowPdl, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runExactCtF16(x, wPlain, out, T, K, Hd, allowPdl);
}
void tu_runCtF16(const half* x, const half* w, half* out, int T, int K, int Hd, bool allowPdl, cudaStream_t stream, bool usePdl, bool allowHacc) {
  gStream = stream; gPdl = usePdl;
  runCtF16(x, w, out, T, K, Hd, allowPdl, allowHacc);
}
void tu_runCtF16Sp24(const half* x, const half* w, half* outComp, uint32_t* outMeta, int T, int K, int Hd, bool allowPdl, cudaStream_t stream, bool usePdl, bool allowHacc) {
  gStream = stream; gPdl = usePdl;
  runCtF16Sp24(x, w, outComp, outMeta, T, K, Hd, allowPdl, allowHacc);
}

void tu_runCtE8(const uint8_t* x8, const uint8_t* w8, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPdl, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runCtE8(x8, w8, out8, T, K, Hd, scIn, scOut, allowPdl);
}
void tu_runE8_192x256(const uint8_t* x8, const uint8_t* w8Perm64, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPdl, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runE8_192x256(x8, w8Perm64, out8, T, K, Hd, scIn, scOut, allowPdl);
}
void tu_runE8_128x256(const uint8_t* x8, const uint8_t* w8Perm64, uint8_t* out8, int T, int K, int Hd, float scIn, float scOut, bool allowPdl, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  runE8_128x256(x8, w8Perm64, out8, T, K, Hd, scIn, scOut, allowPdl);
}

}  // namespace upsw90

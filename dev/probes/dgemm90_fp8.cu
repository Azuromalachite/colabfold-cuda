// Run through dgemm90_fp8.sh so the reference uses the model's cuBLASLt plan.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <random>
#include <cstring>
#include <map>
#include <tuple>
#define CK(op) do { if ((op) != cudaSuccess) { fprintf(stderr, "CUDA failure at %d\n", __LINE__); exit(2); } } while (0)
#define CB(op) do { if ((op) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS failure at %d\n", __LINE__); exit(2); } } while (0)
#define LF_TLS
#define lfExit exit
namespace tc5a {
inline auto encoder() { return cuTensorMapEncodeTiled; }
}
static cudaStream_t STREAM;
static bool hopperKernels() { return true; }
static bool fp8TriHopper() { return true; }
template<class T> T* scratch(const char*, size_t size) {
  static T* p = nullptr;
  if (size > (32u << 20)) exit(2);
  if (!p) CK(cudaMalloc(&p, 32u << 20));
  return p;
}
#include "lt.cuh"
#include "../../af3/src/denoisegemm90.cuh"
#include "../../af3/src/diffpdl.cuh"
#include "../../af3/src/outproj90.cuh"
using Call = void (*)(const uint8_t*, const uint8_t*, half*, int, float);
struct Arm {
  const char* name;
  Call run;
  cudaGraphExec_t exec{};
  std::vector<float> times;
};
template<int K>
static void ref(const uint8_t* x, const uint8_t* w, half* y, int m, float alpha) {
  fp8GemmTN(768, m, K, alpha, w, K, 0, x, K, 0, y, 768, 0, 1, CUDA_R_16F);
}
// The short kernels accumulate across panels. Compare against production
// with that same order, including for the 1536-channel down projection.
template<int K>
static void shortRef(const uint8_t* x, const uint8_t* w, half* y, int m, float alpha) {
  if constexpr (K == 768) dgemm90::runFp8Out(x, w, y, m, alpha);
  else dgemm90::runFp8Down(x, w, y, m, alpha);
}
template<int K>
static void short112(const uint8_t* x, const uint8_t* w, half* y, int m, float alpha) {
  dgemm90::launchFp8Ct<112, K == 768 ? 6 : 9>(x, w, y, m, 768, K, alpha);
}
template<int K>
static void run(int M) {
  constexpr int R = 24, N = 768;
  std::vector<Arm> arms;
  if (getenv("PROJ_WAVE")) {
    // Match continuous accumulation across panels, including the down projection.
    arms = {{"continuous", shortRef<K>}, {"wave", outproj90::wave<K>}};
  } else if (M <= 1008) {
    arms = {{"stock", shortRef<K>}, {"112", short112<K>}};
  } else {
    arms = {{"lt", ref<K>}, {"2x96", outproj90::launch<2, 96, false>},
            {"2x112", outproj90::launch<2, 112, false>},
            {"2x128", outproj90::launch<2, 128, false>},
            {"3x96", outproj90::launch<3, 96, false>},
            {"2x152p", outproj90::launch<2, 152, true>}};
  }
  size_t X = size_t(M) * K, W = size_t(N) * K, Y = size_t(M) * N;
  uint8_t *x, *w;
  half* y;
  CK(cudaMalloc(&x, X * R)); CK(cudaMalloc(&w, W * R)); CK(cudaMalloc(&y, Y * 2));
  std::mt19937 g(114);
  std::vector<uint8_t> in(std::max(X, W));
  const bool stress = getenv("PROJ_STRESS") != nullptr;
  for (auto& v : in) {
    if (stress) v = (g() % 127) | (g() & 128);
    else v = __nv_fp8_e4m3(std::uniform_real_distribution<float>(-8.f, 8.f)(g)).__x;
  }
  for (int i = 0; i < R; ++i) {
    std::rotate(in.begin(), in.begin() + 71, in.end());
    CK(cudaMemcpy(x+i * X, in.data(), X, cudaMemcpyHostToDevice));
    std::rotate(in.begin(), in.begin() + 97, in.end());
    CK(cudaMemcpy(w+i * W, in.data(), W, cudaMemcpyHostToDevice));
  }
  // Check three disjoint address pairs at different power-of-two scales.
  // Time the full 24-block rotation with a single reused output buffer.
  std::vector<half> base(Y), got(Y);
  for (int i : {0, 11, 23}) {
    float alpha = i == 0 ? 1.f / 128 : (i == 11 ? 1.f / 32 : 1.f / 4096);
    for (auto& a : arms) {
      CK(cudaMemsetAsync(y, 255, Y * 2, STREAM));
      a.run(x + i * X, w + i * W, y, M, alpha);
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(got.data(), y, Y * 2, cudaMemcpyDeviceToHost));
      if (&a == &arms.front()) base = got;
      if (memcmp(base.data(), got.data(), Y * 2)) {
        size_t bad = 0;
        float mx = 0;
        for (size_t j = 0; j < Y; ++j) {
          bad += memcmp(&got[j], &base[j], 2) != 0;
          mx = std::max(mx, fabsf(float(got[j]) - float(base[j])));
        }
        fprintf(stderr, "mismatch M=%d block=%d %s %zu/%zu max %g\n", M, i, a.name, bad, Y, mx);
        exit(1);
      }
    }
  }
  for (auto& a : arms) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < R; ++i) a.run(x + i * X, w + i * W, y, M, 1.f / 128);
    CK(cudaStreamEndCapture(STREAM, &graph));
    CK(cudaGraphInstantiate(&a.exec, graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  cudaEvent_t e, f;
  CK(cudaEventCreate(&e)); CK(cudaEventCreate(&f));
  for (int r = 0; r < 17; ++r)
    for (int j = 0; j < (int)arms.size(); ++j) {
      auto& a = arms[(j + r) % arms.size()];
      CK(cudaEventRecord(e, STREAM));
      for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(a.exec, STREAM));
      CK(cudaEventRecord(f, STREAM));
      CK(cudaEventSynchronize(f));
      float ms;
      CK(cudaEventElapsedTime(&ms, e, f));
      if (r >= 2) a.times.push_back(ms * 1000 / (R * 5));
    }
  printf("%d %d stream %.2f", M, K, (X + W) / 1.949e6 + Y * 2 / 1.986e6);
  for (auto& a : arms) {
    std::sort(a.times.begin(), a.times.end());
    printf(" %s %.2f", a.name, a.times[7]);
    CK(cudaGraphExecDestroy(a.exec));
  }
  puts(""); fflush(stdout);
  CK(cudaEventDestroy(e)); CK(cudaEventDestroy(f));
  CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(y));
}
int main(int argc, char** argv) {
  int n = argc == 2 ? atoi(argv[1]) : 0;
  if (n < 200 || n > 1400) return 2;
  CK(cudaStreamCreate(&STREAM));
  int rows = (n * 5 + 15) / 16 * 16;
  int tiles = (rows + 143) / 144;
  if (getenv("PROJ_WAVE") && tiles != 21 && tiles != 28 && tiles != 35 && tiles != 42 &&
      !(rows > 28 * 192 && rows <= 5440)) return 2;
  run<768>(rows);
  if (rows <= 1008 || getenv("PROJ_WAVE")) run<1536>(rows);
  CK(cudaStreamDestroy(STREAM));
}

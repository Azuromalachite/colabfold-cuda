// Synthetic steady-state probe. Rotate 24 sets of weights, carrying the
// down projection into the next residual update. No token attention here.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

#define CK(op) do { cudaError_t e = (op); if (e != cudaSuccess) { \
  fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); exit(2); } } while (0)
#define LF_TLS
#define lfExit exit
namespace tc5a { inline auto encoder() { return cuTensorMapEncodeTiled; } }
static cudaStream_t STREAM;
static bool hopperKernels() { return true; }
static bool fp8TriHopper() { return true; }
namespace tri90 {
int sms;
int smCount() { return sms; }
float absMaxH(const half*, size_t);
}
static std::vector<void(*)()> FORGET_HOOKS;
template<class T> T* wpool(size_t);
#include "diffpdl.cuh"
#include "upswiglu90.cuh"
#include "denoisegemm90.cuh"
#include "norm.cuh"

static unsigned seed = 83;
template<class T>
T* init(size_t count, float scale) {
  T* p;
  CK(cudaMalloc(&p, count * sizeof(T)));
  std::vector<T> host(count);
  for (auto& x : host) {
    seed = 1664525u * seed + 1013904223;
    float f = float(int(seed >> 16) - 32768) * (scale / 32768.f);
    if constexpr (std::is_same_v<T, uint8_t>) x = __nv_fp8_e4m3(f).__x;
    else x = f;
  }
  CK(cudaMemcpy(p, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template<bool E8>
void bench(FILE* file) {
  constexpr int D = 768, I = 1536;
  const int n = getenv("CHAIN_N") ? atoi(getenv("CHAIN_N")) : 261;
  if (n < 200 || n > 1400) { fprintf(stderr, "expected 200..1400 tokens\n"); exit(2); }
  const int rows = 5 * n, len = rows * D;
  const bool ct = getenv("CHAIN_CT") && atoi(getenv("CHAIN_CT"));
  constexpr int blocks = 24, ldg = 48 * D, lds = 96 * D, reps = 40;
  using T = std::conditional_t<E8, uint8_t, half>;
  // Start both layouts from the same raw half weights and exercise
  // production packing outside the timed graph.
  constexpr int size = 2 * D * I;
  auto raw = init<half>(blocks * size, 1.f / 32);
  T* up;
  CK(cudaMalloc(&up, blocks * size * sizeof(T)));
  for (int j = 0; j < blocks * size; j += size) {
    if constexpr (E8)
      upsw90::packUpW8K<<<size / 256, 256, 0, STREAM>>>(raw + j, up + j, 256.f, D, I, 2, ct);
    else
      upsw90::packUpW16K<<<size / 256, 256, 0, STREAM>>>(raw + j, up + j, D, I, 2, ct);
  }
  CK(cudaFree(raw));
  auto down = init<T>(blocks * D * I, E8 ? 8.f : 1.f / 32);
  auto x = init<T>(len, 0), z = init<T>(len * 2, 0);
  auto y = init<half>(len, 0), gate = init<half>(n * ldg, 2), affine = init<half>(n * lds, 2);
  auto act = init<float>(len, 0), initial = init<float>(len, 2);
  auto run = [&] {
    diffpdl::Scope overlap(true);
    for (int i = 0; i < blocks; ++i) {
      half* scale = affine + 4 * i * D;
      diffpdl::launch(diffpdl::Norm, gatedAddAdaLnSamplesK<false, false, E8, true>, dim3(5, n), 96, 0,
          act, y, gate + 2 * i * D, ldg, scale, scale + D, lds, reinterpret_cast<half*>(x), n,
          nullptr, nullptr, nullptr, nullptr, nullptr, 16.f);
      if constexpr (E8) {
        if (ct) upsw90::runCt(x, up + i * size, z, rows, 1.f / 4096, 4.f);
        else upsw90::launchPers<128, 4>(x, up + i * 2 * D * I, z, rows, D, I, 1.f / 4096, 4.f);
        dgemm90::launchFp8Ct<192, 6>(z, down + i * D * I, y, rows, D, I, 1.f / 1024);
      } else {
        if (ct) upsw90::runCt(x, up + i * size, z, rows);
        else upsw90::launchPersF16<128, 4>(x, up + i * 2 * D * I, z, rows, D, I);
        dgemm90::launchF16Ct<1, 152, 8, 1>(z, down + i * D * I, y, rows, D, I);
      }
    }
  };
  // Warm up descriptor caches and replay the block sequence just as
  // denoiseStep does. Stream submission alone has different launch gaps.
  run();
  CK(cudaStreamSynchronize(STREAM));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
  run();
  CK(cudaStreamEndCapture(STREAM, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  CK(cudaGraphDestroy(graph));
  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int j = 0; j < 13; ++j) {
    CK(cudaMemcpyAsync(act, initial, len * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemsetAsync(y, 0, len * sizeof(half), STREAM));
    CK(cudaEventRecord(start, STREAM));
    for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(exec, STREAM));
    CK(cudaEventRecord(stop, STREAM));
    CK(cudaEventSynchronize(stop));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, stop));
    if (j >= 4) times.push_back(ms * 1000 / (blocks * reps));
    std::vector<float> result(len);
    CK(cudaMemcpy(result.data(), act, len * sizeof(float), cudaMemcpyDeviceToHost));
    for (float v : result) if (!std::isfinite(v)) exit(3);
    if (fwrite(result.data(), sizeof(float), len, file) != len) exit(4);
  }
  CK(cudaGraphExecDestroy(exec));
  std::sort(times.begin(), times.end());
  printf("%d tokens %s ", n, ct ? "transposed" : "original");
  printf("%d-bit mask %d median %.3f us/chain [%.3f, %.3f]\n",
         E8 ? 8 : 16, diffpdl::mask(), times[4], times.front(), times.back());
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  CK(cudaStreamCreate(&STREAM));
  CK(cudaDeviceGetAttribute(&tri90::sms, cudaDevAttrMultiProcessorCount, 0));
  if (tri90::sms != 114) { fprintf(stderr, "requires 114 SMs\n"); return 2; }
  FILE* file = fopen(argv[2], "wb");
  if (!file) return 4;
  if (atoi(argv[1]) == 8) bench<true>(file);
  else bench<false>(file);
  return fclose(file) ? 4 : 0;
}

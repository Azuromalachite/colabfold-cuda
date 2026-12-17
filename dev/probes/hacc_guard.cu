// Build using hacc_guard.py. See dgemm90_acc.md.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <type_traits>
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
// XOR sign bits cannot affect the final exponent-only predicate.
__device__ __forceinline__ uint32_t mag(uint32_t x, uint32_t y) {
  uint32_t z;
  asm("max.NaN.xorsign.abs.f16x2 %0,%1,%2;" : "=r"(z) : "r"(x), "r"(y));
  return z;
}
#define LF_FL90 1
namespace fl90 {
__device__ unsigned LF_FL_PVOVF;
}
#include "kernel.cuh"
using namespace dgemm90;
#define CK(f)                                                      \
  do {                                                             \
    auto e = (f);                                                  \
    if (e != cudaSuccess) {                                        \
      fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(1);                                                     \
    }                                                              \
  } while (0)
constexpr int K = 768, N = 3072, smem = 4 * (192 + 256) * 64 * 2 + 128;
template <bool tree>
void run(F16N256P p) {
  auto kernel = f16Tile192x256WsPersistK<4, K, true, true, tree>;
  static bool initialized = false;
  if (!initialized) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    initialized = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = std::min(114, p.mTiles * (N / 256));
  cfg.blockDim = 512;
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.numAttrs = getenv("PDL") && atoi(getenv("PDL"));
  cfg.attrs = &attr;
  CK(cudaLaunchKernelEx(&cfg, kernel, p));
  CK(cudaGetLastError());
}
__global__ void randomize(half* x, int n, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned a = i + seed;
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    a ^= a >> 16;
    x[i] = __float2half(((int)(a & 65535) - 32768) * 0.000002f);
  }
}
int main(int argc, char** argv) {
  char* end = nullptr;
  long rows = argc == 2 ? std::strtol(argv[1], &end, 10) : 0;
  if (rows < 192 || rows > 8192 || *end) {
    fprintf(stderr, "usage: %s ROWS (192..8192)\n", argv[0]);
    return 2;
  }
  const int M = static_cast<int>(rows);
  half *x, *w, *o;
  const size_t bytes = M * N * 2;
  CK(cudaMalloc(&x, M * K * 2));
  CK(cudaMalloc(&w, 24 * N * K * 2));
  CK(cudaMalloc(&o, 24 * bytes));
  CK(cudaMemset(x, 0x24, M * K * 2));
  CK(cudaMemset(w, 0x21, 24 * N * K * 2));
  F16N256P ps[24]{};
  for (int i = 0; i < 24; i++) {
    auto& p = ps[i];
    makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, K * 2, 64, 96);
    makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w + i * N * K, K, N, K * 2, 64, 128);
    p.out = o + i * M * N;
    p.M = M;
    p.N = N;
    p.K = K;
    p.mTiles = (M + 191) / 192;
    p.liveM = M - 1;
  }
  std::vector<unsigned short> ref(M * N), got(M * N);
  // One inactive row. Check finite, masked NaN, live NaN, overflow and varied input.
  for (int c = 0; c < 5; c++) {
    if (c == 4) {
      randomize<<<(M * K + 255) / 256, 256>>>(x, M * K, 1);
      randomize<<<24 * N * K / 256, 256>>>(w, 24 * N * K, 2);
    }
    if (c == 1) CK(cudaMemset(x + (M - 1) * K, 0x7f, K * 2));
    if (c == 2) CK(cudaMemset(x + (M - 2) * K, 0x7f, K * 2));
    if (c == 3) CK(cudaMemset(x, 0x7b, M * K * 2));
    for (int arm : {0, 1}) {
      unsigned flag = 0;
      CK(cudaMemcpyToSymbol(fl90::LF_FL_PVOVF, &flag, 4));
      if (arm)
        run<true>(ps[0]);
      else
        run<false>(ps[0]);
      CK(cudaMemcpy(got.data(), o, bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpyFromSymbol(&flag, fl90::LF_FL_PVOVF, 4));
      if (flag != (c == 2 || c == 3) || (arm && got != ref)) {
        printf("FAILED %d %d %u\n", c, arm, flag);
        return 1;
      }
      if (!arm) ref = got;
    }
  }
  unsigned zero = 0;
  CK(cudaMemcpyToSymbol(fl90::LF_FL_PVOVF, &zero, 4));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  cudaGraphExec_t graphs[2];
  for (int arm : {0, 1}) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    for (auto p : ps)
      if (arm)
        run<true>(p);
      else
        run<false>(p);
    CK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    CK(cudaGraphInstantiate(&graphs[arm], graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  // Verify every graph node on the varied input, outside the timed region.
  std::vector<unsigned short> snapshot(24 * M * N);
  for (int arm : {0, 1}) {
    CK(cudaMemset(o, arm ? 0xff : 0, 24 * bytes));
    CK(cudaGraphLaunch(graphs[arm], cudaStreamPerThread));
    CK(cudaDeviceSynchronize());
    unsigned flag;
    CK(cudaMemcpyFromSymbol(&flag, fl90::LF_FL_PVOVF, 4));
    if (flag) {
      fprintf(stderr, "unexpected nonfinite flag\n");
      return 1;
    }
    if (!arm)
      CK(cudaMemcpy(snapshot.data(), o, 24 * bytes, cudaMemcpyDeviceToHost));
    else
      for (int i = 0; i < 24; i++) {
        CK(cudaMemcpy(got.data(), ps[i].out, bytes, cudaMemcpyDeviceToHost));
        if (!std::equal(got.begin(), got.end(), snapshot.begin() + i * M * N)) {
          fprintf(stderr, "graph mismatch at node %d\n", i);
          return 1;
        }
      }
  }
  for (int j = 0; j < 100; j++) CK(cudaGraphLaunch(graphs[j % 2], cudaStreamPerThread));
  CK(cudaDeviceSynchronize());
  printf("rows %d exact", M);
  for (int arm : {0, 1, 1, 0, 1, 0, 0, 1}) {
    CK(cudaEventRecord(a));
    for (int j = 0; j < 20; j++) CK(cudaGraphLaunch(graphs[arm], cudaStreamPerThread));
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    printf(" %.3f", ms * 1000 / 480);
  }
  puts("");
  for (auto graph : graphs) CK(cudaGraphExecDestroy(graph));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  CK(cudaFree(o));
  CK(cudaFree(w));
  CK(cudaFree(x));
}

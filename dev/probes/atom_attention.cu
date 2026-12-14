#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define CK(op)                                                          \
  do {                                                                  \
    cudaError_t e = (op);                                               \
    if (e != cudaSuccess) {                                             \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(2);                                                          \
    }                                                                   \
  } while (0)
constexpr float LOG2E = 1.4426950408889634f;
#include "attention.cuh"

template <class T>
T* init(size_t n) {
  T* p;
  CK(cudaMalloc(&p, n * sizeof(T)));
  std::vector<T> host(n);
  for (size_t i = 0; i < n; ++i) host[i] = T(float(int((i * 12347) % 173) - 86) / 128);
  CK(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

// One process per shape. Each graph rotates over the six atom blocks' bias buffers.
int main(int argc, char** argv) {
  const int n = argc == 2 ? atoi(argv[1]) : 0;
  if (n <= 0 || n > 1024) return 2;
  const int rows = n * 32 * 5, stride = n * 4 * 4096;
  auto q = init<half>(rows * 256), k = init<half>(rows * 256), out = init<half>(rows * 128);
  auto b = init<float>(128), mask = init<float>(n * 128), bias = init<float>(6 * stride);
  const char* test = std::getenv("ATOM_MASK_TEST");
  const bool masked = test && std::atoi(test);
  std::vector<int> idx(n * 128);
  for (int i = 0; i < n * 128; ++i) idx[i] = (i / 128 * 32 + i % 128) % (n * 32);
  if (masked) {
    std::vector<float> live(idx.size(), 1.f);
    for (size_t i = 0; i < idx.size(); i += 7) { live[i] = 0.f; idx[i] = -1; }
    CK(cudaMemcpy(mask, live.data(), live.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  int* indices;
  CK(cudaMalloc(&indices, idx.size() * sizeof(int)));
  CK(cudaMemcpy(indices, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cudaEvent_t a, z;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&z));
  const auto kernels = std::array{reference<32,128>, swizzleOnly<32,128>, groupBias<32,128,true>, atomAttentionMMA<32,128,true>};
  std::vector<half> ref(rows * 128), check(ref.size());
  // Cold, distinct inputs. Count Q/G and K/V once, logits once per
  // subset across the samples, and one write of the 128 output halves.
  const double cold = (rows * 1024. + stride * 4.) / 1.949e6 + rows * 256. / 1.986e6;
  printf("%d rows, cold HBM %.2f us, base / swizzle / + grouped grid / + split KV\n", rows, cold);
  for (int id : {0, 1, 2, 3, 3, 2, 1, 0}) {
    auto kernel = kernels[id];
    cudaGraphExec_t exe;
    cudaGraph_t graph;
    CK(cudaMemsetAsync(out, 0xff, ref.size() * 2, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 30; ++i)
      kernel<<<id >= 2 ? dim3(5, n, 4) : dim3(n * 5, 4), 64, 0, st>>>(q, masked ? nullptr : b, k, indices, mask, n * 32, nullptr, nullptr,
          bias + i % 6 * stride, out, 32, 4, false, 0.176776695f, n, masked ? 2.f : 1.f);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exe, graph, 0));
    CK(cudaGraphLaunch(exe, st));
    std::vector<float> times;
    for (int r = 0; r < 11; ++r) {
      CK(cudaEventRecord(a, st));
      for (int j = 0; j < 4; ++j) CK(cudaGraphLaunch(exe, st));
      CK(cudaEventRecord(z, st));
      CK(cudaEventSynchronize(z));
      float t;
      CK(cudaEventElapsedTime(&t, a, z));
      times.push_back(t * 1000 / 120);
    }
    std::sort(times.begin(), times.end());
    CK(cudaMemcpy(check.data(), out, check.size() * 2, cudaMemcpyDeviceToHost));
    if (id == 0) ref = check;
    if (memcmp(ref.data(), check.data(), ref.size() * 2)) {
      fprintf(stderr, "variant %d differs\n", id);
      return 1;
    }
    printf("  %d %.3f", id, times[5]);
    CK(cudaGraphExecDestroy(exe));
    CK(cudaGraphDestroy(graph));
  }
  puts("  matched");
}

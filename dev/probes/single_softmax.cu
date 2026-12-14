// Built by single_softmax.sh with the production kernels in two namespaces.
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)
static cudaStream_t STREAM;
template<class T> __device__ T fromF(float x) { return T(x); }
namespace control {
#include "control.cuh"
}
namespace candidate {
#include "candidate.cuh"
}

template<class T> void compare(int n, int ld, bool timing) {
  const size_t rows = timing ? 16 * n : 39, len = rows * ld;
  const int sets = timing ? 4 : 1;
  auto input = [](size_t count, unsigned seed, bool mask = false) {
    std::vector<float> h(count);
    for (size_t i = 0; i < count; ++i) {
      seed = seed * 1664525u + 1013904223u;
      h[i] = mask ? (i % 17 != 0) : (int(seed >> 8) - 8388608) / 1048576.f;
    }
    float* d;
    CK(cudaMalloc(&d, count * sizeof(float)));
    CK(cudaMemcpy(d, h.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    return d;
  };
  float* L = input(len * sets, 57);
  float* B = input(rows * n * sets, 101);
  float* M = input(n, 0, true);
  T* P;
  const size_t bytes = sizeof(T) * len * sets;
  CK(cudaMalloc(&P, bytes));
  std::vector<T> ref(len * sets), test(len * sets);
  cudaGraphExec_t graphs[2];
  constexpr int launches = 64;
  for (int arm = 0; arm < 2; ++arm) {
    auto launch = [&](int i) {
      auto fn = arm ? candidate::launchSingleSoftmax<T> : control::launchSingleSoftmax<T>;
      fn(L + len * i, B + rows * n * i, M, P + len * i, rows, n, 1.f / sqrtf(24.f), ld);
    };
    CK(cudaMemsetAsync(P, arm ? 255 : 127, bytes, STREAM));
    for (int i = 0; i < sets; ++i) launch(i);
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(arm ? test.data() : ref.data(), P, bytes, cudaMemcpyDeviceToHost));
    if (timing) {
      cudaGraph_t graph;
      CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < launches; ++i) launch(i % sets);
      CK(cudaStreamEndCapture(STREAM, &graph));
      CK(cudaGraphInstantiate(&graphs[arm], graph));
      CK(cudaGraphDestroy(graph));
    }
  }
  // The old four-value kernel left columns beyond 512 untouched
  // on unusually wide padding. Require zeros there as well.
  if (n <= 512 && ld > 512) {
    for (size_t r = 0; r < rows * sets; ++r)
      std::fill(ref.begin() + r * ld + n, ref.begin() + (r + 1) * ld, T(0.f));
  }
  if (memcmp(ref.data(), test.data(), bytes)) {
    fprintf(stderr, "output mismatch at n=%d ld=%d bytes/element=%zu\n", n, ld, sizeof(T));
    exit(2);
  }
  if (timing) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> times[2];
    for (int r = 0; r < 16; ++r) for (int v = 0; v < 2; ++v) {
      int j = v ^ (r & 1);
      CK(cudaEventRecord(a, STREAM));
      CK(cudaGraphLaunch(graphs[j], STREAM));
      CK(cudaEventRecord(b, STREAM));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (r >= 3) times[j].push_back(ms * 1000 / launches);
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    printf("n=%d byte-identical control=%.2f us candidate=%.2f us %.3fx\n", n, times[0][6], times[1][6], times[0][6] / times[1][6]);
    for (auto graph : graphs) CK(cudaGraphExecDestroy(graph));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  }
  CK(cudaFree(L)); CK(cudaFree(B)); CK(cudaFree(M)); CK(cudaFree(P));
}

int main(int argc, char** argv) {
  CK(cudaStreamCreate(&STREAM));
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--sweep")) {
      for (int n = 512; n <= 1409; ++n) {
        compare<half>(n, n, false);
        compare<half>(n, (n + 7) / 8 * 8, false);
        compare<float>(n, n, false);
      }
      puts("512-1409 half, padded half and float byte-identical");
      compare<half>(511, 520, false);
      compare<float>(512, 640, false);
      compare<half>(641, 776, false);
      puts("wide strides checked, including zero padding");
    } else {
      int n = atoi(argv[i]);
      if (n < 200 || n > 1409) return 2;
      compare<half>(n, (n + 7) / 8 * 8, true);
    }
  }
  if (argc == 1) for (int n : {522, 783, 1044, 1305}) compare<half>(n, (n + 7) / 8 * 8, true);
  CK(cudaStreamDestroy(STREAM));
}

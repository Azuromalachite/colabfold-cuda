// probe: what does a chain of N small dependent kernels cost in a CUDA graph, against ONE persistent kernel
// whose 132 blocks pass N grid-wide barriers? Each "phase" does the same token work (a few ns of arithmetic).
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
__global__ void phaseK(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = x[i] * 1.0001f + 1e-6f; }
__global__ void __launch_bounds__(256, 1) persistK(float* x, int n, int phases, unsigned* ctr) {
  const int nb = gridDim.x;
  for (int ph = 0; ph < phases; ++ph) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = x[i] * 1.0001f + 1e-6f;
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(ctr, 1u);
      const unsigned want = (unsigned)(ph + 1) * nb;
      while (*(volatile unsigned*)ctr < want) { }
    }
    __syncthreads();
  }
}
int main() {
  const int n = 132 * 256, N = 7 * 24; float* x; unsigned* c; cudaMalloc(&x, n * 4); cudaMalloc(&c, 4); cudaMemset(x, 0, n * 4);
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  for (int i = 0; i < N; ++i) phaseK<<<132, 256, 0, s>>>(x, n);
  cudaStreamEndCapture(s, &g); cudaGraphExec_t ge; cudaGraphInstantiate(&ge, g, 0);
  auto T = [&](auto f) { f(); cudaStreamSynchronize(s); auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < 200; ++r) f(); cudaStreamSynchronize(s);
                         return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200 / N; };
  printf("graph of %d small kernels:        %.2f us a phase\n", N, T([&] { cudaGraphLaunch(ge, s); }));
  printf("eager stream of %d small kernels: %.2f us a phase\n", N, T([&] { for (int i = 0; i < N; ++i) phaseK<<<132, 256, 0, s>>>(x, n); }));
  printf("one persistent kernel, %d barriers: %.2f us a phase\n", N, T([&] { cudaMemsetAsync(c, 0, 4, s); persistK<<<132, 256, 0, s>>>(x, n, N, c); }));
  return 0;
}

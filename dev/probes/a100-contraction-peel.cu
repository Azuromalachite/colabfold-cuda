// crazy idea 1: is the batched bf16 contraction paying for tile padding, and does peeling to a tile-aligned core win?
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <chrono>
#define CB(x) do { auto s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { printf("cublas error %d line %d\n", (int)s_, __LINE__); exit(1); } } while (0)
static cublasHandle_t H;
static double us(int reps, auto f) {
  f(); cudaDeviceSynchronize();
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) f();
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
static void gemm(int m, int n, int k, const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
                 __nv_bfloat16* C, int ldc, long long sC, int batch, float beta) {
  const float one = 1.f;
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &one, A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &beta,
                                C, CUDA_R_16BF, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
int main(int argc, char** argv) {
  CB(cublasCreate(&H));
  const int C = 256, NMAX = 800;
  size_t cap = (size_t)NMAX * NMAX * C;
  __nv_bfloat16 *a, *b, *c, *c2;
  cudaMalloc(&a, cap * 2); cudaMalloc(&b, cap * 2); cudaMalloc(&c, cap * 2); cudaMalloc(&c2, cap * 2);
  { std::vector<__nv_bfloat16> h(cap); for (size_t i = 0; i < cap; ++i) h[i] = __float2bfloat16((float)((i * 2654435761u) >> 20 & 255) / 255.f - 0.5f);
    cudaMemcpy(a, h.data(), cap * 2, cudaMemcpyHostToDevice); for (size_t i = 0; i < cap; ++i) h[i] = __float2bfloat16((float)((i * 40503u + 7) >> 9 & 255) / 255.f - 0.5f);
    cudaMemcpy(b, h.data(), cap * 2, cudaMemcpyHostToDevice); }
  printf("whole: n, us, TFLOP/s\n");
  for (int n : {192, 224, 248, 256, 257, 261, 264, 272, 288, 320, 384, 512, 520, 522, 528, 576, 640, 768, 783, 784}) {
    long long P = (long long)n * n;
    double t = us(n > 400 ? 8 : 30, [&] { gemm(n, n, n, a, n, P, b, n, P, c, n, P, C, 0.f); });
    printf("  %4d %9.1f %7.1f\n", n, t, 2.0 * n * n * n * C / t * 1e-6);
  }
  printf("peeled (ld n, core n0): n, n0, us, TFLOP/s of the whole, max |diff| against whole\n");
  for (auto pr : std::vector<std::pair<int, int>>{{261, 256}, {264, 256}, {272, 256}, {522, 512}, {528, 512}, {783, 768}, {784, 768}, {522, 384}, {783, 640}}) {
    int n = pr.first, n0 = pr.second, r = n - n0; long long P = (long long)n * n;
    auto f = [&] {
      gemm(n0, n0, n0, a, n, P, b, n, P, c2, n, P, C, 0.f);                                              // core
      gemm(n0, n0, r, a + (size_t)n0 * n, n, P, b + (size_t)n0 * n, n, P, c2, n, P, C, 1.f);              // k tail
      gemm(r, n, n, a + n0, n, P, b, n, P, c2 + n0, n, P, C, 0.f);                                        // row tail
      gemm(n0, r, n, a, n, P, b + n0, n, P, c2 + (size_t)n0 * n, n, P, C, 0.f);                           // column tail
    };
    double t = us(n > 400 ? 8 : 30, f);
    gemm(n, n, n, a, n, P, b, n, P, c, n, P, C, 0.f); f(); cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> h1((size_t)P * 4), h2((size_t)P * 4);
    cudaMemcpy(h1.data(), c, P * 4 * 2, cudaMemcpyDeviceToHost); cudaMemcpy(h2.data(), c2, P * 4 * 2, cudaMemcpyDeviceToHost);
    float md = 0, mx = 0; for (size_t i = 0; i < h1.size(); ++i) { float x = __bfloat162float(h1[i]), y = __bfloat162float(h2[i]); md = fmaxf(md, fabsf(x - y)); mx = fmaxf(mx, fabsf(x)); }
    printf("  %4d %4d %9.1f %7.1f   %.3g of %.3g\n", n, n0, t, 2.0 * n * n * n * C / t * 1e-6, md, mx);
  }
}

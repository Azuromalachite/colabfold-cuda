#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
  cublasHandle_t h; cublasCreate(&h);
  // 24 distinct weights (cold, as in the fold: 13 MB a block does not stay in L2)
  int shapes[3][2] = {{3072, 768}, {768, 1536}, {768, 768}};
  for (int M : {272, 1312}) for (auto& s : shapes) {
    int N = s[0], K = s[1]; const int NB = 24;
    half *W, *X, *Y; cudaMalloc(&W, (size_t)NB * N * K * 2); cudaMalloc(&X, (size_t)M * K * 2); cudaMalloc(&Y, (size_t)M * N * 2);
    cudaMemset(W, 0, (size_t)NB * N * K * 2); cudaMemset(X, 0, (size_t)M * K * 2);
    float one = 1, zero = 0; double best = 1e9;
    for (int r = 0; r < 5; ++r) {
      cudaDeviceSynchronize(); double t0 = now();
      for (int k = 0; k < 240; ++k) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W + (size_t)(k % NB) * N * K, CUDA_R_16F, N, X, CUDA_R_16F, K, &zero, Y, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize(); double dt = (now() - t0) / 240; if (dt < best) best = dt;
    }
    double gf = 2.0 * M * N * K;
    printf("M=%d  %d -> %d: %.1f us  %.0f TFLOP/s  (SOL at 293: %.1f us; bytes %.1f MB = %.1f us at 1387 GB/s)\n", M, K, N, best * 1e6, gf / best / 1e12, gf / 293e12 * 1e6,
           ((double)N * K + (double)M * K + (double)M * N) * 2 / 1e6, ((double)N * K + (double)M * K + (double)M * N) * 2 / 1387e9 * 1e6);
    cudaFree(W); cudaFree(X); cudaFree(Y);
  }
  return 0;
}

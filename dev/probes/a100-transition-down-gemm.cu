#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
int main() {
  cublasHandle_t h; cublasCreate(&h);
  int shp[4][3] = {{68121, 1280, 320}, {68121, 1792, 448}, {68121, 512, 128}, {65536, 4096, 4096}};
  for (auto& s : shp) {
    int M = s[0], K = s[1], N = s[2];
    half *W, *X, *Y; cudaMalloc(&W, (size_t)N * K * 2); cudaMalloc(&X, (size_t)M * K * 2); cudaMalloc(&Y, (size_t)M * N * 2);
    cudaMemset(W, 0, (size_t)N * K * 2); cudaMemset(X, 0, (size_t)M * K * 2);
    half one = __float2half(1.f), zero = __float2half(0.f); int st = 0; std::vector<float> t;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int r = 0; r < 12; ++r) {
      cudaEventRecord(e0);
      for (int q = 0; q < 8; ++q) st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, N, X, CUDA_R_16F, K, &zero, Y, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); t.push_back(ms / 8);
    }
    std::sort(t.begin(), t.end());
    double fl = 2.0 * M * K * N;
    printf("status %d  M %d K %d N %d: %.1f us, %.0f TFLOP/s\n", st, M, K, N, t[2] * 1000, fl / (t[2] * 1e-3) / 1e12);
    cudaFree(W); cudaFree(X); cudaFree(Y);
  }
}

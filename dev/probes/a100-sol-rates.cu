// the card's own rates: f16 tensor GEMM (cuBLAS, large), a streaming copy, a streaming read, and an empty kernel's launch
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
#include <vector>
__global__ void copyK(const uint4* a, uint4* b, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i]; }
__global__ void readK(const uint4* a, unsigned* out, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { uint4 v = a[i]; if ((v.x ^ v.y ^ v.z ^ v.w) == 0x12345u) out[0] = 1; } }
__global__ void emptyK() {}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
  cublasHandle_t h; cublasCreate(&h);
  for (int n : {4096, 8192}) {
    half *A, *B, *C; size_t e = (size_t)n * n;
    cudaMalloc(&A, e * 2); cudaMalloc(&B, e * 2); cudaMalloc(&C, e * 2); cudaMemset(A, 0, e * 2); cudaMemset(B, 0, e * 2);
    float one = 1, zero = 0;
    for (int r = 0; r < 3; ++r) {
      cudaDeviceSynchronize(); double t0 = now();
      for (int k = 0; k < 5; ++k) cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_16F, n, B, CUDA_R_16F, n, &zero, C, CUDA_R_16F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      cudaDeviceSynchronize(); double dt = (now() - t0) / 5;
      if (r == 2) printf("f16 GEMM n=%d: %.1f TFLOP/s\n", n, 2.0 * n * n * n / dt / 1e12);
    }
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
  size_t bytes = (size_t)4 << 30, n = bytes / 16; uint4 *a, *b; unsigned* o;
  cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&o, 4); cudaMemset(a, 0, bytes); cudaMemset(b, 0, bytes);
  for (int r = 0; r < 3; ++r) {
    cudaDeviceSynchronize(); double t0 = now(); copyK<<<(unsigned)((n + 255) / 256), 256>>>(a, b, n); cudaDeviceSynchronize(); double dt = now() - t0;
    if (r == 2) printf("copy kernel: %.0f GB/s read + %.0f GB/s written (%.0f GB/s moved)\n", bytes / dt / 1e9, bytes / dt / 1e9, 2 * bytes / dt / 1e9);
    t0 = now(); readK<<<(unsigned)((n + 255) / 256), 256>>>(a, o, n); cudaDeviceSynchronize(); dt = now() - t0;
    if (r == 2) printf("read kernel: %.0f GB/s\n", bytes / dt / 1e9);
    t0 = now(); cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice); cudaDeviceSynchronize(); dt = now() - t0;
    if (r == 2) printf("cudaMemcpy DtoD: %.0f GB/s moved\n", 2 * bytes / dt / 1e9);
  }
  cudaDeviceSynchronize(); double t0 = now(); for (int k = 0; k < 20000; ++k) emptyK<<<108, 128>>>(); cudaDeviceSynchronize();
  printf("empty kernel, 108 blocks, back to back: %.2f us a launch\n", (now() - t0) / 20000 * 1e6);
  return 0;
}

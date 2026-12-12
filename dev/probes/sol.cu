// Card constants for a speed-of-light bound: memory rates, tensor peaks, launch floor.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("cuda error %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
__global__ void copyK(const uint4* __restrict__ a, uint4* __restrict__ b, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void readK(const uint4* __restrict__ a, unsigned* __restrict__ out, size_t n) {
  unsigned s = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = a[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
  if (s == 0x12345678u) out[0] = s;
}
__global__ void writeK(uint4* __restrict__ b, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = make_uint4((unsigned)i, 1, 2, 3);
}
__global__ void emptyK(int* p) { if (p && threadIdx.x == 1u << 20) p[0] = 1; }
template <class F> double timeOf(F f, int reps) {
  f(); CK(cudaDeviceSynchronize());
  double best = 1e30;
  for (int r = 0; r < 5; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < reps; ++k) f();
    CK(cudaDeviceSynchronize());
    double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    if (t < best) best = t;
  }
  return best;
}
int main() {
  int dev = 0, sms = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
  printf("%s: %d SMs, L2 %d MB, shared memory %zu KB an SM\n", pr.name, sms, pr.l2CacheSize >> 20, pr.sharedMemPerMultiprocessor >> 10);
  const size_t bytes = (size_t)4 << 30, n = bytes / 16;
  uint4 *a, *b; unsigned* o; CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&o, 64));
  CK(cudaMemset(a, 1, bytes)); CK(cudaMemset(b, 2, bytes));
  for (int bps : {4, 8, 16, 32}) {
    const unsigned g = sms * bps;
    double tr = timeOf([&] { readK<<<g, 256>>>(a, o, n); }, 3), tw = timeOf([&] { writeK<<<g, 256>>>(b, n); }, 3), tc = timeOf([&] { copyK<<<g, 256>>>(a, b, n); }, 3);
    printf("memory, %2d blocks of 256 an SM: read %.0f GB/s, write %.0f GB/s, copy %.0f GB/s (read + write %.0f)\n", bps, bytes / tr / 1e9, bytes / tw / 1e9, bytes / tc / 1e9, 2 * bytes / tc / 1e9);
  }
  // an L2-resident read (16 MB)
  { const size_t m = ((size_t)16 << 20) / 16; double t = timeOf([&] { readK<<<sms * 8, 256>>>(a, o, m); }, 50); printf("L2-resident read (16 MB): %.0f GB/s (%.1f us)\n", 16.0 * (1 << 20) / t / 1e9, t * 1e6); }
  { double t = timeOf([&] { emptyK<<<sms, 128>>>(nullptr); }, 2000); printf("an empty launch: %.2f us\n", t * 1e6); }
  cublasHandle_t H; cublasCreate(&H);
  const float one = 1.f, zero = 0.f;
  for (int N : {4096, 8192}) {
    half *x = (half*)a, *y = (half*)((char*)a + ((size_t)1 << 30)), *z = (half*)b;
    CK(cudaMemset(a, 0, (size_t)2 << 30));
    double t = timeOf([&] { cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, x, CUDA_R_16F, N, y, CUDA_R_16F, N, &zero, z, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP); }, 5);
    printf("f16 GEMM %d^3: %.0f TFLOP/s\n", N, 2.0 * N * N * N / t / 1e12);
    double tb = timeOf([&] { cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, x, CUDA_R_16BF, N, y, CUDA_R_16BF, N, &zero, z, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP); }, 5);
    printf("bf16 GEMM %d^3: %.0f TFLOP/s\n", N, 2.0 * N * N * N / tb / 1e12);
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t ta = CUBLAS_OP_T; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatrixLayout_t la, lb, lc; cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, N, N, N); cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, N, N, N); cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, N, N);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref); size_t ws = (size_t)32 << 20; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t res; int got = 0;
    void* wsp; CK(cudaMalloc(&wsp, ws));
    if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS && got) {
      double t8 = timeOf([&] { cublasLtMatmul(lt, op, &one, x, la, y, lb, &zero, z, lc, z, lc, &res.algo, wsp, res.workspaceSize, 0); }, 5);
      printf("e4m3 GEMM %d^3: %.0f TFLOP/s\n", N, 2.0 * N * N * N / t8 / 1e12);
    } else printf("no FP8 algorithm\n");
  }
  return 0;
}

// Standalone self-asserting probe verifying Volta sm_70 wmma::accumulator<16,16,16,float>
// fragment lane-to-(row, col) mapping assumed by plm/esmc_flash_sm70.h.
// Build & run on sm_70: nvcc -std=c++17 -O3 -arch=sm_70 dev/probe_wmma_sm70_layout.cu -o /tmp/probe_wmma && /tmp/probe_wmma
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>

__global__ void probeAccumLayoutK(int* errors) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  using namespace nvcuda;
  __shared__ alignas(32) float tile[16][16];
  const int lane = threadIdx.x;
  for (int i = lane; i < 256; i += 32) tile[i / 16][i % 16] = (float)i;
  __syncwarp();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> f;
  wmma::load_matrix_sync(f, &tile[0][0], 16, wmma::mem_row_major);
  for (int k = 0; k < 8; ++k) {
    const int r = (lane & 1) + ((lane & 16) >> 2) + ((lane & 4) << 1) + (k & 2);
    const int c = (lane & 10) + (k & 5);
    const int expected = r * 16 + c;
    if ((int)f.x[k] != expected) {
      atomicAdd(errors, 1);
      printf("MISMATCH lane=%d k=%d got=%d expected=%d (r=%d c=%d)\n",
             lane, k, (int)f.x[k], expected, r, c);
    }
  }
#else
  (void)errors;
#endif
}

int main() {
  int dev = 0, maj = 0, minr = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    fprintf(stderr, "CUDA device query failed\n");
    return 1;
  }
  if (maj != 7 || minr != 0) {
    fprintf(stderr, "Skipping: requires sm_70 (got sm_%d%d)\n", maj, minr);
    return 0;
  }
  int* dErr = nullptr;
  if (cudaMalloc(&dErr, sizeof(int)) != cudaSuccess) return 1;
  cudaMemset(dErr, 0, sizeof(int));
  probeAccumLayoutK<<<1, 32>>>(dErr);
  if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dErr); return 1; }
  int hErr = 0;
  cudaMemcpy(&hErr, dErr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(dErr);
  if (hErr != 0) {
    fprintf(stderr, "FAIL: %d/256 accumulator elements mismatched\n", hErr);
    return 1;
  }
  printf("PASS: 256/256 sm_70 wmma::accumulator<16,16,16,float> elements matched\n");
  return 0;
}

// kb_contract.cu - the triangle contraction (the library's batched e4m3 GEMM into bf16) alone, on a fold's shapes.
#include "common.cuh"
#include "tricontract.cuh"
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, C = argc > 2 ? atoi(argv[2]) : 256, calls = 20, np = (n + 15) / 16 * 16;
  const size_t plane = (size_t)np * np;
  uint8_t *a, *b; __nv_bfloat16* p;
  CK(cudaMalloc(&a, plane * C)); CK(cudaMalloc(&b, plane * C)); CK(cudaMalloc(&p, plane * C * 2));
  CK(cudaMemset(a, 0x38, plane * C)); CK(cudaMemset(b, 0x38, plane * C));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int i = 0; i < 3; ++i) triContractTN(np, plane, C, 1.f, a, b, p, true);
  CK(cudaStreamSynchronize(STREAM));
  float best = 1e30f;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) triContractTN(np, plane, C, 1.f, a, b, p, true); CK(cudaEventRecord(e1, STREAM));
    CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
  }
  const double gflop = 2.0 * C * np * (double)np * np / 1e9;
  printf("n %d (planes %d), %d channels: %.1f us a call; %.1f GFLOP = %.1f us at 892 TFLOP/s (%.0f%% of the pipe)\n", n, np, C, best, gflop, gflop / 892e3 * 1e6, gflop / 892e3 * 1e6 / best * 100);
}

// An FP8 GEMM shape as fp8GemmTN runs it (C [m][n] f16 = A^T B, A [k][m] and B [k][n] e4m3): every cuBLASLt candidate, timed.
//   ./fp8_gemm_candidates m k [n = m] [batch = 1] [ld of k = k]   (the outer product's contraction: m = n = 261 x 32, k = alignment rows)
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("cuda error %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
int main(int argc, char** argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 8352, K = argc > 2 ? atoi(argv[2]) : 7728, N = argc > 3 ? atoi(argv[3]) : M, BATCH = argc > 4 ? atoi(argv[4]) : 1, LDK = argc > 5 ? atoi(argv[5]) : K, LDC = M;
  void *a, *b, *c, *w; const size_t ws = (size_t)256 << 20;
  CK(cudaMalloc(&a, (size_t)LDK * M * BATCH)); CK(cudaMalloc(&b, (size_t)LDK * N * BATCH)); CK(cudaMalloc(&c, (size_t)LDC * N * 2 * BATCH)); CK(cudaMalloc(&w, ws));
  CK(cudaMemset(a, 0x38, (size_t)LDK * M * BATCH)); CK(cudaMemset(b, 0x38, (size_t)LDK * N * BATCH));
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatrixLayout_t la, lb, lc; cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, M, LDK); cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, N, LDK); cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, M, N, LDC);
  { const long long sa = (long long)LDK * M, sb = (long long)LDK * N, sc = (long long)LDC * N;
    for (auto pr : {std::make_pair(la, sa), std::make_pair(lb, sb), std::make_pair(lc, sc)}) {
      cublasLtMatrixLayoutSetAttribute(pr.first, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &BATCH, sizeof(BATCH));
      cublasLtMatrixLayoutSetAttribute(pr.first, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &pr.second, sizeof(pr.second));
    } }
  const float one = 1.f, zero = 0.f;
  for (size_t lim : {(size_t)0, ws}) {
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref); cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof(lim));
    cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 32, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
    printf("m = %d, n = %d, k = %d (ld %d), batch %d, workspace <= %zu MB: %d candidates\n", M, N, K, LDK, BATCH, lim >> 20, got);
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      int id = 0, tile = 0, stages = 0; size_t sz;
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
      auto run = [&] { return cublasLtMatmul(lt, op, &one, a, la, b, lb, &zero, c, lc, c, lc, &res[i].algo, w, res[i].workspaceSize, 0); };
      if (run() != CUBLAS_STATUS_SUCCESS) continue;
      CK(cudaDeviceSynchronize());
      double best = 1e30;
      for (int r = 0; r < 5; ++r) { auto t0 = std::chrono::steady_clock::now(); run(); run(); CK(cudaDeviceSynchronize()); double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 2; if (t < best) best = t; }
      printf("  [%d] algo %d tile %d stages %d ws %zu KB: %.1f us, %.0f TFLOP/s\n", i, id, tile, stages, res[i].workspaceSize >> 10, best * 1e6, 2.0 * M * N * K * BATCH / best / 1e12);
    }
  }
  return 0;
}

// crazy idea 1b: every cuBLASLt algorithm x tile x stages for the batched bf16 contraction, timed
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
#include <string>
#define CB(x) do { auto s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { printf("cublas error %d line %d\n", (int)s_, __LINE__); exit(1); } } while (0)
int main(int argc, char** argv) {
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  const int C = 256, NMAX = 800; size_t cap = (size_t)NMAX * NMAX * C;
  __nv_bfloat16 *a, *b, *c; cudaMalloc(&a, cap * 2); cudaMalloc(&b, cap * 2); cudaMalloc(&c, cap * 2);
  cudaMemset(a, 0x3c, cap * 2); cudaMemset(b, 0x3c, cap * 2);
  for (int n : {264, 392, 528, 784}) {
    long long P = (long long)n * n;
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t tn = CUBLAS_OP_N, tt = CUBLAS_OP_T;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tn, sizeof(tn)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tt, sizeof(tt)));
    auto layout = [&](int count) { cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, n, n, n));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &P, sizeof(P))); return l; };
    cublasLtMatrixLayout_t L = layout(C);
    int ids[64], nids = 0;
    CB(cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 64, ids, &nids));
    struct R { double us; int id, tile, stages; }; std::vector<R> rs;
    const float one = 1.f, zero = 0.f;
    for (int i = 0; i < nids; ++i) {
      cublasLtMatmulAlgo_t algo; CB(cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[i], &algo));
      size_t sz = 0; int tiles[64] = {0}, stages[64] = {0}; int nt = 1, ns = 1;
      if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &sz) == CUBLAS_STATUS_SUCCESS && sz) nt = (int)(sz / sizeof(int));
      sz = 0; if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &sz) == CUBLAS_STATUS_SUCCESS && sz) ns = (int)(sz / sizeof(int));
      for (int t = 0; t < nt; ++t) for (int s = 0; s < ns; ++s) {
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tiles[t], sizeof(int));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[s], sizeof(int));
        cublasLtMatmulHeuristicResult_t chk;
        if (cublasLtMatmulAlgoCheck(lt, op, L, L, L, L, &algo, &chk) != CUBLAS_STATUS_SUCCESS || chk.workspaceSize != 0) continue;
        auto run = [&] { return cublasLtMatmul(lt, op, &one, a, L, b, L, &zero, c, L, c, L, &algo, nullptr, 0, 0); };
        if (run() != CUBLAS_STATUS_SUCCESS) continue; cudaDeviceSynchronize();
        int reps = n > 400 ? 6 : 20; auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) run(); cudaDeviceSynchronize();
        rs.push_back({std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps, ids[i], tiles[t], stages[s]});
      }
    }
    std::sort(rs.begin(), rs.end(), [](const R& x, const R& y) { return x.us < y.us; });
    printf("n %d: %zu configurations; best:\n", n, rs.size());
    for (size_t i = 0; i < rs.size() && i < 6; ++i) printf("   %8.1f us  %6.1f TFLOP/s  algo %d tile %d stages %d\n", rs[i].us, 2.0 * n * n * n * C / rs[i].us * 1e-6, rs[i].id, rs[i].tile, rs[i].stages);
  }
}

// batched triangle contraction through cuBLASLt: time every heuristic candidate
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
  int np = argc > 1 ? atoi(argv[1]) : 256, C = argc > 2 ? atoi(argv[2]) : 256, outgoing = argc > 3 ? atoi(argv[3]) : 1, m = argc > 4 ? atoi(argv[4]) : np;
  size_t cs = (size_t)np * np;
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  __nv_bfloat16 *a, *b, *p; cudaMalloc(&a, cs * C * 2); cudaMalloc(&b, cs * C * 2); cudaMalloc(&p, cs * C * 2);
  { std::vector<__nv_bfloat16> h(cs * C); for (auto& v : h) v = __float2bfloat16((rand() % 2001 - 1000) / 1000.f);
    cudaMemcpy(a, h.data(), cs * C * 2, cudaMemcpyHostToDevice); cudaMemcpy(b, h.data(), cs * C * 2, cudaMemcpyHostToDevice); }
  cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayout_t l; cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, m, m, np);
  int batch = C; long long stride = (long long)cs;
  cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
  cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t res[64]; int got = 0;
  cublasLtMatmulAlgoGetHeuristic(lt, op, l, l, l, l, pref, 64, res, &got);
  float one = 1, zero = 0;
  printf("np %d (m %d) C %d %s: %d candidates; bound at 293 TFLOP/s %.1f us\n", np, m, C, outgoing ? "outgoing" : "incoming", got, 2.0 * m * m * m * C / 293e12 * 1e6);
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
    int tile = 0, splitk = 0, stages = 0, id = 0; size_t sz;
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
    double best = 1e9; bool ok = true;
    for (int r = 0; r < 4 && ok; ++r) {
      cudaDeviceSynchronize(); double t0 = now();
      for (int k = 0; k < 10; ++k) ok = ok && cublasLtMatmul(lt, op, &one, a, l, b, l, &zero, p, l, p, l, &res[i].algo, nullptr, 0, 0) == CUBLAS_STATUS_SUCCESS;
      cudaDeviceSynchronize(); double dt = (now() - t0) / 10; if (dt < best) best = dt;
    }
    printf("  #%2d algo %2d tile %2d stages %2d splitk %d ws %zu: %s %.1f us\n", i, id, tile, stages, splitk, res[i].workspaceSize, ok ? "" : "FAILED", best * 1e6);
  }
  return 0;
}

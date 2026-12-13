// kb_contract16.cu - the 16-bit triangle contraction (the library's batched bf16 GEMM, bf16 out, f32 accumulation: what
// tricontract.cuh's triContractBf16 calls) alone on a fold's shapes: us a call as the fold runs it, then every candidate
// of cuBLASLt's own list for the shape (tile, stages, us, % of the f16 pipe).
//   nvcc -O1 -std=c++17 -arch=sm_120 -Icpp -Icpp/af3/src -Iaf3/src -o kb_contract16 dev/probes/kb_contract16.cu -lcublas -lcublasLt
//   ./kb_contract16 [tokens 522] [channels 384] [np multiple 8]
#include "common.cuh"
#include "tricontract.cuh"
#include <random>
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 522, C = argc > 2 ? atoi(argv[2]) : 384, mult = argc > 3 ? atoi(argv[3]) : 8;
  const int np = (n + mult - 1) / mult * mult, calls = 10;
  const size_t plane = (size_t)np * np;
  using B16 = __nv_bfloat16;
  std::mt19937 rng(1);
  std::vector<B16> h(plane * C); B16 *a, *b, *p;
  CK(cudaMalloc(&a, plane * C * 2)); CK(cudaMalloc(&b, plane * C * 2)); CK(cudaMalloc(&p, plane * C * 2));
  for (auto& v : h) v = __float2bfloat16(((int)(rng() % 2001) - 1000) / 500.f); CK(cudaMemcpy(a, h.data(), plane * C * 2, cudaMemcpyHostToDevice));
  for (auto& v : h) v = __float2bfloat16(((int)(rng() % 2001) - 1000) / 500.f); CK(cudaMemcpy(b, h.data(), plane * C * 2, cudaMemcpyHostToDevice));
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto timeIt = [&](auto&& f) {
    f(); CK(cudaStreamSynchronize(STREAM)); float best = 1e30f;
    for (int rep = 0; rep < 4; ++rep) {
      CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) f(); CK(cudaEventRecord(e1, STREAM));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
    }
    return best;
  };
  auto sum = [&] { CK(cudaMemcpy(h.data(), p, plane * C * 2, cudaMemcpyDeviceToHost)); uint64_t x = 1469598103934665603ull; for (size_t i = 0; i < h.size(); i += 7) { x ^= *reinterpret_cast<uint16_t*>(&h[i]); x *= 1099511628211ull; } return (unsigned long long)x; };
  const double gflop = 2.0 * C * (double)n * n * n / 1e9, pipe = gflop / 446e3 * 1e6, mb = 3.0 * C * (double)n * n * 2 / 1e6;
  printf("n %d (planes %d), %d channels: %.0f GFLOP = %.0f us at the f16 pipe; %.0f MB = %.0f us at DRAM rate\n", n, np, C, gflop, pipe, mb, mb / 1536e3 * 1e6);
  for (int og = 1; og >= 0; --og) {
    float t = timeIt([&] { triContractBf16(og, np, plane, C, 1.f, a, b, p); });
    printf("as the fold runs it, %s: %.1f us (%.0f%% of the pipe) %016llx\n", og ? "outgoing" : "incoming", t, pipe / t * 100, sum());
  }
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  for (int og = 1; og >= 0; --og) {
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = og ? CUBLAS_OP_T : CUBLAS_OP_N, tb = og ? CUBLAS_OP_N : CUBLAS_OP_T;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, np, np, np));
    int batch = C; long long stride = (long long)plane;
    CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0; CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[64]; int got = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(lt, op, l, l, l, l, pref, 64, res, &got));
    const float alpha = 1.f, zero = 0.f;
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      int tile = 0, stages = 0, splitk = 1, id = 0; size_t sz;
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
      float t = timeIt([&] { CB(cublasLtMatmul(lt, op, &alpha, og ? b : a, l, og ? a : b, l, &zero, p, l, p, l, &res[i].algo, nullptr, 0, STREAM)); });
      printf("  %s candidate %2d: algo %d tile %2d stages %2d splitk %d: %.1f us (%.0f%%) %016llx\n", og ? "out" : "in ", i, id, tile, stages, splitk, t, pipe / t * 100, sum());
    }
  }
}

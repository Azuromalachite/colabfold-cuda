// Every cuBLASLt algorithm x tile x stages x split-K x swizzle for the diffusion transformer's three f16 GEMMs at 5 samples
// (1,312 rows: 768 -> 3,072, 768 -> 768, 1,536 -> 768), timed as the fold runs them: weights cold (8 copies behind a 64 MB
// fill). Answers whether cuBLASLt has anything faster than what tunedLinear's heuristic candidates find.
//   nvcc -O3 -arch=sm_80 -o /tmp/dge dev/probes/a100-diffusion-gemm-enumerate.cu -lcublasLt && /tmp/dge [rows]
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
#define CB(x) do { auto s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { printf("cublas error %d line %d\n", (int)s_, __LINE__); exit(1); } } while (0)
int main(int argc, char** argv) {
  const int rows = argc > 1 ? atoi(argv[1]) : 1312;
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  const size_t WS = (size_t)32 << 20, FLUSH = (size_t)64 << 20; const int COPIES = 8;
  void* ws; cudaMalloc(&ws, WS);
  char* flush; cudaMalloc(&flush, FLUSH);
  struct Shape { int in, out; };
  for (Shape sh : {Shape{768, 3072}, Shape{768, 768}, Shape{1536, 768}}) {
    const size_t wElems = (size_t)sh.in * sh.out;
    half *W, *X, *Y; cudaMalloc(&W, wElems * 2 * COPIES); cudaMalloc(&X, (size_t)rows * sh.in * 2); cudaMalloc(&Y, (size_t)rows * sh.out * 2);
    cudaMemset(W, 0x2c, wElems * 2 * COPIES); cudaMemset(X, 0x2c, (size_t)rows * sh.in * 2);
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtMatrixLayout_t a, b, c;
    CB(cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, sh.out, sh.in, sh.out));
    CB(cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, sh.in, rows, sh.in));
    CB(cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, sh.out, rows, sh.out));
    int ids[64], nids = 0;
    CB(cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 64, ids, &nids));
    struct R { double us; int id, tile, stages, split, swz; size_t ws; }; std::vector<R> rs;
    const float one = 1.f, zero = 0.f;
    auto timeIt = [&](cublasLtMatmulAlgo_t& algo) -> double {
      double best = 1e30;
      for (int rep = 0; rep < 3; ++rep) {
        cudaMemsetAsync(flush, rep, FLUSH, 0); cudaDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < COPIES; ++k)
          if (cublasLtMatmul(lt, op, &one, W + k * wElems, a, X, b, &zero, Y, c, Y, c, &algo, ws, WS, 0) != CUBLAS_STATUS_SUCCESS) return 1e30;
        cudaDeviceSynchronize();
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / COPIES);
      }
      return best;
    };
    for (int i = 0; i < nids; ++i) {
      cublasLtMatmulAlgo_t algo; CB(cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, ids[i], &algo));
      size_t sz = 0; int tiles[128] = {0}, stages[128] = {0}; int nt = 1, ns = 1, splitCap = 0, swzMax = 0;
      if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &sz) == CUBLAS_STATUS_SUCCESS && sz) nt = (int)(sz / sizeof(int));
      sz = 0; if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &sz) == CUBLAS_STATUS_SUCCESS && sz) ns = (int)(sz / sizeof(int));
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitCap, sizeof(int), &sz);
      cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swzMax, sizeof(int), &sz);
      for (int t = 0; t < nt; ++t) for (int s = 0; s < ns; ++s)
        for (int split : {1, 2, 3, 4, 6}) for (int swz = 0; swz <= (swzMax ? 1 : 0); ++swz) {
          if (split > 1 && !splitCap) continue;
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tiles[t], sizeof(int));
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[s], sizeof(int));
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(int));
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(int));
          cublasLtMatmulHeuristicResult_t chk;
          if (cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &algo, &chk) != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > WS) continue;
          double us = timeIt(algo);
          if (us < 1e29) rs.push_back({us, ids[i], tiles[t], stages[s], split, swz, chk.workspaceSize});
        }
    }
    std::sort(rs.begin(), rs.end(), [](const R& x, const R& y) { return x.us < y.us; });
    // the heuristic's own first pick, for reference
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &WS, sizeof(WS)));
    cublasLtMatmulHeuristicResult_t hr; int got = 0;
    double hus = 0; if (cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, &hr, &got) == CUBLAS_STATUS_SUCCESS && got) hus = timeIt(hr.algo);
    double gf = 2.0 * rows * sh.in * sh.out * 1e-9;
    printf("%d x %d -> %d (%.2f GFLOP): %zu configurations, heuristic %.2f us; best:\n", rows, sh.in, sh.out, gf, rs.size(), hus);
    for (size_t i = 0; i < rs.size() && i < 8; ++i)
      printf("   %7.2f us %6.1f TFLOP/s  algo %d tile %d stages %d split %d swz %d ws %zu\n", rs[i].us, gf / rs[i].us * 1e3,
             rs[i].id, rs[i].tile, rs[i].stages, rs[i].split, rs[i].swz, rs[i].ws);
    cudaFree(W); cudaFree(X); cudaFree(Y);
  }
}

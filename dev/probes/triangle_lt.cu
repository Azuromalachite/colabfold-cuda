// Sweep AF3's BF16 TN plans without building the model. See dev/astra/TECHNIQUES.md.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#define CHECK(call) do { int rc = (call); if (rc) { \
  fprintf(stderr, "%s failed with status %d at line %d\n", #call, rc, __LINE__); exit(1); \
} } while (0)

using BF = __nv_bfloat16;
constexpr int channels = 128;

__global__ void fillPlanes(BF* a, BF* b, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned x = unsigned(i) * 2654435761u;
  x ^= x >> 13;
  x *= 1274126177u;
  a[i] = float(int(x & 65535) - 32768) / 65536.f;
  b[i] = float(int(x >> 16) - 32768) / 65536.f;
}

__global__ void compare(const uint4* ref, const uint4* out, size_t count, unsigned* first) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  uint4 a = ref[i], b = out[i];
  if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicMin(first, i);
}

static cublasLtMatrixLayout_t layout(int n, int ld) {
  cublasLtMatrixLayout_t l;
  CHECK(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, n, n, ld));
  long long stride = 1LL * ld * n;
  CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &channels, sizeof(channels)));
  CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
  return l;
}

int main(int argc, char** argv) {
  int n, ld;
  char extra;
  if ((argc != 3 && argc != 4) || sscanf(argv[1], "%4d%c", &n, &extra) != 1 ||
      sscanf(argv[2], "%4d%c", &ld, &extra) != 1 || n < 128 || n > ld || ld > 4096 ||
      n % 16 || ld % 16 || (argc == 4 && std::string(argv[3]) != "--constant")) {
    fprintf(stderr, "usage: triangle_lt N LD [--constant] (128 <= N <= LD <= 4096, multiples of 16)\n");
    return 2;
  }
  cublasHandle_t h;
  cublasLtHandle_t lt;
  CHECK(cublasCreate(&h));
  CHECK(cublasLtCreate(&lt));
  BF *a, *b, *ref, *out;
  unsigned* first;
  size_t inputs = size_t(n) * ld * channels, outputs = size_t(n) * n * channels;
  for (auto p : {&a, &b}) CHECK(cudaMalloc(p, inputs * sizeof(BF)));
  for (auto p : {&ref, &out}) CHECK(cudaMalloc(p, outputs * sizeof(BF)));
  CHECK(cudaMalloc(&first, sizeof(unsigned)));
  if (argc == 4) {
    CHECK(cudaMemset(a, 0x3c, inputs * sizeof(BF)));
    CHECK(cudaMemset(b, 0x3d, inputs * sizeof(BF)));
  } else {
    fillPlanes<<<(inputs + 255) / 256, 256>>>(a, b, inputs);
    CHECK(cudaGetLastError());
  }

  cublasLtMatmulDesc_t op;
  CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  auto in = layout(n, ld), dst = layout(n, n);
  cublasLtMatmulPreference_t pref;
  CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t plans[16];
  int got = 0;
  auto status = cublasLtMatmulAlgoGetHeuristic(lt, op, in, in, dst, dst, pref, 16, plans, &got);
  if (status == CUBLAS_STATUS_NOT_SUPPORTED) got = 0;
  else CHECK(status);

  const float alpha = 0.034f, zero = 0;
  auto run = [&](int id, BF* y) {
    if (id < 0) {
      CHECK(cublasGemmStridedBatchedEx(h, ta, tb, n, n, n, &alpha, b, CUDA_R_16BF, ld, ld * n,
          a, CUDA_R_16BF, ld, ld * n, &zero, y, CUDA_R_16BF, n, n * n, channels,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
      CHECK(cublasLtMatmul(lt, op, &alpha, b, in, a, in, &zero, y, dst, y, dst, &plans[id].algo, nullptr, 0, nullptr));
    }
  };
  run(-1, ref);
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  int loops = n <= 1024 ? 12 : n <= 2048 ? 4 : 1;
  printf("N=%d LD=%d inputs=%s candidates=%d loops=%d\n", n, ld, argc == 4 ? "constant" : "varying", got, loops);
  std::set<unsigned> seen;
  int failures = 0;
  for (int i = 0; i < got; ++i) {
    const auto& p = plans[i];
    if (p.state != CUBLAS_STATUS_SUCCESS || p.workspaceSize != 0) continue;
    unsigned tile, split;
    size_t sz;
    if (cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) ||
        cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &sz) ||
        split > 1 || !seen.insert(tile).second) continue;
    CHECK(cudaMemset(out, 0xff, outputs * sizeof(BF)));
    run(i, out);
    CHECK(cudaMemset(first, 0xff, sizeof(unsigned)));
    size_t chunks = outputs / 8;
    compare<<<(chunks + 255) / 256, 256>>>((uint4*)ref, (uint4*)out, chunks, first);
    CHECK(cudaGetLastError());
    unsigned bad;
    CHECK(cudaMemcpy(&bad, first, sizeof(bad), cudaMemcpyDeviceToHost));
    if (bad != ~0u) {
      fprintf(stderr, "tile %u mismatch in 16-byte block %u\n", tile, bad);
      ++failures;
      continue;
    }
    std::vector<float> times[2];
    for (int arm : {0, 1, 1, 0, 1, 0, 0, 1}) {
      int id = arm ? i : -1;
      run(id, out);
      CHECK(cudaEventRecord(start));
      for (int r = 0; r < loops; ++r) run(id, out);
      CHECK(cudaEventRecord(stop));
      CHECK(cudaEventSynchronize(stop));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, start, stop));
      times[arm].push_back(ms * 1000 / loops);
    }
    auto median = [](std::vector<float>& t) { std::sort(t.begin(), t.end()); return (t[1] + t[2]) / 2; };
    float ex = median(times[0]), candidate = median(times[1]);
    printf("tile=%u rank=%d exact Ex_us=%.2f Lt_us=%.2f ratio=%.4f\n", tile, i, ex, candidate, ex / candidate);
    fflush(stdout);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cublasLtMatmulPreferenceDestroy(pref));
  CHECK(cublasLtMatrixLayoutDestroy(in));
  CHECK(cublasLtMatrixLayoutDestroy(dst));
  CHECK(cublasLtMatmulDescDestroy(op));
  CHECK(cublasLtDestroy(lt));
  CHECK(cublasDestroy(h));
  CHECK(cudaFree(first));
  for (auto p : {a, b, ref, out}) CHECK(cudaFree(p));
  return failures ? 1 : seen.empty() ? 3 : 0;
}

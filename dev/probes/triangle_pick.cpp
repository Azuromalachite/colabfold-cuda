// Linux-only benchmark helper for triangle_pick.py. Select from the library's
// own zero-workspace plans on the first eager call, before CUDA graph capture.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void require(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "triangle_pick: %s\n", message);
    std::_Exit(2);
  }
}
template <class T>
T attr(cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t key) {
  T value{};
  size_t bytes = 0;
  require(cublasLtMatrixLayoutGetAttribute(layout, key, &value, sizeof(value), &bytes) == CUBLAS_STATUS_SUCCESS,
          "cannot query layout");
  return value;
}
int config(const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t key) {
  int value = 0;
  size_t bytes = 0;
  require(cublasLtMatmulAlgoConfigGetAttribute(algo, key, &value, sizeof(value), &bytes) == CUBLAS_STATUS_SUCCESS,
          "cannot query plan");
  return value;
}
}  // namespace

extern "C" cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t op, const void* alpha,
    const void* a, cublasLtMatrixLayout_t A, const void* b, cublasLtMatrixLayout_t B, const void* beta,
    const void* c, cublasLtMatrixLayout_t C, void* d, cublasLtMatrixLayout_t D,
    const cublasLtMatmulAlgo_t* algo, void* work, size_t bytes, cudaStream_t stream) {
  static auto call = reinterpret_cast<decltype(&cublasLtMatmul)>(dlsym(RTLD_NEXT, "cublasLtMatmul"));
  require(call != nullptr, "missing cuBLASLt");
  auto run = [&](const cublasLtMatmulAlgo_t* plan) {
    return call(handle, op, alpha, a, A, b, B, beta, c, C, d, D, plan, work, bytes, stream);
  };
  // One model, one shape and one mode per worker. ASTRA retains plan
  // descriptors for the life of the server. The BF16 path shares an
  // input descriptor. FP8 creates two descriptors for equal shapes.
  static thread_local cublasLtMatmulDesc_t selected = nullptr;
  static thread_local cublasLtMatmulAlgo_t plan;
  if (selected && selected == op) return run(&plan);
  if (!algo || !A || !B || !D || C != D || bytes) return run(algo);
  static const bool fp8 = [] {
    const char* kind = std::getenv("ASTRA_TRI_INPUT");
    require(kind && (!std::strcmp(kind, "FP8") || !std::strcmp(kind, "BF16")), "unknown input type");
    return !std::strcmp(kind, "FP8");
  }();
  const auto type = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
  if ((!fp8 && A != B) ||
      attr<int>(A, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) != 128 ||
      attr<int>(B, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) != 128 ||
      attr<int>(D, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT) != 128 ||
      attr<cudaDataType>(A, CUBLASLT_MATRIX_LAYOUT_TYPE) != type ||
      attr<cudaDataType>(B, CUBLASLT_MATRIX_LAYOUT_TYPE) != type ||
      attr<cudaDataType>(D, CUBLASLT_MATRIX_LAYOUT_TYPE) != CUDA_R_16BF) return run(algo);
  const auto n = attr<uint64_t>(A, CUBLASLT_MATRIX_LAYOUT_ROWS);
  if (n != attr<uint64_t>(A, CUBLASLT_MATRIX_LAYOUT_COLS) ||
      n != attr<uint64_t>(B, CUBLASLT_MATRIX_LAYOUT_ROWS) ||
      n != attr<uint64_t>(B, CUBLASLT_MATRIX_LAYOUT_COLS) ||
      attr<int64_t>(A, CUBLASLT_MATRIX_LAYOUT_LD) != attr<int64_t>(B, CUBLASLT_MATRIX_LAYOUT_LD) ||
      n != attr<uint64_t>(D, CUBLASLT_MATRIX_LAYOUT_ROWS) ||
      n != attr<uint64_t>(D, CUBLASLT_MATRIX_LAYOUT_COLS)) return run(algo);
  require(!selected, "multiple matching descriptors");
  cudaStreamCaptureStatus status;
  require(cudaStreamIsCapturing(stream, &status) == cudaSuccess && status == cudaStreamCaptureStatusNone,
          "first matching call was already captured");
  const char* target = std::getenv("ASTRA_TRI_TILE");
  require(target != nullptr, "missing tile argument");
  const int want = std::atoi(target);
  plan = *algo;
  if (want) {
    cublasLtMatmulPreference_t pref;
    require(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS, "preference creation failed");
    size_t zero = 0;
    require(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &zero,
                                                 sizeof(zero)) == CUBLAS_STATUS_SUCCESS, "workspace setting failed");
    cublasLtMatmulHeuristicResult_t candidates[16];
    int count = 0;
    auto rc = cublasLtMatmulAlgoGetHeuristic(handle, op, A, B, C, D, pref, 16, candidates, &count);
    cublasLtMatmulPreferenceDestroy(pref);
    require(rc == CUBLAS_STATUS_SUCCESS, "heuristic lookup failed");
    bool found = false;
    for (int i = 0; i < count; ++i) {
      auto& entry = candidates[i];
      if (entry.state != CUBLAS_STATUS_SUCCESS || entry.workspaceSize ||
          config(&entry.algo, CUBLASLT_ALGO_CONFIG_TILE_ID) != want ||
          config(&entry.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) > 1) continue;
      plan = entry.algo;
      found = true;
      break;
    }
    require(found, "requested unsplit tile unavailable");
  }
  selected = op;
  const auto ld = attr<int64_t>(A, CUBLASLT_MATRIX_LAYOUT_LD);
  std::fprintf(stderr, "triangle_pick width=%llu pitch=%lld tile=%d\n", (unsigned long long)n,
               (long long)ld, config(&plan, CUBLASLT_ALGO_CONFIG_TILE_ID));
  return run(&plan);
}

// Build via opmout90.sh. A chunk at the end of the pair tests the output
// offset and the guard rows. Compare both bias orders before collecting times.
#include "setup.cuh"
#include <cublas_v2.h>
#include <opmout90.cuh>
template <class T>
__device__ float toF(T x) {
  return float(x);
}
template <class T>
__device__ T fromF(float x) {
  return T(x);
}
#include "control.cuh"
void checkBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cuBLAS error %d\n", int(status));
    exit(2);
  }
}
#ifdef CHECK_CHUNKS
#include <cublasLt.h>
#include "reverse.cuh"
#define CB(expr) checkBlas(expr)
template <typename T>
T* scratch(const char*, size_t n) {
  if (n > (size_t(32) << 20)) exit(2);
  static T* ptr = alloc<T>(size_t(32) << 20);
  return ptr;
}
#include "fp8.cuh"
#endif
int main(int argc, char** argv) {
#ifdef CHECK_CHUNKS
  if (argc != 3 || (strcmp(argv[2], "8") && strcmp(argv[2], "16"))) return 2;
#else
  if (argc != 2) return 2;
#endif
  char* end;
  long length = strtol(argv[1], &end, 10);
  if (*end || length < 64 || length > 1400) return 2;
#ifdef CHECK_CHUNKS
  int n = length, S = 1024;
  bool eight = atoi(argv[2]) == 8;
  cublasHandle_t h;
  checkBlas(cublasCreate(&h));
  CK(cudaStreamCreate(&STREAM));
  checkBlas(cublasSetStream(h, STREAM));
  __nv_fp8_e4m3 *A = nullptr, *B = nullptr;
  if (eight) {
    A = alloc<__nv_fp8_e4m3>(n * 32 * S, 2.8);
    B = alloc<__nv_fp8_e4m3>(n * 32 * S, 2.8);
  }
  auto L = alloc<half>(n * 32 * S, .7), R = alloc<half>(n * 32 * S, .7), P = alloc<half>(131072 * 1024),
       W = alloc<half>(1024 * 128, .05);
  auto bias = alloc<float>(128, .1), norm = alloc<float>(n * n, 32, 32);
  size_t size = size_t(n) * n * 128;
  auto init = alloc<__nv_bfloat16>(size, .2), ref = alloc<__nv_bfloat16>(size), test = alloc<__nv_bfloat16>(size);
  const float down = 1.f / 32.f, zero = 0;
  auto run = [&](int limit, bool rev, __nv_bfloat16* dst) {
    int step = abs(limit) / n;
    // Negative limits balance chunks across the same number of calls.
    if (limit < 0) {
      int groups = (n + step - 1) / step;
      int avg = (n + groups - 1) / groups;
      step = std::min(step, (avg + 7) & ~7);
    }
    for (int i = 0; i < n; i += step) {
      int bi = std::min(n - i, step);
      if (eight)
        fp8GemmTN(n * 32, bi * 32, S, down / 16, A, S, 0, B + i * 32 * S, S, 0, P, n * 32, 0, 1, CUDA_R_16F);
      else
        checkBlas(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, n * 32, bi * 32, S, &down, R, CUDA_R_16F, n * 32,
                               L + i * 32, CUDA_R_16F, n * 32, &zero, P, CUDA_R_16F, n * 32, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (rev)
        rev90::run(P, W, bias, norm, (float*)dst, i, bi, n, 32, false);
      else
        opmOut90::run(P, W, bias, norm, (float*)dst, i, bi, n, 32, false);
    }
  };
  CK(cudaMemcpyAsync(ref, init, size * 2, cudaMemcpyDeviceToDevice, STREAM));
  run(65536, false, ref);
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  struct V {
    int limit;
    bool rev;
    std::vector<float> t;
  };
  std::vector<V> suite;
  for (int lim : {65536, 16384, 32768, 131072, -131072, -65536, 98304, -98304})
    for (bool rev : {false, true}) {
      CK(cudaMemcpyAsync(test, init, size * 2, cudaMemcpyDeviceToDevice, STREAM));
      run(lim, rev, test);
      CK(cudaStreamSynchronize(STREAM));
      auto changed = diff(test, ref, size * 2);
      if (changed) {
        printf("n=%d lim=%d rev=%d diff=%zu\n", n, lim, int(rev), changed);
        return 1;
      }
      suite.push_back({lim, rev, {}});
    }
  for (int i = 0; i < 50; i++)
    for (size_t j = 0; j < suite.size(); j++) {
      auto& v = suite[(i % 2) ? suite.size() - 1 - j : j];
      CK(cudaEventRecord(a, STREAM));
      run(v.limit, v.rev, test);
      CK(cudaEventRecord(b, STREAM));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (i >= 20) v.t.push_back(ms * 1000);
    }
  for (auto& v : suite) {
    std::sort(v.t.begin(), v.t.end());
    printf("bits=%s n=%d lim=%d rev=%d %.1f us %.3fx\n", argv[2], n, v.limit, int(v.rev), v.t[15],
           suite[0].t[15] / v.t[15]);
  }
#else
#ifdef CHECK_WIDE
  constexpr int channels = 384;
#else
  constexpr int channels = 128;
#endif
  const int n = length, bi = std::min(n, 65536 / n), i0 = n - bi, rows = bi * n;
  const size_t size = size_t(n) * n * channels;
  using bf = __nv_bfloat16;
  cublasHandle_t h;
  checkBlas(cublasCreate(&h));
  CK(cudaStreamCreate(&STREAM));
  checkBlas(cublasSetStream(h, STREAM));
  auto P = alloc<half>(rows * 1024, 1), Pp = alloc<half>(rows * 1024), W = alloc<half>(channels * 1024, .05);
  auto x = alloc<float>(rows * channels), bias = alloc<float>(channels, .1), norm = alloc<float>(n * n, 32, 32);
  auto base = alloc<bf>(size, .15);
  bf* pair[] = {alloc<bf>(size), alloc<bf>(size)};
  const float one = 1, zero = 0;
  auto run = [&](int arm, bool after, float up) {
    auto out = reinterpret_cast<float*>(pair[arm]);
    if (arm) {
      opmOut90::run<channels / 128>(P, W, bias, norm, out, i0, bi, n, up, after);
      return;
    }
    opmPermuteHK<<<(rows * 128 + 255) / 256, 256, 0, STREAM>>>(P, Pp, bi, n, 32);
    checkBlas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, channels, rows, 1024, &one, W, CUDA_R_16F, 1024, Pp, CUDA_R_16F,
                           1024, &zero, x, CUDA_R_32F, channels, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (up != 1) scaleK<<<(rows * (channels / 4) + 255) / 256, 256, 0, STREAM>>>(x, up, rows * channels);
    opmAddK<bf><<<(rows * (channels / 4) + 255) / 256, 256, 0, STREAM>>>(out, x, bias, norm, i0, bi, n, channels, after);
  };
  for (bool after : {false, true})
    for (float up : {1.f, 32.f}) {
      for (int arm : {0, 1}) {
        CK(cudaMemcpyAsync(pair[arm], base, size * 2, cudaMemcpyDeviceToDevice, STREAM));
        run(arm, after, up);
      }
      CK(cudaStreamSynchronize(STREAM));
      size_t changed = diff(pair[0], pair[1], size * 2);
      if (changed) {
        fprintf(stderr, "n=%d after=%d up=%.0f changed=%zu bytes\n", n, int(after), up, changed);
        return 1;
      }
    }
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> t[2];
  for (int i = 0; i < 100; i++)
    for (int j : {0, 1}) {
      int arm = (i & 1) ^ j;
      CK(cudaEventRecord(a, STREAM));
      for (int k = 0; k < 4; k++) run(arm, false, 32);
      CK(cudaEventRecord(b, STREAM));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (i >= 40) t[arm].push_back(ms * 250);
    }
  for (auto& v : t) std::sort(v.begin(), v.end());
  printf("C=%d n=%d rows=%d matched=4 old=%.2f new=%.2f us %.3fx useful=%.1f TF/s\n", channels, n, rows, t[0][30], t[1][30],
         t[0][30] / t[1][30], 2. * rows * 1024 * channels / t[1][30] / 1e6);
#endif
  checkBlas(cublasDestroy(h));
}

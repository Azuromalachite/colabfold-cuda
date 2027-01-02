// Standalone raw-tensor parity + negative-contract harness for dtf16_12 wide-192 tiles
// (96x192 ST=2 2-CTA and 128x192 ST=2 1-CTA) vs cublasGemmEx(CUBLAS_COMPUTE_32F).
// Build & run (sm_120a, 170 or 188 SMs):
//   nvcc -std=c++17 -O3 -arch=sm_120a -DLF_DT_F16_WIDE192_SM12=1 -Iaf3/src af3/test_dtf16_wide192.cu af3/src/dtf16_12_tu.cu -lcublas -o /tmp/test_dtf16_wide192
//   /tmp/test_dtf16_wide192
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include "dtf16_12.h"

#include <cstdint>
#include <limits>

#if !LF_DT_F16_SM12 || !LF_DT_F16_WIDE192_SM12
#error "Build both sources with LF_DT_F16_SM12=1 and LF_DT_F16_WIDE192_SM12=1"
#endif

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define GPU(x) REQUIRE((x) == cudaSuccess)

static bool closeEnough(float a, float b) {
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  const float d = fabsf(a - b);
  return d <= 0.032f && d <= 0.002f * fmaxf(fabsf(a), 1.f);
}

int main() {
  using namespace dtf16_12;
  constexpr int N = 1536, K = 768, ldy = 3072;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  REQUIRE(!closeEnough(nan, 0.f) && !closeEnough(0.f, nan));
  // With no override only the 5090 takes the new default. The explicit
  // comparison above exercises both card sizes and all shape boundaries.
  for (int sms : {170, 188}) {
    if (sms == 188 && wide192Auto) {
      REQUIRE(wide192Tile(4000, N, K, ldy, sms) == 0);
      continue;
    }
    const int lo = sms == 170 ? 3585 : 3969;
    const int mid = sms == 170 ? 4032 : 4512;
    const int hi = sms == 170 ? 5376 : 6016;
    REQUIRE(wide192Tile(lo - 1, N, K, ldy, sms) == 0);
    REQUIRE(wide192Tile(lo, N, K, ldy, sms) == 96);
    REQUIRE(wide192Tile(mid, N, K, ldy, sms) == 96);
    REQUIRE(wide192Tile(mid + 1, N, K, ldy, sms) == 128);
    REQUIRE(wide192Tile(hi, N, K, ldy, sms) == 128);
    REQUIRE(wide192Tile(hi + 1, N, K, ldy, sms) == 0);
  }
  REQUIRE(!wide192Tile(4000, N, K, ldy, 169));
  REQUIRE(!wide192Tile(4000, N, K, N, 170));
  REQUIRE(!wide192Tile(4000, 2304, K, ldy, 170));
  int dev, sms;
  GPU(cudaGetDevice(&dev));
  GPU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  if (wide192Auto && sms == 188) {
    REQUIRE(ready() && !wide192Ready());
    std::puts("SKIP: 188-SM stock dispatch confirmed. Define LF_DT_F16_WIDE192_SM12=1 to exercise the wide tiles.");
    return 77;
  }
  if (sms != 170 && sms != 188) {
    std::fprintf(stderr, "SKIP: need a 170 or 188 SM Blackwell GPU, found %d SMs\n", sms);
    return 77;
  }
  REQUIRE(ready() && wide192Ready());
  cublasHandle_t H;
  REQUIRE(cublasCreate(&H) == CUBLAS_STATUS_SUCCESS);
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.f, 0.5f);
  const int lo = sms == 170 ? 3585 : 3969;
  const int mid = sms == 170 ? 4032 : 4512;
  const int hi = sms == 170 ? 5376 : 6016;
  struct Case { int M, tile; float alpha; };
  const Case cases[] = {{lo, 96, 1.f}, {4000, 96, 1.f}, {4001, 96, 2.f}, {mid, 96, 1.f},
                        {mid + 1, 128, 1.f}, {5000, 128, 1.f}, {5003, 128, .5f}, {hi, 128, 1.f}};
  for (const auto c : cases) {
    const int M = c.M;
    std::vector<half> x((size_t)M * K), w((size_t)K * ldy);
    for (auto& v : x) v = __float2half(dist(rng));
    for (auto& v : w) v = __float2half(dist(rng));
    const size_t bytes = (size_t)M * ldy * sizeof(half);
    half *X, *W, *Wt, *A, *B;
    GPU(cudaMalloc(&X, x.size() * sizeof(half)));
    GPU(cudaMalloc(&W, w.size() * sizeof(half)));
    GPU(cudaMalloc(&Wt, N * K * sizeof(half)));
    GPU(cudaMalloc(&A, bytes));
    GPU(cudaMalloc(&B, bytes));
    GPU(cudaMemcpy(X, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(W, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice));
    packWeightSlice(W, Wt, K, N, ldy, 0, nullptr);
    GPU(cudaGetLastError());
    // An unwritten output stays NaN. Padding (the adjacent V+gate) must not change.
    GPU(cudaMemset(A, 0xff, bytes));
    GPU(cudaMemset(B, 0xff, bytes));
    REQUIRE(!launchWide192(X + 1, Wt, B, M, N, K, ldy, c.alpha, nullptr));
    REQUIRE(!launchWide192(X, Wt, B, M, N, K, N - 1, c.alpha, nullptr));
    REQUIRE(!launchWide192(X, Wt, B, M, N, K - 1, ldy, c.alpha, nullptr));
    REQUIRE(!launchWide192(X, Wt, X, M, N, K, ldy, c.alpha, nullptr));
    const float zero = 0.f;
    REQUIRE(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &c.alpha,
                         W, CUDA_R_16F, ldy, X, CUDA_R_16F, K, &zero,
                         A, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
    const int tile = launchWide192(X, Wt, B, M, N, K, ldy, c.alpha, nullptr);
    REQUIRE(tile == c.tile);
    GPU(cudaGetLastError());
    GPU(cudaDeviceSynchronize());
    std::vector<half> a((size_t)M * ldy), b(a.size());
    GPU(cudaMemcpy(a.data(), A, bytes, cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(b.data(), B, bytes, cudaMemcpyDeviceToHost));
    size_t bits = 0, errors = 0, padding = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (i % ldy < N) {
        bits += std::memcmp(&a[i], &b[i], sizeof(half)) != 0;
        errors += !closeEnough(__half2float(a[i]), __half2float(b[i]));
      } else {
        uint16_t raw;
        std::memcpy(&raw, &b[i], sizeof(raw));
        padding += raw != 0xffff;
      }
    }
    std::printf("M=%d tile=%dx192 different=%zu outside_tolerance=%zu padding=%zu\n",
                M, tile, bits, errors, padding);
    REQUIRE(!errors && !padding);
    GPU(cudaFree(B)); GPU(cudaFree(A)); GPU(cudaFree(Wt)); GPU(cudaFree(W)); GPU(cudaFree(X));
  }
  REQUIRE(cublasDestroy(H) == CUBLAS_STATUS_SUCCESS);
  return 0;
}

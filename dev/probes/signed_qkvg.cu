// Check signed INT8 QKVG against a cuBLAS integer GEMM with and without transposed V.
// nvcc -O1 -arch=sm_90a -std=c++17 --use_fast_math --split-compile 16 --default-stream per-thread dev/probes/signed_qkvg.cu \
//   -lcuda -lcublas -o /tmp/signed_qkvg
#include <cuda.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <random>
#include <cstring>
#define CK(op)                                                               \
  do {                                                                       \
    cudaError_t cudaRc = (op);                                               \
    if (cudaRc) {                                                            \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(cudaRc)); \
      exit(2);                                                               \
    }                                                                        \
  } while (0)
#define CB(op)                                       \
  do {                                               \
    if ((op) != CUBLAS_STATUS_SUCCESS) {             \
      fprintf(stderr, "cublas line %d\n", __LINE__); \
      exit(2);                                       \
    }                                                \
  } while (0)
namespace tc5a {
inline auto encoder() { return cuTensorMapEncodeTiled; }
}  // namespace tc5a
static cudaStream_t STREAM;
static bool hopperKernels() { return true; }
static bool fp8TriHopper() { return false; }
#define lfExit exit
#define LF_TLS
#include <cuda_fp8.h>
#include <map>
#include <tuple>
namespace tri90 {
int smCount() { return 114; }
float absMaxH(const half*, size_t);
}  // namespace tri90
static std::vector<void (*)()> FORGET_HOOKS;
template <class T>
T* wpool(size_t);
#include "../../af3/src/diffpdl.cuh"
#include "../../af3/src/upswiglu90.cuh"
#include "../../af3/src/denoisegemm90.cuh"
using namespace dgemm90;
static cublasHandle_t H;
template <class T>
T* alloc(size_t len) {
  T* a;
  CK(cudaMalloc(&a, len * sizeof(T)));
  return a;
}
__global__ void oracle(int* dot, float* xs, float* ws, half* y, uint8_t* v, int rows, int n,
                       uint8_t* qk = nullptr, const float* bias = nullptr, float qscale = 1.f) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= rows * 3072) return;
  int row = i / 3072, col = i % 3072;
  if (qk && col < 1536) {
    const float scale = col < 768 ? qscale : 1.f;
    float add = col < 768 ? bias[col] * scale : 0.f;
    float value = fmaf(float(dot[i]), xs[row] * (ws[col] * scale), add);
    int dst = row * 2048 + col / 48 * 64 + col % 48;
    qk[dst] = __nv_fp8_e4m3(value).__x;
    if (col % 48 < 16) qk[dst + 48] = 0;
    return;
  }
  float x = float(dot[i]) * (xs[row] * ws[col]);
  if (!v || col < 1536 || col >= 2304)
    y[i] = __float2half(x);
  else if (row < 5 * n) {
    int r = row % n, s = row / n, c = col - 1536;
    int a = (((s * 16 + c / 48) * ((n + 63) / 64) + r / 64) * 3072) + (c % 48 / 8) * 512 + (r % 64 / 16) * 128 + (c % 8) * 16 +
            (r % 8 / 2) * 4 + (r % 16 / 8) * 2 + r % 2;
    v[a] = __nv_fp8_e4m3(x / 16.f).__x;
  }
}
template <class T>
void compare(T* a, T* b, size_t count) {
  std::vector<T> x(count), y(count);
  CK(cudaMemcpy(x.data(), a, count * sizeof(T), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, count * sizeof(T), cudaMemcpyDeviceToHost));
  if (memcmp(x.data(), y.data(), count * sizeof(T))) {
    fprintf(stderr, "mismatch %zu\n", count);
    exit(1);
  }
}
__global__ void checkRows(const half* x, float* inv) {
  float v[8];
  for (int j = 0; j < 8; ++j) v[j] = __half2float(x[blockIdx.x * 768 + threadIdx.x * 8 + j]);
  float k = signedscale::rowFactor(v);
  if (!threadIdx.x) inv[blockIdx.x] = 1.f / k;
}
static void checkScales() {
  constexpr int rows = 8, k = 768;
  std::vector<half> data(rows * k, __float2half(1.f));
  data[k + 7] = __float2half(NAN);
  data[2 * k + 256] = __float2half(-INFINITY);
  data[4 * k - 1] = __float2half(INFINITY);
  std::fill(data.begin() + 4 * k, data.begin() + 5 * k, __float2half(NAN));
  std::fill(data.begin() + 5 * k, data.begin() + 6 * k, __float2half(0.f));
  data[6 * k + 550] = __float2half(-NAN);
  data[7 * k + 123] = __float2half(-127.f);
  auto x = alloc<half>(rows * k);
  auto bytes = alloc<uint8_t>(rows * k);
  auto scales = alloc<float>(rows);
  CK(cudaMemcpy(x, data.data(), rows * k * sizeof(half), cudaMemcpyHostToDevice));
  for (bool weights : {false, true}) {
    if (weights)
      packColW8K<true><<<rows / 4, 128, 0, STREAM>>>(x, bytes, scales, rows, k);
    else
      checkRows<<<rows, 96, 0, STREAM>>>(x, scales);
    CK(cudaStreamSynchronize(STREAM));
    float host[rows];
    CK(cudaMemcpy(host, scales, sizeof(host), cudaMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) {
      bool valid = i == 0 || i == 5 || i == 7;
      if (valid ? !(fabsf(host[i] - (i == 0 ? 1.f / 127.f : 1.f)) < 1.e-7f) : !std::isnan(host[i])) {
        fprintf(stderr, "bad scale weights=%d index=%d value=%g\n", weights, i, host[i]);
        exit(4);
      }
    }
  }
  CK(cudaFree(x));
  CK(cudaFree(bytes));
  CK(cudaFree(scales));
}
int main() {
  CK(cudaStreamCreate(&STREAM));
  checkScales();
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  std::mt19937 rng(114);
  // Check aligned lengths on both sides of each scheduled band.
  // Return to the smaller kernel to exercise both attribute caches.
  for (int n : {384, 392, 400, 576, 584, 592, 600, 608, 776, 784, 792, 800, 808, 976, 984,
                992, 1000, 1008, 1016, 1176, 1184, 1192, 1200, 1208, 1216, 1376, 1384, 1392, 1400, 400}) {
    int m = (5 * n + 15) / 16 * 16, k = 768, N = 3072, nt = (n + 63) / 64;
    size_t vlen = 5 * 16 * nt * 3072 + 8192, ylen = m * N + 8192;
    std::vector<int8_t> xx(m * k), ww(N * k);
    std::vector<float> ss(m);
    for (auto& x : xx) x = int(rng() % 255) - 127;
    for (auto& w : ww) w = int(rng() % 255) - 127;
    for (auto& s : ss) s = (rng() % 200 + 10) / 8192.f;
    std::vector<half> wh(N * k);
    // Every output channel contains an extremum. The other weights
    // cover the signed range and the scale varies across channels.
    for (int j = 0; j < N; j++) {
      ww[j * k] = 127;
      float factor = (1 + (j % 17)) / 2048.f;
      for (int i = 0; i < k; i++) wh[j * k + i] = __float2half(ww[j * k + i] * factor);
    }
    auto x = alloc<uint8_t>(m * k), w = alloc<uint8_t>(N * k), wref = alloc<uint8_t>(N * k);
    auto xs = alloc<float>(m), ws = alloc<float>(N);
    auto h = alloc<half>(N * k), a = alloc<half>(ylen), b = alloc<half>(ylen);
    auto av = alloc<uint8_t>(vlen), bv = alloc<uint8_t>(vlen);
    auto dots = alloc<int>(m * N);
    CK(cudaMemcpyAsync(x, xx.data(), m * k, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(h, wh.data(), N * k * 2, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(wref, ww.data(), N * k, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(xs, ss.data(), m * 4, cudaMemcpyHostToDevice, STREAM));
    packColW8K<true><<<768, 128, 0, STREAM>>>(h, w, ws, N, k);
    CK(cudaStreamSynchronize(STREAM));
    compare(w, wref, N * k);
    std::vector<float> inv(N);
    CK(cudaMemcpy(inv.data(), ws, N * sizeof(float), cudaMemcpyDeviceToHost));
    for (int j = 0; j < N; ++j)
      if (!(fabsf(inv[j] - float(wh[j * k]) / 127.f) < 1.e-7f)) return 3;
    int alpha = 1, beta = 0;
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, N, m, k, &alpha, wref, CUDA_R_8I, k, x, CUDA_R_8I, k, &beta, dots, CUDA_R_32I, N,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    for (auto q : {av, bv}) CK(cudaMemsetAsync(q, 0xfd, vlen, STREAM));
    for (auto q : {a, b}) CK(cudaMemsetAsync(q, 0xff, ylen * 2, STREAM));
    oracle<<<m * N / 256, 256, 0, STREAM>>>(dots, xs, ws, a, av, m, n);
    launchScaledQkv144<true, true>(x, w, xs, ws, b, m, bv, n);
    CK(cudaStreamSynchronize(STREAM));
    compare(a, b, ylen);
    compare(av, bv, vlen);
    if (n <= 1344) {
      // Distinguish missing padding stores from zero, and retain an
      // untouched guard after the last row of each output.
      size_t bytes = m * 2048 + 8192;
      auto qa = alloc<uint8_t>(bytes), qb = alloc<uint8_t>(bytes);
      for (auto q : {qa, qb}) CK(cudaMemsetAsync(q, 0xfd, bytes, STREAM));
      for (auto q : {av, bv}) CK(cudaMemsetAsync(q, 0xfd, vlen, STREAM));
      for (auto q : {a, b}) CK(cudaMemsetAsync(q, 0xff, ylen * 2, STREAM));
      oracle<<<m * N / 256, 256, 0, STREAM>>>(dots, xs, ws, a, av, m, n, qa, xs, 1.44269504f / sqrtf(48.f));
      launchScaledQkv144<true, true>(x, w, xs, ws, b, m, bv, n, qb, xs);
      CK(cudaStreamSynchronize(STREAM));
      compare(qa, qb, bytes);
      compare(a, b, ylen);
      compare(av, bv, vlen);
      CK(cudaFree(qa));
      CK(cudaFree(qb));
    }
    CK(cudaMemsetAsync(b, 0xfd, m * N * 2, STREAM));
    oracle<<<m * N / 256, 256, 0, STREAM>>>(dots, xs, ws, a, nullptr, m, n);
    launchScaledQkv144<false, true>(x, w, xs, ws, b, m);
    CK(cudaStreamSynchronize(STREAM));
    compare(a, b, ylen);
    printf("%d verified\n", n);
    for (void* d : std::vector<void*>{x, w, wref, xs, ws, h, a, b, av, bv, dots}) CK(cudaFree(d));
  }
  CB(cublasDestroy(H));
  CK(cudaStreamDestroy(STREAM));
}

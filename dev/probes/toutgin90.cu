// Compare incoming triangle + grid input against the fused path.
// Synthetic K-major weights, no model files. See toutgin90.sh.
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define CK(op)                                                          \
  do {                                                                  \
    cudaError_t e = (op);                                               \
    if (e != cudaSuccess) {                                             \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(2);                                                          \
    }                                                                   \
  } while (0)
#define LF_TLS thread_local
#define lfExit exit
constexpr float LOG2E = 1.4426950408889634f;
cudaStream_t STREAM;
bool fp8;
bool hopperKernels() { return true; }
bool fp8TriHopper() { return fp8; }
int h90TriMin() { return 64; }
int h90Min() { return 64; }
template <class K>
void smemAttrNamed(K k, size_t bytes, const char*) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
namespace ptc {
const half* kMajor(const half* w, int, int) { return w; }
}  // namespace ptc
#include "helpers.cuh"
#include <tout90.cuh>
template <class T>
T* alloc(size_t n, float scale = 0, float offset = 0) {
  T* p;
  CK(cudaMalloc(&p, n * sizeof(T)));
  if (scale == 0) {
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
  }
  std::vector<T> host(std::min<size_t>(n, 524287));
  static unsigned x = 8191;
  for (auto& val : host) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    val = T(offset + float(int(x)) / 2147483648.f * scale);
  }
  CK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  for (size_t j = host.size(); j < n; j *= 2)
    CK(cudaMemcpy(p + j, p, std::min(j, n - j) * sizeof(T), cudaMemcpyDeviceToDevice));
  return p;
}
size_t diff(void* a, void* b, size_t bytes) {
  size_t d = 0;
  std::vector<uint8_t> x(1 << 20), y(x.size());
  for (size_t off = 0; off < bytes; off += x.size()) {
    size_t m = std::min(bytes - off, x.size());
    CK(cudaMemcpy(x.data(), (char*)a + off, m, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), (char*)b + off, m, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < m; i++) d += x[i] != y[i];
  }
  return d;
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  char* endptr;
  long length = strtol(argv[1], &endptr, 10);
  if (*endptr || length < 64 || length > 1400 || (strcmp(argv[2], "8") && strcmp(argv[2], "16"))) return 2;
  fp8 = atoi(argv[2]) == 8;
  const int n = int(length), np = trianglePlaneSize(n), stride = (n + 7) / 8 * 8;
  size_t count = size_t(n) * n, qsize = (count + 128) * 512, bsize = size_t(n) * stride * 4;
  using bf = __nv_bfloat16;
  bf *prod = alloc<bf>(size_t(np) * np * 128, 2), *x = alloc<bf>(count * 128, 2);
  float *g = alloc<float>(128, .5, 1), *b = alloc<float>(128, .125);
  half *wo = alloc<half>(128 * 128, .05), *wg = alloc<half>(128 * 128, .08), *wq = alloc<half>(512 * 128, .1),
       *wb = alloc<half>(16 * 128, .1);
  struct Buffers {
    bf* pair;
    half* out;
    half* bias;
  };
  Buffers arm[2];
  for (auto& a : arm) a = {alloc<bf>(count * 128), alloc<half>(qsize), alloc<half>(bsize)};
  // Fused stores must zero the padding that gridAttention normally clears.
  CK(cudaMemset(arm[1].bias, 0xff, bsize * sizeof(half)));
  float qs = LOG2E / sqrtf(32.f);
  auto run = [&](int f) {
    auto a = arm[f];
    float* pair = (float*)a.pair;
    tout90::FuseGin gg{true, false, fp8, fp8, g, b, wq, wb, a.out, a.bias, 4, stride, qs};
    if (!tout90::runGated(true, prod, g, b, g, b, wo, wg, pair, n, np, nullptr, nullptr, f ? &gg : nullptr) ||
        gg.done != bool(f))
      exit(3);
    if (!f) {
      CK(cudaMemsetAsync(a.bias, 0, bsize * sizeof(half), STREAM));
      fl90::GATE_OUT.want = true;
      fl90::GATE_OUT.qs = qs;
      if (!gin90::run(true, pair, g, b, wq, nullptr, a.out, n, 0, count, false, wb, a.bias, 4, stride, false, nullptr,
                      nullptr, 0, count))
        exit(4);
    }
  };
  for (int f : {0, 1}) {
    CK(cudaMemcpy(arm[f].pair, x, count * 256, cudaMemcpyDeviceToDevice));
    run(f);
  }
  CK(cudaDeviceSynchronize());
  const auto dp = diff(arm[0].pair, arm[1].pair, count * 256);
  const auto dq = diff(arm[0].out, arm[1].out, qsize * 2);
  const auto db = diff(arm[0].bias, arm[1].bias, bsize * 2);
  printf("n=%d bits=%s diff pair=%zu qkv=%zu bias=%zu ", n, argv[2], dp, dq, db);
  if (dp || dq || db) {
    puts("FAILED");
    return 1;
  }
  // Alternate which path goes first. Time eight updates per batch,
  // then take the median over the last twenty batches on each path.
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  std::vector<float> times[2];
  for (int i = 0; i < 80; i++)
    for (int j : {0, 1}) {
      int f = (i & 1) ^ j;
      CK(cudaMemcpy(arm[f].pair, x, count * 256, cudaMemcpyDeviceToDevice));
      CK(cudaEventRecord(start));
      for (int k = 0; k < 8; k++) run(f);
      CK(cudaEventRecord(end));
      CK(cudaEventSynchronize(end));
      float ms;
      CK(cudaEventElapsedTime(&ms, start, end));
      if (i >= 60) times[f].push_back(ms * 125);
    }
  for (auto& t : times) std::sort(t.begin(), t.end());
  auto median = [&](int f) { return .5 * (times[f][9] + times[f][10]); };
  printf("%.2f -> %.2f us %.3fx\n", median(0), median(1), median(0) / median(1));
}

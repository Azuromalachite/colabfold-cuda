// Compare both triangle input layouts, separate and fused incoming triangle + grid input or
// column attention output + transition, or row output + column input.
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
[[maybe_unused]] constexpr float LOG2E = 1.4426950408889634f;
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
#if defined(CHECK_COLUMN) || defined(CHECK_BRIDGE) || defined(CHECK_INPUT)
#include <map>
#include <functional>
std::vector<std::function<void()>> FORGET_HOOKS;
#include <trans90.cuh>
#ifdef CHECK_INPUT
#include <set>
#include "control.cuh"
#include <tin90.cuh>
#else
#include <gout90.cuh>
#ifdef BRIDGE_REF
namespace bridge_ref {
using namespace gout90;
#include "bridge_ref.cuh"
}
#endif
#endif
#else
#include <tout90.cuh>
#endif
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
template <class Reset, class Run>
void benchmark(Reset reset, Run run) {
  // Alternate which path goes first. Time eight updates per batch,
  // then take the median over the last twenty batches on each path.
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  std::vector<float> times[2];
  for (int i = 0; i < 80; i++)
    for (int j : {0, 1}) {
      int f = (i & 1) ^ j;
      reset(f);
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
  CK(cudaEventDestroy(start));
  CK(cudaEventDestroy(end));
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  char* endptr;
  long length = strtol(argv[1], &endptr, 10);
  if (*endptr || length < 64 || length > 1400 || (strcmp(argv[2], "8") && strcmp(argv[2], "16"))) return 2;
  fp8 = atoi(argv[2]) == 8;
  const int n = int(length);
  const size_t count = size_t(n) * n;
  using bf = __nv_bfloat16;
#ifdef CHECK_INPUT
  const int np = trianglePlaneSize(n);
  const size_t bytes = size_t(np) * np * 128 * (fp8 ? 1 : 2);
  auto pair = reinterpret_cast<float*>(alloc<bf>(count * 128, 2));
  float *gamma = alloc<float>(128, .5, 1), *beta = alloc<float>(128, .125);
  float *mask = getenv("PROBE_MASK") ? alloc<float>(count, .25, .5) : nullptr;
  half *wp = alloc<half>(256 * 128, .08), *wg = alloc<half>(256 * 128, .08);
  float *bias = getenv("PROBE_BIAS") && fp8 ? alloc<float>(512, .1) : nullptr;
  uint8_t *a[2], *b[2];
  for (int f : {0, 1}) {
    a[f] = alloc<uint8_t>(bytes);
    b[f] = alloc<uint8_t>(bytes);
  }
  for (bool tr : {false, true}) {
    auto run = [&](int f) {
      if (fp8) {
        auto launch = f ? tin90::run : tinbase::run;
        if (!launch(true, pair, mask, gamma, beta, wp, wg, nullptr, a[f], b[f], nullptr,
                    n, np, tr, nullptr, bias)) exit(3);
      } else {
        auto launch = f ? tin90::run16 : tinbase::run16;
        if (!launch(true, pair, mask, gamma, beta, wp, wg, reinterpret_cast<bf*>(a[f]),
                    reinterpret_cast<bf*>(b[f]), n, np, tr)) exit(4);
      }
    };
    run(0);
    run(1);
    CK(cudaDeviceSynchronize());
    const size_t da = diff(a[0], a[1], bytes), db = diff(b[0], b[1], bytes);
    printf("n=%d bits=%s tr=%d diff a=%zu b=%zu ", n, argv[2], tr, da, db);
    if (da || db) {
      puts("FAILED");
      return 1;
    }
    benchmark([](int) {}, run);
  }
#elif defined(CHECK_COLUMN)
  int sms;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int pairs = (n * ((n + 63) / 64) + 1) / 2;
  const int waves = (pairs + sms - 1) / sms;
  const int linear = ((count + tr90::BM - 1) / tr90::BM + sms - 1) / sms;
  if (waves * 100 <= linear * 110) {
    fprintf(stderr, "n=%d already uses fused LayerNorm. Use tri90.py transition-gated.\n", n);
    return 2;
  }
  bf *x = alloc<bf>(count * 128, 2), *pair[2] = {alloc<bf>(count * 128), alloc<bf>(count * 128)};
  half* gathered = alloc<half>(count * 128, 1);
  float *g = alloc<float>(128, .5, 1), *b = alloc<float>(128, .125);
  half *wo = alloc<half>(128 * 128, .05), *w1 = alloc<half>(128 * 1024, .08), *w2 = alloc<half>(512 * 128, .05);
  fl90::GATE_OUT.att = true;
  fl90::GATE_OUT.Wq = alloc<half>(128 * 512, .08);
  fl90::GATE_OUT.gamma = g;
  fl90::GATE_OUT.beta = b;
  const bool bias = getenv("PROBE_BIAS") != nullptr;
  fl90::GATE_OUT.qb = bias ? alloc<float>(512, .1) : nullptr;
  const float* ob = bias ? alloc<float>(128, .1) : nullptr;
  auto run = [&](int f) {
    auto p = reinterpret_cast<float*>(pair[f]);
    gout90::FUSE_TRANS = {bool(f), false, false, 0, g, b, nullptr, nullptr, w1, w2};
    if (!gout90::run(true, gathered, wo, ob, p, n, 0, count, true)) exit(3);
    if (f && gout90::FUSE_TRANS.doneRows != count) {
      fprintf(stderr, "No column fusion at n=%d on %d SMs.\n", n, sms);
      exit(4);
    }
    if (!f && !tr90::run(true, p, count, 128, 512, g, b, w1, w2)) exit(5);
  };
#else
  const int np = trianglePlaneSize(n), stride = (n + 7) / 8 * 8;
  const size_t qsize = (count + 128) * 512, bsize = size_t(n) * stride * 4;
  bf* x = alloc<bf>(count * 128, 2);
#ifdef CHECK_BRIDGE
  half* gathered = alloc<half>(count * 128, 1);
  half* rowW = alloc<half>(128 * 512, .08);
  const bool swap = getenv("PROBE_SWAP") != nullptr;
#else
  bf* prod = alloc<bf>(size_t(np) * np * 128, 2);
#endif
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
#ifdef CHECK_BRIDGE
    fl90::GATE_OUT.att = true;
    fl90::GATE_OUT.Wq = rowW;
    fl90::GATE_OUT.gamma = g;
    fl90::GATE_OUT.beta = b;
    gin90::FuseGin col{true, false, false, false, g, b, wq, wb, a.out, a.bias, 4, stride, qs};
#ifdef BRIDGE_REF
    auto launch = f ? gout90::runGateGin : bridge_ref::runGateGin;
    if (!launch(gathered, wo, pair, n, swap, col)) exit(3);
#else
    if (f ? !gout90::runGateGin(gathered, wo, pair, n, swap, col)
          : !gout90::run(true, gathered, wo, nullptr, pair, n, 0, count, false)) exit(3);
    const bool tr = true;
#endif
#else
    const bool tr = false, swap = false;
    tout90::FuseGin gg{true, false, fp8, fp8, g, b, wq, wb, a.out, a.bias, 4, stride, qs};
    if (!tout90::runGated(true, prod, g, b, g, b, wo, wg, pair, n, np, nullptr, nullptr, f ? &gg : nullptr) ||
        gg.done != bool(f))
      exit(3);
#endif
#ifndef BRIDGE_REF
    if (!f) {
      CK(cudaMemsetAsync(a.bias, 0, bsize * sizeof(half), STREAM));
      fl90::GATE_OUT.want = true;
      fl90::GATE_OUT.qs = (tr && getenv("AF3_Q8") && !atoi(getenv("AF3_Q8"))) ? 0.f : qs;
      if (!gin90::run(true, pair, g, b, wq, nullptr, a.out, n, 0, count, tr, wb, a.bias, 4, stride, swap, nullptr,
                      nullptr, 0, count))
        exit(4);
    }
#endif
  };
  bf* pair[2] = {arm[0].pair, arm[1].pair};
#endif
#ifndef CHECK_INPUT
  for (int f : {0, 1}) {
    CK(cudaMemcpy(pair[f], x, count * 256, cudaMemcpyDeviceToDevice));
    run(f);
  }
  CK(cudaDeviceSynchronize());
  const auto dp = diff(pair[0], pair[1], count * 256);
#ifdef CHECK_COLUMN
  printf("n=%d column diff pair=%zu ", n, dp);
  if (dp) {
#else
  const auto dq = diff(arm[0].out, arm[1].out, qsize * 2);
  const auto db = diff(arm[0].bias, arm[1].bias, bsize * 2);
  printf("n=%d bits=%s diff pair=%zu qkv=%zu bias=%zu ", n, argv[2], dp, dq, db);
  if (dp || dq || db) {
#endif
    puts("FAILED");
    return 1;
  }
  benchmark([&](int f) { CK(cudaMemcpy(pair[f], x, count * 256, cudaMemcpyDeviceToDevice)); }, run);
#endif
}

// Compare both triangle input layouts, separate and fused incoming triangle + grid input or
// column attention output + transition, or row output + column input.
// Synthetic K-major weights, no model files. See toutgin90.sh.
#include <cmath>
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
#define CK(op)                                                                      \
  do {                                                                              \
    cudaError_t probeStatus = (op);                                                 \
    if (probeStatus != cudaSuccess) {                                               \
      fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(probeStatus));   \
      exit(2);                                                                      \
    }                                                                               \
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
#include <map>
#include <functional>
std::vector<std::function<void()>> FORGET_HOOKS;
namespace ptc {
#if defined(CHECK_BRIDGE) || defined(CHECK_ROW_FOLD) || defined(CHECK_ROW_LAYOUT) || defined(CHECK_MIXED)
// A variant can prepack its own weights directly from the raw matrix.
// Transpose the control weights exactly as the production path does.
#include "bridge_weights.cuh"
#else
const half* kMajor(const half* w, int, int) { return w; }
#endif
}  // namespace ptc
#include "helpers.cuh"
#ifdef CHECK_MIXED
namespace fl90 { inline bool obScale32 = false, approx = false, scaledQuad = true; }
__global__ void compareMixed(const half* orig, const half* packed, int n, unsigned* bad) {
  const size_t count = size_t(n) * n * 128;
  const auto* src = reinterpret_cast<const uint8_t*>(orig);
  const auto* dst = reinterpret_cast<const uint8_t*>(packed);
  const int tiles = (n + 63) / 64;
  for (size_t t = blockIdx.x * blockDim.x + threadIdx.x; t < count; t += gridDim.x * blockDim.x) {
    const int c = t % 128, j = (t / 128) % n, i = (t / 128) / n;
    const auto* row = src + (t / 128) * 1024;
    const int key = j % 64;
    const int group = (i / 4 * tiles + j / 64) * 4 + c / 32;
    const auto* kv = dst + count + group * 24576;
    const int k = key * 32 + ((c % 32) ^ (((key >> 2) & 1) * 16));
    const int v = key * 32 + ((c % 32) ^ (((key >> 1) & 3) * 8));
    if (row[c] != dst[t]) atomicOr(bad, 1u);
    if (row[256 + c] != kv[(i % 4) * 2048 + k]) atomicOr(bad, 2u);
    if (reinterpret_cast<const uint16_t*>(row + 512)[c] !=
        reinterpret_cast<const uint16_t*>(kv + 8192)[(i % 4) * 2048 + v]) atomicOr(bad, 4u);
  }
}
#endif
#ifdef CHECK_HALF_KV
namespace fl90 { inline bool obScale32 = false, approx = false, scaledQuad = true; }
__global__ void compareHalfKV(const half* orig, const half* packed, int n, unsigned* bad) {
  const size_t count = size_t(n) * n * 128;
  const auto* src = reinterpret_cast<const uint16_t*>(orig);
  const auto* dst = reinterpret_cast<const uint16_t*>(packed);
  const int tiles = (n + 63) / 64;
  for (size_t t = blockIdx.x * blockDim.x + threadIdx.x; t < count; t += gridDim.x * blockDim.x) {
    const int c = t % 128, j = (t / 128) % n, i = (t / 128) / n;
    const size_t off = (t / 128) * 512 + c;
    const int key = j % 64;
    const int channel = (c % 32) ^ (((key >> 1) & 3) * 8);
    const int group = (i / 4 * tiles + j / 64) * 4 + c / 32;
    const auto* kv = dst + count + group * 16384 + (i % 4) * 4096 + key * 32 + channel;
    if (src[off] != dst[t]) atomicOr(bad, 1u);
    if (src[off + 128] != kv[0]) atomicOr(bad, 2u);
    if (src[off + 256] != kv[2048]) atomicOr(bad, 4u);
  }
}
#endif
#if defined(CHECK_COLUMN) || defined(CHECK_BRIDGE) || defined(CHECK_INPUT)
#if defined(CHECK_RING) || defined(CHECK_QUAD)
#include <string>
#include "capture.cuh"
namespace fl90 { inline bool obScale32 = false, approx = false, scaledQuad = false; }
#endif
#include <trans90.cuh>
#ifdef CHECK_INPUT
#include <set>
#include "control.cuh"
#include <tin90.cuh>
#else
#ifdef CHECK_CHAIN
#include <set>
#include <tin90.cuh>
#endif
#if defined(CHECK_CHAIN) || defined(CHECK_RING)
#include "baseout.cuh"
#endif
#include <gout90.cuh>
#ifdef BRIDGE_REF
namespace bridge_ref {
using namespace gout90;
#include "bridge_ref.cuh"
}
#endif
#endif
#else
// A process handles one length. Give each arm a separate external
// V buffer when the projection cannot use the compact QKVG suffix.
uint8_t* rowV = nullptr;
size_t rowBytes = 0;
template <class T> T* scratch(const char* name, size_t count) {
  if (strcmp(name, "tg.vt") || !rowV || count * sizeof(T) != rowBytes) exit(3);
  return reinterpret_cast<T*>(rowV);
}
#ifdef CHECK_ROW_LAYOUT
namespace fl90 { inline bool obScale32 = false, approx = true, scaledQuad = true; }
#endif
#include <tout90.cuh>
#ifdef TOUT_REF
#include "tout_ref.cuh"
#endif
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
#ifdef CHECK_ROW_FOLD
// Skip the unused halves of E4M3 Q/K slots and the unwritten gate.
// The four projections each occupy 256 bytes per pair in both modes.
template <class T>
__global__ void errorTerms(const T* a, const T* b, size_t count, size_t stride, size_t live, double2* terms) {
  // One warp partial per output slot. Use a fixed order on the host as well.
  double norm = 0, err = 0;
  const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (size_t j = tid; j < count; j += gridDim.x * blockDim.x) {
    const size_t i = (j / live) * stride + j % live;
    const double v = float(a[i]), d = v - float(b[i]);
    norm += v * v;
    err += d * d;
  }
  for (int delta = 16; delta; delta >>= 1) {
    norm += __shfl_down_sync(~0u, norm, delta);
    err += __shfl_down_sync(~0u, err, delta);
  }
  if (!(tid & 31)) terms[tid / 32] = make_double2(norm, err);
}
template <class T>
double relativeError(const T* a, const T* b, size_t count, size_t stride = 1, size_t live = 1) {
  constexpr int blocks = 512, threads = 256;
  std::vector<double2> host(blocks * threads / 32);
  double2* terms;
  CK(cudaMalloc(&terms, host.size() * sizeof(double2)));
  const size_t active = count / stride * live + std::min(count % stride, live);
  errorTerms<<<blocks, threads>>>(a, b, active, stride, live, terms);
  CK(cudaGetLastError());
  CK(cudaMemcpy(host.data(), terms, host.size() * sizeof(double2), cudaMemcpyDeviceToHost));
  CK(cudaFree(terms));
  double norm = 0, err = 0;
  for (const auto& t : host) { norm += t.x; err += t.y; }
  return std::sqrt(err / norm);
}
#endif
__global__ void countDifferences(const uint8_t* a, const uint8_t* b, size_t bytes, int n, int pitch,
                                 unsigned long long* total) {
  unsigned d = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += gridDim.x * blockDim.x) {
    if (a[i] == b[i]) continue;
    // Only FP8 planes may differ in the sign of a padding zero.
    // Keep every byte of the final permuted 16-column group exact.
    if (pitch && ((a[i] | b[i]) & 127) == 0 &&
        (i % pitch >= size_t((n + 15) / 16 * 16) || i / pitch % pitch >= size_t(n))) continue;
    ++d;
  }
  d = __reduce_add_sync(~0u, d);
  if (!(threadIdx.x & 31) && d) atomicAdd(total, (unsigned long long)d);
}
size_t diff(void* a, void* b, size_t bytes, int n = 0, int pitch = 0) {
  auto* total = alloc<unsigned long long>(1);
  countDifferences<<<512, 256>>>((const uint8_t*)a, (const uint8_t*)b, bytes, n, pitch, total);
  CK(cudaGetLastError());
  unsigned long long host;
  CK(cudaMemcpy(&host, total, sizeof(host), cudaMemcpyDeviceToHost));
  CK(cudaFree(total));
  return host;
}
// Exercise L2 from the SMs. A device-to-device copy can use a copy
// engine and leave the hot addresses of the preceding arm intact.
__global__ void sweepL2(const uint4* scratch) {
  const uint4* p = scratch + blockIdx.x * blockDim.x + threadIdx.x;
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
}
template <class Reset, class Run>
void benchmark(Reset reset, Run run) {
  // Alternate the order. The optional cache sweep and the pair reset
  // are outside the measured interval. Time just one update after a sweep.
  const bool cold = getenv("PROBE_COLD") && atoi(getenv("PROBE_COLD"));
  const int reps = cold ? 1 : 8;
  constexpr size_t sweep = 128u << 20;
  uint32_t* scratch = cold ? alloc<uint32_t>(sweep / sizeof(uint32_t)) : nullptr;
  if (cold) CK(cudaMemset(scratch, 0x5a, sweep));
  cudaEvent_t start, end;
  CK(cudaEventCreate(&start));
  CK(cudaEventCreate(&end));
  std::vector<float> times[2];
  for (int i = 0; i < 80; i++)
    for (int j : {0, 1}) {
      int f = (i & 1) ^ j;
      reset(f);
      if (cold) {
        CK(cudaDeviceSynchronize());
        CK(cudaCtxResetPersistingL2Cache());
        sweepL2<<<sweep / sizeof(uint4) / 256, 256>>>(reinterpret_cast<uint4*>(scratch));
        CK(cudaGetLastError());
      }
      CK(cudaEventRecord(start));
      for (int k = 0; k < reps; k++) run(f);
      CK(cudaEventRecord(end));
      CK(cudaEventSynchronize(end));
      float ms;
      CK(cudaEventElapsedTime(&ms, start, end));
      if (i >= 60) times[f].push_back(ms * 1000 / reps);
    }
  for (auto& t : times) std::sort(t.begin(), t.end());
  auto median = [&](int f) { return .5 * (times[f][9] + times[f][10]); };
  printf("%.2f -> %.2f us %.3fx\n", median(0), median(1), median(0) / median(1));
  if (cold) CK(cudaFree(scratch));
  CK(cudaEventDestroy(start));
  CK(cudaEventDestroy(end));
}
#if !defined(CHECK_INPUT) && !defined(CHECK_COLUMN)
// Check every replay on device. Keep the first bad 16-byte offset in
// each buffer across a batch so a subsequent good replay can't hide it.
__global__ void compareReplay(const uint4* a, const uint4* b, size_t count, unsigned* first) {
  for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    const uint4 x = a[i], y = b[i];
    if (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) atomicMin(first, unsigned(i));
  }
}
#endif

#ifdef CHECK_INPUT
// Compare with independent nearest rounding in the original K order.
// Check each row separately so a large gain cannot hide a local regression.
#include <random>
static int checkTinPack() {
  constexpr int rows = 4096, cols = 128, count = rows * cols;
  std::mt19937 rng(31);
  std::normal_distribution<float> normal;
  std::vector<half> w(count);
  for (int i = 0; i < count; ++i) {
    const int row = i / cols;
    float x = std::ldexp(normal(rng) + (row % 3 - 1) * .25f, row % 10 - 9);
    if (row == 0) x = 0.f;
    if (row == 1) x = (i & 1) ? 448.f : -448.f;
    if (row == 2) x = -.001f;
    w[i] = __float2half(x);
  }
  half* weights;
  uint8_t* codes;
  CK(cudaMalloc(&weights, count * sizeof(half)));
  CK(cudaMalloc(&codes, count));
  CK(cudaMemcpy(weights, w.data(), count * sizeof(half), cudaMemcpyHostToDevice));
  std::vector<uint8_t> result(count);
  std::vector<double> base(rows);
  double total[2] = {};
  for (int corrected : {0, 1}) {
    tin90::tinPackE8K<<<rows / 4, cols>>>(weights, codes, corrected ? 16 : 0);
    CK(cudaGetLastError());
    CK(cudaMemcpy(result.data(), codes, count, cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      double sum = 0, squares = 0;
      for (int c = 0; c < cols; ++c) {
        // Each thread contributes a pair from either half of a 16-channel group.
        const int offset = 16 * (c / 16) + 4 * (c % 8 / 2) + 2 * (c % 16 / 8) + c % 2;
        const float x = __half2float(w[r * cols + c]);
        __nv_fp8_e4m3 q;
        q.__x = result[r * cols + offset];
        const float y = float(q);
        if (!std::isfinite(y) || (!corrected && y != float(__nv_fp8_e4m3(x)))) {
          fprintf(stderr, "Invalid packed weight at row %d column %d\n", r, c);
          return 1;
        }
        const double delta = double(y) - x;
        sum += delta;
        squares += delta * delta;
      }
      const double loss = (2048 * squares + 111 * sum * sum) / 2032;
      if (!corrected) base[r] = loss;
      else if (loss > base[r]) {
        fprintf(stderr, "Row %d error increased from %g to %g\n", r, base[r], loss);
        return 1;
      }
      total[corrected] += loss;
    }
  }
  CK(cudaFree(weights));
  CK(cudaFree(codes));
  printf("%d rows, estimated squared error %.6f -> %.6f\n", rows, total[0], total[1]);
  return total[1] < total[0] ? 0 : 1;
}
#endif

#ifdef CHECK_QUAD
// Reference layout is contiguous half. Quantize once so both arms
// use identical values and only the gather layout differs.
__global__ void prepareGather(half* x, uint8_t* y, size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const __nv_fp8_e4m3 v(x[i]);
  x[i] = half(v);
  y[(i & ~size_t(15)) + ((i & 6) << 1) + ((i & 8) >> 2) + (i & 1)] = v.__x;
}
#endif

int main(int argc, char** argv) {
#ifdef CHECK_INPUT
  if (argc == 2 && !strcmp(argv[1], "--pack")) return checkTinPack();
#endif
  if (argc != 3) return 2;
  char* endptr;
  long length = strtol(argv[1], &endptr, 10);
  if (*endptr || length < 64 || length > 1400 || (strcmp(argv[2], "8") && strcmp(argv[2], "16"))) return 2;
  fp8 = atoi(argv[2]) == 8;
  const int n = int(length);
#ifdef CHECK_MIXED
  if (!fp8 || n < 577 || n % 4) return 2;
#endif
#ifdef CHECK_HALF_KV
  if (fp8 || n < 577 || n % 4) return 2;
  fl90::approx = getenv("PROBE_APPROX") != nullptr;
  printf("approx=%d ", int(fl90::approx));
#endif
  const size_t count = size_t(n) * n;
  using bf = __nv_bfloat16;
#ifdef CHECK_INPUT
  const int np = trianglePlaneSize(n, 128);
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
      // Direct calls retain default arguments even when the reference predates pitch.
      if (fp8) {
        const bool ok = f ? tin90::run(true, pair, mask, gamma, beta, wp, wg, nullptr, a[f], b[f], nullptr, n, np, tr, nullptr, bias)
                          : tinbase::run(true, pair, mask, gamma, beta, wp, wg, nullptr, a[f], b[f], nullptr, n, np, tr, nullptr, bias);
        if (!ok) exit(3);
      } else {
        auto* left = reinterpret_cast<bf*>(a[f]);
        auto* right = reinterpret_cast<bf*>(b[f]);
        const bool ok = f ? tin90::run16(true, pair, mask, gamma, beta, wp, wg, left, right, n, np, tr, nullptr, nullptr)
                          : tinbase::run16(true, pair, mask, gamma, beta, wp, wg, left, right, n, np, tr, nullptr, nullptr);
        if (!ok) exit(4);
      }
    };
    run(0);
    run(1);
    CK(cudaDeviceSynchronize());
    if (fp8 && np % 64 == 32 && (n + 15) / 16 * 16 < np) {
      // Captured passes can share scratch. Poison the trailing sector
      // after initialization so missing writes cannot pass on fresh zeros.
      for (auto v : {a[1], b[1]})
        for (int c = 0; c < 128; ++c)
          CK(cudaMemset2D(v + size_t(c) * np * np + np - 32, np, 0x55, 32, n));
      run(1);
      CK(cudaDeviceSynchronize());
    }
    const int pitch = fp8 && np == 544 && n > 512 && n <= 528 ? np : 0;
    const size_t da = diff(a[0], a[1], bytes, n, pitch), db = diff(b[0], b[1], bytes, n, pitch);
    printf("n=%d bits=%s tr=%d diff a=%zu b=%zu ", n, argv[2], tr, da, db);
    if (da || db) {
      puts("FAILED");
      return 1;
    }
    benchmark([](int) {}, run);
  }
#elif defined(CHECK_COLUMN)
#ifdef CHECK_CHAIN
  // The next outgoing triangle consumes the column transition's
  // entire updated pair. Compare both planes as well as that pair.
  const int np = trianglePlaneSize(n, 128);
  const size_t bytes = size_t(np) * np * 128 * (fp8 ? 1 : 2);
  half *wp = alloc<half>(256 * 128, .08), *wg = alloc<half>(256 * 128, .08);
  uint8_t *left[2], *right[2];
  for (int f : {0, 1}) {
    left[f] = alloc<uint8_t>(bytes);
    right[f] = alloc<uint8_t>(bytes);
  }
#elif defined(CHECK_RING)
  if (n < 200 || n > 1400 || getenv("PROBE_BIAS")) {
    fprintf(stderr, "The column weight ring needs 200 <= n <= 1400 and no projection bias.\n");
    return 2;
  }
  gout90::ring::enabled = baseout::ring::enabled = true;
#else
  int sms;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int pairs = (n * ((n + 63) / 64) + 1) / 2;
  const int waves = (pairs + sms - 1) / sms;
  const int linear = ((count + tr90::BM - 1) / tr90::BM + sms - 1) / sms;
  if (waves * 100 <= linear * 110) {
    fprintf(stderr, "n=%d already uses fused LayerNorm. Use tri90.py transition-gated.\n", n);
    return 2;
  }
#endif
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
#if defined(CHECK_CHAIN) || defined(CHECK_RING)
    if (f) gout90::FUSE_TRANS = {true, false, false, 0, g, b, nullptr, nullptr, w1, w2};
    else baseout::FUSE_TRANS = {true, false, false, 0, g, b, nullptr, nullptr, w1, w2};
    auto launch = f ? gout90::runGateTrans : baseout::runGateTrans;
    if (!launch(gathered, wo, ob, p, n, 0, count, true)) {
      fprintf(stderr, "No fused column transition at n=%d on arm %d.\n", n, f);
      exit(3);
    }
#ifdef CHECK_RING
    if ((f ? gout90::FUSE_TRANS.doneRows : baseout::FUSE_TRANS.doneRows) != count) exit(4);
#else
    if (fp8) {
      if (!tin90::run(true, p, nullptr, g, b, wp, wg, nullptr, left[f], right[f], nullptr,
                      n, np, false, nullptr, nullptr)) exit(4);
    } else {
      if (!tin90::run16(true, p, nullptr, g, b, wp, wg, reinterpret_cast<bf*>(left[f]),
                        reinterpret_cast<bf*>(right[f]), n, np, false)) exit(5);
    }
#endif
#else
    gout90::FUSE_TRANS = {bool(f), false, false, 0, g, b, nullptr, nullptr, w1, w2};
    if (!gout90::run(true, gathered, wo, ob, p, n, 0, count, true)) exit(3);
    if (f && gout90::FUSE_TRANS.doneRows != count) {
      fprintf(stderr, "No column fusion at n=%d on %d SMs.\n", n, sms);
      exit(4);
    }
    if (!f && !tr90::run(true, p, count, 128, 512, g, b, w1, w2)) exit(5);
#endif
  };
#else
  const int np = trianglePlaneSize(n, 128), stride = (n + 7) / 8 * 8;
  const size_t qsize = (count + 128) * 512, bsize = size_t(n) * stride * 4;
  bf* x = alloc<bf>(count * 128, 2);
#ifdef CHECK_BRIDGE
  half* gathered = alloc<half>(count * 128, 1);
  half* rowW = alloc<half>(128 * 512, .08);
  const bool swap = getenv("PROBE_SWAP") != nullptr;
#ifdef CHECK_QUAD
  int sms;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  if (!fp8 || sms != 114 || !fl90::packedKV(n) || getenv("AF3_DISABLE_GG_QUAD")) return 2;
  const bool fold = getenv("PROBE_FOLD") && atoi(getenv("PROBE_FOLD"));
  gin90::foldGrid = gout90::foldBridge = fl90::obScale32 = fold;
  fl90::scaledQuad = true;
  const bool gather8 = getenv("PROBE_GATHER8") && atoi(getenv("PROBE_GATHER8"));
  uint8_t* packedGather = nullptr;
  if (gather8) {
    packedGather = alloc<uint8_t>(count * 128);
    prepareGather<<<(count * 128 + 255) / 256, 256, 0, STREAM>>>(gathered, packedGather, count * 128);
    CK(cudaGetLastError());
  }
  printf("fold=%d ", int(fold));
#endif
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
#if defined(CHECK_ROW_LAYOUT) && defined(LF_AF3_RING)
  const bool packed = fl90::packedKV(n);
  uint8_t* separate[2] = {};
  if (n > 576 && !packed) {
    rowBytes = size_t(n) * ((n + 63) / 64) * 8192;
    for (auto& ptr : separate) ptr = alloc<uint8_t>(rowBytes);
  }
#endif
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
#ifdef CHECK_QUAD
    // Keep V scaling identical. Only the reduction switch differs.
    fl90::approx = true;
    fl90::GATE_OUT.transposedV = reinterpret_cast<uint8_t*>(a.out) + count * 128;
    fl90::GATE_OUT.gathered8 = gather8 && f;
    const half* input = gather8 && f ? reinterpret_cast<const half*>(packedGather) : gathered;
    if (gather8 || f) unsetenv("AF3_DISABLE_GG_QUAD");
    else setenv("AF3_DISABLE_GG_QUAD", "1", 1);
    if (!gout90::runGateGin(input, wo, pair, n, swap, col) ||
        col.transposedV != fl90::GATE_OUT.transposedV || !col.scaledV) exit(3);
#elif defined(BRIDGE_REF)
#ifdef CHECK_MIXED
    fl90::GATE_OUT.mixedKV = f ? reinterpret_cast<uint8_t*>(a.out) + count * 128 : nullptr;
#endif
    auto launch = f ? gout90::runGateGin : bridge_ref::runGateGin;
    if (!launch(gathered, wo, pair, n, swap, col)) exit(3);
#ifdef CHECK_MIXED
    if (bool(col.mixedKV) != bool(f) || col.biasT != (f && !swap)) exit(3);
#endif
#else
    if (f ? !gout90::runGateGin(gathered, wo, pair, n, swap, col)
          : !gout90::run(true, gathered, wo, nullptr, pair, n, 0, count, false)) exit(3);
    const bool tr = true;
#endif
#else
    tout90::FuseGin gg{true, false, fp8, fp8, g, b, wq, wb, a.out, a.bias, 4, stride, qs};
#ifdef CHECK_ROW_FOLD
    tout90::foldRow = f;
    if (!tout90::runGated<>(true, prod, g, b, g, b, wo, wg, pair, n, np, nullptr, nullptr, &gg) || !gg.done)
      exit(3);
#elif defined(TOUT_REF)
#ifdef CHECK_ROW_LAYOUT
    tout90::foldRow = toutbase::foldRow = true;
#ifdef LF_AF3_RING
    rowV = separate[f];
#endif
#endif
#ifdef CHECK_MIXED
    tout90::foldRow = toutbase::foldRow = true;
#endif
    auto launch = f ? tout90::runGated<> : toutbase::runGated<>;
    if (!launch(true, prod, g, b, g, b, wo, wg, pair, n, np, nullptr, nullptr, &gg) || !gg.done)
      exit(3);
#ifdef CHECK_MIXED
    if (bool(gg.mixedKV) != bool(f)) exit(3);
#endif
#ifdef CHECK_HALF_KV
    const auto* suffix = reinterpret_cast<const uint8_t*>(a.out) + count * 256;
    if (gg.packed16 != (f ? suffix : nullptr)) exit(3);
#endif
#if defined(CHECK_ROW_LAYOUT) && defined(LF_AF3_RING)
    const auto* suffix = reinterpret_cast<const uint8_t*>(a.out) + count * 128;
    if (gg.transposedV != (packed ? suffix : rowV)) {
      fprintf(stderr, "Unexpected row layout on arm %d at n=%d\n", f, n);
      exit(3);
    }
#endif
#else
    const bool tr = false, swap = false;
    if (!tout90::runGated(true, prod, g, b, g, b, wo, wg, pair, n, np, nullptr, nullptr, f ? &gg : nullptr) ||
        gg.done != bool(f))
      exit(3);
#endif
#endif
#if !defined(CHECK_QUAD) && !defined(BRIDGE_REF) && !defined(TOUT_REF) && !defined(CHECK_ROW_FOLD)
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
#ifdef CHECK_RING
    const auto hooks = FORGET_HOOKS.size();
#endif
    run(f);
#ifdef CHECK_RING
    // Each ring packer registers its weight cache once, on first use.
    if (FORGET_HOOKS.size() == hooks) {
      fprintf(stderr, "Column ring bypassed on arm %d at n=%d.\n", f, n);
      exit(5);
    }
#endif
  }
  CK(cudaDeviceSynchronize());
  const auto dp = diff(pair[0], pair[1], count * 256);
#ifdef CHECK_CHAIN
  const auto da = diff(left[0], left[1], bytes), db = diff(right[0], right[1], bytes);
  printf("n=%d bits=%s diff pair=%zu a=%zu b=%zu ", n, argv[2], dp, da, db);
  if (dp || da || db) {
#elif defined(CHECK_COLUMN)
  printf("n=%d bits=%s column diff pair=%zu ", n, argv[2], dp);
  if (dp) {
#else
#if defined(CHECK_HALF_KV) || defined(CHECK_MIXED)
  unsigned* bad = alloc<unsigned>(1);
#ifdef CHECK_MIXED
  compareMixed<<<2048, 256>>>(arm[0].out, arm[1].out, n, bad);
#else
  compareHalfKV<<<2048, 256>>>(arm[0].out, arm[1].out, n, bad);
#endif
  CK(cudaGetLastError());
  unsigned h;
  CK(cudaMemcpy(&h, bad, sizeof(h), cudaMemcpyDeviceToHost));
  CK(cudaFree(bad));
  size_t dq = h;  // Mismatch bits 0, 1 and 2 correspond to Q, K and V.
#else
  auto dq = diff(arm[0].out, arm[1].out, qsize * 2);
#endif
#if defined(CHECK_ROW_LAYOUT) && defined(LF_AF3_RING)
  if (rowBytes) dq += diff(separate[0], separate[1], rowBytes);
  separate[1] = separate[0];
#endif
#if defined(CHECK_MIXED) && defined(CHECK_BRIDGE)
  std::vector<uint16_t> ref(bsize), val(bsize);
  CK(cudaMemcpy(ref.data(), arm[0].bias, bsize * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(val.data(), arm[1].bias, bsize * 2, cudaMemcpyDeviceToHost));
  size_t db = 0;
  for (int h = 0; h < 4; ++h) for (int i = 0; i < n; ++i) for (int j = 0; j < stride; ++j) {
    const int t = (h * n + i) * stride + j;
    db += ref[t] != val[swap || j >= n ? t : (h * n + j) * stride + i];
  }
#else
  const auto db = diff(arm[0].bias, arm[1].bias, bsize * 2);
#endif
  printf("n=%d bits=%s diff pair=%zu qkv=%zu bias=%zu ", n, argv[2], dp, dq, db);
#ifdef CHECK_QUAD
  // Only the second LayerNorm changes order. Keep the updated pair
  // exact and detect a bypassed dispatch or a large layout error.
  if (gather8 ? (dp || dq || db) : (dp || !dq || !db || dq > count * 384 / 1000 || db > bsize * 2 / 1000)) {
#elif defined(CHECK_ROW_FOLD)
  const double ep = relativeError(pair[0], pair[1], count * 128);
  const double eb = relativeError(arm[0].bias, arm[1].bias, bsize);
  double eq[3];
  for (int j = 0; j < 3; ++j) {
    const half* a = arm[0].out + 128 * j;
    const half* b = arm[1].out + 128 * j;
    eq[j] = fp8 && j < 2
        ? relativeError(reinterpret_cast<const __nv_fp8_e4m3*>(a), reinterpret_cast<const __nv_fp8_e4m3*>(b),
                        (count - 1) * 1024 + 128, 1024, 128)
        : relativeError(a, b, (count - 1) * 512 + 128, 512, 128);
  }
  printf("relative L2 pair=%.6f bias=%.6f Q/K/V=%.6f/%.6f/%.6f ", ep, eb, eq[0], eq[1], eq[2]);
  // Timing probe only. Use seedspread.py for numerical acceptance.
  if (!std::isfinite(ep + eb + eq[0] + eq[1] + eq[2]) ||
      ((n < 200 || n > (fp8 ? 800 : 272)) && (dp || dq || db))) {
#else
  if (dp || dq || db) {
#endif
#endif
    puts("FAILED");
    return 1;
  }
#ifndef CHECK_COLUMN
  if (const char* value = getenv("PROBE_REPEAT")) {
    const long reps = strtol(value, &endptr, 10);
    if (*endptr || reps < 1 || reps > 1000000) return 2;
    unsigned *bad, host[3];
    CK(cudaMalloc(&bad, sizeof host));
    CK(cudaMemset(bad, 0xff, sizeof host));
    auto compare = [&](int slot, const void* a, const void* b, size_t size) {
      if (size % 16) exit(2);
      compareReplay<<<456, 256, 0, STREAM>>>(static_cast<const uint4*>(a), static_cast<const uint4*>(b),
                                              size / 16, bad + slot);
    };
    for (int i = 1; i <= reps; ++i) {
      CK(cudaMemcpyAsync(pair[1], x, count * 256, cudaMemcpyDeviceToDevice, STREAM));
      run(1);
      compare(0, pair[0], pair[1], count * 256);
      compare(1, arm[0].out, arm[1].out, qsize * 2);
      compare(2, arm[0].bias, arm[1].bias, bsize * 2);
      if (i % 128 == 0 || i == reps) {
        CK(cudaMemcpy(host, bad, sizeof host, cudaMemcpyDeviceToHost));
        if (host[0] != ~0u || host[1] != ~0u || host[2] != ~0u) {
          printf("failed by replay %d, first mismatched 16-byte blocks (unchanged = -1) pair=%d qkv=%d bias=%d\n",
                 i, int(host[0]), int(host[1]), int(host[2]));
          return 1;
        }
      }
    }
    CK(cudaFree(bad));
    printf("%ld clean replays\n", reps);
    return 0;
  }
#endif
  // Check disjoint buffers first. Time both arms at the same addresses
  // so allocator placement cannot masquerade as an L2 policy benefit.
  pair[1] = pair[0];
#ifdef CHECK_CHAIN
  left[1] = left[0];
  right[1] = right[0];
#elif !defined(CHECK_COLUMN)
  arm[1] = arm[0];
#endif
  benchmark([&](int f) { CK(cudaMemcpy(pair[f], x, count * 256, cudaMemcpyDeviceToDevice)); }, run);
#endif
}

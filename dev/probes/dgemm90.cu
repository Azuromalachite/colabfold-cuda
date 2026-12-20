// H100 AF3 diffusion projection probe, microseconds per call.
// nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/dg
// Add -DPROBE_WAVE152 for the half output and down projections at 1280..1344 padded rows.
// Add -DPROBE_MIX144 with -DPROBE_QKV144 to include mixed V/gate at 1888+ rows.
// With both mix flags, PROBE_VT_TOKENS=1000 /tmp/dg 5008 3072 768
// checks transposed E4M3 V against cuBLAS and guards the padded tail.
// Set PROBE_SCALED_VT=1 with the same flags and tokens to check scaled
// FP8 QKVG. AF3_DISABLE_VT_WIDE=1 selects the 16-bit V store control.
// Add -DPROBE_QKV144 to check transposed QKVG against cuBLAS (3008 3072 768).
// Add -DPROBE_SHORT for 200-token QKVG or output (1008 3072 768 or 1008 768 768).
// Add -DPROBE_QKV to compare persistent QKVG against cuBLAS at 1312, 2624, 3920 and 6528 rows.
// for shape in '768 768' '768 1536' '3072 768'; do /tmp/dg 1312 $shape; done
// M = round_up(5 * tokens, 16). Labels give warpgroups x rows and pipeline stages.
// Floors use the local 114-SM F16 MAC and HBM rates, excluding launch time.
// Each arm must match cuBLAS bytes before capture. Exit 1 flags any difference.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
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
#if defined(PROBE_QKV) || defined(PROBE_WAVE152) || defined(PROBE_SHORT) || defined(PROBE_QKV144)
#define LF_TLS
#include <cuda_fp8.h>
#include <map>
#include <tuple>
namespace tri90 {
int smCount() { return 114; }
float absMaxH(const half*, size_t);
}
static std::vector<void(*)()> FORGET_HOOKS;
template<class T> T* wpool(size_t);
#include "../../af3/src/diffpdl.cuh"
#include "../../af3/src/upswiglu90.cuh"
#endif
#include "../../af3/src/denoisegemm90.cuh"
#ifdef PROBE_HALF_ACC
#include "half.cuh"
#include <cmath>
#include "board_energy.cuh"
#endif
using namespace dgemm90;
using Call = void (*)(const half*, const half*, half*, int, int, int);
struct Arm {
  const char* name;
  Call run;
  cudaGraphExec_t exec{};
  std::vector<float> times;
};
static cublasHandle_t H;
static void ref(const half* x, const half* w, half* y, int m, int n, int k) {
  float a = 1, b = 0;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &a, w, CUDA_R_16F, n, x, CUDA_R_16F, k, &b, y, CUDA_R_16F, n,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#define ARM(a, b, c) {#a "x" #b "s" #c, launchF16Ct<a, b, c, 1>}
int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s padded_rows out_channels in_channels\n", argv[0]);
    return 2;
  }
  int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
#ifdef PROBE_QKV144
  constexpr int maxRows = 20480;
#else
  constexpr int maxRows = 7200;
#endif
  if (M <= 0 || M > maxRows || M % 16 || !((N == 768 && (K == 768 || K == 1536)) || (N == 3072 && K == 768))) return 2;
  CK(cudaStreamCreate(&STREAM));
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
#if defined(PROBE_WAVE152)
  if (N != 768 || M < 1280 || M > 1344) return 2;
  // Select the weight-prefetch kernel on both arms. Leave the
  // launches serialized here. diff_chain.cu exercises graph overlap.
  diffpdl::specialized = true;
  auto fixed = [](const half* x, const half* w, half* y, int rows, int, int k) {
    if (k == 768) launchWave<152, 768>(x, w, y, rows);
    else launchWave<152, 1536>(x, w, y, rows);
  };
  std::vector<Arm> arms = {{"cublas", ref}, ARM(1, 152, 8), {"fixed152", fixed}};
#elif defined(PROBE_QKV144)
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
#ifdef PROBE_MIX144
  const int minRows = getenv("PROBE_SCALED_VT") ? 880 : 1008;
#else
  constexpr int minRows = 1008;
#endif
  if (M < minRows || N != 3072 || K != 768 || sms != 114) return 2;
  auto transpose = [](const half* x, const half* w, half* y, int rows, int, int) {
    launchQkv144(x, w, y, rows);
  };
  std::vector<Arm> arms = {{"cublas", ref}, {"transpose144", transpose}};
#elif defined(PROBE_SHORT)
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  if (K != 768 || sms != 114 || M <= (N == 3072 ? 864 : 896) || M > 1008) return 2;
  auto dispatch = [](const half* x, const half* w, half* y, int rows, int cols, int) {
    if (cols == 3072) runF16Qkv(x, w, y, rows);
    else runF16Out(x, w, y, rows);
  };
  std::vector<Arm> arms = {{"cublas", ref}};
  if (N == 3072) {
    arms.push_back(ARM(2, 256, 4));
    arms.push_back(ARM(3, 144, 5));
  } else {
    arms.push_back(ARM(1, 128, 6));
    arms.push_back(ARM(1, 112, 8));
  }
  arms.push_back({"short", dispatch});
#elif defined(PROBE_QKV)
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  if (N != 3072 || K != 768 || sms != 114) return 2;
  if (getenv("PROBE_OCCUPANCY")) {
    constexpr int bytes = 4 * 384 * 128 + 128;
    CK(cudaFuncSetAttribute(tokenProductK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, tokenProductK<false>));
    int blocks;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, tokenProductK<false>, 512, bytes));
    printf("registers %d, dynamic bytes %d, active blocks/SM %d\n", attr.numRegs, bytes, blocks);
    for (unsigned size : {1, 2, 4, 8}) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(sms * 8);
      cfg.blockDim = dim3(512);
      cfg.dynamicSmemBytes = bytes;
      cudaLaunchAttribute cluster{};
      cluster.id = cudaLaunchAttributeClusterDimension;
      cluster.val.clusterDim = {size, 1, 1};
      cfg.attrs = &cluster;
      cfg.numAttrs = 1;
      int active;
      CK(cudaOccupancyMaxActiveClusters(&active, tokenProductK<false>, &cfg));
      printf("%u blocks/cluster, %d active clusters, %u active blocks\n", size, active, size * active);
    }
  }
  auto persist = [](const half* x, const half* w, half* y, int rows, int, int) {
    if (rows > 8 * 152 && rows <= 7 * 192) {
      diffpdl::Scope overlap(true);
      launchTokenProduct<false, true>(x, w, y, rows);
    } else launchTokenProduct<false>(x, w, y, rows);
  };
  std::vector<Arm> arms = {{"cublas", ref}, {"persist192", persist}};
#elif defined(PROBE_HALF_ACC)
#define HARM(a, b, c, mb) {"h" #a "x" #b "s" #c, hgemm90::launchF16Ct<a, b, c, mb>}
  std::vector<Arm> arms = {{"cublas", ref}, ARM(1, 152, 8), HARM(1, 152, 8, 1),
                           ARM(1, 192, 5), HARM(1, 192, 5, 1), ARM(2, 256, 4), HARM(2, 256, 4, 1),
                           ARM(3, 144, 5), HARM(3, 144, 5, 1), ARM(3, 192, 4),
                           HARM(1, 152, 4, 2), HARM(2, 128, 3, 2), HARM(3, 192, 4, 1), HARM(3, 256, 4, 1)};
#else
  std::vector<Arm> arms = {{"cublas", ref}, ARM(1, 152, 5), ARM(1, 152, 6), ARM(1, 152, 7),
                           ARM(1, 152, 8),  ARM(2, 152, 6), ARM(1, 192, 5), ARM(3, 192, 4)};
#endif
  // Rotate through 24 disjoint input and weight buffers as in the token blocks.
  const int R = 24;
  bool matched = true;
  size_t X = size_t(M) * K, W = size_t(N) * K, Y = size_t(M) * N;
  auto alloc = [](size_t count) {
    half* p;
    CK(cudaMalloc(&p, count * 2));
    return p;
  };
  // Catch a direct store escaping the last partially filled tile.
  const size_t guard = 192 * N;
  auto x = alloc(X * R), w = alloc(W * R), wt = alloc(W * R), y = alloc(Y + guard);
#ifdef PROBE_MIX144
  const bool scaled = getenv("PROBE_SCALED_VT") != nullptr;
  const char* tokens = getenv("PROBE_VT_TOKENS");
  const int n = tokens ? atoi(tokens) : 0;
  if (M < (scaled ? 880 : 1888) || K != 768 || N != 3072) return 2;
  const size_t weights = scaled ? W : W / 2;
  uint8_t *x8, *w8;
  CK(cudaMalloc(&x8, X * R));
  CK(cudaMalloc(&w8, weights * R));
  std::vector<uint8_t> v(X), vg(weights);
  float *xs = nullptr, *ws = nullptr;
  std::vector<float> sx, sw;
  if (scaled) {
    if (!tokens) return 2;
    arms.resize(1);  // Only the cuBLAS reference and the scaled kernel.
    for (int i = 0; i < M; ++i) sx.push_back(1.f / (8 << ((i * 17 + i / 7) % 4)));
    for (int i = 0; i < N; ++i) sw.push_back(1.f / (8 << ((i * 19 + i / 11) % 4)));
    CK(cudaMalloc(&xs, M * sizeof(float)));
    CK(cudaMalloc(&ws, N * sizeof(float)));
    CK(cudaMemcpy(xs, sx.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ws, sw.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  } else arms.push_back({"mixed144", nullptr});
  uint8_t* vt = nullptr;
  size_t vtBytes = 0;
  if (tokens) {
    if (n < (scaled ? 176 : 384) || n > 1400 || n % 8 || M != ((5 * n + 15) & ~15)) return 2;
    vtBytes = 5 * 16 * ((n + 63) / 64) * 3072;
    CK(cudaMalloc(&vt, vtBytes + guard));
    CK(cudaMemsetAsync(vt, 0x7f, vtBytes + guard, STREAM));
    arms.push_back({scaled ? "vtScaled" : "vt144", nullptr});
  }
#endif
  std::mt19937 g(114);
  std::vector<half> a(X), b(W), t(W), base(Y), got(Y);
#ifdef PROBE_MIX144
  // Small binary fractions exact in both formats isolate layout, scaling
  // and ring phase bugs. Check rounding effects in full model runs.
  // For the VT check keep products small enough to avoid double
  // rounding through the half reference before the E4M3 conversion.
  const int radius = tokens ? 3 : 7;
  auto rnd = [&]() { return __float2half(float(int(g() % (2 * radius + 1)) - radius) / 64.f); };
#else
  auto rnd = [&]() { return __float2half(std::uniform_real_distribution<float>(-0.125f, 0.125f)(g)); };
#endif
  for (auto& v : a) v = rnd();
  for (int i = 0; i < K; ++i)
    for (int j = 0; j < N; ++j) {
#ifdef PROBE_QKV
      // Transpose the four lanes and four output pairs within each group of 32.
      const int dest = j / 32 * 32 + j % 8 / 2 * 8 + j % 32 / 8 * 2 + j % 2;
#else
      const int dest = j;
#endif
      t[dest * K + i] = b[i * N + j] = rnd();
    }
#ifdef PROBE_MIX144
  for (size_t i = 0; i < X; ++i) v[i] = __nv_fp8_e4m3(float(a[i]) / (scaled ? sx[i / K] : 1.f / 16)).__x;
  for (size_t i = 0; i < weights; ++i)
    vg[i] = __nv_fp8_e4m3(float(t[i + (W - weights)]) / (scaled ? sw[i / K] : 1.f / 16)).__x;
#endif
  for (int i = 0; i < R; ++i) {
#ifdef PROBE_MIX144
    CK(cudaMemcpy(x8 + i * X, v.data(), X, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w8 + i * weights, vg.data(), weights, cudaMemcpyHostToDevice));
#endif
    CK(cudaMemcpy(x + i * X, a.data(), 2 * X, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w + i * W, b.data(), 2 * W, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(wt + i * W, t.data(), 2 * W, cudaMemcpyHostToDevice));
  }
  for (auto& arm : arms) {
    auto call = [&](int i) {
#ifdef PROBE_MIX144
      if (scaled && !arm.run)
        return launchScaledQkv144<true>(x8 + i * X, w8 + i * W, xs, ws, y, M, vt, n);
      if (!arm.run && arm.name[0] == 'v')
        return launchMixedQkv144<true>(x + i * X, wt + i * W, x8 + i * X, w8 + i * W / 2, y, M, 1.f / 256, vt, n);
      if (!arm.run) return launchMixedQkv144(x + i * X, wt + i * W, x8 + i * X, w8 + i * W / 2, y, M, 1.f / 256);
#endif
      arm.run(x + i * X, (arm.run == ref ? w : wt) + i * W, y, M, N, K);
    };
    CK(cudaMemsetAsync(y, 0xff, (Y + guard) * 2, STREAM));
    call(0);
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemcpy(got.data(), y, 2 * Y, cudaMemcpyDeviceToHost));
    std::vector<unsigned char> tail(guard * 2);
    CK(cudaMemcpy(tail.data(), y + Y, tail.size(), cudaMemcpyDeviceToHost));
    for (auto v : tail) if (v != 0xff) {
      fprintf(stderr, "%s wrote past row %d\n", arm.name, M);
      return 1;
    }
#ifdef PROBE_MIX144
    if (!arm.run && arm.name[0] == 'v') {
      // Decode the consumer layout independently of the projection's
      // register order. Guard bytes include all unwritten key positions.
      std::vector<uint8_t> packed(vtBytes + guard);
      CK(cudaMemcpy(packed.data(), vt, packed.size(), cudaMemcpyDeviceToHost));
      const int nt = (n + 63) / 64;
      for (size_t i = 0; i < packed.size(); ++i) {
        const int row = i / 3072 % nt * 64 + i / 128 % 4 * 16 + i / 4 % 4 * 2 + i % 2 + i / 2 % 2 * 8;
        const int col = i / 3072 / nt % 16 * 48 + i / 512 % 6 * 8 + i / 16 % 8;
        uint8_t expected = 0x7f;
        if (i < vtBytes && row < n) {
          const int sample = i / 3072 / nt / 16;
          expected = __nv_fp8_e4m3(float(base[(sample * n + row) * N + 1536 + col]) / 16.f).__x;
        }
        if (packed[i] != expected) {
          fprintf(stderr, "VT byte %zu expected %u got %u\n", i, expected, packed[i]);
          return 1;
        }
      }
      for (int r = 0; r < M; ++r)
        for (int c = 1536; c < 2304; ++c) {
          if (memcmp(&got[r * N + c], "\xff\xff", 2)) return 1;
          got[r * N + c] = base[r * N + c];
        }
    }
#endif
    if (arm.run == ref) base = got;
    if (memcmp(base.data(), got.data(), Y * 2)) {
#ifdef PROBE_HALF_ACC
      if (arm.name[0] == 'h') {
        double err = 0, norm = 0;
        for (size_t i = 0; i < Y; ++i) {
          const double v = __half2float(base[i]), e = __half2float(got[i]) - v;
          err += e*e;
          norm += v*v;
        }
        printf("%s relative_rms=%.7f\n", arm.name, std::sqrt(err/norm));
        if (!std::isfinite(err) || !norm) return 2;
        // Report the error. Only full model tests can accept an approximation.
      } else
#endif
      { matched = false; }
      size_t c = 0;
      for (size_t i = 0; i < Y; ++i) c += memcmp(&base[i], &got[i], 2) != 0;
      printf("%s mismatches=%zu/%zu\n", arm.name, c, Y);
    }
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < R; ++i) call(i);
    CK(cudaStreamEndCapture(STREAM, &graph));
    CK(cudaGraphInstantiate(&arm.exec, graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  cudaEvent_t e, f;
  CK(cudaEventCreate(&e));
  CK(cudaEventCreate(&f));
  for (int r = 0; r < 17; ++r)
    for (int j = 0; j < (int)arms.size(); ++j) {
      auto& arm = arms[(j + r) % arms.size()];
      CK(cudaEventRecord(e, STREAM));
      for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(arm.exec, STREAM));
      CK(cudaEventRecord(f, STREAM));
      CK(cudaEventSynchronize(f));
      float ms;
      CK(cudaEventElapsedTime(&ms, e, f));
      if (r >= 2) arm.times.push_back(ms * 1000 / (R * 5));
    }
  double tensor = (double)M * N * K / 371.6e6;
  double stream = (X + W) * 2 / 1.949e6 + Y * 2 / 1.986e6;
#ifdef PROBE_MIX144
  if (scaled) {
    // FP8 inputs, half Q/K/gate, transposed FP8 values for live rows.
    tensor = 2. * M * N * K / 1391e6;
    stream = (X + W) / 1.949e6 + (M * 2304 * 2 + n * 5 * 768) / 1.986e6;
  }
#endif
  printf("%d %d %d tensor %.2f stream %.2f", M, N, K, tensor, stream);
  for (auto& arm : arms) {
    std::sort(arm.times.begin(), arm.times.end());
    printf(" %s %.2f", arm.name, arm.times[7]);
  }
  puts("");
#ifdef PROBE_HALF_ACC
  if (const char* value = getenv("PROBE_ENERGY_REPEATS")) {
    const int count = atoi(value);
    if (count < 1) return 2;
    bool warm = true;
    for (int j : {1, 1, 2, 2, 1, 2, 1, 1, 2}) {
      auto& arm = arms[j];
      const double before = energy();
      CK(cudaEventRecord(e, STREAM));
      for (int i = 0; i < count; ++i) CK(cudaGraphLaunch(arm.exec, STREAM));
      CK(cudaEventRecord(f, STREAM));
      CK(cudaEventSynchronize(f));
      const double mj = energy() - before;
      float ms;
      CK(cudaEventElapsedTime(&ms, e, f));
      const double calls = double(count) * R;
      printf("%s %s %.4f us %.4f mJ %.1f W\n", warm ? "warm" : "energy", arm.name,
             ms*1000/calls, mj/calls, mj/ms);
      warm = false;
    }
  }
#endif
  return matched ? 0 : 1;
}

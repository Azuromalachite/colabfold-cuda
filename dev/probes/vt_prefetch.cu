// Compare two and four bias slots in five-sample token attention on H100.
// With --six, compare packed Q/K in the three-query and six-warpgroup grids.
// With --short, replay the 64 and 112 block schedules with half Q/K in CUDA graphs.
// nvcc -O1 -arch=sm_90a -std=c++17 --use_fast_math --split-compile 16 --default-stream per-thread \
//   dev/probes/vt_prefetch.cu -lcublas -lcublasLt -ldl -o /tmp/vt_prefetch
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"

int main(int argc, char** argv) {
  const bool six = argc == 2 && !strcmp(argv[1], "--six");
  const bool small = argc == 2 && !strcmp(argv[1], "--short");
  if (argc != 1 && !six && !small) return 2;
  CK(cudaStreamCreate(&STREAM));
  const size_t limit = six ? 1400 : 1208, samples = 5, heads = 16, width = heads * 48;
  const size_t elements = limit * samples * width;
  const size_t tiles = (limit + 63) / 64;
  half *qkvg, *bias, *out;
  uint8_t *vt;
  std::vector<half> x(elements * 4), b(heads * limit * limit);
  std::vector<uint8_t> v(samples * heads * tiles * 3072);
  uint64_t seed = 123;
  auto random = [&]() { return (seed = seed * 6364136223846793005ull + 1) >> 40; };
  auto uniform = [&]() { return __float2half((int(random()) - 8388608) / 8388608.f); };
  for (auto& z : x) z = uniform();
  for (auto& z : b) z = uniform();
  for (auto& z : v) z = random() & 0xb7;  // finite E4M3, including padded lanes
  CK(cudaMalloc(&qkvg, x.size() * sizeof(half)));
  CK(cudaMalloc(&bias, b.size() * sizeof(half)));
  CK(cudaMalloc(&out, elements));
  CK(cudaMalloc(&vt, v.size()));
  CK(cudaMemcpyAsync(qkvg, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(bias, b.data(), b.size() * sizeof(half), cudaMemcpyHostToDevice, STREAM));
  std::vector<uint8_t> packed;
  if (six) {
    packed.resize(limit * samples * 2048);
    for (auto& z : packed) z = random() & 0xb7;
    // The projected Q/K heads have 48 live channels and 16 padding bytes.
    for (size_t i = 48; i < packed.size(); i += 64) memset(packed.data() + i, 0, 16);
    CK(cudaMalloc(&tk90::vtQK, packed.size()));
    CK(cudaMemcpyAsync(tk90::vtQK, packed.data(), packed.size(), cudaMemcpyHostToDevice, STREAM));
    tk90::vtBiasReady = true;
    unsetenv("AF3_DISABLE_VT_PREFETCH");
  }
  float* qBias = nullptr;
  if (small) {
    tk90::vtBiasReady = true;
    CK(cudaMalloc(&qBias, width * sizeof(float)));
    CK(cudaMemsetAsync(qBias, 0x3c, width * sizeof(float), STREAM));
  }
  tk90::vtInput = vt;
  tk90::TOK90_E8 = 2;
  tk90::linearPV = true;
  cudaEvent_t a, bEnd;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&bEnd));
  const std::vector<int> sizes = small ? std::vector<int>{192,200,208,216,400} : six
      ? std::vector<int>{984,992,1000,1008,1384,1392,1400}
      : std::vector<int>{384,392,400,584,592,600,784,792,800,984,992,1000,1008,1184,1192,1200,1208};
  for (int n : sizes) {
    const size_t size = n * samples * width;
    std::vector<uint8_t> ref, tmp(size);
    CK(cudaMemcpyAsync(vt, v.data(), v.size(), cudaMemcpyHostToDevice, STREAM));
    bool paired = false;
    auto go = [&]() { (paired ? tk90::runSix : tk90::runVT)(qkvg, bias, n, out, n, heads, samples, 1.f / sqrtf(48.f), qBias); };
    auto read = [&]() {
      CK(cudaMemcpyAsync(tmp.data(), out, size, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
    };
    for (int arm : {0,1,1,0,1,0,0,1}) {
      if (small) {
        if (arm) unsetenv("AF3_DISABLE_SHORT_VT112");
        else setenv("AF3_DISABLE_SHORT_VT112", "1", 1);
      } else if (six) paired = arm;
      else if (arm) unsetenv("AF3_DISABLE_VT_PREFETCH");
      else setenv("AF3_DISABLE_VT_PREFETCH", "1", 1);
      CK(cudaMemsetAsync(out, arm ? 0xad : 0xfe, size, STREAM));
      go();
      const int repeats = small ? 400 : 80;
      cudaGraphExec_t exec = nullptr;
      if (small) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 20; ++i) go();
        CK(cudaStreamEndCapture(STREAM, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphDestroy(graph));
        CK(cudaGraphLaunch(exec, STREAM));
      }
      CK(cudaEventRecord(a, STREAM));
      if (small) {
        for (int i = 0; i < repeats / 20; ++i) CK(cudaGraphLaunch(exec, STREAM));
      } else {
        for (int i = 0; i < repeats; ++i) go();
      }
      CK(cudaEventRecord(bEnd, STREAM));
      read();
      if (exec) CK(cudaGraphExecDestroy(exec));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, bEnd));
      if (ref.empty()) ref = tmp;
      if (ref != tmp) {
        fprintf(stderr, "output mismatch at n=%d arm=%d\n", n, arm);
        return 1;
      }
      printf("%d %d %.3f\n", n, arm, ms * 1000 / repeats);
    }
    if (six) {
      // Removing Q/K must affect the result even with the bias still present.
      CK(cudaMemsetAsync(tk90::vtQK, 0, packed.size(), STREAM));
      go();
      read();
      if (ref == tmp) {
        fprintf(stderr, "zeroing packed Q/K had no effect at n=%d\n", n);
        return 1;
      }
      CK(cudaMemcpyAsync(tk90::vtQK, packed.data(), packed.size(), cudaMemcpyHostToDevice, STREAM));
    }
    // A disconnected value buffer or constant output would also compare equal.
    CK(cudaMemsetAsync(vt, 0, v.size(), STREAM));
    go();
    read();
    if (ref == tmp) {
      fprintf(stderr, "zeroing V had no effect at n=%d\n", n);
      return 1;
    }
  }
}

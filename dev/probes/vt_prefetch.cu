// Compare two and four bias slots in five-sample token attention on H100.
// nvcc -O1 -arch=sm_90a -std=c++17 --use_fast_math --split-compile 16 --default-stream per-thread \
//   dev/probes/vt_prefetch.cu -lcublas -lcublasLt -ldl -o /tmp/vt_prefetch
#include "../../af3/src/common.cuh"
#include "../../af3/src/diffpdl.cuh"
#define LF_AF3_RING
#include "../../af3/src/flash.cuh"

int main() {
  CK(cudaStreamCreate(&STREAM));
  constexpr size_t limit = 1208, samples = 5, heads = 16, width = heads * 48;
  constexpr size_t elements = limit * samples * width;
  constexpr size_t tiles = (limit + 63) / 64;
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
  tk90::vtInput = vt;
  tk90::TOK90_E8 = 2;
  tk90::linearPV = true;
  cudaEvent_t a, bEnd;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&bEnd));
  for (int n : {384,392,400,584,592,600,784,792,800,984,992,1000,1008,1184,1192,1200,1208}) {
    const size_t size = n * samples * width;
    std::vector<uint8_t> ref, tmp(size);
    CK(cudaMemcpyAsync(vt, v.data(), v.size(), cudaMemcpyHostToDevice, STREAM));
    auto go = [&]() { tk90::runVT(qkvg, bias, n, out, n, heads, samples, 1.f / sqrtf(48.f), nullptr); };
    auto read = [&]() {
      CK(cudaMemcpyAsync(tmp.data(), out, size, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
    };
    for (int arm : {0,1,1,0,1,0,0,1}) {
      if (arm) unsetenv("AF3_DISABLE_VT_PREFETCH");
      else setenv("AF3_DISABLE_VT_PREFETCH", "1", 1);
      CK(cudaMemsetAsync(out, arm ? 0xad : 0xfe, size, STREAM));
      go();
      CK(cudaEventRecord(a, STREAM));
      constexpr int repeats = 80;
      for (int i = 0; i < repeats; ++i) go();
      CK(cudaEventRecord(bEnd, STREAM));
      read();
      float ms;
      CK(cudaEventElapsedTime(&ms, a, bEnd));
      if (ref.empty()) ref = tmp;
      if (ref != tmp) {
        fprintf(stderr, "output mismatch at n=%d arm=%d\n", n, arm);
        return 1;
      }
      printf("%d %d %.3f\n", n, arm, ms * 1000 / repeats);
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

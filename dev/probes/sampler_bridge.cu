// Inputs are synthetic. Counts are dense slots per sample. The five
// samples share the gather map and have independent updates and seeds.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "original.cuh"
#include "sampler_bridge.cuh"

#define CK(expr) do { auto err = (expr); if (err != cudaSuccess) { \
  fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(err)); exit(2); } } while (0)

template<class T> T* device(const std::vector<T>& v) {
  T* p;
  CK(cudaMalloc(&p, v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

struct Replay {
  cudaGraphExec_t exec;
  std::vector<float> times;
  template<class F> void capture(cudaStream_t st, F body) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  void time(cudaStream_t st, bool record) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < 200; ++i) CK(cudaGraphLaunch(exec, st));
    CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    if (record) times.push_back(ms * 1000 / 200);
  }
  float median() {
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
  }
};

int main(int argc, char** argv) {
  const int ns = 5, atoms = argc == 2 ? std::atoi(argv[1]) : 0;
  if (atoms < 1536 || atoms > 65536) return 2;
  const int count = 3 * atoms * ns, queries = (atoms + 2) / 3;
  std::mt19937 rng(114);
  auto values = [&](int size) {
    std::vector<float> v(size);
    for (auto& x : v) x = std::uniform_real_distribution<float>(-5, 5)(rng);
    return device(v);
  };
  std::vector<float> valid(atoms), gather(atoms);
  std::vector<int> idx(atoms);
  for (int i = 0; i < atoms; ++i) {
    valid[i] = i % 24 < 8;
    gather[i] = valid[i] && i % 71;
    idx[i] = gather[i] ? (i / 24 * 8 + i % 24) % queries : -1;
  }
  Gather map{device(idx), device(gather), atoms};
  auto mask = device(valid), upd = values(queries * ns * 3), noise = values(count), rot = values(ns * 12);
  auto x = values(count), tmp = values(count), out = values(count), next = values(count), scaled = values(count);
  auto parts = device(std::vector<float4>(ns * 32));
  auto cent = values(3 * ns), level = device<float>({2.013f});
  auto seeds = device<uint64_t>({11, 23, 55, 108, 76});
  const float coef = -0.083173f;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  Replay ref, test;
  ref.capture(st, [&] {
    convertK<<<(count+255)/256, 256, 0, st>>>(map.idx, map.mask, upd, tmp, atoms, 3, queries, ns);
    denoiseOutK<<<(atoms*ns+255)/256, 256, 0, st>>>(noise, tmp, mask, out, atoms*ns, atoms, level);
    eulerK<<<(count+255)/256, 256, 0, st>>>(x, noise, out, coef, count);
    centroidStepK<<<ns, 1024, 0, st>>>(x, mask, cent, atoms);
    augmentNoiseK<<<dim3((atoms+255)/256, ns), 256, 0, st>>>(x, next, mask, cent, rot, seeds, 9, .153f, atoms);
    scalePositionsK<<<(atoms*ns+255)/256, 256, 0, st>>>(next, mask, scaled, atoms*ns, atoms, level);
  });
  test.capture(st, [&] {
    samplerBridge::finishK<false><<<dim3(32, ns), 512, 0, st>>>(map, upd, noise, mask, x, parts, level, coef, atoms, queries);
    samplerBridge::startK<<<dim3((atoms+127)/128, ns), 128, 0, st>>>(x, next, scaled, mask, parts, rot, seeds, 9, .153f, atoms, level);
  });
  std::vector<float> expected(3 * count), got(3 * count);
  for (float sigma : {2000.f, 2.013f, 0.0064f}) {
    CK(cudaMemcpy(level, &sigma, 4, cudaMemcpyHostToDevice));
    for (bool fused : {false, true}) {
      auto& v = fused ? got : expected;
      CK(cudaMemsetAsync(next, 0xff, count*4, st));
      CK(cudaMemsetAsync(scaled, 0xff, count*4, st));
      CK(cudaGraphLaunch(fused ? test.exec : ref.exec, st));
      // The final step writes all positions, including padding.
      if (fused)
        samplerBridge::finishK<true><<<dim3((atoms+255)/256, ns), 256, 0, st>>>(map, upd, noise, mask, x, parts, level, coef, atoms, queries);
      else eulerK<<<(count+255)/256, 256, 0, st>>>(x, noise, out, coef, count);
      CK(cudaStreamSynchronize(st));
      CK(cudaMemcpy(v.data(), next, count*4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(v.data()+count, scaled, count*4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(v.data()+2*count, x, count*4, cudaMemcpyDeviceToHost));
    }
    if (memcmp(expected.data(), got.data(), expected.size()*4)) {
      fprintf(stderr, "mismatch at %d slots, sigma %g\n", atoms, sigma);
      return 1;
    }
  }
  for (int i = 0; i < 12; ++i) {
    (i % 2 ? ref : test).time(st, i > 0);
    (i % 2 ? test : ref).time(st, i > 0);
  }
  printf("%d slots byte-identical, original %.3f us, fused %.3f us\n", atoms, ref.median(), test.median());
  CK(cudaDeviceReset());
}

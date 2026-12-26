// CUDA regression test for OpenDDE 96-bin distogram breaks in distogramChangeK.
// Build from repo root:
//   nvcc -std=c++17 -O2 -arch=sm_86 -I. af3/test_distogram_change_96.cu -lcublas -lcublasLt -lcuda -lz -o /tmp/test_distogram_change_96
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "af3/src/trunk.cuh"

int main() {
  for (int bins : {64, 96}) {
    std::vector<float> l0(bins, -100.f), l1(bins, -100.f);
    l0[0] = 0.f;          // concentrated in first bin
    l1[bins - 1] = 0.f;   // concentrated in last bin
    float *dL = nullptr, *dPrev = nullptr;
    double *dAcc = nullptr;
    assert(cudaMalloc(&dL, bins * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&dPrev, sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&dAcc, sizeof(double)) == cudaSuccess);

    assert(cudaMemcpy(dL, l0.data(), bins * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemset(dAcc, 0, sizeof(double)) == cudaSuccess);
    distogramChangeK<<<1, 32>>>(dL, dPrev, dAcc, 1, bins, true);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    assert(cudaMemcpy(dL, l1.data(), bins * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemset(dAcc, 0, sizeof(double)) == cudaSuccess);
    distogramChangeK<<<1, 32>>>(dL, dPrev, dAcc, 1, bins, false);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    double sq = 0.0;
    assert(cudaMemcpy(&sq, dAcc, sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double got = std::sqrt(sq);
    const double want = bins == 96 ? (25.75 - 2.25) : (21.6875 - 2.3125);
    assert(std::fabs(got - want) < 1e-4);
    cudaFree(dL); cudaFree(dPrev); cudaFree(dAcc);
  }
  printf("distogramChangeK 64/96-bin breaks test passed\n");
  return 0;
}

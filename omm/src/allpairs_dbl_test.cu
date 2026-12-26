// CUDA regression test for double-precision allPairs nonbonded path (OmmForce.cu direct-order guard + nonbonded.cuh).
// nvcc -std=c++17 -O2 -arch=sm_86 omm/src/allpairs_dbl_test.cu -o /tmp/allpairs_dbl_test && /tmp/allpairs_dbl_test
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "nonbonded.cuh"

int main() {
  const int n = 4;
  omm::HostSystem hs;
  hs.n = n;
  hs.full = true;
  hs.box[0] = hs.box[1] = hs.box[2] = 5.0;
  hs.cutoff = 1.0;
  hs.tol = 1e-5;
  hs.q = {0.5, -0.5, 0.25, -0.25};
  hs.sig = {0.3, 0.3, 0.3, 0.3};
  hs.eps = {0.5, 0.5, 0.5, 0.5};
  hs.mass = {12.0, 12.0, 12.0, 12.0};
  hs.pos = {0.0, 0.0, 0.0,  0.4, 0.0, 0.0,  0.0, 0.5, 0.0,  0.4, 0.5, 0.3};

  omm::NonbondedParams prm;
  prm.allPairs = true;
  prm.allPairsCut = false;
  prm.dbl = true;

  omm::Nonbonded nb;
  nb.setup(hs, prm);

  float4 hpos[n];
  double4 hposD[n];
  for (int i = 0; i < n; ++i) {
    hpos[i] = make_float4((float)hs.pos[3 * i], (float)hs.pos[3 * i + 1], (float)hs.pos[3 * i + 2], (float)hs.q[i]);
    hposD[i] = make_double4(hs.pos[3 * i], hs.pos[3 * i + 1], hs.pos[3 * i + 2], hs.q[i]);
  }
  float4* d_pos = nullptr;
  double4* d_posD = nullptr;
  unsigned long long* d_force = nullptr;
  const int padded = 32;
  assert(cudaMalloc(&d_pos, n * sizeof(float4)) == cudaSuccess);
  assert(cudaMalloc(&d_posD, n * sizeof(double4)) == cudaSuccess);
  assert(cudaMalloc(&d_force, 3 * padded * sizeof(unsigned long long)) == cudaSuccess);
  assert(cudaMemcpy(d_pos, hpos, n * sizeof(float4), cudaMemcpyHostToDevice) == cudaSuccess);
  assert(cudaMemcpy(d_posD, hposD, n * sizeof(double4), cudaMemcpyHostToDevice) == cudaSuccess);
  assert(cudaMemset(d_force, 0, 3 * padded * sizeof(unsigned long long)) == cudaSuccess);

  cudaStream_t st;
  assert(cudaStreamCreate(&st) == cudaSuccess);
  nb.forcesAllPairs(true, st, d_pos, d_posD, omm::FixedOut{d_force, nullptr, padded}, nullptr);
  assert(cudaStreamSynchronize(st) == cudaSuccess);

  double energy = 0.0;
  assert(cudaMemcpy(&energy, nb.energy, sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
  assert(std::isfinite(energy) && energy != 0.0);

  cudaStreamDestroy(st);
  cudaFree(d_pos);
  cudaFree(d_posD);
  cudaFree(d_force);
  printf("allPairs double-precision test passed (energy=%.6f)\n", energy);
  return 0;
}

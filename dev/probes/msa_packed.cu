// nvcc -arch=sm_90a -O1 -std=c++17 dev/probes/msa_packed.cu -o /tmp/msa_packed
// flock /tmp/cf-lock /tmp/msa_packed
#include "../../cpp/featurise/msa_draw.h"
#include "../../af3/src/msapacked.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>

#define CK(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
  fprintf(stderr, "line %d %s\n", __LINE__, cudaGetErrorString(err)); exit(2); } } while (0)
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); } } while (0)

template<class T>
void checkDevice(const std::vector<T>& expected, const T* device) {
  std::vector<T> host(expected.size());
  CK(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
  CHECK(!std::memcmp(host.data(), expected.data(), host.size() * sizeof(T)));
}

void check(int n, int chains, bool variable) {
  constexpr int P = 131, S = 63;
  const size_t count = (size_t)n * S;
  std::mt19937 rng(114 + n);
  std::vector<int> chainOf(n);
  for (int j = 0; j < n; ++j) chainOf[j] = (j / 17) % chains;
  std::vector<int32_t> pool(P * n);
  for (int r = 0; r < P; ++r) {
    for (int j = 0; j < n; ++j) {
      // Interleaved chain spans, empty donor chains, signed codes,
      // nonzero deletion counts and paired bits even in gap rows.
      bool gap = (r + chainOf[j]) % 3 == 1;
      unsigned code = gap ? (j % 2 ? 21 : 31) : (rng() & 255);
      pool[r * n + j] = code | (rng() & 0x3ff00);
      pool[r * n + j] &= ~(1 << 16);
      if (j % 7) pool[r * n + j] |= 1 << 16;
    }
  }
  // One changed cell, even in a row outside the prefix, rules out
  // treating the mask as fixed across the full pool.
  if (variable) pool.back() ^= 1 << 16;
  lf::MsaPoolView view;
  view.packed = pool.data();
  msaPacked::Plan plan;
  auto occ = plan.inspect(pool.data(), P, n, chainOf, chains);
  CHECK(occ == lf::msaChainOccupancy(view, P, n, chainOf, chains));
  CHECK(plan.fixedMask == !variable);

  int *codes, *paired;
  float *mask, *deletion, *norm;
  CK(cudaMalloc(&codes, count * sizeof(int)));
  CK(cudaMalloc(&paired, count * sizeof(int)));
  CK(cudaMalloc(&deletion, count * sizeof(float)));
  CK(cudaMalloc(&mask, count * sizeof(float)));
  CK(cudaMalloc(&norm, n * n * sizeof(float)));
  std::vector<int> packed(count), refCodes(count), refPaired(count), tc(n);
  std::vector<float> refD(count), refM(count), td(n), tm(n);
  int filled = 0;
  for (int pass = 0; pass <= 11; ++pass) {
    auto chosen = lf::msaDrawRows(pass ? "pass" : "prefix", 7, pass, P, S);
    auto src = lf::msaSlotSources(chosen, occ, P, chains, 7, pass, pass % 2);
    plan.gather(pool.data(), chosen, pass ? src.data() : nullptr, n, chains, packed.data());
    for (int k = 0; k < S; ++k) {
      const int i = k * n;
      if (pass) {
        for (int c = 0; c < chains; ++c) filled += src[k * chains + c] != chosen[k];
        lf::unpackSlotRow(view, chosen[k], src.data() + k * chains, chainOf, chains, n,
            refCodes.data() + i, refD.data() + i, refM.data() + i, tc.data(), td.data(), tm.data(), refPaired.data() + i);
      } else {
        lf::unpackMsaRow(view, chosen[k], n, refCodes.data() + i, refD.data() + i,
                         refM.data() + i, refPaired.data() + i);
      }
    }
    CK(cudaMemcpy(codes, packed.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    msaPacked::expandK<<<(count + 255) / 256, 256>>>(codes, deletion, mask, pass % 2 ? paired : nullptr, count);
    checkDevice(refCodes, codes);
    checkDevice(refD, deletion);
    checkDevice(refM, mask);
    if (pass % 2) checkDevice(refPaired, paired);
    if (plan.fixedMask) {
      msaPacked::coverageK<<<dim3((n + 31) / 32, (n + 7) / 8), dim3(32, 8)>>>(mask, norm, n, S);
      std::vector<float> gram(n * n);
      for (int i = 0; i < n; ++i) {
        float key = 0;
        for (int r = 0; r < S; ++r) key = std::max(key, refM[r * n + i]);
        CHECK(key == refM[i]);
        for (int j = 0; j < n; ++j)
          for (int r = 0; r < S; ++r) gram[i * n + j] += refM[r * n + i] * refM[r * n + j];
      }
      checkDevice(gram, norm);
    }
  }
  CHECK(filled > 0);
  CK(cudaFree(codes)); CK(cudaFree(paired)); CK(cudaFree(deletion)); CK(cudaFree(mask)); CK(cudaFree(norm));
  printf("%d tokens %d chains %s coverage, %d donor slots matched\n", n, chains, variable ? "variable" : "fixed", filled);
}

int main() {
  for (bool variable : {false, true}) {
    check(33, 1, variable);
    check(261, 3, variable);
    check(522, 7, variable);
  }
}

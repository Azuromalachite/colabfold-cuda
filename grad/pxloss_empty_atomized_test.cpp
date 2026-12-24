// Standalone pure-CPU test for px::frames when an atomized token has zero existing atoms (L.start[t] == -1).
#include <cstdio>
#include <vector>
#include "pxloss.h"

int main() {
  // Token 0: ligand token with all exists == 0 -> L.atomized[0] == 1 and L.start[0] == -1.
  // Previously px::frames indexed uid[L.start[0]] = uid[-1] -> heap-buffer-underflow.
  const int n = 1, D = 4;
  std::vector<float> exists((size_t)n * D, 0.0f);
  std::vector<int> names((size_t)n * D * 4, 0);
  std::vector<int> zeros(n, 0), isLig(n, 1), asym(n, 0);
  of3::Layout L = of3::makeLayout(n, D, exists.data(), names.data(), zeros.data(), zeros.data(),
                                  isLig.data(), nullptr, asym.data(), nullptr);
  std::vector<float> refPos((size_t)n * D * 3, 0.0f);
  std::vector<float> refMask((size_t)n * D, 0.0f);
  std::vector<int> uid((size_t)n * D, 0);

  px::Frames F = px::frames(L, names.data(), refPos.data(), refMask.data(), uid.data());
  if (F.has[0] != 0 || F.centre[0] != -1) {
    fprintf(stderr, "FAIL: expected empty atomized token to have has=0 centre=-1, got has=%d centre=%d\n",
            (int)F.has[0], F.centre[0]);
    return 1;
  }
  printf("PASS pxloss_empty_atomized_test\n");
  return 0;
}

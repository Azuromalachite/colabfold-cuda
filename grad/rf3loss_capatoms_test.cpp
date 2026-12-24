// Standalone pure-CPU test for rf3::capAtoms with missing or unresolved centre atom.
#include <cstdio>
#include <vector>
#include "rf3loss.h"

int main() {
  const int n = 3, D = 2;
  of3::Layout L;
  L.n = n;
  L.dense = D;
  L.exists.assign((size_t)n * D, 1);   // 2 atoms per token = 6 atoms total
  L.atomized.assign(n, 0);
  L.start = {0, 2, 4};
  L.lddtRep = {-1, 2, 4};              // token 0 has no centre atom (-1)

  std::vector<double> xt((size_t)n * D * 3, 0.0);
  std::vector<double> gm((size_t)n * D, 1.0);
  // Token 1 far from origin, token 2 near origin.
  xt[2 * 3 + 0] = 100.0;
  xt[4 * 3 + 0] = 1.0;

  // Case 1: centre=0 has cAtom(0) == -1 -> previously OOB read xt[(size_t)(-1)*3].
  // Must fall back to crop order (keep first 2 tokens = {0, 1} for maxAtoms=4).
  {
    std::vector<int> keep = {0, 1, 2};
    auto out = rf3::capAtoms(L, keep, /*centre=*/0, xt, gm, /*maxAtoms=*/4);
    if (out != std::vector<int>({0, 1})) {
      fprintf(stderr, "FAIL missing centre: got size %zu\n", out.size());
      return 1;
    }
  }
  // Case 2: centre=0 has valid slot 0, but unresolved (gm[0] == 0) at dummy (0,0,0).
  // Must fall back to crop order {0, 1} rather than sorting toward dummy (0,0,0) and keeping {2}.
  {
    L.lddtRep[0] = 0;
    gm[0] = 0.0;
    std::vector<int> keep = {0, 1, 2};
    auto out = rf3::capAtoms(L, keep, /*centre=*/0, xt, gm, /*maxAtoms=*/4);
    if (out != std::vector<int>({0, 1})) {
      fprintf(stderr, "FAIL unresolved centre: got {%d, %d} want {0, 1}\n",
              out.size() > 0 ? out[0] : -1, out.size() > 1 ? out[1] : -1);
      return 1;
    }
  }
  // Case 3: resolved centre=0 at (0,0,0) keeps nearest resolved token 2 (plus 0 -> {0, 2}).
  {
    gm[0] = 1.0;
    std::vector<int> keep = {0, 1, 2};
    auto out = rf3::capAtoms(L, keep, /*centre=*/0, xt, gm, /*maxAtoms=*/4);
    if (out != std::vector<int>({0, 2})) {
      fprintf(stderr, "FAIL resolved centre: got {%d, %d} want {0, 2}\n",
              out.size() > 0 ? out[0] : -1, out.size() > 1 ? out[1] : -1);
      return 1;
    }
  }
  printf("PASS rf3loss_capatoms_test\n");
  return 0;
}

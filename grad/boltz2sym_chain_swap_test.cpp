// Standalone pure-CPU test for b2::symmetryTruth when two copies of an entity share atom count but differ in tokenization.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "boltz2sym.h"

int main() {
  // Entity 1 has two chains of 4 atoms each, but chain 0 is atomized into 4 single-atom tokens
  // while chain 1 is a single 4-atom residue token. Previously source(a, to) indexed
  // (first[to] + a.u) * D + a.s, reading past P.xt / P.gm (ASan heap-buffer-overflow).
  of3::PermInput P;
  P.n = 5;
  P.dense = 4;
  P.ent = {1, 1, 1, 1, 1};
  P.sym = {0, 0, 0, 0, 1};
  P.asym = {0, 0, 0, 0, 1};
  P.molTok = {0, 1, 2, 3, 0};
  P.ri = {0, 0, 0, 0, 0};
  P.centre = {0, 4, 8, 12, 16};
  P.ligand = {1, 1, 1, 1, 0};
  P.name.assign((size_t)P.n * P.dense, "");
  P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
  P.gm.assign((size_t)P.n * P.dense, 0.0);

  // Chain 0: 4 single-atom tokens at (0,0,0), (1,0,0), (2,0,0), (3,0,0) (far from prediction).
  const double c0[4][3] = {{0, 0, 0}, {10, 0, 0}, {20, 0, 0}, {30, 0, 0}};
  for (int t = 0; t < 4; ++t) {
    const size_t slot = (size_t)t * P.dense + 0;
    P.name[slot] = "C" + std::to_string(t + 1);
    for (int q = 0; q < 3; ++q) P.xt[slot * 3 + q] = c0[t][q];
    P.gm[slot] = 1.0;
  }
  // Chain 1: 1 token with 4 atoms forming a tight tetrahedron matching the prediction.
  const double c1[4][3] = {{0, 0, 0}, {1.5, 0, 0}, {0, 1.5, 0}, {0, 0, 1.5}};
  for (int s = 0; s < 4; ++s) {
    const size_t slot = (size_t)4 * P.dense + s;
    P.name[slot] = "C" + std::to_string(s + 1);
    for (int q = 0; q < 3; ++q) P.xt[slot * 3 + q] = c1[s][q];
    P.gm[slot] = 1.0;
  }

  // Crop contains only chain 0 (tokens 0..3); prediction matches chain 1's geometry.
  std::vector<int> keep = {0, 1, 2, 3};
  std::vector<double> xp((size_t)keep.size() * P.dense * 3, 0.0);
  for (int k = 0; k < 4; ++k)
    for (int q = 0; q < 3; ++q) xp[((size_t)k * P.dense + 0) * 3 + q] = c1[k][q];
  std::vector<std::string> standard(keep.size(), "");

  std::mt19937_64 gen(42);
  std::vector<double> xtOut, gmOut;
  b2::SymReport rep = b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
  if (rep.combos != 2) {
    fprintf(stderr, "FAIL: expected 2 chain-swap combos, got %d\n", rep.combos);
    return 1;
  }
  if (std::fabs(rep.lddt - 1.0) > 1e-9) {
    fprintf(stderr, "FAIL: expected swap to chain 1 with lDDT=1.0, got %g\n", rep.lddt);
    return 1;
  }
  for (int k = 0; k < 4; ++k) {
    const size_t slot = (size_t)k * P.dense + 0;
    if (gmOut[slot] != 1.0) {
      fprintf(stderr, "FAIL: expected gmOut[%zu]=1.0\n", slot);
      return 1;
    }
    for (int q = 0; q < 3; ++q)
      if (std::fabs(xtOut[slot * 3 + q] - c1[k][q]) > 1e-12) {
        fprintf(stderr, "FAIL: mismatched swapped coord at token %d coord %d\n", k, q);
        return 1;
      }
  }
  printf("PASS boltz2sym_chain_swap_test\n");
  return 0;
}

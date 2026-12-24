// Standalone pure-CPU test for b2::makeLayout / b2::frames / b2::paeLoss with empty tokens (L.start[t] == -1).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "boltz2loss.h"

static void setName(std::vector<int>& names, size_t slot, const char* nm) {
  for (int c = 0; c < 4 && nm[c]; ++c) names[slot * 4 + c] = (int)nm[c] - 32;
}

int main() {
  // Token 0: valid protein residue (N, CA, C).
  // Tokens 1..3: empty ligand tokens (all exists == 0 -> L.start[t] == -1).
  // Previously:
  //   - byAsym pushed -1 three times -> B.ligandChain[-1 / D] clobbered token 0
  //   - b2::frames read gm[-1] and notCollinear(x, {-1,-1,-1}) read x[-3..-1]
  //   - b2::paeLoss read gm[fg[j][1]] = gm[-1]
  const int n = 4, D = 4;
  std::vector<float> exists((size_t)n * D, 0.0f);
  exists[0] = exists[1] = exists[2] = 1.0f;
  std::vector<int> names((size_t)n * D * 4, 0);
  setName(names, 0, "N");
  setName(names, 1, "CA");
  setName(names, 2, "C");
  std::vector<int> asym = {0, 1, 1, 1};
  std::vector<int> isDna = {0, 0, 0, 0};
  std::vector<int> isRna = {0, 0, 0, 0};
  std::vector<int> isLig = {0, 1, 1, 1};
  of3::Layout L = of3::makeLayout(n, D, exists.data(), names.data(), isDna.data(), isRna.data(),
                                  isLig.data(), nullptr, asym.data(), nullptr);

  b2::Layout B = b2::makeLayout(L, names.data(), nullptr, nullptr);
  if (B.ligandChain[0] != -1) {
    fprintf(stderr, "FAIL: empty ligand tokens clobbered B.ligandChain[0]=%d\n", B.ligandChain[0]);
    return 1;
  }
  std::vector<double> x((size_t)n * D * 3, 0.0), xt((size_t)n * D * 3, 0.0), gm((size_t)n * D, 0.0);
  // Non-collinear N, CA, C for token 0.
  const double coords[3][3] = {{0.0, 0.0, 0.0}, {1.46, 0.0, 0.0}, {2.0, 1.4, 0.0}};
  for (int k = 0; k < 3; ++k) {
    gm[k] = 1.0;
    for (int q = 0; q < 3; ++q) x[k * 3 + q] = xt[k * 3 + q] = coords[k][q];
  }
  std::vector<std::array<int, 3>> f;
  std::vector<char> colOk;
  b2::frames(B, x, gm, f, colOk);
  if (!colOk[0] || colOk[1] || colOk[2] || colOk[3]) {
    fprintf(stderr, "FAIL: unexpected collinearOk flags\n");
    return 1;
  }
  const int K = 8;
  std::vector<float> logits((size_t)n * n * K, 0.0f);
  std::vector<double> grad((size_t)n * n * K, 0.0);
  const double loss = b2::paeLoss(B, x, xt, gm, logits.data(), K, 1.0, grad.data());
  if (!std::isfinite(loss) || !(loss > 0.0)) {
    fprintf(stderr, "FAIL: unexpected paeLoss=%g\n", loss);
    return 1;
  }
  printf("PASS boltz2loss_empty_token_test\n");
  return 0;
}

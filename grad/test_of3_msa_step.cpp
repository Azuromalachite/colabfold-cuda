// Host regression test for Of3Recipe::msaStep per-chain unpaired subsampling and side-by-side stacking.
// Build from repo root:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined grad/test_of3_msa_step.cpp -o /tmp/test_of3_msa_step
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

// Minimal type stubs so grad/recipe_of3.h compiles cleanly on host without CUDA/NCCL.
struct Example {
  int n = 0, P = 0, dense = 0;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb";
  std::vector<int> asym, isDna, isRna, isLigand, msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  size_t atoms() const { return (size_t)n * dense; }
};
struct ParamStub { std::string name; };
struct ParamSetStub { std::vector<ParamStub*> all; };
struct OptStub { std::vector<int> frozen; };
struct OptimizerSetup { ParamSetStub ps; mutable OptStub opt; };
struct Dev {};
struct Sampler {};
struct Losses { double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, mse = 0, bond = 0, lddt = 0; };
struct CropWeights { double a = 0, b = 0, c = 0; };
namespace g {
  using real = float;
  namespace af3 { struct ConfidenceHead { int PB = 50, NB = 64; }; }
}
namespace of3 {
  struct Layout {};
  struct PermInput {};
  struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };
  struct DiffOut { double mse = 0, bond = 0, lddt = 0, total = 0; };
  inline void permuteTruth(const PermInput&, const std::vector<int>&, const std::vector<double>&, std::vector<double>&, std::vector<double>&, void*, bool) {}
  inline double distogramLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double plddtLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double pdeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double paeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double resolvedLoss(const Layout&, const std::vector<double>&, const g::real*, double, double*) { return 0; }
  inline DiffOut diffusionLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, double, const DiffusionWeights&, std::vector<double>*, double, const std::function<double(double, std::vector<double>*)>&, const std::vector<double>*) { return {}; }
}
inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&) { return {}; }
static void keepMsaRows(Example& e, const std::vector<int>& rows) {
  const int n = e.n;
  std::vector<int> code(rows.size() * n);
  std::vector<float> del(rows.size() * n), mask(rows.size() * n);
  std::vector<char> pr(rows.size());
  std::vector<unsigned char> cell(e.msaPairedCell.empty() ? 0 : rows.size() * n);
  for (size_t k = 0; k < rows.size(); ++k) {
    pr[k] = e.msaPaired[rows[k]];
    std::copy_n(&e.msaCode[(size_t)rows[k] * n], n, &code[k * n]);
    std::copy_n(&e.msaDel[(size_t)rows[k] * n], n, &del[k * n]);
    std::copy_n(&e.msaMask[(size_t)rows[k] * n], n, &mask[k * n]);
    if (!cell.empty()) std::copy_n(&e.msaPairedCell[(size_t)rows[k] * n], n, &cell[k * n]);
  }
  e.msaCode.swap(code); e.msaDel.swap(del); e.msaMask.swap(mask); e.msaPaired.swap(pr); e.msaPairedCell.swap(cell); e.P = (int)rows.size();
}

#include "recipe_of3.h"

int main() {
  // Two-chain complex: 2 tokens on chain 0, 2 tokens on chain 1.
  // 1 paired row (query), then 6 unpaired rows for chain 0 and 6 unpaired rows for chain 1
  // (stored block-diagonally as emitted by the featuriser).
  Of3Recipe recipe;
  bool sawSideBySide = false;
  for (uint64_t seed = 1; seed <= 32; ++seed) {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    const int paired = 1, nA = 6, nB = 6;
    e.P = paired + nA + nB;
    e.msaCode.assign((size_t)e.P * e.n, 21);
    e.msaDel.assign((size_t)e.P * e.n, 0.f);
    e.msaMask.assign((size_t)e.P * e.n, 0.f);
    e.msaPaired.assign(e.P, 0);
    e.msaPaired[0] = 1;
    for (int t = 0; t < e.n; ++t) { e.msaCode[t] = t; e.msaMask[t] = 1.f; }
    for (int i = 0; i < nA; ++i) {
      int r = paired + i;
      e.msaCode[r * e.n + 0] = 10 + i; e.msaMask[r * e.n + 0] = 1.f;
      e.msaCode[r * e.n + 1] = 10 + i; e.msaMask[r * e.n + 1] = 1.f;
    }
    for (int j = 0; j < nB; ++j) {
      int r = paired + nA + j;
      e.msaCode[r * e.n + 2] = 20 + j; e.msaMask[r * e.n + 2] = 1.f;
      e.msaCode[r * e.n + 3] = 20 + j; e.msaMask[r * e.n + 3] = 1.f;
    }

    std::mt19937_64 gen(seed);
    recipe.msaStep(e, gen);

    // Paired block preserved at row 0; unpaired rows stacked side by side so total rows <= 1 + max(nA, nB) = 7.
    assert(e.P >= 2 && e.P <= 1 + std::max(nA, nB));
    assert(e.msaPaired[0] == 1);
    // Row 1 must contain BOTH chain 0 and chain 1 unpaired sequences side-by-side (since each chain draws k >= 1).
    assert(e.msaMask[1 * e.n + 0] == 1.f && e.msaCode[1 * e.n + 0] != 21);
    assert(e.msaMask[1 * e.n + 2] == 1.f && e.msaCode[1 * e.n + 2] != 21);
    sawSideBySide = true;

    // Order within each chain's kept rows must be strictly increasing.
    int prevA = -1, prevB = -1;
    for (int r = 1; r < e.P; ++r) {
      if (e.msaMask[r * e.n + 0] > 0.f) {
        assert(e.msaCode[r * e.n + 0] > prevA);
        prevA = e.msaCode[r * e.n + 0];
      }
      if (e.msaMask[r * e.n + 2] > 0.f) {
        assert(e.msaCode[r * e.n + 2] > prevB);
        prevB = e.msaCode[r * e.n + 2];
      }
    }
  }
  assert(sawSideBySide);
  std::printf("Of3Recipe::msaStep per-chain side-by-side test passed\n");
  return 0;
}

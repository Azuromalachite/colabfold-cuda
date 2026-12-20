// Compare the CPU batch scorer with the scalar scorer on saved PDBs.
// No GPU work or model weights are required.
#include "../../af3/src/common.cuh"
extern std::string DATA_DIR;
std::vector<size_t> writePdb(const std::string&, const std::vector<float>&, const float*);
#include "../../cpp/af3/src/scores.cuh"
#include "../../af3/src/scorebatch.cuh"

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  if (!scorebatch::available()) {
    fprintf(stderr, "AVX-512 scorer unavailable on this host\n");
    return 77;
  }
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  for (int i = 1; i < argc; ++i) {
    std::ifstream input(argv[i]);
    std::vector<float> x;
    FoldAtoms fa;
    fa.atoms = pdbAtoms(input, &x);
    if (fa.atoms.empty()) { fprintf(stderr, "No atoms in %s\n", argv[i]); return 1; }
    fa.chains = scoreChains(fa.atoms);
    for (int pass = 0; pass < 3; ++pass) {
      // Also exercise rounding near PDB boundaries and overlapping atoms.
      if (pass == 1) {
        for (size_t j = 0; j < x.size(); ++j)
          x[j] += (int((j * 37 + i * 73) % 127) - 64) * 0.000017f;
      } else if (pass == 2) {
        std::fill(x.begin(), x.end(), 0.f);
      }
      const auto score = scorebatch::run(x, fa, 4);
      if (score.clash != hasClash(fa.atoms, fa.chains, x.data()) ||
          score.disordered != fractionDisordered(fa.atoms, fa.chains, x.data())) {
        fprintf(stderr, "Score mismatch in %s pass %d\n", argv[i], pass);
        return 2;
      }
      for (const auto& c : fa.chains) if (c.protein) {
        if (dsspAccessibility(fa.atoms, c, x.data()) !=
            scorebatch::dsspAccessibilityFast(fa.atoms, c, x.data(), 4)) {
          fprintf(stderr, "Accessibility mismatch in %s pass %d\n", argv[i], pass);
          return 3;
        }
      }
    }
  }
  printf("%d PDBs matched in all three passes\n", argc - 1);
#endif
}

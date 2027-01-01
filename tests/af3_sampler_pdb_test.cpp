// Standalone CPU regression for af3/src/sampler_pdb.cuh template slot parsing, tail slicing, and chain chars.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Iaf3/src tests/af3_sampler_pdb_test.cpp -o /tmp/af3_sampler_pdb_test && /tmp/af3_sampler_pdb_test
#define LF_SAMPLER_PDB_HELPERS_ONLY
#include "sampler_pdb.cuh"
#include <cstdio>
#include <string>
#include <vector>

static std::string makeAtomLine(const std::string& xField, const std::string& rest = "   0.000   0.000  1.00  0.00           C") {
  // 30-char prefix (cols 0..29) + xField + rest
  return "ATOM      1  CA  ALA A   1    " + xField + rest;
}

int main() {
  int failures = 0;

  // 1. Valid template slots (plain integer, fixed decimal, and spilled >99999).
  {
    const std::string l1 = makeAtomLine("     0.0");
    size_t slot = 999;
    if (!parseTemplateSlot(l1, templateSpill(l1), slot) || slot != 0) {
      std::fprintf(stderr, "FAIL valid slot 0\n");
      ++failures;
    }
    const std::string l2 = makeAtomLine("   123.0");
    if (!parseTemplateSlot(l2, templateSpill(l2), slot) || slot != 123) {
      std::fprintf(stderr, "FAIL valid slot 123\n");
      ++failures;
    }
    const std::string l3 = makeAtomLine("123456.000");
    if (templateSpill(l3) != 2 || !parseTemplateSlot(l3, templateSpill(l3), slot) || slot != 123456) {
      std::fprintf(stderr, "FAIL valid spilled slot 123456\n");
      ++failures;
    }
  }

  // 2. Non-finite, negative, out-of-range, blank, and trailing-garbage slots must be rejected (never UB in llround).
  if (templateSpill(makeAtomLine("        ")) != 0) {
    std::fprintf(stderr, "FAIL blank x-column spilled into y-column\n");
    ++failures;
  }
  for (const char* bad : {"     NaN", "     inf", "    -inf", "    -1.0", "    -0.4", "    -0.0", "   1e30 ", "   12abc", "        "}) {
    const std::string l = makeAtomLine(bad);
    size_t slot = 777;
    if (parseTemplateSlot(l, templateSpill(l), slot)) {
      std::fprintf(stderr, "FAIL bad slot '%s' was accepted as %zu\n", bad, slot);
      ++failures;
    }
  }

  // 3. templateFrameTail must not throw std::out_of_range when 54 + spill > line.size().
  {
    // 30-char prefix + 36 digits = 66-char ATOM line; templateSpill == 28, so 54 + 28 == 82 > 66.
    const std::string shortSpill = "ATOM      1  CA  ALA A   1    " + std::string(36, '1');
    if (shortSpill.size() != 66 || templateSpill(shortSpill) != 28) {
      std::fprintf(stderr, "FAIL unexpected setup for shortSpill\n");
      ++failures;
    }
    if (!templateFrameTail(shortSpill).empty()) {
      std::fprintf(stderr, "FAIL shortSpill expected empty tail\n");
      ++failures;
    }
    // Normal line keeps its exact tail from column 54 + spill.
    const std::string normal = makeAtomLine("   123.0", "   0.000   0.000  1.00 95.00           C");
    if (templateFrameTail(normal) != "  1.00 95.00           C") {
      std::fprintf(stderr, "FAIL normal tail mismatch: '%s'\n", templateFrameTail(normal).c_str());
      ++failures;
    }
  }

  // 4. pdbChainChar must not index before the chain table when asym <= 0.
  {
    const std::vector<std::string> noNames;
    if (pdbChainChar(0, false, noNames) != 'A' || pdbChainChar(-1, false, noNames) != 'A' ||
        pdbChainChar(-100, false, noNames) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar non-positive asym\n");
      ++failures;
    }
    if (pdbChainChar(1, false, noNames) != 'A' || pdbChainChar(26, false, noNames) != 'Z' ||
        pdbChainChar(27, false, noNames) != 'a' || pdbChainChar(62, false, noNames) != '9' ||
        pdbChainChar(63, false, noNames) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar positive asym mapping\n");
      ++failures;
    }
    const std::vector<std::string> own = {"X", "Y", ""};
    if (pdbChainChar(1, true, own) != 'X' || pdbChainChar(2, true, own) != 'Y' ||
        pdbChainChar(3, true, own) != 'C' || pdbChainChar(0, true, own) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar ownIds mapping\n");
      ++failures;
    }
  }

  if (failures) return 1;
  std::puts("PASS af3_sampler_pdb_test");
  return 0;
}

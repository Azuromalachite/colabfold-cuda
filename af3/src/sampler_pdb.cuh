// AF3 and OFold both use scores.cuh, which reads the job directory and calls writePdb.
#pragma once
#ifndef LF_SAMPLER_PDB_HELPERS_ONLY
#include "common.cuh"
#include "../../cpp/structure.h"
#endif
#include <cctype>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// The PDB: through the exporter's template.pdb when there is one (the page's own records, the
// slot in the x column), else one residue per token named here. `bfactors` per atom slot.
#ifndef LF_SAMPLER_PDB_HELPERS_ONLY
inline LF_TLS std::string DATA_DIR;
#endif
// how far a template record's slot (its x column) runs past the column's 8 characters: past 99,999 - 4,167 tokens at
// 24 slots a token - the slot is wider and pushes the rest of the record right, so its tail is read that far along
inline size_t templateSpill(const std::string& line) {
  size_t at = 30;
  while (at < line.size() && at < 38 && line[at] == ' ') ++at;
  if (at < 38) {
    while (at < line.size() && (isdigit((unsigned char)line[at]) || line[at] == '.')) ++at;
  }
  return at > 38 ? at - 38 : 0;
}
inline bool parseTemplateSlot(const std::string& line, size_t spill, size_t& slotOut) {
  if (line.size() < 38 || spill > line.size() - 38) return false;
  const size_t end = 38 + spill;
  size_t slot = 0, at = 30;
  while (at < end && line[at] == ' ') ++at;
  const size_t first = at;
  while (at < end && line[at] >= '0' && line[at] <= '9') slot = slot * 10 + (size_t)(line[at++] - '0');
  const bool plain = at > first && at - first < 16;
  if (at < end && line[at] == '.') { ++at; while (at < end && line[at] == '0') ++at; }
  while (at < end && line[at] == ' ') ++at;
  if (plain && at == end) { slotOut = slot; return true; }
  try {
    const std::string field = line.substr(30, 8 + spill);
    size_t pos = 0;
    const double v = std::stod(field, &pos);
    while (pos < field.size() && (field[pos] == ' ' || field[pos] == '\t')) ++pos;
    if (pos != field.size() || !std::isfinite(v) || v < 0.0 || std::signbit(v) || v > 4503599627370496.0)
      return false;
    const long long rounded = std::llround(v);
    if (rounded < 0) return false;
    slotOut = (size_t)rounded;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}
inline std::string templateFrameTail(const std::string& line) {
  const size_t spill = templateSpill(line);
  if (line.size() <= 54 || spill >= line.size() - 54) return std::string();
  return line.substr(54 + spill);
}
inline char pdbChainChar(int asym, bool ownIds, const std::vector<std::string>& names) {
  if (ownIds && asym >= 1 && asym <= (int)names.size() && !names[asym - 1].empty()) return names[asym - 1][0];
  static const char CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const int idx = asym > 0 ? (asym - 1) % 62 : 0;
  return CHAINS[idx];
}
#ifndef LF_SAMPLER_PDB_HELPERS_ONLY
// Returns the dense slot of every ATOM/HETATM record, in file order.
inline std::vector<size_t> writePdb(const std::string& path, const std::vector<float>& x, const float* bfactors = nullptr) {
  std::vector<size_t> order;
  std::ifstream tf(heldPath(DATA_DIR + "/template.pdb"));
  if (tf) {
    const size_t slots = std::min(x.size() / 3, (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense"));
    // (one buffer, one write: a snprintf of five numbers and a fprintf a line was 10 ms of a 1,000-token sample's clock.
    // appendFixed3/2 give "%.3f" and "%.2f"'s bytes)
    std::string line, out, num;
    auto field = [&](size_t width) { if (num.size() < width) out.append(width - num.size(), ' '); out += num; num.clear(); };
    while (std::getline(tf, line)) {
      if (line.size() >= 66 && (!line.compare(0, 4, "ATOM") || !line.compare(0, 6, "HETATM"))) {
        const size_t spill = templateSpill(line);
        size_t slot = 0;
        if (!parseTemplateSlot(line, spill, slot))
          throw std::runtime_error("invalid atom slot in template.pdb");
        if (slot >= slots) throw std::runtime_error("template.pdb slot " + std::to_string(slot) + " is outside the batch");
        order.push_back(slot);
        out.append(line, 0, 30);
        for (int d = 0; d < 3; ++d) { structure_detail::appendFixed3(num, x[slot * 3 + d]); field(8); }
        out += "  1.00";
        structure_detail::appendFixed2(num, bfactors ? bfactors[slot] : 0.f); field(6);
        if (line.size() > 66 + spill) out.append(line, 66 + spill, std::string::npos);
      } else {
        out += line;
      }
      out += '\n';
    }
    FILE* f = openOut(path, "w");
    fwrite(out.data(), 1, out.size(), f);
    closeOut(f, path);
    return order;
  }
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* ELEM[] = {"X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
                               "P", "S", "Cl"};
  int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const int* aatype = M.i("batch.aatype"); const int* names = M.i("batch.refAtomNameChars");
  const int* elem = M.i("batch.refElement"); const float* mask = M.f("batch.predDenseAtomMask");
  // (the chains as written: rf3's batch.asymId numbers its units by their ids as text, so asym N is not the Nth
  // chain of the job when its ids are out of order - batch.outputAsymId is)
  const int* chain = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); const int* resIdx = M.i("batch.residueIndex");
  // (as the featuriser's pdb.h writes template.pdb: the job's ids when every one is a single letter, else the
  // positional letters - pdb.js's, not A again at 27)
  bool ownIds = !chainNames().empty();
  for (auto& id : chainNames()) ownIds &= id.size() == 1;
  auto chainChar = [&](int asym) { return pdbChainChar(asym, ownIds, chainNames()); };
  FILE* f = openOut(path, "w");
  if (!f) { fprintf(stderr, "cannot write %s: %s\n", path.c_str(), strerror(errno)); lfExit(1); }
  int serial = 1;
  // (PDB's fields: a serial of five digits and a chain of one letter - past 99,999 atoms the serial wraps, as the
  // chain letter already does past 26 chains, so the columns stay where every reader looks; mmCIF holds either)
  size_t live = 0; int chains = 0;
  for (size_t i = 0; i < (size_t)n * dense; ++i) live += mask[i] != 0;
  for (int t = 0; t < n; ++t) chains = std::max(chains, chain[t]);
  if (live > 99999 || chains > 26)
    fprintf(stderr, "%s: %zu atoms in %d chains is past PDB's serials or chain letters (they wrap) - --out=<name>.cif keeps them\n",
            path.c_str(), live, chains);
  for (int t = 0; t < n; ++t) for (int a = 0; a < dense; ++a) {
    size_t i = (size_t)t * dense + a;
    if (!mask[i]) continue;
    order.push_back(i);
    char name[5] = {0};
    for (int k = 0; k < 4; ++k) { int c = names[i * 4 + k]; name[k] = c > 0 ? (char)(c + 32) : 0; }
    int z = elem[i]; const char* el = z >= 0 && z < 18 ? ELEM[z] : "X";
    const char* res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK";
    fprintf(f, "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n", serial++ % 100000,
            strlen(name) < 4 ? (std::string(" ") + name).c_str() : name, res,
            chainChar(chain[t]),     // (pdb.js's: not A again at 27)
            resIdx[t], x[i * 3], x[i * 3 + 1], x[i * 3 + 2], 1.0, bfactors ? bfactors[i] : 0.0, el);
  }
  fprintf(f, "END\n");
  closeOut(f, path);
  return order;
}
#endif  // !LF_SAMPLER_PDB_HELPERS_ONLY

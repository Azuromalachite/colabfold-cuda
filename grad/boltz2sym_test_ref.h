// Test-only scalar reference shared by the two symmetry parity suites.
// Keep the simple full rescoring independent of the optimized Stage-2 path.
#pragma once
#include "boltz2sym.h"
#include <algorithm>
#include <cstddef>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ref {

// Verbatim pre-optimization baseline b2::symmetryTruth
static b2::SymReport symmetryTruth(const of3::PermInput& P, const std::vector<int>& keep,
                                   const std::vector<double>& xp, const std::vector<std::string>& standard,
                                   std::mt19937_64& gen, std::vector<double>& xtOut, std::vector<double>& gmOut) {
  b2::SymReport rep;
  const int D = P.dense, m = (int)keep.size();
  std::vector<int> chainOf(P.n), count, ent;
  std::vector<std::vector<size_t>> chainSlots;
  std::vector<size_t> atomInChain((size_t)P.n * D, 0);
  for (int t = 0; t < P.n; ++t) {
    if (t == 0 || P.asym[t] != P.asym[t - 1]) {
      count.push_back(0); ent.push_back(P.ent[t]); chainSlots.emplace_back();
    }
    chainOf[t] = (int)count.size() - 1;
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) {
        atomInChain[slot] = chainSlots.back().size();
        chainSlots.back().push_back(slot);
        ++count.back();
      }
    }
  }
  const int nc = (int)count.size();
  struct At { size_t slot; int chain; size_t inChain; int s; };
  std::vector<At> atoms;
  std::vector<char> inCrop(nc, 0);
  std::vector<size_t> tokenStart(m + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k], c = chainOf[t];
    inCrop[c] = 1;
    tokenStart[k] = atoms.size();
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) atoms.push_back({(size_t)k * D + s, c, atomInChain[slot], s});
    }
  }
  tokenStart[m] = atoms.size();
  const size_t A = atoms.size();
  auto source = [&](const At& a, int to) { return chainSlots[to][a.inChain]; };
  std::vector<int> cropChains;
  for (int c = 0; c < nc; ++c) if (inCrop[c]) cropChains.push_back(c);
  std::vector<std::vector<int>> options;
  for (int c : cropChains) {
    std::vector<int> o;
    for (int j = 0; j < nc; ++j) if (ent[j] == ent[c] && count[j] == count[c]) o.push_back(j);
    options.push_back(o);
  }
  std::vector<std::vector<int>> combos;
  {
    std::vector<size_t> at(options.size(), 0);
    for (int seen = 0; seen < 1000; ++seen) {
      std::vector<int> pick(options.size());
      for (size_t i = 0; i < options.size(); ++i) pick[i] = options[i][at[i]];
      std::vector<int> sorted = pick;
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) combos.push_back(pick);
      size_t i = options.size();
      while (i > 0 && ++at[i - 1] == options[i - 1].size()) at[--i] = 0;
      if (i == 0) break;
    }
  }
  if (combos.size() > 100) { std::shuffle(combos.begin(), combos.end(), gen); combos.resize(100); }
  rep.combos = (int)combos.size();
  std::vector<double> dp(A * A);
  b2::sums2(A, [&](size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i)
      for (size_t j = 0; j < A; ++j) dp[i * A + j] = b2::dist3(xp, atoms[i].slot, atoms[j].slot);
    return std::pair<double, double>{0, 0};
  });
  std::vector<double> xt(A * 3), gm(A);
  auto fill = [&](const std::vector<size_t>& src) {
    for (size_t i = 0; i < A; ++i) {
      for (int k = 0; k < 3; ++k) xt[i * 3 + k] = P.xt[src[i] * 3 + k];
      gm[i] = P.gm[src[i]];
    }
  };
  std::vector<size_t> src(A);
  for (size_t i = 0; i < A; ++i) src[i] = source(atoms[i], atoms[i].chain);
  fill(src);
  std::map<int, int> bestTo;
  for (int c : cropChains) bestTo[c] = c;
  std::vector<double> xc(A * 3), gc(A);
  for (size_t ci = 0; ci < combos.size(); ++ci) {
    std::map<int, int> to;
    for (size_t i = 0; i < cropChains.size(); ++i) to[cropChains[i]] = combos[ci][i];
    size_t resolved = 0;
    for (size_t i = 0; i < A; ++i) {
      const size_t sa = source(atoms[i], to[atoms[i].chain]);
      for (int k = 0; k < 3; ++k) xc[i * 3 + k] = P.xt[sa * 3 + k];
      gc[i] = P.gm[sa]; resolved += gc[i] > 0;
    }
    const auto sc = b2::sums2(A, [&](size_t i0, size_t i1) {
      double s = 0, c = 0;
      for (size_t i = i0; i < i1; ++i) {
        if (!(gc[i] > 0)) continue;
        for (size_t q = 0; q < A; ++q)
          if (q != i && gc[q] > 0) b2::lddtTerm(dp[i * A + q], b2::dist3(xc, i, q), s, c);
      }
      return std::pair<double, double>{s, c};
    });
    const double l = (1e-10 + sc.first) / (1e-10 + sc.second);
    if (l > rep.lddt && resolved > 3) { rep.lddt = l; rep.chosen = (int)ci; xt = xc; gm = gc; bestTo = std::move(to); }
  }
  using Alt = std::vector<std::pair<size_t, size_t>>;
  std::vector<std::vector<Alt>> groups;
  static const std::map<std::string, std::vector<std::vector<std::pair<const char*, const char*>>>> TABLE = {
      {"ASP", {{{"OD1", "OD2"}, {"OD2", "OD1"}}}}, {"GLU", {{{"OE1", "OE2"}, {"OE2", "OE1"}}}},
      {"PHE", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"TYR", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"A", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"G", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"C", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"U", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DA", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DG", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DC", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DT", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}};
  auto atomOf = [&](size_t a0, size_t a1, const std::string& nm) -> long {
    for (size_t i = a0; i < a1; ++i) {
      const At& a = atoms[i];
      if (P.name[(size_t)keep[(a.slot / D)] * D + a.s] == nm) return (long)i;
    }
    return -1;
  };
  for (int k = 0; k < m; ++k) {
    auto it = TABLE.find(standard[k]);
    if (it == TABLE.end()) continue;
    std::vector<Alt> alts;
    for (const auto& sym : it->second) {
      Alt a; bool ok = true;
      for (auto [x, y] : sym) {
        const long i = atomOf(tokenStart[k], tokenStart[k + 1], x);
        const long j = atomOf(tokenStart[k], tokenStart[k + 1], y);
        if (i < 0 || j < 0) { ok = false; break; }
        a.push_back({(size_t)i, (size_t)j});
      }
      if (ok) alts.push_back(a);
    }
    if (!alts.empty()) groups.push_back(alts);
  }
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  std::set<std::pair<int, int>> done;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const auto mol = component(t);
    if (!standard[k].empty() || done.count(mol)) continue;
    done.insert(mol);
    std::map<std::string, size_t> byName;
    int gtTok = -1;
    for (int k2 = k; k2 < m; ++k2) {
      if (component(keep[k2]) != mol) continue;
      for (size_t i = tokenStart[k2]; i < tokenStart[k2 + 1]; ++i) {
        const size_t sa = source(atoms[i], bestTo.at(atoms[i].chain));
        if (gtTok < 0) gtTok = (int)(sa / D);
        byName[P.name[sa]] = i;
      }
    }
    if (gtTok < 0) continue;
    auto pit = P.perms.find(component(gtTok));
    if (pit == P.perms.end()) continue;
    const auto& namings = pit->second;
    if (namings.empty() || namings[0].empty()) continue;
    const auto& ref = namings[0];
    const size_t width = ref.size();
    std::vector<std::string> names = ref, sorted;
    std::sort(names.begin(), names.end());
    if (std::adjacent_find(names.begin(), names.end()) != names.end()) continue;
    std::vector<const std::vector<std::string>*> valid{&ref};
    for (size_t r = 1; r < namings.size(); ++r) {
      if (namings[r].size() != width) continue;
      sorted = namings[r];
      std::sort(sorted.begin(), sorted.end());
      if (sorted == names) valid.push_back(&namings[r]);
    }
    std::vector<size_t> cols;
    std::set<std::string> retained;
    for (size_t q = 0; q < width; ++q) {
      bool all = true;
      for (const auto* nm : valid) all = all && byName.count((*nm)[q]);
      if (all) { cols.push_back(q); retained.insert(ref[q]); }
    }
    std::vector<Alt> alts;
    for (const auto* nm : valid) {
      if (!std::all_of(cols.begin(), cols.end(), [&](size_t q) { return retained.count((*nm)[q]); })) continue;
      Alt a;
      for (size_t q : cols) a.push_back({byName.at(ref[q]), byName.at((*nm)[q])});
      alts.push_back(a);
    }
    if (!cols.empty()) groups.push_back(alts);
  }
  for (const auto& alts : groups) {
    std::set<size_t> idxSet;
    for (const auto& a : alts) for (auto [i, j] : a) idxSet.insert(i);
    const std::vector<size_t> idx(idxSet.begin(), idxSet.end());
    auto subLddt = [&](const std::vector<double>& x, const std::vector<double>& g) {
      double s = 0, c = 0;
      for (size_t r = 0; r < A; ++r) {
        if (!(g[r] > 0)) continue;
        for (size_t q : idx) if (q != r && g[q] > 0) b2::lddtTerm(dp[r * A + q], b2::dist3(x, r, q), s, c);
      }
      return (1e-10 + s) / (1e-10 + c);
    };
    const double cur = subLddt(xt, gm);
    double bestGain = 0;
    std::vector<double> bx, bg;
    for (const auto& a : alts) {
      std::vector<double> nx = xt, ng = gm;
      for (auto [i, j] : a) {
        for (int k = 0; k < 3; ++k) nx[i * 3 + k] = xt[j * 3 + k];
        ng[i] = gm[j];
      }
      const double gain = subLddt(nx, ng) - cur;
      if (gain > bestGain) { bestGain = gain; bx = std::move(nx); bg = std::move(ng); }
    }
    if (!bx.empty()) { xt = std::move(bx); gm = std::move(bg); ++rep.atomSwaps; }
  }
  xtOut.assign((size_t)m * D * 3, 0);
  gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    for (int k = 0; k < 3; ++k) xtOut[atoms[i].slot * 3 + k] = xt[i * 3 + k];
    gmOut[atoms[i].slot] = gm[i];
  }
  return rep;
}

}  // namespace ref

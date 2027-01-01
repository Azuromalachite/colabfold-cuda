// Standalone 0-ULP parity + adversarial edge-case + warm-ABBA benchmark for grad/boltz2sym.h
// Stage-2 optimizations: O(width) refHash component naming, lazy (p1, s1) external memoization,
// and incremental O(m_ai * K) intra-group delta scoring.
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "boltz2sym.h"
#include "boltz2sym_test_ref.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

static uint64_t canonBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t b = 0;
  std::memcpy(&b, &v, 8);
  return b;
}

struct Case {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::vector<std::string> standard;
};

// Build a protein + symmetric multi-atom ligand complex using real of3::PermInput::perms
// to stress: (1) O(width) refHash naming lookup across many permutations (including duplicate/missing names),
// (2) lazy (p1, s1) external memoization, and (3) incremental O(m_ai * K) vs full O(K^2) intra-group scoring.
static Case buildSymmetricComplex(uint64_t seed, int nProtRes, int nArms, int atomsPerArm,
                                  int maxPerms, bool withEdgeCases) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uPert(-1.2, 1.2);

  const int D = 14;
  const int nLigAtoms = nArms * atomsPerArm;
  const int nTok = nProtRes + nLigAtoms;
  Case C;
  C.P.n = nTok;
  C.P.dense = D;
  C.P.ent.assign((size_t)nTok, 0);
  C.P.sym.assign((size_t)nTok, 0);
  C.P.asym.assign((size_t)nTok, 0);
  C.P.keyAsym.assign((size_t)nTok, 0);
  C.P.molTok.assign((size_t)nTok, 0);
  C.P.ri.assign((size_t)nTok, 0);
  C.P.ligand.assign((size_t)nTok, 0);
  C.P.centre.assign((size_t)nTok, 0);
  C.P.name.assign((size_t)nTok * (size_t)D, "");
  C.P.xt.assign((size_t)nTok * (size_t)D * 3, 0.0);
  C.P.gm.assign((size_t)nTok * (size_t)D, 0.0);
  C.xp.assign((size_t)nTok * (size_t)D * 3, 0.0);
  C.standard.assign((size_t)nTok, "");
  C.keep.resize((size_t)nTok);
  for (int t = 0; t < nTok; ++t) C.keep[(size_t)t] = t;

  static const char* protNames[8] = {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"};
  for (int r = 0; r < nProtRes; ++r) {
    C.P.ent[(size_t)r] = 0;
    C.P.asym[(size_t)r] = 1;
    C.P.keyAsym[(size_t)r] = 1;
    C.P.ri[(size_t)r] = r + 1;
    C.P.centre[(size_t)r] = r * D + 1;
    C.standard[(size_t)r] = (r % 5 == 0) ? "ASP" : (r % 5 == 1) ? "PHE" : "ALA";
    const int nAt = (r % 5 == 0) ? 8 : 5;
    const double cx = (double)(r % 10) * 3.2 - 14.0;
    const double cy = (double)(r / 10) * 3.5 - 9.0;
    const double cz = std::sin((double)r * 0.45) * 3.5;
    for (int s = 0; s < nAt; ++s) {
      const size_t sl = (size_t)r * (size_t)D + (size_t)s;
      C.P.name[sl] = (r % 5 == 1 && s >= 3) ? (s == 3 ? "CD1" : "CD2") : protNames[s];
      C.P.xt[sl * 3 + 0] = cx + (double)s * 0.8 + uPert(rng) * 0.2;
      C.P.xt[sl * 3 + 1] = cy + std::cos((double)s) * 1.0;
      C.P.xt[sl * 3 + 2] = cz + std::sin((double)s) * 1.0;
      C.P.gm[sl] = (withEdgeCases && r == 3 && s == 7) ? 0.0 : 1.0;
      C.xp[sl * 3 + 0] = C.P.xt[sl * 3 + 0] + uPert(rng) * 0.4;
      C.xp[sl * 3 + 1] = C.P.xt[sl * 3 + 1] + uPert(rng) * 0.4;
      C.xp[sl * 3 + 2] = C.P.xt[sl * 3 + 2] + uPert(rng) * 0.4;
    }
  }

  // Symmetric multi-atom ligand: each atom is an atomised ligand token sharing (keyAsym=2, ri=1).
  std::vector<std::string> refNames;
  refNames.reserve((size_t)nLigAtoms);
  for (int arm = 0; arm < nArms; ++arm) {
    const double ang = 2.0 * 3.14159265358979323846 * (double)arm / (double)std::max(nArms, 1);
    for (int a = 0; a < atomsPerArm; ++a) {
      const int idx = arm * atomsPerArm + a;
      const int t = nProtRes + idx;
      C.P.ent[(size_t)t] = 1;
      C.P.asym[(size_t)t] = 2;
      C.P.keyAsym[(size_t)t] = 2;
      C.P.molTok[(size_t)t] = 0;
      C.P.ri[(size_t)t] = 1;
      C.P.ligand[(size_t)t] = 1;
      C.P.centre[(size_t)t] = t * D;
      C.standard[(size_t)t] = "";
      const size_t sl = (size_t)t * (size_t)D + 0;
      const std::string nm = "C" + std::to_string(idx + 1);
      C.P.name[sl] = nm;
      refNames.push_back(nm);
      const double rad = 2.0 + 1.3 * (double)a;
      const double tx = rad * std::cos(ang) + (a & 1 ? 0.35 : -0.35);
      const double ty = rad * std::sin(ang) + (a & 1 ? -0.25 : 0.25);
      const double tz = 0.5 * (double)(a % 3) - 0.5;
      C.P.xt[sl * 3 + 0] = tx;
      C.P.xt[sl * 3 + 1] = ty;
      C.P.xt[sl * 3 + 2] = tz;
      C.P.gm[sl] = (withEdgeCases && arm == nArms - 1 && a == atomsPerArm - 1) ? 0.0 : 1.0;
      // Rotate predicted coordinates by 1 arm so Stage-2 finds genuine improving swaps.
      const int predArm = (arm + 1) % nArms;
      const double pang = 2.0 * 3.14159265358979323846 * (double)predArm / (double)std::max(nArms, 1);
      C.xp[sl * 3 + 0] = rad * std::cos(pang) + (a & 1 ? 0.35 : -0.35) + uPert(rng) * 0.25;
      C.xp[sl * 3 + 1] = rad * std::sin(pang) + (a & 1 ? -0.25 : 0.25) + uPert(rng) * 0.25;
      C.xp[sl * 3 + 2] = tz + uPert(rng) * 0.25;
    }
  }

  // Build P.perms[{2, 1}]: row 0 = refNames, followed by pairwise arm swaps (movedPos*2 < K),
  // 3-arm cycles, cyclic rotations (full K moves), and (when withEdgeCases) an invalid/mismatched perm row.
  std::vector<std::vector<std::string>> permRows;
  permRows.push_back(refNames);
  auto addArmPerm = [&](const std::vector<int>& armMap) {
    if ((int)permRows.size() >= maxPerms) return;
    std::vector<std::string> row = refNames;
    for (int arm = 0; arm < nArms; ++arm) {
      const int dstArm = armMap[(size_t)arm];
      for (int a = 0; a < atomsPerArm; ++a)
        row[(size_t)(arm * atomsPerArm + a)] = refNames[(size_t)(dstArm * atomsPerArm + a)];
    }
    permRows.push_back(std::move(row));
  };
  // Pairwise arm swaps (small support -> exercises incremental O(m_ai * K) intra-group delta path)
  for (int a = 0; a < nArms; ++a) {
    for (int b = a + 1; b < nArms; ++b) {
      std::vector<int> m((size_t)nArms);
      for (int i = 0; i < nArms; ++i) m[(size_t)i] = i;
      std::swap(m[(size_t)a], m[(size_t)b]);
      addArmPerm(m);
    }
  }
  // 3-arm cycles
  for (int a = 0; a < nArms; ++a) {
    for (int b = a + 1; b < nArms; ++b) {
      for (int c = b + 1; c < nArms; ++c) {
        std::vector<int> m((size_t)nArms);
        for (int i = 0; i < nArms; ++i) m[(size_t)i] = i;
        m[(size_t)a] = b; m[(size_t)b] = c; m[(size_t)c] = a;
        addArmPerm(m);
      }
    }
  }
  // Full cyclic rotations (full support -> exercises full-group memoized path)
  for (int shift = 1; shift < nArms; ++shift) {
    std::vector<int> m((size_t)nArms);
    for (int i = 0; i < nArms; ++i) m[(size_t)i] = (i + shift) % nArms;
    addArmPerm(m);
  }
  // Double-pair swaps (4 arms moved)
  for (int a = 0; a < nArms; ++a) {
    for (int b = a + 1; b < nArms; ++b) {
      for (int c = b + 1; c < nArms; ++c) {
        for (int d = c + 1; d < nArms; ++d) {
          std::vector<int> m((size_t)nArms);
          for (int i = 0; i < nArms; ++i) m[(size_t)i] = i;
          std::swap(m[(size_t)a], m[(size_t)b]);
          std::swap(m[(size_t)c], m[(size_t)d]);
          addArmPerm(m);
        }
      }
    }
  }
  if (withEdgeCases && nLigAtoms >= 4) {
    // Include rows with unknown atom name and duplicate atom name to exercise refHash rejection & parity.
    auto badUnk = refNames;
    badUnk[0] = "NONEXISTENT_ATOM";
    permRows.push_back(std::move(badUnk));
    auto badDup = refNames;
    badDup[1] = badDup[0];
    permRows.push_back(std::move(badDup));
  }
  C.P.perms[{2, 1}] = std::move(permRows);
  return C;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
  }

  size_t diffs = 0, checked = 0;
  uint64_t digest = 14695981039346656037ULL;

  // Stress b2::symmetryTruth Stage-2 across all 4 IEEE-754 rounding modes + partial/full swaps + edge cases.
  const int prevRound = std::fegetround();
  for (int rm : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    if (std::fesetround(rm) != 0) continue;
    for (int tc = 0; tc < 6; ++tc) {
      const int nProt = 24 + tc * 6;
      const int nArms = 4 + (tc % 4);
      const int perArm = 3 + (tc % 3);
      Case C = buildSymmetricComplex(0xB25900ULL + (uint64_t)tc * 31ULL, nProt, nArms, perArm, 120, (tc & 1) != 0);
      std::mt19937_64 gen(12345ULL + (uint64_t)tc);
      auto genRef = gen;
      std::vector<double> xtOut, gmOut;
      const b2::SymReport rep = b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, gen, xtOut, gmOut);
      std::vector<double> xtRef, gmRef;
      const auto reference = ref::symmetryTruth(C.P, C.keep, C.xp, C.standard, genRef, xtRef, gmRef);
      ++checked;
      auto checkVector = [&](const char* label, const std::vector<double>& got, const std::vector<double>& want) {
        if (got.size() != want.size()) {
          std::fprintf(stderr, "case %d rounding %d %s size %zu expected %zu\n", tc, rm, label, got.size(), want.size());
          return false;
        }
        for (size_t j = 0; j < got.size(); ++j) {
          if (canonBits(got[j]) != canonBits(want[j])) {
            std::fprintf(stderr, "case %d rounding %d %s[%zu] %a expected %a\n", tc, rm, label, j, got[j], want[j]);
            return false;
          }
        }
        return true;
      };
      if (rep.combos != reference.combos || rep.chosen != reference.chosen ||
          rep.atomSwaps != reference.atomSwaps || canonBits(rep.lddt) != canonBits(reference.lddt) || gen != genRef) {
        std::fprintf(stderr, "case %d rounding %d report (%d %d %d %a) expected (%d %d %d %a), RNG equal %d\n",
                     tc, rm, rep.combos, rep.chosen, rep.atomSwaps, rep.lddt,
                     reference.combos, reference.chosen, reference.atomSwaps, reference.lddt, int(gen == genRef));
        ++diffs;
      }
      if (!checkVector("xt", xtOut, xtRef)) ++diffs;
      if (!checkVector("gm", gmOut, gmRef)) ++diffs;
      digest = fnvMix(digest, (uint64_t)(uint32_t)rep.combos);
      digest = fnvMix(digest, (uint64_t)(uint32_t)rep.chosen);
      digest = fnvMix(digest, (uint64_t)(uint32_t)rep.atomSwaps);
      digest = fnvMix(digest, canonBits(rep.lddt));
      for (double v : xtOut) digest = fnvMix(digest, canonBits(v));
      for (double v : gmOut) digest = fnvMix(digest, canonBits(v));
    }
  }
  std::fesetround(prevRound);

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digest);
  std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
  if (!checked) { std::fprintf(stderr, "no supported rounding mode\n"); return 1; }
  if (diffs != 0) return 1;
  if (!expectedDigest.empty() && expectedDigest != hexBuf) {
    std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
    return 1;
  }
  if (!doBench) return 0;

  auto runBench = [](const char* label, int reps, auto&& fn) {
    volatile double sink = 0.0;
    sink = sink + fn();
    std::vector<double> times;
    for (int t = 0; t < 7; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink = sink + fn();
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH %-46s median=%.4f ms (min=%.4f, sink=%.3f)\n",
                label, times[times.size() / 2], times[0], (double)sink);
  };

  {
    Case med = buildSymmetricComplex(777, 120, 8, 6, 160, true);
    std::vector<double> xtOut, gmOut;
    runBench("symmetryTruth Stage-2 (120r + 48a x 160 perms)", 3, [&]() {
      std::mt19937_64 gen(99);
      auto rep = b2::symmetryTruth(med.P, med.keep, med.xp, med.standard, gen, xtOut, gmOut);
      return rep.lddt + (double)rep.atomSwaps;
    });
  }
  {
    Case wide = buildSymmetricComplex(888, 120, 12, 8, 300, false);
    std::vector<double> xtOut, gmOut;
    runBench("symmetryTruth Stage-2 (120r + 96a x 300 perms)", 2, [&]() {
      std::mt19937_64 gen(101);
      auto rep = b2::symmetryTruth(wide.P, wide.keep, wide.xp, wide.standard, gen, xtOut, gmOut);
      return rep.lddt + (double)rep.atomSwaps;
    });
  }
  return 0;
}

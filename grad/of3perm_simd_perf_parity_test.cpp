// Standalone 0-ULP parity (all 4 IEEE-754 rounding modes + runtime SIMD overrides) and warm benchmark
// for runtime AVX-512F/AVX2 SIMD + SoA PairStats in grad/of3perm.h (header-only and two-TU host-split).
//
// Build & run (header-only):
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -Igrad grad/of3perm_simd_perf_parity_test.cpp -o /tmp/of3perm_simd_test
//   /tmp/of3perm_simd_test
//   /tmp/of3perm_simd_test --digest
//   /tmp/of3perm_simd_test --bench --mode auto
//
// Build & run (two-TU host-split, matching nvcc train-of3 host TU):
//   g++ -std=c++17 -O2 -DLF_GRAD_OF3_PERM_HOST=1 -Igrad -c grad/of3perm_host.cpp -o /tmp/of3perm_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_OF3_PERM_HOST=1 -Igrad grad/of3perm_simd_perf_parity_test.cpp /tmp/of3perm_host.o -pthread -o /tmp/of3perm_simd_host_test
#include "of3perm.h"

#include <algorithm>
#include <array>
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
#include <vector>

namespace {

constexpr uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

inline uint64_t fnvBytes(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= (uint64_t)p[i];
    h *= FNV_PRIME;
  }
  return h;
}

inline uint64_t fnvDoubleCanonical(uint64_t h, double v) noexcept {
  uint64_t bits = 0;
  if (std::isnan(v)) {
    bits = 0x7ff8000000000000ULL;
  } else {
    std::memcpy(&bits, &v, sizeof(bits));
  }
  return fnvBytes(h, &bits, sizeof(bits));
}

inline uint64_t fnvDoubleVec(uint64_t h, const std::vector<double>& v) noexcept {
  const uint64_t n = (uint64_t)v.size();
  h = fnvBytes(h, &n, sizeof(n));
  for (double x : v) h = fnvDoubleCanonical(h, x);
  return h;
}

inline uint64_t fnvIntVec(uint64_t h, const std::vector<int>& v) noexcept {
  const uint64_t n = (uint64_t)v.size();
  h = fnvBytes(h, &n, sizeof(n));
  if (!v.empty()) h = fnvBytes(h, v.data(), v.size() * sizeof(int));
  return h;
}

inline uint64_t fnvStr(uint64_t h, const std::string& s) noexcept {
  const uint64_t n = (uint64_t)s.size();
  h = fnvBytes(h, &n, sizeof(n));
  if (!s.empty()) h = fnvBytes(h, s.data(), s.size());
  return h;
}

inline bool sameBits(double a, double b) noexcept {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

struct CaseData {
  std::string name;
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  bool spatial = false;
};

static CaseData makeComplex(const char* label, std::mt19937_64& rng, int nEntities, int copiesPerEnt,
                            int lenPerCopy, int nLigCopies, int ligAtoms, int ligNumAuts, int cropTokens,
                            bool spatial, int dense = 14, bool contiguousCrop = false) {
  CaseData C;
  C.name = label;
  C.spatial = spatial;
  auto& P = C.P;
  P.dense = dense;
  std::normal_distribution<double> noise(0.0, 0.35);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  static const char* bbNames[4] = {"N", "CA", "C", "O"};
  static const char* pheNames[11] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"};
  static const char* valNames[7] = {"N", "CA", "C", "O", "CB", "CG1", "CG2"};

  int asymId = 0;
  for (int e = 1; e <= nEntities; ++e) {
    for (int s = 0; s < copiesPerEnt; ++s) {
      const int chain = asymId++;
      const int fileChain = chain + 100;
      const double ang = 0.7 * s + 0.3 * e;
      const double ca = std::cos(ang), sa = std::sin(ang);
      const double tx = 35.0 * s, ty = 25.0 * e, tz = -15.0 * s;
      for (int r = 0; r < lenPerCopy; ++r) {
        const int t = P.n++;
        P.ent.push_back(e);
        P.sym.push_back(s);
        P.asym.push_back(chain);
        P.keyAsym.push_back(fileChain);
        P.molTok.push_back(r);
        P.ri.push_back(r + 1);
        P.ligand.push_back(0);
        P.centre.push_back(t * dense + 1);
        const int kind = (r + e) % 4;
        int nAtoms = 4;
        const char** names = bbNames;
        if (kind == 1 && dense >= 11) {
          nAtoms = 11;
          names = pheNames;
          P.perms[{fileChain, r + 1}] = {
              {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
              {"N", "CA", "C", "O", "CB", "CG", "CD2", "CD1", "CE2", "CE1", "CZ"},
          };
        } else if (kind == 2 && dense >= 7) {
          nAtoms = 7;
          names = valNames;
          P.perms[{fileChain, r + 1}] = {
              {"N", "CA", "C", "O", "CB", "CG1", "CG2"},
              {"N", "CA", "C", "O", "CB", "CG2", "CG1"},
          };
        }
        for (int a = 0; a < dense; ++a) {
          if (a < nAtoms) {
            P.name.emplace_back(names[a]);
            const double lx = r * 3.8 + a * 0.5, ly = (r % 3) * 1.5 + a * 0.3, lz = (a % 3) * 0.9;
            const double gx = ca * lx - sa * ly + tx;
            const double gy = sa * lx + ca * ly + ty;
            const double gz = lz + tz;
            P.xt.insert(P.xt.end(), {gx, gy, gz});
            P.gm.push_back(uni(rng) < 0.92 ? 1.0 : 0.0);
          } else {
            P.name.emplace_back("");
            P.xt.insert(P.xt.end(), {0.0, 0.0, 0.0});
            P.gm.push_back(0.0);
          }
        }
      }
    }
  }

  const int ligEnt = nEntities + 1;
  for (int s = 0; s < nLigCopies; ++s) {
    const int chain = asymId++;
    const int fileChain = chain + 500;
    std::vector<std::string> idOrder;
    for (int a = 0; a < ligAtoms; ++a) {
      const int t = P.n++;
      P.ent.push_back(ligEnt);
      P.sym.push_back(s);
      P.asym.push_back(chain);
      P.keyAsym.push_back(fileChain);
      P.molTok.push_back(a);
      P.ri.push_back(1);
      P.ligand.push_back(1);
      P.centre.push_back(t * dense);
      const std::string nm = "C" + std::to_string(a);
      idOrder.push_back(nm);
      for (int sl = 0; sl < dense; ++sl) {
        if (sl == 0) {
          P.name.push_back(nm);
          P.xt.insert(P.xt.end(), {12.0 * s + a * 1.4, -8.0 * s + (a % 2), 5.0 + a * 0.4});
          P.gm.push_back(uni(rng) < 0.95 ? 1.0 : 0.0);
        } else {
          P.name.emplace_back("");
          P.xt.insert(P.xt.end(), {0.0, 0.0, 0.0});
          P.gm.push_back(0.0);
        }
      }
    }
    if (ligAtoms > 1 && ligNumAuts >= 2) {
      std::vector<std::vector<std::string>> rows;
      rows.push_back(idOrder);
      for (int q = 1; q < ligNumAuts; ++q) {
        std::vector<std::string> perm((size_t)ligAtoms);
        for (int a = 0; a < ligAtoms; ++a) perm[(size_t)a] = idOrder[(size_t)((a + q) % ligAtoms)];
        if (q & 1) std::reverse(perm.begin(), perm.end());
        rows.push_back(std::move(perm));
      }
      P.perms[{fileChain, 1}] = std::move(rows);
    }
  }

  std::vector<int> all((size_t)P.n);
  for (int t = 0; t < P.n; ++t) all[(size_t)t] = t;
  if (cropTokens < P.n) {
    if (contiguousCrop) {
      all.resize((size_t)cropTokens);
    } else {
      std::shuffle(all.begin(), all.end(), rng);
      all.resize((size_t)cropTokens);
      std::sort(all.begin(), all.end());
    }
  }
  C.keep = all;

  C.xp.assign((size_t)C.keep.size() * (size_t)dense * 3, 0.0);
  for (size_t k = 0; k < C.keep.size(); ++k) {
    const int t = C.keep[k];
    int partner = t;
    if (!P.ligand[(size_t)t] && copiesPerEnt > 1) {
      const int swappedSym = (copiesPerEnt - 1) - P.sym[(size_t)t];
      const int delta = (swappedSym - P.sym[(size_t)t]) * lenPerCopy;
      if (t + delta >= 0 && t + delta < P.n && P.ent[(size_t)(t + delta)] == P.ent[(size_t)t]) partner = t + delta;
    }
    for (int s = 0; s < dense; ++s) {
      const size_t src = (size_t)partner * (size_t)dense + (size_t)s;
      const size_t dst = k * (size_t)dense + (size_t)s;
      if (!P.name[(size_t)t * (size_t)dense + (size_t)s].empty()) {
        C.xp[dst * 3 + 0] = P.xt[src * 3 + 1] + 5.0 + noise(rng);
        C.xp[dst * 3 + 1] = -P.xt[src * 3 + 0] - 3.0 + noise(rng);
        C.xp[dst * 3 + 2] = P.xt[src * 3 + 2] + 2.0 + noise(rng);
      }
    }
  }
  return C;
}

static std::vector<CaseData> buildParityCorpus(bool fast) {
  std::mt19937_64 rng(0x0f30510dULL);
  std::vector<CaseData> cases;

  // 1. Empty entry & empty crop
  {
    CaseData c;
    c.name = "empty_entry";
    c.P.n = 0; c.P.dense = 14;
    cases.push_back(c);
    c.name = "empty_entry_sp";
    c.spatial = true;
    cases.push_back(c);
  }

  // 2. Exact symmetry tie (2 identical copies + symmetric ligand exact tie -> deterministic tie-break)
  {
    CaseData c;
    c.name = "exact_symmetry_tie";
    auto& P = c.P;
    P.dense = 4;
    for (int s = 0; s < 4; ++s) {
      for (int r = 0; r < 6; ++r) {
        const int t = P.n++;
        P.ent.push_back(1); P.sym.push_back(s); P.asym.push_back(s); P.keyAsym.push_back(s + 10);
        P.molTok.push_back(r); P.ri.push_back(r + 1); P.ligand.push_back(0); P.centre.push_back(t * 4 + 1);
        const char* nm[4] = {"N", "CA", "CD1", "CD2"};
        for (int a = 0; a < 4; ++a) {
          P.name.emplace_back(nm[a]);
          const double y = (a == 2) ? 1.0 : ((a == 3) ? -1.0 : 0.0);
          P.xt.insert(P.xt.end(), {r * 3.8 + a * 0.2, y, 0.0});
          P.gm.push_back(1.0);
        }
        P.perms[{s + 10, r + 1}] = {{"N", "CA", "CD1", "CD2"}, {"N", "CA", "CD2", "CD1"}};
      }
    }
    for (int t = 0; t < P.n; ++t) c.keep.push_back(t);
    c.xp = P.xt;
    cases.push_back(std::move(c));
  }

  // 3. NaN / Inf / -0.0 / extreme coordinate edge cases (forces fallback paths)
  {
    auto c = makeComplex("nan_inf_extreme", rng, 1, 5, 10, 2, 7, 6, 40, false, 14);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    c.xp[0] = -0.0; c.xp[1] = -0.0; c.xp[2] = -0.0;
    c.xp[3 * 14 + 3] = qnan;
    c.xp[3 * 28 + 3] = inf;
    c.P.xt[3 * 1 + 0] = 1e-150;
    c.P.xt[3 * 1 + 1] = -1e-150;
    cases.push_back(std::move(c));
  }
  {
    auto c = makeComplex("huge_coords", rng, 1, 4, 8, 0, 0, 0, 32, false, 14);
    for (double& v : c.P.xt) v *= 1e140;
    for (double& v : c.xp) v *= 1e140;
    cases.push_back(std::move(c));
  }
  {
    auto c = makeComplex("all_unresolved_anchor", rng, 1, 3, 8, 1, 5, 4, 24, false, 14);
    std::fill(c.P.gm.begin(), c.P.gm.end(), 0.0);
    cases.push_back(std::move(c));
  }

  // 4. Tail-size sweep for copy counts (1..17) and ligand atom counts (1..17) + long (>8 char) names
  const int copySizes[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17};
  for (int nc : copySizes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "copies_%d_contig", nc);
    cases.push_back(makeComplex(buf, rng, 1, nc, 9, 1, nc, std::min(nc + 2, 12), nc * 9 + nc, false, 14, true));
    if (!fast || nc <= 9) {
      std::snprintf(buf, sizeof(buf), "copies_%d_sparse", nc);
      cases.push_back(makeComplex(buf, rng, 1, nc, 12, 2, std::min(nc, 11), 8, std::max(6, nc * 5), (nc & 1) != 0, 14, false));
    }
  }

  // 5. >8-char atom names (exercises Fallback Path C) & duplicate molTok (exercises dupGtMolTok path)
  {
    auto c = makeComplex("long_atom_names", rng, 1, 2, 6, 1, 5, 4, 17, false, 14);
    for (auto& nm : c.P.name) {
      if (!nm.empty()) nm = "LONGATOM_" + nm;
    }
    for (auto& kv : c.P.perms) {
      for (auto& row : kv.second) {
        for (auto& nm : row) nm = "LONGATOM_" + nm;
      }
    }
    cases.push_back(std::move(c));
  }
  {
    auto c = makeComplex("dup_gt_moltok", rng, 1, 4, 10, 0, 0, 0, 28, false, 14);
    c.P.molTok[1] = c.P.molTok[0];
    c.P.molTok[11] = c.P.molTok[10];
    cases.push_back(std::move(c));
  }

  // 6. Realistic multi-chain / multi-copy / symmetric-ligand complexes
  cases.push_back(makeComplex("homotetramer_crop", rng, 1, 4, 80, 2, 18, 12, 160, false, 14));
  cases.push_back(makeComplex("hetero_12mer_sp", rng, 2, 6, 60, 3, 24, 16, 220, true, 14));
  cases.push_back(makeComplex("homomer_24mer", rng, 1, 24, 30, 0, 0, 0, 240, false, 14));
  cases.push_back(makeComplex("symlig_32a_32aut", rng, 1, 2, 40, 4, 32, 32, 208, false, 14));
  if (!fast) {
    cases.push_back(makeComplex("homomer_40mer", rng, 1, 40, 40, 0, 0, 0, 480, false, 14));
    cases.push_back(makeComplex("symlig_64a_48aut", rng, 1, 2, 60, 4, 64, 48, 376, false, 14));
  }
  return cases;
}

static uint64_t hashCorpusInMode(const std::vector<CaseData>& cases, int roundMode) {
  if (std::fesetround(roundMode) != 0) {
    std::fprintf(stderr, "FAIL: fesetround(%d) failed\n", roundMode);
    std::exit(1);
  }
  uint64_t h = FNV_OFFSET;
  std::vector<double> xt, gm;
  std::string rep;
  for (const auto& c : cases) {
    const auto ent = of3::swappableEntities(c.P);
    h = fnvIntVec(h, ent);
    of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, c.spatial);
    h = fnvDoubleVec(h, xt);
    h = fnvDoubleVec(h, gm);
    h = fnvStr(h, rep);
  }
  return h;
}

static uint64_t runAllModesDigest(const std::vector<CaseData>& cases, uint64_t perMode[4]) {
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  uint64_t combined = FNV_OFFSET;
  for (int m = 0; m < 4; ++m) {
    perMode[m] = hashCorpusInMode(cases, modes[m]);
    combined = fnvBytes(combined, &perMode[m], sizeof(perMode[m]));
  }
  std::fesetround(FE_TONEAREST);
  return combined;
}

inline const char* currentDispatchTier() noexcept {
#ifdef OF3PERM_HAS_RUNTIME_SIMD
  return of3::detail::activeSimdTierName();
#else
  return "scalar";
#endif
}

inline void applyModeOverride(const char* modeStr) noexcept {
#ifdef OF3PERM_HAS_RUNTIME_SIMD
  if (std::strcmp(modeStr, "scalar") == 0) of3::detail::simdModeOverride() = 1;
  else if (std::strcmp(modeStr, "avx2") == 0) of3::detail::simdModeOverride() = 2;
  else if (std::strcmp(modeStr, "avx512") == 0) of3::detail::simdModeOverride() = 3;
  else of3::detail::simdModeOverride() = 0;
#else
  (void)modeStr;
#endif
}

inline const char* buildLayoutName() noexcept {
#if defined(LF_GRAD_OF3_PERM_HOST) && LF_GRAD_OF3_PERM_HOST
  return "host-split";
#else
  return "header-only";
#endif
}

#if defined(OF3PERM_HAS_RUNTIME_SIMD) && !(defined(LF_GRAD_OF3_PERM_HOST) && LF_GRAD_OF3_PERM_HOST)
static uint64_t verifyDirectKernels(bool fast) {
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  uint64_t diffs = 0;

  // 1. computeDist2Matrix: 0-ULP parity across auto / AVX-512F / AVX2 / scalar and all 4 rounding modes
  //    across tail sizes 0..33, NaN, Inf, -0.0, subnormals.
  const size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 23, 24, 25, 31, 32, 33};
  std::mt19937_64 rng(0xd2a7a111ULL);
  std::uniform_real_distribution<double> uCoord(-250.0, 250.0);
  for (int rm : modes) {
    if (std::fesetround(rm) != 0) return 1;
    for (size_t pCnt : {size_t(0), size_t(1), size_t(3), size_t(4), size_t(5), size_t(9)}) {
      for (size_t gCnt : sizes) {
        if (fast && pCnt > 5 && gCnt > 17) continue;
        std::vector<double> px(pCnt), py(pCnt), pz(pCnt), gx(gCnt), gy(gCnt), gz(gCnt);
        for (size_t i = 0; i < pCnt; ++i) { px[i] = uCoord(rng); py[i] = uCoord(rng); pz[i] = uCoord(rng); }
        for (size_t j = 0; j < gCnt; ++j) { gx[j] = uCoord(rng); gy[j] = uCoord(rng); gz[j] = uCoord(rng); }
        if (pCnt > 0 && gCnt > 0) {
          px[0] = -0.0; gx[0] = +0.0;
          if (gCnt > 1) gx[1] = std::numeric_limits<double>::quiet_NaN();
          if (gCnt > 2) gy[2] = std::numeric_limits<double>::infinity();
          if (gCnt > 3) gz[3] = 1e-310;
        }
        std::vector<double> ref(pCnt * gCnt, 0.0), out(pCnt * gCnt, 0.0);
        of3::detail::simdModeOverride() = 1;  // scalar
        of3::detail::computeDist2Matrix(px.data(), py.data(), pz.data(), pCnt, gx.data(), gy.data(), gz.data(), gCnt, ref.data());
        for (int ov : {0, 2, 3}) {
          of3::detail::simdModeOverride() = ov;
          std::fill(out.begin(), out.end(), -1.0);
          of3::detail::computeDist2Matrix(px.data(), py.data(), pz.data(), pCnt, gx.data(), gy.data(), gz.data(), gCnt, out.data());
          for (size_t i = 0; i < ref.size(); ++i) {
            if (!sameBits(ref[i], out[i])) ++diffs;
          }
        }
      }
    }
  }
  of3::detail::simdModeOverride() = 0;

  const uint64_t d2Diffs = diffs;
  // 2. weightedAlignUnit vs of3::weightedAlign: 0-ULP parity across all 4 rounding modes + edge cases.
  const int alignTrials = fast ? 30 : 200;
  for (int rm : modes) {
    if (std::fesetround(rm) != 0) return 1;
    for (int trial = 0; trial < alignTrials; ++trial) {
      const size_t n = (trial == 0) ? 0 : (trial == 1 ? 1 : (size_t)(2 + (rng() % 128)));
      std::vector<double> ax(n), ay(n), az(n), bx(n), by(n), bz(n);
      std::vector<double> aFlat(n * 3), bFlat(n * 3), w(n, 1.0);
      for (size_t i = 0; i < n; ++i) {
        ax[i] = uCoord(rng); ay[i] = uCoord(rng); az[i] = uCoord(rng);
        bx[i] = uCoord(rng); by[i] = uCoord(rng); bz[i] = uCoord(rng);
      }
      if (trial == 2 && n >= 4) { ax[0] = 0.0; ay[0] = -0.0; bx[1] = -0.0; }
      if (trial == 3 && n >= 4) { ax[0] = std::numeric_limits<double>::quiet_NaN(); }
      if (trial == 4 && n >= 4) { bx[0] = std::numeric_limits<double>::infinity(); }
      if (trial == 5 && n >= 4) { for (size_t i = 0; i < n; ++i) { ax[i] *= 1e140; bx[i] *= 1e140; } }
      if (trial == 6 && n >= 4) { for (size_t i = 0; i < n; ++i) { ax[i] *= 1e-140; bx[i] *= 1e-140; } }
      if (trial == 7 && n >= 4) { for (size_t i = 0; i < n; ++i) { ax[i] = 1.0; ay[i] = 2.0; az[i] = 3.0; } }
      for (size_t i = 0; i < n; ++i) {
        aFlat[i * 3 + 0] = ax[i]; aFlat[i * 3 + 1] = ay[i]; aFlat[i * 3 + 2] = az[i];
        bFlat[i * 3 + 0] = bx[i]; bFlat[i * 3 + 1] = by[i]; bFlat[i * 3 + 2] = bz[i];
      }
      double Rref[3][3], tref[3], Ropt[3][3], topt[3];
      of3::weightedAlign(aFlat, bFlat, w, Rref, tref);
      of3::detail::weightedAlignUnit(ax.data(), ay.data(), az.data(), bx.data(), by.data(), bz.data(), n, Ropt, topt);
      for (int p = 0; p < 3; ++p) {
        if (!sameBits(tref[p], topt[p])) ++diffs;
        for (int q = 0; q < 3; ++q) {
          if (!sameBits(Rref[p][q], Ropt[p][q])) ++diffs;
        }
      }
    }
  }
  std::fesetround(FE_TONEAREST);
  if (diffs != 0) {
    std::fprintf(stderr, "FAIL verifyDirectKernels: d2Diffs=%llu alignDiffs=%llu\n",
                 (unsigned long long)d2Diffs, (unsigned long long)(diffs - d2Diffs));
  }
  return diffs;
}
#endif

struct BenchSpec {
  const char* label;
  int nEnt, copies, len, ligCopies, ligAtoms, ligAuts, crop, iters;
  bool spatial;
};

static void runBench(const char* modeStr) {
  applyModeOverride(modeStr);
  const char* tier = currentDispatchTier();
  std::mt19937_64 rng(42);
  const BenchSpec specs[] = {
      {"homotetramer_1200_crop384", 1, 4, 290, 2, 20, 2, 384, 60, false},
      {"hetero_12mer_3000_crop384", 2, 6, 245, 3, 20, 2, 384, 40, false},
      {"proteasome_24mer_5400_crop640", 2, 12, 225, 0, 0, 0, 640, 30, false},
      {"homomer_48mer_4800_crop1536", 1, 48, 100, 0, 0, 0, 1536, 12, false},
      {"symlig_8x64a_64aut_full", 1, 4, 120, 8, 64, 64, 992, 20, false},
      {"symlig_6x128a_128aut_full", 1, 2, 120, 6, 128, 128, 1008, 12, false},
  };
  double totalMs = 0.0;
  uint64_t digest = FNV_OFFSET;
  std::vector<double> xt, gm;
  std::string rep;
  for (const auto& sp : specs) {
    auto c = makeComplex(sp.label, rng, sp.nEnt, sp.copies, sp.len, sp.ligCopies, sp.ligAtoms, sp.ligAuts,
                         sp.crop, sp.spatial, 14);
    of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, c.spatial);  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < sp.iters; ++i) {
      of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, c.spatial);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / sp.iters;
    totalMs += ms;
    digest = fnvDoubleVec(digest, xt);
    digest = fnvDoubleVec(digest, gm);
    digest = fnvStr(digest, rep);
    std::printf("WORKLOAD %-30s BUILD=%-11s TIER=%-8s %.4f ms\n", sp.label, buildLayoutName(), tier, ms);
  }
  std::printf("BENCH_TOTAL BUILD=%-11s TIER=%-8s %.4f ms DIGEST=%016llx\n",
              buildLayoutName(), tier, totalMs, (unsigned long long)digest);
#ifdef OF3PERM_HAS_RUNTIME_SIMD
  of3::detail::simdModeOverride() = 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  bool digestOnly = false;
  bool fast = false;
  const char* modeStr = "auto";
  const char* refDigestStr = nullptr;
  const char* dump = nullptr;
  const char* compare = nullptr;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    else if (std::strcmp(argv[i], "--digest") == 0) digestOnly = true;
    else if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) modeStr = argv[++i];
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) refDigestStr = argv[++i];
    else if (std::strcmp(argv[i], "--dump-out") == 0 && i + 1 < argc) dump = argv[++i];
    else if (std::strcmp(argv[i], "--compare-out") == 0 && i + 1 < argc) compare = argv[++i];
    else { std::fprintf(stderr, "unexpected or incomplete argument: %s\n", argv[i]); return 2; }
  }

  if ((dump && compare) || ((dump || compare) && (bench || digestOnly))) return 2;
  if (bench) {
    runBench(modeStr);
    return 0;
  }

  const auto cases = buildParityCorpus(fast);
  if (digestOnly) {
    applyModeOverride(modeStr);
    const char* tier = currentDispatchTier();
    uint64_t perMode[4] = {};
    const uint64_t combined = runAllModesDigest(cases, perMode);
    std::printf("DIGEST_ROW BUILD=%-11s TIER=%-8s DIGEST=%016llx NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
                buildLayoutName(), tier, (unsigned long long)combined, (unsigned long long)perMode[0],
                (unsigned long long)perMode[1], (unsigned long long)perMode[2], (unsigned long long)perMode[3]);
#ifdef OF3PERM_HAS_RUNTIME_SIMD
    of3::detail::simdModeOverride() = 0;
#endif
    if (refDigestStr) {
      const uint64_t want = std::strtoull(refDigestStr, nullptr, 16);
      if (combined != want) {
        std::fprintf(stderr, "FAIL: digest mismatch got=%016llx want=%016llx\n",
                     (unsigned long long)combined, (unsigned long long)want);
        return 1;
      }
    }
    return 0;
  }

  uint64_t perMode[4] = {};
  uint64_t combined = 0;
  uint64_t totalDiffs = 0;
#ifdef OF3PERM_HAS_RUNTIME_SIMD
#if !(defined(LF_GRAD_OF3_PERM_HOST) && LF_GRAD_OF3_PERM_HOST)
  totalDiffs += verifyDirectKernels(fast);
#endif
  const int overrides[] = {1, 2, 3, 0};  // scalar, AVX2, AVX-512F, auto
  const char* ovNames[] = {"scalar", "avx2", "avx512", "auto"};
  uint64_t scalarModes[4] = {};
  uint64_t scalarCombined = 0;
  for (int idx = 0; idx < 4; ++idx) {
    of3::detail::simdModeOverride() = overrides[idx];
    const char* tier = currentDispatchTier();
    uint64_t curModes[4] = {};
    const uint64_t curCombined = runAllModesDigest(cases, curModes);
    uint64_t rowDiffs = 0;
    if (idx == 0) {
      scalarCombined = curCombined;
      for (int m = 0; m < 4; ++m) scalarModes[m] = curModes[m];
    } else {
      for (int m = 0; m < 4; ++m) {
        if (curModes[m] != scalarModes[m]) {
          ++rowDiffs;
          std::fprintf(stderr, "FAIL: override=%s tier=%s roundMode=%d digest=%016llx != scalar=%016llx\n",
                       ovNames[idx], tier, m, (unsigned long long)curModes[m], (unsigned long long)scalarModes[m]);
        }
      }
      if (curCombined != scalarCombined) ++rowDiffs;
    }
    totalDiffs += rowDiffs;
    std::printf("PARITY_ROW BUILD=%-11s REQ=%-6s TIER=%-8s DIFFS=%llu DIGEST=%016llx NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
                buildLayoutName(), ovNames[idx], tier, (unsigned long long)rowDiffs, (unsigned long long)curCombined,
                (unsigned long long)curModes[0], (unsigned long long)curModes[1],
                (unsigned long long)curModes[2], (unsigned long long)curModes[3]);
  }
  of3::detail::simdModeOverride() = 0;
  combined = scalarCombined;
  for (int m = 0; m < 4; ++m) perMode[m] = scalarModes[m];
#else
  combined = runAllModesDigest(cases, perMode);
  std::printf("PARITY_ROW BUILD=%-11s REQ=auto   TIER=%-8s DIFFS=0 DIGEST=%016llx NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
              buildLayoutName(), currentDispatchTier(), (unsigned long long)combined,
              (unsigned long long)perMode[0], (unsigned long long)perMode[1],
              (unsigned long long)perMode[2], (unsigned long long)perMode[3]);
#endif

  if (refDigestStr) {
    const uint64_t want = std::strtoull(refDigestStr, nullptr, 16);
    if (combined != want) {
      ++totalDiffs;
      std::fprintf(stderr, "FAIL: ref-digest mismatch got=%016llx want=%016llx\n",
                   (unsigned long long)combined, (unsigned long long)want);
    }
  }

  // Use the same-machine header build as the reference for the split host object.
  // Each invocation also checks its own available dispatch tiers above.
  if (dump && totalDiffs == 0) {
    FILE* out = std::fopen(dump, "wb");
    if (!out) return 2;
    const bool ok = std::fwrite(perMode, sizeof(perMode), 1, out) == 1;
    if (std::fclose(out) != 0 || !ok) return 2;
  }
  if (compare) {
    FILE* in = std::fopen(compare, "rb");
    if (!in) return 2;
    uint64_t expected[4];
    const bool ok = std::fread(expected, sizeof(expected), 1, in) == 1 &&
                    std::fgetc(in) == EOF && !std::ferror(in);
    if (std::fclose(in) != 0 || !ok) return 2;
    for (int m = 0; m < 4; ++m) {
      if (expected[m] == perMode[m]) continue;
      std::fprintf(stderr, "FAIL: split host mode %d got %016llx expected %016llx\n", m,
                   (unsigned long long)perMode[m], (unsigned long long)expected[m]);
      ++totalDiffs;
    }
  }

  std::printf("%s BUILD=%s TIER=%s CASES=%zu DIFFS=%llu DIGEST=%016llx NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
              totalDiffs == 0 ? "PASS" : "FAIL", buildLayoutName(), currentDispatchTier(), cases.size(),
              (unsigned long long)totalDiffs, (unsigned long long)combined,
              (unsigned long long)perMode[0], (unsigned long long)perMode[1],
              (unsigned long long)perMode[2], (unsigned long long)perMode[3]);
  return totalDiffs == 0 ? 0 : 1;
}

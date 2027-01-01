// Standalone 0-ULP (memcmp == 0) bit-exact parity + performance test for grad/boltz2sym.h and grad/af2loss.h.
// Compares optimized implementations against verbatim pre-optimization reference kernels across:
//   - Real fixtures/5caj-crystal.pdb (4x~1000-atom tetramer for boltz2sym; 510-residue structure for af2loss)
//   - Partial crops, >100 combos (RNG shuffle parity), asymmetric tokenization, Stage-2 overflow rebuild
//   - Adversarial edge cases: NaN/Inf (active & masked), 1e9 boundary straddling, 1e15 extreme coords,
//     50,000 A sparse HashCSR boxes, exact cutoff +/-1 ULP boundaries, coincident atoms, ties, custom ex, -0.0 dx.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "af2loss.h"
#include "boltz2sym.h"
#include "boltz2sym_test_ref.h"

namespace ref {

// Verbatim pre-optimization baseline grad::af2loss::violationLoss
static double violationLoss(const grad::af2loss::Truth& T, const double* x, double scale, double* dx,
                            grad::af2loss::Terms& out) {
  using namespace grad::af2loss;
  const int L = T.L;
  const double* ex = T.atomExists14.data();
  auto P = [&](int i, int k) { return x + (size_t)i * 42 + k * 3; };
  auto D = [&](int i, int k) { return dx + (size_t)i * 42 + k * 3; };
  double numAtoms = 0;
  for (int k = 0; k < L * 14; ++k) numAtoms += ex[k];
  double sCN = 0, mCN = 0, sCACN = 0, mCACN = 0, sCNCA = 0, mCNCA = 0;
  std::vector<double> lenCN(L), lenCAC(L), lenNCA(L), errCN(L), errCACN(L), errCNCA(L), cos1(L), cos2(L), gtL(L), sdL(L);
  std::vector<double> mkCN(L, 0), mkCACN(L, 0), mkCNCA(L, 0);
  const double tol = 12;
  for (int i = 0; i + 1 < L; ++i) {
    const double gap = (T.residueIndex[i + 1] - T.residueIndex[i]) == 1.0 ? 1 : 0;
    mkCN[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCACN[i] = ex[i * 14 + 1] * ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCNCA[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * ex[(i + 1) * 14 + 1] * gap;
    if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
    const bool pro = T.aatype[i + 1] == AF2T_PRO;
    const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
    lenCN[i] = dist(c, n, 1e-6);
    double u2[3];
    for (int k = 0; k < 3; ++k) u2[k] = (n[k] - c[k]) / lenCN[i];
    if (mkCN[i] > 0) {
      gtL[i] = pro ? AF2T_CN_LENGTH[1] : AF2T_CN_LENGTH[0];
      sdL[i] = pro ? AF2T_CN_STDDEV[1] : AF2T_CN_STDDEV[0];
      errCN[i] = std::sqrt(1e-6 + (lenCN[i] - gtL[i]) * (lenCN[i] - gtL[i]));
      sCN += mkCN[i] * std::max(0.0, errCN[i] - tol * sdL[i]);
      mCN += mkCN[i];
    }
    if (mkCACN[i] > 0) {
      lenCAC[i] = dist(ca, c, 1e-6);
      double u1[3];
      for (int k = 0; k < 3; ++k) u1[k] = (ca[k] - c[k]) / lenCAC[i];
      cos1[i] = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
      errCACN[i] = std::sqrt(1e-6 + (cos1[i] - AF2T_COS_CA_C_N[0]) * (cos1[i] - AF2T_COS_CA_C_N[0]));
      sCACN += mkCACN[i] * std::max(0.0, errCACN[i] - tol * AF2T_CN_STDDEV[0]);
      mCACN += mkCACN[i];
    }
    if (mkCNCA[i] > 0) {
      lenNCA[i] = dist(n, ca2, 1e-6);
      double u3[3];
      for (int k = 0; k < 3; ++k) u3[k] = (ca2[k] - n[k]) / lenNCA[i];
      cos2[i] = -(u2[0] * u3[0] + u2[1] * u3[1] + u2[2] * u3[2]);
      errCNCA[i] = std::sqrt(1e-6 + (cos2[i] - AF2T_COS_C_N_CA[0]) * (cos2[i] - AF2T_COS_C_N_CA[0]));
      sCNCA += mkCNCA[i] * std::max(0.0, errCNCA[i] - tol * AF2T_COS_C_N_CA[1]);
      mCNCA += mkCNCA[i];
    }
  }
  out.bondCN = sCN / (mCN + 1e-6);
  out.angleCACN = sCACN / (mCACN + 1e-6);
  out.angleCNCA = sCNCA / (mCNCA + 1e-6);
  if (dx) {
    for (int i = 0; i + 1 < L; ++i) {
      if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
      const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
      double vCN[3], vCAC[3] = {0, 0, 0}, vNCA[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) vCN[k] = n[k] - c[k];
      double gLenCN = 0;
      double gU1[3] = {0, 0, 0}, gU2[3] = {0, 0, 0}, gU3[3] = {0, 0, 0};
      bool hasU1 = false, hasU2 = false, hasU3 = false;
      if (mkCN[i] > 0 && errCN[i] - tol * sdL[i] > 0) gLenCN += scale * mkCN[i] / (mCN + 1e-6) * (lenCN[i] - gtL[i]) / errCN[i];
      if (mkCACN[i] > 0 && errCACN[i] - tol * AF2T_CN_STDDEV[0] > 0) {
        const double g = scale * mkCACN[i] / (mCACN + 1e-6) * (cos1[i] - AF2T_COS_CA_C_N[0]) / errCACN[i];
        for (int k = 0; k < 3; ++k) { vCAC[k] = ca[k] - c[k]; gU1[k] += g * vCN[k] / lenCN[i]; gU2[k] += g * vCAC[k] / lenCAC[i]; }
        hasU1 = hasU2 = true;
      }
      if (mkCNCA[i] > 0 && errCNCA[i] - tol * AF2T_COS_C_N_CA[1] > 0) {
        const double g = scale * mkCNCA[i] / (mCNCA + 1e-6) * (cos2[i] - AF2T_COS_C_N_CA[0]) / errCNCA[i];
        for (int k = 0; k < 3; ++k) { vNCA[k] = ca2[k] - n[k]; gU2[k] -= g * vNCA[k] / lenNCA[i]; gU3[k] -= g * vCN[k] / lenCN[i]; }
        hasU2 = hasU3 = true;
      }
      if (gLenCN != 0 || hasU2) {
        double b[3] = {0, 0, 0};
        if (hasU2) unitBack(vCN, lenCN[i], gU2, b);
        for (int k = 0; k < 3; ++k) {
          const double gCN = (gLenCN != 0 ? gLenCN * vCN[k] / lenCN[i] : 0.0) + b[k];
          D(i + 1, 0)[k] += gCN; D(i, 2)[k] -= gCN;
        }
      }
      if (hasU1) {
        double a[3]; unitBack(vCAC, lenCAC[i], gU1, a);
        for (int k = 0; k < 3; ++k) { D(i, 1)[k] += a[k]; D(i, 2)[k] -= a[k]; }
      }
      if (hasU3) {
        double cc[3]; unitBack(vNCA, lenNCA[i], gU3, cc);
        for (int k = 0; k < 3; ++k) { D(i + 1, 1)[k] += cc[k]; D(i + 1, 0)[k] -= cc[k]; }
      }
    }
  }
  std::vector<double> radius((size_t)L * 14);
  for (int i = 0; i < L; ++i)
    for (int k = 0; k < 14; ++k) radius[i * 14 + k] = ex[i * 14 + k] * AF2T_VDW37[AF2T_ATOM14_TO_37[clampAa(T.aatype[i]) * 14 + k]];
  const double clashScale = 2 / (1e-6 + numAtoms);
  const int W = workers(L);
  std::vector<double> part(W, 0);
  std::vector<std::vector<double>> dxw(dx ? W : 0, std::vector<double>(dx ? (size_t)L * 42 : 0, 0));
  parallelFor(L, [&](int i0, int i1, int w) {
    double s = 0;
    for (int i = i0; i < i1; ++i)
      for (int j = 0; j < L; ++j) {
        if (!(T.residueIndex[i] < T.residueIndex[j])) continue;
        const bool next = T.residueIndex[i] + 1 == T.residueIndex[j];
        for (int a = 0; a < 14; ++a) {
          if (ex[i * 14 + a] == 0) continue;
          for (int b = 0; b < 14; ++b) {
            if (ex[j * 14 + b] == 0) continue;
            if (next && a == 2 && b == 0) continue;
            if (a == AF2T_CYS_SG14 && b == AF2T_CYS_SG14) continue;
            const double* p = P(i, a); const double* q = P(j, b);
            const double d = dist(p, q, 1e-10);
            const double e = radius[i * 14 + a] + radius[j * 14 + b] - 1.5 - d;
            if (e <= 0) continue;
            s += e;
            if (dx) {
              const double g = -scale * clashScale / d;
              for (int k = 0; k < 3; ++k) {
                dxw[w][(size_t)i * 42 + a * 3 + k] += g * (p[k] - q[k]);
                dxw[w][(size_t)j * 42 + b * 3 + k] -= g * (p[k] - q[k]);
              }
            }
          }
        }
      }
    part[w] = s;
  });
  double clash = 0;
  for (double v : part) clash += v;
  if (dx) for (auto& b : dxw) for (size_t k = 0; k < b.size(); ++k) dx[k] += b[k];
  double within = 0;
  for (int i = 0; i < L; ++i) {
    const int t = clampAa(T.aatype[i]);
    for (int a = 0; a < 14; ++a)
      for (int b = 0; b < 14; ++b) {
        if (a == b || ex[i * 14 + a] == 0 || ex[i * 14 + b] == 0) continue;
        const double* p = P(i, a); const double* q = P(i, b);
        const double d = dist(p, q, 1e-10);
        const double lo = AF2T_BOUND_LO[(t * 14 + a) * 14 + b], hi = AF2T_BOUND_HI[(t * 14 + a) * 14 + b];
        double l = 0, gd = 0;
        if (lo - d > 0) { l += lo - d; gd -= 1; }
        if (d - hi > 0) { l += d - hi; gd += 1; }
        within += l;
        if (dx && gd != 0) {
          const double g = scale * clashScale * gd / d;
          for (int k = 0; k < 3; ++k) { D(i, a)[k] += g * (p[k] - q[k]); D(i, b)[k] -= g * (p[k] - q[k]); }
        }
      }
  }
  out.clash = 2 * clash; out.within = 2 * within;
  out.violation = out.bondCN + out.angleCACN + out.angleCNCA + (out.clash + out.within) / (1e-6 + numAtoms);
  return out.violation;
}

}  // namespace ref

static int gFailures = 0;

static bool bitEq(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

static bool bitEqVec(const std::vector<double>& a, const std::vector<double>& b, const char* label, const char* field) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL %s (%s): size %zu != %zu\n", label, field, a.size(), b.size());
    ++gFailures;
    return false;
  }
  if (a.empty()) return true;
  if (std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0) return true;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bitEq(a[i], b[i])) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], 8); std::memcpy(&ub, &b[i], 8);
      std::fprintf(stderr, "FAIL %s (%s[%zu]): opt=%.17g (0x%016llx) != ref=%.17g (0x%016llx)\n",
                   label, field, i, a[i], (unsigned long long)ua, b[i], (unsigned long long)ub);
      ++gFailures;
      return false;
    }
  }
  return true;
}

static void verifyBoltz2(const char* label, const of3::PermInput& P, const std::vector<int>& keep,
                         const std::vector<double>& xp, const std::vector<std::string>& standard, uint64_t seed = 42,
                         int eligible = -1) {
  std::mt19937_64 gOpt(seed), gRef(seed);
  std::vector<double> xtOpt, gmOpt, xtRef, gmRef;
  const b2::SymReport rOpt = b2::symmetryTruth(P, keep, xp, standard, gOpt, xtOpt, gmOpt);
  const b2::SymReport rRef = ref::symmetryTruth(P, keep, xp, standard, gRef, xtRef, gmRef);
  if (eligible >= 0 && (rOpt.combos != std::min(100, eligible) ||
                        (gOpt != std::mt19937_64(seed)) != (eligible > 100))) {
    std::fprintf(stderr, "FAIL %s (eligible=%d, retained=%d, shuffled=%d)\n",
                 label, eligible, rOpt.combos, (int)(gOpt != std::mt19937_64(seed)));
    ++gFailures;
  }
  if (rOpt.combos != rRef.combos || rOpt.chosen != rRef.chosen || rOpt.atomSwaps != rRef.atomSwaps ||
      !bitEq(rOpt.lddt, rRef.lddt) || gOpt != gRef) {
    std::fprintf(stderr,
                 "FAIL %s (SymReport/RNG): opt=(combos=%d chosen=%d lddt=%.17g swaps=%d) != ref=(%d %d %.17g %d) rngEq=%d\n",
                 label, rOpt.combos, rOpt.chosen, rOpt.lddt, rOpt.atomSwaps,
                 rRef.combos, rRef.chosen, rRef.lddt, rRef.atomSwaps, (int)(gOpt == gRef));
    ++gFailures;
    return;
  }
  bitEqVec(xtOpt, xtRef, label, "xtOut");
  bitEqVec(gmOpt, gmRef, label, "gmOut");
}

static void verifyViolation(const char* label, const grad::af2loss::Truth& T, const std::vector<double>& x,
                            double scale, bool withDx, const std::vector<double>* initDx = nullptr) {
  grad::af2loss::Terms tOpt, tRef;
  std::vector<double> dxOpt, dxRef;
  if (withDx) {
    dxOpt = initDx ? *initDx : std::vector<double>((size_t)T.L * 42, 0.0);
    dxRef = dxOpt;
  }
  const double vOpt = grad::af2loss::violationLoss(T, x.data(), scale, withDx ? dxOpt.data() : nullptr, tOpt);
  const double vRef = ref::violationLoss(T, x.data(), scale, withDx ? dxRef.data() : nullptr, tRef);
  if (!bitEq(vOpt, vRef) || !bitEq(tOpt.clash, tRef.clash) || !bitEq(tOpt.within, tRef.within) ||
      !bitEq(tOpt.bondCN, tRef.bondCN) || !bitEq(tOpt.angleCACN, tRef.angleCACN) ||
      !bitEq(tOpt.angleCNCA, tRef.angleCNCA) || !bitEq(tOpt.violation, tRef.violation)) {
    std::fprintf(stderr, "FAIL %s (Terms): opt=(clash=%.17g viol=%.17g) != ref=(clash=%.17g viol=%.17g)\n",
                 label, tOpt.clash, tOpt.violation, tRef.clash, tRef.violation);
    ++gFailures;
    return;
  }
  if (withDx) bitEqVec(dxOpt, dxRef, label, "dx");
}

struct PdbRes {
  char chain = 'A';
  int resSeq = 0;
  std::string resName;
  int aa = 20;
  std::vector<std::string> atomNames;
  std::vector<double> coords;
  double pos37[37 * 3] = {};
  double mask37[37] = {};
};

static std::vector<PdbRes> loadPdb(const std::string& path) {
  std::ifstream f(path);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
  std::map<std::string, int> resMap, atomMap;
  for (int t = 0; t < 21; ++t) resMap[grad::af2loss::AF2T_RESNAMES[t]] = t;
  for (int k = 0; k < 37; ++k) atomMap[grad::af2loss::AF2T_ATOM37_NAMES[k]] = k;
  std::vector<PdbRes> out;
  std::string line, lastKey;
  while (std::getline(f, line)) {
    if (line.compare(0, 4, "ATOM") != 0 || line.size() < 54) continue;
    if (line[16] != ' ' && line[16] != 'A') continue;
    std::string rn = line.substr(17, 3), an = line.substr(12, 4);
    an.erase(0, an.find_first_not_of(' '));
    an.erase(an.find_last_not_of(' ') + 1);
    if (!resMap.count(rn) || rn == "UNK" || !atomMap.count(an)) continue;
    const std::string key = line.substr(21, 6);
    if (key != lastKey) {
      PdbRes r; r.chain = line[21]; r.resSeq = std::stoi(line.substr(22, 4)); r.resName = rn; r.aa = resMap[rn];
      out.push_back(r); lastKey = key;
    }
    PdbRes& cur = out.back();
    double x = std::stod(line.substr(30, 8)), y = std::stod(line.substr(38, 8)), z = std::stod(line.substr(46, 8));
    const int k = atomMap[an];
    cur.pos37[k * 3 + 0] = x; cur.pos37[k * 3 + 1] = y; cur.pos37[k * 3 + 2] = z; cur.mask37[k] = 1.0;
    cur.atomNames.push_back(an);
    cur.coords.push_back(x); cur.coords.push_back(y); cur.coords.push_back(z);
  }
  return out;
}

struct BoltzCase {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::vector<std::string> standard;
  size_t totalAtoms = 0;
};

static BoltzCase makeBoltzMultimer(const std::vector<PdbRes>& pdb, int nChains, int maxAtomsPerChain, bool partialCrop = false) {
  std::vector<PdbRes> chainA;
  int atomCount = 0;
  for (const auto& r : pdb) {
    if (r.chain != 'A') continue;
    if (atomCount + (int)r.atomNames.size() > maxAtomsPerChain && !chainA.empty()) break;
    chainA.push_back(r);
    atomCount += (int)r.atomNames.size();
  }
  const int nRes = (int)chainA.size(), D = 14;
  double cx = 0, cy = 0, cz = 0;
  for (const auto& r : chainA)
    for (size_t i = 0; i < r.atomNames.size(); ++i) {
      cx += r.coords[i * 3 + 0]; cy += r.coords[i * 3 + 1]; cz += r.coords[i * 3 + 2];
    }
  cx /= atomCount; cy /= atomCount; cz /= atomCount;

  BoltzCase C;
  C.P.n = nChains * nRes; C.P.dense = D;
  C.P.ent.assign(C.P.n, 0); C.P.sym.resize(C.P.n); C.P.asym.resize(C.P.n);
  C.P.molTok.resize(C.P.n); C.P.ri.resize(C.P.n); C.P.centre.resize(C.P.n, 0);
  C.P.ligand.assign(C.P.n, 0);
  C.P.name.assign((size_t)C.P.n * D, "");
  C.P.xt.assign((size_t)C.P.n * D * 3, 0.0);
  C.P.gm.assign((size_t)C.P.n * D, 0.0);
  for (int ch = 0; ch < nChains; ++ch) {
    const double sx = (ch & 1) ? 18.0 : 0.0, sy = (ch & 2) ? 18.0 : 0.0, sz = (ch & 4) ? 18.0 : 0.0;
    const double fx = (ch & 1) ? -1.0 : 1.0, fy = (ch & 2) ? -1.0 : 1.0, fz = ((ch & 1) ^ ((ch >> 1) & 1)) ? -1.0 : 1.0;
    for (int r = 0; r < nRes; ++r) {
      const int t = ch * nRes + r;
      C.P.sym[t] = ch; C.P.asym[t] = ch; C.P.molTok[t] = r; C.P.ri[t] = r + 1;
      const auto& pr = chainA[r];
      const int na = std::min<int>((int)pr.atomNames.size(), D);
      for (int s = 0; s < na; ++s) {
        const size_t slot = (size_t)t * D + s;
        C.P.name[slot] = pr.atomNames[s];
        C.P.xt[slot * 3 + 0] = fx * (pr.coords[s * 3 + 0] - cx) + sx;
        C.P.xt[slot * 3 + 1] = fy * (pr.coords[s * 3 + 1] - cy) + sy;
        C.P.xt[slot * 3 + 2] = fz * (pr.coords[s * 3 + 2] - cz) + sz;
        C.P.gm[slot] = 1.0;
        ++C.totalAtoms;
      }
    }
  }
  for (int ch = 0; ch < nChains; ++ch) {
    const int limit = (partialCrop && ch == 0) ? std::max(1, nRes / 2) : nRes;
    for (int r = 0; r < limit; ++r) {
      C.keep.push_back(ch * nRes + r);
      C.standard.push_back(chainA[r].resName);
    }
  }
  std::mt19937_64 rng(12345);
  std::normal_distribution<double> N(0.0, 0.4);
  C.xp.assign((size_t)C.keep.size() * D * 3, 0.0);
  for (size_t k = 0; k < C.keep.size(); ++k) {
    const int t = C.keep[k];
    const int ch = t / nRes, r = t % nRes;
    const int srcCh = (ch + 2) % nChains;
    const int srcT = srcCh * nRes + r;
    const std::string& rn = chainA[r].resName;
    for (int s = 0; s < D; ++s) {
      const size_t srcSlotOrig = (size_t)t * D + s;
      if (C.P.name[srcSlotOrig].empty()) continue;
      std::string nm = C.P.name[srcSlotOrig];
      if (rn == "ASP") { if (nm == "OD1") nm = "OD2"; else if (nm == "OD2") nm = "OD1"; }
      else if (rn == "GLU") { if (nm == "OE1") nm = "OE2"; else if (nm == "OE2") nm = "OE1"; }
      else if (rn == "PHE" || rn == "TYR") {
        if (nm == "CD1") nm = "CD2"; else if (nm == "CD2") nm = "CD1";
        else if (nm == "CE1") nm = "CE2"; else if (nm == "CE2") nm = "CE1";
      }
      size_t srcSlot = (size_t)srcT * D + s;
      for (int s2 = 0; s2 < D; ++s2)
        if (C.P.name[(size_t)srcT * D + s2] == nm) { srcSlot = (size_t)srcT * D + s2; break; }
      for (int q = 0; q < 3; ++q) C.xp[((size_t)k * D + s) * 3 + q] = C.P.xt[srcSlot * 3 + q] + N(rng);
    }
  }
  return C;
}

static void runBoltz2AdversarialTests() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. A = 0 (empty keep) & A = 1
  {
    of3::PermInput P; P.n = 1; P.dense = 1;
    P.ent = {0}; P.sym = {0}; P.asym = {0}; P.molTok = {0}; P.ri = {1}; P.centre = {0}; P.ligand = {0};
    P.name = {"CA"}; P.xt = {1, 2, 3}; P.gm = {1};
    verifyBoltz2("b2_empty_keep", P, {}, {}, {});
    verifyBoltz2("b2_single_atom", P, {0}, {1, 2, 3}, {"ALA"});
  }

  // 2. resolved == 3 (no combo wins) and resolved == 4 with 3 finite + 1 NaN (decoupled resolved > 3!)
  for (int nAtoms : {3, 4}) {
    of3::PermInput P; P.n = nAtoms * 2; P.dense = 1;
    P.ent.assign(P.n, 0); P.sym.resize(P.n); P.asym.resize(P.n);
    P.molTok.resize(P.n); P.ri.assign(P.n, 1); P.centre.resize(P.n, 0); P.ligand.assign(P.n, 1);
    P.name.resize(P.n); P.xt.assign((size_t)P.n * 3, 0.0); P.gm.assign(P.n, 1.0);
    for (int ch = 0; ch < 2; ++ch) {
      for (int i = 0; i < nAtoms; ++i) {
        const int t = ch * nAtoms + i;
        P.sym[t] = ch; P.asym[t] = ch; P.molTok[t] = i; P.name[t] = "C" + std::to_string(i);
        P.xt[t * 3 + 0] = (ch == 0 ? 1.0 : 5.0) * i;
      }
    }
    if (nAtoms == 4) {
      P.xt[3 * 3 + 0] = qnan;
      P.xt[7 * 3 + 1] = inf;
    }
    std::vector<int> keep(nAtoms);
    std::vector<double> xp(nAtoms * 3, 0.0);
    for (int i = 0; i < nAtoms; ++i) { keep[i] = i; xp[i * 3 + 0] = 5.0 * i; }
    verifyBoltz2(nAtoms == 3 ? "b2_resolved_eq_3" : "b2_resolved_4_with_nan", P, keep, xp,
                 std::vector<std::string>(nAtoms, ""));
  }

  // 3. Exact 15.0 +/- 1 ULP, exact 0.5/1.0/2.0/4.0 +/- 1 ULP, coincident atoms, NaN/Inf in xp & xt, exact ties
  {
    const double d15m = std::nextafter(15.0, 0.0);
    const double d15p = std::nextafter(15.0, 20.0);
    const double coords[] = {0.0, 0.0, d15m, 15.0, d15p, 2.0, 5.0, 10.0, qnan, inf, -inf};
    const int n = (int)(sizeof(coords) / sizeof(coords[0]));
    of3::PermInput P; P.n = n * 2; P.dense = 1;
    P.ent.assign(P.n, 0); P.sym.resize(P.n); P.asym.resize(P.n);
    P.molTok.resize(P.n); P.ri.assign(P.n, 1); P.centre.resize(P.n, 0); P.ligand.assign(P.n, 1);
    P.name.resize(P.n); P.xt.assign((size_t)P.n * 3, 0.0); P.gm.assign(P.n, 1.0);
    for (int ch = 0; ch < 2; ++ch) {
      for (int i = 0; i < n; ++i) {
        const int t = ch * n + i;
        P.sym[t] = ch; P.asym[t] = ch; P.molTok[t] = i; P.name[t] = "A" + std::to_string(i);
        P.xt[t * 3 + 0] = coords[i];
      }
    }
    std::vector<int> keep(P.n);
    std::vector<double> xp(P.n * 3, 0.0);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    const double shifts[] = {0.0, 0.5, std::nextafter(0.5, 0.0), 1.0, std::nextafter(1.0, 0.0),
                             2.0, std::nextafter(2.0, 0.0), 4.0, std::nextafter(4.0, 0.0), qnan, inf};
    for (int ch = 0; ch < 2; ++ch)
      for (int i = 0; i < n; ++i) xp[(ch * n + i) * 3 + 0] = coords[i] + shifts[i];
    verifyBoltz2("b2_boundaries_nan_ties", P, keep, xp, std::vector<std::string>(P.n, ""));
  }

  // 4. Huge sparse HashCSR (50,000 A) + 1e9 cross-boundary straddling (1e9 - 1 vs 1e9 + 1) + 1e15 extreme coords
  {
    const double pts[][3] = {
        {0.0, 0.0, 0.0}, {4.0, 0.0, 0.0},
        {50000.0, 50000.0, 50000.0}, {50003.0, 50000.0, 50000.0},
        {1e9 - 1.0, 0.0, 0.0}, {1e9 + 1.0, 0.0, 0.0},
        {1e9 - 5.0, 0.0, 0.0}, {1e9 + 5.0, 0.0, 0.0},
        {1e15, 0.0, 0.0}, {1e15, 6.0, 0.0},
    };
    const int n = (int)(sizeof(pts) / sizeof(pts[0]));
    of3::PermInput P; P.n = n * 2; P.dense = 1;
    P.ent.assign(P.n, 0); P.sym.resize(P.n); P.asym.resize(P.n);
    P.molTok.resize(P.n); P.ri.assign(P.n, 1); P.centre.resize(P.n, 0); P.ligand.assign(P.n, 1);
    P.name.resize(P.n); P.xt.assign((size_t)P.n * 3, 0.0); P.gm.assign(P.n, 1.0);
    std::vector<std::string> idNames, swapNames;
    for (int i = 0; i < n; ++i) idNames.push_back("X" + std::to_string(i));
    swapNames = idNames;
    std::swap(swapNames[4], swapNames[5]);  // swap across the 1e9 boundary in Stage 2!
    std::swap(swapNames[8], swapNames[9]);  // swap at 1e15 in Stage 2!
    for (int ch = 0; ch < 2; ++ch) {
      for (int i = 0; i < n; ++i) {
        const int t = ch * n + i;
        P.sym[t] = ch; P.asym[t] = ch; P.molTok[t] = i; P.name[t] = idNames[i];
        P.xt[t * 3 + 0] = pts[i][0] + (ch == 1 ? 0.5 : 0.0);
        P.xt[t * 3 + 1] = pts[i][1] + (ch == 1 ? 1.0 : 0.0);
        P.xt[t * 3 + 2] = pts[i][2];
      }
      P.perms[{ch, 1}] = {idNames, swapNames};
    }
    std::vector<int> keep(P.n);
    std::vector<double> xp(P.n * 3, 0.0);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    // Prediction swaps chain 0 <-> chain 1 AND swaps atoms 4<->5 across 1e9 boundary!
    for (int ch = 0; ch < 2; ++ch) {
      const int srcCh = 1 - ch;
      for (int i = 0; i < n; ++i) {
        int si = i;
        if (i == 4) si = 5; else if (i == 5) si = 4;
        for (int q = 0; q < 3; ++q) xp[(ch * n + i) * 3 + q] = P.xt[(srcCh * n + si) * 3 + q];
      }
    }
    verifyBoltz2("b2_hashcsr_1e9_straddle_1e15", P, keep, xp, std::vector<std::string>(P.n, ""));
  }

  // 5. Stage-2 > 64 atoms crossing cell boundaries + unresolved/resolved (0 <-> 1) swaps (tests overflow rebuild)
  {
    const int nGroups = 40;  // 40 groups * 2 atoms = 80 atoms crossing 15 A cell boundaries (> 64 rebuild threshold)
    of3::PermInput P; P.n = nGroups * 2 + 1; P.dense = 1;
    P.ent.assign(P.n, 0); P.sym.assign(P.n, 0); P.asym.assign(P.n, 0);
    P.molTok.resize(P.n); P.ri.resize(P.n); P.centre.resize(P.n, 0); P.ligand.assign(P.n, 1);
    P.name.resize(P.n); P.xt.assign((size_t)P.n * 3, 0.0); P.gm.assign(P.n, 1.0);
    // Anchor atom at (15.0, 0, 0)
    P.molTok[0] = 0; P.ri[0] = 0; P.name[0] = "ANCH"; P.xt[0] = 15.0;
    for (int g = 0; g < nGroups; ++g) {
      const int t0 = 1 + g * 2, t1 = t0 + 1;
      P.molTok[t0] = t0; P.molTok[t1] = t1;
      P.ri[t0] = g + 1; P.ri[t1] = g + 1;
      P.name[t0] = "A"; P.name[t1] = "B";
      // Place A at x=14.0 (cell 0) and B at x=16.5 (cell 1); swapping moves both across 15.01 cell boundary!
      P.xt[t0 * 3 + 0] = 14.0; P.xt[t0 * 3 + 1] = 0.05 * g;
      P.xt[t1 * 3 + 0] = 16.5; P.xt[t1 * 3 + 1] = 0.05 * g;
      if (g % 5 == 0) P.gm[t0] = 0.0;  // unresolved/resolved swap!
      P.perms[{0, g + 1}] = {{"A", "B"}, {"B", "A"}};
    }
    std::vector<int> keep(P.n);
    std::vector<double> xp = P.xt;
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    for (int g = 0; g < nGroups; ++g) {
      const int t0 = 1 + g * 2, t1 = t0 + 1;
      for (int q = 0; q < 3; ++q) std::swap(xp[t0 * 3 + q], xp[t1 * 3 + q]);
    }
    verifyBoltz2("b2_stage2_overflow_rebuild_and_mask_swap", P, keep, xp, std::vector<std::string>(P.n, ""));
  }

  // Four chains drawn from five give 120 distinct assignments in 625 raw tuples.
  // Also cover a reversed crop with a repeated token, suggested by #823.
  {
    of3::PermInput P; P.n = 5; P.dense = 1;
    P.ent.assign(5, 1); P.asym = {0, 1, 2, 3, 4}; P.ri.assign(5, 1);
    P.name.assign(5, "X"); P.gm.assign(5, 1.0);
    P.xt = {0,0,0, 1,0,0, 3,0,0, 6,0,0, 10,0,0};
    verifyBoltz2("b2_four_of_five_shuffle", P, {3,2,1,0}, {1,0,0, 10,0,0, 3,0,0, 6,0,0},
                 std::vector<std::string>(4, "UNK"), 777, 120);
    verifyBoltz2("b2_reversed_duplicate_shuffle", P, {3,2,1,0,2}, {1,0,0, 10,0,0, 3,0,0, 6,0,0, 7,0,0},
                 std::vector<std::string>(5, "UNK"), 777, 120);
  }

  // An already open component includes its later token even if standard is set.
  {
    of3::PermInput P; P.n = 3; P.dense = 1;
    P.ent = {1,1,1}; P.asym = {1,1,1}; P.ri = {1,1,2};
    P.name = {"X","Y","Z"}; P.gm = {1,1,1}; P.xt = {0,0,0, 10,0,0, 1,0,0};
    P.perms[{1,1}] = {{"X","Y"}, {"Y","X"}};
    verifyBoltz2("b2_component_mixed_standard", P, {0,1,2}, {10,0,0, 0,0,0, 1,0,0}, {"","UNK","UNK"});
  }
}

static grad::af2loss::Truth makeSyntheticAf2Truth(int L, const std::vector<int>& aa, const std::vector<double>& ri,
                                                  double exScale = 1.0) {
  grad::af2loss::Truth T;
  T.L = L; T.aatype = aa; T.residueIndex = ri;
  T.atomExists14.assign((size_t)L * 14, 0.0);
  for (int i = 0; i < L; ++i) {
    const int a = grad::af2loss::clampAa(aa[i]);
    for (int k = 0; k < 14; ++k) T.atomExists14[i * 14 + k] = grad::af2loss::AF2T_ATOM14_MASK[a * 14 + k] * exScale;
  }
  return T;
}

static void runAf2AdversarialTests() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. L = 0, L = 1, L = 8 (direct-scan W-chunk parity on multi-core hosts), L = 20 (grid path)
  for (int L : {0, 1, 8, 20}) {
    std::vector<int> aa(L, 4);  // CYS (exercises CYS SG-SG exclusion too!)
    std::vector<double> ri(L);
    for (int i = 0; i < L; ++i) ri[i] = (double)i;
    auto T = makeSyntheticAf2Truth(L, aa, ri);
    std::vector<double> x((size_t)L * 42, 0.0);
    std::mt19937_64 rng(100 + L);
    std::uniform_real_distribution<double> U(0.0, 2.5);
    for (double& v : x) v = U(rng);
    std::vector<double> initDx((size_t)L * 42, -0.0);
    for (size_t k = 0; k < initDx.size(); k += 7) initDx[k] = 0.125;
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "af2_L%d_with_neg0_dx", L);
    verifyViolation(lbl, T, x, 1.0, true, &initDx);
    verifyViolation(lbl, T, x, 0.0, false);
  }

  // 2. Unordered & duplicate residueIndex (j < i with residueIndex[i] < residueIndex[j]) + exact boundary +/- 1 ULP + coincident
  {
    const int L = 24;
    std::vector<int> aa(L, 0);  // ALA (N:1.55, CA:1.7, C:1.7, O:1.52, CB:1.7)
    std::vector<double> ri(L);
    for (int i = 0; i < L; ++i) ri[i] = (double)((L - 1 - i) / 2);  // reversed with duplicates!
    auto T = makeSyntheticAf2Truth(L, aa, ri);
    std::vector<double> x((size_t)L * 42, 0.0);
    // CA-CA clash threshold = 1.7 + 1.7 - 1.5 = 1.9; with eps=1e-10, exact dist = sqrt(1e-10 + dx^2)
    const double dExact = std::sqrt(1.9 * 1.9 - 1e-10);
    const double offsets[] = {0.0, std::nextafter(dExact, 0.0), dExact, std::nextafter(dExact, 10.0), 1.5, 2.1, 2.11, 5.0};
    for (int i = 0; i < L; ++i) {
      const double ox = offsets[i % 8];
      for (int a = 0; a < 5; ++a) {
        x[(size_t)i * 42 + a * 3 + 0] = ox;
        x[(size_t)i * 42 + a * 3 + 1] = a * 2.5;
      }
    }
    verifyViolation("af2_unordered_ri_boundary_coincident", T, x, 1.0, true);
  }

  // 3. Active NaN, active +Inf/+Inf (Inf - Inf = NaN), active +Inf/finite, masked-out NaN/Inf
  for (int tc = 0; tc < 4; ++tc) {
    const int L = 20;
    std::vector<int> aa(L, 0);
    if (tc == 3) aa[0] = 20;  // UNK -> ex == 0
    std::vector<double> ri(L);
    for (int i = 0; i < L; ++i) ri[i] = (double)i * 3.0;  // gap != 1 so bondCN doesn't touch masked atom
    auto T = makeSyntheticAf2Truth(L, aa, ri);
    std::vector<double> x((size_t)L * 42, 0.0);
    for (int i = 0; i < L; ++i)
      for (int a = 0; a < 5; ++a) { x[(size_t)i * 42 + a * 3 + 0] = 0.5 * i; x[(size_t)i * 42 + a * 3 + 1] = 0.3 * a; }
    if (tc == 0) { x[2 * 42 + 0] = qnan; }
    else if (tc == 1) { x[2 * 42 + 0] = inf; x[10 * 42 + 0] = inf; }
    else if (tc == 2) { x[2 * 42 + 0] = inf; }
    else { for (int k = 0; k < 42; ++k) x[k] = (k % 2 == 0) ? qnan : inf; }
    const char* names[] = {"af2_active_nan", "af2_active_inf_inf", "af2_active_inf_finite", "af2_masked_nan_inf"};
    verifyViolation(names[tc], T, x, 1.0, true);
  }

  // 4. Huge sparse bounding box (50,000 A -> HashCSR), extreme coords (1e15), custom ex (0.2, 2.5, 1e308)
  {
    const int L = 24;
    std::vector<int> aa(L, 0);
    std::vector<double> ri(L);
    for (int i = 0; i < L; ++i) ri[i] = (double)i * 5.0;
    auto T = makeSyntheticAf2Truth(L, aa, ri, 1.0);
    std::vector<double> x((size_t)L * 42, 0.0);
    for (int i = 0; i < L; ++i) {
      const double cluster = (i / 4) * 10000.0;
      for (int a = 0; a < 5; ++a) {
        x[(size_t)i * 42 + a * 3 + 0] = cluster + 0.4 * (i % 4);
        x[(size_t)i * 42 + a * 3 + 1] = cluster + 0.4 * a;
        x[(size_t)i * 42 + a * 3 + 2] = cluster;
      }
    }
    verifyViolation("af2_sparse_hashcsr", T, x, 1.0, true);

    std::vector<double> xExt = x;
    xExt[0] = 1e15; xExt[42] = 1e15 + 0.5;
    verifyViolation("af2_extreme_1e15", T, xExt, 1.0, true);

    auto Tlow = makeSyntheticAf2Truth(L, aa, ri, 0.2);   // maxCutoff <= 0
    verifyViolation("af2_low_ex_zero_cutoff", Tlow, x, 1.0, true);

    auto Thigh = makeSyntheticAf2Truth(L, aa, ri, 2.5);  // shifted cutoff > 2.11 A
    verifyViolation("af2_high_ex_shifted_cutoff", Thigh, x, 1.0, true);

    auto Thuge = makeSyntheticAf2Truth(L, aa, ri, 1e308);  // 2*maxRadius overflows to +Inf -> fallback
    verifyViolation("af2_huge_ex_overflow_fallback", Thuge, x, 1.0, true);
  }
}

static double medianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  std::string pdbPath = "fixtures/5caj-crystal.pdb";
  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--pdb=", 6)) pdbPath = argv[i] + 6;
    else if (!std::strcmp(argv[i], "--bench")) doBench = true;
  }

  runBoltz2AdversarialTests();
  runAf2AdversarialTests();

  auto pdb = loadPdb(pdbPath);

  // Real 5CAJ parity for a tetramer, a partial crop and a pentamer.
  auto bTet = makeBoltzMultimer(pdb, 4, 1000, false);
  verifyBoltz2("b2_5caj_tetramer_4x1000", bTet.P, bTet.keep, bTet.xp, bTet.standard, 42);

  auto bPartial = makeBoltzMultimer(pdb, 3, 250, true);
  verifyBoltz2("b2_5caj_partial_crop", bPartial.P, bPartial.keep, bPartial.xp, bPartial.standard, 99);

  auto bPent = makeBoltzMultimer(pdb, 5, 120, false);  // First 1,000 of 5^5 raw tuples contain 36 permutations.
  verifyBoltz2("b2_5caj_pentamer_capped_product", bPent.P, bPent.keep, bPent.xp, bPent.standard, 777, 36);

  // Real 5CAJ AF2 violationLoss parity (510 residues, crystal + perturbed, with & without dx, pre-seeded -0.0 dx)
  const int L = (int)pdb.size();
  std::vector<int> aa(L);
  std::vector<double> ri(L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 0.0);
  char lastChain = 0; int chainIdx = -1;
  for (int i = 0; i < L; ++i) {
    if (pdb[i].chain != lastChain) { ++chainIdx; lastChain = pdb[i].chain; }
    aa[i] = pdb[i].aa; ri[i] = pdb[i].resSeq + chainIdx * 200;
    std::copy(pdb[i].pos37, pdb[i].pos37 + 111, &pos37[(size_t)i * 111]);
    std::copy(pdb[i].mask37, pdb[i].mask37 + 37, &mask37[(size_t)i * 37]);
  }
  auto T5caj = grad::af2loss::makeTruth(L, aa, ri, pos37, mask37, 2.0);
  std::vector<double> pos14 = T5caj.pos14;
  std::mt19937_64 rng(777);
  std::normal_distribution<double> N(0.0, 0.35);
  for (int i = 0; i < L; ++i)
    for (int k = 0; k < 14; ++k) {
      if (T5caj.atomExists14[i * 14 + k] == 0) continue;
      for (int c = 0; c < 3; ++c) {
        double base = T5caj.exists14[i * 14 + k] > 0 ? T5caj.pos14[(size_t)i * 42 + k * 3 + c]
                                                     : T5caj.pos37[(size_t)i * 111 + 3 + c];
        pos14[(size_t)i * 42 + k * 3 + c] = base + N(rng);
      }
    }
  std::vector<double> initDx((size_t)L * 42, -0.0);
  for (size_t k = 0; k < initDx.size(); k += 13) initDx[k] = 0.25;
  verifyViolation("af2_5caj_crystal_dx", T5caj, T5caj.pos14, 1.0, true, &initDx);
  verifyViolation("af2_5caj_perturbed_dx", T5caj, pos14, 1.0, true, &initDx);
  verifyViolation("af2_5caj_perturbed_nodx", T5caj, pos14, 1.0, false);

  if (gFailures > 0) {
    std::fprintf(stderr, "FAILED boltz2sym_af2loss_perf_parity_test (%d failure(s))\n", gFailures);
    return 1;
  }

  if (doBench) {
    std::vector<double> tOptB, tRefB, tOptA, tRefA;
    for (int r = 0; r < 5; ++r) {
      std::mt19937_64 g1(42), g2(42);
      std::vector<double> xt, gm;
      auto a0 = std::chrono::steady_clock::now();
      (void)b2::symmetryTruth(bTet.P, bTet.keep, bTet.xp, bTet.standard, g1, xt, gm);
      auto a1 = std::chrono::steady_clock::now();
      tOptB.push_back(std::chrono::duration<double, std::milli>(a1 - a0).count());

      auto b0 = std::chrono::steady_clock::now();
      (void)ref::symmetryTruth(bTet.P, bTet.keep, bTet.xp, bTet.standard, g2, xt, gm);
      auto b1 = std::chrono::steady_clock::now();
      tRefB.push_back(std::chrono::duration<double, std::milli>(b1 - b0).count());
    }
    for (int r = 0; r < 15; ++r) {
      std::vector<double> dx((size_t)L * 42, 0.0);
      grad::af2loss::Terms terms;
      auto a0 = std::chrono::steady_clock::now();
      (void)grad::af2loss::violationLoss(T5caj, pos14.data(), 1.0, dx.data(), terms);
      auto a1 = std::chrono::steady_clock::now();
      tOptA.push_back(std::chrono::duration<double, std::milli>(a1 - a0).count());

      std::fill(dx.begin(), dx.end(), 0.0);
      auto b0 = std::chrono::steady_clock::now();
      (void)ref::violationLoss(T5caj, pos14.data(), 1.0, dx.data(), terms);
      auto b1 = std::chrono::steady_clock::now();
      tRefA.push_back(std::chrono::duration<double, std::milli>(b1 - b0).count());
    }
    const double mOptB = medianMs(tOptB), mRefB = medianMs(tRefB);
    const double mOptA = medianMs(tOptA), mRefA = medianMs(tRefA);
    std::printf("BENCH boltz2sym 5caj tetramer (A=%zu): ref=%.3f ms -> opt=%.3f ms (%.2fx speedup)\n",
                bTet.totalAtoms, mRefB, mOptB, mRefB / mOptB);
    std::printf("BENCH af2loss violationLoss 5caj (L=%d): ref=%.3f ms -> opt=%.3f ms (%.2fx speedup)\n",
                L, mRefA, mOptA, mRefA / mOptA);
  }

  std::puts("PASS boltz2sym_af2loss_perf_parity_test");
  return 0;
}

// Standalone 0-ULP bit-exact parity (all 4 IEEE-754 rounding modes) + paired ABBA benchmark for
// FMA-probed Host-TU AVX2 / AVX-512F SIMD in grad/af2loss.h (fape, bbFape dual-row, optimalRenaming,
// PAE frame transform, and full af2Loss via LF_GRAD_AF2_LOSS_HOST=1).
//
// Build & run:
//   g++ -std=c++17 -O2 -I grad -pthread grad/af2loss_fape_host_simd_perf_parity_test.cpp -o /tmp/t && /tmp/t --bench
//   g++ -std=c++17 -O2 -mavx2 -mfma -ffp-contract=off -I grad -pthread grad/af2loss_fape_host_simd_perf_parity_test.cpp -o /tmp/t_nofma && /tmp/t_nofma
//   g++ -std=c++17 -O2 -mavx2 -mfma -I grad -pthread grad/af2loss_fape_host_simd_perf_parity_test.cpp -o /tmp/t_fma && /tmp/t_fma --bench
//   cp grad/af2loss_fape_host_simd_perf_parity_test.cpp /tmp/t_nvcc.cu && nvcc -std=c++17 -O2 -arch=sm_89 -I grad -DLF_GRAD_AF2_LOSS_HOST=1 /tmp/t_nvcc.cu grad/af2loss_host.cpp -o /tmp/t_nvcc && /tmp/t_nvcc --bench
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
#include <vector>
#include "af2loss.h"

namespace {

using namespace grad::af2loss;

struct Fnv64 {
  uint64_t h = 14695981039346656037ULL;
  void updateBytes(const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
      h ^= (uint64_t)p[i];
      h *= 1099511628211ULL;
    }
  }
  void updateDouble(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    if (std::isnan(v)) bits = 0x7ff8000000000000ULL;
    updateBytes(&bits, sizeof(bits));
  }
  void updateVec(const std::vector<double>& v) noexcept {
    const uint64_t n = (uint64_t)v.size();
    updateBytes(&n, sizeof(n));
    for (double x : v) updateDouble(x);
  }
};

static void perturbFrame(double* r, double angle, double shift, std::mt19937_64& g) {
  std::normal_distribution<double> N(0.0, 1.0);
  double ax[3] = {N(g), N(g), N(g)};
  double n = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2] + 1e-12);
  for (double& v : ax) v /= n;
  const double th = angle * N(g), c = std::cos(th), s = std::sin(th), C = 1.0 - c;
  const double Q[9] = {c + ax[0] * ax[0] * C, ax[0] * ax[1] * C - ax[2] * s, ax[0] * ax[2] * C + ax[1] * s,
                       ax[1] * ax[0] * C + ax[2] * s, c + ax[1] * ax[1] * C, ax[1] * ax[2] * C - ax[0] * s,
                       ax[2] * ax[0] * C - ax[1] * s, ax[2] * ax[1] * C + ax[0] * s, c + ax[2] * ax[2] * C};
  double R[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      R[i * 3 + j] = Q[i * 3] * r[j] + Q[i * 3 + 1] * r[3 + j] + Q[i * 3 + 2] * r[6 + j];
  std::copy(R, R + 9, r);
  for (int k = 0; k < 3; ++k) r[9 + k] += shift * N(g);
}

struct FullCase {
  Truth T;
  std::vector<double> traj, sc, x14, ang, un, dg, msa, pl, rs, pae, bert;
  std::vector<int> tm;
  int NL = 4, S = 8;
  Pred pred() const {
    Pred P;
    P.L = T.L; P.layers = NL; P.msaRows = S;
    P.traj = traj.data(); P.scFrames = sc.data(); P.pos14 = x14.data();
    P.angles = ang.data(); P.unnormAngles = un.data();
    P.distogram = dg.data(); P.maskedMsa = msa.data(); P.trueMsa = tm.data();
    P.bertMask = bert.data(); P.plddt = pl.data(); P.resolved = rs.data(); P.pae = pae.data();
    return P;
  }
};

static FullCase buildSyntheticCase(int L, int NL, int S, double clampedFrac, uint64_t seed, bool customAlt = false) {
  std::mt19937_64 g(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<int> aa((size_t)L);
  std::vector<double> ri((size_t)L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 0.0);
  for (int i = 0; i < L; ++i) {
    // Mix ambiguous (PHE=13, TYR=18, ASP=3, GLU=6, ARG=1, LEU=10, VAL=19) and non-ambiguous residues.
    aa[(size_t)i] = (i % 2 == 0) ? ((i * 7 + 3) % 20) : 13;
    ri[(size_t)i] = (double)i;
    const double cx = 3.8 * std::cos(i * 0.41) + 0.7 * i;
    const double cy = 3.8 * std::sin(i * 0.41);
    const double cz = 1.5 * i;
    for (int k = 0; k < 37; ++k) {
      if (AF2T_ATOM37_MASK[aa[(size_t)i] * 37 + k] > 0) {
        mask37[(size_t)i * 37 + k] = (i % 13 == 12 && k == 3) ? 0.0 : 1.0;
        const double ang = k * 0.73 + 0.17 * i;
        pos37[(size_t)i * 111 + k * 3 + 0] = cx + 1.45 * std::cos(ang);
        pos37[(size_t)i * 111 + k * 3 + 1] = cy + 1.45 * std::sin(ang);
        pos37[(size_t)i * 111 + k * 3 + 2] = cz + 0.65 * std::sin(ang * 1.5);
      }
    }
  }
  FullCase C;
  C.NL = NL; C.S = S;
  C.T = makeTruth(L, aa, ri, pos37, mask37, 2.0);
  C.T.useClampedFape = clampedFrac;
  if (customAlt && L > 0) C.T.altPos14[1 * 3 + 0] += 0.75;

  C.traj.assign((size_t)NL * L * 12, 0.0);
  C.sc.assign((size_t)L * 96, 0.0);
  C.x14.assign((size_t)L * 42, 0.0);
  C.ang.assign((size_t)NL * L * 14, 0.0);
  C.un.assign((size_t)NL * L * 14, 0.0);
  for (int l = 0; l < NL; ++l)
    for (int i = 0; i < L; ++i) {
      double* r = &C.traj[((size_t)l * L + i) * 12];
      std::copy(&C.T.gtFrames[(size_t)i * 96], &C.T.gtFrames[(size_t)i * 96] + 12, r);
      const double f = 1.0 - (double)l / std::max(1, NL);
      perturbFrame(r, 0.5 * f, l == 0 ? 11.0 : 3.5 * f + 0.25, g);
    }
  for (int i = 0; i < L; ++i) {
    const bool useAlt = (U(g) < 0.5);
    for (int k = 0; k < 14; ++k)
      for (int c = 0; c < 3; ++c) {
        const size_t o = (size_t)i * 42 + k * 3 + c;
        const double base = useAlt ? C.T.altPos14[o] : C.T.pos14[o];
        C.x14[o] = C.T.atomExists14[i * 14 + k] * (base + 0.35 * N(g));
      }
    for (int q = 0; q < 8; ++q) {
      double* r = &C.sc[(size_t)i * 96 + q * 12];
      std::copy(&C.T.gtFrames[(size_t)i * 96 + q * 12], &C.T.gtFrames[(size_t)i * 96 + q * 12] + 12, r);
      perturbFrame(r, 0.25, 0.5, g);
    }
  }
  for (size_t i = 0; i < C.ang.size(); i += 2) {
    const double th = 3.14 * N(g);
    C.ang[i] = std::sin(th); C.ang[i + 1] = std::cos(th);
    const double nm = 0.6 + U(g);
    C.un[i] = nm * C.ang[i]; C.un[i + 1] = nm * C.ang[i + 1];
  }
  auto randn = [&](size_t n) { std::vector<double> v(n); for (double& e : v) e = 1.8 * N(g); return v; };
  C.dg = randn((size_t)L * L * 64);
  C.msa = randn((size_t)S * L * 23);
  C.pl = randn((size_t)L * 50);
  C.rs = randn((size_t)L * 37);
  C.pae = randn((size_t)L * L * 64);
  C.tm.resize((size_t)S * L);
  C.bert.resize((size_t)S * L);
  for (size_t i = 0; i < C.tm.size(); ++i) {
    C.tm[i] = (int)(U(g) * 23) % 23;
    C.bert[i] = U(g) < 0.15 ? 1.0 : 0.0;
  }
  return C;
}

static uint64_t evalAllDigest(const std::vector<FullCase>& cases, int roundMode) {
  if (std::fesetround(roundMode) != 0) {
    std::fprintf(stderr, "fesetround(%d) failed\n", roundMode);
    std::exit(2);
  }
  Fnv64 h;

  // 1. Direct fape() checks across tail lengths, clamped/unclamped, grad/no-grad, +Inf clamped, NaN masked.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (int nP : {0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33}) {
    const int nF = std::max(1, (nP % 7) + 2);
    std::mt19937_64 g(9000ULL + (uint64_t)nP);
    std::normal_distribution<double> N(0.0, 2.5);
    std::vector<double> F((size_t)nF * 12, 0.0), Ft((size_t)nF * 12, 0.0), fm((size_t)nF, 1.0);
    std::vector<double> X((size_t)nP * 3, 0.0), Xt((size_t)nP * 3, 0.0), pm((size_t)nP, 1.0);
    for (int f = 0; f < nF; ++f) {
      F[f * 12 + 0] = F[f * 12 + 4] = F[f * 12 + 8] = 1.0;
      Ft[f * 12 + 0] = Ft[f * 12 + 4] = Ft[f * 12 + 8] = 1.0;
      perturbFrame(&F[f * 12], 0.4, 2.0, g);
      perturbFrame(&Ft[f * 12], 0.4, 2.0, g);
    }
    for (int p = 0; p < nP; ++p) {
      for (int c = 0; c < 3; ++c) { X[p * 3 + c] = N(g) * 5.0; Xt[p * 3 + c] = N(g) * 5.0; }
      if (p % 11 == 5) { pm[p] = 0.0; X[p * 3] = qnan; }
    }
    if (nP >= 9) X[2 * 3] = inf;  // exercises clamped +Inf partial-mask path!
    for (double clamp : {0.0, 10.0, inf}) {
      if (nP >= 9 && clamp == 0.0) X[2 * 3] = 4.25;
      else if (nP >= 9) X[2 * 3] = inf;
      std::vector<double> dF((size_t)nF * 12, -0.0), dX((size_t)nP * 3, -0.0);
      const double vGrad = fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                                10.0, clamp, 0.75, dF.data(), dX.data());
      const double vNoGrad = fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                                  10.0, clamp, 0.75, nullptr, nullptr);
      h.updateDouble(vGrad);
      h.updateDouble(vNoGrad);
      h.updateVec(dF);
      h.updateVec(dX);
      if (nP == 8 && clamp == 10.0) {
        // Also cover dF-only, dX-only, eps=-0.0 zero-coord, and active NaN paths.
        std::vector<double> dFOnly((size_t)nF * 12, -0.0), dXOnly((size_t)nP * 3, -0.0);
        h.updateDouble(fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                            10.0, clamp, 0.75, dFOnly.data(), nullptr));
        h.updateVec(dFOnly);
        h.updateDouble(fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                            10.0, clamp, 0.75, nullptr, dXOnly.data()));
        h.updateVec(dXOnly);
        std::vector<double> zX((size_t)nP * 3, 0.0), zPm((size_t)nP, 1.0);
        std::vector<double> zDF((size_t)nF * 12, -0.0), zDX((size_t)nP * 3, -0.0);
        h.updateDouble(fape(nF, F.data(), Ft.data(), fm.data(), nP, zX.data(), zX.data(), zPm.data(),
                            10.0, 0.0, 0.75, nullptr, nullptr, -0.0));
        h.updateDouble(fape(nF, F.data(), Ft.data(), fm.data(), nP, zX.data(), zX.data(), zPm.data(),
                            10.0, 10.0, 0.75, zDF.data(), zDX.data(), -0.0));
        h.updateVec(zDF);
        h.updateVec(zDX);
      }
    }
  }

  // 2. Full af2Loss() + optimalRenaming() across tail L and clamped/unclamped/mixed modes.
  for (const auto& C : cases) {
    auto P = C.pred();
    Weights W;
    W.pae = 0.1;
    Grads G;
    G.pae.assign((size_t)C.T.L * C.T.L * 64, -0.0);
    const Terms t = af2Loss(C.T, P, W, G);
    h.updateDouble(t.bbFape);
    h.updateDouble(t.bbFapeLast);
    h.updateDouble(t.scFape);
    h.updateDouble(t.chi);
    h.updateDouble(t.angleNorm);
    h.updateDouble(t.violation);
    h.updateDouble(t.distogram);
    h.updateDouble(t.maskedMsa);
    h.updateDouble(t.plddt);
    h.updateDouble(t.resolved);
    h.updateDouble(t.pae);
    h.updateDouble(t.structure);
    h.updateDouble(t.total);
    h.updateVec(t.altNamingIsBetter);
    h.updateVec(t.lddtCa);
    h.updateVec(G.traj);
    h.updateVec(G.scFrames);
    h.updateVec(G.pos14);
    h.updateVec(G.pae);
  }

  std::fesetround(FE_TONEAREST);
  return h.h;
}

static double medianMs(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static void runBench() {
  std::printf("\nPaired ABBA Benchmark (tier auto=%s, clash=%s) — scalar(ov=0) vs auto(ov=-1):\n",
              detail::fapeDispatchTier(), detail::clashGridDispatchTier());
  for (int L : {256, 512}) {
    auto C = buildSyntheticCase(L, 8, 16, 0.9, 77000ULL + (uint64_t)L);
    auto P = C.pred();
    Weights W; W.pae = 0.1;
    Grads G;

    // Warmup
    detail::clashGridSimdOverride() = 0;
    (void)af2Loss(C.T, P, W, G);
    detail::clashGridSimdOverride() = -1;
    (void)af2Loss(C.T, P, W, G);

    // 1. Structure module + PAE (zero distogram/msa/plddt/resolved to isolate FAPE + renaming + PAE + violation + lDDT)
    auto runOne = [&](int ov, bool fullHeads) {
      detail::clashGridSimdOverride() = ov;
      Pred Ps = P;
      if (!fullHeads) { Ps.distogram = Ps.maskedMsa = Ps.plddt = Ps.resolved = nullptr; }
      auto t0 = std::chrono::steady_clock::now();
      volatile double sink = af2Loss(C.T, Ps, W, G).total;
      (void)sink;
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const int rounds = 5;
    std::vector<double> sFull, aFull, sSm, aSm;
    for (int r = 0; r < rounds; ++r) {
      double b1 = runOne(0, true), c1 = runOne(-1, true), c2 = runOne(-1, true), b2 = runOne(0, true);
      sFull.push_back(0.5 * (b1 + b2)); aFull.push_back(0.5 * (c1 + c2));
      double sb1 = runOne(0, false), sc1 = runOne(-1, false), sc2 = runOne(-1, false), sb2 = runOne(0, false);
      sSm.push_back(0.5 * (sb1 + sb2)); aSm.push_back(0.5 * (sc1 + sc2));
    }
    detail::clashGridSimdOverride() = -1;
    std::printf("L=%-4d full_af2Loss: scalar=%.2f ms  auto=%.2f ms  speedup=%.2fx | sm+pae: scalar=%.2f ms  auto=%.2f ms  speedup=%.2fx\n",
                L, medianMs(sFull), medianMs(aFull), medianMs(sFull) / medianMs(aFull),
                medianMs(sSm), medianMs(aSm), medianMs(sSm) / medianMs(aSm));
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  int startModeIdx = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strncmp(argv[i], "--init-round=", 13) == 0) {
      startModeIdx = std::atoi(argv[i] + 13);
      if (startModeIdx < 0 || startModeIdx > 3) {
        std::fprintf(stderr, "invalid --init-round (expected 0..3)\n");
        return 2;
      }
    }
  }

  std::vector<FullCase> cases;
  for (int L : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33}) {
    cases.push_back(buildSyntheticCase(L, 2, 4, (L % 3 == 0) ? 0.0 : ((L % 3 == 1) ? 1.0 : 0.7),
                                       12345ULL + (uint64_t)L * 17ULL, L == 9));
  }

  const int rModes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* rNames[4] = {"NEAREST", "UPWARD", "DOWNWARD", "TOWARDZERO"};

  // Allow starting in any rounding mode so first-call static probe caching is verified under all 4 modes.
  auto runTier = [&](int ov, uint64_t outH[4]) -> uint64_t {
    detail::clashGridSimdOverride() = ov;
    Fnv64 comb;
    for (int k = 0; k < 4; ++k) {
      const int m = (startModeIdx + k) & 3;
      outH[m] = evalAllDigest(cases, rModes[m]);
    }
    for (int m = 0; m < 4; ++m) comb.updateBytes(&outH[m], sizeof(uint64_t));
    return comb.h;
  };

  uint64_t scalarH[4] = {0};
  const uint64_t scalarAll = runTier(0, scalarH);
  std::printf("PARITY ov=0  tier=%-12s NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
              detail::fapeDispatchTier(),
              (unsigned long long)scalarH[0], (unsigned long long)scalarH[1],
              (unsigned long long)scalarH[2], (unsigned long long)scalarH[3]);

  size_t diffs = 0;
  for (int ov : {1, 2, -1}) {
    uint64_t h[4] = {0};
    const uint64_t all = runTier(ov, h);
    std::printf("PARITY ov=%-2d tier=%-12s NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx\n",
                ov, detail::fapeDispatchTier(),
                (unsigned long long)h[0], (unsigned long long)h[1],
                (unsigned long long)h[2], (unsigned long long)h[3]);
    for (int m = 0; m < 4; ++m) {
      if (h[m] != scalarH[m]) {
        std::fprintf(stderr, "DIFF ov=%d tier=%s mode=%s: got %016llx vs scalar %016llx\n",
                     ov, detail::fapeDispatchTier(), rNames[m], (unsigned long long)h[m], (unsigned long long)scalarH[m]);
        ++diffs;
      }
    }
    if (all != scalarAll) ++diffs;
  }
  detail::clashGridSimdOverride() = -1;

  if (diffs > 0) {
    std::fprintf(stderr, "FAILED af2loss_fape_host_simd_perf_parity_test (%zu diffs)\n", diffs);
    return 1;
  }
  std::printf("0-ULP 4-ROUNDING-MODE PARITY OK (DIFFS=0)\n");

  if (doBench) runBench();
  return 0;
}

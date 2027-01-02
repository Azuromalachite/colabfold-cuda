// omm-md: molecular dynamics on an exported OpenMM system, NVT, Langevin middle integration - OpenMM's physics, omm's
// kernels. The nonbonded force is ESP (nonbonded.cuh), the bonded ones OpenMM's forms (bonded.cuh), the integrator and
// constraints integrate.cuh.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/omm-md omm/src/md.cu -lcufft        (CUDA 12.0 or later)
//   omm/omm-md --system=<file.ommsys> [--steps=10000] [--dt=0.002] [--temperature=300] [--friction=1] [--seed=1]
//              [--graph=50] [--report=1000] [--tolerance=1e-5] [--check]
//              [nonbonded: --skin=S --skin-h=S --overflow=N --c=9.99 --P=5 --c1=12 --col=0.45 --nf=N]
//
// --check: forces at the starting positions against OpenMM's (the export's references); then the dynamics until a step
// hands on overflow atoms, and that step's nonbonded forces against a fresh list's.
// The list holds every pair within cutoff + the two atoms' half skins (--skin for heavy atoms, --skin-h for hydrogens,
// nm). An atom past its half skin since the list was built is an overflow atom the next step: its pairs leave the pair
// kernel and are computed directly; past --overflow of them the list is rebuilt (0: rebuilt at the first, OpenMM's
// criterion). Whichever of the skins and --overflow is not given is chosen by timing at the start. The atoms are
// re-sorted into their columns every --graph steps, the length of the CUDA graph that is replayed.
#include "nonbonded.cuh"
#include "bonded.cuh"
#include "integrate.cuh"
#if LF_OMM_LEAN_STEP
#include <algorithm>
#endif
#include "omm_safety.h"
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <numeric>
#include <set>

using namespace omm;

static int run(int argc, char** argv) {
    std::string sys_path; NonbondedParams prm;
    bool autoSkin = true, autoCap = true;   // chosen by timing unless given: the skins (--skin, --skin-h), the overflow cap (--overflow)
    int ovCap = 0;
    long long steps = 10000; int K = 50, report = 1000; double dt = 0.002, T = 300, gamma = 1.0, tol = 1e-5; unsigned seed = 1; bool check = false;
#if LF_OMM_LEAN_STEP
    bool useLean = false;
#endif
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i], v;
        if (a == "--help" || a == "-h") { printf("usage: omm-md --system=<file.ommsys> [--steps=10000] [--dt=0.002] [--temperature=300] [--friction=1] [--seed=1]\n"
               "              [--report=1000] [--graph=50] [--tolerance=1e-5] [--check]\n"
               "  (advanced: --skin= --skin-h= --overflow= --c= --P= --c1= --col= --nf= --rc-coul= --sorted"
#if LF_OMM_LEAN_STEP
               " --step=double|lean"
#endif
#if LF_OMM_MESH_C32
               " --mesh-bands=0|-1|auto|N --mesh-sandwich"
#endif
               "; see omm/README.md)\n"); return 0; }
        if (matchFlag(a, "--system=", v)) { if (v.empty()) { fprintf(stderr, "Error: omm-md: --system requires a path (--help)\n"); return 1; } sys_path = v; }
        else if (matchFlag(a, "--steps=", v)) { if (!parseLL("omm-md", "--steps", v, 0, steps)) return 1; }
        else if (matchFlag(a, "--dt=", v)) { if (!parseDouble("omm-md", "--dt", v, 0.0, true, dt)) return 1; }
        else if (matchFlag(a, "--temperature=", v)) { if (!parseDouble("omm-md", "--temperature", v, 0.0, false, T)) return 1; }
        else if (matchFlag(a, "--friction=", v)) { if (!parseDouble("omm-md", "--friction", v, 0.0, false, gamma)) return 1; }
        else if (matchFlag(a, "--seed=", v)) { if (!parseUint("omm-md", "--seed", v, seed)) return 1; }
        else if (matchFlag(a, "--graph=", v)) { if (!parseInt("omm-md", "--graph", v, 2, INT_MAX, K)) return 1; }
        else if (matchFlag(a, "--report=", v)) { if (!parseInt("omm-md", "--report", v, 1, INT_MAX, report)) return 1; }
        else if (matchFlag(a, "--tolerance=", v)) { if (!parseDouble("omm-md", "--tolerance", v, 0.0, true, tol)) return 1; }
        else if (a == "--check") check = true;
        else if (matchFlag(a, "--skin=", v)) { if (!parseDouble("omm-md", "--skin", v, 0.0, false, prm.skin)) return 1; autoSkin = false; }
        else if (matchFlag(a, "--skin-h=", v)) { if (!parseDouble("omm-md", "--skin-h", v, 0.0, false, prm.skinH)) return 1; autoSkin = false; }
        else if (matchFlag(a, "--overflow=", v)) { if (!parseInt("omm-md", "--overflow", v, 0, EXCAP, ovCap)) return 1; autoCap = false; }
        else if (matchFlag(a, "--c=", v)) { if (!parseDouble("omm-md", "--c", v, 0.0, true, prm.c)) return 1; }
        else if (matchFlag(a, "--P=", v)) { if (!parseInt("omm-md", "--P", v, 1, INT_MAX, prm.P)) return 1; }
        else if (matchFlag(a, "--c1=", v)) { if (!parseDouble("omm-md", "--c1", v, 0.0, true, prm.c1)) return 1; }
        else if (matchFlag(a, "--col=", v)) { if (!parseDouble("omm-md", "--col", v, 0.0, true, prm.colw)) return 1; }
        else if (matchFlag(a, "--nf=", v)) { if (!parseInt("omm-md", "--nf", v, 0, INT_MAX, prm.nf)) return 1; }
        else if (matchFlag(a, "--rc-coul=", v)) { if (!parseDouble("omm-md", "--rc-coul", v, 0.0, false, prm.rcCoul)) return 1; }
        else if (a == "--sorted") prm.sorted = true;
#if LF_OMM_MESH_C32
        else if (matchFlag(a, "--mesh-bands=", v)) { if (v == "auto") prm.meshBands = -1; else if (!parseInt("omm-md", "--mesh-bands", v, -1, 32, prm.meshBands)) return 1; }
        else if (a == "--mesh-sandwich") prm.meshSandwich = true;
#endif
#if LF_OMM_LEAN_STEP
        else if (matchFlag(a, "--step=", v)) {
            if (v == "lean") useLean = true;
            else if (v == "double") useLean = false;
            else { fprintf(stderr, "Error: invalid --step=%s (expected double|lean)\n", v.c_str()); return 1; }
        }
#endif
        else { fprintf(stderr, "Error: unknown argument %s (--help)\n", a.c_str()); return 1; }
    }
    if (prm.sorted) { autoSkin = autoCap = false; ovCap = 0; }   // (no list: no skins, no overflow atoms)
    if (sys_path.empty()) { fprintf(stderr, "Error: --system=<file.ommsys> is required (--help)\n"); return 1; }
    if (K < 2 || K % 2) { fprintf(stderr, "--graph must be even and at least 2 (the momentum sums alternate)\n"); return 1; }
    if (report <= 0) { fprintf(stderr, "--report must be positive\n"); return 1; }
    if (steps < 0) { fprintf(stderr, "--steps must be nonnegative\n"); return 1; }
    if (report % K) { fprintf(stderr, "--report must be a multiple of --graph\n"); return 1; }
    if (!check && steps <= report) { fprintf(stderr, "--steps (%lld) must be past --report (%d): the first report interval warms up untimed\n", steps, report); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    if (!hs.full) { fprintf(stderr, "%s has no bonded terms or masses: re-export it with omm/tools/export_system.py\n", sys_path.c_str()); return 1; }
    const int n = hs.n;
    if (n <= 0) { fprintf(stderr, "Error: %s has no atoms\n", sys_path.c_str()); return 1; }
    if (ovCap < 0 || ovCap > EXCAP) { fprintf(stderr, "--overflow takes 0 to %d\n", EXCAP); return 1; }
    Nonbonded nb; nb.setup(hs, prm); nb.ovCap = ovCap;

    // bonded terms
    std::vector<BondTerm> hb; std::vector<AngleTerm> ha; std::vector<TorsionTerm> ht;
    for (size_t k = 0; k < hs.bi.size(); k++) hb.push_back({hs.bi[k], hs.bj[k], (float)hs.br0[k], (float)hs.bk[k]});
    for (size_t k = 0; k < hs.ai.size(); k++) ha.push_back({hs.ai[k], hs.aj[k], hs.ak[k], (float)hs.at0[k], (float)hs.akk[k]});
    for (size_t k = 0; k < hs.ti.size(); k++) ht.push_back({hs.ti[k], hs.tj[k], hs.tk[k], hs.tl[k], hs.tn[k], (float)hs.tph[k], (float)hs.tkk[k]});
    const int nB = hb.size(), nA = ha.size(), nT = ht.size(), nBonded = nB + nA + nT;
    BondTerm* dB; AngleTerm* dA; TorsionTerm* dT;
    CK(cudaMalloc(&dB, std::max(1, nB) * sizeof(BondTerm))); CK(cudaMalloc(&dA, std::max(1, nA) * sizeof(AngleTerm))); CK(cudaMalloc(&dT, std::max(1, nT) * sizeof(TorsionTerm)));
    CK(cudaMemcpy(dB, hb.data(), nB * sizeof(BondTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dA, ha.data(), nA * sizeof(AngleTerm), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dT, ht.data(), nT * sizeof(TorsionTerm), cudaMemcpyHostToDevice));

    std::vector<ExceptionTerm> hxAll, hxFree;
    { std::set<std::pair<int, int>> constrained;
      for (size_t k = 0; k < hs.ci.size(); k++) constrained.insert({std::min(hs.ci[k], hs.cj[k]), std::max(hs.ci[k], hs.cj[k])});
      for (int e = 0; e < hs.nexc; e++) {
          ExceptionTerm t{hs.ei[e], hs.ej[e], (float)hs.eqq[e], (float)hs.esig[e], (float)hs.eeps[e]};
          hxAll.push_back(t);
          // an exception between two atoms a constraint joins acts along the constrained bond, and the constraint takes
          // that component out of the motion exactly: dynamics skips it (energy reports and --check keep it)
          if (!constrained.count({std::min(t.i, t.j), std::max(t.i, t.j)})) hxFree.push_back(t);
      } }
    TermSet tsAll, tsDyn; tsAll.build(n, hb, ha, ht, hxAll); tsDyn.build(n, hb, ha, ht, hxFree);
    nb.exceptionsHere = false;

    // constraint clusters: connected components of the constraint graph (waters by SETTLE, else X-H stars)
    std::vector<Cluster> hc;
    {
        std::string cerrMsg;
        if (!buildConstraintClusters(n, hs.mass, hs.ci, hs.cj, hs.cd, hc, cerrMsg)) {
            fprintf(stderr, "%s\n", cerrMsg.c_str());
            return 1;
        }
    }
    const int nCl = hc.size();
    int nWater = 0; for (auto& C : hc) nWater += C.water;
    // units for the fused step: every cluster, then every atom in none
    std::vector<Cluster> hu = hc;
    { std::vector<char> inCl(n, 0); for (auto& C : hc) for (int a = 0; a < C.na; a++) inCl[C.atom[a]] = 1;
      for (int i = 0; i < n; i++) if (!inCl[i]) { Cluster U{}; U.atom[0] = i; U.na = 1; U.nc = 0; U.water = 0; hu.push_back(U); } }
    const int nU = hu.size();
    // (the fused step's own form of them: integrate.cuh's Unit and UnitShape)
    std::vector<Unit> hUnit(nU); std::vector<UnitShape> hShape;
    { std::map<std::vector<double>, int> seen;
      for (int u = 0; u < nU; u++) { const Cluster& C = hu[u]; UnitShape S{}; S.na = C.na; S.nc = C.nc; S.water = C.water; S.dOH = C.dOH; S.dHH = C.dHH;
        std::vector<double> key = {(double)C.na, (double)C.nc, (double)C.water, C.dOH, C.dHH};
        for (int k = 0; k < 3; k++) { S.d2[k] = k < C.nc ? C.d2[k] : 0.f; key.push_back(S.d2[k]); }
        for (int a = 0; a < 4; a++) { S.w[a] = a < C.na && hs.mass[C.atom[a]] > 0 ? 1 / hs.mass[C.atom[a]] : 0;
#if LF_OMM_LEAN_STEP
          S.m[a] = S.w[a] != 0.0 ? 1.0 / S.w[a] : 0.0;
          S.wf[a] = (float)S.w[a];
#endif
          key.push_back(S.w[a]); hUnit[u].atom[a] = C.atom[a < C.na ? a : 0]; }
#if LF_OMM_LEAN_STEP
        S.dOH2f = (float)(S.dOH * S.dOH);
        S.dHH2f = (float)(S.dHH * S.dHH);
#endif
        auto it = seen.find(key); if (it == seen.end()) { it = seen.emplace(key, (int)hShape.size()).first; hShape.push_back(S); }
        hUnit[u].shape = it->second; } }
#if LF_OMM_LEAN_STEP
    if (useLean) {
        auto unitKey = [&](const Unit& u) {
            const UnitShape& sh = hShape[u.shape];
            return sh.water ? 0 : (sh.nc == 3 ? 1 : (sh.nc == 2 ? 2 : (sh.nc == 1 ? 3 : 4)));
        };
        std::stable_sort(hUnit.begin(), hUnit.end(), [&](const Unit& a, const Unit& b) {
            return unitKey(a) < unitKey(b);
        });
    }
#endif
    Unit* dU; CK(cudaMalloc(&dU, nU * sizeof(Unit))); CK(cudaMemcpy(dU, hUnit.data(), nU * sizeof(Unit), cudaMemcpyHostToDevice));
    UnitShape* dShape; CK(cudaMalloc(&dShape, hShape.size() * sizeof(UnitShape))); CK(cudaMemcpy(dShape, hShape.data(), hShape.size() * sizeof(UnitShape), cudaMemcpyHostToDevice));
    Cluster* dC; CK(cudaMalloc(&dC, std::max(1, nCl) * sizeof(Cluster))); CK(cudaMemcpy(dC, hc.data(), nCl * sizeof(Cluster), cudaMemcpyHostToDevice));

    // state
    std::vector<double> invm(n);
    for (int i = 0; i < n; i++) invm[i] = hs.mass[i] > 0 ? 1 / hs.mass[i] : 0;
    const double kB = 0.00831446261815324;     // kJ/mol/K
    std::vector<double3> hv(n);
    { std::mt19937_64 rng(seed); std::normal_distribution<double> N(0, 1);
      for (int i = 0; i < n; i++) { double s = invm[i] > 0 ? std::sqrt(kB * T * invm[i]) : 0; hv[i] = make_double3(s * N(rng), s * N(rng), s * N(rng)); } }
    const double totalMass = computeTotalMassAndRemoveCom(n, hs.mass.data(), hv.data());
    double3 *x, *xp, *xu, *v; double *dinvm, *dmass, *dq, *mom, *ke, *P; float4 *posq, *f; unsigned long long* step;
    CK(cudaMalloc(&x, n * sizeof(double3))); CK(cudaMalloc(&xp, n * sizeof(double3))); CK(cudaMalloc(&xu, n * sizeof(double3))); CK(cudaMalloc(&v, n * sizeof(double3)));
    CK(cudaMalloc(&dinvm, n * 8)); CK(cudaMalloc(&dmass, n * 8)); CK(cudaMalloc(&dq, n * 8)); CK(cudaMalloc(&mom, 3 * 8)); CK(cudaMalloc(&P, (3 + 4 * PBINS) * 8)); CK(cudaMemset(P, 0, (3 + 4 * PBINS) * 8)); CK(cudaMalloc(&ke, 8));   // (P: the momentum's total, then the bins a step adds into)
    CK(cudaMalloc(&posq, n * sizeof(float4))); CK(cudaMalloc(&f, n * sizeof(float4))); CK(cudaMalloc(&step, 8)); CK(cudaMemset(step, 0, 8));
    { std::vector<double3> hx(n); std::vector<float4> hp(n);
      for (int i = 0; i < n; i++) { hx[i] = make_double3(hs.pos[3 * i], hs.pos[3 * i + 1], hs.pos[3 * i + 2]); hp[i] = make_float4(hx[i].x, hx[i].y, hx[i].z, hs.q[i]); }
      CK(cudaMemcpy(x, hx.data(), n * sizeof(double3), cudaMemcpyHostToDevice)); CK(cudaMemcpy(posq, hp.data(), n * sizeof(float4), cudaMemcpyHostToDevice)); }
    CK(cudaMemcpy(v, hv.data(), n * sizeof(double3), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinvm, invm.data(), n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dmass, hs.mass.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hs.q.data(), n * 8, cudaMemcpyHostToDevice));
    IntegratorConsts ic{}; ic.dt = dt; ic.inv_dt = 1 / dt; ic.a = std::exp(-gamma * dt); ic.kT = kB * T; ic.seed = seed; ic.tol = tol;
    for (int k = 0; k < 3; k++) { ic.L[k] = hs.box[k]; ic.invL[k] = 1 / hs.box[k]; }
    CK(cudaMemcpyToSymbol(IC, &ic, sizeof ic));
    const int dof = 3 * n - (int)hs.ci.size() - 3;
    printf("%zu of %d exceptions along constraints (left out of the dynamics)\n", hxAll.size() - hxFree.size(), hs.nexc);
    printf("%d atoms, %d bonds, %d angles, %d torsions, %zu constraints in %d clusters (%d waters by SETTLE), %d degrees of freedom; box %.3f x %.3f x %.3f nm, mesh %d x %d x %d, skin %.2f nm (hydrogens %.2f), rcL %.3f rcC %.3f (dual=%d)\n",
           n, nB, nA, nT, hs.ci.size(), nCl, nWater, dof, nb.box[0], nb.box[1], nb.box[2], nb.nm[0], nb.nm[1], nb.nm[2], prm.skin, prm.skinH, nb.rc, nb.rcSplit(), (int)nb.dualOn());

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int B = 256, gN = (n + B - 1) / B, gC = (nCl + B - 1) / B, gBd = (nBonded + B - 1) / B;
    // every force once, with energy if asked (reports, --check): system-order f gets the bonded terms, the exceptions and
    // the slot forces. bondedE gets the bonded terms' and the exceptions' energy.
    auto forcesAll = [&](bool withEnergy, double* bondedE) {
        nb.rebuild(posq, st);     // the lists from here (a step's may hold overflow atoms, which only the dynamics handle)
        nb.gather(posq, st);
        nb.forces(withEnergy, st);
        const TermSet& T = tsAll;
        if (withEnergy) {
            CK(cudaMemsetAsync(bondedE, 0, 8, st));
            if (T.nTerms > 0) termForces<true><<<(T.nTerms + 255) / 256, 256, 0, st>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, bondedE);
        } else if (T.nTerms > 0) {
            termForces<false><<<(T.nTerms + 255) / 256, 256, 0, st>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, nullptr);
        }
        CK(cudaMemsetAsync(f, 0, n * sizeof(float4), st));
        if (T.nSlots > 0) sumSlotsChunk<<<((T.nSlots + SCH - 1) / SCH * 32 + 127) / 128, 128, 0, st>>>(T.nSlots, T.slot, f);
        nb.addForces(f, st);
    };
    double* bondedE; CK(cudaMalloc(&bondedE, 8));
    nb.rebuild(posq, st);
    // the starting velocities obey the constraints
    if (gC > 0) constrainVelocities<<<gC, B, 0, st>>>(nCl, dC, x, dinvm, v);

    bool checkDynamics = false;
    if (check) {
        forcesAll(true, bondedE); CK(cudaStreamSynchronize(st)); nb.checkFlags("check");
        std::vector<float4> hf(n); CK(cudaMemcpy(hf.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double en, eb; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost));
        en += nb.eSelf + nb.eBg;
        // the bonded terms alone (the old by-term kernel), against OpenMM's all-force minus its nonbonded
        CK(cudaMemset(f, 0, n * sizeof(float4)));
        if (gBd > 0) bondedForces<false><<<gBd, B>>>(nB, dB, nA, dA, nT, dT, posq, f, nullptr);
        std::vector<float4> hfb(n); CK(cudaMemcpy(hfb.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double s1 = 0, s2 = 0, b1 = 0, b2 = 0;
        for (int i = 0; i < n; i++) {
            double r[3] = {hs.all_force[3 * i], hs.all_force[3 * i + 1], hs.all_force[3 * i + 2]}, g[3] = {hf[i].x, hf[i].y, hf[i].z};
            double gb[3] = {hfb[i].x, hfb[i].y, hfb[i].z};
            for (int k = 0; k < 3; k++) {
                s1 += (g[k] - r[k]) * (g[k] - r[k]); s2 += r[k] * r[k];
                double rb = r[k] - hs.ref_force[3 * i + k]; b1 += (gb[k] - rb) * (gb[k] - rb); b2 += rb * rb;
            }
        }
        printf("bonded (by term) vs OpenMM: force rel RMS %.2e\n", relRms(b1, b2));
        printf("all forces vs OpenMM: energy %.3f vs %.3f kJ/mol (diff %+.3f), force rel RMS %.2e\n", en + eb, hs.all_energy, en + eb - hs.all_energy, relRms(s1, s2));
        checkDynamics = true;
    }

    // K steps as one graph: the atoms re-sorted into columns at its start, then each step relists if an atom moved half
    // the skin the step before (early-exit kernels on a flag; the flags alternate with the step's parity, and the gather
    // clears the one the next step's integration will set)
    unsigned long long* nrebuild; CK(cudaMalloc(&nrebuild, 8)); CK(cudaMemset(nrebuild, 0, 8));
    constexpr int FL = 2 + EXCAP;   // a step's flags: relist, the overflow count, the overflow atoms (pairlist.cuh)
    int* flags; CK(cudaMalloc(&flags, 2 * FL * 4)); CK(cudaMemset(flags, 0, 2 * FL * 4));
    int* bwork; CK(cudaMalloc(&bwork, 16)); CK(cudaMemset(bwork, 0, 16));   // (the bonded kernel's term counter, zeroed by each step's gather)
    int nSM = 0, dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, dev));
    cudaGraphExec_t ge = nullptr;
    auto capture = [&]() {
    if (ge) CK(cudaGraphExecDestroy(ge));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    nb.rebuild(posq, st);
    for (int s = 0; s < K; s++) {
        double* Pprev = P; double* Pnext = P + 3;   // (the last step's total, summed by the gather; this step's bins)
        int* seen = flags + (s + 1) % 2 * FL;     // set by the step before
        int* mine = flags + s % 2 * FL;           // this step's integration sets it; cleared here first
        nb.gatherAndClear(posq, f, n, st, StepStart{mine, step, P, nullptr, P + 3, bwork});
        if (s > 0 && !nb.sorted) nb.beforePairs = [&](cudaStream_t s1) { nb.relist(posq, s1, seen, nrebuild); };
        nb.extra = [&](cudaStream_t s2) { const TermSet& T = tsDyn;
                                          if (T.nTerms > 0) {
                                              const int plain = (T.nTerms + 255) / 256; const bool persistent = plain > 16 * nSM;   // (bonded.cuh: where the plain grid is many times what the device holds)
                                              termForces<false><<<persistent ? nSM : plain, 256, 0, s2>>>(T.TB, dB, dA, dT, T.x, T.tl, posq, T.slot, nullptr, persistent ? bwork : nullptr);
                                          }
                                          if (T.nSlots > 0) sumSlotsChunk<<<((T.nSlots + SCH - 1) / SCH * 32 + 127) / 128, 128, 0, s2>>>(T.nSlots, T.slot, f); };
        nb.overflow = s > 0 && nb.ovCap > 0 ? seen : nullptr;     // (a graph starts with a rebuild: nothing overflows)
        nb.forces(false, st, true);
        nb.extra = nullptr; nb.beforePairs = nullptr; nb.overflow = nullptr;
        StepArgs sa{nU, dU, dShape, x, v, f, nb.fslot, nb.inv, posq, nb.sorted ? nullptr : nb.ref, (float)(0.25 * prm.skin * prm.skin), mine, Pprev, Pnext, totalMass > 0.0 ? 1.0 / totalMass : 0.0, step,
                    nb.sortRef, nb.driftBits, nb.ovCap};
        sa.blown = nb.blown; { const double w = std::min({nb.width(0), nb.width(1), nb.width(2)}); sa.far2 = (float)(0.25 * w * w); }
#if LF_OMM_LEAN_STEP
        if (useLean) stepUnitsLean<<<(nU + 31) / 32, 32, 0, st>>>(sa);
        else
#endif
        stepUnits<<<(nU + 31) / 32, 32, 0, st>>>(sa);
    }
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
    };
    capture();
    // --check, the dynamics' half: run until a step hands the next overflow atoms (atoms past their half skin, with no
    // relist), then the nonbonded forces that step would compute - the list as it stands, the overflow atoms by
    // overflowForces - against a fresh list's
    if (checkDynamics && nb.sorted) { printf("(the sorted layout: no list, no overflow atoms to check)\n"); return 0; }
    if (checkDynamics) {
        if (autoCap) nb.ovCap = EXCAP;   // (the check needs overflow atoms; a given --overflow is kept)
        capture();
        // a graph's last step is read: with relists at fixed points in the graph, a length can end each one just after a
        // relist, with nothing past its half skin yet - so several lengths
        int hf[2] = {0, 0}, runs = 0; int* last = nullptr;
        for (int Kc : {10, 20, 30, 50, 100}) {
            K = Kc; capture(); last = flags + (K - 1) % 2 * FL;
            for (int r = 0; r < 20; r++) {
                CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); nb.checkFlags("check"); runs++;
                CK(cudaMemcpy(hf, last, 8, cudaMemcpyDeviceToHost));
                if (!hf[0] && hf[1] > 0) break;
            }
            if (!hf[0] && hf[1] > 0) break;
        }
        if (hf[0] || hf[1] == 0) { fprintf(stderr, "omm --check: no step with overflow atoms and no relist in %d graphs\n", runs); return 1; }
        std::vector<float4> a(n), b(n);
        auto nonbondedOnly = [&](const int* ov, std::vector<float4>& out) {
            nb.gather(posq, st); nb.overflow = ov; nb.forces(false, st); nb.overflow = nullptr;
            CK(cudaMemsetAsync(f, 0, n * sizeof(float4), st)); nb.addForces(f, st); CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(out.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        };
        nonbondedOnly(last, a);
        nb.rebuild(posq, st); nonbondedOnly(nullptr, b);
        double s1 = 0, s2 = 0;
        for (int i = 0; i < n; i++) { double d[3] = {a[i].x - b[i].x, a[i].y - b[i].y, a[i].z - b[i].z}; s1 += d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; s2 += (double)b[i].x * b[i].x + (double)b[i].y * b[i].y + (double)b[i].z * b[i].z; }
        printf("overflow atoms vs a fresh list (%d atoms past their half skin, after %d graphs): nonbonded force rel RMS %.2e\n", hf[1], runs, relRms(s1, s2));
        return 0;
    }
    // the skins, chosen by timing: the cost of a step is the pair kernel's (growing with the skin) and the list's rebuilds
    // (fewer with it), and where they balance depends on the system and the time step - 0.05 / 0.15 nm on ApoA1 at 2 fs,
    // 0.08 / 0.15 on STMV, 0.15 / 0.2 on ApoA1 at 4 fs. Each trial runs whole graphs for at least 0.15 s (and two), the
    // first graph of a trial untimed.
    if (autoSkin || autoCap) {
        auto trial = [&](double sk, double skH) {
            nb.setSkins(hs, sk, skH); capture();
            CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); nb.checkFlags("skin trial");
            auto a = std::chrono::steady_clock::now(); int runs = 0; double t = 0;
            while (runs < 2 || t < 0.15) { CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st)); runs++; t = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); }
            nb.checkFlags("skin trial");
            return t / (runs * K);
        };
        // a grid, not a coordinate search: the two interact (a coordinate search stopped at 0.07 / 0.077 on ApoA1 at 4 fs,
        // 6% slower than the grid's 0.13 / 0.17) - and with them the overflow cap: carrying atoms past their half skin pays
        // on a million atoms and costs on 23,000, where relisting at once is cheaper
        double sk = prm.skin, skH = prm.skinH, best = 1e30; int cap = ovCap;
        std::vector<int> caps = autoCap ? std::vector<int>{0, 128, 1024, EXCAP} : std::vector<int>{ovCap};
        std::vector<std::pair<double, double>> skins;
        if (autoSkin) { for (double a : {0.04, 0.07, 0.11, 0.17}) for (double b : {0.12, 0.17, 0.24}) skins.push_back({a, b}); }
        else skins.push_back({prm.skin, prm.skinH});
        for (int c : caps)
            for (auto [a, b] : skins) { nb.ovCap = c; double t = trial(a, b); if (t < best) { best = t; sk = a; skH = b; cap = c; } }
        nb.ovCap = cap;
        // then the skins refined around the best, at its cap (the grid's steps are ~1.5x)
        if (autoSkin) {
            const double a0 = sk, b0 = skH;
            for (double fa : {0.8, 1.0, 1.25})
                for (double fb : {0.8, 1.0, 1.25}) {
                    if (fa == 1.0 && fb == 1.0) continue;
                    double t = trial(a0 * fa, b0 * fb); if (t < best) { best = t; sk = a0 * fa; skH = b0 * fb; }
                }
        }
        nb.setSkins(hs, sk, skH); capture();
        printf("list by timing: skins %.3f nm (hydrogens %.3f), overflow atoms up to %d, %.1f us a step in the trials\n", sk, skH, nb.ovCap, best * 1e6);
        CK(cudaMemset(nrebuild, 0, 8));
    }
    auto measure = [&](double& pe, double& temp, double& kin) {
        forcesAll(true, bondedE);
        CK(cudaMemsetAsync(ke, 0, 8, st)); kinetic<<<gN, B, 0, st>>>(n, v, dmass, ke);
        CK(cudaStreamSynchronize(st)); nb.checkFlags("run");
        double en, eb, k; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&eb, bondedE, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&k, ke, 8, cudaMemcpyDeviceToHost));
        pe = en + nb.eSelf + nb.eBg + eb + hs.disp / (nb.box[0] * nb.box[1] * nb.box[2]); kin = k; temp = kineticTemperature(k, dof, kB);   // (+ the dispersion correction; the
        // kinetic energy from the integrator's half-step velocities, as OpenMM reports its LangevinMiddleIntegrator's)
    };
    // warm up one report interval, then time the rest
    long long done = 0; double sumPE = 0, sumT = 0; int nrep = 0;
    { double pe, temp, kin; measure(pe, temp, kin); printf("step 0  potential %.1f kJ/mol  temperature %.2f K\n", pe, temp); }
    for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st)); nb.checkFlags("warm-up"); done += report;
    auto t0 = std::chrono::steady_clock::now(); double tMeasure = 0;
    while (done < steps) {
        for (int r = 0; r < report / K; r++) CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        auto m0 = std::chrono::steady_clock::now();
        double pe, temp, kin; measure(pe, temp, kin); done += report;
        tMeasure += std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        sumPE += pe; sumT += temp; nrep++;
        unsigned* cerr; static unsigned* cerrd = nullptr; if (!cerrd) CK(cudaMalloc(&cerrd, 4)); cerr = cerrd;
        CK(cudaMemset(cerr, 0, 4)); if (gC > 0) constraintError<<<gC, B>>>(nCl, dC, x, cerr); unsigned ce; CK(cudaMemcpy(&ce, cerr, 4, cudaMemcpyDeviceToHost));
        float cef; memcpy(&cef, &ce, 4);
        printf("step %lld  t %.1f ps  potential %.1f kJ/mol  temperature %.2f K  total %.1f kJ/mol  worst constraint %.1e\n", done, done * dt, pe, temp, pe + kin, cef);
        fflush(stdout);
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - tMeasure;
    long long timed = done - report;
    if (nrep) printf("mean potential %.1f kJ/mol, mean temperature %.2f K over %d reports\n", sumPE / nrep, sumT / nrep, nrep);
    unsigned long long hr; CK(cudaMemcpy(&hr, nrebuild, 8, cudaMemcpyDeviceToHost));
    printf("%lld steps in %.2f s: %.1f us a step, %.1f ns/day; the list rebuilt %llu times (every %.1f steps)\n",
           timed, wall, wall / timed * 1e6, timed * dt * 1e-3 * 86400 / wall, hr, (double)done / std::max(1ull, hr));
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions: stop with the message)
    try { return run(argc, argv); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}

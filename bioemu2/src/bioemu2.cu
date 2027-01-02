#ifndef LF_KSHARD
#define LF_KSHARD 0           // (af3/src/kshard.h: the heavy kernels compile in kshardN_tu.cu)
#endif
#if defined(__CUDA_ARCH__) && LF_KSHARD == 0
// The driver launches kernels from the parts. Its device pass has no definitions to emit.
#else
#define LF_ZERO_PART 6         // (af3/src/kshard.h: the kernels of part 0 compile in kshard6_tu.cu)
// BioEmu2 (microsoft/bioemu2, checkpoint bioemu2-preview) in CUDA: the windowed atom encoder, the PairMixer trunk
// (4 MSA layers, 48 triangle-multiplication blocks, 4 passes), the distogram, and the dual-stream denoiser under its
// EDM sampler - each stage held to af3-any-model's port (network/bioemu2.py, itself held to the vendor at 0.000 A)
// on the same input (bioemu2/oracle_input.py converts its dump).
//
//   cf-bioemu2 <input dir> --weights=<dir with bioemu2*.bin.zst> [--oracle=<dir>] [--out=fold.pdb]
//       [--samples=5] [--steps=200] [--seed=N] [--serve=<dir>] [--sampler=edm|edm_gd|edm_fk|edm_fkc] [--potentials=<yaml>]
//       [--resampling-group-size=N]
// <input dir> is the native featuriser's (cpp/featurise bioemu2-featurise); its mode (structure, equilibrium, propagation) is the input's.
// --sampler=edm_gd / edm_fk: BioEmu2's steered samplers (cpp/bioemu2/src/steer.h, held to LocalFold's shared/bioemu2/sampler.js to the bit on a
// toy denoiser), every sample a particle through this denoiser, the potentials on the host; --sampler=edm_fkc the
// Feynman-Kac corrector, which takes the potentials' gradient back THROUGH the denoiser (src/vjp.cuh); the input needs its
// steering tables (featurised with --steering). --potentials replaces the default potentials, as the vendor's flag.
//   cf-bioemu2 --job=<job.json> --out=<pdb> [...]  (any first argument that is a flag): the weights fetched, the
// input featurised in this process while the device starts, the fold (cpp/featurise/standalone.h)
#include "../../af3/src/kshard.h"
// BioEmu2 has pair C=256 on ef2's track (no wide Hopper pair C>=320, no C=128 tout90),
// no grid attention (no gin90/gout90/flash90/flashGrid), and its own be2_tok90 (no AF3 D=48 token attention).
#ifndef LF_NO_WIDE90
#define LF_NO_WIDE90 1
#endif
#ifndef LF_NO_TOK48
#define LF_NO_TOK48 1
#endif
#ifndef LF_NO_FLASH90
#define LF_NO_FLASH90 1
#endif
#ifndef LF_NO_FLASH_GRID
#define LF_NO_FLASH_GRID 1
#endif
#ifndef LF_NO_GRID90
#define LF_NO_GRID90 1
#endif
#ifndef LF_NO_TOUT90
#define LF_NO_TOUT90 1
#endif
#ifndef LF_NO_C128_FUSED
#define LF_NO_C128_FUSED 1
#endif
#include <cmath>
#include "fasttrunk.cuh"
// The explicit lists for parts 1-5 need no further headers. Part 6 owns the remaining kernels.
#if !LF_KSHARD_EXPLICIT || LF_KSHARD == 0 || LF_KSHARD == LF_ZERO_PART
#include "sampler.cuh"
#include "../../cpp/bioemu2/src/potentials_yaml.h"
#include "vjp.cuh"
#include "../../cpp/featurise/json.h"
#include "../../cpp/featurise/standalone_api.h"
#include <climits>
#include "../../cpp/featurise/run_flags.h"
#include "../../cpp/structure.h"
#include <thread>
#include <chrono>
#include <unistd.h>

#include "scope_guard.h"
#include "steer_policy.h"

using namespace be2;

static inline double ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static std::string readText(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct Opts { std::string dir, oracle, out = "fold.pdb"; uint64_t seed = 0; int samples = 5; int steps = 200;
              double stepScale = -1; int passes = 4; int resamplingGroupSize = 0; std::string sampler = "edm", potentials;
              bool defaults = false, samplesGiven = false, seedGiven = false; };

// ---- steering: the input's tables (steer/*, steering-tables.js's, the featuriser's --steering) as steer.h reads them
static be2steer::Tables steerTables() {
  if (!M.has("steer/atom_pad_mask"))
    throw std::runtime_error("this input has no steering tables: featurise it with --steering for a steered sampler");
  auto I = [](const char* k) {
    const std::string n = std::string("steer/") + k;
    const size_t L = M.len(n);
    const int* p = L ? M.i(n) : nullptr;
    return std::vector<int>(p, p + L);
  };
  auto F = [](const char* k) {
    const std::string n = std::string("steer/") + k;
    const size_t L = M.len(n);
    const float* p = L ? M.f(n) : nullptr;
    return std::vector<double>(p, p + L);
  };
  auto rows = [](const std::vector<int>& v, size_t k) {
    std::vector<std::vector<int>> out(k);
    const size_t n = k ? v.size() / k : 0;
    for (size_t r = 0; r < k; ++r) out[r].assign(v.begin() + r * n, v.begin() + (r + 1) * n);
    return out;
  };
  be2steer::Tables t;
  t.pad = I("atom_pad_mask");
  t.nPad = (int)t.pad.size();
  t.chain = I("atom_chain_id");
  t.radius = F("atom_vdw_radius");
  t.chainSizes = I("chain_sizes");
  auto sym = rows(I("symmetric_chain_index"), 2); t.symA = sym[0]; t.symB = sym[1];
  t.interMask = I("interchain_steric_atom_mask");
  t.polyMask = I("polymer_steric_atom_mask");
  for (int k : I("interchain_bonded_pair_key")) t.interKeys.insert(k);
  for (int k : I("polymer_bonded_pair_key")) t.polyKeys.insert(k);
  auto cl = rows(I("polymer_local_clash_index"), 2); t.clashI = cl[0]; t.clashJ = cl[1];
  auto bi = rows(I("bond_index"), 2); t.bondI = bi[0]; t.bondJ = bi[1];
  auto ai = rows(I("angle_index"), 3); t.angleI = ai[0]; t.angleJ = ai[1]; t.angleC = ai[2];
  auto rb = rows(I("rdkit_bounds_index"), 2); t.rbI = rb[0]; t.rbJ = rb[1];
  t.rbBond = I("rdkit_bounds_bond_mask"); t.rbAngle = I("rdkit_bounds_angle_mask");
  t.rbUpper = F("rdkit_upper_bounds"); t.rbLower = F("rdkit_lower_bounds");
  auto quads = [&](const char* k) {
    auto r = rows(I(k), 4);
    std::vector<std::array<int, 4>> out;
    for (size_t c = 0; c < r[0].size(); ++c) out.push_back({r[0][c], r[1][c], r[2][c], r[3][c]});
    return out;
  };
  t.chiral = quads("chiral_atom_index"); t.chiralOri = I("chiral_atom_orientations");
  t.stereo = quads("stereo_bond_index"); t.stereoOri = I("stereo_bond_orientations");
  auto pl = rows(I("planar_bond_index"), 6);
  for (size_t c = 0; c < pl[0].size(); ++c) t.planar.push_back({pl[0][c], pl[1][c], pl[2][c], pl[3][c], pl[4][c], pl[5][c]});
  for (const char* k : {"bond_ref", "angle_ref"}) {
    std::vector<int> w = I((std::string(k) + ".bits").c_str());
    std::vector<double> d(w.size() / 2);
    if (!d.empty()) std::memcpy(d.data(), w.data(), d.size() * 8);
    (std::string(k) == "bond_ref" ? t.bondRef : t.angleRef) = d;
  }
  return t;
}

// the steered samplers with this port's denoiser: every particle through one call (BATCH_SAMPLES at a time), the
// draws this port's own (a seeded mt19937 per particle, as the plain sampler's; one more for the resampling)
static std::vector<std::vector<float>> steeredFold(const Denoiser& d, const SamplerSettings& ss, const Opts& o, int n,
                                                   const std::function<Denoiser()>& exact = nullptr,
                                                   const std::vector<std::vector<float>>* companions = nullptr,
                                                   bool centreEnd = true) {
  using namespace be2steer;
  const int N = d.N;
  const std::vector<Spec> specs = o.potentials.empty() ? defaultSpecs() : potentialSpecs(parseSimpleYaml(readText(o.potentials)));
  Tables t = steerTables();
  if (t.nPad != N) throw std::runtime_error("the steering tables are for " + std::to_string(t.nPad) + " atoms, the input " + std::to_string(N));
  hostTables(t, specs);
  std::vector<double> mask(t.pad.begin(), t.pad.end());
  std::vector<std::mt19937_64> rng;
  for (int p = 0; p < n; ++p) rng.emplace_back(o.seed * 1000003ull + (uint64_t)p);
  std::mt19937_64 resampling(o.seed * 1000003ull + 7919ull);
  std::normal_distribution<double> Nd(0, 1);
  Draws draws;
  draws.x0 = [&] {
    Particles x(n, std::vector<double>((size_t)N * 3));
    for (int p = 0; p < n; ++p) for (auto& v : x[p]) v = Nd(rng[p]);
    return x;
  };
  draws.step = [&](int, std::vector<std::array<double, 9>>& rot, std::vector<std::array<double, 3>>& trans, Particles& eps) {
    rot.resize(n); trans.resize(n); eps.assign(n, std::vector<double>((size_t)N * 3));
    for (int p = 0; p < n; ++p) {
      double R[9], sh[3];
      randomRigid(rng[p], R, sh);
      std::copy(R, R + 9, rot[p].begin()); std::copy(sh, sh + 3, trans[p].begin());
      for (auto& v : eps[p]) v = Nd(rng[p]);
    }
  };
  draws.uniform = [&](int, int groups) {
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<double> u(groups);
    for (auto& v : u) v = U(resampling);
    return u;
  };
  const size_t per = (size_t)N * 3;
  Particles comp;
  if (companions) {
    comp.resize(n, std::vector<double>(per));
    for (int p = 0; p < n; ++p)
      for (size_t i = 0; i < per; ++i) comp[p][i] = (*companions)[p][i];
  }
  if (o.sampler == "edm_fkc") {
    // edm_fkc: every particle's D and the potentials' gradient back through the denoiser (src/vjp.cuh), one particle a
    // tape; U_hat at the step's t_hat parameters, every spec weighted 1, as sampler.js's fkcSample asks
    double vjpMs = 0;
    size_t held = 0;
    Denoiser de = exact ? exact() : Denoiser{};
    auto freeFkc = onExit([&] {
      be2vjp::ARENA.release();
      be2vjp::resetJobPlans();
      if (exact) freeDenoiser(de);
    });
    const Denoiser& dv = exact ? de : d;
#if !LF_BE2_VJP_OPT
    float *xd = nullptr, *cd = nullptr;
    auto freeXd = onExit([&] {
      const bool unwinding = std::uncaught_exceptions() > 0;
      cudaError_t err = cudaStreamSynchronize(STREAM);
      for (float** p : {&xd, &cd}) {
        if (*p) {
          const cudaError_t fe = cudaFree(*p);
          *p = nullptr;
          if (err == cudaSuccess) err = fe;
        }
      }
      if (!unwinding) CK(err);
    });
    xd = dalloc(per);
    cd = companions ? dalloc(per) : nullptr;
    std::vector<float> hxf(per), hcf(companions ? per : 0);
#else
    const int optMaxMb = std::max(1, std::min(n, 8));
    const double optEstPer = 16.0 * (double)N * (LF_BE2_VJP_FACTOR ? 9000.0 : 14000.0) * 4.0;
    const double optBufPer = (companions ? 2.0 : 1.0) * (double)per * 4.0;
    auto fitBatch = [&](int limit, double bufferPer) {
      if (limit <= 1) return 1;
      size_t avail = 0, total = 0;
      // Memory queries may also report an earlier asynchronous failure.
      CK(cudaPeekAtLastError());
      CK(cudaMemGetInfo(&avail, &total));
      return be2vjp::chooseMicrobatch(limit, avail, total, be2vjp::ARENA.held(), optEstPer, bufferPer);
    };
    int optMb = fitBatch(optMaxMb, optBufPer);
    float *xbBatch = nullptr, *cbBatch = nullptr;
    auto freeBatchH = onExit([&] {
      const bool unwinding = std::uncaught_exceptions() > 0;
      cudaError_t err = cudaStreamSynchronize(STREAM);
      for (float** p : {&xbBatch, &cbBatch}) {
        if (*p) {
          const cudaError_t fe = cudaFree(*p);
          *p = nullptr;
          if (err == cudaSuccess) err = fe;
        }
      }
      if (!unwinding) CK(err);
    });
    auto tryAllocBatch = [&](float*& buf) -> bool {
      float* p = nullptr;
      const cudaError_t err = cudaMalloc(&p, (size_t)optMb * per * sizeof(float));
      if (err == cudaErrorMemoryAllocation) {
        if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
        return false;
      }
      CK(err);
      buf = p;
      return true;
    };
    if (optMb > 1 && (!tryAllocBatch(xbBatch) || (companions && !tryAllocBatch(cbBatch)))) {
      if (xbBatch) CK(cudaFree(xbBatch));
      xbBatch = nullptr;
      optMb = 1;
    }
    if (!xbBatch) {
      xbBatch = dalloc((size_t)optMb * per);
      cbBatch = companions ? dalloc((size_t)optMb * per) : nullptr;
    }
    std::vector<float> hxb((size_t)optMb * per), hcb(companions ? (size_t)optMb * per : 0);
#endif
    DenoiseGrad withGrad = [&](const Particles& xs, double sigma, const Particles* c, double tHat) {
      auto t0 = std::chrono::steady_clock::now();
      DenoisedGrad r;
      const StepParams prm = stepParameters(tHat, specs);
      const std::vector<double> ones(specs.size(), 1.0);
#if LF_BE2_VJP_OPT
      be2vjp::ARENA.onRelease = be2vjp::RESET_PLANS_HOOK;
      const int mb = fitBatch(optMb, 0.0);
      float* xb = xbBatch;
      float* cb = c ? cbBatch : nullptr;
      for (size_t p0 = 0; p0 < xs.size(); p0 += (size_t)mb) {
        const int curM = (int)std::min<size_t>((size_t)mb, xs.size() - p0);
        for (int pm = 0; pm < curM; ++pm) {
          const size_t p = p0 + pm;
          for (size_t i = 0; i < per; ++i) hxb[(size_t)pm * per + i] = (float)xs[p][i];
          if (c) {
            for (int a = 0; a < N; ++a) {
              const size_t base = (size_t)a * 3, dst = (size_t)pm * per + base;
              if (mask[a]) {
                hcb[dst]     = (float)(*c)[p][base];
                hcb[dst + 1] = (float)(*c)[p][base + 1];
                hcb[dst + 2] = (float)(*c)[p][base + 2];
              } else {
                hcb[dst] = hcb[dst + 1] = hcb[dst + 2] = 0.f;
              }
            }
          }
        }
        CK(cudaMemcpyAsync(xb, hxb.data(), (size_t)curM * per * 4, cudaMemcpyHostToDevice, STREAM));
        if (c) CK(cudaMemcpyAsync(cb, hcb.data(), (size_t)curM * per * 4, cudaMemcpyHostToDevice, STREAM));
        be2vjp::BatchVjpResult bv = be2vjp::denoiseVjpBatchImpl<LF_BE2_VJP_JVP != 0, LF_BE2_VJP_FACTOR != 0>(
            dv, xb, curM, sigma, nullptr, c ? cb : nullptr,
            [&](int pm, const float* denP, float* gDP, double& up) {
              std::vector<double> dd(denP, denP + per), gD(per, 0.0);
              auto e = energies(dd.data(), t, prm, specs, gD.data(), &ones);
              double s = 0; for (double ev : e) s += ev;
              up = s;
              for (size_t i = 0; i < per; ++i) gDP[i] = (float)gD[i];
            });
        for (int pm = 0; pm < curM; ++pm) {
          r.u += bv.u[pm];
          const float* dp = bv.den.data() + (size_t)pm * per;
          const float* gp = bv.gx.data() + (size_t)pm * per;
          r.den.emplace_back(dp, dp + per);
          r.gx.emplace_back(gp, gp + per);
          r.gs.push_back(bv.gs[pm]);
        }
        held = std::max(held, bv.bytes);
      }
#else
      for (size_t p = 0; p < xs.size(); ++p) {
        for (size_t i = 0; i < per; ++i) hxf[i] = (float)xs[p][i];
        CK(cudaMemcpyAsync(xd, hxf.data(), per * 4, cudaMemcpyHostToDevice, STREAM));
        if (c) {
          for (int a = 0; a < N; ++a) {
            const size_t base = (size_t)a * 3;
            if (mask[a]) {
              hcf[base]     = (float)(*c)[p][base];
              hcf[base + 1] = (float)(*c)[p][base + 1];
              hcf[base + 2] = (float)(*c)[p][base + 2];
            } else {
              hcf[base] = hcf[base + 1] = hcf[base + 2] = 0.f;
            }
          }
          CK(cudaMemcpyAsync(cd, hcf.data(), per * 4, cudaMemcpyHostToDevice, STREAM));
        }
        double up = 0;
        be2vjp::VjpResult v = be2vjp::denoiseVjp(dv, xd, sigma, nullptr, c ? cd : nullptr, [&](const std::vector<float>& den) {
          std::vector<double> dd(den.begin(), den.end()), gD(per, 0.0);
          auto e = energies(dd.data(), t, prm, specs, gD.data(), &ones);
          for (double v : e) up = up + v;
          return std::vector<float>(gD.begin(), gD.end());
        });
        r.u += up;
        r.den.emplace_back(v.den.begin(), v.den.end());
        r.gx.emplace_back(v.gx.begin(), v.gx.end());
        r.gs.push_back(v.gs);
        held = std::max(held, v.bytes);
      }
#endif
      vjpMs += ms(t0);
      return r;
    };
    FkcSettings fo; fo.steps = ss.steps; fo.groupSize = o.resamplingGroupSize;
    auto t0 = std::chrono::steady_clock::now();
    int nonFinite = -1;
    // fkcSample writes the resampled/permuted companions back into `comp`, which we discard here.
    // That is valid ONLY under checkSteeredPropagation's chain <= 1 invariant for resampling samplers
    // (all particles start from the same centred x0, so every companion is identical). Lifting chain > 1
    // for resampling samplers would require returning the permuted companion / trajectory ancestor map.
    Particles x = fkcSample(withGrad, t, mask, n, draws, fo, specs, companions ? &comp : nullptr, nullptr, &nonFinite);
    printf("steered (edm_fkc, %zu potentials): the denoiser and its VJP %.1f ms (%.2f GB a tape), the host %.1f ms%s\n",
           specs.size(), vjpMs, held / 1e9, ms(t0) - vjpMs,
           nonFinite >= 0 ? (", a NON-FINITE weight from step " + std::to_string(nonFinite)).c_str() : "");
    std::vector<float> fmask(mask.begin(), mask.end());
    std::vector<std::vector<float>> out;
    out.reserve(x.size());
    for (auto& v : x) {
      std::vector<float> f(v.begin(), v.end());
      if (centreEnd) centreMasked(f, fmask);
      else for (int a = 0; a < N; ++a) if (!fmask[a]) f[a * 3] = f[a * 3 + 1] = f[a * 3 + 2] = 0.f;
      out.push_back(std::move(f));
    }
    return out;
  }
  const int batch = std::max(1, std::min(n, BATCH_SAMPLES));
  float *dx = nullptr, *dd = nullptr, *dc = nullptr;
  auto freeBatch = onExit([&] {
    const bool unwinding = std::uncaught_exceptions() > 0;
    cudaError_t err = cudaStreamSynchronize(STREAM);
    for (float** p : {&dx, &dd, &dc}) {
      if (*p) {
        const cudaError_t fe = cudaFree(*p);
        *p = nullptr;
        if (err == cudaSuccess) err = fe;
      }
    }
    if (!unwinding) CK(err);
  });
  dx = dalloc(per * batch);
  dd = dalloc(per * batch);
  dc = companions ? dalloc(per * batch) : nullptr;
  std::vector<float> hx(per * batch), hd(per * batch), hc(companions ? per * batch : 0);
  double denoiseMs = 0;
  Denoise denoiser = [&](const Particles& xs, double sigma, const Particles* c) {
    auto t0 = std::chrono::steady_clock::now();
    Particles out(xs.size(), std::vector<double>(per));
    for (size_t p0 = 0; p0 < xs.size(); p0 += batch) {
      const int b = (int)std::min<size_t>(batch, xs.size() - p0);
      for (int k = 0; k < b; ++k) for (size_t i = 0; i < per; ++i) hx[per * k + i] = (float)xs[p0 + k][i];
      CK(cudaMemcpyAsync(dx, hx.data(), per * b * 4, cudaMemcpyHostToDevice, STREAM));
      if (c) {
        for (int k = 0; k < b; ++k) {
          for (int a = 0; a < N; ++a) {
            const size_t base = (size_t)a * 3;
            if (mask[a]) {
              hc[per * k + base]     = (float)(*c)[p0 + k][base];
              hc[per * k + base + 1] = (float)(*c)[p0 + k][base + 1];
              hc[per * k + base + 2] = (float)(*c)[p0 + k][base + 2];
            } else {
              hc[per * k + base] = hc[per * k + base + 1] = hc[per * k + base + 2] = 0.f;
            }
          }
        }
        CK(cudaMemcpyAsync(dc, hc.data(), per * b * 4, cudaMemcpyHostToDevice, STREAM));
      }
      denoise(d, dx, (float)sigma, dd, c ? dc : nullptr, b);
      CK(cudaMemcpyAsync(hd.data(), dd, per * b * 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      for (int k = 0; k < b; ++k) for (size_t i = 0; i < per; ++i) out[p0 + k][i] = hd[per * k + i];
    }
    denoiseMs += ms(t0);
    return out;
  };
  SteerSettings so;
  so.steps = ss.steps; so.stepScale = ss.stepScale; so.noiseScale = ss.noiseScale; so.gamma0 = ss.gamma0; so.gammaMin = ss.gammaMin;
  so.resamplingInterval = o.sampler == "edm_fk" ? 3 : 0;
  so.groupSize = o.sampler == "edm_fk" ? o.resamplingGroupSize : 0;
  auto resetSteerTimes = onExit([&] { STEER_TIMES = {}; });
  auto t0 = std::chrono::steady_clock::now();
  // steeredSample writes the resampled/permuted companions back into `comp`, which we discard here.
  // That is valid ONLY under checkSteeredPropagation's chain <= 1 invariant for resampling samplers
  // (all particles start from the same centred x0, so every companion is identical). Lifting chain > 1
  // for resampling samplers would require returning the permuted companion / trajectory ancestor map.
  Particles x = steeredSample(denoiser, t, mask, n, draws, so, specs, companions ? &comp : nullptr);
  const double total = ms(t0);
  printf("steered (%s, %zu potentials): the denoiser %.1f ms, the host %.1f ms (FK energies %.1f, guidance %.1f,"
         " realignment %.1f)\n", o.sampler.c_str(), specs.size(), denoiseMs, total - denoiseMs, STEER_TIMES.energies,
         STEER_TIMES.guidance, STEER_TIMES.align);
  std::vector<float> fmask(mask.begin(), mask.end());
  std::vector<std::vector<float>> out;
  out.reserve(x.size());
  for (auto& v : x) {
    std::vector<float> f(v.begin(), v.end());
    if (centreEnd) centreMasked(f, fmask);
    else for (int a = 0; a < N; ++a) if (!fmask[a]) f[a * 3] = f[a * 3 + 1] = f[a * 3 + 2] = 0.f;
    out.push_back(std::move(f));
  }
  return out;
}

// Steered propagation: chain lag-time steps from x0 with companion conditioning. Multi-step propagation (chain > 1)
// with resampling samplers (edm_fk, edm_fkc) is refused up front by bioemu2_policy::checkSteeredPropagation.
static std::vector<std::vector<std::vector<float>>> propagateSteered(
    const Denoiser& d, const SamplerSettings& ss, const Opts& o, int n, int chain, const std::vector<float>& x0,
    const std::function<Denoiser()>& exact = nullptr) {
  const int N = d.N;
  std::vector<float> mask(N);
  { const int* m = M.i("atom_mask"); for (int a = 0; a < N; ++a) mask[a] = m[a] ? 1.f : 0.f; }
  std::vector<std::vector<float>> prev(n, x0);
  std::vector<std::vector<std::vector<float>>> frames(n);
  for (int k = 0; k < chain; ++k) {
    std::vector<std::vector<float>> comps = prev;
    for (auto& c : comps) centreMasked(c, mask);
    Opts stepOpts = o;
    stepOpts.seed = o.seed * 7919ull + (uint64_t)k;
    std::vector<std::vector<float>> end = steeredFold(d, ss, stepOpts, n, exact, &comps, false);
    for (int p = 0; p < n; ++p) {
      rigidAlign(end[p], prev[p], mask, N);
      for (int a = 0; a < N; ++a) if (!mask[a]) end[p][a * 3] = end[p][a * 3 + 1] = end[p][a * 3 + 2] = 0.f;
      frames[p].push_back(end[p]);
      prev[p] = std::move(end[p]);
    }
  }
  return frames;
}


static std::string stemOf(const std::string& pdb) {
  return pdb.size() > 4 && (pdb.substr(pdb.size() - 4) == ".pdb" || cifPath(pdb)) ? pdb.substr(0, pdb.size() - 4) : pdb;
}

// Read once before the first output. The featuriser's JSON reader throws on a
// parse error so foldInput's existing catch can free this job and keep serving.
struct OutputTemplate {
  std::vector<int> order, residues;
  std::vector<std::string> chains;
  std::vector<ScoreAtom> atoms;
  std::vector<std::pair<size_t, size_t>> bonds;
};
static OutputTemplate outputTemplate(const std::string& dir, int T, size_t slots, bool cif) {
  using J = lf::Json;
  J j;
  const auto text = readText(dir + "/confidence.template.json");
  try { j = lf::parseJson(text); }
  catch (const std::runtime_error& e) { throw std::runtime_error(std::string("confidence.template.json: ") + e.what()); }
  auto bad = [](const char* key) { return std::runtime_error(std::string("confidence.template.json invalid ") + key); };
  auto array = [&](const char* key) -> const std::vector<J>& {
    const J* v = j.get(key);
    if (!v || !v->isArray()) throw bad(key);
    return v->a;
  };
  auto integer = [&](const J& v, const char* key) {
    if (!v.isNumber() || !(v.n >= INT_MIN && v.n <= INT_MAX) || v.n != std::trunc(v.n)) throw bad(key);
    return (int)v.n;
  };
  const auto& tokens = array("tokens");
  if (tokens.size() != (size_t)T)
    throw std::runtime_error("confidence.template.json names " + std::to_string(tokens.size()) + " tokens of " + std::to_string(T));
  const auto& ids = array("token_chain_ids");
  const auto& res = array("token_res_ids");
  if (ids.size() != tokens.size() || res.size() != tokens.size()) throw bad("token ID counts");
  OutputTemplate o;
  std::vector<unsigned char> seen(tokens.size());
  for (int i = 0; i < T; ++i) {
    int k = integer(tokens[i], "tokens");
    if (k < 0 || k >= T || seen[k]) throw bad("token order");
    seen[k] = 1;
    o.order.push_back(k);
    o.residues.push_back(integer(res[i], "token_res_ids"));
    if (!ids[i].isString()) throw bad("token_chain_ids");
    std::string id;
    for (unsigned char c : ids[i].s) {
      if (c < 32 || c == '"' || c == '\\') { char buf[7]; snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c); id += buf; }
      else id += (char)c;
    }
    o.chains.push_back(std::move(id));
  }
  if (!cif) return o;
  if (!j.get("atoms")) throw std::runtime_error("Re-featurise this BioEmu2 input to write mmCIF");
  for (const auto& row : array("atoms")) {
    if (!row.isArray()) throw bad("atoms");
    const auto& v = row.a;
    if (v.size() < 8 || !v[1].isString() || !v[3].isString() || !v[4].isString() || !v[5].isString()) throw bad("atoms");
    ScoreAtom a;
    a.slot = (size_t)integer(v[0], "atom slot");
    if (a.slot >= slots) throw bad("atom slot");
    a.chain = v[1].s; a.seq = integer(v[2], "residue");
    a.res = a.comp = v[3].s; a.name = v[4].s; a.element = v[5].s;
    a.molecule = integer(v[6], "molecule"); a.het = v[7].kind == J::Bool ? v[7].b : integer(v[7], "het") != 0; a.icode = ' ';
    o.atoms.push_back(std::move(a));
  }
  if (o.atoms.empty()) throw bad("atoms");
  for (const auto& link : array("bonds")) {
    if (!link.isArray() || link.a.size() != 2) throw bad("bonds");
    size_t i = (size_t)integer(link.a[0], "bond"), k = (size_t)integer(link.a[1], "bond");
    if (i >= o.atoms.size() || k >= o.atoms.size()) throw bad("bond index");
    o.bonds.emplace_back(i, k);
  }
  return o;
}

// <stem>_confidences.json and <stem>_summary_confidences.json, AlphaFold 3's layout as the other ports write it:
// the contact probabilities (the distogram's P(d < 8 A)), the token ids, in the job's token order - and NO pLDDT,
// PAE or pTM, because the checkpoint has no confidence head; they are null, not invented
static void writeConfidences(const OutputTemplate& meta, const std::string& pdb, const std::vector<float>& contacts) {
  const auto& order = meta.order;
  const int n = (int)order.size();
  std::vector<float> c((size_t)n * n);
  for (int i = 0; i < n; ++i) for (int k = 0; k < n; ++k) c[(size_t)i * n + k] = contacts[(size_t)order[i] * n + order[k]];
  const std::string stem = stemOf(pdb);
  FILE* f = openOut(stem + "_confidences.json", "w");
  std::string s = "{\"contact_probs\": ";
  appendMatrix2(s, c.data(), n);
  fwrite(s.data(), 1, s.size(), f);
  fprintf(f, ",\n \"pae\": null,\n \"token_plddts\": null,\n \"atom_plddts\": null,\n \"token_chain_ids\": [");
  for (int i = 0; i < n; ++i) fprintf(f, "%s\"%s\"", i ? ", " : "", meta.chains[i].c_str());
  fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < n; ++i) fprintf(f, "%s%d", i ? ", " : "", meta.residues[i]);
  fprintf(f, "],\n \"note\": \"BioEmu2 has no confidence head: pLDDT, PAE and pTM are not predicted\"}\n");
  closeOut(f, stem + "_confidences.json");
  f = openOut(stem + "_summary_confidences.json", "w");
  fprintf(f, "{\"ptm\": null, \"iptm\": null, \"mean_plddt\": null, \"ranking_score\": null,"
             " \"note\": \"BioEmu2 has no confidence head\"}\n");
  closeOut(f, stem + "_summary_confidences.json");
}

// the contact map: the softmax mass of the first bins of each pair's 64 (Boltz's, over 2-22 A), up to 8 A
__global__ void contactProbsK(const float* logits, float* out, size_t pairs, int bins, int near)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  const float* l = logits + ij * bins;
  float mx = -INFINITY; for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
  float tot = 0, c = 0;
  for (int b = 0; b < bins; ++b) { float e = expf(l[b] - mx); tot += e; if (b < near) c += e; }
  out[ij] = c / tot;
}
#else
;
#endif

static bool FAST_PATH = false;
// Direct reads bypass checkOracle. Never upload across an entry boundary; references
// used only on real atoms can be either trimmed or padded.
static const float* oracleTensor(const std::string& key, size_t padded, size_t real = 0) {
  if (!M.has(key) || real > padded || (M.len(key) != padded && (!real || M.len(key) != real)))
    lfFailJob("missing or wrong-length oracle tensor " + key);
  return M.f(key);
}
// a denoiser output against the oracle's over the REAL atoms: a padding atom's coordinates are undefined on both sides
static double checkRealAtoms(const char* label, const float* d, const std::string& oracle, int realAtoms, int N) {
  const size_t n = (size_t)realAtoms * 3;
  const float* ref = oracleTensor(oracle, (size_t)N * 3, n);
  std::vector<float> h = download(d, n);
  double r = relRms(h.data(), ref, n);
  printf("  %-30s relRMS %.3e\n", label, r);
  return r;
}
static int foldInput(const Opts& given) {
  // --seed, else the job's modelSeeds[0] (the featuriser's job.seed, af3's rule), else 0
  Opts o = given;
  if (!o.seedGiven && M.has("job.seed")) o.seed = M.unsignedMeta("job.seed");
  SAMPLER_COND.forget();       // (a fold's conditioning is its own: sampler.cuh)
  GEMM_HALF = false;
  auto t0 = std::chrono::steady_clock::now();
  const int T = metaIntSafe("meta/tokens", "BioEmu2");
  const int N = metaIntSafe("meta/atoms", "BioEmu2");
  const int S = metaIntSafe("meta/msa_rows", "BioEmu2");
  const int nValidRows = metaIntSafe("meta/n_valid_rows", "BioEmu2");
  const int realAtoms = metaIntSafe("meta/real_atoms", "BioEmu2");
  const int mode = metaIntSafe("meta/mode", "BioEmu2");
  if (T <= 0 || N <= 0 || S <= 0)
    lfFailJob("BioEmu2: invalid dimensions T=" + std::to_string(T) + " N=" + std::to_string(N) + " S=" + std::to_string(S));
  if (realAtoms <= 0 || realAtoms > N)
    lfFailJob("BioEmu2: invalid meta/real_atoms=" + std::to_string(realAtoms) + " for N=" + std::to_string(N));
  if (mode != 0 && mode != 1)
    lfFailJob("BioEmu2: invalid meta/mode=" + std::to_string(mode));
  validateJobInputs(T, N);
  validateMsaInputs(T, S, nValidRows);
  D_ = {T, N, S, nValidRows};
  const bool check = !o.oracle.empty();
  const bool equilibrium = mode == 1;
  const int chain = M.has("meta/propagation_steps") ? metaIntSafe("meta/propagation_steps", "BioEmu2") : 0;
  if (chain < 0)
    lfFailJob("BioEmu2: invalid meta/propagation_steps=" + std::to_string(chain));
  if (o.samples > 0 && o.sampler != "edm") {
    std::string err;
    if (!bioemu2_policy::checkSteeredPropagation(o.sampler, chain, err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
  }
  if (o.samples > 0 && chain > 0 && (!M.has("x0") || M.len("x0") != (size_t)N * 3))
    lfFailJob("BioEmu2: missing or wrong-length x0 for propagation");
  printf("BioEmu2: %d tokens, %d atoms (%d padded), %d MSA rows, %s%s\n", T, realAtoms, N, S,
         equilibrium || chain ? "equilibrium" : "structure",
         chain ? (", propagating " + std::to_string(chain) + " step(s)").c_str() : "");
  buildTokenStarts(T, N);
  forgetRowMaps();
  std::map<std::string, double> worst;
  auto tap = [&](const char* name, const float* d, size_t n) {
    if (!check) return;
    worst[name] = checkOracle(name, d, n, std::string("o/") + name);
  };
  const int Si = 455, Cs = 384, C = 256;
  size_t Pn = (size_t)T * T;
  const bool reuseZ = !check && o.sampler == "edm";
  float *sInputs = nullptr, *sInit = nullptr, *zInit = nullptr, *s = nullptr, *z = nullptr;
  Denoiser d{};
  struct FoldGuard {
    Denoiser& d;
    float *&sInputs, *&sInit, *&zInit, *&s, *&z;
    ~FoldGuard() {
      (void)cudaStreamSynchronize(STREAM);
      freeDenoiser(d);
      for (float** p : {&sInit, &zInit, &sInputs, &s, &z})
        if (*p) { (void)cudaFree(*p); *p = nullptr; }
      releaseScratch();  // waits for the device, including users of the arena and row maps
      be2vjp::resetJobPlans();
      (void)be2vjp::ARENA.freeChunks();
      (void)freeRowMaps();
      SAMPLER_COND.forget();
      GEMM_HALF = false;
    }
  } guard{d, sInputs, sInit, zInit, s, z};
#if LF_BE2_PAIR16
  __nv_bfloat16* z16 = nullptr;
  struct Pair16FoldGuard {
    __nv_bfloat16*& z16;
    ~Pair16FoldGuard() noexcept {
      if (z16) {
        (void)cudaStreamSynchronize(STREAM);
        (void)cudaFree(z16);
        z16 = nullptr;
      }
      BE2_Z16 = false;
      PAIR16 = false;
    }
  } pair16Guard{z16};
#endif
  sInputs = dalloc((size_t)T * Si);
  inputEmbedder(sInputs, Si, tap);
  sInit = dalloc((size_t)T * Cs);
  zInit = (reuseZ && Pn > ((size_t)1 << 20)) ? nullptr : dalloc(Pn * C);
  trunkInit(sInputs, Si, sInit, zInit, tap);
#if LF_BE2_PAIR16
  if (shouldUsePair16(T, C)) {
    s = dalloc((size_t)T * Cs);
    z16 = dallocT<__nv_bfloat16>(Pn * C);
    CK(cudaMemsetAsync(s, 0, (size_t)T * Cs * 4, STREAM));
    CK(cudaMemsetAsync(z16, 0, Pn * C * sizeof(__nv_bfloat16), STREAM));
    if (check) z = dalloc(Pn * C);
    CK(cudaStreamSynchronize(STREAM));
    printf("inputs %.1f ms\n", ms(t0)); t0 = std::chrono::steady_clock::now();
    {
      be2_pair16::ScopedValue<bool> z16Guard(BE2_Z16, true);
      for (int k = 0; k < o.passes; ++k) {
        trunkPass(sInputs, Si, sInit, zInit, s, reinterpret_cast<float*>(z16));
        std::string ks = "pass" + std::to_string(k + 1);
        tap((ks + ".single").c_str(), s, (size_t)T * Cs);
        if (check) {
          be2_pair16::fromBf16(z16, z, Pn * C, STREAM);
          tap((ks + ".pair").c_str(), z, Pn * C);
        }
      }
    }
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaFree(sInit)); sInit = nullptr;
    if (zInit) { CK(cudaFree(zInit)); zInit = nullptr; }
    releaseScratch();
    if (!z) {
      z = dalloc(Pn * C);
      be2_pair16::fromBf16(z16, z, Pn * C, STREAM);
    }
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaFree(z16)); z16 = nullptr;
    memReport("trunk");
    printf("trunk %.1f ms (%d passes)\n", ms(t0), o.passes); t0 = std::chrono::steady_clock::now();
  } else {
#endif
  s = dalloc((size_t)T * Cs); z = dalloc(Pn * C);
  CK(cudaMemsetAsync(s, 0, (size_t)T * Cs * 4, STREAM)); CK(cudaMemsetAsync(z, 0, Pn * C * 4, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  printf("inputs %.1f ms\n", ms(t0)); t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < o.passes; ++k) {
    trunkPass(sInputs, Si, sInit, zInit, s, z);
    std::string ks = "pass" + std::to_string(k + 1);
    tap((ks + ".single").c_str(), s, (size_t)T * Cs);
    tap((ks + ".pair").c_str(), z, Pn * C);
  }
  CK(cudaStreamSynchronize(STREAM));
  memReport("trunk");      // (--mem: af3/src/common.cuh)
  printf("trunk %.1f ms (%d passes)\n", ms(t0), o.passes); t0 = std::chrono::steady_clock::now();
  CK(cudaFree(sInit)); sInit = nullptr;
  if (zInit) { CK(cudaFree(zInit)); zInit = nullptr; }
  releaseScratch();      // (the trunk's buffers - a gigabyte of triangle operands at 500 tokens - are the denoiser's room)
#if LF_BE2_PAIR16
  }
#endif
  const int B = dimP("distogram_module/distogram/weight", 0);
  std::vector<float> contacts;
  if (check || (o.samples > 0 && o.out != "/dev/null")) {
    // Boltz's 64 bins over 2-22 A: the bins whose lower edges (linspace(2, 22, 63)) are at most 8 A
    int near = 0; for (int e = 0; e < B - 1; ++e) if (2.0 + 20.0 * e / (B - 2) <= 8.0) ++near;
    float* probs = scratch<float>("be2.dg.contacts", Pn);
    if (check) {
      float* logits = scratch<float>("be2.dg.logits", Pn * B);
      distogram(z, logits);
      tap("distogram", logits, Pn * B);
      contactProbsK<<<blocks(Pn), 256, 0, STREAM>>>(logits, probs, Pn, B, near);
    } else {
      size_t R = std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 10) / std::max(T, 1)));
      float* zs = scratch<float>("be2.dg.zs", R * T * C);
      float* logits = scratch<float>("be2.dg.logits", R * T * B);
      for (size_t r0 = 0; r0 < (size_t)T; r0 += R) {
        size_t r = std::min<size_t>(R, T - r0), n = r * T;
        symmetriseRowsK<<<blocks(n * C), 256, 0, STREAM>>>(z, zs, T, C, r0, r);
        linear(zs, P("distogram_module/distogram/weight"), logits, n, C, B);
        addBiasRows(logits, P("distogram_module/distogram/bias"), n, B);
        contactProbsK<<<blocks(n), 256, 0, STREAM>>>(logits, probs + r0 * T, n, B, near);
      }
    }
    contacts = download(probs, Pn);
  }
  // (the denoiser side - its static context and every call - enables GEMM_HALF on the fast path; trunk's linear() stays TF32)
  GEMM_HALF = FAST_PATH;
  releaseScratch();
  // GD and FK need only the forward context. The FKC corrector still needs the
  // original trunk for its exact VJP context. Keep the trunk allocation policy above.
  const bool guidedBias = LF_BE2_LONG_TBIAS && !check && o.samples > 0 && GEMM_HALF && Pn > ((size_t)1 << 20) &&
                          (o.sampler == "edm_gd" || o.sampler == "edm_fk");
  d = staticContext(s, z, sInputs, Si, tap, reuseZ || guidedBias);
  if (reuseZ || guidedBias) {
    CK(cudaStreamSynchronize(STREAM));
    z = nullptr;
    CK(cudaFree(sInputs)); sInputs = nullptr;
    CK(cudaFree(s)); s = nullptr;
    releaseScratch();
  }
  CK(cudaStreamSynchronize(STREAM));
  printf("static context %.1f ms\n", ms(t0));
  if (check && (M.has("o/denoise0.x") || M.has("o/vjp0.x") || M.has("o/denoise_dyn.x"))) {
    // each recorded level, from OUR trunk and context, then from the reference's own (the denoiser alone)
    const size_t xyz = (size_t)N * 3;
    float* den = dalloc(xyz);
    auto levels = [&](const Denoiser& dn, const char* tag) {
      for (int k = 0; M.has("o/denoise" + std::to_string(k) + ".x"); ++k) {
        std::string key = "o/denoise" + std::to_string(k);
        float* x = upload(oracleTensor(key + ".x", xyz), xyz);
        denoise(dn, x, (float)M.meta(key + ".sigma"), den);
        char label[96]; snprintf(label, sizeof label, "denoise%d sigma %g (%s)", k, M.meta(key + ".sigma"), tag);
        double r = checkRealAtoms(label, den, key + ".out", realAtoms, N);
        worst[label] = r;
        CK(cudaFree(x));
      }
    };
    levels(d, "own trunk");
    const std::string pass = "o/pass" + std::to_string(o.passes);
    float* so = upload(oracleTensor(pass + ".single", (size_t)T * Cs), (size_t)T * Cs);
    float* zo = upload(oracleTensor(pass + ".pair", Pn * C), Pn * C);
    Denoiser dr = staticContext(so, zo, sInputs, Si, nullptr);
    levels(dr, "reference trunk");
    // the denoiser's vector-Jacobian product (src/vjp.cuh) against jax.grad of w . D(x, sigma), from the reference's
    // trunk: the forward first (the tape's D against this port's denoise), then d/dx - its NETWORK part, gx - c_skip w,
    // because at sigma 16 the network's part nearly cancels c_skip w (docs/BIOEMU2.md) - and d/dsigma
    Denoiser dre = FAST_PATH ? be2vjp::exactContext(so, zo, sInputs, Si) : Denoiser{};
    const Denoiser& drv = FAST_PATH ? dre : dr;
    for (int k = 0; M.has("o/vjp" + std::to_string(k) + ".x"); ++k) {
      const std::string key = "o/vjp" + std::to_string(k);
      const double sg = M.meta(key + ".sigma");
      const float* wh = oracleTensor(key + ".w", xyz);
      float* x = upload(oracleTensor(key + ".x", xyz), xyz);
      float* w = upload(wh, xyz);
      auto t0 = std::chrono::steady_clock::now();
      be2vjp::VjpResult v = be2vjp::denoiseVjp(drv, x, sg, w);
      const double took = ms(t0);
      denoise(drv, x, (float)sg, den);
      std::vector<float> plain = download(den, (size_t)N * 3);
      const size_t real = (size_t)realAtoms * 3;
      const double cs = 256.0 / (sg * sg + 256.0);
      std::vector<double> mine(real), want(real);
      const float* gh = oracleTensor(key + ".gx", xyz, real);
      double num = 0, den2 = 0;
      for (size_t i = 0; i < real; ++i) {
        mine[i] = v.gx[i] - cs * wh[i]; want[i] = gh[i] - cs * wh[i];
        num += (mine[i] - want[i]) * (mine[i] - want[i]); den2 += want[i] * want[i];
      }
      const double rx = sqrt(num / den2);
      const double rf = relRms(v.den.data(), plain.data(), real);
      const double gsWant = M.meta(key + ".gs"), rs = fabs(v.gs - gsWant) / std::max(fabs(gsWant), 1e-12);
      char label[96];
      snprintf(label, sizeof label, "vjp%d sigma %g, d/dx (network)", k, sg);
      printf("  %-30s relRMS %.3e\n", label, rx);
      worst[label] = rx;
      snprintf(label, sizeof label, "vjp%d sigma %g, d/dsigma", k, sg);
      printf("  %-30s relRMS %.3e   (%.6e against %.6e)\n", label, rs, v.gs, gsWant);
      worst[label] = rs;
      if (!std::isfinite(rf)) worst[key + ".forward"] = rf;
      printf("    (the tape's D against this port's denoise: relRMS %.3e; the forward and backward %.1f ms, %.2f GB held)\n",
             rf, took, v.bytes / 1e9);
      CK(cudaFree(x)); CK(cudaFree(w));
    }
    if (FAST_PATH) freeDenoiser(dre);
    be2vjp::ARENA.release();
    be2vjp::resetJobPlans();
    if (M.has("o/denoise_dyn.x")) {
      float* cc = upload(oracleTensor("o/denoise_dyn.coords_cond", xyz), xyz);
      setDynamics(dr, (float)M.meta("o/denoise_dyn.dt"), cc);
      float* x = upload(oracleTensor("o/denoise_dyn.x", xyz), xyz);
      denoise(dr, x, (float)M.meta("o/denoise_dyn.sigma"), den);
      double r = checkRealAtoms("denoise, propagation (reference trunk)", den, "o/denoise_dyn.out", realAtoms, N);
      worst["denoise_dyn"] = r;
      CK(cudaFree(x)); CK(cudaFree(cc));
    }
    freeDenoiser(dr); CK(cudaFree(so)); CK(cudaFree(zo)); CK(cudaFree(den));
  }
  if (check) {
    // Validate every result before taking a maximum: max(0, NaN) hides a failed check.
    bool invalid = worst.empty();
    for (const auto& [k, v] : worst) {
      if (!std::isfinite(v) || v < 0) {
        fprintf(stderr, "invalid oracle result for %s: %.3e\n", k.c_str(), v);
        invalid = true;
      }
    }
    if (invalid) lfFailJob("oracle check failed");
    double w = 0; for (auto& [k, v] : worst) w = std::max(w, v);
    printf("worst stage relRMS %.3e\n", w);
  }
  if (o.samples > 0) {
    t0 = std::chrono::steady_clock::now();
    SamplerSettings ss; ss.steps = o.steps;
    ss.stepScale = o.stepScale > 0 ? o.stepScale : equilibrium || chain ? 1.0 : 1.5;
    std::vector<std::vector<float>> out;
    std::vector<float> x0;
    if (chain) {
      if (!M.has("x0") || M.len("x0") != (size_t)N * 3)
        lfFailJob("BioEmu2: missing or wrong-length x0 for propagation");
      x0.assign(M.f("x0"), M.f("x0") + (size_t)N * 3);
    }
    if (o.sampler != "edm") {
      try {
        auto exactFn = FAST_PATH && o.sampler == "edm_fkc"
                           ? std::function<Denoiser()>([&] { return be2vjp::exactContext(s, z, sInputs, Si); })
                           : nullptr;
        if (chain) {
          auto frames = propagateSteered(d, ss, o, o.samples, chain, x0, exactFn);
          for (auto& tr : frames) for (auto& f : tr) out.push_back(std::move(f));
        } else {
          out = steeredFold(d, ss, o, o.samples, exactFn);
        }
      } catch (const JobFailure&) {
        throw;
      } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
      }
    } else if (chain) {
      auto frames = propagate(d, ss, o.seed, o.samples, chain, x0);
      for (auto& tr : frames) for (auto& f : tr) out.push_back(f);    // (trajectory i, step k: sample i * chain + k)
    } else {
      out = sample(d, ss, o.seed, o.samples);
    }
    CK(cudaStreamSynchronize(STREAM));
    memReport("sampler");
    printf("sampler %.1f ms (%d sample(s), %d steps)\n", ms(t0), (int)out.size(), ss.steps);
    if (o.out != "/dev/null") {
      const std::string stem = stemOf(o.out);
      try {
        if (contacts.size() != Pn) throw std::runtime_error("wrong contact matrix size");
        size_t slots = (size_t)N;
        for (const auto& x : out) slots = std::min(slots, x.size() / 3);
        const bool cif = cifPath(o.out);
        const auto meta = outputTemplate(o.dir, T, slots, cif);
        const PdbTemplate pdbCache = (!cif && !out.empty()) ? loadPdbTemplate(o.dir + "/pdb.template") : PdbTemplate{};
        for (size_t k = 0; k < out.size(); ++k) {
          std::string path = k == 0 ? o.out : stem + "_sample-" + std::to_string(k) + (cif ? ".cif" : ".pdb");
          if (cif) writeCif(path, out[k], nullptr, meta.atoms, meta.bonds);
          else writePdb(o.dir + "/pdb.template", path, out[k], &pdbCache);
        }
        writeConfidences(meta, o.out, contacts);
      } catch (const JobFailure&) {
        throw;
      } catch (const std::exception& e) {
        lfFailJob(std::string("Error: ") + e.what());
      }
    }
    printf("-> %s%s\n", o.out.c_str(), out.size() > 1 ? (" (+" + std::to_string(out.size() - 1) + " more samples)").c_str() : "");
  }
  return 0;
}

// a fold's own settings, as a cold fold and a served job both take them: 1 taken, 0 not one of them, -1 refused (its
// sentence printed). --seed and --samples are read strictly (cpp/featurise/run_flags.h); --samples=0 is the stage
// check alone (--oracle, gate.py), sampling nothing
static int flagInto(const std::string& f, Opts& o) {
  if (!f.compare(0, 6, "--out=")) o.out = f.substr(6);
  else if (!f.compare(0, 7, "--seed=")) { if (!lf::seedFlag(f.c_str() + 7, o.seed)) return -1; o.seedGiven = true; }
  else if (!f.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", f.c_str() + 8, o.steps, 2, 100000)) return -1; }
  else if (!f.compare(0, 10, "--samples=")) {
    if (f == "--samples=0") o.samples = 0;
    else if (!lf::samplesFlag(f.c_str() + 10, o.samples)) return -1;
    o.samplesGiven = true;
  }
  else if (f == "--defaults") o.defaults = true;    // the vendor's `bioemu2` CLI where unset (optsValid)
  else if (!f.compare(0, 13, "--step-scale=")) { if (!lf::doubleFlag("--step-scale", f.c_str() + 13, o.stepScale, 0)) return -1; }
  else if (!f.compare(0, 9, "--passes=")) { if (!lf::intFlag("--passes", f.c_str() + 9, o.passes, 1, 1000)) return -1; }
  else if (!f.compare(0, 10, "--sampler=")) o.sampler = f.substr(10);
  else if (!f.compare(0, 13, "--potentials=")) o.potentials = f.substr(13);
  else if (!f.compare(0, 24, "--resampling-group-size=")) {
    std::string err;
    if (!bioemu2_policy::parseResamplingGroupSize(f.c_str() + 24, o.resamplingGroupSize, err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return -1;
    }
  }
  // (the worker's protocol asks every port to stream what it has: BioEmu2 has no intermediate result, so nothing is
  // written there - said, not dropped)
  else if (!f.compare(0, 9, "--frames=")) printf("bioemu2: --frames streams nothing - a sample is written when it is done\n");
  else return 0;
  return 1;
}
// what a fold's settings may be, refused by name
// --defaults: the vendor's own CLI (bioemu2 cli.py: --num-samples 8, sampler edm, each sampler's 200 steps, and
// model.py's num_steps_recycle 3, i.e. 4 passes) - only its sample count differs from this port's
static bool optsValid(Opts& o) {
  if (o.defaults && !o.samplesGiven) o.samples = 8;
  if (o.steps < 2) { fprintf(stderr, "BioEmu2 samples with at least 2 steps, got %d\n", o.steps); return false; }
  std::string err;
  if (!bioemu2_policy::checkSteeredSamplerConfig(o.sampler, o.samples, o.resamplingGroupSize, err, /*allowFkc=*/true)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return false;
  }
  return true;
}

static int foldMain(int argc, char** argv) {
  if (argc < 2 || !strncmp(argv[1], "--", 2)) {
    fprintf(stderr, "usage: cf-bioemu2 <input dir> --weights=<dir> [--oracle=<dir>] [--out=fold.pdb] [--samples=5]"
                    " [--steps=200] [--seed=N] [--step-scale=S] [--serve=<dir>]\n");
    return 1;
  }
  Opts o; o.dir = argv[1];
  std::string weights, serveDir;
  bool fast = false, waitInput = false, waitForever = false;
  // one precision path; --f32 is the float32 reference path the oracles hold to 1e-6, for the gates
  { bool ex = false;   // (--f32: the float32 reference path; processSettings turns --exact into it and drops --fast)
    for (int i = 2; i < argc; ++i) ex |= !strcmp(argv[i], "--f32");
    fast = !ex; }
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (!a.compare(0, 10, "--weights=")) weights = a.substr(10);
    else if (a == "--wait-input") waitInput = true;              // start up while the input is still being exported
    else if (a == "--wait-input=0") waitInput = waitForever = true;   // ...with no timeout (the standalone mode)
    else if (!a.compare(0, 9, "--oracle=")) o.oracle = a.substr(9);
    else if (a == "--f32") {}   // (above)
    else if (!a.compare(0, 8, "--serve=")) serveDir = a.substr(8);
    else if (int r = flagInto(a, o)) { if (r < 0) return 1; }
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }
  }
  if (weights.empty()) { fprintf(stderr, "--weights=<dir holding bioemu2*.bin.zst>\n"); return 1; }
  if (!optsValid(o)) return 1;
  auto tStart = std::chrono::steady_clock::now();
  M.loadBundle(weights, "w");
  for (int sgi = 0; sgi < (int)M.segs.size(); ++sgi) M.upload(sgi);
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, fast ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
  FAST_PATH = fast;
  if (fast) {
    FAST = true; TRIMUL = trimulFast; PAIR_TRANSITION = pairTransitionFast;   // (ef2's FAST: its fused forms)
    SHARED_FAMILIES = { "ftri.", "ftr.", "tri.", "trib.", "tr.", "be2.pwa.", "be2.opm.", "be2.tr.", "be2.ie.", "be2.pt.", "be2.zi.", "be2.dg." };
    SHARED_NESTED   = { { "ftri.", "tri." }, { "be2.opm.", "ftri." }, { "be2.zi.", "ftri." }, { "be2.ie.", "be2.tr." }, { "be2.ie.", "be2.pt." }, { "be2.pwa.", "be2.tr." } };
  }
#if LF_BE2_PAIR16
  if (fast) PAIR_BLOCKS16 = pairBlocksFast16;
#endif
  printf("weights up in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count());
  memReport("weights up");
  const int weightSegs = (int)M.segs.size();
  if (!serveDir.empty()) {
    serveJobs(serveDir, "bioemu2", [&](const std::string& input, const std::vector<std::string>& flags) {
      // 🔴 A FLAG flagInto DOES NOT KNOW IS REFUSED BY NAME: this loop dropped it, and the fold ran without it
      Opts j = o; j.dir = input; j.out = "fold.pdb"; j.oracle.clear();
      bool jobSetGroupSize = false;
      for (auto& f : flags) {
        if (!f.compare(0, 24, "--resampling-group-size=")) jobSetGroupSize = true;
        if (int r = flagInto(f, j)) { if (r < 0) return 1; continue; }
        if (int p = jobPrecisionFlag(f, !fast)) { if (p < 0) return 1; continue; }   // (--f32 as the server's; common.cuh)
        fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --seed, --steps, "
                        "--samples, --step-scale, --passes, --sampler, --potentials, --resampling-group-size); the rest are the server's, given when "
                        "it starts\n", f.c_str());
        return 1;
      }
      if (!jobSetGroupSize && j.sampler != "edm_fk" && j.sampler != "edm_fkc") j.resamplingGroupSize = 0;
      if (!optsValid(j)) return 1;
      int seg = (int)M.segs.size();
      int code = 1;
      try {
        { std::string err; if (!M.tryLoad(input, err)) lfFailJob(err); }   // (a job's input it cannot read: the job ends and the server stays up - #196)
        code = foldInput(j);
      } catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaStreamSynchronize(STREAM));
      if (code) releaseScratch();   // (a job that failed: a finished one's buffers are kept warm for the next)
      for (int s = (int)M.segs.size() - 1; s >= seg; --s) forgetEntries(M.unload(s));
      return code;
    }, lf::standalone::OWN_QUEUE == serveDir);
    finish(0);
  }
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = o.dir + "/model.idx", failed = o.dir + "/model.failed";
    for (int k = 0;; ++k) {
      const bool ended = waitForever && lf::standalone::inputMade();     // (asked first: standalone_api.h)
      if (access(idx.c_str(), R_OK) == 0) break;
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "bioemu2: the input's export failed\n"); finish(1); }
      if (ended) { fprintf(stderr, "bioemu2: the input %s was removed before it was read\n", idx.c_str()); finish(1); }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); finish(1); }
      usleep(1000);
    }
  }
  M.load(o.dir);
  if (!o.oracle.empty()) M.load(o.oracle);
  for (int sgi = weightSegs; sgi < (int)M.segs.size(); ++sgi) M.upload(sgi);
  return foldInput(o);
}

#if LF_KSHARD == 0
int main(int argc, char** argv) {
  // (the process's own flags, out of argv: af3/src/common.cuh) - FP8 off unless --fp8: on an L4, 16 equilibrium
  // samples of 5CAJ paired with --exact (now --f32) moved a median 0.268 A (max 1.136) with it and 0.014 A without, for 0.5 s of a
  // 47 s job (dev/bioemu2.md, issue #19)
  processSettings(argc, argv, false);
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("bioemu2", argc, argv, foldMain);
  return foldMain(argc, argv);
}
#endif
#endif  // parts without explicit lists and the owners above
#endif  // (the device pass of the driver)

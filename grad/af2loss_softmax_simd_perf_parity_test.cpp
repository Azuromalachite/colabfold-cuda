// Standalone 0-ULP bit-exact parity + paired warm-ABBA benchmark for Ziv SIMD softmaxXentCore in grad/af2loss.h.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include "af2loss.h"

namespace {

// As in af2loss.h, the product is rounded before it is added. A native build would join the two.
template <bool Overwrite>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
double refSoftmaxXentCore(const double* logits, int K, int label, double scale, double* g) {
  if (K <= 0) return 0.0;
  if (!logits || label < 0 || label >= K) {
    if constexpr (Overwrite) {
      if (g) std::fill_n(g, K, 0.0);
    }
    return 0.0;
  }
  int peak = 0;
  double mx = logits[0];
  for (int k = 1; k < K; ++k) {
    if (logits[k] > mx) { mx = logits[k]; peak = k; }
  }
  if (K <= 64 && g) {
    double shifted[64];
    double tail = 0;
    for (int k = 0; k < peak; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    shifted[peak] = logits[peak] - mx;
    for (int k = peak + 1; k < K; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    const double logZ = std::log1p(tail);
    if constexpr (Overwrite) {
      if (scale == 0.0 && !std::signbit(scale) && std::isfinite(mx) && std::isfinite(logZ)) {
        std::fill_n(g, K, 0.0);
        return (mx - logits[label]) + logZ;
      }
    }
    const int split = (label >= 0 && label < K) ? label : K;
    for (int k = 0; k < split; ++k) {
      const double v = scale * std::exp(shifted[k] - logZ);
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
    if (split < K) {
      const double v = scale * std::expm1(shifted[split] - logZ);
      if constexpr (Overwrite) { g[split] = 0.0 + v; } else { g[split] += v; }
      for (int k = split + 1; k < K; ++k) {
        const double v2 = scale * std::exp(shifted[k] - logZ);
        if constexpr (Overwrite) { g[k] = 0.0 + v2; } else { g[k] += v2; }
      }
    }
    return (mx - logits[label]) + logZ;
  }
  double tail = 0;
  for (int k = 0; k < peak; ++k) tail += std::exp(logits[k] - mx);
  for (int k = peak + 1; k < K; ++k) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) {
    for (int k = 0; k < K; ++k) {
      const double logp = (logits[k] - mx) - logZ;
      const double v = scale * (k == label ? std::expm1(logp) : std::exp(logp));
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
  }
  return (mx - logits[label]) + logZ;
}

bool bitEq(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub || (std::isnan(a) && std::isnan(b));
}

}  // namespace

int main(int argc, char** argv) {
  const bool doBench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  std::mt19937_64 rng(20261230ULL);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  size_t diffs = 0;
  auto checkCase = [&](const char* tag, const std::vector<double>& lg, int label, double scale) {
    const int K = (int)lg.size();
    // Overwrite = true, with grad (dirty initial buffer including -0.0)
    {
      std::vector<double> gRef(K, -0.0), gOpt(K, -0.0);
      const double lRef = refSoftmaxXentCore<true>(lg.data(), K, label, scale, gRef.data());
      const double lOpt = grad::af2loss::detail::softmaxXentCore<true>(lg.data(), K, label, scale, gOpt.data());
      if (!bitEq(lRef, lOpt)) { ++diffs; std::fprintf(stderr, "DIFF %s ovr loss: ref=%.17g opt=%.17g\n", tag, lRef, lOpt); }
      for (int k = 0; k < K; ++k) {
        if (!bitEq(gRef[k], gOpt[k])) {
          ++diffs;
          std::fprintf(stderr, "DIFF %s ovr g[%d]: ref=%.17g opt=%.17g\n", tag, k, gRef[k], gOpt[k]);
          break;
        }
      }
    }
    // Overwrite = false, accumulating onto non-zero + -0.0 grad
    {
      std::vector<double> gRef(K, 0.125), gOpt(K, 0.125);
      if (K > 0) { gRef[0] = -0.0; gOpt[0] = -0.0; }
      const double lRef = refSoftmaxXentCore<false>(lg.data(), K, label, scale, gRef.data());
      const double lOpt = grad::af2loss::detail::softmaxXentCore<false>(lg.data(), K, label, scale, gOpt.data());
      if (!bitEq(lRef, lOpt)) { ++diffs; std::fprintf(stderr, "DIFF %s add loss: ref=%.17g opt=%.17g\n", tag, lRef, lOpt); }
      for (int k = 0; k < K; ++k) {
        if (!bitEq(gRef[k], gOpt[k])) {
          ++diffs;
          std::fprintf(stderr, "DIFF %s add g[%d]: ref=%.17g opt=%.17g\n", tag, k, gRef[k], gOpt[k]);
          break;
        }
      }
    }
    // Loss-only (g == nullptr)
    {
      const double lRef = refSoftmaxXentCore<true>(lg.data(), K, label, scale, nullptr);
      const double lOpt = grad::af2loss::detail::softmaxXentCore<true>(lg.data(), K, label, scale, nullptr);
      if (!bitEq(lRef, lOpt)) { ++diffs; std::fprintf(stderr, "DIFF %s nograd loss: ref=%.17g opt=%.17g\n", tag, lRef, lOpt); }
    }
  };

  // Exhaustive AF2 head widths (23=maskedMsa, 50=pLDDT, 64=distogram/PAE) plus odd/wide sizes
  for (int K : {1, 2, 3, 7, 8, 9, 15, 16, 23, 31, 50, 64, 65, 96, 128, 129}) {
    std::uniform_real_distribution<double> dist(-20.0, 20.0);
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<double> lg(K);
      for (int k = 0; k < K; ++k) lg[k] = dist(rng);
      if (trial % 10 == 0 && K >= 4) {
        lg[0] = -800.0; lg[K / 2] = 0.0; lg[K - 1] = -708.5;  // underflow / subnormal / Ziv boundary
      }
      if (trial % 25 == 1 && K >= 2) {
        lg[0] = lg[K - 1] = 15.0;  // exact max tie
      }
      const int label = trial % K;
      const double scale = (trial % 7 == 0) ? 0.0 : (trial % 7 == 1 ? -0.0 : 0.00123 * (trial % 5 + 1));
      checkCase("rand", lg, label, scale);
    }
  }

  // Adversarial NaN / Inf / extreme / invalid label / nullptr (both K<16 and K>=16 Ziv fast-path sizes)
  checkCase("nan_mid", {1.0, nan, 2.0, 3.0, -1.0, 0.5, 0.0, 4.0, 1.0, 2.0}, 3, 0.25);
  checkCase("nan_first", {nan, 1.0, 2.0, 3.0, -1.0, 0.5, 0.0, 4.0}, 2, 0.25);
  checkCase("pos_inf", {1.0, inf, 2.0, -inf, 0.0, 5.0, -709.0, 709.0}, 1, 0.5);
  checkCase("all_neg_inf", {-inf, -inf, -inf, -inf, -inf, -inf, -inf, -inf}, 0, 1.0);
  checkCase("huge_spread", {-1e300, 1e300, 0.0, 1e300 - 1.0, -708.0, 709.0, -745.0, 1e-300}, 1, 0.1);
  checkCase("oob_label", {1.0, 2.0, 3.0, 4.0}, -1, 1.0);
  checkCase("oob_label_hi", {1.0, 2.0, 3.0, 4.0}, 4, 1.0);
  if (grad::af2loss::detail::softmaxXentCore<true>(nullptr, 8, 2, 1.0, nullptr) != 0.0) ++diffs;

  // Reviewer-reported edge cases & K>=16 adversarial coverage:
  // (a) K=16 exp(-1) contraction check and K=18 unaligned-tail ASan check
  {
    std::vector<double> lg16(16, -100.0);
    lg16[0] = 0.0; lg16[1] = -1.0;
    checkCase("k16_exp_m1", lg16, 0, 0.25);
    std::vector<double> lg18(18, -10.0);
    lg18[0] = 0.0; lg18[17] = -1.5;
    checkCase("k18_tail_asan", lg18, 17, 0.3);
  }
  // (b) K=23 accumulation-mode tail contraction parity (all-zero logits, label=16, scale=0.17, g0=0.125)
  {
    const std::vector<double> lg23(23, 0.0);
    std::vector<double> gRef(23, 0.125), gOpt(23, 0.125);
    const double lRef = refSoftmaxXentCore<false>(lg23.data(), 23, 16, 0.17, gRef.data());
    const double lOpt = grad::af2loss::detail::softmaxXentCore<false>(lg23.data(), 23, 16, 0.17, gOpt.data());
    if (!bitEq(lRef, lOpt)) { ++diffs; std::fprintf(stderr, "DIFF k23_acc loss\n"); }
    for (int k = 0; k < 23; ++k) {
      if (!bitEq(gRef[k], gOpt[k])) {
        ++diffs;
        std::fprintf(stderr, "DIFF k23_acc g[%d]: ref=%a opt=%a\n", k, gRef[k], gOpt[k]);
        break;
      }
    }
  }
  // (c) Non-default rounding modes (FE_UPWARD / FE_DOWNWARD / FE_TOWARDZERO) with -33/64
  {
    std::vector<double> lg16(16, -100.0);
    lg16[0] = 0.0; lg16[1] = -33.0 / 64.0;
    const int saved = std::fegetround();
    for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      if (std::fesetround(mode) == 0) {
        checkCase("rounding_mode", lg16, 0, 0.25);
      }
    }
    std::fesetround(saved);
  }
  // (d) K>=16 NaN / +Inf / -Inf / huge_spread and FP exception parity (no spurious FE_INVALID or FE_UNDERFLOW)
  for (int K : {16, 23, 50, 64}) {
    std::vector<double> lgNan(K, 1.0); lgNan[K / 2] = nan;
    checkCase("k_nan_mid", lgNan, 0, 0.25);
    std::vector<double> lgInf(K, 0.0); lgInf[1] = inf;
    checkCase("k_pos_inf", lgInf, 0, 0.5);
    std::vector<double> lgNegInf(K, -inf);
    checkCase("k_all_neg_inf", lgNegInf, 0, 1.0);
    std::vector<double> lgHuge(K, 0.0); lgHuge[0] = -1e300; lgHuge[1] = 1e300;
    checkCase("k_huge_spread", lgHuge, 1, 0.1);
  }
  {
    // Non-label +Inf peak (loss-only) must not raise extra FE_INVALID
    std::vector<double> lgInf(16, 0.0);
    lgInf[1] = inf;
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double lRef = refSoftmaxXentCore<true>(lgInf.data(), 16, 0, 1.0, nullptr);
    const int exRef = std::fetestexcept(FE_INVALID);
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double lOpt = grad::af2loss::detail::softmaxXentCore<true>(lgInf.data(), 16, 0, 1.0, nullptr);
    const int exOpt = std::fetestexcept(FE_INVALID);
    if (!bitEq(lRef, lOpt) || exRef != exOpt) {
      ++diffs;
      std::fprintf(stderr, "DIFF fe_invalid: ref=%d opt=%d\n", exRef, exOpt);
    }
  }
  {
    // 15 zeros + label logit -707 must not raise extra FE_UNDERFLOW on discarded label lane
    std::vector<double> lgU(16, 0.0);
    lgU[15] = -707.0;
    std::vector<double> gRef(16, 0.0), gOpt(16, 0.0);
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double lRef = refSoftmaxXentCore<true>(lgU.data(), 16, 15, 0.5, gRef.data());
    const int exRef = std::fetestexcept(FE_UNDERFLOW);
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double lOpt = grad::af2loss::detail::softmaxXentCore<true>(lgU.data(), 16, 15, 0.5, gOpt.data());
    const int exOpt = std::fetestexcept(FE_UNDERFLOW);
    if (!bitEq(lRef, lOpt) || exRef != exOpt) {
      ++diffs;
      std::fprintf(stderr, "DIFF fe_underflow: ref=%d opt=%d\n", exRef, exOpt);
    }
  }

  // With tiny nonzero shifts exp() rounds to 1. A polynomial evaluation
  // may separately underflow in r^2 or r^4. Cover full vectors and tails.
  for (const int K : {16, 18, 65, 70, 128}) {
    std::vector<double> logits(K, 0.0);
    logits[1] = -0x1.1p-600;
    logits[K - 1] = -0x1.1p-300;
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double ref = refSoftmaxXentCore<true>(logits.data(), K, 0, 1.0, nullptr);
    const int refFlags = std::fetestexcept(FE_UNDERFLOW | FE_INVALID);
    std::feclearexcept(FE_ALL_EXCEPT);
    volatile double opt = grad::af2loss::detail::softmaxXentCore<true>(logits.data(), K, 0, 1.0, nullptr);
    const int optFlags = std::fetestexcept(FE_UNDERFLOW | FE_INVALID);
    if (!bitEq(ref, opt) || refFlags != optFlags) {
      ++diffs;
      std::fprintf(stderr, "DIFF fe_tiny K=%d ref=%d opt=%d\n", K, refFlags, optFlags);
    }
  }

  if (diffs != 0) {
    std::fprintf(stderr, "FAIL af2loss_softmax_simd_perf_parity_test: DIFFS=%zu\n", diffs);
    return 1;
  }
  std::printf("PASS af2loss_softmax_simd_perf_parity_test DIFFS=0\n");

  if (doBench) {
    // Realistic AF2 head batch: 512x512 distogram/PAE (262,144 rows x K=64) + 512 pLDDT (K=50) + 16384 maskedMsa (K=23)
    const int nRows = 65536;
    for (int K : {64, 50, 23}) {
      std::vector<double> logits((size_t)nRows * K);
      std::vector<int> labels(nRows);
      std::uniform_real_distribution<double> u(-8.0, 8.0);
      for (size_t i = 0; i < logits.size(); ++i) logits[i] = u(rng);
      for (int r = 0; r < nRows; ++r) labels[r] = r % K;
      std::vector<double> g((size_t)nRows * K, 0.0);

      auto runRef = [&]() {
        double s = 0;
        for (int r = 0; r < nRows; ++r)
          s += refSoftmaxXentCore<true>(&logits[(size_t)r * K], K, labels[r], 1e-4, &g[(size_t)r * K]);
        return s;
      };
      auto runOpt = [&]() {
        double s = 0;
        for (int r = 0; r < nRows; ++r)
          s += grad::af2loss::detail::softmaxXentCore<true>(&logits[(size_t)r * K], K, labels[r], 1e-4, &g[(size_t)r * K]);
        return s;
      };

      // Warmup
      volatile double sink = runRef() + runOpt();
      (void)sink;

      // 3 ABBA blocks
      double sumRef = 0, sumOpt = 0;
      for (int blk = 0; blk < 3; ++blk) {
        auto t0 = std::chrono::steady_clock::now();
        sink = runRef();
        auto t1 = std::chrono::steady_clock::now();
        sink = runOpt();
        auto t2 = std::chrono::steady_clock::now();
        sink = runOpt();
        auto t3 = std::chrono::steady_clock::now();
        sink = runRef();
        auto t4 = std::chrono::steady_clock::now();
        const double rMs = std::chrono::duration<double, std::milli>((t1 - t0) + (t4 - t3)).count() * 0.5;
        const double oMs = std::chrono::duration<double, std::milli>((t2 - t1) + (t3 - t2)).count() * 0.5;
        sumRef += rMs; sumOpt += oMs;
      }
      std::printf("BENCH K=%d rows=%d ref_ms=%.2f opt_ms=%.2f speedup=%.2fx\n",
                  K, nRows, sumRef / 3.0, sumOpt / 3.0, sumRef / sumOpt);
    }
  }
  return 0;
}

// Pure host-side (CUDA-free) admission and short-of-room planning for deep-MSA dialects
// (Chai-1, Protenix-2, Mol-1). Shared between trunk.cuh and CPU regression tests
// (af3/test_deep_msa_plan.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../cpp/featurise/msa_draw.h"

// Compile-time defaults matching gopmin90.cuh, msa80.cuh, trunk.cuh, and opmfused12.h.
#ifndef LF_OPM8_SM89
#define LF_OPM8_SM89 1
#endif
#ifndef LF_MSA80
#define LF_MSA80 1
#endif
#ifndef LF_OPM90_BIAS
#define LF_OPM90_BIAS 1
#endif
#ifndef LF_OPM_FUSED_SM12
#define LF_OPM_FUSED_SM12 1
#endif
#ifndef LF_OPM_H16_SM12
#define LF_OPM_H16_SM12 0
#endif
#ifndef LF_OPM_FUSED_WIDE_SM12
#define LF_OPM_FUSED_WIDE_SM12 0
#endif

// chai-1's rows a pass: its whole alignment, to chai-lab's FULL_DEPTH (data/dataset/msas/preprocess.py)
constexpr int CHAI_MSA_DEPTH = 16384;
constexpr int OPM_SHALLOW = 128;
constexpr double DEEP_MSA_TIMES = 6, MOL1_DEEP_MSA_TIMES = 11;
// Dynamic shared-memory budgets matching msa80::OPM_OUT_SMEM and opm12::{MX,H16}_SMEM.
constexpr size_t OPM_OUT80_SMEM = (size_t)3 * ((size_t)128 * 32 + (size_t)32 * 128) * 2;
constexpr size_t OPM12_MX_SMEM = 84048;
constexpr size_t OPM12_H16_SMEM = 99920;
#if LF_OPM_FUSED_WIDE_SM12
constexpr size_t OPM12_MX_WIDE_SMEM = 91744;

struct WideOpmScratch {
  size_t lrBytes, sfElems;
  size_t bytes() const { return lrBytes + sfElems * sizeof(uint32_t); }
};
inline WideOpmScratch wideOpmScratch(int n, int S) {
  const size_t rows = ((size_t(n) + 15) / 16) * 512 + ((size_t(n) + 3) / 4) * 128;
  const size_t blocks = (size_t(S) + 127) / 128;
  return {rows * blocks * 128, rows * blocks};
}
#endif

// Mirrors the draw-count computation in cpp/featurise/msa_draw.h lf::msaNativeRows().
// Drift-guarded by af3/test_deep_msa_plan.cpp against lf::msaNativeRows(...).size().
inline int msaNativeDrawCount(uint64_t seed, int pass, int rows, int cutoff) {
  if (rows <= 0 || cutoff <= 0) return 0;
  uint32_t state = lf::msaMix32(lf::msaSeedKey(seed) + ((uint32_t)pass + 1u) * 0x9e3779b9u + 0x632be5abu);
  state += 0x9e3779b9u;
  return std::min(cutoff, 1 + (int)(((uint64_t)lf::msaMix32(state) * (uint32_t)rows) >> 32));
}

struct DeepMsaInputs {
  int n = 0, C = 0, Cm = 0, outerCh = 0;
  int rawRows = 0, numMsa = 0;
  bool chai = false, native = false, pairMixer = false, hasMsaBlocks = false, msaPairedBits = false;
  bool fast = false, pair16 = false, msa16 = false, hasProjBias = false;
  int ccMajor = 0, cc = 0;
  bool hopperKernels = false, fp8TriHopper = false, fp8Tensor = false, allowApprox = false;
  bool fitsOpmOut80Smem = false;
  bool opm8Sm89 = (LF_OPM8_SM89 != 0);
  bool msa80 = (LF_MSA80 != 0);
  int opm90Bias = LF_OPM90_BIAS;
  bool opm12Mx8 = false, opm12H16 = false;
  size_t chunkElems = (size_t)64 << 20;
  int lastPass = 0;
  std::vector<uint64_t> seeds;
  double freeBytes = 0, spareKeptBytes = 0, pendingBytes = 0, shortPairRoom = 0, pendingCache = 0;
  bool chaiGroupedHalf = false;  // All grouped OPM blocks guarantee at most half-sized L and R.
};

struct DeepMsaPlan {
  bool applies = false, fits = true, clampShortPair = false;
  int rows = 0, maxDeep = 0, maxShallow = 0;
  double opmPeakBytes = 0, mandatoryBytes = 0, baselineBytes = 0, needBytes = 0;
  double leftBytes = 0, ordinaryBytes = 0;
  size_t deepMsaFloor = 0, clampRem = 0;
};

inline int deepMsaBalBi(int rowsN, int cap) {
  if (rowsN <= 0) return 0;
  if (cap <= 0) return 1;
  if (cap >= rowsN) return rowsN;
  const int nCh = (rowsN - 1) / cap + 1;
  const int even = (rowsN - 1) / nCh + 1;
  const int64_t a4 = ((int64_t)even + 3) & ~int64_t(3);
  if (a4 <= cap && (rowsN - 1) / (int)a4 + 1 == nCh) return (int)a4;
  const int c4 = cap & ~3;
  return (c4 >= 4 && (rowsN - 1) / c4 + 1 == nCh) ? c4 : cap;
}

inline size_t doubleToSizeClamped(double x) {
  if (!(x > 0.0)) return 0;
  constexpr double kSizeLimit = static_cast<double>(SIZE_MAX / 2 + 1) * 2.0;
  if (!std::isfinite(x) || x >= kSizeLimit) return SIZE_MAX;
  return static_cast<size_t>(x);
}

inline size_t satAddSize(size_t a, size_t b) {
  return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

inline DeepMsaPlan computeDeepMsaPlan(const DeepMsaInputs& in) {
  DeepMsaPlan plan;
  const int rows = in.chai ? std::min(in.rawRows, CHAI_MSA_DEPTH) : in.rawRows;
  plan.rows = rows;
  if (!(in.chai || in.native) || in.numMsa < 1024 || rows <= 1024) return plan;
  plan.applies = true;
  if (in.n < 0 || in.C < 0 || in.Cm < 0 || in.outerCh < 0) {
    plan.fits = false;
    return plan;
  }

  const double pair = (double)in.n * in.n * in.C * 4;
  const double msaChannels = in.Cm + 3.0 + (in.msaPairedBits ? 1.0 : 0.0);
  const double msa = in.msa16
      ? (double)rows * in.n * (in.Cm * 2.0 + (3.0 + (in.msaPairedBits ? 1.0 : 0.0)) * 4.0)
      : (double)rows * in.n * msaChannels * 4;
  const int outerCh = in.hasMsaBlocks ? in.outerCh : 0;
  // For Chai-1, 4 B/elem in `operands` is intentionally conservative in `left` (matching HEAD),
  // even on sm_80+/sm_90+ fast paths whose grouped OPM allocates 2 B or 1 B per element.
  const double operands = 2.0 * rows * in.n * outerCh * (in.fast && !in.chai ? 2 : 4);

  if (in.native && outerCh > 0) {
    if (!in.seeds.empty()) {
      const int endPass = std::max(0, in.lastPass);
      for (uint64_t sd : in.seeds) {
        for (int p = 0;; ++p) {
          // Explicit (uint32_t) truncation matches af3.cu:1262 (t.drawSeed = (uint32_t)seedGroups[gi][0]).
          const int s = msaNativeDrawCount((uint32_t)sd, p, rows, rows);
          if (in.fast && s <= OPM_SHALLOW) plan.maxShallow = std::max(plan.maxShallow, s);
          else plan.maxDeep = std::max(plan.maxDeep, s);
          if (p == endPass) break;
        }
      }
    } else {
      plan.maxDeep = rows;
    }
  }

  double shallowPeak = 0.0;
  if (plan.maxShallow > 0 && in.fast && outerCh > 0 && in.n > 0 && in.C > 0) {
    const int S = plan.maxShallow;
    const double opmLr = 2.0 * S * in.n * outerCh * 2;
    const double opmNorm = (double)in.n * in.n * 4;
    const double opmT = (double)outerCh * S * in.n * in.C * 2;
    const double opmLt = S > 1 ? ((double)S * in.n * outerCh * 2) : 0.0;
    const size_t pairElem = (size_t)in.n * (size_t)in.C;
    const size_t biSh = std::max<size_t>(1, std::min<size_t>((size_t)in.n, in.chunkElems / pairElem));
    const double opmX = (double)biSh * in.n * in.C * 4;
    shallowPeak = opmLr + opmNorm + opmT + opmLt + opmX;
  }

  double deepPeak = 0.0;
  if (plan.maxDeep > 0 && outerCh > 0 && in.n > 0) {
    const int S = plan.maxDeep;
    const double elem = in.fast ? 2.0 : 4.0;
    const double opmNorm = (double)in.n * in.n * 4;
    const bool opm8On = in.fp8TriHopper || (in.opm8Sm89 && in.cc == 89 && in.fp8Tensor && in.allowApprox);
    const bool hasPlain8NoLn = (in.ccMajor >= 9 && outerCh == 32 && in.Cm == 64) ||
                               (in.opm8Sm89 && in.cc == 89 && outerCh == 32 && in.Cm == 64);
    const bool opm8Base = in.fast && S > OPM_SHALLOW && opm8On && hasPlain8NoLn;
    const bool plainOpm8 = opm8Base && !in.hasProjBias;
    const bool fusedShape = in.pair16 && outerCh == 32 && in.C == 128 && in.Cm == 64 && in.n >= 192 && S > OPM_SHALLOW;
    const bool canOpm8Fused = opm8Base && in.hopperKernels && fusedShape && (!in.hasProjBias || in.opm90Bias >= 2);
    const bool canOpm16Fused = in.fast && !plainOpm8 && !canOpm8Fused && in.hopperKernels && fusedShape &&
                               (!in.hasProjBias || in.opm90Bias >= 1);

    const double opmOperands = plainOpm8
        ? (2.0 * in.n * outerCh * (double)(((size_t)S + 63) & ~size_t(63)))
        : (2.0 * S * in.n * outerCh * elem);

    const bool validOutC = (in.C == 128 || in.C == 256 || in.C == 320 || in.C == 384 || in.C == 448 || in.C == 512);
    const bool fusedOut90 = in.fast && in.hopperKernels && in.pair16 && in.n >= 64 && outerCh == 32 && validOutC;
    const bool fusedOut80 = in.fast && !fusedOut90 && in.msa80 && in.ccMajor >= 8 && outerCh == 32 &&
                            in.n >= 1 && validOutC && in.fitsOpmOut80Smem;

    const size_t outerSq = (size_t)outerCh * (size_t)outerCh;
    const bool perOverflow = outerSq == 0 || (size_t)in.n > SIZE_MAX / outerSq;
    const double perD = (double)in.n * (double)outerCh * (double)outerCh;
    const size_t biMin = perOverflow
        ? 1
        : std::max<size_t>(1, std::min<size_t>((size_t)in.n, in.chunkElems / ((size_t)in.n * outerSq)));
    double contractWork = 0.0;
    if (fusedOut90 && plainOpm8) {
      const size_t chunk2 = in.chunkElems > SIZE_MAX / 2 ? SIZE_MAX : in.chunkElems * 2;
      const int capLo = perOverflow
          ? 1
          : (int)std::max<size_t>(1, std::min<size_t>((size_t)in.n, chunk2 / ((size_t)in.n * outerSq)));
      const int biP8 = deepMsaBalBi(in.n, capLo);
      int biF16 = (int)biMin;
      if (biF16 < in.n) {
        const int bi4 = biF16 & ~3;
        if (bi4 >= 4 && (in.n - 1) / bi4 + 1 == (in.n - 1) / biF16 + 1) biF16 = bi4;
      }
      contractWork = std::min((double)biP8 * perD, (double)biF16 * perD * elem);
    } else if (fusedOut90 || fusedOut80) {
      contractWork = (double)biMin * perD * elem;
    } else {
      contractWork = 2.0 * (double)biMin * perD * elem + (double)biMin * in.n * in.C * 4.0;
    }

    // GeForce Blackwell (sm_120/sm_121) single-kernel opm12 replaces opm.Pt/opm.Pp/opm.X when eligible.
    const bool opm12Eligible = in.fast && S > OPM_SHALLOW && !plainOpm8 && outerCh == 32;
#if LF_OPM_FUSED_WIDE_SM12
    // runWide always packs both operands. Reserve the larger of that allocation and
    // the chunked fallback, which can still run if the device or weight probe declines.
    if (opm12Eligible && (in.cc == 120 || in.cc == 121) && validOutC && in.C != 128 && in.opm12Mx8)
      contractWork = std::max(contractWork, (double)wideOpmScratch(in.n, S).bytes());
#endif
    if (opm12Eligible && in.cc == 120 && in.C == 128 && (in.opm12Mx8 || in.opm12H16)) {
      const size_t nRows = (((size_t)in.n + 15) / 16) * 512 + (((size_t)in.n + 3) / 4) * 128;
      const size_t sp12 = ((size_t)S + 127) & ~size_t(127);
      const double opm12Extra = in.opm12Mx8
          ? ((double)nRows * sp12 + (double)(sp12 >> 7) * nRows * 4.0)
          : ((double)nRows * sp12 * 2.0);
      contractWork = std::min(contractWork, opm12Extra);
    }

    deepPeak = opmOperands + opmNorm + contractWork;
    if (canOpm8Fused) {
      const size_t np8 = ((size_t)in.n + 15) & ~size_t(15);
      const size_t sp8f = ((size_t)S + 127) & ~size_t(127);
      deepPeak = std::min(deepPeak, 2.0 * (double)np8 * outerCh * (double)sp8f + opmNorm);
    } else if (canOpm16Fused) {
      size_t np16 = ((size_t)in.n + 15) & ~size_t(15);
      if (in.allowApprox && in.n >= 192) np16 = std::min(np16, (((size_t)in.n + 23) / 24) * 24);
      const size_t sp16f = ((size_t)S + 63) & ~size_t(63);
      deepPeak = std::min(deepPeak, 2.0 * (double)np16 * outerCh * (double)sp16f * 2.0 + opmNorm);
    }
  }

  plan.opmPeakBytes = std::max(deepPeak, shallowPeak);
  const double pairMin = in.pair16 ? pair / 2.0 : pair;
  const double pairMask = (double)in.n * in.n * 4.0;
  plan.mandatoryBytes = in.pendingBytes + msa + (in.chai ? operands : plan.opmPeakBytes) + pairMin + pairMask;
  plan.baselineBytes = in.pendingBytes + msa + (in.chai ? operands : 0.0) + pair +
                       std::min<double>(4.0 * pair, in.spareKeptBytes);
  plan.needBytes = std::max(plan.mandatoryBytes, plan.baselineBytes);
  // Reconsider only a refusal. Never change the room, clamp or levers of an
  // already admitted input. Keep the full LN allowance even though shortPair
  // gives gopm.* back before msaatt.*. A padded 8-bit operand also fits this
  // half-sized bound because rows > 1024 and Sp8 rounds up by at most 63.
  bool groupedRetry = false;
  if (std::isfinite(plan.needBytes) && std::isfinite(in.freeBytes) && plan.needBytes > in.freeBytes &&
      in.chaiGroupedHalf && in.chai && !in.native &&
      in.fast && in.ccMajor >= 8 && in.Cm == 64 && outerCh == 64 && in.n > 0 && in.C > 0) {
    const double lrHalf = 2.0 * rows * in.n * outerCh * 2;
    const double lnHalf = (double)rows * in.n * in.Cm * 2;
    // P, Pp and X share one chunk budget (at least one row), G=K=8.
    const double oneRow = (double)in.n * (2.0 * 8 * 8 * 8 + in.C);
    const double work = 4.0 * std::max<double>(in.chunkElems, oneRow);
    const double reserve = lrHalf + lnHalf + work + in.pendingCache;
    if (std::isfinite(reserve) && reserve >= 0.0 && reserve < operands) {
      plan.mandatoryBytes -= operands - reserve;
      plan.baselineBytes -= operands - reserve;
      plan.needBytes = std::max(plan.mandatoryBytes, plan.baselineBytes);
      groupedRetry = true;
    }
  }
  if (!std::isfinite(plan.mandatoryBytes) || !std::isfinite(plan.baselineBytes) ||
      !std::isfinite(plan.needBytes) || !std::isfinite(in.freeBytes) ||
      plan.needBytes > in.freeBytes) {
    plan.fits = false;
    return plan;
  }

  const double chaiLn = in.chai ? (double)rows * in.n * in.Cm * (in.fast ? 2 : 4) : 0.0;
  plan.leftBytes = in.shortPairRoom - in.pendingBytes - msa - operands - chaiLn;
  plan.ordinaryBytes = (in.pairMixer ? MOL1_DEEP_MSA_TIMES : DEEP_MSA_TIMES) * pair;
  if (groupedRetry) {
    // Force shortPair for every pass and retry. In particular, release the
    // previous pair scratch before grouped OPM and the operands after it.
    plan.clampShortPair = true;
    plan.clampRem = 1;
  } else if (plan.leftBytes >= plan.ordinaryBytes) {
    plan.deepMsaFloor = satAddSize(doubleToSizeClamped(operands + plan.ordinaryBytes),
                                   doubleToSizeClamped(in.pendingCache));
  } else {
    // Below ordinary room: bound shortPair()'s room for the whole input (kept across per-seed
    // trunks and pvRedo retries, matching Hopper HEAD semantics; >= 1 avoids re-measurement).
    plan.clampShortPair = true;
    plan.clampRem = plan.leftBytes > 1.0 ? doubleToSizeClamped(plan.leftBytes) : 1;
  }
  return plan;
}

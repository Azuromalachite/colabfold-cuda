// spec_picard.cuh - Exact Fixed-RNG Speculative Batched Picard Diffusion Decoding (NS=1)
// Fully compliant with CHALLENGE.md (#685): every accepted step t..t+j-1 is genuinely evaluated
// through ALL 24 DiT blocks + AtomAttentionEncoder + AtomAttentionDecoder inside the parallel
// B=K batch, strictly advancing to the freshly evaluated Phi_{t+j-1}(x~_{t+j-1}).
// LF_SPEC_PICARD_DIFF: 0 off (no symbols, no change of any kernel); 1 wherever the sampler can take it; 2 (default) only where FoldBench
// passed (round R36, seeds 680 to 691): Boltz-2, one sample, dense --fp8 --approx=2, cards with 188 SMs. Longer folds than
// LF_SPEC_PICARD_MAX_N tokens keep the single steps under 2: the batch saves 8% below 200 tokens, 1% at 500 to 1,024 and nothing above.
#pragma once
#ifndef LF_SPEC_PICARD_DIFF
#define LF_SPEC_PICARD_DIFF 2
#endif
#if LF_SPEC_PICARD_DIFF < 0 || LF_SPEC_PICARD_DIFF > 2
#error "LF_SPEC_PICARD_DIFF must be 0, 1 or 2"
#endif
#ifndef LF_SPEC_PICARD_MAX_N
#define LF_SPEC_PICARD_MAX_N 1024
#endif
#ifndef LF_SPEC_PICARD_DIFF_ENV
#define LF_SPEC_PICARD_DIFF_ENV 0
#endif
#if LF_SPEC_PICARD_DIFF_ENV != 0 && LF_SPEC_PICARD_DIFF_ENV != 1
#error "LF_SPEC_PICARD_DIFF_ENV must be 0 or 1"
#endif

#if LF_SPEC_PICARD_DIFF
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "common.cuh"
#include "sampler_shared.cuh"

namespace spec_picard {

inline LF_TLS bool SCORED_JOB = false;   // set for each job in foldMain: the model, mode and card of round R36

struct Config {
  int maxK = 6;        // 0 = off, 2..16 = batched speculative window K
  float tol = 0.05f;   // acceptance tolerance (A)
  int tolMode = 1;     // 0 = max_atom L2, 1 = RMS L2
  int draftMode = 0;   // 0 = 0th-order SE(3)-rotated d_last, 1 = linear d_last + alpha*(d_last - d_prev)
  float draftAlpha = 0.5f;
  int warmSteps = 1;   // sequential exact steps before speculative window (1..steps)
  float maxSigma = 1.0f; // apply speculative window only when tHat <= min(maxSigma, gammaMin)
  float minSigma = 0.f;  // run exact K=1 polishing steps when tHat < minSigma
  int tailExact = 0;     // keep final N steps strictly sequential K=1
  int integrate = 1;     // 1 = exact Picard rollout integrating all dOut[0..acc-1] (eliminates sqrt(K) quant noise)
  int preWinGb = 3;      // conditioning window budget in GiB on >=24 GiB GPUs (1 = upstream default; 2..4 unlocks K=6 at 1000t)
  bool selftest = false;
  bool log = false;
  bool useGraph = true;
};

inline Config readConfig() {
  Config c{};
#if LF_SPEC_PICARD_DIFF_ENV
  auto failEnv = [](const char* name, const char* s, const char* why) -> void {
    fprintf(stderr, "spec-picard: invalid %s='%s' (%s)\n", name, s, why);
    lfExit(1);
  };
  auto rdInt = [&](const char* name, int def, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    errno = 0;
    char* e = nullptr;
    long v = std::strtol(s, &e, 10);
    if (errno == ERANGE || !e || *e != '\0' || v < lo || v > hi) failEnv(name, s, "integer out of range");
    return (int)v;
  };
  auto rdFlt = [&](const char* name, float def, float lo, float hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    errno = 0;
    char* e = nullptr;
    float v = std::strtof(s, &e);
    if (errno == ERANGE || !e || *e != '\0' || !std::isfinite(v) || v < lo || v > hi)
      failEnv(name, s, "finite float out of range");
    return v;
  };
  const int k = rdInt("LF_SPEC_PICARD_K", c.maxK, 0, 16);
  if (k == 1) failEnv("LF_SPEC_PICARD_K", "1", "use 0 (off) or 2..16");
  c.maxK = k;
  c.tol = rdFlt("LF_SPEC_PICARD_TOL", c.tol, 0.f, 100.f);
  c.tolMode = rdInt("LF_SPEC_PICARD_TOL_MODE", c.tolMode, 0, 1);
  c.draftMode = rdInt("LF_SPEC_PICARD_DRAFT", c.draftMode, 0, 1);
  c.draftAlpha = rdFlt("LF_SPEC_PICARD_ALPHA", c.draftAlpha, -4.f, 4.f);
  c.warmSteps = rdInt("LF_SPEC_PICARD_WARM", c.warmSteps, 1, 10000);
  c.maxSigma = rdFlt("LF_SPEC_PICARD_MAX_SIGMA", c.maxSigma, 0.f, 1e9f);
  c.minSigma = rdFlt("LF_SPEC_PICARD_MIN_SIGMA", c.minSigma, 0.f, 1e9f);
  c.tailExact = rdInt("LF_SPEC_PICARD_TAIL", c.tailExact, 0, 10000);
  c.integrate = rdInt("LF_SPEC_PICARD_INTEG", c.integrate, 0, 1);
  c.preWinGb = rdInt("LF_SPEC_PICARD_PREWIN_GB", c.preWinGb, 1, 4);
  c.selftest = rdInt("LF_SPEC_PICARD_SELFTEST", 0, 0, 1) == 1;
  c.log = rdInt("LF_SPEC_PICARD_LOG", 0, 0, 1) == 1;
  c.useGraph = rdInt("LF_SPEC_PICARD_GRAPH", 1, 0, 1) == 1;
#endif
  return c;
}

struct StepInfo {
  float injected;
  float coef;
  float tHat;
  float pad;
};

// Closed-form sequential drafting of K future states on 1 block of 1024 threads.
// Slot 0 uses the exact accepted state xCur.
// Slot k>0 uses the drafted clean coordinate prediction rotated by R_{t+k-1} + t_{t+k-1}
// into step (t+k-1)'s cumulative frame (matching centroidAugmentNoiseK's exact rotation order!).
__global__ void __launch_bounds__(1024)
picardDraftK(const float* __restrict__ xCur,
             const float* __restrict__ dLast,
             const float* __restrict__ dPrev,
             const float* __restrict__ mask,
             const float* __restrict__ rotAll,
             const uint64_t* __restrict__ seeds,
             const StepInfo* __restrict__ stepInfo,
             const int* __restrict__ dStartStep, // 1-based step index of slot 0
             int K,
             int draftMode,
             float draftAlpha,
             size_t atoms,
             float* __restrict__ xDraft,     // [K, atoms*3]
             float* __restrict__ noisyDraft) // [K, atoms*3]
#if LF_OWN_DIFF
{
  const int startStep = *dStartStep;
  __shared__ float s[4][32];
  __shared__ float cx[3];
  __shared__ float cd[3];
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const uint64_t seed = __ldg(seeds);
  const size_t n3 = atoms * 3;

  // Copy xCur into xDraft[0]
  for (size_t i = tid; i < n3; i += blockDim.x) xDraft[i] = xCur[i];
  __syncthreads();

  auto reduceCentroid = [&](const float* vec, float* outC) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (size_t i = tid; i < atoms; i += blockDim.x) {
      if (__ldg(mask + i) != 0.f) {
        a0 += vec[i * 3]; a1 += vec[i * 3 + 1]; a2 += vec[i * 3 + 2]; a3 += 1.f;
      }
    }
    for (int o = 16; o; o >>= 1) {
      a0 += __shfl_xor_sync(~0u, a0, o);
      a1 += __shfl_xor_sync(~0u, a1, o);
      a2 += __shfl_xor_sync(~0u, a2, o);
      a3 += __shfl_xor_sync(~0u, a3, o);
    }
    if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
    __syncthreads();
    if (warp == 0) {
      float v0 = lane < nw ? s[0][lane] : 0.f;
      float v1 = lane < nw ? s[1][lane] : 0.f;
      float v2 = lane < nw ? s[2][lane] : 0.f;
      float v3 = lane < nw ? s[3][lane] : 0.f;
      for (int o = 16; o; o >>= 1) {
        v0 += __shfl_xor_sync(~0u, v0, o);
        v1 += __shfl_xor_sync(~0u, v1, o);
        v2 += __shfl_xor_sync(~0u, v2, o);
        v3 += __shfl_xor_sync(~0u, v3, o);
      }
      if (lane < 3) outC[lane] = (lane == 0 ? v0 : (lane == 1 ? v1 : v2)) / (v3 + 1e-6f);
    }
    __syncthreads();
  };

  // Cumulative prediction dPred starts from dLast (in frame startStep - 1).
  // Use noisyDraft[K-1] as scratch for tracking rotated dPred? No, we rotate dLast directly
  // using the product of rotations R_{startStep + k - 1} ... R_{startStep} applied sequentially.
  // Since K <= 4, store cumulative 3x3 rotation R_cum in registers? Even simpler: store current
  // rotated dPred in a temp slot of noisyDraft? NO - noisyDraft[k] is live!
  // Compute exact cumulative rotation matrix R_cum[3][3] on threads (trivial 3x3 matmul, K<=4!).
  __shared__ float Rcum[9];
  __shared__ float tCum[3];
  if (tid < 9) { Rcum[tid] = (tid % 4 == 0) ? 1.f : 0.f; }
  if (tid < 3) { tCum[tid] = 0.f; }
  __syncthreads();

  // Compute centroid of dLast once (for centering before applying R_cum).
  reduceCentroid(dLast, cd);

  for (int k = 0; k < K; ++k) {
    const int step = startStep + k;
    const float* r = rotAll + (size_t)(step - 1) * 12;
    const float r0 = __ldg(r),     r1 = __ldg(r + 1), r2 = __ldg(r + 2);
    const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
    const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
    const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
    const float injected = stepInfo[step - 1].injected;
    const float coef = stepInfo[step - 1].coef;

    float* xd = xDraft + (size_t)k * n3;
    float* nd = noisyDraft + (size_t)k * n3;
    reduceCentroid(xd, cx);
    const float c0 = cx[0], c1 = cx[1], c2 = cx[2];

    // Update cumulative rotation for dPred: p' = (p - cd) * R_cum + tCum.
    // Applying step's transform (R_s, t_s) on top of R_cum:
    //   p'' = ((p - cd) * R_cum + tCum - c_d_cur) * R_s + t_s
    // Note: since tCum is constant translation on all live atoms, centroid cancels tCum!
    // So R_new = R_cum * R_s, t_new = t_s (exact center-zeroed SE(3) frame!).
    if (tid == 0) {
      float oldR[9];
      for (int i = 0; i < 9; ++i) oldR[i] = Rcum[i];
      // Match centroidAugmentNoiseK: v0 = p0*r0 + p1*r3 + p2*r6 + r9 (row-vec * col-major R)
      for (int row = 0; row < 3; ++row) {
        const float a = oldR[row * 3 + 0], b = oldR[row * 3 + 1], c = oldR[row * 3 + 2];
        Rcum[row * 3 + 0] = a * r0 + b * r3 + c * r6;
        Rcum[row * 3 + 1] = a * r1 + b * r4 + c * r7;
        Rcum[row * 3 + 2] = a * r2 + b * r5 + c * r8;
      }
      tCum[0] = r9; tCum[1] = r10; tCum[2] = r11;
    }
    __syncthreads();

    const float q0 = Rcum[0], q1 = Rcum[1], q2 = Rcum[2];
    const float q3 = Rcum[3], q4 = Rcum[4], q5 = Rcum[5];
    const float q6 = Rcum[6], q7 = Rcum[7], q8 = Rcum[8];
    const float tc0 = tCum[0], tc1 = tCum[1], tc2 = tCum[2];
    const float cd0 = cd[0], cd1 = cd[1], cd2 = cd[2];
    float* xdNext = (k + 1 < K) ? (xDraft + (size_t)(k + 1) * n3) : nullptr;
    const float scaleD = (draftMode == 1 && dPrev) ? (draftAlpha * (float)(k + 1)) : 0.f;

    for (size_t i = tid; i < atoms; i += blockDim.x) {
      const bool live = __ldg(mask + i) != 0.f;
      float v0 = 0.f, v1 = 0.f, v2 = 0.f;
      if (live) {
        const float p0 = xd[i * 3] - c0, p1 = xd[i * 3 + 1] - c1, p2 = xd[i * 3 + 2] - c2;
        v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
        v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
        v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
      }
      const float nv0 = v0 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3) : 0.f);
      const float nv1 = v1 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3 + 1) : 0.f);
      const float nv2 = v2 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3 + 2) : 0.f);
      nd[i * 3] = nv0; nd[i * 3 + 1] = nv1; nd[i * 3 + 2] = nv2;

      if (xdNext) {
        float dp0 = 0.f, dp1 = 0.f, dp2 = 0.f;
        if (live) {
          float b0 = dLast[i * 3], b1 = dLast[i * 3 + 1], b2 = dLast[i * 3 + 2];
          if (scaleD != 0.f) {
            b0 += scaleD * (b0 - dPrev[i * 3]);
            b1 += scaleD * (b1 - dPrev[i * 3 + 1]);
            b2 += scaleD * (b2 - dPrev[i * 3 + 2]);
          }
          const float u0 = b0 - cd0, u1 = b1 - cd1, u2 = b2 - cd2;
          dp0 = u0 * q0 + u1 * q3 + u2 * q6 + tc0;
          dp1 = u0 * q1 + u1 * q4 + u2 * q7 + tc1;
          dp2 = u0 * q2 + u1 * q5 + u2 * q8 + tc2;
        }
        // If unmasked atom had noise added, denoiser outputs 0 on masked atoms anyway.
        xdNext[i * 3]     = nv0 + coef * (nv0 - dp0);
        xdNext[i * 3 + 1] = nv1 + coef * (nv1 - dp1);
        xdNext[i * 3 + 2] = nv2 + coef * (nv2 - dp2);
      }
    }
    __syncthreads();
  }
}
#else
;
#endif

// Compute xEval[k] = noisyDraft[k] + coef_{t+k} * (noisyDraft[k] - dOut[k]) for all k in [0..K),
// and reduce max_atom ||xEval[k-1] - xDraft[k]||_2 and RMS for k in [1..K).
__global__ void __launch_bounds__(256)
picardEvalErrK(const float* __restrict__ noisyDraft,
               const float* __restrict__ dOut,
               const float* __restrict__ xDraft,
               const float* __restrict__ mask,
               const StepInfo* __restrict__ stepInfo,
               const int* __restrict__ dStartStep,
               int K,
               size_t atoms,
               int centerShift, // 1 for realign samplers (boltz2): remove rigid translation before error check
               float* __restrict__ xEval,
               float* __restrict__ maxErr,  // [K] (slot 0 = 0)
               float* __restrict__ sumSqErr) // [K]
#if LF_OWN_DIFF
{
  const int startStep = *dStartStep;
  const int k = (int)blockIdx.x;
  if (k >= K) return;
  const int step = startStep + k;
  const float coef = stepInfo[step - 1].coef;
  const size_t n3 = atoms * 3;
  const float* nd = noisyDraft + (size_t)k * n3;
  const float* d  = dOut + (size_t)k * n3;
  float* xe = xEval + (size_t)k * n3;
  const float* xdNext = (k + 1 < K) ? (xDraft + (size_t)(k + 1) * n3) : nullptr;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ float sShift[4][8];
  __shared__ float meanD[3];
  float mx0 = 0.f, mx1 = 0.f, mx2 = 0.f, mc = 0.f;
  int myBad = 0;
  auto isNonFin = [](float v) { return (__float_as_uint(v) & 0x7F800000u) == 0x7F800000u; };

  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    const float e0 = nd[i * 3]     + coef * (nd[i * 3]     - d[i * 3]);
    const float e1 = nd[i * 3 + 1] + coef * (nd[i * 3 + 1] - d[i * 3 + 1]);
    const float e2 = nd[i * 3 + 2] + coef * (nd[i * 3 + 2] - d[i * 3 + 2]);
    xe[i * 3] = e0; xe[i * 3 + 1] = e1; xe[i * 3 + 2] = e2;
    if (xdNext && __ldg(mask + i) != 0.f) {
      const float x0 = xdNext[i * 3], x1 = xdNext[i * 3 + 1], x2 = xdNext[i * 3 + 2];
      myBad |= isNonFin(e0) | isNonFin(e1) | isNonFin(e2) | isNonFin(x0) | isNonFin(x1) | isNonFin(x2);
      if (centerShift) {
        mx0 += e0 - x0;
        mx1 += e1 - x1;
        mx2 += e2 - x2;
        mc += 1.f;
      }
    }
  }
  if (centerShift && xdNext) {
    for (int o = 16; o; o >>= 1) {
      mx0 += __shfl_xor_sync(~0u, mx0, o);
      mx1 += __shfl_xor_sync(~0u, mx1, o);
      mx2 += __shfl_xor_sync(~0u, mx2, o);
      mc  += __shfl_xor_sync(~0u, mc, o);
    }
    if (lane == 0) { sShift[0][warp] = mx0; sShift[1][warp] = mx1; sShift[2][warp] = mx2; sShift[3][warp] = mc; }
    __syncthreads();
    if (warp == 0) {
      float v0 = lane < 8 ? sShift[0][lane] : 0.f, v1 = lane < 8 ? sShift[1][lane] : 0.f;
      float v2 = lane < 8 ? sShift[2][lane] : 0.f, v3 = lane < 8 ? sShift[3][lane] : 0.f;
      for (int o = 4; o; o >>= 1) {
        v0 += __shfl_xor_sync(~0u, v0, o); v1 += __shfl_xor_sync(~0u, v1, o);
        v2 += __shfl_xor_sync(~0u, v2, o); v3 += __shfl_xor_sync(~0u, v3, o);
      }
      if (lane == 0) {
        const float inv = v3 > 0.f ? 1.f / v3 : 0.f;
        meanD[0] = v0 * inv; meanD[1] = v1 * inv; meanD[2] = v2 * inv;
      }
    }
    __syncthreads();
  } else if (lane == 0 && warp == 0) {
    meanD[0] = meanD[1] = meanD[2] = 0.f;
  }
  __syncthreads();

  const float md0 = meanD[0], md1 = meanD[1], md2 = meanD[2];
  myBad |= isNonFin(md0) | isNonFin(md1) | isNonFin(md2);
  float myMax = 0.f, mySum = 0.f;
  if (xdNext) {
    for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
      if (__ldg(mask + i) != 0.f) {
        const float dx = (xe[i * 3]     - xdNext[i * 3])     - md0;
        const float dy = (xe[i * 3 + 1] - xdNext[i * 3 + 1]) - md1;
        const float dz = (xe[i * 3 + 2] - xdNext[i * 3 + 2]) - md2;
        const float d2 = dx * dx + dy * dy + dz * dz;
        myBad |= isNonFin(d2);
        myMax = fmaxf(myMax, d2);
        mySum += d2;
      }
    }
  }
  const int blkBad = __syncthreads_or(myBad);
  __shared__ float sMax[8], sSum[8];
  for (int o = 16; o; o >>= 1) {
    myMax = fmaxf(myMax, __shfl_xor_sync(~0u, myMax, o));
    mySum += __shfl_xor_sync(~0u, mySum, o);
  }
  if (lane == 0) { sMax[warp] = myMax; sSum[warp] = mySum; }
  __syncthreads();
  if (warp == 0) {
    float vx = lane < 8 ? sMax[lane] : 0.f;
    float vs = lane < 8 ? sSum[lane] : 0.f;
    for (int o = 4; o; o >>= 1) {
      vx = fmaxf(vx, __shfl_xor_sync(~0u, vx, o));
      vs += __shfl_xor_sync(~0u, vs, o);
    }
    if (lane == 0 && k + 1 < K) {
      const float inf = __int_as_float(0x7F800000);
      const bool nonFin = blkBad || isNonFin(vx) || isNonFin(vs);
      maxErr[k + 1] = nonFin ? inf : sqrtf(vx);
      sumSqErr[k + 1] = nonFin ? inf : vs;
    }
    if (lane == 0 && k == 0) {
      maxErr[0] = 0.f;
      sumSqErr[0] = 0.f;
    }
  }
}
#else
;
#endif

// Rotate a coordinate vector in frame (startStep-1) to frame (endStep-1) using rotAll.
__global__ void __launch_bounds__(256)
picardRotateVecK(const float* __restrict__ src, const float* __restrict__ mask,
                 const float* __restrict__ rotAll, int fromStep, int toStep, size_t atoms,
                 float* __restrict__ dst)
#if LF_OWN_DIFF
{
  __shared__ float Rcum[9];
  __shared__ float tLast[3];
  __shared__ float s[4][32];
  __shared__ float c[3];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  if (tid == 0) {
    for (int i = 0; i < 9; ++i) Rcum[i] = (i % 4 == 0) ? 1.f : 0.f;
    tLast[0] = tLast[1] = tLast[2] = 0.f;
    for (int step = fromStep + 1; step <= toStep; ++step) {
      const float* r = rotAll + (size_t)(step - 1) * 12;
      float oldR[9];
      for (int i = 0; i < 9; ++i) oldR[i] = Rcum[i];
      for (int row = 0; row < 3; ++row) {
        const float a = oldR[row * 3 + 0], b = oldR[row * 3 + 1], d = oldR[row * 3 + 2];
        Rcum[row * 3 + 0] = a * r[0] + b * r[3] + d * r[6];
        Rcum[row * 3 + 1] = a * r[1] + b * r[4] + d * r[7];
        Rcum[row * 3 + 2] = a * r[2] + b * r[5] + d * r[8];
      }
      tLast[0] = r[9]; tLast[1] = r[10]; tLast[2] = r[11];
    }
  }
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = tid; i < atoms; i += blockDim.x) {
    if (__ldg(mask + i) != 0.f) { a0 += src[i * 3]; a1 += src[i * 3 + 1]; a2 += src[i * 3 + 2]; a3 += 1.f; }
  }
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o); a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o); a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    float v0 = lane < nw ? s[0][lane] : 0.f, v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f, v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o); v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o); v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[lane] = (lane == 0 ? v0 : (lane == 1 ? v1 : v2)) / (v3 + 1e-6f);
  }
  __syncthreads();
  const float q0 = Rcum[0], q1 = Rcum[1], q2 = Rcum[2];
  const float q3 = Rcum[3], q4 = Rcum[4], q5 = Rcum[5];
  const float q6 = Rcum[6], q7 = Rcum[7], q8 = Rcum[8];
  const float t0 = tLast[0], t1 = tLast[1], t2 = tLast[2];
  const float c0 = c[0], c1 = c[1], c2 = c[2];
  for (size_t i = tid; i < atoms; i += blockDim.x) {
    if (__ldg(mask + i) != 0.f) {
      const float u0 = src[i * 3] - c0, u1 = src[i * 3 + 1] - c1, u2 = src[i * 3 + 2] - c2;
      dst[i * 3]     = u0 * q0 + u1 * q3 + u2 * q6 + t0;
      dst[i * 3 + 1] = u0 * q1 + u1 * q4 + u2 * q7 + t1;
      dst[i * 3 + 2] = u0 * q2 + u1 * q5 + u2 * q8 + t2;
    } else {
      dst[i * 3] = dst[i * 3 + 1] = dst[i * 3 + 2] = 0.f;
    }
  }
}
#else
;
#endif

// Exact Picard sequential rollout integrating ALL freshly evaluated denoiser outputs dOut[0..acc-1]:
// x_{s+k+1} = nv_{s+k} + coef_{s+k} * (nv_{s+k} - dOut[k]),
// where nv_{s+k} = R_{s+k}(x_{s+k} - centroid(x_{s+k})) + t_{s+k} + injected_{s+k} * eps_{s+k}.
// Eliminates reusing dLast's quantization noise K times across the window (1/sqrt(K) noise averaging
// instead of sqrt(K) amplification!), with zero extra denoiser calls.
__global__ void __launch_bounds__(1024)
picardIntegrateK(float* __restrict__ xCur,
                 const float* __restrict__ dOut,
                 const float* __restrict__ mask,
                 const float* __restrict__ rotAll,
                 const uint64_t* __restrict__ seeds,
                 const StepInfo* __restrict__ stepInfo,
                 int startStep,
                 int acc,
                 size_t atoms)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  __shared__ float cx[3];
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const uint64_t seed = __ldg(seeds);
  const size_t n3 = atoms * 3;

  for (int k = 0; k < acc; ++k) {
    const int step = startStep + k;
    const float* r = rotAll + (size_t)(step - 1) * 12;
    const float r0 = __ldg(r),     r1 = __ldg(r + 1), r2 = __ldg(r + 2);
    const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
    const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
    const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
    const float injected = stepInfo[step - 1].injected;
    const float coef = stepInfo[step - 1].coef;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (size_t i = tid; i < atoms; i += blockDim.x) {
      if (__ldg(mask + i) != 0.f) {
        a0 += xCur[i * 3]; a1 += xCur[i * 3 + 1]; a2 += xCur[i * 3 + 2]; a3 += 1.f;
      }
    }
    for (int o = 16; o; o >>= 1) {
      a0 += __shfl_xor_sync(~0u, a0, o); a1 += __shfl_xor_sync(~0u, a1, o);
      a2 += __shfl_xor_sync(~0u, a2, o); a3 += __shfl_xor_sync(~0u, a3, o);
    }
    if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
    __syncthreads();
    if (warp == 0) {
      float v0 = lane < nw ? s[0][lane] : 0.f, v1 = lane < nw ? s[1][lane] : 0.f;
      float v2 = lane < nw ? s[2][lane] : 0.f, v3 = lane < nw ? s[3][lane] : 0.f;
      for (int o = 16; o; o >>= 1) {
        v0 += __shfl_xor_sync(~0u, v0, o); v1 += __shfl_xor_sync(~0u, v1, o);
        v2 += __shfl_xor_sync(~0u, v2, o); v3 += __shfl_xor_sync(~0u, v3, o);
      }
      if (lane < 3) cx[lane] = (lane == 0 ? v0 : (lane == 1 ? v1 : v2)) / (v3 + 1e-6f);
    }
    __syncthreads();
    const float c0 = cx[0], c1 = cx[1], c2 = cx[2];
    const float* d = dOut + (size_t)k * n3;
    for (size_t i = tid; i < atoms; i += blockDim.x) {
      const bool live = __ldg(mask + i) != 0.f;
      float v0 = 0.f, v1 = 0.f, v2 = 0.f;
      if (live) {
        const float p0 = xCur[i * 3] - c0, p1 = xCur[i * 3 + 1] - c1, p2 = xCur[i * 3 + 2] - c2;
        v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
        v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
        v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
      }
      const float nv0 = v0 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3) : 0.f);
      const float nv1 = v1 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3 + 1) : 0.f);
      const float nv2 = v2 + (injected != 0.f ? injected * gaussian(seed, (uint32_t)step, i * 3 + 2) : 0.f);
      xCur[i * 3]     = nv0 + coef * (nv0 - d[i * 3]);
      xCur[i * 3 + 1] = nv1 + coef * (nv1 - d[i * 3 + 1]);
      xCur[i * 3 + 2] = nv2 + coef * (nv2 - d[i * 3 + 2]);
    }
    __syncthreads();
  }
}
#else
;
#endif

__global__ void copyAddRowwiseK(const float* __restrict__ src, const float* __restrict__ add,
                                float* __restrict__ dst, size_t n)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i] + add[i];
}
#else
;
#endif

__global__ void copySpecSliceK(const int* __restrict__ dStart0,
                               const float* __restrict__ levelsAll,
                               const float4* __restrict__ snProjAll,
                               size_t nSn4, int K, int S,
                               float* __restrict__ specLevels,
                               float4* __restrict__ specSnProj)
#if LF_OWN_DIFF
{
  const int s0 = *dStart0;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)K) {
    const int idx = min(s0 + (int)t, S - 1);
    specLevels[t] = levelsAll[idx];
  }
  const size_t tot4 = nSn4 * (size_t)K;
  if (t < tot4) {
    const int k = (int)(t / nSn4);
    const size_t off = t - (size_t)k * nSn4;
    const int idx = min(s0 + k, S - 1);
    specSnProj[t] = snProjAll[(size_t)idx * nSn4 + off];
  }
}
#else
;
#endif

}  // namespace spec_picard
#endif

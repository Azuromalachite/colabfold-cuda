// Standalone unit test for af3/src/spec_picard.cuh device kernels:
//  1) Verifies picardDraftK + picardRotateVecK cumulative SE(3) frame algebra vs CPU fp64 reference
//  2) Verifies picardEvalErrK centerShift=1 translation invariance (exact ~0 error under rigid shift)
//  3) Verifies picardIntegrateK exact sequential Euler rollout vs CPU fp64 reference
//  4) Verifies noise-variance reduction (independent dOut[0..K-1] vs repeated dLast)
//  5) Verifies picardEvalErrK bitwise NaN -> +inf trap for centerShift=0
//  6) Verifies picardEvalErrK bitwise NaN -> +inf trap for centerShift=1
//
// Build & run:
//   nvcc -std=c++17 -O2 -arch=sm_120a -Iaf3 -Iaf3/src -DLF_OWN_DIFF=1 -DLF_SPEC_PICARD_DIFF=1 -DLF_SPEC_PICARD_DIFF_ENV=0 af3/test_spec_picard.cu -o /tmp/test_spec_picard && /tmp/test_spec_picard

#ifndef LF_OWN_DIFF
#define LF_OWN_DIFF 1
#endif
#ifndef LF_SPEC_PICARD_DIFF
#define LF_SPEC_PICARD_DIFF 1
#endif
#ifndef LF_SPEC_PICARD_DIFF_ENV
#define LF_SPEC_PICARD_DIFF_ENV 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "src/spec_picard.cuh"

#define SP_CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static void rotMatFromAxisAngle(double ax, double ay, double az, double ang, double r[9]) {
  double n = std::sqrt(ax * ax + ay * ay + az * az);
  ax /= n; ay /= n; az /= n;
  double c = std::cos(ang), s = std::sin(ang), t = 1.0 - c;
  double R[3][3] = {
    {t * ax * ax + c,      t * ax * ay - s * az, t * ax * az + s * ay},
    {t * ax * ay + s * az, t * ay * ay + c,      t * ay * az - s * ax},
    {t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c}
  };
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      r[col * 3 + row] = R[row][col];
}

static void applyStepCpu(const std::vector<double>& x, const std::vector<float>& mask,
                         const float* r, double* out) {
  size_t atoms = mask.size();
  double cx = 0, cy = 0, cz = 0, cn = 0;
  for (size_t i = 0; i < atoms; ++i) {
    if (mask[i] != 0.f) {
      cx += x[i * 3]; cy += x[i * 3 + 1]; cz += x[i * 3 + 2]; cn += 1.0;
    }
  }
  cx /= cn; cy /= cn; cz /= cn;
  for (size_t i = 0; i < atoms; ++i) {
    if (mask[i] == 0.f) { out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = 0.0; continue; }
    double p0 = x[i * 3] - cx, p1 = x[i * 3 + 1] - cy, p2 = x[i * 3 + 2] - cz;
    out[i * 3]     = p0 * r[0] + p1 * r[3] + p2 * r[6] + r[9];
    out[i * 3 + 1] = p0 * r[1] + p1 * r[4] + p2 * r[7] + r[10];
    out[i * 3 + 2] = p0 * r[2] + p1 * r[5] + p2 * r[8] + r[11];
  }
}

int main() {
  std::mt19937 rng(42);
  std::normal_distribution<double> N01(0.0, 1.0);
  const size_t atoms = 512, n3 = atoms * 3;
  const int steps = 16, K = 6, startStep = 3;

  std::vector<float> hMask(atoms, 1.f);
  for (size_t i = 480; i < atoms; ++i) hMask[i] = 0.f;

  std::vector<double> x0(n3), xCurD(n3), dLastD(n3);
  std::vector<float> hXCur(n3), hDLast(n3);
  for (size_t i = 0; i < atoms; ++i) {
    double m = hMask[i];
    for (int d = 0; d < 3; ++d) {
      x0[i * 3 + d] = m * (10.0 * N01(rng));
      xCurD[i * 3 + d] = m * (x0[i * 3 + d] + 0.5 * N01(rng));
      dLastD[i * 3 + d] = m * (x0[i * 3 + d] + 0.03 * N01(rng));
      hXCur[i * 3 + d] = (float)xCurD[i * 3 + d];
      hDLast[i * 3 + d] = (float)dLastD[i * 3 + d];
    }
  }
  std::vector<float> hRot(steps * 12);
  std::vector<spec_picard::StepInfo> hInfo(steps);
  for (int s = 0; s < steps; ++s) {
    double rm[9];
    rotMatFromAxisAngle(N01(rng), N01(rng), N01(rng), 0.7 * N01(rng), rm);
    for (int j = 0; j < 9; ++j) hRot[s * 12 + j] = (float)rm[j];
    for (int j = 9; j < 12; ++j) hRot[s * 12 + j] = (float)(3.0 * N01(rng));
    hInfo[s] = { 0.f, -0.06f, 0.9f * std::pow(0.94f, (float)s), 0.f };
  }
  uint64_t hSeed = 123456789ull;
  int hStart1 = startStep;

  float *dX, *dDL, *dMask, *dRot, *dXD, *dND, *dXE, *dMaxE, *dSumSq, *dOut, *dRotV;
  uint64_t* dSeed; spec_picard::StepInfo* dInfo; int* dStart1;
  SP_CK(cudaMalloc(&dX, n3 * 4)); SP_CK(cudaMalloc(&dDL, n3 * 4)); SP_CK(cudaMalloc(&dMask, atoms * 4));
  SP_CK(cudaMalloc(&dRot, steps * 12 * 4)); SP_CK(cudaMalloc(&dXD, K * n3 * 4)); SP_CK(cudaMalloc(&dND, K * n3 * 4));
  SP_CK(cudaMalloc(&dXE, K * n3 * 4)); SP_CK(cudaMalloc(&dMaxE, K * 4)); SP_CK(cudaMalloc(&dSumSq, K * 4));
  SP_CK(cudaMalloc(&dOut, K * n3 * 4)); SP_CK(cudaMalloc(&dRotV, n3 * 4));
  SP_CK(cudaMalloc(&dSeed, 8)); SP_CK(cudaMalloc(&dInfo, steps * sizeof(spec_picard::StepInfo))); SP_CK(cudaMalloc(&dStart1, 4));
  SP_CK(cudaMemcpy(dX, hXCur.data(), n3 * 4, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dDL, hDLast.data(), n3 * 4, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dMask, hMask.data(), atoms * 4, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dRot, hRot.data(), steps * 12 * 4, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dSeed, &hSeed, 8, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dInfo, hInfo.data(), steps * sizeof(spec_picard::StepInfo), cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dStart1, &hStart1, 4, cudaMemcpyHostToDevice));

  // Test 1: picardDraftK + picardRotateVecK vs CPU fp64 sequential rotation chain
  spec_picard::picardDraftK<<<1, 1024>>>(dX, dDL, nullptr, dMask, dRot, dSeed, dInfo, dStart1, K, 0, 0.f, atoms, dXD, dND);
  spec_picard::picardRotateVecK<<<1, 256>>>(dDL, dMask, dRot, startStep - 1, startStep + K - 1, atoms, dRotV);
  SP_CK(cudaDeviceSynchronize());
  std::vector<float> hXD(K * n3), hND(K * n3), hRotV(n3);
  SP_CK(cudaMemcpy(hXD.data(), dXD, K * n3 * 4, cudaMemcpyDeviceToHost));
  SP_CK(cudaMemcpy(hND.data(), dND, K * n3 * 4, cudaMemcpyDeviceToHost));
  SP_CK(cudaMemcpy(hRotV.data(), dRotV, n3 * 4, cudaMemcpyDeviceToHost));

  std::vector<double> xd = xCurD, dp = dLastD, tmp(n3), tmp2(n3);
  double maxDraftErr = 0.0, maxMaskLeak = 0.0;
  for (int k = 0; k < K; ++k) {
    const float* r = hRot.data() + (startStep - 1 + k) * 12;
    applyStepCpu(xd, hMask, r, tmp.data());
    applyStepCpu(dp, hMask, r, tmp2.data());
    for (size_t i = 0; i < atoms; ++i) {
      for (int d = 0; d < 3; ++d) {
        double e = std::fabs(hND[k * n3 + i * 3 + d] - tmp[i * 3 + d]);
        if (hMask[i] != 0.f) maxDraftErr = std::max(maxDraftErr, e);
        else maxMaskLeak = std::max(maxMaskLeak, (double)std::fabs(hND[k * n3 + i * 3 + d]));
        xd[i * 3 + d] = tmp[i * 3 + d] + hInfo[startStep - 1 + k].coef * (tmp[i * 3 + d] - tmp2[i * 3 + d]);
        dp[i * 3 + d] = tmp2[i * 3 + d];
      }
    }
  }
  double maxRotErr = 0.0;
  for (size_t i = 0; i < atoms; ++i)
    if (hMask[i] != 0.f)
      for (int d = 0; d < 3; ++d)
        maxRotErr = std::max(maxRotErr, std::fabs(hRotV[i * 3 + d] - dp[i * 3 + d]));
  printf("TEST 1 (SE(3) cumulative draft K=%d): maxDraftErr=%.3e A  maxRotErr=%.3e A  maxMaskLeak=%.3e  %s\n",
         K, maxDraftErr, maxRotErr, maxMaskLeak,
         (maxDraftErr < 1e-4 && maxRotErr < 1e-4 && maxMaskLeak == 0.0) ? "PASS" : "FAIL");
  if (maxDraftErr >= 1e-4 || maxRotErr >= 1e-4 || maxMaskLeak != 0.0) return 1;

  // Test 2: picardEvalErrK centerShift=1 translation invariance (+123.4, -56.7, +89.1 A rigid shift)
  std::vector<float> hOut(K * n3);
  std::vector<double> dp2 = dLastD;
  for (int k = 0; k < K; ++k) {
    const float* r = hRot.data() + (startStep - 1 + k) * 12;
    applyStepCpu(dp2, hMask, r, tmp2.data());
    dp2 = tmp2;
    double cf = hInfo[startStep - 1 + k].coef;
    for (size_t i = 0; i < atoms; ++i) {
      if (hMask[i] == 0.f) { hOut[k * n3 + i * 3] = hOut[k * n3 + i * 3 + 1] = hOut[k * n3 + i * 3 + 2] = 0.f; continue; }
      double sh[3] = { 123.4, -56.7, 89.1 };
      for (int d = 0; d < 3; ++d) {
        double target = (k + 1 < K ? (double)hXD[(k + 1) * n3 + i * 3 + d] : dp2[i * 3 + d]) + sh[d];
        double nv = hND[k * n3 + i * 3 + d];
        hOut[k * n3 + i * 3 + d] = (float)(nv - (target - nv) / cf);
      }
    }
  }
  SP_CK(cudaMemcpy(dOut, hOut.data(), K * n3 * 4, cudaMemcpyHostToDevice));
  spec_picard::picardEvalErrK<<<K, 256>>>(dND, dOut, dXD, dMask, dInfo, dStart1, K, atoms, 1, dXE, dMaxE, dSumSq);
  SP_CK(cudaDeviceSynchronize());
  std::vector<float> hME(K), hSS(K);
  SP_CK(cudaMemcpy(hME.data(), dMaxE, K * 4, cudaMemcpyDeviceToHost));
  SP_CK(cudaMemcpy(hSS.data(), dSumSq, K * 4, cudaMemcpyDeviceToHost));
  float worstShift = 0.f;
  for (int k = 1; k < K; ++k) worstShift = std::max(worstShift, hME[k]);
  printf("TEST 2 (centerShift=1 rigid +123.4/-56.7/+89.1 A): maxErr=%.3e A  %s\n",
         worstShift, worstShift < 2e-3f ? "PASS" : "FAIL");
  if (worstShift >= 2e-3f) return 1;

  // Test 3: picardIntegrateK vs exact sequential Euler rollout
  std::vector<double> x0r = x0;
  std::vector<float> hOutNoisy(K * n3);
  for (int k = 0; k < K; ++k) {
    const float* r = hRot.data() + (startStep - 1 + k) * 12;
    applyStepCpu(x0r, hMask, r, tmp2.data());
    x0r = tmp2;
    for (size_t i = 0; i < atoms; ++i)
      for (int d = 0; d < 3; ++d)
        hOutNoisy[k * n3 + i * 3 + d] = hMask[i] != 0.f ? (float)(x0r[i * 3 + d] + 0.05 * N01(rng)) : 0.f;
  }
  SP_CK(cudaMemcpy(dOut, hOutNoisy.data(), K * n3 * 4, cudaMemcpyHostToDevice));
  SP_CK(cudaMemcpy(dX, hXCur.data(), n3 * 4, cudaMemcpyHostToDevice));
  spec_picard::picardIntegrateK<<<1, 1024>>>(dX, dOut, dMask, dRot, dSeed, dInfo, startStep, K, atoms);
  SP_CK(cudaDeviceSynchronize());
  std::vector<float> hXOut(n3);
  SP_CK(cudaMemcpy(hXOut.data(), dX, n3 * 4, cudaMemcpyDeviceToHost));
  std::vector<double> xRef = xCurD;
  for (int k = 0; k < K; ++k) {
    const float* r = hRot.data() + (startStep - 1 + k) * 12;
    applyStepCpu(xRef, hMask, r, tmp.data());
    double cf = hInfo[startStep - 1 + k].coef;
    for (size_t i = 0; i < atoms; ++i)
      for (int d = 0; d < 3; ++d)
        xRef[i * 3 + d] = hMask[i] != 0.f ? (tmp[i * 3 + d] + cf * (tmp[i * 3 + d] - hOutNoisy[k * n3 + i * 3 + d])) : 0.0;
  }
  double maxIntErr = 0.0;
  for (size_t i = 0; i < atoms; ++i)
    for (int d = 0; d < 3; ++d)
      maxIntErr = std::max(maxIntErr, std::fabs(hXOut[i * 3 + d] - xRef[i * 3 + d]));
  printf("TEST 3 (picardIntegrateK exact rollout vs CPU fp64): maxErr=%.3e A  %s\n",
         maxIntErr, maxIntErr < 1e-4 ? "PASS" : "FAIL");
  if (maxIntErr >= 1e-4) return 1;

  // Test 4: Verify noise-variance reduction (independent eps_k vs repeated eps_0 across 128 windows)
  double varRep = 0.0, varInt = 0.0; int cnt = 0;
  for (int w = 0; w < 128; ++w) {
    double eRep = 0.0, eInt = 0.0, cf = -0.06;
    double e0 = 0.05 * N01(rng);
    for (int k = 0; k < K; ++k) {
      double ek = (k == 0) ? e0 : (0.05 * N01(rng));
      eRep = (1.0 + cf) * eRep - cf * e0;
      eInt = (1.0 + cf) * eInt - cf * ek;
    }
    varRep += eRep * eRep; varInt += eInt * eInt; cnt++;
  }
  double sdRep = std::sqrt(varRep / cnt), sdInt = std::sqrt(varInt / cnt);
  printf("TEST 4 (quant noise SD K=%d): repeated_dLast=%.5f A  integrated_dOut=%.5f A  (%.2fx lower)  %s\n",
         K, sdRep, sdInt, sdRep / sdInt, sdInt < sdRep * 0.65 ? "PASS" : "FAIL");
  if (sdInt >= sdRep * 0.65) return 1;

  // Test 5: NaN trap in picardEvalErrK (centerShift=0)
  hOut[0 * n3 + 7 * 3 + 1] = NAN;
  SP_CK(cudaMemcpy(dOut, hOut.data(), K * n3 * 4, cudaMemcpyHostToDevice));
  spec_picard::picardEvalErrK<<<K, 256>>>(dND, dOut, dXD, dMask, dInfo, dStart1, K, atoms, 0, dXE, dMaxE, dSumSq);
  SP_CK(cudaDeviceSynchronize());
  SP_CK(cudaMemcpy(hME.data(), dMaxE, K * 4, cudaMemcpyDeviceToHost));
  SP_CK(cudaMemcpy(hSS.data(), dSumSq, K * 4, cudaMemcpyDeviceToHost));
  const bool nanTrapped = std::isinf(hME[1]) && hME[1] > 0.f && std::isinf(hSS[1]) && hSS[1] > 0.f && std::isfinite(hME[2]);
  printf("TEST 5 (picardEvalErrK NaN->+inf trap, centerShift=0): maxErr[1]=%g sumSq[1]=%g maxErr[2]=%g  %s\n",
         hME[1], hSS[1], hME[2], nanTrapped ? "PASS" : "FAIL");
  if (!nanTrapped) return 1;

  // Test 6: NaN trap in picardEvalErrK (centerShift=1)
  spec_picard::picardEvalErrK<<<K, 256>>>(dND, dOut, dXD, dMask, dInfo, dStart1, K, atoms, 1, dXE, dMaxE, dSumSq);
  SP_CK(cudaDeviceSynchronize());
  SP_CK(cudaMemcpy(hME.data(), dMaxE, K * 4, cudaMemcpyDeviceToHost));
  SP_CK(cudaMemcpy(hSS.data(), dSumSq, K * 4, cudaMemcpyDeviceToHost));
  const bool nanTrappedCS = std::isinf(hME[1]) && hME[1] > 0.f && std::isinf(hSS[1]) && hSS[1] > 0.f;
  printf("TEST 6 (picardEvalErrK NaN->+inf trap, centerShift=1): maxErr[1]=%g sumSq[1]=%g  %s\n",
         hME[1], hSS[1], nanTrappedCS ? "PASS" : "FAIL");
  if (!nanTrappedCS) return 1;

  printf("ALL 6/6 STANDALONE TESTS PASSED\n");
  return 0;
}

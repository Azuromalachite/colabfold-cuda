// fg2r64l2_boundary_test.cu - standalone forced-positive & negative boundary probe for
// fg2r64l2::fg2r64E8hK (E4M3 pre-saturation h2Over448 guard, PR #2210).
//
// Build & run on sm_120a (RTX PRO 6000 / RTX 50xx) or sm_121a (DGX Spark):
//   nvcc -O3 -std=c++17 -arch=sm_120a -DLF_FG2R64_L2_SM12=1 \
//     dev/probes/fg2r64l2_boundary_test.cu af3/src/fg2r64l2_tu.cu \
//     -o fg2r64l2_boundary_test && ./fg2r64l2_boundary_test
//
// On non-sm_120/sm_121 cards or binaries compiled without sm_120/sm_121 device code,
// prints a visible SKIP line and exits 0.
//
// What this proves:
//   - Odd row count (rows = 3, RR = 2 -> CTA b=1 has live rg=0 rl=2, clamped non-live rg=1)
//   - Partial final Q and K/V tiles (n = 150 = 128 + 22 = 4*32 + 22)
//   - Exact +/-448.0h (0x5F00/0xDF00) -> +/-448.25h (0x5F01/0xDF01) -> +/-448.0h transitions
//     on the final live K, V, and post-bias scaled Q row (r=2, p=149, h=3, d=63)
//   - Non-unit scales in the low half of the final Q pair (d=62)
//   - Both direct replay and CUDA-graph capture + replay, plus both launchBf16 and launchHalf
//   - Every case keeps max|out| < 100 << 8192 so the |o|>8192 output guard cannot explain pvOvf
//   - Exhaustive 65,536-pattern bitwise verification of (u & 0x7FFF) + 0x20FF (including Inf/NaN)
//     lives in dev/probes/check_half_saturation_guard.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifndef LF_FG2R64_L2_SM12
#define LF_FG2R64_L2_SM12 1
#endif
#include "../../af3/src/fg2r64l2.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
  exit(1); \
} } while (0)

static half bitsToHalf(uint16_t b) {
  __half_raw r;
  r.x = b;
  return half(r);
}

int main() {
  int nDev = 0;
  cudaError_t devErr = cudaGetDeviceCount(&nDev);
  if (devErr != cudaSuccess || nDev <= 0) {
    printf("SKIP: no CUDA device available (%s)\n", cudaGetErrorString(devErr));
    return 0;
  }

  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp pr{};
  CK(cudaGetDeviceProperties(&pr, dev));
  printf("%s, sm_%d%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
  if (!(pr.major == 12 && (pr.minor == 0 || pr.minor == 1))) {
    printf("SKIP: fg2r64l2 requires sm_120 or sm_121 (found sm_%d%d)\n", pr.major, pr.minor);
    return 0;
  }
  if (!fg2r64l2::ready()) {
    printf("SKIP: fg2r64l2::ready() returned false (binary lacks sm_120/sm_121 codegen or SMEM config failed)\n");
    return 0;
  }

  constexpr int rows = 3;         // odd row count (final live row r = 2)
  constexpr int n = 150;          // partial final Q tile (128+22) and K/V tile (4*32+22)
  constexpr int heads = 4;
  constexpr int D = 64;
  constexpr int Wd = heads * D;   // 256
  constexpr size_t posStride = 4 * Wd;          // Q, K, V, G packed per position
  constexpr size_t rowStride = (size_t)n * posStride;
  constexpr int biasStride = 152;               // 8-aligned >= n
  constexpr size_t outPosStride = Wd;
  constexpr size_t outRowStride = (size_t)n * outPosStride;
  constexpr int sw = 0;

  constexpr size_t qkvgElems = (size_t)rows * rowStride;
  constexpr size_t biasElems = (size_t)heads * n * biasStride;
  constexpr size_t outElems  = (size_t)rows * outRowStride;

  std::vector<half> hQkvg(qkvgElems, __float2half(0.01f));
  std::vector<half> hBias(biasElems, __float2half(0.0f));
  std::vector<float> hQBias(Wd, 0.0f);
  std::vector<__nv_bfloat16> hOutBf16(outElems);
  std::vector<half> hOutHalf(outElems);

  // Set G = 0.0 (sigmoid = 0.5) so outputs remain bounded and small.
  for (int r = 0; r < rows; ++r)
    for (int p = 0; p < n; ++p)
      for (int c = 0; c < Wd; ++c)
        hQkvg[(size_t)r * rowStride + (size_t)p * posStride + 3 * Wd + c] = __float2half(0.0f);

  half *dQkvg = nullptr, *dBias = nullptr, *dOutHalf = nullptr;
  float *dQBias = nullptr;
  __nv_bfloat16 *dOutBf16 = nullptr;
  unsigned *dPvOvf = nullptr;
  CK(cudaMalloc(&dQkvg, qkvgElems * sizeof(half)));
  CK(cudaMalloc(&dBias, biasElems * sizeof(half)));
  CK(cudaMalloc(&dQBias, Wd * sizeof(float)));
  CK(cudaMalloc(&dOutBf16, outElems * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&dOutHalf, outElems * sizeof(half)));
  CK(cudaMalloc(&dPvOvf, sizeof(unsigned)));

  CK(cudaMemcpy(dQkvg, hQkvg.data(), qkvgElems * sizeof(half), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dBias, hBias.data(), biasElems * sizeof(half), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQBias, hQBias.data(), Wd * sizeof(float), cudaMemcpyHostToDevice));

  auto maxAbsOutBf16 = [&]() -> float {
    CK(cudaMemcpy(hOutBf16.data(), dOutBf16, outElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    float mx = 0.0f;
    for (size_t i = 0; i < outElems; ++i) {
      float v = __bfloat162float(hOutBf16[i]);
      if (!std::isfinite(v)) return INFINITY;
      mx = std::max(mx, std::fabs(v));
    }
    return mx;
  };

  auto maxAbsOutHalf = [&]() -> float {
    CK(cudaMemcpy(hOutHalf.data(), dOutHalf, outElems * sizeof(half), cudaMemcpyDeviceToHost));
    float mx = 0.0f;
    for (size_t i = 0; i < outElems; ++i) {
      float v = __half2float(hOutHalf[i]);
      if (!std::isfinite(v)) return INFINITY;
      mx = std::max(mx, std::fabs(v));
    }
    return mx;
  };

  auto runDirectBf16 = [&](float scale, const float* qBiasPtr, unsigned& ovf, float& mxOut) {
    unsigned zero = 0u;
    CK(cudaMemcpy(dPvOvf, &zero, sizeof(unsigned), cudaMemcpyHostToDevice));
    fg2r64l2::launchBf16(true, dQkvg, dBias, biasStride, dOutBf16, n, heads, scale, qBiasPtr,
                         rows, rowStride, posStride, outRowStride, outPosStride, sw, dPvOvf, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&ovf, dPvOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    mxOut = maxAbsOutBf16();
  };

  auto runDirectHalf = [&](float scale, const float* qBiasPtr, unsigned& ovf, float& mxOut) {
    unsigned zero = 0u;
    CK(cudaMemcpy(dPvOvf, &zero, sizeof(unsigned), cudaMemcpyHostToDevice));
    fg2r64l2::launchHalf(true, dQkvg, dBias, biasStride, dOutHalf, n, heads, scale, qBiasPtr,
                         rows, rowStride, posStride, outRowStride, outPosStride, sw, dPvOvf, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&ovf, dPvOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    mxOut = maxAbsOutHalf();
  };

  auto poke = [&](size_t idx, uint16_t bits) {
    half h = bitsToHalf(bits);
    CK(cudaMemcpy(dQkvg + idx, &h, sizeof(half), cudaMemcpyHostToDevice));
  };

  const int rLast = rows - 1;      // 2 (odd row count, final live row)
  const int pLast = n - 1;         // 149 (partial final tile, final live position)
  const int hLast = heads - 1;     // 3
  const int dLast = D - 1;         // 63
  const size_t qIdx = (size_t)rLast * rowStride + (size_t)pLast * posStride + 0 * Wd + hLast * D + dLast;
  const size_t kIdx = (size_t)rLast * rowStride + (size_t)pLast * posStride + 1 * Wd + hLast * D + dLast;
  const size_t vIdx = (size_t)rLast * rowStride + (size_t)pLast * posStride + 2 * Wd + hLast * D + dLast;

  constexpr uint16_t H_POS_448    = 0x5F00; // +448.0h
  constexpr uint16_t H_POS_448_25 = 0x5F01; // +448.25h
  constexpr uint16_t H_POS_447_75 = 0x5EFF; // +447.75h
  constexpr uint16_t H_NEG_448    = 0xDF00; // -448.0h
  constexpr uint16_t H_NEG_448_25 = 0xDF01; // -448.25h
  constexpr uint16_t H_NEG_447_75 = 0xDEFF; // -447.75h
  constexpr uint16_t H_SMALL      = 0x211F; // ~0.01h
  const float defaultScale = 0.125f;

  int passed = 0, failed = 0;
  auto check = [&](const char* label, unsigned ovf, unsigned expOvf, float mxOut) {
    bool ok = (ovf == expOvf) && std::isfinite(mxOut) && (mxOut < 100.0f);
    printf("%-50s pvOvf=%u (exp %u)  max|out|=%.4f  [%s]\n",
           label, ovf, expOvf, mxOut, ok ? "PASS" : "FAIL");
    if (ok) ++passed; else ++failed;
  };

  unsigned ovf = 0;
  float mx = 0.0f;

  // 1. Final live K row (r=2, j=149, h=3, d=63): +/-448.0 -> +/-448.25 -> +/-448.0 + replay
  poke(kIdx, H_POS_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=+448.0  (control)",  ovf, 0, mx);
  poke(kIdx, H_POS_448_25); runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=+448.25 (positive)", ovf, 1, mx);
  poke(kIdx, H_POS_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=+448.0  (reset)",    ovf, 0, mx);
  poke(kIdx, H_NEG_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=-448.0  (control)",  ovf, 0, mx);
  poke(kIdx, H_NEG_448_25); runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=-448.25 (positive)", ovf, 1, mx);
  poke(kIdx, H_NEG_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("K[r=2,j=149,h=3,d=63]=-448.0  (reset)",    ovf, 0, mx);
  poke(kIdx, H_SMALL);

  // 2. Final live V row (r=2, j=149, h=3, d=63): +/-448.0 -> +/-448.25 -> +/-448.0
  poke(vIdx, H_POS_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=+448.0  (control)",  ovf, 0, mx);
  poke(vIdx, H_POS_448_25); runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=+448.25 (positive)", ovf, 1, mx);
  poke(vIdx, H_POS_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=+448.0  (reset)",    ovf, 0, mx);
  poke(vIdx, H_NEG_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=-448.0  (control)",  ovf, 0, mx);
  poke(vIdx, H_NEG_448_25); runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=-448.25 (positive)", ovf, 1, mx);
  poke(vIdx, H_NEG_448);    runDirectBf16(defaultScale, nullptr, ovf, mx); check("V[r=2,j=149,h=3,d=63]=-448.0  (reset)",    ovf, 0, mx);

  // 3. CUDA-graph capture & replay across V and K transitions
  cudaStream_t capStream = nullptr;
  CK(cudaStreamCreate(&capStream));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CK(cudaStreamBeginCapture(capStream, cudaStreamCaptureModeGlobal));
  fg2r64l2::launchBf16(true, dQkvg, dBias, biasStride, dOutBf16, n, heads, defaultScale, nullptr,
                       rows, rowStride, posStride, outRowStride, outPosStride, sw, dPvOvf, capStream);
  CK(cudaStreamEndCapture(capStream, &graph));
  CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  auto runGraph = [&](unsigned& gOvf, float& gMx) {
    unsigned zero = 0u;
    CK(cudaMemcpy(dPvOvf, &zero, sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, capStream));
    CK(cudaStreamSynchronize(capStream));
    CK(cudaMemcpy(&gOvf, dPvOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    gMx = maxAbsOutBf16();
  };

  poke(vIdx, H_POS_448);    runGraph(ovf, mx); check("Graph V[r=2,j=149]=+448.0  (replay ctrl)", ovf, 0, mx);
  poke(vIdx, H_POS_448_25); runGraph(ovf, mx); check("Graph V[r=2,j=149]=+448.25 (replay pos)",  ovf, 1, mx);
  poke(vIdx, H_POS_448);    runGraph(ovf, mx); check("Graph V[r=2,j=149]=+448.0  (replay rst)",  ovf, 0, mx);
  poke(vIdx, H_SMALL);
  poke(kIdx, H_POS_448_25); runGraph(ovf, mx); check("Graph K[r=2,j=149]=+448.25 (replay pos)",  ovf, 1, mx);
  poke(kIdx, H_POS_448);    runGraph(ovf, mx); check("Graph K[r=2,j=149]=+448.0  (replay rst)",  ovf, 0, mx);
  poke(kIdx, H_SMALL);

  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  CK(cudaStreamDestroy(capStream));

  // 4. Final live Q row (post-bias scaled half, qScale = scale*LOG2E = 1.0, qBias = +/-0.25)
  const float qUnityScale = 1.0f / 1.4426950408889634f;
  hQBias[hLast * D + dLast] = 0.25f;
  CK(cudaMemcpy(dQBias, hQBias.data(), Wd * sizeof(float), cudaMemcpyHostToDevice));
  poke(qIdx, H_POS_447_75); runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=+448.0  (control)",  ovf, 0, mx);
  poke(qIdx, H_POS_448);    runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=+448.25 (positive)", ovf, 1, mx);
  poke(qIdx, H_POS_447_75); runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=+448.0  (reset)",    ovf, 0, mx);

  hQBias[hLast * D + dLast] = -0.25f;
  CK(cudaMemcpy(dQBias, hQBias.data(), Wd * sizeof(float), cudaMemcpyHostToDevice));
  poke(qIdx, H_NEG_447_75); runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=-448.0  (control)",  ovf, 0, mx);
  poke(qIdx, H_NEG_448);    runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=-448.25 (positive)", ovf, 1, mx);
  poke(qIdx, H_NEG_447_75); runDirectBf16(qUnityScale, dQBias, ovf, mx); check("Q_postbias[r=2,i=149]=-448.0  (reset)",    ovf, 0, mx);
  poke(qIdx, H_SMALL);

  // 5. Change only the scale for the low half of the final Q pair.
  // An input-only check misses 224.125 x 2 and misreports 448.25 x 0.5.
  const size_t qLow = qIdx - 1;
  poke(qLow, 0x5B01);  // 224.125h
  runDirectBf16(qUnityScale, nullptr, ovf, mx);        check("Q[d=62]=224.125 x 1 (control)", ovf, 0, mx);
  runDirectBf16(2.0f * qUnityScale, nullptr, ovf, mx); check("Q[d=62]=224.125 x 2 (scaled above)", ovf, 1, mx);
  poke(qLow, H_POS_448_25);
  runDirectBf16(0.5f * qUnityScale, nullptr, ovf, mx); check("Q[d=62]=448.25 x 0.5 (scaled below)", ovf, 0, mx);
  poke(qLow, H_SMALL);

  // 6. launchHalf (OT=half) sanity check on final live K
  poke(kIdx, H_POS_448);    runDirectHalf(defaultScale, nullptr, ovf, mx); check("Half K[r=2,j=149,h=3,d=63]=+448.0  (ctrl)", ovf, 0, mx);
  poke(kIdx, H_POS_448_25); runDirectHalf(defaultScale, nullptr, ovf, mx); check("Half K[r=2,j=149,h=3,d=63]=+448.25 (pos)",  ovf, 1, mx);
  poke(kIdx, H_POS_448);    runDirectHalf(defaultScale, nullptr, ovf, mx); check("Half K[r=2,j=149,h=3,d=63]=+448.0  (rst)",  ovf, 0, mx);
  poke(kIdx, H_SMALL);

  printf("\nSUMMARY: rows=%d n=%d heads=%d passed=%d failed=%d -> %s\n",
         rows, n, heads, passed, failed, failed == 0 ? "ALL PASS" : "FAILED");

  CK(cudaFree(dQkvg));
  CK(cudaFree(dBias));
  CK(cudaFree(dQBias));
  CK(cudaFree(dOutBf16));
  CK(cudaFree(dOutHalf));
  CK(cudaFree(dPvOvf));
  return failed == 0 ? 0 : 1;
}

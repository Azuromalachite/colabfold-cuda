// kb_trans8.cu - ESMFold2's transition on the FP8 tensor cores, alone, on a fold's shapes with random operands:
// the widening kernel of the two-kernel form (its second product is the library's), the fused v1 (f32 accumulators, one
// block an SM) and the fused v2 (f16 accumulators). us a call, and v2's largest difference from v1.
#include "common.cuh"
#include "fusedtriangle.cuh"
#include "transf8.cuh"
#include <random>
#ifndef GW
#define GW 6
#define GXR 48
#define GMB 2
#endif
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 261, calls = argc > 2 ? atoi(argv[2]) : 50, C = 256, I = 1024;
  using B16 = __nv_bfloat16; using F8 = __nv_fp8_e4m3;
  const size_t P = (size_t)n * n;
  std::mt19937 rng(1);
  std::vector<B16> ph(P * C); for (auto& v : ph) v = __float2bfloat16(((int)(rng() % 2001) - 1000) / 250.f);
  B16 *pair0, *pair; CK(cudaMalloc(&pair0, ph.size() * 2)); CK(cudaMalloc(&pair, ph.size() * 2));
  CK(cudaMemcpy(pair0, ph.data(), ph.size() * 2, cudaMemcpyHostToDevice));
  std::vector<float> one(C, 1.f), zero(C, 0.f); float *sc, *of;
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
  CK(cudaMemcpy(sc, one.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, zero.data(), C * 4, cudaMemcpyHostToDevice));
  auto e8 = [&](size_t count, float amp) {       // e4m3 of uniform values in [-amp, amp]
    std::vector<F8> h(count); for (auto& v : h) v = F8(((int)(rng() % 2001) - 1000) * amp / 1000.f);
    F8* d; CK(cudaMalloc(&d, count)); CK(cudaMemcpy(d, h.data(), count, cudaMemcpyHostToDevice)); return d;
  };
  F8* w1 = e8((size_t)2 * C * I, 8.f);            // (scaled weights: |w| <= 8 of e4m3's 448; invS undoes the scale)
  F8* w2 = e8((size_t)C * I, 8.f);
  const float invS = 1.f / 128.f, inv2 = 1.f / 512.f;
  F8* gated; CK(cudaMalloc(&gated, P * I));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto timeIt = [&](auto&& run) {
    run(); CK(cudaStreamSynchronize(STREAM));
    float best = 1e30f;
    for (int rep = 0; rep < 5; ++rep) {
      CK(cudaEventRecord(e0, STREAM)); for (int i = 0; i < calls; ++i) run(); CK(cudaEventRecord(e1, STREAM));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000.f / calls);
    }
    return best;
  };
  auto reset = [&] { CK(cudaMemcpyAsync(pair, pair0, P * C * 2, cudaMemcpyDeviceToDevice, STREAM)); };
  auto fetch = [&] { std::vector<B16> o(P * C); CK(cudaMemcpy(o.data(), pair, o.size() * 2, cudaMemcpyDeviceToHost)); return o; };
  smemAttr((tf8::transitionUpF8K<B16>), (int)tf8::smem());
  float tUp = timeIt([&] { tf8::transitionUpF8K<B16><<<(unsigned)((P + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
      reinterpret_cast<const float*>(pair0), sc, of, w1, invS, gated, P, I); });
  smemAttr((tf8::transitionF8K<B16, 8>), (int)tf8::smemF<8>());
  auto v1 = [&] { tf8::transitionF8K<B16, 8><<<(unsigned)((P + 127) / 128), 256, tf8::smemF<8>(), STREAM>>>(
      reinterpret_cast<float*>(pair), sc, of, w1, invS, w2, inv2, P, I); };
  float t1 = timeIt(v1);
  reset(); v1(); auto o1 = fetch();
  constexpr int RG = 16 * GW;
  const size_t smG = tf8::smemG<GW, GXR>();
  smemAttr((tf8::transitionG8K<B16, GW, GXR, GMB>), (int)smG);
  auto v2 = [&] { tf8::transitionG8K<B16, GW, GXR, GMB><<<(unsigned)((P + RG - 1) / RG), 32 * GW, smG, STREAM>>>(
      reinterpret_cast<float*>(pair), sc, of, w1, invS, w2, inv2, P, I); };
  float t2 = timeIt(v2);
  reset(); v2(); auto o2 = fetch();
  double worst = 0, rms = 0, mag = 0; size_t bad = 0;
  for (size_t i = 0; i < o1.size(); ++i) {
    const float a = __bfloat162float(o1[i]), b = __bfloat162float(o2[i]), p0 = __bfloat162float(ph[i]);
    if (!(b == b)) { ++bad; continue; }
    worst = std::max(worst, (double)fabsf(a - b)); rms += (double)(a - b) * (a - b); mag += (double)(a - p0) * (a - p0);
  }
  cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (tf8::transitionG8K<B16, GW, GXR, GMB>)));
  printf("n %d: widening alone %.1f us | fused v1 (8 warps, f32) %.1f us | fused v2 (%d warps, rounds of %d, >=%d blocks, %zu B, %d regs) %.1f us; v2 - v1: max %.4f, rms %.5f of an update's rms %.4f, %zu NaN\n",
         n, tUp, t1, GW, GXR, GMB, smG, fa.numRegs, t2, worst, sqrt(rms / o1.size()), sqrt(mag / o1.size()), bad);
}

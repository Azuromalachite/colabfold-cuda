// dev/kbench harness: the 128-channel models' fused column-attention output + pair transition (gout90::goutTrans90K) on a real
// call's operands (LF_DUMP_DIR, sites got.*: af3/src/gout90.cuh runGateTrans). 8.9% of a Boltz-2 fold at 522 tokens, 16-bit
// arithmetic in both columns.     LF_DUMP_DIR=<dir> bash dev/kbench.sh dev/kbench/af3_gouttrans.cu
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../af3/src/trunk.cuh"
#include "../kbench.h"
int main() {
  const int n = (int)kb::note("got", "n"); const bool tr = kb::note("got", "tr") != 0, relu = kb::note("got", "relu") != 0;
  size_t pairBytes = 0;
  half* gathered = kb::load<half>("got.gathered"); half* wout = kb::load<half>("got.wout");
  float* pairIn = kb::load<float>("got.pairIn", &pairBytes); float* want = kb::load<float>("got.pairOut");
  float* pair = nullptr; CK(cudaMalloc(&pair, pairBytes));
  half* wq = kb::load<half>("got.wq"); half* w1 = kb::load<half>("got.w1"); half* w2 = kb::load<half>("got.w2");
  float* gmG = kb::load<float>("got.gmG"); float* btG = kb::load<float>("got.btG"); float* gmT = kb::load<float>("got.gmT"); float* btT = kb::load<float>("got.btT");
  PAIR16 = true; MASK_ALL_ONES = true;
  auto arm = [&] {
    fl90::GATE_OUT = fl90::GateOut{};
    fl90::GATE_OUT.want = true; fl90::GATE_OUT.in = true; fl90::GATE_OUT.att = true;
    fl90::GATE_OUT.Wq = wq; fl90::GATE_OUT.gamma = gmG; fl90::GATE_OUT.beta = btG; fl90::GATE_OUT.qb = nullptr;
    gout90::FUSE_TRANS = { true, false, false, 0, gmT, btT, nullptr, nullptr, w1, w2 };
    gout90::FUSE_TRANS.relu = relu;
  };
  bool ok = true;
  auto call = [&] {
    cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM);
    arm();
    ok = gout90::runGateTrans(gathered, wout, nullptr, pair, n, 0, (size_t)n * n, tr) && ok;
  };
  auto copyOnly = [&] { cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM); };
  call(); CK(cudaDeviceSynchronize());
  if (!ok) { printf("runGateTrans refused the call\n"); return 1; }
  kb::compare("pair after the kernel against the fold's", (const uint16_t*)pair, (const uint16_t*)want, pairBytes / 2, [](uint16_t v) { return (double)kb::bf16(v); });
  const double tc = kb::timeUs(copyOnly), t = kb::timeUs(call);
  const double pairs = (double)n * n, C = 128, I = kb::note("got", "I"), flops = pairs * (2 * C * C * 2 + 2 * C * (relu ? I : 2 * I) + 2 * I * C);
  printf("n=%d: %.1f us a call (%.1f with the pair's reset copy) - %.0f TFLOPS of 16-bit tensor work\n", n, t - tc, t, flops / ((t - tc) * 1e-6) / 1e12);
#if defined(KB_ABL) && KB_ABL == 8
  unsigned long long* sat = nullptr; CK(cudaMalloc(&sat, 32)); unsigned long long hs[4];
  gout90::gtSatReadK<<<1, 1>>>(sat); call(); gout90::gtSatReadK<<<1, 1>>>(sat); CK(cudaMemcpy(hs, sat, 32, cudaMemcpyDeviceToHost));
  if (hs[0]) printf("E8 register operands at e4m3's ceiling: LayerNormed pair %llu of %llu bytes (%.3g ppm), gated activation %llu of %llu (%.3g ppm)\n",
                    hs[1], hs[0], 1e6 * hs[1] / hs[0], hs[3], hs[2], 1e6 * hs[3] / (double)hs[2]);
#endif
#if defined(KB_ABL) && KB_ABL == 9
  unsigned long long* clk = nullptr; CK(cudaMalloc(&clk, 64)); unsigned long long hc[8];
  gout90::gtClkReadK<<<1, 1>>>(clk); call(); gout90::gtClkReadK<<<1, 1>>>(clk); CK(cudaMemcpy(hc, clk, 64, cudaMemcpyDeviceToHost));
  double tot = 0; for (int i = 0; i < 6; ++i) tot += (double)hc[i];
  const char* names[6] = {"wait for the pair tile", "LayerNorm of the pair + gate product", "wait for the attention rows, gate, output product",
                          "residual + LayerNorm of the updated pair", "transition (W1, SwiGLU, W2)", "residual + store"};
  for (int i = 0; i < 6; ++i) printf("  %5.1f%%  %s\n", 100 * hc[i] / tot, names[i]);
#endif
  kb::soak("af3_gouttrans", call);
  return 0;
}

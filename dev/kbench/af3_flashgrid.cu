// dev/kbench harness: the AlphaFold 3 family's triangle (grid) attention for 128-channel pairs (flashGrid -> fl90's flash90K)
// on a real call's operands (LF_DUMP_DIR, sites flg.*: af3/src/pairtrack.cuh; LF_DUMP_CALL below a pass's count - a captured
// pass cannot be dumped). Row + column attention are 40-50% of these models' trunks.
//   LF_DUMP_DIR=<dir> bash dev/kbench.sh dev/kbench/af3_flashgrid.cu
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../af3/src/trunk.cuh"
#include "../kbench.h"
int main() {
  const int n = (int)kb::note("flg", "n"), heads = (int)kb::note("flg", "heads"), D = (int)kb::note("flg", "D"), stride = (int)kb::note("flg", "stride");
  const size_t rows = (size_t)kb::note("flg", "rows"), r0 = (size_t)kb::note("flg", "r0");
  const bool tr = kb::note("flg", "tr") != 0; const float scale = (float)kb::note("flg", "scale");
  size_t outBytes = 0;
  half* qkvg = kb::load<half>("flg.qkvg"); half* bias = kb::load<half>("flg.bias"); half* want = kb::load<half>("flg.out", &outBytes);
  half* out = nullptr; CK(cudaMalloc(&out, outBytes)); CK(cudaMemset(out, 0, outBytes));
  MASK_ALL_ONES = true; PAIR16 = true;
  auto call = [&] {
    fl90::GATE_OUT = fl90::GateOut{};
    fl90::GATE_OUT.want = kb::note("flg", "want") != 0; fl90::GATE_OUT.in = kb::note("flg", "in") != 0;
    fl90::GATE_OUT.qs = (float)kb::note("flg", "qs"); fl90::GATE_OUT.q8 = kb::note("flg", "q8") != 0; fl90::GATE_OUT.k8 = kb::note("flg", "k8") != 0;
    flashGrid<half>(qkvg, bias, stride, nullptr, out, n, heads, D, r0, rows, tr, scale);
  };
  call(); CK(cudaDeviceSynchronize());
  kb::compare("attention output against the fold's", out, want, outBytes / 2, [](half v) { return (double)__half2float(v); });
  const double t = kb::timeUs(call);
  const double scores = (double)rows * n * n * heads;
  printf("n=%d rows=%zu heads=%d D=%d: %.1f us a call - %.2e scores/s, %.0f TFLOPS of tensor work (QK^T and PV)\n", n, rows, heads, D, t,
         scores / (t * 1e-6), scores * 4.0 * D / (t * 1e-6) / 1e12);
#if defined(KB_ABL) && KB_ABL == 9
  unsigned long long* clk = nullptr; CK(cudaMalloc(&clk, 64)); unsigned long long hc[8];
  fl90::flClkReadK<<<1, 1>>>(clk); call(); fl90::flClkReadK<<<1, 1>>>(clk); CK(cudaMemcpy(hc, clk, 64, cudaMemcpyDeviceToHost));
  double tot = 0; for (int i = 0; i < 6; ++i) tot += (double)hc[i];
  const char* names[6] = {"wait for the key/value tile", "bias rows + score product (Q K^T)", "running maximum + exponential", "value product (P V, row sum)",
                          "an item's start: bias and query waits, queries and gates to registers", "an item's end: o / l, gate, output rows"};
  for (int i : {4, 0, 1, 2, 3, 5}) printf("  %5.1f%%  %s\n", 100 * hc[i] / tot, names[i]);
#endif
#if defined(KB_ABL) && KB_ABL == 8
  unsigned long long* cnt = nullptr; CK(cudaMalloc(&cnt, 32)); unsigned long long hc[4];
  fl90::kbCntReadK<<<1, 1>>>(cnt); call(); fl90::kbCntReadK<<<1, 1>>>(cnt); CK(cudaMemcpy(hc, cnt, 32, cudaMemcpyDeviceToHost));
  printf("warp-steps (16 queries x a key tile): %llu; every weight flushes to zero (14 bits under the running maximum) in %.1f%%; 8 bits under in %.1f%%\n",
         hc[0], 100.0 * hc[1] / hc[0], 100.0 * hc[2] / hc[0]);
#endif
  kb::soak("af3_flashgrid", call);
  return 0;
}

// dev/kbench harness: ESMFold2's fused outgoing-triangle output + incoming-triangle input (tri90::triOutIn90K, the edge
// form) on a real mid-fold call's operands (LF_DUMP_DIR, sites toi.*: ef2/src/pair90.cuh triOutIn8). 23% of the trunk at 522.
//   LF_DUMP_DIR=<dir> bash dev/kbench.sh dev/kbench/ef2_trioutin.cu          (KBENCH_FLAGS=-DKB_ABL=9: its clock a phase)
#include "../../cpp/featurise/standalone_api.h"
#include "../../ef2/src/shim.cuh"
#include "../../ef2/src/walks.inc"
#include "../../ef2/src/small_walk.cuh"
#include "../../ef2/src/trunk.cuh"
#include "../kbench.h"
int main() {
  using namespace tri90; using tc5a::map3;
  const int L = (int)kb::note("toi", "L"), Lp = (int)kb::note("toi", "Lp");
  const float pScale = (float)kb::note("toi", "pScale"), sg = (float)kb::note("toi", "sg"), sp = (float)kb::note("toi", "sp"), sin_ = (float)kb::note("toi", "sin");
  size_t pairBytes = 0, abBytes = 0;
  uint8_t* prod8 = kb::load<uint8_t>("toi.prod8");
  __nv_bfloat16* pairIn = kb::load<__nv_bfloat16>("toi.pairIn", &pairBytes);
  __nv_bfloat16* want = kb::load<__nv_bfloat16>("toi.pairOut");
  uint8_t* abWant = kb::load<uint8_t>("toi.abOut", &abBytes);
  __nv_bfloat16* pair = nullptr; CK(cudaMalloc(&pair, pairBytes));
  uint8_t* ab = nullptr; CK(cudaMalloc(&ab, abBytes)); CK(cudaMemset(ab, 0, abBytes));
  uint8_t* w8 = kb::load<uint8_t>("toi.w8"); uint8_t* w8in = kb::load<uint8_t>("toi.w8in");
  const uint64_t n = (uint64_t)L, np = (uint64_t)Lp, sFast = n * CZ * 2, sSlow = (uint64_t)CZ * 2;
  OIEParams p{};
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {np, np, (uint64_t)CZ}, {np, np * np}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_z = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  p.tm_zo = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w_out = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w_in = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8in, {(uint64_t)CZ, (uint64_t)NAB * 64, 1}, {(uint64_t)CZ, (uint64_t)NAB * 64 * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {np, np, (uint64_t)2 * CZ}, {np, np * np}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.gi = kb::load<float>("toi.gi"); p.bi = kb::load<float>("toi.bi"); p.go = kb::load<float>("toi.go");
  p.bo = kb::load<float>("toi.bo"); p.gin = kb::load<float>("toi.gin"); p.bin = kb::load<float>("toi.bin");
  p.n = L; p.eps = 1e-5f; p.epsX = 1e-5f * pScale * pScale;
  p.invG = 1.f / (16.f * sg); p.invP = 1.f / (16.f * sp); p.invIn = 1.f / (16.f * sin_);
  const int edge_body = (int)((n + BI - 1) / BI) * (L / BJ), edge_tiles = edge_body + (L + 7) / 8;
  p.tiles_i = L / BJ; p.body_tiles = edge_body; p.num_tiles = edge_tiles;
  p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {np, np, (uint64_t)CZ}, {np, np * np}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.tm_ze = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, 16, 8}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  p.tm_zoe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_abe = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {np, np, (uint64_t)2 * CZ}, {np, np * np}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
  const int sms = smCount();
  smemAttrNamed(triOutIn90K<OIEParams>, (size_t)OI_SMEM, "kbench triOutIn90K");
  auto call = [&] {
    cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM);
    triOutIn90K<OIEParams><<<(unsigned)std::min(p.num_tiles, sms), NTHR, OI_SMEM, STREAM>>>(p);
  };
  auto copyOnly = [&] { cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM); };
  call(); CK(cudaDeviceSynchronize());
  kb::compare("pair after the kernel against the fold's", pair, want, pairBytes / 2, [](__nv_bfloat16 v) { return (double)__bfloat162float(v); });
  kb::compare("a/b planes against the fold's", ab, abWant, abBytes, [](uint8_t v) { return (double)v; });
  const double tc = kb::timeUs(copyOnly), t = kb::timeUs(call);
  const double pairs = (double)L * L, flops = pairs * (2.0 * CZ * 2 * CZ + 2.0 * CZ * NAB * 64);
  printf("L=%d: %.1f us a call (%.1f with the pair's reset copy) - %.0f TFLOPS of tensor work, %d tiles\n", L, t - tc, t, flops / ((t - tc) * 1e-6) / 1e12, p.num_tiles);
#if defined(KB_ABL) && KB_ABL == 9
  unsigned long long* clk = nullptr; CK(cudaMalloc(&clk, 64)); unsigned long long hc[8];
  kbClkReadK<<<1, 1>>>(clk); call(); kbClkReadK<<<1, 1>>>(clk); CK(cudaMemcpy(hc, clk, 64, cudaMemcpyDeviceToHost));
  double tot = 0; for (int i = 0; i < 8; ++i) tot += (double)hc[i];
  const char* names[8] = {"gate + output products, residual, pair store (phase 1)", "LayerNorm of the updated pair to registers", "8 input steps: product, gate, e4m3, plane store",
                          "-", "wait for the product tile", "product rows to registers (LayerNorm)", "wait for the pair tile", "pair rows to registers (LayerNorm)"};
  for (int i : {4, 5, 6, 7, 0, 1, 2}) printf("  %5.1f%%  %s\n", 100 * hc[i] / tot, names[i]);
#endif
  return 0;
}

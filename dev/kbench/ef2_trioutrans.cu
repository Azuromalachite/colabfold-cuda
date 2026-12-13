// dev/kbench harness: ESMFold2's fused incoming-triangle output + pair transition (tri90::triOutTrans90K, the edge form) on a
// real mid-fold call's operands (LF_DUMP_DIR, sites tot.*: ef2/src/pair90.cuh triOutTrans8). 37% of the trunk at 522 residues.
//   LF_DUMP_DIR=<dir> bash dev/kbench.sh dev/kbench/ef2_trioutrans.cu
#include "../../cpp/featurise/standalone_api.h"
#include "../../ef2/src/shim.cuh"
#include "../../ef2/src/walks.inc"
#include "../../ef2/src/small_walk.cuh"
#include "../../ef2/src/trunk.cuh"
#include "../kbench.h"
int main() {
  using namespace tri90; using tc5a::map3;
  const int L = (int)kb::note("tot", "L"), Lp = (int)kb::note("tot", "Lp");
  const float pScale = (float)kb::note("tot", "pScale"), sg = (float)kb::note("tot", "sg"), sp = (float)kb::note("tot", "sp"),
              s1 = (float)kb::note("tot", "s1"), s2 = (float)kb::note("tot", "s2");
  size_t pairBytes = 0;
  uint8_t* prod8 = kb::load<uint8_t>("tot.prod8");
  __nv_bfloat16* pairIn = kb::load<__nv_bfloat16>("tot.pairIn", &pairBytes);
  __nv_bfloat16* want = kb::load<__nv_bfloat16>("tot.pairOut");
  __nv_bfloat16* pair = nullptr; CK(cudaMalloc(&pair, pairBytes));
  half* wp = kb::load<half>("tot.wp"); uint8_t* w8 = kb::load<uint8_t>("tot.w8");
  uint8_t* w1e = kb::load<uint8_t>("tot.w1e"); uint8_t* w2e = kb::load<uint8_t>("tot.w2e");
  const Grid gd = grid(L, Lp);
  FEdgeParams p{};
  p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc, gd.pc * gd.pr}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_z = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1e, {(uint64_t)CZ, (uint64_t)2 * TI, 1}, {(uint64_t)CZ, (uint64_t)2 * TI * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2e, {(uint64_t)TI, (uint64_t)CZ, 1}, {(uint64_t)TI, (uint64_t)CZ * TI}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gi = kb::load<float>("tot.gi"); p.bi = kb::load<float>("tot.bi"); p.go = kb::load<float>("tot.go");
  p.bo = kb::load<float>("tot.bo"); p.gt = kb::load<float>("tot.gt"); p.bt = kb::load<float>("tot.bt");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc;
  p.eps = 1e-5f; p.epsX = 1e-5f * pScale * pScale; p.invG = 1.f / (16.f * sg); p.invP = 1.f / (16.f * sp); p.inv1 = 1.f / (16.f * s1); p.inv2 = 1.f / (4.f * s2);
  p.tm_xe = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod8, {gd.pc, gd.pr, (uint64_t)CZ}, {gd.pc, gd.pc * gd.pr}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.tm_ze = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 8}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_oe = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {(uint64_t)CZ * 2, gd.nc * CZ * 2}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
  const int edge_body = ((L + 1) / 2) * (L / BJ), edge_tiles = edge_body + (L + 7) / 8;
  p.tiles_j = L / BJ; p.body_tiles = edge_body; p.num_tiles = edge_tiles;
  const int sms = smCount();
  smemAttrNamed((triOutTrans90K<2, FEdgeParams, true, true>), (size_t)F_SMEM, "kbench triOutTrans90K");
  auto call = [&] {
    cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM);
    triOutTrans90K<2, FEdgeParams, true, true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, F_SMEM, STREAM>>>(p);
  };
  auto copyOnly = [&] { cudaMemcpyAsync(pair, pairIn, pairBytes, cudaMemcpyDeviceToDevice, STREAM); };
  call(); CK(cudaDeviceSynchronize());
  kb::compare("pair after the kernel against the fold's", pair, want, pairBytes / 2, [](__nv_bfloat16 v) { return (double)__bfloat162float(v); });
  const double tc = kb::timeUs(copyOnly), t = kb::timeUs(call);
  const double pairs = (double)L * L, flops = pairs * (2.0 * CZ * 2 * CZ + 2.0 * CZ * 2 * TI + 2.0 * TI * CZ);
  printf("L=%d: %.1f us a call (%.1f with the pair's reset copy, %.1f the copy) - %.0f TFLOPS of tensor work\n", L, t - tc, t, tc, flops / ((t - tc) * 1e-6) / 1e12);
#if defined(KB_ABL) && KB_ABL == 9
  unsigned long long* clk = nullptr; CK(cudaMalloc(&clk, 64)); unsigned long long hc[8];
  kbClkReadK<<<1, 1>>>(clk); call(); kbClkReadK<<<1, 1>>>(clk); CK(cudaMemcpy(hc, clk, 64, cudaMemcpyDeviceToHost));
  double tot = 0; for (int i = 0; i < 8; ++i) tot += (double)hc[i];
  const char* names[8] = {"gate + output products (4 weight slices)", "LayerNorm to e4m3", "16 transition steps", "residual + store",
                          "wait for the product tile", "product rows to registers (LayerNorm)", "wait for the pair tile", "pair rows to registers (LayerNorm)"};
  for (int i : {4, 5, 6, 7, 0, 1, 2, 3}) printf("  %5.1f%%  %s\n", 100 * hc[i] / tot, names[i]);
#endif
  return 0;
}

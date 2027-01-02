// coltr90_e8_host.cuh - Host launcher wrapper for colTr90E8HaccK (included from af2/src/evoformer.cuh).
#pragma once
#include "coltr90_e8.h"

#if LF_AF2_COLTR90_E8HACC
namespace coltr90_e8 {

constexpr int SMEM_BYTES = 219392;

struct Plan {
  bool ok = false;
  const void* w1 = nullptr;
  const void* w2p = nullptr;
  const float* b1 = nullptr;
  const float* b2 = nullptr;
  float w1Inv = 0.f, w2Inv = 0.f;
};

inline Plan prepare(const float* bo, const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                    const std::string& T, int blk, size_t rows, int rowsN, int C, int Wp) {
  Plan pl{};
  if (!colpack90::on() || !msa90::on() || !msa90::haccOk() || !msatr90_3wg::on() || rowsN > 512 ||
      C != 256 || Wp != 256 || !bo || !msa || !lnS || !lnO || rows <= 2048 ||
      rows > (size_t)0x7fffffff || !fitsSmem(SMEM_BYTES) ||
      dimW(T + "/transition1/weights", 2) != 1024)
    return pl;
  const std::string key = T + "#" + std::to_string(blk);
  const half* hw1 = PH(T + "/transition1/weights", blk);
  const half* hw2 = PH(T + "/transition2/weights", blk);
  const msatr90_3wg::W8Tgt& t1 = msatr90_3wg::weightTgt(key + "/w1_8", hw1, 256, 1024, 8.f, false);
  const msatr90_3wg::W8Tgt& t2 = msatr90_3wg::weightTgt(key + "/w2_4", hw2, 1024, 256, 4.f, true);
  const float* b1 = P(T + "/transition1/bias", blk);
  const float* b2 = P(T + "/transition2/bias", blk);
  if (!t1.wt || !t2.wtp || !b1 || !b2) return pl;
  if ((((uintptr_t)msa | (uintptr_t)t1.wt | (uintptr_t)t2.wtp | (uintptr_t)lnS | (uintptr_t)lnO) & 15u) != 0 ||
      (((uintptr_t)bo | (uintptr_t)b1 | (uintptr_t)b2) & 7u) != 0)
    return pl;
  pl.ok = true;
  pl.w1 = t1.wt; pl.w2p = t2.wtp; pl.b1 = b1; pl.b2 = b2;
  pl.w1Inv = t1.inv; pl.w2Inv = t2.inv;
  return pl;
}

inline bool canRun(const Plan& pl, const uint8_t* o8, const msa90::W8Hacc& wo8) {
  return pl.ok && o8 && wo8.wt && ((((uintptr_t)o8 | (uintptr_t)wo8.wt) & 15u) == 0);
}

inline void run(const Plan& pl, const uint8_t* o8, const msa90::W8Hacc& wo8, const float* bo,
                __nv_bfloat16* msa, const float* lnS, const float* lnO, size_t rows) {
  Params p{};
  p.tm_o   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, o8,
                        { 256ull, rows, 1ull }, { 256ull, rows * 256ull },
                        { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_msa = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, msa,
                        { 256ull, rows, 1ull }, { 256ull * 2ull, rows * 256ull * 2ull },
                        { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_wo  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.wt,
                        { 256ull, 256ull, 1ull }, { 256ull, 256ull * 256ull },
                        { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w1  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pl.w1,
                        { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                        { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pl.w2p,
                        { 1024ull, 256ull, 1ull }, { 1024ull, 256ull * 1024ull },
                        { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bo = bo; p.lnS = lnS; p.lnO = lnO; p.b1 = pl.b1; p.b2 = pl.b2;
  p.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  p.outScale = wo8.inv / msa90::OUT_E8_SCALE;
  p.s1m = (pl.w1Inv / f8m::XN_SCALE) * msatr90_3wg::E8_MID_SCALE;
  p.s2  = pl.w2Inv / msatr90_3wg::E8_MID_SCALE;
  p.midScale = msatr90_3wg::E8_MID_SCALE;
  p.rows = (long long)rows;
  p.tiles = (int)((rows + 191) / 192);
  tu_launchE8Hacc(&p, msa90::smCount(), STREAM);
  CK(cudaGetLastError());
}

}  // namespace coltr90_e8
#else
namespace coltr90_e8 {
struct Plan { static constexpr bool ok = false; };
template <class... A> inline Plan prepare(A&&...) { return {}; }
template <class... A> inline constexpr bool canRun(const Plan&, A&&...) { return false; }
template <class... A> inline void run(const Plan&, A&&...) {}
}  // namespace coltr90_e8
#endif

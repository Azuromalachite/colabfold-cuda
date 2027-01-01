// The 8-bit 4x4 forms that folds launch by default (flash90_4x4_8_hot.h): a unit of their own, so a fold's first
// triangle attention loads their code instead of a 10-14 MB 4x4 unit (lazy loading loads a unit's whole module at the
// first launch of any of its kernels). The same file, the same kernels; the 4x4 units declare these forms extern.
// Dense packed FP8 gate copies and the 4x4 gate/output transposes.
// 1 keeps the existing staging policy. 2 also uses the paired slot here,
// unless the caller set LF_FL8_P8_GSMEM explicitly.
#ifndef LF_FL8_GATE_L2
#define LF_FL8_GATE_L2 0
#endif
#if LF_FL8_GATE_L2 < 0 || LF_FL8_GATE_L2 > 2
#error "LF_FL8_GATE_L2 expects 0, 1 or 2"
#endif
#if LF_FL8_GATE_L2 == 2 && !defined(LF_FL8_P8_GSMEM)
#define LF_FL8_P8_GSMEM 1
#endif
#define LF_FL8_4X4_HOT 1
#define FL8_4X4_LAST 0      // (as a tail unit: what the common unit emits is only declared here)
#include "flash90_4x4_8_tu.cu"

#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT && LF_FL_SP_SEER != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER_ON || LF_AF2_SP) && LF_FL_SEER_MEAN64 && LF_FL16_SEER_WIDE != 0 && LF_FL_SEER_WIDE_JOINT != 0
namespace seer {
bool ofold16SelectorReadyTU() {
#if defined(LF_BUILD_NO_FL90_TAILS) && LF_BUILD_NO_FL90_TAILS
  return false;
#else
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
  cudaFuncAttributes aBias{}, aSel{};
  if (cudaFuncGetAttributes(&aBias, biasMaxTile16K<false>) != cudaSuccess ||
      cudaFuncGetAttributes(&aSel, seerGated16JointMaskK<false, jStride, 32, false>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool biasOk = (aBias.ptxVersion >= 90 || aBias.binaryVersion >= 90);
  const bool selOk = (aSel.ptxVersion >= 90 || aSel.binaryVersion >= 90);
  return biasOk && selOk;
#endif
}

void launchOfold16JointSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                  int stride, int heads, uint64_t chainFloor, float qScale, bool computeBias,
                                  float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (heads < 1 || heads > MAX_H || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return;
  if (computeBias) {
    biasMaxTile16K<false><<<dim3((unsigned)tiles, (unsigned)tiles, (unsigned)heads), 128, 0, stream>>>(
        bias, n, stride, bMax);
  }
  constexpr int jStride = (LF_FL16_SEER_WIDE_STRIDE > 0) ? LF_FL16_SEER_WIDE_STRIDE : 1;
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_F;
  const float thr       = 0.01f * (float)LF_FL16_SEER_WIDE_JOINT_T;
  const bool pinLast    = ((n & 63) != 0);
  const bool noPair     = (LF_FL16_SEER_NOPAIR != 0) && ((tiles & 3) == 2);
  const bool needPair   = jointNeedPair(tiles, rg4, noPair);
#if LF_FL_SEER_JOINT_4W & 4
  if (tiles <= 16 && !needPair) {
    seerGated16JointMaskK<false, jStride, 16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else if (tiles <= 16) {
    seerGated16JointMaskK<false, jStride, 16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerGated16JointMaskK<false, jStride, 32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else if (tiles <= 32) {
    seerGated16JointMaskK<false, jStride, 32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  } else {
    seerGated16JointMaskK<false, jStride, 64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        qkvg, n, rows, chunkRow0, tiles, heads, 2u, chainFloor, qScale,
        massFloor, thr, LF_FL_SEER_WIDE_JOINT_MIN_K, LF_FL16_SEER_WIDE_JOINT_MAX_K, pinLast, bMax, spBuf);
  }
}
}  // namespace seer
#endif

namespace fl90 {
#define FL8_HOT_DEFINE(...) template F8x4<__VA_ARGS__>::T fl8HotK<F8x4<__VA_ARGS__>>();
FL8_4X4_HOT_UNGATED_LIST(FL8_HOT_DEFINE)
}  // namespace fl90

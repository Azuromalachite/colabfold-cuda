// tc5gluhost.cuh - Host dispatcher and capture-safe exact-FP16 W1 weight cache for B200 (sm_100a)
// wide-pair (C in {256, 320, 384, 448, 512}) exact-16-bit tcgen05 SwiGLU pair transitions.
// Included inside pairtrack.cuh ONLY when LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU). Zero -lcuda;
// pre-encodes all chunk TMA maps before launching any chunk so fallback leaves dst untouched.
#pragma once
#include "tc5glu.h"

#if LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace tc5glu {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    CaptureRelaxed scope;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

inline bool tryMap3L2(CUtensorMap& m, CUtensorMapDataType t, const void* p,
                      std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                      std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                      CUtensorMapL2promotion l2) {
  auto enc = tc5a::encoder();
  if (!enc) return false;
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = enc(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// Lossless FP16 W1 [C, 2I] -> [2I, C] (128a, 128b) repack cache; warm hits serve inside graph capture with
// zero allocs/syncs, while cold misses inside capture return nullptr cleanly (Wh() may be queued on capturing
// STREAM). Freed via lfFree in FORGET_HOOKS.
inline const half* w1UpPacked(const half* w1, int C, int I) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> made;
  static LF_TLS std::vector<half*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : slabs) CK(lfFree(p));
      slabs.clear();
      slabUsed = slabSize = 0;
      made.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(w1, C, I);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  const size_t need = ((size_t)2 * (size_t)I * (size_t)C + 127u) / 128u * 128u;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl = nullptr;
    const size_t allocElems = std::max(need, (size_t)1 << 20);
    if (keptMalloc(&sl, allocElems * sizeof(half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    slabs.push_back(sl);
    slabSize = allocElems;
    slabUsed = 0;
  }
  half* d = slabs.back() + slabUsed;
  slabUsed += need;
  packW1UpLaunch(w1, d, C, I, STREAM);
  pdlMarkPack();
  made[key] = d;
  return d;
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                bool neverWhole, size_t rowsMost) {
  if (!ready() || !PAIR16 || LF_PAIR_FP16 || !bf16Kernels()) return false;
  if (!supportedC(C) || I < 128 || (I & 127) != 0 || rows < 16384u) return false;
  if (!x || !dst || (((uintptr_t)x | (uintptr_t)dst) & 15u) != 0) return false;
  const int sms = devSms();
  if (sms < 2) return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2u * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C ||
      lenW(pre + ".inputLayerNormScale") != (size_t)C ||
      lenW(pre + ".inputLayerNormOffset") != (size_t)C)
    return false;

  const half* w1 = Wh(pre + ".transition1");
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  if (!w1 || !sc || !of) return false;

  const half* w1Up = w1UpPacked(w1, C, I);
  if (!w1Up || ((uintptr_t)w1Up & 15u) != 0) return false;

  using B16 = P16;
  const size_t full = std::min<size_t>(std::max(rows, rowsMost) * (size_t)I, (size_t)1 << 29);
  const size_t budget = (!neverWhole && !shortPair(rows, C) &&
                         lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2u, {"tr.gatedbf"}))
                      ? full : (CHUNK / 2u);
  const size_t maxR = std::min<size_t>((size_t)(INT_MAX - 256), std::max<size_t>(256u, budget / (size_t)I));
  const size_t rowsPer = (rows <= maxR) ? rows : std::max<size_t>(256u, (maxR / 256u) * 256u);

  B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * (size_t)I);
  if (!gated || ((uintptr_t)gated & 15u) != 0) return false;

  // Pre-encode every TMA map before launching any chunk (atomic fallback: dst is never partially updated).
  const uint64_t UC = (uint64_t)C, UI = (uint64_t)I, UI2 = (uint64_t)(2 * I);
  CUtensorMap mapW1{};
  if (!tryMap3L2(mapW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1Up,
                 {UC, UI2, 1}, {UC * 2u, UI2 * UC * 2u}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;

  struct ChunkPlan {
    size_t r0, r;
    CUtensorMap mapX, mapOut;
  };
  std::vector<ChunkPlan> plans;
  plans.reserve((rows + rowsPer - 1u) / rowsPer);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t r = std::min(rowsPer, rows - r0);
    if (r == 0 || r > (size_t)(INT_MAX - 256)) return false;
    const void* xPtr = pairRow(x, r0, C);
    const void* dPtr = pairRow(dst, r0, C);
    if ((((uintptr_t)xPtr | (uintptr_t)dPtr) & 15u) != 0) return false;
    ChunkPlan cp{};
    cp.r0 = r0;
    cp.r = r;
    const uint64_t UR = (uint64_t)r;
    if (!tryMap3L2(cp.mapX, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xPtr,
                   {UC, UR, 1}, {UC * 2u, UR * UC * 2u}, {64u, 128u, 1u},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE))
      return false;
    if (!tryMap3L2(cp.mapOut, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated,
                   {UI, UR, 1}, {UI * 2u, UR * UI * 2u}, {32u, 128u, 1u},
                   CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE))
      return false;
    plans.push_back(cp);
  }

  for (const ChunkPlan& cp : plans) {
    if (!upLaunch(C, cp.mapX, mapW1, cp.mapOut, sc, of, (int)cp.r, I, sms, STREAM)) return false;
    linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(dst, cp.r0, C)), cp.r, I, C,
                     pre + ".transition2", false, 1.f);
  }
  return true;
}

}  // namespace tc5glu
#endif  // LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)

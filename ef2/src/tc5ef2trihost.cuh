// tc5ef2trihost.cuh - Host dispatcher and capture-safe exact-FP16 weight cache for B200 (sm_100a)
// cf-ef2 C=256 triangleIn & triangleOut kernels (both default FP8-contraction & --no-fp8 BF16 paths).
// Included inside ef2/src/trunk.cuh ONLY when LF_TC5_EF2_TRI && defined(LF_EF2_MAIN_TU). Zero -lcuda;
// pre-encodes all TMA maps before launching so any fallback leaves buffers untouched.
#pragma once
#include "tc5ef2tri.h"

#if LF_TC5_EF2_TRI && defined(LF_EF2_MAIN_TU)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace tc5ef2tri {

inline int devSms() {
  static LF_TLS int cachedDev = -1, sms = 0;
  CaptureRelaxed scope;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return 0; }
  if (dev != cachedDev || sms <= 0) {
    int s = 0;
    if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cachedDev = dev;
    sms = s;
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

// Lossless exact-FP16 weight cache for triangleIn ([5][256][256] = 640 KB per triangle).
// Keyed by (Tn, wp, wgate, wl). Warm hits serve inside graph capture with zero allocs/syncs;
// cold misses inside capture return nullptr cleanly. Freed via lfFree in FORGET_HOOKS.
inline const half* weightTriInPacked(const std::string& Tn, const half* wp, const half* wgate, const half* wl) {
  using Key = std::tuple<std::string, const half*, const half*, const half*>;
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS std::vector<void*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (void* p : slabs) CK(lfFree(p));
      slabs.clear();
      slabUsed = slabSize = 0;
      made.clear();
    });
    hooked = true;
  }
  const Key key{Tn, wp, wgate, wl};
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  constexpr size_t NEED = 5u * 256u * 256u;  // 327,680 halves (640 KB, 128-half aligned)
  if (slabs.empty() || slabUsed + NEED > slabSize) {
    void* sl = nullptr;
    constexpr size_t ALLOC_ELEMS = (size_t)1 << 22;  // 8 MB slab (~12 triangles)
    if (keptMalloc(&sl, ALLOC_ELEMS * sizeof(half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    slabs.push_back(sl);
    slabSize = ALLOC_ELEMS;
    slabUsed = 0;
  }
  half* d = reinterpret_cast<half*>(slabs.back()) + slabUsed;
  slabUsed += NEED;
  packTriInWLaunch(wp, wgate, wl, d, STREAM);
  pdlMarkPack();
  made[key] = d;
  return d;
}

// Lossless exact-FP16 K-major weight cache for triangleOut ([256][256] = 128 KB per triangle).
// Keyed by (Tn, wout). Capture-safe & freed via lfFree in FORGET_HOOKS.
inline const half* weightWoutPacked(const std::string& Tn, const half* wout) {
  using Key = std::tuple<std::string, const half*>;
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS std::vector<void*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (void* p : slabs) CK(lfFree(p));
      slabs.clear();
      slabUsed = slabSize = 0;
      made.clear();
    });
    hooked = true;
  }
  const Key key{Tn, wout};
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  constexpr size_t NEED = 256u * 256u;  // 65,536 halves (128 KB)
  if (slabs.empty() || slabUsed + NEED > slabSize) {
    void* sl = nullptr;
    constexpr size_t ALLOC_ELEMS = (size_t)1 << 20;  // 2 MB slab (~16 triangles)
    if (keptMalloc(&sl, ALLOC_ELEMS * sizeof(half)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    slabs.push_back(sl);
    slabSize = ALLOC_ELEMS;
    slabUsed = 0;
  }
  half* d = reinterpret_cast<half*>(slabs.back()) + slabUsed;
  slabUsed += NEED;
  packWoutLaunch(wout, d, STREAM);
  pdlMarkPack();
  made[key] = d;
  return d;
}

inline bool runTriIn(bool outF8, const std::string& Tn, const float* pair, const float* mask,
                     const float* lnScale, const float* lnOffset, void* aOut, void* bOut, void* t2Out,
                     int L, int Lp, size_t cs, bool T, int C) {
  if (!ready() || !PAIR16) return false;
  if (C != 256 || L <= 0 || Lp < L || Lp > (INT_MAX / 2)) return false;
  if (outF8 ? ((Lp & 15) != 0 || (cs & 15u) != 0) : ((Lp & 7) != 0 || (cs & 7u) != 0)) return false;
  if (cs < (size_t)Lp * (size_t)Lp) return false;
  if (!pair || !lnScale || !lnOffset || !aOut || !bOut || !t2Out) return false;
  if ((((uintptr_t)pair | (uintptr_t)aOut | (uintptr_t)bOut | (uintptr_t)t2Out) & 15u) != 0) return false;
  const int sms = devSms();
  if (sms < 2) return false;

  const half* wp = Fh(Tn + "projection");
  const half* wg = Fh(Tn + "gate");
  const half* wl = Fh(Tn + "gatingLinear");
  if (!wp || !wg || !wl) return false;
  const half* wTriP = weightTriInPacked(Tn, wp, wg, wl);
  if (!wTriP || ((uintptr_t)wTriP & 15u) != 0) return false;

  const bool useR64 = (L < 600);
  const uint32_t runR = useR64 ? 64u : 128u;
  const uint64_t uL = (uint64_t)L, uLp = (uint64_t)Lp;

  CUtensorMap mapP{}, mapW{}, mapT2{};
  if (!tryMap3L2(mapP, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {256u, uL, uL},
                 {T ? uL * 512u : 512u, T ? 512u : uL * 512u}, {64u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
      !tryMap3L2(mapW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wTriP, {256u, 256u, 5u},
                 {512u, 131072u}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;

  const bool t2Ok = outF8
      ? tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_UINT8, t2Out, {256u, uLp, uLp},
                  {T ? uLp * 256u : 256u, T ? 256u : uLp * 256u}, {64u, runR, 1u},
                  CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)
      : tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2Out, {256u, uLp, uLp},
                  {T ? uLp * 512u : 512u, T ? 512u : uLp * 512u}, {64u, runR, 1u},
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  if (!t2Ok) return false;

  return triInLaunch(outF8, useR64, mapP, mapW, mapT2, mask, lnScale, lnOffset,
                     aOut, bOut, cs, L, Lp, T ? 1 : 0, sms, STREAM);
}

inline bool runTriOut(bool t2F8, const std::string& Tn, const __nv_bfloat16* prod,
                      const float* cnScale, const float* cnOffset, const half* wout,
                      const void* t2In, float* pair, int L, int Lp, int C) {
  if (!ready() || !PAIR16) return false;
  if (C != 256 || L <= 0 || Lp < L || Lp > (INT_MAX / 2) || (Lp & 7) != 0) return false;
  if (!prod || !cnScale || !cnOffset || !wout || !t2In || !pair) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2In | (uintptr_t)pair) & 15u) != 0) return false;
  const int sms = devSms();
  if (sms < 2) return false;

  const half* wOutP = weightWoutPacked(Tn, wout);
  if (!wOutP || ((uintptr_t)wOutP & 15u) != 0) return false;

  const bool useR64 = (L < 600);
  const uint32_t runR = useR64 ? 64u : 128u;
  const uint64_t uL = (uint64_t)L, uLp = (uint64_t)Lp;

  CUtensorMap mapProd{}, mapW{}, mapP{}, mapT2{};
  if (!tryMap3L2(mapProd, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {uL, uL, 256u},
                 {uLp * 2u, uLp * uLp * 2u}, {runR, 1u, 64u},
                 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
      !tryMap3L2(mapW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wOutP, {256u, 256u, 1u},
                 {512u, 131072u}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
      !tryMap3L2(mapP, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {256u, uL, uL},
                 {512u, uL * 512u}, {32u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE))
    return false;

  const bool t2Ok = t2F8
      ? tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_UINT8, t2In, {256u, uL, uL},
                  {256u, uLp * 256u}, {32u, runR, 1u},
                  CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE)
      : tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2In, {256u, uL, uL},
                  {512u, uLp * 512u}, {32u, runR, 1u},
                  CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
  if (!t2Ok) return false;

  return triOutLaunch(t2F8, useR64, mapProd, mapW, mapP, mapT2, cnScale, cnOffset, L, sms, STREAM);
}

}  // namespace tc5ef2tri
#endif  // LF_TC5_EF2_TRI && defined(LF_EF2_MAIN_TU)

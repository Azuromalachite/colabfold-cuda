// tc5widehost.cuh - Host dispatchers and capture-safe exact-FP16 K-major weight cache for B200 (sm_100a)
// wide-pair (C in {256, 320, 384, 448, 512}) tcgen05 triangle kernels (triOutWide + triInWide).
// Included only when LF_TC5_WIDE && defined(LF_AF3_MAIN_TU). Zero -lcuda; all TMA maps pre-encoded before launch.
#pragma once
#include "host_once.h"
#include "tc5wide.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace tc5wide {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) { int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)); }
  return sms;
}

// Pre-encodes a 3D TMA tensor map with explicit L2 promotion hint (returns false cleanly on failure).
inline bool tryMap3L2(CUtensorMap& m, CUtensorMapDataType t, const void* p,
                      std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                      std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                      CUtensorMapL2promotion l2) {
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// Lossless K-major weight transpose cache (zero mantissa truncation in all 4 modes; capture-safe via relaxed
// dedicated non-blocking side stream and freed on FORGET_HOOKS, matching tc5f16host.cuh's kMajorExact lifecycle).
LF_ONCE_T const half* kMajorExact(const half* w, int K, int N)
#if LF_BODY_T
{
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> made;
  static LF_TLS std::vector<half*> slabs;
  static LF_TLS size_t slabUsed = 0, slabSize = 0;
  static LF_TLS cudaStream_t side = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : slabs) CK(cudaFreeAsync(p, STREAM));
      slabs.clear(); slabUsed = slabSize = 0; made.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(w, K, N);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  const bool capturing = cap != cudaStreamCaptureStatusNone;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  if (capturing) {
    CK(cudaThreadExchangeStreamCaptureMode(&mode));
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  }
  const size_t need = ((size_t)K * (size_t)N + 127) / 128 * 128;
  if (slabs.empty() || slabUsed + need > slabSize) {
    half* sl = nullptr;
    slabSize = std::max(need, (size_t)1 << 20);
    CK(keptMalloc(&sl, slabSize * 2));
    slabs.push_back(sl);
    slabUsed = 0;
  }
  half* d = slabs.back() + slabUsed;
  slabUsed += need;
  kMajorExactLaunch(w, d, K, N, capturing ? side : STREAM);
  if (capturing) { CK(cudaStreamSynchronize(side)); CK(cudaThreadExchangeStreamCaptureMode(&mode)); }
  else pdlMarkPack();
  made[key] = d;
  return d;
}
#else
;
#endif

// Wide exact-FP16 triangleOut on B200 tcgen05 (C in {256, 320, 384, 448, 512}, full K=C and LIVE K<C).
template <int C>
inline bool triOutWideRun(bool pair16, const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                          const half* Wout, const half* t2, float* pair, int L, int Lp,
                          const float* ob = nullptr, int K = C) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "supported wide C");
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2) return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !t2 || !pair) return false;
  if (L < 1 || Lp < L || (Lp & 7) != 0 || K < 64 || K > C || (K & 63) != 0) return false;
  if (((uintptr_t)prod & 15) || ((uintptr_t)t2 & 15) || ((uintptr_t)pair & 15)) return false;
  if (ob && ((uintptr_t)ob & 3)) return false;

  const bool useR64 = (L < 600);
  const uint32_t runR = useR64 ? 64u : 128u;
  constexpr int N1 = (C > 256) ? (C - 256) : 0;
  constexpr uint32_t NHALF1 = (uint32_t)(N1 / 2);
  const half* WoT = kMajorExact(Wout, C, C);
  const uint64_t NL = (uint64_t)L, NP = (uint64_t)Lp, UC = (uint64_t)C, UK = (uint64_t)K;

  CUtensorMap mapProd{}, mapW0{}, mapW1{}, mapP{}, mapT2{};
  if (!tryMap3L2(mapProd, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod,
                 {NL, NL, UK}, {NP * 2, NP * NP * 2}, {runR, 1u, 64u},
                 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
  if (!tryMap3L2(mapW0, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WoT,
                 {UC, UC, 1}, {UC * 2, UC * UC * 2}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if constexpr (C > 256) {
    if (!tryMap3L2(mapW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WoT,
                   {UC, UC, 1}, {UC * 2, UC * UC * 2}, {64u, NHALF1, 1u},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  }
  if (!tryMap3L2(mapP, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                 {UC, NL, NL}, {UC * 2, NL * UC * 2}, {32u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
  if (!tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2,
                 {UC, NL, NL}, {UC * 2, NP * UC * 2}, {32u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;

  triOutWideLaunch(C, useR64, mapProd, mapW0, mapW1, mapP, mapT2, cnScale, cnOffset, ob, L, K, sms, STREAM);
  return true;
}

// Wide activation-stationary exact-FP16 triangleIn on B200 tcgen05 (E4M3 or BF16 planes, fused in-place LN, LIVE K<=C).
template <int C, bool OUT_F8>
inline bool triInWideRunImpl(bool pair16, const float* pair, const float* mask,
                             const float* lnScale, const float* lnOffset,
                             const half* Wp, const half* Wgate, const half* Wl,
                             void* aOut, void* bOut, half* t2,
                             int n, int np, size_t cs, int K, bool T) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "supported wide C");
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2) return false;
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wl || !aOut || !bOut || !t2) return false;
  if (n < 1 || np < n || (np & 7) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (K < 64 || K > C || (K & 63) != 0) return false;
  if (((uintptr_t)pair & 15) || ((uintptr_t)aOut & 15) || ((uintptr_t)bOut & 15) || ((uintptr_t)t2 & 15)) return false;

  const bool useR64 = (n < 600);
  const uint32_t runR = useR64 ? 64u : 128u;
  constexpr int N1 = (C > 256) ? (C - 256) : 0;
  constexpr uint32_t NHALF1 = (uint32_t)(N1 / 2);
  const half* WpT = kMajorExact(Wp, C, 2 * C);
  const half* WgT = kMajorExact(Wgate, C, 2 * C);
  const half* WlT = kMajorExact(Wl, C, C);
  const uint64_t NL = (uint64_t)n, NP = (uint64_t)np, UC = (uint64_t)C, CB = UC * 2;

  CUtensorMap mapP{}, mapWp{}, mapWg{}, mapWl0{}, mapWl1{}, mapT2{};
  if (!tryMap3L2(mapP, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                 {UC, NL, NL}, {T ? NL * CB : CB, T ? CB : NL * CB}, {64u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
  if (!tryMap3L2(mapWp, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WpT,
                 {UC, 2 * UC, 1}, {CB, 2 * UC * CB}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if (!tryMap3L2(mapWg, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WgT,
                 {UC, 2 * UC, 1}, {CB, 2 * UC * CB}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if (!tryMap3L2(mapWl0, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WlT,
                 {UC, UC, 1}, {CB, UC * CB}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if constexpr (C > 256) {
    if (!tryMap3L2(mapWl1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, WlT,
                   {UC, UC, 1}, {CB, UC * CB}, {64u, NHALF1, 1u},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  }
  if (!tryMap3L2(mapT2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2,
                 {UC, NP, NP}, {T ? NP * CB : CB, T ? CB : NP * CB}, {32u, runR, 1u},
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;

  triInWideLaunch(C, OUT_F8, useR64, mapP, mapWp, mapWg, mapWl0, mapWl1, mapT2,
                  mask, lnScale, lnOffset, aOut, bOut, cs, n, np, K, T, sms, STREAM);
  return true;
}

template <int C>
inline bool triInWideRunF8(bool pair16, const float* pair, const float* mask,
                           const float* lnScale, const float* lnOffset,
                           const half* Wp, const half* Wgate, const half* Wl,
                           uint8_t* a8, uint8_t* b8, half* t2,
                           int n, int np, size_t cs, int K, bool T) {
  return triInWideRunImpl<C, true>(pair16, pair, mask, lnScale, lnOffset, Wp, Wgate, Wl, a8, b8, t2, n, np, cs, K, T);
}

template <int C>
inline bool triInWideRunBf16(bool pair16, const float* pair, const float* mask,
                             const float* lnScale, const float* lnOffset,
                             const half* Wp, const half* Wgate, const half* Wl,
                             __nv_bfloat16* aOut, __nv_bfloat16* bOut, half* t2,
                             int n, int np, size_t cs, int K, bool T = false) {
  return triInWideRunImpl<C, false>(pair16, pair, mask, lnScale, lnOffset, Wp, Wgate, Wl, aOut, bOut, t2, n, np, cs, K, T);
}

}  // namespace tc5wide

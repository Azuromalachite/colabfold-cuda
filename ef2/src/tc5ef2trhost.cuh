// tc5ef2trhost.cuh - Host dispatcher and capture-safe exact-FP16 weight cache for B200 (sm_100a)
// cf-ef2 C=256 SwiGLU pair transitions (B2_2P_SW128 primary + A2_1P_N128 0-scratch fallback).
// Included inside ef2/src/trunk.cuh ONLY when LF_TC5_EF2_TRANS && defined(LF_EF2_MAIN_TU). Zero -lcuda;
// pre-encodes all chunk TMA maps before launching any chunk so fallback leaves pair untouched.
#pragma once
#include "tc5ef2tr.h"

#if LF_TC5_EF2_TRANS && defined(LF_EF2_MAIN_TU)
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace tc5ef2tr {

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

// Lossless packed weight cache (mode 0: W1Up [I/128][256][256] FP16, mode 1: W1F128 [I/64][128][256] FP16,
// mode 2: W2F256 [I/64][256][64] BF16 directly from FP32, zero FP16 double-rounding).
// Warm hits serve inside graph capture with zero allocs/syncs; cold misses return nullptr cleanly.
// Freed via lfFree in FORGET_HOOKS.
template <int MODE, class T>
inline const void* weightPacked(const std::string& Tn, const T* src, int I) {
  static LF_TLS std::map<std::tuple<std::string, const T*, int>, void*> made;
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
  const auto key = std::make_tuple(Tn, src, I);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  if (capturingNow()) return nullptr;

  const size_t elems = (MODE == 2) ? ((size_t)I * 256u) : ((size_t)2 * (size_t)I * 256u);
  const size_t need = ((elems + 127u) / 128u) * 128u;
  if (slabs.empty() || slabUsed + need > slabSize) {
    void* sl = nullptr;
    const size_t allocElems = std::max(need, (size_t)1 << 20);
    if (keptMalloc(&sl, allocElems * 2u) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    slabs.push_back(sl);
    slabSize = allocElems;
    slabUsed = 0;
  }
  uint16_t* d = reinterpret_cast<uint16_t*>(slabs.back()) + slabUsed;
  slabUsed += need;
  if constexpr (MODE == 0)      packW1UpLaunch(src, reinterpret_cast<half*>(d), I, STREAM);
  else if constexpr (MODE == 1) packW1Fused128Launch(src, reinterpret_cast<half*>(d), I, STREAM);
  else                          packW2Fused256Launch(src, reinterpret_cast<__nv_bfloat16*>(d), I, STREAM);
  pdlMarkPack();
  made[key] = d;
  return d;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  if (!FAST || !ready() || !PAIR16 || !bf16Mma()) return false;   // (--f32 keeps its own arithmetic, several GPUs included)
  if (C != 256 || I < 128 || I > (INT_MAX / 2) || (I & 127) != 0 || P < 16384u) return false;
  if (!pair || ((uintptr_t)pair & 15u) != 0) return false;
  const int sms = devSms();
  if (sms < 2) return false;

  const half* w1 = Fh(Tn + "transition1");
  const float* sc = F(Tn + "inputLayerNormScale");
  const float* of = F(Tn + "inputLayerNormOffset");
  if (!w1 || !sc || !of) return false;

  using B16 = __nv_bfloat16;
  B16* pair16 = reinterpret_cast<B16*>(pair);
  const uint64_t UI = (uint64_t)I, UI2 = 2u * UI;

  // Primary path (B2_2P_SW128 + cuBLAS BF16 W2, 2.37x-2.68x): reuse stock ftr.gbf budget.
  const size_t wave = (size_t)(sms / 2) * 256u;
  if (roomFor((size_t)64 << 20, {"ftr.g", "ftr.gbf"})) {
    const half* w1Up = reinterpret_cast<const half*>(weightPacked<0>(Tn, w1, I));
    const B16* w2Bf = (w1Up && ((uintptr_t)w1Up & 15u) == 0) ? Wbf("f/" + Tn + "transition2") : nullptr;
    if (w1Up && w2Bf) {
      const size_t budget = roomFor((size_t)1 << 30, {"ftr.g", "ftr.gbf"}) ? ((size_t)1 << 30) : ((size_t)64 << 20);
      const size_t maxR = std::min<size_t>((size_t)(INT_MAX - 256), std::max<size_t>(256u, (budget / (2u * (size_t)I))));
      const size_t waveR = (maxR >= wave) ? ((maxR / wave) * wave) : ((maxR / 256u) * 256u);
      const size_t rowsPer = (P <= maxR) ? P : std::max<size_t>(256u, waveR);
      B16* gated = scratch<B16>("ftr.gbf", std::min(P, rowsPer) * (size_t)I);
      CUtensorMap mapW1{};
      bool ok = gated && ((uintptr_t)gated & 15u) == 0 &&
                tryMap3L2(mapW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1Up,
                          {256u, UI2, 1u}, {512u, UI2 * 512u}, {64u, 128u, 1u},
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      struct Chunk2P { size_t r0, r; CUtensorMap mapX, mapOut; };
      std::vector<Chunk2P> plans;
      if (ok) {
        plans.reserve((P + rowsPer - 1u) / rowsPer);
        for (size_t r0 = 0; r0 < P; r0 += rowsPer) {
          const size_t r = std::min(rowsPer, P - r0);
          const B16* xPtr = pair16 + r0 * 256u;
          if (r == 0 || r > (size_t)(INT_MAX - 256) || ((uintptr_t)xPtr & 15u) != 0) { ok = false; break; }
          Chunk2P cp{};
          cp.r0 = r0; cp.r = r;
          const uint64_t UR = (uint64_t)r;
          if (!tryMap3L2(cp.mapX, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xPtr,
                         {256u, UR, 1u}, {512u, UR * 512u}, {64u, 128u, 1u},
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
              !tryMap3L2(cp.mapOut, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated,
                         {UI, UR, 1u}, {UI * 2u, UR * UI * 2u}, {64u, 128u, 1u},
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE)) {
            ok = false; break;
          }
          plans.push_back(cp);
        }
      }
      if (ok) {
        const float one = 1.f;
        for (const Chunk2P& cp : plans) {
          if (!upSw128Launch(cp.mapX, mapW1, cp.mapOut, sc, of, (int)cp.r, I, sms, STREAM)) return false;
          B16* rows = pair16 + cp.r0 * 256u;
          CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 256, (int)cp.r, I, &one, w2Bf, CUDA_R_16BF, 256,
                          gated, CUDA_R_16BF, I, &one, rows, CUDA_R_16BF, 256, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return true;
      }
    }
  }

  // 0-Scratch Fallback (A2_1P_N128, 2.17x-2.40x, zero intermediate gated buffer).
  const float* w2 = F(Tn + "transition2");
  if (!w2) return false;
  const half* w1F = reinterpret_cast<const half*>(weightPacked<1>(Tn, w1, I));
  const B16* w2P  = reinterpret_cast<const B16*>(weightPacked<2>(Tn, w2, I));
  if (!w1F || !w2P || (((uintptr_t)w1F | (uintptr_t)w2P) & 15u) != 0) return false;

  CUtensorMap mapW1{}, mapW2{};
  if (!tryMap3L2(mapW1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w1F,
                 {256u, 128u, (uint64_t)(I / 64)}, {512u, 65536u}, {64u, 64u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
      !tryMap3L2(mapW2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w2P,
                 {64u, 256u, (uint64_t)(I / 64)}, {128u, 32768u}, {64u, 128u, 1u},
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;

  const size_t limR = (size_t)(INT_MAX - 256);
  const size_t maxR = (limR >= wave) ? ((limR / wave) * wave) : ((limR / 256u) * 256u);
  struct Chunk1P { size_t r; CUtensorMap mapX; };
  std::vector<Chunk1P> plans;
  plans.reserve((P + maxR - 1u) / maxR);
  for (size_t r0 = 0; r0 < P; r0 += maxR) {
    const size_t r = std::min(maxR, P - r0);
    const B16* xPtr = pair16 + r0 * 256u;
    if (r == 0 || ((uintptr_t)xPtr & 15u) != 0) return false;
    Chunk1P cp{};
    cp.r = r;
    const uint64_t UR = (uint64_t)r;
    if (!tryMap3L2(cp.mapX, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xPtr,
                   {256u, UR, 1u}, {512u, UR * 512u}, {64u, 128u, 1u},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE))
      return false;
    plans.push_back(cp);
  }
  for (const Chunk1P& cp : plans) {
    if (!fused1PN128Launch(cp.mapX, cp.mapX, mapW1, mapW2, sc, of, (int)cp.r, I, sms, STREAM)) return false;
  }
  return true;
}

}  // namespace tc5ef2tr
#endif  // LF_TC5_EF2_TRANS && defined(LF_EF2_MAIN_TU)

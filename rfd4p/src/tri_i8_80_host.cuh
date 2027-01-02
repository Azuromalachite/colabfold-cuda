// Host cache, --serve-safe OOM fallback, and explicit --fp8 gating for Ampere (sm_80..sm_88) INT8 IMMA + RHad64 Triangle Input.
#pragma once
#include "tri_i8_80.h"
#include <map>
#include <string>

namespace rfd4p {

inline bool triInI8_80Available(int C, int H) {
#if LF_RFD4P_I8_TRI_ANY
  static LF_TLS int hwOk = -1;
  if (hwOk < 0) {
    const int cc = ccOf(), la = loadedArch();
    const bool archOk =
        (LF_RFD4P_I8_TRI80 && cc >= 80 && cc < 89 && la >= 80 && la < 89) ||
        (LF_RFD4P_TRIIN8_SM89 && cc == 89 && la == 89);
    hwOk = (archOk && tri_i8_80::triInKernelReady()) ? 1 : 0;
  }
  const bool modeOk =
      (LF_RFD4P_TRIIN8_SM89 && ccOf() == 89)
          ? (fp8Tensor() && !proc().noFp8 && !proc().f32)
          : (proc().fp8Asked && !proc().noFp8 && !proc().f32);
  return hwOk == 1 && !INT8_HELD && modeOk && F32_TF32 &&
         C == tri_i8_80::TRI_C && H == tri_i8_80::TRI_H;
#else
  (void)C;
  (void)H;
  return false;
#endif
}

#if LF_RFD4P_I8_TRI_ANY
inline const uint8_t* triInI8_80Pack(const std::string& pre) {
  static LF_TLS std::map<std::string, uint8_t*> cache;
  static LF_TLS cudaStream_t packSide = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (!cache.empty()) {
        for (auto& [k, ptr] : cache) {
          if (ptr) CK(lfFree(ptr));
        }
        cache.clear();
        ++MEM_GEN;
      }
      if (packSide) {
        CK(cudaStreamDestroy(packSide));
        packSide = nullptr;
      }
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  const std::string apn = "w/" + pre + ".linear_a_p.weight";
  const std::string agn = "w/" + pre + ".linear_a_g.weight";
  const std::string bpn = "w/" + pre + ".linear_b_p.weight";
  const std::string bgn = "w/" + pre + ".linear_b_g.weight";
  const std::string gln = "w/" + pre + ".linear_g.weight";
  constexpr size_t wantAB = (size_t)tri_i8_80::TRI_H * tri_i8_80::TRI_C;
  constexpr size_t wantG  = (size_t)tri_i8_80::TRI_C * tri_i8_80::TRI_C;
  if (lenW(apn) != wantAB || lenW(agn) != wantAB || lenW(bpn) != wantAB || lenW(bgn) != wantAB || lenW(gln) != wantG) {
    return nullptr;
  }
  uint8_t* slab = nullptr;
  if (keptMalloc(&slab, tri_i8_80::TRI_IN_PACKED_BYTES) != cudaSuccess || !slab) {
    cudaGetLastError();
    return nullptr;  // --serve safe: decline cleanly to 16-bit triInK rather than killing server
  }
  tri_i8_80::TriInPackParams pp{};
  pp.ap = W(apn);
  pp.ag = W(agn);
  pp.bp = W(bpn);
  pp.bg = W(bgn);
  pp.gl = W(gln);
  pp.packed = slab;
  if (capturingNow()) {
    CaptureRelaxed scope;
    if (!packSide && cudaStreamCreateWithFlags(&packSide, cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      CK(lfFree(slab));
      ++MEM_GEN;
      return nullptr;
    }
    tri_i8_80::packTriInWeights(pp, packSide);
    CK(cudaStreamSynchronize(packSide));
  } else {
    tri_i8_80::packTriInWeights(pp, STREAM);
  }
  return cache.emplace(pre, slab).first->second;
}

inline bool triInI8_80Run(const half* X, const float* mask, const std::string& pre, half* a, half* b, half* t2,
                          size_t pairs, size_t cs, const float2* stats, unsigned gn, unsigned gnp) {
  if (pairs < tri_i8_80::TRI_IN_MIN_PAIRS || (gn != 0u && gn < (unsigned)tri_i8_80::TRI_IN_MIN_N)) return false;
  if (cs < pairs || (cs & 7u) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0u) return false;
  const uint8_t* packed = triInI8_80Pack(pre);
  if (!packed) return false;
  tri_i8_80::TriInRunParams rp{};
  rp.X = X;
  rp.mask = mask;
  rp.stats = stats;
  rp.lnW = stats ? W("w/" + pre + ".layer_norm_in.weight") : nullptr;
  rp.lnB = (stats && hasW("w/" + pre + ".layer_norm_in.bias")) ? W("w/" + pre + ".layer_norm_in.bias") : nullptr;
  rp.packed = packed;
  rp.a = a;
  rp.b = b;
  rp.t2 = t2;
  rp.pp = pairs;
  rp.cs = cs;
  rp.gn = gn;
  rp.gnp = gnp;
  rp.nGroups = 0;  // auto wave-fill grouping
  rp.a8 = nullptr;
  rp.b8 = nullptr;
  rp.abScale = 1.f;
  rp.transposeAB = 0;
  return tri_i8_80::launchTriIn(rp, STREAM);
}

#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
inline bool triInI8_80RunF8(const half* X, const float* mask, const std::string& pre, uint8_t* a8, uint8_t* b8, half* t2,
                            size_t pairs, size_t cs, const float2* stats, unsigned gn, unsigned gnp,
                            float abScale, bool transposeAB) {
  if (!triInI8_80Available(tri_i8_80::TRI_C, tri_i8_80::TRI_H)) return false;
  if (pairs < tri_i8_80::TRI_IN_MIN_PAIRS || (gn != 0u && gn < (unsigned)tri_i8_80::TRI_IN_MIN_N)) return false;
  if (cs < pairs || (cs & 15u) != 0 || !tri_i8_80::triInF8KernelReady()) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if ((((uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15u) != 0u) return false;
  const uint8_t* packed = triInI8_80Pack(pre);
  if (!packed) return false;
  tri_i8_80::TriInRunParams rp{};
  rp.X = X;
  rp.mask = mask;
  rp.stats = stats;
  rp.lnW = stats ? W("w/" + pre + ".layer_norm_in.weight") : nullptr;
  rp.lnB = (stats && hasW("w/" + pre + ".layer_norm_in.bias")) ? W("w/" + pre + ".layer_norm_in.bias") : nullptr;
  rp.packed = packed;
  rp.a = nullptr;
  rp.b = nullptr;
  rp.t2 = t2;
  rp.pp = pairs;
  rp.cs = cs;
  rp.gn = gn;
  rp.gnp = gnp;
  rp.nGroups = 0;
  rp.a8 = a8;
  rp.b8 = b8;
  rp.abScale = abScale;
  rp.transposeAB = transposeAB ? 1 : 0;
  return tri_i8_80::launchTriInF8(rp, STREAM);
}
#endif
#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
inline bool triInI8_80RunGateU8(const half* X, const float* mask, const std::string& pre, half* a, half* b, uint8_t* t2u8,
                                size_t pairs, size_t cs, const float2* stats, unsigned gn, unsigned gnp) {
  if (!triInI8_80Available(tri_i8_80::TRI_C, tri_i8_80::TRI_H)) return false;
  if (pairs < tri_i8_80::TRI_IN_MIN_PAIRS || (gn != 0u && gn < (unsigned)tri_i8_80::TRI_IN_MIN_N)) return false;
  if (cs < pairs || (cs & 7u) != 0 || !tri_i8_80::triInGateU8KernelReady()) return false;
  if ((((uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2u8) & 15u) != 0u) return false;
  const uint8_t* packed = triInI8_80Pack(pre);
  if (!packed) return false;
  tri_i8_80::TriInRunParams rp{};
  rp.X = X;
  rp.mask = mask;
  rp.stats = stats;
  rp.lnW = stats ? W("w/" + pre + ".layer_norm_in.weight") : nullptr;
  rp.lnB = (stats && hasW("w/" + pre + ".layer_norm_in.bias")) ? W("w/" + pre + ".layer_norm_in.bias") : nullptr;
  rp.packed = packed;
  rp.a = a;
  rp.b = b;
  rp.t2 = nullptr;
  rp.t2u8 = t2u8;
  rp.pp = pairs;
  rp.cs = cs;
  rp.gn = gn;
  rp.gnp = gnp;
  rp.nGroups = 0;
  rp.a8 = nullptr;
  rp.b8 = nullptr;
  rp.abScale = 1.f;
  rp.transposeAB = 0;
  return tri_i8_80::launchTriInGateU8(rp, STREAM);
}

#if LF_RFD4P_CONTR_FP8_SM89
inline bool triInI8_80RunF8GateU8(const half* X, const float* mask, const std::string& pre, uint8_t* a8, uint8_t* b8, uint8_t* t2u8,
                                  size_t pairs, size_t cs, const float2* stats, unsigned gn, unsigned gnp,
                                  float abScale, bool transposeAB) {
  if (!triInI8_80Available(tri_i8_80::TRI_C, tri_i8_80::TRI_H)) return false;
  if (pairs < tri_i8_80::TRI_IN_MIN_PAIRS || (gn != 0u && gn < (unsigned)tri_i8_80::TRI_IN_MIN_N)) return false;
  if (cs < pairs || (cs & 15u) != 0 || !tri_i8_80::triInF8GateU8KernelReady()) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if ((((uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2u8) & 15u) != 0u) return false;
  const uint8_t* packed = triInI8_80Pack(pre);
  if (!packed) return false;
  tri_i8_80::TriInRunParams rp{};
  rp.X = X;
  rp.mask = mask;
  rp.stats = stats;
  rp.lnW = stats ? W("w/" + pre + ".layer_norm_in.weight") : nullptr;
  rp.lnB = (stats && hasW("w/" + pre + ".layer_norm_in.bias")) ? W("w/" + pre + ".layer_norm_in.bias") : nullptr;
  rp.packed = packed;
  rp.a = nullptr;
  rp.b = nullptr;
  rp.t2 = nullptr;
  rp.t2u8 = t2u8;
  rp.pp = pairs;
  rp.cs = cs;
  rp.gn = gn;
  rp.gnp = gnp;
  rp.nGroups = 0;
  rp.a8 = a8;
  rp.b8 = b8;
  rp.abScale = abScale;
  rp.transposeAB = transposeAB ? 1 : 0;
  return tri_i8_80::launchTriInF8GateU8(rp, STREAM);
}
#endif
#endif
#endif

}  // namespace rfd4p

// triout8_12_host.cuh - Host cache & dispatcher for LF_RFD4P_TRIOUT8_SM12.
#pragma once
#include "triout8_12.h"
#if LF_RFD4P_TRIOUT8_SM12
#include <mutex>
#include <utility>

namespace rfd4p {

inline bool triOut8_12Enabled() {
  return !proc().noFp8 && !proc().f32 && fp8Tensor();
}

inline const triout8_12::PackedW* triOut8_12Weights(int dev, const std::string& wzName, bool capturing) {
  static std::mutex cacheMu;
  static std::map<std::pair<int, std::string>, triout8_12::PackedW> cache;
  static cudaStream_t packSide[64]{};
  static bool hooked = false;
  std::lock_guard<std::mutex> lk(cacheMu);
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      std::lock_guard<std::mutex> flk(cacheMu);
      int prevDev = -1;
      const bool havePrev = (cudaGetDevice(&prevDev) == cudaSuccess);
      if (!havePrev) (void)cudaGetLastError();
      int curDev = prevDev;
      bool changed = false;
      auto setOwner = [&](int d) -> bool {
        if (d == curDev) return true;
        if (cudaSetDevice(d) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        curDev = d;
        return true;
      };
      for (auto& [k, v] : cache) {
        if (!setOwner(k.first)) continue;
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
        changed = true;
      }
      cache.clear();
      for (int d = 0; d < 64; ++d) {
        if (!packSide[d]) continue;
        if (!setOwner(d)) continue;
        if (cudaStreamDestroy(packSide[d]) != cudaSuccess) (void)cudaGetLastError();
        packSide[d] = nullptr;
      }
      if (havePrev && curDev != prevDev) {
        if (cudaSetDevice(prevDev) != cudaSuccess) (void)cudaGetLastError();
      }
      if (changed) ++MEM_GEN;
    });
    hooked = true;
  }
  const auto key = std::make_pair(dev, wzName);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  constexpr size_t WANT = (size_t)triout8_12::C_OUT * (size_t)triout8_12::C_IN;
  if (!hasW(wzName) || lenW(wzName) != WANT) return nullptr;
  const float* wz = W(wzName);
  triout8_12::PackedW pw{};
  const size_t w8Bytes = WANT;
  const size_t sfBytes = (size_t)(triout8_12::C_OUT / 64) * (triout8_12::C_IN / 64) * 8u * sizeof(uint4);
  auto allocPair = [&]() -> bool {
    if (keptMalloc(&pw.w8, w8Bytes) != cudaSuccess || !pw.w8) { (void)cudaGetLastError(); return false; }
    ++MEM_GEN;
    if (keptMalloc(&pw.sfW, sfBytes) != cudaSuccess || !pw.sfW) {
      (void)cudaGetLastError();
      CK(lfFree(pw.w8));
      ++MEM_GEN;
      return false;
    }
    ++MEM_GEN;
    return true;
  };
  if (capturing) {
    CaptureRelaxed scope;
    if (!packSide[dev] && cudaStreamCreateWithFlags(&packSide[dev], cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    if (!allocPair()) return nullptr;
    if (!triout8_12::packWeights(wz, pw.w8, pw.sfW, pw, packSide[dev])) {
      CK(lfFree(pw.w8)); CK(lfFree(pw.sfW)); ++MEM_GEN;
      return nullptr;
    }
    if (cudaStreamSynchronize(packSide[dev]) != cudaSuccess) {
      (void)cudaGetLastError();
      CK(lfFree(pw.w8)); CK(lfFree(pw.sfW)); ++MEM_GEN;
      return nullptr;
    }
  } else {
    if (!allocPair()) return nullptr;
    if (!triout8_12::packWeights(wz, pw.w8, pw.sfW, pw, STREAM)) {
      CK(lfFree(pw.w8)); CK(lfFree(pw.sfW)); ++MEM_GEN;
      return nullptr;
    }
  }
  return &cache.emplace(key, pw).first->second;
}

template <class TN>
inline bool triOut8_12Run(const half* xT, const float* lnOutW, const float* lnOutB,
                          const std::string& wzName, const float* zBias, const half* gate,
                          const float* pairMask, half* z, TN* nextNorm, const float* nextW,
                          const float* nextB, float2* nextStats, size_t rows, size_t ps,
                          int cZ, int cH, unsigned gn, unsigned gnp, const uint8_t* gateU8 = nullptr) {
  if (!triOut8_12Enabled() || cH != triout8_12::C_IN || cZ != triout8_12::C_OUT) return false;
  if (rows == 0 || ps < rows || (ps & 7u) != 0u) return false;
  if (nextNorm == nullptr && !nextStats) return false;
  constexpr bool isF8 = std::is_same_v<TN, F8>;
  constexpr bool isH = std::is_same_v<TN, half>;
  if constexpr (!isF8 && !isH) {
    if (nextNorm != nullptr) return false;
  }
  if ((((uintptr_t)xT | (uintptr_t)(gate ? (const void*)gate : (const void*)gateU8) | (uintptr_t)z) & 15u) != 0u) return false;
  if (nextNorm && (((uintptr_t)nextNorm) & (isF8 ? 3u : 7u)) != 0u) return false;
  if (nextStats && (((uintptr_t)nextStats) & 7u) != 0u) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const bool capturing = capturingNow();
  if (!triout8_12::ready(capturing)) return false;
  const triout8_12::PackedW* pw = triOut8_12Weights(dev, wzName, capturing);
  if (!pw) return false;
  return triout8_12::launch(*pw, xT, lnOutW, lnOutB, zBias, gate, pairMask, z,
                            nextNorm, isF8, nextW, nextB, nextStats, rows, ps, gn, gnp, STREAM, gateU8);
}

}  // namespace rfd4p
#endif

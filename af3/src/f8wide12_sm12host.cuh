// f8wide12_sm12host.cuh - Host dispatcher, capture-safe weight cache, runtime toggle, and buffer packing for f8wide12_sm12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_WIDE_F8_SM12 != 0 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "f8wide12_sm12.h"
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)

namespace f8w12 {

inline int runtimeMask() {
#if LF_WIDE_F8_SM12_ENV
  static const int mask = [] {
    const char* v = std::getenv("LF_WIDE_F8_SM12");
    if (!v) return LF_WIDE_F8_SM12;
    if (v[0] < '0' || v[0] > '3' || v[1] != '\0') return 0;
    return ((int)(v[0] - '0') & LF_WIDE_F8_SM12);
  }();
  return mask;
#else
  return LF_WIDE_F8_SM12;
#endif
}

inline bool isConfPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0;
}

struct PackedW {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW64{};
  const half* wSrc = nullptr;
  int K = 0, N = 0;
};

struct PackedB {
  half* wbT = nullptr;
  const half* wSrc = nullptr;
  int C = 0, heads = 0;
};

inline unsigned* resolveOvf() {
  unsigned* ovf = fl90::pvOvfSlot();
  if (!ovf) ovf = capturingNow() ? nullptr : fl90::pvOvfDev();
  return ovf;
}

// A cold miss must be able to decline before the producer is selected.
// keptMalloc already retries after trimming idle storage. Keep all other errors fatal.
template <class T>
inline bool tryPackAlloc(T** dst, size_t bytes) {
  const cudaError_t status = keptMalloc(dst, bytes);
  if (status == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    return false;
  }
  CK(status);
  return true;
}

inline const PackedW* packedWeights(const std::string& key, const half* W, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == W && it->second.K == K && it->second.N == N)
    return &it->second;
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.w8) CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  PackedW p{};
  p.wSrc = W; p.K = K; p.N = N;
  if (!tryPackAlloc(&p.w8, (size_t)nT * 128u * (size_t)K)) return nullptr;
  if (!tryPackAlloc(&p.sfW, (size_t)nT * (size_t)nk64 * 128u * sizeof(uint16_t))) {
    CK(lfFree(p.w8));
    return nullptr;
  }
  if (!encodeWeightMap64(&p.tmW64, p.w8, K, N) || !packWeights(W, p.w8, p.sfW, K, N, ovf, STREAM)) {
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  CK(cudaGetLastError());
  return &(cache[key] = p);
}

inline const PackedB* packedBias(const std::string& key, const half* Wb, int C, int heads, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedB> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.wbT) CK(lfFree(v.wbT));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wb && it->second.C == C && it->second.heads == heads)
    return &it->second;
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.wbT) CK(lfFree(it->second.wbT));
    cache.erase(it);
  }
  const int hPad = (C == 256) ? 8 : 12;
  PackedB pb{};
  pb.wSrc = Wb; pb.C = C; pb.heads = heads;
  if (!tryPackAlloc(&pb.wbT, (size_t)hPad * (size_t)C * sizeof(half))) return nullptr;
  if (!packBiasWeights(Wb, pb.wbT, C, heads, hPad, ovf, STREAM)) {
    CK(lfFree(pb.wbT));
    return nullptr;
  }
  CK(cudaGetLastError());
  return &(cache[key] = pb);
}

// Each cf-af3 rank stays on one GPU (multigpu.cuh selects it after fork).
// ready() caches by device. The packed weight and bias caches above rely on
// the rank's device staying fixed for the lifetime of their allocations.
inline bool eligibleStatic(const std::string& pre, const float* pair, int n, int C, int Wd, int heads, int D,
                           bool tr, bool hasOutBias, bool hasMask) {
  const int mask = runtimeMask();
  if (!mask) return false;
  const bool cOk = ((mask & 1) && C == 256 && heads == 8) || ((mask & 2) && C == 384 && heads == 12);
  if (!cOk || D != 32 || Wd <= 0 || Wd > 16384 || Wd != heads * D) return false;
  if (!PAIR16 || !fp8Tensor() || !lfmath::allowApprox() || !approxAllowed(2)) return false;
  if ((ccOf() != 120 && ccOf() != 121) || gemm16Sms() < LF_WIDE_F8_SM12_MIN_SMS) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (n < LF_WIDE_F8_SM12_MIN_N || n > INT_MAX - 63) return false;
  if (hasOutBias || hasMask || FLASH_QHI || FLASH_QLO) return false;
  if (!pair || (((uintptr_t)pair) & 15u) != 0) return false;
  if (!(!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT)) return false;
  if ((((uintptr_t)W(pre + ".actNormScale") | (uintptr_t)W(pre + ".actNormOffset")) & 7u) != 0) return false;
  if (hasW(pre + ".gatingQueryBias") && (((uintptr_t)W(pre + ".gatingQueryBias")) & 7u) != 0) return false;
  const std::string qk = qkvgWeight(pre, C, Wd, true);
  if (lenW(qk) != (size_t)C * (size_t)(4 * Wd)) return false;
  const std::string bp = pre + ".pairBiasProjection";
  if (!hasW(bp) || lenW(bp) != (size_t)C * (size_t)heads) return false;
  if (Wd <= 0 || Wd > 16384 || !ready(STREAM)) return false;
  unsigned* ovf = resolveOvf();
  if (!ovf) return false;
  return packedWeights(pre + ".f8w12", Wh(qk), C, 4 * Wd, ovf) != nullptr &&
         packedBias(pre + ".f8wb12", Wh(bp), C, heads, ovf) != nullptr;
}

inline bool armBuf(half* qkvgOut, size_t rows, int n, int Wd, float qScale8, F8WideBuf& out) {
  out = {};
  if (!qkvgOut || (((uintptr_t)qkvgOut) & 15u) != 0 || rows == 0 || n <= 0 || Wd <= 0) return false;
  const size_t prs = rows * (size_t)n;
  if (prs / (size_t)n != rows) return false;
  const int nk = (n + 63) & ~63;
  auto aln = [](size_t x) -> size_t { return x > SIZE_MAX - 255u ? SIZE_MAX : ((x + 255u) & ~(size_t)255u); };
  if (prs > SIZE_MAX / ((size_t)4 * (size_t)Wd * sizeof(half))) return false;
  if (rows > SIZE_MAX / (size_t)Wd || rows * (size_t)Wd > SIZE_MAX / ((size_t)2 * (size_t)nk)) return false;
  const size_t cap = prs * (size_t)4 * (size_t)Wd * sizeof(half);
  const size_t qSz = aln(prs * (size_t)Wd);
  const size_t gSz = aln(prs * (size_t)Wd * sizeof(half));
  const size_t kvSz = aln(rows * (size_t)Wd * (size_t)nk * 2u);
  if (qSz == SIZE_MAX || gSz == SIZE_MAX || kvSz == SIZE_MAX) return false;
  if (qSz > cap || gSz > cap - qSz || kvSz > cap - qSz - gSz) return false;
  uint8_t* b = reinterpret_cast<uint8_t*>(qkvgOut);
  out.q8 = b;
  out.g16 = reinterpret_cast<half*>(b + qSz);
  out.kv8 = b + qSz + gSz;
  out.nk = nk;
  out.qScale8 = qScale8;
  return true;
}

inline bool runProducer(const std::string& pre, const float* pair,
                        const float* lnScale, const float* lnOffset,
                        const half* Wqkvg, const float* gateBias,
                        const F8WideBuf& outBuf,
                        const half* Wb, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                        int n, size_t r0, size_t rows, int C, int Wd, bool tr, bool fuseBias) {
  if (Wd <= 0 || Wd > 16384 || !ready(STREAM)) return false;
  unsigned* ovf = resolveOvf();
  if (!ovf) return false;
  const PackedW* pw = packedWeights(pre + ".f8w12", Wqkvg, C, 4 * Wd, ovf);
  if (!pw) return false;
  const PackedB* pb = nullptr;
  if (fuseBias) {
    pb = packedBias(pre + ".f8wb12", Wb, C, heads, ovf);
    if (!pb) return false;
  }
  const bool ok = launchGridIn(C, tr, fuseBias, pair, lnScale, lnOffset, &pw->tmW64, pw->sfW, gateBias,
                               outBuf, pb ? pb->wbT : nullptr, biasOut, heads, biasStride, biasSwap, biasScale,
                               n, r0, rows, 4 * Wd, Wd, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runConsumer(const F8WideBuf& inBuf, const half* bias, int biasStride, __nv_bfloat16* out,
                        int n, int heads, size_t rows, int sw, size_t outRowStride, size_t outPosStride) {
  unsigned* ovf = resolveOvf();
  return launchAttn(inBuf, bias, biasStride, out, n, heads, rows, sw, outRowStride, outPosStride, ovf, STREAM);
}

} // namespace f8w12

#endif

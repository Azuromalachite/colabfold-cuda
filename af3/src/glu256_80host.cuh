// glu256_80host.cuh - Host dispatch, load-time readiness/pre-pack, and capture-safe LF_TLS
// packed-weight cache for glu256_80_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_GLU256_80 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "glu256_80.h"
#if LF_GLU256_80 && defined(LF_AF3_MAIN_TU)
namespace glu256_80 {

// (the output weights in the pair's own type, straight from the file's numbers, as the older kernels take them)
#if LF_PAIR_FP16
inline const OutW* outWeight(const std::string& k) { return Wh(k); }
#else
inline const OutW* outWeight(const std::string& k) { return Wbf(k); }
#endif

struct PackedEntry {
  uint16_t* pk = nullptr;
  const half* w1 = nullptr;
  const void* w2 = nullptr;
  int I = 0;
};

inline bool ensureReady() {
  static LF_TLS int state = -1;
  // (not an A100, whose own 256-channel transition is the faster: Protenix-2's and Chai-1's trunks 0.8 to 0.9% longer with this one there,
  // at 400 and 1,000 tokens; an RTX PRO 6000's 2.5 to 5% shorter)
  if (ccOf() == 80) return false;
  if (state < 0) {
    CaptureRelaxed scope;
    state = ready() ? 1 : 0;
  }
  return state > 0;
}

inline const uint16_t* packedWeights(const std::string& key, const half* W1, const OutW* W2, int I) {
  static LF_TLS std::map<std::string, PackedEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.pk) CK(lfFree(kv.second.pk));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.I == I)
    return it->second.pk;
  CaptureRelaxed scope;
  if (it != cache.end()) {
    if (it->second.pk) CK(lfFree(it->second.pk));
    cache.erase(it);
  }
  PackedEntry e;
  e.w1 = W1; e.w2 = W2; e.I = I;
  // (no room: kept as a no, so every pass takes the older kernels)
  if (keptMalloc(&e.pk, packedBytes(I)) != cudaSuccess) { (void)cudaGetLastError(); e.pk = nullptr; return (cache[key] = e).pk; }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    pack(W1, W2, e.pk, I, STREAM);
  } else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    pack(W1, W2, e.pk, I, side);
    CK(cudaStreamSynchronize(side));
  }
  return (cache[key] = e).pk;
}

// Probe readiness once at load (and re-warm packed weights after any FORGET_HOOKS cache clear
// before CUDA graph capture) so cold, --serve, eager, capture, and replay are always identical.
inline void prepare(const std::string& model = "") {
  if (hopperKernels() || !bf16Kernels() || (int8Asked() && smHolds(3, ti8f::smem()))) return;
#if LF_TRANS_WIDE_ADA
  if (trans_wide_ada::enabled()) return;
#endif
  static const std::string kSuf = ".pairTransition.transition1";
  std::vector<std::string> pres;
  for (const auto& kv : M.index) {
    const std::string& name = kv.first;
    if (name.size() > kSuf.size() && name.compare(name.size() - kSuf.size(), kSuf.size(), kSuf) == 0) {
      pres.push_back(name.substr(0, name.size() - 12));  // strip ".transition1"
    }
  }
  for (const std::string& pre : pres) {
    if (isDeadTransition(pre)) continue;
    const std::string n1 = pre + ".transition1", n2 = pre + ".transition2", ns = pre + ".inputLayerNormScale";
    if (!M.has(n2) || !M.has(ns) || lenW(ns) != 256u) continue;
    const size_t w1 = lenW(n1), w2 = lenW(n2);
    if (w1 % 512u != 0) continue;
    const int I = (int)(w1 / 512u);
    if (I < 16 || (I & 15) != 0 || w2 != (size_t)I * 256u) continue;
#if LF_MXFP8_WIDE_SM12 && LF_MXFP8_WIDE256_SM12 && defined(LF_AF3_MAIN_TU)
    if (!lastTrunkTransition(pre) && mx8w12::covers256(pre, I, model)) continue;
#endif
    // (asked only for a transition of this width: a build for narrow models has no such kernel, and its ready() stops)
    if (!ensureReady()) return;
    packedWeights(pre, Wh(n1), outWeight(n2), I);
  }
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  if (!PAIR16 || C != 256 || I < 16 || (I & 15) != 0 || rows < 1024) return false;
  if (hopperKernels() || !bf16Kernels() || !ensureReady()) return false;
  if (lenW(pre + ".transition2") != (size_t)I * 256u || lenW(pre + ".inputLayerNormScale") != 256u || lenW(pre + ".inputLayerNormOffset") != 256u) return false;
  const uint16_t* pk = packedWeights(pre, Wh(pre + ".transition1"), outWeight(pre + ".transition2"), I);
  if (!pk) return false;
  return launch(x, dst, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), pk, rows, I, STREAM);
}

}  // namespace glu256_80
#endif

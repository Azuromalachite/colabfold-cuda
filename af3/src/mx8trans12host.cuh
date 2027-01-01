// mx8trans12host.cuh - host dispatcher and per-weight cache for mx8Trans12K (mx8trans12_tu.cu).
// Included inside pairtrack.cuh when LF_AF3_MAIN_TU is defined and LF_MXFP8_TRANS_SM12 != 0.
#pragma once
#include "mx8trans12.h"
#if LF_MXFP8_TRANS_SM12
namespace mx8tr12 {
struct Packed { uint8_t* img = nullptr; const half* w1 = nullptr; const half* w2 = nullptr; int I = 0; };
inline const uint8_t* weights(const std::string& key, const half* W1, const half* W2, int I) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p.img) CK(cudaFreeAsync(p.img, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.I == I) return it->second.img;
  if (capturingNow()) return nullptr;
  if (it != cache.end()) { if (it->second.img) CK(cudaFreeAsync(it->second.img, STREAM)); cache.erase(it); }
  const size_t bytes = (size_t)(I / NC) * STG;
  uint8_t* img = poolAllocT<uint8_t>(bytes);
  packWeights(W1, W2, img, I, STREAM, fl90::pvOvfSlot());
  pdlMarkPack();
  Packed p; p.img = img; p.w1 = W1; p.w2 = W2; p.I = I;
  cache[key] = p;
  return img;
}

inline bool run(float* x, size_t rows, int C_in, int I, const std::string& pre) {
  // Runs on sm_120 / sm_121 (RTX 5090 / RTX PRO 6000 / DGX Spark GB10) when --fp8 is active (fp8Tensor()), C=128, I%32==0.
  // LF_MXFP8_TRANS_SM12==1: MXFP8_TRANS_MODEL (plain --fp8, and --fp8 --approx when LF_MXFP8_TRANS_SM12_APPROX=1); ==2: `--fp8 --approx` only, any model.
  if (!fp8Tensor() || (ccOf() != 120 && ccOf() != 121) || C_in != C || I <= 0 || (I % NC) != 0 || rows == 0 || !x || !fitsSmem(SMEM))
    return false;
#if LF_MXFP8_TRANS_SM12 == 1
  if (!MXFP8_TRANS_MODEL || (lfmath::allowApprox() && !LF_MXFP8_TRANS_SM12_APPROX)) return false;
#elif LF_MXFP8_TRANS_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (((uintptr_t)x) & (PAIR16 ? 7 : 15)) return false;
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  const uint8_t* img = weights(pre + ".mx8tr12", W1, W2, I);
  if (!img) return false;
  fl90::PV_HACC_USED = true;
  // (pairformerBlockAt asked for the single track's pair logits: arm() first joins the stream that may still read the last block's)
  const bool heads = LF_TRANS_HEADS && LF_MXFP8_TRANS_HEADS && PAIR16 && TRANS_HEADS.arm && rows == TRANS_HEADS.rows && !TRANS_HEADS.made;
  if (heads) TRANS_HEADS.arm();
  const Heads hd{TRANS_HEADS.scale, TRANS_HEADS.offset, TRANS_HEADS.w, TRANS_HEADS.out};
  launch(PAIR16, x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), img, rows, I, ovf, STREAM, heads ? &hd : nullptr);
  if (heads) TRANS_HEADS.made = true;
  return true;
}

#if LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16
struct GoutFuse {
  bool want = false;
  size_t doneRows = 0;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const uint8_t* wimg = nullptr;
  int I = 0;
  unsigned* pvOvf = nullptr;
  const float* hScale = nullptr;
  const float* hOffset = nullptr;
  const half* Wh = nullptr;
  float* hOut = nullptr;
};
inline LF_TLS GoutFuse GOUT_FUSE;

// Per-device thread-local readiness + overflow flag for goutMx8Trans12K (never probes or allocates during graph capture).
inline bool readyGoutDev(unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached || state < 0) {
    if (capturingNow()) return false;
    state = readyGout() ? 1 : 0;
    ovf = state ? fl90::pvOvfDev() : nullptr;
    if (!ovf) state = 0;
    devCached = dev;
  }
  ovfOut = ovf;
  return state == 1;
}
#endif
}  // namespace mx8tr12
#endif

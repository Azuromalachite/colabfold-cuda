// --fast: BioEmu2's pair track on ef2's fused 256-channel kernels (af3's fused256.cuh, tricontract.cuh -
// the f16/bf16 forms ESMFold2's trunk runs, through ef2's triangle256 / transition256 / triangleFast /
// transitionFast). Boltz-2's TriangleMultiplicationFull and ESMFold2's trunk triangle are one computation in two
// layouts, so each block's weights are re-laid once, as derived device weights under "f/be2/<block>/...":
//   projection, gate   [C, 2C] (in, out), a and b INTERLEAVED per channel (column 2ch is a's ch, 2ch + 1 b's), from
//                      p_in / g_in [2C, C] (out, in) whose rows [0, C) are a and [C, 2C) b
//   outputProjection, gatingLinear [C, C] (in, out): p_out^T, g_out^T;  LN in / out as leftNormInput / centerNorm
//   transition1 [C, 2I] = [fc1^T | fc2^T] (the SwiGLU's [gate | value]), transition2 [I, C] = fc3^T
// 🔴 THE INCOMING TRIANGLE SWAPS a AND b: ef2's incoming is sum_k a[k][j] b[k][i] and Boltz's sum_k a[k][i] b[k][j],
// so the incoming block's "a" is BioEmu2's b. The outgoing one (sum_k a[i][k] b[j][k]) is the same in both.
#pragma once
#include "../../af3/src/kshard.h"
// The fused 256-channel pair kernels from 80 tokens, as ESMFold2 took them before its small-pair forms: BioEmu2's
// trunk at 68 tokens is faster unfused (1.30 s against 1.375 for five samples on an A100), so ESMFold2's 60 is not taken.
constexpr int BIOEMU2_FUSED_MIN = 80;
#include "trunk.cuh"
// (declared for ef2's streamed z_init, which this port never calls: ESMFold2's language-model shim is not here)
int lmPairBlock(int T, int P);
void lmPairRows(const float* s, int T, int P, int i0, int b, float* o);
#include "../../ef2/src/trunk.cuh"

namespace be2 {

// dst[k][2ch + s] = __float2half(src[(sideOf(s)) * C + ch][k])   (src [2C, C] torch-layout; sideOf swaps for the incoming block)
__global__ void interleaveHalfK(const float* __restrict__ src, half* __restrict__ dst, int C, bool swap)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C)), ch = o >> 1, s = o & 1;
  int side = swap ? 1 - s : s;
  dst[t] = __float2half(src[((size_t)side * C + ch) * C + k]);
}
#else
;
#endif
// ...and in f32, for triangleBlockedEf2 (the blocked form where the fused blocks are not taken), which derives its
// operands from ef2's f32 "projection" and "gate"
__global__ void interleaveFloatK(const float* __restrict__ src, float* __restrict__ dst, int C, bool swap)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C)), ch = o >> 1, s = o & 1;
  int side = swap ? 1 - s : s;
  dst[t] = src[((size_t)side * C + ch) * C + k];
}
#else
;
#endif
// dst[k][o] (in, out) = __float2half(src[o][k]) (out, in), into a column slice [col0, col0 + out) of a row `ld` wide
__global__ void transposeColsHalfK(const float* __restrict__ src, half* __restrict__ dst, int out, int in, int ld, int col0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)out * in) return;
  int k = (int)(t / out), o = (int)(t % out);
  dst[(size_t)k * ld + col0 + o] = __float2half(src[(size_t)o * in + k]);
}
#else
;
#endif
// dst[k][0..I-1] = src1[0..I-1][k], dst[k][I..2I-1] = src2[0..I-1][k] in one pass
__global__ void transposeCols2HalfK(const float* __restrict__ src1, const float* __restrict__ src2,
                                    half* __restrict__ dst, int I, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * I) return;
  int k = (int)(t / (2 * I)), o = (int)(t % (2 * I));
  const float* src = (o < I) ? src1 : src2;
  int oi = (o < I) ? o : (o - I);
  dst[t] = __float2half(src[(size_t)oi * C + k]);
}
#else
;
#endif
// Allocate derived trunk weights from wpool<half> directly into WH (instead of 676 individual cudaMalloc + toHalfK calls)
// and alias 1D LayerNorm scale/offset vectors directly to their existing device pointers without copying.
inline void deriveHalfWeight(const std::string& key, const std::function<void(half*)>& fill, size_t n) {
  std::string fk = "f/" + key;
  if (WH.count(fk)) return;
  half* d = wpool<half>(n);
  fill(d);
  WH[fk] = d;
  WLEN[fk] = n;
}
inline void aliasWeight(const std::string& key, const float* src, size_t n) {
  std::string fk = "f/" + key;
  if (WF.count(fk)) return;
  viewWeight(fk, src, n);
}
// the ef2-layout name prefix of a BioEmu2 triangle (prefix e.g. ".../pairmixer_module/layers/tri_mul_out/", layer l)
inline std::string ef2Triangle(const std::string& p, int l, bool incoming) {
  const int C = 256;
  const std::string Tn = "be2/" + p + std::to_string(l) + "/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  deriveHalfWeight(Tn + "projection", [&](half* d) { interleaveHalfK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(w("p_in/weight"), d, C, incoming); }, (size_t)C * 2 * C);
  deriveHalfWeight(Tn + "gate", [&](half* d) { interleaveHalfK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(w("g_in/weight"), d, C, incoming); }, (size_t)C * 2 * C);
  deriveHalfWeight(Tn + "outputProjection", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * C), 256, 0, STREAM>>>(w("p_out/weight"), d, C, C, C, 0); }, (size_t)C * C);
  deriveHalfWeight(Tn + "gatingLinear", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * C), 256, 0, STREAM>>>(w("g_out/weight"), d, C, C, C, 0); }, (size_t)C * C);
  for (auto [mine, theirs] : std::initializer_list<std::pair<const char*, const char*>>{std::pair<const char*, const char*>{"norm_in/weight", "leftNormInputScale"}, {"norm_in/bias", "leftNormInputOffset"},
                              {"norm_out/weight", "centerNormScale"}, {"norm_out/bias", "centerNormOffset"}}) {
    aliasWeight(Tn + theirs, w(mine), C);
  }
  return Tn;
}
inline std::string ef2Transition(const std::string& p, int l) {
  const int C = 256;
  const int I = dimP(p + "fc1/weight", 1);
  const std::string Tn = "be2/" + p + std::to_string(l) + "/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  deriveHalfWeight(Tn + "transition1", [&](half* d) {
    transposeCols2HalfK<<<blocks((size_t)C * 2 * I), 256, 0, STREAM>>>(w("fc1/weight"), w("fc2/weight"), d, I, C);
  }, (size_t)C * 2 * I);
  deriveHalfWeight(Tn + "transition2", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * I), 256, 0, STREAM>>>(w("fc3/weight"), d, C, I, C, 0); }, (size_t)I * C);
  // (ef2 reads the widths off the tensors' dims)
  M.index["f/" + Tn + "transition2#0"] = Entry{'m', 0, 0, (double)I, 0};
  M.index["f/" + Tn + "transition2#1"] = Entry{'m', 0, 0, (double)C, 0};
  M.index["f/" + Tn + "transition1#0"] = Entry{'m', 0, 0, (double)C, 0};
  M.index["f/" + Tn + "transition1#1"] = Entry{'m', 0, 0, (double)(2 * I), 0};
  for (auto [mine, theirs] : std::initializer_list<std::pair<const char*, const char*>>{std::pair<const char*, const char*>{"norm/weight", "inputLayerNormScale"}, {"norm/bias", "inputLayerNormOffset"}}) {
    aliasWeight(Tn + theirs, w(mine), C);
  }
  return Tn;
}
// Persistent dedicated device buffer (not in scratchPool, so releaseScratch() before the denoiser never reclaims or
// aliases it) for triangleFast's all-ones pair mask; triangle256 takes mask = nullptr directly (triIn256K treats a
// null mask as all-ones without global memory loads).
__global__ void fillOnesK(float* x, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = 1.f;
}
#else
;
#endif
inline const float* pairOnes(size_t P) {
  static float* ones = nullptr;
  static size_t cap = 0;
  if (P > cap) {
    if (ones) CK(cudaFree(ones));
    cap = std::max<size_t>(P, 256 * 1024);
    ones = dalloc(cap);
    fillOnesK<<<blocks(cap), 256, 0, STREAM>>>(ones, cap);
  }
  return ones;
}
// the fast block pieces (ef2's own choice of form by size)
inline void trimulFast(float* z, const std::string& p, int l, bool outgoing) {
  const int T = D_.T, C = 256;
  const std::string Tn = ef2Triangle(p, l, !outgoing);
  // ef2Triangle packs only half weights. Both calls to the plain blocked
  // form need the interleaved float projection and gate.
  auto blocked = [&] {
    const char* names[2][2] = {{"projection", "p_in/weight"}, {"gate", "g_in/weight"}};
    for (auto& [name, src] : names) {
      if (WF.count("f/" + Tn + name)) continue;
      float* d = wpool<float>((size_t)C * 2 * C);
      interleaveFloatK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(PL(p + src, l), d, C, !outgoing);
      deviceWeight("f/" + Tn + name, d, (size_t)C * 2 * C);
    }
    triangleBlockedEf2(z, nullptr, T, C, Tn, outgoing);
  };
  // Below sm_75 the fused kernel emulates its matrix instructions. The
  // unfused form needs thirteen planes against five in the old estimate.
  // Decide before the short-pair branch releases MSA scratch. Credit only
  // storage this shape can reuse, even across jobs of different sizes.
  if (T >= BIOEMU2_FUSED_MIN && m8Runnable()) {
    const int Lp = (T + 7) / 8 * 8;
    const size_t h = (size_t)T * T * C * sizeof(half);
    const size_t hp = (size_t)Lp * Lp * C * sizeof(half);
    const bool fits = roomFor(4 * hp + 9 * h, {
      {"ftri.a", hp}, {"ftri.b", hp}, {"ftri.prod", 2 * hp}, {"ftri.xn", h},
      {"ftri.pg", 5 * h}, {"ftri.cn", h}, {"ftri.out", 2 * h}
    });
    if (proc().mem) fprintf(stderr, "  memory triangle T=%d: %s\n", T,
                            fits ? "unfused triangleFast (roomFor yes)" : "blocked fallback (roomFor no)");
    if (fits) triangleFast(z, pairOnes((size_t)T * T), T, C, Tn, outgoing);
    else blocked();
    return;
  }
  if (shortPair((size_t)T * T, C)) {
    int Lp = (T + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    if (!roomFor(5 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" })) {
      releaseScratch({ "ftri.", "ftr.", "be2.pwa.", "be2.opm.", "be2.tr.", "be2.ie.", "be2.cl.", "be2.pt.", "be2.zi." });
      if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && bf16Mma()) {
        triangleBlockedFusedEf2(z, nullptr, T, C, Tn, outgoing);
      } else {
        blocked();
      }
      return;
    }
  }
  if (T >= BIOEMU2_FUSED_MIN && fused256Fits()) triangle256(z, nullptr, T, C, Tn, outgoing, "", true);   // (true: no padded size, which the room check above does not count)
  else triangleFast(z, pairOnes((size_t)T * T), T, C, Tn, outgoing);
}
inline void pairTransitionFast(float* z, const std::string& p, int l) {
  const int T = D_.T, C = 256;
  const std::string Tn = ef2Transition(p, l);
  if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && !m8Runnable()) transition256(z, (size_t)T * T, C, Tn);
  else transitionFast(z, (size_t)T * T, C, Tn);
}

#if LF_BE2_PAIR16
inline std::string ef2Transition16(const std::string& p, int l) {
  const std::string Tn = ef2Transition(p, l);
  const int I = dimP(p + "fc1/weight", 1);
  if (be2_pair16::needsTransition2F32(hopperKernels(), I, tri90::TI)) {
    const std::string fk2 = "f/" + Tn + "transition2";
    if (!WF.count(fk2)) {
      const int C = 256;
      float* d = wpool<float>((size_t)I * C);
      be2_pair16::transposeColsFloat(PL(p + "fc3/weight", l), d, C, I, STREAM);
      viewWeight(fk2, d, (size_t)I * C);
    }
  }
  return Tn;
}

inline be2_pair16::TrunkConfig buildPair16Config(int T, int C, bool fitsWhole = true) {
  be2_pair16::TrunkConfig cfg{};
  cfg.fast = FAST;
  cfg.T = T;
  cfg.C = C;
  const int cc = ccOf();
  cfg.ccMajor = cc / 10;
  cfg.ccMinor = cc % 10;
  cfg.sms = tri90::smCount();
  cfg.fused256Fits = fused256Fits();
  cfg.fused256Big = fused256Big();
  cfg.bf16Mma = bf16Mma();
  cfg.m8Runnable = m8Runnable();
  cfg.hopper = hopperKernels();
  cfg.fp8TriHopper = fp8TriHopper();
  cfg.fp8Tensor = fp8Tensor();
  cfg.hasOutIn16 = be2_pair16::hasOutIn16Support();
  cfg.fitsWhole = fitsWhole;
#if LF_BE2_PAIR16_ENV
  cfg.envEnabled = be2_pair16::envEnabled();
  cfg.outIn16MinT = be2_pair16::envOutIn16MinT();
#else
  cfg.envEnabled = true;
  cfg.outIn16MinT = be2_pair16::OUTIN16_MIN_T;
#endif
  return cfg;
}

inline bool shouldUsePair16(int T, int C) {
  return be2_pair16::usePair16(buildPair16Config(T, C));
}

// 16-bit pair transition for BioEmu-2 PAIR16: on Hopper, call tri90::transition with explicit
// allowF8=false so --fp8 never enters uncalibrated ESMFold2-Fast E4M3 transition weights.
inline void transitionPair16(float* pair, size_t P, int C, const std::string& Tn) {
  const int I = (int)dimOf("f/" + Tn + "transition2", 0);
  if (C == tri90::CZ && tri90::useTrans(P, I)) {
    tri90::transition(pair, P, Tn, /*allowF8=*/false, nullptr, tri90::TI);
    return;
  }
  transition256(pair, P, C, Tn);
}

inline void pairBlocksFast16(__nv_bfloat16* z16, const std::string& outP, const std::string& inP,
                             const std::string& trP, int from, int to) {
  if (from >= to) return;
  const int T = D_.T, C = 256;
  const int count = to - from;
  float* pair = reinterpret_cast<float*>(z16);
  be2_pair16::ScopedValue<bool> pair16Guard(PAIR16, true);
  be2_pair16::ScopedValue<bool> int8Guard(INT8_HELD, true);
  tri90::invalidateZeroPlane();

  std::vector<std::string> tOut(count), tIn(count), tTr(count);
  for (int idx = 0; idx < count; ++idx) {
    const int b = from + idx;
    tOut[idx] = ef2Triangle(outP, b, false);
    tIn[idx]  = ef2Triangle(inP, b, true);
    tTr[idx]  = ef2Transition16(trP, b);
  }
  const int I = (int)dimOf("f/" + tTr[0] + "transition2", 0);
  const bool canFuseTr = be2_pair16::canFuseTransition(I, tri90::TI);

  bool fitsWhole = true;
  if (shortPair((size_t)T * T, C)) {
    const bool hop = hopperKernels() && !fp8Tensor();
    const size_t need = hop
        ? 3u * (size_t)tri16Ld(T, be2_pair16::pad16(T)) * (size_t)tri16Ld(T, be2_pair16::pad16(T)) * (size_t)C * 2u
        : be2_pair16::wholeScratchBytes(T, C, hop, fp8Tensor());
    if (hop) {
      fitsWhole = roomFor(need, { "ftri.ab90", "ftri.prod" });
    } else if (fp8Tensor()) {
      fitsWhole = roomFor(need, { "ftri.a8", "ftri.b8", "ftri.t28", "ftri.prod" });
    } else {
      fitsWhole = roomFor(need, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" });
    }
  }

  const auto path = be2_pair16::resolveCommittedBlockPath(buildPair16Config(T, C, fitsWhole));
#if LF_BE2_PAIR16_ENV
  if (be2_pair16::envTraceEnabled()) {
    fprintf(stderr, "bioemu2(pair16): T=%d blocks=[%d,%d) path=%s fitsWhole=%d canFuseTr=%d\n",
            T, from, to, be2_pair16::pathName(path), (int)fitsWhole, (int)canFuseTr);
  }
#endif

  switch (path) {
    case be2_pair16::PairBlockPath::BlockedFused16:
    case be2_pair16::PairBlockPath::Disabled:
    default: {
      releaseScratch({ "ftri.", "ftr.", "be2.pwa.", "be2.opm.", "be2.tr.", "be2.ie.", "be2.cl.", "be2.pt.", "be2.zi." });
      for (int idx = 0; idx < count; ++idx) {
        triangleBlockedFusedEf2(pair, nullptr, T, C, tOut[idx], true);
        triangleBlockedFusedEf2(pair, nullptr, T, C, tIn[idx], false);
        transitionPair16(pair, (size_t)T * T, C, tTr[idx]);
      }
      return;
    }
    case be2_pair16::PairBlockPath::HopperBlocks16: {
      const int Lp = tri16Ld(T, be2_pair16::pad16(T));
      const int Le = be2_pair16::pad8(T);
      const size_t plane = (size_t)Lp * Lp;
      using B16 = __nv_bfloat16;
      B16* a = scratch<B16>("ftri.ab90", 2 * plane * C);
      B16* b16 = a + plane * C;
      B16* prod = scratch<B16>("ftri.prod", plane * C);
      const bool flat = be2_pair16::isFlatOutIn16(T, Lp);
      if (Lp > T) {
        const size_t rowBytes = (size_t)Lp * sizeof(B16);
        const size_t planeBytes = (size_t)Lp * rowBytes;
        const size_t tailBytes = (size_t)(Lp - T) * rowBytes;
        CK(cudaMemset2DAsync(reinterpret_cast<uint8_t*>(a) + (size_t)T * rowBytes, planeBytes, 0, tailBytes, (size_t)2 * C, STREAM));
      }
      auto contractT = [&](const B16* x, const B16* y) {
        if (Lp != T) {
          bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, Le, Le, Le, 1.f, x, Lp, plane, y, Lp, plane, prod, Lp, plane, C);
        } else {
          triContractBf16(true, Lp, plane, C, 1.f, y, x, prod, true);
        }
      };
      tri90::triIn(pair, nullptr, tOut[0], a, nullptr, T, Lp, false, false, 0, 16.f, Le);
      const int sms = tri90::smCount();
      for (int idx = 0; idx < count; ++idx) {
        if (flat) triContractBf16(true, Lp, plane, C, 1.f, a, b16, prod, true);
        else contractT(a, b16);
        const tri90::TriOutW& ow = tri90::getTriOutW(tOut[idx], false);
        half* wIn = tri90::getTriInW16(tIn[idx]);
        if (!be2_pair16::launchTriOutIn16(prod, pair, a, ow.wp, wIn,
                                          TRI90_F(tOut[idx] + "leftNormInputScale"), TRI90_F(tOut[idx] + "leftNormInputOffset"),
                                          TRI90_F(tOut[idx] + "centerNormScale"), TRI90_F(tOut[idx] + "centerNormOffset"),
                                          TRI90_F(tIn[idx] + "leftNormInputScale"), TRI90_F(tIn[idx] + "leftNormInputOffset"),
                                          T, Lp, sms, STREAM)) {
          fprintf(stderr, "bioemu2: triOutIn16 refused a pair blocks16 took\n");
          lfExit(1);
        }
        if (flat) triContractBf16(false, Lp, plane, C, 1.f, a, b16, prod, true);
        else contractT(a, b16);
        if (!canFuseTr || !tri90::triOutTrans16(prod, pair, T, Lp, tIn[idx], tTr[idx])) {
          if (fp8TriHopper()) {
            triangleBlockedFusedEf2(pair, nullptr, T, C, tIn[idx], false);
          } else {
            tri90::triOutGated(prod, pair, T, Lp, tIn[idx]);
          }
          transitionPair16(pair, (size_t)T * T, C, tTr[idx]);
        }
        if (idx + 1 < count) tri90::triIn(pair, nullptr, tOut[idx + 1], a, nullptr, T, Lp, false, false, 0, 16.f, Le);
      }
      return;
    }
    case be2_pair16::PairBlockPath::Standard16: {
      for (int idx = 0; idx < count; ++idx) {
        triangle256(pair, nullptr, T, C, tOut[idx], true, "", true);
        if (!triangle256(pair, nullptr, T, C, tIn[idx], false, canFuseTr ? tTr[idx] : "", true))
          transitionPair16(pair, (size_t)T * T, C, tTr[idx]);
      }
      return;
    }
  }
}
#endif

}  // namespace be2

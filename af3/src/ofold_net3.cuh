// OFold's trunk pass, coordinate denoiser (CoordinateDenoiser with its noise-gated token refiner), confidence head and
// distogram (colabfold-jax network/ofold.py).
#pragma once
#include "ofold_net2.cuh"

namespace ofo {

#if LF_OFOLD_GRAPH
template <class Fn>
inline bool tryCaptureGraph(cudaGraphExec_t& outExec, Fn&& fn) {
  const size_t liveMark = tempArena().live.size();
  const cudaError_t beginErr = cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal);
  if (beginErr != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  cudaGraph_t g = nullptr;
  bool captureAborted = false;
  try {
    fn();
  } catch (const ArenaCaptureMiss&) {
    captureAborted = true;
  } catch (...) {
    cudaStreamEndCapture(STREAM, &g);
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    tempArena().rollbackLive(liveMark);
    throw;
  }
  const cudaError_t endErr = cudaStreamEndCapture(STREAM, &g);
  if (captureAborted || endErr != cudaSuccess || !g) {
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    tempArena().rollbackLive(liveMark);
    return false;
  }
  const cudaError_t instErr = cudaGraphInstantiate(&outExec, g, 0);
  CK(cudaGraphDestroy(g));
  if (instErr != cudaSuccess) {
    cudaGetLastError();
    outExec = nullptr;
    return false;
  }
  return true;
}
struct TrunkGraphKey {
  const Ctx* ctx = nullptr;
  int T = 0, Cs = 0, Cz = 0;
  float* s = nullptr;
  const float* sInit = nullptr;
  void* z = nullptr;
  const float* mask2T = nullptr;
  bool z16 = false, exact = false;
#if LF_OFOLD_FLASH90
  bool allTokLive = false;
  int flash90Mode = 0;
#endif
  uint64_t arenaEpoch = 0, memGen = 0;
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  spatt::GraphKeyFields spattKey{};
#endif
  bool operator==(const TrunkGraphKey& o) const {
    return ctx == o.ctx && T == o.T && Cs == o.Cs && Cz == o.Cz && s == o.s && sInit == o.sInit &&
           z == o.z && mask2T == o.mask2T && z16 == o.z16 && exact == o.exact &&
#if LF_OFOLD_FLASH90
           allTokLive == o.allTokLive && flash90Mode == o.flash90Mode &&
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
           spattKey == o.spattKey &&
#endif
           arenaEpoch == o.arenaEpoch && memGen == o.memGen;
  }
};
struct TrunkGraphCache {
  TrunkGraphKey key{};
  cudaGraphExec_t exec = nullptr;
  bool warmed = false;
  bool refused = false;
  bool hooked = false;
  void destroy() {
    if (exec) { CK(cudaGraphExecDestroy(exec)); exec = nullptr; }
    warmed = false;
    refused = false;
    key = TrunkGraphKey{};
  }
};
inline TrunkGraphCache& trunkGraphCache() {
  static LF_TLS TrunkGraphCache gc;
  if (!gc.hooked) {
    gc.hooked = true;
    ARENA_RELEASE_HOOKS.push_back([] { trunkGraphCache().destroy(); });
    FORGET_HOOKS.push_back([] { trunkGraphCache().destroy(); });
  }
  return gc;
}
inline void destroyTrunkGraph() { trunkGraphCache().destroy(); }
#endif

// one recycle: pair recycle, template, MSA stack, single recycle, Pairformer
template <class PT>
inline void trunkPassT(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T, std::map<std::string, std::vector<float>>* taps,
                       int cycle, [[maybe_unused]] bool anotherPass) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)c.T * c.T;
  PT* z = t.Z<PT>();
  XT* zn = tmp<XT>(P * t.Cz);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, t.Cz, P_("pair_recycle_norm/weight"), P_("pair_recycle_norm/bias")))
#endif
    ln(z, zn, P, t.Cz, P_("pair_recycle_norm/weight"), P_("pair_recycle_norm/bias"));
  restorePairInit(c, t, z);
  linInto(zn, P_("pair_recycle_projection/weight"), z, P, t.Cz, t.Cz);
  fr(zn);
  if (c.NT) templateEmbedder(c, z, t.Cz, mask2T);
  msaTrunk(c, mp, z, t.emb, t.Ce, t.Cz, mask2T);
  if (taps) (*taps)["msa_pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * t.Cz);
  auto runSingleAndPairformer = [&] {
#if LF_OFOLD_FUSE_ELEM
    const Wp srw = P_("single_recycle_projection/weight");
    if (!EXACT && srw.h) {
      half* snH = tmp<half>((size_t)c.T * t.Cs);
      ln(t.s, snH, c.T, t.Cs, P_("single_recycle_norm/weight"), P_("single_recycle_norm/bias"));
      copyD(t.s, t.sInit, (size_t)c.T * t.Cs);
      lin(snH, srw, t.s, c.T, t.Cs, t.Cs, nullptr, 1.f);
      fr(snH);
    } else
#endif
    {
      float* sn = tmpf((size_t)c.T * t.Cs);
      ln(t.s, sn, c.T, t.Cs, P_("single_recycle_norm/weight"), P_("single_recycle_norm/bias"));
      copyD(t.s, t.sInit, (size_t)c.T * t.Cs);
      lin(sn, P_("single_recycle_projection/weight"), t.s, c.T, t.Cs, t.Cs, nullptr, 1.f);
      fr(sn);
    }
#if LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryPairformerStack("pairformer_stack/", t.s, z, c.T, c, mask2T))
#endif
      pairformerStack("pairformer_stack/", t.s, z, c.T, c, mask2T);
  };
#if LF_OFOLD_GRAPH
  if (graphsEnabled() && !STAGES && !taps) {
    auto& gc = trunkGraphCache();
    TrunkGraphKey cur{&c, c.T, t.Cs, t.Cz, t.s, t.sInit, t.z, mask2T, t.z16, EXACT,
#if LF_OFOLD_FLASH90
                      c.allTokLive, ofo::flash90::modeMask(),
#endif
                      tempArena().epoch, MEM_GEN};
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
    cur.spattKey = spatt::graphKeyFields(c.allTokLive);
#endif
    if (!(cur == gc.key)) { gc.destroy(); gc.key = cur; }
    if (!gc.warmed) {
      runSingleAndPairformer();
      gc.warmed = true;
      // Arena growth uses devMalloc, which advances MEM_GEN. The next
      // pass can capture against the state left by the eager pass.
      if (gc.key == cur) gc.key.memGen = MEM_GEN;
    } else {
      // An existing graph can still replay on the last pass. Avoid
      // constructing a new one just before destroyTrunkGraph().
      if (anotherPass && !gc.exec && !gc.refused) {
        if (!tryCaptureGraph(gc.exec, runSingleAndPairformer)) gc.refused = true;
      }
      if (gc.exec) CK(cudaGraphLaunch(gc.exec, STREAM));
      else runSingleAndPairformer();
    }
  } else {
    runSingleAndPairformer();
  }
#else
  runSingleAndPairformer();
#endif
  if (taps) {
    (*taps)["single_" + std::to_string(cycle)] = down(t.s, (size_t)c.T * t.Cs);
    (*taps)["pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * t.Cz);
  }
}
inline void trunkPass(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T, std::map<std::string, std::vector<float>>* taps,
                      int cycle, bool anotherPass) {
  if (t.z16) trunkPassT<bf16>(c, t, mp, mask2T, taps, cycle, anotherPass);
  else trunkPassT<float>(c, t, mp, mask2T, taps, cycle, anotherPass);
}

// ---------------------------------------------------------------- the denoiser's context (noise-independent)
struct DenoiseCtx {
  float *single, *atomCond, *encBias, *decBias, *tokBias;   // tokBias [24][T*T*16] (float32 on --f32,
  half* tokBiasH = nullptr;                                 //  f16 on the default path: 1.5x the pair's bytes in float32)
#if LF_OFOLD_FLASH80_V2
  half* encBiasH = nullptr;
  half* decBiasH = nullptr;
  int tokBiasStride = 0;                                    // >0 when tokBiasH is [nTok, Htok, T, tokBiasStride] * kLog2e
#endif
  void* pair; bool z16;                                     // (the conditioned pair: bf16 on the default path)
  int Cs, Cz, Ca, Ct, Hatom, Htok, nTok;
  int NS = 0; int *groupsNS = nullptr, *tokGroupsNS = nullptr, *kGatherNS = nullptr; float *validNS = nullptr, *tokValidNS = nullptr;
};
// NormalizedFeatureProjection's normalisation: LN over [prefix, tail] with the tail's moments from the stored sum and gram
__global__ void nfpK(const float* x, float* y, int Cin, int nf, const float* fsum, const float* gram, const float* origin,
                     float width, float eps) 
#if LF_OFOLD_OWN(0)
{
  const int r = blockIdx.x;
  const float* xr = x + (size_t)r * Cin; float* yr = y + (size_t)r * Cin;
  const int np = Cin - nf;
  __shared__ float red[256]; __shared__ float tail[512]; __shared__ float bc;
  float a = 0.f;
  for (int k = threadIdx.x; k < np; k += blockDim.x) a += xr[k];
  for (int k = threadIdx.x; k < nf; k += blockDim.x) a += xr[np + k] * fsum[k];
  red[threadIdx.x] = a; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  if (threadIdx.x == 0) bc = red[0] / width;
  __syncthreads();
  const float mean = bc;
  __syncthreads();
  for (int k = threadIdx.x; k < nf; k += blockDim.x) tail[k] = xr[np + k] - mean * origin[k];
  __syncthreads();
  float v = 0.f;
  for (int k = threadIdx.x; k < np; k += blockDim.x) { float d = xr[k] - mean; v += d * d; }
  red[threadIdx.x] = v; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  const float psq = red[0];
  __syncthreads();
  float tq = 0.f;
  for (int k = threadIdx.x; k < nf; k += blockDim.x) {
    float g = 0.f;
    for (int j = 0; j < nf; ++j) g += tail[j] * gram[(size_t)j * nf + k];
    tq += tail[k] * g;
  }
  red[threadIdx.x] = tq; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  const float var = (psq + fmaxf(red[0], 0.f)) / width;
  const float inv = rsqrtf(var + eps);
  for (int k = threadIdx.x; k < np; k += blockDim.x) yr[k] = (xr[k] - mean) * inv;
  for (int k = threadIdx.x; k < nf; k += blockDim.x) yr[np + k] = tail[k] * inv;
}
#else
;
#endif
inline void concatCols(float* dst, const float* a, int ca, const float* b, int cb, size_t rows) {
  CK(cudaMemcpy2DAsync(dst, (ca + cb) * 4, a, ca * 4, ca * 4, rows, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpy2DAsync(dst + ca, (ca + cb) * 4, b, cb * 4, cb * 4, rows, cudaMemcpyDeviceToDevice, STREAM));
}
// dst[r] = [a[r], b[r]] in dst's type
template <class TD, class TA>
__global__ void concatColsK(TD* dst, const TA* a, int ca, const float* b, int cb, size_t rows) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int w = ca + cb;
  if (t >= rows * (size_t)w) return;
  size_t r = t / w; int k = (int)(t % w);
  dst[t] = stf<TD>(k < ca ? ldf(a[r * ca + k]) : b[r * cb + k - ca]);
}
#else
;
#endif
#ifndef LF_OFOLD_BIAS_PAGE_MIB
#define LF_OFOLD_BIAS_PAGE_MIB 0
#endif
#if LF_OFOLD_FLASH80_V2
// A packed block has a different pitch, axis order and log base. Keep
// ordinary biases when we already know a token projection cannot use it.
inline bool canPackTokenBias(const Ctx& c, int H) {
  if (EXACT || H <= 0 || H > 32 || c.T > 65535 || !ofoldFlash80::readyV2()) return false;
  const L a{"coordinate_denoiser/token_refiner/token_encoder/blocks/attention/projection/", 0};
  const int inner = a.dim("query_projection/weight", 0);
  if (inner % H || !ofoldFlash80::canLaunch16(1, c.T, c.T, H, inner / H, inner, inner, inner, inner, inner))
    return false;
  if (a.has("query_projection/bias") && ((uintptr_t)(const float*)a("query_projection/bias") & 15u)) return false;
  // These are stacked across blocks, with one shared mirror per projection.
  return a("query_projection/weight").h && a("key_projection/weight").h &&
         a("value_projection/weight").h && a("gate_projection/weight").h && a("output_projection/weight").h;
}
#endif
// the token encoder's per-block pair biases from the conditioned pair (noise-independent)
template <class PT>
inline void tokenBiasesT(const Ctx& c, DenoiseCtx& d) {
  using XT = typename XOf<PT>::T;
  const L te{"coordinate_denoiser/token_refiner/token_encoder/"};
  const size_t P = (size_t)c.T * c.T;
  d.nTok = te.dim("pair_norms/weight", 0); d.Htok = te.dim("bias_projections/weight", 1);
  const bool narrow = !std::is_same_v<PT, float>;
#if LF_OFOLD_BIAS_PAGE_MIB > 0
  const size_t perRow = sizeof(XT) * d.Cz + (narrow ? sizeof(float) * d.Htok : 0);
  const size_t limit = perRow ? ((size_t)LF_OFOLD_BIAS_PAGE_MIB << 20) / perRow : P;
  const bool biasPaged = (P > limit);
#else
  [[maybe_unused]] constexpr bool biasPaged = false;
#endif
#if LF_OFOLD_FLASH80_V2
  const bool useV2Bias = narrow && !biasPaged && canPackTokenBias(c, d.Htok);
  const int Tpad = useV2Bias ? ((c.T + 7) & ~7) : c.T;
  d.tokBiasStride = useV2Bias ? Tpad : 0;
  if (narrow && !d.tokBiasH) d.tokBiasH = odallocT<half>((size_t)d.nTok * (size_t)d.Htok * (size_t)c.T * (size_t)Tpad);
  if (LF_OFOLD_FUSE_ELEM && narrow && ofoldFlash80::readyV2() && d.encBias && d.decBias && d.Hatom > 0 && d.Hatom <= 32) {
    const int nbAtom = dimP("coordinate_denoiser/atom_encoder_pair_bias_projection/pair_norms/weight", 0);
    if (nbAtom > 0 && c.NW > 0 && c.NW <= 65535 / nbAtom) {
      const size_t atomElems = (size_t)nbAtom * (size_t)c.NW * (size_t)d.Hatom * (size_t)WQ * (size_t)WK;
      if (!d.encBiasH) d.encBiasH = odallocT<half>(atomElems);
      if (!d.decBiasH) d.decBiasH = odallocT<half>(atomElems);
      ofoldFlash80::biasTransposeScale(d.encBiasH, d.encBias, nbAtom * c.NW, WQ, WK, d.Hatom, WK);
      ofoldFlash80::biasTransposeScale(d.decBiasH, d.decBias, nbAtom * c.NW, WQ, WK, d.Hatom, WK);
    }
  }
#else
  if (narrow && !d.tokBiasH) d.tokBiasH = odallocT<half>((size_t)d.nTok * P * d.Htok);
#endif
  if (!narrow && !d.tokBias) d.tokBias = odalloc((size_t)d.nTok * P * d.Htok);
#if LF_OFOLD_BIAS_PAGE_MIB > 0
  // Limit the two temporary requests. The final biases keep their full
  // [block, pair, head] layout and are reused by every denoising step.
  if (biasPaged) {
    const size_t page = limit >= 256 ? limit / 256 * 256 : std::max<size_t>(limit, 1);
    XT* zn = tmp<XT>(page * d.Cz);
    float* bf = narrow ? tmpf(page * d.Htok) : nullptr;
    for (int b = 0; b < d.nTok; ++b) {
      const float* w = te("pair_norms/weight") + (size_t)b * d.Cz;
      const Wp proj = te("bias_projections/weight") + (size_t)b * d.Htok * d.Cz;
      for (size_t r = 0; r < P; r += page) {
        const size_t n = std::min(page, P - r), off = ((size_t)b * P + r) * d.Htok;
#if LF_OFOLD_PAIRFUSE80
        if (!pairfuse80::tryLnBf16ToHalf512((const PT*)d.pair + r * d.Cz, zn, n, d.Cz, w))
#endif
          ln((const PT*)d.pair + r * d.Cz, zn, n, d.Cz, w);
        gemm(zn, proj, narrow ? bf : d.tokBias + off, n, d.Cz, d.Htok);
        if (narrow) cvt(d.tokBiasH + off, bf, n * d.Htok);
      }
    }
    fr(zn); fr(bf);
    return;
  }
#endif
#if LF_OFOLD_TOKBIAS_ALL24 && LF_OFOLD_PAIRFUSE80_V3 && LF_OFOLD_FLASH80_V2
  if constexpr (std::is_same_v<PT, bf16>) {
    if (useV2Bias && pairfuse80::tryTokBiasAllBlk512(
            (const bf16*)d.pair, d.tokBiasH, te("pair_norms/weight"),
            te("bias_projections/weight").h, te("bias_projections/weight").f,
            d.nTok, c.T, Tpad, d.Htok, d.Cz, 1e-5f)) {
      return;
    }
  }
#endif
  XT* zn = tmp<XT>(P * d.Cz);
  float* bf = narrow ? tmpf(P * d.Htok) : nullptr;
  for (int b = 0; b < d.nTok; ++b) {
#if LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryLnBf16ToHalf512((const PT*)d.pair, zn, P, d.Cz, te("pair_norms/weight") + (size_t)b * d.Cz))
#endif
      ln((const PT*)d.pair, zn, P, d.Cz, te("pair_norms/weight") + (size_t)b * d.Cz);
    gemm(zn, te("bias_projections/weight") + (size_t)b * d.Htok * d.Cz, narrow ? bf : d.tokBias + (size_t)b * P * d.Htok, P,
         d.Cz, d.Htok);
#if LF_OFOLD_FLASH80_V2
    if (useV2Bias) {
      ofoldFlash80::biasTransposeScale(d.tokBiasH + (size_t)b * (size_t)d.Htok * (size_t)c.T * (size_t)Tpad,
                                       bf, 1, c.T, c.T, d.Htok, Tpad);
    } else if (narrow) {
      cvt(d.tokBiasH + (size_t)b * P * d.Htok, bf, P * d.Htok);
    }
#else
    if (narrow) cvt(d.tokBiasH + (size_t)b * P * d.Htok, bf, P * d.Htok);
#endif
  }
  fr(zn); fr(bf);
}
inline void tokenBiases(const Ctx& c, DenoiseCtx& d) { if (d.z16) tokenBiasesT<bf16>(c, d); else tokenBiasesT<float>(c, d); }
template <class PT>
inline DenoiseCtx denoiseContextT(const Ctx& c, const Trunk& t) {
  using XT = typename XOf<PT>::T;
  DenoiseCtx d{};
  d.z16 = t.z16;
  const L p{"coordinate_denoiser/"}, cd = p.sub("conditioner");
  const size_t P = (size_t)c.T * c.T;
  d.Cz = cd.dim("pair_projection/weight", 0);
  // the pair: LN_w([z, rel]) projected, then two MoE transitions
  {
    const int Cr = cd.dim("relative_position_embedder/output_projection/weight", 0);
    // The bf16 projection already runs a page at a time. Above 2000 tokens, prepare just those
    // rows, keeping the full P stride between bucket planes and the half rounding before LN.
    const size_t page = c.T > 2000 && !std::is_same_v<PT, float> ? linIntoPage(P, d.Cz) : P;
    const Wp rw = cd("relative_position_embedder/output_projection/weight");
    const Wp nw = cd("pair_input_norm/weight"), pw = cd("pair_projection/weight");
    XT* cat = tmp<XT>(page * (t.Cz + Cr));
    PT* dp = nullptr;
    for (size_t r0 = 0; r0 < P; r0 += page) {
      const size_t n = std::min(page, P - r0);
      float* rel = tmpf(n * Cr);
#if LF_OFOLD_RELEMB_TRANSPOSE
      launchRelEmb(rel, rw, c.buckets + r0, P, Cr, n);
#else
      relEmbK<<<blocks(n * Cr), 256, 0, STREAM>>>(rel, rw, c.buckets + r0, P, Cr, n);
#endif
      const PT* z = t.Z<PT>() + r0 * t.Cz;
      if constexpr (std::is_same_v<PT, float>) concatCols(cat, z, t.Cz, rel, Cr, n);
      else concatColsK<<<blocks(n * (t.Cz + Cr)), 256, 0, STREAM>>>(cat, z, t.Cz, rel, Cr, n);
      fr(rel);
      ln(cat, cat, n, t.Cz + Cr, nw);
      if (r0 == 0) {
        dp = odallocT<PT>(P * d.Cz);
        d.pair = dp;
        if constexpr (!std::is_same_v<PT, float>) zero(dp, P * d.Cz * sizeof(PT));
      }
      if constexpr (std::is_same_v<PT, float>) lin(cat, pw, dp, n, t.Cz + Cr, d.Cz);
      else linInto(cat, pw, dp + r0 * d.Cz, n, t.Cz + Cr, d.Cz);
    }
    fr(cat);
    const int nt = dimP("coordinate_denoiser/conditioner/pair_transitions/input_norm/weight", 0);
    for (int i = 0; i < nt; ++i) {
#if LF_OFOLD_PAIRFUSE80
      if (!pairfuse80::tryMoeTransitionPair(L{"coordinate_denoiser/conditioner/pair_transitions/", i}, dp, P, d.Cz, c.pairGroup, c.pairMask))
#endif
        moeTransition(L{"coordinate_denoiser/conditioner/pair_transitions/", i}, dp, P, d.Cz, c.pairGroup, c.pairMask);
    }
  }
  // the single: NormalizedFeatureProjection([s, emb])
  {
    const L sp = cd.sub("single_projection");
    const int Cin = t.Cs + t.Ce, nf = sp.dim("feature_sum", 0);
    d.Cs = sp.dim("weight", 0);
    float* cat = tmpf((size_t)c.T * Cin);
    concatCols(cat, t.s, t.Cs, t.emb, t.Ce, c.T);
    const float width = down(sp("normalization_width"), 1)[0];
    nfpK<<<c.T, 256, 0, STREAM>>>(cat, cat, Cin, nf, sp("feature_sum"), sp("feature_gram"), sp("feature_origin"), width, 1e-5f);
    d.single = odalloc((size_t)c.T * d.Cs);
    lin(cat, sp("weight"), d.single, c.T, Cin, d.Cs);
    fr(cat);
  }
  // the atoms: the conditioner, plus the trunk's single at each atom's token
  const L tc = p.sub("trunk_conditioning");
  d.atomCond = atomConditioner(p.sub("atom_conditioner"), c, false);
  d.Ca = p.dim("atom_conditioner/atom_feature_projection/weight", 0);
  {
    float* sn = tmpf((size_t)c.T * t.Cs); float* sa = tmpf((size_t)c.T * d.Ca);
    ln(t.s, sn, c.T, t.Cs, tc("single_norm/weight"));
    lin(sn, tc("single_projection/weight"), sa, c.T, t.Cs, d.Ca);
    addGather(d.atomCond, sa, c.atomTokNeg, c.AP, d.Ca);   // (a pad atom: nothing)
    fr(sn); fr(sa);
  }
  // the windowed atom pair, with the trunk-conditioned pair at each slot's tokens
  {
    const int Cl = tc.dim("pair_projection/weight", 0);
    XT* zn = tmp<XT>(P * d.Cz); float* zl = tmpf(P * Cl);
#if LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryLnBf16ToHalf512((const PT*)d.pair, zn, P, d.Cz, tc("pair_norm/weight")))
#endif
      ln((const PT*)d.pair, zn, P, d.Cz, tc("pair_norm/weight"));
    lin(zn, tc("pair_projection/weight"), zl, P, d.Cz, Cl);
    fr(zn);
    float* ap = atomPairEncoder(p.sub("atom_pair_encoder"), c, d.atomCond, d.Ca, zl);
    fr(zl);
    const size_t Q = (size_t)c.NW * WQ * WK;
    int nb;
    float* e = perBlockBias("coordinate_denoiser/atom_encoder_pair_bias_projection/", ap, Q, Cl, nb, d.Hatom);
    float* dd = perBlockBias("coordinate_denoiser/atom_decoder_pair_bias_projection/", ap, Q, Cl, nb, d.Hatom);
    d.encBias = odalloc((size_t)nb * Q * d.Hatom); copyD(d.encBias, e, (size_t)nb * Q * d.Hatom);
    d.decBias = odalloc((size_t)nb * Q * d.Hatom); copyD(d.decBias, dd, (size_t)nb * Q * d.Hatom);
    fr(e); fr(dd); fr(ap);
  }
  tokenBiases(c, d);
  d.Ct = p.dim("atom_encoder/token_projection/weight", 0);
  return d;
}
inline DenoiseCtx denoiseContext(const Ctx& c, const Trunk& t) {
  return t.z16 ? denoiseContextT<bf16>(c, t) : denoiseContextT<float>(c, t);
}

// the sample-batched routing tables (NS samples): window groups / validity, token groups / validity, key gathers
inline void denoiseBatch(const Ctx& c, DenoiseCtx& d, int NS) {
  if (d.NS == NS) return;
  if (d.NS) { freeOwned(d.groupsNS); freeOwned(d.validNS); freeOwned(d.tokGroupsNS); freeOwned(d.tokValidNS); freeOwned(d.kGatherNS); }
  d.NS = NS;
  auto hostI = [](const int* dv, size_t n) { std::vector<int> h(n); CK(cudaMemcpy(h.data(), dv, n * 4, cudaMemcpyDeviceToHost)); return h; };
  auto hostF = [](const float* dv, size_t n) { std::vector<float> h(n); CK(cudaMemcpy(h.data(), dv, n * 4, cudaMemcpyDeviceToHost)); return h; };
  auto tile = [&](auto v, int n) { decltype(v) o; for (int s = 0; s < n; ++s) o.insert(o.end(), v.begin(), v.end()); return o; };
  auto putI = [](const std::vector<int>& h) { int* p = odallocT<int>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
  auto putF = [](const std::vector<float>& h) { float* p = odalloc(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
  CK(cudaStreamSynchronize(STREAM));
  d.groupsNS = putI(tile(hostI(c.atomGroup, c.AP), NS));
  d.validNS = putF(tile(hostF(c.atomQValid, c.AP), NS));
  d.tokGroupsNS = putI(tile(hostI(c.tokGroup, c.T), NS));
  d.tokValidNS = putF(tile(hostF(c.tokMask, c.T), NS));
  std::vector<int> k = hostI(c.kIdx, (size_t)c.NW * WK), kg;
  for (int s = 0; s < NS; ++s) for (int x : k) kg.push_back(x < 0 ? -1 : s * c.AP + x);
  d.kGatherNS = putI(kg);
}

// ---------------------------------------------------------------- one denoiser call for NS samples at one noise level
// aq[r] = cond[r % AP] + W (x[r] c_in)
__global__ void noisyPosK(float* aq, const float* cond, const float* x, const float* Wp, size_t R, int AP, int C, float cin) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  const float* xr = x + r * 3;
  aq[t] = cond[(r % AP) * C + c] + (Wp[c * 3] * (xr[0] * cin) + Wp[c * 3 + 1] * (xr[1] * cin) + Wp[c * 3 + 2] * (xr[2] * cin));
}
#else
;
#endif
// aq[s*AP + a] += y[s*T + tok(a)]
__global__ void tokToAtomK(float* aq, const float* y, const int* atomTok, int NS, int AP, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NS * AP * C) return;
  size_t r = t / C; int c = (int)(t % C); int s = (int)(r / AP), a = (int)(r % AP);
  aq[t] += y[((size_t)s * T + atomTok[a]) * C + c];
}
#else
;
#endif
__global__ void noiseEmbK(float* e, const float* w, const float* b, int n, float cnoise) 
#if LF_OFOLD_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) e[t] = cosf(6.283185307179586f * (w[t] * cnoise + b[t]));
}
#else
;
#endif
// out = c_skip x + c_out upd (x masked off atom_mask)
__global__ void edmOutK(float* out, const float* x, const float* upd, const float* atomMask, size_t R, int AP, float cskip, float cout) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * 3) return;
  float m = atomMask[(t / 3) % AP];
  out[t] = cskip * (x[t] * m) + cout * upd[t];
}
#else
;
#endif
__global__ void maskPosK(float* y, const float* x, const float* atomMask, size_t R, int AP) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < R * 3) y[t] = atomMask[(t / 3) % AP] != 0.f ? x[t] : 0.f;
}
#else
;
#endif
#if LF_OFOLD_GRAPH
struct SigmaParams { float cin, cskip, cout, cnoise; };
__global__ void setSigmaParamsK(SigmaParams* p, float cin, float cskip, float cout, float cnoise) 
#if LF_OFOLD_OWN(0)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    p->cin = cin; p->cskip = cskip; p->cout = cout; p->cnoise = cnoise;
  }
}
#else
;
#endif
__global__ void noisyPosDevK(float* aq, const float* cond, const float* x, const float* Wp, size_t R, int AP, int C,
                             const SigmaParams* sp) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * (size_t)C) return;
  const float cin = sp->cin;
  size_t r = t / C; int c = (int)(t % C);
  const float* xr = x + r * 3;
  aq[t] = cond[(r % AP) * C + c] + (Wp[c * 3] * (xr[0] * cin) + Wp[c * 3 + 1] * (xr[1] * cin) + Wp[c * 3 + 2] * (xr[2] * cin));
}
#else
;
#endif
__global__ void noiseEmbDevK(float* e, const float* w, const float* b, int n, const SigmaParams* sp) 
#if LF_OFOLD_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) e[t] = cosf(6.283185307179586f * (w[t] * sp->cnoise + b[t]));
}
#else
;
#endif
__global__ void edmOutDevK(float* out, const float* x, const float* upd, const float* atomMask, size_t R, int AP,
                           const SigmaParams* sp) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * 3) return;
  const float m = atomMask[(t / 3) % AP];
  out[t] = sp->cskip * (x[t] * m) + sp->cout * upd[t];
}
#else
;
#endif
#endif
#if LF_OFOLD_FUSE_ELEM
// Fused AdaLN helpers (avoiding toHalfRowsK + xn round-trips; 0-ULP exact vs adaLN + toHalfRowsK)
inline void adaLNToHalf(const L& p, const float* x, size_t rows, int C, const float* c, size_t cRows, int Cc, half* yH) {
  const Wp cpw = p("conditioning_projection/weight");
  float* ss = tmpf(cRows * (size_t)(2 * C));
  if (!EXACT && cpw.h) {
    half* cnH = tmp<half>(cRows * (size_t)Cc);
    ln(c, cnH, cRows, Cc, p("conditioning_norm/weight"));
    lin(cnH, cpw, ss, cRows, Cc, 2 * C);
    fr(cnH);
  } else {
    float* cn = tmpf(cRows * (size_t)Cc);
    ln(c, cn, cRows, Cc, p("conditioning_norm/weight"));
    lin(cn, cpw, ss, cRows, Cc, 2 * C);
    fr(cn);
  }
  lnAdaFinish<half, false>(yH, x, nullptr, ss, p("conditioning_scale_bias"), rows, C, cRows);
  fr(ss);
}
inline void adaLNMaskedF32(const L& p, const float* x, const float* valid, size_t rows, int C, const float* cm,
                           size_t cRows, int Cc, float* y) {
  const Wp cpw = p("conditioning_projection/weight");
  float* ss = tmpf(cRows * (size_t)(2 * C));
  if (!EXACT && cpw.h) {
    half* cnH = tmp<half>(cRows * (size_t)Cc);
    ln(cm, cnH, cRows, Cc, p("conditioning_norm/weight"));
    lin(cnH, cpw, ss, cRows, Cc, 2 * C);
    fr(cnH);
  } else {
    float* cn = tmpf(cRows * (size_t)Cc);
    ln(cm, cn, cRows, Cc, p("conditioning_norm/weight"));
    lin(cn, cpw, ss, cRows, Cc, 2 * C);
    fr(cn);
  }
  lnAdaFinish<float, true>(y, x, valid, ss, p("conditioning_scale_bias"), rows, C, cRows);
  fr(ss);
}
inline void adaLNDual(const L& p, const float* x, size_t rows, int C, const float* c, size_t cRows, int Cc,
                      float* yF, half* yH) {
  const Wp cpw = p("conditioning_projection/weight");
  float* ss = tmpf(cRows * (size_t)(2 * C));
  if (!EXACT && cpw.h) {
    half* cnH = tmp<half>(cRows * (size_t)Cc);
    ln(c, cnH, cRows, Cc, p("conditioning_norm/weight"));
    lin(cnH, cpw, ss, cRows, Cc, 2 * C);
    fr(cnH);
  } else {
    float* cn = tmpf(cRows * (size_t)Cc);
    ln(c, cn, cRows, Cc, p("conditioning_norm/weight"));
    lin(cn, cpw, ss, cRows, Cc, 2 * C);
    fr(cn);
  }
  lnAdaFinishDual(yF, yH, x, ss, p("conditioning_scale_bias"), rows, C, cRows);
  fr(ss);
}
// Fused MHA taking pre-converted half* qinH/kvinH and fusing mulSig(o, g) -> half* oH before output_projection
inline void mhaFusedH(const L& a, const half* qinH, const half* kvinH, int B, int Lq, int Lk, int Cq, int Ckv, int H,
                      AttnP ap, float* upd) {
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  const size_t nqRows = (size_t)B * (size_t)Lq;
  const size_t nkRows = (size_t)B * (size_t)Lk;
  const size_t qn = nqRows * (size_t)inner;
#if LF_OFOLD_LIN80
  const Wp wQ = a("query_projection/weight"), wK = a("key_projection/weight"),
           wV = a("value_projection/weight"), wG = a("gate_projection/weight"), wO = a("output_projection/weight");
  if (!EXACT && wQ.h && wK.h && wV.h && wG.h && wO.h) {
    const float* qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
    if (qinH == kvinH && Cq == Ckv && Lq == Lk) {
      if (const half* wQKVg = lin80::getConcat4Half(wQ.h, inner, wK.h, inner, wV.h, inner, wG.h, inner, Cq)) {
        float* qkvg = tmpf(nqRows * (size_t)(4 * inner));
        float* o = tmpf(qn);
        lin80::gemmFloatOutRaw(qinH, wQKVg, qkvg, nqRows, Cq, 4 * inner);
        if (qBias) lin80::addBiasStrided(qkvg, qBias, nqRows, inner, 4 * inner);
        ap.q = qkvg; ap.k = qkvg + inner; ap.v = qkvg + 2 * inner; ap.o = o;
        ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
        ap.ldq = ap.ldk = ap.ldv = 4 * inner; ap.ldo = inner;
        attention(ap);
        half* oH = tmp<half>(qn);
        lin80::mulSigStridedToHalf(oH, o, qkvg + 3 * inner, nqRows, inner, 4 * inner);
        fr(o); fr(qkvg);
        lin(oH, wO, upd, nqRows, inner, Cout);
        fr(oH);
        return;
      }
    } else {
      const half* wQG = lin80::getConcat2Half(wQ.h, inner, wG.h, inner, Cq);
      const half* wKV = lin80::getConcat2Half(wK.h, inner, wV.h, inner, Ckv);
      if (wQG && wKV) {
        float* qg = tmpf(nqRows * (size_t)(2 * inner));
        float* kv = tmpf(nkRows * (size_t)(2 * inner));
        float* o = tmpf(qn);
        lin80::gemmFloatOutRaw(qinH, wQG, qg, nqRows, Cq, 2 * inner);
        if (qBias) lin80::addBiasStrided(qg, qBias, nqRows, inner, 2 * inner);
        lin80::gemmFloatOutRaw(kvinH, wKV, kv, nkRows, Ckv, 2 * inner);
        ap.q = qg; ap.k = kv; ap.v = kv + inner; ap.o = o;
        ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
        ap.ldq = 2 * inner; ap.ldk = ap.ldv = 2 * inner; ap.ldo = inner;
        attention(ap);
        half* oH = tmp<half>(qn);
        lin80::mulSigStridedToHalf(oH, o, qg + inner, nqRows, inner, 2 * inner);
        fr(o); fr(qg); fr(kv);
        lin(oH, wO, upd, nqRows, inner, Cout);
        fr(oH);
        return;
      }
    }
  }
#endif
  float* q = tmpf(qn); float* g = tmpf(qn);
  float* k = tmpf(nkRows * (size_t)inner); float* v = tmpf(nkRows * (size_t)inner);
  float* o = tmpf(qn);
  lin(qinH, a("query_projection/weight"), q, nqRows, Cq, inner, a.opt("query_projection/bias"));
  lin(kvinH, a("key_projection/weight"), k, nkRows, Ckv, inner);
  lin(kvinH, a("value_projection/weight"), v, nkRows, Ckv, inner);
  lin(qinH, a("gate_projection/weight"), g, nqRows, Cq, inner);
  ap.q = q; ap.k = k; ap.v = v; ap.o = o; ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
  ap.ldq = ap.ldk = ap.ldv = ap.ldo = inner;
  attention(ap);
  half* oH = tmp<half>(qn);
  mulSigToHalf(oH, o, g, qn);
  lin(oH, a("output_projection/weight"), upd, nqRows, inner, Cout);
  fr(oH); fr(q); fr(g); fr(k); fr(v); fr(o);
}
inline void localAtomAttentionFused(const L& tr, const Ctx& c, float* h, const float* cond, int C, int NS,
                                    const float* bias, int H, const int* groupsNS, const float* validNS,
                                    const int* kGatherNS, const half* biasH = nullptr) {
  const int nb = dimP(tr.p + "blocks/output_gate_projection/bias", 0);
  const size_t R = (size_t)NS * (size_t)c.AP;
  const size_t KW = (size_t)NS * (size_t)c.NW * (size_t)WK;
  half* condH = tmp<half>((size_t)c.AP * (size_t)C);
  TmpFree<half> condHG(condH);
  float* cm = tmpf((size_t)c.AP * (size_t)C);
  TmpFree<float> cmG(cm);
  half* cmH = tmp<half>((size_t)c.AP * (size_t)C);
  TmpFree<half> cmHG(cmH);
  prepCond(cond, validNS, condH, cm, cmH, c.AP, C);
  half* nqH = tmp<half>(R * (size_t)C);
  TmpFree<half> nqHG(nqH);
  float* upd = tmpf(R * (size_t)C);
  TmpFree<float> updG(upd);
  float* nq = nullptr;
  TmpFree<float> nqG(nq);
  half* kbH = nullptr;
  TmpFree<half> kbHG(kbH);
  half* kwH = nullptr;
  TmpFree<half> kwHG(kwH);
  // PairFuse, Lin80 and the ordinary loop share both the fast path
  // and its fallback. The natural FP32 atom bias stays available.
  auto project = [&](const L& a, int b) {
#if LF_OFOLD_FLASH80_V2
    if (biasH) {
      ofoldFlash80::AttnP16 p{};
      p.biasH = biasH + (size_t)b * c.NW * H * WQ * WK;
      p.bP = c.NW; p.bB = (long long)H * WQ * WK; p.bH = (long long)WQ * WK; p.bQ = WK;
      p.mask = c.keyValid; p.mP = c.NW; p.mB = WK;
      if (mhaHalf80(a, nqH, kwH, NS * c.NW, WQ, WK, C, C, H, p, upd)) return;
    }
#else
    (void)biasH;
#endif
    AttnP ap = noBias();
    ap.bias = bias + (size_t)b * c.NW * WQ * WK * H; ap.bP = c.NW; ap.bB = (long long)WQ * WK * H; ap.bH = 1;
    ap.bQ = (long long)WK * H; ap.bK = H;
    ap.mask = c.keyValid; ap.mP = c.NW; ap.mB = WK; ap.mQ = 0; ap.mK = 1;
    mhaFusedH(a, nqH, kwH, NS * c.NW, WQ, WK, C, C, H, ap, upd);
  };
#if LF_OFOLD_PAIRFUSE80 && (LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8 || LF_OFOLD_RUNTIME_FP8)
  {
    const L lp0{tr.p + "blocks/", 0};
    const Wp wOutAll = lp0("output_gate_projection/weight");
    const Wp wCondAll = lp0("transition/conditioning_gate_projection/weight");
    const bool batchGates = (!EXACT && nb > 1 && wOutAll.h && wCondAll.h && (size_t)c.AP * (size_t)nb * (size_t)C <= ((size_t)64 << 20));
    const half* wAdaC = (batchGates && (size_t)c.AP * (size_t)nb * (size_t)(2 * C) <= ((size_t)64 << 20))
                            ? pairfuse80_diff::getFoldedAdaHalf(lp0("conditioned_norm/conditioning_projection/weight").h,
                                                                (const float*)lp0("conditioned_norm/conditioning_norm/weight"), nb, 2 * C, C)
                            : nullptr;
    const half* wAdaK = wAdaC ? pairfuse80_diff::getFoldedAdaHalf(lp0("key_value_norm/conditioning_projection/weight").h,
                                                                  (const float*)lp0("key_value_norm/conditioning_norm/weight"), nb, 2 * C, C)
                              : nullptr;
    const half* wAdaT = wAdaK ? pairfuse80_diff::getFoldedAdaHalf(lp0("transition/conditioned_norm/conditioning_projection/weight").h,
                                                                  (const float*)lp0("transition/conditioned_norm/conditioning_norm/weight"), nb, 2 * C, C)
                              : nullptr;
    if (wAdaT) {
      half* outGateAllH = tmp<half>((size_t)c.AP * (size_t)(nb * C));
      TmpFree<half> outGateAllHG(outGateAllH);
      half* condGateAllH = tmp<half>((size_t)c.AP * (size_t)(nb * C));
      TmpFree<half> condGateAllHG(condGateAllH);
      half* adaAllCH = tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C));
      TmpFree<half> adaAllCHG(adaAllCH);
      half* adaAllKH = tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C));
      TmpFree<half> adaAllKHG(adaAllKH);
      half* adaAllTH = tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C));
      TmpFree<half> adaAllTHG(adaAllTH);
      bool ranFast = false;
      bool preppedGates = false;
      auto prepGates = [&]() {
        if (preppedGates) return;
        preppedGates = true;
        pairfuse80::gemmHalfOutRaw80(condH, wOutAll.h, outGateAllH, c.AP, C, nb * C);
        pairfuse80::gemmHalfOutRaw80(cmH, wCondAll.h, condGateAllH, c.AP, C, nb * C);
        half* cLnH = tmp<half>((size_t)c.AP * (size_t)C);
        TmpFree<half> cLnHG(cLnH);
        ln(cond, cLnH, c.AP, C);
        pairfuse80::gemmHalfOutRaw80(cLnH, wAdaC, adaAllCH, c.AP, C, nb * 2 * C);
        pairfuse80::gemmHalfOutRaw80(cLnH, wAdaK, adaAllKH, c.AP, C, nb * 2 * C);
        ln(cm, cLnH, c.AP, C);
        pairfuse80::gemmHalfOutRaw80(cLnH, wAdaT, adaAllTH, c.AP, C, nb * 2 * C);
        fr(cLnH);
      };
#if (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8) && (LF_OFOLD_PAIRFUSE80_I8 || LF_OFOLD_RUNTIME_FP8) && (LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_RUNTIME_FP8) && LF_OFOLD_FLASH80_V2
      {
        bool useAtomI8 = (ofo::ofoldUseHalfMoeBridge() &&
                          pairfuse80::pairI8Enabled() &&
                          biasH != nullptr &&
                          pairfuse80_diff::canAtomI8Vec4(C, nb * C, nb * 2 * C, h, upd,
                                                         outGateAllH, condGateAllH, adaAllCH, adaAllKH, adaAllTH, nqH));
        for (int b = 0; b < nb && useAtomI8; ++b) {
          const L lp{tr.p + "blocks/", b};
          const half* bBiasH = biasH + (size_t)b * c.NW * H * WQ * WK;
          if (!pairfuse80_diff::preflightAtomPreQuantI8(lp.sub("attention/projection"), NS * c.NW, WQ, WK, C, H, bBiasH, WK) ||
              !ofo::canMoeSwigluHalfNative(lp.sub("transition/feed_forward"), C)) {
            useAtomI8 = false;
          }
        }
        if (useAtomI8) {
          const size_t padR = (R + 15u) & ~size_t(15u);
          const size_t padKW = (KW + 15u) & ~size_t(15u);
          int8_t* nqI8 = tmp<int8_t>(padR * (size_t)C);
          TmpFree<int8_t> nqI8G(nqI8);
          float* nqSc = tmpf(padR);
          TmpFree<float> nqScG(nqSc);
          int8_t* kbI8 = tmp<int8_t>(padR * (size_t)C);
          TmpFree<int8_t> kbI8G(kbI8);
          float* kbSc = tmpf(padR);
          TmpFree<float> kbScG(kbSc);
          int8_t* kwI8 = tmp<int8_t>(padKW * (size_t)C);
          TmpFree<int8_t> kwI8G(kwI8);
          float* kwSc = tmpf(padKW);
          TmpFree<float> kwScG(kwSc);
          if ((((uintptr_t)nqI8 | (uintptr_t)kbI8 | (uintptr_t)kwI8) & 15u) == 0) {
            prepGates();
#if LF_OFOLD_PAIRFUSE80_V3
            const bool useHalfUpd = (R >= 324u && (C == 256 || C == 512 || C == 768) && ((nb * C) & 7) == 0 && ((nb * 2 * C) & 7) == 0);
            half* updH = useHalfUpd ? tmp<half>(R * (size_t)C) : nullptr;
            TmpFree<half> updHG(updH);
#else
            constexpr bool useHalfUpd = false;
            half* updH = nullptr;
#endif
            pairfuse80_diff::launchLnAdaChainedDualToI8(
                nqI8, nqSc, kbI8, kbSc, h,
                adaAllCH, lp0("conditioned_norm/conditioning_scale_bias"),
                adaAllKH, lp0("key_value_norm/conditioning_scale_bias"),
                nb * 2 * C, R, padR, C, c.AP);
            for (int b = 0; b < nb; ++b) {
              const L lp{tr.p + "blocks/", b};
              pairfuse80_diff::gatherRowsI8Vec16K<<<blocks(padKW * 32u, 128), 128, 0, STREAM>>>(
                  kwI8, kwSc, kbI8, kbSc, kGatherNS, KW, padKW, C >> 4);
              ofoldFlash80::AttnP16 p16{};
              p16.biasH = biasH + (size_t)b * c.NW * H * WQ * WK;
              p16.bP = c.NW; p16.bB = (long long)H * WQ * WK; p16.bH = (long long)WQ * WK; p16.bQ = WK;
              p16.mask = c.keyValid; p16.mP = c.NW; p16.mB = WK;
              const L tp = lp.sub("transition");
#if LF_OFOLD_PAIRFUSE80_V3
              if (useHalfUpd && pairfuse80_diff::mhaHalf80AtomPreQuantI8ToHalf(
                      lp.sub("attention/projection"), nqI8, nqSc, kwI8, kwSc, NS * c.NW, WQ, WK, C, H, p16, updH)) {
                if (!pairfuse80_diff::tryLaunchResMulSigLnAdaFromHalf<half, true>(
                        h, updH, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                        nqH, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                        nb * 2 * C, R, C, c.AP)) {
                  moeHalfToFloat(upd, updH, R * (size_t)C);
                  pairfuse80_diff::launchResMulSigLnAda<half, true>(
                      h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                      nqH, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                      nb * 2 * C, R, C, c.AP);
                }
              } else
#endif
              {
                if (!pairfuse80_diff::mhaHalf80AtomPreQuantI8(
                        lp.sub("attention/projection"), nqI8, nqSc, kwI8, kwSc, NS * c.NW, WQ, WK, C, H, p16, upd)) {
                  lfFailJob("ofold: mhaHalf80AtomPreQuantI8 failed after preflight in localAtomAttentionFused");
                }
                pairfuse80_diff::launchResMulSigLnAda<half, true>(
                    h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                    nqH, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                    nb * 2 * C, R, C, c.AP);
              }
              moeSwigluHalf(tp.sub("feed_forward"), nqH, upd, R, C, groupsNS, validNS);
              if (b + 1 < nb) {
                const L lpNext{tr.p + "blocks/", b + 1};
                pairfuse80_diff::launchResMulSigLnAdaChainedDualToI8(
                    h, upd, condGateAllH + (size_t)b * (size_t)C, tp("conditioning_gate_projection/bias"), nb * C,
                    nqI8, nqSc, kbI8, kbSc,
                    adaAllCH + (size_t)(b + 1) * (size_t)(2 * C), lpNext("conditioned_norm/conditioning_scale_bias"),
                    adaAllKH + (size_t)(b + 1) * (size_t)(2 * C), lpNext("key_value_norm/conditioning_scale_bias"),
                    nb * 2 * C, R, padR, C, c.AP);
              } else {
                pairfuse80_diff::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)C,
                                                      tp("conditioning_gate_projection/bias"), R, C, c.AP, nb * C);
              }
            }
            if (updH) fr(updH);
            ranFast = true;
          }
          fr(nqI8); fr(nqSc); fr(kbI8); fr(kbSc); fr(kwI8); fr(kwSc);
        }
      }
#endif
      if (!ranFast) {
        kbH = tmp<half>(R * (size_t)C);
        kwH = tmp<half>(KW * (size_t)C);
        if (pairfuse80_diff::canChainedDualVec4(C, nb * 2 * C, h, nqH, kbH, adaAllCH, adaAllKH)) {
          prepGates();
#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
          bool useHalfMoe = ((((uintptr_t)nqH) & 15u) == 0);
          for (int b = 0; b < nb && useHalfMoe; ++b) {
            if (!ofo::canMoeSwigluHalfNative(L{tr.p + "blocks/", b}.sub("transition/feed_forward"), C)) useHalfMoe = false;
          }
#else
          constexpr bool useHalfMoe = false;
#endif
          if (!useHalfMoe) nq = tmpf(R * (size_t)C);
          pairfuse80_diff::launchLnAdaChainedDualHalf(
              nqH, kbH, h, adaAllCH, lp0("conditioned_norm/conditioning_scale_bias"),
              adaAllKH, lp0("key_value_norm/conditioning_scale_bias"), nb * 2 * C, R, C, c.AP);
          for (int b = 0; b < nb; ++b) {
            const L lp{tr.p + "blocks/", b};
            gatherRowsHalf(kwH, kbH, kGatherNS, KW, C);
            project(lp.sub("attention/projection"), b);
            const L tp = lp.sub("transition");
#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
            if (useHalfMoe) {
              pairfuse80_diff::launchResMulSigLnAda<half, true>(
                  h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                  nqH, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                  nb * 2 * C, R, C, c.AP);
              moeSwigluHalf(tp.sub("feed_forward"), nqH, upd, R, C, groupsNS, validNS);
            } else {
              pairfuse80_diff::launchResMulSigLnAda<float, true>(
                  h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                  nq, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                  nb * 2 * C, R, C, c.AP);
              moeSwiglu(tp.sub("feed_forward"), nq, upd, R, C, groupsNS, validNS);
            }
#else
            pairfuse80_diff::launchResMulSigLnAda<float, true>(
                h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), nb * C,
                nq, validNS, adaAllTH + (size_t)b * (size_t)(2 * C), tp("conditioned_norm/conditioning_scale_bias"),
                nb * 2 * C, R, C, c.AP);
            moeSwiglu(tp.sub("feed_forward"), nq, upd, R, C, groupsNS, validNS);
#endif
            if (b + 1 < nb) {
              const L lpNext{tr.p + "blocks/", b + 1};
              pairfuse80_diff::launchResMulSigLnAdaChainedDualHalf(
                  h, upd, condGateAllH + (size_t)b * (size_t)C, tp("conditioning_gate_projection/bias"), nb * C,
                  nqH, kbH,
                  adaAllCH + (size_t)(b + 1) * (size_t)(2 * C), lpNext("conditioned_norm/conditioning_scale_bias"),
                  adaAllKH + (size_t)(b + 1) * (size_t)(2 * C), lpNext("key_value_norm/conditioning_scale_bias"),
                  nb * 2 * C, R, C, c.AP);
            } else {
              pairfuse80_diff::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)C,
                                                    tp("conditioning_gate_projection/bias"), R, C, c.AP, nb * C);
            }
          }
          ranFast = true;
        }
      }
      fr(outGateAllH); fr(condGateAllH); fr(adaAllCH); fr(adaAllKH); fr(adaAllTH);
      if (ranFast) {
        fr(condH); fr(cm); fr(cmH); if (nq) fr(nq); fr(nqH); if (kbH) fr(kbH); if (kwH) fr(kwH); fr(upd);
        return;
      }
    }
  }
#endif
  if (!nq) nq = tmpf(R * (size_t)C);
  if (!kbH) kbH = tmp<half>(R * (size_t)C);
  if (!kwH) kwH = tmp<half>(KW * (size_t)C);
#if LF_OFOLD_LIN80
  const L lp0{tr.p + "blocks/", 0};
  const Wp wOutAll = lp0("output_gate_projection/weight");
  const Wp wCondAll = lp0("transition/conditioning_gate_projection/weight");
  const bool batchGates = (!EXACT && nb > 1 && wOutAll.h && wCondAll.h && (size_t)c.AP * (size_t)nb * (size_t)C <= ((size_t)64 << 20));
  half* outGateAllH = batchGates ? tmp<half>((size_t)c.AP * (size_t)(nb * C)) : nullptr;
  TmpFree<half> outGateAllHFbG(outGateAllH);
  half* condGateAllH = batchGates ? tmp<half>((size_t)c.AP * (size_t)(nb * C)) : nullptr;
  TmpFree<half> condGateAllHFbG(condGateAllH);
  if (batchGates) {
    lin80::gemmHalfOutRaw(condH, wOutAll.h, outGateAllH, c.AP, C, nb * C);
    lin80::gemmHalfOutRaw(cmH, wCondAll.h, condGateAllH, c.AP, C, nb * C);
  }
  const half* wAdaC = (batchGates && (size_t)c.AP * (size_t)nb * (size_t)(2 * C) <= ((size_t)64 << 20))
                          ? lin80::getFoldedAdaHalf(lp0("conditioned_norm/conditioning_projection/weight").h,
                                                    (const float*)lp0("conditioned_norm/conditioning_norm/weight"), nb, 2 * C, C)
                          : nullptr;
  const half* wAdaK = wAdaC ? lin80::getFoldedAdaHalf(lp0("key_value_norm/conditioning_projection/weight").h,
                                                      (const float*)lp0("key_value_norm/conditioning_norm/weight"), nb, 2 * C, C)
                            : nullptr;
  const half* wAdaT = wAdaK ? lin80::getFoldedAdaHalf(lp0("transition/conditioned_norm/conditioning_projection/weight").h,
                                                      (const float*)lp0("transition/conditioned_norm/conditioning_norm/weight"), nb, 2 * C, C)
                            : nullptr;
  half* adaAllCH = wAdaT ? tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C)) : nullptr;
  TmpFree<half> adaAllCHFbG(adaAllCH);
  half* adaAllKH = wAdaT ? tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C)) : nullptr;
  TmpFree<half> adaAllKHFbG(adaAllKH);
  half* adaAllTH = wAdaT ? tmp<half>((size_t)c.AP * (size_t)(nb * 2 * C)) : nullptr;
  TmpFree<half> adaAllTHFbG(adaAllTH);
  if (wAdaT) {
    half* cLnH = tmp<half>((size_t)c.AP * (size_t)C);
    TmpFree<half> cLnHFbG(cLnH);
    ln(cond, cLnH, c.AP, C);
    lin80::gemmHalfOutRaw(cLnH, wAdaC, adaAllCH, c.AP, C, nb * 2 * C);
    lin80::gemmHalfOutRaw(cLnH, wAdaK, adaAllKH, c.AP, C, nb * 2 * C);
    ln(cm, cLnH, c.AP, C);
    lin80::gemmHalfOutRaw(cLnH, wAdaT, adaAllTH, c.AP, C, nb * 2 * C);
    fr(cLnH);
  }
  float* g = batchGates ? nullptr : tmpf((size_t)c.AP * (size_t)C);
  TmpFree<float> gFbG(g);
  for (int b = 0; b < nb; ++b) {
    const L lp{tr.p + "blocks/", b};
    if (wAdaT) {
      lin80::lnAdaFinishDualHalfSS(nq, nqH, h, adaAllCH + (size_t)b * (size_t)(2 * C),
                                   lp("conditioned_norm/conditioning_scale_bias"), R, C, c.AP, nb * 2 * C);
      lin80::lnAdaFinishHalfSS<half, false>(kbH, nq, nullptr, adaAllKH + (size_t)b * (size_t)(2 * C),
                                            lp("key_value_norm/conditioning_scale_bias"), R, C, c.AP, nb * 2 * C);
    } else {
      adaLNDual(lp.sub("conditioned_norm"), h, R, C, cond, c.AP, C, nq, nqH);
      adaLNToHalf(lp.sub("key_value_norm"), nq, R, C, cond, c.AP, C, kbH);
    }
    gatherRowsHalf(kwH, kbH, kGatherNS, KW, C);
    project(lp.sub("attention/projection"), b);
    if (batchGates) {
      lin80::mulSigPeriodBiasHalf(h, upd, outGateAllH + (size_t)b * (size_t)C, lp("output_gate_projection/bias"), R, C, c.AP, nb * C);
    } else {
      lin(condH, lp("output_gate_projection/weight"), g, c.AP, C, C);
      mulSigPeriodBias(h, upd, g, lp("output_gate_projection/bias"), R, C, c.AP);
    }
    const L tp = lp.sub("transition");
    if (wAdaT) {
      lin80::lnAdaFinishHalfSS<float, true>(nq, h, validNS, adaAllTH + (size_t)b * (size_t)(2 * C),
                                            tp("conditioned_norm/conditioning_scale_bias"), R, C, c.AP, nb * 2 * C);
    } else {
      adaLNMaskedF32(tp.sub("conditioned_norm"), h, validNS, R, C, cm, c.AP, C, nq);
    }
    moeSwiglu(tp.sub("feed_forward"), nq, upd, R, C, groupsNS, validNS);
    if (batchGates) {
      lin80::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)C, tp("conditioning_gate_projection/bias"), R, C, c.AP, nb * C);
    } else {
      lin(cmH, tp("conditioning_gate_projection/weight"), g, c.AP, C, C);
      mulSigPeriodBias(h, upd, g, tp("conditioning_gate_projection/bias"), R, C, c.AP);
    }
  }
  fr(outGateAllH); fr(condGateAllH); fr(adaAllCH); fr(adaAllKH); fr(adaAllTH);
#else
  float* g = tmpf((size_t)c.AP * (size_t)C);
  for (int b = 0; b < nb; ++b) {
    const L lp{tr.p + "blocks/", b};
    adaLNDual(lp.sub("conditioned_norm"), h, R, C, cond, c.AP, C, nq, nqH);
    adaLNToHalf(lp.sub("key_value_norm"), nq, R, C, cond, c.AP, C, kbH);
    gatherRowsHalf(kwH, kbH, kGatherNS, KW, C);
    project(lp.sub("attention/projection"), b);
    lin(condH, lp("output_gate_projection/weight"), g, c.AP, C, C);
    mulSigPeriodBias(h, upd, g, lp("output_gate_projection/bias"), R, C, c.AP);
    const L tp = lp.sub("transition");
    adaLNMaskedF32(tp.sub("conditioned_norm"), h, validNS, R, C, cm, c.AP, C, nq);
    moeSwiglu(tp.sub("feed_forward"), nq, upd, R, C, groupsNS, validNS);
    lin(cmH, tp("conditioning_gate_projection/weight"), g, c.AP, C, C);
    mulSigPeriodBias(h, upd, g, tp("conditioning_gate_projection/bias"), R, C, c.AP);
  }
#endif
  fr(condH); fr(cm); fr(cmH); fr(nq); fr(nqH); fr(kbH); fr(kwH); fr(upd); fr(g);
}
#endif
#if LF_OFOLD_FLASH80_V2
// Only needed on a late rejection (e.g. the actual sample batch does not
// fit the launch grid). Read a single block, ignoring all padded columns.
__global__ void unpackTokBiasK(float* dst, const half* src, size_t n, int T, int H, int pitch) 
#if LF_OFOLD_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const size_t pair = i / H, h = i % H;
  dst[i] = __half2float(src[(h * T + pair / T) * pitch + pair % T]) * 0.6931471805599453f;
}
#else
;
#endif
#endif

// All token loops must consume the representation tokenBiasesT produced.
template <class TX>
inline void tokenAttention(const L& a, const Ctx& c, const DenoiseCtx& d, int b, int NS,
                           const TX* x, float* upd) {
  const size_t n = (size_t)c.T * c.T * d.Htok;
  AttnP ap = noBias();
#if LF_OFOLD_FLASH80_V2
  float* unpacked = nullptr;
  if (d.tokBiasStride) {
    ofoldFlash80::AttnP16 p{};
    p.bP = 1; p.bQ = d.tokBiasStride; p.bH = (long long)c.T * p.bQ; p.mP = 1;
    p.biasH = d.tokBiasH + (size_t)b * d.Htok * p.bH;
    half* converted = nullptr;
    const half* xh;
    if constexpr (std::is_same_v<TX, half>) xh = x;
    else {
      const size_t rows = (size_t)NS * c.T;
      converted = tmp<half>(rows * d.Ct);
      toHalfRowsK<TX><<<blocks(rows * d.Ct), 256, 0, STREAM>>>(x, converted, rows, d.Ct, d.Ct);
      xh = converted;
    }
    const bool ok = mhaHalf80(a, xh, xh, NS, c.T, c.T, d.Ct, d.Ct, d.Htok, p, upd
#if LF_OFOLD_FLASH90
                              , c.allTokLive, true
#endif
                              );
    fr(converted);
    if (ok) return;
    unpacked = tmpf(n);
    unpackTokBiasK<<<blocks(n), 256, 0, STREAM>>>(unpacked, p.biasH, n, c.T, d.Htok, d.tokBiasStride);
    ap.bias = unpacked;
  } else
#endif
  if (d.tokBiasH) ap.biasH = d.tokBiasH + (size_t)b * n;
  else ap.bias = d.tokBias + (size_t)b * n;
  ap.bP = 1; ap.bH = 1; ap.bQ = (long long)c.T * d.Htok; ap.bK = d.Htok;
#if LF_OFOLD_FUSE_ELEM
  if constexpr (std::is_same_v<TX, half>) mhaFusedH(a, x, x, NS, c.T, c.T, d.Ct, d.Ct, d.Htok, ap, upd);
  else
#endif
    mha(a, x, x, NS, c.T, c.T, d.Ct, d.Ct, d.Htok, ap, upd);
#if LF_OFOLD_FLASH80_V2
  fr(unpacked);
#endif
}
#ifndef LF_OFOLD_TOKCOND_HOIST
#define LF_OFOLD_TOKCOND_HOIST 0
#endif
#if LF_OFOLD_TOKCOND_HOIST
struct TokCondCache {
  bool ready = false;
  half *dsH = nullptr, *cmH = nullptr;
  float* cm = nullptr;
  half *outGateAllH = nullptr, *condGateAllH = nullptr, *adaAllAH = nullptr, *adaAllTH = nullptr;
  bool hasBatched = false;
  TokCondCache() = default;
  TokCondCache(const TokCondCache&) = delete;
  TokCondCache& operator=(const TokCondCache&) = delete;
  TokCondCache(TokCondCache&&) = delete;
  TokCondCache& operator=(TokCondCache&&) = delete;
  ~TokCondCache() { release(); }
  void release() {
    if (outGateAllH) { fr(outGateAllH); outGateAllH = nullptr; }
    if (condGateAllH) { fr(condGateAllH); condGateAllH = nullptr; }
    if (adaAllAH) { fr(adaAllAH); adaAllAH = nullptr; }
    if (adaAllTH) { fr(adaAllTH); adaAllTH = nullptr; }
    if (dsH) { fr(dsH); dsH = nullptr; }
    if (cm) { fr(cm); cm = nullptr; }
    if (cmH) { fr(cmH); cmH = nullptr; }
    ready = false;
    hasBatched = false;
  }
};
#endif

// the token encoder (24 PairBiasedConditioned blocks) on h [NS*T, Ct], conditioned on ds [T, Cs]
inline void tokenEncoder(const Ctx& c, const DenoiseCtx& d, float* h, const float* ds, int NS
#if LF_OFOLD_TOKCOND_HOIST
                         , TokCondCache* tc = nullptr
#endif
                         ) {
  const L te{"coordinate_denoiser/token_refiner/token_encoder/"};
  const size_t R = (size_t)NS * c.T;
#if LF_OFOLD_FUSE_ELEM
  if (!EXACT && !HALF.empty()) {
#if LF_OFOLD_TOKCOND_HOIST
    const bool tcOwn = !(tc && tc->ready);
    half* dsHOwn = tcOwn ? tmp<half>((size_t)c.T * (size_t)d.Cs) : nullptr;
    TmpFree<half> dsHG(dsHOwn);
    float* cmOwn = tcOwn ? tmpf((size_t)c.T * (size_t)d.Cs) : nullptr;
    TmpFree<float> cmG(cmOwn);
    half* cmHOwn = tcOwn ? tmp<half>((size_t)c.T * (size_t)d.Cs) : nullptr;
    TmpFree<half> cmHG(cmHOwn);
    half* dsH = tcOwn ? dsHOwn : tc->dsH;
    float* cm = tcOwn ? cmOwn : tc->cm;
    half* cmH = tcOwn ? cmHOwn : tc->cmH;
    if (tcOwn) prepCond(ds, d.tokValidNS, dsH, cm, cmH, c.T, d.Cs);
    if (tc && tcOwn) {
      tc->dsH = dsHOwn; dsHOwn = nullptr;
      tc->cm = cmOwn; cmOwn = nullptr;
      tc->cmH = cmHOwn; cmHOwn = nullptr;
      tc->ready = true;
    }
#else
    half* dsH = tmp<half>((size_t)c.T * (size_t)d.Cs);
    TmpFree<half> dsHG(dsH);
    float* cm = tmpf((size_t)c.T * (size_t)d.Cs);
    TmpFree<float> cmG(cm);
    half* cmH = tmp<half>((size_t)c.T * (size_t)d.Cs);
    TmpFree<half> cmHG(cmH);
    prepCond(ds, d.tokValidNS, dsH, cm, cmH, c.T, d.Cs);
#endif
    half* nrmH = tmp<half>(R * (size_t)d.Ct);
    TmpFree<half> nrmHG(nrmH);
    float* nrmF = nullptr;
    TmpFree<float> nrmFG(nrmF);
    float* upd = tmpf(R * (size_t)d.Ct);
    TmpFree<float> updG(upd);
#if LF_OFOLD_PAIRFUSE80 && (LF_OFOLD_PAIRFUSE80_V2 || LF_OFOLD_PAIRFUSE80_I8 || LF_OFOLD_RUNTIME_FP8)
    {
      const L bp0{"coordinate_denoiser/token_refiner/token_encoder/blocks/", 0};
      const Wp wOutAll = bp0("output_gate_projection/weight");
      const Wp wCondAll = bp0("transition/conditioning_gate_projection/weight");
      const bool batchGates = (d.nTok > 1 && wOutAll.h && wCondAll.h && (size_t)c.T * (size_t)d.nTok * (size_t)d.Ct <= ((size_t)64 << 20));
      const half* wAdaA = (batchGates && (size_t)c.T * (size_t)d.nTok * (size_t)(2 * d.Ct) <= ((size_t)96 << 20))
                              ? pairfuse80_diff::getFoldedAdaHalf(bp0("conditioned_norm/conditioning_projection/weight").h,
                                                                  (const float*)bp0("conditioned_norm/conditioning_norm/weight"),
                                                                  d.nTok, 2 * d.Ct, d.Cs)
                              : nullptr;
      const half* wAdaT = wAdaA ? pairfuse80_diff::getFoldedAdaHalf(bp0("transition/conditioned_norm/conditioning_projection/weight").h,
                                                                    (const float*)bp0("transition/conditioned_norm/conditioning_norm/weight"),
                                                                    d.nTok, 2 * d.Ct, d.Cs)
                                : nullptr;
      if (wAdaT) {
#if LF_OFOLD_TOKCOND_HOIST
        const bool needBatched = !(tc && tc->hasBatched);
        half* outGateAllOwn = needBatched ? tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct)) : nullptr;
        TmpFree<half> outGateAllG(outGateAllOwn);
        half* condGateAllOwn = needBatched ? tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct)) : nullptr;
        TmpFree<half> condGateAllG(condGateAllOwn);
        half* adaAllAOwn = needBatched ? tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct)) : nullptr;
        TmpFree<half> adaAllAG(adaAllAOwn);
        half* adaAllTOwn = needBatched ? tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct)) : nullptr;
        TmpFree<half> adaAllTG(adaAllTOwn);
        half* outGateAllH = needBatched ? outGateAllOwn : tc->outGateAllH;
        half* condGateAllH = needBatched ? condGateAllOwn : tc->condGateAllH;
        half* adaAllAH = needBatched ? adaAllAOwn : tc->adaAllAH;
        half* adaAllTH = needBatched ? adaAllTOwn : tc->adaAllTH;
        if (needBatched) {
          pairfuse80::gemmHalfOutRaw80(dsH, wOutAll.h, outGateAllH, c.T, d.Cs, d.nTok * d.Ct);
          pairfuse80::gemmHalfOutRaw80(cmH, wCondAll.h, condGateAllH, c.T, d.Cs, d.nTok * d.Ct);
          half* cLnH = tmp<half>((size_t)c.T * (size_t)d.Cs);
          TmpFree<half> cLnHG(cLnH);
          ln(ds, cLnH, c.T, d.Cs);
          pairfuse80::gemmHalfOutRaw80(cLnH, wAdaA, adaAllAH, c.T, d.Cs, d.nTok * 2 * d.Ct);
          ln(cm, cLnH, c.T, d.Cs);
          pairfuse80::gemmHalfOutRaw80(cLnH, wAdaT, adaAllTH, c.T, d.Cs, d.nTok * 2 * d.Ct);
          fr(cLnH);
          if (tc) {
            tc->outGateAllH = outGateAllOwn; outGateAllOwn = nullptr;
            tc->condGateAllH = condGateAllOwn; condGateAllOwn = nullptr;
            tc->adaAllAH = adaAllAOwn; adaAllAOwn = nullptr;
            tc->adaAllTH = adaAllTOwn; adaAllTOwn = nullptr;
            tc->hasBatched = true; tc->ready = true;
          }
        }
#else
        half* outGateAllH = tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct));
        TmpFree<half> outGateAllG(outGateAllH);
        half* condGateAllH = tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct));
        TmpFree<half> condGateAllG(condGateAllH);
        half* adaAllAH = tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct));
        TmpFree<half> adaAllAG(adaAllAH);
        half* adaAllTH = tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct));
        TmpFree<half> adaAllTG(adaAllTH);
        pairfuse80::gemmHalfOutRaw80(dsH, wOutAll.h, outGateAllH, c.T, d.Cs, d.nTok * d.Ct);
        pairfuse80::gemmHalfOutRaw80(cmH, wCondAll.h, condGateAllH, c.T, d.Cs, d.nTok * d.Ct);
        half* cLnH = tmp<half>((size_t)c.T * (size_t)d.Cs);
        TmpFree<half> cLnHG(cLnH);
        ln(ds, cLnH, c.T, d.Cs);
        pairfuse80::gemmHalfOutRaw80(cLnH, wAdaA, adaAllAH, c.T, d.Cs, d.nTok * 2 * d.Ct);
        ln(cm, cLnH, c.T, d.Cs);
        pairfuse80::gemmHalfOutRaw80(cLnH, wAdaT, adaAllTH, c.T, d.Cs, d.nTok * 2 * d.Ct);
        fr(cLnH);
#endif
#if (LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8) && (LF_OFOLD_PAIRFUSE80_I8 || LF_OFOLD_RUNTIME_FP8) && (LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_RUNTIME_FP8) && LF_OFOLD_FLASH80_V2
        {
          bool useTokI8 = (ofo::ofoldUseHalfMoeBridge() &&
                           pairfuse80::pairI8Enabled() &&
                           d.tokBiasStride != 0 && d.tokBiasH != nullptr &&
                           pairfuse80_diff::canTokI8Vec4(d.Ct, d.nTok * d.Ct, d.nTok * 2 * d.Ct, h, upd,
                                                         outGateAllH, condGateAllH, adaAllAH, adaAllTH, nrmH));
          const long long tokBiasBlkH = (long long)c.T * (long long)d.tokBiasStride;
          for (int b = 0; b < d.nTok && useTokI8; ++b) {
            const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
            const half* bBiasH = d.tokBiasH + (size_t)b * (size_t)d.Htok * (size_t)tokBiasBlkH;
            if (!pairfuse80_diff::preflightTokPreQuantI8(bp.sub("attention/projection"), NS, c.T, d.Ct, d.Htok,
                                                          bBiasH, d.tokBiasStride) ||
                !ofo::canMoeSwigluHalfNative(bp.sub("transition/feed_forward"), d.Ct)) {
              useTokI8 = false;
            }
          }
          if (useTokI8) {
            const size_t padR = (R + 15u) & ~size_t(15u);
            int8_t* nrmI8 = tmp<int8_t>(padR * (size_t)d.Ct);
            TmpFree<int8_t> nrmI8G(nrmI8);
            float* nrmSc = tmpf(padR);
            TmpFree<float> nrmScG(nrmSc);
            if ((((uintptr_t)nrmI8) & 7u) == 0) {
#if LF_OFOLD_PAIRFUSE80_V3
              const bool useHalfUpd = (R >= 324u && (d.Ct == 256 || d.Ct == 512 || d.Ct == 768) && ((d.nTok * d.Ct) & 7) == 0 && ((d.nTok * 2 * d.Ct) & 7) == 0);
              half* updH = useHalfUpd ? tmp<half>(R * (size_t)d.Ct) : nullptr;
              TmpFree<half> updHG(updH);
#else
              constexpr bool useHalfUpd = false;
              half* updH = nullptr;
#endif
              pairfuse80_diff::launchLnAdaFinishToI8(
                  nrmI8, nrmSc, h, adaAllAH, bp0("conditioned_norm/conditioning_scale_bias"),
                  d.nTok * 2 * d.Ct, R, padR, d.Ct, c.T);
              for (int b = 0; b < d.nTok; ++b) {
                const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
                ofoldFlash80::AttnP16 p16{};
                p16.bP = 1; p16.bQ = d.tokBiasStride; p16.bH = (long long)c.T * p16.bQ; p16.mP = 1;
                p16.biasH = d.tokBiasH + (size_t)b * d.Htok * p16.bH;
                const L tp = bp.sub("transition");
#if LF_OFOLD_PAIRFUSE80_V3
                if (useHalfUpd && pairfuse80_diff::mhaHalf80TokPreQuantI8ToHalf(
                        bp.sub("attention/projection"), nrmI8, nrmSc, NS, c.T, d.Ct, d.Htok, p16, updH)) {
                  if (!pairfuse80_diff::tryLaunchResMulSigLnAdaFromHalf<half, true>(
                          h, updH, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
                          nrmH, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                          tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T)) {
                    moeHalfToFloat(upd, updH, R * (size_t)d.Ct);
                    pairfuse80_diff::launchResMulSigLnAda<half, true>(
                        h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
                        nrmH, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                        tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
                  }
                } else
#endif
                {
                  if (!pairfuse80_diff::mhaHalf80TokPreQuantI8(
                          bp.sub("attention/projection"), nrmI8, nrmSc, NS, c.T, d.Ct, d.Htok, p16, upd)) {
                    lfFailJob("ofold: mhaHalf80TokPreQuantI8 failed after preflight in tokenEncoder");
                  }
                  pairfuse80_diff::launchResMulSigLnAda<half, true>(
                      h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
                      nrmH, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                      tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
                }
                moeSwigluHalf(tp.sub("feed_forward"), nrmH, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
                if (b + 1 < d.nTok) {
                  const L bpNext{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b + 1};
                  pairfuse80_diff::launchResMulSigLnAdaToI8(
                      h, upd, condGateAllH + (size_t)b * (size_t)d.Ct, tp("conditioning_gate_projection/bias"), d.nTok * d.Ct,
                      nrmI8, nrmSc, adaAllAH + (size_t)(b + 1) * (size_t)(2 * d.Ct),
                      bpNext("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, padR, d.Ct, c.T);
                } else {
                  pairfuse80_diff::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)d.Ct,
                                                        tp("conditioning_gate_projection/bias"), R, d.Ct, c.T, d.nTok * d.Ct);
                }
              }
              if (updH) fr(updH);
              fr(nrmI8); fr(nrmSc);
#if LF_OFOLD_TOKCOND_HOIST
              if (!tc) { fr(outGateAllOwn); fr(condGateAllOwn); fr(adaAllAOwn); fr(adaAllTOwn); fr(dsHOwn); fr(cmOwn); fr(cmHOwn); }
              fr(nrmH); fr(upd);
#else
              fr(outGateAllH); fr(condGateAllH); fr(adaAllAH); fr(adaAllTH);
              fr(dsH); fr(cm); fr(cmH); fr(nrmH); fr(upd);
#endif
              (void)te;
              return;
            }
            fr(nrmI8); fr(nrmSc);
          }
        }
#endif
#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
        bool useHalfMoe = ((((uintptr_t)nrmH) & 15u) == 0);
        for (int b = 0; b < d.nTok && useHalfMoe; ++b) {
          if (!ofo::canMoeSwigluHalfNative(L{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b}.sub("transition/feed_forward"), d.Ct)) {
            useHalfMoe = false;
          }
        }
#else
        constexpr bool useHalfMoe = false;
#endif
        if (!useHalfMoe) nrmF = tmpf(R * (size_t)d.Ct);
        pairfuse80_diff::lnAdaFinishHalfSS<half, false>(nrmH, h, nullptr, adaAllAH,
                                                        bp0("conditioned_norm/conditioning_scale_bias"), R, d.Ct, c.T, d.nTok * 2 * d.Ct);
        for (int b = 0; b < d.nTok; ++b) {
          const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
          tokenAttention(bp.sub("attention/projection"), c, d, b, NS, nrmH, upd);
          const L tp = bp.sub("transition");
#if LF_OFOLD_HALF_MOE_BRIDGE || LF_OFOLD_RUNTIME_FP8
          if (useHalfMoe) {
            pairfuse80_diff::launchResMulSigLnAda<half, true>(
                h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
                nrmH, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
            moeSwigluHalf(tp.sub("feed_forward"), nrmH, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
          } else {
            pairfuse80_diff::launchResMulSigLnAda<float, true>(
                h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
                nrmF, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
            moeSwiglu(tp.sub("feed_forward"), nrmF, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
          }
#else
          pairfuse80_diff::launchResMulSigLnAda<float, true>(
              h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"), d.nTok * d.Ct,
              nrmF, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
              tp("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
          moeSwiglu(tp.sub("feed_forward"), nrmF, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
#endif
          if (b + 1 < d.nTok) {
            const L bpNext{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b + 1};
            pairfuse80_diff::launchResMulSigLnAda<half, false>(
                h, upd, condGateAllH + (size_t)b * (size_t)d.Ct, tp("conditioning_gate_projection/bias"), d.nTok * d.Ct,
                nrmH, nullptr, adaAllAH + (size_t)(b + 1) * (size_t)(2 * d.Ct),
                bpNext("conditioned_norm/conditioning_scale_bias"), d.nTok * 2 * d.Ct, R, d.Ct, c.T);
          } else {
            pairfuse80_diff::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)d.Ct,
                                                  tp("conditioning_gate_projection/bias"), R, d.Ct, c.T, d.nTok * d.Ct);
          }
        }
#if LF_OFOLD_TOKCOND_HOIST
        if (!tc) { fr(outGateAllOwn); fr(condGateAllOwn); fr(adaAllAOwn); fr(adaAllTOwn); fr(dsHOwn); fr(cmOwn); fr(cmHOwn); }
        fr(nrmH); if (nrmF) fr(nrmF); fr(upd);
#else
        fr(outGateAllH); fr(condGateAllH); fr(adaAllAH); fr(adaAllTH);
        fr(dsH); fr(cm); fr(cmH); fr(nrmH); if (nrmF) fr(nrmF); fr(upd);
#endif
        (void)te;
        return;
      }
    }
#endif
    nrmF = tmpf(R * (size_t)d.Ct);
#if LF_OFOLD_LIN80
    const L bp0{"coordinate_denoiser/token_refiner/token_encoder/blocks/", 0};
    const Wp wOutAll = bp0("output_gate_projection/weight");
    const Wp wCondAll = bp0("transition/conditioning_gate_projection/weight");
    const bool batchGates = (d.nTok > 1 && wOutAll.h && wCondAll.h && (size_t)c.T * (size_t)d.nTok * (size_t)d.Ct <= ((size_t)64 << 20));
    half* outGateAllH = batchGates ? tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct)) : nullptr;
    TmpFree<half> outGateAllHFbG(outGateAllH);
    half* condGateAllH = batchGates ? tmp<half>((size_t)c.T * (size_t)(d.nTok * d.Ct)) : nullptr;
    TmpFree<half> condGateAllHFbG(condGateAllH);
    if (batchGates) {
      lin80::gemmHalfOutRaw(dsH, wOutAll.h, outGateAllH, c.T, d.Cs, d.nTok * d.Ct);
      lin80::gemmHalfOutRaw(cmH, wCondAll.h, condGateAllH, c.T, d.Cs, d.nTok * d.Ct);
    }
    const half* wAdaA = (batchGates && (size_t)c.T * (size_t)d.nTok * (size_t)(2 * d.Ct) <= ((size_t)96 << 20))
                            ? lin80::getFoldedAdaHalf(bp0("conditioned_norm/conditioning_projection/weight").h,
                                                      (const float*)bp0("conditioned_norm/conditioning_norm/weight"),
                                                      d.nTok, 2 * d.Ct, d.Cs)
                            : nullptr;
    const half* wAdaT = wAdaA ? lin80::getFoldedAdaHalf(bp0("transition/conditioned_norm/conditioning_projection/weight").h,
                                                        (const float*)bp0("transition/conditioned_norm/conditioning_norm/weight"),
                                                        d.nTok, 2 * d.Ct, d.Cs)
                              : nullptr;
    half* adaAllAH = wAdaT ? tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct)) : nullptr;
    TmpFree<half> adaAllAHFbG(adaAllAH);
    half* adaAllTH = wAdaT ? tmp<half>((size_t)c.T * (size_t)(d.nTok * 2 * d.Ct)) : nullptr;
    TmpFree<half> adaAllTHFbG(adaAllTH);
    if (wAdaT) {
      half* cLnH = tmp<half>((size_t)c.T * (size_t)d.Cs);
      TmpFree<half> cLnHFbG(cLnH);
      ln(ds, cLnH, c.T, d.Cs);
      lin80::gemmHalfOutRaw(cLnH, wAdaA, adaAllAH, c.T, d.Cs, d.nTok * 2 * d.Ct);
      ln(cm, cLnH, c.T, d.Cs);
      lin80::gemmHalfOutRaw(cLnH, wAdaT, adaAllTH, c.T, d.Cs, d.nTok * 2 * d.Ct);
      fr(cLnH);
    }
    float* g = batchGates ? nullptr : tmpf((size_t)c.T * (size_t)d.Ct);
    TmpFree<float> gFbG(g);
    for (int b = 0; b < d.nTok; ++b) {
      const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
      if (wAdaT) {
        lin80::lnAdaFinishHalfSS<half, false>(nrmH, h, nullptr, adaAllAH + (size_t)b * (size_t)(2 * d.Ct),
                                              bp("conditioned_norm/conditioning_scale_bias"), R, d.Ct, c.T, d.nTok * 2 * d.Ct);
      } else {
        adaLNToHalf(bp.sub("conditioned_norm"), h, R, d.Ct, ds, c.T, d.Cs, nrmH);
      }
      tokenAttention(bp.sub("attention/projection"), c, d, b, NS, nrmH, upd);
      if (batchGates) {
        lin80::mulSigPeriodBiasHalf(h, upd, outGateAllH + (size_t)b * (size_t)d.Ct, bp("output_gate_projection/bias"),
                                    R, d.Ct, c.T, d.nTok * d.Ct);
      } else {
        lin(dsH, bp("output_gate_projection/weight"), g, c.T, d.Cs, d.Ct);
        mulSigPeriodBias(h, upd, g, bp("output_gate_projection/bias"), R, d.Ct, c.T);
      }
      const L tp = bp.sub("transition");
      if (wAdaT) {
        lin80::lnAdaFinishHalfSS<float, true>(nrmF, h, d.tokValidNS, adaAllTH + (size_t)b * (size_t)(2 * d.Ct),
                                              tp("conditioned_norm/conditioning_scale_bias"), R, d.Ct, c.T, d.nTok * 2 * d.Ct);
      } else {
        adaLNMaskedF32(tp.sub("conditioned_norm"), h, d.tokValidNS, R, d.Ct, cm, c.T, d.Cs, nrmF);
      }
      moeSwiglu(tp.sub("feed_forward"), nrmF, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
      if (batchGates) {
        lin80::mulSigPeriodBiasHalf(h, upd, condGateAllH + (size_t)b * (size_t)d.Ct, tp("conditioning_gate_projection/bias"),
                                    R, d.Ct, c.T, d.nTok * d.Ct);
      } else {
        lin(cmH, tp("conditioning_gate_projection/weight"), g, c.T, d.Cs, d.Ct);
        mulSigPeriodBias(h, upd, g, tp("conditioning_gate_projection/bias"), R, d.Ct, c.T);
      }
    }
    fr(outGateAllH); fr(condGateAllH); fr(adaAllAH); fr(adaAllTH);
#else
    float* g = tmpf((size_t)c.T * (size_t)d.Ct);
    for (int b = 0; b < d.nTok; ++b) {
      const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
      adaLNToHalf(bp.sub("conditioned_norm"), h, R, d.Ct, ds, c.T, d.Cs, nrmH);
      tokenAttention(bp.sub("attention/projection"), c, d, b, NS, nrmH, upd);
      lin(dsH, bp("output_gate_projection/weight"), g, c.T, d.Cs, d.Ct);
      mulSigPeriodBias(h, upd, g, bp("output_gate_projection/bias"), R, d.Ct, c.T);
      const L tp = bp.sub("transition");
      adaLNMaskedF32(tp.sub("conditioned_norm"), h, d.tokValidNS, R, d.Ct, cm, c.T, d.Cs, nrmF);
      moeSwiglu(tp.sub("feed_forward"), nrmF, upd, R, d.Ct, d.tokGroupsNS, d.tokValidNS);
      lin(cmH, tp("conditioning_gate_projection/weight"), g, c.T, d.Cs, d.Ct);
      mulSigPeriodBias(h, upd, g, tp("conditioning_gate_projection/bias"), R, d.Ct, c.T);
    }
#endif
#if LF_OFOLD_TOKCOND_HOIST
    if (!tc) { fr(dsHOwn); fr(cmOwn); fr(cmHOwn); }
    fr(nrmH); fr(nrmF); fr(upd); fr(g);
#else
    fr(dsH); fr(cm); fr(cmH); fr(nrmH); fr(nrmF); fr(upd); fr(g);
#endif
    (void)te;
    return;
  }
#endif
  float* nrm = tmpf(R * d.Ct); float* upd = tmpf(R * d.Ct); float* g = tmpf((size_t)c.T * d.Ct);
  for (int b = 0; b < d.nTok; ++b) {
    const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
    adaLN(bp.sub("conditioned_norm"), h, R, d.Ct, ds, c.T, d.Cs, nrm);
    tokenAttention(bp.sub("attention/projection"), c, d, b, NS, nrm, upd);
    lin(ds, bp("output_gate_projection/weight"), g, c.T, d.Cs, d.Ct, bp("output_gate_projection/bias"));
    mulSigPeriodK<<<blocks(R * d.Ct), 256, 0, STREAM>>>(h, upd, g, R, d.Ct, c.T, 1);
    moeCondTransition(bp.sub("transition"), h, R, d.Ct, ds, c.T, d.Cs, d.tokGroupsNS, d.tokValidNS);
  }
  fr(nrm); fr(upd); fr(g);
  (void)te;
}
#if LF_OFOLD_GRAPH
struct DenoiseGraphKey {
  const Ctx* ctx = nullptr;
  int T = 0, AP = 0, NW = 0, NS = 0;
  const float* xIn = nullptr;
  float* out = nullptr;
  const float* single = nullptr;
  const float* atomCond = nullptr;
  const float* encBias = nullptr;
  const float* decBias = nullptr;
  const float* tokBias = nullptr;
  const half* tokBiasH = nullptr;
#if LF_OFOLD_FLASH80_V2
  const half* encBiasH = nullptr;
  const half* decBiasH = nullptr;
  int tokBiasStride = 0;
#endif
  bool exact = false;
#if LF_OFOLD_FLASH90
  bool allTokLive = false;
  int flash90Mode = 0;
#endif
  uint64_t arenaEpoch = 0, memGen = 0;
  bool operator==(const DenoiseGraphKey& o) const {
    return ctx == o.ctx && T == o.T && AP == o.AP && NW == o.NW && NS == o.NS &&
           xIn == o.xIn && out == o.out && single == o.single && atomCond == o.atomCond &&
           encBias == o.encBias && decBias == o.decBias && tokBias == o.tokBias && tokBiasH == o.tokBiasH &&
#if LF_OFOLD_FLASH80_V2
           encBiasH == o.encBiasH && decBiasH == o.decBiasH && tokBiasStride == o.tokBiasStride &&
#endif
           exact == o.exact &&
#if LF_OFOLD_FLASH90
           allTokLive == o.allTokLive && flash90Mode == o.flash90Mode &&
#endif
           arenaEpoch == o.arenaEpoch && memGen == o.memGen;
  }
};
struct DenoiseGraphCache {
  DenoiseGraphKey key{};
  cudaGraphExec_t exec[2] = {nullptr, nullptr};
  bool warmed[2] = {false, false};
  bool refused[2] = {false, false};
  SigmaParams* dParams = nullptr;
  bool hooked = false;
  void destroyGraphs() {
    for (int i = 0; i < 2; ++i) {
      if (exec[i]) { CK(cudaGraphExecDestroy(exec[i])); exec[i] = nullptr; }
      warmed[i] = false;
      refused[i] = false;
    }
    key = DenoiseGraphKey{};
  }
  void destroyAll() {
    if ((exec[0] || exec[1] || dParams) && !capturingNow()) CK(cudaStreamSynchronize(STREAM));
    destroyGraphs();
    if (dParams) { CK(lfFree(dParams)); dParams = nullptr; }
  }
};
inline DenoiseGraphCache& denoiseGraphCache() {
  static LF_TLS DenoiseGraphCache gc;
  if (!gc.hooked) {
    gc.hooked = true;
    ARENA_RELEASE_HOOKS.push_back([] { denoiseGraphCache().destroyGraphs(); });
    FORGET_HOOKS.push_back([] { denoiseGraphCache().destroyAll(); });
  }
  return gc;
}
inline void destroyDenoiseGraphs() { denoiseGraphCache().destroyGraphs(); }
inline void resetGraphAndArena() {
  denoiseGraphCache().destroyAll();
  trunkGraphCache().destroy();
  tempArena().releaseAll();
}
inline void denoiseCore(const Ctx& c, DenoiseCtx& d, const float* xIn, bool highNoise, const SigmaParams* dParams,
                        float* out, int NS) {
#if LF_OFOLD_MOE_LP
  ScopedDiffusion diffGuard;
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  dmx8::SkipGuard dmxSkip(LF_OFOLD_DENSE_MX8_DIFF_MODE == 0 || (LF_OFOLD_DENSE_MX8_DIFF_MODE == 1 && !highNoise));
#endif
#if LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  moe120::SkipGuard moeSkip(!highNoise);
#endif
  const L p{"coordinate_denoiser/"};
  const size_t R = (size_t)NS * c.AP, RT = (size_t)NS * c.T;
  float* x = tmpf(R * 3);
  maskPosK<<<blocks(R * 3), 256, 0, STREAM>>>(x, xIn, c.atomMask, R, c.AP);
  const L cd = p.sub("conditioner");
  const int Ne = cd.dim("noise_embedding/projection/bias", 0);
  float* ds = tmpf((size_t)c.T * d.Cs);
  {
    float* e = tmpf(Ne); float* noise = tmpf(d.Cs);
    noiseEmbDevK<<<blocks(Ne), 256, 0, STREAM>>>(e, cd("noise_embedding/projection/weight"), cd("noise_embedding/projection/bias"), Ne, dParams);
#if LF_OFOLD_FUSE_ELEM
    const Wp npw = cd("noise_projection/weight");
    if (!EXACT && npw.h) {
      half* enH = tmp<half>(Ne);
      ln(e, enH, 1, Ne, cd("noise_norm/weight"));
      lin(enH, npw, noise, 1, Ne, d.Cs);
      fr(enH);
    } else
#endif
    {
      float* en = tmpf(Ne);
      ln(e, en, 1, Ne, cd("noise_norm/weight"));
      lin(en, cd("noise_projection/weight"), noise, 1, Ne, d.Cs);
      fr(en);
    }
    perm(ds, noise, c.T, 1, d.Cs, 0, 0, 1);
    add(ds, d.single, (size_t)c.T * d.Cs);
    const int nt = dimP("coordinate_denoiser/conditioner/transitions/input_norm/weight", 0);
    for (int i = 0; i < nt; ++i)
      moeTransition(L{"coordinate_denoiser/conditioner/transitions/", i}, ds, c.T, d.Cs, c.tokGroup, c.tokMask);
    fr(e); fr(noise);
  }
  float* aq = tmpf(R * d.Ca);
  noisyPosDevK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, d.atomCond, x, p("atom_encoder/noisy_position_projection/weight"), R, c.AP, d.Ca, dParams);
#if LF_OFOLD_FUSE_ELEM
  if (!EXACT && !HALF.empty())
    localAtomAttentionFused(p.sub("atom_encoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.encBias, d.Hatom,
                            d.groupsNS, d.validNS, d.kGatherNS
#if LF_OFOLD_FLASH80_V2
                            , d.encBiasH
#endif
                            );
  else
#endif
    localAtomAttention(p.sub("atom_encoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.encBias, d.Hatom,
                       d.groupsNS, d.validNS, d.kGatherNS);
  float* ap = tmpf(R * d.Ct); float* tok = tmpf(RT * d.Ct);
  lin(aq, p("atom_encoder/token_projection/weight"), ap, R, d.Ca, d.Ct);
  tokenMeanK<<<blocks(RT * d.Ct), 256, 0, STREAM>>>(tok, ap, c.tokStart, c.tokList, c.atomMask, c.T, c.AP, d.Ct, NS, d.Ct);
  fr(ap);
  const L tr = p.sub("token_refiner");
  float* initial = tok;
  {
    float* st = tmpf((size_t)c.T * d.Ct); float* stt = tmpf(RT * d.Ct);
#if LF_OFOLD_FUSE_ELEM
    const Wp stw = tr("single_to_token_projection/weight");
    if (!EXACT && stw.h) {
      half* snH = tmp<half>((size_t)c.T * d.Cs);
      ln(ds, snH, c.T, d.Cs, tr("single_norm/weight"));
      lin(snH, stw, st, c.T, d.Cs, d.Ct);
      fr(snH);
    } else
#endif
    {
      float* sn = tmpf((size_t)c.T * d.Cs);
      ln(ds, sn, c.T, d.Cs, tr("single_norm/weight"));
      lin(sn, tr("single_to_token_projection/weight"), st, c.T, d.Cs, d.Ct);
      fr(sn);
    }
    perm(stt, st, NS, c.T, d.Ct, 0, d.Ct, 1);
    add(initial, stt, RT * d.Ct);
    fr(st); fr(stt);
  }
  float* h = tmpf(RT * d.Ct);
  copyD(h, initial, RT * d.Ct);
#if LF_OFOLD_TOKCOND_HOIST
  TokCondCache tokCond{};
  if (highNoise) {
    tokenEncoder(c, d, h, ds, NS, &tokCond);
#else
  if (highNoise) {
    tokenEncoder(c, d, h, ds, NS);
#endif
#if LF_OFOLD_FUSE_ELEM
    const Wp lpw = tr("loop_projection/weight");
    if (!EXACT && lpw.h) {
      half* pnH = tmp<half>(RT * d.Ct);
      ln(h, pnH, RT, d.Ct, tr("loop_norm/weight"));
      copyD(h, initial, RT * d.Ct);
      lin(pnH, lpw, h, RT, d.Ct, d.Ct, nullptr, 1.f);
      fr(pnH);
    } else
#endif
    {
      float* pn = tmpf(RT * d.Ct);
      ln(h, pn, RT, d.Ct, tr("loop_norm/weight"));
      copyD(h, initial, RT * d.Ct);
      lin(pn, tr("loop_projection/weight"), h, RT, d.Ct, d.Ct, nullptr, 1.f);
      fr(pn);
    }
  }
#if LF_OFOLD_TOKCOND_HOIST
  tokenEncoder(c, d, h, ds, NS, highNoise ? &tokCond : nullptr);
  if (highNoise) tokCond.release();
#else
  tokenEncoder(c, d, h, ds, NS);
#endif
  {
    float* y = tmpf(RT * d.Ca);
#if LF_OFOLD_FUSE_ELEM
    const Wp dtw = p("atom_decoder/token_projection/weight");
    if (!EXACT && dtw.h) {
      half* hH = tmp<half>(RT * d.Ct);
      ln(h, hH, RT, d.Ct, tr("token_norm/weight"));
      lin(hH, dtw, y, RT, d.Ct, d.Ca);
      fr(hH);
    } else
#endif
    {
      ln(h, h, RT, d.Ct, tr("token_norm/weight"));
      lin(h, p("atom_decoder/token_projection/weight"), y, RT, d.Ct, d.Ca);
    }
    tokToAtomK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, y, c.atomTok, NS, c.AP, c.T, d.Ca);
    fr(y);
  }
#if LF_OFOLD_FUSE_ELEM
  if (!EXACT && !HALF.empty())
    localAtomAttentionFused(p.sub("atom_decoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.decBias, d.Hatom,
                            d.groupsNS, d.validNS, d.kGatherNS
#if LF_OFOLD_FLASH80_V2
                            , d.decBiasH
#endif
                            );
  else
#endif
    localAtomAttention(p.sub("atom_decoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.decBias, d.Hatom,
                       d.groupsNS, d.validNS, d.kGatherNS);
  float* upd = tmpf(R * 3);
#if LF_OFOLD_FUSE_ELEM
  const Wp puw = p("atom_decoder/position_update_projection/weight");
  if (!EXACT && puw.h) {
    half* anH = tmp<half>(R * d.Ca);
    ln(aq, anH, R, d.Ca, p("atom_decoder/position_norm/weight"));
    lin(anH, puw, upd, R, d.Ca, 3);
    fr(anH);
  } else
#endif
  {
    float* an = tmpf(R * d.Ca);
    ln(aq, an, R, d.Ca, p("atom_decoder/position_norm/weight"));
    lin(an, p("atom_decoder/position_update_projection/weight"), upd, R, d.Ca, 3);
    fr(an);
  }
  edmOutDevK<<<blocks(R * 3), 256, 0, STREAM>>>(out, x, upd, c.atomMask, R, c.AP, dParams);
  fr(x); fr(ds); fr(aq); fr(tok); fr(h); fr(upd);
}
#endif
// D(x) for NS samples: x, out [NS*AP, 3]; passes: the token refiner's loop (2 at sigma >= 16 in eval)
inline void denoise(const Ctx& c, DenoiseCtx& d, const float* xIn, float sigma, float* out, int NS) {
  denoiseBatch(c, d, NS);
  const float sd2 = SIGMA_DATA * SIGMA_DATA;
  const float cin = 1.f / sqrtf(sigma * sigma + sd2), cskip = sd2 / (sigma * sigma + sd2);
  const float cout = sigma * SIGMA_DATA / sqrtf(sigma * sigma + sd2);
  const float cnoise = (logf(sigma) - logf(SIGMA_DATA)) * 0.25f;
#if LF_OFOLD_GRAPH
  auto& gc = denoiseGraphCache();
  if (!gc.dParams) gc.dParams = directAlloc<SigmaParams>(1);
  const int hi = sigma >= 16.f ? 1 : 0;
  setSigmaParamsK<<<1, 1, 0, STREAM>>>(gc.dParams, cin, cskip, cout, cnoise);
  if (!graphsEnabled() || STAGES) {
    denoiseCore(c, d, xIn, hi != 0, gc.dParams, out, NS);
    return;
  }
  DenoiseGraphKey cur{&c, c.T, c.AP, c.NW, NS, xIn, out, d.single, d.atomCond, d.encBias, d.decBias,
                      d.tokBias, d.tokBiasH,
#if LF_OFOLD_FLASH80_V2
                      d.encBiasH, d.decBiasH, d.tokBiasStride,
#endif
                      EXACT,
#if LF_OFOLD_FLASH90
                      c.allTokLive, ofo::flash90::modeMask(),
#endif
                      tempArena().epoch, MEM_GEN};
  if (!(cur == gc.key)) { gc.destroyGraphs(); gc.key = cur; }
  if (!gc.warmed[hi]) {
    denoiseCore(c, d, xIn, hi != 0, gc.dParams, out, NS);
    gc.warmed[hi] = true;
    if (hi == 1) gc.warmed[0] = true;   // high-noise allocations & cuBLAS shapes are a strict superset of low-noise
    // Preserve invalidation if the other noise regime has a graph, or
    // if returning idle slabs reset the key during the eager pass.
    if (!gc.exec[1 - hi] && gc.key == cur) gc.key.memGen = MEM_GEN;
    return;
  }
  if (!gc.exec[hi] && !gc.refused[hi]) {
    if (!tryCaptureGraph(gc.exec[hi], [&] { denoiseCore(c, d, xIn, hi != 0, gc.dParams, out, NS); }))
      gc.refused[hi] = true;
  }
  if (gc.exec[hi]) CK(cudaGraphLaunch(gc.exec[hi], STREAM));
  else denoiseCore(c, d, xIn, hi != 0, gc.dParams, out, NS);
  return;
#else
#if LF_OFOLD_MOE_LP
  ScopedDiffusion diffGuard;
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  const bool highNoise = (sigma >= 16.f);
  dmx8::SkipGuard dmxSkip(LF_OFOLD_DENSE_MX8_DIFF_MODE == 0 || (LF_OFOLD_DENSE_MX8_DIFF_MODE == 1 && !highNoise));
#endif
#if LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  moe120::SkipGuard moeSkip(!(sigma >= 16.f));
#endif
  const L p{"coordinate_denoiser/"};
  const size_t R = (size_t)NS * c.AP, RT = (size_t)NS * c.T;
  float* x = tmpf(R * 3);
  maskPosK<<<blocks(R * 3), 256, 0, STREAM>>>(x, xIn, c.atomMask, R, c.AP);
  // the noise conditioning
  const L cd = p.sub("conditioner");
  const int Ne = cd.dim("noise_embedding/projection/bias", 0);
  float* ds = tmpf((size_t)c.T * d.Cs);
  {
    float* e = tmpf(Ne); float* noise = tmpf(d.Cs);
    noiseEmbK<<<blocks(Ne), 256, 0, STREAM>>>(e, cd("noise_embedding/projection/weight"), cd("noise_embedding/projection/bias"), Ne, cnoise);
#if LF_OFOLD_FUSE_ELEM
    const Wp npw = cd("noise_projection/weight");
    if (!EXACT && npw.h) {
      half* enH = tmp<half>(Ne);
      ln(e, enH, 1, Ne, cd("noise_norm/weight"));
      lin(enH, npw, noise, 1, Ne, d.Cs);
      fr(enH);
    } else
#endif
    {
      float* en = tmpf(Ne);
      ln(e, en, 1, Ne, cd("noise_norm/weight"));
      lin(en, cd("noise_projection/weight"), noise, 1, Ne, d.Cs);
      fr(en);
    }
    perm(ds, noise, c.T, 1, d.Cs, 0, 0, 1);
    add(ds, d.single, (size_t)c.T * d.Cs);
    const int nt = dimP("coordinate_denoiser/conditioner/transitions/input_norm/weight", 0);
    for (int i = 0; i < nt; ++i)
      moeTransition(L{"coordinate_denoiser/conditioner/transitions/", i}, ds, c.T, d.Cs, c.tokGroup, c.tokMask);
    fr(e); fr(noise);
  }
  // the atom encoder
  float* aq = tmpf(R * d.Ca);
  noisyPosK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, d.atomCond, x, p("atom_encoder/noisy_position_projection/weight"), R, c.AP, d.Ca, cin);
#if LF_OFOLD_FUSE_ELEM
  if (!EXACT && !HALF.empty())
    localAtomAttentionFused(p.sub("atom_encoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.encBias, d.Hatom,
                            d.groupsNS, d.validNS, d.kGatherNS
#if LF_OFOLD_FLASH80_V2
                            , d.encBiasH
#endif
                            );
  else
#endif
    localAtomAttention(p.sub("atom_encoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.encBias, d.Hatom,
                       d.groupsNS, d.validNS, d.kGatherNS);
  float* ap = tmpf(R * d.Ct); float* tok = tmpf(RT * d.Ct);
  lin(aq, p("atom_encoder/token_projection/weight"), ap, R, d.Ca, d.Ct);
  tokenMeanK<<<blocks(RT * d.Ct), 256, 0, STREAM>>>(tok, ap, c.tokStart, c.tokList, c.atomMask, c.T, c.AP, d.Ct, NS, d.Ct);
  fr(ap);
  // the token refiner
  const L tr = p.sub("token_refiner");
  float* initial = tok;
  {
    float* st = tmpf((size_t)c.T * d.Ct); float* stt = tmpf(RT * d.Ct);
#if LF_OFOLD_FUSE_ELEM
    const Wp stw = tr("single_to_token_projection/weight");
    if (!EXACT && stw.h) {
      half* snH = tmp<half>((size_t)c.T * d.Cs);
      ln(ds, snH, c.T, d.Cs, tr("single_norm/weight"));
      lin(snH, stw, st, c.T, d.Cs, d.Ct);
      fr(snH);
    } else
#endif
    {
      float* sn = tmpf((size_t)c.T * d.Cs);
      ln(ds, sn, c.T, d.Cs, tr("single_norm/weight"));
      lin(sn, tr("single_to_token_projection/weight"), st, c.T, d.Cs, d.Ct);
      fr(sn);
    }
    perm(stt, st, NS, c.T, d.Ct, 0, d.Ct, 1);
    add(initial, stt, RT * d.Ct);
    fr(st); fr(stt);
  }
  float* h = tmpf(RT * d.Ct);
  copyD(h, initial, RT * d.Ct);          // loop(prev = 0) = initial (LN_w of zeros is zero)
#if LF_OFOLD_TOKCOND_HOIST
  TokCondCache tokCond{};
  if (sigma >= 16.f) {                   // the high-noise pass: prev = run(initial); then initial + loop(LN(prev))
    tokenEncoder(c, d, h, ds, NS, &tokCond);
#else
  if (sigma >= 16.f) {                   // the high-noise pass: prev = run(initial); then initial + loop(LN(prev))
    tokenEncoder(c, d, h, ds, NS);
#endif
#if LF_OFOLD_FUSE_ELEM
    const Wp lpw = tr("loop_projection/weight");
    if (!EXACT && lpw.h) {
      half* pnH = tmp<half>(RT * d.Ct);
      ln(h, pnH, RT, d.Ct, tr("loop_norm/weight"));
      copyD(h, initial, RT * d.Ct);
      lin(pnH, lpw, h, RT, d.Ct, d.Ct, nullptr, 1.f);
      fr(pnH);
    } else
#endif
    {
      float* pn = tmpf(RT * d.Ct);
      ln(h, pn, RT, d.Ct, tr("loop_norm/weight"));
      copyD(h, initial, RT * d.Ct);
      lin(pn, tr("loop_projection/weight"), h, RT, d.Ct, d.Ct, nullptr, 1.f);
      fr(pn);
    }
  }
#if LF_OFOLD_TOKCOND_HOIST
  tokenEncoder(c, d, h, ds, NS, sigma >= 16.f ? &tokCond : nullptr);
  if (sigma >= 16.f) tokCond.release();
#else
  tokenEncoder(c, d, h, ds, NS);
#endif
  // the atom decoder
  {
    float* y = tmpf(RT * d.Ca);
#if LF_OFOLD_FUSE_ELEM
    const Wp dtw = p("atom_decoder/token_projection/weight");
    if (!EXACT && dtw.h) {
      half* hH = tmp<half>(RT * d.Ct);
      ln(h, hH, RT, d.Ct, tr("token_norm/weight"));
      lin(hH, dtw, y, RT, d.Ct, d.Ca);
      fr(hH);
    } else
#endif
    {
      ln(h, h, RT, d.Ct, tr("token_norm/weight"));
      lin(h, p("atom_decoder/token_projection/weight"), y, RT, d.Ct, d.Ca);
    }
    tokToAtomK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, y, c.atomTok, NS, c.AP, c.T, d.Ca);
    fr(y);
  }
#if LF_OFOLD_FUSE_ELEM
  if (!EXACT && !HALF.empty())
    localAtomAttentionFused(p.sub("atom_decoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.decBias, d.Hatom,
                            d.groupsNS, d.validNS, d.kGatherNS
#if LF_OFOLD_FLASH80_V2
                            , d.decBiasH
#endif
                            );
  else
#endif
    localAtomAttention(p.sub("atom_decoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.decBias, d.Hatom,
                       d.groupsNS, d.validNS, d.kGatherNS);
  float* upd = tmpf(R * 3);
#if LF_OFOLD_FUSE_ELEM
  const Wp puw = p("atom_decoder/position_update_projection/weight");
  if (!EXACT && puw.h) {
    half* anH = tmp<half>(R * d.Ca);
    ln(aq, anH, R, d.Ca, p("atom_decoder/position_norm/weight"));
    lin(anH, puw, upd, R, d.Ca, 3);
    fr(anH);
  } else
#endif
  {
    float* an = tmpf(R * d.Ca);
    ln(aq, an, R, d.Ca, p("atom_decoder/position_norm/weight"));
    lin(an, p("atom_decoder/position_update_projection/weight"), upd, R, d.Ca, 3);
    fr(an);
  }
  edmOutK<<<blocks(R * 3), 256, 0, STREAM>>>(out, x, upd, c.atomMask, R, c.AP, cskip, cout);
  fr(x); fr(ds); fr(aq); fr(tok); fr(h); fr(upd);
#endif
}

// ---------------------------------------------------------------- confidence and distogram
// z += left(emb)[i] + right(emb)[j] + onehot(bins(d)) W + d w_d, d the representative atoms' distance
template <class PT>
__global__ void confPairK(PT* z, const float* l, const float* r, const float* coords, const int* rep, const float* Wb,
                          const float* Wd, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  const float* a = coords + (size_t)rep[i] * 3; const float* b = coords + (size_t)rep[j] * 3;
  float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  float d = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 0.f));
  float v = l[(size_t)i * C + c] + r[(size_t)j * C + c] + Wd[c] * d;
  for (int k = 0; k < 39; ++k) {
    float lo = 3.25f + 1.25f * k, hi = k < 38 ? 3.25f + 1.25f * (k + 1) : INFINITY;
    if (d > lo && d <= hi) { v += Wb[c * 39 + k]; break; }
  }
  z[t] = stf<PT>(ldf(z[t]) + v);
}
#else
;
#endif
// zn[i, j] = z[j, i] + z[i, j]
template <class TD, class PT>
__global__ void symAddK(TD* zn, const PT* z, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  zn[t] = stf<TD>(ldf(z[((size_t)j * T + i) * C + c]) + 1.f * ldf(z[t]));
}
#else
;
#endif
__global__ void clipK(float* y, const float* x, size_t n, float lim) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = fminf(fmaxf(x[t], -lim), lim);
}
#else
;
#endif
// out[a, b] = LN(s[tok a]) . W[slot a][:, b]
__global__ void atomProjK(float* out, const float* sn, const int* atomTok, const int* slot, const float* W, int A, int C, int B) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B) return;
  int a = (int)(t / B), b = (int)(t % B);
  const float* x = sn + (size_t)atomTok[a] * C; const float* w = W + (size_t)slot[a] * C * B;
  float acc = 0.f;
  for (int c = 0; c < C; ++c) acc += x[c] * w[(size_t)c * B + b];
  out[t] = acc;
}
#else
;
#endif
struct Confidence { std::vector<float> plddt, pae, pde, resolved; };   // logits: [A,50], [T,T,64], [T,T,64], [A,2]
template <class PT>
inline Confidence confidenceT(const Ctx& c, const Trunk& t, const float* coords /* [AP,3] device */, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  const L h{"confidence_head/"};
  const size_t P = (size_t)c.T * c.T;
  float* s = tmpf((size_t)c.T * t.Cs); PT* z = tmp<PT>(P * t.Cz);
  clipK<<<blocks((size_t)c.T * t.Cs), 256, 0, STREAM>>>(s, t.s, (size_t)c.T * t.Cs, 512.f);
  ln(s, s, c.T, t.Cs, h("single_norm/weight"), h("single_norm/bias"));
  copyT(z, t.Z<PT>(), P * t.Cz);
  {
    float* l = tmpf((size_t)c.T * t.Cz); float* r = tmpf((size_t)c.T * t.Cz);
    lin(t.emb, h("pair_embedder/pair_left_projection/weight"), l, c.T, t.Ce, t.Cz);
    lin(t.emb, h("pair_embedder/pair_right_projection/weight"), r, c.T, t.Ce, t.Cz);
    confPairK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(z, l, r, coords, c.repAtom, h("pair_embedder/distance_one_hot_projection/weight"),
                                                     h("pair_embedder/distance_projection/weight"), c.T, t.Cz);
    fr(l); fr(r);
  }
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryPairformerStack("confidence_pairformer_stack/", s, z, c.T, c, mask2T))
#endif
    pairformerStack("confidence_pairformer_stack/", s, z, c.T, c, mask2T);
  Confidence out;
  const int Bp = dimP("confidence_head/atom_projector/plddt_weight", 2), Br = dimP("confidence_head/atom_projector/resolved_weight", 2);
  float* sn = tmpf((size_t)c.T * t.Cs); float* pa = tmpf((size_t)c.AP * std::max(Bp, Br));
  ln(s, sn, c.T, t.Cs, h("atom_projector/plddt_norm/weight"), h("atom_projector/plddt_norm/bias"));
  atomProjK<<<blocks((size_t)c.A * Bp), 256, 0, STREAM>>>(pa, sn, c.atomTok, c.atomSlot, h("atom_projector/plddt_weight"), c.A, t.Cs, Bp);
  out.plddt = down(pa, (size_t)c.A * Bp);
  ln(s, sn, c.T, t.Cs, h("atom_projector/resolved_norm/weight"), h("atom_projector/resolved_norm/bias"));
  atomProjK<<<blocks((size_t)c.A * Br), 256, 0, STREAM>>>(pa, sn, c.atomTok, c.atomSlot, h("atom_projector/resolved_weight"), c.A, t.Cs, Br);
  out.resolved = down(pa, (size_t)c.A * Br);
  const int Bpae = dimP("confidence_head/pair_projector/pae_projection/weight", 0);
  XT* zn = tmp<XT>(P * t.Cz); float* lg = tmpf(P * Bpae);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, t.Cz, h("pair_projector/pae_norm/weight"), h("pair_projector/pae_norm/bias")))
#endif
    ln(z, zn, P, t.Cz, h("pair_projector/pae_norm/weight"), h("pair_projector/pae_norm/bias"));
  lin(zn, h("pair_projector/pae_projection/weight"), lg, P, t.Cz, Bpae);
  out.pae = down(lg, P * Bpae);
  symAddK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zn, z, c.T, t.Cz);
  ln(zn, zn, P, t.Cz, h("pair_projector/pde_norm/weight"), h("pair_projector/pde_norm/bias"));
  lin(zn, h("pair_projector/pde_projection/weight"), lg, P, t.Cz, Bpae);
  out.pde = down(lg, P * Bpae);
  fr(s); fr(z); fr(sn); fr(pa); fr(zn); fr(lg);
  return out;
}
inline Confidence confidence(const Ctx& c, const Trunk& t, const float* coords, const float* mask2T) {
  return t.z16 ? confidenceT<bf16>(c, t, coords, mask2T) : confidenceT<float>(c, t, coords, mask2T);
}
inline std::vector<float> distogram(const Ctx& c, const Trunk& t) {
  const size_t P = (size_t)c.T * c.T;
  const int B = dimP("distogram_head/projection/weight", 0);
  float* lg = tmpf(P * B); float* lt = tmpf(P * B);
  if (t.z16) lin(t.Z<bf16>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  else lin(t.Z<float>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  perm(lt, lg, c.T, c.T, B, B, (long long)c.T * B, 1);
  add(lt, lg, P * B);
  std::vector<float> out = down(lt, P * B);
  fr(lg); fr(lt);
  return out;
}

}  // namespace ofo

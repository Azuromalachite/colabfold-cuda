// The diffusion head - conditioning, the atom encoder, the 24-block conditioned transformer,
// the atom decoder - and the sampler. Transcribed from cpu/af3/diffusion/diffusion.js
// and diffusion-sampler.js.
#pragma once
#include "atom.cuh"
#include "sharded.cuh"
#include "diffpdl.cuh"
#include "../../ef2/src/e8sat.cuh"
#include "upswiglu90.cuh"
#ifdef LF_AF3_RING
#include "swigws.cuh"
#endif
#include "denoisegemm90.cuh"
#include "outproj90.cuh"

constexpr float SIGMA_DATA = 16.f;

// features2d = [trunk pair (Cz) | relative one-hot (139)] per pair; one-hot built in place
// (pair rows p0 .. p0 + rows; out holds just those rows)
__global__ void pairFeaturesK(const float* trunkPair, const int* residueIndex, const int* tokenIndex,
                              const int* asymId, const int* entityId, const int* symId, float* out, int n,
                              int Cz, int maxIdx, int maxChain, size_t p0, size_t rows) {
  int rel = (2 * maxIdx + 2) * 2 + 1 + (2 * maxChain + 2), width = Cz + rel;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * width) return;
  int c = (int)(t % width); size_t ij = p0 + t / width; int i = (int)(ij / n), j = (int)(ij % n);
  if (c < Cz) { out[t] = trunkPair[ij * Cz + c]; return; }
  int k = c - Cz, positionBins = 2 * maxIdx + 2;
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
  int c0 = sameChain ? clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1;
  bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
  int c1 = positionBins + (sameResidue ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
  int c2 = positionBins * 2;
  int c3 = positionBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
  out[t] = (k == c0 || k == c1 || k == c3 || (k == c2 && sameEntity)) ? 1.f : 0.f;
}
__global__ void concatK(const float* a, int wa, const float* b, int wb, float* out, int rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int w = wa + wb;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  out[t] = c < wa ? a[(size_t)r * wa + c] : b[(size_t)r * wb + (c - wa)];
}
// out[r] = [a[r] | b[r]] with zero columns at p0 and p1 (-1: none) of the padded row
__global__ void concatPadK(const float* a, int wa, const float* b, int wb, float* out, int rows, int p0, int p1) {
  int w = wa + wb + (p0 >= 0) + (p1 >= 0);
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  if (c == p0 || c == p1) { out[t] = 0.f; return; }
  int src = c - (p0 >= 0 && c > p0) - (p1 >= 0 && c > p1);
  out[t] = src < wa ? a[(size_t)r * wa + src] : b[(size_t)r * wb + (src - wa)];
}
__global__ void addVectorK(float* x, const float* v, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t < rows * C) x[t] += v[t % C];
}

// The plain gated transition used by the conditioning: LN (scale, offset), SwiGLU, project.
// (in row chunks: at 2088 tokens the pair's wide intermediate alone was 8.9 GB)
inline void plainTransition(float* x, size_t rows, int C, int factor, const std::string& P) {
  int I = C * factor;
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / (2 * I)));
  float* xn = scratch<float>("pt.xn", per * C);
  float* wide = scratch<float>("pt.wide", per * 2 * I);
  float* gated = scratch<float>("pt.gated", per * I);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    layerNormSlow(x + r0 * C, xn, r, C, W(P + ".ffwLayerNormScale"), Wopt(P + ".ffwLayerNormOffset"));
    linear<float, float>(xn, wide, r, C, 2 * I, P + ".ffwTransition1");
    swiglu<float>(wide, gated, r, I);
    linear<float, float>(gated, x + r0 * C, r, I, C, P + ".ffwTransition2", false, 1.f);
  }
}

inline LF_TLS bool DIFF_HALF = false;     // the denoiser's transformer in f16 (set by --fast)
struct Conditioning { float *single, *pair; };
// Everything in the conditioning but the noise term is the same at every step; the pair is
// computed once and the single's noise-free part kept, so a step adds one projection.
struct DiffusionCache { bool ready = false; float *pair, *singleBase; };
inline LF_TLS DiffusionCache DCACHE;

// The step's noise level lives in device memory, so a captured step reads the current one.
inline LF_TLS float* noiseParams = nullptr;
__global__ void fourierK(const float* params, const float* w, const float* b, float* out, int nc) {
  int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= nc) return;
  float tr = 0.25f * logf(params[0] / 16.f);
  out[k] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
__global__ void fourierBatchK(const float* levels, const float* w, const float* b, float* out, int nc, int S) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t >= (size_t)S * nc) return;
  int k = (int)(t % nc), s = (int)(t / nc);
  float tr = 0.25f * logf(levels[s] / 16.f);
  out[t] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
// out[s][i][c] = base[i][c] + v[s][c]
__global__ void baseplusK(const float* __restrict__ base, const float* __restrict__ v, float* __restrict__ out, int S, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)base | (uintptr_t)v | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)S * n * c4;
    if (t >= n4) return;
    size_t si = t / (size_t)c4;
    int col4 = (int)(t - si * (size_t)c4);
    int s = (int)(si / (size_t)n), i = (int)(si - (size_t)s * n);
    float4 bv = __ldg(reinterpret_cast<const float4*>(base) + (size_t)i * c4 + col4);
    float4 vv = __ldg(reinterpret_cast<const float4*>(v) + (size_t)s * c4 + col4);
    reinterpret_cast<float4*>(out)[t] = make_float4(bv.x + vv.x, bv.y + vv.y, bv.z + vv.z, bv.w + vv.w);
    return;
  }
  if (t >= (size_t)S * n * C) return;
  int c = (int)(t % C); size_t si = t / C; int s = (int)(si / n), i = (int)(si % n);
  out[t] = base[(size_t)i * C + c] + v[(size_t)s * C + c];
}
inline void setNoise(float noiseLevel) {
  static LF_TLS float* pinned = nullptr;
  if (!noiseParams) { noiseParams = dalloc(4); CK(cudaMallocHost(&pinned, 16)); }
  pinned[0] = noiseLevel;
  CK(cudaMemcpyAsync(noiseParams, pinned, 4, cudaMemcpyHostToDevice, STREAM));
}
// Set by a streamed preparation (prepareDiffusion, a card short of room): the conditioning pair is not
// kept - each chunk of its rows, once transitioned, is handed here and dropped.
inline std::function<void(const float*, size_t, size_t)> PAIR_CHUNK_SINK;
// chai-1's diffusion pair input beside the trunk pair, rows [p0, p0 + r): its STRUCTURE token-pair features
// (chai-lab chai1.py, token_pair_structure_input_feats), the 163 generator columns through the structure half of
// its projection - docking (class 5: none), relative chain (the dense sym-id rank, 2 +- 2, or 5 across entities),
// relative entity (the dense entity rank, 1 +- 1), the residue and token separations (as the trunk's), the two
// restraints at their masked column - plus a bond term from the declared-bond matrix (declaredBondMatrix)
__global__ void chaiStructurePairK(const float* __restrict__ trunkPair, int Czt, const int* __restrict__ residueIndex,
                                   const int* __restrict__ tokenIndex, const int* __restrict__ asymId,
                                   const int* __restrict__ entityRank, const int* __restrict__ symRank,
                                   const float* __restrict__ Wp, const float* __restrict__ bias,
                                   const float* __restrict__ bonds, const float* __restrict__ Wb,
                                   float* __restrict__ out, int n, int Cz, size_t p0, size_t r) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int width = Czt + Cz;
  auto clip = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
  if ((Czt & 3) == 0 && (Cz & 3) == 0) {
    size_t width4 = (size_t)(width >> 2);
    if (t >= r * width4) return;
    int c = (int)(t % width4) << 2; size_t row = t / width4; size_t ij = p0 + row;
    if (c < Czt) {
      *(float4*)(out + (t << 2)) = __ldg(reinterpret_cast<const float4*>(trunkPair + ij * Czt + c));
      return;
    }
    c -= Czt;
    int i = (int)(ij / n), j = (int)(ij % n);
    int ai = __ldg(asymId + i), aj = __ldg(asymId + j);
    int ri = __ldg(residueIndex + i), rj = __ldg(residueIndex + j);
    bool sameChain = ai == aj;
    int rss = sameChain ? clip(ri - rj + 33, 0, 65) : 66;
    int rts = sameChain && ri == rj ? clip(__ldg(tokenIndex + i) - __ldg(tokenIndex + j) + 32, 0, 65) : 66;
    int relEntity = __ldg(entityRank + i) - __ldg(entityRank + j);
    int rchain = relEntity != 0 ? 5 : clip(__ldg(symRank + i) - __ldg(symRank + j) + 2, 0, 4);
    int rent = clip(relEntity + 1, 0, 2);
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 w5 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)5 * Cz + c));
    float4 w155 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)155 * Cz + c));
    float4 w162 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)162 * Cz + c));
    float4 wc = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(6 + rchain) * Cz + c));
    float4 we = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(12 + rent) * Cz + c));
    float4 wrs = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(15 + rss) * Cz + c));
    float4 wrt = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(82 + rts) * Cz + c));
    float4 v = make_float4(b4.x + w5.x + w155.x + w162.x + wc.x + we.x + wrs.x + wrt.x,
                           b4.y + w5.y + w155.y + w162.y + wc.y + we.y + wrs.y + wrt.y,
                           b4.z + w5.z + w155.z + w162.z + wc.z + we.z + wrs.z + wrt.z,
                           b4.w + w5.w + w155.w + w162.w + wc.w + we.w + wrs.w + wrt.w);
    if (bonds) {
      float bnd = __ldg(bonds + ij);
      float4 wb4 = __ldg(reinterpret_cast<const float4*>(Wb + c));
      v.x += bnd * wb4.x; v.y += bnd * wb4.y; v.z += bnd * wb4.z; v.w += bnd * wb4.w;
    }
    *(float4*)(out + (t << 2)) = v;
    return;
  }
  if (t >= r * width) return;
  int c = (int)(t % width); size_t row = t / width; size_t ij = p0 + row;
  if (c < Czt) { out[t] = trunkPair[ij * Czt + c]; return; }
  c -= Czt;
  int i = (int)(ij / n), j = (int)(ij % n);
  bool sameChain = asymId[i] == asymId[j];
  int rss = sameChain ? clip(residueIndex[i] - residueIndex[j] + 33, 0, 65) : 66;
  int rts = sameChain && residueIndex[i] == residueIndex[j] ? clip(tokenIndex[i] - tokenIndex[j] + 32, 0, 65) : 66;
  int relEntity = entityRank[i] - entityRank[j];
  int rchain = relEntity != 0 ? 5 : clip(symRank[i] - symRank[j] + 2, 0, 4);
  int rent = clip(relEntity + 1, 0, 2);
  float v = bias[c] + Wp[(size_t)5 * Cz + c] + Wp[(size_t)155 * Cz + c] + Wp[(size_t)162 * Cz + c]
          + Wp[(size_t)(6 + rchain) * Cz + c] + Wp[(size_t)(12 + rent) * Cz + c] + Wp[(size_t)(15 + rss) * Cz + c]
          + Wp[(size_t)(82 + rts) * Cz + c];
  if (bonds) v += bonds[ij] * Wb[c];
  out[t] = v;
}
// a dense rank of a per-token id (torch.unique(..., return_inverse=True)), uploaded once per input
inline const int* denseRank(const std::string& key) {
  static LF_TLS std::map<std::string, std::pair<int, int*>> cache;
  const int* host = M.i(key); size_t n = M.len(key); const int seg = M.at(key).seg;
  auto it = cache.find(key);
  if (it != cache.end() && it->second.first == seg) return it->second.second;
  std::vector<int> sorted(host, host + n); std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  std::vector<int> rank(n);
  for (size_t k = 0; k < n; ++k) rank[k] = (int)(std::lower_bound(sorted.begin(), sorted.end(), host[k]) - sorted.begin());
  int* d = (int*)upload((const float*)rank.data(), n);
  if (it != cache.end()) CK(cudaFree(it->second.second));
  cache[key] = { seg, d };
  return d;
}
// chai-1 closes both conditioning tracks with an affine LayerNorm (af3-any-model diffusion_head.py), and has no
// LayerNorm before the single conditioning's projection into the token transformer (it would undo that one)
inline void pairFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels");
  layerNormSlow(x, x, rows, Cz, W(P + ".pairCondFinalNormScale"), W(P + ".pairCondFinalNormOffset"));
}
inline void singleFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  if (!hasW(P + ".singleCondFinalNormScale")) return;
  int Cs = (int)M.meta(P + ".seqChannels");
  layerNormSlow(x, x, rows, Cs, W(P + ".singleCondFinalNormScale"), W(P + ".singleCondFinalNormOffset"));
}
inline void singleCondEmbeddingNorm(const float* in, float* out, size_t rows, int Cs) {
  if (!hasW("diffusion.singleCondEmbeddingNormScale")) {     // chai
    CK(cudaMemcpyAsync(out, in, rows * Cs * 4, cudaMemcpyDeviceToDevice, STREAM)); return;
  }
  layerNormSlow(in, out, rows, Cs, W("diffusion.singleCondEmbeddingNormScale"), Wopt("diffusion.singleCondEmbeddingNormOffset"));
}
inline Conditioning diffusionConditioning(const float* trunkSingle, const float* trunkPair,
                                          const float* targetFeat, float noiseLevel, int n) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".seqChannels");
  int Czt = (int)M.meta(P + ".trunkPairChannels"), Cst = (int)M.meta(P + ".trunkSingleChannels");
  int F = (int)M.meta(P + ".targetFeatWidth"), rel = (int)M.meta(P + ".relativeWidth");
  size_t pairs = (size_t)n * n;
  if (!DCACHE.ready) {
    // [trunk pair | relative one-hot] under AF3; the relative encoding projected to the pair width
    // first under some (relpeProjection); and the trunk pair LayerNormed and projected too, both
    // halves Cz wide (zTrunkProjection - OpenDDE, protenix2): three ways into one LayerNorm
    bool split = hasW(P + ".zTrunkProjection"), relpe = !split && hasW(P + ".relpeProjection");
    const bool chai = M.flag("trunk.dialect.chaiDiffusionConditioning");
    int width = chai ? Czt + Cz : split ? 2 * Cz : relpe ? Czt + Cz : Czt + rel;
    // the pair features, normalised and projected in row chunks (whole, they were 9.3 GB at 2088)
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / std::max(width, rel + Czt)));
    float* f2 = scratch<float>("dc.f2", per * width);
    float* f2n = scratch<float>("dc.f2n", per * width);
    const bool streamed = (bool)PAIR_CHUNK_SINK;
    DCACHE.pair = streamed ? nullptr : scratch<float>("dc.pair", pairs * Cz);
    float* chunk = streamed ? scratch<float>("dc.pairChunk", per * Cz) : nullptr;
    // a trunk pair parked in host memory (af3.cu, a card short of room) is read a chunk of rows at a time:
    // each chunk copied up, and `trunkPair` a base the chunk's own row offsets land inside
    const bool fromHost = streamed && !trunkPair;
    if (fromHost && !PARK_HOST) { fprintf(stderr, "the conditioning has no trunk pair\n"); lfExit(1); }
    // ...and a bf16 one (DIFF_PAIR16: the trunk's, or OpenDDE's structural pair), parked or on the device, is widened a
    // chunk of rows at a time
    if (DIFF_PAIR16 && !streamed) { fprintf(stderr, "the conditioning reads a bf16 trunk pair only streamed\n"); lfExit(1); }
    const bool rows16 = streamed && DIFF_PAIR16;
    const __nv_bfloat16* dev16 = rows16 && trunkPair ? reinterpret_cast<const __nv_bfloat16*>(trunkPair) : nullptr;
    float* trunkRows = fromHost || rows16 ? scratch<float>("dc.trunkRows", per * Czt) : nullptr;
    __nv_bfloat16* stage16 = rows16 && fromHost ? scratch<__nv_bfloat16>("dc.trunkRows16", per * Czt) : nullptr;
    // (several GPUs on a sharded pair: this rank's rows only, sh::DLO..; streamed, off the bf16 slab's base)
    const size_t pBeg = sh::DLO >= 0 ? (size_t)sh::DLO * n : 0, pEnd = sh::DLO >= 0 ? pBeg + (size_t)sh::DROWS * n : pairs;
    if (sh::DLO >= 0 && !rows16) { fprintf(stderr, "a sharded pair's conditioning is streamed off its bf16 rows\n"); lfExit(1); }
    const size_t hostBase = sh::DLO >= 0 ? pBeg : 0;   // (a sharded rank parks its own rows alone, from its first)
    for (size_t p0 = pBeg; p0 < pEnd; p0 += per) {
      size_t r = std::min(per, pEnd - p0);
      if (rows16) {
        const __nv_bfloat16* src = dev16 ? dev16 + p0 * Czt : stage16;
        if (!dev16) CK(cudaMemcpyAsync(stage16, reinterpret_cast<const __nv_bfloat16*>(PARK_HOST) + (p0 - hostBase) * Czt, r * Czt * 2,
                                       cudaMemcpyHostToDevice, STREAM));
        pairRowsF32K<<<blocks(r * Czt), 256, 0, STREAM>>>(src, trunkRows, r * Czt);
        trunkPair = trunkRows - p0 * Czt;
      } else if (fromHost) {
        CK(cudaMemcpyAsync(trunkRows, PARK_HOST + (p0 - hostBase) * Czt, r * Czt * 4, cudaMemcpyHostToDevice, STREAM));
        trunkPair = trunkRows - p0 * Czt;
      }
      auto features = [&](float* outRows, int trunkWidth) {
        pairFeaturesK<<<blocks(r * (trunkWidth + rel)), 256, 0, STREAM>>>(trunkPair, Idev("batch.features.residueIndex"),
          Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), Idev("batch.features.entityId"),
          Idev("batch.features.symId"), outRows, n, trunkWidth, 32, 2, p0, r);
      };
      if (chai) {
        chaiStructurePairK<<<blocks(((Czt & 3) == 0 && (Cz & 3) == 0) ? (r * (width >> 2)) : (r * width)), 256, 0, STREAM>>>(trunkPair, Czt, Idev("batch.features.residueIndex"),
          Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), denseRank("batch.features.entityId"),
          denseRank("batch.features.symId"), W(P + ".structurePairWeights"), W(P + ".structurePairBias"),
          M.has("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") : nullptr, W(P + ".structureBondWeights"), f2, n, Cz, p0, r);
        // ...and a job's pocket and contact constraints, through the structure half's restraint rows 149..162
        ConstraintTable ct = chai1ConstraintTable("chai.structure", P + ".structurePairWeights", 149, Cz);
        if (ct.table != nullptr)
          addConstraintRowsK<<<blocks(r * Cz), 256, 0, STREAM>>>(f2, ct.index, ct.table, p0, r, width, Czt, Cz);
      } else if (!split && !relpe) features(f2, Czt);
      else {
        float* relRows = scratch<float>("dc.rel", per * rel);
        features(relRows, 0);                              // the one-hot alone
        float* relProj = scratch<float>("dc.relProj", per * Cz);
        linear<float, float>(relRows, relProj, r, rel, Cz, P + ".relpeProjection");
        const float* first = trunkPair + p0 * Czt; int firstWidth = Czt;
        if (split) {
          float* tln = scratch<float>("dc.tln", per * Czt);
          layerNormSlow(trunkPair + p0 * Czt, tln, r, Czt, W(P + ".zTrunkNormScale"), Wopt(P + ".zTrunkNormOffset"));
          float* tproj = scratch<float>("dc.tproj", per * Cz);
          linear<float, float>(tln, tproj, r, Czt, Cz, P + ".zTrunkProjection");
          first = tproj; firstWidth = Cz;
        }
        concatK<<<blocks(r * width), 256, 0, STREAM>>>(first, firstWidth, relProj, Cz, f2, (int)r);
      }
      layerNormSlow(f2, f2n, r, width, W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"));
      linear<float, float>(f2n, streamed ? chunk : DCACHE.pair + p0 * Cz, r, width, Cz, P + ".pairCondInitialProjection");
      if (!streamed) continue;
      // (the transitions are row-wise, so a chunk's rows are final once they have run)
      for (int k = 0; k < 2; ++k) plainTransition(chunk, r, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(chunk, r);
      PAIR_CHUNK_SINK(chunk, p0, r);
    }
    if (!streamed) {
      for (int k = 0; k < 2; ++k) plainTransition(DCACHE.pair, pairs, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(DCACHE.pair, pairs);
    }
    // [trunk single | target_feat]; the openfold3 lineage pads two always-zero columns (unknown DNA,
    // after the restype and the profile blocks) - free before a linear, not before this LayerNorm
    bool pad = M.flag("trunk.dialect.padSingleCondUnknownDna");
    int sw = Cst + F + (pad ? 2 : 0);
    if (lenW(P + ".singleCondInitialNormScale") != (size_t)sw) {
      fprintf(stderr, "single conditioning: the LayerNorm is %zu wide, the features %d\n", lenW(P + ".singleCondInitialNormScale"), sw); lfExit(1);
    }
    float* f1 = scratch<float>("dc.f1", (size_t)n * sw);
    concatPadK<<<blocks((size_t)n * sw), 256, 0, STREAM>>>(trunkSingle, Cst, targetFeat, F, f1, n,
                                                          pad ? Cst + 31 : -1, pad ? Cst + 63 : -1);
    float* f1n = scratch<float>("dc.f1n", (size_t)n * sw);
    layerNormSlow(f1, f1n, n, sw, W(P + ".singleCondInitialNormScale"), Wopt(P + ".singleCondInitialNormOffset"));
    DCACHE.singleBase = scratch<float>("dc.singleBase", (size_t)n * Cs);
    linear<float, float>(f1n, DCACHE.singleBase, n, sw, Cs, P + ".singleCondInitialProjection");
    if (hasW(P + ".singleCondInitialProjectionBias"))
      addVectorK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, W(P + ".singleCondInitialProjectionBias"), n, Cs);
    DCACHE.ready = true;
  }
  // the Fourier noise embedding, on the device off the step's noise level (a graph replays it)
  size_t nc = lenW(P + ".fourierWeight");
  float* e = scratch<float>("dc.emb", nc);
  fourierK<<<blocks(nc), 256, 0, STREAM>>>(noiseParams, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc);
  float* en = scratch<float>("dc.embn", nc);
  layerNormSlow(e, en, 1, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  float* proj = scratch<float>("dc.noiseproj", Cs);
  linear<float, float>(en, proj, 1, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  float* single = scratch<float>("dc.single", (size_t)n * Cs);
  baseplusK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, proj, single, 1, n, Cs);
  for (int k = 0; k < 2; ++k) plainTransition(single, n, Cs, 2, P + ".singleTransitions." + std::to_string(k));
  singleFinalNorm(single, n);
  return { single, DCACHE.pair };
}

// ---------------------------------------------------------------- the transformer

// LN without affine, two-pass variance, to T
template <class TO>
__global__ void __launch_bounds__(256, 8)
layerNormPlainK(const float* __restrict__ in, TO* __restrict__ out, size_t rows, int C) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = fromF<TO>((x[c] - mean) * inv);
}
// [LN0(x) | 1] and [x | 1], rows of C+1: the inputs of the two conditioning GEMMs
// cuBLAS's kernel choice moves with the ROW count, not just the shape: 68 rows computed as 80 run the
// N = 768 projections 6.7 -> 5.1 us, 261 as 272 the N = 3072 ones 14.6 -> 12.1, and a multiple of 16
// was neutral at every other size measured (150, 522, 1044) - so the transformer's GEMMs run on the
// row count rounded up to 16 (a fixed rule, not a timed one: the kernel picked must not depend on a
// run's timing, or neither would the output). The padding rows compute values nobody reads.
inline size_t padRows16(size_t M) { return (M + 15) / 16 * 16; }
// a scratch buffer's padding rows zeroed when first seen (finite values in, finite out)
inline void zeroOnce(void* p, size_t bytes) {
  static LF_TLS std::map<void*, size_t> seen;
  auto it = seen.find(p);
  if (it != seen.end() && it->second >= bytes) return;
  CK(cudaMemsetAsync(p, 0, bytes, STREAM)); seen[p] = bytes;
}
template <class TO>
__global__ void __launch_bounds__(256, 6)
layerNormPlainOnesK(const float* __restrict__ in, TO* __restrict__ outNorm, TO* __restrict__ outRaw, size_t rows, int C, int Ca) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  size_t base = row * Ca;
  if (C == 384) {
    float xv[12], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k) { xv[k] = x[lane + k * 32]; s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 384;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 384 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + k * 32;
      outNorm[base + c] = fromF<TO>((xv[k] - mean) * inv);
      outRaw[base + c] = fromF<TO>(xv[k]);
    }
    for (int c = 384 + lane; c < Ca; c += 32) {
      float one = c == 384 ? 1.f : 0.f;
      outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) { outNorm[base + c] = fromF<TO>((x[c] - mean) * inv); outRaw[base + c] = fromF<TO>(x[c]); }
  for (int c = C + lane; c < Ca; c += 32) {
    float one = c == C ? 1.f : 0.f;
    outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
  }
}
template <class T>
__global__ void addQBiasTK(T* qkvg, const float* b, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t k = (t / Wd) * 4 * Wd + (t % Wd);
  qkvg[k] = fromF<T>(toF(qkvg[k]) + b[t % Wd]);
}
template <class T>
__global__ void tokenSoftmaxTK(const float* logits, const float* pairLogits, const float* mask, T* P, int n, float scale) {
  size_t rowId = blockIdx.x;
  const float* L = logits + rowId * n; const float* B = pairLogits + rowId * n;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) s += expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    P[rowId * n + j] = fromF<T>(expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx) * inv);
}
template <class T>
__global__ void gateTK(T* o, const T* qkvg, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  o[t] = fromF<T>(toF(o[t]) * sigm(toF(qkvg[i * 4 * Wd + 3 * Wd + c])));
}
// sigmoid(scale) * LN(x) + shift with scale/shift read at a row stride (a column slice), to T
template <class TO, bool RAW = false>
__global__ void adaLnStridedTK(const float* x, const float* scale, const float* shift, int ld, TO* out,
                               size_t rows, int C) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + ADA_EPS);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(ADA(scale[row * ld + c]) * ((xr[c] - mean) * inv) + shift[row * ld + c]);
}
// One row a block: act += y * sigmoid(gate) (if y), then out = sigmoid(scale) * LN(act) + shift,
// scale/shift/gate read at their row strides. Fuses a residual add with the next adaptive LN.
template <class TO, bool RAW = false>
__global__ void gatedAddAdaLnK(float* act, const float* y, const float* gate, int ldg, const float* scale,
                               const float* shift, int lds, TO* out, int C, int period, bool noRes = false,
                               const float* scale2 = nullptr, const float* shift2 = nullptr, TO* out2 = nullptr,
                               const float* y2 = nullptr, const float* gate2 = nullptr) {
  extern __shared__ float row[];
  __shared__ float red[32];
  size_t r = blockIdx.x, pr = r % period;
  float* a = act + r * C;
  float s = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = a[c];
    if (y) {
      float u = v + y[r * C + c] * sigm(gate[pr * ldg + c]);
      if (y2) u += y2[r * C + c] * sigm(gate2[pr * ldg + c]);
      a[c] = u;
      if (!noRes) v = u;
    }
    row[c] = v; s += v;
  }
  auto blockSum = [&](float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x / 32); ++w) t += red[w];
    return t;
  };
  float mean = blockSum(s) / C, v = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) { float d = row[c] - mean; v += d * d; }
  float inv = rsqrtf(blockSum(v) / C + ADA_EPS);
  if (!out) return;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float n = (row[c] - mean) * inv;
    out[r * C + c] = fromF<TO>(ADA(scale[pr * lds + c]) * n + shift[pr * lds + c]);
    if (out2) out2[r * C + c] = fromF<TO>(ADA(scale2[pr * lds + c]) * n + shift2[pr * lds + c]);
  }
}
// The same, a warp per row with float4 loads (C a multiple of 128): 68 rows of 768 are too
// few for a block each to pay for its two block-wide reductions.
template <class TO, bool RAW = false, int V = 6>
__global__ void gatedAddAdaLnWarpK(float* act, const float* y, const float* gate, int ldg, const float* scale,
                                   const float* shift, int lds, TO* out, int rows, int C) {
  int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= rows) return;
  float4* a = (float4*)(act + (size_t)r * C);
  float4 v[V];
  float s = 0;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    int c4 = lane + k * 32;
    float4 x = a[c4];
    if (y) {
      float4 yy = ((const float4*)(y + (size_t)r * C))[c4];
      float4 g = ((const float4*)(gate + (size_t)r * ldg))[c4];
      x.x += yy.x * sigm(g.x); x.y += yy.y * sigm(g.y); x.z += yy.z * sigm(g.z); x.w += yy.w * sigm(g.w);
      a[c4] = x;
    }
    v[k] = x; s += x.x + x.y + x.z + x.w;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, q = 0;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    float dx = v[k].x - mean, dy = v[k].y - mean, dz = v[k].z - mean, dw = v[k].w - mean;
    q += dx * dx + dy * dy + dz * dz + dw * dw;
  }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  float inv = rsqrtf(q / C + ADA_EPS);
  if (!out) return;
#pragma unroll
  for (int k = 0; k < V; ++k) {
    int c = (lane + k * 32) * 4;
    float4 sc = *(const float4*)(scale + (size_t)r * lds + c), sh = *(const float4*)(shift + (size_t)r * lds + c);
    TO* o = out + (size_t)r * C + c;
    o[0] = fromF<TO>(ADA(sc.x) * ((v[k].x - mean) * inv) + sh.x);
    o[1] = fromF<TO>(ADA(sc.y) * ((v[k].y - mean) * inv) + sh.y);
    o[2] = fromF<TO>(ADA(sc.z) * ((v[k].z - mean) * inv) + sh.z);
    o[3] = fromF<TO>(ADA(sc.w) * ((v[k].w - mean) * inv) + sh.w);
  }
}
// A graph replays the same norm kernels for every level. The row
// offset is private to the fold and updated by the step copy.
inline LF_TLS const unsigned* dtRows = nullptr;
// A block a row, one float4 a thread (C/4 threads), the row held in registers. TI: y, gate,
// scale and shift (f16 on the fast path - half the bytes of a kernel that is all bytes).
// (E8: the 768-wide f16 form's e4m3 `out` - a template parameter, not a runtime test)
// (E8B: the SECOND output e4m3 at `e8` instead - the transition's operand where a block's transition reads the block's input)
template <class TO, class TI, bool RAW = false, int NW = 0, bool E8 = false, bool E8B = false>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96 : (NW ? NW * 32 : 1024),
                                  (NW == 6 || NW == 3) ? 8 : 1)
gatedAddAdaLnVecK(const unsigned* rowOffset, float* __restrict__ act, const TI* __restrict__ y, const TI* __restrict__ gate, int ldg,
                  const TI* __restrict__ scale, const TI* __restrict__ shift, int lds, TO* __restrict__ out,
                  int C, int period, bool noRes = false,
                  const TI* __restrict__ scale2 = nullptr, const TI* __restrict__ shift2 = nullptr, TO* __restrict__ out2 = nullptr,
                  const TI* __restrict__ y2 = nullptr, const TI* __restrict__ gate2 = nullptr, float e8 = 0.f) {
  if (rowOffset) {
    const size_t r = *rowOffset;
    scale += r * lds; shift += r * lds; if (gate) gate += r * ldg;
    if (scale2) scale2 += r * lds;
    if (shift2) shift2 += r * lds;
    if (gate2) gate2 += r * ldg;
  }
  if constexpr (NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
    __shared__ float2 red3[3];
    unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
    int c = threadIdx.x * 8;
    float4 x0 = *(const float4*)(act + (size_t)r * 768 + c);
    float4 x1 = *(const float4*)(act + (size_t)r * 768 + c + 4);
    uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c));
    uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
    if (y) {
      uint4 yy8 = __ldg(reinterpret_cast<const uint4*>(y + (size_t)r * 768 + c));
      uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)pr * ldg + c));
      const half2* yh = (const half2*)&yy8; const half2* gh = (const half2*)&g8;
      float2 y0 = __half22float2(yh[0]), y1 = __half22float2(yh[1]), y2_ = __half22float2(yh[2]), y3 = __half22float2(yh[3]);
      float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2_ = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
      float4 u0 = make_float4(x0.x + y0.x * sigm(g0.x), x0.y + y0.y * sigm(g0.y), x0.z + y1.x * sigm(g1.x), x0.w + y1.y * sigm(g1.y));
      float4 u1 = make_float4(x1.x + y2_.x * sigm(g2_.x), x1.y + y2_.y * sigm(g2_.y), x1.z + y3.x * sigm(g3.x), x1.w + y3.y * sigm(g3.y));
      if (y2) {
        uint4 yy8b = __ldg(reinterpret_cast<const uint4*>(y2 + (size_t)r * 768 + c));
        uint4 g8b = __ldg(reinterpret_cast<const uint4*>(gate2 + (size_t)pr * ldg + c));
        const half2* yhb = (const half2*)&yy8b; const half2* ghb = (const half2*)&g8b;
        float2 yb0 = __half22float2(yhb[0]), yb1 = __half22float2(yhb[1]), yb2 = __half22float2(yhb[2]), yb3 = __half22float2(yhb[3]);
        float2 gb0 = __half22float2(ghb[0]), gb1 = __half22float2(ghb[1]), gb2 = __half22float2(ghb[2]), gb3 = __half22float2(ghb[3]);
        u0.x += yb0.x * sigm(gb0.x); u0.y += yb0.y * sigm(gb0.y); u0.z += yb1.x * sigm(gb1.x); u0.w += yb1.y * sigm(gb1.y);
        u1.x += yb2.x * sigm(gb2.x); u1.y += yb2.y * sigm(gb2.y); u1.z += yb3.x * sigm(gb3.x); u1.w += yb3.y * sigm(gb3.y);
      }
      *(float4*)(act + (size_t)r * 768 + c) = u0;
      *(float4*)(act + (size_t)r * 768 + c + 4) = u1;
      if (!noRes) { x0 = u0; x1 = u1; }
    }
    float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float ss = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((threadIdx.x & 31) == 0) red3[threadIdx.x >> 5] = make_float2(s, ss);
    const half2* sc2 = (const half2*)&sc8; const half2* sh2 = (const half2*)&sh8;
    float2 sc0 = __half22float2(sc2[0]), sc1 = __half22float2(sc2[1]), sc2_ = __half22float2(sc2[2]), sc3 = __half22float2(sc2[3]);
    float2 sh0 = __half22float2(sh2[0]), sh1 = __half22float2(sh2[1]), sh2_ = __half22float2(sh2[2]), sh3 = __half22float2(sh2[3]);
    auto adaH = [](float v) { return RAW ? v : sigmH(v); };
    sc0 = make_float2(adaH(sc0.x), adaH(sc0.y)); sc1 = make_float2(adaH(sc1.x), adaH(sc1.y));
    sc2_ = make_float2(adaH(sc2_.x), adaH(sc2_.y)); sc3 = make_float2(adaH(sc3.x), adaH(sc3.y));
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invC = 1.f / 768.f, mean = (r0.x + r1.x + r2.x) * invC;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invC - mean * mean, 0.f) + ADA_EPS);
    float n0x = (x0.x - mean) * inv, n0y = (x0.y - mean) * inv, n0z = (x0.z - mean) * inv, n0w = (x0.w - mean) * inv;
    float n1x = (x1.x - mean) * inv, n1y = (x1.y - mean) * inv, n1z = (x1.z - mean) * inv, n1w = (x1.w - mean) * inv;
    uint4 o8; half2* o2 = (half2*)&o8;
    o2[0] = __floats2half2_rn(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y);
    o2[1] = __floats2half2_rn(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y);
    o2[2] = __floats2half2_rn(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y);
    o2[3] = __floats2half2_rn(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y);
    if constexpr (E8) {    // (the output e4m3 at that scale, a byte an element at the element's index: the FP8 up projection's operand)
      auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
      const uint32_t lo = q2(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y) | (q2(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y) << 16);
      const uint32_t hi = q2(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y) | (q2(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y) << 16);
      *(uint2*)((uint8_t*)out + (size_t)r * 768 + c) = make_uint2(lo, hi);
    } else
    *(uint4*)(out + (size_t)r * 768 + c) = o8;
    if (out2) {
      uint4 sc8b = __ldg(reinterpret_cast<const uint4*>(scale2 + (size_t)pr * lds + c));
      uint4 sh8b = __ldg(reinterpret_cast<const uint4*>(shift2 + (size_t)pr * lds + c));
      const half2* sc2b = (const half2*)&sc8b; const half2* sh2b = (const half2*)&sh8b;
      float2 sb0 = __half22float2(sc2b[0]), sb1 = __half22float2(sc2b[1]), sb2 = __half22float2(sc2b[2]), sb3 = __half22float2(sc2b[3]);
      float2 hb0 = __half22float2(sh2b[0]), hb1 = __half22float2(sh2b[1]), hb2 = __half22float2(sh2b[2]), hb3 = __half22float2(sh2b[3]);
      sb0 = make_float2(adaH(sb0.x), adaH(sb0.y)); sb1 = make_float2(adaH(sb1.x), adaH(sb1.y));
      sb2 = make_float2(adaH(sb2.x), adaH(sb2.y)); sb3 = make_float2(adaH(sb3.x), adaH(sb3.y));
      uint4 o8b; half2* o2b = (half2*)&o8b;
      o2b[0] = __floats2half2_rn(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y);
      o2b[1] = __floats2half2_rn(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y);
      o2b[2] = __floats2half2_rn(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y);
      o2b[3] = __floats2half2_rn(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y);
      if constexpr (E8B) {
        auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
        const uint32_t lo = q2(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y) | (q2(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y) << 16);
        const uint32_t hi = q2(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y) | (q2(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y) << 16);
        *(uint2*)((uint8_t*)out2 + (size_t)r * 768 + c) = make_uint2(lo, hi);
      } else {
        *(uint4*)(out2 + (size_t)r * 768 + c) = o8b;
      }
    }
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
  int c = threadIdx.x * 4, nw = NW ? NW : (int)(blockDim.x >> 5), CC = NW ? NW * 128 : C;
  float4 x = *(const float4*)(act + (size_t)r * CC + c);
  float4 sc, sh;
  if (out) { sc = load4(scale + (size_t)pr * lds + c); sh = load4(shift + (size_t)pr * lds + c); }
  if (y) {
    float4 yy = load4(y + (size_t)r * CC + c), g = load4(gate + (size_t)pr * ldg + c);
    float4 u = make_float4(x.x + yy.x * sigm(g.x), x.y + yy.y * sigm(g.y), x.z + yy.z * sigm(g.z), x.w + yy.w * sigm(g.w));
    if (y2) {
      float4 yy2 = load4(y2 + (size_t)r * CC + c), g2 = load4(gate2 + (size_t)pr * ldg + c);
      u.x += yy2.x * sigm(g2.x); u.y += yy2.y * sigm(g2.y); u.z += yy2.z * sigm(g2.z); u.w += yy2.w * sigm(g2.w);
    }
    *(float4*)(act + (size_t)r * CC + c) = u;
    if (!noRes) x = u;
  }
  if (!out) return;
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = make_float2(s, ss);
  sc = make_float4(ADA(sc.x), ADA(sc.y), ADA(sc.z), ADA(sc.w));
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invC = 1.f / CC, mean = ts * invC;
  float inv = rsqrtf(fmaxf(tss * invC - mean * mean, 0.f) + ADA_EPS);
  float nx = (x.x - mean) * inv, ny = (x.y - mean) * inv, nz = (x.z - mean) * inv, nw_ = (x.w - mean) * inv;
  store4(out + (size_t)r * CC + c, sc.x * nx + sh.x, sc.y * ny + sh.y, sc.z * nz + sh.z, sc.w * nw_ + sh.w);
  if (out2) {
    float4 sc2 = load4(scale2 + (size_t)pr * lds + c), sh2 = load4(shift2 + (size_t)pr * lds + c);
    sc2 = make_float4(ADA(sc2.x), ADA(sc2.y), ADA(sc2.z), ADA(sc2.w));
    store4(out2 + (size_t)r * CC + c, sc2.x * nx + sh2.x, sc2.y * ny + sh2.y, sc2.z * nz + sh2.z, sc2.w * nw_ + sh2.w);
  }
}
// two f16 arrays [rows][K] to e4m3 at `sc` with their rows padded to Kp (zeros), eight elements a thread: the conditioning
// products' operands (cuBLASLt's FP8 GEMM has no algorithm for a K of 392)
__global__ void condE8K(const half* __restrict__ a, const half* __restrict__ b, uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, size_t rows, int K, int Kp, float sc) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned g8 = (unsigned)(Kp >> 3);
  if (t >= rows * g8) return;
  const size_t r = t / g8; const int c = (int)(t - r * g8) * 8;
  auto cv = [&](const half* src, uint8_t* dst) {
    uint2 o = make_uint2(0u, 0u);
    if (c < K) {
      const uint4 x = __ldg(reinterpret_cast<const uint4*>(src + r * K + c));
      const half2* h = reinterpret_cast<const half2*>(&x);
      uint16_t* o16 = reinterpret_cast<uint16_t*>(&o);
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[k]); const __nv_fp8x2_e4m3 e(make_float2(f.x * sc, f.y * sc)); o16[k] = *reinterpret_cast<const uint16_t*>(&e); }
    }
    *reinterpret_cast<uint2*>(dst + r * Kp + c) = o;
  };
  cv(a, a8); cv(b, b8);
}
// a K-major f16 weight [N][K] to e4m3 at `scale`, its rows padded to Kp
__global__ void condW8K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t N, int K, int Kp) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= N * Kp) return;
  const size_t n = e / Kp; const int k = (int)(e - n * Kp);
  const __nv_fp8_e4m3 v(k < K ? __half2float(w[n * K + k]) * scale : 0.f);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// Keep the narrow stores out of every half-only specialization.
// The maximum spans the 768 values of a single normalized sample row.
inline LF_TLS bool AF3_HYBRID_QKV = false;
// The compact normalization already holds the affine result in FP32.
// Split it into two views before rounding, without reading it back.
struct FixedVGOutput {
  uint8_t* bytes;
  __device__ __forceinline__ void store(float (&v)[2][4], size_t base, int, int) const {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_fp8x2_e4m3 lo(make_float2(v[h][0] * 16.f, v[h][1] * 16.f));
      const __nv_fp8x2_e4m3 hi(make_float2(v[h][2] * 16.f, v[h][3] * 16.f));
      *reinterpret_cast<uint32_t*>(bytes + base + h * 128) = lo.__x | (uint32_t(hi.__x) << 16);
    }
  }
};
struct VGOutput {
  uint8_t* bytes;
  float* invScale;
  __device__ __forceinline__ void store(float (&v)[2][4], size_t base, int warp, int lane) const {
    float mx = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(v[h][j]));
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    __shared__ float maxima[3];
    if (!lane) maxima[warp] = mx;
    __syncthreads();
    mx = fmaxf(maxima[0], fmaxf(maxima[1], maxima[2]));
    const float k = mx > 1.e-6f ? 416.f / mx : 1.f;
    if (!threadIdx.x) invScale[base / 768] = 1.f / k;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_fp8x2_e4m3 lo(make_float2(v[h][0] * k, v[h][1] * k));
      const __nv_fp8x2_e4m3 hi(make_float2(v[h][2] * k, v[h][3] * k));
      *reinterpret_cast<uint32_t*>(bytes + base + h * 128) = lo.__x | (uint32_t(hi.__x) << 16);
    }
  }
};

// Short five-sample grids can keep a whole token in one CTA. Compute the two
// sigmoids once per channel while waiting for y. Else use one CTA per sample.
// Each warp covers 256 channels. Each load spans 128 consecutive channels so the FP32
// residual uses full sectors on both reads and writes.
template <bool RAW, bool Dual, bool E8 = false, bool Early = false, class Output = float, bool Together = false, class State = float*>
__global__ void __launch_bounds__(Together ? 480 : 96)
gatedAddAdaLnSamplesK(const unsigned* rowOffset, State act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      const half* scale2, const half* shift2, half* out2, const half* y2, const half* gate2, Output e8) {
  if (rowOffset) {
    const size_t r = *rowOffset;
    scale += r * lds; shift += r * lds; if (gate) gate += r * ldg;
    if (scale2) scale2 += r * lds;
    if (shift2) shift2 += r * lds;
    if (gate2) gate2 += r * ldg;
  }
  constexpr bool mixed = !std::is_same_v<Output, float>;
  static_assert(!mixed || (!Dual && !E8));
  float vg[2][4];
  constexpr int B = Dual ? 2 : 1;
  static_assert(!Together || (!Dual && !mixed));
  const int sample = Together ? threadIdx.x / 96 : blockIdx.x;
  const int warp = (Together ? threadIdx.x % 96 : threadIdx.x) / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = Together ? blockIdx.x : blockIdx.y;
  const size_t base = (sample * (size_t)period + token) * 768 + c;
  float4 v[2];
  uint2 update[B][2], cond[B][3][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (std::is_pointer_v<State>)
      v[h] = *reinterpret_cast<const float4*>(act + base + h * 128);
    else v[h] = act.load(base + h * 128);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if constexpr (!Early) update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
      const int col = c + h * 128;
      if constexpr (!Together) {
        cond[b][0][h] = *reinterpret_cast<const uint2*>((b ? gate2 : gate) + token * ldg + col);
        cond[b][1][h] = *reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * lds + col);
      }
      cond[b][2][h] = *reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * lds + col);
    }
  }
  __shared__ float4 sharedGate[Together ? 192 : 1], sharedScale[Together ? 192 : 1];
  if constexpr (Together) {
    // Six warps each for the gate and scale. Leave shift in registers.
    if (threadIdx.x < 384) {
      const bool gating = threadIdx.x < 192;
      int t = gating ? threadIdx.x : threadIdx.x - 192;
      const half* src = gating ? gate + token * ldg : scale + token * lds;
      uint2 packed = reinterpret_cast<const uint2*>(src)[t];
      float4 value;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x = __half2float(reinterpret_cast<const half*>(&packed)[j]);
        reinterpret_cast<float*>(&value)[j] = gating ? sigm(x) : (RAW ? x : sigmH(x));
      }
      (gating ? sharedGate : sharedScale)[t] = value;
    }
  }
#ifdef LF_AF3_DIFF_PDL
  if constexpr (Early) {
    // The preceding projection writes y. The block residual and token
    // conditioning are already available, so issue those loads early.
    static_assert(!Dual);
    diffpdl::depend();
#pragma unroll
    for (int h = 0; h < 2; ++h) update[0][h] = *reinterpret_cast<const uint2*>(y + base + h * 128);
  }
#endif
  if constexpr (Together) __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float g = Together ? reinterpret_cast<const float*>(&sharedGate[c / 4 + h * 32])[j]
                           : sigm(__half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]));
        reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * g;
      }
    }
    if constexpr (std::is_pointer_v<State>)
      *reinterpret_cast<float4*>(act + base + h * 128) = v[h];
    else act.store(base + h * 128, v[h]);
  }
  // Reconstruct the original groups of eight before combining halves (old XOR 16).
  // Adjacent lanes now hold identical partials, so the remaining XORs stop at 2.
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 sums[Together ? 5 : 1][3];
  float2* red = sums[Together ? sample : 0];
  if (!lane) red[warp] = make_float2(s, ss);
  __syncthreads();
  float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      uint2 packed;
      float vals[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float sc = Together ? reinterpret_cast<const float*>(&sharedScale[c / 4 + h * 32])[j]
                            : __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]);
        float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
        vals[j] = (Together || RAW ? sc : sigmH(sc)) * norm + sh;
        if constexpr (mixed) vg[h][j] = vals[j];
        if constexpr (!E8) reinterpret_cast<half*>(&packed)[j] = __float2half(vals[j]);
      }
      if constexpr (E8) {
        const __nv_fp8x2_e4m3 lo(make_float2(vals[0] * e8, vals[1] * e8));
        const __nv_fp8x2_e4m3 hi(make_float2(vals[2] * e8, vals[3] * e8));
        *reinterpret_cast<uint32_t*>((uint8_t*)out + base + h * 128) =
            (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
      } else *reinterpret_cast<uint2*>((b ? out2 : out) + base + h * 128) = packed;
    }
  }
  if constexpr (mixed) e8.store(vg, base, warp, lane);
}

// Token grid adapted from NEON 0c253fd9 and OPUS 691a3e5. Keep the FP32 gate sigmoid.
// A CTA processes all five samples for a token. Their conditioning and
// residuals are ready before the preceding projection finishes writing y.
__global__ void __launch_bounds__(96)
gatedAddAdaLnToken5K(const unsigned* rowOffset, float* __restrict__ act, const half* y, const half* gate, int ldg,
                     const half* scale, const half* shift, int lds, half* out, int period) {
  if (rowOffset) {
    const size_t r = *rowOffset;
    scale += r * lds; shift += r * lds; if (gate) gate += r * ldg;
  }
  constexpr bool RAW = false;  // ADA_EPS uses the model convention.
  constexpr int NS = 5;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.x;
  float4 v[NS][2];
  float preG[2][4], preSc[2][4], preSh[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = c + h * 128;
    const uint2 g = __ldg(reinterpret_cast<const uint2*>(gate + token * ldg + col));
    const uint2 sc = __ldg(reinterpret_cast<const uint2*>(scale + token * lds + col));
    const uint2 sh = __ldg(reinterpret_cast<const uint2*>(shift + token * lds + col));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = __half2float(reinterpret_cast<const half*>(&g)[j]);
      preG[h][j] = sigm(gv);
      const float sv = __half2float(reinterpret_cast<const half*>(&sc)[j]);
      preSc[h][j] = sigmH(sv);
      preSh[h][j] = __half2float(reinterpret_cast<const half*>(&sh)[j]);
    }
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) { v[sm][h] = *reinterpret_cast<const float4*>(act + ((size_t)sm * period + token) * 768 + c + h * 128); }
  }
  diffpdl::depend();
  uint2 upd[NS][2];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) { upd[sm][h] = *reinterpret_cast<const uint2*>(y + ((size_t)sm * period + token) * 768 + c + h * 128); }
  }
  float s[NS], ss[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    s[sm] = 0.f; ss[sm] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float* vv = reinterpret_cast<float*>(&v[sm][h]);
#pragma unroll
      for (int j = 0; j < 4; ++j) { vv[j] += __half2float(reinterpret_cast<const half*>(&upd[sm][h])[j]) * preG[h][j]; }
      *reinterpret_cast<float4*>(act + ((size_t)sm * period + token) * 768 + c + h * 128) = v[sm][h];
      float hs = vv[0] + vv[1] + vv[2] + vv[3], hq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      s[sm] += hs + __shfl_xor_sync(~0u, hs, 1); ss[sm] += hq + __shfl_xor_sync(~0u, hq, 1);
    }
  }
  __shared__ float2 red[3][NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    for (int o = 16; o > 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
    if (!lane) { red[warp][sm] = make_float2(s[sm], ss[sm]); }
  }
  __syncthreads();
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* vv = reinterpret_cast<const float*>(&v[sm][h]);
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (vv[j] - mean) * inv;
        reinterpret_cast<half*>(&packed)[j] = __float2half(preSc[h][j] * norm + preSh[h][j]);
      }
      *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
    }
  }
}

inline bool fillsWave160(size_t rows) { return rows > 18 * 160 && rows <= 19 * 160; }

// A token residual is reused across successive attention and transition
// projections. Prefer it over the intervening scratch traffic in L2.
// Both reads and writes retain the original aligned FP32 layout.
struct RetainedTokenState {
  float* data;
  __device__ __forceinline__ float4 load(size_t i) const {
    return *reinterpret_cast<const float4*>(data + i);
  }
  __device__ __forceinline__ void store(size_t i, float4 v) const {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(data + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy) : "memory");
#else
    *reinterpret_cast<float4*>(data + i) = v;
#endif
  }
};

inline LF_TLS float ADALN_E8B = 0.f;       // (set around a call: the 768-wide f16 form writes `out2` e4m3 at this scale)
inline LF_TLS float ADALN_E8 = 0.f;        // (set around a call: the 768-wide f16 form writes `out` e4m3 at this scale)
// (gate, scale and shift shared by the samples: row r reads row r % period)
template <class TO, class TI>
void gatedAddAdaLn(float* act, const TI* y, const TI* gate, int ldg, const TI* scale, const TI* shift,
                   int lds, TO* out, int rows, int C, int period, bool noRes = false,
                   const TI* scale2 = nullptr, const TI* shift2 = nullptr, TO* out2 = nullptr,
                   const TI* y2 = nullptr, const TI* gate2 = nullptr) {
  if (C % 128 == 0 && C / 4 <= 1024 && ldg % 4 == 0 && lds % 4 == 0) {
    auto launch = [&](auto rawTag) {
      constexpr bool R = decltype(rawTag)::value;
      if (C == 768) {
        constexpr unsigned th = (std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96u : 192u;
        if constexpr (std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
          // Single-output AF3 has the same five-way conditioning reuse for
          // the attention input (half) and the transition input (E4M3).
          if (y && !noRes && (out2 != nullptr) == (y2 != nullptr) && period >= 195 && period <= 65535 &&
              rows == 5 * period && hopperKernels() && tri90::smCount() == 114) {
            // Match the half QKVG grid with seven 192-row tiles. At 261
            // tokens, 261 CTAs fit three per SM alongside the dependency wait.
            if constexpr (!R) {
              if (!out2 && diffpdl::specialized && fillsWave160(padRows16(rows)) &&
                  ADALN_E8 <= 0.f && !fp8TriHopper()) {
                diffpdl::launch(diffpdl::Norm, gatedAddAdaLnToken5K, dim3(period), 96, 0,
                                dtRows, act, y, gate, ldg, scale, shift, lds, out, period);
                return;
              }
              if (!out2 && diffpdl::specialized && padRows16(rows) >= 1280 && padRows16(rows) <= 7 * 192 &&
                  ADALN_E8 <= 0.f && !fp8TriHopper()) {
                auto kernel = gatedAddAdaLnSamplesK<false, false, false, true, float, true>;
                diffpdl::launch(diffpdl::Norm, kernel, dim3(period), 480, 0,
                                dtRows, act, y, gate, ldg, scale, shift, lds, out, period, nullptr, nullptr, nullptr, nullptr, nullptr, 0.f);
                return;
              }
#ifdef LF_AF3_RING
              static const bool retain = !getenv("AF3_DISABLE_RESIDUAL_L2");
              if (retain && !out2 && tin90::af3 && period >= 384 && period <= 1400) {
                auto schedule = [&](auto packed) {
                  constexpr bool E8 = decltype(packed)::value;
                  auto kernel = diffpdl::specialized
                      ? gatedAddAdaLnSamplesK<false, false, E8, true, float, false, RetainedTokenState>
                      : gatedAddAdaLnSamplesK<false, false, E8, false, float, false, RetainedTokenState>;
                  diffpdl::launch(diffpdl::Norm, kernel, dim3(5, period), th, 0,
                                  dtRows, RetainedTokenState{act}, y, gate, ldg, scale, shift, lds, out, period,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, ADALN_E8);
                };
                if (ADALN_E8 > 0.f) schedule(std::true_type{});
                else schedule(std::false_type{});
                return;
              }
#endif
            }
            if (!out2 && ADALN_E8 > 0.f) {
              auto kernel = diffpdl::specialized ? gatedAddAdaLnSamplesK<R, false, true, true> : gatedAddAdaLnSamplesK<R, false, true>;
              diffpdl::launch(diffpdl::Norm, kernel, dim3(5, period), th, 0,
                  dtRows, act, y, gate, ldg, scale, shift, lds, out, period, nullptr, nullptr, nullptr, nullptr, nullptr, ADALN_E8);
              return;
            }
            if (ADALN_E8 <= 0.f && (!out2 || (ADALN_E8B <= 0.f && !fp8TriHopper()))) {
              auto kernel = out2 ? gatedAddAdaLnSamplesK<R, true> : gatedAddAdaLnSamplesK<R, false>;
              if (diffpdl::specialized && !out2) kernel = gatedAddAdaLnSamplesK<R, false, false, true>;
              diffpdl::launch(out2 ? diffpdl::Serial : diffpdl::Norm, kernel, dim3(5, period), th, 0,
                              dtRows, act, y, gate, ldg, scale, shift, lds, out, period, scale2, shift2, out2, y2, gate2, 0.f);
              return;
            }
          }
          if (ADALN_E8 > 0.f) { gatedAddAdaLnVecK<TO, TI, R, 6, true><<<rows, th, 0, STREAM>>>(dtRows, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8); return; }
          if (ADALN_E8B > 0.f && out2) { gatedAddAdaLnVecK<TO, TI, R, 6, false, true><<<rows, th, 0, STREAM>>>(dtRows, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8B); return; }
        }
        gatedAddAdaLnVecK<TO, TI, R, 6><<<rows, th, 0, STREAM>>>(dtRows, act, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2);
      } else if (C == 384) gatedAddAdaLnVecK<TO, TI, R, 3><<<rows, 96, 0, STREAM>>>(nullptr, act, y, gate, ldg, scale, shift, lds, out, 384, period, noRes, scale2, shift2, out2, y2, gate2);
      else gatedAddAdaLnVecK<TO, TI, R, 0><<<rows, C / 4, 0, STREAM>>>(nullptr, act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
    };
    if (ADA_RAW) launch(std::true_type{});
    else launch(std::false_type{});
  } else if constexpr (std::is_same_v<TI, float>) {
    if (ADA_RAW) gatedAddAdaLnK<TO, true><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
    else gatedAddAdaLnK<TO><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
  } else { fprintf(stderr, "gatedAddAdaLn: no f16-input kernel for %d channels\n", C); lfExit(1); }
}
// x += y * sigmoid(gate) with the gate read at a row stride, row r % period
// WARP C120 experiment. The first update reads the original FP32
// activation. Later updates use a separate compact array, avoiding
// aliasing between the input of one CTA and the output of another.
template <bool Retain>
struct CompactTokenState {
  const float* initial;
  __nv_bfloat16* data;
  __device__ __forceinline__ float4 load(size_t i) const {
    if (initial) return *reinterpret_cast<const float4*>(initial + i);
    const uint2 u = *reinterpret_cast<const uint2*>(data + i);
    float4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      reinterpret_cast<float*>(&v)[j] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&u)[j]);
    return v;
  }
  __device__ __forceinline__ void store(size_t i, float4 v) const {
    uint2 u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      reinterpret_cast<__nv_bfloat16*>(&u)[j] = __float2bfloat16_rn(reinterpret_cast<const float*>(&v)[j]);
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if constexpr (Retain) {
      unsigned long long policy;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
      asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                   :: "l"(data + i), "r"(u.x), "r"(u.y), "l"(policy) : "memory");
      return;
    }
#endif
    *reinterpret_cast<uint2*>(data + i) = u;
  }
};
using TokenResidual = CompactTokenState<false>;


// The compact state contains two bytes per channel. A lane can now read
// and write eight adjacent channels in one aligned transaction. The first
// residual still reads FP32, so keep its two separate four-channel spans.
template <bool E8, bool Five = false, bool Retain = false, bool Mixed = false, bool Scaled = false, bool I8 = false>
__global__ void __launch_bounds__(Five ? 160 : 96)
compactNorm8K(const unsigned* rowOffset, __nv_bfloat16* state, const half* y, const half* gate, int ldg,
              const half* scale, int lds, half* out, int period, std::conditional_t<Scaled, VGOutput, std::conditional_t<Mixed, FixedVGOutput, float>> e8) {
  static_assert(!I8 || Scaled);
  static_assert(!Mixed || !E8);
  static_assert(!Scaled || (!Five && !Mixed && !E8));
  float factor = 16.f;
  if constexpr (!Mixed && !Scaled) factor = e8;
  constexpr bool RAW = false;
  // With the 114-block projection, keep one warp per sample and reduce
  // three spans locally. Otherwise distribute those spans over three warps.
  constexpr int spans = Five ? 3 : 1;
  const unsigned token = Five ? blockIdx.x : blockIdx.y;
  const unsigned sample = Five ? threadIdx.x / 32 : blockIdx.x;
  const unsigned c = 8 * (Five ? threadIdx.x % 32 : threadIdx.x);
  const unsigned first = (sample * period + token) * 768u + c;
  const size_t row = token + (rowOffset ? *rowOffset : 0);
  uint4 prev[spans], gates[spans], scales[spans], shifts[spans], updates[spans];
#pragma unroll
  for (int i = 0; i < spans; ++i) {
    unsigned col = c + 256 * i;
    prev[i] = *reinterpret_cast<const uint4*>(state + first + 256 * i);
    gates[i] = *reinterpret_cast<const uint4*>(gate + row * ldg + col);
    scales[i] = *reinterpret_cast<const uint4*>(scale + row * lds + col);
    shifts[i] = *reinterpret_cast<const uint4*>(scale + row * lds + col + 768);
  }
  diffpdl::depend();
#pragma unroll
  for (int i = 0; i < spans; ++i)
    updates[i] = *reinterpret_cast<const uint4*>(y + first + 256 * i);
  float4 values[spans][2];
  float2 red[3];
#pragma unroll
  for (int i = 0; i < spans; ++i) {
    const unsigned base = first + 256 * i;
    const uint4 saved = prev[i], g = gates[i], upd = updates[i];
    float4* v = values[i];
    uint4 rounded;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&saved)[j]);
      float gateVal = sigm(__half2float(reinterpret_cast<const half*>(&g)[j]));
      x += __half2float(reinterpret_cast<const half*>(&upd)[j]) * gateVal;
      reinterpret_cast<float*>(v)[j] = x;
      reinterpret_cast<__nv_bfloat16*>(&rounded)[j] = __float2bfloat16_rn(x);
    }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if constexpr (Retain) {
      unsigned long long policy;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                   :: "l"(state + base), "r"(rounded.x), "r"(rounded.y), "r"(rounded.z), "r"(rounded.w),
                      "l"(policy) : "memory");
    } else
#endif
    *reinterpret_cast<uint4*>(state + base) = rounded;
    // The two local sums replace the adjacent-lane shuffle. XOR 16
    // then combines the same two 128-channel spans as the original.
    auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
    auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
    float s = sum(v[0]) + sum(v[1]), ss = sq(v[0]) + sq(v[1]);
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if constexpr (Five) {
      red[i] = make_float2(s, ss);
    } else {
      __shared__ float2 partial[3];
      if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = make_float2(s, ss);
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 3; ++j) red[j] = partial[j];
    }
  }
  float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int i = 0; i < spans; ++i) {
    const unsigned base = first + 256 * i;
    const uint4 sc = scales[i], sh = shifts[i];
    float4* v = values[i];
    uint4 dst;
    uint2 bytes;
    float val[8];
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      float w[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float norm = (reinterpret_cast<float*>(v)[j + i] - mean) * inv;
        float a = sigmH(__half2float(reinterpret_cast<const half*>(&sc)[j + i]));
        w[i] = a * norm + __half2float(reinterpret_cast<const half*>(&sh)[j + i]);
        if constexpr (Scaled) val[j + i] = w[i];
      }
      if constexpr (E8 || Mixed)
        reinterpret_cast<unsigned short*>(&bytes)[j / 2] = __nv_fp8x2_e4m3(make_float2(w[0] * factor, w[1] * factor)).__x;
      if constexpr (!E8 && !Scaled) reinterpret_cast<half2*>(&dst)[j / 2] = __floats2half2_rn(w[0], w[1]);
    }
    if constexpr (Scaled) {
      // Only the byte projection consumes this row. Skip the half copy.
      float k;
      if constexpr (I8) {
        k = signedscale::rowFactor(val);
      } else {
        float mx = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(val[j]));
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
        __shared__ float maxima[3];
        if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = mx;
        __syncthreads();
        mx = fmaxf(maxima[0], fmaxf(maxima[1], maxima[2]));
        k = mx > 1.e-6f ? 416.f / mx : 1.f;
      }
      if (!threadIdx.x) e8.invScale[sample * period + token] = 1.f / k;
      if constexpr (I8) {
        // Row scaling bounds the values to [-127, 127]. Adding 1.5 * 2^23
        // rounds to the nearest integer and puts its signed byte in bits
        // 0..7. Round the product separately to preserve ties.
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
          uint32_t z[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            z[i] = __float_as_uint(__fadd_rn(12582912.f, __fmul_rn(val[j+i], k)));
          reinterpret_cast<uint32_t*>(&bytes)[j/4] =
              __byte_perm(__byte_perm(z[0], z[1], 0x40), __byte_perm(z[2], z[3], 0x40), 0x5410);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; j += 2)
          reinterpret_cast<unsigned short*>(&bytes)[j / 2] = __nv_fp8x2_e4m3(make_float2(val[j] * k, val[j+1] * k)).__x;
      }
    }
    if constexpr (Mixed || Scaled) *reinterpret_cast<uint2*>(e8.bytes + base) = bytes;
    if constexpr (E8) *reinterpret_cast<uint2*>((uint8_t*)out + base) = bytes;
    else if constexpr (!Scaled) *reinterpret_cast<uint4*>(out + base) = dst;
  }
}

// The five samples share gate, scale and shift. One CTA handles three
// samples and a second handles two, with the original 96-thread reduction
// for each. Only y depends on the preceding projection.

__global__ void __launch_bounds__(96) compactNorm3K(const unsigned* offset, __nv_bfloat16* state, const half* y, const half* gate,
                                                    int ldg, const half* scale, int lds, half* out, int n) {
  constexpr int B = 3;
  constexpr bool RAW = false;
  const unsigned tok = blockIdx.y, c = threadIdx.x * 8, row = tok + (offset ? *offset : 0);
  const unsigned start = blockIdx.x * B;
  const unsigned base = (tok + start * n) * 768 + c;
  const uint4 g = *reinterpret_cast<const uint4*>(gate + row * ldg + c), sc = *reinterpret_cast<const uint4*>(scale + row * lds + c),
              sh = *reinterpret_cast<const uint4*>(scale + row * lds + c + 768);
  uint4 saved[B], upd[B];
  float v[B][8], ga[8], a[8];
#pragma unroll
  for (int s = 0; s < B; s++)
    if (start + s < 5) saved[s] = *reinterpret_cast<const uint4*>(state + base + s * n * 768);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    ga[j] = sigm(__half2float(reinterpret_cast<const half*>(&g)[j]));
    a[j] = sigmH(__half2float(reinterpret_cast<const half*>(&sc)[j]));
  }
  diffpdl::depend();
#pragma unroll
  for (int s = 0; s < B; s++)
    if (start + s < 5) upd[s] = *reinterpret_cast<const uint4*>(y + base + s * n * 768);
  __shared__ float2 partial[B][3];
#pragma unroll
  for (int s = 0; s < B; s++)
    if (start + s < 5) {
      uint4 rounded;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        float x = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&saved[s])[j]);
        x += __half2float(reinterpret_cast<half*>(&upd[s])[j]) * ga[j];
        v[s][j] = x;
        reinterpret_cast<__nv_bfloat16*>(&rounded)[j] = __float2bfloat16_rn(x);
      }
      unsigned long long policy;
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(state + base + s * n * 768), "r"(rounded.x),
                   "r"(rounded.y), "r"(rounded.z), "r"(rounded.w), "l"(policy)
                   : "memory");
      auto sum = [](const float* p) { return p[0] + p[1] + p[2] + p[3]; };
      auto sq = [](const float* p) { return p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]; };
      float u = sum(v[s]) + sum(v[s] + 4), z = sq(v[s]) + sq(v[s] + 4);
#pragma unroll
      for (int i = 16; i; i >>= 1) {
        u += __shfl_xor_sync(~0u, u, i);
        z += __shfl_xor_sync(~0u, z, i);
      }
      if (!(threadIdx.x & 31)) partial[s][threadIdx.x / 32] = make_float2(u, z);
    }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < B; s++)
    if (start + s < 5) {
      auto r = partial[s];
      float mean = (r[0].x + r[1].x + r[2].x) * (1.f / 768.f);
      float inv = rsqrtf(fmaxf((r[0].y + r[1].y + r[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      uint2 bytes;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        float w[2];
#pragma unroll
        for (int k = 0; k < 2; k++)
          w[k] = a[j + k] * ((v[s][j + k] - mean) * inv) + __half2float(reinterpret_cast<const half*>(&sh)[j + k]);
        reinterpret_cast<unsigned short*>(&bytes)[j / 2] = __nv_fp8x2_e4m3(make_float2(w[0] * 16.f, w[1] * 16.f)).__x;
      }
      *reinterpret_cast<uint2*>((uint8_t*)out + base + s * n * 768) = bytes;
    }
}

template <class TI, bool Compact = false>
__global__ void addGatedStridedK(const unsigned* rowOffset, float* x, const TI* y, const TI* gate, int ld, size_t rows, int C, int period,
                                 const TI* y2 = nullptr, const TI* gate2 = nullptr, __nv_bfloat16* residual = nullptr) {
  if (rowOffset) {
    const size_t r = *rowOffset;
    gate += r * ld; if (gate2) gate2 += r * ld;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && rows * C < (1ull << 32)) {
    unsigned c4 = (unsigned)(C >> 2), u = (unsigned)t;
    if (u >= (unsigned)rows * c4) return;
    unsigned r = u / c4, c = (u - r * c4) * 4;
    unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
    float4 xv;
    if constexpr (Compact) xv = TokenResidual{nullptr, residual}.load((size_t)u * 4);
    else xv = *(const float4*)(x + (size_t)u * 4);
    float4 yv = load4(y + (size_t)u * 4), gv = load4(gate + (size_t)pr * ld + c);
    xv.x += yv.x * sigm(gv.x); xv.y += yv.y * sigm(gv.y); xv.z += yv.z * sigm(gv.z); xv.w += yv.w * sigm(gv.w);
    if (y2) {
      float4 yv2 = load4(y2 + (size_t)u * 4), gv2 = load4(gate2 + (size_t)pr * ld + c);
      xv.x += yv2.x * sigm(gv2.x); xv.y += yv2.y * sigm(gv2.y); xv.z += yv2.z * sigm(gv2.z); xv.w += yv2.w * sigm(gv2.w);
    }
    *(float4*)(x + (size_t)u * 4) = xv;
    return;
  }
  if (t >= rows * C) return;
  unsigned r; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C; r = u / cu; c = (int)(u - r * cu);
  } else { r = (unsigned)(t / C); c = (int)(t % C); }
  unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
  float v = x[t] + toF(y[t]) * sigm(toF(gate[(size_t)pr * ld + c]));
  if (y2) v += toF(y2[t]) * sigm(toF(gate2[(size_t)pr * ld + c]));
  x[t] = v;
}
// out[k * n + i] = src[k * n + i] + v[i] (fused copy + broadcast add)
__global__ void copyAddBroadcastK(const float* __restrict__ src, const float* __restrict__ v,
                                  float* __restrict__ out, size_t n, size_t total) {
  if ((n & 3) == 0 && (total & 3) == 0) {
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n4 = n >> 2, tot4 = total >> 2;
    if (t4 >= tot4) return;
    size_t i4 = t4 < n4 ? t4 : (tot4 < (1ull << 32) ? (unsigned)t4 % (unsigned)n4 : t4 % n4);
    float4 a = reinterpret_cast<const float4*>(src)[t4], b = reinterpret_cast<const float4*>(v)[i4];
    reinterpret_cast<float4*>(out)[t4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < total) out[t] = src[t] + v[t < n ? t : t % n];
}

// Every block's conditioning projections as two matrices, built once on the host:
//   cond' = LN0(cond) (no affine) -> [attn scale | attn shift | ffw scale | ffw shift] per block,
//   the per-block LayerNorm scale folded into the weights (LN_s(x) W = LN0(x) diag(s) W);
//   cond -> [attn zero gate | ffw zero gate] per block.
// out[k][c] = scale[k] * W[k][c] and out[k][C + c] = scale[k] * Wshift[k][c], rows ld apart
__global__ void foldCondK(float* out, size_t ld, const float* scale, const float* w, const float* wshift, int Cc, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)Cc * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  out[k * ld + c] = scale[k] * w[t];
  out[k * ld + C + c] = scale[k] * wshift[t];
}
// flat [(i, j)][blocks * heads] -> block b's [h][i][stride] f16, log2(e)-scaled, zeros past n
__global__ void flatToBiasHalfK(const float* flat, half* out, int block, int nblocks, int heads, int n, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * n * stride) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n), h = (int)(rest / n);
  out[t] = __float2half(j < n ? flat[((size_t)i * n + j) * nblocks * heads + block * heads + h] * LOG2E : 0.f);
}
// every block of a super block at once over rows [i0, i0 + ri): the flat chunk's (i, j) rows (ps * heads floats, all its
// blocks' heads) read whole through a 32-row tile, each block's [h][i][stride] written 32 columns a warp - where a thread
// an output read one float of a 256-byte row, a launch a block (173 of a step's ~213 ms at 2,964 tokens streamed)
struct SuperBias {
  half* p[8];
  __device__ __forceinline__ half* at(int b) const {
    return b < 4 ? (b < 2 ? (b ? p[1] : p[0]) : (b == 2 ? p[2] : p[3]))
                 : (b < 6 ? (b == 4 ? p[4] : p[5]) : (b == 6 ? p[6] : p[7]));
  }
};
__global__ void flatToBiasSuperK(const float* __restrict__ flat, SuperBias out, int ps, int heads, int n, int stride, int i0,
                                 int planeRows = 0) {
  // planeRows: the rows a head's plane holds (0: n) - a sharded pair's held query rows
  extern __shared__ float tileS[];                  // [32][ps * heads + 1]
  const int PH = ps * heads, LD = PH + 1, ii = blockIdx.y, j0 = blockIdx.x * 32;
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int jj = t / PH, c = t % PH, j = j0 + jj;
    tileS[jj * LD + c] = j < n ? flat[((size_t)ii * n + j) * PH + c] : 0.f;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int c = t / 32, jj = t % 32, j = j0 + jj;
    if (j >= stride) continue;
    int b = c / heads, h = c % heads;
    half* dst = out.at(b);
    if (!dst) continue;
    dst[((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j] = __float2half(tileS[jj * LD + c] * LOG2E);
  }
}
// the projection and the layout in one kernel (CZ input channels, O = ps * heads outputs): 64 consecutive pairs of row
// i0 + ii a block, their f16 LayerNorm'd rows and the weight staged, a warp's 16 pairs x O outputs on the tensor cores,
// then each block's [h][i][stride] written 64 columns at a time - the f32 flat chunk never written or read (the
// projection and flatToBiasSuperK moved 42.7 GB a super block at 6,916 tokens, this 18.3)
template <int CZ, int O>
__global__ void __launch_bounds__(128) pairBiasSuperK(const half* __restrict__ pn, const half* __restrict__ Wt, SuperBias out,
                                                      int heads, int n, int stride, int i0, int planeRows = 0, int ldw = O) {
  constexpr int LDA = CZ + 8, LDW = O + 8, LDO = 64 + 8, KS = CZ / 16, NT = O / 8;
  static_assert(CZ % 16 == 0 && O % 16 == 0, "whole MMA tiles");
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = (half*)smem; half* Ws = As + 64 * LDA; half* Os = (half*)smem;          // Os takes As once it is fragments
  const int ii = blockIdx.y, j0 = blockIdx.x * 64, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  for (int t = threadIdx.x; t < 64 * (CZ / 8); t += 128) {
    int r = t / (CZ / 8), c = (t % (CZ / 8)) * 8, j = j0 + r;
    cpAsync16(As + r * LDA + c, pn + ((size_t)ii * n + (j < n ? j : 0)) * CZ + c, j < n);
  }
  for (int t = threadIdx.x; t < CZ * (O / 8); t += 128) {
    int k = t / (O / 8), c = (t % (O / 8)) * 8;
    cpAsync16(Ws + k * LDW + c, Wt + (size_t)k * ldw + c, true);
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  float acc[NT][4] = {};
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    uint32_t xa[4];
    ldsm4(xa, As + (warp * 16 + (lane & 15)) * LDA + ks * 16 + (lane >> 4) * 8);
#pragma unroll
    for (int n2 = 0; n2 < O / 16; ++n2) {
      uint32_t fb[4];
      ldsm4t(fb, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + n2 * 16 + (lane >> 4) * 8);
      mma16816(acc[2 * n2], xa, fb[0], fb[1]);
      mma16816(acc[2 * n2 + 1], xa, fb[2], fb[3]);
    }
  }
  __syncthreads();                                   // every warp's fragments are taken: As becomes the output stage
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const bool l0 = j0 + r0 < n, l1 = j0 + r1 < n;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int o = nt * 8 + tig * 2;
    Os[o * LDO + r0] = __float2half(l0 ? acc[nt][0] * LOG2E : 0.f); Os[(o + 1) * LDO + r0] = __float2half(l0 ? acc[nt][1] * LOG2E : 0.f);
    Os[o * LDO + r1] = __float2half(l1 ? acc[nt][2] * LOG2E : 0.f); Os[(o + 1) * LDO + r1] = __float2half(l1 ? acc[nt][3] * LOG2E : 0.f);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < O * 8; t += 128) {
    int o = t / 8, c = (t % 8) * 8, j = j0 + c;
    int b = o / heads, h = o % heads;
    half* dst = out.at(b);
    if (j >= stride || !dst) continue;
    *reinterpret_cast<uint4*>(dst + ((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j) =
      *reinterpret_cast<const uint4*>(Os + o * LDO + c);
  }
}
// layerNormSlowK into f16, no offset: the two-pass variance, the module's convention
__global__ void __launch_bounds__(256, 8)
layerNormSlowHalfK(const float* __restrict__ in, half* __restrict__ out, size_t rows, int C, const float* __restrict__ scale) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  if (C == 128) {
    float xv[4], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = __ldg(x + lane + k * 32); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 128;
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 128 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + k * 32;
      out[row * 128 + c] = __float2half((xv[k] - mean) * inv * __ldg(scale + c));
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += __ldg(x + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = __ldg(x + c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = __float2half((__ldg(x + c) - mean) * inv * __ldg(scale + c));
}
inline LF_TLS half* PN16_GIVEN = nullptr;     // a streamed preparation's LayerNorm'd pair (prepareTransformer)
// OpenDDE's structural-token attention bias [i][j] (the expander's, structural.cuh), added to every head's pair logits in
// every diffusion transformer block, as genuine OpenDDE's DiffusionTransformer takes extra_attn_bias and af3-any-model's
// extra_pair_bias; null for every other model. Set by the fold before the conditioning is prepared.
// 🔴 MISSING UNTIL 2026-12-04: the expander built it and only the refiner and the confidence head read it - against
// genuine on CASP17 30zr (fp32, identical inputs) the denoiser's last-steps correction was 17% off (0.27% with it)
inline LF_TLS const float* DIFF_EXTRA_BIAS = nullptr;
__global__ void addExtraBiasK(float* L, const float* B, size_t pairs, int heads) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * heads) return;
  L[t] += B[t % pairs];
}
// the f16 form: [h][i][stride], log2(e)-scaled, rows [0, rows) of n, columns past n left zero
__global__ void addExtraBiasHalfK(half* out, const float* B, int heads, int n, int rows, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * rows * stride) return;
  int j = (int)(t % stride), i = (int)((t / stride) % rows);
  if (j >= n) return;
  out[t] = __float2half(__half2float(out[t]) + B[(size_t)i * n + j] * LOG2E);
}
inline void addExtraBiasHalf(half* out, int heads, int n, int stride) {
  if (DIFF_EXTRA_BIAS && out) addExtraBiasHalfK<<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(out, DIFF_EXTRA_BIAS, heads, n, n, stride);
}
inline void refreshSuperBlockBias(int sb, int n);
inline void refreshBlockBias(int b, int n);
struct TransformerCache {
  bool ready = false; int n = 0, nblocks = 0;
  // on a card short of room the biases are not kept for all blocks: the LayerNorm'd pair is, in f16, and
  // each super block's biases are made from it as the step reaches it (refreshSuperBlockBias)
  half* pn16 = nullptr; int perSuper = 0, heads = 0, Cz = 0;
  int kept = 0;                        // super blocks [0, kept) keep their own biases; the rest share one set, refreshed
  bool oneBlock = false;               // ...or, at the card's limit, one block's biases, refreshed block by block
  std::vector<float*> pairLogits;      // [h][i][j] per block
  std::vector<half*> biasHalf;         // the same, f16, log2(e)-scaled, rows padded: the flash kernel's
  int stride = 0;
  std::string wNorm, wRaw;             // synthetic weight names
  float *bNorm, *bRaw;                 // the matching biases (zero where none)
};
inline LF_TLS TransformerCache TCACHE;

// Token attention reads 64 half values per TMA row. Align the cached
// rows to 64 bytes on the 114-SM H100 so a tile
// spans four 32-byte sectors even when n rounds up to an odd multiple
// of eight. Limit the extra storage to 24 half values per row.
inline int diffusionBiasStride(int n, int heads) {
  // The seven-block short attention schedule fetches 64-key bias
  // tiles. Keep the start of each row on a 64-byte boundary.
  const bool shortRows = n >= 193 && n <= 200 && !getenv("AF3_DISABLE_SHORT_BIAS_ALIGN");
  const bool aligned = (shortRows || (n > 576 && n <= 1400)) &&
                       heads == 16 && hopperKernels() && tri90::smCount() == 114;
  return aligned ? (n + 31) / 32 * 32 : (n + 7) / 8 * 8;
}

inline void prepareTransformer(const float* pairCond, int n) {
  const std::string T = "diffusion.transformer";
  int C = (int)M.meta(T + ".channels"), Cc = (int)M.meta(T + ".condChannels"), Cz = (int)M.meta(T + ".pairChannels");
  int heads = (int)M.meta(T + ".heads"), perSuper = (int)M.meta(T + ".blocksPerSuperBlock");
  // a per-block pair LayerNorm (OpenDDE, protenix2) arrives folded into AF3's layout - its scales
  // inside the per-block projections, the shared scale all ones - so it needs nothing here

  TransformerCache& tc = TCACHE;
  size_t pairs = (size_t)n * n;
  std::vector<std::string> names;
  for (int sb = 0; hasW(T + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection"); ++sb)
    for (int k = 0; k < perSuper; ++k) names.push_back(T + ".superBlocks." + std::to_string(sb) + ".blocks." + std::to_string(k));
  tc.nblocks = (int)names.size();
  if (tc.wNorm.empty() || (!DIFF_HALF && !WF.count(tc.wNorm)) || (DIFF_HALF && !WH.count(tc.wNorm) && !WF.count(tc.wNorm))) {
    static LF_TLS bool hooked = false;
    if (!hooked) { FORGET_HOOKS.push_back([] { TCACHE.wNorm.clear(); TCACHE.wRaw.clear(); }); hooked = true; }
    // the folded weights, once per process, built on the device from its copy of the weights (on
    // the host this was 250 ms of every first fold): rows are the conditioning's Cc channels, then
    // the biases (the GEMM's input carries a column of ones - the add after it was 60 us a step at
    // 261 tokens), then zero rows up to a multiple of 8 so the f16 GEMM's leading dimension stays
    // aligned (K = 385 put cuBLAS on a slow kernel and the whole step got slower)
    int Ca = (Cc + 1 + 7) / 8 * 8;
    size_t ldn = (size_t)tc.nblocks * 4 * C, ldr = (size_t)tc.nblocks * 2 * C;
    float* wn = poolAlloc((size_t)Ca * ldn); float* wr = poolAlloc((size_t)Ca * ldr);
    CONCAT_POOL.insert(wn); CONCAT_POOL.insert(wr);
    CK(cudaMemsetAsync(wn, 0, (size_t)Ca * ldn * 4, STREAM)); CK(cudaMemsetAsync(wr, 0, (size_t)Ca * ldr * 4, STREAM));
    for (int b = 0; b < tc.nblocks; ++b) {
      const std::string& B = names[b];
      for (int slot = 0; slot < 2; ++slot) {
        std::string pre = B + (slot ? ".ffw" : ".");
        // [scale | shift] for this block's (slot 0) attention or (slot 1) transition LN, the LN
        // scale folded in; the scale's bias in the bias row
        // (chai's adaLN: the conditioning not normalised - a scale of ones folded - and the scale's +1 as its bias)
        foldCondK<<<blocks((size_t)Cc * C), 256, 0, STREAM>>>(wn + (size_t)b * 4 * C + slot * 2 * C, ldn,
          ADA_RAW ? ones(Cc) : W(pre + "SingleCondLayerNormScale"), W(pre + "SingleCondScaleWeights"), W(pre + "SingleCondBias"),
          Cc, C);
        CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C, ADA_RAW ? ones(C) : W(pre + "SingleCondScaleBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // ...and the shift's bias beside it, where a model has one (helico: its norm_s bias's shift half, a constant)
        if (hasW(pre + "SingleCondShift"))
          CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C + C, W(pre + "SingleCondShift"),
                             C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // the zero-init gate: raw weights and its bias
        CK(cudaMemcpy2DAsync(wr + (size_t)b * 2 * C + slot * C, ldr * 4, W(pre + "AdaptiveZeroCondWeights"), C * 4,
                             C * 4, Cc, cudaMemcpyDeviceToDevice, STREAM));
        CK(cudaMemcpyAsync(wr + (size_t)Cc * ldr + (size_t)b * 2 * C + slot * C, W(pre + "AdaptiveZeroCondBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    tc.wNorm = T + ".condNorm~"; tc.wRaw = T + ".condRaw~";
    deviceWeight(tc.wNorm, wn, (size_t)Ca * ldn); deviceWeight(tc.wRaw, wr, (size_t)Ca * ldr);
    if (DIFF_HALF) {
      Wh(tc.wNorm); Wh(tc.wRaw);
      CONCAT_POOL.erase(wn); CONCAT_POOL.erase(wr);
      CK(cudaFreeAsync(wn, STREAM)); CK(cudaFreeAsync(wr, STREAM));
      WF.erase(tc.wNorm); WF.erase(tc.wRaw);
    }
  }
  // the pair logits of every block, from the (fold-constant) pair conditioning
  tc.stride = diffusionBiasStride(n, heads);
  tc.pn16 = nullptr; tc.kept = 0; tc.oneBlock = false;      // (an earlier fold's, in a resident process)
  // (recomputing costs a step time - 2.3 s of a 2096-token fold - so only where every block's biases would
  // not fit with room to spare)
  // a streamed preparation hands the LayerNorm'd pair in f16 (pairCond null): the biases are made from it,
  // every block's now where they fit with room to spare, else a super block at a time in the step
  const bool given = pairCond == nullptr;
  if (given && !(DIFF_HALF && PN16_GIVEN)) { fprintf(stderr, "a streamed preparation needs the f16 path\n"); lfExit(1); }
  if (DIFF_HALF && (given || shortPair(pairs, Cz))) {
    // as many super blocks' biases kept as the card has room for (what an earlier fold's bias and f16-pair buffers
    // hold counted), the rest made in the step - all or nothing it was: at 4,000 tokens the 12.3 GB of every
    // block's biases did not fit, so all six super blocks were remade at every step (diffusion 4.2 s at 3,000
    // tokens, 75.6 s at 4,000)
    const int nSB = (tc.nblocks + perSuper - 1) / perSuper;
    const int heldRows = sh::DLO >= 0 ? sh::DROWS : n;
    const size_t sbBytes = (size_t)perSuper * heads * heldRows * tc.stride * 2, pnBytes = given ? 0 : pairs * Cz * 2;
    size_t held = 0;
    // (what is held counts toward what is needed only for what the need includes: a streamed preparation's pn16 is
    // handed in, not part of the need, and counting it admitted 12.2 GB of biases that did not fit at 6,916 tokens)
    for (auto& [k, v] : SCRATCH) if (!k.compare(0, 5, "dt.bh") || (!given && k == "dt.pn16")) held += v.second;
    auto fits = [&](size_t need) { return lever("diff.biasesHeld", need > held ? need - held : 0); };
    int kept = fits((size_t)tc.nblocks * heads * heldRows * tc.stride * 2) ? nSB : 0;
    if (kept < nSB) while (kept + 1 < nSB && fits((size_t)(kept + 2) * sbBytes + pnBytes)) ++kept;   // kept + the shared set
    bool lazy = kept < nSB;
    // at the card's limit even one super block's set does not fit beside the f16 pair: one block's set, made as the step
    // reaches each block - the f16 pair read four times a super block where it was read once, so only there (AF3's
    // fused shape: 128 channels, 4 blocks of 16 heads)
    tc.oneBlock = lazy && kept == 0 && Cz == 128 && perSuper * heads == 64 && tc.stride % 8 == 0 && !fits(sbBytes + pnBytes);
    if (given || lazy) {
      // the LayerNorm'd pair kept in f16 (half the f32 pair it is made from); with `lazy`, biases for one
      // super block at a time, made as the step reaches it - 24 blocks' biases held were 768 bytes a pair,
      // 3.4 GB at 2096 tokens, the diffusion's largest tensor
      tc.pn16 = given ? PN16_GIVEN : scratch<half>("dt.pn16", pairs * Cz);
      if (!given) {
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / Cz));
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(pairCond + r0 * Cz, tc.pn16 + r0 * Cz, r, Cz,
                                                                          W(T + ".pairInputLayerNormScale"));
        }
      }
      tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
      tc.pairLogits.assign(tc.nblocks, nullptr);
      tc.biasHalf.assign(tc.nblocks, nullptr);
      const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;            // (a sharded pair: this rank's query rows)
      for (int b = 0; b < tc.nblocks; ++b)
        tc.biasHalf[b] = scratch<half>(b / perSuper < kept ? "dt.bh" + std::to_string(b) : "dt.bhL" + std::to_string(tc.oneBlock ? 0 : b % perSuper),
                                       (size_t)heads * std::max(rowsB, 1) * tc.stride);
      tc.n = n; tc.ready = true; tc.kept = kept;
      for (int sb = 0; sb < kept; ++sb) refreshSuperBlockBias(sb, n);    // the kept super blocks' biases now
      if (!lazy) { releaseScratch({ "dt.pn16" }); tc.pn16 = nullptr; }  // every one kept: the f16 pair given back
      return;
    }
  }
  if (given) { fprintf(stderr, "a streamed preparation reached the whole-pair path\n"); lfExit(1); }
  float* pn = scratch<float>("dt.pn", pairs * Cz);
  layerNormSlow(pairCond, pn, pairs, Cz, W(T + ".pairInputLayerNormScale"), nullptr);
  float* flat = scratch<float>("dt.flat", pairs * perSuper * heads);
  // per block: the f32 [h][i][j] logits for the precise path, or (f16 path) only the flash
  // kernel's form - f16, scaled by log2(e), rows padded for attention - which is half the bytes and all the
  // f16 path reads (the f32 set was 6.7 GB at 2088 tokens)
  if (n <= 192) tc.stride = (n + 31) / 32 * 32;
  tc.pairLogits.assign(tc.nblocks, nullptr);
  tc.biasHalf.assign(tc.nblocks, nullptr);
  for (int b = 0; b < tc.nblocks; ++b) {
    if (b % perSuper == 0)
      linear<float, float>(pn, flat, pairs, Cz, perSuper * heads,
                           T + ".superBlocks." + std::to_string(b / perSuper) + ".pairLogitsProjection");
    if (DIFF_HALF) {
      tc.biasHalf[b] = scratch<half>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
      if (perSuper <= 8) {
        if ((b + 1) % perSuper == 0 || b + 1 == tc.nblocks) {
          int sb = b / perSuper;
          SuperBias sp{};
          for (int k = 0; k < perSuper; ++k) sp.p[k] = sb * perSuper + k < tc.nblocks ? tc.biasHalf[sb * perSuper + k] : nullptr;
          const int smem = 32 * (perSuper * heads + 1) * 4;
          static LF_TLS int granted = 0;
          if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
          flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)n), 256, smem, STREAM>>>(flat, sp, perSuper, heads, n, tc.stride, 0);
          for (int k = 0; k < perSuper; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
        }
      } else {
        flatToBiasHalfK<<<blocks((size_t)heads * n * tc.stride), 256, 0, STREAM>>>(flat, tc.biasHalf[b], b % perSuper,
                                                                                perSuper, heads, n, tc.stride);
        addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
      }
    } else {
      tc.pairLogits[b] = scratch<float>("dt.pl" + std::to_string(b), (size_t)heads * pairs);
      atomLogitsLayoutK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(flat, tc.pairLogits[b], b % perSuper, perSuper, 1, heads, n, n);
      if (DIFF_EXTRA_BIAS) addExtraBiasK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(tc.pairLogits[b], DIFF_EXTRA_BIAS, pairs, heads);
    }
  }
  tc.n = n; tc.ready = true;
}

// q and k LayerNormed over each token's whole heads x dimension row, two-pass, scale and offset
// (rf3's kq_norm: after the projection and its bias, before the key_dim scaling); a block per row.
// At Wd 768 in f16 (NW 6), 96 threads (3 warps) read/write 8 halves (uint4, 16 bytes) a lane with float4 __ldg
// scale/offset/qBias, halving the shared-memory reduction from 6 warps to 3 (rosettafold3 diffusion 470.5 -> 457.2 ms on 5CAJ)
template <class T, int NW = 0>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<T, half>) ? 96 : (NW ? NW * 32 : 1024), NW == 6 ? 8 : 1)
kqNormVecK(T* __restrict__ qkvg, const float* __restrict__ qBias, const float* __restrict__ qs,
           const float* __restrict__ qo, const float* __restrict__ ks, const float* __restrict__ ko, int Wd) {
  if constexpr (NW == 6 && std::is_same_v<T, half>) {
    __shared__ float2 red3[3];
    int side = blockIdx.y, tx = threadIdx.x, c = tx * 8;
    half* row = qkvg + ((size_t)blockIdx.x * 4 + side) * 768;
    const float* sc = side ? ks : qs;
    const float* of = side ? ko : qo;
    uint4 x8 = *reinterpret_cast<const uint4*>(row + c);
    float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c)), s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c)), o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    const half2* xh = reinterpret_cast<const half2*>(&x8);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
    if (!side && qBias) {
      float4 qb0 = __ldg(reinterpret_cast<const float4*>(qBias + c)), qb1 = __ldg(reinterpret_cast<const float4*>(qBias + c + 4));
      x0 = __half22float2(__floats2half2_rn(x0.x + qb0.x, x0.y + qb0.y));
      x1 = __half22float2(__floats2half2_rn(x1.x + qb0.z, x1.y + qb0.w));
      x2 = __half22float2(__floats2half2_rn(x2.x + qb1.x, x2.y + qb1.y));
      x3 = __half22float2(__floats2half2_rn(x3.x + qb1.z, x3.y + qb1.w));
    }
    float s = (x0.x + x0.y + x1.x + x1.y) + (x2.x + x2.y + x3.x + x3.y);
    float ss = (x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y) +
               (x2.x * x2.x + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((tx & 31) == 0) red3[tx >> 5] = make_float2(s, ss);
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invW = 1.f / 768.f, m = (r0.x + r1.x + r2.x) * invW;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invW - m * m, 0.f) + 1e-5f);
    uint4 o8; half2* oh = reinterpret_cast<half2*>(&o8);
    oh[0] = __floats2half2_rn((x0.x - m) * inv * s0.x + o0.x, (x0.y - m) * inv * s0.y + o0.y);
    oh[1] = __floats2half2_rn((x1.x - m) * inv * s0.z + o0.z, (x1.y - m) * inv * s0.w + o0.w);
    oh[2] = __floats2half2_rn((x2.x - m) * inv * s1.x + o1.x, (x2.y - m) * inv * s1.y + o1.y);
    oh[3] = __floats2half2_rn((x3.x - m) * inv * s1.z + o1.z, (x3.y - m) * inv * s1.w + o1.w);
    *reinterpret_cast<uint4*>(row + c) = o8;
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  int side = blockIdx.y, tx = threadIdx.x, c = tx * 4, nw = NW ? NW : (int)(blockDim.x >> 5), WW = NW ? NW * 128 : Wd;
  T* row = qkvg + ((size_t)blockIdx.x * 4 + side) * WW;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  float4 x = load4(row + c), s4 = *(const float4*)(sc + c), o4 = *(const float4*)(of + c);
  if (!side && qBias) {
    float4 qb = *(const float4*)(qBias + c);
    x.x = toF(fromF<T>(x.x + qb.x)); x.y = toF(fromF<T>(x.y + qb.y));
    x.z = toF(fromF<T>(x.z + qb.z)); x.w = toF(fromF<T>(x.w + qb.w));
  }
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((tx & 31) == 0) red[tx >> 5] = make_float2(s, ss);
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invW = 1.f / WW, m = ts * invW;
  float inv = rsqrtf(fmaxf(tss * invW - m * m, 0.f) + 1e-5f);
  store4(row + c, (x.x - m) * inv * s4.x + o4.x, (x.y - m) * inv * s4.y + o4.y,
         (x.z - m) * inv * s4.z + o4.z, (x.w - m) * inv * s4.w + o4.w);
}
template <class T>
__global__ void __launch_bounds__(256) kqNormK(T* qkvg, const float* qBias, const float* qs, const float* qo,
                                               const float* ks, const float* ko, int Wd) {
  __shared__ float redM[8], redV[8];
  int side = blockIdx.y, tx = threadIdx.x;
  T* x = qkvg + ((size_t)blockIdx.x * 4 + side) * Wd;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  const float* qb = side ? nullptr : qBias;
  auto blockSum = [&](float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if ((tx & 31) == 0) red[tx >> 5] = v;
    __syncthreads();
    float t = 0; for (int w = 0; w < 8; ++w) t += red[w];
    return t;
  };
  float s = 0;
  for (int c = tx; c < Wd; c += 256) {
    float v = toF(x[c]);
    if (qb) { v = toF(fromF<T>(v + qb[c])); x[c] = fromF<T>(v); }
    s += v;
  }
  float mean = blockSum(s, redM) / Wd, q = 0;
  for (int c = tx; c < Wd; c += 256) { float d = toF(x[c]) - mean; q += d * d; }
  float inv = rsqrtf(blockSum(q, redV) / Wd + 1e-5f);
  for (int c = tx; c < Wd; c += 256) x[c] = fromF<T>((toF(x[c]) - mean) * inv * sc[c] + of[c]);
}
// super block sb's biases from the f16 LayerNorm'd pair, into the buffers its blocks share with every other
// super block's (see TransformerCache::pn16): row chunks of the projection, laid out as the flash kernel reads
inline void refreshSuperBlockBias(int sb, int n) {
  TransformerCache& tc = TCACHE;
  int ps = tc.perSuper, heads = tc.heads, Cz = tc.Cz;
  int ri = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(Cz, ps * heads))));
  std::string w = "diffusion.transformer.superBlocks." + std::to_string(sb) + ".pairLogitsProjection";
  SuperBias sp{};
  if (ps > 8) { fprintf(stderr, "a super block of %d blocks (8 at most)\n", ps); lfExit(1); }
  for (int b = sb * ps; b < (sb + 1) * ps; ++b) sp.p[b % ps] = b < tc.nblocks ? tc.biasHalf[b] : nullptr;
  // (several GPUs on a sharded pair: this rank's query rows, pn16 holding them from 0, each plane rowsB high)
  const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  if (Cz == 128 && ps * heads == 64 && tc.stride % 8 == 0) {   // (AF3's: 128 channels, 4 blocks of 16 heads)
    constexpr int smem = (64 * (128 + 8) + 128 * (64 + 8)) * 2;
    if (rowsB) pairBiasSuperK<128, 64><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                 tc.pn16, Wh(w), sp, heads, n, tc.stride, 0, rowsB);
    for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
    return;
  }
  float* flatc = scratch<float>("dt.flat", (size_t)ri * n * ps * heads);
  for (int i0 = 0; i0 < rowsB; i0 += ri) {
    int r = std::min(ri, rowsB - i0); size_t rows = (size_t)r * n;
    linear<half, float>(tc.pn16 + (size_t)i0 * n * Cz, flatc, rows, Cz, ps * heads, w);
    // (a last super block short of ps blocks: its missing blocks' heads are computed and not stored)
    const int smem = 32 * (ps * heads + 1) * 4;
    static LF_TLS int granted = 0;
    if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
    flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)r), 256, smem, STREAM>>>(flatc, sp, ps, heads, n, tc.stride, i0,
                                                                                               rowsB);
  }
  for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
}
// block b's biases alone (TransformerCache::oneBlock): its 16 heads' columns of the super block's projection
inline void refreshBlockBias(int b, int n) {
  TransformerCache& tc = TCACHE;
  const int ps = tc.perSuper, heads = tc.heads, rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  const std::string w = "diffusion.transformer.superBlocks." + std::to_string(b / ps) + ".pairLogitsProjection";
  SuperBias sp{}; sp.p[0] = tc.biasHalf[b];
  constexpr int smem = (64 * (128 + 8) + 128 * (16 + 8)) * 2;
  if (rowsB) pairBiasSuperK<128, 16><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
               tc.pn16, Wh(w) + (size_t)(b % ps) * heads, sp, heads, n, tc.stride, 0, rowsB, ps * heads);
  addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
}
// several GPUs, the tokens split (one sample): this rank's rows [lo, hi) of k and v (qkvg's columns [Wd, 3Wd)) written into
// every other rank's inbox - PUSHED, as every exchange here (a read of another GPU's memory through a PCIe host bridge ran
// at a thirtieth of a write: sharded.cuh's triangle)
struct PushRows { void* p[mg::MAX_RANKS]; int world, rank, lo, hi; };
inline PushRows pushRows(const mg::Shared& s, int n) {
  PushRows pr{}; pr.world = mg::WORLD; pr.rank = mg::RANK;
  for (int r = 0; r < mg::WORLD; ++r) pr.p[r] = s.peer[r];
  sh::rowsOf(n, mg::RANK, pr.lo, pr.hi); pr.hi = std::min(pr.hi, n);
  return pr;
}
__global__ void pushKvK(PushRows pr, const half* __restrict__ qkvg, int Wd) {
  const int per = 2 * Wd / 8, rows = pr.hi - pr.lo;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (rows <= 0 || t >= (size_t)rows * per * (pr.world - 1)) return;
  const int v = (int)(t % per), row = pr.lo + (int)(t / per % rows), k = 1 + (int)(t / per / rows);
  *(uint4*)((half*)pr.p[(pr.rank + k) % pr.world] + (size_t)row * 2 * Wd + (size_t)v * 8) =
    *(const uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8);
}
// the other ranks' k and v from this rank's inbox ([n][2 Wd]) into its qkvg (columns [Wd, 3Wd)), every row but its own
__global__ void inboxKvK(const half* __restrict__ inbox, half* __restrict__ qkvg, int n, int Wd, int lo, int hi) {
  const int per = 2 * Wd / 8;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)(t / per), v = (int)(t % per);
  if (row >= lo && row < hi) return;
  *(uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8) = *(const uint4*)(inbox + (size_t)row * 2 * Wd + (size_t)v * 8);
}
// ...and this rank's rows of a row-major f32 tensor (`width` floats a row) into every other rank's
__global__ void pushRowsF32K(PushRows pr, const float* __restrict__ x, size_t width) {
  const size_t rowsF = (size_t)(pr.hi - pr.lo) * width;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pr.hi <= pr.lo || t >= rowsF * (pr.world - 1)) return;
  const size_t at = (size_t)pr.lo * width + t % rowsF;
  ((float*)pr.p[(pr.rank + 1 + (int)(t / rowsF)) % pr.world])[at] = x[at];
}
// ...and every other rank's rows of the transformer's output (f32 [n][C]), for the decoder
struct PeerAct { const float* p[mg::MAX_RANKS]; int lo[mg::MAX_RANKS]; int world, rank; };
__global__ void gatherActK(PeerAct pa, float* __restrict__ act, int n, int C) {
  const int per = C / 4;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)((t / per + pa.lo[pa.rank]) % n), v = (int)(t % per);     // (from this rank's own rows)
  int r = 0;
  while (r + 1 < pa.world && row >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  *(float4*)(act + (size_t)row * C + v * 4) = *(const float4*)(pa.p[r] + (size_t)row * C + v * 4);
}
// several GPUs on a sharded pair: the diffusion's tokens split over the ranks (diffusionTransformer, denoiseCore) - one
// sample, the f16 path, and not rf3's block wiring (its transition reads the block's input; the queries alone split there)
inline bool splitTokens() {
  return sh::DLO >= 0 && NS == 1 && DIFF_HALF && mg::WORLD > 1 && !M.flag("diffusion.transformer.noResidual");
}
// the split-token diffusion's shared buffers, made before the preparation sizes what it keeps by the room left (the
// per-block biases it holds took the last of a 10,127-token rank's 40 GB, and the buffers asked for in the first step
// found none)
inline void diffusionSharedBuffers(int n) {
  const std::string Tn = "diffusion.transformer";
  const int C = (int)M.meta(Tn + ".channels"), Wd = (int)M.meta(Tn + ".heads") * (int)M.meta(Tn + ".dimension");
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.qkvg" + std::to_string(k), (padRows16((size_t)n) + 128) * 4 * Wd * sizeof(half));
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(half));
  mg::shared("sh.dt.act", (size_t)n * C * 4);
  mg::shared("sh.dn.upd", (size_t)n * (int)M.meta("batch.dense") * 3 * 4);
}
// DT_PHASE 1: the conditioning's projections alone (gNorm, gRaw - what the step can make on a second stream beside the atom
// encoder, which reads neither); 2: everything after them; 0: both
inline LF_TLS int DT_PHASE = 0;
// DT_FORK: a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3) runs it on the second
// stream beside its attention
inline LF_TLS bool DT_FORK = false;
template <class T>
void diffusionTransformer(float* act, const float* cond, const float* mask, int n) {
  const std::string Tn = "diffusion.transformer";
  TransformerCache& tc = TCACHE;
  int C = (int)M.meta(Tn + ".channels"), Cc = (int)M.meta(Tn + ".condChannels");
  int heads = (int)M.meta(Tn + ".heads"), D = (int)M.meta(Tn + ".dimension"), Wd = heads * D;
  int perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock"), factor = (int)M.meta(Tn + ".transitionFactor");
  size_t pairs = (size_t)n * n;
  int ldn = tc.nblocks * 4 * C, ldr = tc.nblocks * 2 * C;
  size_t rows = (size_t)n * NS;                    // every sample's tokens; the conditioning is shared
  // every block's conditioning, two GEMMs over [x | 1] (the biases are the weights' last row)
  int Ca = (Cc + 1 + 7) / 8 * 8;
  // several GPUs on a sharded pair, one sample: the TOKENS split - each rank runs every per-token step (the adaptive
  // norms, the projections, the transitions, the conditioning's GEMMs) on its own rows [lo, lo + held) and its query
  // rows of the attention, gathering only every other rank's k and v a block; the output's rows gathered at the end.
  // (Before: only the attention's queries split, and the per-token GEMMs - as much time again - ran whole on every
  // rank: the transformer 1.6x faster on eight.) lo is a multiple of 16; the GEMMs take the padded share.
  const bool tok = std::is_same_v<T, half> && splitTokens();
  int tlo = 0, thi = n; if (tok) sh::rowsOf(n, mg::RANK, tlo, thi);
  const int held = tok ? sh::DROWS : n;              // this rank's real rows
  auto at = [&](auto* p, size_t ld) { return tok ? p + (size_t)tlo * ld : p; };
  T* gNorm = scratch<T>("dt.gNorm", (size_t)n * ldn);
  T* gRaw = scratch<T>("dt.gRaw", (size_t)n * ldr);
  if (held && DT_PHASE != 2) {
    T* cn = scratch<T>("dt.cn", (size_t)n * Ca);
    T* condT = scratch<T>("dt.condT", (size_t)n * Ca);
    layerNormPlainOnesK<T><<<(unsigned)((held + 7) / 8), 256, 0, STREAM>>>(at(cond, Cc), at(cn, Ca), at(condT, Ca), held, Cc, Ca);
    // (a Hopper card's FP8 forms: the step's two conditioning products - every block's adaptive-LayerNorm scale, shift and gates
    // from the tokens' conditioning, 384 -> 73,728 and 36,864 columns - as e4m3 GEMMs: both inputs converted by one kernel at x4,
    // the weights e4m3. cuBLASLt is 33.4 -> 24.1 and 16.7 -> 12.2 us a call at 256 tokens, 54.8 -> 39.3 and 29.2 -> 21.9 at 512.
    // Emulated at x2 and x8: 5CAJ 0.03 A from the fold beside it; x32 clips and loses 8 pLDDT)
    bool cond8 = false;
    if constexpr (std::is_same_v<T, half>) {
      // (OFF unless AF3_COND8=1: AlphaFold 3 itself is 0.03-0.04 A from its fold with it and its gate cases hold, but the
      // family's do not all - boltz2-5caj-template 0.285 -> 0.370 A, three 6mrr cases 0.05-0.12 A - for 1-2% of the diffusion)
      // (an RTX Blackwell card, AlphaFold 3 ITSELF: on - one product of the two, below. There the two products are 9% of the diffusion in f16 - 72 us each at
      // 384 tokens - and AlphaFold 3 does not move with them e4m3: 5CAJ with its alignment 0.034-0.043 A from the exact fold
      // over six seeds where it was 0.024-0.038, its kitchen-sink case pLDDT 80.9 / 81.2 / 77.4 over eight seeds (as shipped /
      // with them / exact). Protenix-2, Boltz-2 and Chai-1 move 0.1-0.7 A, and five other dialects' 6mrr cases cross their
      // tolerance, so only the model with no dialect flag but translateConformers - a bundle that gains one falls back to f16.)
      static int af3Own = -1;
      static const bool ownHook = (FORGET_HOOKS.push_back([] { af3Own = -1; }), true);
      (void)ownHook;
      if (af3Own < 0) {
        af3Own = 1;
        for (auto& kv : M.index)
          if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0 && kv.first != "trunk.dialect.translateConformers") { af3Own = 0; break; }
      }
      static const int c8env = getenv("AF3_COND8") ? atoi(getenv("AF3_COND8")) : -1;
      static const bool blackwell8 = fp8Tensor() && ccMajor() == 12;
      // (...and on a Hopper card, AlphaFold 3 itself, the same way - and, since the RTX PRO 6000 agent's retraction below, the
      // same HALF: the gates' product alone)
      const bool on = c8env >= 0 ? c8env != 0 && (fp8TriHopper() || blackwell8) : (blackwell8 || fp8TriHopper()) && af3Own == 1;
      // 🔴 ...and by default only the SECOND product (the gates' and biases', wRaw: bit 2), the scale-and-shift product (wNorm:
      // bit 1) staying f16. With wNorm e4m3, AlphaFold 3's kitchen-sink case kept its pLDDT and its CA trace and lost LIGAND
      // BOND GEOMETRY: mean deviation over eight seeds 0.0478 A in f16, 0.0532 with both products e4m3 (worse on 6 of 8),
      // 0.0539 with wNorm alone, 0.0476 with wRaw alone (the exact path: 0.0469). A pLDDT and a CA RMSD do not see it - bonds.py
      // does. AF3_COND8=1 is both products, as it was (and all a Hopper card is offered); =2 this form; =0 neither.
      const int part = c8env == 1 ? 3 : 2;
      if (on && !tok && held >= 64 && (Ca & 7) == 0) {
        const int Kp = (Ca + 31) / 32 * 32;
        static std::map<const half*, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
        static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
        (void)hook;
        auto pack = [&](const std::string& wn, int N) -> std::pair<uint8_t*, float>& {
          const half* w = Wh(wn);
          auto& w8 = packed8[w];
          if (!w8.first) {                                 // [N (n)][Ca (k)] e4m3 at a power of two
            const half* km = ptc::kMajor(w, Ca, N);
            const size_t e = (size_t)N * Ca, ep = (size_t)N * Kp;
            const float mx = tri90::absMaxH(km, e);
            w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = tri90_wpool8(ep);
            condW8K<<<blocks(ep), 256, 0, STREAM>>>(km, w8.first, w8.second, (size_t)N, Ca, Kp);
          }
          return w8;
        };
        auto& wn8 = pack(tc.wNorm, ldn); auto& wr8 = pack(tc.wRaw, ldr);
        const size_t ne = (size_t)held * Kp;
        uint8_t* c8 = scratch<uint8_t>("dt.cond8", 2 * ne);
        // (the operands' scale from their own range, measured at the model's first eager step with a factor of four to spare:
        // AlphaFold 3's conditioning fits x4, Boltz-2's does not - at a fixed x4 its 6mrr lost 3.7 pLDDT)
        static std::map<const half*, float> scales;
        static const bool hook2 = (FORGET_HOOKS.push_back([] { scales.clear(); }), true);
        (void)hook2;
        float& sc = scales[Wh(tc.wNorm)];
        if (sc == 0.f) {
          cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
          CK(cudaStreamIsCapturing(STREAM, &cap));
          if (cap == cudaStreamCaptureStatusNone) {
            const float mx = std::max(tri90::absMaxH(ADA_RAW ? condT : cn, (size_t)held * Ca), tri90::absMaxH(condT, (size_t)held * Ca));
            sc = mx > 0 ? exp2f(floorf(log2f(112.f / mx))) : 1.f;
          }
        }
        if (sc > 0.f) {
        condE8K<<<blocks(ne / 8), 256, 0, STREAM>>>(ADA_RAW ? condT : cn, condT, c8, c8 + ne, (size_t)held, Ca, Kp, sc);
        if (part & 1) fp8GemmTN(ldn, (int)held, Kp, 1.f / (sc * wn8.second), wn8.first, Kp, 0, c8, Kp, 0, gNorm, ldn, 0, 1, CUDA_R_16F);
        else linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);
        if (part & 2) fp8GemmTN(ldr, (int)held, Kp, 1.f / (sc * wr8.second), wr8.first, Kp, 0, c8 + ne, Kp, 0, gRaw, ldr, 0, 1, CUDA_R_16F);
        else linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
        }
        cond8 = sc > 0.f;
      }
    }
    if (!cond8) {
    linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);      // (chai: the raw conditioning)
    linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
    }
  }
  if (DT_PHASE == 1) return;
  // the key mask once per sample (the flash kernel reads it per row of its batch)
  const float* maskRows = mask;
  if (NS > 1) {
    float* mr = scratch<float>("dt.maskRows", rows);
    for (int k = 0; k < NS; ++k) CK(cudaMemcpyAsync(mr + (size_t)k * n, mask, n * 4, cudaMemcpyDeviceToDevice, STREAM));
    maskRows = mr;
  }
  size_t prows = std::is_same_v<T, half> ? padRows16(rows) : rows;   // the fast path's GEMM rows
  const size_t grows = tok ? (size_t)(thi - tlo) : prows;              // ...this rank's
  const int krows = tok ? held : (int)rows;                            // the row-wise kernels' rows
  T* x = scratch<T>("dt.x", prows * C);
  // (split tokens: two shared qkvg buffers, block b's in b % 2 - a peer still reading block b's k and v when this rank
  // writes block b + 1's touches the other, and block b + 2's waits behind block b + 1's fence)
  mg::Shared* qS[2] = { nullptr, nullptr };
  if (tok) for (int k = 0; k < 2; ++k) qS[k] = &mg::shared("sh.dt.qkvg" + std::to_string(k), (prows + 128) * 4 * Wd * sizeof(T));
  // (and two inboxes, [n][2 Wd] k and v, that only the other ranks' pushes write and this rank's copy after the fence
  // reads: pushed straight into the peers' qkvg the k and v came out differently run to run - the fold 0.2-0.33 A apart)
  mg::Shared* kvS[2] = {};
  if (tok) for (int k = 0; k < 2; ++k) kvS[k] = &mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(T));
  T* qkvg = tok ? (T*)qS[0]->local : scratch<T>("dt.qkvg", (prows + 128) * 4 * Wd);
  // (the precise path's alone: the f16 path's flash kernel holds no [heads, n, n] logits)
  float* logits = std::is_same_v<T, half> ? nullptr : scratch<float>("dt.logits", (size_t)heads * pairs);
  T* P = std::is_same_v<T, half> ? nullptr : scratch<T>("dt.P", (size_t)heads * pairs);
  // (several GPUs on a sharded pair: o shared, each rank's query rows all-gathered - sized for ten samples, the batch's most)
  const bool shardedQ = sh::DLO >= 0;
  // Nine 152-row tiles by twelve 64-channel tiles occupy 108 of 114 SMs in one wave.
  const bool wave152 = std::is_same_v<T, half> && !tok && !shardedQ && !ADA_RAW && NS == 5 &&
                       C == 768 && grows > 8 * 152 && grows <= 9 * 152 &&
                       dgemm90::stageMask() && tri90::smCount() == 114;
  // At 5 x 244..268 tokens the 3072-channel projection takes
  // 16 x 7 CTAs, one wave. Below 1280 padded rows the half path
  // did not cover the extra QKV work in either timing order at 244.
  static const bool handQkv = !getenv("AF3_DIFF_QKV") || atoi(getenv("AF3_DIFF_QKV"));
  const bool chain = wave152 && grows <= 7 * 192 && Wd == 768 && (dgemm90::stageMask() & 4) &&
                     handQkv && hopperKernels() && (grows >= 1280 || fp8TriHopper()) &&
                     !M.flag(Tn + ".noResidual");
  // W @ X^T fills one wave in the overlap window. Only half also
  // benefits from a second wave, where the up projection is compute bound.
  const bool ctHalf = chain || (!tok && !shardedQ && !ADA_RAW && NS == 5 && C == 768 &&
                               grows > 13 * 192 && grows <= 14 * 192 && tri90::smCount() == 114);
  if (shardedQ && (NS > 10 || !std::is_same_v<T, half>)) { fprintf(stderr, "a sharded pair's token attention: the f16 path, ten samples at most\n"); lfExit(1); }
  mg::Shared* oS = shardedQ && !tok ? &mg::shared("sh.dt.o", (std::is_same_v<T, half> ? padRows16((size_t)n * 10) : (size_t)n * 10) * Wd * sizeof(T)) : nullptr;
  T* o = oS ? (T*)oS->local : scratch<T>("dt.o", prows * Wd);
  T* att = scratch<T>("dt.att", prows * C);
  // rf3's block wiring: the transition reads the block's INPUT (both still add to act)
  bool noResidual = M.flag(Tn + ".noResidual");
  T* tn = noResidual ? scratch<T>("dt.tn", prows * C) : x;
  int I = C * factor;
  bool anyUp = hasW(Tn + ".superBlocks.0.blocks.0.ffwAToB");
  // The half output and down projections use 6 x 19 CTAs at 390
  // and 8 x 14 at 522. The latter grid also fits FP8.
  const bool wave104 = grows > 18 * 104 && grows <= 19 * 104;
  const bool directRows = grows > 2592 && grows <= 14 * 192;
  // Sixteen channel tiles per row. Only use the measured, nearly
  // full 2-, 3- and 5-wave grids on the 114-SM H100.
  const int qkvRows = (int)((grows + 191) / 192);
  const bool tokenQkv = NS == 5 && C == 768 && Wd == 768 && !tok && !shardedQ &&
                        !ADA_RAW && !noResidual && !anyUp && handQkv &&
                        (dgemm90::stageMask() & 4) && hopperKernels() && tri90::smCount() == 114;
  // Sixteen channel tiles per row. Seven 144-row tiles fill 112
  // blocks. Keep the existing one-wave and 192x192 schedules.
  const int rows144 = (int)((grows + 143) / 144);
  const bool transposeQkv = tokenQkv && tin90::af3 && std::is_same_v<T, half> && I == 1536 &&
      (rows144 == 14 || rows144 == 21 || rows144 == 35 || rows144 == 42 || rows144 == 49) &&
      !getenv("AF3_DISABLE_QKV144");
  const bool persistentQkv = tokenQkv && (qkvRows == 14 || qkvRows == 21 || qkvRows == 34);
  // NEON X97. At 114 SMs, twelve 256-column tiles per row of 128
  // positions fill four, five or nine waves before the next tile cliff.
  // Leave the 21-row persistent plan and both 192-row bands alone.
  static const bool allowTwo = !getenv("AF3_QKV_128X256") || atoi(getenv("AF3_QKV_128X256"));
  const bool twoQkv = tokenQkv && tin90::af3 && std::is_same_v<T, half> && allowTwo &&
      ((grows > 21 * 192 && grows <= 38 * 128) ||
       (grows > 28 * 192 && grows <= 47 * 128) ||
       (grows > 78 * 128 && grows <= 85 * 128));
  // Twelve columns per tile row. Stay near three or four full waves.
  const bool wideQkv = tokenQkv && tin90::af3 && std::is_same_v<T, half> &&
                       ((grows >= 4896 && grows <= 5376) || (grows >= 6784 && grows <= 7168));
  // 19 row tiles times six column tiles fill the 114 SMs.
  const bool wave160 = fillsWave160(grows);
  const bool wideChain = (wave104 || wave160 || directRows) && std::is_same_v<T, half> && NS == 5 &&
                         C == 768 && Wd == 768 && I == 1536 && !tok && !shardedQ &&
                         !ADA_RAW && !noResidual && !anyUp && !fp8TriHopper() &&
                         (dgemm90::stageMask() & 10) == 10 && tri90::smCount() == 114;
  // NEON 1e9eed7a. Fill 108, 112 or 111–114 blocks.
  const int waveTile = grows > 17 * 112 && grows <= 18 * 112 ? 112 :
                       grows > 27 * 144 && grows <= 28 * 144 ? 144 :
                       grows > 36 * 136 && grows <= 38 * 136 ? 136 : 0;
  const bool fullWave = waveTile && !wave104 && std::is_same_v<T, half> && NS == 5 &&
                        C == 768 && Wd == 768 && I == 1536 && !tok && !shardedQ &&
                        !ADA_RAW && !noResidual && !anyUp && !fp8TriHopper() &&
                        (dgemm90::stageMask() & 10) == 10 && tri90::smCount() == 114 &&
                        !getenv("AF3_DISABLE_FULL_WAVE");
  // For 34 row tiles, cuBLAS selects a faster half kernel when the
  // padded height is 16 modulo 32. Keep that plan at those heights.
  const bool longDirect = persistentQkv && qkvRows == 34 && I == 1536 &&
                          std::is_same_v<T, half> && (grows % 32 == 0 || fp8TriHopper());
  // NEON X117. Nine 112-row tiles by twelve channel groups, or
  // eighteen by six, leave only six idle SMs on H100 PCIe.
  const bool tile112 = NS == 5 && ((grows > 896 && grows <= 1008) ||
                                  (grows > 1824 && grows <= 2016)) &&
                       tri90::smCount() == 114 && !getenv("AF3_DISABLE_FP8_112");
  const bool direct8 = persistentQkv && directRows && I == 1536 && fp8TriHopper();
  // A server can alternate between ordinary and direct-store grids.
  // Cache each weight by its layout as well as its source address.
  auto projection8 = [&](const half* w, int k, bool direct) {
    static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> packed[2];
    static const bool hook = (FORGET_HOOKS.push_back([] { packed[0].clear(); packed[1].clear(); }), true);
    (void)hook;
    auto& w8 = packed[direct][w];
    if (!w8.first) {
      const half* km = direct ? ptc::kMajor<true>(w, k, C) : ptc::kMajor(w, k, C);
      const size_t e = (size_t)k * C;
      const float mx = tri90::absMaxH(km, e);
      w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
      w8.first = tri90_wpool8(e);
      tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
    }
    return w8;
  };
  // Seven 144-row tiles fill 112 CTAs on short monomers.
  // Leave complexes on the original path to preserve interface confidence.
  const bool shortMono = fl90::approx && tokenQkv &&
      std::is_same_v<T, half> && I == 1536 && rows144 == 7 && krows == 5 * n &&
      ldr % 8 == 0 && ldn % 8 == 0 &&
      (!fp8TriHopper() || (!getenv("AF3_DISABLE_MIX144") && !getenv("AF3_DISABLE_SHORT_SCALED") &&
       !getenv("AF3_DISABLE_SCALED_QKV"))) &&
      M.has("batch.asymId") && M.len("batch.asymId") == n && [n] {
        const int* ids = M.i("batch.asymId");
        return std::all_of(ids + 1, ids + n, [ids](int id) { return id == ids[0]; });
      }();
  // Keep the 16-bit projections when using compact residuals without FP8.
  // The first block still uses the original projection.
  const bool shortCompact = shortMono && n >= 193 && n <= 201 && !getenv("AF3_DISABLE_SHORT_COMPACT") &&
      (fp8TriHopper() || !getenv("AF3_DISABLE_SHORT_16")) && !getenv("AF3_DISABLE_BF16_RESIDUAL") && !getenv("AF3_DISABLE_MIX_WIDE");
  const bool shortScaled = shortMono && fp8TriHopper() && fl90::obScale32 && !shortCompact;
  const bool useHybrid = !shortScaled && AF3_HYBRID_QKV && std::is_same_v<T, half> && fp8TriHopper() &&
                         (chain || (persistentQkv && qkvRows == 14)) && !noResidual &&
                         ldr % 4 == 0 && ldn % 4 == 0;
  uint8_t* hx = useHybrid ? scratch<uint8_t>("dt.hx", prows * C) : nullptr;
  float* hs = useHybrid ? scratch<float>("dt.hs", prows) : nullptr;
  if (useHybrid) {
    zeroOnce(hx, prows * C);
    zeroOnce(hs, prows * sizeof(float));
  }
  // At 1008 padded rows the short projections benefit from overlapping
  // the preceding normalization and the following attention together.
  const bool extraOverlap = tin90::af3 && std::is_same_v<T, half> && NS == 5 &&
      C == 768 && Wd == 768 && I == 1536 && !tok && !shardedQ && !ADA_RAW && !noResidual &&
      !anyUp && tri90::smCount() == 114 && hopperKernels() && grows == 1008;
  // Use the FP32-accumulating, direct-store projection only on grids
  // with matching arithmetic. Keep the 192x256 half accumulator path.
  const bool twoWaves = grows >= 2000 && grows <= 2016;
  const bool streamUp = tokenQkv && tin90::af3 && std::is_same_v<T, half> && I == 1536 &&
      (twoWaves || (grows > 31 * 192 && grows <= 32 * 192) ||
       (!fp8TriHopper() && grows == 1008) || (fp8TriHopper() && wideQkv));
  // Reduce the maximum work per SM by 1/9 when both shapes take the same number of waves.
  const bool twoUp = streamUp && grows > 1536 &&
      (12 * ((grows + 127) / 128) + 113) / 114 <= (16 * qkvRows + 113) / 114;
  // 21 row tiles times 16 column tiles fill three waves of 112 blocks.
  // Fetch the first weight panel while the input normalization finishes.
  const bool earlyQkv = persistentQkv && qkvRows == 21 && tin90::af3 &&
      std::is_same_v<T, half> && I == 1536 && !getenv("AF3_DISABLE_EARLY_QKV");
  diffpdl::Scope overlap(transposeQkv || earlyQkv || chain || wideChain || useHybrid ||
                         extraOverlap || (streamUp && twoWaves));
  // Decide once per transformer. The first block's input norm and
  // final output use FP32. Every intervening residual has one layout.
#ifdef LF_AF3_RING
  const bool compact = fl90::approx && tin90::af3 && std::is_same_v<T, half> &&
      NS == 5 && C == 768 && (n >= 384 || shortCompact) && n <= 1400 && krows == 5 * n &&
      !tok && !shardedQ && !noResidual && !ADA_RAW && !useHybrid && !anyUp &&
      ldr % 4 == 0 && ldn % 4 == 0 && hopperKernels() && tri90::smCount() == 114 &&
      !getenv("AF3_DISABLE_BF16_RESIDUAL");
#else
  constexpr bool compact = false;
#endif
  auto* residual = compact ? scratch<__nv_bfloat16>("dt.residual", (size_t)krows * C) : nullptr;
  // At 28 row tiles the half projection uses its 192-row schedule.
  // The mixed grid fills four waves of 112 blocks with 144 rows.
  const bool mix28 = rows144 == 28 && I == 1536 && !getenv("AF3_DISABLE_QKV144") &&
      !getenv("AF3_DISABLE_MIX28");
  const bool mixQkv = shortScaled || (compact && fp8TriHopper() && tokenQkv &&
      (shortCompact || ((transposeQkv || mix28) && rows144 >= 14)) && !getenv("AF3_DISABLE_MIX144"));
  const bool mixWide = mixQkv && ldr % 8 == 0 && ldn % 8 == 0 && !getenv("AF3_DISABLE_MIX_WIDE");
  const bool scaledQkv = shortScaled || (mixWide && !getenv("AF3_DISABLE_SCALED_QKV"));
  // The compact --approx path has a signed activation
  // writer. The shorter monomer path still produces E4M3.
  const bool intQkv = scaledQkv && !shortScaled && !getenv("AF3_DISABLE_INT8_QKV");
  float* mixScale = scaledQkv ? scratch<float>("dt.mixScale", prows) : nullptr;
  if (scaledQkv) zeroOnce(mixScale, prows * sizeof(float));
  uint8_t* mixInput = mixQkv ? scratch<uint8_t>("dt.mixInput", prows * C) : nullptr;
  if (mixQkv) zeroOnce(mixInput, prows * C);
  const bool wideNorm = compact && n <= 640 && ldr % 8 == 0 && ldn % 8 == 0 &&
      !getenv("AF3_DISABLE_NORM8");
  const bool fiveNorm = wideNorm && wideChain && wave160 && !getenv("AF3_DISABLE_NORM5");
  // On the 114-SM H100 PCIe, each selected grid fits one wave.
  // Mask bits select output (1) and down (2) independently.
  static const int waveMask = getenv("AF3_WAVE8_MASK") ? atoi(getenv("AF3_WAVE8_MASK")) : 3;
  // Projection layout is independent of the upstream QKV schedule.
  // Above 28 square stripes, cover the first 256 rows with wider tiles.
  const bool mixedTail = grows > 28 * 192 && grows <= 5440;
  const int wave8 = (compact && fp8TriHopper() && tokenQkv && I == 1536 &&
      ((grows >= 1920 && grows <= 19 * 112) || rows144 == 21 || rows144 == 28 ||
       rows144 == 35 || mixedTail || rows144 == 42 || rows144 == 49))
      ? (waveMask & dgemm90::stageMask()) : 0;
  auto launchCompact = [&](auto keep, const T* y, const T* gate, const T* scale, T* out, bool first, float e8) {
    if constexpr (std::is_same_v<T, half>) {
      constexpr bool retain = decltype(keep)::value;
      using State = CompactTokenState<retain>;
      if constexpr (retain) {
        if (!first && e8 == 16.f && n >= 576 && ldr % 8 == 0 && ldn % 8 == 0 && !getenv("AF3_DISABLE_NORM3")) {
          diffpdl::launch(diffpdl::Norm, compactNorm3K, dim3(2, n), 96, 0,
                          dtRows, residual, y, gate, ldr, scale, ldn, out, n);
          return;
        }
      }
      if (wideNorm && !first) {
        if (fiveNorm && !(e8 > 0.f)) {
          diffpdl::launch(diffpdl::Norm, compactNorm8K<false, true, retain>, dim3(n), 160, 0,
                          dtRows, residual, y, gate, ldr, scale, ldn, out, n, e8);
          return;
        }
        auto kernel = e8 > 0.f ? compactNorm8K<true, false, retain> : compactNorm8K<false, false, retain>;
        diffpdl::launch(diffpdl::Norm, kernel, dim3(5, n), 96, 0,
                        dtRows, residual, y, gate, ldr, scale, ldn, out, n, e8);
        return;
      }
      auto kernel = e8 > 0.f ? gatedAddAdaLnSamplesK<false, false, true, true, float, false, State> :
                              gatedAddAdaLnSamplesK<false, false, false, true, float, false, State>;
      diffpdl::launch(diffpdl::Norm, kernel, dim3(5, n), 96, 0,
                      dtRows, State{first ? act : nullptr, residual}, y, gate, ldr, scale, scale + C,
                      ldn, out, n, nullptr, nullptr, nullptr, nullptr, nullptr, e8);
    }
  };
  auto compactNorm = [&](const T* y, const T* gate, const T* scale, T* out, bool first, float e8) {
    static const bool retain = !getenv("AF3_DISABLE_COMPACT_L2");
    if (retain) launchCompact(std::true_type{}, y, gate, scale, out, first, e8);
    else launchCompact(std::false_type{}, y, gate, scale, out, first, e8);
  };
  T* wide = scratch<T>("dt.wide", prows * (anyUp ? 3 : 2) * I);
  T* gated = scratch<T>("dt.gated", prows * I);
  T* proj = scratch<T>("dt.proj", prows * C);
  zeroOnce(x, prows * C * sizeof(T)); zeroOnce(o, prows * Wd * sizeof(T));
  if (noResidual) zeroOnce(tn, prows * C * sizeof(T));
  zeroOnce(gated, prows * I * sizeof(T));
  if (tok) for (int k = 0; k < 2; ++k) zeroOnce(qS[k]->local, (prows + 128) * 4 * Wd * sizeof(T));

  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  uint8_t* o8 = nullptr;       // (the attention's output e4m3, where the FP8 output projection takes it)
  for (int b = 0; b < tc.nblocks; ++b) {
    std::string B = Tn + ".superBlocks." + std::to_string(b / perSuper) + ".blocks." + std::to_string(b % perSuper);
    const T* g = gNorm + (size_t)b * 4 * C; const T* z = gRaw + (size_t)b * 2 * C;
    // the previous block's transition residual, fused with this block's first adaptive LN
    const T* zPrevAtt = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C : nullptr;
    const T* zPrev = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C + C : nullptr;
    if (tok) qkvg = (T*)qS[b % 2]->local;
    // (a block whose transition reads the block's INPUT - Chai-1, RoseTTAFold 3 - on a Hopper card: that second output written
    // e4m3 at x16 for upSwiglu90K, the fused FP8 widening + SwiGLU. AF3_NR8=0 for the f16 path)
    bool nr8 = false; uint8_t* nrTn8 = nullptr;
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8TriHopper() && !(getenv("AF3_NR8") && !atoi(getenv("AF3_NR8"))) && !(getenv("AF3_UP8") && !atoi(getenv("AF3_UP8")))
                             && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8"))) && !(getenv("AF3_UPSW90") && !atoi(getenv("AF3_UPSW90")));
      nr8 = on && noResidual && !tok && C == 768 && I == 1536 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0
            && !hasW(B + ".ffwAToB") && upsw90::use((int)krows, C, I);
      if (nr8) { nrTn8 = scratch<uint8_t>("dt.tn8", prows * C); zeroOnce(nrTn8, prows * C); }
    }
    const bool hybrid = useHybrid && b > 0;
    if (krows) {
      if (hybrid || (shortScaled && b > 0)) {
        if constexpr (std::is_same_v<T, half>) {
          // Share the hybrid writer while keeping the FP32 residual state.
          VGOutput rows = shortScaled ? VGOutput{mixInput, mixScale} : VGOutput{hx, hs};
          auto kernel = gatedAddAdaLnSamplesK<false, false, false, true, VGOutput>;
          diffpdl::launch(diffpdl::Norm, kernel, dim3(5, n), 96, 0,
                          dtRows, at(act, C), at(proj, C), at(zPrev, ldr), ldr, at(g, ldn), at(g + C, ldn), ldn,
                          at(x, C), n, nullptr, nullptr, nullptr, nullptr, nullptr, rows);
          ef2sat::e8Sat("QKV VG rows", rows.bytes, (size_t)krows * C);
        }
      } else if (noResidual) {
        if (nr8) ADALN_E8B = 16.f;
        gatedAddAdaLn<T>(at(act, C), b > 0 ? at(att, C) : nullptr, zPrevAtt ? at(zPrevAtt, ldr) : nullptr, ldr,
                         at(g, ldn), at(g + C, ldn), ldn, at(x, C), krows, C, n, false,
                         at(g + 2 * C, ldn), at(g + 3 * C, ldn), nr8 ? reinterpret_cast<T*>(nrTn8) : at(tn, C),
                         b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr);
        ADALN_E8B = 0.f;
      } else if (mixQkv && b > 0) {
        if constexpr (std::is_same_v<T, half>) {
          if (scaledQkv) {
            auto norm = intQkv ? compactNorm8K<false, false, true, false, true, true> : compactNorm8K<false, false, true, false, true>;
            diffpdl::launch(diffpdl::Norm, norm, dim3(5, n), 96, 0,
                            dtRows, residual, proj, zPrev, ldr, g, ldn, x, n, VGOutput{mixInput, mixScale});
          } else if (mixWide) {
            diffpdl::launch(diffpdl::Norm, compactNorm8K<false, false, true, true>, dim3(5, n), 96, 0,
                            dtRows, residual, proj, zPrev, ldr, g, ldn, x, n, FixedVGOutput{mixInput});
          } else {
            using State = CompactTokenState<true>;
            auto kernel = gatedAddAdaLnSamplesK<false, false, false, true, FixedVGOutput, false, State>;
            diffpdl::launch(diffpdl::Norm, kernel, dim3(5, n), 96, 0,
                            dtRows, State{nullptr, residual}, proj, zPrev, ldr, g, g + C, ldn, x, n,
                            nullptr, nullptr, nullptr, nullptr, nullptr, FixedVGOutput{mixInput});
          }
          ef2sat::e8Sat("Mixed VG input", mixInput, (size_t)krows * C);
        }
      } else if (compact && b > 0) compactNorm(proj, zPrev, g, x, false, 0.f);
      else
        gatedAddAdaLn<T>(at(act, C), b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr, ldr,
                         at(g, ldn), at(g + C, ldn), ldn, at(x, C), krows, C, n);
    }
    const bool bfork = DT_FORK && noResidual && !tok && krows && grows;
    if (bfork) CK(cudaEventRecord(sideStream().ev[2], STREAM));
    bool kqNorm = hasW(B + ".queryLayerNormScale");
    uint8_t *vt = nullptr, *vtQK = nullptr;
    bool useO8 = false, qkvOnly = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool o8on = fp8TriHopper() && !(getenv("AF3_OUT8") && !atoi(getenv("AF3_OUT8")));
      const bool tokenAttention = !tok && !shardedQ && MASK_ALL_ONES && D == 48 && tc.stride % 8 == 0 && !FLASH_QHI && tk90::use(n, NS) && krows >= 64;
      useO8 = o8on && tokenAttention;
      // Chai-1's loader synthesizes a zero gatingQuery. Keep sigmoid(0) in tok90
      // and project just the three live matrices into contiguous rows.
      qkvOnly = tokenAttention && ADA_RAW && !kqNorm && grows > 1024 && tri90::smCount() == 114;
    }
    if (qkvOnly) {
      auto wq = concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                {B + ".vProjection", Wd, false}});
      linear<T, T>(x, qkvg, grows, C, 3 * Wd, wq);
    } else {
      std::string wq = qkvgWeight(B, C, Wd, false);
      if (grows) {
        bool qDone = false;
        if constexpr (std::is_same_v<T, half>) {
          if (hybrid) {
            static LF_TLS std::map<const half*, std::pair<uint8_t*, float*>> cache;
            static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
            (void)hook;
            const half* km = ptc::kMajor(Wh(wq), C, 4 * Wd);
            auto& w8 = cache[km];
            if (!w8.first) {
              w8.first = tri90_wpool8(1536 * 768);
              w8.second = wpool<float>(1536);
              dgemm90::packColW8K<<<384, 128, 0, STREAM>>>(km + 1536 * 768, w8.first, w8.second, 1536, 768);
              ef2sat::e8Sat("QKV VG weights", w8.first, 1536 * 768);
            }
            dgemm90::launchQkvHybrid(at(x, C), km, hx, w8.first, hs, w8.second, at(qkvg, 4 * Wd), (int)grows);
            qDone = true;
          } else if (mixQkv && b > 0) {
            static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> packed;
            static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
            (void)hook;
            const half* km = ptc::kMajor(Wh(wq), C, 4 * Wd);
            // The mixed projection supplies eight aligned positions per
            // accumulator group. Select transposed V only when sample boundaries align.
            if (useO8 && heads == 16 && n % 8 == 0 &&
                tk90::linearPV && !getenv("AF3_DISABLE_TOK_VT")) {
              const size_t bytes = NS * heads * ((n + 63) / 64) * 3072;
              vt = scratch<uint8_t>("dt.vt8", bytes);
              // Pool addresses can be reused between folds. Padded keys
              // must be finite even when their attention weight is zero.
              static LF_TLS uint64_t generation = 0;
              static LF_TLS uint8_t* previous = nullptr;
              static LF_TLS int tokens = 0;
              if (generation != SCRATCH_RELEASES || previous != vt || tokens != n) {
                CK(cudaMemsetAsync(vt, 0, bytes, STREAM));
                generation = SCRATCH_RELEASES;
                previous = vt;
                tokens = n;
              }
            }
            if (scaledQkv) {
              // Resident workers can alternate long and short inputs.
              // Keep the two weight encodings distinct across folds.
              static LF_TLS std::map<std::pair<const half*, bool>, std::pair<uint8_t*, float*>> scaled;
              static const bool registered = (FORGET_HOOKS.push_back([] { scaled.clear(); }), true);
              (void)registered;
              auto& w8 = scaled[{km, intQkv}];
              if (!w8.first) {
                w8.first = tri90_wpool8(3072 * 768);
                w8.second = wpool<float>(3072);
                if (intQkv) dgemm90::packColW8K<true><<<768, 128, 0, STREAM>>>(km, w8.first, w8.second, 3072, 768);
                else dgemm90::packColW8K<<<768, 128, 0, STREAM>>>(km, w8.first, w8.second, 3072, 768);
                if (!intQkv) ef2sat::e8Sat("QKVG weights", w8.first, 3072 * 768);
              }
              if (intQkv && vt) {
                // Keep AF3 Q and K in half precision. OpenBind-0 blocks 6–8
                // are sensitive to rounding the stored Q and K.
                static const bool packed = !getenv("AF3_DISABLE_VT_QK8") && !getenv("AF3_DISABLE_VT_WIDE");
                static const bool longQK = !getenv("AF3_DISABLE_VT_LONG_QK8");
                if (!shortCompact && fl90::obScale32 && packed && !kqNorm && !qkvOnly && (n <= 21 * 64 || longQK) && (b < 6 || b > 8))
                  vtQK = scratch<uint8_t>("dt.vtQK", grows * 2048);
                dgemm90::launchScaledQkv144<true, true>(mixInput, w8.first, mixScale, w8.second, qkvg,
                    (int)grows, vt, n, vtQK, vtQK ? W(B + ".qBias") : nullptr);
              }
              else if (intQkv) dgemm90::launchScaledQkv144<false, true>(mixInput, w8.first, mixScale, w8.second, qkvg, (int)grows);
              else if (vt) dgemm90::launchScaledQkv144<true>(mixInput, w8.first, mixScale, w8.second, qkvg, (int)grows, vt, n);
              else dgemm90::launchScaledQkv144(mixInput, w8.first, mixScale, w8.second, qkvg, (int)grows);
            } else {
              const half* vg = km + 1536 * 768;
              auto& w8 = packed[vg];
              if (!w8.first) {
                constexpr int count = 1536 * 768;
                float mx = tri90::absMaxH(vg, count);
                float scale = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
                w8 = {tri90_wpool8(count), 1.f / (16.f * scale)};
                tri90::transW1e4K<<<count / 256, 256, 0, STREAM>>>(vg, w8.first, scale, count);
                ef2sat::e8Sat("Mixed VG weights", w8.first, count);
              }
              if (vt) dgemm90::launchMixedQkv144<true>(x, km, mixInput, w8.first, qkvg, (int)grows, w8.second, vt, n);
              else dgemm90::launchMixedQkv144(x, km, mixInput, w8.first, qkvg, (int)grows, w8.second);
            }
            qDone = true;
          } else if (transposeQkv) {
            // W @ X^T uses ordinary K-major weights. The shared-memory
            // transpose restores row-major QKVG before the TMA store.
            dgemm90::launchQkv144(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows);
            qDone = true;
          } else if (chain || persistentQkv || wideQkv || twoQkv) {
            const half* w = ptc::kMajor<true>(Wh(wq), C, 4 * Wd);
            if (twoQkv) dgemm90::launchWideQkv<2>(at(x, C), w, at(qkvg, 4 * Wd), (int)grows);
            else if (wideQkv) dgemm90::launchWideQkv(at(x, C), w, at(qkvg, 4 * Wd), (int)grows);
            else if (chain || earlyQkv) dgemm90::launchTokenProduct<false, true>(at(x, C), w, at(qkvg, 4 * Wd), (int)grows);
            else dgemm90::launchTokenProduct<false>(at(x, C), w, at(qkvg, 4 * Wd), (int)grows);
            qDone = true;
          } else if (!tok && dgemm90::useF16Qkv((int)grows, C, 4 * Wd)) {
            dgemm90::runF16Qkv(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows);
            qDone = true;
          }
        }
        if (!qDone) linear<T, T>(at(x, C), at(qkvg, 4 * Wd), grows, C, 4 * Wd, wq);
      }
    }
    if (kqNorm && krows) {
      if (Wd == 768)
        kqNormVecK<T, 6><<<dim3((unsigned)krows, 2), std::is_same_v<T, half> ? 96u : 192u, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 768);
      else if (Wd == 384)
        kqNormVecK<T, 3><<<dim3((unsigned)krows, 2), 96, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 384);
      else if (Wd % 128 == 0 && Wd / 4 <= 1024)
        kqNormVecK<T, 0><<<dim3((unsigned)krows, 2), Wd / 4, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
      else
        kqNormK<T><<<dim3((unsigned)krows, 2), 256, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
    }
    if (tok) {                  // this rank's k and v of this block into every other rank's, theirs into this one's
      if constexpr (std::is_same_v<T, half>)
        pushKvK<<<blocks((size_t)std::max(held, 1) * (2 * Wd / 8) * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(*kvS[b % 2], n), qkvg, Wd);
      mg::fence();
      if constexpr (std::is_same_v<T, half>)
        inboxKvK<<<blocks((size_t)n * (2 * Wd / 8)), 256, 0, STREAM>>>((const half*)kvS[b % 2]->local, qkvg, n, Wd, tlo, std::min(thi, n));
    }
    if constexpr (std::is_same_v<T, half>) {
      // one fused kernel: the query bias, QK^T, pair bias, mask, online softmax, PV and the gate;
      // the samples are its batch rows, the pair bias shared
      if (tc.pn16 && tc.oneBlock) refreshBlockBias(b, n);
      else if (tc.pn16 && b % perSuper == 0 && b / perSuper >= tc.kept) refreshSuperBlockBias(b / perSuper, n);
      if (shardedQ) { FLASH_QLO = sh::DLO; FLASH_QHI = sh::DLO + sh::DROWS; FLASH_BIAS_ROWS = sh::DROWS; }
      // (a Hopper card's FP8 forms: the attention's output e4m3 at x2 straight out of tok90 - its own instantiation - for an FP8
      // output projection below. 5CAJ is 0.02 A from the exact fold with it; emulated at x0.5 to x8 the same; x16 clips and
      // loses 4.5 pLDDT. AF3_OUT8=0 for the f16 projection)
#ifdef LF_AF3_RING
      tk90::residentBias = extraOverlap && !tc.pn16;
#endif
      o8 = nullptr;
      if (useO8) {
        o8 = scratch<uint8_t>("dt.o8", prows * Wd);
        zeroOnce(o8, prows * Wd);
        tk90::TOK90_E8 = 2.f; tk90::TOK90_RAN = false;
        tk90::vtInput = vt;
        tk90::vtQK = vtQK;
        tk90::vtBiasReady = vt && !tc.pn16;
        if (qkvOnly) tk90::run<true>(qkvg, tc.biasHalf[b], tc.stride, reinterpret_cast<half*>(o8), n, heads, NS, 1.f / sqrtf((float)D), W(B + ".qBias"));
        else flashGrid<half>(qkvg, tc.biasHalf[b], tc.stride, nullptr, reinterpret_cast<half*>(o8), n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm ? nullptr : W(B + ".qBias"));
        tk90::vtInput = nullptr;
        tk90::vtQK = nullptr;
        tk90::vtBiasReady = false;
        tk90::TOK90_E8 = 0.f;
        if (!tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not take the attention it was asked to write e4m3\n"); lfExit(1); }
      } else if (qkvOnly) {
        tk90::run<true>(qkvg, tc.biasHalf[b], tc.stride, o, n, heads, NS, 1.f / sqrtf((float)D), W(B + ".qBias"));
      } else if (!shardedQ || sh::DROWS)
        flashGrid<half>(qkvg, tc.biasHalf[b], tc.stride, MASK_ALL_ONES ? nullptr : maskRows, o, n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm ? nullptr : W(B + ".qBias"));
#ifdef LF_AF3_RING
      tk90::residentBias = false;
#endif
      FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
      if (shardedQ && !tok) {   // every rank's query rows of o, each sample's
        mg::fence();
        for (int k = 1; k < mg::WORLD; ++k) {     // (from the next rank on: every rank reading one peer at once was 3.6x slower)
          const int r = (mg::RANK + k) % mg::WORLD;
          int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const int rn = sh::storedRows(n, r);
          if (!rn) continue;
          CK(cudaMemcpy2DAsync(o + (size_t)rlo * Wd, (size_t)n * Wd * sizeof(T), (const T*)oS->peer[r] + (size_t)rlo * Wd,
                               (size_t)n * Wd * sizeof(T), (size_t)rn * Wd * sizeof(T), NS, cudaMemcpyDefault, STREAM));
        }
        mg::fence();
      }
    } else {
      if (!kqNorm) addQBiasTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(qkvg, W(B + ".qBias"), (int)rows, Wd);
      for (int k = 0; k < NS; ++k) {               // the precise path one sample at a time
        T* qk = qkvg + (size_t)k * n * 4 * Wd; T* ok = o + (size_t)k * n * Wd;
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, n, D, &one, qk + Wd, cudaType<T>(), 4 * Wd, D,
           qk, cudaType<T>(), 4 * Wd, D, &zero, logits, CUDA_R_32F, n, pairs, heads, CUBLAS_COMPUTE_32F, algo));
        tokenSoftmaxTK<T><<<(unsigned)(heads * n), 128, 0, STREAM>>>(logits, tc.pairLogits[b], mask, P, n, 1.f / sqrtf((float)D));
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, D, n, n, &one, qk + 2 * Wd, cudaType<T>(), 4 * Wd, D,
           P, cudaType<T>(), n, pairs, &zero, ok, cudaType<T>(), Wd, D, heads, CUBLAS_COMPUTE_32F, algo));
      }
      gateTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(o, qkvg, (int)rows, Wd);
    }
    // (chai has no gating query: its zero weights gate by exactly 0.5, undone here)
    if (grows && o8) {
      if constexpr (std::is_same_v<T, half>) {
        const bool direct = (direct8 || longDirect) && (dgemm90::stageMask() & 1);
        auto w8 = projection8(Wh(B + ".Transition2"), Wd, direct);
        const float outAlpha = (ADA_RAW ? 2.f : 1.f) / (2.f * w8.second);
        if (wave8 & 1) {
          outproj90::wave<768>(o8, w8.first, att, (int)grows, outAlpha);
        } else if (direct && longDirect) {
          dgemm90::launchLongDirect<768>(o8, w8.first, att, (int)grows, outAlpha);
        } else if (direct) {
          dgemm90::launchDirect<768>(o8, w8.first, att, (int)grows, outAlpha);
        } else if (dgemm90::useFp8Out((int)grows, Wd, C)) {
          if (chain) dgemm90::launchWave8<768>(o8, w8.first, att, (int)grows, outAlpha);
          else if (tile112) dgemm90::launchFp8Ct<112, 6>(o8, w8.first, att, (int)grows, 768, 768, outAlpha);
          else dgemm90::runFp8Out(o8, w8.first, att, (int)grows, outAlpha);
        } else if (NS == 5 && C == 768 && Wd == 768 && grows > 1536 && grows <= 19 * 152 &&
                 fp8TriHopper() && (dgemm90::stageMask() & 1) && tri90::smCount() == 114) {
          // Six channel tiles by at most 19 row tiles fit one wave.
          if (grows <= 19 * 96) outproj90::launch<2, 96, false>(o8, w8.first, att, (int)grows, outAlpha);
          else if (tile112) outproj90::launch<2, 112, false>(o8, w8.first, att, (int)grows, outAlpha);
          else if (grows <= 19 * 128) outproj90::launch<2, 128, false>(o8, w8.first, att, (int)grows, outAlpha);
          else outproj90::launch<2, 152, true>(o8, w8.first, att, (int)grows, outAlpha);
        } else
          fp8GemmTN(C, (int)grows, Wd, outAlpha, w8.first, Wd, 0, o8, Wd, 0, att, C, 0, 1, CUDA_R_16F);
      }
    } else if (grows) {
      bool oDone = false;
      if constexpr (std::is_same_v<T, half>) {
        if (longDirect && !fp8TriHopper() && (dgemm90::stageMask() & 8)) {
          const half* w = ptc::kMajor<true>(Wh(B + ".Transition2"), 768, C);
          dgemm90::launchLongDirect<768>(at(o, 768), w, at(att, C), (int)grows);
          oDone = true;
        } else if (fullWave) {
          const half* w = ptc::kMajor(Wh(B + ".Transition2"), 768, C);
          dgemm90::launchFullWave<768>(waveTile, at(o, 768), w, at(att, C), (int)grows);
          oDone = true;
        } else if (wideChain) {
          const half* w = directRows ? ptc::kMajor<true>(Wh(B + ".Transition2"), Wd, C)
                                     : ptc::kMajor(Wh(B + ".Transition2"), Wd, C);
          if (wave160) dgemm90::launchF16Ct<2, 160, 6, 1>(at(o, Wd), w, at(att, C), (int)grows, C, Wd);
          else if (wave104) dgemm90::launchWave<104, 768>(at(o, Wd), w, at(att, C), (int)grows);
          else dgemm90::launchDirect<768>(at(o, Wd), w, at(att, C), (int)grows);
          oDone = true;
        } else if (!tok && !ADA_RAW && dgemm90::useF16Out((int)grows, Wd, C)) {
          const half* w = ptc::kMajor(Wh(B + ".Transition2"), Wd, C);
          if (chain) dgemm90::launchWave<152, 768>(at(o, Wd), w, at(att, C), (int)grows);
          else if (wave152) dgemm90::launchF16Ct<1, 152, 8, 1>(at(o, Wd), w, at(att, C), (int)grows, C, Wd);
          else dgemm90::runF16Out(at(o, Wd), w, at(att, C), (int)grows);
          oDone = true;
        }
      }
      if (!oDone) linear<T, T>(at(o, Wd), at(att, C), grows, Wd, C, B + ".Transition2", false, 0.f, ADA_RAW ? 2.f : 1.f);
    }
    bool up; std::string w1 = upGatedTransition1(B, C, I, up);
    // Chai-1 has large SwiGLU outliers on long inputs. At x4, e4m3 clips above 112. Use x1/4 (range to 1792)
    // for both producers and undo it in the down projection. ADA_RAW follows the current model.
    const float downScale = ADA_RAW ? 0.25f : 4.f;
    // (a Hopper card's FP8 forms: the up projection an e4m3 GEMM too - the adaptive LayerNorm writes its output e4m3 at x16 into
    // bytes of its own, the weight e4m3. Emulated: 5CAJ 0.01 A from the exact fold at the same seed, dev/af3.md)
    bool up8 = false, upSw90Done = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8TriHopper() && !(getenv("AF3_UP8") && !atoi(getenv("AF3_UP8")));
      static const bool dOn = fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")));
      static const bool fuseOn = !(getenv("AF3_UPSW90") && !atoi(getenv("AF3_UPSW90")));
      if (on && !tok && !noResidual && C == 768 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0) {
        uint8_t* tn8 = scratch<uint8_t>("dt.tn8", prows * C);
        zeroOnce(tn8, prows * C);
        ADALN_E8 = 16.f;
        if (compact) compactNorm(att, z, g + 2 * C, reinterpret_cast<T*>(tn8), b == 0, 16.f);
        else gatedAddAdaLn<T>(act, att, z, ldr, g + 2 * C, g + 3 * C, ldn, reinterpret_cast<T*>(tn8), krows, C, n, false);
        ADALN_E8 = 0.f;
        if (!up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I)) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 2, chain || extraOverlap || streamUp, persistentQkv, twoUp && !persistentQkv);
          if (persistentQkv) dgemm90::launchTokenUp8(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), krows, 1.f / (16.f * wUp.second), downScale);
          else if (twoUp) upsw90::runStream<128>(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, 1.f / (16.f * wUp.second), downScale);
          else if (streamUp) upsw90::runStream(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, 1.f / (16.f * wUp.second), downScale);
          else if (chain || extraOverlap) upsw90::runCt(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, 1.f / (16.f * wUp.second), downScale);
          else upsw90::run(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (16.f * wUp.second), downScale);
          upSw90Done = true;
        } else if (up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I) && !(getenv("AF3_UPSW3") && !atoi(getenv("AF3_UPSW3")))) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 3);
          upsw90::run3(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (16.f * wUp.second), downScale);
          upSw90Done = true;
        } else {
          const int N = up ? 3 * I : 2 * I;
          static std::map<const half*, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
          static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
          (void)hook;
          const half* wu = Wh(w1);
          auto& w8 = packed8[wu];
          if (!w8.first) {                                   // [N (n)][C (k)] e4m3 at a power of two
            const half* km = ptc::kMajor(wu, C, N);
            const size_t e = (size_t)N * C;
            const float mx = tri90::absMaxH(km, e);
            w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = tri90_wpool8(e);
            tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
          }
          fp8GemmTN(N, (int)grows, C, 1.f / (16.f * w8.second), w8.first, C, 0, tn8, C, 0, wide, N, 0, 1, CUDA_R_16F);
        }
        up8 = true;
      }
    }
    if (krows && !noResidual && !up8) {
      if (compact) compactNorm(att, z, g + 2 * C, tn, b == 0, 0.f);
      else gatedAddAdaLn<T>(at(act, C), at(att, C), at(z, ldr), ldr, at(g + 2 * C, ldn), at(g + 3 * C, ldn), ldn, at(tn, C), krows, C, n, false);
    }
    Side side = bfork ? Side(sideStream().ev[2], sideStream().ev[3]) : Side();      // (joined at the end of the block)
    if (grows) {
      bool upSwF16Done = false;
      if constexpr (std::is_same_v<T, half>) {
        if (nr8) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I);
          upsw90::run(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (16.f * wUp.second), downScale, !bfork);
          up8 = upSw90Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   !(fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")))) &&
                   upsw90::useF16((int)grows, C, I)) {
          // A noResidual block can fork only during graph capture. Pack the
          // side stream layout on the eager step too, before allocation is forbidden.
          // The half one-wave grid also fits the direct-store SwiGLU.
          // Its weights have a separate cache entry from the transposed path.
          const bool singleWaveUp = chain && !fp8TriHopper() && I == 1536 && qkvRows == 7;
          const bool persistentUp = (persistentQkv || singleWaveUp) && !up;
          const bool ct = !up && !noResidual && (ctHalf || persistentUp || extraOverlap);
#ifdef LF_AF3_RING
          // 12 wide tiles replace 16 narrower ones at each row tile.
          // Require at least 25% fewer rounds on the 114-SM grid.
          const int mt = (grows + 191) / 192;
          if (upsw90::wsEnabled && !fp8TriHopper() && !up && !noResidual && !shardedQ &&
              !ADA_RAW && NS == 5 && tri90::smCount() == 114 && grows > 1536 &&
              4 * ((mt * 12 + 113) / 114) <= 3 * ((mt * 16 + 113) / 114)) {
            const half* wUp = upsw90::packWs(Wh(w1));
            upsw90::runF16_192x256(at(tn, C), wUp, at(gated, I), (int)grows);
          } else
#endif
          {
            // The 1008-row half path fills 112 blocks with seven 144-row
            // tiles. Each block consumes the standard transposed layout.
            static const bool shortUp = !getenv("AF3_DISABLE_SHORT_UP");
            const bool exactUp = shortUp && extraOverlap && streamUp && !fp8TriHopper();
            const half* wUp = upsw90::packUpW16(Wh(w1), C, I, up ? 3 : 2, ct, persistentUp || (streamUp && !exactUp));
            if (persistentUp) dgemm90::launchTokenProduct<true>(at(tn, C), wUp, at(gated, I), (int)grows);
            else if (exactUp) upsw90::runCt<144>(at(tn, C), wUp, at(gated, I), (int)grows);
            else if (twoUp) upsw90::runStream<128>(at(tn, C), wUp, at(gated, I), (int)grows);
            else if (streamUp) upsw90::runStream(at(tn, C), wUp, at(gated, I), (int)grows);
            else if (ct) upsw90::runCt(at(tn, C), wUp, at(gated, I), (int)grows);
            else if (up) upsw90::runF16_3(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
            else    upsw90::runF16(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          }
          upSwF16Done = true;
        }
      }
      if (!up8 && !upSwF16Done) linear<T, T>(at(tn, C), at(wide, (size_t)(up ? 3 : 2) * I), grows, C, up ? 3 * I : 2 * I, w1);
      // (a Hopper card's FP8 forms: the down projection an e4m3 GEMM - the gated activation written e4m3 by the SwiGLU, the
      // weight e4m3. Emulated, both are free in the fold - 5CAJ 0.00-0.02 A from the exact one at the same seed, dev/af3.md - and
      // cuBLASLt's FP8 GEMM is ~1 us a call ahead of the f16 one at these shapes)
      bool downDone = false;
      if constexpr (std::is_same_v<T, half>) {
        static const bool on = fp8TriHopper() && !(getenv("AF3_DOWN8") && !atoi(getenv("AF3_DOWN8")));
        if (on && !tok && I == 1536 && krows >= 64) {      // (the padded rows past krows: bytes nobody reads the products of)
          const bool direct = direct8 && (dgemm90::stageMask() & 2);
          auto w8 = projection8(Wh(B + ".ffwTransition2"), I, direct);
          if (!upSw90Done) {
            SWIGLU_E8 = downScale;
            swiglu<T>(wide, gated, krows, I, up);
            SWIGLU_E8 = 0.f;
          }
          const float downAlpha = 1.f / (downScale * w8.second);
          if (wave8 & 2) {
            outproj90::wave<1536>(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
          } else if (direct) {
            dgemm90::launchDirect<1536>(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
          } else if (tile112 && grows >= 1920 && tokenQkv && !fl90::approx &&
                     (dgemm90::stageMask() & 2) && !getenv("AF3_DISABLE_EXACT_DOWN")) {
            outproj90::launch<2, 112, true, 1536, 4, true>(
                reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
          } else if (dgemm90::useFp8Down((int)grows, I, C)) {
            if (chain) dgemm90::launchWave8<1536>(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
            else if (tile112) dgemm90::launchFp8Ct<112, 9>(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, 768, 1536, downAlpha);
            else dgemm90::runFp8Down(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
          } else
            fp8GemmTN(C, (int)grows, I, downAlpha, w8.first, I, 0, gated, I, 0, proj, C, 0, 1, CUDA_R_16F);
          downDone = true;
        }
      }
      if (!downDone) {
        if (!upSwF16Done) swiglu<T>(at(wide, (size_t)(up ? 3 : 2) * I), at(gated, I), krows, I, up);
        if constexpr (std::is_same_v<T, half>) {
          // At 1008 rows, 12 x 9 blocks can fetch the first down-projection
          // weight tile while SwiGLU finishes. Pack on the eager step.
          static const bool shortDown = !getenv("AF3_DISABLE_SHORT_DOWN");
          if (shortDown && extraOverlap && streamUp && upSwF16Done && !fp8TriHopper() &&
              (dgemm90::stageMask() & 2)) {
            const half* w = ptc::kMajor(Wh(B + ".ffwTransition2"), I, C);
            dgemm90::launchShortF16<768, 1536>(at(gated, I), w, at(proj, C), (int)grows);
            downDone = true;
          } else if (longDirect && !fp8TriHopper() && (dgemm90::stageMask() & 2)) {
            const half* w = ptc::kMajor<true>(Wh(B + ".ffwTransition2"), 1536, C);
            dgemm90::launchLongDirect<1536>(at(gated, 1536), w, at(proj, C), (int)grows);
            downDone = true;
          } else if (fullWave) {
            const half* w = ptc::kMajor(Wh(B + ".ffwTransition2"), 1536, C);
            dgemm90::launchFullWave<1536>(waveTile, at(gated, 1536), w, at(proj, C), (int)grows);
            downDone = true;
          } else if (wideChain) {
            const half* w = directRows ? ptc::kMajor<true>(Wh(B + ".ffwTransition2"), I, C)
                                       : ptc::kMajor(Wh(B + ".ffwTransition2"), I, C);
            if (wave160) dgemm90::launchF16Ct<2, 160, 6, 1>(at(gated, I), w, at(proj, C), (int)grows, C, I);
            else if (wave104) dgemm90::launchWave<104, 1536>(at(gated, I), w, at(proj, C), (int)grows);
            else dgemm90::launchDirect<1536>(at(gated, I), w, at(proj, C), (int)grows);
            downDone = true;
          } else if (wave152 && I == 1536 && (dgemm90::stageMask() & 2)) {
            const half* w = ptc::kMajor(Wh(B + ".ffwTransition2"), I, C);
            if (chain) dgemm90::launchWave<152, 1536>(at(gated, I), w, at(proj, C), (int)grows);
            else dgemm90::launchF16Ct<1, 152, 8, 1>(at(gated, I), w, at(proj, C), (int)grows, C, I);
            downDone = true;
          }
        }
        if (!downDone) linear<T, T>(at(gated, I), at(proj, C), grows, I, C, B + ".ffwTransition2");
      }
    }
  }
  // the last block's transition residual
  if (krows) {
    const T* zLastAtt = gRaw + (size_t)(tc.nblocks - 1) * 2 * C;
    const T* zLast = zLastAtt + C;
    size_t gw = (C & 3) == 0 && (ldr & 3) == 0 && (size_t)krows * C < (1ull << 32) ? ((size_t)krows * C) >> 2 : (size_t)krows * C;
    if (compact)
      addGatedStridedK<T, true><<<blocks(gw), 256, 0, STREAM>>>(dtRows, act, proj, zLast, ldr, krows, C, n,
                                                               nullptr, nullptr, residual);
    else if (noResidual)
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(dtRows, at(act, C), at(att, C), at(zLastAtt, ldr),
                                                          ldr, krows, C, n, at(proj, C), at(zLast, ldr));
    else
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(dtRows, at(act, C), at(proj, C), at(zLast, ldr),
                                                          ldr, krows, C, n);
  }
  if (tok) {                    // every rank's rows of the output, for the decoder
    mg::Shared& aS = mg::shared("sh.dt.act", (size_t)n * C * 4);
    // (this rank's rows pushed into every other rank's buffer, then every other rank's read from this one's own)
    if (held) pushRowsF32K<<<blocks((size_t)held * C * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(aS, n), act, (size_t)C);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)aS.local; }
    gatherActK<<<blocks((size_t)n * (C / 4)), 256, 0, STREAM>>>(pa, act, n, C);
    mg::fence();                // (no rank rewrites its rows before every other has read them)
  }
}

// ---------------------------------------------------------------- the decoder

// act[q] = (t2q.mask[q] ? proj[token of t2q.idx[q]] : 0) + skip[q], times the query's mask - what
// broadcastTokensK, convert(t2q, ...) and addSkipMaskK computed in three passes
template <class TO = float, bool RAW = false, bool Five = false>
__global__ void broadcastSkipK(const float* __restrict__ proj, const int* __restrict__ idx, const float* __restrict__ gmask,
                               const float* __restrict__ skip, const float* __restrict__ qMask, float* __restrict__ act,
                               size_t rows, int C, size_t q1, int tokens, int dense,
                               const float* __restrict__ s1 = nullptr, const float* __restrict__ h1 = nullptr,
                               const float* __restrict__ s2 = nullptr, const float* __restrict__ h2 = nullptr,
                               TO* __restrict__ xq = nullptr, TO* __restrict__ xk = nullptr, bool chained = false,
                               const float* __restrict__ s3 = nullptr, const float* __restrict__ h3 = nullptr, TO* __restrict__ tn = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (Five || (C & 3) == 0) {
    // One atom per CTA, one warp per sample. All five warps read the
    // same mask and four conditioning vectors, even at the sample tails.
    if constexpr (Five) {
      C = 128;
      t = ((threadIdx.x / 32 * q1 + blockIdx.x) << 5) + (threadIdx.x & 31);
    }
    size_t c4 = (size_t)(C >> 2);
    if (t >= rows * c4) return;
    size_t q; int c;
    if (C == 128) { q = t >> 5; c = (int)(t & 31) << 2; }
    else if (rows * c4 < (1ull << 32)) {
      unsigned u = (unsigned)t, cu = (unsigned)c4, qu = u / cu;
      q = qu; c = (int)((u - qu * cu) << 2);
    } else { q = t / c4; c = (int)(t % c4) << 2; }
    size_t gq = Five ? blockIdx.x : rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
    size_t k = Five ? threadIdx.x / 32 : rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
    float4 v = gmask[gq] != 0 ? *(const float4*)(proj + ((size_t)((unsigned)idx[gq] / (unsigned)dense) + k * tokens) * C + c)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sk = *(const float4*)(skip + (t << 2));
    float qm = qMask[gq];
    float4 act4 = make_float4((v.x + sk.x) * qm, (v.y + sk.y) * qm, (v.z + sk.z) * qm, (v.w + sk.w) * qm);
    *(float4*)(act + (t << 2)) = act4;
    if (C == 128 && xq) {
      size_t kb = gq * 128 + c;
      float4 a = __ldg(reinterpret_cast<const float4*>(s1 + kb)), b = __ldg(reinterpret_cast<const float4*>(h1 + kb));
      float4 c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb)), d = __ldg(reinterpret_cast<const float4*>(h2 + kb));
      float sum = act4.x + act4.y + act4.z + act4.w;
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      float mean = sum * (1.f / 128.f), qv = (act4.x - mean) * (act4.x - mean) + (act4.y - mean) * (act4.y - mean) + (act4.z - mean) * (act4.z - mean) + (act4.w - mean) * (act4.w - mean);
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      float inv = rsqrtf(qv * (1.f / 128.f) + ADA_EPS);
      float n0 = (act4.x - mean) * inv, n1 = (act4.y - mean) * inv, n2 = (act4.z - mean) * inv, n3 = (act4.w - mean) * inv;
      float q0 = a.x * n0 + b.x, q1v = a.y * n1 + b.y, q2 = a.z * n2 + b.z, q3 = a.w * n3 + b.w;
      store4(xq + (t << 2), q0, q1v, q2, q3);
      if (chained) {
        float sq = q0 + q1v + q2 + q3;
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        float mean2 = sq * (1.f / 128.f), v2 = (q0 - mean2) * (q0 - mean2) + (q1v - mean2) * (q1v - mean2) + (q2 - mean2) * (q2 - mean2) + (q3 - mean2) * (q3 - mean2);
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        float inv2 = rsqrtf(v2 * (1.f / 128.f) + ADA_EPS);
        store4(xk + (t << 2), c2.x * ((q0 - mean2) * inv2) + d.x, c2.y * ((q1v - mean2) * inv2) + d.y,
               c2.z * ((q2 - mean2) * inv2) + d.z, c2.w * ((q3 - mean2) * inv2) + d.w);
      } else {
        store4(xk + (t << 2), c2.x * n0 + d.x, c2.y * n1 + d.y, c2.z * n2 + d.z, c2.w * n3 + d.w);
      }
      if (tn) {
        float4 e3 = __ldg(reinterpret_cast<const float4*>(s3 + kb)), f3 = __ldg(reinterpret_cast<const float4*>(h3 + kb));
        store4(tn + (t << 2), e3.x * n0 + f3.x, e3.y * n1 + f3.y, e3.z * n2 + f3.z, e3.w * n3 + f3.w);
      }
    }
    return;
  }
  if (t >= rows * C) return;
  size_t q; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C, qu = u / cu;
    q = qu; c = (int)(u - qu * cu);
  } else { q = t / C; c = (int)(t % C); }
  size_t gq = rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
  size_t k = rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
  float v = gmask[gq] != 0 ? proj[((size_t)((unsigned)idx[gq] / (unsigned)dense) + k * tokens) * C + c] : 0.f;
  act[t] = (v + skip[t]) * qMask[gq];
}
// upd[row] = LN(act[row] * qMask) W, W (C, 3): scaleByRowK, layerNormSlowK and linear in one pass
template <class TY = float>
__global__ void __launch_bounds__(128, 12)
maskLnProject3K(const float* __restrict__ act, const float* __restrict__ qMask, size_t q1, size_t rows, int C,
                const float* __restrict__ scale, const float* __restrict__ offset, const float* __restrict__ Wp,
                float* __restrict__ upd, const TY* __restrict__ prevY = nullptr, const float* __restrict__ prevGate = nullptr,
                const TY* __restrict__ prevAtt = nullptr, const float* __restrict__ prevAttGate = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = act + row * C;
  size_t pr = row < q1 ? row : (row <= UINT32_MAX ? (unsigned)row % (unsigned)q1 : row % q1);
  float m = __ldg(qMask + pr);
  auto val = [&](int c) {
    float v = __ldg(x + c);
    if (prevAtt) v += toF(prevAtt[row * C + c]) * __ldg(prevAttGate + pr * C + c);
    if (prevY) v += toF(prevY[row * C + c]) * __ldg(prevGate + pr * C + c);
    return v * m;
  };
  if (C == 128) {
    float xv[4], s = 0, v = 0, y0 = 0, y1 = 0, y2 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = val(lane + 32 * k); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 128.f);
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + 32 * k;
      float l = (xv[k] - mean) * inv * __ldg(scale + c) + (offset ? __ldg(offset + c) : 0.f);
      y0 += l * __ldg(Wp + c * 3); y1 += l * __ldg(Wp + c * 3 + 1); y2 += l * __ldg(Wp + c * 3 + 2);
    }
    for (int o = 16; o; o >>= 1) {
      y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
    }
    if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += val(c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = val(c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  float y0 = 0, y1 = 0, y2 = 0;
  for (int c = lane; c < C; c += 32) {
    float l = (val(c) - mean) * inv * scale[c] + (offset ? offset[c] : 0.f);
    y0 += l * Wp[c * 3]; y1 += l * Wp[c * 3 + 1]; y2 += l * Wp[c * 3 + 2];
  }
  for (int o = 16; o; o >>= 1) {
    y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
  }
  if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
}
struct DecoderCache { std::vector<AtomBlockCache> blocks; int C, heads, D, perToken; };
inline DecoderCache prepareDecoder(const EncoderOut& enc) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  DecoderCache d;
  d.C = (int)M.meta(Dd + ".channels"); int Cp = (int)M.meta(Dd + ".pairChannels");
  d.heads = (int)M.meta(Dd + ".heads"); d.D = (int)M.meta(Dd + ".dimension");
  d.perToken = (int)M.meta(Dd + ".perTokenChannels");
  size_t qRows = (size_t)sh.subsets * sh.queries;
  int nblocks = 0; while (M.has(Dd + ".blocks." + std::to_string(nblocks) + ".qProjection")) ++nblocks;
  std::vector<float*> logits = atomPairLogits(Dd, enc.pair, qRows * sh.keys, Cp, nblocks, d.heads, sh);
  const float* cond = enc.qCond;
  if (M.flag("trunk.dialect.chaiAtomStack")) {
    // chai conditions its decoder on a second, affine LayerNorm of the encoder's conditioning, and restricts its
    // attention to one reference space as the encoder does
    float* c2 = scratch<float>("dec.cond", qRows * d.C);
    layerNormSlow(enc.qCond, c2, qRows, d.C, W(Dd + ".postAtomCondLayerNormScale"), W(Dd + ".postAtomCondLayerNormOffset"));
    cond = c2;
    Gather tq = gatherOf("batch.tokensToQueries"), tk = gatherOf("batch.tokensToKeys");
    size_t per = (size_t)sh.subsets * d.heads * sh.queries * sh.keys;
    for (float* pl : logits)
      sameRefSpaceMaskK<<<blocks(per), 256, 0, STREAM>>>(pl, enc.qUid, tq.mask, enc.kUid, tk.mask, sh.subsets, d.heads,
                                                         sh.queries, sh.keys);
  }
  std::vector<half*> packedHalf(logits.size(), nullptr);
  packAtomPairLogitsMMA(Dd, packedHalf, logits, enc.qMask, enc.kMask, sh.subsets, d.heads, d.D, sh.queries, sh.keys,
                        M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"));
  for (int b = 0; b < nblocks; ++b)
    d.blocks.push_back(prepareAtomBlock(Dd + ".blocks." + std::to_string(b), cond, qRows, d.C, logits[b]));
  for (int b = 0; b < nblocks; ++b) d.blocks[b].packedHalf = packedHalf[b];
  return d;
}
inline float* atomDecoder(const float* tokenAct, const EncoderOut& enc, const DecoderCache& d, bool queryOrder) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  int C = d.C;
  size_t atoms = (size_t)sh.tokens * sh.dense, q1 = (size_t)sh.subsets * sh.queries, qRows = q1 * NS;
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2t = gatherOf("batch.queriesToTokenAtoms");
  float* proj = scratch<float>("dec.proj", (size_t)sh.tokens * NS * C);
  linear<float, float>(tokenAct, proj, (size_t)sh.tokens * NS, d.perToken, C, Dd + ".projectTokenFeaturesForBroadcast");
  // broadcast to token atoms, gather to queries, add the skip and mask: one pass, nothing between
  float* act = scratch<float>("dec.act", qRows * C);
  // (the diffusion's tokens split: this rank's subsets and their halo only - ATOM_S0/S1)
  const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
  const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, R = part ? (size_t)(ATOM_S1 - ATOM_S0) * sh.queries : qRows;
  AtomStep st{ gatherOf("batch.queriesToKeys"), enc.qMask, enc.kMask, M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"),
               M.flag(Dd + ".blocks.0.diffusionNoResidual") };
  bool preNorm0 = C == 128 && !d.blocks.empty();
  auto launchSkip = [&](auto typeTag) {
    using T = decltype(typeTag);
    const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr, *s3 = nullptr, *h3 = nullptr;
    T *xq = nullptr, *xk = nullptr, *tn = nullptr;
    bool chained = false;
    if (preNorm0) {
      const AtomBlockCache& bc0 = d.blocks[0];
      auto at = [](const float* p, size_t k) { return p ? p + k : p; };
      s1 = at(bc0.qScale, r0 * C); h1 = at(bc0.qShift, r0 * C);
      s2 = at(bc0.kScale, r0 * C); h2 = at(bc0.kShift, r0 * C);
      T* xqBase = scratch<T>("ab.xqk", 2 * qRows * C);
      xq = xqBase + r0 * C;
      xk = xqBase + qRows * C + r0 * C;
      chained = bc0.chained;
      if (st.noResidual && !chained) {
        s3 = at(bc0.ffwScale, r0 * C); h3 = at(bc0.ffwShift, r0 * C);
        tn = scratch<T>("ab.tn", qRows * C) + r0 * C;
      }
    }
    if (!ADA_RAW && tin90::af3 && NS == 5 && C == 128 && q1 > 0 && q1 <= 65535 &&
        std::is_same_v<T, half> && hopperKernels() && affn90::atomSms() == 114) {
      broadcastSkipK<T, false, true><<<(unsigned)q1, 160, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip + r0 * C, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
    } else if (ADA_RAW)
      broadcastSkipK<T, true><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip + r0 * C, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
    else
      broadcastSkipK<T, false><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip + r0 * C, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
  };
  if (ATOM_HALF) launchSkip(half{}); else launchSkip(0.f);
  bool maskPerBlock = M.flag(Dd + ".blocks.0.maskAtomActPerBlock");
  bool folded = false;
  for (size_t b = 0; b < d.blocks.size(); ++b) {
    const float* prevGate = b > 0 && !folded ? d.blocks[b - 1].tg : nullptr;
    const float* prevAttGate = (b > 0 && st.noResidual) ? d.blocks[b - 1].zg : nullptr;
    folded = false;
    st.finish = affn90::finishAtoms && b + 1 == d.blocks.size();
    crossAttentionBlock(act, st, d.blocks[b], sh, C, d.heads, d.D, Dd + ".blocks." + std::to_string(b),
                        prevGate, maskPerBlock ? enc.qMask : nullptr, true, nullptr,
                        prevAttGate, b == 0 && preNorm0, (b + 1 < d.blocks.size() || st.finish) ? &folded : nullptr);
  }
  float* upd = scratch<float>("dec.upd", qRows * 3);
  if (lenW(Dd + ".atomFeaturesToPositionUpdate") != (size_t)C * 3) { fprintf(stderr, "decoder: position update is not C x 3\n"); lfExit(1); }
  const bool hasTr2Last = !d.blocks.empty() && hasW(Dd + ".blocks." + std::to_string(d.blocks.size() - 1) + ".Transition2");
  const float* prevGate = d.blocks.empty() ? nullptr : d.blocks.back().tg + r0 * C;
  const float* prevAttGate = (!d.blocks.empty() && st.noResidual) ? d.blocks.back().zg + r0 * C : nullptr;
  int Wd = d.heads * d.D;
  if (ATOM_HALF) {
    const half* prevProj = (d.blocks.empty() || folded) ? nullptr : scratch<half>("ab.projected", qRows * C) + r0 * C;
    const half* prevAtt = prevAttGate ? (hasTr2Last ? scratch<half>("ab.attention", qRows * C) + r0 * C : scratch<half>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<half><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  } else {
    const float* prevProj = d.blocks.empty() ? nullptr : scratch<float>("ab.projected", qRows * C) + r0 * C;
    const float* prevAtt = prevAttGate ? (hasTr2Last ? scratch<float>("ab.attention", qRows * C) + r0 * C : scratch<float>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<float><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  }
  if (queryOrder) return upd;
  float* out = scratch<float>("dec.out", atoms * NS * 3);
  convert(q2t, upd, out, 3, q1, NS);
  return out;
}

// ---------------------------------------------------------------- one denoiser call
// EDM's scalings off the device noise level: skip, out and input
__device__ inline void scalings(const float* params, float& skip, float& out, float& in) {
  float s = params[0], d = s * s + 256.f;
  skip = 256.f / d; out = s * 16.f * rsqrtf(d); in = rsqrtf(d);
}
// (over every sample's atoms: `total` atoms, the mask one sample's, `atoms` long)
__global__ void scalePositionsK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ y,
                                size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma], s0 = x[a * 3] * m * in, s1 = x[a * 3 + 1] * m * in, s2 = x[a * 3 + 2] * m * in;
  y[a * 3] = s0; y[a * 3 + 1] = s1; y[a * 3 + 2] = s2;
}
__global__ void denoiseOutK(const float* __restrict__ x, const float* __restrict__ upd, const float* __restrict__ mask,
                            float* __restrict__ o, size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma];
  size_t i = a * 3;
  o[i]     = (skip * x[i]     + out * upd[i])     * m;
  o[i + 1] = (skip * x[i + 1] + out * upd[i + 1]) * m;
  o[i + 2] = (skip * x[i + 2] + out * upd[i + 2]) * m;
}

// Everything the denoiser computes once per fold.
struct DiffusionFold {
  const float *trunkSingle, *trunkPair, *targetFeat, *seqMask;
  int n;
  EncoderOut enc; DecoderCache dec;
  cudaGraphExec_t graph = nullptr; const float* graphInput = nullptr; int calls = 0, graphNs = 0;
  float* graphOutput = nullptr; bool graphBridge = false;
  const float* eagerInput = nullptr; int eagerNs = 0;   // the shape the last eager (allocating) call ran at
  // every step's single conditioning and its embedding projection, computed in one batch before
  // sampling (precomputeConditioning) - a step only copies its slices in
  std::vector<float> preLevels; float *preSingle = nullptr, *preSnProj = nullptr; bool usePre = false;
  unsigned* groupRow = nullptr;
  int groupSize = 0, groupStart = -1;
  std::vector<float> preWanted;     // (asked for before the first step: made before the second - precomputeConditioning)
};
inline LF_TLS bool GRAPHS = true;
// the denoiser's seams against a stage oracle (oracle.stages.stages.<name>), when one was exported
inline void dtap(const char* name, const float* d, size_t n) {
  if (!d) return;                 // (a tensor given back: the conditioning pair of a large fold)
  std::string k = std::string("oracle.stages.stages.") + name;
  cudaStreamCaptureStatus capturing;
  CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  if (M.has(k) && M.len(k) == n) check((std::string("  ") + name).c_str(), d, n, k);
}
// what a streamed preparation holds that is pair-sized: the transformer's f16 LayerNorm'd pair, the encoder's pair
// projection, and the one super block of biases a lazy transformer keeps (a step remakes the rest)
inline size_t diffusionPrepBytes(size_t pairs, int n) {
  const std::string T = "diffusion.transformer";
  size_t Cz = (size_t)M.meta("diffusion.conditioning.pairChannels"), Cp = (size_t)M.meta("diffusion.encoder.pairChannels");
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock");
  return pairs * (Cz * 2 + Cp * 4) + perSuper * heads * n * diffusionBiasStride(n, heads) * 2;
}
// every block's pair logits held whole (what diff.biasesHeld asks): f16, `heads` per block, including row padding
inline size_t diffusionBiasBytes(size_t n) {
  const std::string T = "diffusion.transformer";
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock"), nSB = 0;
  while (hasW(T + ".superBlocks." + std::to_string(nSB) + ".pairLogitsProjection")) ++nSB;
  return nSB * perSuper * heads * n * diffusionBiasStride(n, heads) * 2;
}
inline DiffusionFold prepareDiffusion(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                                      const float* seqMask, int n, bool pair16 = TRUNK_PAIR16) {
  DIFF_PAIR16 = pair16;     // (the pair's storage, for the conditioning: diffusionConditioning)
  DiffusionFold f{ trunkSingle, trunkPair, targetFeat, seqMask, n, {}, {} };
  DCACHE.ready = false;
  setNoise(SIGMA_DATA);
  const std::string Pc = "diffusion.conditioning", E = "diffusion.encoder", T = "diffusion.transformer";
  int Cz = (int)M.meta(Pc + ".pairChannels");
  size_t pairs = (size_t)n * n;
  const bool shardedPair = sh::DLO >= 0;
  if (shardedPair && !(DIFF_HALF && hasW(E + ".embedTrunkPairCond"))) {
    fprintf(stderr, "a sharded pair's diffusion streams its conditioning (the f16 path, an encoder taking the pair)\n"); lfExit(1);
  }
  // (and always for a bf16 pair - pair16 - which the conditioning reads only streamed)
  if (DIFF_HALF && (shortPair(pairs, Cz) || shardedPair || pair16) && hasW(E + ".embedTrunkPairCond")) {
    // a card short of room: the conditioning pair streamed - each chunk of rows straight into the
    // encoder's pair projection and the transformer's f16 LayerNorm'd pair, never the f32 pair whole
    // (9 GB at 4192 tokens, beside the trunk's)
    int Cp = (int)M.meta(E + ".pairChannels");
    // (several GPUs on a sharded pair: tp's rows and pn16's this rank's own - the encoder's atom pairs read the other
    // ranks' rows of tp straight from them, ENC_TP_ROWS; its query rows' biases are made from pn16)
    mg::Shared* tpS = shardedPair ? &mg::shared("sh.enc.tp", std::max<size_t>((size_t)sh::maxStored(n) * n, 1) * Cp * 4) : nullptr;
    float* tp = shardedPair ? (float*)tpS->local - (size_t)sh::DLO * n * Cp : scratch<float>("enc.tp", pairs * Cp);  // (by global pair)
    const size_t pnFirst = shardedPair ? (size_t)sh::DLO * n : 0;
    half* pn16 = scratch<half>("dt.pn16", (shardedPair ? std::max<size_t>((size_t)sh::DROWS * n, 1) : pairs) * Cz);
    PAIR_CHUNK_SINK = [&](const float* chunk, size_t p0, size_t r) {
      float* ln = scratch<float>("enc.tpln", r * Cz);
      layerNormSlow(chunk, ln, r, Cz, W(E + ".lnormTrunkPairCondScale"), Wopt(E + ".lnormTrunkPairCondOffset"));
      linear<float, float>(ln, tp + p0 * Cp, r, Cz, Cp, E + ".embedTrunkPairCond");
      layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, pn16 + (p0 - pnFirst) * Cz, r, Cz,
                                                                      W(T + ".pairInputLayerNormScale"));
    };
    diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);
    PAIR_CHUNK_SINK = nullptr;
    if (shardedPair) {          // every rank's rows of tp, where the encoder reads them
      mg::fence();
      ENC_TP_ROWS.world = mg::WORLD;
      for (int r = 0; r < mg::WORLD; ++r) { int a, b; sh::rowsOf(n, r, a, b); ENC_TP_ROWS.lo[r] = a; ENC_TP_ROWS.p[r] = (const float*)tpS->peer[r]; }
    }
    // the chunk loop's working rows given back before the encoder and decoder prepare beside tp and pn16
    // (0.9 GB at 1530 tokens, which is what they ran out of)
    releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.trunkRows", "dc.trunkRows16", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj",
                     "enc.tpln", "pt." });
    ENC_TP_GIVEN = tp;
    f.enc = prepareEncoder(E, "atomReference", trunkSingle, nullptr);
    ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
    if (shardedPair) mg::release({ "sh.enc.tp" });   // (read by the encoder's preparation alone, folded into its atom pairs)
    f.dec = prepareDecoder(f.enc);
    PN16_GIVEN = pn16;
    prepareTransformer(nullptr, n);
    PN16_GIVEN = nullptr;
    return f;
  }
  Conditioning cond = diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);  // builds the pair
  f.enc = prepareEncoder(E, "atomReference", trunkSingle, cond.pair);
  f.dec = prepareDecoder(f.enc);
  prepareTransformer(cond.pair, n);
  return f;
}
// The conditioning of every step at once: it depends on the step only through its noise level,
// and the sampler knows all of them before it starts - so the Fourier embedding, its projection,
// both transitions and the single-conditioning projection run as a few large GEMMs over
// steps x tokens rows instead of ~15 small kernels a step (68 tokens: ~0.1 ms of a 1.9 ms step)
inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels);
// 🔴 asked before the sampler's first step, made before its second: the lever (diff.precompute) is then asked of what
// is left beside the step's own buffers, which the first step has made - asked before them, 1,536 tokens with 9.8 GiB
// of an A100 took 1.9 GB of it and the first step ran out at its 0.05 GB attention buffer. (The second step is the one
// a graph captures, so the replayed steps all take the precomputed rows.)
inline void precomputeConditioning(DiffusionFold& f, const std::vector<float>& levels) {
  if (f.calls == 0) { f.preWanted = levels; f.usePre = false; return; }
  precomputeNow(f, levels);
}
#ifdef LF_AF3_RING
// NEON X122 and WARP C149 use half operands in the two transitions.
// Keep the FP32 residual local to one chunk through both transitions
// and the embedding projection. The fused up projection writes only
// the gated half tensor, avoiding a rows x 1536 intermediate.
__global__ void singleCondNorm384K(const float* in, half* out, int rows, const float* scale, const float* offset) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  float x[12], sum = 0.f, var = 0.f;
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    x[i] = in[row * 384 + i * 32 + lane];
    sum += x[i];
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  const float mean = sum / 384;
#pragma unroll
  for (int i = 0; i < 12; ++i) { const float v = x[i] - mean; var += v * v; }
  for (int d = 16; d; d >>= 1) var += __shfl_xor_sync(~0u, var, d);
  const float inv = rsqrtf(var / 384 + 1e-5f);
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    const int c = i * 32 + lane;
    const float y = (x[i] - mean) * inv * scale[c];
    out[row * 384 + c] = __float2half(offset ? y + offset[c] : y);
  }
}

inline void precomputeSingleHalf(float* single, float* embedding, size_t rows) {
  constexpr int C = 384, I = 768, chunk = 8192;
  const std::string prefix = "diffusion.conditioning.singleTransitions.";
  const half* up[2];
  for (int k = 0; k < 2; ++k) {
    const auto name = prefix + std::to_string(k) + ".ffwTransition1";
    if (lenW(name) != C * 2 * I) { fprintf(stderr, "Bad conditioning weight %s\n", name.c_str()); lfExit(1); }
    up[k] = upsw90::packUpW16(Wh(name), C, I);
  }
  // 18 MiB in total, within the full FP32 pre.sn allowance for 12288+ rows.
  half* xn = scratch<half>("pre.sn", chunk * (C + I));
  half* gated = xn + chunk * C;
  for (size_t start = 0; start < rows; start += chunk) {
    const int count = (int)std::min<size_t>(chunk, rows - start);
    float* x = single + start * C;
    auto norm = [&](const std::string& p) {
      singleCondNorm384K<<<(count + 7) / 8, 256, 0, STREAM>>>(x, xn, count, W(p + "Scale"), Wopt(p + "Offset"));
    };
    for (int k = 0; k < 2; ++k) {
      const auto p = prefix + std::to_string(k);
      norm(p + ".ffwLayerNorm");
      upsw90::runF16(xn, up[k], gated, count, C, I);
      linear<half, float>(gated, x, count, I, C, p + ".ffwTransition2", false, 1.f);
    }
    singleFinalNorm(x, count);
    norm("diffusion.singleCondEmbeddingNorm");
    linear<half, float>(xn, embedding + start * I, count, C, I, "diffusion.singleCondEmbeddingProjection");
  }
}
#endif

inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels) {
  const std::string P = "diffusion.conditioning";
  int S = (int)levels.size(), n = f.n;
  int Cs = (int)M.meta(P + ".seqChannels"), Cse = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  if (Cs != Cse) { fprintf(stderr, "conditioning width %d against %d\n", Cs, Cse); lfExit(1); }
  if (!DCACHE.ready) diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, SIGMA_DATA, n);   // the base
  // every step's at once is steps x tokens rows - 1.8 GB at 100 steps and 2900 tokens - so where that does
  // not fit with room to spare each step makes its own (denoiseCore's !usePre path; a few small kernels)
  f.preSingle = f.preSnProj = nullptr;
  if (!lever("diff.precompute", (size_t)S * n * (2 * Cs + perToken) * 4, { "pre.single", "pre.snProj", "pre.sn" })) {
    releaseScratch({ "pre." }); f.usePre = false; return;
  }
  size_t nc = lenW(P + ".fourierWeight");
  float* lv = scratch<float>("pre.lv", S);
  CK(cudaMemcpyAsync(lv, levels.data(), S * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* e = scratch<float>("pre.e", (size_t)S * nc);
  float* en = scratch<float>("pre.en", (size_t)S * nc);
  float* proj = scratch<float>("pre.proj", (size_t)S * Cs);
  fourierBatchK<<<blocks((size_t)S * nc), 256, 0, STREAM>>>(lv, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc, S);
  layerNormSlow(e, en, S, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  linear<float, float>(en, proj, S, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  size_t rows = (size_t)S * n;
  f.preSingle = scratch<float>("pre.single", rows * Cs);
  f.preSnProj = scratch<float>("pre.snProj", rows * perToken);
  baseplusK<<<blocks(rows * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, proj, f.preSingle, S, n, Cs);
#ifdef LF_AF3_RING
  if (fl90::obScale32 && DIFF_HALF && NS == 5 && Cs == 384 && perToken == 768 && rows >= 12288 &&
      hasW("diffusion.singleCondEmbeddingNormScale") && upsw90::useF16(8192, 384, 768) &&
      !getenv("AF3_DISABLE_PRE_SINGLE")) {
    precomputeSingleHalf(f.preSingle, f.preSnProj, rows);
  } else
#endif
  {
    for (int k = 0; k < 2; ++k) plainTransition(f.preSingle, rows, Cs, 2, P + ".singleTransitions." + std::to_string(k));
    singleFinalNorm(f.preSingle, rows);
    float* sn = scratch<float>("pre.sn", rows * Cs);
    singleCondEmbeddingNorm(f.preSingle, sn, rows, Cs);
    linear<float, float>(sn, f.preSnProj, rows, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  releaseScratch({ "pre.lv", "pre.e", "pre.en", "pre.proj", "pre.sn" });
  scratch<float>("dc.single", (size_t)n * Cs); scratch<float>("dn.snProj", (size_t)n * perToken);   // a step's slices land here
  f.preLevels = levels; f.usePre = true;
  // Like NEON 89061c9f, batch both products over noise levels. Keep a
  // bounded window instead of materializing all 200 levels. The first
  // eager call already produced its own conditioning on the original path.
  f.groupRow = nullptr; f.groupStart = -1;
#ifdef LF_AF3_RING
  static const int group = getenv("AF3_LEVEL_GROUP") ? atoi(getenv("AF3_LEVEL_GROUP")) : 16;
  const size_t width = (size_t)TCACHE.nblocks * 6 * (int)M.meta("diffusion.transformer.channels");
  const size_t padded = (Cs + 8) / 8 * 8;
  const size_t perRow = (width + 2 * padded) * sizeof(half) + 2 * ((padded + 31) / 32 * 32);
  if (group > 1 && group <= 32 && n * (size_t)group <= 14336 && S >= group && n >= 193 && n <= 400 && NS == 5 &&
      fl90::approx && fp8TriHopper() && DIFF_HALF && TCACHE.ready && !splitTokens() && sh::DLO < 0 && !ADA_RAW &&
      GRAPHS && !STAGES && hopperKernels() && tri90::smCount() == 114 &&
      Cs == M.meta("diffusion.transformer.condChannels") &&
      lever("diff.group", (size_t)n * group * perRow, {"dt.gNorm", "dt.gRaw", "dt.cn", "dt.condT", "dt.cond8"})) {
    f.groupSize = group;
    f.groupRow = scratch<unsigned>("pre.groupRow", 1);
  }
#endif
  // Avoid storing the entire schedule of transformer products: held for the schedule they
  // were rows x 24 blocks x 6C halves - 3.0 GB at 68 tokens x 200 steps, 2.3 at 525 x 25 - for 2% of
  // the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at 68 x 25, and a LOSS at 262 and 525
  // (71.5 against 69.9 ms, 101.3 against 98.1), interleaved on an A100.
}
// D(x; sigma): positions [NS][tokens*dense][3] in, the denoised positions out.
// several GPUs, the diffusion's tokens split: the atom subsets holding this rank's tokens' atoms ([s0, s1)), and the
// reach of one atom block's key window in subsets (a subset's keys are query rows of its neighbours) - so a rank runs
// its encoder and decoder blocks on its own subsets and a halo of `reach` a block, with nothing exchanged inside them
struct AtomRange { int s0, s1, reach; };
inline AtomRange atomRangeFor(int tlo, int thi) {
  AtomShape sh = atomShape();
  const int* t2q = M.i("batch.tokenAtomsToQueries.indices"); const float* t2qm = M.f("batch.tokenAtomsToQueries.mask");
  const size_t q1 = (size_t)sh.subsets * sh.queries;
  long qmin = -1, qmax = -1;
  for (size_t q = 0; q < q1; ++q)
    if (t2qm[q] != 0 && t2q[q] >= tlo * sh.dense && t2q[q] < thi * sh.dense) { if (qmin < 0) qmin = (long)q; qmax = (long)q; }
  static LF_TLS int reach = -1;
  if (reach < 0) {
    const int* q2k = M.i("batch.queriesToKeys.indices"); const float* q2km = M.f("batch.queriesToKeys.mask");
    reach = 0;
    for (int s = 0; s < sh.subsets; ++s)
      for (int k = 0; k < sh.keys; ++k) {
        const size_t i = (size_t)s * sh.keys + k;
        if (q2km[i] != 0) reach = std::max(reach, std::abs(q2k[i] / sh.queries - s));
      }
  }
  if (qmin < 0) return { 0, 1, reach };       // (no atoms here: one subset, computed and unread)
  return { (int)(qmin / sh.queries), (int)(qmax / sh.queries) + 1, reach };
}
// every other rank's tokens' rows of a per-atom tensor ([tokens * dense][3] f32), read straight from it
__global__ void gatherAtomRowsK(PeerAct pa, float* __restrict__ x, int n, int dense) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * dense * 3) return;
  const int token = (int)((t / ((size_t)dense * 3) + pa.lo[pa.rank]) % n);       // (from this rank's own tokens)
  int r = 0;
  while (r + 1 < pa.world && token >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  const size_t at = (size_t)token * dense * 3 + t % ((size_t)dense * 3);
  x[at] = pa.p[r][at];
}
// The sampler bridge supplies already scaled coordinates and consumes
// the projected decoder update directly, before the dense gather.
inline float* denoiseCore(DiffusionFold& f, const float* positionsNoisy, float noiseLevel, bool bridge) {
  int n = f.n, dense = (int)M.meta("batch.dense");
  size_t atoms = (size_t)n * dense, total = atoms * NS;
  stage(nullptr);
  Conditioning cond;
  if (f.usePre) cond = { scratch<float>("dc.single", (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels")), DCACHE.pair };
  else cond = diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, noiseLevel, n);
  stage("d.conditioning");
  dtap("conditioning.single", cond.single, (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels"));
  dtap("conditioning.pair", cond.pair, (size_t)n * n * (int)M.meta("diffusion.conditioning.pairChannels"));
  const float* atomMask = Fdev("batch.predDenseAtomMask");
  const float* scaled = positionsNoisy;
  if (!bridge) {
    float* buffer = scratch<float>("dn.scaled", total * 3);
    scalePositionsK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, atomMask, buffer, total, atoms, noiseParams);
    scaled = buffer;
  }
  // (the tokens split: the atom blocks on this rank's subsets and their halo - the encoder's wide enough that the
  // decoder's halo is right after it, the decoder's that this rank's own subsets are)
  const bool tok = splitTokens();
  AtomRange ar{};
  if (tok) {
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    ar = atomRangeFor(tlo, thi);
    const int halo = ar.reach * (int)(f.enc.blocks.size() + f.dec.blocks.size()), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  int Cs = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  float* snProj = scratch<float>("dn.snProj", (size_t)n * perToken);
  if (!f.usePre) {
    float* sn = scratch<float>("dn.sn", (size_t)n * Cs);
    singleCondEmbeddingNorm(cond.single, sn, n, Cs);
    linear<float, float>(sn, snProj, n, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out");
  // The step on TWO STREAMS (common.cuh's Side) where its work is independent - the same kernels on the same numbers, so the
  // fold is byte-identical (checked on the family's eleven models):
  // 1: the token transformer's conditioning projections beside the atom encoder, which reads neither of them;
  // 2: in a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3), the transition beside the
  //    attention - the two halves of the block were a chain of eight launches, each bound by its latency, not by the card.
  // On an RTX PRO 6000 (188 SMs, most of them idle under any one of these kernels), the diffusion: Chai-1 158.7 -> 128.0 ms
  // at 128 tokens, 203.3 -> 172.4 at 256, 239.0 -> 198.2 at 384, 306.3 -> 250.8 at 512, 542.1 -> 446.8 at 1,024;
  // RoseTTAFold 3 232.3 -> 199.8, 296.1 -> 236.6, 342.4 -> 284.0, 439.1 -> 348.1, 766.3 -> 607.5; Boltz-2 1.5-2% and
  // Protenix-2 ~1% (the first form alone); AlphaFold 3 level (its conditioning is e4m3 and short there).
  // On by default on sm_12x - measured there only; AF3_FORK=0/1/2/3 chooses the forms on any card.
  // (...and on a Hopper card: a GH200's diffusion for Chai-1 152.9 -> 129.7 ms at 256 tokens and 200.7 -> 177.9 at 512; Boltz-2
  // and Protenix-2 -0.5%; AlphaFold 3 level (196.7 / 197.5, 252.6 / 253.5); folds byte-identical)
  static const int forkOn = getenv("AF3_FORK") ? atoi(getenv("AF3_FORK")) : (ccMajor() == 12 || hopperKernels()) ? 3 : 0;
  // (only in the captured step: the eager first one times its GEMM kernels, alone on the card)
  const bool sideOk = sideForCapture(forkOn != 0 && DIFF_HALF && !tok && !needTap && sh::DLO < 0);
  dtRows = f.usePre ? f.groupRow : nullptr;
  const bool fork = (forkOn & 1) && sideOk && !dtRows;
  DT_FORK = (forkOn & 2) && sideOk;
  if (fork) {
    CK(cudaEventRecord(sideStream().ev[0], STREAM));
    Side side(sideStream().ev[0], sideStream().ev[1]);
    DT_PHASE = 1;
    diffusionTransformer<half>(nullptr, cond.single, f.seqMask, n);
    DT_PHASE = 0;
    side.join(false);
  }
  encoderStep("diffusion.encoder", f.enc, scaled, needTap ? nullptr : snProj); stage("d.encoder");
  if (fork) { CK(cudaStreamWaitEvent(STREAM, sideStream().ev[1], 0)); DT_PHASE = 2; }
  if (dtRows) DT_PHASE = 2;
  ATOM_S0 = ATOM_S1 = 0;
  size_t rows = (size_t)n * NS, np = (size_t)n * perToken, rp = rows * perToken;
  float* act = needTap ? scratch<float>("dn.act", rp) : f.enc.tokenAct;
  if (needTap) {
    dtap("encoder.tokenAct", f.enc.tokenAct, rp);
    copyAddBroadcastK<<<blocks((np & 3) == 0 ? (rp >> 2) : rp), 256, 0, STREAM>>>(f.enc.tokenAct, snProj, act, np, rp);
  }
  dtap("transformer.act", act, rp);
  if (DIFF_HALF) diffusionTransformer<half>(act, cond.single, f.seqMask, n);
  else diffusionTransformer<float>(act, cond.single, f.seqMask, n);
  DT_PHASE = 0; DT_FORK = false; dtRows = nullptr;
  stage("d.transformer");
  dtap("transformer.out", act, rows * perToken);
  float* actn = needTap ? scratch<float>("dn.actn", rows * perToken) : act;
  layerNormSlow(act, actn, rows, perToken, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"));
  if (tok) {
    const int halo = ar.reach * (int)f.dec.blocks.size(), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  float* upd = atomDecoder(actn, f.enc, f.dec, bridge);
  ATOM_S0 = ATOM_S1 = 0;
  if (bridge) return upd;
  if (tok) {                     // every rank's tokens' atoms' updates
    mg::Shared& uS = mg::shared("sh.dn.upd", atoms * 3 * 4);
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    if (thi > tlo) pushRowsF32K<<<blocks((size_t)(thi - tlo) * dense * 3 * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(uS, n), upd,
                                                                                                         (size_t)dense * 3);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)uS.local; }
    gatherAtomRowsK<<<blocks(atoms * 3), 256, 0, STREAM>>>(pa, upd, n, dense);
    mg::fence();
  }
  stage("d.decoder");
  dtap("decoder.update", upd, total * 3);
  float* out = scratch<float>("dn.out", total * 3);
  denoiseOutK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, upd, atomMask, out, total, atoms, noiseParams);
  return out;
}
__global__ void stepPreCopyK(float* __restrict__ dstNoise, const float* __restrict__ srcNoise,
                             float4* __restrict__ dstSingle, const float4* __restrict__ srcSingle, size_t nSingle4,
                             float4* __restrict__ dstSnProj, const float4* __restrict__ srcSnProj, size_t nSnProj4, unsigned* offset, unsigned row) {
  if (offset && !blockIdx.x && !threadIdx.x) *offset = row;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0 && srcNoise) *dstNoise = *srcNoise;
  if (t < nSingle4) dstSingle[t] = srcSingle[t];
  if (t < nSnProj4) dstSnProj[t] = srcSnProj[t];
}
// One denoiser call. After a first (allocating) call the step is captured as a CUDA graph and
// replayed: about 300 small launches become one.
// With `deviceLevel`, the noise level is read from device memory, so a caller can enqueue steps
// without waiting on the host.
inline float* denoiseStep(DiffusionFold& f, const float* positionsNoisy, float noiseLevel,
                          const float* deviceLevel = nullptr, bool bridge = false) {
  if (!f.preWanted.empty() && f.calls >= 1) { std::vector<float> l; l.swap(f.preWanted); precomputeNow(f, l); }
  if (f.usePre) {           // this step's precomputed conditioning, into the buffers the step reads
    auto at = std::find(f.preLevels.begin(), f.preLevels.end(), noiseLevel);
    if (at == f.preLevels.end()) { fprintf(stderr, "noise level %g was not precomputed\n", noiseLevel); lfExit(1); }
    size_t s = at - f.preLevels.begin(), n = f.n;
    int Cs = (int)M.meta("diffusion.conditioning.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
    size_t nSingle = n * Cs, nSnProj = n * perToken;
    float* dcSingle = scratch<float>("dc.single", nSingle);
    float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
    unsigned row = 0;
    if (f.groupRow) {
      // Batch exactly the next group of level-dependent input projections.
      if (f.groupStart < 0 || (int)s < f.groupStart || (int)s >= f.groupStart + f.groupSize) {
        f.groupStart = (int)s;
        const int count = std::min(f.groupSize, (int)(f.preLevels.size() - s));
        DT_PHASE = 1;
        diffusionTransformer<half>(nullptr, f.preSingle + s * nSingle, f.seqMask, n * count);
        DT_PHASE = 0;
      }
      row = (s - f.groupStart) * n;
    }
    if (deviceLevel && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(noiseLevel);
      size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      stepPreCopyK<<<blocks(mx4), 256, 0, STREAM>>>(
        noiseParams, deviceLevel,
        reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(f.preSingle + s * nSingle), nS4,
        reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(f.preSnProj + s * nSnProj), nP4, f.groupRow, row);
    } else {
      if (deviceLevel) {
        if (!noiseParams) setNoise(noiseLevel);
        CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
      } else setNoise(noiseLevel);
      if (f.groupRow) CK(cudaMemcpyAsync(f.groupRow, &row, sizeof row, cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dcSingle, f.preSingle + s * nSingle, nSingle * 4, cudaMemcpyDeviceToDevice, STREAM));
      CK(cudaMemcpyAsync(dnSnProj, f.preSnProj + s * nSnProj, nSnProj * 4, cudaMemcpyDeviceToDevice, STREAM));
    }
  } else if (deviceLevel) {
    if (!noiseParams) setNoise(noiseLevel);
    CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
  } else setNoise(noiseLevel);
  // A shape's first call runs eagerly and allocates; only a shape that has run so is captured, since a capture can
  // neither grow a buffer nor make one (12 samples over three seeds came as batches of two sizes, and the second
  // size's capture died asking for dn.scaled)
  const bool newShape = positionsNoisy != f.eagerInput || NS != f.eagerNs;
  const bool capture = !f.graph || positionsNoisy != f.graphInput || NS != f.graphNs || bridge != f.graphBridge;
  if (!GRAPHS || STAGES || f.calls++ == 0 || (newShape && capture)) {
    f.eagerInput = positionsNoisy; f.eagerNs = NS;
    return denoiseCore(f, positionsNoisy, noiseLevel, bridge);
  }
  if (capture) {     // (a batch of another size: its own graph)
    if (f.graph) CK(cudaGraphExecDestroy(f.graph));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    f.graphOutput = denoiseCore(f, positionsNoisy, noiseLevel, bridge);
    CK(cudaStreamEndCapture(STREAM, &g));
    CK(cudaGraphInstantiate(&f.graph, g, 0));
    CK(cudaGraphDestroy(g));
    f.graphInput = positionsNoisy; f.graphNs = NS; f.graphBridge = bridge;
  }
  CK(cudaGraphLaunch(f.graph, STREAM));
  return f.graphOutput;
}
inline float* denoise(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                      const float* seqMask, const float* positionsNoisy, float noiseLevel) {
  DiffusionFold f = prepareDiffusion(trunkSingle, trunkPair, targetFeat, seqMask, (int)M.meta("batch.tokens"));
  return denoiseStep(f, positionsNoisy, noiseLevel);
}

// OpenDDE's structural tokens. The trunk runs on residues; after it each standard residue becomes a
// backbone and a sidechain token (a ligand atom stays one), the expander maps the trunk's single
// and pair onto those, a four-block refiner runs on them, and the diffusion and OpenDDE's own
// confidence head run in that token space. Transcribed from webgpu/af3/fold.js
// (expandToStructuralTokens), cpu/af3/structure/structural-expander.js and
// webgpu/af3/confidence/opendde-confidence.js. The layout, the structural batch (sbatch.*) and the
// pair features come from the exporter, which runs the page's own structural-tokens.js.
#pragma once
#include "kshard.h"
#include "confidence.cuh"

constexpr int DDE_ROLES = 7;

// The structural batch replaces the residue batch for everything after the trunk: every
// batch.<x> the structural batch carries is swapped with sbatch.<x> (and back, to write the
// structure on residues). The device copies of the swapped fields are dropped with them.
// A structural stage short of room for its own pair - ~4x the trunk's - runs the blocked triangle outright, as the
// template stack does on a trunk short of room (TIGHT_STACK): the whole form's answer (lever "tri.whole") was given
// for the trunk's smaller pair, and OpenDDE at 512 tokens under a T4's 15 GB took its confidence triangle's whole
// planes on it and ran out in the fifth (2026-12-01). With the room kept beside a whole form raised to its pair's
#ifndef LF_DDE_ROOM
#define LF_DDE_ROOM 8      // (18: the trunk's)
#endif
// Short of room is 8 times the structural pair here, where the trunk's 18 counts its MSA stack and templates, which this stage has
// not: from ~1,000 tokens on 80 GB the refiner and the confidence head ran blocked with most of the card free
struct StructuralRoom {
  struct Times { double was = SHORT_PAIR_TIMES; Times() { SHORT_PAIR_TIMES = std::min<double>(was, LF_DDE_ROOM); } ~Times() { SHORT_PAIR_TIMES = was; } } times;
  FloorFor floor; bool clearWhole;
  StructuralRoom(size_t pairs, int C) : floor(pairs, C), clearWhole(shortPair(pairs, C)) {
    if (clearWhole) LEVERS.erase("tri.whole");
  }
  ~StructuralRoom() { if (clearWhole) LEVERS.erase("tri.whole"); }
};
inline void swapBatch() {
  if (M.has("batch.features.cyclicPeriod") != M.has("sbatch.features.cyclicPeriod"))
    lfFailJob("OpenDDE needs cyclicPeriod for both residue and structural tokens");
  std::vector<std::string> keys;
  for (auto& [name, e] : M.index) if (name.rfind("sbatch.", 0) == 0) keys.push_back(name.substr(7));
  for (auto& k : keys) {
    std::string a = "batch." + k, b = "sbatch." + k;
    if (!M.index.count(a)) { M.index[a] = M.index[b]; M.index.erase(b); }
    else std::swap(M.index[a], M.index[b]);
    for (auto* key : {&a, &b}) { WF.erase(*key); WH.erase(*key); WLEN.erase(*key); IDEV.erase(*key); }
  }
  resetTokenCyclicPeriod();     // The current period table belongs to the other batch.
  if (M.has("batch.features.cyclicPeriod")) (void)tokenCyclicPeriod();
  // (the flag is the batch's own: a structure mask with a zero under a residue mask of all ones was passed over in the denoiser - CODEX)
  const float* sm = M.f("batch.seqMask"); const size_t k = M.len("batch.seqMask");
  MASK_ALL_ONES = true;
  for (size_t i = 0; i < k; ++i) if (!(sm[i] > 0)) { MASK_ALL_ONES = false; break; }
}

#if LF_BODY_H
// a structural-stage seam against oracle.structural.stages.<name>, whose token axis the reference
// pads (160 for 6MRR's 130): the first `rows` rows (and, for a [N][N] matrix, columns) compared
inline void structuralTap(const char* name, const float* d, int rows, int cols, bool square = false) {
  std::string k = std::string("oracle.structural.stages.") + name;
  if (!M.has(k)) return;
  int N = (int)M.meta(k + ".shape0");
  std::vector<float> mine = download(d, (size_t)rows * (square ? rows : cols)), theirs;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < (square ? rows : cols); ++j) theirs.push_back(M.f(k)[(size_t)i * (square ? N : cols) + j]);
  printf("  %-24s relRMS %.3e  (%d of the oracle's %d tokens)\n", name, relRms(mine.data(), theirs.data(), mine.size()), rows, N);
}
#endif
struct Structural {
  int n = 0;
  float *single = nullptr, *pair = nullptr, *targetFeat = nullptr, *bias = nullptr;
  float *seqMask = nullptr, *pairMask = nullptr;
  bool pair16 = false;          // `pair` bf16 (the fast path), its readers told so: the refiner's PAIR16, prepareDiffusion
};

#if LF_BODY_H
// targetFeat[parent] + role embedding (the expander's s_inputs), or the parent's single
__global__ void gatherParentK(const float* src, const int* parent, const int* role, const float* roleEmb, float* out,
                              int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int i = (int)(t / C), c = (int)(t % C);
  out[t] = src[(size_t)parent[i] * C + c] + (roleEmb ? roleEmb[(size_t)role[i] * C + c] : 0.f);
}
#else
;
#endif
__global__ void siluK(float* x, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v / (1.f + expf(-v)); }
}
#else
;
#endif
// out = a + b + roleEmb[role]
__global__ void singleStructK(float* out, const float* a, const float* b, const int* role, const float* roleEmb,
                              int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int i = (int)(t / C), c = (int)(t % C);
  out[t] = a[t] + b[t] + roleEmb[(size_t)role[i] * C + c];
}
#else
;
#endif
// where each structural pair stands once they are sorted by the matrix their two roles name, in order within one: the pairs of roles
// (u, v) are u's tokens by v's tokens, so a pair's place is its matrix's first + (i's rank among u's) * (how many v's) + j's rank among v's
__global__ void pairOrderK(int* order, const int* role, const int* rank, const int* count, const int* start, int n)
#if LF_OWN(0)
{
  const size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  const int i = (int)(ij / n), j = (int)(ij % n), u = role[i], v = role[j];
  order[(size_t)start[u * DDE_ROLES + v] + (size_t)rank[i] * count[v] + rank[j]] = (int)ij;
}
#else
;
#endif
// the residue pair under each structural pair, in matrix-group order
__global__ void gatherPairSortedK(const float* pair, const int* order, const int* parent, float* out, int n, int nRes,
                                  int C, size_t rows)
#if LF_OWN(0)
{       // (rows: of `order`, from its pointer - a chunk of it)
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r], i = ij / n, j = ij % n;
    reinterpret_cast<float4*>(out)[t4] = *reinterpret_cast<const float4*>(pair + ((size_t)parent[i] * nRes + parent[j]) * C + c);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r], i = ij / n, j = ij % n;
  out[t] = pair[((size_t)parent[i] * nRes + parent[j]) * C + c];
}
#else
;
#endif
// pair[ij] = gathered + projected + the five boolean-feature embeddings (the false row counts)
template <class PT>
__global__ void scatterPairK(PT* pair, const float* gathered, const float* projected, const int* order,
                             const int* sameParent, const int* twin, const int* prev, const int* next, const int* type,
                             const float* eSame, const float* eTwin, const float* ePrev, const float* eNext,
                             const float* eType, int n, int C, size_t rows)
#if LF_OWN(0)
{
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r];
    float4 g = reinterpret_cast<const float4*>(gathered)[t4];
    float4 p = reinterpret_cast<const float4*>(projected)[t4];
    float4 es = *reinterpret_cast<const float4*>(eSame + sameParent[ij] * C + c);
    float4 et = *reinterpret_cast<const float4*>(eTwin + twin[ij] * C + c);
    float4 ep = *reinterpret_cast<const float4*>(ePrev + prev[ij] * C + c);
    float4 en = *reinterpret_cast<const float4*>(eNext + next[ij] * C + c);
    float4 ey = *reinterpret_cast<const float4*>(eType + type[ij] * C + c);
    const float4 v = make_float4(g.x + p.x + es.x + et.x + ep.x + en.x + ey.x, g.y + p.y + es.y + et.y + ep.y + en.y + ey.y,
                                 g.z + p.z + es.z + et.z + ep.z + en.z + ey.z, g.w + p.w + es.w + et.w + ep.w + en.w + ey.w);
    if constexpr (std::is_same_v<PT, float>) {
      *reinterpret_cast<float4*>(pair + (size_t)ij * C + c) = v;
    } else {
      P162 lo = f2p(v.x, v.y), hi = f2p(v.z, v.w);
      uint2 w; w.x = *reinterpret_cast<uint32_t*>(&lo); w.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(pair + (size_t)ij * C + c) = w;
    }
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r];
  pair[(size_t)ij * C + c] = (PT)(gathered[t] + projected[t] + eSame[sameParent[ij] * C + c] + eTwin[twin[ij] * C + c]
                                + ePrev[prev[ij] * C + c] + eNext[next[ij] * C + c] + eType[type[ij] * C + c]);
}
#else
;
#endif
__global__ void attentionBiasK(float* bias, const int* sameParent, const int* twin, const int* prev, const int* next,
                               const int* type, const float* bSame, const float* bTwin, const float* bPrev,
                               const float* bNext, const float* bType, size_t pairs)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  bias[ij] = bSame[0] * sameParent[ij] + bTwin[0] * twin[ij] + bPrev[0] * prev[ij] + bNext[0] * next[ij]
           + bType[type[ij]];
}
#else
;
#endif

#if LF_STRUCTURAL_FAST && !LF_PAIR_FP16
template <class SrcPT>
__global__ void gatherRoleBlockK(const float* __restrict__ pair, const int* __restrict__ toks,
                                 const int* __restrict__ parent, P16* __restrict__ out,
                                 int startA, int startB, int nB, size_t off, int nRes, int C, size_t cnt)
#if LF_OWN(0)
{
  if ((C & 3) == 0) {
    const size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= cnt * c4) return;
    const size_t r = t4 / c4;
    const int c = (int)(t4 % c4) << 2;
    const size_t idx = off + r;
    const int ia = (int)(idx / (size_t)nB), ib = (int)(idx - (size_t)ia * (size_t)nB);
    const int i = toks[startA + ia], j = toks[startB + ib];
    const size_t srcOff = ((size_t)parent[i] * (size_t)nRes + (size_t)parent[j]) * (size_t)C + (size_t)c;
    if constexpr (std::is_same_v<SrcPT, P16>) {
      reinterpret_cast<uint2*>(out)[t4] = *reinterpret_cast<const uint2*>(reinterpret_cast<const P16*>(pair) + srcOff);
    } else {
      const float4 v = *reinterpret_cast<const float4*>(pair + srcOff);
      const P162 lo = f2p(v.x, v.y), hi = f2p(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&lo); u.y = *reinterpret_cast<const uint32_t*>(&hi);
      reinterpret_cast<uint2*>(out)[t4] = u;
    }
    return;
  }
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t % (size_t)C);
  const size_t idx = off + r;
  const int ia = (int)(idx / (size_t)nB), ib = (int)(idx - (size_t)ia * (size_t)nB);
  const int i = toks[startA + ia], j = toks[startB + ib];
  const size_t srcOff = ((size_t)parent[i] * (size_t)nRes + (size_t)parent[j]) * (size_t)C + (size_t)c;
  out[t] = f1p(pairLd<SrcPT>(pair, srcOff));
}
#else
;
#endif

// (x + x W: the product in f32 and x added to it here. W + I in 16 bits would round the diagonal to 2^-8, and a 16-bit
// product what is left where the two nearly cancel)
__global__ void scatterRoleBlockK(P16* __restrict__ pair, const P16* __restrict__ gathered, const float* __restrict__ projected,
                                  const int* __restrict__ toks, int startA, int startB, int nB, size_t off,
                                  const int* __restrict__ sameParent, const int* __restrict__ twin,
                                  const int* __restrict__ prev, const int* __restrict__ next,
                                  const int* __restrict__ type,
                                  const float* __restrict__ eSame, const float* __restrict__ eTwin,
                                  const float* __restrict__ ePrev, const float* __restrict__ eNext,
                                  const float* __restrict__ eType, int n, int C, size_t cnt)
#if LF_OWN(0)
{
  if ((C & 3) == 0) {
    const size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= cnt * c4) return;
    const size_t r = t4 / c4;
    const int c = (int)(t4 % c4) << 2;
    const size_t idx = off + r;
    const int ia = (int)(idx / (size_t)nB), ib = (int)(idx - (size_t)ia * (size_t)nB);
    const int i = toks[startA + ia], j = toks[startB + ib];
    const size_t ij = (size_t)i * (size_t)n + (size_t)j;
    const uint2 xu = reinterpret_cast<const uint2*>(gathered)[t4];
    const float2 x01 = p2f(*reinterpret_cast<const P162*>(&xu.x)), x23 = p2f(*reinterpret_cast<const P162*>(&xu.y));
    const float4 pf = reinterpret_cast<const float4*>(projected)[t4];
    const float2 p01 = make_float2(x01.x + pf.x, x01.y + pf.y), p23 = make_float2(x23.x + pf.z, x23.y + pf.w);
    const float4 es = *reinterpret_cast<const float4*>(eSame + (size_t)sameParent[ij] * (size_t)C + (size_t)c);
    const float4 et = *reinterpret_cast<const float4*>(eTwin + (size_t)twin[ij] * (size_t)C + (size_t)c);
    const float4 ep = *reinterpret_cast<const float4*>(ePrev + (size_t)prev[ij] * (size_t)C + (size_t)c);
    const float4 en = *reinterpret_cast<const float4*>(eNext + (size_t)next[ij] * (size_t)C + (size_t)c);
    const float4 ey = *reinterpret_cast<const float4*>(eType + (size_t)type[ij] * (size_t)C + (size_t)c);
    const P162 lo = f2p(p01.x + es.x + et.x + ep.x + en.x + ey.x, p01.y + es.y + et.y + ep.y + en.y + ey.y);
    const P162 hi = f2p(p23.x + es.z + et.z + ep.z + en.z + ey.z, p23.y + es.w + et.w + ep.w + en.w + ey.w);
    uint2 w; w.x = *reinterpret_cast<const uint32_t*>(&lo); w.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(pair + ij * (size_t)C + (size_t)c) = w;
    return;
  }
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * (size_t)C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t % (size_t)C);
  const size_t idx = off + r;
  const int ia = (int)(idx / (size_t)nB), ib = (int)(idx - (size_t)ia * (size_t)nB);
  const int i = toks[startA + ia], j = toks[startB + ib];
  const size_t ij = (size_t)i * (size_t)n + (size_t)j;
  pair[ij * (size_t)C + (size_t)c] = f1p(p1f(gathered[t]) + projected[t] + eSame[(size_t)sameParent[ij] * C + c]
      + eTwin[(size_t)twin[ij] * C + c] + ePrev[(size_t)prev[ij] * C + c]
      + eNext[(size_t)next[ij] * C + c] + eType[(size_t)type[ij] * C + c]);
}
#else
;
#endif

#endif

// The expander and the refiner. Reads the residue batch (call before swapBatch).
// parkTrunk: the residue trunk's pair (parkBytes long) - read by the expander alone. The refiner, the diffusion and the
// sampler run on the structural pair, and the confidence head (af3.cu) brings it back where it finds it parked
inline Structural expandStructural(const float* trunkSingle, const float* trunkPair, const float* targetFeat, int nRes,
                                   bool fast, float** parkTrunk = nullptr, size_t parkBytes = 0, cudaEvent_t expanded = nullptr) {
  const std::string E = "expander.";
  Structural s;
  s.n = (int)M.meta("sbatch.tokens", 0);
  int n = s.n;
  int F = (int)M.meta(E + "singleInputChannels"), Cs = (int)M.meta(E + "singleChannels"), C = (int)M.meta(E + "pairChannels");
  if ((int)M.meta(E + "roles") != DDE_ROLES) { fprintf(stderr, "the expander has %d roles, not 7\n", (int)M.meta(E + "roles")); lfExit(1); }
  size_t pairs = (size_t)n * n;
  // the seven roles' counts, each matrix's first pair and a token's rank among its role's: the pairs are sorted from these on the card
  // (sorting n^2 of them here and sending them up kept it waiting). Checked before any kernel reads through them
  constexpr int NK = DDE_ROLES * DDE_ROLES;
  if (n <= 0 || pairs > (size_t)INT_MAX || !M.has("structural.role") || !M.has("structural.parent") ||
      M.len("structural.role") < (size_t)n || M.len("structural.parent") < (size_t)n)
    lfFailJob("the structural tokens (" + std::to_string(n) + ") do not fit their roles and parents");
  const int *hr = M.i("structural.role"), *hp = M.i("structural.parent");
  if (!M.has("sbatch.seqMask") || M.len("sbatch.seqMask") < (size_t)n) lfFailJob("the structural tokens have no mask of their length");
  for (const char* k : { "sameParent", "twin", "prevBackbone", "nextBackbone", "rolePairType" })
    if (!M.has(std::string("structural.") + k) || M.len(std::string("structural.") + k) < pairs)
      lfFailJob(std::string("the structural tokens' ") + k + " is not one entry a pair");
  std::vector<int> table(DDE_ROLES + NK + 1 + (size_t)n, 0);
  int *count = table.data(), *start = count + DDE_ROLES, *rank = start + NK + 1;
  for (int i = 0; i < n; ++i) {
    if (hr[i] < 0 || hr[i] >= DDE_ROLES || hp[i] < 0 || hp[i] >= nRes)
      lfFailJob("structural token " + std::to_string(i) + ": role " + std::to_string(hr[i]) + ", parent " + std::to_string(hp[i]) + " of " + std::to_string(nRes));
    rank[i] = count[hr[i]]++;
  }
  for (int k = 0; k < NK; ++k) start[k + 1] = start[k] + count[k / DDE_ROLES] * count[k % DDE_ROLES];
  struct StructuralGuard {
    Structural& s; float* tmp = nullptr; bool commit = false;
    ~StructuralGuard() noexcept {
      if (commit) return;
      (void)cudaStreamSynchronize(STREAM);
      for (float* p : {tmp, s.single, s.pair, s.targetFeat, s.bias, s.seqMask, s.pairMask})
        if (p) (void)lfFree(p);
    }
  } sGuard{s};
  StructuralRoom roomHere(pairs, C);     // (short of room for the structural pair: the blocked triangle - above)
  const int* parent = Idev("structural.parent"); const int* role = Idev("structural.role");
  // s_inputs and the single
  s.targetFeat = dalloc((size_t)n * F);
  gatherParentK<<<blocks((size_t)n * F), 256, 0, STREAM>>>(targetFeat, parent, role, W(E + "singleInputRoleEmbedding"),
                                                          s.targetFeat, n, F);
  float* ps = scratch<float>("st.parentSingle", (size_t)n * Cs);
  gatherParentK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(trunkSingle, parent, role, nullptr, ps, n, Cs);
  float* ln = scratch<float>("st.ln", (size_t)n * Cs);
  layerNorm2<float, float>(ps, ln, n, Cs, E + "singleSplitNormScale", E + "singleSplitNormOffset");
  float* hidden = scratch<float>("st.hidden", (size_t)n * 2 * Cs);
  linear<float, float>(ln, hidden, n, Cs, 2 * Cs, E + "singleSplit1");
  siluK<<<blocks((size_t)n * 2 * Cs), 256, 0, STREAM>>>(hidden, (size_t)n * 2 * Cs);
  float* proj = scratch<float>("st.proj", (size_t)n * Cs);
  linear<float, float>(hidden, proj, n, 2 * Cs, Cs, E + "singleSplit2");
  s.single = dalloc((size_t)n * Cs);
  singleStructK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(s.single, ps, proj, role, W(E + "singleRoleEmbedding"), n, Cs);
  structuralTap("expander.targetFeat", s.targetFeat, n, F);
  structuralTap("expander.single", s.single, n, Cs);
  if (lenW(E + "pairBlockProj") != (size_t)DDE_ROLES * DDE_ROLES * C * C) { fprintf(stderr, "pairBlockProj is not 49 x C x C\n"); lfExit(1); }
  // the structural pair in bf16 on the fast path, as the trunk's (PAIR16): half the bytes of the stage's largest tensor -
  // 18 GB of 36 at 4,204 structural tokens (OpenDDE-v2's CASP17 9yrq) - and the refiner's blocks on their bf16 forms
  s.pair16 = fast;
  s.pair = dalloc(fast ? (pairs * C + 1) / 2 : pairs * C);
  const int *sp = Idev("structural.sameParent"), *tw = Idev("structural.twin"), *pv = Idev("structural.prevBackbone"),
            *nx = Idev("structural.nextBackbone"), *ty = Idev("structural.rolePairType");
#if LF_STRUCTURAL_FAST && !LF_PAIR_FP16
  const bool trunkPair16 = fast && TRUNK_PAIR16;
  bool fastExpandDone = false;
  if (fast && bf16Tensor()) {
    const __nv_bfloat16* wBlocks = Wbf(E + "pairBlockProj");
    {
      // O(n) 7-bucket role grouping -> Cartesian (rA, rB) blocks: zero O(n^2) sort, zero dOrder,
      // at most 256 MiB of work buffers (12.3 GB in f32 before, at 1,000 residues), bf16 products with an f32 result
      int roleStart[DDE_ROLES + 1] = {};
      for (int r = 0; r < DDE_ROLES; ++r) roleStart[r + 1] = roleStart[r] + count[r];
      std::vector<int> toks(n);
      for (int i = 0; i < n; ++i) toks[roleStart[hr[i]] + rank[i]] = i;
      int* dToks = scratch<int>("st.toks", n);
      CK(cudaMemcpyAsync(dToks, toks.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      size_t maxBlock = 0;
      for (int rA = 0; rA < DDE_ROLES; ++rA)
        for (int rB = 0; rB < DDE_ROLES; ++rB)
          maxBlock = std::max(maxBlock, (size_t)count[rA] * (size_t)count[rB]);
      const size_t per = std::max<size_t>(1, std::min(maxBlock, ((size_t)256 << 20) / (6 * (size_t)C)));      // (2 + 4 bytes a channel)
      P16* gathered = scratch<P16>("st.gathered16", per * (size_t)C);
      float* projected = scratch<float>("st.projected16", per * (size_t)C);
      const float one = 1.f, zero = 0.f;
      const float *eSame = W(E + "sameParentEmbedding"), *eTwin = W(E + "sameResidueTwinEmbedding"),
                  *ePrev = W(E + "prevBbChainEmbedding"), *eNext = W(E + "nextBbChainEmbedding"),
                  *eType = W(E + "rolePairTypeEmbedding");
      for (int rA = 0; rA < DDE_ROLES; ++rA) {
        const int nA = count[rA];
        if (!nA) continue;
        for (int rB = 0; rB < DDE_ROLES; ++rB) {
          const int nB = count[rB];
          if (!nB) continue;
          const int k = rA * DDE_ROLES + rB;
          const size_t cntTot = (size_t)nA * (size_t)nB;
          for (size_t off = 0; off < cntTot; off += per) {
            const size_t cnt = std::min(per, cntTot - off);
            const size_t grid = (C & 3) == 0 ? (cnt * (size_t)(C >> 2)) : (cnt * (size_t)C);
            if (trunkPair16)
              gatherRoleBlockK<P16><<<blocks(grid), 256, 0, STREAM>>>(trunkPair, dToks, parent, gathered, roleStart[rA], roleStart[rB], nB, off, nRes, C, cnt);
            else
              gatherRoleBlockK<float><<<blocks(grid), 256, 0, STREAM>>>(trunkPair, dToks, parent, gathered, roleStart[rA], roleStart[rB], nB, off, nRes, C, cnt);
            CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)cnt, C, &one,
                            wBlocks + (size_t)k * (size_t)C * (size_t)C, CUDA_R_16BF, C,
                            gathered, CUDA_R_16BF, C, &zero, projected, CUDA_R_32F, C,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            scatterRoleBlockK<<<blocks(grid), 256, 0, STREAM>>>(
                reinterpret_cast<P16*>(s.pair), gathered, projected, dToks, roleStart[rA], roleStart[rB], nB, off,
                sp, tw, pv, nx, ty, eSame, eTwin, ePrev, eNext, eType, n, C, cnt);
          }
        }
      }
      releaseScratch({ "st.gathered16", "st.projected16", "st.toks" });
      fastExpandDone = true;
    }
  }
  if (!fastExpandDone) {
    const float* tp32 = trunkPair;
    float*& tmpTp32 = sGuard.tmp;
    if (trunkPair16) {
      const size_t tc = (size_t)nRes * (size_t)nRes * (size_t)C;
      tmpTp32 = dalloc(tc);
      fromBf16K<<<blocks(tc), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(trunkPair), tmpTp32, tc);
      tp32 = tmpTp32;
    }
    int* dOrder = scratch<int>("st.order", pairs);
    int* dTable = scratch<int>("st.table", table.size());
    CK(cudaMemcpyAsync(dTable, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    pairOrderK<<<blocks(pairs), 256, 0, STREAM>>>(dOrder, role, dTable + DDE_ROLES + NK + 1, dTable, dTable + DDE_ROLES, n);
    const size_t per = lever("struct.whole", 2 * pairs * C * 4) ? pairs : std::max<size_t>(1, CHUNK / C);
    float* gathered = scratch<float>("st.gathered", per * C);
    float* projected = scratch<float>("st.projected", per * C);
    for (size_t a = 0; a < pairs; a += per) {
      size_t cnt = std::min(per, pairs - a);
      gatherPairSortedK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(tp32, dOrder + a, parent, gathered, n, nRes, C, cnt);
      for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) {
        size_t lo = std::max<size_t>(start[k], a), hi = std::min<size_t>(start[k + 1], a + cnt);
        if (lo >= hi) continue;
        std::string w = E + "pairBlockProj#" + std::to_string(k);
        if (!WF.count(w)) viewWeight(w, W(E + "pairBlockProj") + (size_t)k * C * C, (size_t)C * C);
        linear<float, float>(gathered + (lo - a) * C, projected + (lo - a) * C, hi - lo, C, C, w);
      }
      auto scatter = [&](auto* out) {
        scatterPairK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(out, gathered, projected, dOrder + a, sp, tw, pv, nx, ty,
          W(E + "sameParentEmbedding"), W(E + "sameResidueTwinEmbedding"), W(E + "prevBbChainEmbedding"),
          W(E + "nextBbChainEmbedding"), W(E + "rolePairTypeEmbedding"), n, C, cnt);
      };
      if (s.pair16) scatter(reinterpret_cast<P16*>(s.pair)); else scatter(s.pair);
    }
    releaseScratch({ "st.gathered", "st.projected", "st.order", "st.table" });
    if (tmpTp32) { CK(lfFree(tmpTp32)); tmpTp32 = nullptr; }
  }
  s.bias = dalloc(pairs);
  attentionBiasK<<<blocks(pairs), 256, 0, STREAM>>>(s.bias, sp, tw, pv, nx, ty, W(E + "attnBiasSameParent"),
    W(E + "attnBiasSameResidueTwin"), W(E + "attnBiasPrevBbChain"), W(E + "attnBiasNextBbChain"),
    W(E + "attnBiasRolePairType"), pairs);
  structuralTap("expander.attnBias", s.bias, n, n, true);
#else
  // the pair: each structural pair through the matrix its two roles name (49 of them), as one
  // GEMM per matrix over the pairs sorted by it
  int* dOrder = scratch<int>("st.order", pairs);
  int* dTable = scratch<int>("st.table", table.size());
  CK(cudaMemcpyAsync(dTable, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  pairOrderK<<<blocks(pairs), 256, 0, STREAM>>>(dOrder, role, dTable + DDE_ROLES + NK + 1, dTable, dTable + DDE_ROLES, n);
  // the sorted pairs whole, or - where two f32 [pairs, C] work buffers do not fit beside the pair they build (12.2 GB
  // each at 1450 residues) - in chunks of the sorted order, each role's GEMM over its part of the chunk (a GEMM of
  // other rows may round differently, so only there)
  const size_t per = lever("struct.whole", 2 * pairs * C * 4) ? pairs : std::max<size_t>(1, CHUNK / C);
  float* gathered = scratch<float>("st.gathered", per * C);
  float* projected = scratch<float>("st.projected", per * C);
  for (size_t a = 0; a < pairs; a += per) {
    size_t cnt = std::min(per, pairs - a);
    gatherPairSortedK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(trunkPair, dOrder + a, parent, gathered, n, nRes, C, cnt);
    for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) {
      size_t lo = std::max<size_t>(start[k], a), hi = std::min<size_t>(start[k + 1], a + cnt);
      if (lo >= hi) continue;
      std::string w = E + "pairBlockProj#" + std::to_string(k);
      if (!WF.count(w)) viewWeight(w, W(E + "pairBlockProj") + (size_t)k * C * C, (size_t)C * C);
      linear<float, float>(gathered + (lo - a) * C, projected + (lo - a) * C, hi - lo, C, C, w);
    }
    auto scatter = [&](auto* out) {
      scatterPairK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(out, gathered, projected, dOrder + a, sp, tw, pv, nx, ty,
        W(E + "sameParentEmbedding"), W(E + "sameResidueTwinEmbedding"), W(E + "prevBbChainEmbedding"),
        W(E + "nextBbChainEmbedding"), W(E + "rolePairTypeEmbedding"), n, C, cnt);
    };
    if (s.pair16) scatter(reinterpret_cast<P16*>(s.pair)); else scatter(s.pair);
  }
  s.bias = dalloc(pairs);
  attentionBiasK<<<blocks(pairs), 256, 0, STREAM>>>(s.bias, sp, tw, pv, nx, ty, W(E + "attnBiasSameParent"),
    W(E + "attnBiasSameResidueTwin"), W(E + "attnBiasPrevBbChain"), W(E + "attnBiasNextBbChain"),
    W(E + "attnBiasRolePairType"), pairs);
  structuralTap("expander.attnBias", s.bias, n, n, true);
  // the two f32 [pairs, C] work buffers read by nothing past the scatter: given back before the refiner, whose
  // pairformer blocks over the same structural pair need the room (9.8 GB each at 1300 residues, 2530 subtokens,
  // which is what the refiner's triangle ran out beside) - cheap through the scratch pool
  releaseScratch({ "st.gathered", "st.projected", "st.order", "st.table" });
#endif
  // ...and on a card short of room the residue trunk's pair waits in host memory from here to the confidence head:
  // read by nothing until then, it sat beside the refiner's structural pair - 5.1 GB of bf16 at 2,234 residues,
  // OpenDDE-v2's widest, where the structural pair and the refiner's triangle are the fold's peak
  if (parkTrunk && *parkTrunk && parkWorthIt("struct.trunkPairOnCard", parkBytes)) parkToHost(*parkTrunk, parkBytes);
  // the masks, from the structural batch's own seq mask
  s.seqMask = dalloc(n); s.pairMask = dalloc(pairs);
  const float* hSeqMask = M.f("sbatch.seqMask");
  CK(cudaMemcpyAsync(s.seqMask, hSeqMask, n * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(s.seqMask, s.pairMask, n);
  stage("structural.expand");
  if (expanded) CK(cudaEventRecord(expanded, STREAM));
  // the refiner: four pairformer blocks, each adding the expander's attention bias
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  struct Pair16Scope { bool was; explicit Pair16Scope(bool on) : was(PAIR16) { PAIR16 = on; } ~Pair16Scope() { PAIR16 = was; } };
  Pair16Scope p16(s.pair16);
#if LF_STRUCTURAL_FAST
  struct MaskOnesScope {
    bool was;
    explicit MaskOnesScope(const float* sm, int n) : was(MASK_ALL_ONES) {
      bool all = true;
      for (int i = 0; i < n; ++i) if (!(sm[i] > 0.f)) { all = false; break; }
      MASK_ALL_ONES = all;
    }
    ~MaskOnesScope() { MASK_ALL_ONES = was; }
  } maskOnesScope(hSeqMask, n);
  struct RefinerForkScope {
    bool on, prevFork, prevEager;
    explicit RefinerForkScope(bool enable) : on(enable), prevFork(ST_FORK), prevEager(ST_EAGER_LOOP) {
      if (on) { ST_FORK = true; ST_EAGER_LOOP = true; }
    }
    ~RefinerForkScope() {
      if (on) {
        if (tin90::LNH.want) tin90::lnhStandalone();
        ST_FORK = prevFork; ST_EAGER_LOOP = prevEager; singleTrackJoin();
        releaseScratch({ "st.pl.side" });
      }
    }
  };
  int nb = 0; while (M.has("refiner.blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
  bool hasOracleTap = false;
  for (int k = 0; k < nb && !hasOracleTap; ++k)
    hasOracleTap = M.has("oracle.structural.stages.refiner.block" + std::to_string(k) + ".single");
  // Hopper's 132-SM persistent pair kernels (streamRows16 / ginw90 / tinw90) contend with a concurrent side-stream
  // singleTrack (+0.7..+1.0% refine on H100); keep eager ST_FORK overlap on non-Hopper cards where it hides cleanly.
  RefinerForkScope forkScope(fast && s.pair16 && !hopperKernels() && nb > 1 && mg::WORLD == 1 && !STAGES && !hasOracleTap && !shortPair(pairs, C));
#if LF_ADA384_ON
  ada384::loopStart();
#endif
  for (int k = 0; k < nb; ++k) {
    std::string B = "refiner.blocks." + std::to_string(k);
#if LF_ADA384_ON
    if (k + 1 < nb) ada384::NEXT_B = "refiner.blocks." + std::to_string(k + 1);
#endif
    if (fast) pairformerBlockAt<half>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    else pairformerBlockAt<float>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    structuralTap(("refiner.block" + std::to_string(k) + ".single").c_str(), s.single, n, Cs);
  }
#if LF_ADA384_ON
  ada384::loopStart();
#endif
#else
  for (int k = 0; M.has("refiner.blocks." + std::to_string(k) + ".singleChannels"); ++k) {
    std::string B = "refiner.blocks." + std::to_string(k);
    if (fast) pairformerBlockAt<half>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    else pairformerBlockAt<float>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    structuralTap(("refiner.block" + std::to_string(k) + ".single").c_str(), s.single, n, Cs);
  }
#endif
  stage("structural.refine");
  sGuard.commit = true;
  return s;
}

// ---------------------------------------------------------------- OpenDDE's confidence head
// pair + s1[j] + s2[i] + the distance's bin embedding (3.25 A up, 1.25 A bins, the last open) +
// the raw distance's projection, off the per-token coordinates the sampler produced
__global__ void ddePairDistK(const float* coords, float* distOut, int* binOut, int n, int bins)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float sq = 0;
  for (int k = 0; k < 3; ++k) { float d = coords[i * 3 + k] - coords[j * 3 + k]; sq += d * d; }
  float distance = sqrtf(fmaxf(1e-10f, sq));
  int bin = (int)floorf((distance - 3.25f) * 0.8f);
  if (distance < 3.25f) bin = -1;
  if (bin >= bins) bin = bins - 1;
  distOut[ij] = distance;
  binOut[ij] = bin;
}
#else
;
#endif
// Enable BF16 (PAIR16) OpenDDE confidence pairformer by default on bf16Tensor() GPUs (sm_80..sm_120a;
// verified 0.000 A CA/Lig RMSD, pLDDT +/-0.01, pTM/ipTM +/-0.000, LF_SCRATCH_PROOF=2 PASS on A100 & A30).
// Compile with -DLF_DDE_CONF_P16=0 to restore FP32 ddeConfidence pair.
#endif
#ifndef LF_DDE_CONF_P16
#define LF_DDE_CONF_P16 1
#endif
#if LF_BODY_H
template <class SrcT, class DstT>
__global__ void ddePairInitFromK(float* dstPair, const float* srcPair,
                                 const float* __restrict__ s1, const float* __restrict__ s2,
                                 const float* __restrict__ distIn, const int* __restrict__ binIn,
                                 const float* __restrict__ Wd, const float* __restrict__ Wraw, int n, int C)
#if LF_OWN(0)
{
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)n * n * c4) return;
    size_t ij = t4 / c4; int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 p = pairLd4<SrcT>(srcPair, t4 << 2);
    float4 l = *reinterpret_cast<const float4*>(s1 + (size_t)j * C + c);
    float4 r = *reinterpret_cast<const float4*>(s2 + (size_t)i * C + c);
    float4 wr = *reinterpret_cast<const float4*>(Wraw + c);
    float d = distIn[ij]; int bin = binIn[ij];
    float4 wd = bin >= 0 ? *reinterpret_cast<const float4*>(Wd + (size_t)bin * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    p.x += l.x + r.x + wd.x + d * wr.x;
    p.y += l.y + r.y + wd.y + d * wr.y;
    p.z += l.z + r.z + wd.z + d * wr.z;
    p.w += l.w + r.w + wd.w + d * wr.w;
    pairSt4<DstT>(dstPair, t4 << 2, p);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int bin = binIn[ij]; float distance = distIn[ij];
  float v = pairLd<SrcT>(srcPair, t) + s1[(size_t)j * C + c] + s2[(size_t)i * C + c]
          + (bin >= 0 ? Wd[(size_t)bin * C + c] : 0.f) + distance * Wraw[c];
  pairSt<DstT>(dstPair, t, v);
}
#else
;
#endif
__global__ void ddePairInitK(float* pair, const float* s1, const float* s2, const float* distIn, const int* binIn,
                             const float* Wd, const float* Wraw, int n, int C)
#if LF_OWN(0)
{
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)n * n * c4) return;
    size_t ij = t4 / c4; int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 p = reinterpret_cast<const float4*>(pair)[t4];
    float4 l = *reinterpret_cast<const float4*>(s1 + (size_t)j * C + c);
    float4 r = *reinterpret_cast<const float4*>(s2 + (size_t)i * C + c);
    float4 wr = *reinterpret_cast<const float4*>(Wraw + c);
    float d = distIn[ij]; int bin = binIn[ij];
    float4 wd = bin >= 0 ? *reinterpret_cast<const float4*>(Wd + (size_t)bin * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    p.x += l.x + r.x + wd.x + d * wr.x;
    p.y += l.y + r.y + wd.y + d * wr.y;
    p.z += l.z + r.z + wd.z + d * wr.z;
    p.w += l.w + r.w + wd.w + d * wr.w;
    reinterpret_cast<float4*>(pair)[t4] = p;
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int bin = binIn[ij]; float distance = distIn[ij];
  pair[t] += s1[(size_t)j * C + c] + s2[(size_t)i * C + c] + (bin >= 0 ? Wd[(size_t)bin * C + c] : 0.f)
           + distance * Wraw[c];
}
#else
;
#endif
// plddt_weight [slot][c][bin] -> [c][slot * bins + bin], so one GEMM gives every slot's logits
__global__ void slotMajorK(const float* w, float* out, int slots, int C, int bins)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)slots * C * bins) return;
  int b = (int)(t % bins); size_t r = t / bins; int c = (int)(r % C), slot = (int)(r / C);
  out[(size_t)c * slots * bins + slot * bins + b] = w[t];
}
#else
;
#endif
// tokens' coordinates, refined pair and single, s_inputs: all on the structural tokens.
// Returns pLDDT per structural atom slot, PAE/PDE per structural pair, and the per-pair TM terms: the global one (d0
// from `tmTokens`, the residue count pTM is reported over) and AF3's interface one (tmChainK: d0 from the residue
// tokens of the pair's chains, each structural token in its parent residue's chain) - af3.cu gathers both to the
// residue pairs, as af3-any-model gathers the logits before tmscore_adjusted_pae
#endif
struct DdeConfidence { std::vector<float> plddt, pae, pde, tmTerm, tmChain; };
#if LF_BODY_H
inline DdeConfidence ddeConfidence(const float* refinedPair, const float* refinedSingle, const float* sInputs,
                                   const float* coords, const float* seqMask, const float* pairMask, const float* bias,
                                   int n, int dense, int tmTokens, bool consume = false, bool residueTokens = false,
                                   bool needPde = true, bool pair16 = false, bool srcPair16 = false) {
  const std::string P = "ddeConfidence.";
  int C = (int)M.meta(P + "pairChannels"), Cs = (int)M.meta(P + "singleChannels"), F = (int)M.meta(P + "singleInputChannels");
  int bins = (int)M.meta(P + "distanceBins"), paeBins = (int)M.meta(P + "paeBins"), pdeBins = (int)M.meta(P + "pdeBins");
  int slots = (int)M.meta(P + "denseSlots"), PB = (int)M.meta(P + "plddtBins");
  if (slots != dense) { fprintf(stderr, "plddt_weight has %d slots, the batch %d\n", slots, dense); lfExit(1); }
  size_t pairs = (size_t)n * n;
  StructuralRoom roomHere(pairs, C);     // (short of room for the structural pair: the blocked triangle - above)
  float* single = scratch<float>("dc.single", (size_t)n * Cs);
  CK(cudaMemcpyAsync(single, refinedSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  clampK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(single, 512.f, (size_t)n * Cs);
  float* sn = scratch<float>("dc.singleNorm", (size_t)n * Cs);
  layerNorm2<float, float>(single, sn, n, Cs, P + "inputStrunkLnScale", P + "inputStrunkLnOffset");
  // consume: the refined pair worked on in place - the fold's last head, nothing reads it after (the copy is a whole
  // f32 pair, 7.7 GB at 1150 residues). With pair16 (bf16), fused init reads refinedPair directly into bf16 dc.pair
  // (half the bytes) and runs the pairformer blocks under PAIR16 (Hopper/Ampere bf16 pair kernels).
  const bool p16 = LF_DDE_CONF_P16 && pair16 && CONF_HALF && bf16Tensor();
  if (srcPair16 && !p16) { fprintf(stderr, "ddeConfidence: bf16 source pair requires pair16\n"); lfExit(1); }
  const size_t pairFloats = p16 ? ((pairs * C + 1) / 2) : (pairs * C);
  float* pair = (consume && (!p16 || srcPair16)) ? const_cast<float*>(refinedPair) : scratch<float>("dc.pair", pairFloats);
  if (!consume && !p16) CK(cudaMemcpyAsync(pair, refinedPair, pairs * C * 4, cudaMemcpyDeviceToDevice, STREAM));
  float* s12 = scratch<float>("dc.s1", 2 * (size_t)n * C); float *s1 = s12, *s2 = s12 + (size_t)n * C;
  bool s12Cached = false;
  {
    struct DdeS12Cache {
      uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0, C = 0, F = 0;
      const float* si = nullptr; float* dev = nullptr;
    };
    static LF_TLS DdeS12Cache sc;
    static LF_TLS bool scHooked = false;
    if (!scHooked) { FORGET_HOOKS.push_back([] { sc = {}; }); scHooked = true; }
    if (LF_DDE_CONF_P16 && CONF_REUSE && SHARED_SLOT.find("dc.s1") == SHARED_SLOT.end()) {
      if (sc.atomGen == (uint64_t)SCORE_ATOMS_GEN && sc.scratchRel == SCRATCH_RELEASES &&
          sc.n == n && sc.C == C && sc.F == F && sc.si == sInputs && sc.dev == s12) s12Cached = true;
      else sc = { (uint64_t)SCORE_ATOMS_GEN, SCRATCH_RELEASES, n, C, F, sInputs, s12 };
    } else {
      sc = {};
    }
  }
  if (!s12Cached) {
    std::string w2 = concatColumns(P + "s12~stack", 1, {{P + "s1", F * C, false}, {P + "s2", F * C, false}});
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w2), CUDA_R_32F, C,
       (long long)F * C, sInputs, CUDA_R_32F, F, 0, &zero, s12, CUDA_R_32F, C,
       (long long)n * C, 2, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
       F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
  }
  float* dists = scratch<float>("dc.dists", pairs); int* dBins = scratch<int>("dc.bins", pairs);
  ddePairDistK<<<blocks(pairs), 256, 0, STREAM>>>(coords, dists, dBins, n, bins);
  const size_t initGrid = (C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C);
  if (p16) {
    if (srcPair16) ddePairInitFromK<P16, P16><<<blocks(initGrid), 256, 0, STREAM>>>(pair, refinedPair, s1, s2, dists, dBins, W(P + "distance"), W(P + "distanceRaw"), n, C);
    else           ddePairInitFromK<float, P16><<<blocks(initGrid), 256, 0, STREAM>>>(pair, refinedPair, s1, s2, dists, dBins, W(P + "distance"), W(P + "distanceRaw"), n, C);
  } else {
    ddePairInitK<<<blocks(initGrid), 256, 0, STREAM>>>(pair, s1, s2, dists, dBins, W(P + "distance"), W(P + "distanceRaw"), n, C);
  }
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  {
    struct Pair16Scope {
      bool active, was;
      explicit Pair16Scope(bool on) : active(on), was(PAIR16) { if (active) PAIR16 = true; }
      ~Pair16Scope() { if (active) PAIR16 = was; }
    };
    struct ForkScope {
      bool on, prevFork, prevEager;
      explicit ForkScope(bool enable) : on(enable), prevFork(ST_FORK), prevEager(ST_EAGER_LOOP) {
        if (on) { ST_FORK = true; ST_EAGER_LOOP = true; }
      }
      ~ForkScope() {
        if (on) {
          if (tin90::LNH.want) tin90::lnhStandalone();
          ST_FORK = prevFork; ST_EAGER_LOOP = prevEager; singleTrackJoin();
        }
      }
    };
    Pair16Scope scope(p16);
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
    tc5attn2::Conf16Scope tc5Conf16Scope;
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    mpfa12::Conf16Scope mpfa12Conf16Scope;
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_AF3_MAIN_TU)
    mx8to12::Conf16Scope mx8to12Conf16Scope;
#endif
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
    triwa::Conf16Scope triwaConf16Scope;
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    gridwa::Conf16Scope gridwaConf16Scope;
#endif
    int nb = 0; while (M.has(P + "blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
    ForkScope forkScope(p16 && nb > 1 && mg::WORLD == 1 && !STAGES && !bias && !shortPair(pairs, C));
    for (int k = 0; k < nb; ++k) {
      std::string B = P + "blocks." + std::to_string(k);
      if (CONF_HALF) pairformerBlockAt<half>(pair, sn, pairMask, seqMask, n, C, Cs, B, swap, divide, bias);
      else pairformerBlockAt<float>(pair, sn, pairMask, seqMask, n, C, Cs, B, swap, divide, bias);
    }
  }
  // PAE from the pair, PDE from the symmetrised pair; 64 bins over [0, 32], softmax against centres - in blocks of
  // rows (each pair's LayerNorm, projection and expectation are its own, so byte-identical): the symmetrised and the
  // LayerNorm'd pair whole were two more f32 copies of the pair beside it and the refined one, 7.7 GB each at 1150
  // residues (2236 structural tokens), which is what ran out of a 40 GB card
  DdeConfidence out;
  int NB = needPde ? std::max(paeBins, pdeBins) : paeBins;
  const size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(C, NB))));
  float* ln = scratch<float>("dc.ln", R * n * C);
  float* sym = needPde ? scratch<float>("dc.sym", R * n * C) : nullptr;
  float* logits = scratch<float>("dc.logits", R * n * NB);
  float* pde = needPde ? scratch<float>("dc.pde", pairs) : nullptr;
  float* pae = scratch<float>("dc.pae", pairs);
  float* tm = scratch<float>("dc.tm", pairs);
  float* tmc = scratch<float>("dc.tmChain", pairs);
  auto centresFor = [](int nb) {
    std::vector<float> c(nb); for (int b = 0; b < nb; ++b) c[b] = 32.f / nb * (b + 0.5f); return c;
  };
  std::vector<float> pdeC = centresFor(pdeBins), paeC = centresFor(paeBins);
  double d0 = 1.24 * std::cbrt(std::max(tmTokens, 19) - 15.0) - 1.8;     // the TM term per pair off the PAE distribution
  std::vector<float> perBin(paeBins);
  for (int b = 0; b < paeBins; ++b) perBin[b] = (float)(1 / (1 + (double)paeC[b] * paeC[b] / (d0 * d0)));
  std::vector<float> tables;
  tables.insert(tables.end(), pdeC.begin(), pdeC.end());
  tables.insert(tables.end(), paeC.begin(), paeC.end());
  tables.insert(tables.end(), perBin.begin(), perBin.end());
  for (int b = 0; b < PB; ++b) tables.push_back((b + 0.5f) / PB);
  float* dTables = scratch<float>("dc.dPde", tables.size());
  CK(cudaMemcpyAsync(dTables, tables.data(), tables.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  const float* dPde = dTables;
  const float* dPae = dTables + pdeBins;
  const float* dPer = dPae + paeBins;
  const float* dpc  = dPer + paeBins;
  ChainTm ct;
  {   // the residues' chains and live tokens, each structural token in its parent's
    const int nRes = (int)M.meta("batch.tokens");
    const int* parent = M.i("structural.parent"); const int* asym = M.i("batch.asymId"); const float* rseq = M.f("batch.seqMask");
    std::vector<int> chainRes(nRes); for (int r = 0; r < nRes; ++r) chainRes[r] = rseq[r] > 0 ? asym[r] : -1;
    ChainTm residues = chainTmTables(chainRes.data(), rseq, nRes, paeC.data(), paeBins, "dc.res");   // (the tables: residue counts)
    ct = residues;
    if (!residueTokens) {
      std::vector<int> resOf(nRes, -1);
      CK(cudaMemcpy(resOf.data(), residues.chainOf, nRes * sizeof(int), cudaMemcpyDeviceToHost));
      std::vector<int> of(n);
      for (int i = 0; i < n; ++i) of[i] = parent[i] >= 0 && parent[i] < nRes ? resOf[parent[i]] : -1;
      ct.chainOf = scratch<int>("dc.chainOf", n);
      CK(cudaMemcpyAsync(ct.chainOf, of.data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    }
  }
  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t r = std::min(R, (size_t)n - r0), rows = r * n, p0 = r0 * n;
    if (needPde) {
      if (p16) symmetriseRowsK<P16><<<blocks(rows * C), 256, 0, STREAM>>>(pair, sym, p0, rows, n, C);
      else     symmetriseRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(pair, sym, n, C, r0, r);
      layerNorm2<float, float>(sym, ln, rows, C, P + "pdeLnScale", P + "pdeLnOffset");
      linear<float, float>(ln, logits, rows, C, pdeBins, P + "pde");
      expectationK<<<blocks(rows), 256, 0, STREAM>>>(logits, pde + p0, nullptr, rows, pdeBins, dPde, 0, 1.f);
    }
    if (p16) layerNorm2<P16, float>(reinterpret_cast<const P16*>(pair) + p0 * C, ln, rows, C, P + "paeLnScale", P + "paeLnOffset");
    else     layerNorm2<float, float>(pair + p0 * C, ln, rows, C, P + "paeLnScale", P + "paeLnOffset");
    linear<float, float>(ln, logits, rows, C, paeBins, P + "pae");
    if (paeBins == 64) {
      expectationTmChain64K<<<blocks(rows), 256, 0, STREAM>>>(logits, pae + p0, nullptr, rows, p0, n, dPae, tm + p0, dPer, tmc + p0, ct.chainOf, ct.nc, ct.tables);
    } else {
      expectationK<<<blocks(rows), 256, 0, STREAM>>>(logits, pae + p0, nullptr, rows, paeBins, dPae, 0, 1.f, tm + p0, dPer);
      tmChainK<<<blocks(rows), 256, 0, STREAM>>>(logits, tmc + p0, rows, p0, n, paeBins, ct.chainOf, ct.nc, ct.tables);
    }
  }
  // pLDDT per atom: the token's normalised single against the matrix of the atom's dense slot
  std::string wk = P + "plddtWeight~slotMajor";
  if (!WF.count(wk)) {
    float* w = dalloc((size_t)slots * Cs * PB);
    slotMajorK<<<blocks((size_t)slots * Cs * PB), 256, 0, STREAM>>>(W(P + "plddtWeight"), w, slots, Cs, PB);
    deviceWeight(wk, w, (size_t)slots * Cs * PB);
  }
  float* sln = scratch<float>("dc.sln", (size_t)n * Cs);
  layerNorm2<float, float>(sn, sln, n, Cs, P + "plddtLnScale", P + "plddtLnOffset");
  float* pl = scratch<float>("dc.plddtLogits", (size_t)n * slots * PB);
  linear<float, float>(sln, pl, n, Cs, slots * PB, wk);
  float* plddt = scratch<float>("dc.plddt", (size_t)n * slots);
  expectationK<<<blocks((size_t)n * slots), 256, 0, STREAM>>>(pl, plddt, nullptr, (size_t)n * slots, PB, dpc, 0, 100.f);
  if (needPde) out.pde.resize(pairs);
  out.pae.resize(pairs); out.tmTerm.resize(pairs); out.tmChain.resize(pairs); out.plddt.resize((size_t)n * slots);
  if (needPde) CK(cudaMemcpyAsync(out.pde.data(), pde, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.pae.data(), pae, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.tmTerm.data(), tm, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.tmChain.data(), tmc, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.plddt.data(), plddt, (size_t)n * slots * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return out;
}
#endif

#pragma once
#include "kshard.h"
#include "nucleo_cdist.cuh"

// ---------------------------------------------------------------- nucleo1's RnaTemplateEmbedder
// Nucleo's template embedder (nucleo/model/modules/rna_template.py, empty_returns_zero): for each slot of C1'
// distances and open bins:
//   act = sRow(target_feat)[i] + sCol(target_feat)[j] + z + distance * linearDRaw + linearD[bin]
// Two pair-track blocks and a LayerNorm transform each slot. Project the
// mean over the supplied slots directly into the pair. Read the job's own
// inputs on each pass, including when a resident server reuses the buffer.
template <class PT>
__global__ void rnaTemplateActK(float* act, const float* pair, const float* row, const float* col, const float* dist, const float* bin,
                                const float* linearD, const float* linearDRaw, int n, int C, int bins)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n), b = (int)bin[ij];
  float v = row[(size_t)i * C + c] + col[(size_t)j * C + c] + pairLd<PT>(pair, t) + dist[ij] * linearDRaw[c];
  if (b > 0 && b <= bins) { v += linearD[(size_t)(b - 1) * C + c]; }
  act[t] = v;
}
#else
;
#endif
// Check a served input once, on the host, before preparing the device for this job.
// In particular a bad later slot must fail before the first slot runs.
inline void checkRnaTemplates() {
  const std::string P = "trunk.rnaTemplate.";
  const double count = M.meta("batch.rnaTemplates");
  if (!M.flag("trunk.dialect.rnaPtm") || !(count >= 1 && count <= 4) || count != std::floor(count))
    lfFailJob("RNA template features require nucleo1 and one to four slots");
  if (mg::WORLD > 1) lfFailJob("Nucleo's RNA templates require a single GPU");
  if (!M.has(P + "channels"))
    lfFailJob("this nucleo1 bundle has no RNA template weights; convert the checkpoint with --conditioning or omit templates");
  if (M.meta("trunk.embedder.pairChannels", 0) != 128 || M.meta("trunk.embedder.targetFeatWidth", 0) != 447 ||
      M.meta(P + "channels") != 128 || M.meta(P + "bins", 0) != 39 || M.meta(P + "blockCount", 0) != 2)
    lfFailJob("the RNA template embedder requires 447 inputs, 128 channels, 39 bins and two blocks");
  auto weight = [&](const std::string& key, size_t length) {
    if (!M.has(P + key) || M.len(P + key) != length) lfFailJob("missing or mismatched RNA template weight " + key);
  };
  weight("sRow", 447 * 128); weight("sCol", 447 * 128);
  weight("linearD", 39 * 128); weight("linearDRaw", 128);
  weight("outputLayerNormScale", 128); weight("outputLayerNormOffset", 128); weight("outputLinear", 128 * 128);
  for (int b = 0; b < 2; ++b) weight("blocks." + std::to_string(b) + ".pairTransition.transition1", 128 * 1024);
  const size_t n = M.len("batch.seqMask");
  if (!n || n > INT_MAX || M.meta("batch.tokens") != n) lfFailJob("RNA template token count disagrees with batch.seqMask");
  for (int k = 0; k < (int)count; ++k) {
    const std::string S = "batch.rnaTemplate." + std::to_string(k);
    auto input = [&](const std::string& key, size_t length) {
      if (!M.has(key) || M.at(key).kind != 't' || M.len(key) != length)
        lfFailJob(key + ": missing or mismatched RNA template input for " + std::to_string(n) + " tokens");
      return M.f(key);
    };
    const float* xyz = input(S + ".coords", 3 * n);
    const float* mask = input(S + ".mask", n);
    for (size_t i = 0; i < 3 * n; ++i)
      if (!std::isfinite(xyz[i])) lfFailJob(S + ": non-finite C1' coordinate");
    for (size_t i = 0; i < n; ++i)
      if (mask[i] != 0 && mask[i] != 1) lfFailJob(S + ": expected a binary C1' mask");
  }
}
template <class T>
void rnaTemplateEmbedding(Trunk& t) {
  const std::string P = "trunk.rnaTemplate.";
  const int slots = (int)M.meta("batch.rnaTemplates");
  const int n = t.n, C = t.C; const size_t pairs = (size_t)n * n, elems = pairs * C;
  const int bins = (int)M.meta(P + "bins"), nb = (int)M.meta(P + "blockCount");
  const bool tight = shortPair(pairs, C);
  float* rc = scratch<float>("nucleo.trc", 2 * (size_t)n * C); float* row = rc, *col = rc + (size_t)n * C;
  linear<float, float>(t.targetFeat, row, n, t.F, C, P + "sRow");
  linear<float, float>(t.targetFeat, col, n, t.F, C, P + "sCol");
  float* act = scratch<float>("nucleo.tact", elems);
  float* summed = slots == 1 ? act : scratch<float>("nucleo.tsum", elems);
  if (slots != 1) CK(cudaMemsetAsync(summed, 0, elems * 4, STREAM));
  for (int k = 0; k < slots; ++k) {
    const std::string S = "batch.rnaTemplate." + std::to_string(k);
    float* rows = scratch<float>("nucleo.trows", 10 * (size_t)n);
    float* dist = scratch<float>("nucleo.tgeom", 2 * pairs); float* bin = dist + pairs;
    CB(nucleo::templateGeometry(H, STREAM, Fdev(S + ".coords"), Fdev(S + ".mask"), n, bins, rows, dist, bin));
    CK(cudaGetLastError());
    WITH_PT(t.p16, rnaTemplateActK<PT><<<blocks(elems), 256, 0, STREAM>>>(act, t.pair, row, col, dist, bin,
                                                                        W(P + "linearD"), W(P + "linearDRaw"), n, C, bins));
    for (int b = 0; b < nb; ++b) {
      const std::string B = P + "blocks." + std::to_string(b);
      const int factor = (int)(lenW(B + ".pairTransition.transition1") / ((size_t)C * C * 2));
      struct Restore { bool was; ~Restore() { TIGHT_STACK = was; } } restore{TIGHT_STACK};
      TIGHT_STACK = tight;
      pairUpdates<T>(act, t.pairMask, n, C, B, t.swap, t.divide, factor, tight);
    }
    layerNorm2<float, float>(act, act, pairs, C, P + "outputLayerNormScale", P + "outputLayerNormOffset");
    if (slots != 1) addScaledK<<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(summed, act, 1.f, elems);
  }
  if (slots != 1) scaleK<<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(summed, 1.f / slots, elems);
  linearIntoPair<float>(summed, t.pair, t.p16, 0, pairs, C, C, P + "outputLinear");
  if (tight) releaseScratch({ "nucleo.", "tri.", "trib.", "grid.", "mpfa.", "ri.", "tr.", "p16." });
  else releaseScratchStream({ "nucleo." });     // these buffers are private to this stack and stream
}

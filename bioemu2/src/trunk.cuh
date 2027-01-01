// BioEmu2's trunk (network/bioemu2.py's input_embedder, trunk_init, trunk_pass and distogram):
//
//   s_inputs = [mean_atoms(relu(W q)) | one-hot res_type | profile | deletion_mean | one-hot pocket]   (455)
//     q = c through 3 windowed conditioned layers (the atom encoder), c the per-atom features
//   s_init = W s_inputs + method[m];  z_init = W1 s_i + W2 s_j + method_pair[m_i] + method_pair[m_j] + relpos
//            + bonds W_b + contact conditioning
//   a pass: s = s_init + W LN(s_prev);  z = z_init + W LN(z_prev);
//           4 MSA layers (pair-weighted averaging, transition, outer product mean, the two triangle
//           multiplications, transition) over m = W msa_feat + W s_inputs, then 48 PairMixer blocks
//           (triangle out, triangle in, transition). The single is never updated inside a pass.
//   distogram = W (z + z^T) + b, 64 bins
#pragma once
#include "../../af3/src/kshard.h"
#include "attention.cuh"
#include "pair16.h"

#ifndef LF_BIOEMU2_PWA_REUSE
#define LF_BIOEMU2_PWA_REUSE 0
#endif
#if LF_BIOEMU2_PWA_REUSE < 0 || LF_BIOEMU2_PWA_REUSE > 1
#error "LF_BIOEMU2_PWA_REUSE must be 0 or 1"
#endif

namespace be2 {

inline const std::string IE = "input_embedder/atom_attention_encoder/";
inline const std::string SE = "sequence_embedder/";

struct Dims { int T = 0, N = 0, S = 0, nValidRows = 1; };
inline Dims D_;
#if LF_BE2_PAIR16
inline LF_TLS bool BE2_Z16 = false;
inline void (*PAIR_BLOCKS16)(__nv_bfloat16*, const std::string&, const std::string&, const std::string&, int, int) = nullptr;
#endif

// each token's atoms: contiguous in BioEmu2's layout - [start[t], start[t + 1])
inline int* TOK_START = nullptr;
inline void buildTokenStarts(int T, int N) {
  if (T < 0 || N < 0)
    lfFailJob("BioEmu2: invalid dimensions T=" + std::to_string(T) + " N=" + std::to_string(N));
  if (!M.has("token_idx_at_atom") || !M.has("atom_pad_mask") ||
      M.len("token_idx_at_atom") < (size_t)N || M.len("atom_pad_mask") < (size_t)N)
    lfFailJob("BioEmu2: missing or truncated token_idx_at_atom / atom_pad_mask for N=" + std::to_string(N));
  const int* tok = M.i("token_idx_at_atom"); const int* pad = M.i("atom_pad_mask");
  std::vector<int> start(T + 1, 0);
  int last = -1, end = 0;
  bool seenReal = false, seenPadAfterReal = false;
  for (int a = 0; a < N; ++a) {
    if (!pad[a]) {
      if (seenReal) seenPadAfterReal = true;
      continue;
    }
    if (seenPadAfterReal) lfFailJob("BioEmu2: non-contiguous atom_pad_mask at atom " + std::to_string(a));
    if (tok[a] < 0 || tok[a] >= T)
      lfFailJob("BioEmu2: token_idx_at_atom[" + std::to_string(a) + "]=" + std::to_string(tok[a]) + " is outside [0, " + std::to_string(T) + ")");
    if (tok[a] < last) lfFailJob("BioEmu2: a token's atoms are not contiguous");
    seenReal = true;
    if (tok[a] != last) { for (int t = last + 1; t <= tok[a]; ++t) start[t] = a; last = tok[a]; }
    end = a + 1;
  }
  for (int t = last + 1; t <= T; ++t) start[t] = end;
  if (TOK_START) CK(cudaFree(TOK_START));
  TOK_START = upload(start.data(), start.size());
}
// scatter_mean_atoms_to_tokens: per token, the mean over its real atoms (+1e-6 in the count), with fused ReLU on x
__global__ void meanAtomsReluK(const float* __restrict__ x, const int* __restrict__ start,
                               float* __restrict__ out, int T, int C, int ldo)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int i = (int)(t / C), c = (int)(t % C);
  float s = 0; int a0 = start[i], a1 = start[i + 1], n = a1 - a0;
  if (n <= 0) { out[(size_t)i * ldo + c] = 0.f; return; }
  for (int a = a0; a < a1; ++a) s += reluNan(__ldg(x + (size_t)a * C + c));
  out[(size_t)i * ldo + c] = s / ((float)n + 1e-6f);
}
#else
;
#endif
// the rest of s_inputs after the atom half: one-hot res_type (33), profile (33), deletion_mean, one-hot pocket (4)
__global__ void sInputsTailK(float* s, const int* resType, const float* profile, const float* delMean, const int* pocket,
                             int T, int C0, int ld)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = 33 + 33 + 1 + 4;
  if (t >= (size_t)T * W) return;
  int i = (int)(t / W), k = (int)(t % W);
  float v;
  if (k < 33) v = resType[i] == k ? 1.f : 0.f;
  else if (k < 66) v = profile[(size_t)i * 33 + (k - 33)];
  else if (k == 66) v = delMean[i];
  else v = pocket[i] == k - 67 ? 1.f : 0.f;
  s[(size_t)i * ld + C0 + k] = v;
}
#else
;
#endif

// the windowed atom encoder: s_inputs [T, 455]
inline void inputEmbedder(float* sInputs, int Si, const std::function<void(const char*, const float*, size_t)>& tap) {
  const int T = D_.T, N = D_.N, C = dimP(IE + "proj_atom_continuous/weight", 0);
  float* c = scratch<float>("be2.ie.c", (size_t)N * C);
  atomFeatures(IE, c, N);
  float* pr = scratch<float>("be2.ie.p", (size_t)N * WK * 16);
  pairGeometry(IE, pr, N);
  pairTail(IE, pr, c, N);
  float* q = scratch<float>("be2.ie.q", (size_t)N * C);
  CK(cudaMemcpyAsync(q, c, (size_t)N * C * 4, cudaMemcpyDeviceToDevice, STREAM));
  const std::string a = "attention/attention_layer/pair_bias_attn/";
  const int Ha = dimP(IE + "atom_encoder_layers_0/transformer_layer/" + a + "proj_z/weight", 0);
  const size_t wb = (size_t)N * WK * Ha;
  float* biasAll = scratch<float>("be2.ie.bias", 3 * wb);
  WinBiasPtrs wbPtrs{};
  for (int i = 0; i < 3; ++i) {
    std::string p = IE + "atom_encoder_layers_" + std::to_string(i) + "/transformer_layer/";
    wbPtrs.normW[i] = P(p + a + "norm_z/weight");
    wbPtrs.projZ[i] = P(p + a + "proj_z/weight");
  }
  windowBiasBatch(pr, wbPtrs, biasAll, N, Ha, 3);
  for (int i = 0; i < 3; ++i) {
    std::string p = IE + "atom_encoder_layers_" + std::to_string(i) + "/transformer_layer/";
    condLayer({p, a, -1, true, Ha}, q, N, C, c, C, biasAll + i * wb);
  }
  const int A = dimP(IE + "atom_to_token_trans_0/weight", 0);
  float* h = scratch<float>("be2.ie.h", (size_t)N * A);
  linear(q, P(IE + "atom_to_token_trans_0/weight"), h, N, C, A);
  meanAtomsReluK<<<blocks((size_t)T * A), 256, 0, STREAM>>>(h, TOK_START, sInputs, T, A, Si);
  sInputsTailK<<<blocks((size_t)T * 71), 256, 0, STREAM>>>(sInputs, Idev("res_type"), Fdev("profile"),
      Fdev("deletion_mean"), Idev("pocket_feature"), T, A, Si);
  if (tap) tap("s_inputs", sInputs, (size_t)T * Si);
}

// ---------------------------------------------------------------- z_init
__global__ void addMethodEmbK(float* __restrict__ sInit, const int* __restrict__ meth,
                              const float* __restrict__ emb, int T, int Cs)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * Cs) return;
  int i = (int)(t / Cs), c = (int)(t % Cs);
  sInit[t] += __ldg(emb + (size_t)__ldg(meth + i) * Cs + c);
}
#else
;
#endif
// method pair (both axes), token bonds, contact conditioning, and relative position encoding written to z [P, C] (C = 256)
__global__ void zInitTermsK(float* z, const float* rows, const float* cols, const int* meth, const float* methPair,
                            const float* bonds, const float* wBond, const int* cls, const float* thr, const float* enc,
                            const float* encB, const float* unspec, const float* unsel, const float* fw, const float* fb,
                            RelTables relW, const int* asym, const int* ent, const int* res, const int* sym,
                            int T, int C, size_t r0 = 0, size_t nRows = 0)
#if LF_OWN(0)
{
  __shared__ float shCos[256];
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (nRows ? nRows : (size_t)T * T) * C;
  int c = (int)(t % C); size_t ij = r0 + t / C;
  bool valid = t < total;
  int k = valid ? cls[ij] : 0;
  float th = (valid && k > 1) ? (thr[ij] - 4.f) / 16.f : 0.f;
  if (C == 256 && blockDim.x == 256 && k > 1) {
    shCos[threadIdx.x] = fastCosF(2.f * (float)M_PI * (th * fw[threadIdx.x] + fb[threadIdx.x]));
  }
  __syncthreads();
  if (!valid) return;
  int i = (int)(ij / T), j = (int)(ij % T);
  float v = rows[(size_t)i * C + c] + cols[(size_t)j * C + c];
  v += methPair[(size_t)meth[i] * C + c] + methPair[(size_t)meth[j] * C + c];
  v += bonds[ij] * wBond[c];
  // the contact conditioning: x = encoder([cc[2:], thr', cos 2 pi (w thr' + b)]) for a class past UNSELECTED, and
  // the class's own vector for UNSPECIFIED (0) and UNSELECTED (1)
  if (k == 0) v += unspec[c];
  else if (k == 1) v += unsel[c];
  else {
    const int W = 3 + 1 + C;
    const float* row = enc + (size_t)c * W;
    float e = encB[c] + row[k - 2] + row[3] * th;
    if (C == 256 && blockDim.x == 256) {
      for (int f = 0; f < 256; ++f) e += row[4 + f] * shCos[f];
    } else {
      for (int f = 0; f < C; ++f) e += row[4 + f] * fastCosF(2.f * (float)M_PI * (th * fw[f] + fb[f]));
    }
    v += e;
  }
  const int rmax = 32, smax = 2;
  auto clip = [](int val, int lo, int hi) { return val < lo ? lo : val > hi ? hi : val; };
  bool sameChain = asym[i] == asym[j], sameRes = res[i] == res[j], sameEnt = ent[i] == ent[j];
  int dRes = sameChain ? clip(relResOffset(relW, res, i, j) + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  int dTok = sameChain && sameRes ? clip(i - j + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  int dChain = sameEnt ? clip(sym[i] - sym[j] + smax, 0, 2 * smax) : 2 * smax + 1;
  v += relW.pos[(size_t)dRes * C + c] + relW.tok[(size_t)dTok * C + c] + (sameEnt ? relW.ent[c] : 0.f)
       + relW.chain[(size_t)dChain * C + c];
  z[t] = v;
}
#else
;
#endif
inline void zInitRows(float* zOut, const float* rows, const float* cols, int T, int C, size_t r0 = 0, size_t nRows = 0) {
  size_t r = nRows ? nRows : (size_t)T * T;
  const std::string cc = SE + "contact_conditioning/";
  zInitTermsK<<<blocks(r * C), 256, 0, STREAM>>>(zOut, rows, cols, Idev("method_feature"),
      P(SE + "method_conditioning/pair_embedding/weight"), Fdev("token_bonds"), P(SE + "token_bonds/weight"),
      Idev("contact_class"), Fdev("contact_threshold"), P(cc + "encoder/weight"), P(cc + "encoder/bias"),
      P(cc + "encoding_unspecified"), P(cc + "encoding_unselected"), P(cc + "fourier_embedding/proj/weight"),
      P(cc + "fourier_embedding/proj/bias"),
      relTables(SE + "rel_pos/"), Idev("asym_id"), Idev("entity_id"), Idev("residue_index"), Idev("sym_id"),
      T, C, r0, r);
}
inline void trunkInit(const float* sInputs, int Si, float* sInit, float* zInit,
                      const std::function<void(const char*, const float*, size_t)>& tap) {
  const int T = D_.T, Cs = dimP(SE + "s_init/weight", 0), C = dimP(SE + "z_init_1/weight", 0);
  linear(sInputs, P(SE + "s_init/weight"), sInit, T, Si, Cs);
  addMethodEmbK<<<blocks((size_t)T * Cs), 256, 0, STREAM>>>(
      sInit, Idev("method_feature"), P(SE + "method_conditioning/embedding/weight"), T, Cs);
  if (zInit) {
    float* rows = scratch<float>("be2.zi.rows", (size_t)T * C); float* cols = scratch<float>("be2.zi.cols", (size_t)T * C);
    linear(sInputs, P(SE + "z_init_1/weight"), rows, T, Si, C);
    linear(sInputs, P(SE + "z_init_2/weight"), cols, T, Si, C);
    zInitRows(zInit, rows, cols, T, C);
  }
  if (tap) { tap("s_init", sInit, (size_t)T * Cs); if (zInit) tap("z_init", zInit, (size_t)T * T * C); }
}

// ---------------------------------------------------------------- the triangle multiplication
// TriangleMultiplicationFull (Boltz-2): zn = LN(z); proj = p_in(zn) sigmoid(g_in(zn)) (masked), a | b its halves;
// outgoing sum_k a[i,k] b[j,k], incoming sum_k a[k,i] b[k,j]; z += p_out(LN(out)) sigmoid(g_out(zn))
__global__ void triSplitK(const float* __restrict__ proj, const float* __restrict__ gate,
                          float* __restrict__ a, float* __restrict__ b, size_t pairs, int C)
#if LF_OWN(0)
{
  __shared__ float ta[32][33], tb[32][33];
  size_t ij0 = (size_t)blockIdx.x * 32;
  int c0 = blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  #pragma unroll
  for (int r = 0; r < 32; r += 8) {
    size_t ij = ij0 + ty + r;
    int c = c0 + tx;
    if (ij < pairs && c < C) {
      size_t idxA = ij * (size_t)(2 * C) + c;
      size_t idxB = idxA + C;
      ta[ty + r][tx] = __ldg(proj + idxA) * sigm(__ldg(gate + idxA));
      tb[ty + r][tx] = __ldg(proj + idxB) * sigm(__ldg(gate + idxB));
    }
  }
  __syncthreads();
  size_t ij = ij0 + tx;
  #pragma unroll
  for (int r = 0; r < 32; r += 8) {
    int c = c0 + ty + r;
    if (ij < pairs && c < C) {
      size_t outIdx = (size_t)c * pairs + ij;
      a[outIdx] = ta[tx][ty + r];
      b[outIdx] = tb[tx][ty + r];
    }
  }
}
#else
;
#endif
inline void trimul(float* z, const std::string& p, int l, bool outgoing) {
  const int T = D_.T, C = 256; size_t Pn = (size_t)T * T;
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  float* zn = scratch<float>("be2.tri.zn", Pn * C);
  layerNorm(z, zn, Pn, C, w("norm_in/weight"), w("norm_in/bias"));
  float* proj = scratch<float>("be2.tri.proj", Pn * 2 * C); float* gate = scratch<float>("be2.tri.gate", Pn * 2 * C);
  linear(zn, w("p_in/weight"), proj, Pn, C, 2 * C);
  linear(zn, w("g_in/weight"), gate, Pn, C, 2 * C);
  float* a = scratch<float>("be2.tri.a", Pn * C); float* b = scratch<float>("be2.tri.b", Pn * C);
  dim3 triGrid((unsigned)((Pn + 31) / 32), (unsigned)((C + 31) / 32));
  triSplitK<<<triGrid, dim3(32, 8), 0, STREAM>>>(proj, gate, a, b, Pn, C);
  float* prod = proj;      // (the projection is spent: its first half holds the product)
  const float one = 1.f, zero = 0.f;
  // per channel, row-major [i][k] planes: out(j, i) column-major
  if (outgoing)
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, T, T, T, &one, b, T, Pn, a, T, Pn, &zero, prod, T, Pn, C));
  else
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, T, &one, b, T, Pn, a, T, Pn, &zero, prod, T, Pn, C));
  float* rowsP = gate;
  channelMajorToRowsTileK<<<triGrid, dim3(32, 8), 0, STREAM>>>(prod, rowsP, Pn, C);
  layerNorm(rowsP, rowsP, Pn, C, w("norm_out/weight"), w("norm_out/bias"));
  float* out = a; float* g = b;
  linear(rowsP, w("p_out/weight"), out, Pn, C, C);
  linear(zn, w("g_out/weight"), g, Pn, C, C);
  gateMulAddK<<<blocks(Pn * C), 256, 0, STREAM>>>(z, out, g, Pn * C);
}

// ---------------------------------------------------------------- the MSA module
// m [S, T, 128] = msa_proj([one-hot msa | has_deletion | deletion_value | msa_paired]) + s_proj(s_inputs)[t]
__global__ void msaEmbedK(float* m, const int* msa, const int* hasDel, const float* delVal, const int* paired,
                          const float* w, const float* sp, size_t S, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= S * T * C) return;
  int c = (int)(t % C); size_t st = t / C; int i = (int)(st % T);
  const float* row = w + (size_t)c * 36;
  m[t] = row[msa[st]] + row[33] * (float)hasDel[st] + row[34] * delVal[st] + row[35] * (float)paired[st]
         + sp[(size_t)i * C + c];
}
#else
;
#endif
// The 16-bit averaging GEMM reads [H][Tp][Tp]. Round the final softmax weights
// straight into that layout to avoid storing and rereading [H][T][T] floats.
#ifndef LF_BE2_PWA_PAD_DIRECT
#define LF_BE2_PWA_PAD_DIRECT 0
#endif
#if LF_BE2_PWA_PAD_DIRECT < 0 || LF_BE2_PWA_PAD_DIRECT > 1
#error "LF_BE2_PWA_PAD_DIRECT must be 0 or 1"
#endif
// the pair-weighted averaging's weights: softmax over j of the [P, H] bias, written heads first [H][T][T]
#ifndef LF_BE2_PWA_BIAS_SMEM
#define LF_BE2_PWA_BIAS_SMEM 1
#endif
// Additional targets, in __CUDA_ARCH__ units. Use the same mask in both passes.
#ifndef LF_BE2_PWA_BIAS_SMEM_EXT
#define LF_BE2_PWA_BIAS_SMEM_EXT 0
#endif
#if (LF_BE2_PWA_BIAS_SMEM_EXT) < 0 || (LF_BE2_PWA_BIAS_SMEM_EXT) > 127
#error "LF_BE2_PWA_BIAS_SMEM_EXT must be a mask in 0..127"
#elif (LF_BE2_PWA_BIAS_SMEM_EXT) == 0
// Require a literal 0 for off. Unknown identifiers also evaluate to zero in #if.
#define LF_BE2_PWA_ZERO_0U 1
#define LF_BE2_PWA_ZERO_I(x) LF_BE2_PWA_ZERO_##x##U
#define LF_BE2_PWA_ZERO(x) LF_BE2_PWA_ZERO_I(x)
#if !(LF_BE2_PWA_ZERO(LF_BE2_PWA_BIAS_SMEM_EXT))
#error "LF_BE2_PWA_BIAS_SMEM_EXT must be a mask in 0..127"
#endif
#undef LF_BE2_PWA_ZERO
#undef LF_BE2_PWA_ZERO_I
#undef LF_BE2_PWA_ZERO_0U
#endif
// Resolve names even in a nonzero expression such as 1 | UNKNOWN_BIT.
static_assert((LF_BE2_PWA_BIAS_SMEM_EXT) >= 0 && (LF_BE2_PWA_BIAS_SMEM_EXT) <= 127,
              "LF_BE2_PWA_BIAS_SMEM_EXT must be a mask in 0..127");
#define LF_BE2_PWA_EXT_BIT(arch) \
  ((arch) == 800 ? 1 : (arch) == 860 ? 2 : (arch) == 870 ? 4 : (arch) == 890 ? 8 : \
   (arch) == 1000 ? 16 : (arch) == 1200 ? 32 : (arch) == 1210 ? 64 : 0)
#if LF_BE2_PWA_BIAS_SMEM && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 900 || ((LF_BE2_PWA_BIAS_SMEM_EXT) & LF_BE2_PWA_EXT_BIT(__CUDA_ARCH__)))
#define LF_BE2_PWA_STAGE_BIAS 1
#else
#define LF_BE2_PWA_STAGE_BIAS 0
#endif
template <class W>
__device__ __forceinline__ void pwaSoftmaxRows(const float* __restrict__ b, W* __restrict__ w, int T, int H, bool useSmem) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;   // (h, i)
  int lane = threadIdx.x & 31;
#if LF_BE2_PWA_STAGE_BIAS
  // One CTA per query, one warp per head. Load [T, 8] contiguously, then give each
  // warp the SAME j = k*32 + lane values as before. Pitch 516 makes both the
  // eight-head scatter and each warp's consecutive-key read bank-conflict free.
  extern __shared__ float sb[];
  // The host flag also keeps compute_90 PTX safe when JITed on a later device.
  const bool staged = useSmem && H == 8 && T > 0 && T <= 512 && blockDim.x == 256 && gridDim.x == (unsigned)T;
  if (staged) {
    for (int t = threadIdx.x; t < T * 8; t += blockDim.x)
      sb[(t & 7) * (512 + 4) + t / 8] = __ldg(b + (size_t)blockIdx.x * T * 8 + t);
    __syncthreads();
    row = (size_t)(threadIdx.x / 32) * T + blockIdx.x;
  }
#endif
  if (row >= (size_t)H * T) return;
  int h = (int)(row / T), i = (int)(row % T);
  size_t base = row * T;
  if constexpr (std::is_same_v<W, half>) {
    const int Tp = (T + 7) & ~7;
    base = ((size_t)h * Tp + i) * Tp;
    if (Tp != T) {
      if (T + lane < Tp) w[base + T + lane] = __float2half_rn(0.f);
      // Each real row owns padded rows T+i, 2T+i, ... even when T < 4.
      for (int r = T + i; r < Tp; r += T)
        for (int j = lane; j < Tp; j += 32) w[((size_t)h * Tp + r) * Tp + j] = __float2half_rn(0.f);
    }
  }
  auto store = [&](int j, float v) {
    if constexpr (std::is_same_v<W, half>) { w[base + j] = __float2half_rn(v); }
    else { w[base + j] = v; }
  };
  if (T <= 512) {
    float bv[16];
    float mx = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int j = k * 32 + lane;
      if (j < T) {
#if LF_BE2_PWA_STAGE_BIAS
        float v = staged ? sb[h * (512 + 4) + j] : __ldg(b + ((size_t)i * T + j) * H + h);
#else
        float v = __ldg(b + ((size_t)i * T + j) * H + h);
#endif
        bv[k] = v; mx = fmaxf(mx, v);
      }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int j = k * 32 + lane;
      if (j < T) { float e = expf(bv[k] - mx); bv[k] = e; s += e; }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv = 1.f / s;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int j = k * 32 + lane;
      if (j < T) store(j, bv[k] * inv);
    }
    return;
  }
  float mx = -INFINITY;
  for (int j = lane; j < T; j += 32) mx = fmaxf(mx, b[((size_t)i * T + j) * H + h]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float s = 0;
  for (int j = lane; j < T; j += 32) s += expf(b[((size_t)i * T + j) * H + h] - mx);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  for (int j = lane; j < T; j += 32) store(j, expf(b[((size_t)i * T + j) * H + h] - mx) / s);
}
#undef LF_BE2_PWA_STAGE_BIAS
__global__ void pwaSoftmaxK(const float* __restrict__ b, float* __restrict__ w, int T, int H, bool useSmem = false)
#if LF_OWN(0)
{
  pwaSoftmaxRows(b, w, T, H, useSmem);
}
#else
;
#endif
#if LF_BE2_PWA_PAD_DIRECT
__global__ void pwaSoftmaxHalfPadK(const float* __restrict__ b, half* __restrict__ wh, int T, int H, bool useSmem)
#if LF_OWN(0)
{
  pwaSoftmaxRows(b, wh, T, H, useSmem);
}
#else
;
#endif
#endif
#if LF_BE2_PWA_BIAS_SMEM && (LF_BE2_PWA_BIAS_SMEM_EXT)
inline bool pwaSoftmaxExtReady() {
  // Reuse cached results across threads during capture. Only cold probes need capture status.
  static std::atomic<int> state[64]{};   // 0 unknown, 1 ready, -1 unsupported
  int d;
  if (cudaPeekAtLastError() != cudaSuccess || cudaGetDevice(&d) != cudaSuccess || (unsigned)d >= 64) return false;
  const int known = state[d].load(std::memory_order_acquire);
  if (known) return known > 0;
  if (!lfOutsideCapture(STREAM)) return false;
  int major, minor;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) return false;
  const int cc = major * 10 + minor;
  bool ready = (LF_BE2_PWA_BIAS_SMEM_EXT) & LF_BE2_PWA_EXT_BIT(cc * 10);
  if (ready) {
    // A lower virtual architecture can JIT to this device without the staged branch.
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, pwaSoftmaxK) != cudaSuccess) return false;
    ready = a.binaryVersion == cc && a.ptxVersion >= cc;
#if LF_BE2_PWA_PAD_DIRECT
    if (cudaFuncGetAttributes(&a, pwaSoftmaxHalfPadK) != cudaSuccess) return false;
    ready = ready && a.binaryVersion == cc && a.ptxVersion >= cc;
#endif
  }
  state[d].store(ready ? 1 : -1, std::memory_order_release);
  return ready;
}
#endif
#undef LF_BE2_PWA_EXT_BIT
inline size_t pwaSoftmaxSmem(int T, int H) {
#if LF_BE2_PWA_BIAS_SMEM
  if (ccMajor() == 9 && H == 8 && T > 0 && T <= 512) return 8 * (512 + 4) * sizeof(float);
#if (LF_BE2_PWA_BIAS_SMEM_EXT)
  if (H == 8 && T > 0 && T <= 512 && pwaSoftmaxExtReady()) return 8 * (512 + 4) * sizeof(float);
#endif
#endif
  return 0;
}
// Fused LayerNorm(z, 256) + proj_z [8, 256] -> b [Pn, 8], a warp per pair row.
// Eliminates materializing zn [Pn, 256] (500 MB read+write per MSA layer at T=494, 8 GB per fold).
__global__ void __launch_bounds__(256, 4)
pwaNormProjK(const float* __restrict__ z, const float* __restrict__ scale, const float* __restrict__ bias,
             const float* __restrict__ projW, float* __restrict__ b, size_t Pn)
#if LF_OWN(0)
{
  constexpr int C = 256, H = 8;
  __shared__ float sScale[C];
  __shared__ float sBias[C];
  __shared__ float sW[H][C];
  int tx = threadIdx.x;
  sScale[tx] = __ldg(scale + tx);
  sBias[tx] = __ldg(bias + tx);
  #pragma unroll
  for (int h = 0; h < H; ++h) sW[h][tx] = __ldg(projW + h * C + tx);
  __syncthreads();
  size_t row = (size_t)blockIdx.x * 8 + (tx >> 5);
  int lane = tx & 31;
  if (row >= Pn) return;
  const float* zr = z + row * C;
  float xv[8];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = __ldg(zr + k * 32 + lane);
    xv[k] = v;
    sum += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float mean = sum * (1.f / 256.f), var = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float d = xv[k] - mean;
    var += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var * (1.f / 256.f) + 1e-5f);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    xv[k] = (xv[k] - mean) * inv * sScale[c] + sBias[c];
  }
  float dot[H];
  #pragma unroll
  for (int h = 0; h < H; ++h) {
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) s += xv[k] * sW[h][k * 32 + lane];
    dot[h] = s;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) {
    #pragma unroll
    for (int h = 0; h < H; ++h) dot[h] += __shfl_xor_sync(~0u, dot[h], o);
  }
  if (lane < H) b[row * H + lane] = dot[lane];
}
#else
;
#endif
__global__ void pwaToHalfK(const float* __restrict__ x, half* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2half_rn(x[t]);
}
#else
;
#endif
__global__ void pwaToHalfPadK(const float* __restrict__ x, half* __restrict__ y, int T, int Tp, int Hh)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)Hh * Tp * Tp) return;
  const int j = (int)(t % Tp), i = (int)((t / Tp) % Tp), h = (int)(t / ((size_t)Tp * Tp));
  y[t] = i < T && j < T ? __float2half_rn(x[((size_t)h * T + i) * T + j]) : __float2half_rn(0.f);
}
#else
;
#endif
// o[(hc), s, i] * sigmoid(g[...]) from the padded [(hc)][s][Tp] to the unpadded [(hc)][s][T]: a block a (hc, s) row at a time
__global__ void pwaGateUnpadK(const half* __restrict__ o, const half* __restrict__ g, half* __restrict__ y,
                              int T, int Tp, int S, int HC)
#if LF_OWN(0)
{
  for (size_t row = blockIdx.x; row < (size_t)HC * S; row += gridDim.x) {
    const half* op = o + row * Tp; const half* gp = g + row * Tp; half* yp = y + row * T;
    for (int i = threadIdx.x; i < T; i += blockDim.x)
      yp[i] = __float2half_rn(__half2float(op[i]) * sigm(__half2float(__ldg(gp + i))));
  }
}
#else
;
#endif
__global__ void pwaGateHalfK(half2* __restrict__ o, const half2* __restrict__ g, size_t n2)
#if LF_OWN(0)
{   // o *= sigmoid(g)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n2) return;
  const float2 ov = __half22float2(o[t]), gv = __half22float2(__ldg(g + t));
  o[t] = __floats2half2_rn(ov.x * sigm(gv.x), ov.y * sigm(gv.y));
}
#else
;
#endif
inline void pairWeightedAveraging(float* m, const float* z, int l) {
  const int T = D_.T, S = D_.S, Cm = 128, C = 256, Hh = 8, Ch = 32;
  const std::string p = SE + "msa_module/layers/pair_weighted_averaging/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  size_t R = (size_t)S * T, Pn = (size_t)T * T;
  if (FAST && S > 4) {
    // The 16-bit run with an alignment (as msa_transition beside it): the normed rows, v, g, the weights and o in f16,
    // f32 accumulation, the residual added in f32 - the module's three [S*T, 256] tensors were its cost in f32.
    // v, g, o transposed, [(h, c)][(s, j)], so a head's averaging is one GEMM; and each row block s padded from T to Tp
    // (a multiple of 8, the pad rows zero), so every leading dimension is 16-byte aligned - at T odd cuBLAS took an
    // align-1 kernel for the averaging (4.9 ms a call on 5CAJ).
    const int Tp = (T + 7) & ~7;
    const size_t Rp = (size_t)S * Tp;
#if LF_BIOEMU2_PWA_REUSE
    // Disjoint lifetimes on STREAM: mnh (last read by memcpy2D) -> vh (last read by wh*vh) -> og; mnp (last read by proj_g) -> oh.
    static_assert(Cm <= Hh * Ch, "vh/oh reuse requires Cm <= Hh * Ch");
    half* vh = scratch<half>("be2.pwa.vh", Rp * Hh * Ch);
    half* oh = scratch<half>("be2.pwa.oh", Rp * Hh * Ch);
    half* mnh = vh;
#else
    half* mnh = scratch<half>("be2.pwa.mnh", R * Cm);
#endif
    lnTo<half>(m, mnh, R, Cm, w("norm_m/weight"), w("norm_m/bias"));
#if LF_BIOEMU2_PWA_REUSE
    half* mnp = oh;
#else
    half* mnp = scratch<half>("be2.pwa.mnp", Rp * Cm);
#endif
    CK(cudaMemcpy2DAsync(mnp, (size_t)Tp * Cm * 2, mnh, (size_t)T * Cm * 2, (size_t)T * Cm * 2, S, cudaMemcpyDeviceToDevice, STREAM));
    if (Tp > T) CK(cudaMemset2DAsync(mnp + (size_t)T * Cm, (size_t)Tp * Cm * 2, 0, (size_t)(Tp - T) * Cm * 2, S, STREAM));
#if !LF_BIOEMU2_PWA_REUSE
    half* vh = scratch<half>("be2.pwa.vh", Rp * Hh * Ch);
#endif
    half* gh = scratch<half>("be2.pwa.gh", Rp * Hh * Ch);
    const half* Wm = halfMirror<half>(w("proj_m/weight"), (size_t)Hh * Ch * Cm);
    const half* Wg = halfMirror<half>(w("proj_g/weight"), (size_t)Hh * Ch * Cm);
    const half* Wo = halfMirror<half>(w("proj_o/weight"), (size_t)Cm * Hh * Ch);
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)Rp, Hh * Ch, Cm, &one, mnp, CUDA_R_16F, Cm, Wm, CUDA_R_16F, Cm,
                    &zero, vh, CUDA_R_16F, (int)Rp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)Rp, Hh * Ch, Cm, &one, mnp, CUDA_R_16F, Cm, Wg, CUDA_R_16F, Cm,
                    &zero, gh, CUDA_R_16F, (int)Rp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    float* b = scratch<float>("be2.pwa.b", Pn * Hh);
#if LF_BE2_PAIR16
    if (BE2_Z16) be2_pair16::pwaNormProjBf16(reinterpret_cast<const __nv_bfloat16*>(z), w("norm_z/weight"), w("norm_z/bias"), w("proj_z/weight"), b, Pn, STREAM);
    else
#endif
    pwaNormProjK<<<(unsigned)((Pn + 7) / 8), 256, 0, STREAM>>>(z, w("norm_z/weight"), w("norm_z/bias"), w("proj_z/weight"), b, Pn);
    const size_t biasSmem = pwaSoftmaxSmem(T, Hh);
#if LF_BE2_PWA_PAD_DIRECT
    half* wh = scratch<half>("be2.pwa.wh", (size_t)Hh * Tp * Tp);
    pwaSoftmaxHalfPadK<<<(unsigned)(((size_t)Hh * T + 7) / 8), 256, biasSmem, STREAM>>>(b, wh, T, Hh, biasSmem != 0);
#else
    float* wts = scratch<float>("be2.pwa.w", (size_t)Hh * Pn);
    pwaSoftmaxK<<<(unsigned)(((size_t)Hh * T + 7) / 8), 256, biasSmem, STREAM>>>(b, wts, T, Hh, biasSmem != 0);
    // the weights [h][i][j] padded to [h][Tp][Tp] with zeros: pad keys weigh nothing, pad queries give o = 0
    half* wh = scratch<half>("be2.pwa.wh", (size_t)Hh * Tp * Tp);
    pwaToHalfPadK<<<blocks((size_t)Hh * Tp * Tp), 256, 0, STREAM>>>(wts, wh, T, Tp, Hh);
#endif
#if !LF_BIOEMU2_PWA_REUSE
    half* oh = scratch<half>("be2.pwa.oh", Rp * Hh * Ch);
#endif
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Tp, Ch * S, Tp, &one, wh, CUDA_R_16F, Tp, (long long)Tp * Tp,
                                  vh, CUDA_R_16F, Tp, (long long)Ch * Rp, &zero, oh, CUDA_R_16F, Tp, (long long)Ch * Rp, Hh,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    // the gate, writing o back UNPADDED ([(h, c)][(s, i)], i < T), so proj_o is one GEMM into m (batched over s it took
    // an align-1 kernel, 2.4 ms a call against 0.7)
#if LF_BIOEMU2_PWA_REUSE
    half* og = vh;
#else
    half* og = scratch<half>("be2.pwa.og", R * Hh * Ch);
#endif
    pwaGateUnpadK<<<(unsigned)std::min<size_t>((size_t)Hh * Ch * S, 65535u * 8), 256, 0, STREAM>>>(oh, gh, og, T, Tp, S, Hh * Ch);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_T, Cm, (int)R, Hh * Ch, &one, Wo, CUDA_R_16F, Hh * Ch, og, CUDA_R_16F, (int)R,
                    &one, m, CUDA_R_32F, Cm, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  float* mn = scratch<float>("be2.pwa.mn", R * Cm);
  layerNorm(m, mn, R, Cm, w("norm_m/weight"), w("norm_m/bias"));
  float* v = scratch<float>("be2.pwa.v", R * Hh * Ch); float* g = scratch<float>("be2.pwa.g", R * Hh * Ch);
  // With an alignment (S > 1, f32 GEMMs) v, g and o are held TRANSPOSED, [(h, c)][(s, j)]: a head's v is then one
  // [(c, s)][j] matrix and the averaging one GEMM a head (261 x S*32 x 261) where it was S GEMMs of 32 x 261 x 261 -
  // 27 TFLOP/s on the A100 in TF32. proj_m and proj_g write that layout directly, proj_o reads it transposed.
  const bool tr = S > 1 && !GEMM_HALF;
  if (tr) {
    const float one = 1.f, zero = 0.f;
    CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)R, Hh * Ch, Cm, &one, mn, Cm, w("proj_m/weight"), Cm, &zero, v, (int)R));
    CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)R, Hh * Ch, Cm, &one, mn, Cm, w("proj_g/weight"), Cm, &zero, g, (int)R));
  } else {
    linear(mn, w("proj_m/weight"), v, R, Cm, Hh * Ch);
    linear(mn, w("proj_g/weight"), g, R, Cm, Hh * Ch);
  }
  float* b = scratch<float>("be2.pwa.b", Pn * Hh);
#if LF_BE2_PAIR16
  if (BE2_Z16) be2_pair16::pwaNormProjBf16(reinterpret_cast<const __nv_bfloat16*>(z), w("norm_z/weight"), w("norm_z/bias"), w("proj_z/weight"), b, Pn, STREAM);
  else
#endif
  pwaNormProjK<<<(unsigned)((Pn + 7) / 8), 256, 0, STREAM>>>(z, w("norm_z/weight"), w("norm_z/bias"), w("proj_z/weight"), b, Pn);
  float* wts = scratch<float>("be2.pwa.w", (size_t)Hh * Pn);
  const size_t biasSmem = pwaSoftmaxSmem(T, Hh);
  pwaSoftmaxK<<<(unsigned)(((size_t)Hh * T + 7) / 8), 256, biasSmem, STREAM>>>(b, wts, T, Hh, biasSmem != 0);
  float* o = scratch<float>("be2.pwa.o", R * Hh * Ch);
  const float one = 1.f, zero = 0.f;
  // o[s, i, h, :] = sum_j w[h, i, j] v[s, j, h, :], a batch over the rows s for each head
  // When S == 1, all 8 heads have constant stride (strideA = Ch, strideB = Pn, strideC = Ch), so issue 1 batched GEMM.
  if (tr) {
    // o_h[(c, s), i] = sum_j w[h, i, j] v_h[(c, s), j]
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, T, Ch * S, T, &one, wts, T, (long long)Pn,
                                 v, T, (long long)Ch * R, &zero, o, T, (long long)Ch * R, Hh));
  } else if (S == 1) {
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, Ch, T, T, &one,
                                 v, Hh * Ch, Ch, wts, T, (long long)Pn, &zero,
                                 o, Hh * Ch, Ch, Hh));
  } else {
    for (int h = 0; h < Hh; ++h)
      CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, Ch, T, T, &one, v + h * Ch, Hh * Ch, (long long)T * Hh * Ch,
                                   wts + (size_t)h * Pn, T, 0, &zero, o + h * Ch, Hh * Ch, (long long)T * Hh * Ch, S));
  }
  size_t nrg = R * Hh * Ch;
  sigmoidMulK<<<blocks(((nrg & 3) == 0 && (((uintptr_t)o | (uintptr_t)g) & 15) == 0) ? (nrg >> 2) : nrg), 256, 0, STREAM>>>(o, g, o, nrg);
  if (tr) CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_T, Cm, (int)R, Hh * Ch, &one, w("proj_o/weight"), Hh * Ch, o, (int)R, &one, m, Cm));
  else linear(o, w("proj_o/weight"), m, R, Hh * Ch, Cm, 1.f);
}
// OuterProductMeanVanilla: the mean is over VALID ROWS (rows with any live entry), not per pair
__global__ void opmPackK(const float* proj, float* a, float* b, size_t R, int T, int Co)
#if LF_OWN(0)
{   // [R, 2Co] -> a, b [S][T*Co]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * 2 * Co) return;
  int c = (int)(t % (2 * Co)); size_t r = t / (2 * Co);
  (c < Co ? a : b)[r * Co + (c % Co)] = proj[t];
}
#else
;
#endif
// x [(i, c), (j, d)] for a block of i -> y [(i, j), (c, d)] / n
template <class TY = float>
__global__ void opmPermuteRowsK(const float* __restrict__ x, TY* __restrict__ y, int bi, int T, int Co, float inv)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * Co * Co) return;
  int d = (int)(t % Co); size_t r = t / Co; int c = (int)(r % Co); r /= Co; int j = (int)(r % T); int i = (int)(r / T);
  float v = x[((size_t)i * Co + c) * ((size_t)T * Co) + (size_t)j * Co + d] * inv;
  if constexpr (std::is_same_v<TY, float>) y[t] = v;
  else y[t] = toH<TY>(v);
}
#else
;
#endif
inline void outerProductMean(const float* m, float* z, int l) {
  const int T = D_.T, S = D_.S, Cm = 128, C = 256;
  const std::string p = SE + "msa_module/layers/outer_product_mean/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  const int Co = dimP(p + "proj_ab/weight", 1) / 2;
  size_t R = (size_t)S * T;
  const size_t TC = (size_t)T * Co;
  int bi = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)32 << 20) / (Co * TC)));
  const float one = 1.f, zero = 0.f, inv = 1.f / (float)D_.nValidRows;
  if (FAST && S > 4) {
    // The 16-bit run with an alignment: the normed rows and a, b in f16 (a and b projected straight into their
    // [S][T*Co] layouts, no pack), the contraction over the S rows on the f16 tensor cores with f32 accumulation -
    // twice TF32's rate, and it ran at 131 TFLOP/s of TF32's 156.
    half* mnh = scratch<half>("be2.opm.mnh", R * Cm);
    lnTo<half>(m, mnh, R, Cm, w("norm/weight"), w("norm/bias"));
    const half* wAB = halfMirror<half>(w("proj_ab/weight"), (size_t)2 * Co * Cm);
    half* ah = scratch<half>("be2.opm.ah", R * Co); half* bh = scratch<half>("be2.opm.bh", R * Co);
    linearPre<half, half>(mnh, wAB, ah, R, Cm, Co);
    linearPre<half, half>(mnh, wAB + (size_t)Co * Cm, bh, R, Cm, Co);
    float* x = scratch<float>("be2.opm.x", (size_t)bi * Co * TC);
    half* yh = reinterpret_cast<half*>(scratch<__nv_bfloat16>("ftri.a", (size_t)bi * T * Co * Co));
    const half* wProjO = halfMirror<half>(w("proj_o/weight"), (size_t)C * Co * Co);
    for (int i0 = 0; i0 < T; i0 += bi) {
      int n = std::min(bi, T - i0);
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, (int)TC, n * Co, S, &one, bh, CUDA_R_16F, (int)TC,
                      ah + (size_t)i0 * Co, CUDA_R_16F, (int)TC, &zero, x, CUDA_R_32F, (int)TC,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      opmPermuteRowsK<half><<<blocks((size_t)n * T * Co * Co), 256, 0, STREAM>>>(x, yh, n, T, Co, inv);
#if LF_BE2_PAIR16
      if (BE2_Z16) {
        float* opmOut = scratch<float>("be2.opm.out", (size_t)n * T * C);
        linearPre<half>(yh, wProjO, opmOut, (size_t)n * T, Co * Co, C, 0.f);
        be2_pair16::addBiasIntoBf16(reinterpret_cast<__nv_bfloat16*>(z) + (size_t)i0 * T * C, opmOut, w("proj_o/bias"), (size_t)n * T, C, STREAM);
        continue;
      }
#endif
      float* zr = z + (size_t)i0 * T * C;
      linearPre<half>(yh, wProjO, zr, (size_t)n * T, Co * Co, C, 1.f);
      addBiasRows(zr, w("proj_o/bias"), (size_t)n * T, C);
    }
    return;
  }
  float* mn = scratch<float>("be2.opm.mn", R * Cm);
  layerNorm(m, mn, R, Cm, w("norm/weight"), w("norm/bias"));
  float* proj = scratch<float>("be2.opm.proj", R * 2 * Co);
  linear(mn, w("proj_ab/weight"), proj, R, Cm, 2 * Co);
  float* a = scratch<float>("be2.opm.a", R * Co); float* b = scratch<float>("be2.opm.b", R * Co);
  opmPackK<<<blocks(R * 2 * Co), 256, 0, STREAM>>>(proj, a, b, R, T, Co);
  float* x = scratch<float>("be2.opm.x", (size_t)bi * Co * TC);
  if (FAST) {
    half* yh = reinterpret_cast<half*>(scratch<__nv_bfloat16>("ftri.a", (size_t)bi * T * Co * Co));
    const half* wProjO = halfMirror<half>(w("proj_o/weight"), (size_t)C * Co * Co);
    for (int i0 = 0; i0 < T; i0 += bi) {
      int n = std::min(bi, T - i0);
      CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, (int)TC, n * Co, S, &one, b, (int)TC, a + (size_t)i0 * Co, (int)TC, &zero,
                     x, (int)TC));
      opmPermuteRowsK<half><<<blocks((size_t)n * T * Co * Co), 256, 0, STREAM>>>(x, yh, n, T, Co, inv);
#if LF_BE2_PAIR16
      if (BE2_Z16) {
        float* opmOut = scratch<float>("be2.opm.out", (size_t)n * T * C);
        linearPre<half>(yh, wProjO, opmOut, (size_t)n * T, Co * Co, C, 0.f);
        be2_pair16::addBiasIntoBf16(reinterpret_cast<__nv_bfloat16*>(z) + (size_t)i0 * T * C, opmOut, w("proj_o/bias"), (size_t)n * T, C, STREAM);
        continue;
      }
#endif
      float* zr = z + (size_t)i0 * T * C;
      linearPre<half>(yh, wProjO, zr, (size_t)n * T, Co * Co, C, 1.f);
      addBiasRows(zr, w("proj_o/bias"), (size_t)n * T, C);
    }
    return;
  }
  float* y = scratch<float>("be2.opm.y", (size_t)bi * T * Co * Co);
  for (int i0 = 0; i0 < T; i0 += bi) {
    int n = std::min(bi, T - i0);
    // x(jd, ic) column-major = sum_s b[s][jd] a[s][ic]
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, (int)TC, n * Co, S, &one, b, (int)TC, a + (size_t)i0 * Co, (int)TC, &zero,
                   x, (int)TC));
    opmPermuteRowsK<<<blocks((size_t)n * T * Co * Co), 256, 0, STREAM>>>(x, y, n, T, Co, inv);
    float* zr = z + (size_t)i0 * T * C;
    linear(y, w("proj_o/weight"), zr, (size_t)n * T, Co * Co, C, 1.f);
    addBiasRows(zr, w("proj_o/bias"), (size_t)n * T, C);
  }
}

// the pair-track pieces of a pass: the float32 forms here, ef2's fused ones under --fast (fasttrunk.cuh)
inline void pairTransitionF32(float* z, const std::string& p, int l) { transition(z, z, (size_t)D_.T * D_.T, 256, p, l); }
inline void (*TRIMUL)(float*, const std::string&, int, bool) = trimul;
inline void (*PAIR_TRANSITION)(float*, const std::string&, int) = pairTransitionF32;
// ---------------------------------------------------------------- a trunk pass
inline void trunkPass(const float* sInputs, int Si, const float* sInit, const float* zInit, float* s, float* z) {
  const int T = D_.T, S = D_.S, Cs = 384, C = 256, Cm = 128;
  size_t Pn = (size_t)T * T;
  // s = s_init + s_recycle(LN(s)); z = z_init + z_recycle(LN(z)), in place
  float* sn = scratch<float>("be2.tp.sn", (size_t)T * Cs);
  layerNorm(s, sn, T, Cs, P(SE + "s_norm/weight"), P(SE + "s_norm/bias"));
  CK(cudaMemcpyAsync(s, sInit, (size_t)T * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  linear(sn, P(SE + "s_recycle/weight"), s, T, Cs, Cs, 1.f);
  size_t pChunk = std::min<size_t>(Pn, (size_t)1 << 20);
  float *ziRows = nullptr, *ziCols = nullptr;
  if (!zInit) {
    ziRows = scratch<float>("be2.zi.rows", (size_t)T * C);
    ziCols = scratch<float>("be2.zi.cols", (size_t)T * C);
    linear(sInputs, P(SE + "z_init_1/weight"), ziRows, T, Si, C);
    linear(sInputs, P(SE + "z_init_2/weight"), ziCols, T, Si, C);
  }
#if LF_BE2_PAIR16
  if (BE2_Z16) {
    const size_t pChunk16 = be2_pair16::recycleChunkRows(Pn);
    half* znh = scratch<half>("be2.p16.znh", pChunk16 * C);
    float* zChunk = scratch<float>("be2.p16.rec", pChunk16 * C);
    const half* wRec = halfMirror<half>(P(SE + "z_recycle/weight"), (size_t)C * C);
    __nv_bfloat16* z16 = reinterpret_cast<__nv_bfloat16*>(z);
    for (size_t r0 = 0; r0 < Pn; r0 += pChunk16) {
      const size_t r = std::min(pChunk16, Pn - r0);
      be2_pair16::lnBf16ToHalf(z16 + r0 * C, znh, r, P(SE + "z_norm/weight"), P(SE + "z_norm/bias"), STREAM);
      if (zInit) {
        linearPre<half>(znh, wRec, zChunk, r, C, C, 0.f);
        be2_pair16::addToBf16(zInit + r0 * C, zChunk, z16 + r0 * C, r * C, STREAM);
      } else {
        zInitRows(zChunk, ziRows, ziCols, T, C, r0, r);
        linearPre<half>(znh, wRec, zChunk, r, C, C, 1.f);
        be2_pair16::toBf16(zChunk, z16 + r0 * C, r * C, STREAM);
      }
    }
    releaseScratchStream({ "be2.p16." });
  } else
#endif
  if (FAST) {
    half* znh = reinterpret_cast<half*>(scratch<__nv_bfloat16>("ftri.a", pChunk * C));
    const half* wRec = halfMirror<half>(P(SE + "z_recycle/weight"), (size_t)C * C);
    for (size_t r0 = 0; r0 < Pn; r0 += pChunk) {
      size_t r = std::min(pChunk, Pn - r0);
      lnTo<half>(z + r0 * C, znh, r, C, P(SE + "z_norm/weight"), P(SE + "z_norm/bias"));
      if (zInit) CK(cudaMemcpyAsync(z + r0 * C, zInit + r0 * C, r * C * 4, cudaMemcpyDeviceToDevice, STREAM));
      else zInitRows(z + r0 * C, ziRows, ziCols, T, C, r0, r);
      linearPre<half>(znh, wRec, z + r0 * C, r, C, C, 1.f);
    }
  } else {
    float* zn = scratch<float>("be2.tri.zn", pChunk * C);       // (shares the triangle's: spent before it runs)
    for (size_t r0 = 0; r0 < Pn; r0 += pChunk) {
      size_t r = std::min(pChunk, Pn - r0);
      layerNorm(z + r0 * C, zn, r, C, P(SE + "z_norm/weight"), P(SE + "z_norm/bias"));
      if (zInit) CK(cudaMemcpyAsync(z + r0 * C, zInit + r0 * C, r * C * 4, cudaMemcpyDeviceToDevice, STREAM));
      else zInitRows(z + r0 * C, ziRows, ziCols, T, C, r0, r);
      linear(zn, P(SE + "z_recycle/weight"), z + r0 * C, r, C, C, 1.f);
    }
  }
  // the MSA module
  float* m = scratch<float>("be2.msa.m", (size_t)S * T * Cm);
  float* sp = scratch<float>("be2.msa.sp", (size_t)T * Cm);
  linear(sInputs, P(SE + "msa_module/s_proj/weight"), sp, T, Si, Cm);
  msaEmbedK<<<blocks((size_t)S * T * Cm), 256, 0, STREAM>>>(m, Idev("msa"), Idev("has_deletion"), Fdev("deletion_value"),
      Idev("msa_paired"), P(SE + "msa_module/msa_proj/weight"), sp, S, T, Cm);
  const std::string ml = SE + "msa_module/layers/";
  const int msaLayers = dimP(ml + "z_transition/fc1/weight", 0);
  for (int l = 0; l < msaLayers; ++l) {
    pairWeightedAveraging(m, z, l);
    if (FAST && S > 4) transitionHalf(m, nullptr, m, (size_t)S * T, Cm, ml + "msa_transition/", l, true, true, 0);
    else transition(m, m, (size_t)S * T, Cm, ml + "msa_transition/", l);
    outerProductMean(m, z, l);
#if LF_BE2_PAIR16
    if (BE2_Z16 && PAIR_BLOCKS16) {
      PAIR_BLOCKS16(reinterpret_cast<__nv_bfloat16*>(z), ml + "tri_mul_out/", ml + "tri_mul_in/", ml + "z_transition/", l, l + 1);
      continue;
    }
#endif
    TRIMUL(z, ml + "tri_mul_out/", l, true);
    TRIMUL(z, ml + "tri_mul_in/", l, false);
    PAIR_TRANSITION(z, ml + "z_transition/", l);
  }
  const std::string pm = SE + "pairmixer_module/layers/";
  const int mixers = dimP(pm + "transition_z/fc1/weight", 0);
#if LF_BE2_PAIR16
  if (BE2_Z16 && PAIR_BLOCKS16) {
    PAIR_BLOCKS16(reinterpret_cast<__nv_bfloat16*>(z), pm + "tri_mul_out/", pm + "tri_mul_in/", pm + "transition_z/", 0, mixers);
  } else
#endif
  for (int l = 0; l < mixers; ++l) {
    TRIMUL(z, pm + "tri_mul_out/", l, true);
    TRIMUL(z, pm + "tri_mul_in/", l, false);
    PAIR_TRANSITION(z, pm + "transition_z/", l);
  }
}

// distogram logits [P, 64] = W (z + z^T) + b
inline void distogram(const float* z, float* logits) {
  const int T = D_.T, C = 256; size_t Pn = (size_t)T * T;
  const int B = dimP("distogram_module/distogram/weight", 0);
  size_t R = std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 10) / std::max(T, 1)));
  float* zs = scratch<float>("be2.dg.zs", R * T * C);
  for (size_t r0 = 0; r0 < (size_t)T; r0 += R) {
    size_t r = std::min<size_t>(R, T - r0), n = r * T;
    symmetriseRowsK<<<blocks(n * C), 256, 0, STREAM>>>(z, zs, T, C, r0, r);
    linear(zs, P("distogram_module/distogram/weight"), logits + r0 * T * B, n, C, B);
  }
  addBiasRows(logits, P("distogram_module/distogram/bias"), Pn, B);
}

}  // namespace be2

// ESMFold2's language-model shim over ESM-C's tower (plm/esmc.cuh): it mixes all 37 hidden states (the
// embedding, 36 blocks, the last one post the final LayerNorm): single = (sum_k softmax(combine)_k LN(h_k) @
// projection) @ downproject + bias, then the pair [a*b | a-b] -> 512 -> gelu -> 256 -> 256 -> LN.
#pragma once
#include "../../af3/src/kshard.h"
#include "../../plm/esmc.cuh"

#ifndef LF_EF2_SHIM_FUSE
#define LF_EF2_SHIM_FUSE 0
#endif

#if LF_EF2_SHIM_FUSE
// Exact streaming FP32 weighted accumulation for (L+1) -> 1 lm/projection fusion.
// Row/element-isolated: dst[i] = first ? (w * src[i]) : (dst[i] + w * src[i]).
__global__ void shimMixAccK(float* __restrict__ dst, const float* __restrict__ src, float w, size_t n, int first)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3u) == 0u && (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
    const size_t n4 = n >> 2;
    if (t >= n4) return;
    const float4 s = __ldg(reinterpret_cast<const float4*>(src) + t);
    float4 d;
    if (first) {
      d = make_float4(w * s.x, w * s.y, w * s.z, w * s.w);
    } else {
      const float4 prev = reinterpret_cast<const float4*>(dst)[t];
      d = make_float4(prev.x + w * s.x, prev.y + w * s.y, prev.z + w * s.z, prev.w + w * s.w);
    }
    reinterpret_cast<float4*>(dst)[t] = d;
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    const float v = w * src[i];
    dst[i] = first ? v : (dst[i] + v);
  }
}
#else
;
#endif
#endif

// the tower's rows onto the tokens; a token the tower never saw takes the shim at a zero state
__global__ void scatterRowsK(const float* __restrict__ rows, const int* __restrict__ tokenToRow, const float* __restrict__ zero,
                             float* __restrict__ out, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)rows | (uintptr_t)zero | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)T * c4;
    if (t >= n4) return;
    int token = (int)(t / (size_t)c4), c = (int)(t % (size_t)c4), r = tokenToRow[token];
    reinterpret_cast<float4*>(out)[t] = r < 0 ? __ldg(reinterpret_cast<const float4*>(zero) + c)
                                              : __ldg(reinterpret_cast<const float4*>(rows + (size_t)r * C) + c);
    return;
  }
  const size_t n = (size_t)T * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    int token = (int)(i / (size_t)C), c = (int)(i % (size_t)C), r = tokenToRow[token];
    out[i] = r < 0 ? zero[c] : rows[(size_t)r * C + c];
  }
}
#else
;
#endif
__global__ void pairJoinK(const float* __restrict__ s, float* __restrict__ out, int T, int i0, int bi, int C)
#if LF_OWN(0)
{   // [bi*T, 2C]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)s | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)bi * T * c4;
    if (t >= n4) return;
    int c; size_t ij; int i, j;
    if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, uc = (unsigned)c4, ut = (unsigned)T;
      unsigned q = ((uc & (uc - 1)) == 0) ? (u >> (__ffs(c4) - 1)) : (u / uc);
      c = (int)(u - q * uc);
      ij = q;
      unsigned qi = q / ut;
      i = i0 + (int)qi;
      j = (int)(q - qi * ut);
    } else {
      c = (int)(t % c4); ij = t / c4; i = i0 + (int)(ij / T); j = (int)(ij % T);
    }
    float4 a = __ldg(reinterpret_cast<const float4*>(s + (size_t)i * C) + c);
    float4 b = __ldg(reinterpret_cast<const float4*>(s + (size_t)j * C) + c);
    float4* dst = reinterpret_cast<float4*>(out + ij * 2 * C);
    dst[c] = make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    dst[c4 + c] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    return;
  }
  const size_t n = (size_t)bi * T * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = t; idx < n; idx += stride) {
    int c = (int)(idx % (size_t)C); size_t ij = idx / (size_t)C; int i = i0 + (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
    float a = s[(size_t)i * C + c], b = s[(size_t)j * C + c];
    out[ij * 2 * C + c] = a * b;
    out[ij * 2 * C + C + c] = a - b;
  }
}
#else
;
#endif
__global__ void biasGeluK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    int c = ((c4 & (c4 - 1)) == 0) ? (int)(t & (size_t)(c4 - 1)) : (int)(t % (size_t)c4);
    float4 yv = reinterpret_cast<const float4*>(y)[t];
    float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c);
    reinterpret_cast<float4*>(y)[t] = make_float4(geluF(yv.x + bv.x), geluF(yv.y + bv.y), geluF(yv.z + bv.z), geluF(yv.w + bv.w));
    return;
  }
  const size_t n = rows * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) y[i] = geluF(y[i] + b[i % (size_t)C]);
}
#else
;
#endif

// the language model's pair term for pair rows [i0, i0 + b) (i of [T, T, pair]), from the per-token states
// s [T, P]: join, the pair MLP, its LayerNorm - in blocks of `bi` rows, the size languageModel uses
inline int lmPairBlock(int T, int P) { return std::max(1, std::min(T, (int)(((size_t)32 << 20) / ((size_t)T * 2 * P)))); }
// --fast: the join and the pair MLP's hidden rows in bf16 into bf16 GEMMs (f32 accumulation), where the f32 form wrote
// the [rows, 2P] join and the [rows, P] hidden rows in f32. bf16, not f16: ESM-C 6B's states make join products past
// f16's 65504 (the f16 form folded 6MRR to NaN on the 6B model and passed ef2/gate.py's 600M). The output, its bias and
// LayerNorm stay f32.
__global__ void pairJoinBfK(const float* __restrict__ s, __nv_bfloat16* __restrict__ out, int T, int i0, int bi, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = i0 + (int)(ij / T), j = (int)(ij % T);
  float a = __ldg(s + (size_t)i * C + c), b = __ldg(s + (size_t)j * C + c);
  out[ij * 2 * C + c] = __float2bfloat16(a * b);
  out[ij * 2 * C + C + c] = __float2bfloat16(a - b);
}
#else
;
#endif
__global__ void biasGeluBfK(__nv_bfloat16* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) y[t] = __float2bfloat16(geluF(__bfloat162float(y[t]) + __ldg(b + t % C)));
}
#else
;
#endif
inline void lmPairRows(const float* s, int T, int P, int i0, int b, float* o) {
  int bi = lmPairBlock(T, P);
  if (FAST) {
    using B16 = __nv_bfloat16;
    B16* joinB = scratch<B16>("shim.joinbf", (size_t)bi * T * 2 * P); B16* hidB = scratch<B16>("shim.hidbf", (size_t)bi * T * P);
    size_t cells = (size_t)b * T;
    const float one = 1.f, zero = 0.f;
    pairJoinBfK<<<blocks(cells * P), 256, 0, STREAM>>>(s, joinB, T, i0, b, P);
    // (row-major [rows, in] x [in, out]: column-major out x rows, as gemm() and the transition's second GEMM call it)
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, P, (int)cells, 2 * P, &one, Wbf(shimKey("lm/pair_mlp_1/weights")), CUDA_R_16BF, P,
                    joinB, CUDA_R_16BF, 2 * P, &zero, hidB, CUDA_R_16BF, P, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    biasGeluBfK<<<blocks(cells * P), 256, 0, STREAM>>>(hidB, Cw("lm/pair_mlp_1/bias"), cells, P);
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, P, (int)cells, P, &one, Wbf(shimKey("lm/pair_mlp_2/weights")), CUDA_R_16BF, P,
                    hidB, CUDA_R_16BF, P, &zero, o, CUDA_R_32F, P, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    addBias(o, Cw("lm/pair_mlp_2/bias"), cells, P);
    layerNorm(o, o, cells, P, Cw("lm/pair_norm/scale"), Cw("lm/pair_norm/offset"));
    return;
  }
  float* join = scratch<float>("shim.join", (size_t)bi * T * 2 * P); float* hid = scratch<float>("shim.hid", (size_t)bi * T * P);
  size_t cells = (size_t)b * T;
  size_t nVec = (P & 3) == 0 ? cells * (size_t)(P >> 2) : cells * P;
  pairJoinK<<<blocks(nVec), 256, 0, STREAM>>>(s, join, T, i0, b, P);
  gemm(join, Cw("lm/pair_mlp_1/weights"), hid, cells, 2 * P, P);
  biasGeluK<<<blocks(nVec), 256, 0, STREAM>>>(hid, Cw("lm/pair_mlp_1/bias"), cells, P);
  gemm(hid, Cw("lm/pair_mlp_2/weights"), o, cells, P, P);
  addBias(o, Cw("lm/pair_mlp_2/bias"), cells, P);
  layerNorm(o, o, cells, P, Cw("lm/pair_norm/scale"), Cw("lm/pair_norm/offset"));
}
// the tower and the shim: ids [rows] -> the language model's pair term lm_z [T, T, pair] (null lmZ: only
// the per-token states, in scratch "shim.tokens" - a streamed z_init makes the pair as it needs it)
// onState(k, x): every one of the 37 hidden states, for a check
inline void languageModel(const Esmc& e, const int* ids, const int* seq, const int* tokenToRow, int T, float* lmZ,
                          const std::function<void(int, const float*)>& onState) {
  size_t R = e.rows; int C = e.model, P = e.pair;
  // no protein token (a nucleic or ligand-only input): the tower has nothing to read, and every token
  // takes the shim at a zero state - below, through tokenToRow's -1
  float* single = scratch<float>("shim.single", std::max<size_t>(R, 1) * P);
  if (R > 0) {
  // the mix weights, a constant
  std::vector<float> mix(M.len(shimKey("lm/combine")));
  // (af3-any-model's blob holds the mix already softmaxed - ef2/make_walk.py's f/lm/combineSoftmaxed - where an
  // export holds the checkpoint's logits)
  { const float* cmb = M.f(shimKey("lm/combine")); float mx = -INFINITY, s = 0;
    if (M.has("f/lm/combineSoftmaxed") && M.meta("f/lm/combineSoftmaxed") != 0) {
      for (size_t i = 0; i < mix.size(); ++i) mix[i] = cmb[i];
    } else {
      for (size_t i = 0; i < mix.size(); ++i) mx = std::max(mx, cmb[i]);
      for (size_t i = 0; i < mix.size(); ++i) { mix[i] = expf(cmb[i] - mx); s += mix[i]; }
      for (auto& m : mix) m /= s;
    } }
  float* acc = scratch<float>("shim.acc", R * P);
  float* xn = scratch<float>("shim.xn", R * C);
  const float* lmScale = Cw("lm/norm/scale");
  const float* lmOffset = Cw("lm/norm/offset");
#if LF_EF2_SHIM_FUSE
  // Exact algebraic fusion: sum_k mix[k] * (LN(h_k) @ W_proj) == (sum_k mix[k] * LN(h_k)) @ W_proj.
  // Non-fatal scratch allocation falls back cleanly to stock (L+1) GEMMs on OOM.
  float* accC = scratch<float>("shim.accc", R * C, false);
  bool fusedWritten = false;
  auto mixIn = [&](int k, const float* state) {
    if (onState) onState(k, state);
    if (k == e.layers) layerNorm(state, xn, R, C, lmScale, lmOffset);
    if (accC) {
      const size_t n = R * (size_t)C;
      const size_t nWork = ((n & 3u) == 0u && (((uintptr_t)accC | (uintptr_t)xn) & 15u) == 0u) ? (n >> 2) : n;
      shimMixAccK<<<blocks(nWork), 256, 0, STREAM>>>(accC, xn, mix[k], n, fusedWritten ? 0 : 1);
      fusedWritten = true;
    } else {
      gemm(xn, Cw("lm/projection/weights"), acc, R, C, P, k == 0 ? 0.f : 1.f, 0, 0, mix[k]);
    }
  };
  esmcTower(e, ids, seq, mixIn, xn, lmScale, lmOffset);
  if (accC) {
    if (fusedWritten) gemm(accC, Cw("lm/projection/weights"), acc, R, C, P, 0.f, 0, 0, 1.f);
    else CK(cudaMemsetAsync(acc, 0, R * (size_t)P * sizeof(float), STREAM));
  }
#else
  auto mixIn = [&](int k, const float* state) {
    if (onState) onState(k, state);
    if (k == e.layers) layerNorm(state, xn, R, C, lmScale, lmOffset);
    // each layer's projection accumulated in the GEMM itself (alpha = its mix weight, beta = 1 after the first): the
    // same sum as a projection and an axpy pass, in one call and without the R x P buffer - both paths
    gemm(xn, Cw("lm/projection/weights"), acc, R, C, P, k == 0 ? 0.f : 1.f, 0, 0, mix[k]);
  };
  esmcTower(e, ids, seq, mixIn, xn, lmScale, lmOffset);
#endif
  gemm(acc, Cw("lm/downproject/weights"), single, R, P, P);
  addBias(single, Cw("lm/downproject/bias"), R, P);
  }
  // a non-protein token's state is zero: LN(0) is the offset, the mix sums to one
  float* zero = scratch<float>("shim.zero", P);
  float* z1 = scratch<float>("shim.z1", P);
  gemm(Cw("lm/norm/offset"), Cw("lm/projection/weights"), z1, 1, C, P);
  gemm(z1, Cw("lm/downproject/weights"), zero, 1, P, P);
  addBias(zero, Cw("lm/downproject/bias"), 1, P);
  float* s = scratch<float>("shim.tokens", (size_t)T * P);
  scatterRowsK<<<blocks((P & 3) == 0 ? (size_t)T * (P >> 2) : (size_t)T * P), 256, 0, STREAM>>>(single, tokenToRow, zero, s, T, P);
  // the pair, a block of rows at a time
  if (!lmZ) return;
  int bi = lmPairBlock(T, P);
  for (int i0 = 0; i0 < T; i0 += bi) lmPairRows(s, T, P, i0, std::min(bi, T - i0), lmZ + (size_t)i0 * T * P);
}

// The full ESMFold2's MSA encoder (ESMFold2-Fast has none), float32. biohub's modeling_esmfold2.py MSAEncoder,
// MSAEncoderBlock, OuterProductMean and MSAPairWeightedAveraging (modeling_esmfold2_common.py) are the reading:
//
//   m = embed([one-hot(33) * mask | has_deletion | deletion_value]) + project_inputs(s_inputs)[token]
//   per block:  pair += OPM(m)                     Wout(outer(a, b)) / max(pair count, 1), the bias divided too
//               (not the last)  m += PWA(m, pair)  softmax over j of a head's LN(pair) logits, weighting
//                                                  each row's values, gated; m += SwiGLU transition(m)
//               pair += tri out, tri in, pair transition      (the trunk's pair-only block)
//
// Each pass with a fresh draw encodes over z_init. The column mask is shared by
// the fold. Layout [row][token][channel].
#pragma once
#include "trunk.cuh"
#include "opm90.cuh"
#include "msapwa90.cuh"
#include <map>
#include <random>

inline bool hasMsaEncoder() { return M.has("meta/msaBlocks") && M.meta("meta/msaBlocks") > 0; }

// one-hot rows of the embedding where the column is live, the two deletion features always (biohub masks only
// the one-hot: "bias-free MSAEncoder.embed requires zeroed padding"), plus the projected s_inputs
__global__ void msaEmbedEf2K(const int* rows, const float* del, const float* mask, const float* E, const float* fromInputs,
                             float* m, size_t count, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % T);
  float d = del[row];
  float v = mask[row] > 0.f ? E[(size_t)rows[row] * C + c] : 0.f;
  if (d > 0.f) v += E[(size_t)33 * C + c];
  v += 1.57079632679489662f * atanf(d / 3.f) * E[(size_t)34 * C + c];
  m[t] = v + fromInputs[(size_t)token * C + c];
}
// Vectorized 4-channel/thread MSA embed writing bf16 directly (C % 4 == 0; skips atanf/e34 when d == 0)
template <bool INDIRECT = false>
__global__ void msaEmbedEf2Bf16V(const int* __restrict__ rows, const float* __restrict__ del, const float* __restrict__ mask,
                                 const float* __restrict__ E, const float* __restrict__ fromInputs,
                                 __nv_bfloat16* __restrict__ m, size_t count, int T, int C,
                                 const int* chain = nullptr, const int* source = nullptr, int S = 0) {
  const unsigned C4 = (unsigned)C >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C4) return;
  const unsigned c4 = (unsigned)(t % C4);
  const size_t row = t / C4;
  const int token = (int)(row % T);
  size_t src = row;
  if constexpr (INDIRECT) {
    const int slot = (int)(row / T);
    src = (size_t)source[chain[token] * S + slot] * T + token;
  }
  const float d = __ldg(del + src);
  float4 v = __ldg(mask + row) > 0.f
      ? __ldg(reinterpret_cast<const float4*>(E) + (size_t)__ldg(rows + src) * C4 + c4)
      : make_float4(0.f, 0.f, 0.f, 0.f);
  if (d > 0.f) {
    const float4 e33 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)33 * C4 + c4);
    v.x += e33.x; v.y += e33.y; v.z += e33.z; v.w += e33.w;
  }
  if (d != 0.f) {
    const float s34 = 1.57079632679489662f * atanf(d / 3.f);
    const float4 e34 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)34 * C4 + c4);
    v.x = fmaf(s34, e34.x, v.x); v.y = fmaf(s34, e34.y, v.y);
    v.z = fmaf(s34, e34.z, v.z); v.w = fmaf(s34, e34.w, v.w);
  }
  const float4 fi = __ldg(reinterpret_cast<const float4*>(fromInputs) + (size_t)token * C4 + c4);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x + fi.x, v.y + fi.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z + fi.z, v.w + fi.w);
  reinterpret_cast<uint2*>(m)[t] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
inline const __nv_bfloat16* Fbf(const std::string& name) {
  static std::map<const float*, __nv_bfloat16*> copies;
  static const bool hook = (FORGET_HOOKS.push_back([] { copies.clear(); }), true);
  (void)hook;
  const float* f = F(name);
  auto it = copies.find(f);
  if (it != copies.end()) return it->second;
  const size_t n = M.len("f/" + name);
  __nv_bfloat16* b = wpool<__nv_bfloat16>(n);
  ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(f, b, n);
  return copies[f] = b;
}
// x [rows][a | b] (2H) times the row's mask, split into a [rows][H] and b [rows][H]
// (a, b in f16: the product's operands on the f16 tensor-core kernel, its sum over the alignment and P f32)
__global__ void opmSplitK(const float* x, const float* mask, half* a, half* b, size_t rows, int Hh) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Hh) return;
  size_t r = t / Hh; int c = (int)(t % Hh); float k = mask[r];
  a[t] = __float2half(x[r * 2 * Hh + c] * k); b[t] = __float2half(x[r * 2 * Hh + Hh + c] * k);
}
__global__ void opmSplitHV(const half* __restrict__ x, const float* __restrict__ mask,
                           half* __restrict__ a, half* __restrict__ b, size_t rows, int Hh) {
  const unsigned H4 = (unsigned)Hh >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * H4) return;
  const size_t r = t / H4; const unsigned c4 = (unsigned)(t % H4);
  const float k = __ldg(mask + r);
  const __half2 hk = __float2half2_rn(k);
  const uint2 av = reinterpret_cast<const uint2*>(x)[r * 2 * H4 + c4];
  const uint2 bv = reinterpret_cast<const uint2*>(x)[r * 2 * H4 + H4 + c4];
  const __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&av.x), hk);
  const __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&av.y), hk);
  const __half2 b0 = __hmul2(*reinterpret_cast<const __half2*>(&bv.x), hk);
  const __half2 b1 = __hmul2(*reinterpret_cast<const __half2*>(&bv.y), hk);
  reinterpret_cast<uint2*>(a)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1));
  reinterpret_cast<uint2*>(b)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
}
// P [(i, c)][(j, e)] -> Pp [(i, j)][(c, e)]
__global__ void opmPermuteEf2K(const float* P, float* Pp, int bi, int T, int Hh) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * Hh * Hh) return;
  int e = (int)(t % Hh); size_t r = t / Hh; int c = (int)(r % Hh); r /= Hh; int j = (int)(r % T); int i = (int)(r / T);
  Pp[t] = P[(((size_t)i * Hh + c) * T + j) * Hh + e];
}
// ...16 bytes a thread (Hh a multiple of 4; e is innermost on both sides), the index decomposed in 32 bits where it fits:
// the element-wise form's 64-bit divides an element held it at twice its bytes' time on a GH200 (142 us a call for 227 MB)
__global__ void opmPermuteEf2V(const float* __restrict__ P, float* __restrict__ Pp, int bi, int T, int Hh) {
  const unsigned H4 = (unsigned)Hh >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * Hh * H4) return;
  const unsigned e4 = t % H4; unsigned r = t / H4; const unsigned c = r % Hh; r /= Hh; const unsigned j = r % T, i = r / T;
  reinterpret_cast<float4*>(Pp)[t] = reinterpret_cast<const float4*>(P)[(((size_t)i * Hh + c) * T + j) * H4 + e4];
}
// Same permute writing f16 (2x fewer output bytes, feeds f16 tensor-core output projection)
__global__ void opmPermuteEf2VH(const float* __restrict__ P, half* __restrict__ Pp, int bi, int T, int Hh) {
  const unsigned H4 = (unsigned)Hh >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * Hh * H4) return;
  const unsigned e4 = t % H4; unsigned r = t / H4; const unsigned c = r % Hh; r /= Hh; const unsigned j = r % T, i = r / T;
  const float4 v = reinterpret_cast<const float4*>(P)[(((size_t)i * Hh + c) * T + j) * H4 + e4];
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  reinterpret_cast<uint2*>(Pp)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
// Vectorized f16 -> f16 permute (16B/thread = 8 halves, Hh % 8 == 0): P [(i,c)][(j,e)] -> Pp [(i,j)][(c,e)]
__global__ void opmPermuteEf2HH(const half* __restrict__ P, half* __restrict__ Pp, int bi, int T, int Hh) {
  const unsigned H8 = (unsigned)Hh >> 3;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * Hh * H8) return;
  const unsigned e8 = t % H8; unsigned r = t / H8; const unsigned c = r % Hh; r /= Hh; const unsigned j = r % T, i = r / T;
  reinterpret_cast<uint4*>(Pp)[t] = reinterpret_cast<const uint4*>(P)[(((size_t)i * Hh + c) * T + j) * H8 + e8];
}
// Coalesced SMEM-tiled f16 -> f16 permute for Hh=32 (100% coalesced 512B warp reads & writes, XOR-swizzled 0 bank conflicts).
__global__ void __launch_bounds__(256) opmPermuteEf2Tiled32K(const half* __restrict__ P, half* __restrict__ Pp, int bi, int T) {
  __shared__ uint4 smem[32][32];
  const int j0 = (int)blockIdx.x * 8, i = (int)blockIdx.y;
  if (i >= bi) return;
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int jLoc = lane >> 2, e8 = lane & 3, jIn = j0 + jLoc;
  const uint4* P4 = reinterpret_cast<const uint4*>(P);
#pragma unroll
  for (int cg = 0; cg < 4; ++cg) {
    const int c = cg * 8 + warp;
    if (jIn < T) smem[c][((jLoc ^ (c & 7)) << 2) | e8] = P4[(((size_t)i * 32 + c) * T + jIn) * 4 + e8];
  }
  __syncthreads();
  const int jOut = j0 + warp;
  if (jOut < T) {
    uint4* Pp4 = reinterpret_cast<uint4*>(Pp) + ((size_t)i * T + jOut) * 128;
    const int cSub = lane >> 2;
#pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
      const int c = cg * 8 + cSub;
      Pp4[c * 4 + e8] = smem[c][((warp ^ (c & 7)) << 2) | e8];
    }
  }
}
inline void opmPermuteEf2(const float* P, float* Pp, int bi, int T, int Hh) {
  const size_t g = (size_t)bi * T * Hh * (Hh >> 2);
  if ((Hh & 3) == 0 && g < (1ull << 32)) opmPermuteEf2V<<<blocks(g), 256, 0, STREAM>>>(P, Pp, bi, T, Hh);
  else opmPermuteEf2K<<<blocks((size_t)bi * T * Hh * Hh), 256, 0, STREAM>>>(P, Pp, bi, T, Hh);
}
// pair[(i0 + i) j] += (X * scale + b) / max(count, 1)
__global__ void opmAddClampedK(float* pair, const float* X, const float* b, const float* count, int i0, int bi, int T, int C, float scale = 1.f) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  size_t at = (size_t)i0 * T + ij;
  pair[at * C + c] += (X[t] * scale + b[c]) / fmaxf(count[at], 1.f);
}
__global__ void opmAddClampedV(float* __restrict__ pair, const float* __restrict__ X, const float* __restrict__ b,
                               const float* __restrict__ count, int i0, int bi, int T, int C, float scale) {
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const float4 xv = reinterpret_cast<const float4*>(X)[t];
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  float4 pv = reinterpret_cast<const float4*>(pair)[at * C4 + c4];
  pv.x += (xv.x * scale + bv.x) * inv; pv.y += (xv.y * scale + bv.y) * inv;
  pv.z += (xv.z * scale + bv.z) * inv; pv.w += (xv.w * scale + bv.w) * inv;
  reinterpret_cast<float4*>(pair)[at * C4 + c4] = pv;
}
__global__ void opmAddClampedBf16V(__nv_bfloat16* __restrict__ pair, const float* __restrict__ X,
                                   const float* __restrict__ b, const float* __restrict__ count,
                                   int i0, int bi, int T, int C, float scale) {
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const float4 xv = reinterpret_cast<const float4*>(X)[t];
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  const uint2 raw = reinterpret_cast<const uint2*>(pair)[at * C4 + c4];
  const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(p01.x + (xv.x * scale + bv.x) * inv, p01.y + (xv.y * scale + bv.y) * inv);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(p23.x + (xv.z * scale + bv.z) * inv, p23.y + (xv.w * scale + bv.w) * inv);
  reinterpret_cast<uint2*>(pair)[at * C4 + c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
}
__global__ void opmAddClampedBf16HV(__nv_bfloat16* __restrict__ pair, const half* __restrict__ X,
                                    const float* __restrict__ b, const float* __restrict__ count,
                                    int i0, int bi, int T, int C, float scale) {
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const uint2 xraw = reinterpret_cast<const uint2*>(X)[t];
  const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.x));
  const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.y));
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  const uint2 raw = reinterpret_cast<const uint2*>(pair)[at * C4 + c4];
  const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(p01.x + (x01.x * scale + bv.x) * inv, p01.y + (x01.y * scale + bv.y) * inv);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(p23.x + (x23.x * scale + bv.z) * inv, p23.y + (x23.y * scale + bv.w) * inv);
  reinterpret_cast<uint2*>(pair)[at * C4 + c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
}
__global__ void opmAddClampedF32HV(float* __restrict__ pair, const half* __restrict__ X,
                                   const float* __restrict__ b, const float* __restrict__ count,
                                   int i0, int bi, int T, int C, float scale) {
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const uint2 xraw = reinterpret_cast<const uint2*>(X)[t];
  const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.x));
  const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.y));
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  float4 pv = reinterpret_cast<const float4*>(pair)[at * C4 + c4];
  pv.x += (x01.x * scale + bv.x) * inv; pv.y += (x01.y * scale + bv.y) * inv;
  pv.z += (x23.x * scale + bv.z) * inv; pv.w += (x23.y * scale + bv.w) * inv;
  reinterpret_cast<float4*>(pair)[at * C4 + c4] = pv;
}
// Transpose + mask + e4m3 quantize for FP8 OPM contraction (S % 16 == 0, Hh % 4 == 0):
// x [S][T][2*Hh] -> a8 [T*Hh][S], b8 [T*Hh][S] (scaled by OPM8_SC = 8.f -> covers [-56, +56] without clipping)
// (EF2_OPM8_SC: x8 was thought to cover the operands and did not - 1,100-1,400 bytes a million sat at e4m3's ceiling at
// 261-783 residues, LF_E8_SAT=1)
inline float opm8ScEf2() { static const float s = getenv("EF2_OPM8_SC") ? (float)atof(getenv("EF2_OPM8_SC")) : 1.f; return s; }      // (x1: none at the ceiling; x4 50 a million, x2 a handful)
__global__ void opmSplitE4TK(const half* __restrict__ x, const float* __restrict__ mask,
                             uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, int S, int T, int Hh, float sc8) {
  __shared__ uint8_t sA[32][33], sB[32][33];
  const int s0 = (int)blockIdx.x * 32, th0 = (int)blockIdx.y * 32;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int TH = T * Hh;
  const int thIn = th0 + tx;
  const int tIn = thIn / Hh, cIn = thIn - tIn * Hh;
#pragma unroll
  for (int ry = ty; ry < 32; ry += 8) {
    const int s = s0 + ry;
    uint8_t va = 0, vb = 0;
    if (s < S && thIn < TH) {
      const float k = __ldg(mask + (size_t)s * T + tIn) * sc8;
      const size_t base = ((size_t)s * T + tIn) * (2 * Hh) + cIn;
      const __nv_fp8_e4m3 ea(__half2float(__ldg(x + base)) * k);
      const __nv_fp8_e4m3 eb(__half2float(__ldg(x + base + Hh)) * k);
      va = ea.__x; vb = eb.__x;
    }
    sA[ry][tx] = va; sB[ry][tx] = vb;
  }
  __syncthreads();
  const int sOut = s0 + tx;
  if (sOut < S) {
#pragma unroll
    for (int cy = ty; cy < 32; cy += 8) {
      const int thOut = th0 + cy;
      if (thOut < TH) {
        const size_t at = (size_t)thOut * S + sOut;
        a8[at] = sA[tx][cy];
        b8[at] = sB[tx][cy];
      }
    }
  }
}
inline bool msaUseF16() {
  static const bool on = !(getenv("EF2_MSA16") && !atoi(getenv("EF2_MSA16")));
  return FAST && on;
}
inline bool msaUseZ16() {
  static const bool on = !(getenv("EF2_MSA_Z16") && !atoi(getenv("EF2_MSA_Z16")));
  return FAST && on;
}
inline bool msaUseM16() {
  static const bool on = !(getenv("EF2_MSA_M16") && !atoi(getenv("EF2_MSA_M16")));
  return FAST && on;
}
inline void msaOuterProductMean(float* pair, const float* m, const float* mask, int S, int T, int Cm, int C,
                                const std::string& Bn, bool pair16 = false, bool m16 = false,
                                __nv_bfloat16* base = nullptr, float* counts = nullptr) {
  const int Hh = (int)M.meta("meta/opmHidden");
  size_t rows = (size_t)S * T;
  const bool f16 = msaUseF16() && (Hh & 3) == 0;
  static const bool opmF16 = !(getenv("EF2_OPM_F16") && !atoi(getenv("EF2_OPM_F16")));
  // Default on Hopper (ATP ligand audit level on H100/GH200); opt-in via EF2_OPM8=1 off Hopper (Blackwell e973221 saw +0.005 A)
  static const bool opm8On = getenv("EF2_OPM8") ? (atoi(getenv("EF2_OPM8")) != 0 && (fp8TriHopper() || fp8Tensor())) : fp8TriHopper();
  static const size_t opmL2MB = getenv("EF2_OPM_L2_MB") ? (size_t)std::max(4, atoi(getenv("EF2_OPM_L2_MB"))) : 256;
  const bool useOpmF16 = f16 && opmF16 && (Hh & 7) == 0 && (C & 3) == 0 && (size_t)T * T * Hh * (Hh >> 3) < (1ull << 32);
  const bool useOpm8 = useOpmF16 && opm8On && (S & 15) == 0;
  half* a = useOpm8 ? nullptr : scratch<half>("msa.opma", rows * Hh);
  half* b = useOpm8 ? nullptr : scratch<half>("msa.opmb", rows * Hh);
  uint8_t *a8 = nullptr, *b8 = nullptr;
  if (useOpm8 && ef2mpwa90::opmInEnabled(S, T, Cm, Hh, m16)) {
    a8 = scratch<uint8_t>("msa.opma8", rows * Hh);
    b8 = scratch<uint8_t>("msa.opmb8", rows * Hh);
    ef2mpwa90::runOpmIn(reinterpret_cast<const __nv_bfloat16*>(m), F(Bn + "normScale"), F(Bn + "normOffset"),
                        mask, F(Bn + "projection"), a8, b8, S, T, opm8ScEf2());
    e8Sat("ef2 msa: outer product operands", a8, rows * Hh);
    e8Sat("ef2 msa: outer product operands", b8, rows * Hh);
  } else if (!useOpm8 && f16 && ef2mpwa90::opmInEnabled16(S, T, Cm, Hh, m16)) {
    ef2mpwa90::runOpmIn16(reinterpret_cast<const __nv_bfloat16*>(m), F(Bn + "normScale"), F(Bn + "normOffset"),
                          mask, F(Bn + "projection"), a, b, S, T);
  } else if (f16) {
    half* lnh = scratch<half>("msa.lnh", rows * Cm);
    if (m16 && Cm == 128)
      layerNormVK<128, __nv_bfloat16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(
          reinterpret_cast<const __nv_bfloat16*>(m), lnh, rows, F(Bn + "normScale"), F(Bn + "normOffset"));
    else layerNormH(m, lnh, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    half* xh = scratch<half>("msa.opmxh", rows * 2 * Hh);
    ltGemm(lnh, Fh(Bn + "projection"), xh, true, rows, Cm, 2 * Hh, nullptr, false, 0.f);
    if (useOpm8) {
      a8 = scratch<uint8_t>("msa.opma8", rows * Hh);
      b8 = scratch<uint8_t>("msa.opmb8", rows * Hh);
      opmSplitE4TK<<<dim3((unsigned)((S + 31) / 32), (unsigned)((T * Hh + 31) / 32)), dim3(32, 8), 0, STREAM>>>(xh, mask, a8, b8, S, T, Hh, opm8ScEf2());
      e8Sat("ef2 msa: outer product operands", a8, rows * Hh); e8Sat("ef2 msa: outer product operands", b8, rows * Hh);
    } else {
      opmSplitHV<<<blocks(rows * (Hh >> 2)), 256, 0, STREAM>>>(xh, mask, a, b, rows, Hh);
    }
  } else {
    float* ln = scratch<float>("msa.ln", rows * Cm);
    layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    float* x = scratch<float>("msa.opmx", rows * 2 * Hh);
    gemm(ln, F(Bn + "projection"), x, rows, Cm, 2 * Hh);
    opmSplitK<<<blocks(rows * Hh), 256, 0, STREAM>>>(x, mask, a, b, rows, Hh);
  }
  const float one = 1.f, zero = 0.f;
  float* count = counts ? counts : scratch<float>("msa.count", (size_t)T * T);
  if (!counts) CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, S, &one, mask, T, mask, T, &zero, count, T));
  const bool direct = useOpmF16 && pair16 && C == 256 && Hh == 32 && T >= 128 && hopperKernels();
  if (base && !direct)
    CK(cudaMemcpyAsync(pair, base, (size_t)T * T * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  if (useOpmF16) {
    const size_t per16 = (size_t)T * (direct ? (size_t)Hh * Hh : (size_t)(2 * Hh * Hh + C)) * 2;
    const int Bi = (int)std::max<size_t>(1, std::min<size_t>(T, (opmL2MB << 20) / per16));
    half* Ph = scratch<half>("msa.opmPh", (size_t)Bi * T * Hh * Hh);
    half* Pph = direct ? nullptr : scratch<half>("msa.opmPph", (size_t)Bi * T * Hh * Hh);
    half* Xh = direct ? nullptr : scratch<half>("msa.opmXh", (size_t)Bi * T * C);
    const float invS = 1.f / (float)S, scaleS = (float)S;
    const float invS8 = invS / (opm8ScEf2() * opm8ScEf2());
    for (int i0 = 0; i0 < T; i0 += Bi) {
      const int bi = std::min(Bi, T - i0);
      if (useOpm8) {
        fp8GemmTN(T * Hh, bi * Hh, S, invS8, b8, S, 0, a8 + (size_t)i0 * Hh * S, S, 0, Ph, T * Hh, 0, 1, CUDA_R_16F);
      } else {
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &invS, b, CUDA_R_16F, T * Hh, a + (size_t)i0 * Hh, CUDA_R_16F,
                        T * Hh, &zero, Ph, CUDA_R_16F, T * Hh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      }
      if (direct) {
        const size_t start = (size_t)i0 * T;
        opm90::run(Ph, Fh(Bn + "output"), reinterpret_cast<__nv_bfloat16*>(pair) + start * C,
                   F(Bn + "outputBias"), count + start, bi, T, scaleS, base ? base + start * C : nullptr);
        continue;
      }
      if (Hh == 32)
        opmPermuteEf2Tiled32K<<<dim3((unsigned)((T + 7) / 8), (unsigned)bi), 256, 0, STREAM>>>(Ph, Pph, bi, T);
      else
        opmPermuteEf2HH<<<blocks((size_t)bi * T * Hh * (Hh >> 3)), 256, 0, STREAM>>>(Ph, Pph, bi, T, Hh);
      ltGemm(Pph, Fh(Bn + "output"), Xh, true, (size_t)bi * T, Hh * Hh, C, nullptr, false, 0.f);
      const size_t g = (size_t)bi * T * (C >> 2);
      if (pair16)
        opmAddClampedBf16HV<<<blocks(g), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(pair), Xh, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
      else
        opmAddClampedF32HV<<<blocks(g), 256, 0, STREAM>>>(pair, Xh, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
    }
    return;
  }
  size_t per = (size_t)T * (2 * Hh * Hh + C) * 4;                  // a query row's outer products and its update
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / per));
  float* P = scratch<float>("msa.opmP", (size_t)Bi * T * Hh * Hh);
  float* X = scratch<float>("msa.opmX", (size_t)Bi * T * C);
  if (f16 && (size_t)Bi * T * Hh * (Hh >> 2) < (1ull << 32)) {
    half* Pph = scratch<half>("msa.opmPph", (size_t)Bi * T * Hh * Hh);
    const float invS = 1.f / (float)S, scaleS = (float)S;          // keep P O(1) before f16 cast (never overflows at large S)
    for (int i0 = 0; i0 < T; i0 += Bi) {
      int bi = std::min(Bi, T - i0);
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &invS, b, CUDA_R_16F, T * Hh, a + (size_t)i0 * Hh, CUDA_R_16F,
                      T * Hh, &zero, P, CUDA_R_32F, T * Hh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      opmPermuteEf2VH<<<blocks((size_t)bi * T * Hh * (Hh >> 2)), 256, 0, STREAM>>>(P, Pph, bi, T, Hh);
      ltGemm(Pph, Fh(Bn + "output"), X, false, (size_t)bi * T, Hh * Hh, C, nullptr, false, 0.f);
      const size_t g = (size_t)bi * T * (C >> 2);
      if (pair16 && (C & 3) == 0 && g < (1ull << 32))
        opmAddClampedBf16V<<<blocks(g), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(pair), X, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
      else if ((C & 3) == 0 && g < (1ull << 32)) opmAddClampedV<<<blocks(g), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
      else opmAddClampedK<<<blocks((size_t)bi * T * C), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
    }
  } else {
    float* Pp = scratch<float>("msa.opmPp", (size_t)Bi * T * Hh * Hh);
    for (int i0 = 0; i0 < T; i0 += Bi) {
      int bi = std::min(Bi, T - i0);
      // row-major P [(i, c)][(j, e)] = sum_s a[s, i, c] b[s, j, e]; col-major P^T = b (T*H x S) a_blk^T
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &one, b, CUDA_R_16F, T * Hh, a + (size_t)i0 * Hh, CUDA_R_16F,
                      T * Hh, &zero, P, CUDA_R_32F, T * Hh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      opmPermuteEf2(P, Pp, bi, T, Hh);
      gemm(Pp, F(Bn + "output"), X, (size_t)bi * T, Hh * Hh, C);
      opmAddClampedK<<<blocks((size_t)bi * T * C), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C);
    }
  }
}
// w[h][i][j] = softmax over j of flat[(i j)][h] (every token is real: no mask)
// (Tr: the rows i held - a share of them on several GPUs, flat and w those rows alone; 0 for all T)
__global__ void pwaSoftmaxK(const float* flat, float* w, int T, int heads, int Tr = 0) {
  const int Rn = Tr ? Tr : T;
  size_t rowId = blockIdx.x; int h = (int)(rowId / Rn), i = (int)(rowId % Rn);
  float* out = w + rowId * T;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float v = flat[((size_t)i * T + j) * heads + h]; out[j] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < T; j += blockDim.x) out[j] *= inv;
}
// v [s][j][h d + e] -> [h][j][s][e]
template <class TI, class TO>
__global__ void pwaToHeadsK(const TI* v, TO* out, int S, int T, int heads, int d) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * heads * d) return;
  int e = (int)(t % d); size_t r = t / d; int s = (int)(r % S); r /= S; int j = (int)(r % T); int h = (int)(r / T);
  out[t] = v[((size_t)s * T + j) * heads * d + h * d + e];
}
// o [h][i][s][e] -> [s][i][h d + e], times sigmoid(gate)
__device__ __forceinline__ float pwaF(float x) { return x; }
__device__ __forceinline__ float pwaF(half x) { return __half2float(x); }
__device__ __forceinline__ void pwaPut(float* p, float v) { *p = v; }
__device__ __forceinline__ void pwaPut(half* p, float v) { *p = __float2half(v); }
template <class TV>
__global__ void pwaFromHeadsK(const TV* o, const TV* gate, TV* out, int S, int T, int heads, int d) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * heads * d) return;
  int c = (int)(t % (heads * d)); size_t si = t / (heads * d); int i = (int)(si % T), s = (int)(si / T);
  int h = c / d, e = c % d;
  pwaPut(out + t, pwaF(o[(((size_t)h * T + i) * S + s) * d + e]) / (1.f + expf(-pwaF(gate[t]))));
}
// Vectorized f16 pwaToHeads (16B/thread, d % 8 == 0, pads j in [T, Tp) with 0 for aligned batched GEMM)
__global__ void pwaToHeadsHV(const half* __restrict__ v, half* __restrict__ out, int S, int T, int Tp, int heads, int d) {
  const unsigned d8 = (unsigned)d >> 3;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * Tp * S * d8) return;
  const unsigned e8 = (unsigned)(t % d8); size_t r = t / d8;
  const unsigned s = (unsigned)(r % S); r /= S;
  const unsigned j = (unsigned)(r % Tp), h = (unsigned)(r / Tp);
  reinterpret_cast<uint4*>(out)[t] = (j < (unsigned)T)
      ? reinterpret_cast<const uint4*>(v)[((size_t)s * T + j) * (heads * d8) + h * d8 + e8]
      : make_uint4(0u, 0u, 0u, 0u);
}
// Vectorized f16 pwaFromHeads (16B/thread, d % 8 == 0): o[h][i][s][e] * sigmoid(gate[s][i][h*d+e]) -> out[s][i][h*d+e]
__global__ void pwaFromHeadsHV(const half* __restrict__ o, const half* __restrict__ gate, half* __restrict__ out,
                               int S, int T, int heads, int d) {
  const unsigned d8 = (unsigned)d >> 3, wd8 = (unsigned)heads * d8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * wd8) return;
  const unsigned c8 = (unsigned)(t % wd8); const size_t si = t / wd8;
  const unsigned i = (unsigned)(si % T), s = (unsigned)(si / T);
  const unsigned h = c8 / d8, e8 = c8 % d8;
  const uint4 ov = reinterpret_cast<const uint4*>(o)[(((size_t)h * T + i) * S + s) * d8 + e8];
  const uint4 gv = reinterpret_cast<const uint4*>(gate)[t];
  const __half2* oh2 = reinterpret_cast<const __half2*>(&ov);
  const __half2* gh2 = reinterpret_cast<const __half2*>(&gv);
  uint4 rv; __half2* rh2 = reinterpret_cast<__half2*>(&rv);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 of = __half22float2(oh2[k]), gf = __half22float2(gh2[k]);
    rh2[k] = __floats2half2_rn(of.x / (1.f + __expf(-gf.x)), of.y / (1.f + __expf(-gf.y)));
  }
  reinterpret_cast<uint4*>(out)[t] = rv;
}
__global__ void msaAddHalfToBf16K(__nv_bfloat16* __restrict__ y, const half* __restrict__ x, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2bfloat16(__bfloat162float(y[t]) + __half2float(x[t]));
}
__global__ void pwaWeightsHK(const float* w, half* wh, int T, int Tp, size_t rowsN);
template <int D, bool OUT_BF16 = false>
__global__ void __launch_bounds__(128) pwaHeadK(const half* __restrict__ vg, int ldv, const half* __restrict__ wh,
                                                half* __restrict__ out, int S, int T, int Tp, int Wd);
inline void msaPairWeightedAveraging(float* m, const float* pair, int S, int T, int Cm, int C, const std::string& Bn,
                                     bool pair16 = false, bool m16 = false) {
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  size_t rows = (size_t)S * T, P = (size_t)T * T;
  if (msaUseF16() && (d & 7) == 0) {
    const bool useMpwa90 = ef2mpwa90::pwaEnabled(S, T, Cm, heads, d, m16);
    half* lnh = useMpwa90 ? nullptr : scratch<half>("msa.lnh", rows * Cm);
    if (!useMpwa90) {
      if (m16 && Cm == 128)
        layerNormVK<128, __nv_bfloat16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(
            reinterpret_cast<const __nv_bfloat16*>(m), lnh, rows, F(Bn + "normScale"), F(Bn + "normOffset"));
      else layerNormH(m, lnh, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    }
    float* flat = scratch<float>("msa.flat", P * heads);
    size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (2 * (size_t)C));
    half* plnh = scratch<half>("msa.hpln", chunk * C);
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (pair16 && C == 256)
        layerNormVK<256, __nv_bfloat16, half><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
            reinterpret_cast<const __nv_bfloat16*>(pair) + r0 * C, plnh, r, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      else layerNormH(pair + r0 * C, plnh, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      ltGemm(plnh, Fh(Bn + "pairLogits"), flat + r0 * heads, false, r, C, heads, nullptr, false, 0.f);
    }
    if (useMpwa90) {
      ef2mpwa90::runPwa(reinterpret_cast<__nv_bfloat16*>(m), flat, S, T, Bn);
      return;
    }
    float* w = scratch<float>("msa.w", (size_t)heads * P);
    pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
    const int Tp = (T + 7) / 8 * 8;
    half* wh = scratch<half>("msa.hw", (size_t)heads * T * Tp);
    pwaWeightsHK<<<blocks((size_t)heads * T * Tp), 256, 0, STREAM>>>(w, wh, T, Tp, (size_t)heads * T);
    static const bool pwaFused = !(getenv("EF2_PWA_FUSED") && !atoi(getenv("EF2_PWA_FUSED")));
    static const int pwaScEnv = getenv("EF2_PWA_SC") ? std::max(16, atoi(getenv("EF2_PWA_SC"))) : 256;
    constexpr size_t PH_SMEM_B = std::max<size_t>(4 * (32 * 128 + 64 * 32) * 2, (size_t)64 * 136 * 2);
    if (pwaFused && (d == 16 || d == 32) && (Wd & 7) == 0 && fitsSmem(PH_SMEM_B)) {
      const int maxSc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * 2 * Wd * 2)));
      const int Sc = std::min(maxSc, std::min(S, pwaScEnv));
      half* vg = scratch<half>("msa.hvg", (size_t)Sc * T * 2 * Wd);
      half* v = scratch<half>("msa.hv", (size_t)Sc * T * Wd);
      const std::string vgKey = concatColumns("f/" + Bn + "valueGate~", Cm,
                                              {{"f/" + Bn + "value", Wd, false}, {"f/" + Bn + "gate", Wd, false}});
      const half* Wvg = Wh(vgKey);
      const float one = 1.f;
      for (int s0 = 0; s0 < S; s0 += Sc) {
        const int sc = std::min(Sc, S - s0); const size_t cr = (size_t)sc * T;
        const half* lnc = lnh + (size_t)s0 * T * Cm;
        ltGemm(lnc, Wvg, vg, true, cr, Cm, 2 * Wd, nullptr, false, 0.f);
        const int sq = 128 / d;
        const dim3 grid((unsigned)((T + 63) / 64), (unsigned)((sc + sq - 1) / sq), (unsigned)heads);
        if (d == 16) {
          if (m16) {
            static bool a = false; if (!a) { smemAttr((pwaHeadK<16, true>), (int)PH_SMEM_B); a = true; }
            pwaHeadK<16, true><<<grid, 128, PH_SMEM_B, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
          } else {
            static bool a = false; if (!a) { smemAttr((pwaHeadK<16, false>), (int)PH_SMEM_B); a = true; }
            pwaHeadK<16, false><<<grid, 128, PH_SMEM_B, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
          }
        } else {
          if (m16) {
            static bool a = false; if (!a) { smemAttr((pwaHeadK<32, true>), (int)PH_SMEM_B); a = true; }
            pwaHeadK<32, true><<<grid, 128, PH_SMEM_B, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
          } else {
            static bool a = false; if (!a) { smemAttr((pwaHeadK<32, false>), (int)PH_SMEM_B); a = true; }
            pwaHeadK<32, false><<<grid, 128, PH_SMEM_B, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
          }
        }
        if (m16) {
          CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Cm, (int)cr, Wd, &one, Fbf(Bn + "output"), CUDA_R_16BF, Cm,
                          reinterpret_cast<const __nv_bfloat16*>(v), CUDA_R_16BF, Wd, &one,
                          reinterpret_cast<__nv_bfloat16*>(m) + (size_t)s0 * T * Cm, CUDA_R_16BF, Cm,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
          ltGemm(v, Fh(Bn + "output"), m + (size_t)s0 * T * Cm, false, cr, Wd, Cm, nullptr, false, 1.f);
        }
      }
      return;
    }
    int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)Tp * Wd * 2)));
    half* v = scratch<half>("msa.hv", (size_t)Sc * T * Wd);
    half* vh = scratch<half>("msa.hvh", (size_t)Sc * Tp * Wd);
    half* oh = scratch<half>("msa.hoh", (size_t)Sc * T * Wd);
    half* g = scratch<half>("msa.hg", (size_t)Sc * T * Wd);
    const float one = 1.f, zero = 0.f;
    for (int s0 = 0; s0 < S; s0 += Sc) {
      int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
      const half* lnc = lnh + (size_t)s0 * T * Cm;
      ltGemm(lnc, Fh(Bn + "value"), v, true, cr, Cm, Wd, nullptr, false, 0.f);
      pwaToHeadsHV<<<blocks((size_t)heads * Tp * sc * (d >> 3)), 256, 0, STREAM>>>(v, vh, sc, T, Tp, heads, d);
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, T, Tp, &one, vh, CUDA_R_16F, sc * d,
                                    (long long)Tp * sc * d, wh, CUDA_R_16F, Tp, (long long)T * Tp, &zero, oh, CUDA_R_16F,
                                    sc * d, (long long)T * sc * d, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      ltGemm(lnc, Fh(Bn + "gate"), g, true, cr, Cm, Wd, nullptr, false, 0.f);
      pwaFromHeadsHV<<<blocks(cr * (Wd >> 3)), 256, 0, STREAM>>>(oh, g, v, sc, T, heads, d);
      if (m16) {
        half* mtmp = scratch<half>("msa.mtmp", cr * Cm);
        ltGemm(v, Fh(Bn + "output"), mtmp, true, cr, Wd, Cm, nullptr, false, 0.f);
        msaAddHalfToBf16K<<<blocks(cr * Cm), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(m) + (size_t)s0 * T * Cm, mtmp, cr * Cm);
      } else {
        ltGemm(v, Fh(Bn + "output"), m + (size_t)s0 * T * Cm, false, cr, Wd, Cm, nullptr, false, 1.f);
      }
    }
    return;
  }
  float* ln = scratch<float>("msa.ln", rows * Cm);
  layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* flat = scratch<float>("msa.flat", P * heads);
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
  float* pln = scratch<float>("msa.pln", chunk * C);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    layerNorm(pair + r0 * C, pln, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
    gemm(pln, F(Bn + "pairLogits"), flat + r0 * heads, r, C, heads);
  }
  float* w = scratch<float>("msa.w", (size_t)heads * P);
  pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
  // each row's own values, weighted sums, gate and output: a block of rows at a time
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * Wd * 4)));
  float* v = scratch<float>("msa.v", (size_t)Sc * T * Wd); float* vh = scratch<float>("msa.vh", (size_t)Sc * T * Wd);
  float* oh = scratch<float>("msa.oh", (size_t)Sc * T * Wd); float* g = scratch<float>("msa.g", (size_t)Sc * T * Wd);
  const float one = 1.f, zero = 0.f;
  for (int s0 = 0; s0 < S; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
    const float* lnc = ln + (size_t)s0 * T * Cm;
    gemm(lnc, F(Bn + "value"), v, cr, Cm, Wd);
    pwaToHeadsK<<<blocks(cr * Wd), 256, 0, STREAM>>>(v, vh, sc, T, heads, d);
    // per head: O_h (T x sc d) = W_h (T x T) V_h (T x sc d); col-major O^T = V^T W^T
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, T, T, &one, vh, sc * d, (long long)T * sc * d, w, T,
                                 (long long)P, &zero, oh, sc * d, (long long)T * sc * d, heads));
    gemm(lnc, F(Bn + "gate"), g, cr, Cm, Wd);
    pwaFromHeadsK<<<blocks(cr * Wd), 256, 0, STREAM>>>(oh, g, v, sc, T, heads, d);
    gemm(v, F(Bn + "output"), m + (size_t)s0 * T * Cm, cr, Wd, Cm, 1.f);
  }
}

// The same in f16 (MSA Pairformer's --fast; ESMFold2's encoder keeps the f32 form above): the LN'd rows, the values,
// gates and weighted sums f16 into tensor-core GEMMs with f32 accumulation (cuBLASLt), the softmax f32 and its weights
// rounded to f16 for the per-head GEMM, the output projection accumulated straight into the f32 rows
// [heads][T][T] f32 -> [heads][T][Tp] f16, the rows padded to a multiple of 8 with zeros: at an odd T (1,023) the
// per-head GEMM's leading dimension took cuBLAS onto an unaligned sm_75 kernel, 571 of 1,175 ms (2,048 x 1,023)
__global__ void pwaWeightsHK(const float* w, half* wh, int T, int Tp, size_t rowsN) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rowsN * Tp) return;
  size_t r = t / Tp; int j = (int)(t % Tp);
  wh[t] = j < T ? __float2half(w[r * T + j]) : __float2half(0.f);
}
// pair16: the pair's buffer holds bf16 (MSA Pairformer's PAIR_BF16; 256 channels)
// The per-head weighted sum and its gate in one kernel (msaPairWeightedAveragingFast): for each head h,
//   v[s][i][h d + e] = sigmoid(gate[s][i][h d + e]) sum_j w_h[i][j] vals[s][j][h d + e]
// as ONE GEMM a head - M the (sequence, channel) pairs, N the residues i, K the residues j - reading the values where the
// value-gate GEMM wrote them (rows ldv apart: [s][j][values | gates]) and writing the MSA's own layout, the gate applied
// on the way out. cuBLAS's form of it was a 32-column GEMM a (sequence, head) - 35 TFLOPS - and a gate pass after it.
// A block: 4 sequences x 32 channels (128 rows of M) by 64 residues, 4 warps of 64 x 32, K in steps of 32 through 4
// cp.async stages; the values [j][(s, e)] reach the tensor cores through ldmatrix.trans, w_h [i][j] directly.
// wh: [heads][T][Tp] f16 (Tp a multiple of 8, zero past T); d 32
constexpr int PH_SQ = 4, PH_BM = PH_SQ * 32, PH_BN = 64, PH_KT = 32, PH_STAGES = 4, PH_NTH = 128;
constexpr size_t PH_STAGE = (size_t)(PH_KT * PH_BM + PH_BN * PH_KT) * 2;
constexpr int PH_LDO = PH_BM + 8;
constexpr size_t PH_SMEM = std::max(PH_STAGES * PH_STAGE, (size_t)PH_BN * PH_LDO * 2);
__device__ __forceinline__ int phA(int r, int c) { return r * PH_BM + ((((c >> 3) ^ r) & 7) | ((c >> 3) & 8)) * 8 + (c & 7); }   // [32][128]
__device__ __forceinline__ int phB(int r, int c) { return r * PH_KT + ((((c >> 3) ^ (r >> 1)) & 3) << 3) + (c & 7); }          // [64][32]
template <int D, bool OUT_BF16>
__global__ void __launch_bounds__(PH_NTH) pwaHeadK(const half* __restrict__ vg, int ldv, const half* __restrict__ wh,
                                                   half* __restrict__ out, int S, int T, int Tp, int Wd) {
  constexpr int SQ = PH_BM / D, D8 = D / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  auto As = [&](int st) { return (half*)(smem + st * PH_STAGE); };
  auto Bs = [&](int st) { return As(st) + PH_KT * PH_BM; };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, wn = warp >> 1;
  const int i0 = blockIdx.x * PH_BN, s0 = blockIdx.y * SQ, h = blockIdx.z;
  const int tiles = (T + PH_KT - 1) / PH_KT;
  const half* W = wh + (size_t)h * T * Tp;
  // the copies: A 512 chunks (j 32 x 16 = SQ*D8), B 256 (i 64 x 4), every offset once
  constexpr int AIT = PH_KT * PH_BM / 8 / PH_NTH, BIT = PH_BN * PH_KT / 8 / PH_NTH;
  int aDst[AIT], aJ[AIT], bDst[BIT], bK[BIT]; const half* aSrc[AIT]; const half* bSrc[BIT]; bool aOk[AIT], bOk[BIT];
#pragma unroll
  for (int it = 0; it < AIT; ++it) {
    const int q = it * PH_NTH + threadIdx.x, jr = q / 16, rem = q % 16, sl = rem / D8, ec = (rem % D8) * 8;
    aDst[it] = phA(jr, sl * D + ec); aJ[it] = jr; aOk[it] = s0 + sl < S;
    aSrc[it] = vg + ((size_t)(aOk[it] ? s0 + sl : 0) * T + jr) * ldv + h * D + ec;
  }
#pragma unroll
  for (int it = 0; it < BIT; ++it) {
    const int q = it * PH_NTH + threadIdx.x, ir = q / 4, kc = (q % 4) * 8;
    bDst[it] = phB(ir, kc); bK[it] = kc; bOk[it] = i0 + ir < T;
    bSrc[it] = W + (size_t)(bOk[it] ? i0 + ir : 0) * Tp + kc;
  }
  auto issue = [&](int t, int st) {
    const int j0 = t * PH_KT;
    half *a = As(st), *b = Bs(st);
#pragma unroll
    for (int it = 0; it < AIT; ++it) {
      const bool ok = aOk[it] && j0 + aJ[it] < T;
      cpAsync16(a + aDst[it], ok ? aSrc[it] + (size_t)j0 * ldv : vg, ok);
    }
#pragma unroll
    for (int it = 0; it < BIT; ++it) {
      const bool ok = bOk[it] && j0 + bK[it] < Tp;
      cpAsync16(b + bDst[it], ok ? bSrc[it] + j0 : wh, ok);
    }
    cpCommit();
  };
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
#pragma unroll
  for (int t = 0; t < PH_STAGES - 1; ++t) { if (t < tiles) issue(t, t); else cpCommit(); }
  int aFr[2][4], bFr[2][2];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int q = lane >> 3;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) aFr[ks][mt] = phA(ks * 16 + (q >> 1) * 8 + (lane & 7), wm * 64 + mt * 16 + (q & 1) * 8);
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) bFr[ks][n2] = PH_KT * PH_BM + phB(wn * 32 + n2 * 16 + (q >> 1) * 8 + (lane & 7), ks * 16 + (q & 1) * 8);
  }
  uint32_t fa[2][4][4], fb[2][2][4];
  auto load = [&](const half* stage, int ks, int buf) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) ldsm4t(fa[buf][mt], stage + aFr[ks][mt]);
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) ldsm4(fb[buf][n2], stage + bFr[ks][n2]);
  };
  int st = 0, nst = PH_STAGES - 1;
  for (int t = 0; t < tiles; ++t) {
    cpWait<PH_STAGES - 2>();
    __syncthreads();
    if (t + PH_STAGES - 1 < tiles) issue(t + PH_STAGES - 1, nst); else cpCommit();
    nst = nst + 1 == PH_STAGES ? 0 : nst + 1;
    const half* stage = As(st);
    st = st + 1 == PH_STAGES ? 0 : st + 1;
    load(stage, 0, 0);
#pragma unroll
    for (int ks = 0; ks < PH_KT / 16; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < PH_KT / 16) load(stage, ks + 1, cur ^ 1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
          mma16816(acc[mt][2 * n2], fa[cur][mt], fb[cur][n2][0], fb[cur][n2][1]);
          mma16816(acc[mt][2 * n2 + 1], fa[cur][mt], fb[cur][n2][2], fb[cur][n2][3]);
        }
    }
  }
  cpWait<0>();
  __syncthreads();
  // the tile [i][(s, e)] through shared memory, then each (s, i)'s 32 channels gated and stored as 64 contiguous bytes
  half* o = (half*)smem;
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int m = wm * 64 + mt * 16 + g, n = wn * 32 + nt * 8 + tig * 2;
      o[n * PH_LDO + m] = __float2half(acc[mt][nt][0]); o[(n + 1) * PH_LDO + m] = __float2half(acc[mt][nt][1]);
      o[n * PH_LDO + m + 8] = __float2half(acc[mt][nt][2]); o[(n + 1) * PH_LDO + m + 8] = __float2half(acc[mt][nt][3]);
    }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < PH_BN * 16 / PH_NTH; ++it) {
    const int q = it * PH_NTH + threadIdx.x, il = q / 16, rem = q % 16, sl = rem / D8, ec = (rem % D8) * 8;
    const int s = s0 + sl, i = i0 + il;
    if (s >= S || i >= T) { continue; }
    uint4 ov = *reinterpret_cast<const uint4*>(o + il * PH_LDO + sl * D + ec);
    const size_t row = (size_t)s * T + i;
    uint4 gv = *reinterpret_cast<const uint4*>(vg + row * ldv + Wd + h * D + ec);
    const half *op = reinterpret_cast<const half*>(&ov), *gp = reinterpret_cast<const half*>(&gv);
    if constexpr (OUT_BF16) {
      uint4 rv; __nv_bfloat16* rp = reinterpret_cast<__nv_bfloat16*>(&rv);
#pragma unroll
      for (int e = 0; e < 8; ++e) rp[e] = __float2bfloat16(__half2float(op[e]) * sigmH(__half2float(gp[e])));
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out) + row * Wd + h * D + ec) = rv;
    } else {
      uint4 rv; half* rp = reinterpret_cast<half*>(&rv);
#pragma unroll
      for (int e = 0; e < 8; ++e) rp[e] = __float2half(__half2float(op[e]) * sigmH(__half2float(gp[e])));
      *reinterpret_cast<uint4*>(out + row * Wd + h * D + ec) = rv;
    }
  }
}
// B: variants side by side - m [B][S][T][Cm], pair [B][T][T][C] (MSA Pairformer's batched passes); the LayerNorm runs over
// every variant's rows at once, the pair side and the per-head sums a variant at a time
inline void msaPairWeightedAveragingFast(float* m, const float* pair, int S, int T, int Cm, int C, const std::string& Bn,
                                         bool pair16 = false, int B = 1) {
  if (pair16 && C != 256) { fprintf(stderr, "a bf16 pair's pair-weighted averaging is 256 channels\n"); lfExit(1); }
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  size_t rows = (size_t)S * T, P = (size_t)T * T;
  // (msa.lnh: one f16 copy of the normed MSA rows - MSA Pairformer's outer product normalises into the same buffer)
  half* lnAll = scratch<half>("msa.lnh", (size_t)B * rows * Cm);
  layerNormH(m, lnAll, (size_t)B * rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* flat = scratch<float>("msa.flat", P * heads);
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (2 * (size_t)C));
  half* pln = scratch<half>("msah.pln", chunk * C);
  float* w = scratch<float>("msa.w", (size_t)heads * P);
  const int Tp = (T + 7) / 8 * 8;
  half* wh = scratch<half>("msah.w", (size_t)heads * T * Tp);
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * Wd * 2)));
  // the values and gates in one GEMM (valueGate: [Cm][2 Wd]), rows 2 Wd wide
  if (d != 32) { fprintf(stderr, "the fused per-head kernel is 32 channels a head (%d)\n", d); lfExit(1); }
  half* vg = scratch<half>("msah.vg", (size_t)Sc * T * 2 * Wd);
  half* v = scratch<half>("msah.v", (size_t)Sc * T * Wd);
  static bool attr = false;
  if (!attr) { smemAttr((pwaHeadK<32, false>), (int)PH_SMEM); attr = true; }
  for (int b = 0; b < B; ++b) {
    const float* pb = pair16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(pair) + (size_t)b * P * C)
                             : pair + (size_t)b * P * C;
    float* mb = m + (size_t)b * rows * Cm; const half* ln = lnAll + (size_t)b * rows * Cm;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (pair16)
        layerNormVK<256, __nv_bfloat16, half><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
            reinterpret_cast<const __nv_bfloat16*>(pb) + r0 * C, pln, r, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      else layerNormH(pb + r0 * C, pln, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      ltGemm(pln, Fh(Bn + "pairLogits"), flat + r0 * heads, false, r, C, heads, nullptr, false, 0.f);
    }
    pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
    pwaWeightsHK<<<blocks((size_t)heads * T * Tp), 256, 0, STREAM>>>(w, wh, T, Tp, (size_t)heads * T);
    for (int s0 = 0; s0 < S; s0 += Sc) {
      int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
      const half* lnc = ln + (size_t)s0 * T * Cm;
      ltGemm(lnc, Fh(Bn + "valueGate"), vg, true, cr, Cm, 2 * Wd, nullptr, false, 0.f);
      pwaHeadK<32, false><<<dim3((T + PH_BN - 1) / PH_BN, (sc + PH_SQ - 1) / PH_SQ, heads), PH_NTH, PH_SMEM, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
      ltGemm(v, Fh(Bn + "output"), mb + (size_t)s0 * T * Cm, false, cr, Wd, Cm, nullptr, false, 1.f);
    }
  }
}

// --msa-draw=slot|native: how a drawn row's all-gap chain segments are treated (msaEncode)
static std::string EF2_MSA_DRAW = "slot";
inline bool msaDrawFlag(const char* f) {
  if (strncmp(f, "--msa-draw=", 11)) return false;
  std::string v = f + 11;
  if (v != "slot" && v != "native") throw std::runtime_error("--msa-draw=" + v + ": not slot or native");
  EF2_MSA_DRAW = v;
  return true;
}
// z_init (in, out): the encoder's pair. The alignment's rows past 1024 are subsampled keeping the query and
// the a3m's order, and 10% of the non-query rows' columns masked - both drawn from the seed, as biohub's
// model does at inference (msa_max_depth 1024, msa_column_mask_rate 0.1); `deterministic` takes the first rows
// and masks nothing (af3-any-model's reading, for a tensor comparison: grad/test_ef2trunk.cu).
// 🔴 pass: the trunk pass this encoding is for. biohub runs the encoder INSIDE every pass (esm 3.4.1 and 3.5.0,
// model.py _run_one_loop: "Fresh row subsample each iteration (column mask was applied once in forward, before the
// loop)"), so the row draw is the pass's own and the column mask the fold's - the same for every pass. This port
// encoded once and reused that one draw for every pass until 2026-12-03 (ef2.cu, EF2_PASS_MSA)
inline uint64_t msaPassSeed(uint64_t seed, int pass) { return seed ^ 0x4d5341ull ^ ((uint64_t)pass * 0x9e3779b97f4a7c15ull); }
// the pass's rows of the alignment as the encoder reads them: the row draw, the slot fill and the column mask
struct MsaDraw { int S; std::vector<int> rows; std::vector<float> del, mask; };
// Source indices, in sorted chain order. A slot can come from different
// rows on different chains. Native draws use a single group of columns.
struct MsaSelection {
  std::map<int, std::vector<int>> cols;
  std::vector<int> source;
};
inline MsaDraw msaDraw(int T, uint64_t seed, bool deterministic, int pass, MsaSelection* plan = nullptr) {
  const int depth = (int)M.meta("meta/msa_depth");
  const int maxDepth = (int)M.meta("meta/msaMaxDepth");
  const float rate = deterministic ? 0.f : (float)M.meta("meta/msaColumnMaskRate");
  std::mt19937_64 rng(msaPassSeed(seed, pass));          // the pass's row draw
  std::mt19937_64 colRng(seed ^ 0x434f4cull);            // the fold's column mask: the same draw every pass
  std::vector<int> keep(depth);
  for (int s = 0; s < depth; ++s) keep[s] = s;
  if (depth > maxDepth) {
    if (!deterministic) std::shuffle(keep.begin() + 1, keep.end(), rng);
    keep.resize(maxDepth);
    std::sort(keep.begin(), keep.end());
  }
  const int S = (int)keep.size();
  const int* rowsH = M.i("msa/rows"); const float* delH = M.f("msa/deletion");
  const size_t count = plan ? 0 : (size_t)S * T;
  std::vector<int> rows(count);
  std::vector<float> del(count), mask(plan && pass ? 0 : (size_t)S * T, 1.f);
  if (plan) {
    for (size_t c = 0; c < plan->cols.size(); ++c)
      std::copy(keep.begin(), keep.end(), plan->source.begin() + (pass * plan->cols.size() + c) * S);
  } else for (int s = 0; s < S; ++s)
    for (int t = 0; t < T; ++t) { rows[(size_t)s * T + t] = rowsH[(size_t)keep[s] * T + t]; del[(size_t)s * T + t] = delH[(size_t)keep[s] * T + t]; }
  // --msa-draw=slot (EF2_MSA_DRAW, the default): the alignment is each chain's a3m stacked row for row, so a chain
  // shallower than the deepest is all gap past its own depth - and the 1,024 drawn rows keep that ratio (12ER's 886-row
  // chain among ~13,000-row ones: present in ~70 of them). Each drawn row's all-gap segment of a chain is filled from
  // that chain's own undrawn rows holding residues (shuffled from the seed), as cpp/featurise/msa_draw.h's slot draw
  // does for the AF3 lineage; the query row is never filled. On CASP17's six cases with a shallow chain (25 seeds,
  // 200 steps): top-ranked lDDT 0.678 -> 0.739, TM 0.450 -> 0.510, DockQ 0.380 -> 0.405; a case with no shallow chain
  // folds byte-identical. --msa-draw=native keeps biohub's stack as drawn
  if (EF2_MSA_DRAW == "slot" && S < depth) {
    std::map<int, std::vector<int>> local;
    if (!plan) {
      std::vector<int> asym(T);
      CK(cudaMemcpy(asym.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
      for (int t = 0; t < T; ++t) local[asym[t]].push_back(t);
    }
    const auto& cols = plan ? plan->cols : local;
    size_t group = pass * cols.size();
    std::vector<char> drawn(depth, 0);
    for (int k : keep) drawn[k] = 1;
    std::mt19937_64 slotRng(msaPassSeed(seed, pass) ^ 0x534c4f54ull);
    auto holds = [&](const int* r, const std::vector<int>& cs) { for (int t : cs) if (r[t] >= 2) return true; return false; };
    for (auto& [chain, cs] : cols) {
      int* indices = plan ? plan->source.data() + group++ * S : nullptr;
      std::vector<int> donors;
      for (int s = 1; s < depth; ++s) if (!drawn[s] && holds(rowsH + (size_t)s * T, cs)) donors.push_back(s);
      std::shuffle(donors.begin(), donors.end(), slotRng);
      size_t next = 0;
      for (int k = 0; k < S && next < donors.size(); ++k) {
        if (keep[k] == 0 || holds(rowsH + (size_t)keep[k] * T, cs)) continue;
        const int d = donors[next++];
        if (indices) indices[k] = d;
        else for (int t : cs) { rows[(size_t)k * T + t] = rowsH[(size_t)d * T + t]; del[(size_t)k * T + t] = delH[(size_t)d * T + t]; }
      }
    }
  }
  if (!mask.empty() && S > 1 && rate > 0.f) {
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int t = 0; t < T; ++t)
      if (u(colRng) < rate) for (int s = 1; s < S; ++s) mask[(size_t)s * T + t] = 0.f;
  }
  return { S, std::move(rows), std::move(del), std::move(mask) };
}
// Independent of scratch lifetime. The trunk recycles the scratch pool
// between encodings, including immediately after the first pass.
struct ResidentMsa {
  int S = 0, stride = 0;
  bool pairCache = false;
  const int* rows = nullptr;
  const float* del = nullptr;
  int *chain = nullptr, *source = nullptr;
  float *mask = nullptr, *projected = nullptr, *counts = nullptr;
  std::vector<int> groups, indices;
  std::vector<float> columns;

  // Prepare the pass-specific source table while the tower is running.
  void draw(int T, int passes, uint64_t seed) {
    const int depth = (int)M.meta("meta/msa_depth"), limit = (int)M.meta("meta/msaMaxDepth");
    if (depth <= limit || limit <= 0 || passes < 2 || !msaUseM16() || !msaUseF16() ||
        M.meta("meta/msaChannels") != 128 || !hopperKernels() || tri90::smCount() != 114) return;
    MsaSelection plan;
    const int* ids = EF2_MSA_DRAW == "slot" ? M.i("asym_id") : nullptr;
    for (int t = 0; t < T; ++t) plan.cols[ids ? ids[t] : 0].push_back(t);
    const size_t count = plan.cols.size() * limit * passes;
    if (count + (size_t)limit * T > (64u << 20)) return;
    groups.resize(T);
    int group = 0;
    for (const auto& entry : plan.cols) {
      for (int t : entry.second) groups[t] = group;
      ++group;
    }
    S = limit;
    stride = group * S;
    plan.source.resize(count);
    columns = msaDraw(T, seed, false, 0, &plan).mask;
    for (int pass = 1; pass < passes; ++pass) msaDraw(T, seed, false, pass, &plan);
    indices.swap(plan.source);
  }

  void upload(int T, int Si, const float* inputs) {
    if (!S) return;
    auto pad = [](size_t n) { return (n + 63) & ~size_t(63); };
    const size_t words = pad(T) + pad(indices.size()) + pad(columns.size()) + (size_t)T * 128 + (size_t)T * T;
    if (!roomFor(words * 4)) return;
    // The feature segment already owns the full alignment. Only the
    // selections and shared column mask need to cross the bus.
    rows = Idev("msa/rows");
    del = M.dev("msa/deletion");
    chain = dallocT<int>(words);
    source = chain + pad(T);
    mask = reinterpret_cast<float*>(source + pad(indices.size()));
    projected = mask + pad(columns.size());
    counts = projected + (size_t)T * 128;
    CK(cudaMemcpyAsync(chain, groups.data(), T * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(source, indices.data(), indices.size() * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(mask, columns.data(), columns.size() * 4, cudaMemcpyHostToDevice, STREAM));
    const float one = 1.f, zero = 0.f;
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, S, &one, mask, T, mask, T, &zero, counts, T));
    gemm(inputs, F("msaEncoder/projectInputs"), projected, T, Si, 128);
  }
};
inline void msaEncode(float* zi, const float* sInputs, int T, int C, int Si, uint64_t seed, bool deterministic = false,
                      int pass = 0, const ResidentMsa* resident = nullptr) {
  const int Cm = (int)M.meta("meta/msaChannels");
  MsaDraw dr = resident ? MsaDraw{resident->S, {}, {}, {}} : msaDraw(T, seed, deterministic, pass);
  const int S = dr.S; const std::vector<int>& rows = dr.rows; const std::vector<float>& del = dr.del; const std::vector<float>& mask = dr.mask;
  size_t R = (size_t)S * T, P = (size_t)T * T;
  // 🔴 msak.: the encoder's state, live around every block's trunkBlock - so never in a shared family ("msa." is one,
  // and its slots are the trunk's too: with msa.m there, ftr./ftri. wrote over the MSA between blocks, and at 1,211
  // tokens ftri.t2 grew the slot from under it - an illegal address. Only msa.'s per-stage temporaries share)
  const int* rowsD;
  const float* delD;
  float *maskD, *fromInputs;
  if (resident) {
    rowsD = resident->rows; delD = resident->del; maskD = resident->mask; fromInputs = resident->projected;
  } else {
    int* rowBuf = scratch<int>("msak.rows", R);
    float* delBuf = scratch<float>("msak.del", R);
    maskD = scratch<float>("msak.mask", R);
    CK(cudaMemcpyAsync(rowBuf, rows.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(delBuf, del.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(maskD, mask.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
    rowsD = rowBuf; delD = delBuf;
    fromInputs = scratch<float>("msak.fromInputs", (size_t)T * Cm);
    gemm(sInputs, F("msaEncoder/projectInputs"), fromInputs, T, Si, Cm);
  }
  const bool msaM16 = !deterministic && msaUseM16() && msaUseF16() && Cm == 128;
  float* m = nullptr;
  if (msaM16) {
    __nv_bfloat16* m16 = scratch<__nv_bfloat16>("msak.m16", R * Cm);
    if (resident)
      msaEmbedEf2Bf16V<true><<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs,
          m16, R, T, Cm, resident->chain, resident->source + (size_t)pass * resident->stride, S);
    else msaEmbedEf2Bf16V<false><<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs, m16, R, T, Cm);
    m = reinterpret_cast<float*>(m16);
  } else {
    m = scratch<float>("msak.m", R * Cm);
    msaEmbedEf2K<<<blocks(R * Cm), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs, m, R, T, Cm);
  }
  float* pmask = scratch<float>("msak.pmask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(pmask, 1.f, P);
  const int blocksN = (int)M.meta("meta/msaBlocks");
  // Keep the MSA encoder's pair in bf16 across its 4 blocks when ef2Pair16 applies (so its trunkBlocks run the same
  // fused/FP8 bf16 triangle+transition kernels as the main trunk instead of unfused f32/f16; EF2_MSA_Z16=0 off).
  const bool msaZ16 = !deterministic && msaUseZ16() && msaUseF16() && C == 256 && ef2Pair16(T, C) && ((int)M.meta("meta/opmHidden") & 3) == 0;
  __nv_bfloat16* p16 = nullptr;
  const size_t pn = P * C;
  const bool cache = resident && resident->pairCache;
  if (cache) {
    // Reuse the two halves of the FP32 allocation. The second holds
    // the initial BF16 pair, the first is the current encoder result.
    p16 = reinterpret_cast<__nv_bfloat16*>(zi);
    if (!pass) {
      auto* tmp = scratch<__nv_bfloat16>("msak.p16", pn);
      ef2ToBf16K<<<blocks(pn >> 2), 256, 0, STREAM>>>(zi, tmp, pn);
      CK(cudaMemcpyAsync(p16 + pn, tmp, pn * 2, cudaMemcpyDeviceToDevice, STREAM));
    }
  } else if (msaZ16) {
    p16 = scratch<__nv_bfloat16>("msak.p16", pn);
    ef2ToBf16K<<<blocks((pn & 3) == 0 ? (pn >> 2) : pn), 256, 0, STREAM>>>(zi, p16, pn);
  }
  float* zp = msaZ16 ? reinterpret_cast<float*>(p16) : zi;
  float* counts = resident ? resident->counts : nullptr;
  for (int b = 0; b < blocksN; ++b) {
    std::string Bn = "msaEncoder/blocks/" + std::to_string(b) + "/";
    msaOuterProductMean(zp, m, maskD, S, T, Cm, C, Bn + "outerProductMean/", msaZ16, msaM16,
                        cache && !b ? p16 + pn : nullptr, counts);
    if (M.has("f/" + Bn + "pairWeightedAveraging/value")) {
      msaPairWeightedAveraging(m, zp, S, T, Cm, C, Bn + "pairWeightedAveraging/", msaZ16, msaM16);
      rowsTransition(m, R, Cm, Bn + "msaTransition/", msaM16);
    }
    if (msaZ16) {
      const bool was16 = PAIR16; PAIR16 = true;
      const float* wasOnes = tri90::ONES_MASK; tri90::ONES_MASK = pmask;
      tri90::invalidateZeroPlane(); // msa. shares scratch slots with ftri.ab90f8
      trunkBlock(zp, pmask, T, C, "msaEncoder/blocks", b);
      tri90::ONES_MASK = wasOnes;
      PAIR16 = was16;
    } else {
      trunkBlock(zi, pmask, T, C, "msaEncoder/blocks", b);
    }
  }
  if (msaZ16 && !cache) ef2FromBf16K<<<blocks((pn & 3) == 0 ? (pn >> 2) : pn), 256, 0, STREAM>>>(p16, zi, pn);
  // Stream order suffices for reuse. Avoid a device fence between passes.
  if (!cache) releaseScratch({ "msa.", "msak." });
}

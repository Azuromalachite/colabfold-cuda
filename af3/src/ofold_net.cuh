// OFold's network (colabfold-jax network/ofold.py, function by function): the input embedder, the trunk (template
// embedder, the row-gated MSA stack, 32 OFormer blocks), the coordinate denoiser with its noise-gated token refiner,
// the confidence head and the distogram.
#pragma once
#include <climits>
#include "ofold_moe.cuh"

#ifndef LF_OFOLD_TRIMULT80_MX8
#define LF_OFOLD_TRIMULT80_MX8 0
#endif
#if LF_OFOLD_TRIMULT80_MX8 < 0 || LF_OFOLD_TRIMULT80_MX8 > 1
#error "LF_OFOLD_TRIMULT80_MX8 must be 0 or 1"
#endif

namespace ofo {

constexpr int WQ = 32, WK = 128, NTOK = 72, GAP = 69;
constexpr float SIGMA_DATA = 16.f;

// ---------------------------------------------------------------- the fold's tensors on the device
struct Ctx {
  int T = 0, A = 0, NW = 0, AP = 0, S = 0, NT = 0, FA = 0, FT = 0;   // tokens, atoms, windows, padded atoms (NW*32), msa rows, templates, widths
  // per atom, padded to AP (a pad atom: masks 0, token 0)
  float *atomMask, *refMask, *refPos, *charge, *atomFeat;
  int *atomTok, *atomTokNeg, *space, *atomSlot;   // atomTok: a pad atom reads token 0; atomTokNeg: -1
  // per token
  float *tokMask, *tokFeat, *bonds, *polyMask;
  int *repAtom;
  std::vector<int> hTokAtom0, hTokAtoms;   // CSR token -> atoms (host), and on device:
  int *tokStart, *tokList;
  // routing: token modality group (masked -> 0), pair group, window groups (query modality, atom-pair group)
  int *tokGroup, *pairGroup, *atomGroup, *atomPairGroup;
  float *pairMask, *atomQValid, *atomPairValid, *keyValid;   // keyValid [NW*128]: atom_mask at the key slot
  int *kIdx;                                                  // [NW*128] key atom (or -1)
  int *queryTok;                                              // [T] the query's token ids
  int *buckets;                                               // [4][T*T]: residue, token, entity, chain
  std::vector<int> hMsaTok, hMsaDel;                          // [S*T]
  // template
  float *tDist = nullptr, *tPb = nullptr, *tUv = nullptr, *tFr = nullptr; int* tRt = nullptr; float* sameChainMask = nullptr;
  // local geometry [NW*32*128]: the windowed reference vector (3) and its mask
  float *dvec, *dmask;
  bool anyPolymer = false;
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if LF_OFOLD_FLASH90 || (defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT)
  bool allTokLive = false;
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  uint64_t chainFloorMask = 0ull;
#endif
};

// ---------------------------------------------------------------- the shared pieces
template <class TX>
inline void lin(const TX* x, const Wp& w, float* y, size_t rows, int in, int out, const float* b = nullptr, float beta = 0.f) {
  gemm(x, w, y, rows, in, out, b, beta);
}
// AdaptiveLayerNorm: sigmoid(scale + scale_bias) * LN(x) + shift, (scale, shift) = proj(LN_w(c)); c rows repeat with period cRows
__global__ void adaFinishK(float* y, const float* xn, const float* ss, const float* sb, size_t rows, int C, size_t cRows) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  const float* s = ss + (r % cRows) * 2 * C;
  y[t] = sigm(s[c] + sb[c]) * xn[t] + s[C + c];
}
#else
;
#endif
inline void adaLN(const L& p, const float* x, size_t rows, int C, const float* c, size_t cRows, int Cc, float* y) {
  float* cn = tmpf(cRows * Cc); float* ss = tmpf(cRows * 2 * C); float* xn = tmpf(rows * C);
  ln(c, cn, cRows, Cc, p("conditioning_norm/weight"));
  lin(cn, p("conditioning_projection/weight"), ss, cRows, Cc, 2 * C);
  ln(x, xn, rows, C);
  adaFinishK<<<blocks(rows * C), 256, 0, STREAM>>>(y, xn, ss, p("conditioning_scale_bias"), rows, C, cRows);
  fr(cn); fr(ss); fr(xn);
}
// y[r] (+)= x[r] * sigmoid(g[r % gRows])
template <class TY>
__global__ void mulSigPeriodK(TY* y, const float* x, const float* g, size_t rows, int C, size_t gRows, int acc) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  float v = x[t] * sigm(g[(t / C % gRows) * C + t % C]);
  y[t] = stf<TY>(acc ? ldf(y[t]) + v : v);
}
#else
;
#endif
inline size_t linIntoPage(size_t rows, int out) {
  return std::max<size_t>(1, std::min<size_t>(rows, ((size_t)64 << 20) / out));
}
// z += x W^T: in the GEMM itself on a float32 z, through a float32 product and one add on a bf16 one
template <class PT, class TX>
inline void linInto(const TX* x, const Wp& w, PT* z, size_t rows, int in, int out) {
  if constexpr (std::is_same_v<PT, float>) gemm(x, w, z, rows, in, out, nullptr, 1.f);
  else {
    const size_t page = linIntoPage(rows, out);
#if LF_OFOLD_LININTO_BF16 && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      if (!EXACT && w.h && (in & 31) == 0 && (out & 15) == 0 && (((uintptr_t)w.h | (uintptr_t)z) & 15u) == 0 &&
          !dmx8::userNoFp8()) {
        half* xH = nullptr;
        float* yFallback = nullptr;
        for (size_t r0 = 0; r0 < rows; r0 += page) {
          const size_t n = std::min(page, rows - r0);
          const auto* wp = yFallback ? nullptr : dmx8::preparePreQuantX(w.h, z + r0 * (size_t)out, n, in, out, CUDA_R_16BF);
          if (wp) {
            const half* xPtr = nullptr;
            if constexpr (std::is_same_v<TX, half>) {
              xPtr = x + r0 * (size_t)in;
            } else {
              if (!xH) xH = tmp<half>(std::min(rows, page) * (size_t)in, true);
              if (xH) {
                if constexpr (std::is_same_v<TX, float>) {
                  if (((n * (size_t)in) & 3u) == 0 && (((uintptr_t)(x + r0 * (size_t)in) | (uintptr_t)xH) & 15u) == 0)
                    toHalfContigVec4K<<<blocks((n * (size_t)in) >> 2), 256, 0, STREAM>>>(x + r0 * (size_t)in, xH, (n * (size_t)in) >> 2);
                  else
                    toHalfRowsK<float><<<blocks(n * (size_t)in), 256, 0, STREAM>>>(x + r0 * (size_t)in, xH, n, in, in);
                } else {
                  toHalfRowsK<TX><<<blocks(n * (size_t)in), 256, 0, STREAM>>>(x + r0 * (size_t)in, xH, n, in, in);
                }
              }
              xPtr = xH;
            }
            const cublasStatus_t st = dmx8::gemmHalfBetaStatus(xPtr, wp, z + r0 * (size_t)out, n, in, out, CUDA_R_16BF, 1.0f);
            if (st == CUBLAS_STATUS_SUCCESS) continue;
            if (st != CUBLAS_STATUS_NOT_SUPPORTED) lfFailJob("ofold: linInto mx8 bf16 gemm failed");
          }
          // Release staging before requesting the FP32 page. Reuse this
          // fallback for the remaining (same size or smaller) pages.
          fr(xH);
          if (!yFallback) yFallback = tmpf(std::min(rows, page) * (size_t)out);
          gemm(x + r0 * (size_t)in, w, yFallback, n, in, out);
          add(z + r0 * (size_t)out, yFallback, n * (size_t)out);
        }
        fr(yFallback);
        fr(xH);
        return;
      }
    }
#endif
    float* y = tmpf(std::min(rows, page) * out);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
      gemm(x + r0 * in, w, y, n, in, out);
      add(z + r0 * out, y, n * out);
    }
    fr(y);
  }
}
// x where valid (rows) else 0
template <class TY, class TX>
__global__ void maskRowsK(TY* y, const TX* x, const float* valid, size_t rows, int C, size_t vRows) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  y[t] = stf<TY>(valid[(t / C) % vRows] != 0.f ? ldf(x[t]) : 0.f);
}
#else
;
#endif
#ifndef LF_OFOLD_MASK_LN_FUSE
#define LF_OFOLD_MASK_LN_FUSE 0
#endif
#if LF_OFOLD_MASK_LN_FUSE < 0 || LF_OFOLD_MASK_LN_FUSE > 1
#error "LF_OFOLD_MASK_LN_FUSE must be 0 or 1"
#endif

#if LF_OFOLD_MASK_LN_FUSE
// Vectorized float4 maskRows (4x fewer threads, skips % when vRows == rows).
__global__ void __launch_bounds__(256)
maskRowsVec4K(float4* y, const float4* x, const float* __restrict__ valid,
              size_t rows, int C4, size_t vRows) 
#if LF_OFOLD_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = rows * (size_t)C4;
  if (t >= total) return;
  const size_t r = t / (size_t)C4;
  const size_t vr = (vRows == rows) ? r : (r % vRows);
  y[t] = (valid[vr] != 0.f) ? x[t] : make_float4(0.f, 0.f, 0.f, 0.f);
}
#else
;
#endif

#if LF_OFOLD_FUSE_ELEM
// Fused maskRows<float,float> + lnRegK<float,float,2> for C==64.
// Uses explicit sequential accumulation (v = 0; v += d0*d0; v += d1*d1;) to match lnRegK FMA order (0-ULP).
__global__ void __launch_bounds__(256)
maskLnReg64K(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ valid,
             size_t rows, const float* __restrict__ w, const float* __restrict__ b, float eps) 
#if LF_OFOLD_OWN(0)
{
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = (int)(threadIdx.x & 31);
  if (r >= rows) return;
  const bool ok = (valid[r] != 0.f);
  const float* xr = x + r * 64u;
  const float xv[2] = {ok ? xr[lane] : 0.f, ok ? xr[lane + 32] : 0.f};
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) s += xv[k];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / 64.f;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const float d = xv[k] - mu;
    v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / 64.f + eps);
  float* yr = y + r * 64u;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int c = lane + k * 32;
    float t = (xv[k] - mu) * inv;
    if (w) t *= w[c];
    if (b) t += b[c];
    yr[c] = t;
  }
}
#else
;
#endif
#endif  // LF_OFOLD_FUSE_ELEM
#endif

template <class TY, class TX>
inline void maskRows(TY* y, const TX* x, const float* valid, size_t rows, int C, size_t vRows = 0) {
  if (!rows) return;
  const size_t vr = vRows ? vRows : rows;
#if LF_OFOLD_MASK_LN_FUSE
  if constexpr (std::is_same_v<TX, float> && std::is_same_v<TY, float>) {
    if (C > 0 && (C & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15u) == 0) {
      maskRowsVec4K<<<blocks(rows * (size_t)(C >> 2)), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x), valid, rows, C >> 2, vr);
      return;
    }
  }
#endif
  maskRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, valid, rows, C, vr);
}
// SwiGluFeedForward (dense): x += output(silu(gate x) * value x)
// (rows a page at a time, its hidden ~0.5 GB: the confidence head's pair transition is 2048 wide, 10 GB at 1,100 tokens
// whole; rows are independent, so the pages are the same arithmetic)
inline void swigluDense(const L& p, const float* x, float* out, size_t rows, int C, float beta) {
  const int Hd = p.dim("gate_projection/weight", 0);
  const size_t page = std::max<size_t>(1024, std::min<size_t>(rows, ((size_t)128 << 20) / Hd));
  float* g = tmpf(std::min(rows, page) * Hd); float* v = tmpf(std::min(rows, page) * Hd);
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const size_t n = std::min(page, rows - r0);
    lin(x + r0 * C, p("gate_projection/weight"), g, n, C, Hd);
    lin(x + r0 * C, p("value_projection/weight"), v, n, C, Hd);
    gate(g, g, v, n * Hd, 1);
    lin(g, p("output_projection/weight"), out + r0 * C, n, Hd, C, nullptr, beta);
  }
  fr(g); fr(v);
}
#ifndef LF_OFOLD_SWIGLU_L2_PAGE
#define LF_OFOLD_SWIGLU_L2_PAGE 0
#endif
#if LF_OFOLD_SWIGLU_L2_PAGE < 0 || LF_OFOLD_SWIGLU_L2_PAGE > 1
#error "LF_OFOLD_SWIGLU_L2_PAGE must be 0 or 1"
#elif LF_OFOLD_SWIGLU_L2_PAGE == 1 && !LF_OFOLD_LIN80
#warning "LF_OFOLD_SWIGLU_L2_PAGE requires LF_OFOLD_LIN80=1"
#endif
#if LF_OFOLD_LIN80
inline void swigluDenseH(const L& p, const half* xH, float* out, size_t rows, int C, float beta) {
  const int Hd = p.dim("gate_projection/weight", 0);
  const Wp wG = p("gate_projection/weight"), wV = p("value_projection/weight"), wO = p("output_projection/weight");
  const half* wGV = lin80::getConcat2Half(wG.h, Hd, wV.h, Hd, C);
#if LF_OFOLD_SWIGLU_L2_PAGE
  // Hd=2048 gives 8192 rows, or 64 MiB of gvH and 16 MiB of sQ.
  // Preserve original page boundaries and the minimum rows/work for MX8.
  const size_t full = std::max<size_t>(1024, ((size_t)128 << 20) / Hd);
  const size_t cap = std::max<size_t>(1024, ((size_t)16 << 20) / Hd);
  const auto largeEnough = [=](size_t n) {
    return n >= 256 && (double)C * (double)n * (double)Hd >= 1.0e9;
  };
  const bool split = wGV && cap < full && !(cap % 256) && !(full % cap) && largeEnough(cap / 2 - 127);
  const size_t page = split ? cap : full;
#else
  const size_t page = std::max<size_t>(1024, std::min<size_t>(rows, ((size_t)128 << 20) / Hd));
#endif
  if (wGV) {
    half* gvH = tmp<half>(std::min(rows, page) * (size_t)(2 * Hd));
#if LF_OFOLD_SWIGLU_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    half* sH = nullptr;
#else
    half* sH = tmp<half>(std::min(rows, page) * (size_t)Hd);
#endif
#if LF_OFOLD_SWIGLU_L2_PAGE
    for (size_t r0 = 0, n = 0; r0 < rows; r0 += n) {
      const size_t left = rows - r0;
      n = std::min(page, left);
      // Rebalance just the last two pieces of the same original page. A
      // short tail must not silently change MX8 to FP16 (e.g. 8193 rows).
      // The first piece is at least as large so a lazy sH stays sufficient.
      if (split && left > page && left < 2 * page && rows % full > page && !largeEnough(left - page))
        n = ((left + 255) / 256) * 128;
#else
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
#endif
      lin80::gemmHalfOutRaw(xH + r0 * (size_t)C, wGV, gvH, n, C, 2 * Hd);
#if LF_OFOLD_SWIGLU_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      if (beta == 0.f && !EXACT && (Hd & 31) == 0 && (C & 15) == 0 && n >= 256 && n <= (size_t)INT_MAX &&
          (double)C * (double)n * (double)Hd >= 1.0e9 &&
          (((uintptr_t)gvH | (uintptr_t)wO.h | (uintptr_t)(out + r0 * (size_t)C)) & 15u) == 0 &&
          !dmx8::userNoFp8()) {
        if (const auto* wp = dmx8::preparePreQuantX(wO.h, out + r0 * (size_t)C, n, Hd, C, CUDA_R_32F)) {
          dmx8::TmpGuard<uint8_t> sQ(n * (size_t)Hd);
          dmx8::TmpGuard<uint8_t> sSc(dmx8::sfSize((int)n, Hd));
          if (sQ && sSc) {
            dmx8::launchSwigluHalfSplitToMx8(gvH, sQ.get(), sSc.get(), n, Hd);
            const cublasStatus_t st = dmx8::gemmPreQuantXStatus(
                sQ.get(), sSc.get(), wp, out + r0 * (size_t)C, n, Hd, C, CUDA_R_32F, 0.f);
            if (st == CUBLAS_STATUS_SUCCESS) continue;
            if (st != CUBLAS_STATUS_NOT_SUPPORTED) lfFailJob("ofold: swiglu mx8 gemm failed");
          }
        }
      }
      // All later pages have at most n rows. Allocate only after the
      // optimized path has released both optional scratch allocations.
      if (!sH) sH = tmp<half>(n * (size_t)Hd);
#endif
      lin80::swigluHalfSplit(gvH, sH, n, Hd);
      lin(sH, wO, out + r0 * (size_t)C, n, Hd, C, nullptr, beta);
    }
    fr(gvH); fr(sH);
    return;
  }
  float* g = tmpf(std::min(rows, page) * Hd); float* v = tmpf(std::min(rows, page) * Hd);
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const size_t n = std::min(page, rows - r0);
    lin(xH + r0 * (size_t)C, wG, g, n, C, Hd);
    lin(xH + r0 * (size_t)C, wV, v, n, C, Hd);
    gate(g, g, v, n * Hd, 1);
    lin(g, wO, out + r0 * (size_t)C, n, Hd, C, nullptr, beta);
  }
  fr(g); fr(v);
}
#endif
// MoETransition (unconditioned), residual: x += MoE(LN(x * valid)); groups / valid repeat with period gRows.
// A stack built without experts (the confidence head's) is a plain Transition: x += SwiGLU(LN(x)), no mask.
// (rows a page at a time, each ~0.5 GB of float32 - positions are routed and transformed independently - so a pair
// transition holds no whole-pair float32 copy; on a float32 x the dense form accumulates in its GEMM as before)
template <class TX>
inline void moeTransition(const L& p, TX* x, size_t rows, int C, const int* groups, const float* valid) {
  const size_t page = std::max<size_t>(65536, std::min<size_t>(rows, ((size_t)128 << 20) / C));
  const bool dense = !p.has("feed_forward/router/weight");
#if LF_OFOLD_LIN80
  if (dense && !EXACT && p.sub("feed_forward")("gate_projection/weight").h &&
      p.sub("feed_forward")("value_projection/weight").h && p.sub("feed_forward")("output_projection/weight").h) {
    half* hH = tmp<half>(std::min(rows, page) * (size_t)C);
    float* o = std::is_same_v<TX, float> ? nullptr : tmpf(std::min(rows, page) * (size_t)C);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
      TX* xp = x + r0 * (size_t)C;
      ln(xp, hH, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
      if constexpr (std::is_same_v<TX, float>) {
        swigluDenseH(p.sub("feed_forward"), hH, xp, n, C, 1.f);
      } else {
        swigluDenseH(p.sub("feed_forward"), hH, o, n, C, 0.f);
        add(xp, o, n * (size_t)C);
      }
    }
    fr(hH); fr(o);
    return;
  }
#endif
  float* h = tmpf(std::min(rows, page) * C);
  float* o = dense && std::is_same_v<TX, float> ? nullptr : tmpf(std::min(rows, page) * C);
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const size_t n = std::min(page, rows - r0);
    TX* xp = x + r0 * C;
    if (dense) {
      ln(xp, h, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
      if constexpr (std::is_same_v<TX, float>) swigluDense(p.sub("feed_forward"), h, xp, n, C, 1.f);
      else { swigluDense(p.sub("feed_forward"), h, o, n, C, 0.f); add(xp, o, n * C); }
      continue;
    }
#if LF_OFOLD_MASK_LN_FUSE && LF_OFOLD_FUSE_ELEM
    // The fused reduction follows lnRegK. Keep the generic lnK fallback when
    // register layer norm is disabled, including builds using the vector mask.
    const auto fuseMask = [&]() {
      if constexpr (std::is_same_v<TX, float>) {
        if (C == 64) {
          const int bs = lnBlockThreads(n);
          maskLnReg64K<<<blocks(n * 32u, bs), bs, 0, STREAM>>>(
              xp, h, valid + r0, n, p("input_norm/weight"), p.opt("input_norm/bias"), 1e-5f);
          return true;
        }
      }
      return false;
    };
    if (!fuseMask())
#endif
    {
      maskRows(h, xp, valid + r0, n, C);
      ln(h, h, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
    }
#if LF_OFOLD_MOE80_FS_H16 && LF_OFOLD_MOE80_FS_H16_ADD
    if constexpr (std::is_same_v<TX, float>) {
      if (C == 64 && (((uintptr_t)xp) & 15u) == 0) {
        moe80::ScopedCombineAddDst cad(xp);
        moeSwiglu(p.sub("feed_forward"), h, o, n, C, groups + r0, valid + r0);
        const size_t d = cad.rowsDone();
        if (d < n) add(xp + d * (size_t)C, o + d * (size_t)C, (n - d) * (size_t)C);
        continue;
      }
    }
#endif
    moeSwiglu(p.sub("feed_forward"), h, o, n, C, groups + r0, valid + r0);   // (a routed transition always has its mask)
    add(xp, o, n * C);
  }
  fr(h); fr(o);
}
// MoETransition (conditioned), residual: x += MoE(adaLN(x*v, c*v)) * sigmoid(gate(c*v)); c repeats with period cRows
inline void moeCondTransition(const L& p, float* x, size_t rows, int C, const float* c, size_t cRows, int Cc,
                              const int* groups, const float* valid) {
  float* xm = tmpf(rows * C); float* cm = tmpf(cRows * Cc); float* h = tmpf(rows * C); float* g = tmpf(cRows * C);
  maskRows(xm, x, valid, rows, C);
  maskRows(cm, c, valid, cRows, Cc);
  adaLN(p.sub("conditioned_norm"), xm, rows, C, cm, cRows, Cc, h);
  // (adaLN's output on a masked row is not zero: the MoE masks it, as the reference's does)
  maskRows(h, h, valid, rows, C);
  moeSwiglu(p.sub("feed_forward"), h, xm, rows, C, groups, valid);
  lin(cm, p("conditioning_gate_projection/weight"), g, cRows, Cc, C, p("conditioning_gate_projection/bias"));
  mulSigPeriodK<<<blocks(rows * C), 256, 0, STREAM>>>(x, xm, g, rows, C, cRows, 1);
  fr(xm); fr(cm); fr(h); fr(g);
}
// multihead_attention's projections around attention(): upd[B*Lq, Cout] = out(o * sigmoid(gate(qin)))
template <class TX>
inline void mha(const L& a, const TX* qin, const TX* kvin, int B, int Lq, int Lk, int Cq, int Ckv, int H,
                AttnP ap, float* upd) {
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
#if LF_OFOLD_LIN80
  const Wp wQ = a("query_projection/weight"), wK = a("key_projection/weight"),
           wV = a("value_projection/weight"), wG = a("gate_projection/weight"), wO = a("output_projection/weight");
  if (!EXACT && wQ.h && wK.h && wV.h && wG.h && wO.h) {
    const size_t nqRows = (size_t)B * (size_t)Lq;
    const size_t nkRows = (size_t)B * (size_t)Lk;
    const float* qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
    if (qin == kvin && Cq == Ckv && Lq == Lk) {
      if (const half* wQKVg = lin80::getConcat4Half(wQ.h, inner, wK.h, inner, wV.h, inner, wG.h, inner, Cq)) {
        float* qkvg = tmpf(nqRows * (size_t)(4 * inner));
        float* o = tmpf(nqRows * (size_t)inner);
        lin80::gemmFloatOutRaw(qin, wQKVg, qkvg, nqRows, Cq, 4 * inner);
        if (qBias) lin80::addBiasStrided(qkvg, qBias, nqRows, inner, 4 * inner);
        ap.q = qkvg; ap.k = qkvg + inner; ap.v = qkvg + 2 * inner; ap.o = o;
        ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
        ap.ldq = ap.ldk = ap.ldv = 4 * inner; ap.ldo = inner;
        attention(ap);
        half* oH = tmp<half>(nqRows * (size_t)inner);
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
        float* o = tmpf(nqRows * (size_t)inner);
        lin80::gemmFloatOutRaw(qin, wQG, qg, nqRows, Cq, 2 * inner);
        if (qBias) lin80::addBiasStrided(qg, qBias, nqRows, inner, 2 * inner);
        lin80::gemmFloatOutRaw(kvin, wKV, kv, nkRows, Ckv, 2 * inner);
        ap.q = qg; ap.k = kv; ap.v = kv + inner; ap.o = o;
        ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
        ap.ldq = 2 * inner; ap.ldk = ap.ldv = 2 * inner; ap.ldo = inner;
        attention(ap);
        half* oH = tmp<half>(nqRows * (size_t)inner);
        lin80::mulSigStridedToHalf(oH, o, qg + inner, nqRows, inner, 2 * inner);
        fr(o); fr(qg); fr(kv);
        lin(oH, wO, upd, nqRows, inner, Cout);
        fr(oH);
        return;
      }
    }
  }
#endif
  float* q = tmpf((size_t)B * Lq * inner); float* g = tmpf((size_t)B * Lq * inner);
  float* k = tmpf((size_t)B * Lk * inner); float* v = tmpf((size_t)B * Lk * inner); float* o = tmpf((size_t)B * Lq * inner);
  lin(qin, a("query_projection/weight"), q, (size_t)B * Lq, Cq, inner, a.opt("query_projection/bias"));
  lin(kvin, a("key_projection/weight"), k, (size_t)B * Lk, Ckv, inner);
  lin(kvin, a("value_projection/weight"), v, (size_t)B * Lk, Ckv, inner);
  lin(qin, a("gate_projection/weight"), g, (size_t)B * Lq, Cq, inner);
  ap.q = q; ap.k = k; ap.v = v; ap.o = o; ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
  ap.ldq = ap.ldk = ap.ldv = ap.ldo = inner;
  attention(ap);
  mulSig(o, g, (size_t)B * Lq * inner);
  lin(o, a("output_projection/weight"), upd, (size_t)B * Lq, inner, Cout);
  fr(q); fr(g); fr(k); fr(v); fr(o);
}
#if LF_OFOLD_FLASH80_V2
// Native FP16 MHA fast path: gemmHalfOut Q/K/V/G -> ofoldFlash80V2/HACC (fused sigmoid(g) -> half* oH) -> out proj.
inline bool mhaHalf80(const L& a, const half* qinH, const half* kvinH, int B, int Lq, int Lk, int Cq, int Ckv, int H,
                      ofoldFlash80::AttnP16 ap16, float* upd
#if LF_OFOLD_FLASH90
                      , bool allTokLive = false, bool biasPre = false
#endif
                      ) {
  if (EXACT || !ofoldFlash80::readyV2()) return false;
  const Wp qw = a("query_projection/weight"), kw = a("key_projection/weight"),
           vw = a("value_projection/weight"), gw = a("gate_projection/weight"),
           ow = a("output_projection/weight");
  if (!qw.h || !kw.h || !vw.h || !gw.h || !ow.h) return false;
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  if (!ofoldFlash80::canLaunch16(B, Lq, Lk, H, D, inner, inner, inner, inner, inner)) return false;
  const size_t qn = (size_t)B * (size_t)Lq * (size_t)inner;
  const size_t kn = (size_t)B * (size_t)Lk * (size_t)inner;
#if LF_OFOLD_FLASH90 && LF_OFOLD_LIN80
  if (qinH == kvinH && Cq == Ckv && Lq == Lk) {
    const float* qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
    const bool wantTri = ofo::flash90::wantTriAttn32Shape(
        ap16.biasH, ap16.bP, ap16.bB, ap16.bH, ap16.bQ, B, Lq, Lk, H, D, qBias, ap16.mask != nullptr, allTokLive);
    const bool wantTok = !wantTri && ofo::flash90::wantTokAttn48Shape(
        ap16.biasH, ap16.bP, ap16.bB, ap16.bH, ap16.bQ, B, Lq, Lk, H, D, qBias, ap16.mask != nullptr, allTokLive);
    if (wantTri || wantTok) {
      if (const half* wQKVg = lin80::getConcat4Half(qw.h, inner, kw.h, inner, vw.h, inner, gw.h, inner, Cq)) {
        const size_t nqRows = (size_t)B * (size_t)Lq;
        half* qkvgH = tmp<half>(nqRows * (size_t)(4 * inner));
        TmpFree<half> qkvgHG(qkvgH);
        half* oH = tmp<half>(qn);
        TmpFree<half> oHG(oH);
        lin80::gemmHalfOutRaw(qinH, wQKVg, qkvgH, nqRows, Cq, 4 * inner);
        bool ok = wantTri
            ? ofo::flash90::tryTriAttn32(qkvgH, ap16.biasH, ap16.bP, ap16.bB, ap16.bH, ap16.bQ,
                                         oH, B, Lq, Lk, H, D, qBias, ap16.mask != nullptr, allTokLive)
            : ofo::flash90::tryTokAttn48(qkvgH, ap16.biasH, ap16.bP, ap16.bB, ap16.bH, ap16.bQ,
                                         oH, B, Lq, Lk, H, D, qBias, ap16.mask != nullptr, allTokLive, biasPre);
        if (!ok) {
          ap16.q = qkvgH; ap16.k = qkvgH + inner; ap16.v = qkvgH + 2 * inner; ap16.g = qkvgH + 3 * inner;
          ap16.qBias = qBias; ap16.oH = oH; ap16.oF = nullptr;
          ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D;
          ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = 4 * inner; ap16.ldo = inner;
          ok = ofoldFlash80::tryLaunch16(ap16);
        }
        fr(qkvgH);
        if (ok) lin(oH, ow, upd, nqRows, inner, Cout);
        fr(oH);
        return ok;
      }
      if constexpr (ofo::flash90::traceEnabled()) {
        if (wantTri) ++ofo::flash90::traceStats().tri32Fb;
        else ++ofo::flash90::traceStats().tok48Fb;
      }
    }
  }
#elif LF_OFOLD_FLASH90
  (void)allTokLive;
  (void)biasPre;
#endif
  half* qH = tmp<half>(qn);
  half* kH = tmp<half>(kn);
  half* vH = tmp<half>(kn);
  half* gH = tmp<half>(qn);
  half* oH = tmp<half>(qn);
  gemmHalfOut(qinH, qw, qH, (size_t)B * (size_t)Lq, Cq, inner);
  gemmHalfOut(kvinH, kw, kH, (size_t)B * (size_t)Lk, Ckv, inner);
  gemmHalfOut(kvinH, vw, vH, (size_t)B * (size_t)Lk, Ckv, inner);
  gemmHalfOut(qinH, gw, gH, (size_t)B * (size_t)Lq, Cq, inner);
  ap16.q = qH; ap16.k = kH; ap16.v = vH; ap16.g = gH;
  ap16.qBias = a.has("query_projection/bias") ? (const float*)a("query_projection/bias") : nullptr;
  ap16.oH = oH; ap16.oF = nullptr;
  ap16.B = B; ap16.Lq = Lq; ap16.Lk = Lk; ap16.H = H; ap16.D = D;
  ap16.ldq = ap16.ldk = ap16.ldv = ap16.ldg = ap16.ldo = inner;
  const bool ok = ofoldFlash80::tryLaunch16(ap16);
  if (ok) {
    lin(oH, ow, upd, (size_t)B * (size_t)Lq, inner, Cout);
  }
  fr(qH); fr(kH); fr(vH); fr(gH); fr(oH);
  return ok;
}
#endif
inline AttnP noBias() { AttnP p{}; p.bP = 1; p.mP = 1; return p; }

// ---------------------------------------------------------------- the pair update (TrianglePairUpdateBlock)
#if LF_OFOLD_TRIMULT80
// Fused gate + mask + 0-pad + SMEM-tiled transpose: [T, T, Hm] (float) -> [Hm, Tp, Tp] (half)
// Used for both outgoing (r=i, c=k) and incoming (r=k, c=i); incoming uses transA=true, transB=false in bgemm16.
__global__ void __launch_bounds__(256) triGatePerm16K(half* __restrict__ dst, const float* __restrict__ a,
                                                      const float* __restrict__ ag, const float* __restrict__ mask2,
                                                      int T, int Tp, int Hm) 
#if LF_OFOLD_OWN(0)
{
  __shared__ uint32_t smem[32][33];
  __shared__ float mTile[32];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int c0 = blockIdx.x * 32;
  const int r = blockIdx.y;
  const int h0 = blockIdx.z * 32;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;

  if (ty == 0) {
    const int c = c0 + tx;
    mTile[tx] = (r < T && c < T) ? (mask2 ? mask2[(size_t)r * T + c] : 1.f) : 0.f;
  }
  __syncthreads();

  const int hIn = h0 + tx;
  const bool rValid = (r < T);
  const bool hInValid = (hIn < Hm);
#pragma unroll
  for (int dc = ty; dc < 32; dc += 8) {
    const int c = c0 + dc;
    unsigned short outH = 0u;
    if (rValid && c < T && hInValid) {
      const size_t idx = ((size_t)r * T + c) * Hm + hIn;
      float v = a[idx] * sigm(ag[idx]);
      if (mask2) v *= mTile[dc];
      outH = __half_as_ushort(__float2half_rn(v));
    }
    smem[dc][tx] = (uint32_t)outH;
  }
  __syncthreads();

  const int cOut = c0 + tx;
  if (cOut < Tp) {
#pragma unroll
    for (int dh = ty; dh < 32; dh += 8) {
      const int h = h0 + dh;
      if (h < Hm) dst[(size_t)h * P_pad + (size_t)r * Tp + cOut] = __ushort_as_half((unsigned short)smem[tx][dh]);
    }
  }
}
#else
;
#endif

// Fused SMEM-tiled transpose [Hm, Tp, Tp] (float) -> [T, T, Hm] (half) + LayerNorm (eps=1e-5) + cast-to-half
template <int HM>
__global__ void __launch_bounds__(256) triTransposeLnToHalfK(const float* __restrict__ ag, half* __restrict__ out,
                                                             int T, int Tp, const float* __restrict__ nw,
                                                             const float* __restrict__ nb, float eps) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smem[32][HM + 1];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = blockIdx.x * 32;
  const int i = blockIdx.y;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int j = j0 + lane;
  if (j < T) {
    const size_t base = (size_t)i * Tp + j;
#pragma unroll 4
    for (int h = warp; h < HM; h += 8) smem[lane][h] = ag[(size_t)h * P_pad + base];
  }
  __syncthreads();

  constexpr int K = HM / 32;
  float wk[K], bk[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int c = lane + 32 * k;
    wk[k] = nw ? nw[c] : 1.f;
    bk[k] = nb ? nb[c] : 0.f;
  }
  const float invH = 1.f / (float)HM;
  for (int r = 0; r < 4; ++r) {
    const int jl = warp * 4 + r;
    const int jj = j0 + jl;
    if (jj >= T) continue;
    float v[K];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      v[k] = smem[jl][lane + 32 * k];
      s += v[k];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mu = s * invH;
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float d = v[k] - mu;
      var += d * d;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv = rsqrtf(var * invH + eps);
    half* __restrict__ outRow = out + ((size_t)i * T + jj) * HM;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float t = (v[k] - mu) * inv;
      if (nw) t *= wk[k];
      if (nb) t += bk[k];
      outRow[lane + 32 * k] = __float2half_rn(t);
    }
  }
}
#else
;
#endif

// Fallback tiled FP32 transpose [Hm, Tp, Tp] -> [T, T, Hm] for any Hm != 64, 128
__global__ void __launch_bounds__(256) triTransposeF32GeneralK(const float* __restrict__ ag, float* __restrict__ dst,
                                                               int T, int Tp, int Hm) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smem[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int j0 = blockIdx.x * 32;
  const int i = blockIdx.y;
  const int h0 = blockIdx.z * 32;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int j = j0 + tx;
  if (j < T) {
#pragma unroll
    for (int dh = ty; dh < 32; dh += 8) {
      const int h = h0 + dh;
      smem[dh][tx] = (h < Hm) ? ag[(size_t)h * P_pad + (size_t)i * Tp + j] : 0.f;
    }
  }
  __syncthreads();
  const int h = h0 + tx;
  if (h < Hm) {
#pragma unroll
    for (int dj = ty; dj < 32; dj += 8) {
      const int jj = j0 + dj;
      if (jj < T) dst[((size_t)i * T + jj) * Hm + h] = smem[tx][dj];
    }
  }
}
#else
;
#endif

// Vectorized z += o * sigmoid(g) with half o, g and bf16 or float z (4 elements/thread, zero integer division)
template <class PT>
__global__ void __launch_bounds__(256) triOutGateAddVec4K(PT* __restrict__ z, const half* __restrict__ o,
                                                          const half* __restrict__ g, size_t n4) 
#if LF_OFOLD_OWN(0)
{
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  const uint2 ov = reinterpret_cast<const uint2*>(o)[q];
  const uint2 gv = reinterpret_cast<const uint2*>(g)[q];
  const float2 o01 = __half22float2(*reinterpret_cast<const half2*>(&ov.x));
  const float2 o23 = __half22float2(*reinterpret_cast<const half2*>(&ov.y));
  const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
  const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
  const float v0 = o01.x * sigm(g01.x);
  const float v1 = o01.y * sigm(g01.y);
  const float v2 = o23.x * sigm(g23.x);
  const float v3 = o23.y * sigm(g23.y);
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    uint2* __restrict__ zp = reinterpret_cast<uint2*>(z) + q;
    const uint2 zv = *zp;
    const float z0 = __uint_as_float(zv.x << 16) + v0;
    const float z1 = __uint_as_float(zv.x & 0xffff0000u) + v1;
    const float z2 = __uint_as_float(zv.y << 16) + v2;
    const float z3 = __uint_as_float(zv.y & 0xffff0000u) + v3;
    uint2 out;
    out.x = cvtBf16x2(z1, z0);
    out.y = cvtBf16x2(z3, z2);
    *zp = out;
  } else {
    float4* __restrict__ zp = reinterpret_cast<float4*>(z) + q;
    float4 zv = *zp;
    zv.x += v0; zv.y += v1; zv.z += v2; zv.w += v3;
    *zp = zv;
  }
}
#else
;
#endif

template <class PT>
__global__ void triOutGateAddScalarK(PT* __restrict__ z, const half* __restrict__ o, const half* __restrict__ g, size_t n) 
#if LF_OFOLD_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  z[t] = stf<PT>(ldf(z[t]) + __half2float(o[t]) * sigm(__half2float(g[t])));
}
#else
;
#endif

inline void triGatePerm16(half* dst, const float* a, const float* ag, const float* mask2, int T, int Tp, int Hm) {
  if (!T || !Hm) return;
  dim3 grid((Tp + 31) / 32, Tp, (Hm + 31) / 32);
  triGatePerm16K<<<grid, dim3(32, 8), 0, STREAM>>>(dst, a, ag, mask2, T, Tp, Hm);
}

inline void triTransposeLnToHalf(const float* ag, half* out, int T, int Tp, int Hm, const float* nw, const float* nb,
                                 float eps = 1e-5f) {
  if (!T || !Hm) return;
  if (Hm == 128) {
    triTransposeLnToHalfK<128><<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(ag, out, T, Tp, nw, nb, eps);
  } else if (Hm == 64) {
    triTransposeLnToHalfK<64><<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(ag, out, T, Tp, nw, nb, eps);
  } else {
    const size_t P = (size_t)T * (size_t)T;
    float* tmpOut = tmpf(P * (size_t)Hm);
    triTransposeF32GeneralK<<<dim3((T + 31) / 32, T, (Hm + 31) / 32), dim3(32, 8), 0, STREAM>>>(ag, tmpOut, T, Tp, Hm);
    ln(tmpOut, out, P, Hm, nw, nb, 0, 0, eps);
    fr(tmpOut);
  }
}

template <class PT>
inline void triOutGateAdd(PT* z, const half* o, const half* g, size_t n) {
  if (!n) return;
  constexpr uintptr_t zAlign = std::is_same_v<PT, __nv_bfloat16> ? 7u : 15u;
  if ((n & 3u) == 0 && (((uintptr_t)o | (uintptr_t)g) & 7u) == 0 && (((uintptr_t)z) & zAlign) == 0) {
    if constexpr (std::is_same_v<PT, __nv_bfloat16>)
      triOutGateAddVec4K<__nv_bfloat16><<<blocks(n >> 2), 256, 0, STREAM>>>(z, o, g, n >> 2);
    else
      triOutGateAddVec4K<float><<<blocks(n >> 2), 256, 0, STREAM>>>(z, o, g, n >> 2);
  } else {
    if constexpr (std::is_same_v<PT, __nv_bfloat16>)
      triOutGateAddScalarK<__nv_bfloat16><<<blocks(n), 256, 0, STREAM>>>(z, o, g, n);
    else
      triOutGateAddScalarK<float><<<blocks(n), 256, 0, STREAM>>>(z, o, g, n);
  }
}
#endif

template <class PT>
inline void triMult(const L& p, PT* z, int T, int C, const float* mask2, bool outgoing) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)T * T;
  const int Hm = p.dim("left_projection/weight", 0);
#if LF_OFOLD_TRIMULT80
  if (!EXACT && p("left_projection/weight").h && p("left_gate_projection/weight").h &&
      p("right_projection/weight").h && p("right_gate_projection/weight").h &&
      p("output_projection/weight").h && p("gate_projection/weight").h) {
    const int Tp = (T + 7) & ~7;
    const size_t P_pad = (size_t)Tp * (size_t)Tp;
    half* x = tmp<half>(P * (size_t)C);
    ln(z, x, P, C, p("input_norm/weight"), p("input_norm/bias"));
    half* ah = nullptr;
#if LF_OFOLD_TRIMULT80_MX8 && LF_OFOLD_DENSE_MX8 && LF_OFOLD_DENSE_MX8_TRI && LF_OFOLD_LIN80 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
    const bool tryMx = T >= 128 && T <= INT_MAX - 31 && Hm == 128 && (C & 31) == 0 &&
                       ((uintptr_t)x & 15u) == 0 && !dmx8::userNoFp8() && !dmx8::skip() && dmx8::st().ready();
    const int TpMx = tryMx ? (T + 31) & ~31 : 0;
    const int maxRowsMx = tryMx ? (int)std::max<size_t>(1, ((size_t)128 << 20) / ((size_t)T * (size_t)(4 * Hm))) : 0;
    const int rowsPerPageMx = outgoing ? std::min(T, maxRowsMx) : std::min(T, (maxRowsMx / 128) * 128);
    const half* wLR4Mx = nullptr;
    if (rowsPerPageMx > 0 && dmx8::st().ensurePlan(TpMx, TpMx, TpMx, Hm, CUDA_R_16BF))
      wLR4Mx = lin80::getConcat4Half(p("left_projection/weight").h, Hm, p("left_gate_projection/weight").h, Hm,
                                     p("right_projection/weight").h, Hm, p("right_gate_projection/weight").h, Hm, C);
    if (wLR4Mx && ((uintptr_t)wLR4Mx & 15u) == 0) {
      const size_t qMat = (size_t)TpMx * (size_t)TpMx;
      const size_t sOne = dmx8::sfSize(TpMx, TpMx);
      dmx8::TmpGuard<uint8_t> aQ((size_t)Hm * qMat, /*allowFail=*/false);
      dmx8::TmpGuard<uint8_t> bQ((size_t)Hm * qMat, /*allowFail=*/false);
      dmx8::TmpGuard<uint8_t> aSc((size_t)Hm * sOne, /*allowFail=*/false);
      dmx8::TmpGuard<uint8_t> bSc((size_t)Hm * sOne, /*allowFail=*/false);
      dmx8::TmpGuard<half> lr4((size_t)rowsPerPageMx * (size_t)T * (size_t)(4 * Hm), /*allowFail=*/false);
      if (!aQ || !bQ || !aSc || !bSc || !lr4) lfFailJob("ofold: triMult mx8 buffer alloc failed");
      CK(cudaMemsetAsync(aSc.get(), 0, (size_t)Hm * sOne, STREAM));
      CK(cudaMemsetAsync(bSc.get(), 0, (size_t)Hm * sOne, STREAM));
      for (int r0 = 0; r0 < T;) {
        const int nr = std::min(rowsPerPageMx, T - r0);
        const size_t rowOff = (size_t)r0 * (size_t)T;
        lin80::gemmHalfOutRaw(x + rowOff * (size_t)C, wLR4Mx, lr4.get(), (size_t)nr * (size_t)T, C, 4 * Hm);
        dmx8::launchTriGatePermDmx8(aQ.get(), aSc.get(), bQ.get(), bSc.get(), lr4.get(), mask2, r0, nr, T, TpMx, Hm, sOne, outgoing);
        r0 += nr;
      }
      lr4.reset();
      dmx8::TmpGuard<__nv_bfloat16> ubMx(qMat * (size_t)Hm, /*allowFail=*/false);
      if (!ubMx) lfFailJob("ofold: triMult mx8 ubMx alloc failed");
      const cublasStatus_t stMx =
          dmx8::runGemmStatus(TpMx, TpMx, TpMx, Hm, bQ.get(), bSc.get(), aQ.get(), aSc.get(), ubMx.get(), CUDA_R_16BF);
      if (stMx == CUBLAS_STATUS_NOT_SUPPORTED) {
        // Unsupported config falls through cleanly to I8/FP16 below.
      } else if (stMx != CUBLAS_STATUS_SUCCESS) {
        lfFailJob("ofold: dmx8 triBgemmBf16 failed");
      } else {
        aQ.reset(); bQ.reset(); aSc.reset(); bSc.reset();
        ah = tmp<half>(P * (size_t)Hm);
        dmx8::triTransposeLnBf16ToHalf128K<<<dim3((T + 31) / 32, T), 256, 0, STREAM>>>(
            ubMx.get(), ah, T, TpMx, p("output_norm/weight"), p("output_norm/bias"));
      }
    }
#endif
#if LF_OFOLD_LIN80 && LF_OFOLD_TRIMULT80_I8
    if (!ah) {
      const half* wLR4I8 = lin80::getConcat4Half(p("left_projection/weight").h, Hm, p("left_gate_projection/weight").h, Hm,
                                                 p("right_projection/weight").h, Hm, p("right_gate_projection/weight").h, Hm, C);
      const int maxRowsI8 = (int)std::max<size_t>(1, ((size_t)128 << 20) / ((size_t)T * (size_t)(4 * Hm)));
      if (wLR4I8 && T >= 128 && Hm == 128 && lin80::ready80() && (outgoing || maxRowsI8 >= 256)) {
        const int rowsPerPage = outgoing ? std::min(T, maxRowsI8) : std::min(T, (maxRowsI8 / 256) * 256);
        const int Kp = (T + 63) & ~63;
        const int nChunks = outgoing ? 1 : ((Kp + 255) >> 8);
        int8_t* aI8 = tmp<int8_t>((size_t)Hm * (size_t)T * (size_t)Kp);
        int8_t* bI8 = tmp<int8_t>((size_t)Hm * (size_t)T * (size_t)Kp);
        float* aSc = tmpf((size_t)nChunks * (size_t)Hm * (size_t)T);
        float* bSc = tmpf((size_t)nChunks * (size_t)Hm * (size_t)T);
        half* lr4 = tmp<half>((size_t)rowsPerPage * (size_t)T * (size_t)(4 * Hm));
        for (int r0 = 0; r0 < T; r0 += rowsPerPage) {
          const int nr = std::min(rowsPerPage, T - r0);
          lin80::gemmHalfOutRaw(x + (size_t)r0 * (size_t)T * (size_t)C, wLR4I8, lr4, (size_t)nr * (size_t)T, C, 4 * Hm);
          lin80::triGatePermI8LR(aI8, aSc, bI8, bSc, lr4, mask2, r0, nr, T, Kp, Hm, outgoing, outgoing ? 0 : (r0 >> 8));
        }
        fr(lr4);
        __nv_bfloat16* ub = tmp<__nv_bfloat16>(P_pad * (size_t)Hm);
        lin80::triContractI8<__nv_bfloat16>(aI8, aSc, bI8, bSc, ub, T, Kp, Hm, Tp, (long long)P_pad, outgoing ? 0 : 256);
        fr(aI8); fr(bI8); fr(aSc); fr(bSc);
        ah = tmp<half>(P * (size_t)Hm);
        lin80::triTransposeLnToHalf_128<__nv_bfloat16>(ub, ah, T, Tp, p("output_norm/weight"), p("output_norm/bias"));
        fr(ub);
      }
    }
#endif
    if (!ah) {
      half* lh = tmp<half>(P_pad * (size_t)Hm);
      half* rh = tmp<half>(P_pad * (size_t)Hm);
#if LF_OFOLD_LIN80
      const half* wLR4 = lin80::getConcat4Half(p("left_projection/weight").h, Hm, p("left_gate_projection/weight").h, Hm,
                                               p("right_projection/weight").h, Hm, p("right_gate_projection/weight").h, Hm, C);
      if (wLR4) {
        const int rowsPerPage = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)128 << 20) / ((size_t)T * (size_t)(4 * Hm))));
        half* lr4 = tmp<half>((size_t)rowsPerPage * (size_t)T * (size_t)(4 * Hm));
        for (int r0 = 0; r0 < T; r0 += rowsPerPage) {
          const int nr = std::min(rowsPerPage, T - r0);
          lin80::gemmHalfOutRaw(x + (size_t)r0 * (size_t)T * (size_t)C, wLR4, lr4, (size_t)nr * (size_t)T, C, 4 * Hm);
          const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
          dim3 grid((Tp + 31) / 32, nrGrid, (Hm + 31) / 32);
          lin80::triGatePerm16LRK<<<grid, dim3(32, 8), 0, STREAM>>>(lh, rh, lr4, mask2, r0, nr, T, Tp, Hm);
        }
        fr(lr4);
      } else
#endif
      {
        float* a = tmpf(P * (size_t)Hm);
        float* ag = tmpf(P * (size_t)Hm);
        lin(x, p("left_projection/weight"), a, P, C, Hm);
        lin(x, p("left_gate_projection/weight"), ag, P, C, Hm);
        triGatePerm16(lh, a, ag, mask2, T, Tp, Hm);
        lin(x, p("right_projection/weight"), a, P, C, Hm);
        lin(x, p("right_gate_projection/weight"), ag, P, C, Hm);
        triGatePerm16(rh, a, ag, mask2, T, Tp, Hm);
        fr(a); fr(ag);
      }
      float* u = tmpf(P_pad * (size_t)Hm);
      bgemm16(lh, rh, u, Tp, Tp, Tp, Hm, (long long)P_pad, (long long)P_pad, (long long)P_pad,
              !outgoing, outgoing, Tp, Tp, Tp);
      fr(lh); fr(rh);
      ah = tmp<half>(P * (size_t)Hm);
      triTransposeLnToHalf(u, ah, T, Tp, Hm, p("output_norm/weight"), p("output_norm/bias"));
      fr(u);
    }
    const size_t page = std::max<size_t>(1, std::min<size_t>(P, ((size_t)128 << 20) / C));
    half* o = tmp<half>(std::min(P, page) * (size_t)C);
    half* g = tmp<half>(std::min(P, page) * (size_t)C);
    for (size_t r0 = 0; r0 < P; r0 += page) {
      const size_t n = std::min(page, P - r0);
      gemmHalfOut(ah + r0 * Hm, p("output_projection/weight"), o, n, Hm, C);
      gemmHalfOut(x + r0 * C, p("gate_projection/weight"), g, n, C, C);
      triOutGateAdd(z + r0 * C, o, g, n * (size_t)C);
    }
    fr(ah); fr(x); fr(g); fr(o);
    return;
  }
#endif
  XT* x = tmp<XT>(P * C); float* a = tmpf(P * Hm); float* ag = tmpf(P * Hm); float* b = tmpf(P * Hm);
  ln(z, x, P, C, p("input_norm/weight"), p("input_norm/bias"));
  lin(x, p("left_projection/weight"), a, P, C, Hm); lin(x, p("left_gate_projection/weight"), ag, P, C, Hm);
  gateK<<<blocks(P * Hm), 256, 0, STREAM>>>(a, ag, a, P * Hm, 0, mask2, Hm);
  lin(x, p("right_projection/weight"), b, P, C, Hm); lin(x, p("right_gate_projection/weight"), ag, P, C, Hm);
  gateK<<<blocks(P * Hm), 256, 0, STREAM>>>(b, ag, b, P * Hm, 0, mask2, Hm);
  float* lh = tmpf(P * Hm); float* rh = tmpf(P * Hm);
  // outgoing u[i,j] = sum_k a[i,k] b[j,k]; incoming u[i,j] = sum_k a[k,i] b[k,j]: [h][i][k] either way
  if (outgoing) { perm(lh, a, Hm, T, T, 1, (long long)T * Hm, Hm); perm(rh, b, Hm, T, T, 1, (long long)T * Hm, Hm); }
  else { perm(lh, a, Hm, T, T, 1, Hm, (long long)T * Hm); perm(rh, b, Hm, T, T, 1, Hm, (long long)T * Hm); }
  fr(a); fr(b);                                                            // (each freed as it is done with: the pair-
  bgemm(lh, rh, ag, T, T, T, Hm, P, P, P, true);                          //  sized buffers bound the longest input)
  fr(lh); fr(rh);
  a = tmpf(P * Hm);
  perm(a, ag, T, T, Hm, T, 1, (long long)T * T);                          // u[i][j][h]
  fr(ag);
  ln(a, a, P, Hm, p("output_norm/weight"), p("output_norm/bias"));
  // the output projection and the gate a page of rows at a time (two float32 pairs whole)
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, ((size_t)64 << 20) / C));
  float* o = tmpf(std::min(P, page) * C); float* g = tmpf(std::min(P, page) * C);
  for (size_t r0 = 0; r0 < P; r0 += page) {
    const size_t n = std::min(page, P - r0);
    lin(a + r0 * Hm, p("output_projection/weight"), o, n, Hm, C);
    lin(x + r0 * C, p("gate_projection/weight"), g, n, C, C);
    mulSigPeriodK<<<blocks(n * C), 256, 0, STREAM>>>(z + r0 * C, o, g, n, C, n, 1);
  }
  fr(a); fr(x); fr(g); fr(o);
}
// z[b, a] += u[a - a0, b] for the rows a0 .. a0 + n of u
template <class PT>
__global__ void addTransposedK(PT* z, const float* u, int a0, int n, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * T * C) return;
  int c = (int)(t % C); size_t q = t / C; int b = (int)(q % T), a = a0 + (int)(q / T);
  PT* zp = z + ((size_t)b * T + a) * C + c;
  *zp = stf<PT>(ldf(*zp) + u[t]);
}
#else
;
#endif
#if LF_OFOLD_TRIMULT80
template <class PT>
__global__ void __launch_bounds__(128) addTransposedVecK(PT* __restrict__ z, const float* __restrict__ u,
                                                         int a0, int nb, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  const size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const size_t total = (size_t)nb * (size_t)T;
  if (q >= total) return;
  const int lane = threadIdx.x & 31;
  const int da = (int)(q / (size_t)T);
  const int b = (int)(q - (size_t)da * (size_t)T);
  const int a = a0 + da;
  const int C4 = C >> 2;
  const float4* __restrict__ ur = reinterpret_cast<const float4*>(u + q * (size_t)C);
  PT* __restrict__ zr = z + ((size_t)b * T + a) * (size_t)C;
  for (int c4 = lane; c4 < C4; c4 += 32) {
    const float4 uv = ur[c4];
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      uint2* __restrict__ zp = reinterpret_cast<uint2*>(zr) + c4;
      const uint2 zv = *zp;
      const float z0 = __uint_as_float(zv.x << 16) + uv.x;
      const float z1 = __uint_as_float(zv.x & 0xffff0000u) + uv.y;
      const float z2 = __uint_as_float(zv.y << 16) + uv.z;
      const float z3 = __uint_as_float(zv.y & 0xffff0000u) + uv.w;
      uint2 out;
      out.x = cvtBf16x2(z1, z0);
      out.y = cvtBf16x2(z3, z2);
      *zp = out;
    } else {
      float4* __restrict__ zp = reinterpret_cast<float4*>(zr) + c4;
      float4 zv = *zp;
      zv.x += uv.x; zv.y += uv.y; zv.z += uv.z; zv.w += uv.w;
      *zp = zv;
    }
  }
}
#else
;
#endif
#endif
// TriangleAttention around the starting node: rows i, queries j over keys k, bias b[h,j,k], keys masked by mask[i,k];
// its update onto zOut (transposed: zOut[j, i] - the ending node's, run on the transposed pair)
template <class PT>
inline void triAttnStart(const L& p, const PT* z, int T, int C, const float* mask2, int H, PT* zOut, bool transposed
#if LF_OFOLD_FLASH90
                         , bool allTokLive = false
#endif
                         ) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)T * T;
#if LF_OFOLD_FLASH80_V2
  if constexpr (std::is_same_v<XT, half> || (LF_OFOLD_FLASH80_V3 != 0)) {
    const Wp bw = p("bias_projection/weight");
    const L apSub = p.sub("attention/projection");
    const int inner = apSub.dim("query_projection/weight", 0);
    const int D = inner / H;
    if (!EXACT && bw.h && apSub("query_projection/weight").h && apSub("key_projection/weight").h &&
        apSub("value_projection/weight").h && apSub("gate_projection/weight").h && apSub("output_projection/weight").h &&
        ofoldFlash80::canLaunch16(1, T, T, H, D, inner, inner, inner, inner, inner)) {
      half* x = tmp<half>(P * (size_t)C);
      ln(z, x, P, C, p("pair_norm/weight"), p("pair_norm/bias"));
      const int Tpad = (T + 7) & ~7;
      half* biasRaw = tmp<half>(P * (size_t)H);
      gemmHalfOut(x, bw, biasRaw, P, C, H);
      half* biasTH = tmp<half>((size_t)H * (size_t)T * (size_t)Tpad);
      ofoldFlash80::biasTransposeScale(biasTH, biasRaw, 1, T, T, H, Tpad);
      fr(biasRaw);
      // Shape-only chunk bound: keeps qkvgH <= ~512 MB even when C < inner (e.g. templateEmbedder C=64, inner=128).
      const size_t rowWidth = (LF_OFOLD_FLASH80_V3 != 0) ? (size_t)std::max(C, inner) : (size_t)C;
      const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * rowWidth)));
      float* upd = tmpf((size_t)rowsAt * T * C);
      for (int b0 = 0; b0 < T; b0 += rowsAt) {
        const int nb = std::min(rowsAt, T - b0);
        ofoldFlash80::AttnP16 ap16{};
        ap16.biasH = biasTH; ap16.bP = 1; ap16.bB = 0; ap16.bH = (long long)T * Tpad; ap16.bQ = Tpad;
        ap16.mask = mask2 ? mask2 + (size_t)b0 * T : nullptr; ap16.mP = nb; ap16.mB = T;
        const half* xb = x + (size_t)b0 * T * C;
        if (!mhaHalf80(apSub, xb, xb, nb, T, T, C, C, H, ap16, upd
#if LF_OFOLD_FLASH90
                       , allTokLive, false
#endif
                       )) {
          lfFailJob("ofold: mhaHalf80 launch failed in triAttnStart");
        }
        const size_t n = (size_t)nb * T * C;
        if (transposed) {
#if LF_OFOLD_TRIMULT80
          constexpr uintptr_t zAlign = std::is_same_v<PT, __nv_bfloat16> ? 7u : 15u;
          if ((C & 3) == 0 && C >= 32 && (((uintptr_t)upd) & 15u) == 0 && (((uintptr_t)zOut) & zAlign) == 0) {
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              addTransposedVecK<__nv_bfloat16><<<blocks((size_t)nb * T * 32, 128), 128, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
            } else {
              addTransposedVecK<float><<<blocks((size_t)nb * T * 32, 128), 128, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
            }
          } else
#endif
          {
            addTransposedK<<<blocks(n), 256, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
          }
        } else add(zOut + (size_t)b0 * T * C, upd, n);
      }
      fr(x); fr(biasTH); fr(upd);
      return;
    }
  }
#endif
#if LF_OFOLD_FLASH90
  (void)allTokLive;
#endif
  XT* x = tmp<XT>(P * C); float* bias = tmpf(P * H);
  ln(z, x, P, C, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(x, p("bias_projection/weight"), bias, P, C, H);
  // rows i a block at a time (the projections' q, k, v, gate and output ~0.25 GB each): rows are independent, and each
  // block's update goes onto zOut as it is made (x, every block's input, is already taken)
  const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * C)));
  float* upd = tmpf((size_t)rowsAt * T * C);
  for (int b0 = 0; b0 < T; b0 += rowsAt) {
    const int nb = std::min(rowsAt, T - b0);
    AttnP ap = noBias();
    ap.bias = bias; ap.bP = 1; ap.bB = 0; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
    ap.mask = mask2 ? mask2 + (size_t)b0 * T : nullptr; ap.mP = nb; ap.mB = T; ap.mQ = 0; ap.mK = 1;
    const XT* xb = x + (size_t)b0 * T * C;
    mha(p.sub("attention/projection"), xb, xb, nb, T, T, C, C, H, ap, upd);
    const size_t n = (size_t)nb * T * C;
    if (transposed) {
#if LF_OFOLD_TRIMULT80
      constexpr uintptr_t zAlign = std::is_same_v<PT, __nv_bfloat16> ? 7u : 15u;
      if ((C & 3) == 0 && C >= 32 && (((uintptr_t)upd) & 15u) == 0 && (((uintptr_t)zOut) & zAlign) == 0) {
        if constexpr (std::is_same_v<PT, __nv_bfloat16>)
          addTransposedVecK<__nv_bfloat16><<<blocks((size_t)nb * T * 32, 128), 128, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
        else
          addTransposedVecK<float><<<blocks((size_t)nb * T * 32, 128), 128, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
      } else
#endif
        addTransposedK<<<blocks(n), 256, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
    } else add(zOut + (size_t)b0 * T * C, upd, n);
  }
  fr(x); fr(bias); fr(upd);
}
template <class PT>
inline void pairUpdate(const L& p, PT* z, int T, int C, const float* mask2, const float* mask2T, const int* groups,
                       const float* valid
#if LF_OFOLD_FLASH90
                       , bool allTokLive = false
#endif
                       ) {
  const size_t P = (size_t)T * T;
  triMult(p.sub("triangle_multiplication_outgoing"), z, T, C, mask2, true);
  triMult(p.sub("triangle_multiplication_incoming"), z, T, C, mask2, false);
  const L sa = p.sub("triangle_attention_starting_node"), ea = p.sub("triangle_attention_ending_node");
  const int H = sa.dim("bias_projection/weight", 0);
  triAttnStart(sa, z, T, C, mask2, H, z, false
#if LF_OFOLD_FLASH90
               , allTokLive
#endif
               );
  PT* zt = tmp<PT>(P * C);
  perm(zt, z, T, T, C, C, (long long)T * C, 1);
  triAttnStart(ea, zt, T, C, mask2T, H, z, true
#if LF_OFOLD_FLASH90
               , allTokLive
#endif
               );
  fr(zt);
  moeTransition(p.sub("transition"), z, P, C, groups, valid);
}
// one OFormer block: the pair update, pair-biased single attention, the single transition
template <class PT>
inline void pairformerBlock(const L& p, float* s, PT* z, int T, int Cs, int Cz, const Ctx& c, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  pairUpdate(p.sub("pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
             , c.allTokLive
#endif
             );
  const L pa = p.sub("pair_attention");
  const int H = pa.dim("bias_projection/weight", 0);
  const size_t P = (size_t)T * T;
  float* h = tmpf((size_t)T * Cs); XT* zn = tmp<XT>(P * Cz); float* bias = tmpf(P * H); float* upd = tmpf((size_t)T * Cs);
  ln(s, h, T, Cs, pa("hidden_norm/weight"), pa("hidden_norm/bias"));
  ln(z, zn, P, Cz, pa("pair_norm/weight"), pa("pair_norm/bias"));
  lin(zn, pa("bias_projection/weight"), bias, P, Cz, H);
  AttnP ap = noBias();
  ap.bias = bias; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
  ap.mask = c.pairMask; ap.mQ = T; ap.mK = 1;
  mha(pa.sub("attention/projection"), h, h, 1, T, T, Cs, Cs, H, ap, upd);
  add(s, upd, (size_t)T * Cs);
  fr(h); fr(zn); fr(bias); fr(upd);
  moeTransition(p.sub("single_transition"), s, T, Cs, c.tokGroup, c.tokMask);
}
template <class PT>
inline void pairformerStack(const std::string& prefix, float* s, PT* z, int T, const Ctx& c, const float* mask2T) {
  const int nb = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 0);
  const int Cs = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 1);
  const int Cz = dimP(prefix + "blocks/pair_attention/pair_norm/weight", 1);
  for (int b = 0; b < nb; ++b) pairformerBlock(L{prefix + "blocks/", b}, s, z, T, Cs, Cz, c, mask2T);
}

// ---------------------------------------------------------------- relative position, z_init
// relative_embedding: the 139-wide projection's columns as tables; buckets [4][T*T] (residue, token, entity, chain)
__device__ __forceinline__ float relValue(const float* w, const int* bk, size_t P, size_t q, int c) {
  const float* wr = w + (size_t)c * 139;
  return wr[bk[q]] + wr[66 + bk[P + q]] + wr[133 + bk[3 * P + q]] + (bk[2 * P + q] ? wr[132] : 0.f);
}
#ifndef LF_OFOLD_RELEMB_TRANSPOSE
#define LF_OFOLD_RELEMB_TRANSPOSE 0
#endif
#if LF_OFOLD_RELEMB_TRANSPOSE < 0 || LF_OFOLD_RELEMB_TRANSPOSE > 1
#error "LF_OFOLD_RELEMB_TRANSPOSE must be 0 or 1"
#endif

__global__ void relEmbK(float* z, const float* w, const int* bk, size_t P, int C, size_t rows) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * (size_t)C) z[t] = relValue(w, bk, P, t / C, (int)(t % C));
}
#else
;
#endif

#if LF_OFOLD_RELEMB_TRANSPOSE
__global__ void __launch_bounds__(256)
transposeRelWK(float* __restrict__ wT, const float* __restrict__ w, int C) 
#if LF_OFOLD_OWN(0)
{
  const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= C * 139) return;
  const int c = idx / 139, k = idx - c * 139;
  wT[k * C + c] = w[idx];
}
#else
;
#endif

// Coalesced float4 relEmb (one warp = 32 float4 = 128 floats; uniform bk[] broadcast per row).
__global__ void __launch_bounds__(256)
relEmbVec4K(float4* __restrict__ z, const float4* __restrict__ wT, const int* __restrict__ bk,
            size_t P, int C4, size_t rows) 
#if LF_OFOLD_OWN(0)
{
  const size_t q = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
  if (q >= rows) return;
  const int lane = (int)(threadIdx.x & 31);
  const int b0 = __ldg(&bk[q]);
  const int b1 = 66 + __ldg(&bk[P + q]);
  const int b2 = __ldg(&bk[2 * P + q]);
  const int b3 = 133 + __ldg(&bk[3 * P + q]);
  float4* dst = z + q * (size_t)C4;
  for (int c4 = lane; c4 < C4; c4 += 32) {
    const float4 v0 = __ldg(&wT[(size_t)b0 * (size_t)C4 + (size_t)c4]);
    const float4 v1 = __ldg(&wT[(size_t)b1 * (size_t)C4 + (size_t)c4]);
    const float4 v3 = __ldg(&wT[(size_t)b3 * (size_t)C4 + (size_t)c4]);
    const float4 v2 = b2 ? __ldg(&wT[(size_t)132 * (size_t)C4 + (size_t)c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
    dst[c4] = make_float4(((v0.x + v1.x) + v3.x) + v2.x, ((v0.y + v1.y) + v3.y) + v2.y,
                          ((v0.z + v1.z) + v3.z) + v2.z, ((v0.w + v1.w) + v3.w) + v2.w);
  }
}
#else
;
#endif

// Fused relEmb + zInit + FP32->BF16 in one coalesced pass.
__global__ void __launch_bounds__(256)
zInitRelBf16Vec4K(__nv_bfloat16* __restrict__ z, const float4* __restrict__ wT, const int* __restrict__ bk,
                  const float4* __restrict__ left, const float4* __restrict__ right,
                  const float4* __restrict__ wb, const float* __restrict__ bonds,
                  const float* __restrict__ mask2, int T, int C4) 
#if LF_OFOLD_OWN(0)
{
  const size_t P = (size_t)T * (size_t)T;
  const size_t q = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
  if (q >= P) return;
  const int lane = (int)(threadIdx.x & 31);
  const int i = (int)(q / (size_t)T), j = (int)(q - (size_t)i * (size_t)T);
  const int b0 = __ldg(&bk[q]);
  const int b1 = 66 + __ldg(&bk[P + q]);
  const int b2 = __ldg(&bk[2 * P + q]);
  const int b3 = 133 + __ldg(&bk[3 * P + q]);
  const float bnd = __ldg(&bonds[q]);
  const float m = __ldg(&mask2[q]);
  uint2* dst = reinterpret_cast<uint2*>(z + q * (size_t)(C4 * 4));
  for (int c4 = lane; c4 < C4; c4 += 32) {
    const float4 v0 = __ldg(&wT[(size_t)b0 * (size_t)C4 + (size_t)c4]);
    const float4 v1 = __ldg(&wT[(size_t)b1 * (size_t)C4 + (size_t)c4]);
    const float4 v3 = __ldg(&wT[(size_t)b3 * (size_t)C4 + (size_t)c4]);
    const float4 v2 = b2 ? __ldg(&wT[(size_t)132 * (size_t)C4 + (size_t)c4]) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l = __ldg(&left[(size_t)i * (size_t)C4 + (size_t)c4]);
    const float4 r = __ldg(&right[(size_t)j * (size_t)C4 + (size_t)c4]);
    const float4 w = __ldg(&wb[c4]);
    const float x0 = ((l.x + r.x) + (((v0.x + v1.x) + v3.x) + v2.x) + bnd * w.x) * m;
    const float x1 = ((l.y + r.y) + (((v0.y + v1.y) + v3.y) + v2.y) + bnd * w.y) * m;
    const float x2 = ((l.z + r.z) + (((v0.z + v1.z) + v3.z) + v2.z) + bnd * w.z) * m;
    const float x3 = ((l.w + r.w) + (((v0.w + v1.w) + v3.w) + v2.w) + bnd * w.w) * m;
    __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(x0, x1));
    __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(x2, x3));
    dst[c4] = make_uint2(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1));
  }
}
#else
;
#endif

inline void launchRelEmb(float* z, const float* w, const int* bk, size_t P, int C, size_t rows) {
  if (!rows || C <= 0) return;
  if ((C & 3) == 0 && (((uintptr_t)z | (uintptr_t)w) & 15u) == 0) {
    if (float* wT = tmp<float>((size_t)C * 139u, true)) {
      transposeRelWK<<<blocks((size_t)C * 139u), 256, 0, STREAM>>>(wT, w, C);
      relEmbVec4K<<<blocks(rows, 8), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(z), reinterpret_cast<const float4*>(wT), bk, P, C >> 2, rows);
      fr(wT);
      return;
    }
  }
  relEmbK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(z, w, bk, P, C, rows);
}
#endif
// z_init = (left s)[i] + (right s)[j] + rel + bonds * w_bond, masked by the pair mask
template <class PT>
__global__ void zInitK(PT* z, const float* left, const float* right, const float* wb, const float* bonds,
                      const float* mask2, int T, int C, const float* rw, const int* bk) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  const float rel = bk ? relValue(rw, bk, (size_t)T * T, q, c) : ldf(z[t]);
  float v = left[(size_t)i * C + c] + right[(size_t)j * C + c] + rel + bonds[q] * wb[c];
  z[t] = stf<PT>(v * mask2[q]);
}
#else
;
#endif

// ---------------------------------------------------------------- the atom side
// LocalAtomWindowing + AtomPairEncoder's linear terms: s[w,i,j] = dv(d)*m + inv(d)*m + dm(m) + left[q] + right[k] (+ pair)
__global__ void atomPairInitK(float* s, const float* dvec, const float* dmask, const float* left, const float* right,
                              const int* kIdx, const float* Wdv, const float* Winv, const float* Wdm, int NW, int C,
                              const float* zl, const int* atomTok, int T) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NW * WQ * WK * C) return;
  size_t q = t / C; int c = (int)(t % C);
  int j = (int)(q % WK); size_t wi = q / WK; int w = (int)(wi / WQ), i = (int)(wi % WQ);
  int qa = w * WQ + i, ka = kIdx[w * WK + j];
  const float* d = dvec + q * 3; float m = dmask[q];
  float inv = 1.f / (1.f + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
  float v = (Wdv[c * 3] * d[0] + Wdv[c * 3 + 1] * d[1] + Wdv[c * 3 + 2] * d[2]) * m + Winv[c] * inv * m + Wdm[c] * m;
  v += left[(size_t)qa * C + c];               // (a pad query slot's state is zero: relu 0 -> 0)
  if (ka >= 0) v += right[(size_t)ka * C + c];
  if (zl) {                                    // (pad slots read token 0, as _local_indices)
    int ti = atomTok[qa], tj = ka >= 0 ? atomTok[ka] : 0;
    v += zl[((size_t)ti * T + tj) * C + c];
  }
  s[t] = v;
}
#else
;
#endif
// per_block_pair_bias: out[b][q][h] = LN_wb(s[q]) . W_b[h]  (no LN bias); allocated here
inline float* perBlockBias(const std::string& p, const float* s, size_t Q, int C, int& nb, int& H) {
  nb = dimP(p + "pair_norms/weight", 0); H = dimP(p + "bias_projections/weight", 1);
  float* out = tmpf((size_t)nb * Q * H); float* sn = tmpf(Q * C);
  for (int b = 0; b < nb; ++b) {
    ln(s, sn, Q, C, P_(p + "pair_norms/weight") + (size_t)b * C);
    gemm(sn, P_(p + "bias_projections/weight") + (size_t)b * H * C, out + (size_t)b * Q * H, Q, C, H);
  }
  fr(sn);
  return out;
}
// atom_pair_encoder over the windows: returns s [NW*32*128, C]; zl (denoiser) the trunk-conditioned pair [T,T,C]
inline float* atomPairEncoder(const L& p, const Ctx& c, const float* atomState, int Ca, const float* zl) {
  const int C = p.dim("left_atom_projection/weight", 0);
  const size_t Q = (size_t)c.NW * WQ * WK;
  float* r = tmpf((size_t)c.AP * Ca); float* left = tmpf((size_t)c.AP * C); float* right = tmpf((size_t)c.AP * C);
  relu(r, atomState, (size_t)c.AP * Ca);
  lin(r, p("left_atom_projection/weight"), left, c.AP, Ca, C);
  lin(r, p("right_atom_projection/weight"), right, c.AP, Ca, C);
  float* s = tmpf(Q * C);
  atomPairInitK<<<blocks(Q * C), 256, 0, STREAM>>>(s, c.dvec, c.dmask, left, right, c.kIdx, p("distance_vector_projection/weight"),
                                                   p("inverse_distance_projection/weight"), p("distance_mask_projection/weight"),
                                                   c.NW, C, zl, c.atomTok, c.T);
  float* x = tmpf(Q * C); float* o = tmpf(Q * C);
  relu(x, s, Q * C);
  moeRelu(p.sub("feed_forward/feed_forward"), x, o, Q, C, c.atomPairGroup, c.atomPairValid);
  add(s, o, Q * C);
  fr(r); fr(left); fr(right); fr(x); fr(o);
  return s;
}
// AtomConditioner: c = pos(ref_pos) + charge(asinh q) + feats(f), every input zeroed off ref_mask (and, at the input
// embedding, off atom_mask), the sum times ref_mask; `out` holds the feature projection of the unmasked features
__global__ void atomCondK(float* out, const float* pos, const float* charge, const float* refMask, const float* atomMask,
                          int zeroOffAtom, const float* Wp, const float* Wq, size_t A, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= A * (size_t)C) return;
  size_t a = t / C; int c = (int)(t % C);
  if (refMask[a] == 0.f) { out[t] = 0.f; return; }
  const float am = zeroOffAtom ? atomMask[a] : 1.f;
  float v = out[t] * am;
  v += (Wp[c * 3] * pos[a * 3] + Wp[c * 3 + 1] * pos[a * 3 + 1] + Wp[c * 3 + 2] * pos[a * 3 + 2]) * am;
  v += Wq[c] * asinhf(charge[a] * am);
  out[t] = v;
}
#else
;
#endif
inline float* atomConditioner(const L& p, const Ctx& c, bool zeroOffAtom) {
  const int C = p.dim("atom_feature_projection/weight", 0);
  float* out = tmpf((size_t)c.AP * C);
  lin(c.atomFeat, p("atom_feature_projection/weight"), out, c.AP, c.FA, C);
  atomCondK<<<blocks((size_t)c.AP * C), 256, 0, STREAM>>>(out, c.refPos, c.charge, c.refMask, c.atomMask,
                                                          zeroOffAtom ? 1 : 0, p("reference_position_projection/weight"),
                                                          p("reference_charge_projection/weight"), c.AP, C);
  return out;
}
// LocalAtomAttention over NS samples in the window layout (rows s*AP + a): h updated in place; cond (period AP rows);
// bias [nb][NW*32*128*H] shared by the samples
inline void localAtomAttention(const L& tr, const Ctx& c, float* h, const float* cond, int C, int NS, const float* bias,
                               int H, const int* groupsNS, const float* validNS, const int* kGatherNS) {
  const int nb = dimP(tr.p + "blocks/output_gate_projection/bias", 0);
  const size_t R = (size_t)NS * c.AP;
  float* nq = tmpf(R * C); float* kb = tmpf(R * C); float* kw = tmpf((size_t)NS * c.NW * WK * C);
  float* upd = tmpf(R * C); float* g = tmpf((size_t)c.AP * C);
  for (int b = 0; b < nb; ++b) {
    const L lp{tr.p + "blocks/", b};
    adaLN(lp.sub("conditioned_norm"), h, R, C, cond, c.AP, C, nq);
    adaLN(lp.sub("key_value_norm"), nq, R, C, cond, c.AP, C, kb);
    gatherRows(kw, kb, kGatherNS, (size_t)NS * c.NW * WK, C);
    AttnP ap = noBias();
    ap.bias = bias + (size_t)b * c.NW * WQ * WK * H; ap.bP = c.NW; ap.bB = (long long)WQ * WK * H; ap.bH = 1;
    ap.bQ = (long long)WK * H; ap.bK = H;
    ap.mask = c.keyValid; ap.mP = c.NW; ap.mB = WK; ap.mQ = 0; ap.mK = 1;
    mha(lp.sub("attention/projection"), nq, kw, NS * c.NW, WQ, WK, C, C, H, ap, upd);
    lin(cond, lp("output_gate_projection/weight"), g, c.AP, C, C, lp("output_gate_projection/bias"));
    mulSigPeriodK<<<blocks(R * C), 256, 0, STREAM>>>(h, upd, g, R, C, c.AP, 1);
    moeCondTransition(lp.sub("transition"), h, R, C, cond, c.AP, C, groupsNS, validNS);
  }
  fr(nq); fr(kb); fr(kw); fr(upd); fr(g);
}
// atom_to_token_mean of relu(x): out[s*T + t] = mean over the token's atoms (atom_mask-weighted) - CSR, deterministic
__global__ void tokenMeanK(float* out, const float* x, const int* start, const int* list, const float* atomMask, int T,
                           int AP, int C, int NS, int ldo) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NS * T * C) return;
  int c = (int)(t % C); size_t st = t / C; int tok = (int)(st % T), s = (int)(st / T);
  float acc = 0.f, wsum = 0.f;
  for (int k = start[tok]; k < start[tok + 1]; ++k) {
    int a = list[k]; float w = atomMask[a];
    acc += fmaxf(x[((size_t)s * AP + a) * C + c], 0.f) * w; wsum += w;
  }
  out[st * ldo + c] = acc / (wsum > 0.f ? wsum : 1.f);
}
#else
;
#endif

// ---------------------------------------------------------------- input embeddings and the trunk
// the pair (z, and z_init it recycles from) bf16 on the default path, float32 on --f32 (z16 says which)
struct Trunk {
  float *emb, *sInit, *s; void *zInit, *z; bool z16; int Cs, Cz, Ce;
  template <class PT> PT* Z() const { return (PT*)z; }
  // Above 2000 tokens in bf16, zInit owns the two float [T,Cz] projections.
  // The graph key already records T, z16 and this allocation's address.
  bool factoredInit(int T) const { return z16 && T > 2000; }
};
template <class PT>
inline void restorePairInit(const Ctx& c, const Trunk& t, PT* z) {
  const size_t n = (size_t)c.T * c.T * t.Cz;
  if (!t.factoredInit(c.T)) {
    copyT(z, static_cast<const PT*>(t.zInit), n);
    return;
  }
  const float* l = static_cast<const float*>(t.zInit);
  zInitK<<<blocks(n), 256, 0, STREAM>>>(z, l, l + (size_t)c.T * t.Cz, P_("token_bond_projection/weight"),
      c.bonds, c.pairMask, c.T, t.Cz, P_("relative_position_embedder/output_projection/weight"), c.buckets);
}
template <class TD, class TS>
__global__ void cvtK(TD* d, const TS* s, size_t n) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) d[t] = stf<TD>(ldf(s[t]));
}
#else
;
#endif
template <class TD, class TS> inline void cvt(TD* d, const TS* s, size_t n) { if (n) cvtK<<<blocks(n), 256, 0, STREAM>>>(d, s, n); }
// a pair to the host as float32, and back (the oracle's taps and its teacher forcing)
inline std::vector<float> downPair(const void* z, bool z16, size_t n) {
  if (!z16) return down((const float*)z, n);
  float* f = tmpf(n); cvt(f, (const bf16*)z, n);
  std::vector<float> h = down(f, n); fr(f); return h;
}
inline void upPair(void* z, bool z16, const float* host, size_t n) {
  if (!z16) { CK(cudaMemcpy(z, host, n * 4, cudaMemcpyHostToDevice)); return; }
  float* f = tmpf(n); CK(cudaMemcpyAsync(f, host, n * 4, cudaMemcpyHostToDevice, STREAM)); cvt((bf16*)z, f, n); fr(f);
  CK(cudaStreamSynchronize(STREAM));
}

inline float* inputEmbeddings(const Ctx& c) {
  const L p{"input_embeddings/"};
  float* ac = atomConditioner(p.sub("atom_conditioner"), c, true);
  const int Ca = p.dim("atom_conditioner/atom_feature_projection/weight", 0);
  float* ap = atomPairEncoder(p.sub("atom_pair_encoder"), c, ac, Ca, nullptr);
  const int Cp = p.dim("atom_pair_encoder/left_atom_projection/weight", 0);
  int nb, H;
  const size_t Q = (size_t)c.NW * WQ * WK;
  float* bias = perBlockBias("input_embeddings/atom_pair_bias_projection/", ap, Q, Cp, nb, H);
  fr(ap);
  float* h = tmpf((size_t)c.AP * Ca); copyD(h, ac, (size_t)c.AP * Ca);
  localAtomAttention(p.sub("atom_encoder/atom_transformer/transformer"), c, h, ac, Ca, 1, bias, H, c.atomGroup, c.atomQValid,
                     c.kIdx /* (one sample: a key slot's row is its atom) */);
  const int Ct = p.dim("atom_encoder/token_projection/weight", 0);
  float* hp = tmpf((size_t)c.AP * Ct);
  lin(h, p("atom_encoder/token_projection/weight"), hp, c.AP, Ca, Ct);
  const int Ce = Ct + c.FT;
  float* emb = tmpf((size_t)c.T * Ce);
  tokenMeanK<<<blocks((size_t)c.T * Ct), 256, 0, STREAM>>>(emb, hp, c.tokStart, c.tokList, c.atomMask, c.T, c.AP, Ct, 1, Ce);
  // cat([tok, token_features]) * token_mask
  CK(cudaMemcpy2DAsync(emb + Ct, Ce * 4, c.tokFeat, c.FT * 4, c.FT * 4, c.T, cudaMemcpyDeviceToDevice, STREAM));
  scaleRows(emb, emb, c.tokMask, c.T, Ce);
  fr(ac); fr(bias); fr(h); fr(hp);
  return emb;
}

inline void trunkInit(const Ctx& c, Trunk& t) {
  t.emb = inputEmbeddings(c);
  t.Ce = dimP("single_init_projection/weight", 1);
  t.Cs = dimP("single_init_projection/weight", 0);
  t.Cz = dimP("pair_left_projection/weight", 0);
  const size_t P = (size_t)c.T * c.T;
  t.z16 = !EXACT;
  t.sInit = odalloc((size_t)c.T * t.Cs);
  const bool factored = t.factoredInit(c.T);
#if !LF_OFOLD_RELEMB_TRANSPOSE
  float* zi = factored ? nullptr : (t.z16 ? tmpf(P * t.Cz) : odalloc(P * t.Cz));
#endif
  lin(t.emb, P_("single_init_projection/weight"), t.sInit, c.T, t.Ce, t.Cs);
  const size_t cols = (size_t)c.T * t.Cz;
  float* l = factored ? odalloc(2 * cols) : tmpf(cols);
  float* r = factored ? l + cols : tmpf(cols);
  lin(t.sInit, P_("pair_left_projection/weight"), l, c.T, t.Cs, t.Cz);
  lin(t.sInit, P_("pair_right_projection/weight"), r, c.T, t.Cs, t.Cz);
  if (factored) {
    t.zInit = l;
  } else {
#if LF_OFOLD_RELEMB_TRANSPOSE
    const float* rw = P_("relative_position_embedder/output_projection/weight");
    const float* wb = P_("token_bond_projection/weight");
    // Only the scalar fallback needs the full FP32 pair plane.
    const bool vec = t.z16 && P && t.Cz > 0 && (t.Cz & 3) == 0 &&
        (((uintptr_t)rw | (uintptr_t)l | (uintptr_t)r | (uintptr_t)wb) & 15u) == 0;
    if (float* wT = vec ? tmp<float>((size_t)t.Cz * 139u, true) : nullptr) {
      bf16* zOut = odallocT<bf16>(P * t.Cz);
      transposeRelWK<<<blocks((size_t)t.Cz * 139u), 256, 0, STREAM>>>(wT, rw, t.Cz);
      zInitRelBf16Vec4K<<<blocks(P, 8), 256, 0, STREAM>>>(
          zOut, reinterpret_cast<const float4*>(wT), c.buckets,
          reinterpret_cast<const float4*>(l), reinterpret_cast<const float4*>(r),
          reinterpret_cast<const float4*>(wb), c.bonds, c.pairMask, c.T, t.Cz >> 2);
      fr(wT); fr(l); fr(r);
      t.zInit = zOut;
    } else
#endif
    {
#if LF_OFOLD_RELEMB_TRANSPOSE
      float* zi = t.z16 ? tmpf(P * t.Cz) : odalloc(P * t.Cz);
#endif
      relEmbK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zi, P_("relative_position_embedder/output_projection/weight"), c.buckets, P, t.Cz, P);
      zInitK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zi, l, r, P_("token_bond_projection/weight"), c.bonds, c.pairMask, c.T, t.Cz, nullptr, nullptr);
      fr(l); fr(r);
      if (t.z16) { t.zInit = odallocT<bf16>(P * t.Cz); cvt((bf16*)t.zInit, zi, P * t.Cz); fr(zi); }
      else t.zInit = zi;
    }
  }
  const size_t pb = t.z16 ? 2 : 4;
  t.s = odalloc((size_t)c.T * t.Cs); t.z = t.z16 ? (void*)odallocT<bf16>(P * t.Cz) : (void*)odalloc(P * t.Cz);
  zero(t.s, (size_t)c.T * t.Cs * 4); zero(t.z, P * t.Cz * pb);
}

#ifndef LF_OFOLD_TEMPL_INIT_OPT
#define LF_OFOLD_TEMPL_INIT_OPT 0
#endif
#if LF_OFOLD_TEMPL_INIT_OPT < 0 || LF_OFOLD_TEMPL_INIT_OPT > 1
#error "LF_OFOLD_TEMPL_INIT_OPT must be 0 or 1"
#endif

// ---------------------------------------------------------------- template embedder
#if LF_OFOLD_TEMPL_INIT_OPT
// Exact FP32 C=64 vectorized kernel (maxDiff <= 1e-6): caches wtp[0..39,184..187] and
// 64 pairs of dist/uv/scalars/rt in SMEM, uses coalesced float4 LDG.128/STG.128 on proj/tp.
template <int PAIRS_PER_CTA>
__global__ void __launch_bounds__(256)
templInitVec4K(float* __restrict__ tp, const float* __restrict__ proj,
               const float* __restrict__ wtp, const float* __restrict__ dist, const float* __restrict__ pb,
               const float* __restrict__ uv, const float* __restrict__ fr_, const int* __restrict__ rt,
               const float* __restrict__ gmask, const float* __restrict__ pm, int T) 
#if LF_OFOLD_OWN(0)
{
  constexpr int C = 64, C4 = 16;
  __shared__ float sW[44][C + 1];
  __shared__ float sD[PAIRS_PER_CTA][39];
  __shared__ float sU[PAIRS_PER_CTA][3];
  __shared__ float sSc[PAIRS_PER_CTA][4];
  __shared__ int sRi[PAIRS_PER_CTA], sRj[PAIRS_PER_CTA];
  const int tid = (int)threadIdx.x;
  for (int idx = tid; idx < C * 44; idx += 256) {
    const int c = idx / 44, k = idx % 44;
    sW[k][c] = wtp[(size_t)c * 188 + ((k < 40) ? k : (144 + k))];
  }
  const size_t P = (size_t)T * (size_t)T;
  const size_t q0 = (size_t)blockIdx.x * PAIRS_PER_CTA;
  const int rem = (q0 + PAIRS_PER_CTA <= P) ? PAIRS_PER_CTA : (int)(P - q0);
  for (int idx = tid; idx < rem * 39; idx += 256) sD[idx / 39][idx % 39] = __ldg(&dist[q0 * 39 + idx]);
  if (tid < rem * 3) sU[tid / 3][tid % 3] = __ldg(&uv[q0 * 3 + tid]);
  if (tid < rem) {
    const size_t q = q0 + (size_t)tid;
    sSc[tid][0] = __ldg(&gmask[q]); sSc[tid][1] = __ldg(&pb[q]); sSc[tid][2] = __ldg(&fr_[q]); sSc[tid][3] = __ldg(&pm[q]);
    const int i = (int)(q / (size_t)T), j = (int)(q - (size_t)i * (size_t)T);
    sRi[tid] = __ldg(&rt[i]); sRj[tid] = __ldg(&rt[j]);
  }
  __syncthreads();
  const int c4 = tid & (C4 - 1), c0 = c4 * 4, laneQ = tid >> 4;
  const float* w0 = wtp + (size_t)(c0 + 0) * 188;
  const float* w1 = wtp + (size_t)(c0 + 1) * 188;
  const float* w2 = wtp + (size_t)(c0 + 2) * 188;
  const float* w3 = wtp + (size_t)(c0 + 3) * 188;
  for (int pq = laneQ; pq < rem; pq += 16) {
    const float g = sSc[pq][0], pbm = sSc[pq][1], frm = sSc[pq][2], pmq = sSc[pq][3];
    const float dm = pbm * pmq, um = frm * pmq;
    float vd0 = 0.f, vd1 = 0.f, vd2 = 0.f, vd3 = 0.f;
#pragma unroll 4
    for (int k = 0; k < 39; ++k) {
      const float d = sD[pq][k];
      vd0 = fmaf(sW[k][c0 + 0], d, vd0);
      vd1 = fmaf(sW[k][c0 + 1], d, vd1);
      vd2 = fmaf(sW[k][c0 + 2], d, vd2);
      vd3 = fmaf(sW[k][c0 + 3], d, vd3);
    }
    const float u0 = sU[pq][0], u1 = sU[pq][1], u2 = sU[pq][2];
    const float vu0 = fmaf(sW[40][c0 + 0], u0, fmaf(sW[41][c0 + 0], u1, sW[42][c0 + 0] * u2));
    const float vu1 = fmaf(sW[40][c0 + 1], u0, fmaf(sW[41][c0 + 1], u1, sW[42][c0 + 1] * u2));
    const float vu2 = fmaf(sW[40][c0 + 2], u0, fmaf(sW[41][c0 + 2], u1, sW[42][c0 + 2] * u2));
    const float vu3 = fmaf(sW[40][c0 + 3], u0, fmaf(sW[41][c0 + 3], u1, sW[42][c0 + 3] * u2));
    const int ri = sRi[pq], rj = sRj[pq];
    const size_t t4 = (q0 + (size_t)pq) * C4 + (size_t)c4;
    const float4 pr = reinterpret_cast<const float4*>(proj)[t4];
    float4 o;
    o.x = pr.x + g * (vd0 * dm + sW[39][c0 + 0] * pbm + vu0 * um + sW[43][c0 + 0] * frm) + __ldg(&w0[40 + ri]) + __ldg(&w0[112 + rj]);
    o.y = pr.y + g * (vd1 * dm + sW[39][c0 + 1] * pbm + vu1 * um + sW[43][c0 + 1] * frm) + __ldg(&w1[40 + ri]) + __ldg(&w1[112 + rj]);
    o.z = pr.z + g * (vd2 * dm + sW[39][c0 + 2] * pbm + vu2 * um + sW[43][c0 + 2] * frm) + __ldg(&w2[40 + ri]) + __ldg(&w2[112 + rj]);
    o.w = pr.w + g * (vd3 * dm + sW[39][c0 + 3] * pbm + vu3 * um + sW[43][c0 + 3] * frm) + __ldg(&w3[40 + ri]) + __ldg(&w3[112 + rj]);
    reinterpret_cast<float4*>(tp)[t4] = o;
  }
}
#else
;
#endif
#endif

__global__ void templInitK(float* tp, const float* proj, const float* wtp, const float* dist, const float* pb,
                           const float* uv, const float* fr_, const int* rt, const float* gmask, const float* pm, int T, int C) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  const float* w = wtp + (size_t)c * 188;
  float g = gmask[q], pbm = pb[q], frm = fr_[q], pmq = pm[q];
  float v = 0.f;
  const float dm = pbm * pmq, um = frm * pmq;
  for (int k = 0; k < 39; ++k) v += w[k] * dist[q * 39 + k] * dm;
  v += w[39] * pbm;
  for (int k = 0; k < 3; ++k) v += w[184 + k] * uv[q * 3 + k] * um;
  v += w[187] * frm;
  v *= g;      // (the geometry times same-chain & mask, before the projection: linear, so after is the same sum)
  tp[t] = proj[t] + v + w[40 + rt[i]] + w[112 + rt[j]];
}
#else
;
#endif
template <class PT>
inline void templateEmbedder(const Ctx& c, PT* z, int Cz, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  const L p{"template_embedder/"};
  const int Ct = p.dim("pair_projection/weight", 0);
  const size_t P = (size_t)c.T * c.T;
  XT* zn = tmp<XT>(P * Cz); float* proj = tmpf(P * Ct);
  ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(zn, p("pair_projection/weight"), proj, P, Cz, Ct);
  fr(zn);
  float* tp = tmpf(P * Ct); float* upd = tmpf(P * Ct);
  zero(upd, P * Ct * 4);
  const int nb = dimP("template_embedder/pair_update_stack/blocks/transition/input_norm/weight", 0);
  for (int i = 0; i < c.NT; ++i) {
#if LF_OFOLD_TEMPL_INIT_OPT
    if (!EXACT && Ct == 64 && P > 0 && c.T > 0 &&
        ((((uintptr_t)tp | (uintptr_t)proj) & 15u) == 0)) {
      templInitVec4K<64><<<blocks(P, 64), 256, 0, STREAM>>>(tp, proj, p("template_projection/weight"), c.tDist + i * P * 39, c.tPb + i * P,
                                                            c.tUv + i * P * 3, c.tFr + i * P, c.tRt + (size_t)i * c.T, c.sameChainMask,
                                                            c.pairMask, c.T);
    } else
#endif
    templInitK<<<blocks(P * Ct), 256, 0, STREAM>>>(tp, proj, p("template_projection/weight"), c.tDist + i * P * 39, c.tPb + i * P,
                                                   c.tUv + i * P * 3, c.tFr + i * P, c.tRt + (size_t)i * c.T, c.sameChainMask,
                                                   c.pairMask, c.T, Ct);
    for (int b = 0; b < nb; ++b)
      pairUpdate(L{"template_embedder/pair_update_stack/blocks/", b}, tp, c.T, Ct, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                 , c.allTokLive
#endif
                 );
    // The next slot overwrites every entry of tp.
    ln(tp, tp, P, Ct, p("hidden_norm/weight"), p("hidden_norm/bias"));
    add(upd, tp, P * Ct);
  }
  fr(proj); fr(tp);
  // relu(update / slots) -> output projection, onto z
  addK<<<blocks(P * Ct), 256, 0, STREAM>>>(upd, upd, P * Ct, 1.f / (float)c.NT - 1.f);   // upd /= slots
  relu(upd, upd, P * Ct);
  linInto(upd, p("output_projection/weight"), z, P, Ct, Cz);
  fr(upd);
}

}  // namespace ofo

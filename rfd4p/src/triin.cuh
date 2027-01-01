// The triangle's input side in one kernel (Ampere on, --fast): the fused a/b projection with its gates, the gating
// and the mask in registers, a and b written channel-major, and linear_g's raw output beside them - af3's
// triInGemmK (af3/src/triingemm.cuh: a 128 x 128 tile a block of four warps, both operands through a three-stage
// cp.async pipeline) at THIS model's widths. af3's kernel assumes the hidden width is the pair width; here the pair
// is 384 and the triangle's hidden 256, so the a/b tiles number H / 32 where af3's number C / 32 - which is the only
// thing that differs, and why this is a copy of that kernel's epilogue around its own main loop (tgMain), not a
// change to a file three other ports compile.
//
// It replaces two cuBLAS GEMMs (384 -> 1024 and 384 -> 384) and `gatePlanes`, a pass that read four plane sets and
// wrote two: the gated a and b are the only thing that reaches memory.
#pragma once
#include "../../af3/src/kshard.h"
#include "tri_i8_80_host.cuh"
#include "triin8_12_host.cuh"
#ifndef RFD4P_HOPPER_TRI
#define RFD4P_HOPPER_TRI 1
#endif
#include <climits>
#include <set>
#include "../../af3/src/tri_helpers.cuh"
#include "tc5triin.h"

namespace rfd4p {
void triIn90Launch(const half* X, const float* mask, const half* W90, half* a, half* b, half* t2,
                   size_t pairs, size_t cs, const float2* stats, const float2* uv90,
                   unsigned gn, unsigned gnp, cudaStream_t stream);
// X: the LN'd rows [pairs][C] f16; a, b: [H][cs] planes (cs the plane stride); t2: [pairs][C], linear_g's raw output
// RAW: X is z itself, un-normed. A LayerNorm is affine a row, so LN(z) W = (z (g W) - mean u) / std + v with
// u = sum_c g_c W_c and v = sum_c b_c W_c a column: the GEMM runs on the raw rows against the folded weight and the
// fixup happens on the f32 accumulators, before anything is rounded. `stats` is (mean, 1/std) a pair, left by the
// kernel that wrote z; `uv` (u, v) a column, [tile][128]. The normed copy of z - 50 MB at 256 tokens, written by one
// kernel and read by this one - is never made.
template <int C, int H, bool RAW>
__global__ void __launch_bounds__(128) triInK(const half* __restrict__ X, const float* __restrict__ mask,
    const half* __restrict__ Wg, half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2, size_t pp, size_t cs,
    const float2* __restrict__ stats, const float2* __restrict__ uv, unsigned gn, unsigned gnp)
#if LF_OWN(5)
{
  // gn, gnp (a padded grid, gnp != 0): the kernel's rows are the places of a gnp x gnp grid, q = i * gnp + j, pp of
  // them; place (i < gn, j < gn) is pair i * gn + j of X, mask and stats, the others are zeros. a, b and t2 are written
  // by place, so a channel's plane is a gnp x gnp matrix whose padding is zero (the contraction's, trunk.cuh)
  constexpr int NAB = H / 32, NT = NAB + C / 128, LDT = 72;
  extern __shared__ __align__(16) unsigned char smem[];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int wm = warp & 1, wn = warp >> 1;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const half* Wt = Wg + (size_t)t * C * 128;
  const GridRow0 g0 = gnp ? gridRow0(row0, gnp) : GridRow0{0, 0};
  auto pairOf = [&](size_t q, size_t& r) -> bool {
    if (q >= pp) return false;
    if (!gnp) { r = q; return true; }
    return gridPair(g0, (unsigned)(q - row0), gn, gnp, r);
  };
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f; size_t r;
      if (t < NAB && pairOf(q, r)) v = mask ? mask[r] : 1.f;
      msk[mi][h] = v;
    }
  }
  float acc[4][8][4] = {};
  tgMain<C>(X, Wt, row0, pp, smem, acc, C, 32, 0, gn, gnp);
  if constexpr (RAW) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const size_t q0 = row0 + wm * 64 + mi * 16 + g, q1 = q0 + 8;
      size_t p0, p1;
      const float2 s0 = pairOf(q0, p0) ? stats[p0] : make_float2(0.f, 0.f), s1 = pairOf(q1, p1) ? stats[p1] : make_float2(0.f, 0.f);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = wn * 64 + j * 8 + 2 * tig;
        const float2 c0 = uv[t * 128 + col], c1 = uv[t * 128 + col + 1];
        acc[mi][j][0] = (acc[mi][j][0] - s0.x * c0.x) * s0.y + c0.y;
        acc[mi][j][1] = (acc[mi][j][1] - s0.x * c1.x) * s0.y + c1.y;
        acc[mi][j][2] = (acc[mi][j][2] - s1.x * c0.x) * s1.y + c0.y;
        acc[mi][j][3] = (acc[mi][j][3] - s1.x * c1.x) * s1.y + c1.y;
      }
    }
  }
  __syncthreads();
  if (t < NAB) {
    half* Ta = (half*)smem + warp * 2 * 16 * LDT;
    half* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        const float* p = acc[mi][j]; const float* q = acc[mi][j + 4];
        Ta[chl * LDT + r0] = __float2half(p[0] * sigmH(q[0]) * m0);
        Tb[chl * LDT + r0] = __float2half(p[1] * sigmH(q[1]) * m0);
        Ta[chl * LDT + r0 + 8] = __float2half(p[2] * sigmH(q[2]) * m1);
        Tb[chl * LDT + r0 + 8] = __float2half(p[3] * sigmH(q[3]) * m1);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = lane + 32 * i, chl = idx >> 3, r8 = (idx & 7) * 8;
      size_t q = row0 + wm * 64 + r8;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
      }
    }
  } else {
    int c0 = (t - NAB) * 128 + wn * 64 + 2 * tig;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + wm * 64 + mi * 16 + g, q1 = q0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (q0 < pp) *reinterpret_cast<half2*>(t2 + q0 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
        if (q1 < pp) *reinterpret_cast<half2*>(t2 + q1 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
      }
    }
  }
}
#else
;
#endif

// The weights as tgMain's [tile][k][128] tiles: H / 32 tiles of [a/b projection 32 | their gates 32 | 32 | 32] - a
// projection column 2ch being a's channel ch and 2ch + 1 b's, so a warp's 64 columns hold 32 products and their
// gates - then C / 128 tiles of linear_g. `raw`: the triangle's layer_norm_in folded in (g into the weight; u, v a
// column beside it). Made once a triangle and form.
struct TriInW { const half* w; const float2* uv; };
inline TriInW triInWeights(const std::string& pre, int C, int H, bool raw, bool hopper = false) {
  static LF_TLS std::map<std::string, TriInW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (!cache.empty()) {
        for (auto& [k, v] : cache) {
          if (v.w) CK(lfFree(const_cast<half*>(v.w)));
          if (v.uv) CK(lfFree(const_cast<float2*>(v.uv)));
        }
        cache.clear();
        ++MEM_GEN;
      }
    });
    hooked = true;
  }
  const std::string key = pre + (raw ? "|raw" : "") + (hopper ? "|h90" : "");
  auto it = cache.find(key);
#if LF_TC5_RFD4P_TRIIN
  // A capture may only use prepared weights, including on map fallback.
  if (ccOf() == 100) {
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(STREAM, &capture) != cudaSuccess || capture == cudaStreamCaptureStatusInvalidated ||
        (capture != cudaStreamCaptureStatusNone && it == cache.end())) return {};
  }
#endif
  if (it != cache.end()) return it->second;
  auto host = [&](const std::string& name, size_t want) {
    const std::string k = "w/" + pre + name;      // (trunk.cuh's wn())
    if (lenW(k) != want) { fprintf(stderr, "%s has %zu elements, not %zu\n", k.c_str(), lenW(k), want); lfExit(1); }
    std::vector<float> v(want);
    CK(cudaMemcpy(v.data(), W(k), want * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
  };
  const std::vector<float> ap = host(".linear_a_p.weight", (size_t)H * C), ag = host(".linear_a_g.weight", (size_t)H * C),
                           bp = host(".linear_b_p.weight", (size_t)H * C), bg = host(".linear_b_g.weight", (size_t)H * C),
                           gl = host(".linear_g.weight", (size_t)C * C);
  std::vector<float> g(C, 1.f), be(C, 0.f);
  if (raw) {
    g = host(".layer_norm_in.weight", C);
    if (hasW("w/" + pre + ".layer_norm_in.bias")) be = host(".layer_norm_in.bias", C);
  }
  const int NAB = H / 32, NT = NAB + C / 128;
  std::vector<half> q((size_t)NT * C * 128);
  std::vector<float2> uv((size_t)NT * 128);
  for (int t = 0; t < NT; ++t)
    for (int nn = 0; nn < 128; ++nn) {
      // Hopper gate tiles permute each 32-column group (4x4 half2 transpose) for coalesced uint4 stores.
      const int cl = (hopper && t >= NAB)
          ? ((nn & ~31) + ((nn >> 1) & 3) * 8 + ((nn >> 3) & 3) * 2 + (nn & 1))
          : nn;
      const float* w;
      if (t < NAB) {
        const int seg = cl >> 5, p = t * 64 + (seg >> 1) * 32 + (cl & 31), ch = p >> 1;
        const std::vector<float>& m = (p & 1) ? ((seg & 1) ? bg : bp) : ((seg & 1) ? ag : ap);
        w = m.data() + (size_t)ch * C;
      } else {
        w = gl.data() + (size_t)((t - NAB) * 128 + cl) * C;
      }
      double u = 0, v = 0;
      for (int k = 0; k < C; ++k) {
        const half hq = __float2half(w[k] * g[k]);
        if (hopper) q[((size_t)t * 128 + nn) * C + k] = hq;
        else        q[((size_t)t * C + k) * 128 + nn] = hq;
        u += (double)__half2float(hq);          // (the rounded weight the GEMM multiplies by: the mean cancels exactly)
        v += (double)w[k] * be[k];
      }
      uv[(size_t)t * 128 + nn] = make_float2((float)u, (float)v);
    }
  half* d = nullptr; float2* duv = nullptr;
  CK(devMalloc(&d, q.size() * sizeof(half)));
  CK(cudaMemcpy(d, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  CK(devMalloc(&duv, uv.size() * sizeof(float2)));
  CK(cudaMemcpy(duv, uv.data(), uv.size() * sizeof(float2), cudaMemcpyHostToDevice));
  return cache.emplace(key, TriInW{d, duv}).first->second;
}

inline bool triInAvailable(int C, int H) { return ccOf() >= 80 && C == 384 && H == 256 && fitsSmem(triInGemmSmem()); }
// True if it ran: a, b at planes[0], planes[2 H cs] (linearPlanes' places for the gated a and b), t2 [pairs][C].
// `stats` non-null: X is the raw z and its layer_norm_in is folded (triInK's RAW form).
// gn, gnp: the padded grid (triInK); `pairs` is then its gnp * gnp places.
inline bool triIn(const half* X, const float* mask, const std::string& pre, half* a, half* b, half* t2, size_t pairs,
                  size_t cs, int C, int H, const float2* stats = nullptr, unsigned gn = 0, unsigned gnp = 0,
                  bool hasInBias = false) {
  constexpr size_t smem = triInGemmSmem();
  if (hasInBias || !triInAvailable(C, H)) return false;
#if LF_RFD4P_TRIIN8
  if (triIn8_12Run(X, mask, pre, a, b, t2, pairs, cs, C, H, stats, gn, gnp)) {
    return true;
  }
#endif
#if LF_RFD4P_I8_TRI_ANY
  if (triInI8_80Available(C, H) && pairs >= tri_i8_80::TRI_IN_MIN_PAIRS &&
      (gn == 0u || gn >= (unsigned)tri_i8_80::TRI_IN_MIN_N) && cs >= pairs && (cs & 7) == 0 &&
      triInI8_80Run(X, mask, pre, a, b, t2, pairs, cs, stats, gn, gnp)) {
    return true;
  }
#endif
#if RFD4P_HOPPER_TRI
  if (hopperKernels() && pairs >= 8192 && cs >= pairs && cs >= 64 && cs <= (size_t)INT_MAX && (cs & 7) == 0) {
    const TriInW w = triInWeights(pre, C, H, stats != nullptr, true);
    triIn90Launch(X, mask, w.w, a, b, t2, pairs, cs, stats, stats ? w.uv : nullptr, gn, gnp, STREAM);
    return true;
  }
#endif
#if LF_TC5_RFD4P_TRIIN
  // Prime the fallback and its launch attribute on the eager pass, even
  // when the native path succeeds and a later capture may decline a map.
  const TriInW w = triInWeights(pre, C, H, stats != nullptr, false);
  if (!w.w) return false;
  int dev = -1;
  CK(cudaGetDevice(&dev));
  if (stats) {
    static thread_local std::set<int> attrDevs;
    if (!attrDevs.count(dev)) { smemAttr((triInK<384, 256, true>), (int)smem); attrDevs.insert(dev); }
  } else {
    static thread_local std::set<int> attrDevs;
    if (!attrDevs.count(dev)) { smemAttr((triInK<384, 256, false>), (int)smem); attrDevs.insert(dev); }
  }
  const tc5triin::Input in{X, mask, a, b, t2, pairs, cs, stats, gn, gnp};
  if (ccOf() == 100 && tc5triin::ready(in, STREAM)) {
    const TriInW packed = triInWeights(pre, C, H, stats != nullptr, true);
    cudaError_t status;
    if (tc5triin::launch(in, packed.w, stats ? packed.uv : nullptr, STREAM, status)) {
      CK(status);
      return true;
    }
  }
  const size_t rowTiles = (pairs + 127) / 128;
  constexpr int NT = 256 / 32 + 384 / 128;
  const dim3 grid = rowTiles <= 65535 ? dim3(NT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * NT), 1);
  if (stats) {
    triInK<384, 256, true><<<grid, 128, smem, STREAM>>>(X, mask, w.w, a, b, t2, pairs, cs, stats, w.uv, gn, gnp);
  } else {
    triInK<384, 256, false><<<grid, 128, smem, STREAM>>>(X, mask, w.w, a, b, t2, pairs, cs, nullptr, nullptr, gn, gnp);
  }
#else
  const TriInW w = triInWeights(pre, C, H, stats != nullptr, false);
  const size_t rowTiles = (pairs + 127) / 128;
  constexpr int NT = 256 / 32 + 384 / 128;
  const dim3 grid = rowTiles <= 65535 ? dim3(NT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * NT), 1);
  int dev = -1;
  CK(cudaGetDevice(&dev));
  if (stats) {
    static thread_local std::set<int> attrDevs;
    if (!attrDevs.count(dev)) { smemAttr((triInK<384, 256, true>), (int)smem); attrDevs.insert(dev); }
    triInK<384, 256, true><<<grid, 128, smem, STREAM>>>(X, mask, w.w, a, b, t2, pairs, cs, stats, w.uv, gn, gnp);
  } else {
    static thread_local std::set<int> attrDevs;
    if (!attrDevs.count(dev)) { smemAttr((triInK<384, 256, false>), (int)smem); attrDevs.insert(dev); }
    triInK<384, 256, false><<<grid, 128, smem, STREAM>>>(X, mask, w.w, a, b, t2, pairs, cs, nullptr, nullptr, gn, gnp);
  }
#endif
  return true;
}
}  // namespace rfd4p

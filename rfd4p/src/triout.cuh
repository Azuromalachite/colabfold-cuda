// The triangle's output side in one fused tensor-core kernel on the FOLD path (Ampere on, cH = 256 -> cZ = 384):
// af3/src/fused256.cuh's `triangleOutK` adapted to RFD4-Proteina's rectangular 256 -> 384 output width.
// Computes two-pass center-norm of xT [cH][ps], projection by linear_z.weight (+ optional linear_z.bias),
// gated residual add into z [rows][cZ] (using `sigmH`), and the next stage's LayerNorm (either one-pass
// `statsOut` float2* for triin.cuh's raw form, or two-pass `nextNorm` half*/F8* read from the f16-rounded z).
// Replaces foldedZ + planeStatsK + linear_z cublasGemmEx + foldGateAddThenLnK (eliminating the 50 MB y0 round-trip
// at 256 tokens).
#pragma once
#include <set>
#include "../../af3/src/kshard.h"
#ifndef RFD4P_HOPPER_TRI
#define RFD4P_HOPPER_TRI 1
#endif
#include <climits>
#include "ops.cuh"
#include "fp8.cuh"
#include "triout8_12_host.cuh"
#include "tc5triout.h"
#include "../../af3/src/tri_helpers.cuh"

namespace rfd4p {
void triOut90Launch(const half* xT, const float* cnScale, const float* cnOffset,
                    const half* wout, const float* zBias, const half* gate,
                    const float* pairMask, half* z, void* nextNorm, bool nextIsF8,
                    const float* nextW, const float* nextB, float2* statsOut,
                    size_t rows, size_t ps, unsigned gn, unsigned gnp, cudaStream_t stream);

// Pack linear_z.weight [cZ, cH] row-major into [cZ / NC, cH, NC] tiles for streaming MMA.
__global__ void tileWoutK(const half* __restrict__ w, int cZ, int cH, int NC, half* __restrict__ out)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)cZ * cH) return;
  const int c = (int)(i % NC);
  const size_t rest = i / NC;
  const int k = (int)(rest % cH);
  const int t = (int)(rest / cH);
  out[i] = w[(size_t)(t * NC + c) * cH + k];
}
#else
;
#endif

inline const half* triOutWout(const std::string& wz, int cZ, int cH, int NC) {
  static LF_TLS std::map<std::pair<std::string, int>, half*> cache;
  static LF_TLS std::vector<half*> chunks;
  static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (half* p : chunks) CK(cudaFreeAsync(p, STREAM));
      chunks.clear();
      cache.clear();
      used = have = 0;
    });
    hooked = true;
  }
  const auto key = std::make_pair(wz, NC);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (lenW(wz) != (size_t)cZ * cH) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", wz.c_str(), lenW(wz), cZ, cH);
    lfExit(1);
  }
  const half* src = Wh(wz);
  const size_t n = ((size_t)cZ * cH + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)4 << 20);
    chunks.push_back(poolAllocT<half>(have));
    used = 0;
  }
  half* out = chunks.back() + used;
  used += n;
  tileWoutK<<<blocks((size_t)cZ * cH), 256, 0, STREAM>>>(src, cZ, cH, NC, out);
  return cache[key] = out;
}

template <int cH, int cZ, int WARPS, int NC, bool REG_STAGE = false>
__host__ __device__ constexpr size_t triOutSmem() {
  constexpr int R = 16 * WARPS, LDP = R + 8, NSTAGES = REG_STAGE ? 1 : 2;
  constexpr size_t p1 = (size_t)cH * LDP * 2 + (size_t)2 * R * 4 + (size_t)2 * cH * 4;
  constexpr size_t p2 = (size_t)NSTAGES * cH * NC * 2 + (size_t)R * (NC + 8) * 4;
  return p1 > p2 ? p1 : p2;
}

template <int cH, int cZ, int WARPS, int NC, class TN, bool OUT_NORM>
__global__ void __launch_bounds__(
    WARPS * 32,
    fitBlocks(2, triOutSmem<cH, cZ, WARPS, NC, LF_REG_STAGES>()))
triOutK(const half* __restrict__ prod, const float* __restrict__ cnScale,
        const float* __restrict__ cnOffset, const half* __restrict__ Woutt,
        const float* __restrict__ zBias, const half* __restrict__ gate,
        const float* __restrict__ pairMask, half* __restrict__ z,
        TN* __restrict__ nextNorm, const float* __restrict__ nextW,
        const float* __restrict__ nextB, float2* __restrict__ statsOut,
        size_t rows, size_t ps, unsigned gn, unsigned gnp)
#if LF_OWN(3)
{
  // gn, gnp (a padded grid, gnp != 0): the kernel's `rows` are the places of a gnp x gnp grid, as triInK writes prod's
  // planes and the gate; place (i < gn, j < gn) is pair i * gn + j of z, pairMask, nextNorm and statsOut, the others
  // are skipped
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (std::is_same_v<TN, F8>) { return; }
#endif
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + 8, KS = cH / 16;
  static_assert(cH % 32 == 0 && cZ % NC == 0 && NC == 32 && WARPS == 4, "unsupported tile dims");
  extern __shared__ __align__(16) unsigned char smem[];

  // Phase 1: stage xT [cH][ps] -> Ps [cH][LDP], compute center-norm stats, build A fragments xa[KS][4].
  half* Ps = (half*)smem;
  float* stat = (float*)(Ps + (size_t)cH * LDP);
  float* nsc = stat + 2 * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const GridRow0 g0 = gnp ? gridRow0(row0, gnp) : GridRow0{0, 0};
  auto pairOf = [&](size_t q, size_t& r) -> bool {
    if (q >= rows) return false;
    if (!gnp) { r = q; return true; }
    return gridPair(g0, (unsigned)(q - row0), gn, gnp, r);
  };

  for (int c = (int)threadIdx.x; c < cH; c += NTH) {
    nsc[c] = cnScale ? cnScale[c] : 1.f;
    nsc[cH + c] = cnOffset ? cnOffset[c] : 0.f;
  }
  static_assert((cH * (R / 8)) % NTH == 0, "whole chunks a thread");
  #pragma unroll
  for (int t0_ = 0; t0_ < cH * (R / 8); t0_ += NTH) {
    const int t = t0_ + (int)threadIdx.x;
    const int c = t / (R / 8), r = (t % (R / 8)) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * ps + (row < rows ? row : 0), row < rows);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  auto rowStats = [&](int r, float (&v)[cH / 32]) {
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) s += v[k];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s / (float)cH;
    float q = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const float d = v[k] - mean;
      q += d * d;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) {
      stat[r] = mean;
      stat[R + r] = rsqrtf(q / (float)cH + 1e-5f);
    }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[cH / 32], vb[cH / 32];
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
      va[k] = (float)reinterpret_cast<const half*>(&w)[0];
      vb[k] = (float)reinterpret_cast<const half*>(&w)[1];
    }
    rowStats(r, va);
    rowStats(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[cH + k];
  };
  uint32_t xa[KS][4];
  #pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k), nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k), nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  // Phase 2: stream Woutt in NC-column chunks, compute MMA + gated add into z.
  constexpr int NSTAGES = LF_REG_STAGES ? 1 : 2;
  constexpr size_t STAGE = (size_t)cH * NC * 2;
  auto Ws = [&](int s) { return (half*)(smem + s * STAGE); };
  constexpr int ITER = (cH * (NC / 8) + NTH - 1) / NTH;
  static_assert((cH * (NC / 8)) % NTH == 0, "whole W chunks a thread");
  const int k0 = (int)threadIdx.x / (NC / 8);
  const int c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  const int sw0 = stageSw<NC>(k0, c0_);
  auto stage = [&](int n, int st, auto&& op) {
    half* w = Ws(st) + sw0;
    const half* s = Woutt + ((size_t)n * cH + k0) * NC + c0_;
    #pragma unroll
    for (int it = 0; it < ITER; ++it) {
      op(it, w + it * (NTH / (NC / 8)) * NC, s + (size_t)it * (NTH / (NC / 8)) * NC);
    }
  };
  auto issue = [&](int n, int st) {
    stage(n, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); });
    cpCommit();
  };
#if LF_REG_STAGES
  RegStage<ITER> next;
#endif
  issue(0, 0);

  constexpr int LDO = NC + 8, LPR = 32 / (NC / 4), PER = 16 / LPR;
  static_assert((R * (NC / 4)) % NTH == 0, "whole epilogue items a thread");
  float* Os = (float*)(smem + NSTAGES * STAGE) + warp * 16 * LDO;
  const int q0_ = (lane % (NC / 4)) * 4;
  size_t row_[PER], place_[PER];
  bool valid_[PER], live_[PER];
  #pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int rl = i * LPR + lane / (NC / 4);
    const size_t row = row0 + warp * 16 + rl;
    place_[i] = row; row_[i] = 0;
    valid_[i] = pairOf(row, row_[i]);
    live_[i] = valid_[i] && (!pairMask || pairMask[row_[i]] != 0.f);
  }
  float rowSum[!OUT_NORM ? PER : 1] = {};
  float rowSq[!OUT_NORM ? PER : 1] = {};

  constexpr int chunks = cZ / NC;
  for (int n = 0; n < chunks; ++n) {
    const int st = LF_REG_STAGES ? 0 : (n & 1);
#if LF_REG_STAGES
    if (n + 1 < chunks) stage(n + 1, 0, [&](int i, half*, const half* src) { next.load(i, src); });
#endif
    const int c = n * NC + q0_;
    uint2 zv[PER], gv[PER];
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (live_[i]) {
        zv[i] = *reinterpret_cast<const uint2*>(z + row_[i] * cZ + c);
        gv[i] = *reinterpret_cast<const uint2*>(gate + place_[i] * cZ + c);
      } else if (valid_[i] && !OUT_NORM) {
        zv[i] = *reinterpret_cast<const uint2*>(z + row_[i] * cZ + c);
      }
    }
    const float4 zb = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
#if LF_REG_STAGES
    __syncthreads();
#else
    cpWait<0>();
    __syncthreads();
    if (n + 1 < chunks) issue(n + 1, st ^ 1);
#endif
    const half* w = Ws(st);
    float acc[NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int cur = s & 1, ks = s / N2, n2 = s % N2;
      if (s + 1 < STEPS) {
        const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
        ldsm4t(fb[cur ^ 1], w + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
      }
      mma16816(acc[2 * n2], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
    }
    #pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int oc = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + oc) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + oc) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (!valid_[i]) continue;
      const int rl = i * LPR + lane / (NC / 4);
      if (live_[i]) {
        const float4 o = *reinterpret_cast<const float4*>(Os + rl * LDO + q0_);
        const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].x));
        const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].y));
        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gv[i].x));
        const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gv[i].y));
        const float v0 = z01.x + (o.x + zb.x) * sigmH(g01.x);
        const float v1 = z01.y + (o.y + zb.y) * sigmH(g01.y);
        const float v2 = z23.x + (o.z + zb.z) * sigmH(g23.x);
        const float v3 = z23.y + (o.w + zb.w) * sigmH(g23.y);
        uint2 out2;
        const __half2 h01 = __floats2half2_rn(v0, v1), h23 = __floats2half2_rn(v2, v3);
        out2.x = *reinterpret_cast<const uint32_t*>(&h01);
        out2.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(z + row_[i] * cZ + c) = out2;
        if constexpr (!OUT_NORM) {
          const float2 r01 = __half22float2(h01), r23 = __half22float2(h23);
          rowSum[i] += r01.x + r01.y + r23.x + r23.y;
          rowSq[i] += r01.x * r01.x + r01.y * r01.y + r23.x * r23.x + r23.y * r23.y;
        }
      } else {
        if constexpr (!OUT_NORM) {
          const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].x));
          const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].y));
          rowSum[i] += z01.x + z01.y + z23.x + z23.y;
          rowSq[i] += z01.x * z01.x + z01.y * z01.y + z23.x * z23.x + z23.y * z23.y;
        }
      }
    }
    __syncwarp();
#if LF_REG_STAGES
    if (n + 1 < chunks) {
      __syncthreads();
      stage(n + 1, 0, [&](int i, half* d, const half*) { next.store(i, d); });
    }
#endif
  }

  // Phase 3: emit LayerNorm stats (1-pass register reduction) or nextNorm (2-pass LayerNorm).
  if constexpr (!OUT_NORM) {
    if (statsOut) {
      #pragma unroll
      for (int i = 0; i < PER; ++i) {
        float s = rowSum[i], ss = rowSq[i];
        #pragma unroll
        for (int o = (NC / 8); o; o >>= 1) {
          s += __shfl_xor_sync(~0u, s, o);
          ss += __shfl_xor_sync(~0u, ss, o);
        }
        if (valid_[i] && (lane % (NC / 4)) == 0) {
          const float mean = s / (float)cZ;
          const float var = fmaxf(ss / (float)cZ - mean * mean, 0.f);
          statsOut[row_[i]] = make_float2(mean, rsqrtf(var + 1e-5f));
        }
      }
    }
  } else {
    constexpr int Q = cZ / 128;
    static_assert(cZ % 128 == 0, "128 channels per warp step");
    float4 nw[Q], nb[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int c0 = q * 128 + lane * 4;
      nw[q] = nextW ? __ldg(reinterpret_cast<const float4*>(nextW + c0)) : make_float4(1.f, 1.f, 1.f, 1.f);
      nb[q] = nextB ? __ldg(reinterpret_cast<const float4*>(nextB + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int m = 0; m < 16; ++m) {
      const int rl = warp * 16 + m;
      size_t row;
      if (!pairOf(row0 + rl, row)) continue;
      float4 v[Q];
      float sum = 0.f;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        v[q] = quad4(z + row * cZ + c0);
        sum += v[q].x + v[q].y + v[q].z + v[q].w;
      }
      #pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum / (float)cZ;
      float var = 0.f;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float d0 = v[q].x - mean, d1 = v[q].y - mean, d2 = v[q].z - mean, d3 = v[q].w - mean;
        var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      }
      #pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      const float inv = rsqrtf(var / (float)cZ + 1e-5f);
      if (statsOut && lane == 0) statsOut[row] = make_float2(mean, inv);
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        float4 r;
        r.x = (v[q].x - mean) * inv * nw[q].x + nb[q].x;
        r.y = (v[q].y - mean) * inv * nw[q].y + nb[q].y;
        r.z = (v[q].z - mean) * inv * nw[q].z + nb[q].z;
        r.w = (v[q].w - mean) * inv * nw[q].w + nb[q].w;
        store4(nextNorm + row * cZ + c0, r);
      }
    }
  }
}
#else
;
#endif

template <int cH, int cZ, int WARPS, int NC, class TN, bool OUT_NORM>
inline bool launchTriOut(const half* xT, const float* lnOutW, const float* lnOutB,
                         const std::string& wzName, const float* zBias, const half* gate,
                         const float* pairMask, half* z, TN* nextNorm, const float* nextW,
                         const float* nextB, float2* nextStats, size_t rows, size_t ps, unsigned gn, unsigned gnp) {
  constexpr size_t smem = triOutSmem<cH, cZ, WARPS, NC, LF_REG_STAGES>();
  if (!fitsSmem(smem)) return false;
  const half* wout = triOutWout(wzName, cZ, cH, NC);
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((triOutK<cH, cZ, WARPS, NC, TN, OUT_NORM>), (int)smem);
    attr = true;
  }
  constexpr int R = 16 * WARPS;
  const unsigned grid = (unsigned)((rows + R - 1) / R);
  triOutK<cH, cZ, WARPS, NC, TN, OUT_NORM><<<grid, WARPS * 32, smem, STREAM>>>(
      xT, lnOutW, lnOutB, wout, zBias, gate, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
  return true;
}

// Whether triOut runs for these widths and outputs on this card (its own refusals, asked before the input kernel
// lays the planes out on a padded grid only this kernel reads).
template <class TZ, class TN>
inline bool triOutAvailable(bool nextNorm, bool nextStats, int cZ, int cH) {
  if (!std::is_same_v<TZ, half> || ccOf() < 80 || cH != 256 || cZ != 384) return false;
  if (!nextNorm && !nextStats) return false;
  if (nextNorm && std::is_same_v<TN, F8> && ccOf() < 89) return false;
  return fitsSmem(triOutSmem<256, 384, 4, 32, LF_REG_STAGES>());
}

template <class TZ, class TN>
inline bool triOut(const half* xT, const float* lnOutW, const float* lnOutB,
                   const std::string& wzName, const float* zBias, const half* gate,
                   const float* pairMask, TZ* z, TN* nextNorm, const float* nextW,
                   const float* nextB, float2* nextStats, size_t rows, size_t ps,
                   int cZ, int cH, unsigned gn = 0, unsigned gnp = 0) {
  if constexpr (!std::is_same_v<TZ, half>) {
    return false;
  } else {
    // Ampere on (matching triInAvailable; sm_75 is not A/B timed).
    if (ccOf() < 80 || cH != 256 || cZ != 384 || rows == 0 || ps < rows || (ps & 7) != 0) return false;
    if (nextNorm == nullptr && !nextStats) return false;
    if constexpr (std::is_same_v<TN, F8>) {
      if (nextNorm != nullptr && ccOf() < 89) return false;
    }
#if RFD4P_HOPPER_TRI
    constexpr bool tnOk = std::is_same_v<TN, half> || std::is_same_v<TN, F8>;
    if (hopperKernels() && rows >= 8192 && ps >= 64 && ps <= (size_t)INT_MAX && (tnOk || nextNorm == nullptr)) {
      if (lenW(wzName) != (size_t)cZ * cH) {
        fprintf(stderr, "%s has %zu elements, not %d x %d\n", wzName.c_str(), lenW(wzName), cZ, cH);
        lfExit(1);
      }
      triOut90Launch(xT, lnOutW, lnOutB, Wh(wzName), zBias, gate, pairMask, z,
                     nextNorm, std::is_same_v<TN, F8>, nextW, nextB, nextStats,
                     rows, ps, gn, gnp, STREAM);
      return true;
    }
#endif
#if LF_TC5_RFD4P_TRIOUT
    tc5triout::Device device{};
    if (ccOf() == 100 && (!nextNorm || std::is_same_v<TN, half> || std::is_same_v<TN, F8>) &&
        tc5triout::ready(STREAM, device)) {
      if (lenW(wzName) != 384u * 256u) lfFailJob(wzName + " must have 384 x 256 elements");
      if (tc5triout::launch(device, xT, lnOutW, lnOutB, Wh(wzName), zBias, gate, pairMask, z,
                            nextNorm, std::is_same_v<TN, F8>, nextW, nextB, nextStats, rows, ps, gn, gnp, STREAM)) {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) lfFailJob(std::string("tc5triout launch failed: ") + cudaGetErrorString(err));
        return true;
      }
    }
#endif
#if LF_RFD4P_TRIOUT8_SM12
    if (triOut8_12Run(xT, lnOutW, lnOutB, wzName, zBias, gate, pairMask, z,
                      nextNorm, nextW, nextB, nextStats, rows, ps, cZ, cH, gn, gnp)) {
      return true;
    }
#endif
    if (nextNorm == nullptr) {
      return launchTriOut<256, 384, 4, 32, half, false>(
          xT, lnOutW, lnOutB, wzName, zBias, gate, pairMask, z, (half*)nullptr, nullptr, nullptr, nextStats, rows, ps, gn, gnp);
    }
    return launchTriOut<256, 384, 4, 32, TN, true>(
        xT, lnOutW, lnOutB, wzName, zBias, gate, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
  }
}

#ifndef LF_RFD4P_TRIOUT_ZS_SM89
#define LF_RFD4P_TRIOUT_ZS_SM89 0
#endif

#if LF_RFD4P_GATE_U8_SM89
template <int cH, int cZ, int WARPS, int NC, class TN, bool OUT_NORM>
__global__ void __launch_bounds__(
    WARPS * 32,
    fitBlocks(2, triOutSmem<cH, cZ, WARPS, NC, LF_REG_STAGES>()))
triOutU8K(const half* __restrict__ prod, const float* __restrict__ cnScale,
          const float* __restrict__ cnOffset, const half* __restrict__ Woutt,
          const float* __restrict__ zBias, const uint8_t* __restrict__ gateU8,
          const float* __restrict__ pairMask, half* __restrict__ z,
          TN* __restrict__ nextNorm, const float* __restrict__ nextW,
          const float* __restrict__ nextB, float2* __restrict__ statsOut,
          size_t rows, size_t ps, unsigned gn, unsigned gnp)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)zBias; (void)gateU8;
  (void)pairMask; (void)z; (void)nextNorm; (void)nextW; (void)nextB; (void)statsOut;
  (void)rows; (void)ps; (void)gn; (void)gnp;
  return;
#else
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + 8, KS = cH / 16;
  static_assert(cH % 32 == 0 && cZ % NC == 0 && NC == 32 && WARPS == 4, "unsupported tile dims");
  extern __shared__ __align__(16) unsigned char smem[];

  half* Ps = (half*)smem;
  float* stat = (float*)(Ps + (size_t)cH * LDP);
  float* nsc = stat + 2 * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const GridRow0 g0 = gnp ? gridRow0(row0, gnp) : GridRow0{0, 0};
  auto pairOf = [&](size_t q, size_t& r) -> bool {
    if (q >= rows) return false;
    if (!gnp) { r = q; return true; }
    return gridPair(g0, (unsigned)(q - row0), gn, gnp, r);
  };

  for (int c = (int)threadIdx.x; c < cH; c += NTH) {
    nsc[c] = cnScale ? cnScale[c] : 1.f;
    nsc[cH + c] = cnOffset ? cnOffset[c] : 0.f;
  }
  static_assert((cH * (R / 8)) % NTH == 0, "whole chunks a thread");
  #pragma unroll
  for (int t0_ = 0; t0_ < cH * (R / 8); t0_ += NTH) {
    const int t = t0_ + (int)threadIdx.x;
    const int c = t / (R / 8), r = (t % (R / 8)) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * ps + (row < rows ? row : 0), row < rows);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  auto rowStats = [&](int r, float (&v)[cH / 32]) {
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) s += v[k];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s / (float)cH;
    float q = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const float d = v[k] - mean;
      q += d * d;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) {
      stat[r] = mean;
      stat[R + r] = rsqrtf(q / (float)cH + 1e-5f);
    }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[cH / 32], vb[cH / 32];
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
      va[k] = (float)reinterpret_cast<const half*>(&w)[0];
      vb[k] = (float)reinterpret_cast<const half*>(&w)[1];
    }
    rowStats(r, va);
    rowStats(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[cH + k];
  };
  uint32_t xa[KS][4];
  #pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k), nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k), nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  constexpr int NSTAGES = LF_REG_STAGES ? 1 : 2;
  constexpr size_t STAGE = (size_t)cH * NC * 2;
  auto Ws = [&](int s) { return (half*)(smem + s * STAGE); };
  constexpr int ITER = (cH * (NC / 8) + NTH - 1) / NTH;
  static_assert((cH * (NC / 8)) % NTH == 0, "whole W chunks a thread");
  const int k0 = (int)threadIdx.x / (NC / 8);
  const int c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  const int sw0 = stageSw<NC>(k0, c0_);
  auto stage = [&](int n, int st, auto&& op) {
    half* w = Ws(st) + sw0;
    const half* s = Woutt + ((size_t)n * cH + k0) * NC + c0_;
    #pragma unroll
    for (int it = 0; it < ITER; ++it) {
      op(it, w + it * (NTH / (NC / 8)) * NC, s + (size_t)it * (NTH / (NC / 8)) * NC);
    }
  };
  auto issue = [&](int n, int st) {
    stage(n, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); });
    cpCommit();
  };
#if LF_REG_STAGES
  RegStage<ITER> next;
#endif
  issue(0, 0);

  constexpr int LDO = NC + 8, LPR = 32 / (NC / 4), PER = 16 / LPR;
  static_assert((R * (NC / 4)) % NTH == 0, "whole epilogue items a thread");
  float* Os = (float*)(smem + NSTAGES * STAGE) + warp * 16 * LDO;
  const int q0_ = (lane % (NC / 4)) * 4;
  size_t row_[PER], place_[PER];
  bool valid_[PER], live_[PER];
  #pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int rl = i * LPR + lane / (NC / 4);
    const size_t row = row0 + warp * 16 + rl;
    place_[i] = row; row_[i] = 0;
    valid_[i] = pairOf(row, row_[i]);
    live_[i] = valid_[i] && (!pairMask || pairMask[row_[i]] != 0.f);
  }
  float rowSum[!OUT_NORM ? PER : 1] = {};
  float rowSq[!OUT_NORM ? PER : 1] = {};

  auto decGateU8 = [](uint32_t b) -> float {
    return (b == 255u) ? __int_as_float(0x7fc00000) : ((float)b * (1.0f / 254.0f));
  };

  constexpr int chunks = cZ / NC;
  for (int n = 0; n < chunks; ++n) {
    const int st = LF_REG_STAGES ? 0 : (n & 1);
#if LF_REG_STAGES
    if (n + 1 < chunks) stage(n + 1, 0, [&](int i, half*, const half* src) { next.load(i, src); });
#endif
    const int c = n * NC + q0_;
    uint2 zv[PER];
    uint32_t gv8[PER];
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (live_[i]) {
        zv[i] = *reinterpret_cast<const uint2*>(z + row_[i] * cZ + c);
        gv8[i] = *reinterpret_cast<const uint32_t*>(gateU8 + place_[i] * cZ + c);
      } else if (valid_[i] && !OUT_NORM) {
        zv[i] = *reinterpret_cast<const uint2*>(z + row_[i] * cZ + c);
      }
    }
    const float4 zb = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
#if LF_REG_STAGES
    __syncthreads();
#else
    cpWait<0>();
    __syncthreads();
    if (n + 1 < chunks) issue(n + 1, st ^ 1);
#endif
    const half* w = Ws(st);
    float acc[NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int cur = s & 1, ks = s / N2, n2 = s % N2;
      if (s + 1 < STEPS) {
        const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
        ldsm4t(fb[cur ^ 1], w + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
      }
      mma16816(acc[2 * n2], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
    }
    #pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int oc = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + oc) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + oc) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
      if (!valid_[i]) continue;
      const int rl = i * LPR + lane / (NC / 4);
      if (live_[i]) {
        const float4 o = *reinterpret_cast<const float4*>(Os + rl * LDO + q0_);
        const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].x));
        const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].y));
        const uint32_t gpk = gv8[i];
        const float v0 = z01.x + (o.x + zb.x) * decGateU8(gpk & 0xffu);
        const float v1 = z01.y + (o.y + zb.y) * decGateU8((gpk >> 8) & 0xffu);
        const float v2 = z23.x + (o.z + zb.z) * decGateU8((gpk >> 16) & 0xffu);
        const float v3 = z23.y + (o.w + zb.w) * decGateU8((gpk >> 24) & 0xffu);
        uint2 out2;
        const __half2 h01 = __floats2half2_rn(v0, v1), h23 = __floats2half2_rn(v2, v3);
        out2.x = *reinterpret_cast<const uint32_t*>(&h01);
        out2.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(z + row_[i] * cZ + c) = out2;
        if constexpr (!OUT_NORM) {
          const float2 r01 = __half22float2(h01), r23 = __half22float2(h23);
          rowSum[i] += r01.x + r01.y + r23.x + r23.y;
          rowSq[i] += r01.x * r01.x + r01.y * r01.y + r23.x * r23.x + r23.y * r23.y;
        }
      } else {
        if constexpr (!OUT_NORM) {
          const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].x));
          const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zv[i].y));
          rowSum[i] += z01.x + z01.y + z23.x + z23.y;
          rowSq[i] += z01.x * z01.x + z01.y * z01.y + z23.x * z23.x + z23.y * z23.y;
        }
      }
    }
    __syncwarp();
#if LF_REG_STAGES
    if (n + 1 < chunks) {
      __syncthreads();
      stage(n + 1, 0, [&](int i, half* d, const half*) { next.store(i, d); });
    }
#endif
  }

  if constexpr (!OUT_NORM) {
    if (statsOut) {
      #pragma unroll
      for (int i = 0; i < PER; ++i) {
        float s = rowSum[i], ss = rowSq[i];
        #pragma unroll
        for (int o = (NC / 8); o; o >>= 1) {
          s += __shfl_xor_sync(~0u, s, o);
          ss += __shfl_xor_sync(~0u, ss, o);
        }
        if (valid_[i] && (lane % (NC / 4)) == 0) {
          const float mean = s / (float)cZ;
          const float var = fmaxf(ss / (float)cZ - mean * mean, 0.f);
          statsOut[row_[i]] = make_float2(mean, rsqrtf(var + 1e-5f));
        }
      }
    }
  } else {
    constexpr int Q = cZ / 128;
    static_assert(cZ % 128 == 0, "128 channels per warp step");
    float4 nw[Q], nb[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int c0 = q * 128 + lane * 4;
      nw[q] = nextW ? __ldg(reinterpret_cast<const float4*>(nextW + c0)) : make_float4(1.f, 1.f, 1.f, 1.f);
      nb[q] = nextB ? __ldg(reinterpret_cast<const float4*>(nextB + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int m = 0; m < 16; ++m) {
      const int rl = warp * 16 + m;
      size_t row;
      if (!pairOf(row0 + rl, row)) continue;
      float4 v[Q];
      float sum = 0.f;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        v[q] = quad4(z + row * cZ + c0);
        sum += v[q].x + v[q].y + v[q].z + v[q].w;
      }
      #pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum / (float)cZ;
      float var = 0.f;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float d0 = v[q].x - mean, d1 = v[q].y - mean, d2 = v[q].z - mean, d3 = v[q].w - mean;
        var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      }
      #pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      const float inv = rsqrtf(var / (float)cZ + 1e-5f);
      if (statsOut && lane == 0) statsOut[row] = make_float2(mean, inv);
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const int c0 = q * 128 + lane * 4;
        float4 r;
        r.x = (v[q].x - mean) * inv * nw[q].x + nb[q].x;
        r.y = (v[q].y - mean) * inv * nw[q].y + nb[q].y;
        r.z = (v[q].z - mean) * inv * nw[q].z + nb[q].z;
        r.w = (v[q].w - mean) * inv * nw[q].w + nb[q].w;
        store4(nextNorm + row * cZ + c0, r);
      }
    }
  }
#endif
}
#else
;
#endif

template <int cH, int cZ, int WARPS, int NC, class TN, bool OUT_NORM>
inline bool triOutU8EnsureAttr(bool checkOnly) {
  constexpr size_t smem = triOutSmem<cH, cZ, WARPS, NC, LF_REG_STAGES>();
  if (!fitsSmem(smem)) return false;
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess || curDev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static thread_local std::set<int> attrDevs;
  if (attrDevs.count(curDev)) return true;
  if (checkOnly || capturingNow()) return false;
  smemAttr((triOutU8K<cH, cZ, WARPS, NC, TN, OUT_NORM>), (int)smem);
  attrDevs.insert(curDev);
  return true;
}

template <int cH, int cZ, int WARPS, int NC, class TN, bool OUT_NORM>
inline bool launchTriOutU8(const half* xT, const float* lnOutW, const float* lnOutB,
                           const std::string& wzName, const float* zBias, const uint8_t* gateU8,
                           const float* pairMask, half* z, TN* nextNorm, const float* nextW,
                           const float* nextB, float2* nextStats, size_t rows, size_t ps, unsigned gn, unsigned gnp) {
  constexpr size_t smem = triOutSmem<cH, cZ, WARPS, NC, LF_REG_STAGES>();
  if (!triOutU8EnsureAttr<cH, cZ, WARPS, NC, TN, OUT_NORM>(false)) return false;
  const half* wout = triOutWout(wzName, cZ, cH, NC);
  constexpr int R = 16 * WARPS;
  const unsigned grid = (unsigned)((rows + R - 1) / R);
  triOutU8K<cH, cZ, WARPS, NC, TN, OUT_NORM><<<grid, WARPS * 32, smem, STREAM>>>(
      xT, lnOutW, lnOutB, wout, zBias, gateU8, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
  return true;
}

#if LF_RFD4P_TRIOUT_ZS_SM89
// 48.0 KiB Zs SMEM overlay for OUT_NORM=true (cH=256, cZ=384, WARPS=4, NC=32):
//   Phase 1: Ps + stat + nsc = 39,424 B <= 49,152 B (identical to triOutU8K).
//   Phase 2: 2 x 4,096 B Ws ring (BK=64 x NC=32) at [0..8,192) + ZsLo[64][320] half (80 uint2) at [8,192..49,152).
//            Register-only 4-lane warp-shuffle epilogue (ZERO Os SMEM); n==10,11 buffered in regs z10/z11.
//            Mandatory __syncthreads() after n==11 MMA before writing z10/z11 into dead Ws (ZsHi[64][64] half).
//   Phase 3: reads ZsLo/ZsHi directly (ZERO global z re-read), XOR-swizzled by ((rl & 3) << 1) within 8-uint2 blocks.
inline constexpr size_t TRI_OUT_ZS_SMEM = 49152u;

template <int cH, int cZ, int WARPS, int NC, class TN>
__global__ void __launch_bounds__(WARPS * 32, 2)
triOutU8ZsK(const half* __restrict__ prod, const float* __restrict__ cnScale,
            const float* __restrict__ cnOffset, const half* __restrict__ Woutt,
            const float* __restrict__ zBias, const uint8_t* __restrict__ gateU8,
            const float* __restrict__ pairMask, half* __restrict__ z,
            TN* __restrict__ nextNorm, const float* __restrict__ nextW,
            const float* __restrict__ nextB, float2* __restrict__ statsOut,
            size_t rows, size_t ps, unsigned gn, unsigned gnp)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)zBias; (void)gateU8;
  (void)pairMask; (void)z; (void)nextNorm; (void)nextW; (void)nextB; (void)statsOut;
  (void)rows; (void)ps; (void)gn; (void)gnp;
  return;
#else
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + 8, KS = cH / 16;
  constexpr int BK = 64, KB = cH / BK, KSUB = BK / 16;
  constexpr size_t STAGE_BK = (size_t)BK * NC * 2;  // 4,096 B
  constexpr int ZSLO_U2 = 80, ZSHI_U2 = 16;         // 320 and 64 halves = 640 and 128 B/row
  static_assert(cH == 256 && cZ == 384 && WARPS == 4 && NC == 32, "unsupported Zs tile dims");
  static_assert(2 * STAGE_BK == 8192u && (size_t)R * ZSLO_U2 * 8 == 40960u && 8192u + 40960u == TRI_OUT_ZS_SMEM,
                "Zs SMEM layout must equal 49,152 B");
  extern __shared__ __align__(16) unsigned char smem[];

  // Phase 1: stage xT [cH][ps] -> Ps [cH][LDP], compute center-norm stats, build xa[16][4].
  half* Ps = (half*)smem;
  float* stat = (float*)(Ps + (size_t)cH * LDP);
  float* nsc = stat + 2 * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const GridRow0 g0 = gnp ? gridRow0(row0, gnp) : GridRow0{0, 0};
  auto pairOf = [&](size_t q, size_t& r) -> bool {
    if (q >= rows) return false;
    if (!gnp) { r = q; return true; }
    return gridPair(g0, (unsigned)(q - row0), gn, gnp, r);
  };

  for (int c = (int)threadIdx.x; c < cH; c += NTH) {
    nsc[c] = cnScale ? cnScale[c] : 1.f;
    nsc[cH + c] = cnOffset ? cnOffset[c] : 0.f;
  }
  static_assert((cH * (R / 8)) % NTH == 0, "whole chunks a thread");
  #pragma unroll
  for (int t0_ = 0; t0_ < cH * (R / 8); t0_ += NTH) {
    const int t = t0_ + (int)threadIdx.x;
    const int c = t / (R / 8), r = (t % (R / 8)) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * ps + (row < rows ? row : 0), row < rows);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  auto rowStats = [&](int r, float (&v)[cH / 32]) {
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) s += v[k];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s / (float)cH;
    float q = 0.f;
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const float d = v[k] - mean;
      q += d * d;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) {
      stat[r] = mean;
      stat[R + r] = rsqrtf(q / (float)cH + 1e-5f);
    }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[cH / 32], vb[cH / 32];
    #pragma unroll
    for (int k = 0; k < cH / 32; ++k) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
      va[k] = (float)reinterpret_cast<const half*>(&w)[0];
      vb[k] = (float)reinterpret_cast<const half*>(&w)[1];
    }
    rowStats(r, va);
    rowStats(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[cH + k];
  };
  uint32_t xa[KS][4];
  #pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k), nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k), nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  // Phase 2: 2-stage BK=64 Ws ring + ZsLo overlay + register-only 4-lane epilogue.
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE_BK); };
  uint2* ZsLo = reinterpret_cast<uint2*>(smem + 2 * STAGE_BK);
  constexpr int ITER_BK = (BK * (NC / 8)) / NTH;
  static_assert((BK * (NC / 8)) % NTH == 0 && ITER_BK == 2, "whole BK chunks a thread");
  const int k0 = (int)threadIdx.x / (NC / 8);
  const int c0_ = ((int)threadIdx.x % (NC / 8)) * 8;
  const int sw0 = stageSw<NC>(k0, c0_);
  auto issue = [&](int n, int kb, int st) {
    half* w = Ws(st) + sw0;
    const half* s = Woutt + ((size_t)n * cH + kb * BK + k0) * NC + c0_;
    #pragma unroll
    for (int it = 0; it < ITER_BK; ++it) {
      cpAsync16(w + it * (NTH / (NC / 8)) * NC, s + (size_t)it * (NTH / (NC / 8)) * NC, true);
    }
    cpCommit();
  };
  issue(0, 0, 0);

  // Epilogue ownership: each thread owns one row (myRl) and one uint2 (4 halves) per nt tile.
  const int hiRow = tig >> 1;
  const int myC2 = tig & 1;
  const int myRl = warp * 16 + g + hiRow * 8;
  const int mySw = (myRl & 3) << 1;
  const int l0 = g * 4 + myC2 * 2;
  const int l1 = l0 + 1;
  const size_t myPlace = row0 + myRl;
  size_t myRow = 0;
  const bool myValid = pairOf(myPlace, myRow);
  const bool myLive = myValid && (!pairMask || pairMask[myRow] != 0.f);

  auto decGateU8 = [](uint32_t b) -> float {
    return (b == 255u) ? __int_as_float(0x7fc00000) : ((float)b * (1.0f / 254.0f));
  };

  uint2 z10[NC / 8], z11[NC / 8];
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  constexpr int chunks = cZ / NC;
  constexpr int totalSteps = chunks * KB;
  constexpr int N2 = NC / 16;

  for (int n = 0; n < chunks; ++n) {
    uint2 zv[NC / 8];
    uint32_t gv8[NC / 8];
    float acc[NC / 8][4] = {};

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      if (kb == KB - 1) {
        // Overlap global z and gateU8 loads for this chunk with the last k-block MMA.
        #pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int c = n * NC + nt * 8 + myC2 * 4;
          if (myValid) zv[nt] = *reinterpret_cast<const uint2*>(z + myRow * cZ + c);
          if (myLive) gv8[nt] = *reinterpret_cast<const uint32_t*>(gateU8 + myPlace * cZ + c);
        }
      }
      const int step = n * KB + kb;
      const int st = step & 1;
      cpWait<0>();
      __syncthreads();
      if (step + 1 < totalSteps) {
        const int nNext = (step + 1) / KB;
        const int kbNext = (step + 1) % KB;
        issue(nNext, kbNext, st ^ 1);
      }
      const half* w = Ws(st);
      constexpr int STEPS_KB = KSUB * N2;
      uint32_t fb[2][4];
      ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
      #pragma unroll
      for (int s = 0; s < STEPS_KB; ++s) {
        const int cur = s & 1, ksub = s / N2, n2 = s % N2;
        if (s + 1 < STEPS_KB) {
          const int nk = (s + 1) / N2, nn2 = (s + 1) % N2;
          ldsm4t(fb[cur ^ 1], w + stageSw<NC>(nk * 16 + kl, nn2 * 16 + cl));
        }
        const int ks = kb * KSUB + ksub;
        mma16816(acc[2 * n2], xa[ks], fb[cur][0], fb[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
      }
    }

    // Register-only 4-lane epilogue (unconditional warp shuffles).
    #pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const float a0_lo = __shfl_sync(~0u, acc[nt][0], l0);
      const float a1_lo = __shfl_sync(~0u, acc[nt][1], l0);
      const float a2_lo = __shfl_sync(~0u, acc[nt][2], l0);
      const float a3_lo = __shfl_sync(~0u, acc[nt][3], l0);
      const float a0_hi = __shfl_sync(~0u, acc[nt][0], l1);
      const float a1_hi = __shfl_sync(~0u, acc[nt][1], l1);
      const float a2_hi = __shfl_sync(~0u, acc[nt][2], l1);
      const float a3_hi = __shfl_sync(~0u, acc[nt][3], l1);
      const float o0 = hiRow ? a2_lo : a0_lo;
      const float o1 = hiRow ? a3_lo : a1_lo;
      const float o2 = hiRow ? a2_hi : a0_hi;
      const float o3 = hiRow ? a3_hi : a1_hi;

      if (!myValid) continue;
      const int c = n * NC + nt * 8 + myC2 * 4;
      uint2 out2 = zv[nt];
      if (myLive) {
        const float4 zb = zBias ? __ldg(reinterpret_cast<const float4*>(zBias + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zv[nt].x));
        const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zv[nt].y));
        const uint32_t gpk = gv8[nt];
        const float v0 = z01.x + (o0 + zb.x) * decGateU8(gpk & 0xffu);
        const float v1 = z01.y + (o1 + zb.y) * decGateU8((gpk >> 8) & 0xffu);
        const float v2 = z23.x + (o2 + zb.z) * decGateU8((gpk >> 16) & 0xffu);
        const float v3 = z23.y + (o3 + zb.w) * decGateU8((gpk >> 24) & 0xffu);
        const __half2 h01 = __floats2half2_rn(v0, v1), h23 = __floats2half2_rn(v2, v3);
        out2.x = *reinterpret_cast<const uint32_t*>(&h01);
        out2.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(z + myRow * cZ + c) = out2;
      }
      if (n < 10) {
        const int col4 = n * (NC / 4) + nt * 2 + myC2;
        ZsLo[myRl * ZSLO_U2 + (col4 ^ mySw)] = out2;
      } else if (n == 10) {
        z10[nt] = out2;
      } else {
        z11[nt] = out2;
      }
    }
  }

  // Mandatory barrier before repurposing dead Ws[0..8192) as ZsHi[64][64] half (16 uint2/row).
  __syncthreads();
  uint2* ZsHi = reinterpret_cast<uint2*>(smem);
  if (myValid) {
    #pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int hi10 = nt * 2 + myC2;          // 0..7
      const int hi11 = (NC / 4) + nt * 2 + myC2; // 8..15
      ZsHi[myRl * ZSHI_U2 + (hi10 ^ mySw)] = z10[nt];
      ZsHi[myRl * ZSHI_U2 + (hi11 ^ mySw)] = z11[nt];
    }
  }
  __syncwarp();

  // Phase 3: two-pass LayerNorm directly from ZsLo/ZsHi (ZERO global z re-read).
  constexpr int Q = cZ / 128;
  float4 nw[Q], nb[Q];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int c0 = q * 128 + lane * 4;
    nw[q] = nextW ? __ldg(reinterpret_cast<const float4*>(nextW + c0)) : make_float4(1.f, 1.f, 1.f, 1.f);
    nb[q] = nextB ? __ldg(reinterpret_cast<const float4*>(nextB + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (int m = 0; m < 16; ++m) {
    const int rl = warp * 16 + m;
    size_t row;
    if (!pairOf(row0 + rl, row)) continue;
    const int swM = (rl & 3) << 1;
    float4 v[Q];
    float sum = 0.f;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int col4 = q * 32 + lane;
      const uint2 pk = (col4 < ZSLO_U2)
                           ? ZsLo[rl * ZSLO_U2 + (col4 ^ swM)]
                           : ZsHi[rl * ZSHI_U2 + ((col4 - ZSLO_U2) ^ swM)];
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
      v[q] = make_float4(f01.x, f01.y, f23.x, f23.y);
      sum += v[q].x + v[q].y + v[q].z + v[q].w;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum / (float)cZ;
    float var = 0.f;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float d0 = v[q].x - mean, d1 = v[q].y - mean, d2 = v[q].z - mean, d3 = v[q].w - mean;
      var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    const float inv = rsqrtf(var / (float)cZ + 1e-5f);
    if (statsOut && lane == 0) statsOut[row] = make_float2(mean, inv);
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int c0 = q * 128 + lane * 4;
      float4 r;
      r.x = (v[q].x - mean) * inv * nw[q].x + nb[q].x;
      r.y = (v[q].y - mean) * inv * nw[q].y + nb[q].y;
      r.z = (v[q].z - mean) * inv * nw[q].z + nb[q].z;
      r.w = (v[q].w - mean) * inv * nw[q].w + nb[q].w;
      store4(nextNorm + row * cZ + c0, r);
    }
  }
#endif
}
#else
;
#endif

template <int cH, int cZ, int WARPS, int NC, class TN>
inline bool triOutU8ZsEnsureAttr(bool checkOnly) {
  constexpr size_t smem = TRI_OUT_ZS_SMEM;
  if (!fitsSmem(smem)) return false;
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess || curDev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static thread_local std::set<int> attrDevs;
  if (attrDevs.count(curDev)) return true;
  if (checkOnly || capturingNow()) return false;
  smemAttr((triOutU8ZsK<cH, cZ, WARPS, NC, TN>), (int)smem);
  attrDevs.insert(curDev);
  return true;
}

template <int cH, int cZ, int WARPS, int NC, class TN>
inline bool launchTriOutU8Zs(const half* xT, const float* lnOutW, const float* lnOutB,
                             const std::string& wzName, const float* zBias, const uint8_t* gateU8,
                             const float* pairMask, half* z, TN* nextNorm, const float* nextW,
                             const float* nextB, float2* nextStats, size_t rows, size_t ps, unsigned gn, unsigned gnp) {
  constexpr size_t smem = TRI_OUT_ZS_SMEM;
  if (!triOutU8ZsEnsureAttr<cH, cZ, WARPS, NC, TN>(false)) return false;
  const half* wout = triOutWout(wzName, cZ, cH, NC);
  constexpr int R = 16 * WARPS;
  const unsigned grid = (unsigned)((rows + R - 1) / R);
  triOutU8ZsK<cH, cZ, WARPS, NC, TN><<<grid, WARPS * 32, smem, STREAM>>>(
      xT, lnOutW, lnOutB, wout, zBias, gateU8, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
  return true;
}
#endif

template <class TZ, class TN>
inline bool triOutU8Available(bool nextNorm, bool nextStats, int cZ, int cH) {
  if constexpr (!std::is_same_v<TZ, half>) {
    return false;
  } else {
    if (ccOf() != 89 || cH != 256 || cZ != 384) return false;
    if (!nextNorm && !nextStats) return false;
    const bool cap = capturingNow();
    if (!nextNorm) return triOutU8EnsureAttr<256, 384, 4, 32, half, false>(cap);
#if LF_RFD4P_TRIOUT_ZS_SM89
    return triOutU8ZsEnsureAttr<256, 384, 4, 32, TN>(cap);
#else
    return triOutU8EnsureAttr<256, 384, 4, 32, TN, true>(cap);
#endif
  }
}

template <class TZ, class TN>
inline bool triOutU8(const half* xT, const float* lnOutW, const float* lnOutB,
                     const std::string& wzName, const float* zBias, const uint8_t* gateU8,
                     const float* pairMask, TZ* z, TN* nextNorm, const float* nextW,
                     const float* nextB, float2* nextStats, size_t rows, size_t ps,
                     int cZ, int cH, unsigned gn = 0, unsigned gnp = 0) {
  if constexpr (!std::is_same_v<TZ, half>) {
    return false;
  } else {
    if (ccOf() != 89 || cH != 256 || cZ != 384 || !gateU8 || rows == 0 || ps < rows || (ps & 7) != 0) return false;
    if (nextNorm == nullptr && !nextStats) return false;
    if (nextNorm == nullptr) {
      return launchTriOutU8<256, 384, 4, 32, half, false>(
          xT, lnOutW, lnOutB, wzName, zBias, gateU8, pairMask, z, (half*)nullptr, nullptr, nullptr, nextStats, rows, ps, gn, gnp);
    }
#if LF_RFD4P_TRIOUT_ZS_SM89
    return launchTriOutU8Zs<256, 384, 4, 32, TN>(
        xT, lnOutW, lnOutB, wzName, zBias, gateU8, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
#else
    return launchTriOutU8<256, 384, 4, 32, TN, true>(
        xT, lnOutW, lnOutB, wzName, zBias, gateU8, pairMask, z, nextNorm, nextW, nextB, nextStats, rows, ps, gn, gnp);
#endif
  }
}
#endif

}  // namespace rfd4p

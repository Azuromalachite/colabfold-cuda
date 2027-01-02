// Ampere (sm_80..sm_87) C=128 pairformer cross-module fusion on mma.sync.
//
// Fuses all four HBM-bound C=128 pairformer module boundaries on Ampere GPUs
// (A100, A30, RTX 30xx, A10/A40) using:
//   1. Register-direct 2-shuffle ACC -> LN -> XA handoff (zero Xs SMEM, zero ldsm4(xa), zero pair reload)
//   2. 8x8 2D transposed CTA tiling for GridRow->GridCol and GridCol->Transition (8 DRAM rows vs 64)
//   3. Direct q4Transpose 16B global stores (zero Ys SMEM in GridIn -> 32 KB SMEM, 3 blk/SM on 100 KB)
//   4. Inline bias zero-padding to stride (eliminating both cudaMemsetAsync(bias) calls)
//
// All four kernels preserve exact F32 accumulation, compile with 0 B stack / 0 B spills,
// and leave non-Ampere architectures (sm_75, sm_89, sm_90a, sm_100, sm_120) 100% untouched.
// Compile with -DLF_PAIRFUSE80=0 to restore exact baseline dispatch.
#pragma once
#include "kshard.h"
#include "pairh16_sm86.h"

#ifndef LF_PAIRFUSE80
#define LF_PAIRFUSE80 1
#endif
#ifndef LF_PAIRFUSE80_SM89
#define LF_PAIRFUSE80_SM89 1
#endif
#ifndef LF_PAIRFUSE80_SM12
#define LF_PAIRFUSE80_SM12 1
#endif
// Opt-in pure 16-bit C=128 pairfuse80 V2 (M=128, 256t, 2 CTAs/SM, 0 B spills, bit-exact to M=64).
#ifndef LF_PAIRFUSE80_F16_V2
#define LF_PAIRFUSE80_F16_V2 1
#endif
#ifndef LF_PAIRFUSE80_F16_V2_TOUTTIN
#define LF_PAIRFUSE80_F16_V2_TOUTTIN LF_PAIRFUSE80_F16_V2
#endif
#ifndef LF_PAIRFUSE80_F16_V2_TOUTGIN
#define LF_PAIRFUSE80_F16_V2_TOUTGIN LF_PAIRFUSE80_F16_V2
#endif
#ifndef LF_PAIRFUSE80_F16_V2_GOUTGIN
#define LF_PAIRFUSE80_F16_V2_GOUTGIN LF_PAIRFUSE80_F16_V2
#endif
#ifndef LF_PAIRFUSE80_F16_V2_GOUTTRANS
#define LF_PAIRFUSE80_F16_V2_GOUTTRANS LF_PAIRFUSE80_F16_V2
#endif
// Opt-in single-chunk grid.chain on Ampere when gateBias/outBias are present
// (unlocks toutGin + goutGin fusion on RoseTTAFold-3 N > 724 for both 16-bit and INT8 paths).
#ifndef LF_RF3_PAIRFUSE80
#define LF_RF3_PAIRFUSE80 1
#endif
#ifndef LF_TRIATTN_CROSSQK_S2
#define LF_TRIATTN_CROSSQK_S2 0
#endif
// 16-bit V2 M=128 bridges on Ada sm_89 (toutTin, toutGin, goutTrans; goutGin stays Ampere-only).
#ifndef LF_PAIRFUSE80_F16_V2_SM89
#define LF_PAIRFUSE80_F16_V2_SM89 1
#endif
// LF_GOUTTRANS_H16_SM86: 16-bit sums in goutTrans80V2K (grid column output + pair transition; both the plain form and the
// trans-heads form NH=16, whose own heads product stays f32) on sm_86 only, under
// --approx=2 and transition width I = 512 (the shape measured), where the f16-sum mma runs at twice the f32-sum rate (GeForce
// Ampere; GA100 has no such split). Cards and graph safety: pairfuse80::goutTransH16Wanted, pairtrack.cuh. A bit per product,
// so each can be timed alone (mask 6, both transition products, is the proposed form):
//   1 the grid output (gathered x Wout, K = 128)    2 transition 1 (LN(z) x W1, K = 128, both SwiGLU halves)
//   4 transition 2 (SwiGLU x W2, K = I: one f16 sum over all of K, widened to f32 for the residual add)
// A non-finite 16-bit sum raises fl90's pvOvf flag and the fold runs again on the original kernel (PV_HACC_OFF).
// 0 (default): compiled out, the kernel and its launch unchanged.
#ifndef LF_GOUTTRANS_H16_SM86
#define LF_GOUTTRANS_H16_SM86 0
#endif
// (test only: =1 makes every 16-bit-sum launch report an overflow, to show the rerun takes the original kernel)
#ifndef LF_GOUTTRANS_H16_SM86_FORCE_OVF
#define LF_GOUTTRANS_H16_SM86_FORCE_OVF 0
#endif
#if LF_GOUTTRANS_H16_SM86 < 0 || LF_GOUTTRANS_H16_SM86 > 7
#error "LF_GOUTTRANS_H16_SM86 is a mask of 1 (grid output), 2 (transition 1) and 4 (transition 2)"
#endif
#include "pair_mla.h"

namespace pairfuse80 {

constexpr size_t SMEM_TOUT_TIN   = 19456; // max(128*72*2 + 512, 2*2*128*16*2 + 2*8*72*2) = 19.0 KB
constexpr size_t SMEM_TOUT_GIN   = 32768; // 2 * (128 * 64 * 2) = 32.0 KB
constexpr size_t SMEM_GOUT_GIN   = 32768; // 2 * (128 * 64 * 2) = 32.0 KB
constexpr size_t SMEM_GOUT_TRANS = 40960; // 16 KB Zmid + 2 * 12 KB SwiGLU stages = 40.0 KB

[[maybe_unused]] constexpr size_t SMEM_TOUT_TIN_V2   = 41472; // max(35.0 KB Ps+stat, 2*16 KB WtIn + 8.5 KB Ta/Tb) = 40.5 KB
[[maybe_unused]] constexpr size_t SMEM_TOUT_GIN_V2   = 49152; // max(35.0 KB Ps+stat, 3*16 KB Wq ring) = 48.0 KB
[[maybe_unused]] constexpr size_t SMEM_GOUT_GIN_V2   = 49152; // max(32.0 KB Gs + 16.0 KB Wout0, 3*16 KB WqCol ring) = 48.0 KB
[[maybe_unused]] constexpr size_t SMEM_GOUT_TRANS_V2 = 49152; // max(32.0 KB Gs + 16.0 KB Wout0, 2*24 KB NC=32 stages) = 48.0 KB

__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int sw64(int k, int c) { return k * 64 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ int swW2_128(int k, int c) { return k * 128 + (c ^ ((k & 7) << 3)); }

__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

// -----------------------------------------------------------------------------
// Kernel 1: toutTin80K — TriOut(outgoing) + TriIn(incoming), C=128 PAIR16 BF16
//   19.0 KB SMEM (3 blk/SM on sm_80/sm_86), 4 warps (128t), 0 B spills.
//   In-place t2 reuse: Phase 1 reads t2[row0..row0+63], Phase 2 overwrites the
//   exact same rows by the exact same thread (zero aliasing hazard, zero extra VRAM).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutTin80K(const __nv_bfloat16* __restrict__ prod,
           const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
           const half* __restrict__ Woutt, half* __restrict__ t2, float* __restrict__ pair,
           const float* __restrict__ mask,
           const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
           const half* __restrict__ WtIn,
           __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
           int n, int np, size_t cs, int abLim)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (onAmpere())
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, LDT = R + 8;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;  // 8 KB
  constexpr size_t ST_IN  = (size_t)2 * C * 16 * 2; // 8 KB
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  // STATS8 (W=8, G=4) conflict-free exact center-norm statistics
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto W0In = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_IN); };
  auto W1In = [&](int s) { return W0In(s) + C * 16; };
  auto issueIn = [&](int j, int st) {
    const int k0 = tid >> 1, c0_ = (tid & 1) * 8, sw0 = stageSw<16>(k0, c0_);
    half *w0 = W0In(st) + sw0, *w1 = W1In(st) + sw0;
    const half* base = j < 16 ? WtIn + ((size_t)j * C + k0) * 16 + c0_
                              : WtIn + ((size_t)(16 + 2 * (j - 16)) * C + k0) * 16 + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < 16 ? (size_t)2 * C * C : (size_t)C * 16;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int off = it * 64 * 16;
      cpAsync16(w0 + off, base + off, true);
      cpAsync16(w1 + off, base + off + w1Off, true);
    }
    cpCommit();
  };

  const int steps = abLim + 4;
  auto stepJ = [&](int it) { return it < abLim ? it : 16 + (it - abLim); };

  issueOut(0, 0);
  size_t prIdx[2];
  bool live[2];
  const P16* pr2[2];
  const half* gr2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2 + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueIn(stepJ(0), 0); // nC==3 reads stage 1 [8..16KB) -> stage 0 [0..8KB) is FREE for TriIn!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(inLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(inLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: TriIn Incoming (aIn, bIn, and in-place t2) directly from xa[8][4]
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2 * ST_IN);
  __nv_bfloat16* Tb = Ta + 8 * LDT;
  const float m0 = live[0] ? (mask ? mask[prIdx[0]] : 1.f) : 0.f;
  const float m1 = live[1] ? (mask ? mask[prIdx[1]] : 1.f) : 0.f;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 3, r8 = (tid & 7) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = stepJ(it), st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issueIn(stepJ(it + 1), st ^ 1);
    const half *w0 = W0In(st), *w1 = W1In(st);
    float p[2][4] = {}, q[2][4] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
      mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
    }
    if (j >= 16) {
      const int c0 = 2 * (j - 16) * 16;
      const size_t rA = row0 + lr0, rB = row0 + lr1;
      uint32_t wA[4] = { pack2(p[0][0], p[0][1]), pack2(p[1][0], p[1][1]), pack2(q[0][0], q[0][1]), pack2(q[1][0], q[1][1]) };
      uint32_t wB[4] = { pack2(p[0][2], p[0][3]), pack2(p[1][2], p[1][3]), pack2(q[0][2], q[0][3]), pack2(q[1][2], q[1][3]) };
      q4Transpose(wA, lane); q4Transpose(wB, lane);
      if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
      if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = __float2bfloat16(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = __float2bfloat16(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = __float2bfloat16(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = __float2bfloat16(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (ch0 < 8 && row0 + r8 < cs) {
        const size_t at = (size_t)(j * 8 + ch0) * cs + row0 + r8;
        *reinterpret_cast<uint4*>(aIn + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        *reinterpret_cast<uint4*>(bIn + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
      }
    }
  }
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 2: toutGin80K — TriOut(incoming) + GridRow In (+bias), C=128 PAIR16
//   32.0 KB SMEM (3 blk/SM max on sm_80/sm_86, register-bound), 4 warps (128t), 0 B spills.
//   Supports optional unshifted gateBias qb[0..127] and inline bias zero-padding to stride.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutGin80K(const __nv_bfloat16* __restrict__ prod,
           const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
           const half* __restrict__ Woutt, const half* __restrict__ t2In, float* __restrict__ pair,
           const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
           const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
           half* __restrict__ qkvgOut, half* __restrict__ biasOut,
           int n, int np, size_t cs, int heads, int biasStride)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (onAmpere())
  constexpr int C = 128, NQ = 512, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, NC_G = 64;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;   // 8 KB
  constexpr size_t ST_G   = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = Wq + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut(0, 0);
  size_t prIdx[2];
  const P16* pr2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueG(0, 1); // nC==3 reads [8..16KB) -> stage 1 [16..32KB) is FREE for GridIn chunk 0!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridRow QKVG (8 chunks of 64 cols, q4Transpose 16B/8B stores -> zero Ys SMEM) + inline bias
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), Wb + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = WsG(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](size_t p, float v0, float v1) {
      if (p == SIZE_MAX) return;
      const unsigned pu = (unsigned)p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[nt][0], bacc[nt][1]);
    stB(prIdx[1], bacc[nt][2], bacc[nt][3]);
  }
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 3: goutGin80K — GridRow Out + GridCol In (+bias), 8x8 2D Tile, C=128 PAIR16
//   32.0 KB SMEM (3 blk/SM max on sm_80/sm_86, register-bound), 4 warps (128t), 0 B spills.
//   8x8 2D tiling keeps BOTH pair/gatheredRow[i,j] AND qkvgCol[j,i] inside 8 DRAM rows.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
goutGin80K(const half* __restrict__ gatheredRow, const half* __restrict__ WoutRow, const float* __restrict__ obRow,
           float* __restrict__ pair,
           const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
           const half* __restrict__ WqCol, const half* __restrict__ WbCol, const float* __restrict__ qbCol,
           half* __restrict__ qkvgCol, half* __restrict__ biasCol,
           int n, int heads, int biasStride, bool swapBias)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (onAmpere())
  constexpr int C = 128, NQ = 512, KS = 8, NC_G = 64;
  constexpr size_t ST_G = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 8u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };

  half* Gs = reinterpret_cast<half*>(smem);
  auto Ws = [&](int st) { return reinterpret_cast<half*>(smem + (size_t)st * ST_G); };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w0 = Ws(1); // WoutRow chunk 0 in [16..32KB) while Gs sits in [0..16KB)
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w0 + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + c0, true);
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      unsigned ri, rj;
      const bool ok = ijOf(r, ri, rj);
      cpAsync16(Gs + sw128(r, c0), gatheredRow + (ok ? ((size_t)ri * nu + rj) : 0) * C + c0, ok);
    }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..16KB) is now FREE!

  auto issueOut1 = [&]() {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(0);
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + 64 + c0, true);
    cpCommit();
  };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(st);
    const half* s = WqCol + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut1();

  unsigned pi[2], pj[2];
  bool live[2];
  size_t rowIdx[2], colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    rowIdx[h] = live[h] ? (size_t)pi[h] * nu + pj[h] : 0;
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  uint32_t zNew[2][16];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (hh == 1) {
      cpWait<0>();
      __syncthreads();
      issueG(0, 1); // stage 1 [16..32KB) is FREE while hh==1 reads stage 0 [0..16KB)
    }
    const half* w = Ws(hh ^ 1);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      float4 ob0, ob1;
      if (obRow) {
        ob0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        ob1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + rowIdx[h] * C + colOff);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (obRow) {
            ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
            oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
          }
          P162 b = f2p(v.x + ox, v.y + oy);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][k]));
    float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][k]));
    float d0x = v0.x - mean0, d0y = v0.y - mean0;
    float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC * 4 + s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC * 4 + s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridCol QKVG (written to colIdx = j*n + i inside 8x8 tile) + inline bias
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qbCol + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), WbCol + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = Ws(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = Ws(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      d0[bj] = __float2half(v0 * LOG2E);
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        d1[bj] = __float2half(v1 * LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, bacc[nt][0], bacc[nt][1]);
    stB(1, bacc[nt][2], bacc[nt][3]);
  }
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// Kernel 4: goutTrans80K — GridCol Out + PairTransition (SwiGLU) [+ optional NH=16 single-track
//   pair logits epilogue, @Poko18 #549 LF_TRANS_HEADS], 8x8 2D Tile, C=128 PAIR16
//   40.0 KB SMEM (3 blk/SM on sm_80, 2 on 100 KB), 4 warps (128t), 0 B spills on all 7 arches.
//   Works for both whole-pair AND chunked GridCol [r0Chunk, r0Chunk + rowsChunk), any I % 16 == 0,
//   optional outputProjectionBias, and keeps Zmid in SMEM (exact 2.0x HBM reduction: 1536 -> 768 B/pair).
//   When NH==16, reuses the dead [16..22 KB) weight stage for Wh[128][16] and [0..4.5 KB) Zmid for Os
//   (zero extra SMEM), computing lnHeadsK<128,16> bit-identically off the written pair rows in registers.
// -----------------------------------------------------------------------------
template <int NH = 0>
__global__ void __launch_bounds__(128, 3)
goutTrans80K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
             float* __restrict__ pair,
             const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
             const half* __restrict__ W1t, const half* __restrict__ W2,
             int n, size_t r0Chunk, size_t rowsChunk, int I,
             const float* __restrict__ hScale = nullptr, const float* __restrict__ hOffset = nullptr,
             const half* __restrict__ Wh = nullptr, float* __restrict__ hOut = nullptr)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (onAmpere())
  static_assert(NH == 0 || NH == 16, "goutTrans80K supports NH=0 or NH=16");
  constexpr int C = 128, NC = 16, KS = 8, NT = 16;
  constexpr size_t STAGE = (size_t)3 * C * NC * 2; // 12 KB
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  half* Gs = reinterpret_cast<half*>(smem); // [0..16KB)
  // Wout stages at [16..24KB) and [32..40KB) so nC==3 ([32..40KB)) overlaps Trans stage 0 ([16..28KB))!
  auto WsOut = [&](int st) { return reinterpret_cast<half*>(smem + (st == 0 ? 16384 : 32768)); };
#ifndef LF_SWZ_BANK_FIX2
#define LF_SWZ_BANK_FIX2 0
#endif
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
    half* w = WsOut(st);
    const half* s = Wout + (size_t)k0 * C + nC * 32 + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kk = k0 + it * 32;
#if LF_SWZ_BANK_FIX2
      cpAsync16(w + kk * 32 + (c0 ^ (((kk >> 1) & 3) << 3)), s + (size_t)it * 32 * C, true);
#else
      cpAsync16(w + kk * 32 + (c0 ^ ((kk & 3) << 3)), s + (size_t)it * 32 * C, true);
#endif
    }
    cpCommit();
  };
  auto W1a = [&](int st) { return reinterpret_cast<half*>(smem + 16384 + (size_t)st * STAGE); };
  auto W1b = [&](int st) { return W1a(st) + C * NC; };
  auto W2s = [&](int st) { return W1b(st) + C * NC; };
  auto issueTr = [&](int j, int st) {
    const int k1 = tid >> 1, c1 = (tid & 1) * 8, sw1 = stageSw<16>(k1, c1);
    const int k2 = tid >> 4, c2 = (tid & 15) * 8, sw2 = swW2_128(k2, c2);
    half *a = W1a(st) + sw1, *b = W1b(st) + sw1, *w2 = W2s(st) + sw2;
    const half* s1 = W1t + ((size_t)j * C + k1) * NC + c1;
    const half* s2 = W2 + (size_t)(j * NC + k2) * C + c2;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int off = it * 64 * NC;
      cpAsync16(a + off, s1 + off, true);
      cpAsync16(b + off, s1 + off + (size_t)C * I, true);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) cpAsync16(w2 + it * 8 * C, s2 + it * 8 * C, true);
    cpCommit();
  };

  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
  }
  issueOut(0, 0);
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..16KB) is now FREE for Zmid!

  P16* Zmid = reinterpret_cast<P16*>(smem);
  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t zReg[2][4][4];

#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (live[h]) pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + pIdx[h] * C + nC * 32 + tig * 8);
    if (nC > 0) { cpWait<0>(); __syncthreads(); }
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueTr(0, 0);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
#if LF_SWZ_BANK_FIX2
    ldsm4t(fb[0], w + kl * 32 + (cl ^ (((kl >> 1) & 3) << 3)));
#else
    ldsm4t(fb[0], w + kl * 32 + (cl ^ ((kl & 3) << 3)));
#endif
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
#if LF_SWZ_BANK_FIX2
        ldsm4t(fb[cur ^ 1], w + nk * 32 + (nc ^ (((nk >> 1) & 3) << 3)));
#else
        ldsm4t(fb[cur ^ 1], w + nk * 32 + (nc ^ ((nk & 3) << 3)));
#endif
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) {
      ob0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
      ob1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zReg[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        P162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zReg[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(lnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(lnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: Fused PairTransition SwiGLU (NC=16, 2 stages, exact F32 accum)
  float acc[NT][4] = {};
  const int chunks = I / NC;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issueTr(j + 1, st ^ 1);
    const half *a = W1a(st), *b = W1b(st), *w2 = W2s(st);
    float ha[2][4] = {}, hb[2][4] = {};
    uint32_t fa[2][4], fb[2][4];
    ldsm4t(fa[0], a + stageSw<16>(kl, cl));
    ldsm4t(fb[0], b + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) {
        ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl));
        ldsm4t(fb[cur ^ 1], b + stageSw<16>((ks + 1) * 16 + kl, cl));
      }
      mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
      mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
    auto swg = [&](float u, float v) { return u * sigmH(u) * v; };
    uint32_t hh[4] = {
      pack2(swg(ha[0][0], hb[0][0]), swg(ha[0][1], hb[0][1])),
      pack2(swg(ha[0][2], hb[0][2]), swg(ha[0][3], hb[0][3])),
      pack2(swg(ha[1][0], hb[1][0]), swg(ha[1][1], hb[1][1])),
      pack2(swg(ha[1][2], hb[1][2]), swg(ha[1][3], hb[1][3]))
    };
    uint32_t f2[2][4];
    ldsm4t(f2[0], w2 + swW2_128(kl, cl));
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < NT) ldsm4t(f2[cur ^ 1], w2 + swW2_128(kl, (et + 2) * 8 + cl));
      mma16816(acc[et],     hh, f2[cur][0], f2[cur][1]);
      mma16816(acc[et + 1], hh, f2[cur][2], f2[cur][3]);
    }
  }

  // Epilogue: add Zmid from SMEM (zero HBM pair reload) + q4Transpose 16B coalesced stores
  constexpr int LDH = 24; // 16 + 8 pad: 128 * 24 * 2 = 6,144 B in [16384..22528)
  half* Hs = reinterpret_cast<half*>(smem + 16384);
  if constexpr (NH > 0) {
    __syncthreads();
    for (int t = tid; t < C * (NH / 8); t += 128)
      cpAsync16(Hs + (t / (NH / 8)) * LDH + (t % (NH / 8)) * 8, Wh + (size_t)t * 8, true);
    cpCommit();
  }
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[nC * 4 + s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
        if constexpr (NH > 0) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zReg[h][nC][s] = 0u;
        }
        continue;
      }
      uint4 zm = *reinterpret_cast<const uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase));
      const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
        P162 b = f2p(z.x + __uint_as_float(ov[0][s]), z.y + __uint_as_float(ov[1][s]));
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        if constexpr (NH > 0) zReg[h][nC][s] = o[s];
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + pIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  if constexpr (NH > 0) {
    // Bit-exact lnHeadsK<128, 16> reduction tree (matches lnRowsToShared VEC=4 on 164 KB sm_80 and scalar K=4 on 100 KB sm_86)
    auto lnStats = [&](int h, float& meanOut, float& invOut) {
      if constexpr (LN_VEC16 && 4 >= LN_VEC_MIN_K) {
        auto reduceVec4 = [&](const float (&a)[4], const float (&b)[4]) {
          float sa = (a[0] + a[2]) + (a[1] + a[3]);
          float sb = (b[0] + b[2]) + (b[1] + b[3]);
          sa += __shfl_xor_sync(~0u, sa, 2); sb += __shfl_xor_sync(~0u, sb, 2);
          sa += __shfl_xor_sync(~0u, sa, 1); sb += __shfl_xor_sync(~0u, sb, 1);
          return sa + sb;
        };
        float sa[4], sb[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][0]));
          const float2 f1 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][1]));
          const float2 f2 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][2]));
          const float2 f3 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][3]));
          sa[nC] = ((f0.x + f0.y) + f1.x) + f1.y;
          sb[nC] = ((f2.x + f2.y) + f3.x) + f3.y;
        }
        const float mn = reduceVec4(sa, sb) / 128.f;
        float qa[4], qb[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][0]));
          const float2 f1 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][1]));
          const float2 f2 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][2]));
          const float2 f3 = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][3]));
          const float d0 = f0.x - mn, d1 = f0.y - mn, d2 = f1.x - mn, d3 = f1.y - mn;
          const float d4 = f2.x - mn, d5 = f2.y - mn, d6 = f3.x - mn, d7 = f3.y - mn;
          qa[nC] = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, d0 * d0)));
          qb[nC] = fmaf(d7, d7, fmaf(d6, d6, fmaf(d5, d5, d4 * d4)));
        }
        meanOut = mn;
        invOut = rsqrtf(reduceVec4(qa, qb) / 128.f + 1e-5f);
      } else {
        auto reduceScalar = [&](float (&u)[8]) {
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 2);
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 1);
          float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
          return (v[0] + v[2]) + (v[1] + v[3]);
        };
        float su[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][s]));
            su[2 * s] += f.x; su[2 * s + 1] += f.y;
          }
        }
        const float mn = reduceScalar(su) / 128.f;
        float qu[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = p2f(*reinterpret_cast<const P162*>(&zReg[h][nC][s]));
            const float dx = f.x - mn, dy = f.y - mn;
            qu[2 * s] += dx * dx; qu[2 * s + 1] += dy * dy;
          }
        }
        meanOut = mn;
        invOut = rsqrtf(reduceScalar(qu) / 128.f + 1e-5f);
      }
    };
    float mean0, inv0, mean1, inv1;
    lnStats(0, mean0, inv0);
    lnStats(1, mean1, inv1);
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      uint32_t hA[4], hB[4];
      const int cBase = nC * 32 + tig * 8;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(hScale + cBase + 2 * s));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(hOffset + cBase + 2 * s));
        const float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC][s]));
        const float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC][s]));
        hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
        hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
      }
      q4Transpose(hA, lane); q4Transpose(hB, lane);
      xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
      xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
    }
    cpWait<0>();
    __syncthreads(); // Wh landed in Hs, and Zmid [0..16 KB) is free for Os
    float ho[2][4] = {};
    uint32_t fh[2][4];
    ldsm4t(fh[0], Hs + kl * LDH + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fh[cur ^ 1], Hs + ((ks + 1) * 16 + kl) * LDH + cl);
      mma16816(ho[0], xa[ks], fh[cur][0], fh[cur][1]);
      mma16816(ho[1], xa[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem); // [16 heads][8 j_loc][9 rl_loc] = 4,608 B
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + tig * 2;
      Os[(h0 * 8 + g) * 9 + warp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + g) * 9 + warp * 2]     = ho[nt][1];
      Os[(h0 * 8 + g) * 9 + warp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + g) * 9 + warp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = tid & 7;
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)rl_loc;
    if (rl < rowsChunk) {
      const size_t iGlob = r0Chunk + rl;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + (tid >> 3);
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu)
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 9 + rl_loc];
      }
    }
  }
#endif
}
#else
;
#endif

// -----------------------------------------------------------------------------
// V2 16-bit exact M=128 kernels (256t = 8 warps, 2 CTAs/SM = 16 warps/SM, 0 B spills)
// Halves L2 weight traffic vs M=64, adds 3-stage Wq/WqCol rings, coalesced Gs prologues,
// and 0-Zmid 48 KB NC=32 SwiGLU + bit-exact NH=16 #549 TRANS_HEADS epilogue.
// -----------------------------------------------------------------------------
#if LF_PAIRFUSE80_F16_V2_TOUTTIN
#if LF_TRICONTRACT_H16_SM86
template <bool OSC = false>
#endif
__global__ void __launch_bounds__(256, 2)
toutTin80V2K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const half* __restrict__ Woutt, half* __restrict__ t2, float* __restrict__ pair,
             const float* __restrict__ mask,
             const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
             const half* __restrict__ WtIn,
             __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
             int n, int np, size_t cs, int abLim
#if LF_TRICONTRACT_H16_SM86
             , const float* __restrict__ oscSc = nullptr
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
             , unsigned* __restrict__ ovf = nullptr
#endif
             )
#if LF_OWN(1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_PAIRFUSE80_F16_V2_SM89 && __CUDA_ARCH__ == 890))
  constexpr int C = 128, WARPS = 8, R = 128, NTH = 256, LDP = R + 8, KS = 8, LDT = R + 8;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;    // 8 KB
  constexpr size_t ST_IN  = (size_t)4 * C * 16 * 2; // 16 KB
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t >> 4, r = (t & 15) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
    cpAsync16(w,           s,           true);
    cpAsync16(w + 64 * 32, s + 64 * 32, true);
    cpCommit();
  };
  auto WInSub = [&](int st, int sub, int part) {
    return reinterpret_cast<half*>(smem + (size_t)st * ST_IN) + (sub * 2 + part) * C * 16;
  };
  const int abPairs = (abLim + 1) >> 1;
  const int steps = abPairs + 2;
  auto issueInPair = [&](int it, int st) {
    uint32_t lt;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
    const int k0 = (int)(lt >> 1), c0_ = (int)((lt & 1u) * 8u), sw0 = stageSw<16>(k0, c0_);
    if (it < abPairs) {
      const int j0 = 2 * it, j1 = j0 + 1;
      const half* b0 = WtIn + ((size_t)j0 * C + k0) * 16 + c0_;
      cpAsync16(WInSub(st, 0, 0) + sw0, b0,                    true);
      cpAsync16(WInSub(st, 0, 1) + sw0, b0 + (size_t)2 * C * C, true);
      if (j1 < abLim) {
        const half* b1 = WtIn + ((size_t)j1 * C + k0) * 16 + c0_;
        cpAsync16(WInSub(st, 1, 0) + sw0, b1,                    true);
        cpAsync16(WInSub(st, 1, 1) + sw0, b1 + (size_t)2 * C * C, true);
      }
    } else {
      const int cChunk0 = (it - abPairs) * 4;
      const half* base = WtIn + (size_t)4 * C * C + ((size_t)cChunk0 * C + k0) * 16 + c0_;
      cpAsync16(WInSub(st, 0, 0) + sw0, base,                      true);
      cpAsync16(WInSub(st, 0, 1) + sw0, base + (size_t)C * 16,     true);
      cpAsync16(WInSub(st, 1, 0) + sw0, base + (size_t)2 * C * 16, true);
      cpAsync16(WInSub(st, 1, 1) + sw0, base + (size_t)3 * C * 16, true);
    }
    cpCommit();
  };

  issueOut(0, 0);
  size_t prIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const size_t row = row0 + warp * 16 + g + 8 * h;
        gw[h] = *reinterpret_cast<const uint4*>(t2 + row * C + nC * 32 + tig * 8);
        pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + prIdx[h] * C + nC * 32 + tig * 8);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + prIdx[h] * C + nC * 32 + tig * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Phase 1 only touches [0..16KB) -> Phase 2 stage 1 [16..32KB) is free while LN runs!
  issueInPair(0, 1);

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(inLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(inLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2 * ST_IN);
  __nv_bfloat16* Tb = Ta + 16 * LDT;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const size_t pM0 = pairAt(row0 + lr0), pM1 = pairAt(row0 + lr1);
  const float m0 = pM0 != SIZE_MAX ? (mask ? mask[pM0] : 1.f) : 0.f;
  const float m1 = pM1 != SIZE_MAX ? (mask ? mask[pM1] : 1.f) : 0.f;
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  uint32_t nfAcc = 0u;
#endif
  for (int it = 0; it < steps; ++it) {
    const int st = (it & 1) ^ 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issueInPair(it + 1, st ^ 1);
    if (it < abPairs) {
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        if (2 * it + sub >= abLim) break;
        const half *w0 = WInSub(st, sub, 0), *w1 = WInSub(st, sub, 1);
        float p[2][4] = {}, q[2][4] = {};
        uint32_t f0[4], f1[4];
        ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
          mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
          mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int ch = sub * 8 + nt * 4 + tig;
#if LF_TRICONTRACT_H16_SM86
          if constexpr (OSC) {
            const int chGlob = it * 16 + ch;
            const float sa = __ldg(oscSc + chGlob), sb = __ldg(oscSc + C + chGlob);
            reinterpret_cast<half*>(Ta)[ch * LDT + lr0] = __float2half(p[nt][0] * sigmH(q[nt][0]) * m0 * sa);
            reinterpret_cast<half*>(Tb)[ch * LDT + lr0] = __float2half(p[nt][1] * sigmH(q[nt][1]) * m0 * sb);
            reinterpret_cast<half*>(Ta)[ch * LDT + lr1] = __float2half(p[nt][2] * sigmH(q[nt][2]) * m1 * sa);
            reinterpret_cast<half*>(Tb)[ch * LDT + lr1] = __float2half(p[nt][3] * sigmH(q[nt][3]) * m1 * sb);
          } else {
#endif
            Ta[ch * LDT + lr0] = __float2bfloat16(p[nt][0] * sigmH(q[nt][0]) * m0);
            Tb[ch * LDT + lr0] = __float2bfloat16(p[nt][1] * sigmH(q[nt][1]) * m0);
            Ta[ch * LDT + lr1] = __float2bfloat16(p[nt][2] * sigmH(q[nt][2]) * m1);
            Tb[ch * LDT + lr1] = __float2bfloat16(p[nt][3] * sigmH(q[nt][3]) * m1);
#if LF_TRICONTRACT_H16_SM86
          }
#endif
        }
      }
      __syncthreads();
      uint32_t stTid;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(stTid));
      const int ch0 = (int)(stTid >> 4), r8 = (int)((stTid & 15u) * 8u);
      const int chGlob = it * 16 + ch0;
      if (chGlob < abLim * 8 && row0 + r8 < cs) {
        const size_t at = (size_t)chGlob * cs + row0 + r8;
        const uint4 va = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        const uint4 vb = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
        // Keep 128-bit coalesced STG.E.128 (reading .x/.y/.z/.w after operator= scalarizes under -O1).
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(aIn + at), "r"(va.x), "r"(va.y), "r"(va.z), "r"(va.w) : "memory");
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(bIn + at), "r"(vb.x), "r"(vb.y), "r"(vb.z), "r"(vb.w) : "memory");
        // Branchless per-bf16-lane exp==0xff check (zero carry across halves since bit 15 of masked word is 0).
        auto badP = [](uint32_t u) { return ((u & 0x7f807f80u) + 0x00800080u) & 0x80008000u; };
        nfAcc |= badP(va.x) | badP(va.y) | badP(va.z) | badP(va.w) |
                 badP(vb.x) | badP(vb.y) | badP(vb.z) | badP(vb.w);
#else
        *reinterpret_cast<uint4*>(aIn + at) = va;
        *reinterpret_cast<uint4*>(bIn + at) = vb;
#endif
      }
    } else {
      const int tPair = it - abPairs;
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const half *w0 = WInSub(st, sub, 0), *w1 = WInSub(st, sub, 1);
        float p[2][4] = {}, q[2][4] = {};
        uint32_t f0[4], f1[4];
        ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
          mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
          mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
        }
        const int c0 = (tPair * 2 + sub) * 32;
        const size_t rA = row0 + lr0, rB = row0 + lr1;
        uint32_t wA[4] = { pack2(p[0][0], p[0][1]), pack2(p[1][0], p[1][1]), pack2(q[0][0], q[0][1]), pack2(q[1][0], q[1][1]) };
        uint32_t wB[4] = { pack2(p[0][2], p[0][3]), pack2(p[1][2], p[1][3]), pack2(q[0][2], q[0][3]), pack2(q[1][2], q[1][3]) };
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  if (ovf && nfAcc) atomicExch(ovf, 1u);
#endif
#endif
}
#else
;
#endif
#endif

#if LF_PAIRFUSE80_F16_V2_TOUTGIN
__global__ void __launch_bounds__(256, 2)
toutGin80V2K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const half* __restrict__ Woutt, const half* __restrict__ t2In, float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
             half* __restrict__ qkvgOut, half* __restrict__ biasOut,
#if LF_TRIATTN_CROSSQK_S2
             int n, int np, size_t cs, int heads, int biasStride, int nqG = 512)
#else
             int n, int np, size_t cs, int heads, int biasStride)
#endif
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_PAIRFUSE80_F16_V2_SM89 && __CUDA_ARCH__ == 890))
#if LF_TRIATTN_CROSSQK_S2
  constexpr int C = 128, WARPS = 8, R = 128, NTH = 256, LDP = R + 8, KS = 8, NC_G = 64;
  const int NQ = nqG, nChunks = nqG >> 6, gateJ = nChunks - 2;
#else
  constexpr int C = 128, NQ = 512, WARPS = 8, R = 128, NTH = 256, LDP = R + 8, KS = 8, NC_G = 64;
#endif
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;   // 8 KB
  constexpr size_t ST_G   = (size_t)C * NC_G * 2; // 16 KB (3 stages = 48 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t >> 4, r = (t & 15) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
    cpAsync16(w,           s,           true);
    cpAsync16(w + 64 * 32, s + 64 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = Wq + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * NQ, true);
    cpCommit();
  };
  issueOut(0, 0);
  size_t prIdx[2];
  const P16* pr2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Phase 1 only touches [0..16KB) -> stages 1 [16..32KB) and 2 [32..48KB) are free for Wq j=0,1!
  issueG(0, 1);
  issueG(1, 2);

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

#if LF_TRIATTN_CROSSQK_S2
  for (int j = 0; j < nChunks; ++j) {
    const int st = (j + 1) % 3;
    float2 qbv[8];
    if (qb && j >= gateJ) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - gateJ) * 64 + nt * 8 + tig * 2));
    }
    if (j + 1 < nChunks) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (j + 2 < nChunks) issueG(j + 2, (j + 3) % 3);
    else if (j == gateJ) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(gateJ % 3);
#else
  for (int j = 0; j < 8; ++j) {
    const int st = (j + 1) % 3;
    float2 qbv[8];
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    if (j < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (j + 2 < 8) issueG(j + 2, (j + 3) % 3);
    else if (j == 6) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(0);
#endif
      cpAsync16(Wbs + stageSw<16>(kb0, cb0), Wb + (size_t)kb0 * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#if LF_TRIATTN_CROSSQK_S2
    if (qb && j >= gateJ) {
#else
    if (qb && j >= 6) {
#endif
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
#if LF_TRIATTN_CROSSQK_S2
  cpWait<0>();
  __syncthreads();
  const half* Wbs = WsG(gateJ % 3);
#else
  cpWait<0>();
  __syncthreads();
  const half* Wbs = WsG(0);
#endif
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](size_t p, float v0, float v1) {
      if (p == SIZE_MAX) return;
      const unsigned pu = (unsigned)p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[nt][0], bacc[nt][1]);
    stB(prIdx[1], bacc[nt][2], bacc[nt][3]);
  }
#endif
}
#else
;
#endif
#endif

#if LF_PAIRFUSE80_F16_V2_GOUTGIN
__global__ void __launch_bounds__(256, 2)
goutGin80V2K(const half* __restrict__ gatheredRow, const half* __restrict__ WoutRow, const float* __restrict__ obRow,
             float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const half* __restrict__ WqCol, const half* __restrict__ WbCol, const float* __restrict__ qbCol,
             half* __restrict__ qkvgCol, half* __restrict__ biasCol,
#if LF_TRIATTN_CROSSQK_S2
             int n, int heads, int biasStride, bool swapBias, int nqG = 512)
#else
             int n, int heads, int biasStride, bool swapBias)
#endif
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
#if LF_TRIATTN_CROSSQK_S2
  constexpr int C = 128, KS = 8, NC_G = 64;
  const int NQ = nqG, nChunks = nqG >> 6, gateJ = nChunks - 2;
#else
  constexpr int C = 128, NQ = 512, KS = 8, NC_G = 64;
#endif
  constexpr size_t ST_G = (size_t)C * NC_G * 2; // 16 KB
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;
  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 16u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };
  half* Gs = reinterpret_cast<half*>(smem); // [0..32KB)
  auto Ws = [&](int st) { return reinterpret_cast<half*>(smem + (size_t)st * ST_G); }; // 0:[0..16), 1:[16..32), 2:[32..48)
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w0 = Ws(2);
#pragma unroll
    for (int it = 0; it < 4; ++it)
      cpAsync16(w0 + sw64(k0 + it * 32, c0), WoutRow + (size_t)(k0 + it * 32) * C + c0, true);
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 16;
      unsigned ri, rj;
      const bool ok = ijOf(r, ri, rj);
      cpAsync16(Gs + sw128(r, c0), gatheredRow + (ok ? ((size_t)ri * nu + rj) : 0) * C + c0, ok);
    }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // [0..32KB) is now FREE!

  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(st);
    const half* s = WqCol + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * NQ, true);
    cpCommit();
  };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(0);
#pragma unroll
    for (int it = 0; it < 4; ++it)
      cpAsync16(w + sw64(k0 + it * 32, c0), WoutRow + (size_t)(k0 + it * 32) * C + 64 + c0, true);
    cpCommit();
  }

  unsigned pi[2], pj[2];
  bool live[2];
  size_t rowIdx[2], colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    rowIdx[h] = live[h] ? (size_t)pi[h] * nu + pj[h] : 0;
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  uint32_t zNew[2][16];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (hh == 1) {
      cpWait<0>();
      __syncthreads();
      issueG(0, 1);
    }
    const half* w = (hh == 0) ? Ws(2) : Ws(0);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      float4 ob0, ob1;
      if (obRow) {
        ob0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        ob1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + rowIdx[h] * C + colOff);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (obRow) {
            ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
            oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
          }
          P162 b = f2p(v.x + ox, v.y + oy);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][k]));
    float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][k]));
    float d0x = v0.x - mean0, d0y = v0.y - mean0;
    float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zNew[0][nC * 4 + s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zNew[1][nC * 4 + s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  issueG(1, 2);
#if LF_TRIATTN_CROSSQK_S2
  for (int j = 0; j < nChunks; ++j) {
    const int st = (j + 1) % 3;
    float2 qbv[8];
    if (qbCol && j >= gateJ) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qbCol + (j - gateJ) * 64 + nt * 8 + tig * 2));
    }
    if (j + 1 < nChunks) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (j + 2 < nChunks) issueG(j + 2, (j + 3) % 3);
    else if (j == gateJ) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(gateJ % 3);
#else
  for (int j = 0; j < 8; ++j) {
    const int st = (j + 1) % 3;
    float2 qbv[8];
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qbCol + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    if (j < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (j + 2 < 8) issueG(j + 2, (j + 3) % 3);
    else if (j == 6) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(0);
#endif
      cpAsync16(Wbs + stageSw<16>(kb0, cb0), WbCol + (size_t)kb0 * 16 + cb0, true);
      cpCommit();
    }
    const half* w = Ws(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#if LF_TRIATTN_CROSSQK_S2
    if (qbCol && j >= gateJ) {
#else
    if (qbCol && j >= 6) {
#endif
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
#if LF_TRIATTN_CROSSQK_S2
  cpWait<0>();
  __syncthreads();
  const half* Wbs = Ws(gateJ % 3);
#else
  cpWait<0>();
  __syncthreads();
  const half* Wbs = Ws(0);
#endif
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      d0[bj] = __float2half(v0 * LOG2E);
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        d1[bj] = __float2half(v1 * LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, bacc[nt][0], bacc[nt][1]);
    stB(1, bacc[nt][2], bacc[nt][3]);
  }
#endif
}
#else
;
#endif
#endif

#if LF_PAIRFUSE80_F16_V2_GOUTTRANS
#if LF_GOUTTRANS_H16_SM86
// the m16n8k16 product with 16-bit sums: d[0] holds row g's two columns, d[1] row g + 8's, as half2
__device__ __forceinline__ void gtMmaH(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a 16-bit tile into the f32 layout (c[0], c[1] row g; c[2], c[3] row g + 8), and whether any value is not finite
__device__ __forceinline__ int gtToF32(const uint32_t* h, float* c) {
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
  c[0] = lo.x; c[1] = lo.y; c[2] = hi.x; c[3] = hi.y;
  return ((h[0] & 0x7C00u) == 0x7C00u) | ((h[0] & 0x7C000000u) == 0x7C000000u) |
         ((h[1] & 0x7C00u) == 0x7C00u) | ((h[1] & 0x7C000000u) == 0x7C000000u);
}
template <int NH = 0, int H16 = 0>
#else
template <int NH = 0>
#endif
__global__ void __launch_bounds__(256, 2)
goutTrans80V2K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
               float* __restrict__ pair,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               const half* __restrict__ W1t, const half* __restrict__ W2,
               int n, size_t r0Chunk, size_t rowsChunk, int I,
               const float* __restrict__ hScale = nullptr, const float* __restrict__ hOffset = nullptr,
#if LF_GOUTTRANS_H16_SM86
               const half* __restrict__ Wh = nullptr, float* __restrict__ hOut = nullptr,
               unsigned* __restrict__ h16Ovf = nullptr)
#else
               const half* __restrict__ Wh = nullptr, float* __restrict__ hOut = nullptr)
#endif
#if LF_OWN(1)
{
#if !LF_GOUTTRANS_H16_SM86
  constexpr int H16 = 0;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_PAIRFUSE80_F16_V2_SM89 && __CUDA_ARCH__ == 890))
  static_assert(NH == 0 || NH == 16, "goutTrans80V2K supports NH=0 or NH=16");
  [[maybe_unused]] int h16Bad = 0;      // (a non-finite 16-bit sum in this thread)
  constexpr int C = 128, NC16 = 16, KS = 8, NT = 16;
  constexpr size_t STAGE = (size_t)6 * C * NC16 * 2; // 24 KB (2 stages = 48 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 16 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  half* Gs = reinterpret_cast<half*>(smem);
  half* Wout0 = reinterpret_cast<half*>(smem + 32768u);
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    const half* s = Wout + (size_t)k0 * C + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(Wout0 + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * C, true);
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 16;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads();

  half* Wout1 = reinterpret_cast<half*>(smem);
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    const half* s = Wout + (size_t)k0 * C + 64 + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(Wout1 + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * C, true);
    cpCommit();
  }

  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const half* s1Cur = W1t + ((size_t)(tid >> 1)) * NC16 + (tid & 1) * 8;
  const half* s2Cur = W2 + (size_t)(tid >> 4) * C + (tid & 15) * 8;
  auto issueTr32 = [&](int st) {
    uint32_t lt;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
    const uint32_t sw1_b = (uint32_t)(stageSw<16>((int)(lt >> 1), (int)((lt & 1u) * 8u)) * 2);
    const uint32_t sw2_b = (uint32_t)(swW2_128((int)(lt >> 4), (int)((lt & 15u) * 8u)) * 2);
    const uint32_t base = sb + (uint32_t)st * (uint32_t)STAGE;
    const uint32_t w1bOff = (uint32_t)C * (uint32_t)I;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + sw1_b),          "l"(s1Cur)                    : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + 4096u + sw1_b),  "l"(s1Cur + w1bOff)           : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + 8192u + sw1_b),  "l"(s1Cur + C * NC16)         : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + 12288u + sw1_b), "l"(s1Cur + C * NC16 + w1bOff): "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + 16384u + sw2_b), "l"(s2Cur)                    : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;\n" :: "r"(base + 20480u + sw2_b), "l"(s2Cur + NC16 * C)         : "memory");
    cpCommit();
    s1Cur += 2 * C * NC16;
    s2Cur += 2 * NC16 * C;
  };

  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t zReg[2][16];

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const P16* pr = reinterpret_cast<const P16*>(pair) + pIdx[h] * C + hh * 64 + tig * 8;
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    if (hh == 1) {
      cpWait<0>();
      __syncthreads();
      issueTr32(1);
    }
    const half* w = (hh == 0) ? Wout0 : Wout1;
    float acc1[8][4] = {};
#if LF_GOUTTRANS_H16_SM86
    [[maybe_unused]] uint32_t acc1h[8][2] = {};      // (H16 & 1: the grid output's sums in f16, K = 128)
#endif
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
#if LF_GOUTTRANS_H16_SM86
        if constexpr ((H16 & 1) != 0) {
          gtMmaH(acc1h[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
          gtMmaH(acc1h[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
          continue;
        }
#endif
        mma16816(acc1[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc1[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#if LF_GOUTTRANS_H16_SM86
    if constexpr ((H16 & 1) != 0) {
#pragma unroll
      for (int t = 0; t < 8; ++t) h16Bad |= gtToF32(acc1h[t], acc1[t]);
    }
#endif
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      float4 ob0, ob1;
      if (ob) {
        ob0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
        ob1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc1[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zReg[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = {pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (ob) {
            ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
            oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
          }
          P162 b = f2p(v.x + ox, v.y + oy);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
          zReg[h][(hh * 2 + h4) * 4 + s] = o[s];
          float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + pIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][k]));
    float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][k]));
    float d0x = v0.x - mean0, d0y = v0.y - mean0;
    float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(lnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(lnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const P162*>(&zReg[0][nC * 4 + s]));
      float2 v1 = p2f(*reinterpret_cast<const P162*>(&zReg[1][nC * 4 + s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  const int mChunks = I >> 5;
  const uint32_t sw1a_ld = (uint32_t)(stageSw<16>(kl, cl) * 2);
  float acc[NT][4] = {};
#if LF_GOUTTRANS_H16_SM86
  // (H16 & 4: transition 2's whole sum, K = I, in f16; widened into acc after the last chunk. A per-chunk flush into
  //  acc kept both live and spilled 184 bytes a thread at 128 registers)
  [[maybe_unused]] uint32_t acch[NT][2] = {};
#endif
  for (int mc = 0; mc < mChunks; ++mc) {
    const int st = (mc & 1) ^ 1;
    cpWait<0>();
    __syncthreads();
    if (mc + 1 < mChunks) issueTr32(st ^ 1);
    const uint32_t stBase = sb + (uint32_t)st * (uint32_t)STAGE;
    auto swg = [&](float u, float v) { return u * sigmH(u) * v; };
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const uint32_t aBase = stBase + (uint32_t)(sub * 8192);
      const uint32_t bBase = aBase + 4096u;
      float ha[2][4] = {}, hb[2][4] = {};
#if LF_GOUTTRANS_H16_SM86
      [[maybe_unused]] uint32_t hah[2][2] = {}, hbh[2][2] = {};      // (H16 & 2: transition 1's sums in f16, K = 128)
#endif
      uint32_t f[2][4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(f[0][0]), "=r"(f[0][1]), "=r"(f[0][2]), "=r"(f[0][3]) : "r"(aBase + sw1a_ld) : "memory");
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        const uint32_t nxt = (ks + 1 < KS) ? (aBase + (uint32_t)((ks + 1) * 512) + sw1a_ld) : (bBase + sw1a_ld);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(f[cur ^ 1][0]), "=r"(f[cur ^ 1][1]), "=r"(f[cur ^ 1][2]), "=r"(f[cur ^ 1][3]) : "r"(nxt) : "memory");
#if LF_GOUTTRANS_H16_SM86
        if constexpr ((H16 & 2) != 0) {
          gtMmaH(hah[0], xa[ks], f[cur][0], f[cur][1]);
          gtMmaH(hah[1], xa[ks], f[cur][2], f[cur][3]);
          continue;
        }
#endif
        mma16816(ha[0], xa[ks], f[cur][0], f[cur][1]);
        mma16816(ha[1], xa[ks], f[cur][2], f[cur][3]);
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) {
          const uint32_t nxt = bBase + (uint32_t)((ks + 1) * 512) + sw1a_ld;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(f[cur ^ 1][0]), "=r"(f[cur ^ 1][1]), "=r"(f[cur ^ 1][2]), "=r"(f[cur ^ 1][3]) : "r"(nxt) : "memory");
        }
#if LF_GOUTTRANS_H16_SM86
        if constexpr ((H16 & 2) != 0) {
          gtMmaH(hbh[0], xa[ks], f[cur][0], f[cur][1]);
          gtMmaH(hbh[1], xa[ks], f[cur][2], f[cur][3]);
          continue;
        }
#endif
        mma16816(hb[0], xa[ks], f[cur][0], f[cur][1]);
        mma16816(hb[1], xa[ks], f[cur][2], f[cur][3]);
      }
#if LF_GOUTTRANS_H16_SM86
      if constexpr ((H16 & 2) != 0) {
        h16Bad |= gtToF32(hah[0], ha[0]) | gtToF32(hah[1], ha[1]) | gtToF32(hbh[0], hb[0]) | gtToF32(hbh[1], hb[1]);
      }
#endif
      uint32_t hh[4] = {
        pack2(swg(ha[0][0], hb[0][0]), swg(ha[0][1], hb[0][1])),
        pack2(swg(ha[0][2], hb[0][2]), swg(ha[0][3], hb[0][3])),
        pack2(swg(ha[1][0], hb[1][0]), swg(ha[1][1], hb[1][1])),
        pack2(swg(ha[1][2], hb[1][2]), swg(ha[1][3], hb[1][3]))
      };
      uint32_t w2Base = stBase + 16384u + (uint32_t)(sub * 4096);
      uint32_t klW2 = (uint32_t)kl;
      asm volatile("" : "+r"(w2Base), "+r"(klW2));
      const uint32_t klRowOff = klW2 * 256u;
      const uint32_t swMask = (klW2 & 7u) << 4;
      const uint32_t clB = (uint32_t)(cl << 1);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(f[0][0]), "=r"(f[0][1]), "=r"(f[0][2]), "=r"(f[0][3])
                   : "r"(w2Base + klRowOff + (clB ^ swMask)) : "memory");
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) {
          const uint32_t offN = klRowOff + (((uint32_t)((et + 2) << 4) + clB) ^ swMask);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(f[cur ^ 1][0]), "=r"(f[cur ^ 1][1]), "=r"(f[cur ^ 1][2]), "=r"(f[cur ^ 1][3])
                       : "r"(w2Base + offN) : "memory");
        }
#if LF_GOUTTRANS_H16_SM86
        if constexpr ((H16 & 4) != 0) {
          gtMmaH(acch[et],     hh, f[cur][0], f[cur][1]);
          gtMmaH(acch[et + 1], hh, f[cur][2], f[cur][3]);
          continue;
        }
#endif
        mma16816(acc[et],     hh, f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], hh, f[cur][2], f[cur][3]);
      }
    }
  }
#if LF_GOUTTRANS_H16_SM86
  if constexpr ((H16 & 4) != 0) {
#pragma unroll
    for (int et = 0; et < NT; ++et) h16Bad |= gtToF32(acch[et], acc[et]);
  }
#endif

  int eTid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(eTid));
  const int eWarp = eTid >> 5, eLane = eTid & 31, eG = eLane >> 2, eTig = eLane & 3;
  size_t eg0, eg1, epIdx[2];
  bool eLive[2];
  eLive[0] = idxOf(eWarp * 16 + eG, eg0, epIdx[0]);
  eLive[1] = idxOf(eWarp * 16 + eG + 8, eg1, epIdx[1]);

  constexpr int LDH = 24;
  half* Hs = reinterpret_cast<half*>(smem + 16384u);
  if constexpr (NH > 0) {
    __syncthreads();
    if (eTid < C * (NH / 8))
      cpAsync16(Hs + (eTid / (NH / 8)) * LDH + (eTid % (NH / 8)) * 8, Wh + (size_t)eTid * 8, true);
    cpCommit();
  }
  uint32_t zOut[2][4][4];
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + eTig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[nC * 4 + s][2 * h + e]);
        q4Transpose(ov[e], eLane);
      }
      if (!eLive[h]) {
        if constexpr (NH > 0) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zOut[h][nC][s] = 0u;
        }
        continue;
      }
      uint4 zm = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + epIdx[h] * C + cBase);
      const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
        P162 b = f2p(z.x + __uint_as_float(ov[0][s]), z.y + __uint_as_float(ov[1][s]));
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        if constexpr (NH > 0) zOut[h][nC][s] = o[s];
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + epIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  if constexpr (NH > 0) {
    auto lnStats = [&](int h, float& meanOut, float& invOut) {
      if constexpr (LN_VEC16 && 4 >= LN_VEC_MIN_K) {
        auto reduceVec4 = [&](const float (&a)[4], const float (&b)[4]) {
          float sa = (a[0] + a[2]) + (a[1] + a[3]);
          float sb_ = (b[0] + b[2]) + (b[1] + b[3]);
          sa += __shfl_xor_sync(~0u, sa, 2); sb_ += __shfl_xor_sync(~0u, sb_, 2);
          sa += __shfl_xor_sync(~0u, sa, 1); sb_ += __shfl_xor_sync(~0u, sb_, 1);
          return sa + sb_;
        };
        float sa[4], sb_[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][0]));
          const float2 f1 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][1]));
          const float2 f2 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][2]));
          const float2 f3 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][3]));
          sa[nC] = ((f0.x + f0.y) + f1.x) + f1.y;
          sb_[nC] = ((f2.x + f2.y) + f3.x) + f3.y;
        }
        const float mn = reduceVec4(sa, sb_) / 128.f;
        float qa[4], qb_[4];
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
          const float2 f0 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][0]));
          const float2 f1 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][1]));
          const float2 f2 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][2]));
          const float2 f3 = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][3]));
          const float d0 = f0.x - mn, d1 = f0.y - mn, d2 = f1.x - mn, d3 = f1.y - mn;
          const float d4 = f2.x - mn, d5 = f2.y - mn, d6 = f3.x - mn, d7 = f3.y - mn;
          qa[nC]  = fmaf(d3, d3, fmaf(d2, d2, fmaf(d1, d1, d0 * d0)));
          qb_[nC] = fmaf(d7, d7, fmaf(d6, d6, fmaf(d5, d5, d4 * d4)));
        }
        meanOut = mn;
        invOut = rsqrtf(reduceVec4(qa, qb_) / 128.f + 1e-5f);
      } else {
        auto reduceScalar = [&](float (&u)[8]) {
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 2);
#pragma unroll
          for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 1);
          float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
          return (v[0] + v[2]) + (v[1] + v[3]);
        };
        float su[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][s]));
            su[2 * s] += f.x; su[2 * s + 1] += f.y;
          }
        }
        const float mn = reduceScalar(su) / 128.f;
        float qu[8] = {};
#pragma unroll
        for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float2 f = p2f(*reinterpret_cast<const P162*>(&zOut[h][nC][s]));
            const float dx = f.x - mn, dy = f.y - mn;
            qu[2 * s] += dx * dx; qu[2 * s + 1] += dy * dy;
          }
        }
        meanOut = mn;
        invOut = rsqrtf(reduceScalar(qu) / 128.f + 1e-5f);
      }
    };
    float mean0, inv0, mean1, inv1;
    lnStats(0, mean0, inv0);
    lnStats(1, mean1, inv1);
    uint32_t xh[KS][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      uint32_t hA[4], hB[4];
      const int cBase = nC * 32 + eTig * 8;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(hScale + cBase + 2 * s));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(hOffset + cBase + 2 * s));
        const float2 v0 = p2f(*reinterpret_cast<const P162*>(&zOut[0][nC][s]));
        const float2 v1 = p2f(*reinterpret_cast<const P162*>(&zOut[1][nC][s]));
        hA[s] = eLive[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
        hB[s] = eLive[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
      }
      q4Transpose(hA, eLane); q4Transpose(hB, eLane);
      xh[2 * nC][0] = hA[0];     xh[2 * nC][1] = hB[0];     xh[2 * nC][2] = hA[1];     xh[2 * nC][3] = hB[1];
      xh[2 * nC + 1][0] = hA[2]; xh[2 * nC + 1][1] = hB[2]; xh[2 * nC + 1][2] = hA[3]; xh[2 * nC + 1][3] = hB[3];
    }
    cpWait<0>();
    __syncthreads();
    const int ekl = ((eLane >> 3) & 1) * 8 + (eLane & 7), ecl = (eLane >> 4) * 8;
    float ho[2][4] = {};
    uint32_t fh[2][4];
    ldsm4t(fh[0], Hs + ekl * LDH + ecl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fh[cur ^ 1], Hs + ((ks + 1) * 16 + ekl) * LDH + ecl);
      mma16816(ho[0], xh[ks], fh[cur][0], fh[cur][1]);
      mma16816(ho[1], xh[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + eTig * 2;
      Os[(h0 * 8 + eG) * 17 + eWarp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + eG) * 17 + eWarp * 2]     = ho[nt][1];
      Os[(h0 * 8 + eG) * 17 + eWarp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + eG) * 17 + eWarp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = eTid & 15;
    const size_t rl = (size_t)blockIdx.y * 16 + (unsigned)rl_loc;
    if (rl < rowsChunk) {
      const size_t iGlob = r0Chunk + rl;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + (eTid >> 4);
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu)
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 17 + rl_loc];
      }
    }
  }
#if LF_GOUTTRANS_H16_SM86
  if constexpr (H16 != 0) {
#if LF_GOUTTRANS_H16_SM86_FORCE_OVF
    h16Bad = 1;
#endif
    if (__any_sync(~0u, h16Bad) && (threadIdx.x & 31) == 0 && h16Ovf) atomicExch(h16Ovf, 1u);
  }
#endif
#endif
}
#else
;
#endif
#endif

// -----------------------------------------------------------------------------
// Host handoff states and launch wrappers
// -----------------------------------------------------------------------------
}  // namespace pairfuse80
#include "pairfuse80_i8.cuh"
#include "pf_i8_res.cuh"
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
#include "pairh16_sm86_host.cuh"
#endif
namespace pairfuse80 {
struct FuseTinState {
  bool want = false, done = false;
  const float* mask = nullptr;
  const float* inLnScale = nullptr;
  const float* inLnOffset = nullptr;
  const half* WtIn = nullptr;
  __nv_bfloat16* a = nullptr;
  __nv_bfloat16* b = nullptr;
  half* t2 = nullptr;
  int n = 0, np = 0, abLim = 16;
  size_t cs = 0;
#if LF_TRICONTRACT_H16_SM86
  const float* inOscSc = nullptr;
  bool oscDone = false;
#endif
#if LF_PAIRH16_SM86
  const half* WpIn = nullptr;
  const half* WgateIn = nullptr;
  const half* WgIn = nullptr;
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  bool abChecked = false;
#endif
};
struct FuseGinState {
  bool want = false, done = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* Wq = nullptr;
  const half* Wb = nullptr;
  const float* qb = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
#if LF_PAIR_MLA
  bool mla = false;
#endif
#if LF_TRIATTN_CROSSQK_S2
  bool crossQkPacked = false;
  bool (*crossQkPrepTout)(const __nv_bfloat16*, const float*, const float*, const half*, const half*,
                          const float*, const float*, const float*, const half*,
                          int, int, size_t, int, int, const half**) = nullptr;
#endif
};
struct FuseGoutGinState {
  bool want = false, done = false, swapBias = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* WqCol = nullptr;
  const half* WbCol = nullptr;
  const float* qbCol = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
#if LF_TRIATTN_CROSSQK_S2
  bool crossQkPacked = false;
  bool (*crossQkPrepGout)(const half*, const half*, const float*, const float*,
                          const float*, const float*, const half*,
                          int, int, const half**) = nullptr;
#endif
};
struct FuseTransState {
  bool want = false;
  size_t doneRows = 0;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* W1 = nullptr;
  const half* W2 = nullptr;
  int I = 0;
  const float* hScale = nullptr;
  const float* hOffset = nullptr;
  const half* Wh = nullptr;
  float* hOut = nullptr;
  bool keep16 = false;       // (skip the INT8 variant only, preserving the 16-bit fusion and its logits)
};

inline LF_TLS FuseTinState FUSE_TIN;
inline LF_TLS FuseGinState FUSE_GIN;
inline LF_TLS FuseGoutGinState FUSE_GOUT_GIN;
inline LF_TLS FuseTransState FUSE_TRANS;

inline int smCount() {
  static const int s = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return s;
}

inline bool onAmpere() {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  const int cc = ccOf();
  return ((cc >= 80 && cc < 89) || (LF_PAIRFUSE80_SM89 && cc == 89) || (LF_PAIRFUSE80_SM12 && (cc == 120 || cc == 121))) && bf16Kernels();
#else
  return false;
#endif
}

template <class Kern>
inline bool kernPtxOk(Kern k, int minPtx) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return a.ptxVersion >= minPtx;
}

inline bool v2AmpereCardOk() {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  const int cc = ccOf();
  return cc >= 80 && cc < 89 && bf16Kernels() && !hopperKernels();
#else
  return false;
#endif
}

inline bool v2CardOk() {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  const int cc = ccOf();
  return v2AmpereCardOk() || (LF_PAIRFUSE80_F16_V2_SM89 && LF_PAIRFUSE80_SM89 && cc == 89 && bf16Kernels() && !hopperKernels());
#else
  return false;
#endif
}

// Allow single-chunk grid.chain on Ampere when gateBias/outBias are present (e.g. RoseTTAFold-3 N > 724):
// both pairfuse80 (16-bit & INT8) and baseline gridInK/gridOutK natively support gateBias and outBias.
inline LF_TLS bool BIAS_CHAIN_MODEL = false;      // set for each model: the one it was scored on
inline bool allowBiasChain() {
#if LF_RF3_PAIRFUSE80 && LF_PAIRFUSE80 && !LF_REG_STAGES
  return BIAS_CHAIN_MODEL && v2AmpereCardOk();
#else
  return false;
#endif
}

// Static (shape, card) wave-fill guard for M=128 (2 CTAs/SM): keeps >= 85% SM fill (falls back to
// bit-exact M=64 at small N where M=128 would starve SMs, e.g. N=200 on 108-SM A100).
inline bool m128WavesOk(size_t ctas) {
  const size_t sms = (size_t)smCount();
  if (sms == 0 || ctas < sms) return false;
  const size_t waves = (ctas + sms - 1) / sms;
  return ctas * 100 >= waves * sms * 85 || ctas >= sms * 12;
}

template <class Kern>
inline bool kernPtxIn(Kern k, int minPtx, int maxPtx) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return a.ptxVersion >= minPtx && a.ptxVersion < maxPtx;
}

#if LF_PAIRFUSE80_F16_V2_TOUTTIN
inline bool v2TinPtxOk() {
  static LF_TLS int ptx = 0;
#if LF_TRICONTRACT_H16_SM86
  if (!ptx && !capturingNow()) {
    const int hi = LF_PAIRFUSE80_F16_V2_SM89 ? 90 : 89;
    ptx = (kernPtxIn(toutTin80V2K<false>, 80, hi) && kernPtxIn(toutTin80V2K<true>, 80, hi)) ? 80 : -1;
  }
#else
  if (!ptx && !capturingNow()) ptx = kernPtxIn(toutTin80V2K, 80, (LF_PAIRFUSE80_F16_V2_SM89 ? 90 : 89)) ? 80 : -1;
#endif
  return ptx >= 80;
}
#endif

#if LF_PAIRFUSE80_F16_V2_TOUTGIN
inline bool v2GinPtxOk() {
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxIn(toutGin80V2K, 80, (LF_PAIRFUSE80_F16_V2_SM89 ? 90 : 89)) ? 80 : -1;
  return ptx >= 80;
}
#endif

#if LF_PAIRFUSE80_F16_V2_GOUTGIN
inline bool v2GoutGinPtxOk() {
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxIn(goutGin80V2K, 80, 89) ? 80 : -1;
  return ptx >= 80;
}
#endif

#if LF_PAIRFUSE80_F16_V2_GOUTTRANS
inline bool v2TransPtxOk() {
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow())
    ptx = (kernPtxIn(goutTrans80V2K<0>, 80, (LF_PAIRFUSE80_F16_V2_SM89 ? 90 : 89)) && kernPtxIn(goutTrans80V2K<16>, 80, (LF_PAIRFUSE80_F16_V2_SM89 ? 90 : 89))) ? 80 : -1;
  return ptx >= 80;
}
#if LF_GOUTTRANS_H16_SM86
inline bool h16TransPtxOk() {      // (the 16-bit-sum form, built for sm_86 itself)
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow())
    ptx = (kernPtxIn(goutTrans80V2K<0, LF_GOUTTRANS_H16_SM86>, 86, 89) && kernPtxIn(goutTrans80V2K<16, LF_GOUTTRANS_H16_SM86>, 86, 89)) ? 86 : -1;
  return ptx >= 86;
}
// Defined in pairtrack.cuh after flash.cuh (fl90): whether a launch may hold 16-bit sums (no side effects), and the pvOvf
// flag, which also marks PV_HACC_USED. runGoutTrans asks them only on its 16-bit launch path.
inline bool goutTransH16Wanted(int I);
inline unsigned* goutTransH16Acquire();
#endif
#endif

// Capture-safe one-time probe (called from af3.cu outside capture, no PAIR16 dependency).
inline void warm() {
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  pairh16_sm86_host::warm();
#endif
#if LF_PAIRFUSE80 && !LF_REG_STAGES && (LF_PAIRFUSE80_F16_V2_TOUTTIN || LF_PAIRFUSE80_F16_V2_TOUTGIN || LF_PAIRFUSE80_F16_V2_GOUTGIN || LF_PAIRFUSE80_F16_V2_GOUTTRANS)
  if (!v2CardOk() || capturingNow()) return;
  (void)smCount();
#if LF_PAIRFUSE80_F16_V2_TOUTTIN
  (void)v2TinPtxOk();
#endif
#if LF_PAIRFUSE80_F16_V2_TOUTGIN
  (void)v2GinPtxOk();
#endif
#if LF_PAIRFUSE80_F16_V2_GOUTGIN
  if (v2AmpereCardOk()) (void)v2GoutGinPtxOk();
#endif
#if LF_PAIRFUSE80_F16_V2_GOUTTRANS
  (void)v2TransPtxOk();
#endif
#endif
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
  pf_i8_res::warm();
#endif
}

LF_ONCE_P bool runToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, half* t2, float* pair,
                       __nv_bfloat16* aIn, __nv_bfloat16* bIn, int n, int np, size_t cs, int Kout)
#if LF_BODY_P
{
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_TOUT_TIN) || FUSE_TIN.n != n) return false;
#if LF_TRICONTRACT_H16_SM86
  if (FUSE_TIN.inOscSc) {
#if LF_PAIRFUSE80_F16_V2_TOUTTIN
    if (v2CardOk() && fitsSmem(SMEM_TOUT_TIN_V2) && v2TinPtxOk()) {
      const size_t ctas128 = (cs + 127) / 128;
      if (m128WavesOk(ctas128)) {
        if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
        const half* woutt = triangleOutTiles(Wout, 128, 32);
        toutTin80V2K<true><<<(unsigned)ctas128, 256, SMEM_TOUT_TIN_V2, STREAM>>>(
            prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
            FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim, FUSE_TIN.inOscSc);
        FUSE_TIN.done = true;
        FUSE_TIN.oscDone = true;
        FUSE_TIN.a = aIn;
        FUSE_TIN.b = bIn;
        FUSE_TIN.t2 = t2;
        FUSE_TIN.np = np;
        FUSE_TIN.cs = cs;
        return true;
      }
    }
#endif
    return false;
  }
#endif
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
  if (pf_i8_res::tryRunToutTin(prod, cnScale, cnOffset, Wout, t2, pair, FUSE_TIN.mask,
                               FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, aIn, bIn,
                               n, np, cs, FUSE_TIN.abLim, Kout)) {
    FUSE_TIN.done = true;
    FUSE_TIN.a = aIn;
    FUSE_TIN.b = bIn;
    FUSE_TIN.t2 = t2;
    FUSE_TIN.np = np;
    FUSE_TIN.cs = cs;
    return true;
  }
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
  bool tinAbChecked = false;
  if (pairfuse80_i8::tryRunToutTin(prod, cnScale, cnOffset, Wout, t2, pair, FUSE_TIN.mask,
                                   FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn,
                                   aIn, bIn, n, np, cs, FUSE_TIN.abLim, Kout, &tinAbChecked)) {
    FUSE_TIN.done = true;
    FUSE_TIN.abChecked = tinAbChecked;
    FUSE_TIN.a = aIn;
    FUSE_TIN.b = bIn;
    FUSE_TIN.t2 = t2;
    FUSE_TIN.np = np;
    FUSE_TIN.cs = cs;
    return true;
  }
#else
  if (pairfuse80_i8::tryRunToutTin(prod, cnScale, cnOffset, Wout, t2, pair, FUSE_TIN.mask,
                                   FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn,
                                   aIn, bIn, n, np, cs, FUSE_TIN.abLim, Kout)) {
    FUSE_TIN.done = true;
    FUSE_TIN.a = aIn;
    FUSE_TIN.b = bIn;
    FUSE_TIN.t2 = t2;
    FUSE_TIN.np = np;
    FUSE_TIN.cs = cs;
    return true;
  }
#endif
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  if (m128WavesOk((cs + 127) / 128) &&
      pairh16_sm86_host::tryRunToutTin(prod, cnScale, cnOffset, Wout, t2, pair, FUSE_TIN.mask,
                                       FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset,
                                       FUSE_TIN.WpIn, FUSE_TIN.WgateIn, FUSE_TIN.WgIn,
                                       aIn, bIn, n, np, cs, FUSE_TIN.abLim, Kout)) {
    FUSE_TIN.done = true;
    FUSE_TIN.a = aIn;
    FUSE_TIN.b = bIn;
    FUSE_TIN.t2 = t2;
    FUSE_TIN.np = np;
    FUSE_TIN.cs = cs;
    return true;
  }
#endif
#if LF_PAIRFUSE80_F16_V2_TOUTTIN
  if (v2CardOk() && fitsSmem(SMEM_TOUT_TIN_V2) && v2TinPtxOk()) {
    const size_t ctas128 = (cs + 127) / 128;
    if (m128WavesOk(ctas128)) {
      if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
      const half* woutt = triangleOutTiles(Wout, 128, 32);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
      unsigned* v2Ovf = tri_jlm0::producerOvfSlot(np, cs, 128);
#if LF_TRICONTRACT_H16_SM86
      toutTin80V2K<false><<<(unsigned)ctas128, 256, SMEM_TOUT_TIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
          FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim, nullptr, v2Ovf);
#else
      toutTin80V2K<<<(unsigned)ctas128, 256, SMEM_TOUT_TIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
          FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim, v2Ovf);
#endif
      FUSE_TIN.done = true;
      FUSE_TIN.abChecked = (v2Ovf != nullptr);
#else
#if LF_TRICONTRACT_H16_SM86
      toutTin80V2K<false><<<(unsigned)ctas128, 256, SMEM_TOUT_TIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
          FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim, nullptr);
#else
      toutTin80V2K<<<(unsigned)ctas128, 256, SMEM_TOUT_TIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
          FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim);
#endif
      FUSE_TIN.done = true;
#endif
      FUSE_TIN.a = aIn;
      FUSE_TIN.b = bIn;
      FUSE_TIN.t2 = t2;
      FUSE_TIN.np = np;
      FUSE_TIN.cs = cs;
      return true;
    }
  }
#endif
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(toutTin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  toutTin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_TIN, STREAM>>>(
      prod, cnScale, cnOffset, woutt, t2, pair, FUSE_TIN.mask,
      FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, aIn, bIn, n, np, cs, FUSE_TIN.abLim);
  FUSE_TIN.done = true;
  FUSE_TIN.a = aIn;
  FUSE_TIN.b = bIn;
  FUSE_TIN.t2 = t2;
  FUSE_TIN.np = np;
  FUSE_TIN.cs = cs;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2; (void)pair;
  (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)Kout;
  return false;
#endif
}
#else
;
#endif

LF_ONCE_P bool runToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, const half* t2In, float* pair, int n, int np, size_t cs, int Kout)
#if LF_BODY_P
{
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_TOUT_GIN) || FUSE_GIN.n != n) return false;
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
  if (FUSE_GIN.mla) {
    if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
    const half* woutt = triangleOutTiles(Wout, 128, 32);
    pair_mla::launchToutGin80Mla(prod, cnScale, cnOffset, woutt, t2In, pair,
                                 FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.Wq, FUSE_GIN.Wb,
                                 FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
                                 n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, STREAM);
    FUSE_GIN.done = true;
    return true;
  }
#endif
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
  if (pf_i8_res::tryRunToutGin(prod, cnScale, cnOffset, Wout, t2In, pair,
                               FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.qb,
                               FUSE_GIN.out, FUSE_GIN.bias,
                               n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, Kout)) {
    FUSE_GIN.done = true;
    return true;
  }
#endif
  if (pairfuse80_i8::tryRunToutGin(prod, cnScale, cnOffset, Wout, t2In, pair,
                                   FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.Wq, FUSE_GIN.Wb,
                                   FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
                                   n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, Kout)) {
    FUSE_GIN.done = true;
    return true;
  }
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  if (m128WavesOk((cs + 127) / 128) &&
      pairh16_sm86_host::tryRunToutGin(prod, cnScale, cnOffset, Wout, t2In, pair,
                                       FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.Wq, FUSE_GIN.Wb,
                                       FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
                                       n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, Kout)) {
    FUSE_GIN.done = true;
    return true;
  }
#endif
#if LF_PAIRFUSE80_F16_V2_TOUTGIN
  if (v2CardOk() && fitsSmem(SMEM_TOUT_GIN_V2) && v2GinPtxOk()) {
    const size_t ctas128 = (cs + 127) / 128;
    if (m128WavesOk(ctas128)) {
      if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
      const half* woutt = triangleOutTiles(Wout, 128, 32);
#if LF_TRIATTN_CROSSQK_S2
      FUSE_GIN.crossQkPacked = false;
      const half* cqkWq = FUSE_GIN.Wq;
      int cqkNq = 512;
      if (FUSE_GIN.crossQkPrepTout && Kout == 128) {
        const half* w384 = nullptr;
        if (FUSE_GIN.crossQkPrepTout(prod, cnScale, cnOffset, Wout, t2In, pair,
                                     FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.Wq,
                                     n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, &w384) && w384) {
          cqkWq = w384; cqkNq = 384; FUSE_GIN.crossQkPacked = true;
        }
      }
      toutGin80V2K<<<(unsigned)ctas128, 256, SMEM_TOUT_GIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2In, pair, FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset,
          cqkWq, FUSE_GIN.Wb, FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
          n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, cqkNq);
#else
      toutGin80V2K<<<(unsigned)ctas128, 256, SMEM_TOUT_GIN_V2, STREAM>>>(
          prod, cnScale, cnOffset, woutt, t2In, pair, FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset,
          FUSE_GIN.Wq, FUSE_GIN.Wb, FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
          n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride);
#endif
      FUSE_GIN.done = true;
      return true;
    }
  }
#endif
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(toutGin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  toutGin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_GIN, STREAM>>>(
      prod, cnScale, cnOffset, woutt, t2In, pair, FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset,
      FUSE_GIN.Wq, FUSE_GIN.Wb, FUSE_GIN.qb, FUSE_GIN.out, FUSE_GIN.bias,
      n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride);
  FUSE_GIN.done = true;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2In; (void)pair;
  (void)n; (void)np; (void)cs; (void)Kout;
  return false;
#endif
}
#else
;
#endif

LF_ONCE_P bool runGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow, float* pair,
                       half* qkvgCol, half* biasCol, int n, int heads, int stride)
#if LF_BODY_P
{
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GOUT_GIN.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_GOUT_GIN) || FUSE_GOUT_GIN.n != n) return false;
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
  if (pf_i8_res::tryRunGoutGin(gatheredRow, WoutRow, obRow, pair,
                               FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset, FUSE_GOUT_GIN.qbCol,
                               qkvgCol, biasCol, n, heads, stride, FUSE_GOUT_GIN.swapBias)) {
    FUSE_GOUT_GIN.done = true;
    FUSE_GOUT_GIN.out = qkvgCol;
    FUSE_GOUT_GIN.bias = biasCol;
    FUSE_GOUT_GIN.heads = heads;
    FUSE_GOUT_GIN.stride = stride;
    return true;
  }
#endif
  if (pairfuse80_i8::tryRunGoutGin(gatheredRow, WoutRow, obRow, pair,
                                   FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
                                   FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol,
                                   qkvgCol, biasCol, n, heads, stride, FUSE_GOUT_GIN.swapBias)) {
    FUSE_GOUT_GIN.done = true;
    FUSE_GOUT_GIN.out = qkvgCol;
    FUSE_GOUT_GIN.bias = biasCol;
    FUSE_GOUT_GIN.heads = heads;
    FUSE_GOUT_GIN.stride = stride;
    return true;
  }
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  if (m128WavesOk((size_t)((n + 7) / 8) * ((n + 15) / 16)) &&
      pairh16_sm86_host::tryRunGoutGin(gatheredRow, WoutRow, obRow, pair,
                                       FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
                                       FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol,
                                       qkvgCol, biasCol, n, heads, stride, FUSE_GOUT_GIN.swapBias)) {
    FUSE_GOUT_GIN.done = true;
    FUSE_GOUT_GIN.out = qkvgCol;
    FUSE_GOUT_GIN.bias = biasCol;
    FUSE_GOUT_GIN.heads = heads;
    FUSE_GOUT_GIN.stride = stride;
    return true;
  }
#endif
#if LF_PAIRFUSE80_F16_V2_GOUTGIN
  if (v2AmpereCardOk() && fitsSmem(SMEM_GOUT_GIN_V2) && v2GoutGinPtxOk()) {
    const unsigned gx = (unsigned)((n + 7) / 8), gy = (unsigned)((n + 15) / 16);
    if (m128WavesOk((size_t)gx * gy)) {
      const dim3 grid(gx, gy, 1u);
#if LF_TRIATTN_CROSSQK_S2
      FUSE_GOUT_GIN.crossQkPacked = false;
      const half* cqkWqCol = FUSE_GOUT_GIN.WqCol;
      int cqkNqCol = 512;
      if (FUSE_GOUT_GIN.crossQkPrepGout) {
        const half* w384 = nullptr;
        if (FUSE_GOUT_GIN.crossQkPrepGout(gatheredRow, WoutRow, obRow, pair,
                                          FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
                                          FUSE_GOUT_GIN.WqCol, n, heads, &w384) && w384) {
          cqkWqCol = w384; cqkNqCol = 384; FUSE_GOUT_GIN.crossQkPacked = true;
        }
      }
      goutGin80V2K<<<grid, 256, SMEM_GOUT_GIN_V2, STREAM>>>(
          gatheredRow, WoutRow, obRow, pair, FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
          cqkWqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol, qkvgCol, biasCol,
          n, heads, stride, FUSE_GOUT_GIN.swapBias, cqkNqCol);
#else
      goutGin80V2K<<<grid, 256, SMEM_GOUT_GIN_V2, STREAM>>>(
          gatheredRow, WoutRow, obRow, pair, FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
          FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol, qkvgCol, biasCol,
          n, heads, stride, FUSE_GOUT_GIN.swapBias);
#endif
      FUSE_GOUT_GIN.done = true;
      FUSE_GOUT_GIN.out = qkvgCol;
      FUSE_GOUT_GIN.bias = biasCol;
      FUSE_GOUT_GIN.heads = heads;
      FUSE_GOUT_GIN.stride = stride;
      return true;
    }
  }
#endif
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = kernPtxOk(goutGin80K, 80) ? 80 : -1;
  if (ptx < 80) return false;
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8), 1u);
  goutGin80K<<<grid, 128, SMEM_GOUT_GIN, STREAM>>>(
      gatheredRow, WoutRow, obRow, pair, FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
      FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol, qkvgCol, biasCol,
      n, heads, stride, FUSE_GOUT_GIN.swapBias);
  FUSE_GOUT_GIN.done = true;
  FUSE_GOUT_GIN.out = qkvgCol;
  FUSE_GOUT_GIN.bias = biasCol;
  FUSE_GOUT_GIN.heads = heads;
  FUSE_GOUT_GIN.stride = stride;
  return true;
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)stride;
  return false;
#endif
}
#else
;
#endif

inline bool canRunGoutTrans() {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TRANS.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_GOUT_TRANS)) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow())
    ptx = (kernPtxOk(goutTrans80K<0>, 80) && kernPtxOk(goutTrans80K<16>, 80)) ? 80 : -1;
  return ptx >= 80;
#else
  return false;
#endif
}

template <class MakeW1t>
inline bool runGoutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                         MakeW1t&& makeW1t, int n, size_t r0Chunk, size_t rowsChunk) {
#if LF_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TRANS.want || !PAIR16 || !onAmpere() || !fitsSmem(SMEM_GOUT_TRANS)) return false;
  if (!FUSE_TRANS.keep16 && pairfuse80_i8::tryRunGoutTrans(gathered, Wout, ob, pair,
                                     FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
                                     FUSE_TRANS.W1, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I,
                                     FUSE_TRANS.hScale, FUSE_TRANS.hOffset, FUSE_TRANS.Wh, FUSE_TRANS.hOut)) {
#if LF_PAIRFUSE80_I8_TRANS_HEADS
    if (!(FUSE_TRANS.hScale && FUSE_TRANS.hOffset && FUSE_TRANS.Wh)) FUSE_TRANS.hOut = nullptr;
#else
    FUSE_TRANS.hOut = nullptr;
#endif
    FUSE_TRANS.doneRows += rowsChunk * (size_t)n;
    return true;
  }
  if (!canRunGoutTrans()) return false;
  const half* W1t = makeW1t();
#if LF_PAIRFUSE80_F16_V2_GOUTTRANS
  if (v2CardOk() && (FUSE_TRANS.I & 31) == 0 && fitsSmem(SMEM_GOUT_TRANS_V2) && v2TransPtxOk()) {
    const unsigned gx = (unsigned)((n + 7) / 8), gy = (unsigned)((rowsChunk + 15) / 16);
    if (m128WavesOk((size_t)gx * gy)) {
      const dim3 grid(gx, gy, 1u);
#if LF_GOUTTRANS_H16_SM86
      // (asked here, once the INT8 form, the V2 card and the wave check have chosen this kernel: the flag, and PV_HACC_USED with
      //  it, only when a 16-bit-sum launch follows)
      unsigned* const h16Ovf = goutTransH16Wanted(FUSE_TRANS.I) && h16TransPtxOk() ? goutTransH16Acquire() : nullptr;
#endif
      if (FUSE_TRANS.hOut) {
#if LF_GOUTTRANS_H16_SM86
        if (h16Ovf) {
          goutTrans80V2K<16, LF_GOUTTRANS_H16_SM86><<<grid, 256, SMEM_GOUT_TRANS_V2, STREAM>>>(
              gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
              W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I,
              FUSE_TRANS.hScale, FUSE_TRANS.hOffset, FUSE_TRANS.Wh, FUSE_TRANS.hOut, h16Ovf);
        } else
#endif
        goutTrans80V2K<16><<<grid, 256, SMEM_GOUT_TRANS_V2, STREAM>>>(
            gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
            W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I,
            FUSE_TRANS.hScale, FUSE_TRANS.hOffset, FUSE_TRANS.Wh, FUSE_TRANS.hOut);
      } else {
#if LF_GOUTTRANS_H16_SM86
        if (h16Ovf) {
          goutTrans80V2K<0, LF_GOUTTRANS_H16_SM86><<<grid, 256, SMEM_GOUT_TRANS_V2, STREAM>>>(
              gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
              W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I, nullptr, nullptr, nullptr, nullptr, h16Ovf);
        } else
#endif
        goutTrans80V2K<0><<<grid, 256, SMEM_GOUT_TRANS_V2, STREAM>>>(
            gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
            W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I);
      }
      FUSE_TRANS.doneRows += rowsChunk * (size_t)n;
      return true;
    }
  }
#endif
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 7) / 8), 1u);
  if (FUSE_TRANS.hOut) {
    goutTrans80K<16><<<grid, 128, SMEM_GOUT_TRANS, STREAM>>>(
        gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
        W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I,
        FUSE_TRANS.hScale, FUSE_TRANS.hOffset, FUSE_TRANS.Wh, FUSE_TRANS.hOut);
  } else {
    goutTrans80K<0><<<grid, 128, SMEM_GOUT_TRANS, STREAM>>>(
        gathered, Wout, ob, pair, FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
        W1t, FUSE_TRANS.W2, n, r0Chunk, rowsChunk, FUSE_TRANS.I);
  }
  FUSE_TRANS.doneRows += rowsChunk * (size_t)n;
  return true;
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair; (void)makeW1t;
  (void)n; (void)r0Chunk; (void)rowsChunk;
  return false;
#endif
}

}  // namespace pairfuse80

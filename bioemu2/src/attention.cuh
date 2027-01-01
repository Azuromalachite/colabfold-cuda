// BioEmu2's two attentions and its conditioned transformer layer (network/bioemu2.py's _window_attention,
// _attention and _conditioned_layer), several samples stacked on the rows.
#pragma once
#include "../../af3/src/kshard.h"
#include "layers.cuh"
#include "../../af3/src/flash.cuh"
#include "attn80.cuh"
#if defined(LF_BE2_FUSED_OUT_SM90) && LF_BE2_FUSED_OUT_SM90
#include "be2fusedout90.h"
#endif
#include "tokattn90.h"

namespace be2 {
// ---------------------------------------------------------------- attentions


// Sliding-window atom attention with four lanes a query, each a quarter of the 128 keys (its own online softmax),
// merged by shuffles: 128 threads a (window, head) block (vs 32 at one lane/query) - 9.5 ms of an 82 ms step at 494 tokens.
// Takes fused qkvg [rows, 4D] (q at [0, D), k at [D, 2D), v at [2D, 3D), g at [3D, 4D)) and fuses sigm(g) gating + TY output.
template <int HD, class TY = float>
__global__ void __launch_bounds__(128, 3)
windowAttention4K(const float* __restrict__ qkvg, const float* __restrict__ qBias,
                  const float* __restrict__ bias, const int* __restrict__ pad,
                  TY* __restrict__ out, int N, int H)
#if LF_OWN(0)
{
  constexpr int SPLIT = 4, BK = 64, KS = BK / SPLIT;
  const int wg = blockIdx.x, h = blockIdx.y, D = H * HD;
  const int NW = N / WQ, smp = wg / NW, w = wg % NW;
  const int i = threadIdx.x / SPLIT, part = threadIdx.x % SPLIT;
  const size_t base = (size_t)smp * N;
  const size_t qa = base + w * WQ + i;
  const float scale = rsqrtf((float)HD);
  const float* b = bias + (((size_t)w * H + h) * WQ + i) * WK;
  if constexpr (HD == 32) {
    __shared__ float4 sk4[BK][8], sv4[BK][8];
    __shared__ int sm[BK];
    float4 q4[8], acc4[8];
    const float4* qp4 = reinterpret_cast<const float4*>(qkvg + qa * 4 * D + h * 32);
    const float4* qb4 = reinterpret_cast<const float4*>(qBias + h * 32);
    #pragma unroll
    for (int d4 = 0; d4 < 8; ++d4) {
      float4 qv = __ldg(qp4 + d4), bv = __ldg(qb4 + d4);
      q4[d4] = make_float4((qv.x + bv.x) * scale, (qv.y + bv.y) * scale,
                           (qv.z + bv.z) * scale, (qv.w + bv.w) * scale);
      acc4[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float mx = -INFINITY, sum = 0.f;
    for (int k0 = 0; k0 < WK; k0 += BK) {
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        int idx = threadIdx.x + m * 128;
        int j = idx >> 3, d4 = idx & 7;
        int ka = w * WQ - CTX + k0 + j;
        bool ok = ka >= 0 && ka < N && __ldg(pad + ka) != 0;
        const float4* kv4 = ok ? reinterpret_cast<const float4*>(qkvg + (base + ka) * 4 * D + h * 32) : nullptr;
        sk4[j][d4 ^ (j & 3)] = ok ? __ldg(kv4 + (D >> 2) + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
        sv4[j][d4 ^ (j & 3)] = ok ? __ldg(kv4 + (2 * D >> 2) + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (threadIdx.x < BK) {
        int ka = w * WQ - CTX + k0 + threadIdx.x;
        sm[threadIdx.x] = (ka >= 0 && ka < N && __ldg(pad + ka)) ? 1 : 0;
      }
      __syncthreads();
      float logits[KS];
      float nm = mx;
      #pragma unroll
      for (int jj = 0; jj < KS; ++jj) {
        const int j = jj * SPLIT + part;
        float l = 0.f;
        #pragma unroll
        for (int d4 = 0; d4 < 8; ++d4) {
          float4 kv = sk4[j][d4 ^ part];
          l += q4[d4].x * kv.x;
          l += q4[d4].y * kv.y;
          l += q4[d4].z * kv.z;
          l += q4[d4].w * kv.w;
        }
        l = sm[j] ? l + __ldg(b + k0 + j) : -INFINITY;
        logits[jj] = l;
        nm = fmaxf(nm, l);
      }
      if (k0 > 0 && nm > mx) {
        float f = (mx == -INFINITY) ? 0.f : expf(mx - nm);
        sum *= f;
        #pragma unroll
        for (int d4 = 0; d4 < 8; ++d4) {
          acc4[d4].x *= f; acc4[d4].y *= f; acc4[d4].z *= f; acc4[d4].w *= f;
        }
      }
      mx = nm;
      #pragma unroll
      for (int jj = 0; jj < KS; ++jj) {
        const int j = jj * SPLIT + part;
        float e = (logits[jj] == -INFINITY) ? 0.f : expf(logits[jj] - mx);
        sum += e;
        #pragma unroll
        for (int d4 = 0; d4 < 8; ++d4) {
          float4 vv = sv4[j][d4 ^ part];
          acc4[d4].x += e * vv.x;
          acc4[d4].y += e * vv.y;
          acc4[d4].z += e * vv.z;
          acc4[d4].w += e * vv.w;
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int o = 1; o < SPLIT; o <<= 1) {
      float om = __shfl_xor_sync(~0u, mx, o), os = __shfl_xor_sync(~0u, sum, o);
      float nm = fmaxf(mx, om);
      float f = (nm == -INFINITY || mx == -INFINITY) ? 0.f : expf(mx - nm);
      float fo = (nm == -INFINITY || om == -INFINITY) ? 0.f : expf(om - nm);
      sum = sum * f + os * fo;
      #pragma unroll
      for (int d4 = 0; d4 < 8; ++d4) {
        float ox = __shfl_xor_sync(~0u, acc4[d4].x, o);
        float oy = __shfl_xor_sync(~0u, acc4[d4].y, o);
        float oz = __shfl_xor_sync(~0u, acc4[d4].z, o);
        float ow = __shfl_xor_sync(~0u, acc4[d4].w, o);
        acc4[d4].x = acc4[d4].x * f + ox * fo;
        acc4[d4].y = acc4[d4].y * f + oy * fo;
        acc4[d4].z = acc4[d4].z * f + oz * fo;
        acc4[d4].w = acc4[d4].w * f + ow * fo;
      }
      mx = nm;
    }
    if (part == 0) {
      float inv = !(sum <= 0.f) ? 1.f / sum : 0.f;
      const float4* gp4 = reinterpret_cast<const float4*>(qkvg + qa * 4 * D + 3 * D + h * 32);
      TY* outRow = out + qa * D + h * 32;
      #pragma unroll
      for (int d4 = 0; d4 < 8; ++d4) {
        float4 gv = __ldg(gp4 + d4);
        storeVec4<TY>(outRow, d4,
                      (acc4[d4].x * inv) * sigm(gv.x),
                      (acc4[d4].y * inv) * sigm(gv.y),
                      (acc4[d4].z * inv) * sigm(gv.z),
                      (acc4[d4].w * inv) * sigm(gv.w));
      }
    }
  } else {
    __shared__ float sk[WK][HD + 1], sv[WK][HD + 1];
    __shared__ int sm[WK];
    for (int e = threadIdx.x; e < WK * HD; e += blockDim.x) {
      int j = e / HD, d = e % HD, ka = w * WQ - CTX + j;
      bool ok = ka >= 0 && ka < N && pad[ka] != 0;
      sk[j][d] = ok ? qkvg[(base + ka) * 4 * D + D + h * HD + d] : 0.f;
      sv[j][d] = ok ? qkvg[(base + ka) * 4 * D + 2 * D + h * HD + d] : 0.f;
    }
    for (int j = threadIdx.x; j < WK; j += blockDim.x) { int ka = w * WQ - CTX + j; sm[j] = ka >= 0 && ka < N && pad[ka]; }
    __syncthreads();
    float q[HD];
    for (int d = 0; d < HD; ++d) q[d] = (qkvg[qa * 4 * D + h * HD + d] + qBias[h * HD + d]) * scale;
    float mx = -INFINITY, sum = 0, acc[HD];
    for (int d = 0; d < HD; ++d) acc[d] = 0;
    for (int jj = 0; jj < WK / SPLIT; ++jj) {
      const int j = jj * SPLIT + part;
      float l = 0;
#pragma unroll
      for (int d = 0; d < HD; ++d) l += q[d] * sk[j][d];
      l = sm[j] ? l + b[j] : -INFINITY;
      float nm = fmaxf(mx, l);
      float f = (nm == -INFINITY || mx == -INFINITY) ? 0.f : expf(mx - nm);
      float e = (l == -INFINITY) ? 0.f : expf(l - nm);
      sum = sum * f + e;
#pragma unroll
      for (int d = 0; d < HD; ++d) acc[d] = acc[d] * f + e * sv[j][d];
      mx = nm;
    }
#pragma unroll
    for (int o = 1; o < SPLIT; o <<= 1) {
      float om = __shfl_xor_sync(~0u, mx, o), os = __shfl_xor_sync(~0u, sum, o);
      float nm = fmaxf(mx, om);
      float f = (nm == -INFINITY || mx == -INFINITY) ? 0.f : expf(mx - nm);
      float fo = (nm == -INFINITY || om == -INFINITY) ? 0.f : expf(om - nm);
      sum = sum * f + os * fo;
#pragma unroll
      for (int d = 0; d < HD; ++d) { float oa = __shfl_xor_sync(~0u, acc[d], o); acc[d] = acc[d] * f + oa * fo; }
      mx = nm;
    }
    if (part == 0) {
      float inv = !(sum <= 0.f) ? 1.f / sum : 0.f;
      for (int d = 0; d < HD; ++d) {
        float v = (acc[d] * inv) * sigm(qkvg[qa * 4 * D + 3 * D + h * HD + d]);
        if constexpr (std::is_same_v<TY, float>) out[qa * D + h * HD + d] = v;
        else out[qa * D + h * HD + d] = toH<TY>(v);
      }
    }
  }
}
#else
;
#endif

// Tensor Core m16n8k16 sliding-window atom attention for HD == 32, WQ == 32, WK == 128:
// 2 warps (64 threads, 16 queries per warp) per (window, head), Ks[128*32] and Vs[128*32] in XOR-swizzled half smem.
#ifndef LF_BE2_WINDOW_BIAS_SMEM
#define LF_BE2_WINDOW_BIAS_SMEM 1
#endif
// Additional targets by compute capability: 1=80, 2=86/87, 4=89, 8=100, 16=120, 32=121.
#ifndef LF_BE2_WINDOW_BIAS_SMEM_EXT
#define LF_BE2_WINDOW_BIAS_SMEM_EXT 0
#endif
#if (LF_BE2_WINDOW_BIAS_SMEM_EXT) < 0 || (LF_BE2_WINDOW_BIAS_SMEM_EXT) > 63
#error "LF_BE2_WINDOW_BIAS_SMEM_EXT must be a mask in 0..63"
#elif (LF_BE2_WINDOW_BIAS_SMEM_EXT) == 0
// Check both ends of the zero token. Undefined names also evaluate to zero in #if.
#define LF_BE2_ZERO_0U 1
#define LF_BE2_ZERO_I(x) LF_BE2_ZERO_##x##U
#define LF_BE2_ZERO(x) LF_BE2_ZERO_I(x)
#if !(LF_BE2_ZERO(LF_BE2_WINDOW_BIAS_SMEM_EXT))
#error "LF_BE2_WINDOW_BIAS_SMEM_EXT must be a mask in 0..63"
#endif
#undef LF_BE2_ZERO
#undef LF_BE2_ZERO_I
#undef LF_BE2_ZERO_0U
#endif
// Resolve every name in the complete expression, including expressions that evaluate to zero.
static_assert((LF_BE2_WINDOW_BIAS_SMEM_EXT) >= 0 && (LF_BE2_WINDOW_BIAS_SMEM_EXT) <= 63,
              "LF_BE2_WINDOW_BIAS_SMEM_EXT must be a mask in 0..63");

#if LF_BE2_WINDOW_BIAS_SMEM && defined(__CUDA_ARCH__) && ( \
    __CUDA_ARCH__ == 900 || \
    (__CUDA_ARCH__ == 800 && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 1)) || \
    ((__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870) && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 2)) || \
    (__CUDA_ARCH__ == 890 && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 4)) || \
    (__CUDA_ARCH__ == 1000 && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 8)) || \
    (__CUDA_ARCH__ == 1200 && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 16)) || \
    (__CUDA_ARCH__ == 1210 && ((LF_BE2_WINDOW_BIAS_SMEM_EXT) & 32)))
#define LF_BE2_STAGE_WINDOW_BIAS 1
#else
#define LF_BE2_STAGE_WINDOW_BIAS 0
#endif
__global__ void __launch_bounds__(64, 6)
windowAttentionMMAK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                    const float* __restrict__ bias, const int* __restrict__ pad,
                    half* __restrict__ out, int N, int H)
#if LF_OWN(0)
{
  constexpr int LD = 32;
  __shared__ __align__(16) half Ks[WK * LD];
  __shared__ __align__(16) half Vs[WK * LD];
#if LF_BE2_STAGE_WINDOW_BIAS
  // Stage a prefix of each FP32 row. Keep room for five CTAs in 100 KiB
  // and six in 164 or 228 KiB, including the per-block reservation.
  constexpr int BC = (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000) ? WK : 16;
  static_assert(WQ == 32 && WK == 128 && (CTX & 1) == 0, "windowAttentionMMAK bias SMEM layout");
  __shared__ __align__(16) float Bs[WQ * BC];
#if __CUDA_ARCH__ == 900
  using MaskPair = int2;
  __shared__ __align__(16) int keyLive[WK];
#else
  // Store the nonzero predicate, including for pad values with a zero low byte.
  using MaskPair = uchar2;
  __shared__ __align__(16) uint8_t keyLive[WK];
#endif
#endif
  const int wg = blockIdx.x, h = blockIdx.y, D = H * 32;
  const unsigned NW = (unsigned)(N / WQ), smp = (unsigned)wg / NW, w = (unsigned)wg - smp * NW;
  const size_t base = (size_t)smp * N;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  auto cl = [](float v) { return clampHalf(v); };
  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(cl(a), cl(b)); };
  const int kaBase = (int)w * WQ - CTX;
  #pragma unroll
  for (int i = 0; i < WK / 16; ++i) {
    int key = i * 16 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 8, cs = c ^ ((key & 3) * 8);
    int ka = kaBase + key;
    bool live = ((unsigned)ka < (unsigned)N && __ldg(pad + ka) != 0);
#if LF_BE2_STAGE_WINDOW_BIAS
    if (c == 0) keyLive[key] = live;
#endif
    const half* kv = qkvg + (base + (live ? ka : 0)) * 4 * D + h * 32 + c;
    cpAsync16(Ks + key * LD + cs, kv + D, live);
    cpAsync16(Vs + key * LD + cs, kv + 2 * D, live);
  }
#if LF_BE2_STAGE_WINDOW_BIAS
  // With 16 columns, row parity already selects the upper or lower 16 banks.
  auto biasXor = [](int row) { return BC == 16 ? (row & 2) * 4 : (row & 3) * 8; };
  const float* biasTile = bias + ((size_t)w * H + h) * WQ * WK;
  if constexpr (BC == WK) {
    #pragma unroll
    for (int p = threadIdx.x; p < WQ * (WK / 4); p += 64) {
      const int row = p / (WK / 4), col = (p % (WK / 4)) * 4;
      cpAsync16(Bs + row * WK + (col ^ biasXor(row)), biasTile + row * WK + col, true);
    }
  } else {
    // Four lanes per row, two aligned copies per thread.
    #pragma unroll
    for (int i = 0; i < WQ * (BC / 4) / 64; ++i) {
      const int p = i * 64 + threadIdx.x;
      const int row = p / (BC / 4), col = (p % (BC / 4)) * 4;
      cpAsync16(Bs + row * BC + (col ^ biasXor(row)), biasTile + row * WK + col, true);
    }
  }
#endif
  cpCommit();
  const int q0 = warp * 16, r0 = q0 + g, r1 = r0 + 8;
  const size_t i0 = base + w * WQ + r0, i1 = base + w * WQ + r1;
  const float qs = (1.f / sqrtf(32.f)) * LOG2E;
  uint32_t qa[2][4];
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    int e = ks * 16 + tig * 2;
    float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * 32 + e));
    float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * 32 + e + 8));
    float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + h * 32 + e)));
    float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + h * 32 + e)));
    float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + h * 32 + e + 8)));
    float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + h * 32 + e + 8)));
    qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
    qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
    qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
    qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
  }
#if LF_BE2_STAGE_WINDOW_BIAS
  cpWait<0>();
  __syncthreads();
  const float* pl0 = Bs + r0 * BC;
  const float* pl1 = Bs + r1 * BC;
  const int bx = biasXor(g);  // r0 and r1 have the same low two bits
  float2 b0 = *reinterpret_cast<const float2*>(pl0 + ((tig * 2) ^ bx));
  float2 b1 = *reinterpret_cast<const float2*>(pl1 + ((tig * 2) ^ bx));
  MaskPair pm = *reinterpret_cast<const MaskPair*>(keyLive + tig * 2);
#else
  const float* pl0 = bias + (((size_t)w * H + h) * WQ + r0) * WK;
  const float* pl1 = bias + (((size_t)w * H + h) * WQ + r1) * WK;
  float2 b0 = __ldg(reinterpret_cast<const float2*>(pl0 + tig * 2));
  float2 b1 = __ldg(reinterpret_cast<const float2*>(pl1 + tig * 2));
  int ka0 = kaBase + tig * 2;
  int2 pm = ((unsigned)ka0 < (unsigned)N) ? __ldg(reinterpret_cast<const int2*>(pad + ka0)) : make_int2(0, 0);
  cpWait<0>();
  __syncthreads();
#endif
  float sv[WK / 8][4];
  float m0 = -INFINITY, m1 = -INFINITY;
  uint32_t kb[2][4];
  ldsm4(kb[0], Ks + (lane & 7) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int nt = 0; nt < WK / 8; ++nt) {
    const int cur = nt & 1;
    sv[nt][0] = pm.x ? b0.x * LOG2E : -INFINITY;
    sv[nt][1] = pm.y ? b0.y * LOG2E : -INFINITY;
    sv[nt][2] = pm.x ? b1.x * LOG2E : -INFINITY;
    sv[nt][3] = pm.y ? b1.y * LOG2E : -INFINITY;
    if (nt + 1 < WK / 8) {
      ldsm4(kb[cur ^ 1], Ks + ((nt + 1) * 8 + (lane & 7)) * LD + ((lane >> 3) ^ (lane & 3)) * 8);
      int nkNext = (nt + 1) * 8 + tig * 2;
#if LF_BE2_STAGE_WINDOW_BIAS
      // The unrolled key group selects the address space for both rows.
      if ((nt + 1) * 8 < BC) {
        b0 = *reinterpret_cast<const float2*>(pl0 + (nkNext ^ bx));
        b1 = *reinterpret_cast<const float2*>(pl1 + (nkNext ^ bx));
      } else {
        b0 = __ldg(reinterpret_cast<const float2*>(biasTile + r0 * WK + nkNext));
        b1 = __ldg(reinterpret_cast<const float2*>(biasTile + r1 * WK + nkNext));
      }
      pm = *reinterpret_cast<const MaskPair*>(keyLive + nkNext);
#else
      b0 = __ldg(reinterpret_cast<const float2*>(pl0 + nkNext));
      b1 = __ldg(reinterpret_cast<const float2*>(pl1 + nkNext));
      int kaNext = kaBase + nkNext;
      pm = ((unsigned)kaNext < (unsigned)N) ? __ldg(reinterpret_cast<const int2*>(pad + kaNext)) : make_int2(0, 0);
#endif
    }
    mma16816(sv[nt], qa[0], kb[cur][0], kb[cur][1]);
    mma16816(sv[nt], qa[1], kb[cur][2], kb[cur][3]);
    m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
    m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
  }
  half2 ga[4], gb[4];
  #pragma unroll
  for (int et = 0; et < 4; ++et) {
    int e = et * 8 + tig * 2;
    ga[et] = __ldg(reinterpret_cast<const half2*>(qkvg + i0 * 4 * D + 3 * D + h * 32 + e));
    gb[et] = __ldg(reinterpret_cast<const half2*>(qkvg + i1 * 4 * D + 3 * D + h * 32 + e));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  float l0 = 0.f, l1 = 0.f;
  #pragma unroll
  for (int t = 0; t < WK / 16; ++t) {
    #pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      int nt = 2 * t + s2;
      sv[nt][0] = sv[nt][0] == -INFINITY ? 0.f : exp2f(sv[nt][0] - m0);
      sv[nt][1] = sv[nt][1] == -INFINITY ? 0.f : exp2f(sv[nt][1] - m0);
      sv[nt][2] = sv[nt][2] == -INFINITY ? 0.f : exp2f(sv[nt][2] - m1);
      sv[nt][3] = sv[nt][3] == -INFINITY ? 0.f : exp2f(sv[nt][3] - m1);
      l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
    }
    uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
    uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
    uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
    pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  float o[4][4] = {};
  uint32_t vb0[2][4], vb1[2][4];
  ldsm4t(vb0[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
  ldsm4t(vb1[0], Vs + (((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int t = 0; t < WK / 16; ++t) {
    const int cur = t & 1;
    if (t + 1 < WK / 16) {
      ldsm4t(vb0[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ (lane & 3)) * 8);
      ldsm4t(vb1[cur ^ 1], Vs + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
    }
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
    mma16816(o[0], pa, vb0[cur][0], vb0[cur][1]);
    mma16816(o[1], pa, vb0[cur][2], vb0[cur][3]);
    mma16816(o[2], pa, vb1[cur][0], vb1[cur][1]);
    mma16816(o[3], pa, vb1[cur][2], vb1[cur][3]);
  }
  float inv0 = !(l0 <= 0.f) ? 1.f / l0 : 0.f, inv1 = !(l1 <= 0.f) ? 1.f / l1 : 0.f;
  #pragma unroll
  for (int et = 0; et < 4; ++et) {
    int e = et * 8 + tig * 2;
    float2 g0 = __half22float2(ga[et]), g1 = __half22float2(gb[et]);
    *reinterpret_cast<half2*>(out + i0 * D + h * 32 + e) =
      __floats2half2_rn(cl((o[et][0] * inv0) * fastSigm(g0.x)), cl((o[et][1] * inv0) * fastSigm(g0.y)));
    *reinterpret_cast<half2*>(out + i1 * D + h * 32 + e) =
      __floats2half2_rn(cl((o[et][2] * inv1) * fastSigm(g1.x)), cl((o[et][3] * inv1) * fastSigm(g1.y)));
  }
}
#else
;
#endif

#undef LF_BE2_STAGE_WINDOW_BIAS

#ifndef LF_BE2_KV64
#define LF_BE2_KV64 1
#endif

// Tensor Core m16n8k16 token attention for HD == 48: 16 queries per warp, BQ queries per block,
// key tiles of BK == 32 in conflict-free LD == 56 half smem, online softmax across tiles, fused sigm(g) gating.
template <int BQ>
__global__ void __launch_bounds__(2 * BQ, 256 / BQ)
tokenAttention48MMAK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                     const float* __restrict__ bias, const int* __restrict__ keyMask,
                     half* __restrict__ out, int T, int heads)
#if LF_OWN(0)
{
  static_assert(BQ == 32 || BQ == 64);
  constexpr int BK = 32, HD = 48, LD = 56;
  __shared__ __align__(16) half Ks[BK * LD];
  __shared__ __align__(16) half Vs[BK * LD];
  __shared__ uint8_t sm[BK];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int q0 = blockIdx.x * BQ + warp * 16, r0 = q0 + g, r1 = r0 + 8;
  const int h = blockIdx.y, smp = blockIdx.z, D = heads * HD;
  const float qs = (1.f / sqrtf(48.f)) * LOG2E;
  auto cl = [](float v) { return clampHalf(v); };
  auto packCl2 = [&](float a, float b) -> uint32_t { return pack2(cl(a), cl(b)); };
  uint32_t qa[3][4];
  #pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    int e = ks * 16 + tig * 2;
    float2 qb0 = __ldg(reinterpret_cast<const float2*>(qBias + h * HD + e));
    float2 qb1 = __ldg(reinterpret_cast<const float2*>(qBias + h * HD + e + 8));
    if (r0 < T) {
      const half* qp0 = qkvg + ((size_t)(smp * T + r0) * 4 * D + h * HD + e);
      float2 q00 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0)));
      float2 q01 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp0 + 8)));
      qa[ks][0] = packCl2((q00.x + qb0.x) * qs, (q00.y + qb0.y) * qs);
      qa[ks][2] = packCl2((q01.x + qb1.x) * qs, (q01.y + qb1.y) * qs);
    } else {
      qa[ks][0] = 0; qa[ks][2] = 0;
    }
    if (r1 < T) {
      const half* qp1 = qkvg + ((size_t)(smp * T + r1) * 4 * D + h * HD + e);
      float2 q10 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1)));
      float2 q11 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp1 + 8)));
      qa[ks][1] = packCl2((q10.x + qb0.x) * qs, (q10.y + qb0.y) * qs);
      qa[ks][3] = packCl2((q11.x + qb1.x) * qs, (q11.y + qb1.y) * qs);
    } else {
      qa[ks][1] = 0; qa[ks][3] = 0;
    }
  }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[6][4] = {};
  const float* bRow0 = (r0 < T) ? (bias + ((size_t)h * T + r0) * T) : nullptr;
  const float* bRow1 = (r1 < T) ? (bias + ((size_t)h * T + r1) * T) : nullptr;
  for (int k0 = 0; k0 < T; k0 += BK) {
    // At BQ=64 four lanes per key cover K and V channels 0..31. Each lane reuses
    // its mask and row address for one more 16-byte copy. The tile stays 32 keys.
    constexpr int lanes = BQ == 64 ? 4 : 6;
    #pragma unroll
    for (int m = 0; m < BK * lanes / (2 * BQ); ++m) {
      int u = m * (2 * BQ) + threadIdx.x;
      int kj = u / lanes, c = (u - kj * lanes) * 8;
      int ka = k0 + kj;
      bool live = (ka < T && __ldg(keyMask + ka) != 0);
      if (c == 0) sm[kj] = live ? 1 : 0;
      const half* kv = qkvg + ((size_t)(smp * T + (live ? ka : 0)) * 4 * D + h * HD + c);
      cpAsync16(Ks + kj * LD + c, kv + D, live);
      cpAsync16(Vs + kj * LD + c, kv + 2 * D, live);
      if constexpr (BQ == 64) {
        // Lanes 0/1 finish K, 2/3 finish V. Both pairs land at channels 32 and 40.
        const bool k = tig < 2;
        const int offset = k ? 32 : 16;
        cpAsync16((k ? Ks : Vs) + kj * LD + c + offset, kv + (k ? D : 2 * D) + offset, live);
      }
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();
    if (q0 < T) {
      float sv[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int nkey = nt * 8 + tig * 2;
        uint8_t m_lo = sm[nkey], m_hi = sm[nkey + 1];
        sv[nt][0] = m_lo ? (bRow0 ? __ldg(bRow0 + k0 + nkey)     : 0.f) * LOG2E : -INFINITY;
        sv[nt][1] = m_hi ? (bRow0 ? __ldg(bRow0 + k0 + nkey + 1) : 0.f) * LOG2E : -INFINITY;
        sv[nt][2] = m_lo ? (bRow1 ? __ldg(bRow1 + k0 + nkey)     : 0.f) * LOG2E : -INFINITY;
        sv[nt][3] = m_hi ? (bRow1 ? __ldg(bRow1 + k0 + nkey + 1) : 0.f) * LOG2E : -INFINITY;
      }
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
          uint32_t kb[4];
          ldsm4(kb, Ks + (t * 16 + (lane >> 4) * 8 + (lane & 7)) * LD + ks * 16 + ((lane >> 3) & 1) * 8);
          mma16816(sv[2 * t],     qa[ks], kb[0], kb[1]);
          mma16816(sv[2 * t + 1], qa[ks], kb[2], kb[3]);
        }
      }
      float nm0 = m0, nm1 = m1;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        nm0 = fmaxf(nm0, fmaxf(sv[nt][0], sv[nt][1]));
        nm1 = fmaxf(nm1, fmaxf(sv[nt][2], sv[nt][3]));
      }
      nm0 = fmaxf(nm0, __shfl_xor_sync(~0u, nm0, 1)); nm0 = fmaxf(nm0, __shfl_xor_sync(~0u, nm0, 2));
      nm1 = fmaxf(nm1, __shfl_xor_sync(~0u, nm1, 1)); nm1 = fmaxf(nm1, __shfl_xor_sync(~0u, nm1, 2));
      if (k0 > 0) {
        float f0 = (nm0 == -INFINITY || m0 == -INFINITY) ? 0.f : exp2f(m0 - nm0);
        float f1 = (nm1 == -INFINITY || m1 == -INFINITY) ? 0.f : exp2f(m1 - nm1);
        l0 *= f0; l1 *= f1;
        #pragma unroll
        for (int et = 0; et < 6; ++et) {
          o[et][0] *= f0; o[et][1] *= f0;
          o[et][2] *= f1; o[et][3] *= f1;
        }
      }
      m0 = nm0; m1 = nm1;
      float s0 = 0.f, s1 = 0.f;
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        #pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
          int nt = 2 * t + s2;
          sv[nt][0] = sv[nt][0] == -INFINITY ? 0.f : exp2f(sv[nt][0] - m0);
          sv[nt][1] = sv[nt][1] == -INFINITY ? 0.f : exp2f(sv[nt][1] - m0);
          sv[nt][2] = sv[nt][2] == -INFINITY ? 0.f : exp2f(sv[nt][2] - m1);
          sv[nt][3] = sv[nt][3] == -INFINITY ? 0.f : exp2f(sv[nt][3] - m1);
          s0 += sv[nt][0] + sv[nt][1]; s1 += sv[nt][2] + sv[nt][3];
        }
        uint32_t p0 = pack2(sv[2 * t][0], sv[2 * t][1]), p1 = pack2(sv[2 * t][2], sv[2 * t][3]);
        uint32_t p2 = pack2(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = pack2(sv[2 * t + 1][2], sv[2 * t + 1][3]);
        uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
        pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
      }
      s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
      s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
      l0 += s0; l1 += s1;
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
        #pragma unroll
        for (int eg = 0; eg < 3; ++eg) {
          uint32_t vb[4];
          ldsm4t(vb, Vs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + eg * 16 + (lane >> 4) * 8);
          mma16816(o[2 * eg + 0], pa, vb[0], vb[1]);
          mma16816(o[2 * eg + 1], pa, vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }
  float inv0 = !(l0 <= 0.f) ? 1.f / l0 : 0.f, inv1 = !(l1 <= 0.f) ? 1.f / l1 : 0.f;
  if (r0 < T) {
    const half* gp0 = qkvg + ((size_t)(smp * T + r0) * 4 * D + 3 * D + h * HD);
    half* out0 = out + ((size_t)(smp * T + r0) * D + h * HD);
    #pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      float2 g0 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e)));
      *reinterpret_cast<half2*>(out0 + e) =
        __floats2half2_rn(cl((o[et][0] * inv0) * fastSigm(g0.x)), cl((o[et][1] * inv0) * fastSigm(g0.y)));
    }
  }
  if (r1 < T) {
    const half* gp1 = qkvg + ((size_t)(smp * T + r1) * 4 * D + 3 * D + h * HD);
    half* out1 = out + ((size_t)(smp * T + r1) * D + h * HD);
    #pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      float2 g1 = __half22float2(__ldg(reinterpret_cast<const half2*>(gp1 + e)));
      *reinterpret_cast<half2*>(out1 + e) =
        __floats2half2_rn(cl((o[et][2] * inv1) * fastSigm(g1.x)), cl((o[et][3] * inv1) * fastSigm(g1.y)));
    }
  }
}
#else
;
#endif

// Device images below sm_75 use mma.m8n8k4 on a 16x16 accumulator layout for both QK and PV.
// XOR 2 assembles the four adjacent keys of an A fragment. XOR 8 exchanges the eight-key halves.
// The same lane groups reduce the row sums in FP32. Other images keep the kernels above.
// Only a masked score has zero weight unconditionally. A live NaN must survive even in the first block.

__global__ void __launch_bounds__(64, 6)
windowAttentionMMAKM8(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                      const float* __restrict__ bias, const int* __restrict__ pad,
                      half* __restrict__ out, int N, int H)
#if LF_OWN(0)
{
#if LF_M8N8K4
  static_assert(WQ == 32 && WK == 128 && CTX == 48, "windowAttentionMMAKM8 tile shape");
  constexpr int LD = 32;
  __shared__ __align__(16) half Ks[WK * LD];
  __shared__ __align__(16) half Vt[LD * WK];
  const int wg = blockIdx.x, h = blockIdx.y, D = H * 32;
  const unsigned NW = (unsigned)(N / WQ), smp = (unsigned)wg / NW, w = (unsigned)wg - smp * NW;
  const size_t base = (size_t)smp * N;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int low2 = lane & 3, rb = (lane >> 2) & 1, cbc = (lane >> 3) & 1, hi = lane >> 4;
  const int odd2 = (lane >> 1) & 1, bit3 = (lane >> 3) & 1;
  const int c0 = 8 * cbc + 2 * odd2;
  const int bcol = 8 * cbc + low2 + 4 * hi;
  const int arow = 8 * rb + low2 + 4 * hi;
  const int r0 = 8 * rb + (lane & 1) + 4 * hi, r2 = r0 + 2;
  const int kaBase = (int)w * WQ - CTX;
  auto kOff = [](int key, int col) { return key * LD + (col ^ (((key >> 1) & 3) << 3)); };
  auto vtOff = [](int dim, int key) { return dim * WK + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
  auto cl = [](float v) { return clampHalf(v); };
  // stage K [key][dim] (swizzled) and V transposed [dim][key]
  #pragma unroll
  for (int i = 0; i < WK / 16; ++i) {
    int key = i * 16 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 8;
    int ka = kaBase + key;
    bool live = ((unsigned)ka < (unsigned)N && __ldg(pad + ka) != 0);
    const half* kv = qkvg + (base + (live ? ka : 0)) * 4 * D + h * 32 + c;
    uint4 k4 = live ? __ldg(reinterpret_cast<const uint4*>(kv + D)) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(Ks + kOff(key, c)) = k4;
    uint4 v4 = live ? __ldg(reinterpret_cast<const uint4*>(kv + 2 * D)) : make_uint4(0u, 0u, 0u, 0u);
    const half* vh = reinterpret_cast<const half*>(&v4);
    #pragma unroll
    for (int j = 0; j < 8; ++j) Vt[vtOff(c + j, key)] = vh[j];
  }
  // Q into m8 A fragments (per warp 16 query rows)
  const float qs = (1.f / sqrtf(32.f)) * LOG2E;
  uint32_t qma[8][2];
  {
    const size_t i = base + w * WQ + warp * 16 + arow;
    const half* qp = qkvg + i * 4 * D + h * 32;
    const float* qb = qBias + h * 32;
    #pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
      int e = 4 * k4;
      float2 q0 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp + e)));
      float2 q1 = __half22float2(__ldg(reinterpret_cast<const half2*>(qp + e + 2)));
      float2 b0 = __ldg(reinterpret_cast<const float2*>(qb + e));
      float2 b1 = __ldg(reinterpret_cast<const float2*>(qb + e + 2));
      qma[k4][0] = pack2(cl((q0.x + b0.x) * qs), cl((q0.y + b0.y) * qs));
      qma[k4][1] = pack2(cl((q1.x + b1.x) * qs), cl((q1.y + b1.y) * qs));
    }
  }
  __syncthreads();
  const float* biasTile = bias + ((size_t)w * H + h) * WQ * WK;
  const int dcol = bcol;
  float m0 = -INFINITY, m1 = -INFINITY, sOwn0 = 0.f, sOwn1 = 0.f;
  float o8[2][8] = {};
  #pragma unroll
  for (int blk = 0; blk < WK / 16; ++blk) {
    const int kbase = blk * 16;
    const float* brow0 = biasTile + (warp * 16 + r0) * WK + kbase;
    const float* brow2 = biasTile + (warp * 16 + r2) * WK + kbase;
    float2 b0a = __ldg(reinterpret_cast<const float2*>(brow0 + c0));
    float2 b0b = __ldg(reinterpret_cast<const float2*>(brow0 + c0 + 4));
    float2 b2a = __ldg(reinterpret_cast<const float2*>(brow2 + c0));
    float2 b2b = __ldg(reinterpret_cast<const float2*>(brow2 + c0 + 4));
    float d8[8] = {b0a.x * LOG2E, b0a.y * LOG2E, b2a.x * LOG2E, b2a.y * LOG2E,
                   b0b.x * LOG2E, b0b.y * LOG2E, b2b.x * LOG2E, b2b.y * LOG2E};
    #pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
      uint2 bb = *reinterpret_cast<const uint2*>(Ks + kOff(kbase + bcol, 4 * k4));
      mmaM8N8K4(d8, qma[k4][0], qma[k4][1], bb.x, bb.y);
    }
    const int key0 = kaBase + kbase + c0;
    bool l0 = ((unsigned)key0 < (unsigned)N) && __ldg(pad + key0) != 0;
    bool l1 = ((unsigned)(key0 + 1) < (unsigned)N) && __ldg(pad + key0 + 1) != 0;
    bool l4 = ((unsigned)(key0 + 4) < (unsigned)N) && __ldg(pad + key0 + 4) != 0;
    bool l5 = ((unsigned)(key0 + 5) < (unsigned)N) && __ldg(pad + key0 + 5) != 0;
    if (!l0) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (!l1) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (!l4) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (!l5) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
    float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
    float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 8));
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 8));
    if (t0 > m0) {
      float f = (m0 == -INFINITY) ? 0.f : exp2f(m0 - t0);
      m0 = t0; sOwn0 *= f;
      #pragma unroll
      for (int dg = 0; dg < 2; ++dg) { o8[dg][0] *= f; o8[dg][1] *= f; o8[dg][4] *= f; o8[dg][5] *= f; }
    }
    if (t1 > m1) {
      float f = (m1 == -INFINITY) ? 0.f : exp2f(m1 - t1);
      m1 = t1; sOwn1 *= f;
      #pragma unroll
      for (int dg = 0; dg < 2; ++dg) { o8[dg][2] *= f; o8[dg][3] *= f; o8[dg][6] *= f; o8[dg][7] *= f; }
    }
    auto esafe = [](float v, float mx) { return v == -INFINITY ? 0.f : exp2f(v - mx); };
    float p0 = esafe(d8[0], m0), p1 = esafe(d8[1], m0), p2 = esafe(d8[2], m1), p3 = esafe(d8[3], m1);
    float p4 = esafe(d8[4], m0), p5 = esafe(d8[5], m0), p6 = esafe(d8[6], m1), p7 = esafe(d8[7], m1);
    sOwn0 += (p0 + p1) + (p4 + p5); sOwn1 += (p2 + p3) + (p6 + p7);
    uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3), u2 = pack2(p4, p5), u3 = pack2(p6, p7);
    uint32_t su0 = __shfl_xor_sync(~0u, u0, 2), su1 = __shfl_xor_sync(~0u, u1, 2);
    uint32_t su2 = __shfl_xor_sync(~0u, u2, 2), su3 = __shfl_xor_sync(~0u, u3, 2);
    uint32_t a0lo = odd2 ? su1 : u0, a0hi = odd2 ? u1 : su0;
    uint32_t a1lo = odd2 ? su3 : u2, a1hi = odd2 ? u3 : su2;
    uint32_t x0lo = __shfl_xor_sync(~0u, a0lo, 8), x0hi = __shfl_xor_sync(~0u, a0hi, 8);
    uint32_t x1lo = __shfl_xor_sync(~0u, a1lo, 8), x1hi = __shfl_xor_sync(~0u, a1hi, 8);
    uint32_t Aop[4][2] = {{bit3 ? x0lo : a0lo, bit3 ? x0hi : a0hi}, {bit3 ? x1lo : a1lo, bit3 ? x1hi : a1hi},
                          {bit3 ? a0lo : x0lo, bit3 ? a0hi : x0hi}, {bit3 ? a1lo : x1lo, bit3 ? a1hi : x1hi}};
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      #pragma unroll
      for (int dg = 0; dg < 2; ++dg) {
        uint2 bb = *reinterpret_cast<const uint2*>(&Vt[vtOff(dcol + 16 * dg, kbase + 4 * kc)]);
        mmaM8N8K4(o8[dg], Aop[kc][0], Aop[kc][1], bb.x, bb.y);
      }
    }
  }
  sOwn0 += __shfl_xor_sync(~0u, sOwn0, 2); sOwn0 += __shfl_xor_sync(~0u, sOwn0, 8);
  sOwn1 += __shfl_xor_sync(~0u, sOwn1, 2); sOwn1 += __shfl_xor_sync(~0u, sOwn1, 8);
  float inv0 = !(sOwn0 <= 0.f) ? 1.f / sOwn0 : 0.f, inv1 = !(sOwn1 <= 0.f) ? 1.f / sOwn1 : 0.f;
  const int qRow0 = (int)w * WQ + warp * 16 + r0, qRow2 = (int)w * WQ + warp * 16 + r2;
  #pragma unroll
  for (int dg = 0; dg < 2; ++dg) {
    int e = dg * 16 + c0;
    const half* gp0 = qkvg + (base + qRow0) * 4 * D + 3 * D + h * 32 + e;
    const half* gp2 = qkvg + (base + qRow2) * 4 * D + 3 * D + h * 32 + e;
    half* op0 = out + (base + qRow0) * D + h * 32 + e;
    half* op2 = out + (base + qRow2) * D + h * 32 + e;
    float2 g0a = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0)));
    float2 g0b = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + 4)));
    float2 g2a = __half22float2(__ldg(reinterpret_cast<const half2*>(gp2)));
    float2 g2b = __half22float2(__ldg(reinterpret_cast<const half2*>(gp2 + 4)));
    *reinterpret_cast<half2*>(op0) = __floats2half2_rn(cl((o8[dg][0] * inv0) * fastSigm(g0a.x)), cl((o8[dg][1] * inv0) * fastSigm(g0a.y)));
    *reinterpret_cast<half2*>(op0 + 4) = __floats2half2_rn(cl((o8[dg][4] * inv0) * fastSigm(g0b.x)), cl((o8[dg][5] * inv0) * fastSigm(g0b.y)));
    *reinterpret_cast<half2*>(op2) = __floats2half2_rn(cl((o8[dg][2] * inv1) * fastSigm(g2a.x)), cl((o8[dg][3] * inv1) * fastSigm(g2a.y)));
    *reinterpret_cast<half2*>(op2 + 4) = __floats2half2_rn(cl((o8[dg][6] * inv1) * fastSigm(g2b.x)), cl((o8[dg][7] * inv1) * fastSigm(g2b.y)));
  }
#endif
}
#else
;
#endif

template <int BQ>
__global__ void __launch_bounds__(2 * BQ, 256 / BQ)
tokenAttention48MMAKM8(const half* __restrict__ qkvg, const float* __restrict__ qBias,
                       const float* __restrict__ bias, const int* __restrict__ keyMask,
                       half* __restrict__ out, int T, int heads)
#if LF_OWN(0)
{
#if LF_M8N8K4
  static_assert(BQ == 32 || BQ == 64);
  constexpr int BK = 32, HD = 48, LD = 56;
  __shared__ __align__(16) half Ks[BK * LD];
  __shared__ __align__(16) half Vt[HD * BK];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int low2 = lane & 3, rb = (lane >> 2) & 1, cbc = (lane >> 3) & 1, hi = lane >> 4;
  const int odd2 = (lane >> 1) & 1, bit3 = (lane >> 3) & 1;
  const int c0 = 8 * cbc + 2 * odd2, bcol = 8 * cbc + low2 + 4 * hi, arow = 8 * rb + low2 + 4 * hi;
  const int r0 = 8 * rb + (lane & 1) + 4 * hi, r2 = r0 + 2;
  const int q0 = blockIdx.x * BQ + warp * 16;
  const int h = blockIdx.y, smp = blockIdx.z, D = heads * HD;
  const float qs = (1.f / sqrtf(48.f)) * LOG2E;
  auto vtOff = [](int dim, int key) { return dim * BK + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
  auto cl = [](float v) { return clampHalf(v); };
  uint32_t qma[12][2];
  {
    int row = q0 + arow;
    if (row < T) {
      const half* qp = qkvg + ((size_t)(smp * T + row) * 4 * D + h * HD);
      const float* qb = qBias + h * HD;
      #pragma unroll
      for (int k4 = 0; k4 < 12; ++k4) {
        int e = 4 * k4;
        float2 q0v = __half22float2(__ldg(reinterpret_cast<const half2*>(qp + e)));
        float2 q1v = __half22float2(__ldg(reinterpret_cast<const half2*>(qp + e + 2)));
        float2 b0 = __ldg(reinterpret_cast<const float2*>(qb + e));
        float2 b1 = __ldg(reinterpret_cast<const float2*>(qb + e + 2));
        qma[k4][0] = pack2(cl((q0v.x + b0.x) * qs), cl((q0v.y + b0.y) * qs));
        qma[k4][1] = pack2(cl((q1v.x + b1.x) * qs), cl((q1v.y + b1.y) * qs));
      }
    } else {
      #pragma unroll
      for (int k4 = 0; k4 < 12; ++k4) { qma[k4][0] = 0u; qma[k4][1] = 0u; }
    }
  }
  float m0 = -INFINITY, m1 = -INFINITY, sOwn0 = 0.f, sOwn1 = 0.f;
  float o8[3][8] = {};
  for (int k0 = 0; k0 < T; k0 += BK) {
    for (int idx = threadIdx.x; idx < BK * (HD / 8); idx += blockDim.x) {
      int kj = idx / (HD / 8), c = (idx - kj * (HD / 8)) * 8;
      int ka = k0 + kj;
      bool live = (ka < T && __ldg(keyMask + ka) != 0);
      const half* kv = qkvg + ((size_t)(smp * T + (live ? ka : 0)) * 4 * D + h * HD + c);
      uint4 k4 = live ? __ldg(reinterpret_cast<const uint4*>(kv + D)) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Ks + kj * LD + c) = k4;
      uint4 v4 = live ? __ldg(reinterpret_cast<const uint4*>(kv + 2 * D)) : make_uint4(0u, 0u, 0u, 0u);
      const half* vh = reinterpret_cast<const half*>(&v4);
      #pragma unroll
      for (int j = 0; j < 8; ++j) Vt[vtOff(c + j, kj)] = vh[j];
    }
    __syncthreads();
    if (q0 < T) {
      const int row0 = q0 + r0, row2 = q0 + r2;
      const float* bRow0 = (row0 < T) ? (bias + ((size_t)h * T + row0) * T) : nullptr;
      const float* bRow2 = (row2 < T) ? (bias + ((size_t)h * T + row2) * T) : nullptr;
      auto bv = [&](const float* br, int col, int keyBase) -> float {
        return (br && keyBase + col < T) ? __ldg(br + keyBase + col) : 0.f;
      };
      #pragma unroll
      for (int tb = 0; tb < 2; ++tb) {
        const int keyBase = k0 + tb * 16;
        if (keyBase >= T) break;
        const int kl = tb * 16;
        float d8[8] = {bv(bRow0, c0, keyBase) * LOG2E, bv(bRow0, c0 + 1, keyBase) * LOG2E,
                       bv(bRow2, c0, keyBase) * LOG2E, bv(bRow2, c0 + 1, keyBase) * LOG2E,
                       bv(bRow0, c0 + 4, keyBase) * LOG2E, bv(bRow0, c0 + 5, keyBase) * LOG2E,
                       bv(bRow2, c0 + 4, keyBase) * LOG2E, bv(bRow2, c0 + 5, keyBase) * LOG2E};
        #pragma unroll
        for (int k4 = 0; k4 < 12; ++k4) {
          uint2 bb = *reinterpret_cast<const uint2*>(Ks + (kl + bcol) * LD + 4 * k4);
          mmaM8N8K4(d8, qma[k4][0], qma[k4][1], bb.x, bb.y);
        }
        const int key0 = keyBase + c0;
        bool l0 = (key0 < T && __ldg(keyMask + key0) != 0);
        bool l1 = (key0 + 1 < T && __ldg(keyMask + key0 + 1) != 0);
        bool l4 = (key0 + 4 < T && __ldg(keyMask + key0 + 4) != 0);
        bool l5 = (key0 + 5 < T && __ldg(keyMask + key0 + 5) != 0);
        if (!l0) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
        if (!l1) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
        if (!l4) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
        if (!l5) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
        float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
        float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 8));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 8));
        if (t0 > m0) {
          float f = (m0 == -INFINITY) ? 0.f : exp2f(m0 - t0);
          m0 = t0; sOwn0 *= f;
          #pragma unroll
          for (int dg = 0; dg < 3; ++dg) { o8[dg][0] *= f; o8[dg][1] *= f; o8[dg][4] *= f; o8[dg][5] *= f; }
        }
        if (t1 > m1) {
          float f = (m1 == -INFINITY) ? 0.f : exp2f(m1 - t1);
          m1 = t1; sOwn1 *= f;
          #pragma unroll
          for (int dg = 0; dg < 3; ++dg) { o8[dg][2] *= f; o8[dg][3] *= f; o8[dg][6] *= f; o8[dg][7] *= f; }
        }
        auto esafe = [](float v, float mx) { return v == -INFINITY ? 0.f : exp2f(v - mx); };
        float p0 = esafe(d8[0], m0), p1 = esafe(d8[1], m0), p2 = esafe(d8[2], m1), p3 = esafe(d8[3], m1);
        float p4 = esafe(d8[4], m0), p5 = esafe(d8[5], m0), p6 = esafe(d8[6], m1), p7 = esafe(d8[7], m1);
        sOwn0 += (p0 + p1) + (p4 + p5); sOwn1 += (p2 + p3) + (p6 + p7);
        uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3), u2 = pack2(p4, p5), u3 = pack2(p6, p7);
        uint32_t su0 = __shfl_xor_sync(~0u, u0, 2), su1 = __shfl_xor_sync(~0u, u1, 2);
        uint32_t su2 = __shfl_xor_sync(~0u, u2, 2), su3 = __shfl_xor_sync(~0u, u3, 2);
        uint32_t a0lo = odd2 ? su1 : u0, a0hi = odd2 ? u1 : su0;
        uint32_t a1lo = odd2 ? su3 : u2, a1hi = odd2 ? u3 : su2;
        uint32_t x0lo = __shfl_xor_sync(~0u, a0lo, 8), x0hi = __shfl_xor_sync(~0u, a0hi, 8);
        uint32_t x1lo = __shfl_xor_sync(~0u, a1lo, 8), x1hi = __shfl_xor_sync(~0u, a1hi, 8);
        uint32_t Aop[4][2] = {{bit3 ? x0lo : a0lo, bit3 ? x0hi : a0hi}, {bit3 ? x1lo : a1lo, bit3 ? x1hi : a1hi},
                              {bit3 ? a0lo : x0lo, bit3 ? a0hi : x0hi}, {bit3 ? a1lo : x1lo, bit3 ? a1hi : x1hi}};
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          #pragma unroll
          for (int dg = 0; dg < 3; ++dg) {
            uint2 bb = *reinterpret_cast<const uint2*>(&Vt[vtOff(bcol + 16 * dg, kl + 4 * kc)]);
            mmaM8N8K4(o8[dg], Aop[kc][0], Aop[kc][1], bb.x, bb.y);
          }
        }
      }
    }
    __syncthreads();
  }
  if (q0 < T) {
    sOwn0 += __shfl_xor_sync(~0u, sOwn0, 2); sOwn0 += __shfl_xor_sync(~0u, sOwn0, 8);
    sOwn1 += __shfl_xor_sync(~0u, sOwn1, 2); sOwn1 += __shfl_xor_sync(~0u, sOwn1, 8);
    float inv0 = !(sOwn0 <= 0.f) ? 1.f / sOwn0 : 0.f, inv1 = !(sOwn1 <= 0.f) ? 1.f / sOwn1 : 0.f;
    const int row0 = q0 + r0, row2 = q0 + r2;
    if (row0 < T) {
      const half* gp0 = qkvg + ((size_t)(smp * T + row0) * 4 * D + 3 * D + h * HD);
      half* op0 = out + ((size_t)(smp * T + row0) * D + h * HD);
      #pragma unroll
      for (int dg = 0; dg < 3; ++dg) {
        int e = dg * 16 + c0;
        float2 ga = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e)));
        float2 gb = __half22float2(__ldg(reinterpret_cast<const half2*>(gp0 + e + 4)));
        *reinterpret_cast<half2*>(op0 + e) = __floats2half2_rn(cl((o8[dg][0] * inv0) * fastSigm(ga.x)), cl((o8[dg][1] * inv0) * fastSigm(ga.y)));
        *reinterpret_cast<half2*>(op0 + e + 4) = __floats2half2_rn(cl((o8[dg][4] * inv0) * fastSigm(gb.x)), cl((o8[dg][5] * inv0) * fastSigm(gb.y)));
      }
    }
    if (row2 < T) {
      const half* gp2 = qkvg + ((size_t)(smp * T + row2) * 4 * D + 3 * D + h * HD);
      half* op2 = out + ((size_t)(smp * T + row2) * D + h * HD);
      #pragma unroll
      for (int dg = 0; dg < 3; ++dg) {
        int e = dg * 16 + c0;
        float2 ga = __half22float2(__ldg(reinterpret_cast<const half2*>(gp2 + e)));
        float2 gb = __half22float2(__ldg(reinterpret_cast<const half2*>(gp2 + e + 4)));
        *reinterpret_cast<half2*>(op2 + e) = __floats2half2_rn(cl((o8[dg][2] * inv1) * fastSigm(ga.x)), cl((o8[dg][3] * inv1) * fastSigm(ga.y)));
        *reinterpret_cast<half2*>(op2 + e + 4) = __floats2half2_rn(cl((o8[dg][6] * inv1) * fastSigm(gb.x)), cl((o8[dg][7] * inv1) * fastSigm(gb.y)));
      }
    }
  }
#endif
}
#else
;
#endif

// Fused token attention for HD == 48: 16 queries per block (64 threads, 4 threads per query owning 12 channels = 3 float4s),
// shared-memory key/value tiles of BK = 32 keys, chunked online softmax across key tiles, and fused sigm(g) gating + TY output.
template <class TY = float>
__global__ void __launch_bounds__(64, 8)
tokenAttention48K(const float* __restrict__ qkvg, const float* __restrict__ qBias,
                  const float* __restrict__ bias, const int* __restrict__ keyMask,
                  TY* __restrict__ out, int T, int heads)
#if LF_OWN(0)
{
  constexpr int BQ = 16, BK = 32, HD = 48;
  const int qiLocal = threadIdx.x >> 2, part = threadIdx.x & 3;
  const int qi = blockIdx.x * BQ + qiLocal, h = blockIdx.y, smp = blockIdx.z;
  const int D = heads * HD;
  __shared__ float4 sk4[BK][12], sv4[BK][12];
  __shared__ int sm[BK];
  float q[12];
  const float scale = 1.f / sqrtf(48.f);
  if (qi < T) {
    const float4* qp4 = reinterpret_cast<const float4*>(qkvg + ((size_t)(smp * T + qi) * 4 * D + h * HD)) + part * 3;
    const float4* qb4 = reinterpret_cast<const float4*>(qBias + h * HD) + part * 3;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
      float4 qv = __ldg(qp4 + m), bv = __ldg(qb4 + m);
      q[m * 4 + 0] = qv.x + bv.x;
      q[m * 4 + 1] = qv.y + bv.y;
      q[m * 4 + 2] = qv.z + bv.z;
      q[m * 4 + 3] = qv.w + bv.w;
    }
  } else {
    #pragma unroll
    for (int d = 0; d < 12; ++d) q[d] = 0.f;
  }
  float mx = -INFINITY, sum = 0.f, acc[12];
  #pragma unroll
  for (int d = 0; d < 12; ++d) acc[d] = 0.f;
  const float* bRow = (qi < T) ? (bias + ((size_t)h * T + qi) * T) : nullptr;
  for (int k0 = 0; k0 < T; k0 += BK) {
    const int kLim = min(BK, T - k0);
    for (int idx = threadIdx.x; idx < kLim * 12; idx += 64) {
      int kj = idx / 12, d4 = idx - kj * 12;
      int ka = k0 + kj;
      bool ok = __ldg(keyMask + ka) != 0;
      const float4* kv4 = ok ? reinterpret_cast<const float4*>(qkvg + ((size_t)(smp * T + ka) * 4 * D + h * HD)) : nullptr;
      sk4[kj][d4] = ok ? __ldg(kv4 + (D >> 2) + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
      sv4[kj][d4] = ok ? __ldg(kv4 + (2 * D >> 2) + d4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (threadIdx.x < kLim) sm[threadIdx.x] = __ldg(keyMask + k0 + threadIdx.x);
    __syncthreads();
    int kj = 0;
    for (; kj + 8 <= kLim; kj += 8) {
      float l8[8];
      float nm = mx;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        int j = kj + u;
        float4 k0v = sk4[j][part * 3 + 0];
        float4 k1v = sk4[j][part * 3 + 1];
        float4 k2v = sk4[j][part * 3 + 2];
        float l = q[0] * k0v.x + q[1] * k0v.y + q[2] * k0v.z + q[3] * k0v.w
                + q[4] * k1v.x + q[5] * k1v.y + q[6] * k1v.z + q[7] * k1v.w
                + q[8] * k2v.x + q[9] * k2v.y + q[10] * k2v.z + q[11] * k2v.w;
        l += __shfl_xor_sync(~0u, l, 1);
        l += __shfl_xor_sync(~0u, l, 2);
        l *= scale;
        float bVal = bRow ? __ldg(bRow + k0 + j) : 0.f;
        l = sm[j] ? l + bVal : -INFINITY;
        l8[u] = l;
        nm = fmaxf(nm, l);
      }
      if (nm > mx) {
        float f = (mx == -INFINITY) ? 0.f : expf(mx - nm);
        sum *= f;
        #pragma unroll
        for (int d = 0; d < 12; ++d) acc[d] *= f;
        mx = nm;
      }
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        int j = kj + u;
        float e = (l8[u] == -INFINITY) ? 0.f : expf(l8[u] - mx);
        sum += e;
        float4 v0v = sv4[j][part * 3 + 0];
        float4 v1v = sv4[j][part * 3 + 1];
        float4 v2v = sv4[j][part * 3 + 2];
        acc[0]  += e * v0v.x; acc[1]  += e * v0v.y; acc[2]  += e * v0v.z; acc[3]  += e * v0v.w;
        acc[4]  += e * v1v.x; acc[5]  += e * v1v.y; acc[6]  += e * v1v.z; acc[7]  += e * v1v.w;
        acc[8]  += e * v2v.x; acc[9]  += e * v2v.y; acc[10] += e * v2v.z; acc[11] += e * v2v.w;
      }
    }
    for (; kj < kLim; ++kj) {
      float4 k0v = sk4[kj][part * 3 + 0];
      float4 k1v = sk4[kj][part * 3 + 1];
      float4 k2v = sk4[kj][part * 3 + 2];
      float l = q[0] * k0v.x + q[1] * k0v.y + q[2] * k0v.z + q[3] * k0v.w
              + q[4] * k1v.x + q[5] * k1v.y + q[6] * k1v.z + q[7] * k1v.w
              + q[8] * k2v.x + q[9] * k2v.y + q[10] * k2v.z + q[11] * k2v.w;
      l += __shfl_xor_sync(~0u, l, 1);
      l += __shfl_xor_sync(~0u, l, 2);
      l *= scale;
      float bVal = bRow ? __ldg(bRow + k0 + kj) : 0.f;
      l = sm[kj] ? l + bVal : -INFINITY;
      float nm = fmaxf(mx, l);
      float f = (nm == -INFINITY || mx == -INFINITY) ? 0.f : expf(mx - nm);
      float e = (l == -INFINITY) ? 0.f : expf(l - nm);
      sum = sum * f + e;
      mx = nm;
      float4 v0v = sv4[kj][part * 3 + 0];
      float4 v1v = sv4[kj][part * 3 + 1];
      float4 v2v = sv4[kj][part * 3 + 2];
      acc[0]  = acc[0]  * f + e * v0v.x; acc[1]  = acc[1]  * f + e * v0v.y;
      acc[2]  = acc[2]  * f + e * v0v.z; acc[3]  = acc[3]  * f + e * v0v.w;
      acc[4]  = acc[4]  * f + e * v1v.x; acc[5]  = acc[5]  * f + e * v1v.y;
      acc[6]  = acc[6]  * f + e * v1v.z; acc[7]  = acc[7]  * f + e * v1v.w;
      acc[8]  = acc[8]  * f + e * v2v.x; acc[9]  = acc[9]  * f + e * v2v.y;
      acc[10] = acc[10] * f + e * v2v.z; acc[11] = acc[11] * f + e * v2v.w;
    }
    __syncthreads();
  }
  if (qi < T) {
    float inv = !(sum <= 0.f) ? 1.f / sum : 0.f;
    const float4* gp4 = reinterpret_cast<const float4*>(qkvg + ((size_t)(smp * T + qi) * 4 * D + 3 * D + h * HD)) + part * 3;
    TY* outPart = out + ((size_t)(smp * T + qi) * D + h * HD) + part * 12;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
      float4 gv = __ldg(gp4 + m);
      storeVec4<TY>(outPart, m,
                    (acc[m * 4 + 0] * inv) * sigm(gv.x),
                    (acc[m * 4 + 1] * inv) * sigm(gv.y),
                    (acc[m * 4 + 2] * inv) * sigm(gv.z),
                    (acc[m * 4 + 3] * inv) * sigm(gv.w));
    }
  }
}
#else
;
#endif

// bias + key mask + softmax over the last axis of [H, T, T] logits, in place; a warp a row
__global__ void softmaxBiasK(float* logits, const float* bias, const int* keyMask, size_t rows, int T)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* l = logits + row * T; const float* b = bias + row * T;
  float mx = -INFINITY;
  for (int j = lane; j < T; j += 32) { float v = keyMask[j] ? l[j] + b[j] : -INFINITY; l[j] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float s = 0;
  for (int j = lane; j < T; j += 32) { float e = (l[j] == -INFINITY) ? 0.f : expf(l[j] - mx); l[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float inv = !(s <= 0.f) ? 1.f / s : 0.f;
  for (int j = lane; j < T; j += 32) l[j] *= inv;
}
#else
;
#endif
// AttentionPairBias over all T tokens of each of `samples` stacked samples: qkvg [samples * T, 4D] (q, k, v, g),
// bias [H, T, T] shared; out [samples * T, D] (already gated by sigm(g))
template <class TY = float>
inline void tokenAttention(const float* qkvg, const float* qBias, const float* bias, TY* out, int T, int D, int heads,
                           int samples = 1) {
  const int HD = D / heads;
  if (HD == 48 && (((uintptr_t)qkvg | (uintptr_t)qBias) & 15) == 0 && (((uintptr_t)out & 7) == 0)) {
    dim3 grid((unsigned)((T + 15) / 16), (unsigned)heads, (unsigned)samples);
    tokenAttention48K<TY><<<grid, 64, 0, STREAM>>>(qkvg, qBias, bias, Idev("token_pad_mask"), out, T, heads);
    return;
  }
  size_t R = (size_t)samples * T;
  float* q = scratch<float>("be2.ta.q", R * D);
  float* g = scratch<float>("be2.ta.g", R * D);
  float* o = std::is_same_v<TY, float> ? reinterpret_cast<float*>(out) : scratch<float>("be2.ta.o", R * D);
  CK(cudaMemcpy2DAsync(q, D * 4, qkvg, 4 * D * 4, D * 4, R, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpy2DAsync(g, D * 4, qkvg + 3 * D, 4 * D * 4, D * 4, R, cudaMemcpyDeviceToDevice, STREAM));
  addBiasRows(q, qBias, R, D);
  float* logits = scratch<float>("be2.ta.logits", (size_t)heads * T * T);
  const float alpha = 1.f / sqrtf((float)HD), zero = 0.f, one = 1.f;
  for (int s = 0; s < samples; ++s) {
    const float* qs = q + (size_t)s * T * D; const float* kv = qkvg + (size_t)s * T * 4 * D;
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &alpha, kv + D, 4 * D, HD, qs, D, HD, &zero,
                                 logits, T, (long long)T * T, heads));
    softmaxBiasK<<<(unsigned)(((size_t)heads * T + 7) / 8), 256, 0, STREAM>>>(logits, bias, Idev("token_pad_mask"),
                                                                              (size_t)heads * T, T);
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one, kv + 2 * D, 4 * D, HD, logits, T,
                                 (long long)T * T, &zero, o + (size_t)s * T * D, D, HD, heads));
  }
  size_t nrd = R * D;
  if constexpr (std::is_same_v<TY, half>) {
    sigmoidMulToK<<<blocks(nrd), 256, 0, STREAM>>>(o, g, out, nrd);
  } else {
    sigmoidMulK<<<blocks(nrd), 256, 0, STREAM>>>(o, g, out, nrd);
  }
}

// ---------------------------------------------------------------- the conditioned transformer layer
// ConditionedTransformerLayer (adaLN-Zero), in place on x [R, D]:
//   cond = cond_2(silu(LN(c))) -> alpha_a, beta_a, gamma_a, alpha_m, beta_m, gamma_m
//   x += gamma_a * attention((1 + alpha_a) LN(x) + beta_a);  x += gamma_m * transition((1 + alpha_m) LN(x) + beta_m)
// `windowed`: the sliding-window atom attention over the windowed pair's bias; else the full token attention over
// [H, T, T]. `att` names the attention's parameters, `l` the layer of a stacked module (-1: unstacked).
// 🔴 THE CONDITIONING IS COMPUTED ON ITS OWN ROWS AND MAPPED: it has Rc rows and `map` sends each of x's R rows to
// one (null: the identity). The denoiser's atom stream is conditioned on its token's row of the single conditioning
// broadcast to atoms, so its cond_2 is the same for every atom of a token - and every sample of a step: computed once
// a token rather than once an atom of every sample, and exact, because a broadcast row is the row. (A padding atom
// reads the trailing zero row T; nothing reads a padding atom's result.)
struct CondLayer { std::string p, att; int l; bool windowed; int heads; };
inline const float* lw(const CondLayer& L, const std::string& n) { return L.l < 0 ? P(L.p + n) : PL(L.p + n, L.l); }
inline const float* lwOpt(const CondLayer& L, const std::string& n) {
  return L.l < 0 ? Popt(L.p + n) : PLopt(L.p + n, L.l);
}
// a layer's conditioning, [Rc, 6D]
inline float* layerCond(const CondLayer& L, const float* c, int Rc, int Cc, int D, const char* name) {
  float* cond = scratch<float>(name, (size_t)Rc * 6 * D);
  if (GEMM_HALF && Cc >= 16 && 6 * D >= 16) {
    half* cnh = scratch<half>("be2.cl.cnh", (size_t)Rc * Cc);
    lnTo<half, true>(c, cnh, Rc, Cc, lw(L, "cond_0/weight"), lwOpt(L, "cond_0/bias"));
    linearPre<half>(cnh, halfMirror<half>(lw(L, "cond_2/weight"), (size_t)6 * D * Cc), cond, Rc, Cc, 6 * D);
  } else {
    float* cn = scratch<float>("be2.cl.cn", (size_t)Rc * Cc);
    lnTo<float, true>(c, cn, Rc, Cc, lw(L, "cond_0/weight"), lwOpt(L, "cond_0/bias"));
    linear(cn, lw(L, "cond_2/weight"), cond, Rc, Cc, 6 * D);
  }
  if (const float* b = lwOpt(L, "cond_2/bias")) addBiasRows(cond, b, Rc, 6 * D);
  return cond;
}
// the layer on x [R, D] (samples stacked, `perSample` rows each), its conditioning rows `cond` reached through `map`
// GEMM_HALF: every GEMM input written in f16 by the kernel before it (adaLN, the gated attention output)
inline void condLayerHalf(const CondLayer& L, float* x, int R, int D, const float* cond, const int* map, const float* bias,
                          int perSample, float* tOut = nullptr,
                          const float* preH = nullptr, const float* preGate = nullptr, int preLdg = 0,
                          half* preAdaLn = nullptr,
#if LF_BE2_DENSE90
                          const StepParamsDev* stepP = nullptr, size_t condStride = 0, size_t preGateStride = 0,
                          const half* bias16 = nullptr, int bias16Stride = 0) {
#else
                          const StepParamsDev* stepP = nullptr, size_t condStride = 0, size_t preGateStride = 0) {
#endif
  const std::string a = L.att;
  half* hh = preAdaLn ? preAdaLn : scratch<half>("be2.cl.hh", (size_t)R * D);
  if (!preAdaLn) {
    if (preH) adaLnGatedAdd<half>(x, preH, preGate, hh, R, D, cond, cond + D, 6 * D, map, preLdg, stepP, L.l, condStride, preGateStride);
    else adaLn<half>(x, hh, R, D, cond, cond + D, 6 * D, 0, 1.f, map);
  }
  half* qkvg = scratch<half>("be2.cl.qkvh", (size_t)R * 4 * D);
  const half* wQkvg = stackedMirror2<half>(lw(L, a + "proj_qkv/weight"), (size_t)3 * D * D,
                                           lw(L, a + "proj_g/weight"), (size_t)D * D);
  linearPre<half, half>(hh, wQkvg, qkvg, R, D, 4 * D);
  if (L.windowed) {
#if LF_BE2_ATTN_SM80
    const int S = perSample > 0 ? R / perSample : 0;
    if (be2_attn80::acceptsDevice(ccOf()) && D == L.heads * 32 && perSample > 0 && R == S * perSample &&
        be2_attn80::launchWindow(qkvg, lw(L, a + "proj_q_bias"), bias, Idev("atom_pad_mask"), hh,
                                 perSample, L.heads, S, ccOf(), STREAM)) {
    } else
#endif
    if (m8Runnable()) {
      windowAttentionMMAKM8<<<dim3(R / WQ, L.heads), 64, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                                    Idev("atom_pad_mask"), hh, perSample, L.heads);
    } else {
      windowAttentionMMAK<<<dim3(R / WQ, L.heads), 64, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                                    Idev("atom_pad_mask"), hh, perSample, L.heads);
    }
  }
#if LF_BE2_DENSE90
  else if (bias16 != nullptr) {
    if (!be2_tok90::launchToken48(qkvg, lw(L, a + "proj_q_bias"), bias16, bias16Stride,
                                  Idev("token_pad_mask"), hh, perSample, L.heads, R / perSample,
                                  capturingNow(), STREAM)) {
      lfFailJob("BioEmu2: Hopper dense90 token attention launch failed");
    }
  }
#endif
#if LF_BE2_ATTN_SM80
  else if (be2_attn80::acceptsDevice(ccOf()) && D == L.heads * 48 && perSample > 0 && (R % perSample) == 0 &&
           be2_attn80::launchToken48(qkvg, lw(L, a + "proj_q_bias"), bias, Idev("token_pad_mask"), hh,
                                     perSample, L.heads, R / perSample, ccOf(), STREAM)) {
  }
#endif
  else {
    dim3 grid((unsigned)((perSample + 31) / 32), (unsigned)L.heads, (unsigned)(R / perSample));
#if LF_BE2_KV64
    // Require two pairs of nonempty 32-query tiles per SM even on a 148-SM card.
    if ((size_t)(grid.x / 2) * grid.y * grid.z >= 2 * 148) {
      grid.x = (grid.x + 1) / 2;
      if (m8Runnable()) {
        tokenAttention48MMAKM8<64><<<grid, 128, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                             Idev("token_pad_mask"), hh, perSample, L.heads);
      } else {
        tokenAttention48MMAK<64><<<grid, 128, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                           Idev("token_pad_mask"), hh, perSample, L.heads);
      }
    } else
#endif
    {
      if (m8Runnable()) {
        tokenAttention48MMAKM8<32><<<grid, 64, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                            Idev("token_pad_mask"), hh, perSample, L.heads);
      } else {
        tokenAttention48MMAK<32><<<grid, 64, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                          Idev("token_pad_mask"), hh, perSample, L.heads);
      }
    }
  }
#if defined(LF_BE2_FUSED_OUT_SM90) && LF_BE2_FUSED_OUT_SM90
  if (hopperKernels() && D == be2_fused_out90::D_ATOM && R > 0) {
    const std::string tp = L.p + "transition/";
    const int I = L.l < 0 ? dimP(tp + "fc1/weight", 0) : dimP(tp + "fc1/weight", 1);
    const int Co = L.l < 0 ? dimP(tp + "fc3/weight", 0) : dimP(tp + "fc3/weight", 1);
    if (be2_fused_out90::canDispatchPost((size_t)R, D, I, Co) && be2_fused_out90::ready(capturingNow())) {
      static_assert(offsetof(StepParamsDev, stepBatch) == offsetof(StepParamsDev, stepIdx) + sizeof(int),
                    "StepParamsDev stepIdx/stepBatch must remain adjacent ints");
      const int* fo90StepIdx = stepP ? &stepP->stepIdx : nullptr;
      const half* wO = halfMirror<half>(lw(L, a + "proj_o/weight"), (size_t)D * D);
      const half* w12 = interleavedSwigluMirror(lw(L, "transition/fc1/weight"), lw(L, "transition/fc2/weight"), I, D);
      const half* w3 = halfMirror<half>(lw(L, "transition/fc3/weight"), (size_t)Co * I);
      if (be2_fused_out90::launchPostMega(hh, wO, x, cond, map, w12, w3, tOut,
                                          (size_t)R, D, I, Co, fo90StepIdx, L.l, condStride,
                                          capturingNow(), STREAM)) {
        return;
      }
    }
  }
#endif
  float* h = scratch<float>("be2.cl.h", (size_t)R * D);
  linearPre<half>(hh, halfMirror<half>(lw(L, a + "proj_o/weight"), (size_t)D * D), h, R, D, D);
  adaLnGatedAdd<half>(x, h, cond + 2 * D, hh, R, D, cond + 3 * D, cond + 4 * D, 6 * D, map, 0, stepP, L.l, condStride, 0);
  float* t = tOut ? tOut : scratch<float>("be2.cl.t", (size_t)R * D);
  transitionHalf(nullptr, hh, t, R, D, L.p + "transition/", L.l, false, false, 0);
  if (!tOut) gatedAdd(x, t, cond + 5 * D, R, D, 6 * D, map);
}
inline void condLayer(const CondLayer& L, float* x, int R, int D, const float* cond, const int* map, const float* bias,
                      int perSample, float* tOut = nullptr,
                      const float* preH = nullptr, const float* preGate = nullptr, int preLdg = 0,
                      half* preAdaLn = nullptr,
#if LF_BE2_DENSE90
                      const StepParamsDev* stepP = nullptr, size_t condStride = 0, size_t preGateStride = 0,
                      const half* bias16 = nullptr, int bias16Stride = 0) {
#else
                      const StepParamsDev* stepP = nullptr, size_t condStride = 0, size_t preGateStride = 0) {
#endif
#if LF_BE2_DENSE90
  if (GEMM_HALF) { condLayerHalf(L, x, R, D, cond, map, bias, perSample, tOut, preH, preGate, preLdg, preAdaLn, stepP, condStride, preGateStride, bias16, bias16Stride); return; }
#else
  if (GEMM_HALF) { condLayerHalf(L, x, R, D, cond, map, bias, perSample, tOut, preH, preGate, preLdg, preAdaLn, stepP, condStride, preGateStride); return; }
#endif
  float* h = scratch<float>("be2.cl.h", (size_t)R * D);
  if (preH) adaLnGatedAdd<float>(x, preH, preGate, h, R, D, cond, cond + D, 6 * D, map, preLdg);
  else adaLn(x, h, R, D, cond, cond + D, 6 * D, 0, 1.f, map);
  float* qkvg = scratch<float>("be2.cl.qkv", (size_t)R * 4 * D);
  float* o = scratch<float>("be2.cl.o", (size_t)R * D);
  const std::string a = L.att;
  const float* wQkvg = stackedMirror2<float>(lw(L, a + "proj_qkv/weight"), (size_t)3 * D * D,
                                             lw(L, a + "proj_g/weight"), (size_t)D * D);
  linear(h, wQkvg, qkvg, R, D, 4 * D);
  if (L.windowed) {
    if (D / L.heads != 32) { fprintf(stderr, "BioEmu2: an atom head of %d (this port is written for 32)\n", D / L.heads); lfExit(1); }
    windowAttention4K<32, float><<<dim3(R / WQ, L.heads), WQ * 4, 0, STREAM>>>(qkvg, lw(L, a + "proj_q_bias"), bias,
                                                                               Idev("atom_pad_mask"), o, perSample, L.heads);
  } else {
    tokenAttention<float>(qkvg, lw(L, a + "proj_q_bias"), bias, o, perSample, D, L.heads, R / perSample);
  }
  linear(o, lw(L, a + "proj_o/weight"), h, R, D, D);
  adaLnGatedAdd<float>(x, h, cond + 2 * D, o, R, D, cond + 3 * D, cond + 4 * D, 6 * D, map);
  float* t = tOut ? tOut : scratch<float>("be2.cl.t", (size_t)R * D);
  transition(o, t, R, D, L.p + "transition/", L.l, false, false);
  if (!tOut) gatedAdd(x, t, cond + 5 * D, R, D, 6 * D, map);
}
// ...on its own conditioning, a row of c a row of x (the input embedder's)
inline void condLayer(const CondLayer& L, float* x, int R, int D, const float* c, int Cc, const float* bias) {
  float* cond = layerCond(L, c, R, Cc, D, "be2.cl.cond");
  condLayer(L, x, R, D, cond, nullptr, bias, R);
}

}  // namespace be2

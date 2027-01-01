// msapwa90_outtrans.cuh - Fused Hopper (sm_90a) MSA output projection + Cm=64 SwiGLU transition.
// Eliminates the full [S, n, 64] f32 msa write + read HBM3e round-trip between msaOut{8,16}K<64>
// and tr90::trans64_90K<3>, keeping the post-residual row in registers through 2-pass FP32
// LayerNorm and accumulating W2 directly into the same m[32] accumulator.
#pragma once

#ifndef LF_MPWA_OUT_TRANS64
#define LF_MPWA_OUT_TRANS64 1
#endif

#if LF_MPWA_OUT_TRANS64 != 0 && LF_MPWA_OUT_TRANS64 != 1
#error "LF_MPWA_OUT_TRANS64 must be 0 or 1"
#endif

#ifndef LF_MPWA_OT16_COALESCE
#define LF_MPWA_OT16_COALESCE 1
#endif
#if LF_MPWA_OT16_COALESCE != 0 && LF_MPWA_OT16_COALESCE != 1
#error "LF_MPWA_OT16_COALESCE must be 0 or 1"
#endif

#if LF_MPWA_OUT_TRANS64

namespace mpwa90 {

struct PwaParams16;

struct OutTransParams {
  CUtensorMap m1;       // W1 K-major f16 [512 (2*I)][64 (C)], box {64, 64}, SW128B
  CUtensorMap m2;       // W2 K-major f16 [64 (C)][256 (I)],   box {64, 64}, SW128B
  const float* gamma;   // [64] inputLayerNormScale
  const float* beta;    // [64] inputLayerNormOffset
};

constexpr int OUT_TRANS_NW = 3;
constexpr int OUT_TRANS_SMEM8  = 1024 + 16384 + 98304 + OUT_TRANS_NW * 16384 + 576;
constexpr int OUT_TRANS_SMEM16 = 1024 + 32768 + 98304 + OUT_TRANS_NW * 16384 + 576;
static_assert(OUT_TRANS_SMEM8 <= 232448 && OUT_TRANS_SMEM16 <= 232448, "msaOutTrans64 SMEM");

inline int outTransGrid(int sm, int sc, int n) {
  const size_t tiles = LF_MPWA_FLAT_OUT ? (((size_t)sc * n + 63) >> 6)
                                        : ((size_t)sc * (((size_t)n + 63) >> 6));
  return (int)std::min<size_t>((size_t)sm, (tiles + OUT_TRANS_NW - 1) / OUT_TRANS_NW);
}

#if !defined(LF_AF3_MAIN_TU)
#if LF_MPWA90
template <int N>
MP90_DEVI void ot_fence_f32(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

MP90_DEVI void ot_fence_u32_4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

MP90_DEVI void ot_chain4_f16(float (&acc)[32], uint32_t x0U, uint32_t wU) {
  wgmma_ss_n64k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(wU));
  wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(wU + 32));
  wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(wU + 64));
  wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(wU + 96));
}

template <int OFF>
MP90_DEVI void ot_mma_rs_n64k16_f16(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}

MP90_DEVI void ot_transition64_inplace(float (&m)[32], uint8_t* myX0, uint32_t x0U,
                                       uint32_t sW1aU, uint32_t sW1bU, uint32_t sW2U,
                                       const float* sG, const float* sB,
                                       int wg, int wiw, int g, int tig) {
  // Phase 2: exact 2-pass FP32 LayerNorm over 64 channels in registers (4 lanes tig=0..3 hold all 64).
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    s0 += m[k * 4 + 0] + m[k * 4 + 1];
    s1 += m[k * 4 + 2] + m[k * 4 + 3];
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float mean0 = s0 * (1.f / 64.f), mean1 = s1 * (1.f / 64.f);

  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d0 = m[k * 4 + 0] - mean0, d1 = m[k * 4 + 1] - mean0;
    const float d2 = m[k * 4 + 2] - mean1, d3 = m[k * 4 + 3] - mean1;
    ss0 = fmaf(d0, d0, fmaf(d1, d1, ss0));
    ss1 = fmaf(d2, d2, fmaf(d3, d3, ss1));
  }
  ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
  ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
  const float rstd0 = rsqrtf(ss0 * (1.f / 64.f) + 1e-5f);
  const float rstd1 = rsqrtf(ss1 * (1.f / 64.f) + 1e-5f);

  const int r0Loc = wiw * 16 + g, r1Loc = r0Loc + 8;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = k * 8 + tig * 2;
    const float2 gm = *reinterpret_cast<const float2*>(sG + c);
    const float2 bt = *reinterpret_cast<const float2*>(sB + c);
    const uint32_t h0 = pack_h2(fmaf((m[k * 4 + 0] - mean0) * rstd0, gm.x, bt.x),
                                fmaf((m[k * 4 + 1] - mean0) * rstd0, gm.y, bt.y));
    const uint32_t h1 = pack_h2(fmaf((m[k * 4 + 2] - mean1) * rstd1, gm.x, bt.x),
                                fmaf((m[k * 4 + 3] - mean1) * rstd1, gm.y, bt.y));
    *reinterpret_cast<uint32_t*>(myX0 + sw128(r0Loc, k) + tig * 4) = h0;
    *reinterpret_cast<uint32_t*>(myX0 + sw128(r1Loc, k) + tig * 4) = h1;
  }
  fence_proxy_async();
  named_bar_sync(1 + wg, 128);

  // Phase 3: SwiGLU W1a/W1b -> W2 accumulated directly into m[32] (scaleD=1).
  float a[32], b[32];
  ot_fence_f32<32>(m);
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    wgmma_fence();
    ot_chain4_f16(a, x0U, sW1aU + (uint32_t)(j * 8192));
    wgmma_commit();
    wgmma_fence();
    ot_chain4_f16(b, x0U, sW1bU + (uint32_t)(j * 8192));
    wgmma_commit();
    wgmma_wait1();
    ot_fence_f32<32>(a);
#pragma unroll
    for (int e = 0; e < 32; ++e) { a[e] *= sigm1(a[e]); }
    wgmma_wait0();
    ot_fence_f32<32>(b);
    uint32_t hf[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int c0 = 2 * s, c1 = 2 * s + 1;
      hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
      hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
      hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
      hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
    }
    wgmma_fence();
    {
      const uint64_t d3 = desc_sw128(sW2U + (uint32_t)(j * 8192));
      const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
      ot_mma_rs_n64k16_f16<0>(m, hf[0], lo, hi);
      ot_mma_rs_n64k16_f16<32>(m, hf[1], lo, hi);
      ot_mma_rs_n64k16_f16<64>(m, hf[2], lo, hi);
      ot_mma_rs_n64k16_f16<96>(m, hf[3], lo, hi);
    }
    wgmma_commit();
    wgmma_wait0();
#pragma unroll
    for (int s = 0; s < 4; ++s) { ot_fence_u32_4(hf[s]); }
  }
  ot_fence_f32<32>(m);
}
#endif  // LF_MPWA90

__global__ void __launch_bounds__(OUT_TRANS_NW * 128, 1)
msaOutTrans8K(const uint8_t* __restrict__ out8, const uint8_t* __restrict__ WoutSw,
              float* __restrict__ msa, const float* __restrict__ dInvScale,
              const __grid_constant__ OutTransParams tp, int S, int n)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int CM = 64, D = 32, WBYTES = CM * 256, WHALF = CM * 128;
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (smem_u32(sm_raw) & 1023u)) & 1023u);
  uint8_t* sW   = sm;                   // 16 KB (WoutSw e4m3 SW128B)
  uint8_t* sW1a = sW + WBYTES;          // 32 KB (4 slices x 8 KB f16 SW128B)
  uint8_t* sW1b = sW1a + 32768;         // 32 KB
  uint8_t* sW2  = sW1b + 32768;         // 32 KB
  uint8_t* sX   = sW2 + 32768;          // OUT_TRANS_NW * 16 KB
  float* sG     = reinterpret_cast<float*>(sX + OUT_TRANS_NW * 16384);
  float* sB     = sG + CM;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(sB + CM);

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const float wScale = *dInvScale;

  for (int i = tid; i < WBYTES / 16; i += OUT_TRANS_NW * 128)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  if (tid < CM) { sG[tid] = tp.gamma[tid]; sB[tid] = tp.beta[tid]; }
  if (tid == 0) {
    mbar_init(wBar, 1);
    fence_barrier_init();
    mbar_expect(wBar, 98304u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      tma_load_2d(sW1a + j * 8192, &tp.m1, wBar, 0, j * 64);
      tma_load_2d(sW1b + j * 8192, &tp.m1, wBar, 0, 256 + j * 64);
      tma_load_2d(sW2  + j * 8192, &tp.m2, wBar, j * 64, 0);
    }
  }
  fence_proxy_async();
  __syncthreads();
  mbar_wait(wBar, 0);
  __syncthreads();

  uint8_t* myX0 = sX + wg * 16384;
  uint8_t* myX1 = myX0 + 8192;
  const uint32_t x0U = smem_u32(myX0), x1U = smem_u32(myX1);
  const uint32_t w0U = smem_u32(sW),   w1U = smem_u32(sW + WHALF);
  const uint32_t sW1aU = smem_u32(sW1a), sW1bU = smem_u32(sW1b), sW2U = smem_u32(sW2);
  const OutTiles tiles(S, n);
  const int nWGs = gridDim.x * OUT_TRANS_NW;
  const int wgId = blockIdx.x * OUT_TRANS_NW + wg;
  const int rLd = ltid >> 1, halfD = ltid & 1;

  for (OutRow tile = wgId; tile < tiles.count; tile += nWGs) {
    const int s = tiles.seq(tile);
    const OutRow j0 = tiles.start(tile);
    const bool okLd = (j0 + rLd) < tiles.limit;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)h * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX0 + sw128(rLd, h * 2 + halfD)) = v;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)(h + 4) * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX1 + sw128(rLd, h * 2 + halfD)) = v;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float m[32];
    wgmma_fence();
    wgmma_ss_n64k32_e4m3<0>(m, desc_sw128(x0U),      desc_sw128(w0U));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x1U),      desc_sw128(w1U));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
    wgmma_ss_n64k32_e4m3<1>(m, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    wgmma_commit();

    // Overlap global msa residual reads with Phase 1 WGMMA.
    const OutRow r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    const bool ok0 = r0 < tiles.limit, ok1 = r1 < tiles.limit;
    float* dst0 = msa + ((size_t)s * n + r0) * CM;
    float* dst1 = msa + ((size_t)s * n + r1) * CM;
    float2 cur0[8], cur1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = k * 8 + tig * 2;
      cur0[k] = ok0 ? *reinterpret_cast<const float2*>(dst0 + c) : make_float2(0.f, 0.f);
      cur1[k] = ok1 ? *reinterpret_cast<const float2*>(dst1 + c) : make_float2(0.f, 0.f);
    }

    wgmma_wait0();
    ot_fence_f32<32>(m);
    named_bar_sync(1 + wg, 128);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m[k * 4 + 0] = ok0 ? fmaf(m[k * 4 + 0], wScale, cur0[k].x) : 0.f;
      m[k * 4 + 1] = ok0 ? fmaf(m[k * 4 + 1], wScale, cur0[k].y) : 0.f;
      m[k * 4 + 2] = ok1 ? fmaf(m[k * 4 + 2], wScale, cur1[k].x) : 0.f;
      m[k * 4 + 3] = ok1 ? fmaf(m[k * 4 + 3], wScale, cur1[k].y) : 0.f;
    }

    ot_transition64_inplace(m, myX0, x0U, sW1aU, sW1bU, sW2U, sG, sB, wg, wiw, g, tig);

    if (ok0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        *reinterpret_cast<float2*>(dst0 + k * 8 + tig * 2) = make_float2(m[k * 4 + 0], m[k * 4 + 1]);
      }
    }
    if (ok1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        *reinterpret_cast<float2*>(dst1 + k * 8 + tig * 2) = make_float2(m[k * 4 + 2], m[k * 4 + 3]);
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif

__global__ void __launch_bounds__(OUT_TRANS_NW * 128, 1)
msaOutTrans16K(const half* __restrict__ out16, const half* __restrict__ WoutSw,
               float* __restrict__ msa, const __grid_constant__ OutTransParams tp, int S, int n)
#if LF_OWN(0)
{
#if LF_MPWA90
  constexpr int CM = 64, D = 32, WBYTES = CM * 256 * 2, WK = CM * 64 * 2;
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (smem_u32(sm_raw) & 1023u)) & 1023u);
  uint8_t* sW   = sm;                   // 32 KB (WoutSw f16 SW128B)
  uint8_t* sW1a = sW + WBYTES;          // 32 KB
  uint8_t* sW1b = sW1a + 32768;         // 32 KB
  uint8_t* sW2  = sW1b + 32768;         // 32 KB
  uint8_t* sX   = sW2 + 32768;          // OUT_TRANS_NW * 16 KB
  float* sG     = reinterpret_cast<float*>(sX + OUT_TRANS_NW * 16384);
  float* sB     = sG + CM;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(sB + CM);

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < WBYTES / 16; i += OUT_TRANS_NW * 128)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  if (tid < CM) { sG[tid] = tp.gamma[tid]; sB[tid] = tp.beta[tid]; }
  if (tid == 0) {
    mbar_init(wBar, 1);
    fence_barrier_init();
    mbar_expect(wBar, 98304u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      tma_load_2d(sW1a + j * 8192, &tp.m1, wBar, 0, j * 64);
      tma_load_2d(sW1b + j * 8192, &tp.m1, wBar, 0, 256 + j * 64);
      tma_load_2d(sW2  + j * 8192, &tp.m2, wBar, j * 64, 0);
    }
  }
  fence_proxy_async();
  __syncthreads();
  mbar_wait(wBar, 0);
  __syncthreads();

  uint8_t* myX0 = sX + wg * 16384;
  uint8_t* myX1 = myX0 + 8192;
  const uint32_t x0U = smem_u32(myX0), x1U = smem_u32(myX1);
  const uint32_t wU  = smem_u32(sW);
  const uint32_t sW1aU = smem_u32(sW1a), sW1bU = smem_u32(sW1b), sW2U = smem_u32(sW2);
  const OutTiles tiles(S, n);
  const int nWGs = gridDim.x * OUT_TRANS_NW;
  const int wgId = blockIdx.x * OUT_TRANS_NW + wg;
#if LF_MPWA_OT16_COALESCE
  const int halfH = (ltid >> 2) & 1, q = ltid & 3;
#else
  const int rLd = ltid >> 1, halfH = ltid & 1;
#endif

  for (OutRow tile = wgId; tile < tiles.count; tile += nWGs) {
    const int s = tiles.seq(tile);
    const OutRow j0 = tiles.start(tile);
#if !LF_MPWA_OT16_COALESCE
    const bool okLd = (j0 + rLd) < tiles.limit;
#endif
    float m[32];

    const OutRow r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    const bool ok0 = r0 < tiles.limit, ok1 = r1 < tiles.limit;
    float* dst0 = msa + ((size_t)s * n + r0) * CM;
    float* dst1 = msa + ((size_t)s * n + r1) * CM;
    float2 cur0[8], cur1[8];

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int hBase = pass * 4;
      const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll 4
#if LF_MPWA_OT16_COALESCE
      // Eight lanes fill one swizzled row, four contiguous vectors per head.
      for (int i = 0; i < 4; ++i) {
        const int rLd = (ltid >> 3) + 16 * i;
        const bool okLd = (j0 + rLd) < tiles.limit;
#else
      for (int q = 0; q < 4; ++q) {
#endif
        const uint4 v0 = okLd ? __ldg(reinterpret_cast<const uint4*>(out16 + (((size_t)(hBase + halfH) * S + s) * n + j0 + rLd) * D + q * 8)) : z;
        const uint4 v1 = okLd ? __ldg(reinterpret_cast<const uint4*>(out16 + (((size_t)(hBase + 2 + halfH) * S + s) * n + j0 + rLd) * D + q * 8)) : z;
        *reinterpret_cast<uint4*>(myX0 + sw128(rLd, halfH * 4 + q)) = v0;
        *reinterpret_cast<uint4*>(myX1 + sw128(rLd, halfH * 4 + q)) = v1;
      }
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);

      const uint32_t w0U = wU + (uint32_t)((pass * 2 + 0) * WK);
      const uint32_t w1U = wU + (uint32_t)((pass * 2 + 1) * WK);
      wgmma_fence();
      if (pass == 0) { wgmma_ss_n64k16_f16<0>(m, desc_sw128(x0U), desc_sw128(w0U)); }
      else           { wgmma_ss_n64k16_f16<1>(m, desc_sw128(x0U), desc_sw128(w0U)); }
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x1U),      desc_sw128(w1U));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
      wgmma_ss_n64k16_f16<1>(m, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
      wgmma_commit();
      if (pass == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int c = k * 8 + tig * 2;
          cur0[k] = ok0 ? *reinterpret_cast<const float2*>(dst0 + c) : make_float2(0.f, 0.f);
          cur1[k] = ok1 ? *reinterpret_cast<const float2*>(dst1 + c) : make_float2(0.f, 0.f);
        }
      }
      wgmma_wait0();
      if (pass == 0) named_bar_sync(1 + wg, 128);
    }

    ot_fence_f32<32>(m);
    named_bar_sync(1 + wg, 128);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      m[k * 4 + 0] = ok0 ? (m[k * 4 + 0] + cur0[k].x) : 0.f;
      m[k * 4 + 1] = ok0 ? (m[k * 4 + 1] + cur0[k].y) : 0.f;
      m[k * 4 + 2] = ok1 ? (m[k * 4 + 2] + cur1[k].x) : 0.f;
      m[k * 4 + 3] = ok1 ? (m[k * 4 + 3] + cur1[k].y) : 0.f;
    }

    ot_transition64_inplace(m, myX0, x0U, sW1aU, sW1bU, sW2U, sG, sB, wg, wiw, g, tig);

    if (ok0) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        *reinterpret_cast<float2*>(dst0 + k * 8 + tig * 2) = make_float2(m[k * 4 + 0], m[k * 4 + 1]);
      }
    }
    if (ok1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        *reinterpret_cast<float2*>(dst1 + k * 8 + tig * 2) = make_float2(m[k * 4 + 2], m[k * 4 + 3]);
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchPwaOutTrans8(bool useResV, int chunks, int gridOut, const PwaParams& pp,
                           const uint8_t* out8, const uint8_t* WoutSw, float* msaC,
                           const float* dInvScale, const OutTransParams& tp,
                           int sc, int n, cudaStream_t stream));
LF_H90_LAUNCH(void tu_launchPwaOutTrans16(bool useResV, bool use4Wg, int chunks, int gridOut, const PwaParams16& pp,
                            const half* out16, const half* WoutSw, float* msaC,
                            const OutTransParams& tp, int sc, int n, cudaStream_t stream));
#endif

}  // namespace mpwa90

#endif  // LF_MPWA_OUT_TRANS64

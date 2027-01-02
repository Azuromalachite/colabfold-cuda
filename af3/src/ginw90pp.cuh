// ginw90pp.cuh - ginw90F16K256's 16-bit writer with 32-bit sums, its two consumer warpgroups taking turns (Hopper, sm_90a): the same
// normalised rows, products and sums, so the same bytes. (ginw90_tu.cu's: after ginw90.cuh.)
//
// ginw90F16K256's warpgroups hold 64 rows each and take every 256-column block together: both multiply, then both store, and the tensor
// cores wait for the stores. Here both read all 128 normalised rows, and take 128-column blocks alternately: one's products run
// while the other stores. (Not at 256 channels, Chai-1's and Protenix-2's: gin256F16W128K in turns is 2-5% faster alone, and no fold was.)
#pragma once
// Separate Q/K/V from gate tiles in the 384-wide, single-CTA half-accumulation form: same bytes. H100 SXM, OpenDDE
// --no-fp8 --approx=2, warm, both orders twice: trunk -0.7, -0.7, -0.6, -0.5% at 400, 600, 1,000, 1,400 tokens.
#ifndef LF_GINW16_RS_OPT
#define LF_GINW16_RS_OPT 1
#endif
#if LF_GINW16_RS_OPT != 0 && LF_GINW16_RS_OPT != 1
#error "LF_GINW16_RS_OPT must be 0 or 1"
#endif
#if LF_GOUT16_GIN_WIDE || LF_GIN256_HACC_ANY
#include "wide_hacc90.cuh"
#endif
#include "bilin_qk16_flags.h"
#if LF_BILINEAR_QK_D16 || LF_GINW16_RS_OPT
#include <type_traits>
#endif
namespace ginw90 {
template <int C> struct LayPP {
  static constexpr int SLOT = 128 * 64 * 2, STGN = 2, NSL = C <= 320 ? 7 : C <= 384 ? 6 : C <= 448 ? 5 : 4;
  static constexpr int W_O = BM * C * 2, STAGE_O = W_O + NSL * SLOT, BAR_O = STAGE_O + NCWG * STGN * STG_BUF, SMEM = BAR_O + 256;
};
static_assert(LayPP<320>::SMEM <= 232448 && LayPP<384>::SMEM <= 232448 && LayPP<448>::SMEM <= 232448 && LayPP<512>::SMEM <= 232448, "ginw90 turns shared memory");

template <int C>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16TurnK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayPP<C>;
  constexpr int KC = C / 64, NB = C / 32, NSL = L::NSL, STGN = L::STGN, SLOT = L::SLOT;     // (NB: 4 C columns in blocks of 128)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t *sX = smem, *sW = smem + L::W_O, *sStage = smem + L::STAGE_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *wFull = bars, *wEmpty = bars + NSL, *order = wEmpty + NSL;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4); }
    mbar_init(order, 4); mbar_init(order + 1, 4);
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b)
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, b == NB ? 2048u : (uint32_t)SLOT);
            tma_load_3d(sW + s * SLOT, b == NB ? &p.tm_o8 : &p.tm_w, wFull + s, 64 * kc, b == NB ? 0 : 128 * b, 0);
          }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0, item = 0, mine = 0;
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(3, 256);      // (the rows are both warpgroups': written again once neither multiplies by them)

    // ---- 8-lane/row LDG.128 -> STS.128 fused bf16 LayerNorm (4 rows/warp in parallel)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[KC][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t h0 = pack_h2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x), fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z), fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x), fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z), fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(3, 256);

    // a block's products over all the channels: `one` is a 64-channel slab's, with the sums' start or without
    auto products = [&](auto one) {
      mbar_wait(order + cw, (mine & 1) ^ (cw == 0 ? 1u : 0u));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int s = (w + kc) % NSL;
        mbar_wait(wFull + s, ((w + kc) / NSL) & 1);
        wgmma_fence();
        one(kc, sW_u + (uint32_t)(s * SLOT));
        wgmma_commit();
        if (kc) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + (w + kc - 1) % NSL); }
        }
      }
      if (lane == 0) { mbar_arrive(order + (1 - cw)); }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w + KC - 1) % NSL); }
      ++mine;
    };
    const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
#pragma unroll 1
    for (int b = b0; b < b1; ++b, ++item, w += KC) {
      if ((int)(item & 1) != cw) continue;
      if (b < NB) {
        float a0[64], a1[64];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk128f16<1>(a0, dx0, dw); chunk128f16<1>(a1, dx1, dw); }
          else         { chunk128f16<0>(a0, dx0, dw); chunk128f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 64; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int ch = h & 1, col0 = 128 * b + 64 * ch;
          const float (&acc)[64] = h < 2 ? a0 : a1;
          const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
          const int gateOff = col0 - 3 * C;
          const float m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
          uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
          ++eb;
          const uint32_t sb_u = smem_u32(sbuf);
          uint32_t hA[8], hB[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * ch + c;
            float f0 = 0.f, f1 = 0.f;
            if (gate) {
              const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
              f0 = bv.x; f1 = bv.y;
            }
            hA[c] = pack_h2(fmaf(acc[4 * cc], m, f0), fmaf(acc[4 * cc + 1], m, f1));
            hB[c] = pack_h2(fmaf(acc[4 * cc + 2], m, f0), fmaf(acc[4 * cc + 3], m, f1));
          }
          if (elect) { tma_wait_read1(); }
          named_bar_sync(bar, 128);
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
          }
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)(row0 + 64 * (h >> 1)), 0); tma_commit(); }
        }
      } else {
        float a0[8], a1[8];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk16f16<1>(a0, dx0, dw); chunk16f16<1>(a1, dx1, dw); }
          else         { chunk16f16<0>(a0, dx0, dw); chunk16f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 8; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        constexpr float L2E = 1.4426950408889634f;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const float (&acc)[8] = rr < 2 ? a0 : a1;
          const size_t row = row0 + 64 * (rr >> 1) + 16 * wiw + g + 8 * (rr & 1);
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
          const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
          const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * (rr & 1) + e]); }
            }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

void launchF16TurnTU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(ginw90F16TurnK<CC>, a, (size_t)LayPP<CC>::SMEM, "ginw90::ginw90F16TurnK<C>");
    ginw90F16TurnK<CC><<<grid, NTHR, LayPP<CC>::SMEM, stream>>>(p);
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

// 16-bit Hopper RS-WGMMA grid-attention input projection for C=384 (both exact FP32-acc and --approx FP16-acc):
// 4-row burst-preloaded LayerNorm -> ldmatrix into A[24][4] in registers -> 2x96 KB weight ring ->
// single-burst m64n128k16 RS-WGMMA + merged 2-barrier 128-col TMA epilogue (0 register spills, byte-exact to
// ginw90F16TurnK<384> and ginw90F16K256<384, true>).
template <int C> struct LayRSH {
  static constexpr int KC = C / 64, K16 = C / 16, NB = C / 32;
#if LF_GIN256_HACC_ANY
  static constexpr int NSLOT = (C == 256) ? 3 : 2, SLOT = 128 * C * 2;
#else
  static constexpr int NSLOT = 2, SLOT = 128 * C * 2;
#endif
  static constexpr int STAGE_O = NSLOT * SLOT, BAR_O = STAGE_O + NCWG * 2 * STG_BUF, SMEM = BAR_O + 128;
};
#if LF_GIN256_HACC_ANY
static_assert(LayRSH<256>::SMEM <= 232448 && LayRSH<320>::SMEM <= 232448 && LayRSH<384>::SMEM <= 232448, "ginw90F16RS128K smem");
#else
static_assert(LayRSH<384>::SMEM <= 232448 && LayRSH<320>::SMEM <= 232448, "ginw90F16RS128K smem");
#endif

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int OFF, int SD>
GW90_DEVI void rsMma128f32(float (&d)[64], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %68, %70;\nmov.b64 db, {lb, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, db, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %68, %70;\nmov.b64 db, {lb, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, db, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int K16, int... I>
GW90_DEVI void rsProduct128F(float (&acc)[64], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma128f32<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma128f32<(I / 4) * 16384 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
GW90_DEVI void tma3McastH(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, 0}], [%2], %5;\n"
               :: "r"(dst), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
GW90_DEVI void mbarArriveRemoteH(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(smem_u32(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}
template <int OFF, int SD>
GW90_DEVI void rsMma128f16h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD>
GW90_DEVI void rsMma16f16(float (&d)[8], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %12, %14;\nmov.b64 db, {lb, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, db, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %12, %14;\nmov.b64 db, {lb, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, db, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int K16, int... I>
GW90_DEVI void rsProduct128H(uint32_t (&acc)[32], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma128f16h<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma128f16h<(I / 4) * 16384 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
template <int K16, int... I>
GW90_DEVI void rsProduct16B(float (&acc)[8], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma16f16<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma16f16<(I / 4) * 2048 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
GW90_DEVI void rsFence4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
GW90_DEVI void rsFence32(uint32_t (&d)[32]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
    "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
    "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]) :: "memory");
}
#endif

#if LF_BILINEAR_QK_D16
template <int C, bool HACC = true, bool CL2 = false, bool QK16 = false>
#else
template <int C, bool HACC = true, bool CL2 = false>
#endif
__global__ void __launch_bounds__(NTHR, 1) ginw90F16RS128K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayRSH<C>;
#if LF_BILINEAR_QK_D16
  constexpr int NQ_COLS = QK16 ? 3 * C : 4 * C;
  constexpr int V0_COL = QK16 ? C : 2 * C;
  constexpr int G0_COL = QK16 ? 2 * C : 3 * C;
  constexpr int KC = L::KC, K16 = L::K16, NB = (NQ_COLS + 127) / 128, NSLOT = L::NSLOT, SLOT = L::SLOT;
#else
  constexpr int KC = L::KC, K16 = L::K16, NB = L::NB, NSLOT = L::NSLOT, SLOT = L::SLOT;
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStage = smem + L::STAGE_O;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* empty = full + NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? ((uint32_t)blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.tiles + 1) / 2) : p.tiles;
  const int nIter = clTiles > clId ? (clTiles - clId + clStride - 1) / clStride : 0;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, CL2 ? 4 : 2); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  const uint32_t smU = smem_u32(smem);
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
#if LF_GIN256_HACC_ANY
      int pSlot = 0; uint32_t pCyc = 0;
      auto nextSlot = [&](int& s, uint32_t& cyc) {
        s = pSlot; cyc = pCyc;
        if constexpr (NSLOT == 2) { pSlot ^= 1; if (pSlot == 0) ++pCyc; }
        else { if (++pSlot == NSLOT) { pSlot = 0; ++pCyc; } }
      };
#else
      uint32_t seq = 0;
      auto nextSlot = [&](int& s, uint32_t& cyc) { s = (int)(seq & 1u); cyc = seq >> 1; ++seq; };
#endif
      for (int t = 0; t < nIter; ++t) {
        const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
        const bool needW = rt0 * BM < p.wRows;
        int s; uint32_t cyc;
        nextSlot(s, cyc);
        if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
        mbar_arrive(full + s);
        if (needW) {
          for (int b = 0; b < NB; ++b) {
            nextSlot(s, cyc);
            if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
            mbar_expect(full + s, (uint32_t)SLOT);
#pragma unroll
            for (int k = 0; k < KC; ++k) {
              if constexpr (CL2) {
                if (rank == 0u) tma3McastH(smU + (uint32_t)(s * SLOT + k * 16384), &p.tm_w, full + s, 64 * k, 128 * b, 3u);
              } else {
                tma_load_3d(smem + s * SLOT + k * 16384, &p.tm_w, full + s, 64 * k, 128 * b, 0);
              }
            }
          }
        }
        if (p.bias) {
          nextSlot(s, cyc);
          if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
          mbar_expect(full + s, (uint32_t)(KC * 2048));
#pragma unroll
          for (int k = 0; k < KC; ++k) {
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(s * SLOT + k * 2048), &p.tm_o8, full + s, 64 * k, 0, 3u);
            } else {
              tma_load_3d(smem + s * SLOT + k * 2048, &p.tm_o8, full + s, 64 * k, 0, 0);
            }
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const unsigned n = (unsigned)p.n;
  auto arriveEmpty = [&](int s) {
    if (elect) {
      mbar_arrive(empty + s);
      if constexpr (CL2) mbarArriveRemoteH(empty + s, peer);
    }
  };
#if LF_GIN256_HACC_ANY
  int cSlot = 0; uint32_t cCyc = 0;
  auto nextCSlot = [&](int& s, uint32_t& cyc) {
    s = cSlot; cyc = cCyc;
    if constexpr (NSLOT == 2) { cSlot ^= 1; if (cSlot == 0) ++cCyc; }
    else { if (++cSlot == NSLOT) { cSlot = 0; ++cCyc; } }
  };
  constexpr bool pf256 = (C == 256 && HACC && !CL2);
  [[maybe_unused]] uint4 rawPf[4][KC];
  auto loadTileRaw = [&](int ti, uint4 (&dst)[4][KC]) {
    const size_t rti0 = CL2 ? ((size_t)(clId + ti * clStride) * 2u) : (size_t)(clId + ti * clStride);
    const size_t rti = CL2 ? (rti0 + (size_t)rank) : rti0;
    const size_t base = rti * BM + 64 * cw + 16 * wiw;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const size_t qq = base + 4 * r + sg;
      size_t src = p.q0 + qq;
      if (p.tr) { const unsigned U = (unsigned)src, a_ = U / n; src = (size_t)(U - a_ * n) * n + a_; }
      const bool ok = qq < p.rows;
      const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
      for (int sl = 0; sl < KC; ++sl) {
        dst[r][sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  if constexpr (pf256) {
    if (nIter > 0) loadTileRaw(0, rawPf);
  }
#else
  uint32_t seq = 0;
#endif
  for (int t = 0; t < nIter; ++t) {
    const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
    const size_t rt = CL2 ? (rt0 + (size_t)rank) : rt0;
    const size_t row0 = rt * BM;
    const size_t wg0 = row0 + 64 * cw;
    const bool needW = rt0 * BM < p.wRows;
    const bool writeW = wg0 < p.wRows;

#if LF_GIN256_HACC_ANY
    int s0First; uint32_t cyc0;
    nextCSlot(s0First, cyc0);
#else
    const int s0First = (int)(seq & 1u);
    const uint32_t cyc0 = seq >> 1; ++seq;
#endif
    mbar_wait(full + s0First, cyc0 & 1u);
    const uint32_t s0U = smU + (uint32_t)(s0First * SLOT);
    {
#if LF_GIN256_HACC_ANY
      uint4 rawLocal[4][KC];
      if constexpr (!pf256) {
        loadTileRaw(t, rawLocal);
      }
      const uint4 (&rawAll)[4][KC] = pf256 ? rawPf : rawLocal;
#else
      uint4 rawAll[4][KC];
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const size_t qq = base + 4 * r + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a_ = U / n; src = (size_t)(U - a_ * n) * n + a_; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          rawAll[r][sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#endif
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint32_t wv[4] = {rawAll[r][sl].x, rawAll[r][sl].y, rawAll[r][sl].z, rawAll[r][sl].w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = bflo(wv[k]), v1 = bfhi(wv[k]);
            s += v0; ss = fmaf(v0, v0, ss);
            s += v1; ss = fmaf(v1, v1, ss);
          }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float rv = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * rv;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + 4 * r + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint4 x = rawAll[r][sl];
          const uint32_t h0 = pack_h2(fmaf(fmaf(bflo(x.x), rv, nmr), g0.x, b0.x), fmaf(fmaf(bfhi(x.x), rv, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(bflo(x.y), rv, nmr), g0.z, b0.z), fmaf(fmaf(bfhi(x.y), rv, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(bflo(x.z), rv, nmr), g1.x, b1.x), fmaf(fmaf(bfhi(x.z), rv, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(bflo(x.w), rv, nmr), g1.z, b1.z), fmaf(fmaf(bfhi(x.w), rv, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(s0U + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    named_bar_sync(bar, 128);
    uint32_t a[K16][4];
    {
      const int row = cw * 64 + 16 * wiw + (lane & 15);
#pragma unroll
      for (int k = 0; k < K16; ++k) {
        const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
        const uint32_t addr = s0U + (uint32_t)((k >> 2) * 16384) + (uint32_t)row * 128u + ((chunk ^ ((uint32_t)row & 7u)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    arriveEmpty(s0First);

#if LF_GINW16_RS_OPT
    // Phase -1 keeps the ordinary column tests, 0 handles Q/K/V and 1 the gate.
    auto epilogue128H = [&](const uint32_t (&accH)[32], int b, auto phase) {
#else
    auto epilogue128H = [&](const uint32_t (&accH)[32], int b) {
#endif
      if (!writeW) return;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
#if LF_GINW16_RS_OPT
      constexpr int part = decltype(phase)::value;
#if LF_BILINEAR_QK_D16
      constexpr int gateCol = G0_COL, valueCol = V0_COL;
      [[maybe_unused]] constexpr bool bytes = !QK16;
#else
      constexpr int gateCol = 3 * C, valueCol = 2 * C;
      [[maybe_unused]] constexpr bool bytes = true;
#endif
      const bool inGate = part < 0 ? colB >= gateCol : part == 1;
      const bool gateB = p.qb != nullptr && inGate;
      const uint32_t vsHB = (!inGate && colB >= valueCol && p.vs != 1.f) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = bytes && p.q8s != 0.f && (inGate || colB < C);
#else
      const bool asE4B = false;
#endif
#else
#if LF_BILINEAR_QK_D16
      const bool gateB = (p.qb != nullptr) && (colB >= G0_COL);
      const uint32_t vsHB = (p.vs != 1.f && colB >= V0_COL && colB < G0_COL) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = !QK16 && (p.q8s != 0.f) && (colB < C || colB >= G0_COL);
#else
      const bool asE4B = false;
#endif
#else
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const uint32_t vsHB = (p.vs != 1.f && colB >= 2 * C && colB < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = (p.q8s != 0.f) && (colB < C || colB >= 3 * C);
#else
      const bool asE4B = false;
#endif
#endif
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
#if LF_BILINEAR_QK_D16
        if constexpr (QK16 && (NQ_COLS % 128 != 0)) { if (col0 >= NQ_COLS) continue; }
#endif
        bool gate = gateB;
        uint32_t vsH = vsHB;
        bool asE4 = asE4B;
#if LF_BILINEAR_QK_D16
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= G0_COL);
          vsH = (p.vs != 1.f && col0 >= V0_COL && col0 < G0_COL) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
          asE4 = !QK16 && (p.q8s != 0.f) && (col0 < C || col0 >= G0_COL);
#endif
        }
        const int gateOff = col0 - G0_COL;
#else
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
          asE4 = (p.q8s != 0.f) && (col0 < C || col0 >= 3 * C);
#endif
        }
        const int gateOff = col0 - 3 * C;
#endif
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          if (gate) {
#if LF_Q16_BYTES
            const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;
#else
            const int gc = 8 * c + 2 * q;
#endif
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
            const uint32_t b2 = pack_h2(bv.x, bv.y);
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oA) : "r"(accH[2 * cc]),     "r"(b2));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oB) : "r"(accH[2 * cc + 1]), "r"(b2));
          } else {
            oA = accH[2 * cc];
            oB = accH[2 * cc + 1];
            if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oA) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oB) : "r"(vsH)); }
          }
        };
#if LF_Q16_BYTES
        if (asE4) {
#if LF_GINW16_RS_OPT
          const float s8 = (part < 0 ? col0 < C : part == 0) ? p.q8s : 16.f;
          const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
#else
          const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
#endif
          auto e4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
            uint16_t u, v;
            asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x0) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x1) : "r"(qs));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(x0)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(x1));
            return (uint32_t)u | ((uint32_t)v << 16);
          };
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t a0, b0, a1, b1;
            getAB(4 * c2 + 0, a0, b0); getAB(4 * c2 + 1, a1, b1);
            const uint32_t w0 = e4(a0, a1), w1 = e4(b0, b1);
            getAB(4 * c2 + 2, a0, b0); getAB(4 * c2 + 3, a1, b1);
            const uint32_t w2 = e4(a0, a1), w3 = e4(b0, b1);
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), w0, w1, w2, w3);
          }
          continue;
        }
#endif
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
#if LF_Q16_BYTES
#if LF_BILINEAR_QK_D16
        if constexpr (!QK16 && (C & 127) != 0) {
#else
        if constexpr ((C & 127) != 0) {
#endif
          const int c0 = colB, c1 = colB + 64;
          const bool e0 = (p.q8s != 0.f) && (c0 < C || c0 >= 3 * C);
          const bool e1 = (p.q8s != 0.f) && (c1 < C || c1 >= 3 * C);
          if (e0) { tma_store_3d(&p.tm_vt, sb0, c0 < C ? c0 : (c0 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb0, c0,                         (int)wg0, 0); }
          if (e1) { tma_store_3d(&p.tm_vt, sb1, c1 < C ? c1 : (c1 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb1, c1,                         (int)wg0, 0); }
        } else if (asE4B) {
#if LF_GINW16_RS_OPT
          const int c0 = (part < 0 ? colB < C : part == 0) ? colB : (colB + 3 * C);
#else
          const int c0 = colB < C ? colB : (colB + 3 * C);
#endif
          tma_store_3d(&p.tm_vt, sb0, c0,      (int)wg0, 0);
          tma_store_3d(&p.tm_vt, sb1, c0 + 64, (int)wg0, 0);
        } else
#endif
        {
          tma_store_3d(&p.tm_o, sb0, colB,      (int)wg0, 0);
#if LF_BILINEAR_QK_D16
          if constexpr (!QK16 || (NQ_COLS % 128 == 0)) {
            tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
          } else {
            if (colB + 64 < NQ_COLS) { tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0); }
          }
#else
          tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
#endif
        }
        tma_commit();
      }
    };

    auto epilogue128F = [&](const float (&acc)[64], int b) {
      if (!writeW) return;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
#if LF_BILINEAR_QK_D16
      const bool gateB = (p.qb != nullptr) && (colB >= G0_COL);
      const float mB = (colB >= V0_COL && colB < G0_COL) ? p.vs : 1.f;
#else
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const float mB = (colB >= 2 * C && colB < 3 * C) ? p.vs : 1.f;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
#if LF_BILINEAR_QK_D16
        if constexpr (QK16 && (NQ_COLS % 128 != 0)) { if (col0 >= NQ_COLS) continue; }
#endif
        bool gate = gateB;
        float m = mB;
#if LF_BILINEAR_QK_D16
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= G0_COL);
          m = (col0 >= V0_COL && col0 < G0_COL) ? p.vs : 1.f;
        }
        const int gateOff = col0 - G0_COL;
#else
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
        }
        const int gateOff = col0 - 3 * C;
#endif
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          float f0 = 0.f, f1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
            f0 = bv.x; f1 = bv.y;
          }
          oA = pack_h2(fmaf(acc[4 * cc], m, f0), fmaf(acc[4 * cc + 1], m, f1));
          oB = pack_h2(fmaf(acc[4 * cc + 2], m, f0), fmaf(acc[4 * cc + 3], m, f1));
        };
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
        tma_store_3d(&p.tm_o, sb0, colB,      (int)wg0, 0);
#if LF_BILINEAR_QK_D16
        if constexpr (!QK16 || (NQ_COLS % 128 == 0)) {
          tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
        } else {
          if (colB + 64 < NQ_COLS) { tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0); }
        }
#else
        tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
#endif
        tma_commit();
      }
    };

    if (needW) {
#if LF_GIN256_HACC_ANY
      [[maybe_unused]] uint32_t ovfPk[2] = {0u, 0u};
#endif
#if LF_GINW16_RS_OPT
      auto runBlock = [&](int b, auto phase) __attribute__((always_inline)) {
#else
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
#endif
#if LF_GIN256_HACC_ANY
        int s; uint32_t cyc; nextCSlot(s, cyc);
#else
        const int s = (int)(seq & 1u); const uint32_t cyc = seq >> 1; ++seq;
#endif
        mbar_wait(full + s, cyc & 1u);
        if constexpr (HACC) {
          uint32_t accH[32];
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          wgmma_fence();
          rsProduct128H<K16>(accH, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgmma_commit();
          if (elect) tma_wait_all();
          wgmma_wait0();
          rsFence32(accH);
#if LF_GIN256_HACC_ANY
          if constexpr (C == 256) {
            tr90::wideHaccPeak(accH, ovfPk);
          }
#endif
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          arriveEmpty(s);
#if LF_GINW16_RS_OPT
          epilogue128H(accH, b, phase);
#else
          epilogue128H(accH, b);
#endif
        } else {
          float acc[64];
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          wgmma_fence();
          rsProduct128F<K16>(acc, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgmma_commit();
          if (elect) tma_wait_all();
          wgmma_wait0();
          fence_regs(acc);
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          arriveEmpty(s);
          epilogue128F(acc, b);
        }
#if LF_GINW16_RS_OPT
      };
      // The producer, both consumers and the optional bias share one sequence.
      // Split on a complete 128-column tile so the ring index never restarts.
#if LF_GIN256_HACC_ANY
#if LF_BILINEAR_QK_D16
      constexpr bool split = (C == 384 && HACC && !CL2 && !QK16) || (C == 256 && HACC && !CL2 && !QK16);
#else
      constexpr bool split = (C == 384 && HACC && !CL2) || (C == 256 && HACC && !CL2);
#endif
#else
#if LF_BILINEAR_QK_D16
      constexpr bool split = C == 384 && HACC && !CL2 && !QK16;
#else
      constexpr bool split = C == 384 && HACC && !CL2;
#endif
#endif
      if constexpr (split) {
        constexpr int firstGate = 3 * C / 128;
#pragma unroll 1
        for (int b = 0; b < firstGate; ++b) runBlock(b, std::integral_constant<int, 0>{});
#if LF_GIN256_HACC_ANY
        if constexpr (pf256) {
          if (t + 1 < nIter) loadTileRaw(t + 1, rawPf);
        }
#endif
#pragma unroll 1
        for (int b = firstGate; b < NB; ++b) runBlock(b, std::integral_constant<int, 1>{});
      } else {
#pragma unroll 1
        for (int b = 0; b < NB; ++b) runBlock(b, std::integral_constant<int, -1>{});
#if LF_GIN256_HACC_ANY
        if constexpr (pf256) {
          if (t + 1 < nIter) loadTileRaw(t + 1, rawPf);
        }
#endif
      }
#else
      }
#if LF_GIN256_HACC_ANY
      if constexpr (pf256) {
        if (t + 1 < nIter) loadTileRaw(t + 1, rawPf);
      }
#endif
#endif
#if LF_GIN256_HACC_ANY
      if constexpr (C == 256 && HACC) {
        if (writeW) {
          const size_t rBase = wg0 + 16 * wiw + g;
          const bool live0 = rBase < p.wRows, live1 = (rBase + 8) < p.wRows;
          tr90::reportWidePeak(ovfPk, live0, live1, p.pvOvf);
        }
      }
#endif
    }
#if LF_GIN256_HACC_ANY
    else {
      if constexpr (pf256) {
        if (t + 1 < nIter) loadTileRaw(t + 1, rawPf);
      }
    }
#endif

    if (p.bias) {
      float accB[8];
#if LF_GIN256_HACC_ANY
      int s; uint32_t cyc; nextCSlot(s, cyc);
#else
      const int s = (int)(seq & 1u); const uint32_t cyc = seq >> 1; ++seq;
#endif
      mbar_wait(full + s, cyc & 1u);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      wgmma_fence();
      rsProduct16B<K16>(accB, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
      wgmma_commit();
      wgmma_wait0();
      fence_regs(accB);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      arriveEmpty(s);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a_ = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a_, jj = p.swap ? a_ : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * accB[4 * c + 2 * rr + e]); }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// Share the ordinal with the launcher. Both cluster support and each kernel's
// dynamic shared memory opt-in belong to the active device.
static cudaError_t clusterLaunchOk(bool& ok, int& dev) {
  static LF_TLS int cached = -1;
  static LF_TLS int cachedDev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  if (cached < 0 || cachedDev != dev) {
    int cl = 0;
    e = cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
    if (e != cudaSuccess) return e;
    cached = cl ? 1 : 0;
    cachedDev = dev;
  }
  ok = (cached == 1);
  return cudaSuccess;
}

template <int CC, bool HACC, bool CL2, bool QK16 = false>
static cudaError_t launchRS128One(int dev, int sms, const Params& p, cudaStream_t stream) {
  constexpr size_t sm = (size_t)LayRSH<CC>::SMEM;
#if LF_BILINEAR_QK_D16
  auto kernel = ginw90F16RS128K<CC, HACC, CL2, QK16>;
#else
  auto kernel = ginw90F16RS128K<CC, HACC, CL2>;
#endif
  if constexpr (CL2) {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const int clTiles = (p.tiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = sm; cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, p);
  } else {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const unsigned grid = (unsigned)std::min(p.tiles, sms);
    kernel<<<grid, NTHR, sm, stream>>>(p);
    return cudaGetLastError();
  }
}

#if LF_BILINEAR_QK_D16
// Use the same capability check, per-device attribute cache and error propagation
// as the full-rank projection, including on partitioned devices.
cudaError_t launchF16RS128TU_QK16(int C, bool hacc, int sms, const Params& p, cudaStream_t stream) {
  bool clOk = false;
  int dev = -1;
  cudaError_t e = clusterLaunchOk(clOk, dev);
  if (e != cudaSuccess) return e;
  auto run = [&](auto cc, auto acc) {
    constexpr int CC = decltype(cc)::value;
    constexpr bool HACC = decltype(acc)::value;
    return (clOk && p.tiles >= 2) ? launchRS128One<CC, HACC, true, true>(dev, sms, p, stream)
                                  : launchRS128One<CC, HACC, false, true>(dev, sms, p, stream);
  };
  auto go = [&](auto cc) { return hacc ? run(cc, std::true_type{}) : run(cc, std::false_type{}); };
  if (C == 384) return go(std::integral_constant<int, 384>{});
  if (C == 320) return go(std::integral_constant<int, 320>{});
  return cudaErrorInvalidValue;
}
#endif
cudaError_t launchF16RS128TU(int C, bool hacc, int sms, const Params& p, cudaStream_t stream) {
#if LF_GIN256_HACC_ANY
  if (C == 256 && hacc) {
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    return launchRS128One<256, true, false>(dev, sms, p, stream);
  }
#endif
#if LF_GINW16_RS320
  if (C == 320 && (!hacc || LF_GINW16_RS320_HACC)) {
    bool clOk320 = false;
    int dev = -1;
    cudaError_t e = clusterLaunchOk(clOk320, dev);
    if (e != cudaSuccess) return e;
    if (!hacc) {
      return (clOk320 && p.tiles >= 2) ? launchRS128One<320, false, true>(dev, sms, p, stream)
                                       : launchRS128One<320, false, false>(dev, sms, p, stream);
    }
#if LF_GINW16_RS320_HACC
    return (clOk320 && p.tiles >= 2) ? launchRS128One<320, true, true>(dev, sms, p, stream)
                                     : launchRS128One<320, true, false>(dev, sms, p, stream);
#endif
  }
#endif
  if (C != 384) {
    fprintf(stderr, "ginw90::launchF16RS128TU: unsupported width C=%d (hacc=%d)\n", C, (int)hacc);
    return cudaErrorInvalidValue;
  }
  if (hacc) {
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    return launchRS128One<384, true, false>(dev, sms, p, stream);
  }
  bool clOk = false;
  int dev = -1;
  cudaError_t e = clusterLaunchOk(clOk, dev);
  if (e != cudaSuccess) return e;
  return (clOk && p.tiles >= 2) ? launchRS128One<384, false, true>(dev, sms, p, stream)
                                : launchRS128One<384, false, false>(dev, sms, p, stream);
}

#if LF_GOUT16_GIN_WIDE
__global__ void packWoutRow16K(const half* __restrict__ Wout, half* __restrict__ out, int C, int nPad) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)nPad * C;
  if (idx >= total) return;
  const int c = (int)(idx / C), k = (int)(idx % C);
  out[idx] = (c < C) ? Wout[(size_t)k * C + c] : __float2half(0.f);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int... I, typename Fn>
GW90_DEVI void ppForSlabs_(Fn&& fn, std::integer_sequence<int, I...>) {
  (fn(std::integral_constant<int, I>{}), ...);
}
template <int N, typename Fn>
GW90_DEVI void ppForSlabs(Fn&& fn) {
  ppForSlabs_(fn, std::make_integer_sequence<int, N>{});
}
GW90_DEVI uint32_t r16PackBf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
GW90_DEVI uint32_t r16AddH2ToBf16(uint32_t px, uint32_t ax, float sc) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ax));
  return r16PackBf16(fmaf(a.x, sc, bflo(px)), fmaf(a.y, sc, bfhi(px)));
}
template <int OA, int OB, int SD>
GW90_DEVI void ssMma128h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int OA, int OB, int SD>
GW90_DEVI void ssMma64h(uint32_t (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\nmov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\nmov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
GW90_DEVI void rsFence16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
#endif

// Fused 16-bit Row-Out (g16 @ W_out + pair_old, HACC FP16) + LayerNorm + Col-In RS-WGMMA QKVGB (C=320/384).
// Credit: Allen Goodman (0x00b1) for the 16-bit row-to-col bridge idea.
template <int C, bool CL2 = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16RS128RowK(const __grid_constant__ ParamsRow16 pr) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(C == 320 || C == 384, "ginw90F16RS128RowK supports C=320 or C=384");
  const Params& p = pr.g;
  using L = LayRSH<C>;
  constexpr int KC = L::KC, K16 = L::K16, NB = L::NB, NSLOT = L::NSLOT, SLOT = L::SLOT;
  constexpr int NOB = 3;
  constexpr int OUT2_R = (C == 384) ? 32 : 16;
  constexpr float GSC = 0.25f, INVG = 4.0f;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStage = smem + L::STAGE_O;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* empty = full + NSLOT;
  uint64_t* wFull = empty + NSLOT;
  uint64_t* wEmpty = wFull + KC;
  static_assert((2 * NSLOT + 2 * KC) * 8 <= 256, "ginw90F16RS128RowK barriers");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? ((uint32_t)blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.tiles + 1) / 2) : p.tiles;
  const int nIter = clTiles > clId ? (clTiles - clId + clStride - 1) / clStride : 0;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, CL2 ? 4 : 2); }
    for (int s = 0; s < KC; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, CL2 ? 4 : 2); }
    fence_barrier_init();
    prefetch_map(&pr.tm_wout); prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  const uint32_t smU = smem_u32(smem);
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t ph0 = 0u, ph1 = 0u, wCyc = 0u;
      auto acq = [&](int s) {
        const uint32_t ph = s ? ph1 : ph0;
        if (ph > 0u) mbar_wait(empty + s, (ph - 1u) & 1u);
      };
      auto bump = [&](int s) { if (s) ++ph1; else ++ph0; };
      for (int t = 0; t < nIter; ++t) {
        const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
        const bool needW = rt0 * BM < p.wRows;
        acq(0);
        mbar_arrive(full + 0);
        ++ph0;
        acq(1);
        for (int ob = 0; ob < NOB; ++ob, ++wCyc) {
          for (int k = 0; k < KC; ++k) {
            if (wCyc > 0u) mbar_wait(wEmpty + k, (wCyc - 1u) & 1u);
            mbar_expect(wFull + k, 16384u);
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(SLOT + k * 16384), &pr.tm_wout, wFull + k, 64 * k, 128 * ob, 3u);
            } else {
              tma_load_3d(smem + SLOT + k * 16384, &pr.tm_wout, wFull + k, 64 * k, 128 * ob, 0);
            }
          }
        }
        ++ph1;
        int curS = 1;
        if (needW) {
          for (int b = 0; b < NB; ++b) {
            acq(curS);
            mbar_expect(full + curS, (uint32_t)SLOT);
#pragma unroll
            for (int k = 0; k < KC; ++k) {
              if constexpr (CL2) {
                if (rank == 0u) tma3McastH(smU + (uint32_t)(curS * SLOT + k * 16384), &p.tm_w, full + curS, 64 * k, 128 * b, 3u);
              } else {
                tma_load_3d(smem + curS * SLOT + k * 16384, &p.tm_w, full + curS, 64 * k, 128 * b, 0);
              }
            }
            bump(curS);
            curS ^= 1;
          }
        }
        if (p.bias) {
          acq(curS);
          mbar_expect(full + curS, (uint32_t)(KC * 2048));
#pragma unroll
          for (int k = 0; k < KC; ++k) {
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(curS * SLOT + k * 2048), &p.tm_o8, full + curS, 64 * k, 0, 3u);
            } else {
              tma_load_3d(smem + curS * SLOT + k * 2048, &p.tm_o8, full + curS, 64 * k, 0, 0);
            }
          }
          bump(curS);
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const unsigned n = (unsigned)p.n;
  constexpr uint32_t O_WFULL = (uint32_t)(L::BAR_O + 2 * NSLOT * 8);
  constexpr uint32_t O_WEMPTY = O_WFULL + (uint32_t)(KC * 8);
  auto arriveEmpty = [&](int s) {
    if (elect) {
      mbar_arrive(empty + s);
      if constexpr (CL2) { mbarArriveRemoteH(empty + s, peer); }
    }
  };
  auto arriveWEmptyU = [&](uint32_t barU) {
    if (elect) {
      asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(barU) : "memory");
      if constexpr (CL2) {
        uint32_t raddr;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(barU), "r"(peer));
        asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
      }
    }
  };
  auto waitBarU = [](uint32_t barU, uint32_t phase) {
    asm volatile("{\n .reg .pred p;\n L_mw_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra L_mw_%=;\n}\n"
                 :: "r"(barU), "r"(phase) : "memory");
  };
  auto mapRow = [&](size_t rr) -> size_t {
    size_t src = p.q0 + rr;
    if (p.tr) { const unsigned U = (unsigned)src, a_ = U / n; src = (size_t)(U - a_ * n) * n + a_; }
    return src;
  };
  uint32_t ph0 = 0u, ph1 = 0u, wCyc = 0u;
  auto waitFull = [&](int s) {
    if (s) { mbar_wait(full + 1, ph1 & 1u); ++ph1; }
    else   { mbar_wait(full + 0, ph0 & 1u); ++ph0; }
  };
  for (int t = 0; t < nIter; ++t) {
    const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
    const size_t rt = CL2 ? (rt0 + (size_t)rank) : rt0;
    const size_t row0 = rt * BM;
    const size_t wg0 = row0 + 64 * cw;
    const bool needW = rt0 * BM < p.wRows;
    const bool writeW = wg0 < p.wRows;

    // 1. Acquire slot 0 and load 128 x C BF16 g16 rows (transposed index) -> FP16 * GSC into slot 0.
    // Pre-issue all 4 strided rows' g16 loads in one burst to hide transposed HBM latency.
    waitFull(0);
    const uint32_t s0U = smU;
    const uint32_t s1U = smU + (uint32_t)SLOT;
    {
      const size_t base = wg0 + 16 * wiw;
      uint4 rawG[4][KC];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const size_t qq = base + 4 * r + sg;
        const bool ok = qq < p.rows;
        const size_t src = ok ? mapRow(qq) : 0u;
        const __nv_bfloat16* rp = pr.g16 + src * C;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          rawG[r][sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + 4 * r + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 v = rawG[r][sl];
          const uint32_t h0 = pack_h2(bflo(v.x) * GSC, bfhi(v.x) * GSC);
          const uint32_t h1 = pack_h2(bflo(v.y) * GSC, bfhi(v.y) * GSC);
          const uint32_t h2 = pack_h2(bflo(v.z) * GSC, bfhi(v.z) * GSC);
          const uint32_t h3 = pack_h2(bflo(v.w) * GSC, bfhi(v.w) * GSC);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(s0U + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    // 2. Zero-bubble 16 KB slab-ring HACC FP16 W_out GEMM (all 3 slabs pipelined with wgmma_wait1!).
    uint32_t out0[32], out1[32], out2[OUT2_R];
    {
      auto runSlab128 = [&](uint32_t (&out)[32], auto isFirstObTag) {
        constexpr bool FIRST_OB = decltype(isFirstObTag)::value;
        const uint32_t cycPh = wCyc & 1u;
        ppForSlabs<KC>([&](auto slTag) {
          constexpr int SL = decltype(slTag)::value;
          waitBarU(smU + O_WFULL + (uint32_t)(SL * 8), cycPh);
          const uint64_t da = smem_desc128(s0U + (uint32_t)(SL * 16384 + cw * 64 * 128));
          const uint64_t db = smem_desc128(s1U + (uint32_t)(SL * 16384));
          const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
          wgmma_fence();
          ssMma128h<0, 0, (SL == 0 ? 0 : 1)>(out, alo, ahi, blo, bhi);
          ssMma128h<32, 32, 1>(out, alo, ahi, blo, bhi);
          ssMma128h<64, 64, 1>(out, alo, ahi, blo, bhi);
          ssMma128h<96, 96, 1>(out, alo, ahi, blo, bhi);
          wgmma_commit();
          if constexpr (!FIRST_OB || SL > 0) {
            constexpr int prev = (SL == 0) ? (KC - 1) : (SL - 1);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            arriveWEmptyU(smU + O_WEMPTY + (uint32_t)(prev * 8));
          }
        });
        ++wCyc;
      };
      runSlab128(out0, std::true_type{});
      runSlab128(out1, std::false_type{});
      if constexpr (C == 384) {
        runSlab128(out2, std::false_type{});
      } else {
        const uint32_t cycPh = wCyc & 1u;
        ppForSlabs<KC>([&](auto slTag) {
          constexpr int SL = decltype(slTag)::value;
          waitBarU(smU + O_WFULL + (uint32_t)(SL * 8), cycPh);
          const uint64_t da = smem_desc128(s0U + (uint32_t)(SL * 16384 + cw * 64 * 128));
          const uint64_t db = smem_desc128(s1U + (uint32_t)(SL * 16384));
          const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
          wgmma_fence();
          ssMma64h<0, 0, (SL == 0 ? 0 : 1)>(out2, alo, ahi, blo, bhi);
          ssMma64h<32, 32, 1>(out2, alo, ahi, blo, bhi);
          ssMma64h<64, 64, 1>(out2, alo, ahi, blo, bhi);
          ssMma64h<96, 96, 1>(out2, alo, ahi, blo, bhi);
          wgmma_commit();
          constexpr int prev = (SL == 0) ? (KC - 1) : (SL - 1);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          arriveWEmptyU(smU + O_WEMPTY + (uint32_t)(prev * 8));
        });
        ++wCyc;
      }
      wgmma_wait0();
      rsFence32(out0);
      rsFence32(out1);
      if constexpr (C == 384) { rsFence32(out2); }
      else                    { rsFence16(out2); }
      arriveWEmptyU(smU + O_WEMPTY + (uint32_t)((KC - 1) * 8));
      arriveEmpty(1);
    }
    {
      const size_t rBase = wg0 + 16 * wiw + (lane >> 2);
      const bool live0 = rBase < p.rows, live1 = (rBase + 8) < p.rows;
      uint32_t pk[2] = {0u, 0u};
      tr90::wideHaccPeak(out0, pk);
      tr90::wideHaccPeak(out1, pk);
      tr90::wideHaccPeak(out2, pk);
      tr90::reportWidePeak(pk, live0, live1, pr.pvOvf);
    }
    named_bar_sync(bar, 128);

    // 3. stmatrix out0/out1/out2 into s0U, 128B-coalesced single-pass pair_old + out -> pairDst & LN(pair_mid) into s0U.
    {
      const int mtx = lane >> 3, srow = cw * 64 + 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const int j = 4 * h + c2;
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(s0U + (uint32_t)h * 16384u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  out0[4 * j + 0], out0[4 * j + 1], out0[4 * j + 2], out0[4 * j + 3]);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const int j = 4 * h + c2;
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(s0U + (uint32_t)(2 + h) * 16384u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  out1[4 * j + 0], out1[4 * j + 1], out1[4 * j + 2], out1[4 * j + 3]);
        }
      }
      if constexpr (C == 384) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const int j = 4 * h + c2;
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(s0U + (uint32_t)(4 + h) * 16384u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                    out2[4 * j + 0], out2[4 * j + 1], out2[4 * j + 2], out2[4 * j + 3]);
          }
        }
      } else {
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(s0U + 4u * 16384u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  out2[4 * c2 + 0], out2[4 * c2 + 1], out2[4 * c2 + 2], out2[4 * c2 + 3]);
        }
      }
      __syncwarp();
      const size_t base = wg0 + 16 * wiw;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      // Pre-issue all 4 strided rows' pair_old loads in one burst to hide transposed HBM latency.
      uint4* dpAll[4];
      uint4 oldP[4][KC];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const size_t qq = base + 4 * r + sg;
        dpAll[r] = (qq < p.rows) ? (reinterpret_cast<uint4*>(pr.pairDst + mapRow(qq) * C) + slane) : nullptr;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          oldP[r][sl] = dpAll[r] ? dpAll[r][sl * 8] : z4;
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        uint4* dp = dpAll[r];
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + 4 * r + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
        float sum = 0.f, sq = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 v = oldP[r][sl];
          uint4 a;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                       : "r"(s0U + (uint32_t)sl * 16384u + off));
          const uint4 m = make_uint4(r16AddH2ToBf16(v.x, a.x, INVG), r16AddH2ToBf16(v.y, a.y, INVG),
                                     r16AddH2ToBf16(v.z, a.z, INVG), r16AddH2ToBf16(v.w, a.w, INVG));
          if (dp) dp[sl * 8] = m;
          oldP[r][sl] = m;
          const float x0 = bflo(m.x), x1 = bfhi(m.x), x2 = bflo(m.y), x3 = bfhi(m.y);
          const float x4 = bflo(m.z), x5 = bfhi(m.z), x6 = bflo(m.w), x7 = bfhi(m.w);
          sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
          sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, sq))))))));
        }
        sum += __shfl_xor_sync(~0u, sum, 1); sum += __shfl_xor_sync(~0u, sum, 2); sum += __shfl_xor_sync(~0u, sum, 4);
        sq  += __shfl_xor_sync(~0u, sq,  1); sq  += __shfl_xor_sync(~0u, sq,  2); sq  += __shfl_xor_sync(~0u, sq,  4);
        const float mean = sum * (1.f / C), invLn = rsqrtf(fmaxf(sq * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * invLn;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int col = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + col));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + col + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta  + col));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta  + col + 4));
          const uint4 m = oldP[r][sl];
          const uint32_t h0 = pack_h2(fmaf(fmaf(bflo(m.x), invLn, nmr), g0.x, b0.x), fmaf(fmaf(bfhi(m.x), invLn, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(bflo(m.y), invLn, nmr), g0.z, b0.z), fmaf(fmaf(bfhi(m.y), invLn, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(bflo(m.z), invLn, nmr), g1.x, b1.x), fmaf(fmaf(bfhi(m.z), invLn, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(bflo(m.w), invLn, nmr), g1.z, b1.z), fmaf(fmaf(bfhi(m.w), invLn, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(s0U + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    named_bar_sync(bar, 128);
    uint32_t a[K16][4];
    {
      const int row = cw * 64 + 16 * wiw + (lane & 15);
#pragma unroll
      for (int k = 0; k < K16; ++k) {
        const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
        const uint32_t addr = s0U + (uint32_t)((k >> 2) * 16384) + (uint32_t)row * 128u + ((chunk ^ ((uint32_t)row & 7u)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    arriveEmpty(0);

    // 4. Standard RS-WGMMA QKVGB projection + epilogue (with per-half split-block handling for C=320).
    auto epilogue128H = [&](const uint32_t (&accH)[32], int b) {
      if (!writeW) return;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const uint32_t vsHB = (p.vs != 1.f && colB >= 2 * C && colB < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = (p.q8s != 0.f) && (colB < C || colB >= 3 * C);
#else
      const bool asE4B = false;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
        bool gate = gateB;
        uint32_t vsH = vsHB;
        bool asE4 = asE4B;
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
          asE4 = (p.q8s != 0.f) && (col0 < C || col0 >= 3 * C);
#endif
        }
        const int gateOff = col0 - 3 * C;
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          if (gate) {
#if LF_Q16_BYTES
            const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;
#else
            const int gc = 8 * c + 2 * q;
#endif
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
            const uint32_t b2 = pack_h2(bv.x, bv.y);
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oA) : "r"(accH[2 * cc]),     "r"(b2));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oB) : "r"(accH[2 * cc + 1]), "r"(b2));
          } else {
            oA = accH[2 * cc];
            oB = accH[2 * cc + 1];
            if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oA) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oB) : "r"(vsH)); }
          }
        };
#if LF_Q16_BYTES
        if (asE4) {
          const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
          auto e4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
            uint16_t u, v;
            asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x0) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x1) : "r"(qs));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(x0)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(x1));
            return (uint32_t)u | ((uint32_t)v << 16);
          };
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t a0, b0, a1, b1;
            getAB(4 * c2 + 0, a0, b0); getAB(4 * c2 + 1, a1, b1);
            const uint32_t w0 = e4(a0, a1), w1 = e4(b0, b1);
            getAB(4 * c2 + 2, a0, b0); getAB(4 * c2 + 3, a1, b1);
            const uint32_t w2 = e4(a0, a1), w3 = e4(b0, b1);
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), w0, w1, w2, w3);
          }
          continue;
        }
#endif
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
#if LF_Q16_BYTES
        if constexpr ((C & 127) != 0) {
          const int c0 = colB, c1 = colB + 64;
          const bool e0 = (p.q8s != 0.f) && (c0 < C || c0 >= 3 * C);
          const bool e1 = (p.q8s != 0.f) && (c1 < C || c1 >= 3 * C);
          if (e0) { tma_store_3d(&p.tm_vt, sb0, c0 < C ? c0 : (c0 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb0, c0,                         (int)wg0, 0); }
          if (e1) { tma_store_3d(&p.tm_vt, sb1, c1 < C ? c1 : (c1 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb1, c1,                         (int)wg0, 0); }
        } else if (asE4B) {
          const int c0 = colB < C ? colB : (colB + 3 * C);
          tma_store_3d(&p.tm_vt, sb0, c0,      (int)wg0, 0);
          tma_store_3d(&p.tm_vt, sb1, c0 + 64, (int)wg0, 0);
        } else
#endif
        {
          tma_store_3d(&p.tm_o, sb0, colB,      (int)wg0, 0);
          tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
        }
        tma_commit();
      }
    };

    int curS = 1;
    if (needW) {
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        waitFull(curS);
        uint32_t accH[32];
#pragma unroll
        for (int k = 0; k < K16; ++k) rsFence4(a[k]);
        wgmma_fence();
        rsProduct128H<K16>(accH, a, smem_desc128(smU + (uint32_t)(curS * SLOT)), std::make_integer_sequence<int, K16>{});
        wgmma_commit();
        if (elect) tma_wait_all();
        wgmma_wait0();
        rsFence32(accH);
#pragma unroll
        for (int k = 0; k < K16; ++k) rsFence4(a[k]);
        arriveEmpty(curS);
        epilogue128H(accH, b);
        curS ^= 1;
      }
    }
    if (p.bias) {
      float accB[8];
      waitFull(curS);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      wgmma_fence();
      rsProduct16B<K16>(accB, a, smem_desc128(smU + (uint32_t)(curS * SLOT)), std::make_integer_sequence<int, K16>{});
      wgmma_commit();
      wgmma_wait0();
      fence_regs(accB);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      arriveEmpty(curS);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a_ = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a_, jj = p.swap ? a_ : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * accB[4 * c + 2 * rr + e]); }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <int CC, bool CL2>
static cudaError_t launchRS128RowOne(int dev, int sms, const ParamsRow16& p, cudaStream_t stream) {
  constexpr size_t sm = (size_t)LayRSH<CC>::SMEM;
  if constexpr (CL2) {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16RS128RowK<CC, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const int clTiles = (p.g.tiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = sm; cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, (ginw90F16RS128RowK<CC, true>), p);
  } else {
    static LF_TLS int readyDev = -1;
    if (readyDev != dev) {
      cudaError_t e = cudaFuncSetAttribute((ginw90F16RS128RowK<CC, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      if (e != cudaSuccess) return e;
      readyDev = dev;
    }
    const unsigned grid = (unsigned)std::min(p.g.tiles, sms);
    ginw90F16RS128RowK<CC, false><<<grid, NTHR, sm, stream>>>(p);
    return cudaGetLastError();
  }
}

void launchPackWoutRow16TU(const half* Wout, half* outWout, int C, cudaStream_t stream) {
  const int nPad = ((C + 127) / 128) * 128;
  const size_t tot = (size_t)nPad * C;
  packWoutRow16K<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(Wout, outWout, C, nPad);
}

cudaError_t launchF16RS128RowTU(int C, int sms, const ParamsRow16& p, cudaStream_t stream) {
  bool clOk = false;
  int dev = -1;
  cudaError_t e = clusterLaunchOk(clOk, dev);
  if (e != cudaSuccess) return e;
  const bool useCl2 = clOk && p.g.tiles >= 2;
  if (C == 320) {
    return useCl2 ? launchRS128RowOne<320, true>(dev, sms, p, stream) : launchRS128RowOne<320, false>(dev, sms, p, stream);
  }
  if (C == 384) {
    return useCl2 ? launchRS128RowOne<384, true>(dev, sms, p, stream) : launchRS128RowOne<384, false>(dev, sms, p, stream);
  }
  fprintf(stderr, "ginw90::launchF16RS128RowTU: unsupported width C=%d\n", C);
  return cudaErrorInvalidValue;
}
#endif
}  // namespace ginw90

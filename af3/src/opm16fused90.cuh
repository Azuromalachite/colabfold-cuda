// Adapted from WARP 1d1c1f33. Keep the two initialization paths out of the WGMMA loops.
// opm16fused90.cuh - Hopper (sm_90a) 16-bit 128-pair (16 i x 8 j) fully-fused OuterProductMean (#261):
// Replaces Bi-chunked cublasGemmEx (GEMM1) + opm.Pt HBM round-trip + opmOut90 (GEMM2 + pair RMW) with one persistent
// warp-specialized WGMMA kernel (1 producer WG @ 40 regs + 2 consumer WGs @ 232 regs = 168 avg regs, 0 spills, 208 KiB SMEM).
// - 100% FP32 accumulation for both Phase 1 (m64n256k16 over S) and Phase 3 (m64n128k16 over 1024 cd -> 128 pair ch).
// - Conflict-free [8c][8i] L layout (produced by gopm::inK16TiledTrans) + pairRow = 8*jLocal + iLocal -> 0 Phase-2 bank conflicts.
// - 2-slab sP (32 KiB) enables NST=3 full 128B-swizzled TMA stages for L+R (144 KiB) + 2 full 128B stages for W (32 KiB).
// - Exact opmOut90 epilogue semantics (both after=true/false bias placement, 1/norm rounding, bf16 residual add).
// - Controlled by AF3_OPM16_FUSED=0 (opt-out) and AF3_OPM16_FUSED_MINN (default 600).
#pragma once
#include "opmout90.cuh"

namespace opm16Fused90 {
constexpr int O = 32, C = 128, BK_S = 64, BK_W = 64, NST = 3, NST_W = 2, SLABS_P = 2, G_SWZ = 8;

struct Params {
  CUtensorMap mL;      // Lcg half [4][nPad8*8][Sp]: dims {Sp, nPad8*8, 4}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mR;      // Rt  half [n*32][Sp]:       dims {Sp, n*32, 1},    box {64, 128, 1}, 128B swizzle
  CUtensorMap mW;      // kMajor(Wout) [128][1024]:  dims {1024, 128, 1},   box {64, 128, 1}, 128B swizzle
  const float* bias;
  const float* norm;
  __nv_bfloat16* pair;
  int n, Sp, tilesI, tilesJ, tiles;
  float down, up;
  bool after;
};

struct Lay {
  static constexpr int LB = 128 * BK_S * 2;          // 16 KiB (2 WGs x 64 rows x 64 halfs)
  static constexpr int RB = 256 * BK_S * 2;          // 32 KiB (256 rows x 64 halfs)
  static constexpr int LRB = LB + RB;                // 48 KiB / stage
  static constexpr int WB = C * BK_W * 2;            // 16 KiB / stage
  static constexpr int PB_WG = SLABS_P * 8192;       // 16 KiB / WG (2 slabs of [64][64] half)
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;       // 144 KiB
  static constexpr int W_O = P_O + 2 * PB_WG;        // +32 KiB = 176 KiB
  static constexpr int BIAS_O = W_O + NST_W * WB;    // +32 KiB = 208 KiB
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm16Fused90 SMEM exceeds H100 227 KiB limit");
};

#if LF_GIN90
TR90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TR90_DEVI void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(cnt) : "memory");
}
TR90_DEVI void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
TR90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TR90_DEVI void barWait(uint64_t* b, uint32_t ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n"
               :: "r"(a), "r"(ph) : "memory");
}
TR90_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* b, int x, int y, int z) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(su(dst)), "l"(m), "r"(x), "r"(y), "r"(z), "r"(su(b)) : "memory");
}
TR90_DEVI uint64_t desc128(uint32_t addr) {
  return ((uint64_t)((addr >> 4) & 0x3fffu)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
TR90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> TR90_DEVI void wgWait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

template <int SD>
TR90_DEVI void mmaN256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, %130, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
TR90_DEVI void mmaN128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

TR90_DEVI void decodeTile(int tile, int tilesI, int tilesJ, int& ti, int& tj) {
  const int tilesPerBand = G_SWZ * tilesJ;
  const int band = tile / tilesPerBand;
  const int rem = tile - band * tilesPerBand;
  const int firstI = band * G_SWZ;
  const int bandI = min(G_SWZ, tilesI - firstI);
  tj = rem / bandI;
  ti = firstI + (rem - tj * bandI);
}
#endif

// Omit minBlocks=1 so ptxas honors setmaxnreg 40/232 with 0 spills (168 CTA-avg regs).
__global__ void __launch_bounds__(384) opm16FusedK(const __grid_constant__ Params p) {
#if LF_GIN90
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sLR = sm + Lay::LR_O;
  uint8_t* sP  = sm + Lay::P_O;
  uint8_t* sW  = sm + Lay::W_O;
  float* sBias = reinterpret_cast<float*>(sm + Lay::BIAS_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + Lay::BAR_O);
  uint64_t *lrFull = bars, *lrEmpty = bars + NST;
  uint64_t *wFull = bars + 2 * NST, *wEmpty = wFull + NST_W;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid < C) sBias[tid] = p.bias[tid];
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(lrFull + s, 1); barInit(lrEmpty + s, 8); }
#pragma unroll
    for (int s = 0; s < NST_W; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int nStepsS = p.Sp >> 6;
  const int stride = (int)gridDim.x;

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      int lrStep = 0, wStep = 0;
      for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
        int ti, tj;
        decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
        const int i0 = ti * 16, j0 = tj * 8;
        for (int cg = 0; cg < 4; ++cg) {
          for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay::LRB;
            barExpect(lrFull + sl, Lay::LRB);
            tma3(dst,         &p.mL, lrFull + sl, ks * 64, i0 * 8,       cg);
            tma3(dst + 8192,  &p.mL, lrFull + sl, ks * 64, (i0 + 8) * 8, cg);
            tma3(dst + 16384, &p.mR, lrFull + sl, ks * 64, j0 * 32,       0);
            tma3(dst + 32768, &p.mR, lrFull + sl, ks * 64, (j0 + 4) * 32, 0);
            ++lrStep;
          }
          for (int kw = 0; kw < 4; ++kw) {
            const int sl = wStep & 1;
            const uint32_t ph = ((wStep >> 1) & 1) ^ 1;
            if (wStep >= NST_W) barWait(wEmpty + sl, ph);
            uint8_t* dst = sW + sl * Lay::WB;
            barExpect(wFull + sl, Lay::WB);
            tma3(dst, &p.mW, wFull + sl, cg * 256 + kw * 64, 0, 0);
            ++wStep;
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1;
  const int wiw = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3;
  const bool wlead = (lane == 0);
  uint8_t* myP = sP + cw * Lay::PB_WG;
  const uint32_t myP_u = su(myP);
  const uint32_t aBase0 = su(sLR + cw * 8192);
  const uint32_t bBase0 = su(sLR + 16384);
  const uint32_t wBase0 = su(sW);
  const int sw = g;

  int lrStep = 0, wStep = 0;
  for (int tile = (int)blockIdx.x; tile < p.tiles; tile += stride) {
    int ti, tj;
    decodeTile(tile, p.tilesI, p.tilesJ, ti, tj);
    const int iBase = ti * 16 + cw * 8, jBase = tj * 8;
    // A runtime choice of scale-D inside either loop serializes every
    // HGMMA in ptxas 12.8. Start the projection at zero and peel the
    // first contraction step so both loops have constant scale-D.
    float accOut[64] = {};
    for (int cg = 0; cg < 4; ++cg) {
      float accP[128];
      int prevSl = 0;
      auto issue = [&](auto accumulate) {
        const int sl = lrStep % NST;
        const uint32_t ph = (lrStep / NST) & 1;
        barWait(lrFull + sl, ph);
        const uint64_t dA = desc128(aBase0 + (uint32_t)(sl * Lay::LRB));
        const uint64_t dB = desc128(bBase0 + (uint32_t)(sl * Lay::LRB));
        wgFence();
        mmaN256<decltype(accumulate)::value>(accP, dA, dB);
        mmaN256<1>(accP, dA + 2ull, dB + 2ull);
        mmaN256<1>(accP, dA + 4ull, dB + 4ull);
        mmaN256<1>(accP, dA + 6ull, dB + 6ull);
        wgCommit();
        if constexpr (decltype(accumulate)::value) {
          wgWait<1>();
          if (wlead) barArrive(lrEmpty + prevSl);
        }
        prevSl = sl;
        ++lrStep;
      };
      issue(std::integral_constant<int, 0>{});
#pragma unroll 1
      for (int ks = 1; ks < nStepsS; ++ks) issue(std::integral_constant<int, 1>{});
      wgWait<0>();
      if (wlead) barArrive(lrEmpty + prevSl);

      // Phase 2 + Phase 3 in 2 batches of SLABS_P=2 slabs (16 KiB/WG):
      // L tile rows are [8c][8i] => r0=16*wiw+g -> c0=2*wiw, iLocal=g; r1=r0+8 -> c1=2*wiw+1, iLocal=g.
      // pairRow = 8*jl + g -> swizzle ^= g hits 32/32 banks (0 conflicts).
      const float dn = p.down;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cg > 0 || b > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        const int sLo = b * SLABS_P, sHi = sLo + SLABS_P;
        if (wiw >= sLo && wiw < sHi) {
          uint8_t* slabBase = myP + (wiw - sLo) * 8192;
#pragma unroll
          for (int jl = 0; jl < 8; ++jl) {
            const int pr = jl * 8 + g;
            const int rowOff = pr * 128;
#pragma unroll
            for (int db = 0; db < 4; ++db) {
              const int cb = jl * 4 + db;
              const int dl = db * 8 + tig * 2;
              const int chunk0 = dl >> 3;
              const int chunk1 = chunk0 + 4;
              const int sub = (dl & 7) << 1;
              const uint32_t off0 = (uint32_t)(rowOff + ((chunk0 ^ sw) << 4) + sub);
              const uint32_t off1 = (uint32_t)(rowOff + ((chunk1 ^ sw) << 4) + sub);
              *reinterpret_cast<__half2*>(slabBase + off0) = __floats2half2_rn(accP[cb * 4 + 0] * dn, accP[cb * 4 + 1] * dn);
              *reinterpret_cast<__half2*>(slabBase + off1) = __floats2half2_rn(accP[cb * 4 + 2] * dn, accP[cb * 4 + 3] * dn);
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");

        int prevW = 0;
        for (int kw = 0; kw < SLABS_P; ++kw) {
          const int sl = wStep & 1;
          const uint32_t ph = (wStep >> 1) & 1;
          barWait(wFull + sl, ph);
          const uint64_t dA = desc128(myP_u + (uint32_t)(kw * 8192));
          const uint64_t dB = desc128(wBase0 + (uint32_t)(sl * Lay::WB));
          wgFence();
          mmaN128<1>(accOut, dA, dB);
          mmaN128<1>(accOut, dA + 2ull, dB + 2ull);
          mmaN128<1>(accOut, dA + 4ull, dB + 4ull);
          mmaN128<1>(accOut, dA + 6ull, dB + 6ull);
          wgCommit();
          if (kw > 0) {
            wgWait<1>();
            if (wlead) barArrive(wEmpty + prevW);
          }
          prevW = sl;
          ++wStep;
        }
        wgWait<0>();
        if (wlead) barArrive(wEmpty + prevW);
      }
    }

    // Epilogue: inverse pair mapping iLocal = pr & 7, jLocal = pr >> 3; exact opmOut90 bias/norm/bf16 RMW semantics
    const int pr0 = wiw * 16 + g, pr1 = pr0 + 8;
    const int i0 = iBase + (pr0 & 7), j0 = jBase + (pr0 >> 3);
    const int i1 = iBase + (pr1 & 7), j1 = jBase + (pr1 >> 3);
    const bool ok0 = (i0 < p.n && j0 < p.n);
    const bool ok1 = (i1 < p.n && j1 < p.n);
    const float n0 = ok0 ? __ldg(p.norm + (size_t)i0 * p.n + j0) : 0.f;
    const float n1 = ok1 ? __ldg(p.norm + (size_t)i1 * p.n + j1) : 0.f;
    const float inv0 = 1.f / (p.after ? fmaxf(n0, 1.f) : (1e-3f + n0));
    const float inv1 = 1.f / (p.after ? fmaxf(n1, 1.f) : (1e-3f + n1));
    if (ok0) {
      __nv_bfloat16* dst = p.pair + ((size_t)i0 * p.n + j0) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v0, v1;
        if (p.after) {
          v0 = p.up * accOut[nb * 4 + 0] * inv0 + bv.x;
          v1 = p.up * accOut[nb * 4 + 1] * inv0 + bv.y;
        } else {
          v0 = (bv.x + p.up * accOut[nb * 4 + 0]) * inv0;
          v1 = (bv.y + p.up * accOut[nb * 4 + 1]) * inv0;
        }
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(cf.x + v0, cf.y + v1);
      }
    }
    if (ok1) {
      __nv_bfloat16* dst = p.pair + ((size_t)i1 * p.n + j1) * C;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int col = nb * 8 + tig * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sBias + col);
        const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(dst + col);
        const float2 cf = __bfloat1622float2(cur);
        float v2, v3;
        if (p.after) {
          v2 = p.up * accOut[nb * 4 + 2] * inv1 + bv.x;
          v3 = p.up * accOut[nb * 4 + 3] * inv1 + bv.y;
        } else {
          v2 = (bv.x + p.up * accOut[nb * 4 + 2]) * inv1;
          v3 = (bv.y + p.up * accOut[nb * 4 + 3]) * inv1;
        }
        *reinterpret_cast<__nv_bfloat162*>(dst + col) = __floats2bfloat162_rn(cf.x + v2, cf.y + v3);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool canRun(bool pair16, int n, int S, int cm, int oCh, int cCh) {
  static const bool hopper = hopperKernels();
  static const bool on = !(getenv("AF3_OPM16_FUSED") && !atoi(getenv("AF3_OPM16_FUSED")));
  static const int minN = getenv("AF3_OPM16_FUSED_MINN") ? atoi(getenv("AF3_OPM16_FUSED_MINN")) : 600;
  return on && hopper && pair16 && n >= minN && S >= 256 && cm == 64 && oCh == O && cCh == C;
}

inline void run(const half* Lcg, const half* Rt, const half* Wout, const float* bias, const float* norm,
                float* pair, int n, int nPad8, int Sp, float down, float up, bool after) {
  Params p{};
  p.mL = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Lcg,
                    { (uint64_t)Sp, (uint64_t)(nPad8 * 8), 4 },
                    { (uint64_t)Sp * 2, (uint64_t)nPad8 * 8 * Sp * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mR = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rt,
                    { (uint64_t)Sp, (uint64_t)(n * O), 1 },
                    { (uint64_t)Sp * 2, (uint64_t)n * O * Sp * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mW = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, O * O, C),
                    { (uint64_t)(O * O), (uint64_t)C, 1 },
                    { (uint64_t)(O * O) * 2, (uint64_t)C * O * O * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias;
  p.norm = norm;
  p.pair = reinterpret_cast<__nv_bfloat16*>(pair);
  p.n = n;
  p.Sp = Sp;
  p.tilesI = (n + 15) / 16;
  p.tilesJ = (n + 7) / 8;
  p.tiles = p.tilesI * p.tilesJ;
  p.down = down;
  p.up = up;
  p.after = after;

  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(opm16FusedK, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay::SMEM));
    attr = true;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int grid = std::min(sms, p.tiles);
  opm16FusedK<<<dim3((unsigned)grid), dim3(384), Lay::SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
}
}  // namespace opm16Fused90

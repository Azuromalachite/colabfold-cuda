#pragma once
// Hopper FP8 OuterProductMean, adapted from the FP16 kernel in WARP 1d1c1f33.
// Split j into two groups of four so the K=128 partial and running FP32
// sum fit alongside the output registers. Materialize P only in shared
// memory as four FP16 slabs per consumer, then project to 128 channels.
#include "opmout90.cuh"

namespace opm8Fused90 {
constexpr int O = 32, C = 128, BK_S = 128, BK_W = 64, NST = 3, NST_W = 2, SLABS_P = 4, G_SWZ = 8;

struct Params {
  CUtensorMap mL;
  CUtensorMap mR;
  CUtensorMap mW;      // kMajor(Wout) [128][1024]:  dims {1024, 128, 1},   box {64, 128, 1}, 128B swizzle
  const float* bias;
  const float* norm;
  __nv_bfloat16* pair;
  int n, Sp, tilesI, tilesJ, tiles;
  float down, up;
  bool after;
};

struct Lay {
  static constexpr int LB = 128 * BK_S;
  static constexpr int RB = 128 * BK_S;
  static constexpr int LRB = LB + RB;
  static constexpr int WB = C * BK_W * 2;
  static constexpr int PB_WG = SLABS_P * 8192;
  static constexpr int LR_O = 0;
  static constexpr int P_O = LR_O + NST * LRB;
  static constexpr int W_O = P_O + 2 * PB_WG;
  static constexpr int BIAS_O = W_O + NST_W * WB;
  static constexpr int BAR_O = BIAS_O + C * 4;
  static constexpr int SMEM = BAR_O + (2 * NST + 2 * NST_W) * 8 + 64;
  static_assert(SMEM <= 232448, "opm8Fused90 SMEM exceeds H100 227 KiB limit");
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
TR90_DEVI void mmaE8(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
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
__global__ void __launch_bounds__(384) opm8FusedK(const __grid_constant__ Params p) {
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

  const int nStepsS = p.Sp >> 7;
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
          for (int side = 0; side < 2; side++) for (int ks = 0; ks < nStepsS; ++ks) {
            const int sl = lrStep % NST;
            const uint32_t ph = ((lrStep / NST) & 1) ^ 1;
            if (lrStep >= NST) barWait(lrEmpty + sl, ph);
            uint8_t* dst = sLR + sl * Lay::LRB;
            barExpect(lrFull + sl, Lay::LRB);
            tma3(dst,         &p.mL, lrFull + sl, ks * 128, i0 * 8,       cg);
            tma3(dst + 8192,  &p.mL, lrFull + sl, ks * 128, (i0 + 8) * 8, cg);
            tma3(dst + 16384, &p.mR, lrFull + sl, ks * 128, (j0 + 4 * side) * 32,       0);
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
    // Keep scale-D constant in each WGMMA to avoid ptxas serialization.
    // Start fresh at each 128-row boundary, then add the partials in FP32.
    // The projected output stays live across all four channel groups.
    float accOut[64] = {};
    for (int cg = 0; cg < 4; ++cg) {
      if (cg > 0) asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      for (int side = 0; side < 2; side++) {
        float accP[64] = {};
        float lo[32], hi[32];
#pragma unroll 1
        for (int ks = 0; ks < nStepsS; ks++) {
          const int sl = lrStep % NST;
          barWait(lrFull + sl, (lrStep / NST) & 1);
          const uint64_t dA = desc128(aBase0 + sl * Lay::LRB);
          const uint64_t dB = desc128(bBase0 + sl * Lay::LRB);
          wgFence();
          mmaE8<0>(lo, dA, dB);
          mmaE8<1>(lo, dA + 2ull, dB + 2ull);
          mmaE8<1>(lo, dA + 4ull, dB + 4ull);
          mmaE8<1>(lo, dA + 6ull, dB + 6ull);
          wgCommit();  // R advances 64 rows of 128 bytes in 16-byte descriptor units.
          mmaE8<0>(hi, dA, dB + 512ull);
          mmaE8<1>(hi, dA + 2ull, dB + 514ull);
          mmaE8<1>(hi, dA + 4ull, dB + 516ull);
          mmaE8<1>(hi, dA + 6ull, dB + 518ull);
          wgCommit();
          wgWait<1>();  // The low half is ready while the high half can still run.
#pragma unroll
          for (int z = 0; z < 32; z++) accP[z] += lo[z];
          wgWait<0>();
          if (wlead) barArrive(lrEmpty + sl);
#pragma unroll
          for (int z = 0; z < 32; z++) accP[z + 32] += hi[z];
          ++lrStep;
        }
        const float dn = p.down;
        uint8_t* slabBase = myP + wiw * 8192;
#pragma unroll
        for (int jl = 0; jl < 4; jl++) {
          const int pr = (jl + 4 * side)*8 + g;
          const int rowOff = pr * 128;
#pragma unroll
          for (int db = 0;  db  <  4;  ++db) {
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
      {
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
  return hopper && pair16 && n >= 200 && S >= 256 && cm == 64 && oCh == O && cCh == C;
}

inline void run(const uint8_t* Lcg, const uint8_t* Rt, const half* Wout, const float* bias, const float* norm,
                float* pair, int n, int nPad8, int Sp, float down, float up, bool after) {
  Params p{};
  p.mL = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, Lcg,
                    { (uint64_t)Sp, (uint64_t)(nPad8 * 8), 4 },
                    { (uint64_t)Sp, (uint64_t)nPad8 * 8 * Sp },
                    { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mR = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, Rt,
                    { (uint64_t)Sp, (uint64_t)(n * O), 1 },
                    { (uint64_t)Sp, (uint64_t)n * O * Sp },
                    { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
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
    CK(cudaFuncSetAttribute(opm8FusedK, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay::SMEM));
    attr = true;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int grid = std::min(sms, p.tiles);
  opm8FusedK<<<dim3((unsigned)grid), dim3(384), Lay::SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
}
}  // namespace opm8Fused90

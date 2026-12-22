// atomffn90t.cuh - atomFfn90LnK with the atoms as the wgmma N (opus/claude, 2026-12-14).
// atomFfn90LnK tiles the atoms by 64 (they are its wgmma M), so 10,560 atoms (5 samples x 2,112) are 165 tiles: on a
// 132-SM H100 two waves, the second a quarter full (the in-fold probe: 23.1 us a call against 13.4 at 132 tiles). Here
// every product is transposed - out^T = W^T x^T: the weights are the A operand (64 rows of hidden or output channels,
// straight from the same TMA stages), the atoms the B operand at N = 80 (K-major [atom][ch], as sX already is) - so
// 80-atom tiles make 132 tiles, one wave. The SwiGLU stays elementwise; h^T goes to shared memory by stmatrix .trans as
// the down projection's B operand. Same arithmetic (f32 accumulation, f16 operands); only the order of the MMAs' sums
// differs. AF3_AFFNT=0: the 64-row kernel.
#pragma once
// (included inside namespace affn90 by atomffn90ln.cuh, after atomFfn90LnK)

#define AFT_DEVI __device__ __forceinline__
#if LF_TRI90
template <int SD>
AFT_DEVI void mmaSST80(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, %42, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
AFT_DEVI void mmaSST96(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD, int NA>
AFT_DEVI void mmaSST(float (&d)[NA / 2], uint64_t da, uint64_t db) {
  if constexpr (NA == 80) mmaSST80<SD>(d, da, db);
  else mmaSST96<SD>(d, da, db);
}

template <int SD>
AFT_DEVI void mmaSST80h(uint32_t (&d)[20], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n80k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),
        "=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n80k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),
        "+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19])
      : "l"(da), "l"(db));
  }
}
template <int SD>
AFT_DEVI void mmaSST96h(uint32_t (&d)[24], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),
        "=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n96k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),
        "+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23])
      : "l"(da), "l"(db));
  }
}
template <int SD, int NA>
AFT_DEVI void mmaSSTh(uint32_t (&d)[NA / 4], uint64_t da, uint64_t db) {
  if constexpr (NA == 80) mmaSST80h<SD>(d, da, db);
  else mmaSST96h<SD>(d, da, db);
}

// four 8x8 f16 matrices, stored transposed: lane L names row (L & 7) of matrix (L >> 3)
AFT_DEVI void stmT4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
#endif

template <int NA, bool HAS_TR2, bool SACT = false, bool REG_ACT = false> struct TLay {
  static constexpr int NST = (SACT && !REG_ACT && NA == 96) ? 2 : 3;
  static constexpr int XS = NA * 128;                         // one 64-channel k-slab of [NA atoms][128 ch] f16
  static constexpr int O_X = NST * STG_B;                      // 147,456 (98,304 for NA=96 SACT !REG_ACT)
  static constexpr int ACT_B = (SACT && !REG_ACT) ? (NA * 128 * 4) : 0; // f32 sAct[NA][128] (0 when REG_ACT -> <=196 KiB)
  static constexpr int O_ACT = O_X + 2 * XS;
  static constexpr int O_H = O_ACT + ACT_B;                    // h^T [NA][64 hidden] f16, one a consumer warpgroup
  static constexpr int ATT_STR = 272;                          // bytes a row of att [NA][128 ch] f16 (+16 B pad)
  static constexpr int O_ATT = SACT ? O_H : (O_H + 2 * XS);
  static constexpr int H_ATT_B = SACT ? ((HAS_TR2 && NA * ATT_STR > 2 * XS) ? (NA * ATT_STR) : (2 * XS))
                                      : (2 * XS + (HAS_TR2 ? NA * ATT_STR : 0));
  static constexpr int O_BARS = O_H + H_ATT_B;
  static constexpr int SMEM = O_BARS + 256;
  static constexpr int OSTR = 132;                             // epilogue f32 [NA][132] a warpgroup, over dead stages+sX
  static_assert(NA % 16 == 0 && XS % 1024 == 0 && O_X % 1024 == 0 && O_H % 1024 == 0, "atomFfn90LnTK tiles");
  static_assert(SMEM + (SACT ? 1024 : 0) <= 232448, "atomFfn90LnTK shared memory");
  static_assert(!REG_ACT || SMEM + 1024 <= 200704, "atomFfn90LnTK REG_ACT fits 196 KiB carveout");
  static_assert(2 * NA * OSTR * 4 <= O_ACT, "atomFfn90LnTK epilogue scratch");
};

// Exact __umulhi modular reduction (OPUS 1e427a2: zero MUFU.RCP, zero branches, bit-exact for any sample count).
__device__ __forceinline__ int fastMod(int row, int q1, unsigned invQ) {
  const unsigned q1u = (unsigned)q1;
  const unsigned u = (unsigned)row - __umulhi((unsigned)row, invQ) * q1u;
  return (int)(u >= q1u ? u - q1u : u);
}
__device__ __forceinline__ int atomTileIdx5(int A, int q1) {
  if (A != 5 * q1) return (int)blockIdx.x;
  const unsigned s = blockIdx.x % 5u;
  return (int)(s * (gridDim.x / 5u) + min(s, gridDim.x % 5u) + blockIdx.x / 5u);
}

template <int N>
__device__ __forceinline__ float4 selectF4(const float4 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
template <int N>
__device__ __forceinline__ float selectF1(const float (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
template <int N>
__device__ __forceinline__ uint2 selectU2(const uint2 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
// S5 (OPUS 42252ea8 generalized to NA=80 and NA=96): map logical slot idx = b*NA + srow to (pos = idx/5, samp = idx%5)
// so row = samp*q1 + pos. A consumer warp covers RW=10 (NA=80 -> NC=2) or RW=12 (NA=96 -> NC=4) rows sharing only NC
// step-invariant conditioning rows (gate, scale, shift, tg, postMask), also unlocking REG_ACT + NST=3 on NA=96!
template <bool HAS_TR2, int NA, bool NO_RES = false, bool SACT = false, bool FULL = false, bool REG_ACT = false, bool S5 = false, bool C16 = false, bool HACC = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnTK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  static_assert(NA == 80 || NA == 96, "mmaSST supports NA=80 or NA=96");
  static_assert(!(SACT && NO_RES), "SACT requires !NO_RES");
  static_assert(!FULL || SACT, "atomFfn90LnTK FULL requires SACT");
  static_assert(!REG_ACT || FULL || S5, "atomFfn90LnTK REG_ACT requires FULL or S5");
  static_assert(!S5 || SACT, "atomFfn90LnTK S5 requires SACT");
  static_assert(!C16 || S5, "atomFfn90LnTK C16 requires S5");
  using L = TLay<NA, HAS_TR2, SACT, REG_ACT>;
  constexpr int NST = L::NST, XS = L::XS, RW = NA / 8;   // RW: atom rows a consumer warp in the prologue / epilogue
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStg = smem;
  uint8_t* sX = smem + L::O_X;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4, w4 = cwarp & 3;
  const int a0 = (S5 ? (int)blockIdx.x : ((NA == 80) ? atomTileIdx5(p.A, p.q1) : (int)blockIdx.x)) * NA;
  constexpr int NC = S5 ? (NA == 80 ? 2 : 4) : RW;
  const int idx0 = a0 + cwarp * RW;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int rem0 = S5 ? (idx0 - pos0 * 5) : 0;
  auto ci = [&](int r) {
    if constexpr (!S5) return r;
    else if constexpr (NA == 80) return r / 5;
    else { const int u = rem0 + r; return (u >= 15) ? 3 : ((u >= 10) ? 2 : ((u >= 5) ? 1 : 0)); }
  };
  auto rowOf = [&](int r) {
    if constexpr (!S5) return idx0 + r;
    else { const int d = ci(r), smp = (NA == 80) ? (r % 5) : ((rem0 + r) - 5 * d); return smp * p.q1 + pos0 + d; }
  };
  auto okOf = [&](int r) {
    if constexpr (FULL) return true;
    else return (idx0 + r) < p.A;
  };
  float* sAct = reinterpret_cast<float*>(smem + L::O_ACT);
  float4 gPre[C16 ? 1 : NC], scPre[C16 ? 1 : NC], shPre[C16 ? 1 : NC];
  uint2 gPreH[C16 ? NC : 1], scPreH[C16 ? NC : 1], shPreB[C16 ? NC : 1];
  float4 aReg[REG_ACT ? RW : 1];
  const bool fastRow = FULL || (a0 + NA <= p.A && p.q1 >= RW);
  const int p0 = (SACT && !S5 && fastRow) ? fastMod(a0 + cwarp * RW, p.q1, p.invQ) : 0;
  const int Q = p.q1;
  if constexpr (SACT) {
    auto ldAct = [&](int row) -> float4 {
      if constexpr (C16) {
        if (p.actIn16) return bf2f4(__ldca(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128) + lane));
      }
      return __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane);
    };
    if constexpr (REG_ACT) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        aReg[r] = okOf(r) ? ldAct(row) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    } else {
      float4 a10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        a10[r] = okOf(r) ? ldAct(row) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r;
        reinterpret_cast<float4*>(sAct + srow * 128)[lane] = a10[r];
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const int pr = pos0 + c;
        if constexpr (C16) {
          if (FULL || pr < Q) {
            gPreH[c]  = __ldca(reinterpret_cast<const uint2*>(p.gate16  + (size_t)pr * 128) + lane);
            scPreH[c] = __ldca(reinterpret_cast<const uint2*>(p.scale16 + (size_t)pr * 128) + lane);
            shPreB[c] = __ldca(reinterpret_cast<const uint2*>(p.shift16 + (size_t)pr * 128) + lane);
          } else {
            gPreH[c] = scPreH[c] = shPreB[c] = make_uint2(0u, 0u);
          }
        } else {
          if (FULL || pr < Q) {
            gPre[c]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[c] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[c] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          } else {
            gPre[c] = scPre[c] = shPre[c] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
    } else if (fastRow) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int pr = (p0 + r >= Q) ? (p0 + r - Q) : (p0 + r);
        gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
        scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      }
    } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = a0 + cwarp * RW + r;
        if (row < p.A) {
          const int pr = fastMod(row, p.q1, p.invQ);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else {
          gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
  }
  PDL_WAIT();       // (pdlLaunch: producer weight loads and optional consumer sAct preload already under way)
  PDL_TRIGGER();
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
  auto xoff = [&](int srow) { return slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub; };
  // stmatrix .trans addressing: lane L stores row (L & 7) of matrix (L >> 3); matrices 2i / 2i+1 are the accumulator's
  // rows 16 w4 + 0..7 / + 8..15 of 8-column block (2 j + i)
  const int mi = lane >> 3, mj = lane & 7;
  auto rowsT = [&](float (&d)[NA / 2], int j, auto&& store) {         // block pair j: columns 16 j .. 16 j + 15
    const int c0 = 2 * j;
    const uint32_t r0 = pack2h(d[4 * c0 + 0], d[4 * c0 + 1]), r1 = pack2h(d[4 * c0 + 2], d[4 * c0 + 3]);
    const uint32_t r2 = pack2h(d[4 * c0 + 4], d[4 * c0 + 5]), r3 = pack2h(d[4 * c0 + 6], d[4 * c0 + 7]);
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    store(atom, row0, r0, r1, r2, r3);
  };

  // ---- the residual, the adaptive LayerNorm -> sX (and, HAS_TR2, the attention's output projection first)
  if constexpr (HAS_TR2) {
    uint8_t* sAtt = smem + L::O_ATT;
    if constexpr (SACT) {
      uint2 y10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        y10[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r;
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = y10[r];
      }
    } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        const uint2 y = (row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = y;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;              // W_tr2^T rows 64 wg .. 64 wg + 63 (output channels)
    const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
    float att[HACC ? 1 : NA / 2];
    uint32_t attH[HACC ? NA / 4 : 1];
    if constexpr (HACC) {
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSSTh<0, NA>(attH, dSt + 0u,             dSx + 0u);
      mmaSSTh<1, NA>(attH, dSt + 2u,             dSx + 2u);
      mmaSSTh<1, NA>(attH, dSt + 4u,             dSx + 4u);
      mmaSSTh<1, NA>(attH, dSt + 6u,             dSx + 6u);
      mmaSSTh<1, NA>(attH, dSt + 1024u + 0u,     dSx + (uint64_t)(XS >> 4) + 0u);
      mmaSSTh<1, NA>(attH, dSt + 1024u + 2u,     dSx + (uint64_t)(XS >> 4) + 2u);
      mmaSSTh<1, NA>(attH, dSt + 1024u + 4u,     dSx + (uint64_t)(XS >> 4) + 4u);
      mmaSSTh<1, NA>(attH, dSt + 1024u + 6u,     dSx + (uint64_t)(XS >> 4) + 6u);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    } else {
      fenceF(att);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaSST<0, NA>(att, dSt + 0u,             dSx + 0u);
      mmaSST<1, NA>(att, dSt + 2u,             dSx + 2u);
      mmaSST<1, NA>(att, dSt + 4u,             dSx + 4u);
      mmaSST<1, NA>(att, dSt + 6u,             dSx + 6u);
      mmaSST<1, NA>(att, dSt + 1024u + 0u,     dSx + (uint64_t)(XS >> 4) + 0u);
      mmaSST<1, NA>(att, dSt + 1024u + 2u,     dSx + (uint64_t)(XS >> 4) + 2u);
      mmaSST<1, NA>(att, dSt + 1024u + 4u,     dSx + (uint64_t)(XS >> 4) + 4u);
      mmaSST<1, NA>(att, dSt + 1024u + 6u,     dSx + (uint64_t)(XS >> 4) + 6u);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    auto storeAtt = [&](uint32_t sAtt_u) {
      if constexpr (HACC) {
        fenceR(attH);
#pragma unroll
        for (int j = 0; j < NA / 16; ++j) {
          const int c0 = 2 * j;
          const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
          stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2),
                attH[2 * c0 + 0], attH[2 * c0 + 1], attH[2 * c0 + 2], attH[2 * c0 + 3]);
        }
      } else {
        fenceF(att);
#pragma unroll
        for (int j = 0; j < NA / 16; ++j) {
          rowsT(att, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
            stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2), r0, r1, r2, r3);
          });
        }
      }
    };
    if constexpr (SACT) {
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      storeAtt(su(sAtt));
      asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
      if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        uint2 h2 = make_uint2(0u, 0u);
        if (okOf(r)) {
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
          const int c = ci(r);
          float4 gv, sc, sh;
          if constexpr (C16) {
            gv = u2f4(selectU2<NC>(gPreH, c)); sc = u2f4(selectU2<NC>(scPreH, c)); sh = bf2f4(selectU2<NC>(shPreB, c));
          } else {
            gv = selectF4<NC>(gPre, c); sc = selectF4<NC>(scPre, c); sh = selectF4<NC>(shPre, c);
          }
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) { reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v; }
          else if constexpr (REG_ACT) { aReg[r] = v; }
          else { reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v; }
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    } else {
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      storeAtt(su(sAtt));
      asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");                 // (both halves of att; both warpgroups done with stage 0 and sX)
      if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    }
  } else {
    if constexpr (SACT) {
      uint2 y10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        y10[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        uint2 h2 = make_uint2(0u, 0u);
        if (okOf(r)) {
          float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const int c = ci(r);
          const float4 dv = u2f4(y10[r]);
          float4 gv, sc, sh;
          if constexpr (C16) {
            gv = u2f4(selectU2<NC>(gPreH, c)); sc = u2f4(selectU2<NC>(scPreH, c)); sh = bf2f4(selectU2<NC>(shPreB, c));
          } else {
            gv = selectF4<NC>(gPre, c); sc = selectF4<NC>(scPre, c); sh = selectF4<NC>(shPre, c);
          }
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          if (p.out) { reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v; }
          else if constexpr (REG_ACT) { aReg[r] = v; }
          else { reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v; }
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    } else {
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = a0 + srow;
        uint2 h2 = make_uint2(0u, 0u);
        if (row < p.A) {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          if constexpr (!NO_RES) {
            const uint2 y = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
            const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
            const float4 dv = u2f4(y);
            v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          }
          const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          const float4 sh = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                          pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
        }
        *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  // ---- the hidden chunks, alternating between the two consumer warpgroups: g^T, v^T [64 hidden][NA] -> h^T -> o^T += W_dn^T h^T
  float o0[HACC ? 1 : NA / 2], o1[HACC ? 1 : NA / 2];
  uint32_t o0H[HACC ? NA / 4 : 1], o1H[HACC ? NA / 4 : 1];
  if (p.nChunks <= wg) {
    if constexpr (HACC) {
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) { o0H[i] = 0u; o1H[i] = 0u; }
    } else {
#pragma unroll
      for (int i = 0; i < NA / 2; ++i) { o0[i] = 0.f; o1[i] = 0.f; }
    }
  }
  uint8_t* sH = smem + L::O_H + wg * XS;
  const uint32_t sH_u = su(sH);
  const uint64_t dSx0 = desc128(sX_u), dSh0 = desc128(sH_u);
  int prevS = -1;
  for (int h = wg; h < p.nChunks; h += 2) {
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    if constexpr (NST == 2) {
      if (prevS >= 0) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        if constexpr (HACC) { fenceR(o0H); fenceR(o1H); } else { fenceF(o0); fenceF(o1); }
        if (lane == 0) barArrive(empty + prevS);
        prevS = -1;
      }
    }
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_B);
    const uint64_t dSt = desc128(st);
    if constexpr (HACC) {
      uint32_t gvH[NA / 4], vvH[NA / 4];
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
          if (ks == 0 && kk == 0) { mmaSSTh<0, NA>(gvH, da, db); }
          else                    { mmaSSTh<1, NA>(gvH, da, db); }
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t da = dSt + 512u + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
          if (ks == 0 && kk == 0) { mmaSSTh<0, NA>(vvH, da, db); }
          else                    { mmaSSTh<1, NA>(vvH, da, db); }
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceR(gvH);
      if (prevS >= 0) {
        fenceR(o0H); fenceR(o1H);
        if (lane == 0) barArrive(empty + prevS);
      }
      uint32_t sl[NA / 4];
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        uint32_t g2, th;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g2) : "r"(gvH[i]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl[i]) : "r"(g2), "r"(th));
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceR(vvH);
#pragma unroll
      for (int j = 0; j < NA / 16; ++j) {
        const int c0 = 2 * j;
        uint32_t r0, r1, r2, r3;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(sl[2 * c0 + 0]), "r"(vvH[2 * c0 + 0]));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(sl[2 * c0 + 1]), "r"(vvH[2 * c0 + 1]));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl[2 * c0 + 2]), "r"(vvH[2 * c0 + 2]));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r3) : "r"(sl[2 * c0 + 3]), "r"(vvH[2 * c0 + 3]));
        const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
        stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
      const uint64_t dWd = dSt + (uint64_t)(WUP_B >> 4);
      if (h != wg) { fenceR(o0H); fenceR(o1H); }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (h == wg) {
        mmaSSTh<0, NA>(o0H, dWd, dSh0);
        mmaSSTh<0, NA>(o1H, dWd + 512u, dSh0);
      } else {
        mmaSSTh<1, NA>(o0H, dWd, dSh0);
        mmaSSTh<1, NA>(o1H, dWd + 512u, dSh0);
      }
#pragma unroll
      for (int kk = 1; kk < 4; ++kk) {
        mmaSSTh<1, NA>(o0H, dWd + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
        mmaSSTh<1, NA>(o1H, dWd + 512u + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    } else {
      float gv[NA / 2], vv[NA / 2];
#if !defined(AF3_AFFNT_FAST) || AF3_AFFNT_FAST
      // Split gv and vv into separate WGMMA groups so f16x2 SiLU(gv) overlaps behind vv WGMMA!
      fenceF(gv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
          if (ks == 0 && kk == 0) { mmaSST<0, NA>(gv, da, db); }
          else                    { mmaSST<1, NA>(gv, da, db); }
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      fenceF(vv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t da = dSt + 512u + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
          if (ks == 0 && kk == 0) { mmaSST<0, NA>(vv, da, db); }
          else                    { mmaSST<1, NA>(vv, da, db); }
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      fenceF(gv);
      if (prevS >= 0) {
        fenceF(o0); fenceF(o1);
        if (lane == 0) barArrive(empty + prevS);
      }
      uint32_t sl[NA / 4];
#pragma unroll
      for (int i = 0; i < NA / 4; ++i) {
        uint32_t g2 = pack2h(0.5f * gv[2 * i], 0.5f * gv[2 * i + 1]), th;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl[i]) : "r"(g2), "r"(th));
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fenceF(vv);
#pragma unroll
      for (int j = 0; j < NA / 16; ++j) {
        const int c0 = 2 * j;
        uint32_t r0, r1, r2, r3;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(sl[2 * c0 + 0]), "r"(pack2h(vv[4 * c0 + 0], vv[4 * c0 + 1])));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(sl[2 * c0 + 1]), "r"(pack2h(vv[4 * c0 + 2], vv[4 * c0 + 3])));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl[2 * c0 + 2]), "r"(pack2h(vv[4 * c0 + 4], vv[4 * c0 + 5])));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r3) : "r"(sl[2 * c0 + 3]), "r"(pack2h(vv[4 * c0 + 6], vv[4 * c0 + 7])));
        const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
        stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
      }
#else
      fenceF(gv); fenceF(vv);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t wa = st + (uint32_t)(ks * 16384 + kk * 32), xb = sX_u + (uint32_t)(ks * XS + kk * 32);
          if (ks == 0 && kk == 0) {
            mmaSST<0, NA>(gv, desc128(wa), desc128(xb));
            mmaSST<0, NA>(vv, desc128(wa + 8192u), desc128(xb));
          } else {
            mmaSST<1, NA>(gv, desc128(wa), desc128(xb));
            mmaSST<1, NA>(vv, desc128(wa + 8192u), desc128(xb));
          }
        }
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");   // (this chunk's up, and the previous chunk's down)
      fenceF(gv); fenceF(vv);
      if (prevS >= 0) {
        fenceF(o0); fenceF(o1);
        if (lane == 0) barArrive(empty + prevS);
      }
#pragma unroll
      for (int i = 0; i < NA / 2; ++i) { const float g = gv[i]; gv[i] = g * sigm(g) * vv[i]; }
#pragma unroll
      for (int j = 0; j < NA / 16; ++j) {
        rowsT(gv, j, [&](int atom, int row0, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
          stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
        });
      }
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
      const uint64_t dWd = dSt + (uint64_t)(WUP_B >> 4);
      if (h == wg) { fenceF(o0); fenceF(o1); }
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (h == wg) {
        mmaSST<0, NA>(o0, dWd, dSh0);
        mmaSST<0, NA>(o1, dWd + 512u, dSh0);
      } else {
        mmaSST<1, NA>(o0, dWd, dSh0);
        mmaSST<1, NA>(o1, dWd + 512u, dSh0);
      }
#pragma unroll
      for (int kk = 1; kk < 4; ++kk) {
        mmaSST<1, NA>(o0, dWd + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
        mmaSST<1, NA>(o1, dWd + 512u + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    prevS = s;
  }
  float4 tg10[C16 ? 1 : NC];
  uint2 tg10H[C16 ? NC : 1];
  float pm10[NC];
#if !defined(AF3_AFFNT_FAST) || AF3_AFFNT_FAST
  if constexpr (SACT) {
    if (!p.out) {
      if constexpr (S5) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          const int pr = pos0 + c;
          if constexpr (C16) {
            if (FULL || pr < Q) {
              tg10H[c] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
              pm10[c] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
            } else {
              tg10H[c] = make_uint2(0u, 0u); pm10[c] = 1.f;
            }
          } else {
            if (FULL || pr < Q) {
              tg10[c] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
              pm10[c] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
            } else {
              tg10[c] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[c] = 1.f;
            }
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int row = a0 + cwarp * RW + r;
          if (FULL || row < p.A) {
            const int pr = fastRow ? ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r)) : fastMod(row, p.q1, p.invQ);
            tg10[r] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
            pm10[r] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
          } else {
            tg10[r] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[r] = 1.f;
          }
        }
      }
    }
  }
#endif
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  if constexpr (HACC) { fenceR(o0H); fenceR(o1H); } else { fenceF(o0); fenceF(o1); }
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  // ---- epilogue: both warpgroups' o^T -> f32 [NA][OSTR] (or f16 [NA][272] via stmatrix.trans when HACC)
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = L::OSTR, OSTRH = L::ATT_STR;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + NA * OSTR;
  uint8_t* sO0h = smem;
  uint8_t* sO1h = sO0h + NA * OSTRH;
  if constexpr (HACC) {
    const uint32_t myOh_u = su(wg ? sO1h : sO0h);
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(myOh_u + (uint32_t)(atom * OSTRH + row0 * 2),
            o0H[2 * c0 + 0], o0H[2 * c0 + 1], o0H[2 * c0 + 2], o0H[2 * c0 + 3]);
      stmT4(myOh_u + (uint32_t)(atom * OSTRH + (64 + row0) * 2),
            o1H[2 * c0 + 0], o1H[2 * c0 + 1], o1H[2 * c0 + 2], o1H[2 * c0 + 3]);
    }
  } else {
    float* myO = wg ? sO1 : sO0;
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int c = 0; c < NA / 8; ++c) {
      const int at = 8 * c + 2 * q, ch = 16 * w4 + g;
      myO[at * OSTR + ch] = o0[4 * c + 0];            myO[(at + 1) * OSTR + ch] = o0[4 * c + 1];
      myO[at * OSTR + ch + 8] = o0[4 * c + 2];        myO[(at + 1) * OSTR + ch + 8] = o0[4 * c + 3];
      myO[at * OSTR + ch + 64] = o1[4 * c + 0];       myO[(at + 1) * OSTR + ch + 64] = o1[4 * c + 1];
      myO[at * OSTR + ch + 72] = o1[4 * c + 2];       myO[(at + 1) * OSTR + ch + 72] = o1[4 * c + 3];
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  auto loadO0 = [&](int srow) -> float4 {
    if constexpr (HACC) return u2f4(*reinterpret_cast<const uint2*>(sO0h + srow * OSTRH + lane * 8));
    else                return reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
  };
  auto loadO1 = [&](int srow) -> float4 {
    if constexpr (HACC) return u2f4(*reinterpret_cast<const uint2*>(sO1h + srow * OSTRH + lane * 8));
    else                return reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
  };
  if constexpr (SACT) {
    if (!p.out) {
#if defined(AF3_AFFNT_FAST) && !AF3_AFFNT_FAST
#pragma unroll
      for (int r = 0; r < NC; ++r) {
        const int pr = S5 ? (pos0 + r) : fastMod(a0 + cwarp * RW + r, p.q1, p.invQ);
        if (S5 ? (pr < Q) : (a0 + cwarp * RW + r < p.A)) {
          tg10[r] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          pm10[r] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
        } else {
          tg10[r] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[r] = 1.f;
        }
      }
#endif
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        if (okOf(r)) {
          const float4 v0 = loadO0(srow);
          const float4 v1 = loadO1(srow);
          float4 xv = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
          const int c = ci(r);
          float4 tgv;
          if constexpr (C16) { tgv = u2f4(selectU2<NC>(tg10H, c)); }
          else               { tgv = selectF4<NC>(tg10, c); }
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (v0.x + v1.x) * tgv.x; xv.y += (v0.y + v1.y) * tgv.y;
            xv.z += (v0.z + v1.z) * tgv.z; xv.w += (v0.w + v1.w) * tgv.w;
          }
          if (p.postMask) {
            const float m = selectF1<NC>(pm10, c);
            xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
          }
          if constexpr (C16) {
            if (p.actOut16) reinterpret_cast<uint2*>(p.actBf16 + (size_t)row * 128)[lane] = f42bf2(xv);
            else            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          } else {
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          }
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      }
    } else {
#pragma unroll 2
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r, row = rowOf(r);
        if (okOf(r)) {
          const float4 v0 = loadO0(srow);
          const float4 v1 = loadO1(srow);
          const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        }
      }
    }
  } else {
#pragma unroll 2
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r, row = a0 + srow;
      if (row < p.A) {
        const float4 v0 = loadO0(srow);
        const float4 v1 = loadO1(srow);
        if (p.out) {
          const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
          reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        } else {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          if constexpr (NO_RES) {
            const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
            const float4 av = u2f4(__ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane));
            xv.x += av.x * gv.x; xv.y += av.y * gv.y; xv.z += av.z * gv.z; xv.w += av.w * gv.w;
          }
          const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          if (p.roundOut) {
            const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
            const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
            xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
          } else {
            xv.x += (v0.x + v1.x) * tgv.x; xv.y += (v0.y + v1.y) * tgv.y;
            xv.z += (v0.z + v1.z) * tgv.z; xv.w += (v0.w + v1.w) * tgv.w;
          }
          if (p.postMask) {
            const float m = __ldg(p.postMask + pr);
            xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
          }
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
          if (p.act16Out) {
            const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
            reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
                make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
          }
        }
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// Fused FP16 Atom Ffn(b) + Qkv(b+1) kernel (NA=80 REG_ACT or NA=96 SACT, S5=true, HACC=true, ZERO extra SMEM).
// 100% SHA-256 bit-exact with atomFfn90LnTK<..., HACC=true> + atomQkv90LnTK/2K<..., HACC=true>.
template <bool HAS_TR2, int NA, bool FULL, bool C16>
__global__ void __launch_bounds__(384, 1) atomFfnQkv90LnTK(const __grid_constant__ FfnQkvLnParams p) {
#if LF_TRI90
  static_assert(NA == 80 || NA == 96, "atomFfnQkv90LnTK supports NA=80 or NA=96");
  constexpr bool REG_ACT = (NA == 80);
  using L = TLay<NA, HAS_TR2, true, REG_ACT>;
  constexpr int NST = L::NST, XS = L::XS, RW = NA / 8, NC = (NA == 80 ? 2 : 4), OST = L::ATT_STR;
  static_assert(2 * NA * OST <= 65536, "atomFfnQkv90LnTK sO0h+sO1h fits below 64 KiB");
  static_assert(NA != 80 || (98304 + WUP_B <= L::O_X && L::H_ATT_B >= 2 * XS), "NA=80 QKV SMEM");
  static_assert(NA != 96 || (65536 + WUP_B <= L::O_X && L::O_ACT + WUP_B <= L::O_H && L::H_ATT_B >= 2 * XS), "NA=96 QKV SMEM");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStg = smem;
  uint8_t* sX   = smem + L::O_X;
  uint64_t* full      = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty     = full + NST;
  uint64_t* qkvFull   = empty + NST;
  uint64_t* ffnDone   = qkvFull + 4;
  uint64_t* qkvEpDone = ffnDone + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tm_up), "l"(&p.tm_dn), "l"(&p.tm_qkv));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(qkvFull + s, 1); }
    barInit(ffnDone, 1);
    barInit(qkvEpDone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
      }
      auto issueQkv = [&](int sl, uint32_t off) __attribute__((always_inline)) {
        const uint32_t st = su(smem + off);
        barExpect(qkvFull + sl, WUP_B);
        tma3(st,          &p.tm_qkv, qkvFull + sl, 0,  0, sl);
        tma3(st + 16384u, &p.tm_qkv, qkvFull + sl, 64, 0, sl);
      };
      barWait(ffnDone, 0);
      issueQkv(0, 65536u);
      if constexpr (NA == 80) {
        issueQkv(2, 98304u);
        barWait(qkvEpDone, 0);
        issueQkv(1, 0u);
        issueQkv(3, 32768u);
      } else {
        barWait(qkvEpDone, 0);
        issueQkv(2, (uint32_t)L::O_ACT);
        issueQkv(1, 0u);
        issueQkv(3, 32768u);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4, w4 = cwarp & 3;
  const int a0 = (int)blockIdx.x * NA;
  const int idx0 = a0 + cwarp * RW;
  const int pos0 = idx0 / 5;
  const int rem0 = idx0 - pos0 * 5;
  auto ci = [&](int r) {
    if constexpr (NA == 80) return r / 5;
    else { const int u = rem0 + r; return (u >= 15) ? 3 : ((u >= 10) ? 2 : ((u >= 5) ? 1 : 0)); }
  };
  auto rowOf = [&](int r) {
    const int d = ci(r), smp = (NA == 80) ? (r % 5) : ((rem0 + r) - 5 * d);
    return smp * p.q1 + pos0 + d;
  };
  auto okOf = [&](int r) {
    if constexpr (FULL) return true;
    else return (idx0 + r) < p.A;
  };
  float* sAct = reinterpret_cast<float*>(smem + L::O_ACT);
  float4 gPre[C16 ? 1 : NC], scPre[C16 ? 1 : NC], shPre[C16 ? 1 : NC];
  uint2 gPreH[C16 ? NC : 1], scPreH[C16 ? NC : 1], shPreB[C16 ? NC : 1];
  float4 aReg[REG_ACT ? RW : 1];
  const int Q = p.q1;
  {
    auto ldAct = [&](int row) -> float4 {
      if constexpr (C16) {
        if (p.actIn16) return bf2f4(__ldca(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128) + lane));
      }
      return __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane);
    };
    if constexpr (REG_ACT) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        aReg[r] = okOf(r) ? ldAct(row) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    } else {
      float4 a10[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = rowOf(r);
        a10[r] = okOf(r) ? ldAct(row) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = cwarp * RW + r;
        reinterpret_cast<float4*>(sAct + srow * 128)[lane] = a10[r];
      }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int pr = pos0 + c;
      if constexpr (C16) {
        if (FULL || pr < Q) {
          gPreH[c]  = __ldca(reinterpret_cast<const uint2*>(p.gate16  + (size_t)pr * 128) + lane);
          scPreH[c] = __ldca(reinterpret_cast<const uint2*>(p.scale16 + (size_t)pr * 128) + lane);
          shPreB[c] = __ldca(reinterpret_cast<const uint2*>(p.shift16 + (size_t)pr * 128) + lane);
        } else { gPreH[c] = scPreH[c] = shPreB[c] = make_uint2(0u, 0u); }
      } else {
        if (FULL || pr < Q) {
          gPre[c]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[c] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[c] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else { gPre[c] = scPre[c] = shPre[c] = make_float4(0.f, 0.f, 0.f, 0.f); }
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub8 = (col8 & 1u) << 3;
  auto xoff = [&](int srow) { return slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub8; };
  const int mi = lane >> 3, mj = lane & 7;

  if constexpr (HAS_TR2) {
    uint8_t* sAtt = smem + L::O_ATT;
    uint2 y10[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      y10[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = y10[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
    uint32_t attH[NA / 4];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSSTh<0, NA>(attH, dSt + 0u,             dSx + 0u);
    mmaSSTh<1, NA>(attH, dSt + 2u,             dSx + 2u);
    mmaSSTh<1, NA>(attH, dSt + 4u,             dSx + 4u);
    mmaSSTh<1, NA>(attH, dSt + 6u,             dSx + 6u);
    mmaSSTh<1, NA>(attH, dSt + 1024u + 0u,     dSx + (uint64_t)(XS >> 4) + 0u);
    mmaSSTh<1, NA>(attH, dSt + 1024u + 2u,     dSx + (uint64_t)(XS >> 4) + 2u);
    mmaSSTh<1, NA>(attH, dSt + 1024u + 4u,     dSx + (uint64_t)(XS >> 4) + 4u);
    mmaSSTh<1, NA>(attH, dSt + 1024u + 6u,     dSx + (uint64_t)(XS >> 4) + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(attH);
    const uint32_t sAtt_u = su(sAtt);
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(sAtt_u + (uint32_t)(atom * OST + (64 * wg + row0) * 2),
            attH[2 * c0 + 0], attH[2 * c0 + 1], attH[2 * c0 + 2], attH[2 * c0 + 3]);
    }
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (okOf(r)) {
        float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
        const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * OST + lane * 8));
        const int c = ci(r);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selectU2<NC>(gPreH, c)); sc = u2f4(selectU2<NC>(scPreH, c)); sh = bf2f4(selectU2<NC>(shPreB, c));
        } else {
          gv = selectF4<NC>(gPre, c); sc = selectF4<NC>(scPre, c); sh = selectF4<NC>(shPre, c);
        }
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (REG_ACT) { aReg[r] = v; }
        else { reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v; }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
    }
  } else {
    uint2 y10[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      y10[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      uint2 h2 = make_uint2(0u, 0u);
      if (okOf(r)) {
        float4 v = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
        const int c = ci(r);
        const float4 dv = u2f4(y10[r]);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selectU2<NC>(gPreH, c)); sc = u2f4(selectU2<NC>(scPreH, c)); sh = bf2f4(selectU2<NC>(shPreB, c));
        } else {
          gv = selectF4<NC>(gPre, c); sc = selectF4<NC>(scPre, c); sh = selectF4<NC>(shPre, c);
        }
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (REG_ACT) { aReg[r] = v; }
        else { reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v; }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      *reinterpret_cast<uint2*>(sX + xoff(srow)) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  uint32_t o0H[NA / 4], o1H[NA / 4];
  if (p.nChunks <= wg) {
#pragma unroll
    for (int i = 0; i < NA / 4; ++i) { o0H[i] = 0u; o1H[i] = 0u; }
  }
  uint8_t* sH = smem + L::O_H + wg * XS;
  const uint32_t sH_u = su(sH);
  const uint64_t dSx0 = desc128(sX_u), dSh0 = desc128(sH_u);
  int prevS = -1;
  for (int h = wg; h < p.nChunks; h += 2) {
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    if constexpr (NST == 2) {
      if (prevS >= 0) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceR(o0H); fenceR(o1H);
        if (lane == 0) barArrive(empty + prevS);
        prevS = -1;
      }
    }
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_B);
    const uint64_t dSt = desc128(st);
    uint32_t gvH[NA / 4], vvH[NA / 4];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) { mmaSSTh<0, NA>(gvH, da, db); }
        else                    { mmaSSTh<1, NA>(gvH, da, db); }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + 512u + (uint64_t)(ks * 1024 + kk * 2), db = dSx0 + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) { mmaSSTh<0, NA>(vvH, da, db); }
        else                    { mmaSSTh<1, NA>(vvH, da, db); }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fenceR(gvH);
    if (prevS >= 0) {
      fenceR(o0H); fenceR(o1H);
      if (lane == 0) barArrive(empty + prevS);
    }
    uint32_t sl[NA / 4];
#pragma unroll
    for (int i = 0; i < NA / 4; ++i) {
      uint32_t g2, th;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g2) : "r"(gvH[i]), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(g2));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl[i]) : "r"(g2), "r"(th));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(vvH);
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      const int c0 = 2 * j;
      uint32_t r0, r1, r2, r3;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(sl[2 * c0 + 0]), "r"(vvH[2 * c0 + 0]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(sl[2 * c0 + 1]), "r"(vvH[2 * c0 + 1]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl[2 * c0 + 2]), "r"(vvH[2 * c0 + 2]));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r3) : "r"(sl[2 * c0 + 3]), "r"(vvH[2 * c0 + 3]));
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(sH_u + (uint32_t)(atom * 128 + ((((row0 >> 3) ^ (atom & 7))) << 4)), r0, r1, r2, r3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const uint64_t dWd = dSt + (uint64_t)(WUP_B >> 4);
    if (h != wg) { fenceR(o0H); fenceR(o1H); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if (h == wg) {
      mmaSSTh<0, NA>(o0H, dWd, dSh0);
      mmaSSTh<0, NA>(o1H, dWd + 512u, dSh0);
    } else {
      mmaSSTh<1, NA>(o0H, dWd, dSh0);
      mmaSSTh<1, NA>(o1H, dWd + 512u, dSh0);
    }
#pragma unroll
    for (int kk = 1; kk < 4; ++kk) {
      mmaSSTh<1, NA>(o0H, dWd + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
      mmaSSTh<1, NA>(o1H, dWd + 512u + (uint64_t)(kk * 2), dSh0 + (uint64_t)(kk * 2));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    prevS = s;
  }

  float4 tg10[C16 ? 1 : NC];
  uint2 tg10H[C16 ? NC : 1];
  float pm10[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int pr = pos0 + c;
    if constexpr (C16) {
      if (FULL || pr < Q) {
        tg10H[c] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
        pm10[c]  = p.postMask ? __ldg(p.postMask + pr) : 1.f;
      } else { tg10H[c] = make_uint2(0u, 0u); pm10[c] = 1.f; }
    } else {
      if (FULL || pr < Q) {
        tg10[c] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        pm10[c] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
      } else { tg10[c] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[c] = 1.f; }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(o0H); fenceR(o1H);
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if (cwarp == 0 && lane == 0) barArrive(ffnDone);
  uint8_t* sO0h = smem;
  uint8_t* sO1h = sO0h + NA * OST;
  const uint32_t myOh_u = su(wg ? sO1h : sO0h);
#pragma unroll
  for (int j = 0; j < NA / 16; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    stmT4(myOh_u + (uint32_t)(atom * OST + row0 * 2),
          o0H[2 * c0 + 0], o0H[2 * c0 + 1], o0H[2 * c0 + 2], o0H[2 * c0 + 3]);
    stmT4(myOh_u + (uint32_t)(atom * OST + (64 + row0) * 2),
          o1H[2 * c0 + 0], o1H[2 * c0 + 1], o1H[2 * c0 + 2], o1H[2 * c0 + 3]);
  }
  uint2 qsH[C16 ? NC : 1], qhB[C16 ? NC : 1], ksH[C16 ? NC : 1], khB[C16 ? NC : 1];
  float4 qsF[C16 ? 1 : NC], qhF[C16 ? 1 : NC], ksF[C16 ? 1 : NC], khF[C16 ? 1 : NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int pr = pos0 + c;
    if constexpr (C16) {
      if (FULL || pr < Q) {
        qsH[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvQScale16 + (size_t)pr * 128) + lane);
        qhB[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvQShift16 + (size_t)pr * 128) + lane);
        ksH[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvKScale16 + (size_t)pr * 128) + lane);
        khB[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvKShift16 + (size_t)pr * 128) + lane);
      } else { qsH[c] = qhB[c] = ksH[c] = khB[c] = make_uint2(0u, 0u); }
    } else {
      if (FULL || pr < Q) {
        qsF[c] = __ldca(reinterpret_cast<const float4*>(p.qkvQScale + (size_t)pr * 128) + lane);
        qhF[c] = __ldca(reinterpret_cast<const float4*>(p.qkvQShift + (size_t)pr * 128) + lane);
        ksF[c] = __ldca(reinterpret_cast<const float4*>(p.qkvKScale + (size_t)pr * 128) + lane);
        khF[c] = __ldca(reinterpret_cast<const float4*>(p.qkvKShift + (size_t)pr * 128) + lane);
      } else { qsF[c] = qhF[c] = ksF[c] = khF[c] = make_float4(0.f, 0.f, 0.f, 0.f); }
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  uint8_t* sXq = smem + L::O_X;
  uint8_t* sXk = smem + L::O_H;
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int srow = cwarp * RW + r, row = rowOf(r);
    uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
    if (okOf(r)) {
      const float4 v0 = u2f4(*reinterpret_cast<const uint2*>(sO0h + srow * OST + lane * 8));
      const float4 v1 = u2f4(*reinterpret_cast<const uint2*>(sO1h + srow * OST + lane * 8));
      float4 xv = REG_ACT ? aReg[r] : reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
      const int c = ci(r);
      float4 tgv;
      if constexpr (C16) { tgv = u2f4(selectU2<NC>(tg10H, c)); }
      else               { tgv = selectF4<NC>(tg10, c); }
      if (p.roundOut) {
        const __half2 q0 = __floats2half2_rn(v0.x + v1.x, v0.y + v1.y), q1 = __floats2half2_rn(v0.z + v1.z, v0.w + v1.w);
        const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
        xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
      } else {
        xv.x += (v0.x + v1.x) * tgv.x; xv.y += (v0.y + v1.y) * tgv.y;
        xv.z += (v0.z + v1.z) * tgv.z; xv.w += (v0.w + v1.w) * tgv.w;
      }
      if (p.postMask) {
        const float m = selectF1<NC>(pm10, c);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      if constexpr (C16) {
        if (p.actOut16) {
          const uint2 xb = f42bf2(xv);
          reinterpret_cast<uint2*>(p.actBf16 + (size_t)row * 128)[lane] = xb;
          xv = bf2f4(xb);
        } else {
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        }
      } else {
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
      }
      float sum = (xv.x + xv.y) + (xv.z + xv.w);
      float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
#pragma unroll
      for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
      const float mean = sum * (1.f / 128.f);
      const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
      const float miQ = -mean * inv;
      const float n0 = fmaf(xv.x, inv, miQ), n1 = fmaf(xv.y, inv, miQ), n2 = fmaf(xv.z, inv, miQ), n3 = fmaf(xv.w, inv, miQ);
      float4 qs, qh, ks, kh;
      if constexpr (C16) {
        qs = u2f4(selectU2<NC>(qsH, c)); qh = bf2f4(selectU2<NC>(qhB, c));
        ks = u2f4(selectU2<NC>(ksH, c)); kh = bf2f4(selectU2<NC>(khB, c));
      } else {
        qs = selectF4<NC>(qsF, c); qh = selectF4<NC>(qhF, c);
        ks = selectF4<NC>(ksF, c); kh = selectF4<NC>(khF, c);
      }
      hq = make_uint2(pack2h(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y)),
                      pack2h(fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w)));
      hk = make_uint2(pack2h(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y)),
                      pack2h(fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w)));
    }
    const uint32_t off = xoff(srow);
    *reinterpret_cast<uint2*>(sXq + off) = hq;
    *reinterpret_cast<uint2*>(sXk + off) = hk;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if (cwarp == 0 && lane == 0) barArrive(qkvEpDone);

  // ---- Block b+1 QKV: WG 0 runs Q (sl=0) & G (sl=1) on sXq; WG 1 runs K (sl=2) & V (sl=3) on sXk.
  // Overlap G/V WGMMA asynchronously behind Q/K SMEM-read + global-store epilogue!
  const uint64_t dSxQkv = desc128(su(wg == 0 ? sXq : sXk));
  half* dstBase = (wg == 0) ? p.qkvQg : p.qkvKv;
  auto epRow = [&](int srow) {
    const int idx = a0 + srow;
    const int pos = idx / 5, smp = idx - pos * 5;
    return smp * p.q1 + pos;
  };
  const bool fastEp = FULL || (a0 + NA <= p.A && (((uintptr_t)dstBase & 15) == 0));
  const int sl0 = wg * 2, sl1 = wg * 2 + 1;
  const uint32_t sW_off0 = (wg == 0) ? 65536u : ((NA == 80) ? 98304u : (uint32_t)L::O_ACT);
  const uint32_t sW_off1 = (wg == 0) ? 0u : 32768u;
  auto issueQkvMma = [&](uint32_t (&acc0H)[NA / 4], uint32_t (&acc1H)[NA / 4], uint32_t st) __attribute__((always_inline)) {
    const uint64_t dSt = desc128(st);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSxQkv + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) {
          mmaSSTh<0, NA>(acc0H, da, db);
          mmaSSTh<0, NA>(acc1H, da + 512u, db);
        } else {
          mmaSSTh<1, NA>(acc0H, da, db);
          mmaSSTh<1, NA>(acc1H, da + 512u, db);
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };
  auto storeQkvStm = [&](const uint32_t (&acc0H)[NA / 4], const uint32_t (&acc1H)[NA / 4], uint32_t st) __attribute__((always_inline)) {
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
#pragma unroll
    for (int j = 0; j < NA / 16; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(st + (uint32_t)(atom * OST + row0 * 2),
            acc0H[2 * c0 + 0], acc0H[2 * c0 + 1], acc0H[2 * c0 + 2], acc0H[2 * c0 + 3]);
      stmT4(st + (uint32_t)(atom * OST + (64 + row0) * 2),
            acc1H[2 * c0 + 0], acc1H[2 * c0 + 1], acc1H[2 * c0 + 2], acc1H[2 * c0 + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  };
  auto writeQkvEp = [&](uint32_t sW_off, int colOff) __attribute__((always_inline)) {
    const uint8_t* sO = smem + sW_off;
    if (fastEp) {
      const int col16 = (lane & 15) * 16;
      const int col8ep = (lane & 15) * 8;
      const int subEp = lane >> 4;
#pragma unroll
      for (int j = 0; j < NA / 8; ++j) {
        const int srow = w4 * (NA / 4) + 2 * j + subEp;
        const int row = epRow(srow);
        *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8ep) =
            *reinterpret_cast<const uint4*>(sO + srow * OST + col16);
      }
    } else {
#pragma unroll 4
      for (int r = 0; r < NA / 4; ++r) {
        const int srow = w4 * (NA / 4) + r;
        if (a0 + srow < p.A) {
          const int row = epRow(srow);
          reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] =
              *reinterpret_cast<const uint2*>(sO + srow * OST + lane * 8);
        }
      }
    }
  };
  uint32_t acc0H[NA / 4], acc1H[NA / 4];
  barWait(qkvFull + sl0, 0);
  issueQkvMma(acc0H, acc1H, su(smem + sW_off0));
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);
  storeQkvStm(acc0H, acc1H, su(smem + sW_off0));
  barWait(qkvFull + sl1, 0);
  issueQkvMma(acc0H, acc1H, su(smem + sW_off1));
  writeQkvEp(sW_off0, 0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);
  storeQkvStm(acc0H, acc1H, su(smem + sW_off1));
  writeQkvEp(sW_off1, 128);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// atomQkv90LnK transposed the same way: q|g from the q-normed atoms, k|v from the k-normed, each warpgroup one 128-channel
// slice as two m64nNA products (channels 0-63 / 64-127 of W^T), stmatrix .trans back to [atom][channel], 80-atom tiles.
template <bool PRE_NORMED, int NA, bool QKV_PRE = false, bool FULL = false, bool S5 = false, bool C16 = false, bool HACC = false>
__global__ void __launch_bounds__(512, 1) atomQkv90LnTK(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  static_assert(NA == 80 || NA == 96, "mmaSST supports NA=80 or NA=96");
  static_assert(!FULL || QKV_PRE, "atomQkv90LnTK FULL requires QKV_PRE");
  static_assert(!S5 || (QKV_PRE && !PRE_NORMED), "atomQkv90LnTK S5 requires QKV_PRE and !PRE_NORMED");
  static_assert(!C16 || S5, "atomQkv90LnTK C16 requires S5");
  constexpr int XS = NA * 128, RW = NA / 16, OST = 272;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + 2 * XS;
  uint8_t* sW = smem + 4 * XS;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = (S5 ? (int)blockIdx.x : atomTileIdx5(p.A, p.q1)) * NA;
  if constexpr (QKV_PRE) {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      PDL_WAIT();
      PDL_TRIGGER();
      uint2 xq5[RW], xk5[RW];
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = a0 + warp * RW + r;
        if (FULL || row < p.A) {
          xq5[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk5[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq5[r] = make_uint2(0u, 0u); xk5[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int srow = warp * RW + r;
        const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq5[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk5[r];
      }
    } else {
      constexpr int NC = S5 ? (NA == 80 ? 1 : 2) : RW;
      const int idx0 = a0 + warp * RW;
      const int pos0 = S5 ? (idx0 / 5) : 0;
      const int rem0 = S5 ? (idx0 - pos0 * 5) : 0;
      auto ci = [&](int r) {
        if constexpr (!S5) return r;
        else if constexpr (NA == 80) return 0;
        else return (rem0 + r >= 5) ? 1 : 0;
      };
      auto rowOf = [&](int r) {
        if constexpr (!S5) return idx0 + r;
        else { const int d = ci(r), smp = (NA == 80) ? r : ((rem0 + r) - 5 * d); return smp * p.q1 + pos0 + d; }
      };
      auto okOf = [&](int r) {
        if constexpr (FULL) return true;
        else return (idx0 + r) < p.A;
      };
      float4 qs5[C16 ? 1 : NC], qh5[C16 ? 1 : NC], ks5[C16 ? 1 : NC], kh5[C16 ? 1 : NC];
      uint2 qs5h[C16 ? NC : 1], qh5b[C16 ? NC : 1], ks5h[C16 ? NC : 1], kh5b[C16 ? NC : 1];
      const bool fastRow = FULL || (NA == 80 && a0 + NA <= p.A && p.q1 >= RW);
      const int p0 = (!S5 && fastRow) ? fastMod(a0 + warp * RW, p.q1, p.invQ) : 0;
      const int Q = p.q1;
      if constexpr (S5) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          const int pr = pos0 + c;
          if constexpr (C16) {
            if (FULL || pr < Q) {
              qs5h[c] = __ldca(reinterpret_cast<const uint2*>(p.qScale16 + (size_t)pr * 128) + lane);
              qh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.qShift16 + (size_t)pr * 128) + lane);
              ks5h[c] = __ldca(reinterpret_cast<const uint2*>(p.kScale16 + (size_t)pr * 128) + lane);
              kh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.kShift16 + (size_t)pr * 128) + lane);
            } else {
              qs5h[c] = qh5b[c] = ks5h[c] = kh5b[c] = make_uint2(0u, 0u);
            }
          } else {
            if (FULL || pr < Q) {
              qs5[c] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
              qh5[c] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
              ks5[c] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
              kh5[c] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
            } else {
              qs5[c] = qh5[c] = ks5[c] = kh5[c] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
        }
      } else if (fastRow) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int pr = (p0 + r >= Q) ? (p0 + r - Q) : (p0 + r);
          qs5[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          qh5[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          ks5[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          kh5[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
        }
      } else {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int row = a0 + warp * RW + r;
          if (row < p.A) {
            const int pr = fastMod(row, p.q1, p.invQ);
            qs5[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh5[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks5[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh5[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs5[r] = qh5[r] = ks5[r] = kh5[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
      PDL_WAIT();
      PDL_TRIGGER();
      if (!p.prevY && !p.prevAtt) {
        float4 v5[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int row = rowOf(r);
          if (okOf(r)) {
            if constexpr (C16) {
              v5[r] = p.actIn16 ? bf2f4(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128)[lane])
                                : reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
            } else {
              v5[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
            }
          } else {
            v5[r] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = warp * RW + r;
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          if (okOf(r)) {
            float4 v = v5[r];
            const int c = ci(r);
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
            float sum = (v.x + v.y) + (v.z + v.w);
            float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
            for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
            const float mean = sum * (1.f / 128.f);
            const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
            const float mi = -mean * inv;
            const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
            float4 qs, qh, ks, kh;
            if constexpr (C16) {
              qs = u2f4(selectU2<NC>(qs5h, c)); qh = bf2f4(selectU2<NC>(qh5b, c));
              ks = u2f4(selectU2<NC>(ks5h, c)); kh = bf2f4(selectU2<NC>(kh5b, c));
            } else {
              qs = selectF4<NC>(qs5, c); qh = selectF4<NC>(qh5, c);
              ks = selectF4<NC>(ks5, c); kh = selectF4<NC>(kh5, c);
            }
            hq = make_uint2(pack2h(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y)),
                            pack2h(fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w)));
            hk = make_uint2(pack2h(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y)),
                            pack2h(fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w)));
#else
            float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
            for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
            const float mean = sum * (1.f / 128.f);
            v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
            float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
            for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
            const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            float4 qs, qh, ks, kh;
            if constexpr (C16) {
              qs = u2f4(selectU2<NC>(qs5h, c)); qh = bf2f4(selectU2<NC>(qh5b, c));
              ks = u2f4(selectU2<NC>(ks5h, c)); kh = bf2f4(selectU2<NC>(kh5b, c));
            } else {
              qs = selectF4<NC>(qs5, c); qh = selectF4<NC>(qh5, c);
              ks = selectF4<NC>(ks5, c); kh = selectF4<NC>(kh5, c);
            }
            hq = make_uint2(pack2h(qs.x * v.x + qh.x, qs.y * v.y + qh.y),
                            pack2h(qs.z * v.z + qh.z, qs.w * v.w + qh.w));
            hk = make_uint2(pack2h(ks.x * v.x + kh.x, ks.y * v.y + kh.y),
                            pack2h(ks.z * v.z + kh.z, ks.w * v.w + kh.w));
#endif
          }
          const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      } else {
        float4 pagS[S5 ? NC : 1], pgS[S5 ? NC : 1];
        float pmS[S5 ? NC : 1];
        if constexpr (S5) {
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            const int pr = pos0 + c;
            if (FULL || pr < Q) {
              if (p.prevAtt) { pagS[c] = __ldg(reinterpret_cast<const float4*>(p.prevAttGate + (size_t)pr * 128) + lane); }
              if (p.prevY)   { pgS[c]  = __ldg(reinterpret_cast<const float4*>(p.prevGate    + (size_t)pr * 128) + lane); }
              if (p.prevMask){ pmS[c]  = __ldg(p.prevMask + pr); }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const int srow = warp * RW + r, row = rowOf(r);
          uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
          if (okOf(r)) {
            const int c = ci(r);
            const int pr = S5 ? (pos0 + c) : (fastRow ? ((p0 + r >= Q) ? (p0 + r - Q) : (p0 + r)) : fastMod(row, p.q1, p.invQ));
            float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
            if (p.prevAtt) {
              const float4 ya = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevAtt + (size_t)row * 128) + lane));
              const float4 pag = S5 ? selectF4<S5 ? NC : 1>(pagS, c) : __ldg(reinterpret_cast<const float4*>(p.prevAttGate + (size_t)pr * 128) + lane);
              v.x += ya.x * pag.x; v.y += ya.y * pag.y; v.z += ya.z * pag.z; v.w += ya.w * pag.w;
            }
            if (p.prevY) {
              const float4 yy = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane));
              const float4 pg = S5 ? selectF4<S5 ? NC : 1>(pgS, c) : __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
              v.x += yy.x * pg.x; v.y += yy.y * pg.y; v.z += yy.z * pg.z; v.w += yy.w * pg.w;
            }
            if (p.prevMask) {
              const float pm = S5 ? selectF1<S5 ? NC : 1>(pmS, c) : __ldg(p.prevMask + pr);
              v.x *= pm; v.y *= pm; v.z *= pm; v.w *= pm;
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
            float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
            for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
            const float mean = sum * (1.f / 128.f);
            v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
            float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
            for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
            const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            float4 qs, qh, ks, kh;
            if constexpr (C16) {
              qs = u2f4(selectU2<NC>(qs5h, c)); qh = bf2f4(selectU2<NC>(qh5b, c));
              ks = u2f4(selectU2<NC>(ks5h, c)); kh = bf2f4(selectU2<NC>(kh5b, c));
            } else {
              qs = selectF4<NC>(qs5, c); qh = selectF4<NC>(qh5, c);
              ks = selectF4<NC>(ks5, c); kh = selectF4<NC>(kh5, c);
            }
            hq = make_uint2(pack2h(qs.x * v.x + qh.x, qs.y * v.y + qh.y),
                            pack2h(qs.z * v.z + qh.z, qs.w * v.w + qh.w));
            hk = make_uint2(pack2h(ks.x * v.x + kh.x, ks.y * v.y + kh.y),
                            pack2h(ks.z * v.z + kh.z, ks.w * v.w + kh.w));
          }
          const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
          *reinterpret_cast<uint2*>(sXq + off) = hq;
          *reinterpret_cast<uint2*>(sXk + off) = hk;
        }
      }
    }
  } else {
  PDL_WAIT();       // (pdlLaunch: the weight loads - constants - already under way)
  PDL_TRIGGER();
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r, row = a0 + srow;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (row < p.A) {
        if constexpr (PRE_NORMED) {
          hq = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          hk = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          const int pr = fastMod(row, p.q1, p.invQ);
          float4 v = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
          if (p.prevY || p.prevAtt) {
            if (p.prevAtt) {
              const float4 ya = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevAtt + (size_t)row * 128) + lane));
              const float4 pag = __ldg(reinterpret_cast<const float4*>(p.prevAttGate + (size_t)pr * 128) + lane);
              v.x += ya.x * pag.x; v.y += ya.y * pag.y; v.z += ya.z * pag.z; v.w += ya.w * pag.w;
            }
            if (p.prevY) {
              const float4 yy = u2f4(__ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane));
              const float4 pg = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
              v.x += yy.x * pg.x; v.y += yy.y * pg.y; v.z += yy.z * pg.z; v.w += yy.w * pg.w;
            }
            if (p.prevMask) {
              const float pm = __ldg(p.prevMask + pr);
              v.x *= pm; v.y *= pm; v.z *= pm; v.w *= pm;
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
          }
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
          float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
          const float4 qs = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          const float4 qh = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          const float4 ks = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          const float4 kh = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          hq = make_uint2(pack2h(qs.x * v.x + qh.x, qs.y * v.y + qh.y), pack2h(qs.z * v.z + qh.z, qs.w * v.w + qh.w));
          hk = make_uint2(pack2h(ks.x * v.x + kh.x, ks.y * v.y + kh.y), pack2h(ks.z * v.z + kh.z, ks.w * v.w + kh.w));
        }
      }
      const uint32_t off = slab * (uint32_t)XS + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sXq + off) = hq;
      *reinterpret_cast<uint2*>(sXk + off) = hk;
    }
  }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
  float acc0[HACC ? 1 : NA / 2], acc1[HACC ? 1 : NA / 2];
  uint32_t acc0H[HACC ? NA / 4 : 1], acc1H[HACC ? NA / 4 : 1];
  if constexpr (HACC) {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) {
          mmaSSTh<0, NA>(acc0H, da, db);
          mmaSSTh<0, NA>(acc1H, da + 512u, db);
        } else {
          mmaSSTh<1, NA>(acc0H, da, db);
          mmaSSTh<1, NA>(acc1H, da + 512u, db);
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(acc0H); fenceR(acc1H);
  } else {
    fenceF(acc0); fenceF(acc1);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = dSt + (uint64_t)(ks * 1024 + kk * 2), db = dSx + (uint64_t)(ks * (XS >> 4) + kk * 2);
        if (ks == 0 && kk == 0) {
          mmaSST<0, NA>(acc0, da, db);
          mmaSST<0, NA>(acc1, da + 512u, db);
        } else {
          mmaSST<1, NA>(acc0, da, db);
          mmaSST<1, NA>(acc1, da + 512u, db);
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(acc0); fenceF(acc1);
  }
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
  // Each warpgroup stages output into its own WUP_B (32 KB >= NA*OST) slice: warpgroup-local barrier only!
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  const uint32_t sO_u = su(sW) + (uint32_t)(wg * WUP_B);
#else
  __syncthreads();  // every warpgroup done with sW: it becomes the [atom][channel] staging

  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  const uint32_t sO_u = su(sW) + (uint32_t)(wg * NA * OST);
#endif
#pragma unroll
  for (int j = 0; j < NA / 16; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    if constexpr (HACC) {
      stmT4(sO_u + (uint32_t)(atom * OST + row0 * 2),
            acc0H[2 * c0 + 0], acc0H[2 * c0 + 1], acc0H[2 * c0 + 2], acc0H[2 * c0 + 3]);
      stmT4(sO_u + (uint32_t)(atom * OST + (64 + row0) * 2),
            acc1H[2 * c0 + 0], acc1H[2 * c0 + 1], acc1H[2 * c0 + 2], acc1H[2 * c0 + 3]);
    } else {
      stmT4(sO_u + (uint32_t)(atom * OST + row0 * 2),
            pack2h(acc0[4 * c0 + 0], acc0[4 * c0 + 1]), pack2h(acc0[4 * c0 + 2], acc0[4 * c0 + 3]),
            pack2h(acc0[4 * c0 + 4], acc0[4 * c0 + 5]), pack2h(acc0[4 * c0 + 6], acc0[4 * c0 + 7]));
      stmT4(sO_u + (uint32_t)(atom * OST + (64 + row0) * 2),
            pack2h(acc1[4 * c0 + 0], acc1[4 * c0 + 1]), pack2h(acc1[4 * c0 + 2], acc1[4 * c0 + 3]),
            pack2h(acc1[4 * c0 + 4], acc1[4 * c0 + 5]), pack2h(acc1[4 * c0 + 6], acc1[4 * c0 + 7]));
    }
  }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
#if !defined(AF3_AQKV_FAST) || AF3_AQKV_FAST
  const uint8_t* sO = sW + wg * WUP_B;
#else
  const uint8_t* sO = sW + wg * NA * OST;
#endif
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  auto epRow = [&](int srow) {
    const int idx = a0 + srow;
    if constexpr (!S5) return idx;
    const int pos = idx / 5, smp = idx - pos * 5;
    return smp * p.q1 + pos;
  };
  if (FULL || (a0 + NA <= p.A && (((uintptr_t)dstBase & 15) == 0))) {
    const int col16 = (lane & 15) * 16;
    const int col8 = (lane & 15) * 8;
    const int sub = lane >> 4;
#pragma unroll
    for (int j = 0; j < NA / 8; ++j) {
      const int srow = w4 * (NA / 4) + 2 * j + sub;
      const int row = epRow(srow);
      *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8) =
          *reinterpret_cast<const uint4*>(sO + srow * OST + col16);
    }
  } else {
#pragma unroll 4
    for (int r = 0; r < NA / 4; ++r) {
      const int srow = w4 * (NA / 4) + r;
      if (a0 + srow < p.A) {
        const int row = epRow(srow);
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = *reinterpret_cast<const uint2*>(sO + srow * OST + lane * 8);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}
template <int NA> static constexpr int Q4LNT_SMEM_V = 4 * NA * 128 + 4 * WUP_B + 256;
static_assert(4 * 80 * 272 <= 4 * WUP_B && Q4LNT_SMEM_V<80> <= 232448, "atomQkv90LnTK<80> staging");
static_assert(4 * 96 * 272 <= 4 * WUP_B && Q4LNT_SMEM_V<96> <= 232448, "atomQkv90LnTK<96> staging");

// Pick the atom tile N in {64, 80, 96} that minimizes the busiest SM's rows (waves * NA), breaking ties by fewer waves
// (unless strictRows is set, for noResidual/prevAtt parallel paths where NA=96 only wins when it strictly cuts rows/SM).
// On 114 SMs: 10,560 atoms -> NA=96 (1x96 vs 2x64); 21,120 atoms -> NA=96 (2x96 vs 3x64; tie -> 64 if strictRows).
// On 132 SMs: 10,560 atoms -> NA=80 (1x80 vs 2x64); 21,120 atoms -> NA=80 (2x80 vs 3x64).
inline int atomsTileN(size_t A, bool strictRows = false) {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  const size_t w64 = ((A + 63) / 64 + sms - 1) / sms;
  const size_t w80 = ((A + 79) / 80 + sms - 1) / sms;
  const size_t w96 = ((A + 95) / 96 + sms - 1) / sms;
  // At >= 4 waves (L >= 800 x 5 samples), NA=80 (S5 + SACT + REG_ACT + PDL + deferAdd fold, NC=2) beats both NA=64 and NA=96.
  if (!strictRows && w80 >= 4) return 80;
  const size_t r64 = w64 * 64, r80 = w80 * 80, r96 = w96 * 96;
  int bestN = 64; size_t bestR = r64, bestW = w64;
  if (r80 < bestR || (!strictRows && r80 == bestR && w80 < bestW)) { bestN = 80; bestR = r80; bestW = w80; }
  if (r96 < bestR || (!strictRows && r96 == bestR && w96 < bestW)) { bestN = 96; bestR = r96; bestW = w96; }
  return bestN;
}

// Five samples and groups of query tiles, adapted from NEON X96 e6525c7f.
// Share bias across samples and K/V across queries. Reuse an empty K/V
// stage to prefetch the six gates after issuing the final key tile.
#pragma once

#if LF_FL90
struct TokPvAcc {
  float o0[16], o1[8];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  }
  FL90_DEVI void fence() { fenceF(o0); fenceF(o1); }
  FL90_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
  }
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    a0 = op[0]; a1 = op[1]; b0 = op[2]; b1 = op[3];
  }
};

// Two output tiles would take 48 registers in FP32. Fit both in 24.
struct DualAcc {
  uint32_t o[12];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 12; ++i) o[i] = 0;
  }
  FL90_DEVI void fence() { fenceR(o); }
  FL90_DEVI void scale(float a, float b) {
#pragma unroll
    for (int i = 0; i < 12; ++i) o[i] = asU32(__hmul2(asH2(o[i]), __float2half2_rn(i & 1 ? b : a)));
  }
  FL90_DEVI void load4(int i, float& a, float& b, float& c, float& d) const {
    float2 x = __half22float2(asH2(o[2 * i])), y = __half22float2(asH2(o[2 * i + 1]));
    a = x.x; b = x.y; c = y.x; d = y.y;
  }
};
FL90_DEVI void mmaDual(uint32_t (&o)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11},{%12,%13,%14,%15},%16,1,1,1,1;\n" :
               "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(o[4]), "+r"(o[5]), "+r"(o[6]), "+r"(o[7]), "+r"(o[8]), "+r"(o[9]), "+r"(o[10]), "+r"(o[11]):
               "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

template <int FIRST_M, class Acc>
FL90_DEVI void tokUpdatePeaks(const __half2& x0, const __half2& x1, __half2& peaks, __half2& threshold,
                              Acc& acc, float& l0, float& l1) {
  const uint32_t over = (__hgt2_mask(x0, __low2half2(threshold))  | __hgt2_mask(x1, __high2half2(threshold)));
  if (FIRST_M == 1 || __any_sync(~0u, over)) {
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    both = __hmax2(both, peaks);
    const float2 nf = __half22float2(both);
    if constexpr (FIRST_M != 1) {
      const float2 of = __half22float2(peaks);
      const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
      acc.scale(c0, c1);
      l0 *= c0; l1 *= c1;
    }
    constexpr float slack = std::is_same_v<Acc, DualAcc> ? 2.f : 8.f;
    threshold = __halves2half2(__float2half_rd(nf.x + slack), __float2half_rd(nf.y + slack));
    peaks = both;
  }
}

// Shared by the five-sample and six-consumer schedules. Keep the
// denominator and gate in FP32 for both accumulator types.
template <bool Packed, int keys, int FIRST_M, class Acc>
FL90_DEVI void tokenPV(uint32_t (&S)[keys / 4], uint64_t vd, Acc& acc,
                       __half2& peaks, __half2& threshold, float& l0, float& l1) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  tokUpdatePeaks<FIRST_M>(x0, x1, peaks, threshold, acc, l0, l1);
  const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
  __half2 a[keys / 16], b[keys / 16];
  acc.fence();
#pragma unroll
  for (int kk = 0; kk < keys / 16; ++kk) {
    uint32_t* z = S + 4 * kk;
    // Keep the same packed exponential as the two-query path.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t d = asU32(__hsub2(asH2(z[j]), j & 1 ? p1h : p0h));
      if constexpr (std::is_same_v<Acc, DualAcc>) {
        // Shift the common scale down seven powers of two (29/128).
        // At +2 the maximum weight is 0.90625. The same factor
        // multiplies the numerator and denominator.
        uint32_t v;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(d), "r"(0x00400040u), "r"(0x03340334u));
        z[j] = v << 4;
      } else z[j] = Packed ? expTokenPacked(d) : ex2h2(d);
    }
    a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
    b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
    asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
  }
  // All input fragments are ready before the single warpgroup fence.
  wgFence();
#pragma unroll
  for (int kk = 0; kk < keys / 16; ++kk)
    if constexpr (std::is_same_v<Acc, DualAcc>) mmaDual(acc.o, S + 4 * kk, vd + kk * 128ull);
    else mmaO48_F(acc.o0, acc.o1, S + 4 * kk, vd + kk * 128ull);
  wgCommit();
  float p0, p1;
  if constexpr (keys == 16) {
    const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
    p0 = fa.x + fa.y; p1 = fb.x + fb.y;
  } else if constexpr (keys == 32) {
    const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
    p0 = fa.x + fa.y; p1 = fb.x + fb.y;
  } else if constexpr (keys == 48) {
    const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
    const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
    p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
  } else {
    const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
    const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
    p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
  }
  l0 += p0; l1 += p1;
}

template <bool E8, class Acc>
FL90_DEVI void tokenGate(const Params& p, const half* gate, half* Ys, Acc& acc, int row, int h,
                         int q0, int wg, int warp, int lane, float l0, float l1) {
  const int g = lane >> 2, tig = lane & 3, ql = warp * 16 + g, n = p.n;
  const float outSc = (E8 ? p.e8 : 1.f);
  const float inv0 = outSc / l0, inv1 = outSc / l1;
  const half* gRow0 = gate + ql * D;
  const half* gRow1 = gRow0 + 8*D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2((*reinterpret_cast<const half2*>(gRow0 + e)));
    const float2 b = __half22float2((*reinterpret_cast<const half2*>(gRow1 + e)));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      continue;
    }
    *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
}
#endif

// Adapted from NEON X123 (a1762084). Accumulate P times
// [1/8, V/16] in one FP8 WGMMA and undo both scales at normalization.
static constexpr int VT_RAW = 48 * 64;             // 3,072 B per (sample, head, 64-key tile)
static constexpr int VT_SLAB = 512 + VT_RAW;       // 3,584 B: 512 B permanent e4m3 ONES (0x20=0.125) + 3,072 B V^T
struct VtParams : Params {
  CUtensorMap mvt;
};
#if LF_FL90
FL90_DEVI void fenceR14(uint32_t (&d)[14]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                    "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]));
}
FL90_DEVI void mmaO56_E8(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI uint32_t ex2_e4m3_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00080008u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00080008u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
#endif
#if LF_FL90
template <class Scores, class Width, class First>
FL90_DEVI void doSoftPV8(uint32_t vLo, Scores& S, uint32_t (&acc)[14], __half2& peaks,
                         __half2& threshold, uint32_t& bFold, Width, First) {
  constexpr int keys = Width::value, FIRST_M = First::value;
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
}

FL90_DEVI void vtGate(const Params& p, const half* Gs, uint8_t* Ys, uint32_t (&acc)[14],
                      int row, int h, int qOff, int warp, int lane) {
  const int g = lane >> 2, tig = lane & 3, ql = warp * 16 + g, n = p.n;
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    const float scV = p.e8 * 0.125f * 16.f;
    const float inv0 = scV / l0, inv1 = scV / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      *reinterpret_cast<uint16_t*>(Ys + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(Ys + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    __syncwarp();
}
#endif

// Keep the gate and all K panels in the first 36 KiB. Each V slab
// has a constant normalization column followed by 48 value channels.
struct Lay6WgVT {
  static constexpr int NST = 4, FRONT = 6 * KV_B, PAIR = KV_B;
  static constexpr int STAGE = FRONT + 3 * VT_SLAB + 512;
  static constexpr int QONLY = 6 * KV_B, QGS = NST * STAGE;
  static constexpr int BARS = QGS + QONLY;
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024;
};
static_assert(Lay6WgVT::BYTES <= 232448 && Lay6WgVT::STAGE % 1024 == 0);

struct Lay6Wg {
  static constexpr int NST = 3;
  // K uses 32+16 channels. V transfers 48 channels into a 64-wide
  // shared stride so one m64n48 instruction covers each PV panel.
  // Count transferred bytes in barExpect and padded bytes here.
  static constexpr int PAIR = KV_B + BK * 128;
  static constexpr int STAGE = 2 * BIAS_B + 3 * PAIR;
  static constexpr int QONLY = 6 * KV_B;                       // 36 KiB (36,864 B): 6 WGs x 6 KiB swizzled Q (reused as Ys)
  static constexpr int QGS = NST * STAGE;                      // 174 KiB
  static constexpr int BARS = QGS + QONLY;                     // 210 KiB
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024;
  static constexpr int THREADS = 6 * 128 + 128;                // 896 thr (24 prod + 6x80 cons)
};
static_assert(Lay6Wg::BYTES <= 232448, "tok90_6wgK shared memory");

// A block covers a 2-by-3 or 3-by-2 rectangle. In partial blocks
// the unused groups participate in the barriers but skip the math.
struct Cfg6 { uint8_t is2x3, s0, s1, s2, q0, q1, q2, live; };
struct SixParams : Params {
  CUtensorMap mv;
  Cfg6 work[19];
};

template <bool E8, int LAST_W, bool Packed, bool VT = false, bool QK8 = false>
__global__ void __launch_bounds__(Lay6Wg::THREADS, 1) tok90_6wgK(const __grid_constant__ SixParams p) {
#if LF_FL90
  using L = std::conditional_t<VT, Lay6WgVT, Lay6Wg>;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1; uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if constexpr (VT) {
    for (int s = 0; s < NST; ++s)
      for (int j = 0; j < 3; ++j)
        if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT + j * VT_SLAB)[tid] = 0x20202020u;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 24); }
    barInit(qFull, 1); barInit(qEmpty, 24); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  diffpdl::depend();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = blockIdx.y;
        const Cfg6 c = p.work[item];
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        // The signed projection writes scaled, biased Q and padded K.
        // Keep the 6 KiB slot pitch for later reuse by the half gates.
        barExpect(qFull, QK8 ? 6 * 4096 : L::QONLY);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mq32, qFull, h * 64, qt * BQ, s);
            return;
          }
          tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
          tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
        };
        auto loadV = [&](uint32_t st, int biases, int i, int t, int sample) {
          if constexpr (VT)
            tma3(st + L::FRONT + i * VT_SLAB + 512, &p.mv, full + ps, 0, t * 24, sample * p.heads + h);
          else
            tma3(st + biases * BIAS_B + i * L::PAIR + KV_B, &p.mv, full + ps, 2 * Wd + h * D, t * BK, sample);
        };
        auto loadK = [&](uint32_t dst, int t, int sample) {
          if constexpr (QK8) {
            tma3(dst, &p.mq32, full + ps, 1024 + h * 64, t * BK, sample);
          } else {
            tma3(dst, &p.mq32, full + ps, Wd + h * D, t * BK, sample);
            tma3(dst + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, sample);
          }
        };
        constexpr int transfer = (QK8 ? 4096 : KV_B) + (VT ? VT_RAW : KV_B);
        if (c.is2x3) {
          const int q0 = c.q0, q1 = c.q1, q2 = c.q2;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0); ldQ(qg + 2 * KV_B, q2, c.s0);
          ldQ(qg + 3 * KV_B, q0, c.s1); ldQ(qg + 4 * KV_B, q1, c.s1); ldQ(qg + 5 * KV_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 3 * BIAS_B + 2 * transfer);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            tma3(st + 2 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q2 * BQ, h);
            loadK(st + 3 * BIAS_B + 0 * L::PAIR, t, c.s0);
            loadV(st, 3, 0, t, c.s0);
            loadK(st + 3 * BIAS_B + 1 * L::PAIR, t, c.s1);
            loadV(st, 3, 1, t, c.s1);
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
        } else {
          const int q0 = c.q0, q1 = c.q1;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0);
          ldQ(qg + 2 * KV_B, q0, c.s1); ldQ(qg + 3 * KV_B, q1, c.s1);
          ldQ(qg + 4 * KV_B, q0, c.s2); ldQ(qg + 5 * KV_B, q1, c.s2);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 2 * BIAS_B + 3 * transfer);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            loadK(st + 2 * BIAS_B + 0 * L::PAIR, t, c.s0);
            loadV(st, 2, 0, t, c.s0);
            loadK(st + 2 * BIAS_B + 1 * L::PAIR, t, c.s1);
            loadV(st, 2, 1, t, c.s1);
            loadK(st + 2 * BIAS_B + 2 * L::PAIR, t, c.s2);
            loadV(st, 2, 2, t, c.s2);
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
        }
        // A stage is free once all 24 consumer warps have retired its PV.
        barWait(empty + ps, pph ^ 1u);
        barExpect(gFull, L::QONLY);
        const uint32_t gate = su(smem) + pStOff;
        #pragma unroll
        for (int i=0;i<6;i++) {
          const int sample = c.is2x3 ? (i<3?c.s0:c.s1) : (i<2?c.s0:i<4?c.s1:c.s2);
          const int qt = c.is2x3 ? (i%3==0?c.q0:i%3==1?c.q1:c.q2) : (i%2?c.q1:c.q0);
          tma3(gate+i*KV_B,&p.mg,gFull,3*Wd+h*D,qt*BQ,sample);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) __attribute__((always_inline)) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = blockIdx.y;
    const Cfg6 c = p.work[item];
    const int row = c.is2x3 ? ((wg < 3) ? c.s0 : c.s1) : ((wg < 2) ? c.s0 : ((wg < 4) ? c.s1 : c.s2));
    const int qt  = (c.is2x3 ? ((wg % 3 == 0) ? c.q0 : ((wg % 3 == 1) ? c.q1 : c.q2)) : ((wg & 1) ? c.q1 : c.q0));
    const int q0  = qt * BQ;
    const bool active = (wg < c.live) && (qt < QT);
    const uint32_t bOffStage = (uint32_t)((c.is2x3 ? (wg % 3) : (wg & 1)) * BIAS_B);
    const uint32_t kOffStage = (uint32_t)(c.is2x3 ? (3 * BIAS_B + (wg >= 3 ? L::PAIR : 0)) : (2 * BIAS_B + (wg >> 1) * L::PAIR));

    barWait(qFull, k & 1);
    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const int ql = warp * 16 + g;
    if constexpr (!QK8) {
      const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = ql + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
      }
      {
        const int r = warp * 16 + (lane >> 1), ch = lane & 1;
        const int col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }

    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0), v0Base = k0Base + KV_B;
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint64_t vd = desc128Tok(v0Base);
    TokPvAcc acc; acc.zero();
    uint32_t va[14] = {}, bFold = 0, vtDesc = 0;
    if constexpr (VT) {
      const int j = c.is2x3 ? (wg >= 3) : (wg >> 1);
      vtDesc = ((su(smem) + L::FRONT + j * VT_SLAB) >> 4) & 0x3fffu;
    }
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = keys / 8 - 2;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      [[maybe_unused]] const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (QK8) {
        static_assert(VT);
        if constexpr (keys == 32) {
          mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1);
        } else if constexpr (keys == 48) {
          mmaS8_48_SS(S, dq0, dk0); mmaS8_48_SS(S, dq1, dk1);
        } else {
          mmaS8_SS(S, dq0, dk0); mmaS8_SS(S, dq1, dk1);
        }
      } else if constexpr (keys == 16) {
        mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
      } else if constexpr (keys == 48) {
        mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
      } else {
        mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
      }
      wgCommit();
    };
    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int keys = decltype(keysTag)::value;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0(); fenceR(S);
        if constexpr (VT) {
          doSoftPV8(vtDesc + cSD, S, va, peaks, threshold, bFold, keysTag, firstTag);
          wgWait0(); fenceR14(va);
        } else {
          tokenPV<Packed, keys, decltype(firstTag)::value>(S, vd + cSD, acc, peaks, threshold, l0, l1);
          wgWait0(); fenceR(S); acc.fence();
        }
        if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    barWait(gFull, k & 1);
    const auto* gate = reinterpret_cast<const half*>(smem + cStOff + wg * KV_B);
    if constexpr (VT) {
      asm volatile("barrier.cta.sync %0, 128;" :: "r"(wg + 1) : "memory");
      vtGate(p, gate, reinterpret_cast<uint8_t*>(Ys), va, row, h, q0, warp, lane);
    } else tokenGate<E8>(p, gate, Ys, acc, row, h, q0, wg, warp, lane, l0, l1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}

// Adapted from the five-sample SW128 transfers in NEON X121 (94e4207b).
// Give each sample a consumer warpgroup with one FP32 PV accumulator.
// Two slots each for bias, K and V allow independent release after the
// bias load, the last QK instruction and the last PV instruction.
struct LayFive {
  static constexpr int PLANE = BK * 128, SLOT = 5 * PLANE, TX = 5 * KV_B;
  static constexpr int KVS = 2 * BIAS_B, QS = KVS + 4 * SLOT, BARS = QS + SLOT;
  static constexpr int BYTES = BARS + 14 * 8 + 1024, THREADS = 6 * 128;
};
static_assert(LayFive::BYTES <= 232448);

template <bool E8, int LAST_W, bool Packed>
__global__ void __launch_bounds__(LayFive::THREADS, 1) tok90FiveK(const __grid_constant__ Params p) {
#if LF_FL90
  using L = LayFive;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  auto* bf = reinterpret_cast<uint64_t*>(smem + L::BARS);
  auto* be = bf + 2;
  auto* full = be + 2;
  auto* empty = full + 4;
  auto* qFull = empty + 4;
  auto* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int h = blockIdx.y, q0 = blockIdx.x * BQ, n = p.n, tiles = (n + BK - 1) / BK;
  const int W = p.heads * D, hd = h * D;
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) { barInit(bf + i, 1); barInit(be + i, 20); }
    for (int i = 0; i < 4; ++i) { barInit(full + i, 1); barInit(empty + i, 20); }
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  diffpdl::depend();
  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 640) {
      barExpect(qFull, L::TX);
      tma3(su(smem) + L::QS, &p.mq32, qFull, hd, q0, 0);
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        const int i = t & 1, k = 2 * i;
        const unsigned prev = ((t >> 1) - 1) & 1;
        if (t >= 2) barWait(be + i, prev);
        barExpect(bf + i, BIAS_B);
        tma3(su(smem) + i * BIAS_B, &p.mb, bf + i, t * BK, q0, h);
        if (t >= 2) barWait(empty + k, prev);
        barExpect(full + k, L::TX);
        tma3(su(smem) + L::KVS + k * L::SLOT, &p.mq32, full + k, W + hd, t * BK, 0);
        if (t >= 2) barWait(empty + k + 1, prev);
        barExpect(full + k + 1, L::TX);
        tma3(su(smem) + L::KVS + (k + 1) * L::SLOT, &p.mq32, full + k + 1, 2 * W + hd, t * BK, 0);
      }
      // The penultimate key slot is free before the final values.
      const int slot = 2 * (tiles & 1);
      barWait(empty + slot, ((tiles >> 1) - 1) & 1);
      barExpect(gFull, L::TX);
      tma3(su(smem) + L::KVS + slot * L::SLOT, &p.mg, gFull, 3 * W + hd, q0, 0);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, tig = lane & 3;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  auto* q = smem + L::QS + wg * L::PLANE;
  const float* qb = p.qBias ? p.qBias + hd : nullptr;
  const float qs = p.scale * LOG2E;
  barWait(qFull, 0);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int r = (tid & 127) >> 1, c = 2 * j + (tid & 1);
    auto* ptr = reinterpret_cast<uint4*>(q + r * 128 + (c ^ (r & 7)) * 16);
    uint4 v = *ptr;
    auto* u = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __half22float2(asH2(u[k]));
      if (qb) { float2 b = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += b.x; f.y += b.y; }
      u[k] = pack2(f.x * qs, f.y * qs);
    }
    *ptr = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  const uint64_t dq = desc128Tok(su(q)), dk = desc128Tok(su(smem) + L::KVS + wg * L::PLANE);
  TokPvAcc acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  auto step = [&](int t, auto keysTag, auto first, auto last) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int i = t & 1, k = 2 * i, ph = (t >> 1) & 1;
    uint32_t S[keys / 4];
    barWait(bf + i, ph);
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t a[4];
      ldsm4x(a, su(smem) + i * BIAS_B + brow * 128 + (((nb + bkb) ^ (brow & 7)) << 4));
#pragma unroll
      for (int j = 0; j < 4; ++j) S[2 * nb + j] = a[j];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(be + i);
    if constexpr (decltype(last)::value) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
#pragma unroll
        for (int j = 2 * nb; j < 2 * nb + 2; ++j) {
          if (jg >= n) S[j] = (S[j] & 0xFFFF0000u) | 0xFC00u;
          if (jg + 1 >= n) S[j] = (S[j] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }
    barWait(full + k, ph);
    fenceR(S); wgFence();
    const uint64_t key = dk + k * (L::SLOT / 16);
#pragma unroll
    for (int j = 0; j < 6; j += 2) {
      if constexpr (keys == 16) mmaSTail_SS(S, dq + j, key + j);
      else if constexpr (keys == 32) mmaSHalf_SS(S, dq + j, key + j);
      else if constexpr (keys == 48) mmaS48_SS(S, dq + j, key + j);
      else mmaS_SS(S, dq + j, key + j);
    }
    wgCommit(); wgWait0(); fenceR(S);
    if (lane == 0) barArrive(empty + k);
    barWait(full + k + 1, ph);
    tokenPV<Packed, keys, decltype(first)::value>(S, key + L::SLOT / 16, acc, peaks, threshold, l0, l1);
    wgWait0(); fenceR(S); acc.fence();
    if (lane == 0) barArrive(empty + k + 1);
  };
  step(0, std::integral_constant<int, BK>{}, std::true_type{}, std::false_type{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    step(t, std::integral_constant<int, BK>{}, std::false_type{}, std::false_type{});
  step(tiles - 1, std::integral_constant<int, LAST_W>{}, std::false_type{}, std::true_type{});
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  barWait(gFull, 0);
  const auto* gate = reinterpret_cast<const half*>(smem + L::KVS + 2 * (tiles & 1) * L::SLOT + wg * KV_B);
  tokenGate<E8>(p, gate, reinterpret_cast<half*>(q) + warp * 16 * D, acc, wg, h, q0, wg, warp, lane, l0, l1);
#endif
}

// Adapted from NEON X121. Four warpgroups each reuse one bias tile
// across two samples. The fifth handles both queries of sample four.
// Each bias slot therefore has three readers (12 warps). The three
// K/V slots alternate roles and are released by all 20 consumer warps.
struct Lay5s2q {
  static constexpr int NB = 2;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * BIAS_B;                         // 16,384 B (offset 0, 1024-aligned)
  static constexpr int KV_SLOT = 5 * PLANE128;                          // 40,960 B (1024-aligned)
  static constexpr int KV_TX = 5 * KV_B;                                // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                              // 16,384 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;                  // 139,264 B
  static constexpr int QONLY = 2 * KV_SLOT;                             // 81,920 B (Q0 + Q1)
  static constexpr int BARS = Q_OFF + QONLY;                            // 221,184 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024;// 222,312 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5s2q::BYTES <= 232448, "Lay5s2q smem");

template <bool E8, int LAST_W>
__global__ void __launch_bounds__(Lay5s2q::THREADS, 1) tok90_5s2qK(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64);
  using L = Lay5s2q;
  constexpr int NB = L::NB, NKV = L::NKV;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, qPairs = (QT + 1) / 2, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  if (tid == 0) {
    for (int s = 0; s < NB; ++s)  { barInit(bFull + s, 1);  barInit(bEmpty + s, 12); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  diffpdl::depend();

  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / qPairs, loc = item - h * qPairs;
  const int qt0 = loc * 2, qt1 = (qt0 + 1 < QT) ? (qt0 + 1) : qt0;
  const bool hasQ1 = (qt0 + 1 < QT);

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, 2 * L::KV_TX);
      tma3(qg,              &p.mq32, qFull, h * D, qt0 * BQ, 0);
      tma3(qg + L::KV_SLOT, &p.mq32, qFull, h * D, qt1 * BQ, 0);
      uint32_t ku = 0;
      int ks = 0; uint32_t kph = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        if (t > 0) barWait(bEmpty + 0, (uint32_t)((t - 1) & 1));
        barExpect(bFull + 0, BIAS_B);
        tma3(su(smem) + 0u, &p.mb, bFull + 0, t * BK, qt0 * BQ, h);
        if (t > 0) barWait(bEmpty + 1, (uint32_t)((t - 1) & 1));
        barExpect(bFull + 1, BIAS_B);
        tma3(su(smem) + (uint32_t)BIAS_B, &p.mb, bFull + 1, t * BK, qt1 * BQ, h);
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
      }
      barWait(kvEmpty + ks, kph ^ 1u);
      barExpect(g0Full, L::KV_TX);
      tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
      advK();
      if (hasQ1) {
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(g1Full, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const int tqA = (wg == 2 || wg == 3) ? 1 : 0;
  const int tqB = (wg >= 2) ? 1 : 0;
  const int sA  = (wg == 4) ? 4 : ((wg & 1) ? 2 : 0);
  const int sB  = (wg == 4) ? 4 : (sA + 1);
  const bool sameQ = (wg < 4);
  const uint32_t kdA_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + sA * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t kdB_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + sB * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t qABaseU = smBase + (uint32_t)(L::Q_OFF + tqA * L::KV_SLOT + sA * L::PLANE128);
  const uint32_t qBBaseU = smBase + (uint32_t)(L::Q_OFF + tqB * L::KV_SLOT + sB * L::PLANE128);
  const uint64_t dqA_0 = D128_HI | (uint64_t)((qABaseU >> 4) & 0x3fffu);
  const uint64_t dqB_0 = D128_HI | (uint64_t)((qBBaseU >> 4) & 0x3fffu);
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qp0 = smem + L::Q_OFF + wg * L::PLANE128;
  uint8_t* qp1 = qp0 + L::KV_SLOT;
  half* Ys = reinterpret_cast<half*>(qp0 + warp * 1536);

  barWait(qFull, 0);
  auto scaleQ128 = [&](uint8_t* qp) __attribute__((always_inline)) {
    const int ltid = tid & 127;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int sec = ltid + 128 * j;
      const int r = sec / 6, c = sec - r * 6;
      const int pChunk = c ^ (r & 7);
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  };
  scaleQ128(qp0);
  scaleQ128(qp1);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");

  DualAcc acc0, acc1; acc0.zero(); acc1.zero();
  float l0a = 0.f, l1a = 0.f, l0b = 0.f, l1b = 0.f;
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{};
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{};
  int cks = 0; uint32_t ckph = 0u;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKSlot = [&](uint64_t qa0, uint32_t kdBase, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kdBase + kSD);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qa0, dk0); mmaSTail_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qa0, dk0); mmaSHalf_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qa0, dk0);   mmaS48_SS(S, qa0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else                           { mmaS_SS(S, qa0, dk0);     mmaS_SS(S, qa0 + 2ull, dk0 + 2ull);     mmaS_SS(S, qa0 + 4ull, dk0 + 4ull); }
    wgCommit();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    const uint32_t bph = (uint32_t)(t & 1);
    uint32_t S0[keys / 4], S1[keys / 4];
    barWait(kvFull + kSlot, kPh);
    if (sameQ) {
      loadBiasSlot(tqA, bph, t, S0, keysTag, lastTag);
#pragma unroll
      for (int i = 0; i < keys / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
      runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
      runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
    } else {
      loadBiasSlot(0, bph, t, S0, keysTag, lastTag);
      runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
      loadBiasSlot(1, bph, t, S1, keysTag, lastTag);
      runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
    }
    wgWait1(); fenceR(S0);
    barWait(kvFull + vSlot, vPh);
    tokenPV<true, keys, decltype(firstTag)::value>(S0, D128_HI | (uint64_t)(kdA_0 + vSD), acc0, peaks0, thresh0, l0a, l1a);
    wgWait1(); fenceR(S1);
    if (lane == 0) barArrive(kvEmpty + kSlot);
    tokenPV<true, keys, decltype(firstTag)::value>(S1, D128_HI | (uint64_t)(kdB_0 + vSD), acc1, peaks1, thresh1, l0b, l1b);
    wgWait0(); fenceR(S0); fenceR(S1); acc0.fence(); acc1.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };

  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  // Sync all 5 consumer WGs before reusing Q_OFF for Ys epilogue staging.
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, DualAcc& acc, float l0, float l1) __attribute__((always_inline)) {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokenGate<E8>(p, Gs, Ys, acc, outRow, h, qOff, wg, warp, lane, l0, l1);
  };
  const int gs0 = cks; advCK();
  const int gs1 = cks;
  if (tqA == 0) {
    barWait(g0Full, 0);
    writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, l0a, l1a);
  } else if (hasQ1) {
    barWait(g1Full, 0);
    writeOut(sA, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sA * KV_B), acc0, l0a, l1a);
  }
  if (tqB == 0) {
    writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sB * KV_B), acc1, l0b, l1b);
  } else if (hasQ1) {
    if (tqA == 0) barWait(g1Full, 0);
    writeOut(sB, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sB * KV_B), acc1, l0b, l1b);
  }
#endif
}

// Four bias slots let the producer start the next key tile while
// consumers still use the current tile. Two queries leave enough
// room directly. Three need K packed like Q (48 channels, no padding).
template <int Q, bool DEEP>
struct Lay5s3qVT {
  static constexpr bool striped = DEEP && Q == 3;
  static constexpr int NB = DEEP ? 4 : 2;
  static constexpr int NK = 2;
  static constexpr int NV = 2;
  static constexpr int PLANE128 = 8192;
  static constexpr int QCHUNK = 5 * 64 * 16 * 2;
  static constexpr int BIAS_RING = NB * BIAS_B;
  static constexpr int K_SLOT = striped ? 3 * QCHUNK : 5 * PLANE128;
  static constexpr int KV_TX = 5 * KV_B;
  static constexpr int V_SLOT = 5 * VT_SLAB + 512;
  static_assert((V_SLOT & 1023) == 0, "Lay5s3qVT V_SLOT aligned");
  static constexpr int K_OFF = BIAS_RING;
  static constexpr int V_OFF = K_OFF + NK * K_SLOT;
  static constexpr int Q_OFF = V_OFF + NV * V_SLOT;
  static constexpr int QONLY = (DEEP && Q == 2 ? 6 : 9) * QCHUNK;
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NK + 2 * NV + 4) * 8 + 1024;
  static_assert(K_SLOT >= KV_TX, "gate must fit in a retired K slot");
  static_assert(BYTES <= 232448, "Lay5s3qVT smem");
  static constexpr int THREADS = 6 * 128;
};
template <int LAST_W, int Q, bool DEEP, bool QK8 = false>
__global__ void __launch_bounds__(768, 1) tok90_5s3q_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay5s3qVT<Q, DEEP>;
  constexpr int NB = L::NB, NK = L::NK, NV = L::NV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s3q_pv8tK LAST_W");
  extern __shared__ __align__(128) uint8_t smem_raw_5s3vt[];
  uint8_t* smem = smem_raw_5s3vt + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_5s3vt) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kFull  = bEmpty + NB;
  uint64_t* kEmpty = kFull + NK;
  uint64_t* vFull  = kEmpty + NK;
  uint64_t* vEmpty = vFull + NV;
  uint64_t* qFull  = vEmpty + NV;
  uint64_t* g0Full = qFull + 1;
  uint64_t* g1Full = g0Full + 1;
  uint64_t* g2Full = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  static_assert(Q >= 1 && Q <= 3);
  const int nPair = (3 - QT % 3) % 3;
  const int nTri = Q == 3 ? (QT - 2 * nPair) / 3 : 0;
  const int perH = (QT + Q - 1) / Q;

  for (int s = 0; s < NV; ++s)
    for (int smp = 0; smp < 5; ++smp)
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::V_OFF + s * L::V_SLOT + smp * VT_SLAB)[tid] = 0x20202020u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NK; ++s) { barInit(kFull + s, 1); barInit(kEmpty + s, 20); }
    for (int s = 0; s < NV; ++s) { barInit(vFull + s, 1); barInit(vEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();


  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  // In the three-query grid the last two blocks can take two tiles
  // each. For shorter inputs the whole grid uses pairs or singles.
  const bool hasQ2 = loc < nTri;
  const int qt0 = Q == 3 ? (hasQ2 ? 3 * loc : nTri + 2 * loc) : Q * loc;
  const int qt1 = min(qt0 + 1, QT - 1), qt2 = qt0 + 2;
  const int nq = Q == 3 ? (hasQ2 ? 3 : 2) : Q;

  // Only resident bias is independent of the preceding projection.
  // Issue its first tile before waiting for Q, K, V and the gate.
  if (tid == 640 && p.earlyBias) {
    barExpect(bFull, BIAS_B);
    tma3(su(smem), &p.mb, bFull, 0, qt0 * BQ, h);
  }
  diffpdl::depend();
  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      // Each 48-channel E4M3 head is padded to 64 bytes. One TMA
      // transaction covers all five samples for a 64-row query tile.
      constexpr int panel = 5 * 64 * 64;
      barExpect(qFull, (uint32_t)(nq * (QK8 ? panel : L::KV_TX)));
      auto ldQ = [&](int tq, int qt) __attribute__((always_inline)) {
        if constexpr (QK8) {
          tma3(qg + tq * panel, &p.mq, qFull, h * 64, qt * BQ, 0);
          return;
        }
        const uint32_t dst = qg + (uint32_t)(3 * tq) * L::QCHUNK;
        tma3(dst + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
        tma3(dst + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
        tma3(dst + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
      };
      ldQ(0, qt0);
      if constexpr (Q > 1) ldQ(1, qt1);
      if (hasQ2) ldQ(2, qt2);
      uint32_t bu = p.earlyBias ? 1u : 0u; int ks = 0, vs = 0; uint32_t kph = 0, vph = 0;
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (t >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(kFull + ks, QK8 ? panel : L::KV_TX);
        const uint32_t dst = su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT;
        if constexpr (QK8) {
          tma3(dst, &p.mq, kFull + ks, 1024 + h * 64, t * BK, 0);
        } else if constexpr (L::striped) {
#pragma unroll
          for (int ch = 0; ch < 3; ++ch)
            tma3(dst + ch * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 16 * ch, t * BK, 0);
        } else {
          tma3(dst, &p.mq32, kFull + ks, Wd + h * D, t * BK, 0);
        }
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (t || !p.earlyBias) {
          const int bs = (int)(bu % NB); const uint32_t bph = (bu / NB) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt0 * BQ, h);
          ++bu;
        }
        if constexpr (Q > 1) {
          const int bs = (int)(bu % NB); const uint32_t bph = (bu / NB) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt1 * BQ, h);
          ++bu;
        }
        if (t >= NV) barWait(vEmpty + vs, vph ^ 1u);
        barExpect(vFull + vs, 5 * VT_RAW);
        const uint32_t vtBase = su(smem) + L::V_OFF + (uint32_t)vs * L::V_SLOT;
#pragma unroll
        for (int s = 0; s < 5; ++s)
          tma3(vtBase + (uint32_t)(s * VT_SLAB + 512), &p.mvt, vFull + vs, 0, t * 24, s * p.heads + h);
        if (++vs == NV) { vs = 0; vph ^= 1u; }
        if (hasQ2) {
          const int bs = (int)(bu % NB); const uint32_t bph = (bu / NB) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt2 * BQ, h);
          ++bu;
        }
      }
      if (tiles >= NK) barWait(kEmpty + ks, kph ^ 1u);
      barExpect(g0Full, L::KV_TX);
      tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
      if constexpr (Q > 1) {
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (tiles + 1 >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(g1Full, L::KV_TX);
        tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
      }
      if (hasQ2) {
        if (tiles >= NV) barWait(vEmpty + vs, vph ^ 1u);
        if (tiles + 1 >= NV) barWait(vEmpty + (vs ^ 1), (vs == 1 ? (vph ^ 1u) : vph) ^ 1u);
        barExpect(g2Full, L::KV_TX);
        tma3(su(smem) + L::V_OFF, &p.mg, g2Full, 3 * Wd + h * D, qt2 * BQ, 0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint32_t K_D = (uint32_t)L::K_SLOT >> 4, V_D = (uint32_t)L::V_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + wg * (QK8 ? 4096 : L::striped ? L::QCHUNK / 5 : L::PLANE128))) >> 4) & 0x3fffu);
  const uint32_t vd0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + wg * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t q0BaseD = (uint32_t)(((smBase + (uint32_t)(L::Q_OFF + wg * (QK8 ? 4096 : 2048))) >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  // Only this warpgroup has finished reading its own striped Q planes.
  // Keep the 768-byte warp stores inside its 2048-byte stripe per plane.
  // The packed Q layout instead leaves a contiguous 4 KiB per group.
  uint8_t* Ys = smem + L::Q_OFF + (QK8 ? wg * 4096 + warp * 768 : wg * 2048 + warp * L::QCHUNK);

  barWait(qFull, 0);
  auto scaleQ32 = [&](int tq) __attribute__((always_inline)) {
    const int ltid = tid & 127;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      uint8_t* qp = smem + L::Q_OFF + (3 * tq + ch) * L::QCHUNK + wg * 2048;
      const int r = ltid >> 1, c = ltid & 1;
      const int col = ch * 16 + (c ^ ((r >> 2) & 1)) * 8;
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 32 + c * 16);
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  };
  if constexpr (!QK8) {
    scaleQ32(0);
    if constexpr (Q > 1) scaleQ32(1);
    if (hasQ2) scaleQ32(2);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  uint32_t acc0[14] = {0}, acc1[14] = {0}, acc2[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  __half2 peaks2 = __float2half2_rn(-INFINITY), thresh2{}; uint32_t bFold2 = 0u;
  uint32_t cbu = 0u; int cks = 0, cvs = 0; uint32_t ckph = 0u, cvph = 0u;

  auto loadNextBias = [&](int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    const int bs = (int)(cbu % NB); const uint32_t bph = (cbu / NB) & 1u; ++cbu;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK32 = [&](int tq, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    if constexpr (QK8) {
      constexpr uint64_t hi = (2ull << 62) | (32ull << 32);
      const uint64_t kd = hi | (kd0 + kSD), qa = hi | (q0BaseD + tq * 1280u);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if constexpr (keys == 16) mmaS8Tail_SS(S, qa + 2*j, kd + 2*j);
        else if constexpr (keys == 32) mmaS8Half_SS(S, qa + 2*j, kd + 2*j);
        else if constexpr (keys == 48) mmaS8_48_SS(S, qa + 2*j, kd + 2*j);
        else mmaS8_SS(S, qa + 2*j, kd + 2*j);
      }
    } else {
      const uint32_t qd = q0BaseD + (uint32_t)(3 * tq) * QC_D;
      constexpr uint64_t step = L::striped ? QC_D : 2u;
      const uint64_t dk0 = (L::striped ? D32_HI : D128_HI) | (uint64_t)(kd0 + kSD);
      const uint64_t dq0 = D32_HI | (uint64_t)qd;
      const uint64_t dq1 = D32_HI | (uint64_t)(qd + QC_D);
      const uint64_t dq2 = D32_HI | (uint64_t)(qd + 2u * QC_D);
      if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk0 + step); mmaSTail_SS(S, dq2, dk0 + 2 * step); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk0 + step); mmaSHalf_SS(S, dq2, dk0 + 2 * step); }
      else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq1, dk0 + step);   mmaS48_SS(S, dq2, dk0 + 2 * step); }
      else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq1, dk0 + step);     mmaS_SS(S, dq2, dk0 + 2 * step); }
    }
    wgCommit();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    const uint32_t kSD = (uint32_t)kSlot * K_D, vSD = (uint32_t)vSlot * V_D;
    uint32_t S[keys / 4];
    barWait(kFull + kSlot, kPh);
    loadNextBias(t, S, keysTag, lastTag);
    runQK32(0, kSD, S, keysTag);
    if constexpr (Q == 2) {
      // Two independent QK products overlap. Keep the first PV
      // in flight while preparing the second set of probabilities.
      uint32_t U[keys / 4];
      loadNextBias(t, U, keysTag, lastTag);
      runQK32(1, kSD, U, keysTag);
      wgWait1(); fenceR(S);
      barWait(vFull + vSlot, vPh);
      doSoftPV8(vd0 + vSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag);
      wgWait1(); fenceR(U);
      if (lane == 0) barArrive(kEmpty + kSlot);
      doSoftPV8(vd0 + vSD, U, acc1, peaks1, thresh1, bFold1, keysTag, firstTag);
      wgWait0(); fenceR14(acc0); fenceR14(acc1);
    } else {
      wgWait0(); fenceR(S);
      if constexpr (Q == 1) {
        if (lane == 0) barArrive(kEmpty + kSlot);
      }
      barWait(vFull + vSlot, vPh);
      doSoftPV8(vd0 + vSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag);
      wgWait0(); fenceR14(acc0);
      if constexpr (Q == 3) {
        loadNextBias(t, S, keysTag, lastTag);
        runQK32(1, kSD, S, keysTag);
        wgWait0(); fenceR(S);
        if (!hasQ2 && lane == 0) barArrive(kEmpty + kSlot);
        doSoftPV8(vd0 + vSD, S, acc1, peaks1, thresh1, bFold1, keysTag, firstTag);
        wgWait0(); fenceR14(acc1);
        if (hasQ2) {
          loadNextBias(t, S, keysTag, lastTag);
          runQK32(2, kSD, S, keysTag);
          wgWait0(); fenceR(S);
          if (lane == 0) barArrive(kEmpty + kSlot);
          doSoftPV8(vd0 + vSD, S, acc2, peaks2, thresh2, bFold2, keysTag, firstTag);
          wgWait0(); fenceR14(acc2);
        }
      }
    }
    if (lane == 0) barArrive(vEmpty + vSlot);
  };

  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int qOff, const half* gate, uint32_t (&a)[14]) {
    vtGate(p, gate, Ys, a, wg, h, qOff, warp, lane);
  };
  const int gs0 = cks, gs1 = (cks + 1) % NK;
  barWait(g0Full, 0);
  writeOut(qt0 * BQ, reinterpret_cast<const half*>(smem + L::K_OFF + (uint32_t)gs0 * L::K_SLOT + wg * KV_B), acc0);
  if (Q > 1 && qt1 != qt0) {
    barWait(g1Full, 0);
    writeOut(qt1 * BQ, reinterpret_cast<const half*>(smem + L::K_OFF + (uint32_t)gs1 * L::K_SLOT + wg * KV_B), acc1);
  }
  if (hasQ2) {
    barWait(g2Full, 0);
    writeOut(qt2 * BQ, reinterpret_cast<const half*>(smem + L::V_OFF + wg * KV_B), acc2);
  }
#endif
}

inline Params fiveParams(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.linear = linearPV; TOK90_RAN = true;

  return p;
}

// Adapted from NEON 56c9d729. Seven blocks per head fit all five
// samples in one wave on 114 SMs. Keep Q and K in half precision,
// with a single 128-byte swizzled load per 64x48 tile. All four
// key tiles stay resident while the next QK overlaps the current PV.
struct LayShortVt {
  static constexpr int R = 3, THREADS = R * 128;
  static constexpr int QK_TILE = 8192;
  static constexpr int STAGE = 2 * BIAS_B + 2 * QK_TILE + 2 * VT_SLAB;
  static constexpr int STAGE_TX = 2 * BIAS_B + 2 * KV_B + 2 * VT_RAW;
  static constexpr int STAGE_2_TX = 2 * BIAS_B + KV_B + VT_RAW;
  static constexpr int QGS = 4 * STAGE;
  static constexpr int GGS = QGS + 3 * QK_TILE;
  static constexpr int BARS = GGS + 3 * KV_B;
  static constexpr int BYTES = BARS + 256;
};
static_assert(LayShortVt::BYTES <= 232448, "tok90ShortVtK smem");

__global__ void __launch_bounds__(LayShortVt::THREADS, 1) tok90ShortVtK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = LayShortVt;
  constexpr int Wd = 16 * D;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, tig = lane & 3;
  const int n = p.n;
  const int h = (int)blockIdx.x / 7, b = (int)blockIdx.x - h * 7;
  const bool isTwo = (b == 6);
  // Each nibble describes one block. Groups 0, 1 and 2 handle
  // (sA,qA), (sB,qA) and (sA,qB). Block 6 handles just (4,1)
  // and (4,2). All 20 sample/query pairs appear exactly once.
  const int sA = (int)((0x04332200u >> (4 * b)) & 7u);
  const int sB = (int)((0x04441111u >> (4 * b)) & 7u);
  const int qA = (int)((0x01303120u >> (4 * b)) & 3u);
  const int qB = (int)((0x02212031u >> (4 * b)) & 3u);
  const int bSlot = (wg == 0) ? 0 : (wg == 2 ? 1 : (isTwo ? 1 : 0));
  const int kvSlot = (wg == 1 && !isTwo) ? 1 : 0;
  const int row = kvSlot ? sB : sA;
  const int q0 = (bSlot ? qB : qA) * BQ;
  const bool bPre = p.earlyBias;

  if (tid < 128) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t* v0 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + 2 * L::QK_TILE);
      uint32_t* v1 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + 2 * L::QK_TILE + VT_SLAB);
      v0[tid] = 0x20202020u;
      v1[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mvt));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
        tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
      }
    }
  }
  __syncthreads();

  diffpdl::depend();
  if (isTwo && wg == 2) return;

  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  if (tid == 0) {
    barExpect(qFull, (uint32_t)((isTwo ? 2 : 3) * KV_B));
    tma3(smBase + L::QGS, &p.mq32, qFull, h * D, qA * BQ, sA);
    if (isTwo) {
      tma3(smBase + L::QGS + L::QK_TILE, &p.mq32, qFull, h * D, qB * BQ, sA);
    } else {
      tma3(smBase + L::QGS + L::QK_TILE,     &p.mq32, qFull, h * D, qA * BQ, sB);
      tma3(smBase + L::QGS + 2 * L::QK_TILE, &p.mq32, qFull, h * D, qB * BQ, sA);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t st = smBase + (uint32_t)(t * L::STAGE);
      if (!bPre) {
        barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
        tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
      }
      const uint32_t k0 = st + 2 * BIAS_B;
      const uint32_t v0 = k0 + 2 * L::QK_TILE;
      tma3(k0,       &p.mq32, full + t, Wd + h * D, t * BK, sA);
      tma3(v0 + 512, &p.mvt,  full + t, 0, t * 24, sA * p.heads + h);
      if (!isTwo) {
        tma3(k0 + L::QK_TILE,       &p.mq32, full + t, Wd + h * D, t * BK, sB);
        tma3(v0 + VT_SLAB + 512,    &p.mvt,  full + t, 0, t * 24, sB * p.heads + h);
      }
    }
    barExpect(gFull, (uint32_t)((isTwo ? 2 : 3) * KV_B));
    tma3(smBase + L::GGS, &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sA);
    if (isTwo) {
      tma3(smBase + L::GGS + KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    } else {
      tma3(smBase + L::GGS + KV_B,     &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sB);
      tma3(smBase + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    }
  }

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const uint64_t dq = D128_HI | (uint64_t)(((smBase + (uint32_t)(L::QGS + wg * L::QK_TILE)) >> 4) & 0x3fffu);
  uint32_t acc[14] = {0};
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    const uint32_t bS = st + (uint32_t)bSlot * BIAS_B;
    const uint32_t kS = st + 2u * BIAS_B + (uint32_t)kvSlot * L::QK_TILE;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = D128_HI | (uint64_t)((kS >> 4) & 0x3fffu);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      if constexpr (keys == 16) mmaSTail_SS(S, dq + ch * 2, dk + ch * 2);
      else mmaS_SS(S, dq + ch * 2, dk + ch * 2);
    }
    wgCommit();
  };

  auto soft = [&](uint32_t st, auto& S, auto keys, auto first) {
    const uint32_t vLo = ((st + 2u * BIAS_B + 2u * L::QK_TILE + (uint32_t)kvSlot * VT_SLAB) >> 4) & 0x3fffu;
    doSoftPV8(vLo, S, acc, peaks, threshold, bFold, keys, first);
  };
  const uint32_t st0 = smBase;
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)(3 * L::STAGE);
  uint32_t S0[16], S1[16], S3[4];

  barWait(qFull,0);
  uint8_t* qp0 = smem + L::QGS + wg * L::QK_TILE;
  const float* qb = p.qBias ? p.qBias + h * D : nullptr;
  const float qs = p.scale * LOG2E;
  auto scaleQ128 = [&](uint8_t* qp) __attribute__((always_inline)) {
    const int ltid = tid & 127;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int sec = ltid + 128 * j;
      const int r = sec / 6, c = sec - r * 6;
      const int pChunk = c ^ (r & 7);
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  };
  scaleQ128(qp0);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;" :: "r"(wg + 1) : "memory");
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(S0);
  soft(st0, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});

  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(S1); fenceR14(acc);
  soft(st1, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(S0); fenceR14(acc);
  soft(st2, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 3, 0);
  loadAndQK(S3, st3, 3, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
  wgWait0(); fenceR(S3); fenceR14(acc);
  soft(st3, S3, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});

  barWait(gFull, 0);
  wgWait0(); fenceR14(acc);
  asm volatile("barrier.cta.sync %0, 128;" :: "r"(wg + 1) : "memory");
  vtGate(p, reinterpret_cast<const half*>(smem + L::GGS + wg * KV_B), qp0 + warp * 768, acc, row, h, q0, warp, lane);
#endif
}

inline void runVT(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  VtParams p{};
  static_cast<Params&>(p) = fiveParams(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  static const bool early = !getenv("AF3_DISABLE_VT_EARLY_BIAS");
  p.earlyBias = early && vtBiasReady;
  uint64_t nt = (n + 63) / 64, pitch = heads * D * 4;
  p.mvt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, vtInput, {128, nt * 24, rows * heads}, {128, nt * 3072}, {128,24,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!vtQK && n >= 193 && n <= 208 && !getenv("AF3_DISABLE_SHORT_VT112")) {
    using L = LayShortVt;
    p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, {pitch, (uint64_t)n, rows},
                        {pitch * 2, n * pitch * 2}, {48, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, {pitch, (uint64_t)n, rows},
                      {pitch * 2, n * pitch * 2}, {48, 64, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(tok90ShortVtK, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES));
      ready = true;
    }
    return diffpdl::launch(diffpdl::Attention, tok90ShortVtK, dim3(heads * 7), L::THREADS, L::BYTES, p);
  }
  if (vtQK)
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, vtQK, {2048, (uint64_t)n, rows},
                      {2048, 2048ull * n}, {64, 64, 5}, CU_TENSOR_MAP_SWIZZLE_64B);
  else
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, {pitch,(uint64_t)n,rows}, {pitch * 2,n * pitch * 2}, {16,64,5}, CU_TENSOR_MAP_SWIZZLE_32B);
  auto go = [&](auto width, auto queries) {
    constexpr int Q = decltype(queries)::value;
    p.items = heads * ((n + Q * BQ - 1) / (Q * BQ));
    auto issue = [&](auto deep) {
      constexpr bool DEEP = decltype(deep)::value;
      using L = Lay5s3qVT<Q, DEEP>;
      auto kernel = vtQK ? tok90_5s3q_pv8tK<decltype(width)::value, Q, DEEP, true>
                         : tok90_5s3q_pv8tK<decltype(width)::value, Q, DEEP>;
      static LF_TLS bool initialized[2] = {};
      bool& ready = initialized[vtQK != nullptr];
      if (!ready) {
        CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES));
        ready = true;
      }
      diffpdl::launch(diffpdl::Attention, kernel, dim3(p.items), L::THREADS, L::BYTES, p);
    };
    if constexpr (Q > 1) {
      if (!getenv("AF3_DISABLE_VT_PREFETCH")) return issue(std::true_type{});
    }
    issue(std::false_type{});
  };
  const int last = (n - 1) % 64 + 1;
  // The mixed projection admits only 14, 21, 28, 35 or 42 row
  // tiles here. Specialize only the reachable final key widths.
  if (nt <= 7) {
    if (last <= 16) go(std::integral_constant<int,16>{}, std::integral_constant<int,1>{});
    else go(std::integral_constant<int,64>{}, std::integral_constant<int,1>{});
  } else if (nt <= 14) {
    if (last <= 16) go(std::integral_constant<int,16>{}, std::integral_constant<int,2>{});
    else go(std::integral_constant<int,32>{}, std::integral_constant<int,2>{});
  } else {
    if (last <= 32) go(std::integral_constant<int,32>{}, std::integral_constant<int,3>{});
    else if (last <= 48) go(std::integral_constant<int,48>{}, std::integral_constant<int,3>{});
    else go(std::integral_constant<int,64>{}, std::integral_constant<int,3>{});
  }
}

inline void runDual(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  Params p = fiveParams(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  const int queries = (n + BQ - 1) / BQ;
  p.items = heads * ((queries + 1) / 2);
  auto launch = [&](auto bits, auto tail) {
    auto kernel = tok90_5s2qK<decltype(bits)::value, decltype(tail)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay5s2q::BYTES));
      ready = true;
    }
    diffpdl::launch(diffpdl::Attention, kernel, dim3(p.items), Lay5s2q::THREADS, Lay5s2q::BYTES, p);
  };
  auto go = [&](auto bits) {
    if ((n - 1) % BK < 16) launch(bits, std::integral_constant<int, 16>{});
    else if ((n - 1) % BK < 32) launch(bits, std::integral_constant<int, 32>{});
    else if ((n - 1) % BK < 48) launch(bits, std::integral_constant<int, 48>{});
    else launch(bits, std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) go(std::true_type{});
  else go(std::false_type{});
}

inline void runSix(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  SixParams p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mq   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  if (vtInput) {
    const uint64_t nt = (n + 63) / 64;
    p.mv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, vtInput, {128, nt * 24, rows * heads},
                      {128, nt * VT_RAW}, {128, 24, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
  } else p.mv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.linear = linearPV; TOK90_RAN = true;

  const int queries = (n + BQ - 1) / BQ;
  p.items = 0;
  if (queries == 7) {
    // Six blocks cover 35 sample/query pairs. Only the last
    // group in the fifth block is unused.
    p.work[p.items++] = {1, 0,1,0, 0,1,6, 6};
    p.work[p.items++] = {0, 2,3,4, 0,1,0, 6};
    p.work[p.items++] = {1, 2,3,0, 2,3,6, 6};
    p.work[p.items++] = {0, 0,1,4, 2,3,0, 6};
    p.work[p.items++] = {1, 4,0,0, 4,5,6, 5};
    p.work[p.items++] = {0, 1,2,3, 4,5,0, 6};
  } else {
    // For 16 or 22 queries, partition each full group of six
    // between two blocks for samples 0 and 1 and three for 2 through 4.
    // The last four queries take two blocks per pair.
    if (queries != 16 && queries != 22) lfExit(1);
    auto add = [&](int q, bool triple, bool partial) {
      auto a = (uint8_t)q, b = (uint8_t)(q + 1);
      if (triple) p.work[p.items++] = {1, 0,1,0, a,b,(uint8_t)(q + 2), 6};
      else if (partial) p.work[p.items++] = {0, 0,1,0, a,b,0, 4};
      else p.work[p.items++] = {0, 2,3,4, a,b,0, 6};
    };
    int q = 0;
    for (; q + 6 <= queries; q += 6) {
      add(q, true, false);
      add(q + 3, true, false);
      for (int j = 0; j < 6; j += 2) add(q + j, false, false);
    }
    for (; q < queries; q += 2) {
      add(q, false, false);
      add(q, false, true);
    }
  }
  if (vtInput) {
    if (vtQK)
      p.mq32 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, vtQK, {2048, (uint64_t)n, rows},
                          {2048, 2048ull * n}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    auto launchVT = [&](auto tail) {
      auto kernel = vtQK ? tok90_6wgK<true, decltype(tail)::value, true, true, true>
                         : tok90_6wgK<true, decltype(tail)::value, true, true>;
      static LF_TLS bool initialized[2] = {};
      bool& ready = initialized[vtQK != nullptr];
      if (!ready) {
        CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay6WgVT::BYTES));
        ready = true;
      }
      diffpdl::launch(diffpdl::Attention, kernel, dim3(p.items, heads), Lay6Wg::THREADS, Lay6WgVT::BYTES, p);
    };
    if ((n - 1) % BK < 32) launchVT(std::integral_constant<int, 32>{});
    else if ((n - 1) % BK < 48) launchVT(std::integral_constant<int, 48>{});
    else launchVT(std::integral_constant<int, 64>{});
    return;
  }
  auto launch = [&](auto bits, auto tail, auto packed) {
    auto kernel = tok90_6wgK<decltype(bits)::value, decltype(tail)::value, decltype(packed)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay6Wg::BYTES));
      ready = true;
    }
    diffpdl::launch(diffpdl::Attention, kernel, dim3(p.items, heads), Lay6Wg::THREADS, Lay6Wg::BYTES, p);
  };
  auto go = [&](auto bits, auto tail) {
    if (linearPV) launch(bits, tail, std::true_type{});
    else launch(bits, tail, std::false_type{});
  };
  auto dispatch = [&](auto bits) {
    if ((n - 1) % BK < 16) go(bits, std::integral_constant<int, 16>{});
    else if ((n - 1) % BK < 32) go(bits, std::integral_constant<int, 32>{});
    else if ((n - 1) % BK < 48) go(bits, std::integral_constant<int, 48>{});
    else go(bits, std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) dispatch(std::true_type{});
  else dispatch(std::false_type{});
}

inline void runFive(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  Params p = fiveParams(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  const int queries = (n + BQ - 1) / BQ;
  auto launch = [&](auto bits, auto tail, auto packed) {
    auto kernel = tok90FiveK<decltype(bits)::value, decltype(tail)::value, decltype(packed)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, LayFive::BYTES));
      ready = true;
    }
    diffpdl::launch(diffpdl::Attention, kernel, dim3(queries, heads), LayFive::THREADS, LayFive::BYTES, p);
  };
  auto go = [&](auto bits, auto tail) {
    if (linearPV) launch(bits, tail, std::true_type{});
    else launch(bits, tail, std::false_type{});
  };
  auto dispatch = [&](auto bits) {
    if ((n - 1) % BK < 16) go(bits, std::integral_constant<int, 16>{});
    else if ((n - 1) % BK < 32) go(bits, std::integral_constant<int, 32>{});
    else if ((n - 1) % BK < 48) go(bits, std::integral_constant<int, 48>{});
    else go(bits, std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) dispatch(std::true_type{});
  else dispatch(std::false_type{});
}

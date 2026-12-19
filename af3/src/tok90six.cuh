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

template <bool E8, int LAST_W, bool Packed>
__global__ void __launch_bounds__(Lay6Wg::THREADS, 1) tok90_6wgK(const __grid_constant__ SixParams p) {
#if LF_FL90
  using L = Lay6Wg;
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
        barExpect(qFull, L::QONLY);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
          tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
        };
        if (c.is2x3) {
          const int q0 = c.q0, q1 = c.q1, q2 = c.q2;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0); ldQ(qg + 2 * KV_B, q2, c.s0);
          ldQ(qg + 3 * KV_B, q0, c.s1); ldQ(qg + 4 * KV_B, q1, c.s1); ldQ(qg + 5 * KV_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            barExpect(full + ps, 3 * BIAS_B + 4 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            tma3(st + 2 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q2 * BQ, h);
            tma3(st + 3 * BIAS_B + 0 * L::PAIR, &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
            tma3(st + 3 * BIAS_B + 0 * L::PAIR + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s0);
            tma3(st + 3 * BIAS_B + 0 * L::PAIR + KV_B, &p.mv, full + ps, 2*Wd + h * D,    t * BK,  c.s0);
            tma3(st + 3 * BIAS_B + 1 * L::PAIR, &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
            tma3(st + 3 * BIAS_B + 1 * L::PAIR + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s1);
            tma3(st + 3 * BIAS_B + 1 * L::PAIR + KV_B, &p.mv, full + ps, 2*Wd + h * D,    t * BK,  c.s1);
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
            barExpect(full + ps, 2 * BIAS_B + 6 * KV_B);
            tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q0 * BQ, h);
            tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          q1 * BQ, h);
            tma3(st + 2 * BIAS_B + 0 * L::PAIR, &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
            tma3(st + 2 * BIAS_B + 0 * L::PAIR + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s0);
            tma3(st + 2 * BIAS_B + 0 * L::PAIR + KV_B, &p.mv, full + ps, 2*Wd + h * D,    t * BK,  c.s0);
            tma3(st + 2 * BIAS_B + 1 * L::PAIR, &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
            tma3(st + 2 * BIAS_B + 1 * L::PAIR + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s1);
            tma3(st + 2 * BIAS_B + 1 * L::PAIR + KV_B, &p.mv, full + ps, 2*Wd + h * D,    t * BK,  c.s1);
            tma3(st + 2 * BIAS_B + 2 * L::PAIR, &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s2);
            tma3(st + 2 * BIAS_B + 2 * L::PAIR + PL32, &p.mq,   full + ps, Wd + h * D + 32, t * BK,  c.s2);
            tma3(st + 2 * BIAS_B + 2 * L::PAIR + KV_B, &p.mv, full + ps, 2*Wd + h * D,    t * BK,  c.s2);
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

    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0), v0Base = k0Base + KV_B;
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint64_t vd = desc128Tok(v0Base);
    TokPvAcc acc; acc.zero();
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
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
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
        tokenPV<Packed, keys, decltype(firstTag)::value>(S, vd + cSD, acc, peaks, threshold, l0, l1);
        wgWait0(); fenceR(S); acc.fence();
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
    tokenGate<E8>(p, gate, Ys, acc, row, h, q0, wg, warp, lane, l0, l1);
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
  p.mv   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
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

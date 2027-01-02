// glu90res.cuh - the wide pair transition's widening with the WEIGHTS HELD in shared memory (Hopper, sm_90a): glu90KOpt's (bf16) and
// glu90Fp8CoopK's (e4m3) products in their order and with their epilogues, so the same bytes. (glu90_tu.cu's: after glu90.cuh.)
//
// glu90KOpt streams a 64-row pair chunk and a 256-column weight chunk for every 64 x 256 tile, 640 bytes a channel, and its tiles took
// as long as the L2 needs to deliver that. Here a block owns one group of N weight columns (N / 2 of W1a and the matching N / 2 of W1b)
// for the whole call and streams the pair alone. bf16: N = 256 and 64-row tiles where that fits beside the ring (256 and 320 channels),
// else N = 128 and 128-row tiles; e4m3: N = 256 and 64 rows always, and no products with the zeros past the last channel (320 and 448
// are not whole 128-channel boxes).
//
// The blocks: q a column group, each group sweeping the rows from the first in strides of q, so the groups are at the same rows at
// about the same time and all but the first read them from the L2. The blocks past q x groups share the last rows of every group
// (R1 on), reloading the weights where they pass from one group to the next.
#pragma once
#ifndef LF_GLU90_512_FAST
#define LF_GLU90_512_FAST 1
#endif
#ifndef LF_GLU90_RES_FAST
#define LF_GLU90_RES_FAST 1
#endif
#ifndef LF_GLU90_RES_STMATRIX
#define LF_GLU90_RES_STMATRIX 1
#endif
#ifndef LF_GLU90_RES8_FAST
#define LF_GLU90_RES8_FAST 1   // (glu90ResK RES8OUT8: double-buffered outs + wait_group.read 1 + 4x stmatrix.m8n8.x4 instead of 32x STS.16)
#endif
namespace glu90 {
// (ResForm and ParamsR: glu90.cuh)
template <int C, int FORM> struct ResLay {
#if LF_GLU90_RES_HACC
  static constexpr bool F16 = (FORM == RES16 || FORM == RES16H), HAS_COEFF = (FORM == RES16);
#else
  static constexpr bool F16 = FORM == RES16;
#endif
  static constexpr int EB = F16 ? 2 : 1, KB = 128 / EB;               // bytes a value, channels a 128-byte box row
  static constexpr int N = !F16 || C <= 320 ? 256 : 128, M = 64 * (256 / N), KCH = (C + KB - 1) / KB;
  static constexpr int OPING = (LF_GLU90_RES8_FAST && FORM == RES8OUT8) ? 2 : 1;
#if LF_GLU90_RES_FAST
  // Keep C=320's four bf16 stages (spare 1792 B hold ca/cb/ba, not bb); widen
  // C=384/448 rings to 6/5 stages for bf16 while leaving FP8 (NS=8) untouched.
#if LF_GLU90_RES_HACC
  static constexpr int NS = (FORM == RES16H) ? (C == 256 ? 8 : C == 384 ? 6 : C == 448 ? 5 : 4)
                                             : (F16 ? (C == 384 ? 6 : C == 448 ? 5 : 4) : 8);
  static constexpr int COEFFS = HAS_COEFF ? (C == 320 ? 3 : 4) : 0;
#else
  static constexpr int NS = F16 ? (C == 384 ? 6 : C == 448 ? 5 : 4) : 8;
  static constexpr int COEFFS = F16 ? (C == 320 ? 3 : 4) : 0;
#endif
  static constexpr int WB = KCH * N * 128, XB = M * 128, OB = FORM == RES8OUT8 ? 8192 : 16384;
  static constexpr int X0 = WB, O0 = X0 + NS * XB, B0 = O0 + 2 * OPING * OB;
  static constexpr int P0 = B0 + 256, PB = COEFFS * (N / 2) * sizeof(float), BYTES = P0 + PB + 1024;
#else
  static constexpr int NS = F16 ? 4 : 8, WB = KCH * N * 128, XB = M * 128, OB = FORM == RES8OUT8 ? 8192 : 16384;
  static constexpr int X0 = WB, O0 = X0 + NS * XB, B0 = O0 + 2 * OPING * OB, BYTES = B0 + 1024 + 256;
#endif
  static_assert((2 * NS + 3) * sizeof(uint64_t) <= 256, "glu90 resident barriers");
  static_assert(BYTES <= 232448, "glu90 resident shared memory, including alignment reserve");
};
static_assert(ResLay<320, RES16>::BYTES <= 232448 && ResLay<512, RES16>::BYTES <= 232448 && ResLay<512, RES8>::BYTES <= 232448, "glu90 resident shared memory");
#if LF_GLU90_RES_HACC
static_assert(ResLay<256, RES16H>::BYTES <= 232448 && ResLay<320, RES16H>::BYTES <= 232448 &&
              ResLay<384, RES16H>::BYTES <= 232448 && ResLay<448, RES16H>::BYTES <= 232448 &&
              ResLay<512, RES16H>::BYTES <= 232448, "glu90 resident HACC shared memory");
#endif
#if LF_GLU90
#if LF_GLU90_RES_FAST
// Explicit per-column shared loads keep the front end from hoisting all the
// coefficients into registers alongside acc[128]. The pair is reused for both
// row halves before advancing j. No float arithmetic or conversion here.
G90_DEVI float2 resCoeff(const float* p) {
  float2 v;
  asm volatile("ld.volatile.shared.v2.f32 {%0, %1}, [%2];\n"
               : "=f"(v.x), "=f"(v.y) : "r"(su32(p)) : "memory");
  return v;
}
#endif
template <int SD> G90_DEVI void mma128(float* d, uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db));
  }
}
// one box of channels, from the first (whose first product starts the sums)
template <class L, bool FIRST, int STEPS> G90_DEVI void resChunk(float (&acc)[128], uint32_t xa, uint32_t wa) {
  if constexpr (!L::F16) {
    const uint64_t da = desc128(xa), db = desc128(wa);
    const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
    mma256s8<0, 0, FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
    mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
    if constexpr (STEPS == 4) { mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi); mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi); }
  } else if constexpr (L::N == 256) {
    mma256<FIRST ? 0 : 1>(acc, desc(xa), desc(wa));
#pragma unroll
    for (int kk = 1; kk < 4; ++kk) mma256<1>(acc, desc(xa + kk * 32), desc(wa + kk * 32));
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      mma128<FIRST ? 0 : 1>(acc + 64 * h, desc(xa + h * 8192), desc(wa));
#pragma unroll
      for (int kk = 1; kk < 4; ++kk) mma128<1>(acc + 64 * h, desc(xa + h * 8192 + kk * 32), desc(wa + kk * 32));
    }
  }
}
#if LF_GLU90_512_FAST
// C=512 bf16 has eight chunks in a four-slot ring: every tile starts at
// slot 0, phase 0, including across segments. Peel scaleD=0, then reuse the
// descriptor temporaries in a rolled scaleD=1 loop. Each accumulator sees
// exactly the original sequence of 32 k16 MMAs; at most two groups are live.
G90_DEVI void res512Chunks(float (&acc)[128], uint8_t* smem,
                          uint64_t* full, uint64_t* empty, int t) {
  using L = ResLay<512, RES16>;
  static_assert(L::KCH == 8 && L::NS == 4, "glu90 512 ring phase");
  mbar_wait(&full[0], 0);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  resChunk<L, true, 4>(acc, su32(smem + L::X0), su32(smem));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll 1
  for (int k = 1; k < L::KCH; ++k) {
    const int s = k % L::NS;
    mbar_wait(&full[s], k / L::NS);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    resChunk<L, false, 4>(acc, su32(smem + L::X0 + s * L::XB),
                         su32(smem + k * L::N * 128));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (t == 0) mbar_arrive(&empty[(k - 1) % L::NS]);
  }
  // The caller passes the consumer turn on, waits for the final group and
  // releases slot 3, just as in the unrolled path.
}
#endif
#if LF_GLU90_RES_HACC
template <int SD> G90_DEVI void mma128s16h(uint32_t* d, uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "l"(da), "l"(db));
  }
}
template <class L, bool FIRST> G90_DEVI void resChunkH(uint32_t (&acc)[64], uint32_t xa, uint32_t wa) {
  if constexpr (L::N == 256) {
    chunkS16h<256, FIRST ? 1 : 0>(acc, desc128(xa), desc128(wa));
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      mma128s16h<FIRST ? 0 : 1>(acc + 32 * h, desc(xa + h * 8192), desc(wa));
#pragma unroll
      for (int kk = 1; kk < 4; ++kk) mma128s16h<1>(acc + 32 * h, desc(xa + h * 8192 + kk * 32), desc(wa + kk * 32));
    }
  }
}
G90_DEVI void fence_regsH64(uint32_t (&a)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
G90_DEVI void res512ChunksH(uint32_t (&acc)[64], uint8_t* smem, uint64_t* full, uint64_t* empty, int t) {
  using L = ResLay<512, RES16H>;
  static_assert(L::KCH == 8 && L::NS == 4, "glu90 512 HACC ring phase");
  mbar_wait(&full[0], 0);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  resChunkH<L, true>(acc, su32(smem + L::X0), su32(smem));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll 1
  for (int k = 1; k < L::KCH; ++k) {
    const int s = k % L::NS;
    mbar_wait(&full[s], k / L::NS);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    resChunkH<L, false>(acc, su32(smem + L::X0 + s * L::XB), su32(smem + k * L::N * 128));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (t == 0) mbar_arrive(&empty[(k - 1) % L::NS]);
  }
}
#endif
#endif
template <int C, int FORM>
__global__ void __launch_bounds__(NTHR, 1) glu90ResK(const __grid_constant__ ParamsR p) {
#if LF_GLU90
  using L = ResLay<C, FORM>;
  constexpr int N = L::N, M = L::M, H = N / 2, KCH = L::KCH, NS = L::NS;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::B0);
  uint64_t *empty = full + NS, *order = empty + NS, *wbar = order + 2;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
#if LF_GLU90_RES_FAST
    // All producer lanes publish their generic shared stores through wbar.
    // Lane 0's expect_tx is its arrival; the other 127 lanes arrive below.
#if LF_GLU90_RES_HACC
    mbar_init(wbar, L::HAS_COEFF ? 128 : 1);
#else
    mbar_init(wbar, L::F16 ? 128 : 1);
#endif
#else
    mbar_init(wbar, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
#if LF_GLU90_RES_FAST
  // Same CTA register pool as 40/232: 128*24 + 256*240 == 384*168 (bf16 only).
#if LF_GLU90_RES_HACC
  if constexpr (L::HAS_COEFF) {
#else
  if constexpr (L::F16) {
#endif
    if (wg == 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    else         asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  } else {
    if (wg == 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    else         asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  }
#else
  if (wg == 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
  else         asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
#endif
  const int own = p.q * p.groups, id = blockIdx.x;
  // this block's segments: (group, first row tile, stride, count); one, or the leftover blocks' stretch of every group's tail
  const int tail = p.tiles_m - p.R1;
  long long lo = 0, hi = 1;
  if (id >= own) { const long long tot = (long long)p.groups * tail; lo = tot * (id - own) / p.left; hi = tot * (id - own + 1) / p.left; }
  uint32_t tl = 0, mine = 0, seg = 0;     // tiles so far (the ring's and the consumers' turns run on across segments)
  while (lo < hi) {
    int g, m0, step, cnt;
    if (id < own) { g = id % p.groups; m0 = id / p.groups; step = p.q; cnt = m0 < p.R1 ? (p.R1 - m0 + p.q - 1) / p.q : 0; lo = hi; }
    else {
      g = (int)(lo / tail); const int r = (int)(lo % tail);
      cnt = (int)(hi - lo < tail - r ? hi - lo : tail - r); m0 = p.R1 + r; step = 1; lo += cnt;
    }
    const int T = g / (BN / N), sub = (g % (BN / N)) * 64;     // glu90KOpt's 256-column tile, and the 64 hidden columns of it
    const int na = T * BN + sub, nb = na + HN, hcol = T * HN + sub;
    if (wg == 0) {
#if LF_GLU90_RES_FAST
#if LF_GLU90_RES_HACC
      if constexpr (L::HAS_COEFF) {
#else
      if constexpr (L::F16) {
#endif
        float* coeff = reinterpret_cast<float*>(smem + L::P0);
#pragma unroll
        for (int v = t; v < L::COEFFS * H; v += 128) {
          const int col = (v % (2 * H) < H ? na : nb) + v % H;
          coeff[v] = __ldg((v < 2 * H ? p.colsum : p.bias) + col);
        }
        if (t != 0) mbar_arrive(wbar);
      }
#endif
      if (t == 0) {
        mbar_expect(wbar, L::WB);
        for (int k = 0; k < KCH; ++k)
          for (int h = 0; h < H; h += 64) {
            tma3(smem + k * N * 128 + h * 128, &p.tm_w, wbar, k * L::KB, na + h);
            tma3(smem + k * N * 128 + (H + h) * 128, &p.tm_w, wbar, k * L::KB, nb + h);
          }
        uint32_t seq = tl * KCH;
#if LF_GLU90_RES_FAST
        uint32_t slot = seq % NS, phase = (seq / NS) & 1;
#endif
        for (int i = 0; i < cnt; ++i)
          for (int k = 0; k < KCH; ++k, ++seq) {
#if LF_GLU90_RES_FAST
            // Non-power-of-two rings divide once per segment, not per chunk.
            constexpr bool cursor = (NS & (NS - 1)) != 0;
            const uint32_t s = cursor ? slot : seq % NS;
            mbar_wait(&empty[s], (cursor ? phase : (seq / NS) & 1) ^ 1);
#else
            const uint32_t s = seq % NS;
            mbar_wait(&empty[s], ((seq / NS) & 1) ^ 1);
#endif
            mbar_expect(&full[s], L::XB);
            tma3(smem + L::X0 + s * L::XB, &p.tm_x, &full[s], k * L::KB, (m0 + i * step) * M);
#if LF_GLU90_RES_FAST
            if constexpr (cursor) { if (++slot == NS) { slot = 0; phase ^= 1; } }
#endif
          }
      }
      tl += cnt;
    } else {
      const int cw = wg - 1, w = t / 32, l = t % 32;
      mbar_wait(wbar, seg & 1);
      for (int i = 0; i < cnt; ++i, ++tl) {
        if ((int)(tl & 1) != cw) continue;
        const int row = (m0 + i * step) * M;
#if LF_GLU90_RES_HACC
        if constexpr (FORM == RES16H) {
          uint32_t accH[64];
          mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
          const uint32_t seq0 = tl * KCH;
          int prev = -1;
          if constexpr (C == 512) {
            res512ChunksH(accH, smem, full, empty, t);
            prev = NS - 1;
          } else {
            constexpr bool cursor = (NS & (NS - 1)) != 0;
            uint32_t slot = seq0 % NS, phase = (seq0 / NS) & 1;
#pragma unroll
            for (int k = 0; k < KCH; ++k) {
              const uint32_t seq = seq0 + k, s = cursor ? slot : seq % NS;
              mbar_wait(&full[s], cursor ? phase : (seq / NS) & 1);
              asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
              const uint32_t xa = su32(smem + L::X0 + s * L::XB), wa = su32(smem + k * N * 128);
              if (k == 0) resChunkH<L, true>(accH, xa, wa);
              else resChunkH<L, false>(accH, xa, wa);
              asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
              if (prev >= 0) {
                asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
                if (t == 0) mbar_arrive(&empty[prev]);
              }
              prev = (int)s;
              if constexpr (cursor) { if (++slot == NS) { slot = 0; phase ^= 1; } }
            }
          }
          if (t == 0) mbar_arrive(&order[1 - cw]);
          asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
          if (t == 0) mbar_arrive(&empty[prev]);
          ++mine;
          fence_regsH64(accH);
          __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + L::O0 + cw * L::OB);
          if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          uint32_t words[4];
          const int sr = w * 16 + (l & 15);
#pragma unroll
          for (int j = 0; j < H / 8; ++j) {
#pragma unroll
            for (int h = 0; h < M / 64; ++h) {
              const uint32_t* ac = accH + 32 * h;
              const uint32_t r0 = siluMulH2(ac[2 * j + 0], ac[2 * (j + H / 8) + 0]);
              const uint32_t r1 = siluMulH2(ac[2 * j + 1], ac[2 * (j + H / 8) + 1]);
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
              const int second = M == 64 ? (j & 1) : h;
              words[2 * second] = pack_bf16(f0.x, f0.y);
              words[2 * second + 1] = pack_bf16(f1.x, f1.y);
              if (second) {
                const int box = M == 64 ? j / 8 : l >> 4;
                const int group = M == 64 ? (j & 6) + (l >> 4) : j;
                const uint32_t at = su32(outs + box * 4096 + sr * 64 + ((group ^ (sr & 7)) * 8));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                             :: "r"(at), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]) : "memory");
              }
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          if (t == 0) {
            tma_store3(&p.tm_o, outs, hcol, row);
            tma_store3(&p.tm_o, outs + 64 * 64, hcol + (N == 256 ? 64 : 0), row + (N == 256 ? 0 : 64));
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          continue;
        }
#endif
        float acc[128];
        mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
        const uint32_t seq0 = tl * KCH;
        int prev = -1;
#if LF_GLU90_512_FAST
        if constexpr (C == 512 && L::F16) {
          res512Chunks(acc, smem, full, empty, t);
          prev = NS - 1;
        } else {
#endif
#if LF_GLU90_RES_FAST
        uint32_t slot = seq0 % NS, phase = (seq0 / NS) & 1;
#endif
#pragma unroll
        for (int k = 0; k < KCH; ++k) {
#if LF_GLU90_RES_FAST
          constexpr bool cursor = (NS & (NS - 1)) != 0;
          const uint32_t seq = seq0 + k, s = cursor ? slot : seq % NS;
          mbar_wait(&full[s], cursor ? phase : (seq / NS) & 1);
#else
          const uint32_t seq = seq0 + k, s = seq % NS;
          mbar_wait(&full[s], (seq / NS) & 1);
#endif
          asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
          const uint32_t xa = su32(smem + L::X0 + s * L::XB), wa = su32(smem + k * N * 128);
          if (k == 0) resChunk<L, true, 4>(acc, xa, wa);
          else if ((k + 1) * L::KB <= C) resChunk<L, false, 4>(acc, xa, wa);
          else resChunk<L, false, 2>(acc, xa, wa);
          asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
          if (prev >= 0) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (t == 0) mbar_arrive(&empty[prev]);
          }
          prev = (int)s;
#if LF_GLU90_RES_FAST
          if constexpr (cursor) { if (++slot == NS) { slot = 0; phase ^= 1; } }
#endif
        }
#if LF_GLU90_512_FAST
        }
#endif
        // (the other consumer's products follow these at once: its turn is given before the last group is waited for)
        if (t == 0) mbar_arrive(&order[1 - cw]);
#if LF_GLU90_RES_FAST
        // Independent of acc: issue the row-stat reads while the final MMA is
        // in flight. Do not touch any accumulator before wait_group/fence_regs.
        float2 stats0[M / 64], stats1[M / 64];
        if constexpr (L::F16) {
#pragma unroll
          for (int h = 0; h < M / 64; ++h) {
            const long long r = row + h * 64 + w * 16 + l / 4;
            stats0[h] = r < p.rows ? __ldg(p.stats + r) : make_float2(0.f, 0.f);
            stats1[h] = r + 8 < p.rows ? __ldg(p.stats + r + 8) : make_float2(0.f, 0.f);
          }
        }
#endif
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        if (t == 0) mbar_arrive(&empty[prev]);
        ++mine;
        fence_regs(acc);
        __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + L::O0 + (cw * L::OPING + (L::OPING == 2 ? (int)(mine & 1u) : 0)) * L::OB);
        if (t == 0) {
          if constexpr (L::OPING == 2) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          else asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if constexpr (L::F16) {
#if LF_GLU90_RES_FAST
#if LF_GLU90_RES_STMATRIX
          static_assert(M == 128 || (M == 64 && (H / 8) % 2 == 0), "a stored fragment takes two row groups, or an even and an odd j");   // (GENIE)
          uint32_t words[4];
          const int sr = w * 16 + (l & 15);
#else
          const int rl = w * 16 + l / 4;
          const uint32_t sw = (uint32_t)(rl & 7) << 3;
#endif
          const float* coeff = reinterpret_cast<const float*>(smem + L::P0);
#pragma unroll
          for (int j = 0; j < H / 8; ++j) {
            const int c = 8 * j + 2 * (l % 4);
            const float2 ca = resCoeff(coeff + c), cb = resCoeff(coeff + H + c);
            const float2 ba = resCoeff(coeff + 2 * H + c);
            const float2 bb = L::COEFFS == 4 ? resCoeff(coeff + 3 * H + c)
                                             : __ldg(reinterpret_cast<const float2*>(p.bias + nb + c));
#pragma unroll
            for (int h = 0; h < M / 64; ++h) {
              const float* ac = acc + 64 * h;
              float hv[4];
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const float2 st = e < 2 ? stats0[h] : stats1[h];
                const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
                const float ya = fmaf(st.y, ac[4 * j + e] - st.x * csa, bia), yb = fmaf(st.y, ac[4 * (j + H / 8) + e] - st.x * csb, bib);
                hv[e] = ya * sigm(ya) * yb;
              }
#if LF_GLU90_RES_STMATRIX
              // Top/bottom 8x8, then the next eight columns (M=64) or the next 64 rows.
              const int second = M == 64 ? (j & 1) : h;
              words[2 * second] = pack_bf16(hv[0], hv[1]);
              words[2 * second + 1] = pack_bf16(hv[2], hv[3]);
              if (second) {
                // Each group of eight lanes supplies one matrix's row addresses in SW128.
                const int box = M == 64 ? j / 8 : l >> 4;
                const int group = M == 64 ? (j & 6) + (l >> 4) : j;
                const uint32_t at = su32(outs + box * 4096 + sr * 64 + ((group ^ (sr & 7)) * 8));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                             :: "r"(at), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]) : "memory");
              }
#else
              __nv_bfloat16* box = outs + (c / 64 + h) * 64 * 64;
              *reinterpret_cast<uint32_t*>(box + rl * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[0], hv[1]);
              *reinterpret_cast<uint32_t*>(box + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[2], hv[3]);
#endif
            }
          }
#else
#pragma unroll
        for (int h = 0; h < M / 64; ++h) {
          const int rl = w * 16 + l / 4;
          const long long r = row + h * 64 + rl;
          const float2 s0v = r < p.rows ? __ldg(p.stats + r) : make_float2(0.f, 0.f);
          const float2 s1v = r + 8 < p.rows ? __ldg(p.stats + r + 8) : make_float2(0.f, 0.f);
          const uint32_t sw = (uint32_t)(rl & 7) << 3;
          const float* ac = acc + 64 * h;
#pragma unroll
          for (int j = 0; j < H / 8; ++j) {
            const int c = 8 * j + 2 * (l % 4);
            const float2 ca = __ldg(reinterpret_cast<const float2*>(p.colsum + na + c));
            const float2 cb = __ldg(reinterpret_cast<const float2*>(p.colsum + nb + c));
            const float2 ba = __ldg(reinterpret_cast<const float2*>(p.bias + na + c));
            const float2 bb = __ldg(reinterpret_cast<const float2*>(p.bias + nb + c));
            float hv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 st = e < 2 ? s0v : s1v;
              const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
              const float ya = fmaf(st.y, ac[4 * j + e] - st.x * csa, bia), yb = fmaf(st.y, ac[4 * (j + H / 8) + e] - st.x * csb, bib);
              hv[e] = ya * sigm(ya) * yb;
            }
            __nv_bfloat16* box = outs + (c / 64 + h) * 64 * 64;      // (one of the two loops has a single turn)
            *reinterpret_cast<uint32_t*>(box + rl * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[0], hv[1]);
            *reinterpret_cast<uint32_t*>(box + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[2], hv[3]);
          }
        }
#endif
        } else if constexpr (LF_GLU90_RES8_FAST && FORM == RES8OUT8) {
          uint8_t* box = reinterpret_cast<uint8_t*>(outs);
          const int q = l & 3, src0 = (l & ~3) | ((q & 1) << 1), mtx = l >> 3;
          const uint32_t permSel = (q & 2) ? 0x7632u : 0x5410u;
          const uint32_t srow = (uint32_t)(16 * w + (l & 7) + 8 * (mtx & 1));
#pragma unroll
          for (int g2 = 0; g2 < H / 32; ++g2) {
            uint32_t r[4];
#pragma unroll
            for (int p2 = 0; p2 < 2; ++p2) {
              const int j0 = 4 * g2 + 2 * p2, j1 = j0 + 1;
              auto packPair = [&](int j, uint32_t& eA, uint32_t& eB) {
                float hv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                  const float ya = acc[4 * j + e] * p.inv1, yb = acc[4 * (j + H / 8) + e] * p.inv1;
                  hv[e] = ya * sigm(ya) * yb;
                }
                eA = pack_e4x2(hv[0] * p.hsc, hv[1] * p.hsc);
                eB = pack_e4x2(hv[2] * p.hsc, hv[3] * p.hsc);
              };
              uint32_t a0, b0, a1, b1;
              packPair(j0, a0, b0);
              packPair(j1, a1, b1);
              const uint32_t pA = a0 | (a1 << 16), pB = b0 | (b1 << 16);
              r[2 * p2]     = __byte_perm(__shfl_sync(0xffffffffu, pA, src0), __shfl_sync(0xffffffffu, pA, src0 | 1), permSel);
              r[2 * p2 + 1] = __byte_perm(__shfl_sync(0xffffffffu, pB, src0), __shfl_sync(0xffffffffu, pB, src0 | 1), permSel);
            }
            const uint32_t gran = (uint32_t)(2 * g2 + (mtx >> 1));
            const uint32_t at = su32(box + srow * 128u + ((gran ^ (srow & 7u)) << 4));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(at), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
          }
        } else {
          const int rl = w * 16 + l / 4;
#pragma unroll
          for (int j = 0; j < H / 8; ++j) {
            const int c = 8 * j + 2 * (l & 3);
            float hv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float ya = acc[4 * j + e] * p.inv1, yb = acc[4 * (j + H / 8) + e] * p.inv1;
              hv[e] = ya * sigm(ya) * yb;
            }
            if constexpr (FORM == RES8OUT8) {
              const uint32_t sw = (uint32_t)(rl & 7) << 4;
              uint8_t* box = reinterpret_cast<uint8_t*>(outs);
              *reinterpret_cast<uint16_t*>(box + rl * 128 + ((uint32_t)c ^ sw)) = (uint16_t)pack_e4x2(hv[0] * p.hsc, hv[1] * p.hsc);
              *reinterpret_cast<uint16_t*>(box + (rl + 8) * 128 + ((uint32_t)c ^ sw)) = (uint16_t)pack_e4x2(hv[2] * p.hsc, hv[3] * p.hsc);
            } else {
              const uint32_t sw = (uint32_t)(rl & 7) << 3;
              __nv_bfloat16* box = outs + (c / 64) * 64 * 64;
              *reinterpret_cast<uint32_t*>(box + rl * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[0], hv[1]);
              *reinterpret_cast<uint32_t*>(box + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw)) = pack_bf16(hv[2], hv[3]);
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (t == 0) {
          tma_store3(&p.tm_o, outs, hcol, row);
          if (FORM != RES8OUT8) tma_store3(&p.tm_o, outs + 64 * 64, hcol + (N == 256 ? 64 : 0), row + (N == 256 ? 0 : 64));
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    }
    ++seg;
    // (the held weights are written again only once every product that reads them is done)
    if (lo < hi) asm volatile("barrier.cta.sync 0;\n" ::: "memory");
  }
  if (wg && t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#if LF_GLU90_RES_HACC
// The main translation unit and this one can have different architecture lists.
#if LF_GLU90
static __global__ void __launch_bounds__(32) resHaccProbeK() {}
#else
static __global__ void resHaccProbeK() {}
#endif
#endif
// The streamed path covers shapes too small to give every column group a block.
template <int C, int FORM>
inline bool launchRes(ParamsR a, int sms, cudaStream_t stream) {
  using L = ResLay<C, FORM>;
  if (a.I <= 0 || a.I % (L::N / 2) != 0 || sms <= 0) return false;
  a.groups = 2 * a.I / L::N; a.tiles_m = (int)((a.rows + L::M - 1) / L::M);
  a.q = sms / a.groups;
  if (!a.q || a.tiles_m < 4 * a.q) return false;
  a.left = sms - a.q * a.groups;
  a.R1 = a.left ? (int)((long long)a.tiles_m * (a.q * a.groups) / sms) : a.tiles_m;
  a.R1 = std::min(a.tiles_m, (a.R1 + a.q - 1) / a.q * a.q);
  if (a.R1 == a.tiles_m) a.left = 0;
#if LF_GLU90_RES_HACC
  if constexpr (FORM == RES16H) {
    static LF_TLS int prepared = -1;
    if (prepared < 0) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(stream, &cap));
      if (cap != cudaStreamCaptureStatusNone) return false;
      cudaFuncAttributes probe{};
      int blocks = 0;
      auto kernel = glu90ResK<C, FORM>;
      const bool ready = cudaFuncGetAttributes(&probe, resHaccProbeK) == cudaSuccess &&
          probe.maxThreadsPerBlock == 32 &&
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, NTHR, L::BYTES) == cudaSuccess;
      if (!ready) (void)cudaGetLastError();
      prepared = ready && blocks > 0;
    }
    if (!prepared) return false;
  } else
#endif
  {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90ResK<C, FORM>), (size_t)L::BYTES, "glu90::glu90ResK"); attr = true; }
  }
  glu90ResK<C, FORM><<<(unsigned)(a.q * a.groups + a.left), NTHR, L::BYTES, stream>>>(a);
  return true;
}
template <int FORM>
inline bool launchRes384(int C, const ParamsR& a, int sms, cudaStream_t stream) {
  if (C == 384) return launchRes<384, FORM>(a, sms, stream);
  return false;
}
template <int FORM>
inline bool launchResWide(int C, const ParamsR& a, int sms, cudaStream_t stream) {
  if (C == 192) return launchRes<192, FORM>(a, sms, stream);
  if (C == 256) return launchRes<256, FORM>(a, sms, stream);
  if (C == 320) return launchRes<320, FORM>(a, sms, stream);
  if (C == 448) return launchRes<448, FORM>(a, sms, stream);
  if (C == 512) return launchRes<512, FORM>(a, sms, stream);
  return false;
}
template <int FORM>
inline bool launchResAny(int C, const ParamsR& a, int sms, cudaStream_t stream) {
  if (C == 384) return launchRes384<FORM>(C, a, sms, stream);
  return launchResWide<FORM>(C, a, sms, stream);
}
}  // namespace glu90

// touttin90h.cuh - toutgTin90K8 with FP16 SUMS (Hopper, 8-bit, --approx): the 128-channel triangle's output and the next triangle's input
// planes in one kernel, every product m64n128k32.f16.e4m3.e4m3. From opus-55-opt-h100 (its toutgTin90K8H); tout90_tu.cu's, after tout90.cuh.
//
// Against toutgTin90K8 (f32 sums): f16 sums take half the registers, so the incoming weight goes through in four 128-column products
// where that kernel makes eight of 64, and three warpgroups fit an SM where it has two, each with its own 40 KB of pair, product and planes.
// The updated pair row stays in registers for the next triangle's norm.
// The operands are at scale 1: a normed row's |v| is at most sqrt(128) and a weight column's |w| at most sqrt(128) x 448, so no partial
// sum passes 57,344 (65,504 is f16's last).
#pragma once
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t e8x2t(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ void e8Frag(uint32_t (&a8)[4][4], const uint32_t (&a)[8][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a8[j][0] = a[2 * j][0] | (a[2 * j][2] << 16); a8[j][1] = a[2 * j][1] | (a[2 * j][3] << 16);
    a8[j][2] = a[2 * j + 1][0] | (a[2 * j + 1][2] << 16); a8[j][3] = a[2 * j + 1][1] | (a[2 * j + 1][3] << 16);
  }
}
template <int N4>
__device__ __forceinline__ void loadProdE8Sw64(uint32_t (&raw8)[N4][4], uint32_t uProd, int wiw, int lane) {
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t m0 = (lane >= 16) ? 0x7531u : 0x6420u;
  const uint32_t m1 = (lane >= 16) ? 0x6420u : 0x7531u;
#pragma unroll
  for (int k32 = 0; k32 < 4; ++k32) {
    const uint32_t ch = 32u * k32 + 8u * m + r8;
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(uProd + 64u * ch + 16u * ((uint32_t)wiw ^ ((ch >> 1) & 3u))) : "memory");
    raw8[k32][0] = __byte_perm(r0, r1, m0);
    raw8[k32][1] = __byte_perm(r0, r1, m1);
    raw8[k32][2] = __byte_perm(r2, r3, m0);
    raw8[k32][3] = __byte_perm(r2, r3, m1);
  }
}
__device__ __forceinline__ float2 e4x2ToF2(uint16_t e2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
template <int NF, int NR>
__device__ __forceinline__ void lnProdE8ToFa8(uint32_t (&fa8)[NF][4], uint32_t (&raw8)[NR][4], float epsScaled, int g, int q) {
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a0 = e4x2ToF2((uint16_t)(raw8[j][0] & 0xffffu)), a1 = e4x2ToF2((uint16_t)(raw8[j][0] >> 16));
    const float2 a2 = e4x2ToF2((uint16_t)(raw8[j][2] & 0xffffu)), a3 = e4x2ToF2((uint16_t)(raw8[j][2] >> 16));
    const float2 b0 = e4x2ToF2((uint16_t)(raw8[j][1] & 0xffffu)), b1 = e4x2ToF2((uint16_t)(raw8[j][1] >> 16));
    const float2 b2 = e4x2ToF2((uint16_t)(raw8[j][3] & 0xffffu)), b3 = e4x2ToF2((uint16_t)(raw8[j][3] >> 16));
    sa += ((a0.x + a0.y) + (a1.x + a1.y)) + ((a2.x + a2.y) + (a3.x + a3.y));
    va = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, fmaf(a1.y, a1.y,
         fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a3.x, a3.x, fmaf(a3.y, a3.y, va))))))));
    sb += ((b0.x + b0.y) + (b1.x + b1.y)) + ((b2.x + b2.y) + (b3.x + b3.y));
    vb = fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, fmaf(b1.y, b1.y,
         fmaf(b2.x, b2.x, fmaf(b2.y, b2.y, fmaf(b3.x, b3.x, fmaf(b3.y, b3.y, vb))))))));
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float mA = sa * (1.f / 128.f), mB = sb * (1.f / 128.f);
  const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / 128.f)), 0.f) + epsScaled);
  const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / 128.f)), 0.f) + epsScaled);
  const float mArA = -mA * rA, mBrB = -mB * rB;
  auto norm4 = [](uint32_t u, float r, float mr) -> uint32_t {
    const float2 f0 = e4x2ToF2((uint16_t)(u & 0xffffu));
    const float2 f1 = e4x2ToF2((uint16_t)(u >> 16));
    return e8x2t(fmaf(f0.x, r, mr), fmaf(f0.y, r, mr)) | (e8x2t(fmaf(f1.x, r, mr), fmaf(f1.y, r, mr)) << 16);
  };
  uint32_t q8[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q8[j][0] = norm4(raw8[j][0], rA, mArA);
    q8[j][1] = norm4(raw8[j][1], rB, mBrB);
    q8[j][2] = norm4(raw8[j][2], rA, mArA);
    q8[j][3] = norm4(raw8[j][3], rB, mBrB);
  }
  const int src0 = (((g >> 1) + ((g & 1) << 2)) << 2) | q;
  const int src1 = src0 ^ 16;
  const bool isOdd = (g & 1) != 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v0A = __shfl_sync(~0u, q8[j][0], src0), v0B = __shfl_sync(~0u, q8[j][1], src1);
    const uint32_t v1A = __shfl_sync(~0u, q8[j][2], src0), v1B = __shfl_sync(~0u, q8[j][3], src1);
    fa8[j][0] = isOdd ? v0B : v0A;
    fa8[j][1] = isOdd ? v0A : v0B;
    fa8[j][2] = isOdd ? v1B : v1A;
    fa8[j][3] = isOdd ? v1A : v1B;
  }
}
template <int OFF, int SD>
__device__ __forceinline__ void tgMmaE8_128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
__device__ __forceinline__ void tgChainE8_128h(uint32_t (&acc)[32], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaE8_128h<0, 0>(acc, a8[0], lo, hi);  tgMmaE8_128h<32, 1>(acc, a8[1], lo, hi);
  tgMmaE8_128h<64, 1>(acc, a8[2], lo, hi); tgMmaE8_128h<96, 1>(acc, a8[3], lo, hi);
}
__device__ __forceinline__ void tgFenceR32(uint32_t (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int G>
__device__ __forceinline__ void tt8Prod128E8(uint32_t (&acc)[32], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  tgMmaE8_128h<G * 16384, 0>(acc, a8[0], lo, hi);      tgMmaE8_128h<G * 16384 + 32, 1>(acc, a8[1], lo, hi);
  tgMmaE8_128h<G * 16384 + 64, 1>(acc, a8[2], lo, hi); tgMmaE8_128h<G * 16384 + 96, 1>(acc, a8[3], lo, hi);
}
#endif

// PROD_MODE: the product bf16 (0), bf16 and its peak kept for the next call (1), e4m3 at *scalePtr (2)
// (aozalevsky's #776 for WARP's kernel: a byte product fills half of its buffer, so A and B get an output buffer each and need no wait
// between them, and the next tile's pair is asked for while the products run; --define=LF_TT8H_DBL_OUT=1. Off: the kernel is 2.5% slower at
// 600 tokens, 1.2 and 1.5% faster at 1,000 and 1,400, and a fold's time does not move)
#ifndef LF_TT8H_DBL_OUT
#define LF_TT8H_DBL_OUT 0
#endif
// GENIE #2197, after WARP C405. On the e4m3 product path only, two
// warpgroups each prefetch the next pair while using the current one.
// Double-buffering the outputs (#776) remains independently selectable.
#ifndef LF_TT8H_DZ
#define LF_TT8H_DZ 1
inline constexpr bool tt8hDzAuto = true;
#else
inline constexpr bool tt8hDzAuto = false;
#endif
#if LF_TT8H_DZ != 0 && LF_TT8H_DZ != 1
#error "LF_TT8H_DZ must be 0 or 1"
#endif
#if LF_TT8H_DZ
template <int PROD_MODE, bool DZ = false>
#else
template <int PROD_MODE>
#endif
__global__ void __launch_bounds__(LayTT8H::NTHR, 1) toutgTin90K8H(const __grid_constant__ ParamsTT8H p) {
#if LF_GIN90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace tr90;
#if !LF_TT8H_DZ
  constexpr bool DZ = false;
#endif
  static_assert(!DZ || PROD_MODE == 2, "double buffering requires e4m3 products");
  using LY = LayTT8HImpl<DZ>;
  constexpr int R = LY::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo  = smem + LY::WO_O;
  uint8_t* sWg  = smem + LY::WG_O;
  uint8_t* sWin = smem + LY::WIN_O;
  uint32_t* sObH = reinterpret_cast<uint32_t*>(smem + LY::F_O);
  uint32_t* sGbH = sObH + 64;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* fullProd = fullP + (DZ ? 2 * R : R);
  uint64_t* wBarOG   = fullProd + R;
  uint64_t* wBarIn   = wBarOG + 1;

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < 64) {
    sObH[tid] = packH(p.ob[2 * tid], p.ob[2 * tid + 1]);
    sGbH[tid] = packH(0.5f * p.gb[2 * tid], 0.5f * p.gb[2 * tid + 1]);
  }
  const uint32_t e8kgH = packH(p.e8hg, p.e8hg);
  const uint32_t e8ioH = packH(p.e8io, p.e8io);
  if (tid == 0) {
    for (const CUtensorMap* m : { &p.mprod, &p.mp, &p.mwo, &p.mwg, &p.mwin, &p.ma, &p.mb }) asm volatile("prefetch.tensormap [%0];\n" :: "l"(m));
    for (int s = 0; s < R; ++s) { barInit(fullP + s, 1); barInit(fullProd + s, 1); }
    if constexpr (DZ) for (int s = R; s < 2 * R; ++s) barInit(fullP + s, 1);
    barInit(wBarOG, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarOG, 32768);
    tma3(su(sWo), &p.mwo, wBarOG, 0, 0);
    tma3(su(sWg), &p.mwg, wBarOG, 0, 0);
    barExpect(wBarIn, 65536);
    tma3(su(sWin), &p.mwin, wBarIn, 0, 0);
    tma3(su(sWin) + 32768, &p.mwin, wBarIn, 0, 256);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* wgBase = smem + wg * LY::WG_SZ;
  uint8_t* sP    = wgBase;
  uint8_t* sProd = wgBase + 16384;
  uint8_t* sOut  = wgBase + 32768;
  constexpr bool DBL_OUT = LF_TT8H_DBL_OUT && PROD_MODE == 2;
  const uint32_t uP = su(sP), uProd = su(sProd), uOut = su(sOut), uOut0 = DBL_OUT ? uProd + 8192u : uOut;

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto pairBar = [&](int k) { return fullP + (DZ ? 2 * wg + (k & 1) : wg); };
  auto pairSlot = [&](int k) { return uP + (DZ ? (uint32_t)(k & 1) * LY::P1_O : 0u); };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(pairBar(k), 16384);
    load3(pairSlot(k),        &p.mp, pairBar(k), 0,  i, j0);
    load3(pairSlot(k) + 8192, &p.mp, pairBar(k), 64, i, j0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    barExpect(fullProd + wg, PROD_MODE == 2 ? 8192 : 16384);
    load3(uProd, &p.mprod, fullProd + wg, j0, i, 0);
  };
  uint32_t prodPeak = 0u;
  const float prodSc = PROD_MODE == 2 ? __ldg(p.scalePtr) : 1.f, epsScaled = 1e-5f * prodSc * prodSc;

  if (issuer && nIter > 0) { issueP(0); issueProd(0); }
  if constexpr (DZ) { if (issuer && nIter > 1) issueP(1); }

  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwin = desc(su(sWin));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo = (uint32_t)dwin, winhi = (uint32_t)(dwin >> 32);

  for (int k = 0; k < nIter; ++k) {
    const uint32_t uPk = pairSlot(k);
    if constexpr (DZ) {
      // The previous tile committed its pair store before its two output
      // groups. Wait for the pair read before reusing that slot for k+1.
      if (issuer && k >= 1 && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
        issueP(k + 1);
      }
    }
    const int t = first + k * stride;
    const int i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    float saY = 0.f, sbY = 0.f, vaY = 0.f, vbY = 0.f;
    uint32_t accAH[32], fy[KS][4];
    {
      // 1) LN_in(pair) from sP -> af8, then full 128-col Wg (m64n128k32.f16)
      barWait(pairBar(k), DZ ? ((k >> 1) & 1) : (k & 1));
      uint32_t af8[4][4];
      {
        uint32_t af[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
        const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(af[ks][0]),"=r"(af[ks][1]),"=r"(af[ks][2]),"=r"(af[ks][3])
                       : "r"(uPk + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
          const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = e8x2t(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = e8x2t(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = e8x2t(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = e8x2t(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
        e8Frag(af8, af);
      }
      if (k == 0) barWait(wBarOG, 0);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      wgFence();
      tgChainE8_128h(accAH, af8, wglo, wghi);
      wgCommit();

      // 2) While full Wg runs, wait sProd, load & LN_c(prod_T) -> fa8, and prefetch sProd(k+1)
      barWait(fullProd + wg, k & 1);
      uint32_t fa8[4][4];
      if constexpr (PROD_MODE == 2) {
        uint32_t raw8[4][4];
        loadProdE8Sw64(raw8, uProd, wiw, lane);
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        lnProdE8ToFa8(fa8, raw8, epsScaled, g, q);
      } else {
        uint32_t fa[KS][4];
        const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]),"=r"(fa[ks][1]),"=r"(fa[ks][2]),"=r"(fa[ks][3])
                       : "r"(uProd + ch * 128 + ((chunk ^ (ch & 7u)) << 4)) : "memory");
        }
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
        if constexpr (PROD_MODE == 1) updateProdPeak(prodPeak, fa);
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
          const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = e8x2t(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = e8x2t(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = e8x2t(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = e8x2t(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        }
        e8Frag(fa8, fa);
      }

      // 3) Wait Wg -> g16[32], launch full 128-col Wo overlapped with f16x2 sigmoid
      wgWait0(); tgFenceR32(accAH);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(af8[jj]);
      uint32_t g16[32];
#pragma unroll
      for (int gi = 0; gi < 32; ++gi) g16[gi] = accAH[gi];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
      wgFence();
      tgChainE8_128h(accAH, fa8, wolo, wohi);
      wgCommit();
#pragma unroll
      for (int gi = 0; gi < 32; ++gi) {
        uint32_t h, tv;
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(e8kgH), "r"(sGbH[4 * (gi >> 1) + q]));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tv), "r"(0x38003800u));
      }
      wgWait0(); tgFenceR32(accAH);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);

      // 4) Residual into sP AND keep rounded bf16 pair_new directly in fy[KS][4] (zero SMEM reload in Step 5!)
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
        const uint32_t addr = uPk + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
        uint32_t x[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x[0]),"=r"(x[1]),"=r"(x[2]),"=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int nb = 2 * ks + h;
          const uint32_t bo = sObH[4 * nb + q];
          uint32_t u0, u1, d0, d1;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u0) : "r"(accAH[2 * nb]),     "r"(e8ioH), "r"(bo));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u1) : "r"(accAH[2 * nb + 1]), "r"(e8ioH), "r"(bo));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d0) : "r"(u0), "r"(g16[2 * nb]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d1) : "r"(u1), "r"(g16[2 * nb + 1]));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
          const uint32_t b0 = packB(f0.x, f0.y), b1 = packB(f1.x, f1.y);
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(fy[ks][2 * h])     : "r"(b0), "r"(x[2 * h]));
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(fy[ks][2 * h + 1]) : "r"(b1), "r"(x[2 * h + 1]));
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(addr), "r"(fy[ks][0]), "r"(fy[ks][1]), "r"(fy[ks][2]), "r"(fy[ks][3]) : "memory");
        const float a0 = bflo(fy[ks][0]), a1 = bfhi(fy[ks][0]), a2 = bflo(fy[ks][2]), a3 = bfhi(fy[ks][2]);
        const float b0 = bflo(fy[ks][1]), b1 = bfhi(fy[ks][1]), b2 = bflo(fy[ks][3]), b3 = bfhi(fy[ks][3]);
        saY += (a0 + a1) + (a2 + a3); vaY = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, vaY))));
        sbY += (b0 + b1) + (b2 + b3); vbY = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vbY))));
      }

      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if constexpr (DBL_OUT) {   // the last tile's A and B have left both buffers before this tile fills them
        if (issuer && k > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      barSync(1 + wg);
      if (issuer) {
        store3(&p.mp, uPk,        0,  i, j0);
        store3(&p.mp, uPk + 8192, 64, i, j0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }

    // 5) Finish incoming LN_in(pair_new) directly from in-register fy[KS][4] -> fa8
    uint32_t fa8[4][4];
    {
      saY += __shfl_xor_sync(~0u, saY, 1); saY += __shfl_xor_sync(~0u, saY, 2);
      sbY += __shfl_xor_sync(~0u, sbY, 1); sbY += __shfl_xor_sync(~0u, sbY, 2);
      vaY += __shfl_xor_sync(~0u, vaY, 1); vaY += __shfl_xor_sync(~0u, vaY, 2);
      vbY += __shfl_xor_sync(~0u, vbY, 1); vbY += __shfl_xor_sync(~0u, vbY, 2);
      const float meanA = saY * (1.f / tout90::C), meanB = sbY * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, vaY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vbY * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fy[ks][0] = e8x2t(fmaf(bflo(fy[ks][0]), rA, mArA), fmaf(bfhi(fy[ks][0]), rA, mArA));
        fy[ks][1] = e8x2t(fmaf(bflo(fy[ks][1]), rB, mBrB), fmaf(bfhi(fy[ks][1]), rB, mBrB));
        fy[ks][2] = e8x2t(fmaf(bflo(fy[ks][2]), rA, mArA), fmaf(bfhi(fy[ks][2]), rA, mArA));
        fy[ks][3] = e8x2t(fmaf(bflo(fy[ks][3]), rB, mBrB), fmaf(bfhi(fy[ks][3]), rB, mBrB));
      }
      e8Frag(fa8, fy);
    }

    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) { mA = (i < p.L && jA < p.L) ? 1.f : 0.f; mB = (i < p.L && jB < p.L) ? 1.f : 0.f; }
    else if (i < p.L) { if (jA < p.L) mA = p.mask[(size_t)jA * p.L + i]; if (jB < p.L) mB = p.mask[(size_t)jB * p.L + i]; }
    const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
    if (k == 0) barWait(wBarIn, 0);

    // 6) Incoming Win 4x m64n128k32.f16.e4m3.e4m3 ping-pong -> sOut (8 KB)
    auto planes64H = [&](auto pcTag, const uint32_t* hacc) {
      constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
      const uint32_t uOutBlk = blk == 0 ? uOut0 : uOut;
      if constexpr (!DBL_OUT && pc == 0) {
        if (k > 0) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          barSync(1 + wg);
        }
      } else if constexpr (!DBL_OUT && pc == 4) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      uint32_t wAB[4];
      auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
        uint32_t tv, r;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tv) : "r"(g2));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tv) : "r"(tv), "r"(hm));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(tv));
        uint16_t e;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
        return e;
      };
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint16_t eA = gateE8H(hacc[2 * m], hacc[2 * (m + 4)], hmA);
        const uint16_t eB = gateE8H(hacc[2 * m + 1], hacc[2 * (m + 4) + 1], hmB);
        wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
      }
      uint32_t pk[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) pk[m] = __byte_perm(wAB[m], wAB[m ^ 1], 0x7520u);
      const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
      const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ ((ch >> 1) & 3u)) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(uOutBlk + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      if constexpr (pc == 3 || pc == 7) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, uOutBlk,         j0, i, 64 * blk);
          store3(&p.mb, uOutBlk + 4096u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (!DBL_OUT && !DZ && pc == 3) {
            if (k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
      }
    };

    uint32_t accBH[32];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    wgFence(); tt8Prod128E8<0>(accAH, fa8, winlo, winhi); wgCommit();
    wgFence(); tt8Prod128E8<1>(accBH, fa8, winlo, winhi); wgCommit();
    if constexpr (DBL_OUT && !DZ) {
      if (issuer && k + 1 < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // this tile's pair has left its buffer
        issueP(k + 1);
      }
    }
    wgWait1(); tgFenceR32(accAH);
    planes64H(std::integral_constant<int, 0>{}, accAH);
    planes64H(std::integral_constant<int, 1>{}, accAH + 16);
    wgFence(); tt8Prod128E8<2>(accAH, fa8, winlo, winhi); wgCommit();
    wgWait1(); tgFenceR32(accBH);
    planes64H(std::integral_constant<int, 2>{}, accBH);
    planes64H(std::integral_constant<int, 3>{}, accBH + 16);
    wgFence(); tt8Prod128E8<3>(accBH, fa8, winlo, winhi); wgCommit();
    wgWait1(); tgFenceR32(accAH);
    planes64H(std::integral_constant<int, 4>{}, accAH);
    planes64H(std::integral_constant<int, 5>{}, accAH + 16);
    wgWait0(); tgFenceR32(accBH);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
    planes64H(std::integral_constant<int, 6>{}, accBH);
    planes64H(std::integral_constant<int, 7>{}, accBH + 16);
  }
  if constexpr (PROD_MODE == 1) { if (nIter > 0) commitProdPeak(p.scalePtr, prodPeak, lane); }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

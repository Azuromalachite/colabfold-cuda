// AF3-specific column attention + SwiGLU. Adapted from Opus 43b1c71b.
// One 16 KB TMA load per weight slot for either precision. The retained
// pair is always bf16.
// Included inside namespace gout90 after the generic transition kernel.
namespace ring {
inline LF_TLS bool enabled = false;

struct Params : ParamsTE {
  const float* scales = nullptr;
  unsigned long long *inputSat = nullptr, *hiddenSat = nullptr, *overflow = nullptr;
  uint64_t xProp = 0, pOutProp = 0;
  float pOutFrac = 1.f;
};

#if LF_GIN90
// Use packed FP16 accumulators for the FP8 widening projections only
// in approximate mode. Based on NEON and WARP's half W1 schedule.
template <int OFFB, int SD>
TR90_DEVI void mmaRS64packed(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
// Opus 6bae7e9b. Keep packed half pairs through the 128-channel
// widening chains. The down projection accumulates in float.
template <int OFFB, int SD>
TR90_DEVI void mmaRS64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %20, %22;\nmov.b64 db, {lb, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
  }
}
TR90_DEVI void chainRS64h(uint32_t (&acc)[16], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64h<0, 0>(acc, af[0], blo, bhi);       mmaRS64h<32, 1>(acc, af[1], blo, bhi);
  mmaRS64h<64, 1>(acc, af[2], blo, bhi);      mmaRS64h<96, 1>(acc, af[3], blo, bhi);
  mmaRS64h<8192, 1>(acc, af[4], blo, bhi);    mmaRS64h<8192 + 32, 1>(acc, af[5], blo, bhi);
  mmaRS64h<8192 + 64, 1>(acc, af[6], blo, bhi); mmaRS64h<8192 + 96, 1>(acc, af[7], blo, bhi);
}
TR90_DEVI void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

TR90_DEVI uint64_t goutL2Pol(uint64_t prop) {
  uint64_t pol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(pol) : "l"(prop));
  return pol;
}
TR90_DEVI uint64_t goutPairOutPol(uint64_t prop, float frac) {
  uint64_t pol = goutL2Pol(prop);
  if (frac > 0.f) asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(pol) : "f"(frac));
  return pol;
}
TR90_DEVI void tma3LoadHint(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
TR90_DEVI void tma3StoreHint(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
template <int OFF>
TR90_DEVI void downFirstE8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi, int j) {
  asm volatile(
    "{\n.reg .pred keep;\nsetp.ne.s32 keep, %71, 0;\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, keep, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "r"(j));
}
template <int OFF>
TR90_DEVI void mma64e8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mma64e8z(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
using tr90::mma128e8;
TR90_DEVI uint32_t e8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r; }
TR90_DEVI void ldTile128(uint32_t (&a0)[16], uint32_t (&a1)[16], uint32_t base, int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0[2 * k]), "=r"(a1[2 * k]), "=r"(a0[2 * k + 1]), "=r"(a1[2 * k + 1])
                 : "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)) : "memory");
  }
}
TR90_DEVI void stTile128(uint32_t base, const uint32_t (&a0)[16], const uint32_t (&a1)[16], int wiw, int lane) {
  const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
  const uint32_t rsw = row & 7u, hi16 = (uint32_t)(lane >> 4), rb = base + row * 128u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t ch = (uint32_t)(2 * (k & 3)) + hi16;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(rb + (uint32_t)(k >> 2) * 8192u + ((ch ^ rsw) << 4)),
                    "r"(a0[2 * k]), "r"(a1[2 * k]), "r"(a0[2 * k + 1]), "r"(a1[2 * k + 1]) : "memory");
  }
}
#endif
// Direct zero-sum shifted-LN (c = 0.25) pack for F16 SwiGLU ring: folds gmT/btT into W1 with zero extra allocation.
// Launch <<<1536, 128>>>: blocks 0..1023 fold W1 column n across k=0..127; blocks 1024..1535 copy W2 unchanged.
__global__ void packF16RingFoldK(const half* __restrict__ w1, const half* __restrict__ w2,
                                 const float* __restrict__ gmT, const float* __restrict__ btT, half* __restrict__ dst) {
  const int blk = (int)blockIdx.x, t = (int)threadIdx.x;
  if (blk < 1024) {
    const int n = blk, k = t;
    const float w = __half2float(w1[(size_t)k * 1024 + n]);
    const float a = gmT[k] * w;
    float sA = a, sB = btT[k] * w;
#pragma unroll
    for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
    __shared__ float pA[4], pB[4];
    if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
    __syncthreads();
    const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / 128.f);
    dst[(size_t)(3 * ((n >> 6) & 7) + (n >> 9)) * 8192 + (size_t)((k >> 6) * 64 + (n & 63)) * 64 + (k & 63)] = __float2half_rn(a + delta);
  } else {
    const int k = blk - 1024, r = t;
    dst[(size_t)(3 * (k >> 6) + 2) * 8192 + (size_t)64 * r + (k & 63)] = w2[(size_t)k * 128 + r];
  }
}

// Store the inverse hidden scale with the two per-matrix weight scales.
constexpr float HiddenScale = 1.f;  // Scale both the gated activation and the inverse down projection.
__global__ void scalesK(const half* w1, const half* w2, float* scales, float cap) {
  const int m = blockIdx.x;
  const half* w = m ? w2 : w1;
  float top = 0.f;
  for (int i = threadIdx.x; i < (m ? 512 : 1024) * 128; i += 256)
    top = fmaxf(top, fabsf(__half2float(w[i])));
  __shared__ float maxima[256];
  maxima[threadIdx.x] = top;
  for (int stride = 128; stride; stride >>= 1) {
    __syncthreads();
    if (threadIdx.x < stride) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
  }
  if (!threadIdx.x) {
    const float scale = maxima[0] > 0.f ? exp2f(floorf(log2f((m ? 400.f : cap) / maxima[0]))) : 1.f;
    scales[m] = scale;
    scales[m + 2] = 1.f / (m ? HiddenScale * scale : 8.f * scale);
  }
}

// One group of three tiles per 128 hidden channels. Each channel
// permutation matches the k positions in the register A fragment.
// Each W1 slot holds both projections for the same 64 channels,
// gate in the first 8 KiB and up in the second. W2 stays in K order.
__global__ void packRing8K(const half* w1, const half* w2, const float* scales, uint8_t* dst) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int slot = i >> 14, h = slot % 3, j = slot / 3, r = (i >> 7) & 127, k = i & 127;
  const int c = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const half v = h == 2 ? w2[(128 * j + c) * 128 + r] : w1[c * 1024 + (r >> 6) * 512 + 128 * j + 64 * h + (r & 63)];
  dst[i] = __nv_fp8_e4m3(__half2float(v) * scales[h == 2]).__x;
}

template <bool E8, bool EDGE, bool CHECK = false, int PACK = 4, bool HalfUp = false>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr int NHC = tr90::I / tr90::BH, PER = 3;
  constexpr bool FOLD = !E8;
  // Share the last tile across four 16-column or two 32-column rows.
  static_assert(PACK == 2 || PACK == 4);
  constexpr int WIDTH = 64 / PACK;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  if (tid < gout90::C) {
    sGmG[tid] = p.gmG[tid]; sBtG[tid] = p.btG[tid];
    if constexpr (E8) { sGmT[tid] = 8.f * p.gmT[tid]; sBtT[tid] = 8.f * p.btT[tid]; }
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
          bool isEdge = false;
          int ar = 0, b0 = 0;
          if constexpr (EDGE) {
            if (t >= p.body) { isEdge = true; ar = (t - p.body) * PACK; b0 = p.tilesRow * 64; }
            else { ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64; }
          } else {
            ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
          }
          if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < PACK; ++r) {
#pragma unroll
                for (int sl = 0; sl < 2; ++sl)
                  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                               :: "r"(dst + sl * 8192 + r * (8192 / PACK)), "l"(&p.mpEdge), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar + r), "r"(b0) : "memory");
              }
              continue;
            }
          }
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.a0 + ar), "r"(b0) : "memory");
        }
      }
    } else if (warp == 1) {
      if (lane == 0) {
      const uint64_t xPol = goutL2Pol(p.xProp);
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          if constexpr (EDGE) {
            if (t >= p.body) {
              const int ar = (t - p.body) * PACK, b0 = p.tilesRow * 64;
#pragma unroll
              for (int sl = 0; sl < 2; ++sl)
                tma3LoadHint(dst + sl * 8192, &p.mxEdge, xFull, 64 * sl, b0, ar, xPol);
              continue;
            }
          }
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          tma3LoadHint(dst, &p.mx, xFull, 0, ar * p.n + b0, 0, xPol);
          tma3LoadHint(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0, 0, xPol);
        }
      }
      }
    } else if (warp == 2 && lane == 0) {
      constexpr int NHW = E8 ? NHC / 2 : NHC;              // (E8: two hidden slices a step - 128 wide)
      const uint32_t total = (uint32_t)nIter * NHW * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        barExpect(wFull + s, 16384);
        const uint32_t dst = su(sW) + s * 16384;
        tma3(dst, &p.m1, wFull + s, 0, (int)(w % (NHW * PER)) * 128);
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  const uint64_t pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac);
  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    bool isEdge = false;
    int ar = 0, b0 = 0;
    if constexpr (EDGE) {
      if (tUse >= p.body) { isEdge = true; ar = (tUse - p.body) * PACK; b0 = p.tilesRow * 64; }
      else { ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64; }
    } else {
      ar = tUse / p.tilesRow; b0 = (tUse % p.tilesRow) * 64;
    }
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) -> gate = LN(pair) @ Wg
    uint32_t af[8][4];
    uint32_t x0[16], x1[16];
    uint32_t y0[16], y1[16];
    {
      // (one pass: the sums and the squares together, the normalise as two FMAs)
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
      ldTile128(x0, x1, su(sPw), wiw, lane);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]), b = bfhi(x0[nb]), c = bflo(x1[nb]), d = bfhi(x1[nb]);
        s0 += a + b; s1 += c + d;
        q0 = fmaf(a, a, q0); q0 = fmaf(b, b, q0); q1 = fmaf(c, c, q1); q1 = fmaf(d, d, q1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
      q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
      const float n0 = -m0 * i0, n1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf(fmaf(bflo(x0[nb]), i0, n0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, n0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, n1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, n1), gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    // (astra e32a628: the gathered tile read while the gate product runs, and released before the wait - the next tile's TMA
    // starts under the sigmoids)
    barWait(xFull, it & 1);
    uint32_t px[16], py[16];
    ldTile128(px, py, su(sXw), wiw, lane);
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Phase 1b: gate sX into af[8][4], release xEmpty immediately, mmaRS with Wout
    {
      // (the gate in f16x2: a * sigmoid(v) = h + h * tanh(v / 2), h = a / 2)
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
      uint32_t v0, v1;
        v0 = packH(0.5f * acc[4 * nb], 0.5f * acc[4 * nb + 1]);
          v1 = packH(0.5f * acc[4 * nb + 2], 0.5f * acc[4 * nb + 3]);
        uint32_t t0, t1;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(v0));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(v1));
        const __half2 hh = __float2half2_rn(0.5f);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&px[nb]), hh), h1 = __hmul2(*reinterpret_cast<const __half2*>(&py[nb]), hh);
        const __half2 g0 = __hfma2(h0, *reinterpret_cast<const __half2*>(&t0), h0), g1 = __hfma2(h1, *reinterpret_cast<const __half2*>(&t1), h1);
        af[nb >> 1][(nb & 1) * 2] = *reinterpret_cast<const uint32_t*>(&g0);
        af[nb >> 1][(nb & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&g1);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS0<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // Keep the BF16 residual in y0/y1 through the transition for both precisions.
    uint32_t af8[4][4] = {};
    {
      float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t v0 = packB(bflo(x0[nb]) + acc[4 * nb],     bfhi(x0[nb]) + acc[4 * nb + 1]);
        const uint32_t v1 = packB(bflo(x1[nb]) + acc[4 * nb + 2], bfhi(x1[nb]) + acc[4 * nb + 3]);
        y0[nb] = v0; y1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
        q0 = fmaf(bflo(v0), bflo(v0), q0); q0 = fmaf(bfhi(v0), bfhi(v0), q0);
        q1 = fmaf(bflo(v1), bflo(v1), q1); q1 = fmaf(bfhi(v1), bfhi(v1), q1);
      }

      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      {
        q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
        q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
        const float i0 = rsqrtf(fmaxf(fmaf(q0, 1.f / gout90::C, -m0 * m0), 0.f) + p.eps), i1 = rsqrtf(fmaxf(fmaf(q1, 1.f / gout90::C, -m1 * m1), 0.f) + p.eps);
        const float n0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), n1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          float a0, a1, c0, c1;
          if constexpr (FOLD) {
            a0 = fmaf(bflo(y0[nb]), i0, n0); a1 = fmaf(bfhi(y0[nb]), i0, n0);
            c0 = fmaf(bflo(y1[nb]), i1, n1); c1 = fmaf(bfhi(y1[nb]), i1, n1);
          } else {
            const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
            a0 = fmaf(fmaf(bflo(y0[nb]), i0, n0), gm.x, bt.x); a1 = fmaf(fmaf(bfhi(y0[nb]), i0, n0), gm.y, bt.y);
            c0 = fmaf(fmaf(bflo(y1[nb]), i1, n1), gm.x, bt.x); c1 = fmaf(fmaf(bfhi(y1[nb]), i1, n1), gm.y, bt.y);
          }
          if constexpr (E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            af8[st][2 * hh] |= e8x2(a0, a1) << sh;
            af8[st][2 * hh + 1] |= e8x2(c0, c1) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2] = packH(a0, a1);
            af[nb >> 1][(nb & 1) * 2 + 1] = packH(c0, c1);
          }
        }
      }
    }

    // ---- Phase 2: pairTransition off register A (af[8][4])
    uint32_t a[16];
    uint32_t b[16];
    fenceF(acc);
    if constexpr (!E8) {                // (E8 never reads af again: fenced here and after the transition it held 32 dead
#pragma unroll                          // registers live through it - ptxas C7512, the wgmma chains serialised)
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    if constexpr (E8) {
      // Rows belonging to each lane of the 64x128 WGMMA accumulator.
      // Ignore the TMA zero fill and the duplicate tile in an odd grid.
      auto audit = [&](unsigned long long* counter, const uint32_t (*frag)[4], int count) {
        unsigned int hits = 0, bytes = 0;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int row = rl + 8 * r;
          const bool live = valid && (isEdge ?
              (ar + row / WIDTH < p.n && b0 + row % WIDTH < p.n) : b0 + row < p.n);
          if (live) {
            for (int st = 0; st < count; ++st) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                uint32_t word = frag[st][2 * h + r];
#pragma unroll
                for (int k = 0; k < 4; ++k) hits += ((word >> (8*k)) & 127) == 126;
              }
            }
            bytes += 8 * count;
          }
        }
        for (int off = 16; off; off >>= 1) {
          hits += __shfl_down_sync(~0u, hits, off);
          bytes += __shfl_down_sync(~0u, bytes, off);
        }
        if (!lane) {
          if (hits) atomicAdd(counter, (unsigned long long)hits);
          atomicAdd(counter + 1, (unsigned long long)bytes);
        }
      };
      if constexpr (CHECK) audit(p.inputSat, af8, 4);
      const float inv1 = p.scales[2];
      const float hinv1 = 0.5f * inv1, hsi1 = (0.5f * HiddenScale) * inv1 * inv1;
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(af8[e]);
      uint32_t hf8[2][4];
      // Four hidden slices give fixed weight slots and barrier phases.
#pragma unroll 4
      for (int j = 0; j < NHC / 2; ++j, w += 3) {
        // Start the low half as soon as its W1 slot is ready. Accumulate
        // its W2 contribution while issuing W1 for the high half.
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        const uint64_t d1 = desc(sWu + s1 * 16384), d2 = desc(sWu + s2 * 16384), d3 = desc(sWu + s3 * 16384);
        const uint32_t lo1 = (uint32_t)d1, hi1 = (uint32_t)(d1 >> 32), lo2 = (uint32_t)d2, hi2 = (uint32_t)(d2 >> 32);
        const uint32_t lo3 = (uint32_t)d3, hi3 = (uint32_t)(d3 >> 32);
        // The two consumer warpgroups alternate issuing projection pairs.
        // Group zero opens the tile and group one closes it without signalling.
        auto projectHalf = [&](auto HF) {
          constexpr int H = decltype(HF)::value;
          if constexpr (H) barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
          const uint32_t lo = H ? lo2 : lo1, hi = H ? hi2 : hi1;
          if constexpr (HalfUp) {
            uint32_t a2[16], b2[16];
            if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
            wgFence();
            mmaRS64packed<0, 0>(a2, af8[0], lo, hi);
            mmaRS64packed<32, 1>(a2, af8[1], lo, hi);
            mmaRS64packed<64, 1>(a2, af8[2], lo, hi);
            mmaRS64packed<96, 1>(a2, af8[3], lo, hi);
            wgCommit();
            wgFence();
            mmaRS64packed<8192, 0>(b2, af8[0], lo, hi);
            mmaRS64packed<8224, 1>(b2, af8[1], lo, hi);
            mmaRS64packed<8256, 1>(b2, af8[2], lo, hi);
            mmaRS64packed<8288, 1>(b2, af8[3], lo, hi);
            wgCommit();
            if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
            wgWait1();
            fenceR16(a2);
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
            if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              unsigned h, t;
              const unsigned hv = packH(hinv1, hinv1);
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(a2[e]), "r"(hv));
              asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %1;" : "=r"(a2[e]) : "r"(h), "r"(t));
            }
            wgWait0();
            fenceR16(b2);
            if constexpr (CHECK) {
              unsigned bad = 0;
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                unsigned v = b2[k], u = a2[k];
                bad += ((v & 0x7c00u) == 0x7c00u) + ((v & 0x7c000000u) == 0x7c000000u);
                bad += ((u & 0x7c00u) == 0x7c00u) + ((u & 0x7c000000u) == 0x7c000000u);
              }
              if (bad) atomicAdd(p.overflow, (unsigned long long)bad);
              if (!lane) atomicAdd(p.overflow + 1, 2048ull);
            }
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (H ? s2 : s1));
            auto cvt = [&](int i) {
              const unsigned bv = packH(inv1, inv1);
              unsigned y, z;
              unsigned short r;
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(y) : "r"(b2[i]), "r"(bv));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(z) : "r"(a2[i]), "r"(y));
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(z));
              return unsigned(r);
            };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int i = (k / 2) * 4 + k % 2;
              hf8[k / 4][k % 4] = cvt(i) | (cvt(i + 2) << 16);
            }
          } else {
            float a2[32], b2[32];
            {
              if (cw || j || H) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
            }
            wgFence();
            mma64e8z<0>(a2, af8[0], lo, hi); mma64e8<32>(a2, af8[1], lo, hi); mma64e8<64>(a2, af8[2], lo, hi); mma64e8<96>(a2, af8[3], lo, hi);
            wgCommit();
            wgFence();
            mma64e8z<8192>(b2, af8[0], lo, hi); mma64e8<8224>(b2, af8[1], lo, hi); mma64e8<8256>(b2, af8[2], lo, hi); mma64e8<8288>(b2, af8[3], lo, hi);
            wgCommit();
            {
              if (!cw || j + 1 < NHC / 2 || H == 0) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
            }
            wgWait1();
            fenceF(a2);
            if (H == 1 || j > 0) { fenceR4(hf8[0]); fenceR4(hf8[1]); }
            if constexpr (H == 0) { __syncwarp(); if (lane == 0 && j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
#pragma unroll
            for (int e = 0; e < 32; ++e) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(a2[e] * hinv1)); a2[e] = a2[e] * fmaf(hsi1, th, hsi1); }
            wgWait0();
            fenceF(b2);
            __syncwarp(); if (lane == 0) barArrive(wEmpty + (H ? s2 : s1));
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
                hf8[sl][2 * hh] = e8x2(a2[4 * c0 + 0] * b2[4 * c0 + 0], a2[4 * c0 + 1] * b2[4 * c0 + 1]) |
                                          (e8x2(a2[4 * c1 + 0] * b2[4 * c1 + 0], a2[4 * c1 + 1] * b2[4 * c1 + 1]) << 16);
                hf8[sl][2 * hh + 1] = e8x2(a2[4 * c0 + 2] * b2[4 * c0 + 2], a2[4 * c0 + 3] * b2[4 * c0 + 3]) |
                                              (e8x2(a2[4 * c1 + 2] * b2[4 * c1 + 2], a2[4 * c1 + 3] * b2[4 * c1 + 3]) << 16);
              }
            }
          }
          if constexpr (CHECK) audit(p.hiddenSat, hf8, 2);
          fenceR4(hf8[0]); fenceR4(hf8[1]);
          if constexpr (H == 0) {
            barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
            wgFence();
            downFirstE8<0>(acc, hf8[0], lo3, hi3, j); mma128e8<32, 1>(acc, hf8[1], lo3, hi3);
            wgCommit();
          } else {
            wgFence();
            mma128e8<64, 1>(acc, hf8[0], lo3, hi3); mma128e8<96, 1>(acc, hf8[1], lo3, hi3);
            wgCommit();
          }
        };
        projectHalf(std::integral_constant<int, 0>{});
        projectHalf(std::integral_constant<int, 1>{});
      }
      wgWait0();
      fenceF(acc);
      fenceR4(hf8[0]); fenceR4(hf8[1]);
#pragma unroll
      for (int e = 0; e < 64; ++e) acc[e] *= p.scales[3];
    } else {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        {
          if (cw || j) asm volatile("barrier.cta.sync %0, 256;\n" :: "r"(3 + cw) : "memory");
        }
        wgFence();
        chainRS64h(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        {
          if (j > 0) {
            wgWait1();
            __syncwarp();
            if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
          }
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64h(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        {
          if (!cw || j + 1 < NHC) asm volatile("barrier.cta.arrive %0, 256;\n" :: "r"(4 - cw) : "memory");
        }
        wgWait1();
        fenceR16(a);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s1);
        uint32_t sh[16];
        {
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            uint32_t h, t;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(a[e]), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
          }
        }
        wgWait0();
        fenceR16(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
        {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(b[e2]));
            }
          }
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          downFirst<0>(acc, hf[0], lo, hi, j); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    wgWait0();
    fenceF(acc);
    if constexpr (!E8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
    {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        y0[nb] = packB(bflo(y0[nb]) + acc[4 * nb],     bfhi(y0[nb]) + acc[4 * nb + 1]);
        y1[nb] = packB(bflo(y1[nb]) + acc[4 * nb + 2], bfhi(y1[nb]) + acc[4 * nb + 3]);
      }
      stTile128(su(sPw), y0, y1, wiw, lane);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
      if constexpr (EDGE) {
        if (isEdge) {
#pragma unroll
          for (int r = 0; r < PACK; ++r) {
#pragma unroll
            for (int sl = 0; sl < 2; ++sl)
              tma3StoreHint(&p.mpEdge, su(sPw) + sl * 8192 + r * (8192 / PACK), 64 * sl, p.a0 + ar + r, b0, pOutPol);
          }
        } else {
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.a0 + ar, b0, pOutPol);
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3StoreHint(&p.mp, su(sPw) + sl * 8192, 64 * sl, p.a0 + ar, b0, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline unsigned long long* counter(const char* site) {
  auto& ptr = ef2sat::e8SatSites()[site];
  if (!ptr) {
    CK(cudaMalloc(&ptr, 16));
    CK(cudaMemsetAsync(ptr, 0, 16, STREAM));
  }
  return ptr;
}

template <bool E8, bool Edge, bool Check = false, int Pack = 4, bool HalfUp = false>
inline void launch(Params& p, int sms) {
  static LF_TLS bool attr = false;
  auto k = goutTrans90K<E8, Edge, Check, Pack, HalfUp>;
  if (!attr) {
    smemAttrNamed(k, (size_t)LayT::SMEM, "gout90::ring::goutTrans90K");
    attr = true;
  }
  k<<<std::min(sms, p.pairs), LayT::NTHR, LayT::SMEM, STREAM>>>(p);
}

inline bool run(const ParamsT& maps, int n, int sms, const FuseTrans& ft, const fl90::GateOut& go,
                float* pair, const half* gathered) {
  const bool e8 = fp8TriHopper();
  const bool edge = n % 64 && n % 64 <= 32;
  const uint32_t pack = n % 64 <= 16 ? 4 : 2;
  // Use smaller W1 scales to leave room for the packed accumulators.
  // W2 still accumulates in float with the original scale.
  static const bool allowHalf = !getenv("AF3_DISABLE_RING_HALF_UP");
  const bool halfUp = e8 && fl90::approx && sms == 114 && allowHalf;
  const float cap = halfUp ? 25.f : 400.f;
  using Key = std::tuple<const half*, const half*, const float*, const float*, bool, bool>;
  static LF_TLS std::map<Key, uint8_t*> weights;
  static LF_TLS bool hook = false;
  if (!hook) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : weights) CK(cudaFreeAsync(kv.second, STREAM));
      weights.clear();
    });
    hook = true;
  }
  auto& w = weights[{ft.W1, ft.W2, ft.gmT, ft.btT, e8, halfUp}];
  const int slots = e8 ? 12 : 24;
  if (!w) {
    // Prepack only immutable weights on the eager pass.
    if (capturingNow()) return false;
    CK(cudaMalloc(&w, slots * 16384 + (e8 ? 16 : 0)));
    if (e8) {
      auto* scales = reinterpret_cast<float*>(w + slots * 16384);
      scalesK<<<2, 256, 0, STREAM>>>(ft.W1, ft.W2, scales, cap);
      packRing8K<<<768, 256, 0, STREAM>>>(ft.W1, ft.W2, scales, w);
    } else {
      packF16RingFoldK<<<1536, 128, 0, STREAM>>>(ft.W1, ft.W2, ft.gmT, ft.btT, reinterpret_cast<half*>(w));
    }
  }
  Params p{};
  static_cast<ParamsT&>(p) = maps;
  p.gmG = go.gamma; p.btG = go.beta; p.gmT = ft.gmT; p.btT = ft.btT;
  p.n = n; p.tilesRow = edge ? n / 64 : (n + 63) / 64;
  p.body = p.tilesRow * n;
  p.tiles = p.body + (edge ? (n + pack - 1) / pack : 0);
  p.pairs = (p.tiles + 1) / 2; p.eps = 1e-5f;
  p.xProp = static_cast<uint64_t>(cuda::access_property{cuda::access_property::streaming{}});
  p.pOutProp = static_cast<uint64_t>(cuda::access_property{});
  if (edge) {
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { C, (uint64_t)n, (uint64_t)n },
                          { C * 2, (uint64_t)n * C * 2 }, { 64, 64 / pack, pack }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { C, (uint64_t)n, (uint64_t)n },
                          { C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 / pack }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const uint32_t width = e8 ? 128 : 64;
  p.m1 = tc5a::map3(e8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w,
                    {width, (uint64_t)slots * 128, 1}, {128, (uint64_t)slots * 16384},
                    {width, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e8) {
    if (edge && pack == 2) launch<false, true, false, 2>(p, sms);
    else if (edge) launch<false, true>(p, sms);
    else launch<false, false>(p, sms);
  } else {
    p.scales = reinterpret_cast<const float*>(w + slots * 16384);
    auto project = [&](auto mode) {
      constexpr bool packed = decltype(mode)::value;
      if (ef2sat::e8SatOn()) {
        p.inputSat = counter("goutTrans.ln");
        p.hiddenSat = counter("goutTrans.hidden");
        if (packed) p.overflow = counter("goutTrans.upNonfinite");
        if (edge && pack == 2) launch<true, true, true, 2, packed>(p, sms);
        else if (edge) launch<true, true, true, 4, packed>(p, sms);
        else launch<true, false, true, 4, packed>(p, sms);
      } else if (edge && pack == 2) launch<true, true, false, 2, packed>(p, sms);
      else if (edge) launch<true, true, false, 4, packed>(p, sms);
      else launch<true, false, false, 4, packed>(p, sms);
    };
    if (halfUp) project(std::true_type{});
    else project(std::false_type{});
  }
  return true;
}
}  // namespace ring

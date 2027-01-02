// mx8grid12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) L2-chunked 2-pass MXFP8 wide gridIn + trOutChunk gridOut
// plus single-pass 1P256 / 1PWide. 1PBig lives in mx8grid12_1pbig_tu.cu; MPFA lives in mx8grid12_mpfa_tu.cu.
#include "mx8grid12_dev.cuh"
#if LF_MXFP8_GRID_SM12
namespace mx8g12 {
#if MX8G12_DEV
static __global__ void __launch_bounds__(32) mx8g12ProbeK() {}
#else
static __global__ void mx8g12ProbeK() {}
#endif

// One-time weight packer: row-major half W[K, N] -> w8[NT*128, K] + sfW[NT, K/64, 128] uint16.
// KITE law: elementwise !isfinite checked across all 32 inputs independent of fmaxf. Zero stack/spills.
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
template <bool VG_ONLY>
#endif
static __global__ void __launch_bounds__(256)
packRowMajorMx8K(const half* __restrict__ W, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
                 int K, int N, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  const int NT = (N + 127) >> 7;
  const int NK64 = K >> 6;
  const int nRows = NT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  const int t = rowTot >> 7, cl = rowTot & 127;
  uint8_t* dst = w8 + (size_t)rowTot * (size_t)K + kb * 64;
  const size_t sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;

  if (rowTot >= N) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  int srcStride = N;
  const int srcCol = rowTot;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if constexpr (VG_ONLY) srcStride = 1024;
#endif
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    if (bad) {
      if (ovf) atomicExch(ovf, 1u);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
        dst[sub * 32 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      sfPair |= (uint16_t)(0xFFu << (8 * sub));
    } else {
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)srcStride + srcCol]);
        dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
      }
      sfPair |= (uint16_t)(code << (8 * sub));
    }
  }
  sfW[sfIdx] = sfPair;
#else
  (void)W; (void)w8; (void)sfW; (void)K; (void)N; (void)ovf;
#endif
}

// Pass 1A: Contiguous 16-bit (half or P16) [prs, K] -> L2-hot MXFP8 x8[cntPad, K] + sfX[K/64, cntPad].
// Hoists all NK64 streaming loads BEFORE shuffle/quantize loop for full 8x MLP.
template <int K, class T16>
static __global__ void __launch_bounds__(256, 4)
quant16RowsMx8K(const T16* __restrict__ src, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(src + (qBase + (size_t)loc) * (size_t)K);
  uint32_t raw[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) raw[kb] = ldCsU32(xp + kb * 32 + lane);

  uint8_t* dstRow = x8 + (size_t)loc * (size_t)K;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    float2 f;
    if constexpr (std::is_same_v<T16, half>) {
      f = __half22float2(*reinterpret_cast<const __half2*>(&raw[kb]));
    } else {
      f = p2f(*reinterpret_cast<const P162*>(&raw[kb]));
    }
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    float m = fmaxf(fabsf(f.x), fabsf(f.y));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(f.x * invS, f.y * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + kb * 64 + lane * 2) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)src; (void)x8; (void)sfX; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 1B: Fused P16 pair -> 2-pass FP32 LayerNorm -> KITE pre-fmaxf !isfinite -> L2-hot MXFP8 x8[cntPad, C] + sfX.
// TR=false: srcRow = r0 * n + (qBase + loc)
// TR=true:  idx = qBase + loc, rl = idx / n, j = idx % n, srcRow = j * n + (r0 + rl)
template <int C, bool TR>
static __global__ void __launch_bounds__(256, 4)
lnQuantPairGridInK(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                   const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   int n, size_t r0, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t idx = qBase + (size_t)loc;
  size_t srcRow;
  if constexpr (!TR) {
    srcRow = r0 * (size_t)n + idx;
  } else {
    const unsigned u = (unsigned)idx, nu = (unsigned)n;
    const unsigned rl = u / nu, j = u - rl * nu;
    srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
  }
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
  float v0[NK64], v1[NK64], sum = 0.f;
  bool badWarp = false;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
    const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
    badWarp |= !(isfinite(f.x) && isfinite(f.y));
    v0[kb] = f.x; v1[kb] = f.y;
    sum += f.x + f.y;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
    v0[kb] = d0; v1[kb] = d1;
    var = fmaf(d0, d0, var);
    var = fmaf(d1, d1, var);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  badWarp |= !(isfinite(mean) && isfinite(var));
  const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);
  constexpr bool RECOMP_DST = !TR && (C == 512);
  uint8_t* dstRow = RECOMP_DST ? nullptr : (x8 + (size_t)loc * (size_t)C);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    badWarp |= !(isfinite(y0) && isfinite(y1));
    float m = fmaxf(fabsf(y0), fabsf(y1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>((RECOMP_DST ? (x8 + (size_t)loc * (size_t)C) : dstRow) + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)r0; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

#if LF_MXFP8_GRID_BIAS_SM12
// One-time bias weight packer: row-major half Wb[C, heads] -> transposed half wbT[hPad, C] (rows >= heads zeroed).
static __global__ void __launch_bounds__(256)
packBiasWeightsK(const half* __restrict__ Wb, half* __restrict__ wbT, int C, int heads, int hPad,
                 unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = hPad * C;
  if (idx >= total) return;
  const int h = idx / C, c = idx - h * C;
  if (h >= heads) {
    wbT[idx] = __float2half(0.f);
    return;
  }
  const half hv = Wb[(size_t)c * (size_t)heads + (size_t)h];
  const float v = __half2float(hv);
  if (!isfinite(v) && ovf) atomicExch(ovf, 1u);
  wbT[idx] = hv;   // (kept as it is: the packed copy outlives this job, and the kernel's own check then sees it in the next one too)
#else
  (void)Wb; (void)wbT; (void)C; (void)heads; (void)hPad; (void)ovf;
#endif
}

// Butterfly reduction of HMAX head accumulators in registers -> lane h (< HMAX) receives sum_over_warp(bAcc[h]).
// Pass 1B+Bias (whole-pair R == n): Fused P16 pair -> 2-pass FP32 LN -> exact FP32-accum bias + bit-identical
// MXFP8 x8/sfX. wbT[HMAX, C] halves stay L1-resident (<= 16 KB, zero SMEM weight reload, 0 B spills).
// For HMAX in {12, 16}, a second pass (H2 = HMAX - 8 heads) reuses v0/v1 in registers (zero extra DRAM reads).
template <int C, bool TR, int HMAX>
static __global__ void __launch_bounds__(256, (C <= 320 && HMAX <= 8) ? 4 : ((C <= 320 && HMAX == 12) ? 3 : 2))
lnQuantBiasPairGridInK(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                       const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                       const half* __restrict__ wbT, half* __restrict__ biasOut,
                       int heads, int n, int biasStride, bool biasSwap, float biasScale,
                       size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64;
  constexpr int H1 = HMAX <= 8 ? HMAX : 8;
  constexpr int H2 = HMAX > 8 ? (HMAX - 8) : 0;
  __shared__ __align__(16) half sB[HMAX * 8];
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const int blkLoc0 = (int)(blockIdx.x * 8);
  const int loc = blkLoc0 + warp;
  bool badWarp = false;

  if (loc < cnt) {
    const size_t idx = qBase + (size_t)loc;
    size_t srcRow;
    if constexpr (!TR) {
      srcRow = idx;
    } else {
      const unsigned u = (unsigned)idx, nu = (unsigned)n;
      const unsigned rl = u / nu, j = u - rl * nu;
      srcRow = (size_t)j * (size_t)n + (size_t)rl;
    }
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
    float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
      const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
      badWarp |= !(isfinite(f.x) && isfinite(f.y));
      v0[kb] = f.x; v1[kb] = f.y;
      sum += f.x + f.y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / (float)C);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
      v0[kb] = d0; v1[kb] = d1;
      var = fmaf(d0, d0, var);
      var = fmaf(d1, d1, var);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    badWarp |= !(isfinite(mean) && isfinite(var));
    const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

    float bAcc[H1];
#pragma unroll
    for (int h = 0; h < H1; ++h) bAcc[h] = 0.f;

    uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int c = kb * 64 + lane * 2;
      const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
      const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
      const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
      const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
      badWarp |= !(isfinite(y0) && isfinite(y1));
#pragma unroll
      for (int h = 0; h < H1; ++h) {
        const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
        const float2 wf = __half22float2(wh);
        bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
      }
      float m = fmaxf(fabsf(y0), fabsf(y1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
      const uint32_t code = ue8m0Of(m);
      const float invS = ue8m0Inv(code);
      const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
      if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
      if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
    }
    const float myB = reduceBiasHeads<H1>(bAcc, lane);
    const int hLim = heads < H1 ? heads : H1;
    if (lane < hLim) {
      const float sb = biasScale * myB;
      const half hb = __float2half(sb);
      badWarp |= !isfinite(__half2float(hb));
      sB[lane * 8 + warp] = hb;
    }
    if constexpr (H2 > 0) {
#pragma unroll
      for (int h = 0; h < H2; ++h) bAcc[h] = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const int c = kb * 64 + lane * 2;
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
        const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
        const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
        const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
#pragma unroll
        for (int h = 0; h < H2; ++h) {
          const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
          const float2 wf = __half22float2(wh);
          bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
        }
      }
      const float myB2 = reduceBiasHeads<H2>(bAcc, lane);
      if (lane < H2 && 8 + lane < heads) {
        const float sb = biasScale * myB2;
        const half hb = __float2half(sb);
        badWarp |= !isfinite(__half2float(hb));
        sB[(8 + lane) * 8 + warp] = hb;
      }
    }
  } else if (loc < cntPad && lane == 0) {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
  }
  storeCoalescedBias<TR>(sB, biasOut, heads, n, biasStride, biasSwap, qBase, blkLoc0, cnt);
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}
#endif

// Pass 2 (gridIn): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> half qkvgOut[prs, N] (+ optional gateBias).
template <int K>
static __global__ void __launch_bounds__(128, 2)
mx8GridInGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                 const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                 const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                 int N, int Wd, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = K / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= N) return;
  constexpr int LDO = 72;
  half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  const int gateStart = N - Wd;
#else
  const int gateStart = 3 * Wd;
#endif
  const bool hasGB = (gateBias != nullptr) && (cBase + 64 > gateStart);
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
    const bool live0 = (locBaseMt + g < cnt);
    const bool live1 = (locBaseMt + g + 8 < cnt);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      float f0 = af[mt][j][0], f1 = af[mt][j][1], f2 = af[mt][j][2], f3 = af[mt][j][3];
      if (hasGB) {
        const int gc = cBase + col;
        if (gc >= gateStart && gc + 1 < N) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)));
          f0 += gb.x; f1 += gb.y; f2 += gb.x; f3 += gb.y;
        }
      }
      const __half2 h0 = __floats2half2_rn(f0, f1);
      const __half2 h1 = __floats2half2_rn(f2, f3);
      uint32_t u0, u1;
      memcpy(&u0, &h0, 4);
      memcpy(&u1, &h1, 4);
      if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
      *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
    }
    __syncwarp();
    if (cBase + c8 < N) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t qG = qBase + (size_t)loc;
          stCsU4(reinterpret_cast<uint4*>(qkvgOut + qG * (size_t)N + cBase + c8),
                 *reinterpret_cast<const uint4*>(Os + rr * LDO + c8));
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)N; (void)Wd; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2 (gridOut trOutChunk): 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM -> P16 pair += residual.
// qG = qBase + loc (< prs <= INT_MAX), b = qG / rows, r = qG % rows, pairIdx = b * n + r0 + r.
// Inner k=0..3 loop steps r by +4 with zero integer divisions for rows >= 4.
template <int WD>
static __global__ void __launch_bounds__(128, 2)
mx8GridOutTrChunkGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                         const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                         P16* pairPtr, int C, int n, size_t r0, uint32_t rowsU,
                         size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = WD / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int t = (int)blockIdx.x;
  const int loc0 = (int)blockIdx.y * 128;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= C) return;
  constexpr int LDO = 68;
  float* Os = reinterpret_cast<float*>(sg) + (size_t)warp * (16 * LDO);
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
  bool badEpi = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int locBaseMt = loc0 + wm * WM + mt * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<float2*>(Os + g * LDO + col) = make_float2(af[mt][j][0], af[mt][j][1]);
      *reinterpret_cast<float2*>(Os + (g + 8) * LDO + col) = make_float2(af[mt][j][2], af[mt][j][3]);
    }
    __syncwarp();
    if (cBase + c8 < C && locBaseMt + rL < cnt) {
      const uint32_t qFirst = (uint32_t)(qBase + (size_t)(locBaseMt + rL));
      uint32_t bCur = qFirst / rowsU;
      uint32_t rCur = qFirst - bCur * rowsU;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          const size_t pairIdx = (size_t)bCur * (size_t)n + r0 + (size_t)rCur;
          uint4* dstPtr = reinterpret_cast<uint4*>(pairPtr + pairIdx * (size_t)C + cBase + c8);
          const uint4 oldP = ldCsU4(dstPtr);
          const float4 a0 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8);
          const float4 a1 = *reinterpret_cast<const float4*>(Os + rr * LDO + c8 + 4);
          const float2 p0 = p2f(*reinterpret_cast<const P162*>(&oldP.x));
          const float2 p1 = p2f(*reinterpret_cast<const P162*>(&oldP.y));
          const float2 p2 = p2f(*reinterpret_cast<const P162*>(&oldP.z));
          const float2 p3 = p2f(*reinterpret_cast<const P162*>(&oldP.w));
          const float s0 = p0.x + a0.x, s1 = p0.y + a0.y, s2 = p1.x + a0.z, s3 = p1.y + a0.w;
          const float s4 = p2.x + a1.x, s5 = p2.y + a1.y, s6 = p3.x + a1.z, s7 = p3.y + a1.w;
          uint4 outP;
          const P162 b0 = f2p(s0, s1);
          const P162 b1 = f2p(s2, s3);
          const P162 b2 = f2p(s4, s5);
          const P162 b3 = f2p(s6, s7);
          memcpy(&outP.x, &b0, 4);
          memcpy(&outP.y, &b1, 4);
          memcpy(&outP.z, &b2, 4);
          memcpy(&outP.w, &b3, 4);
#if LF_PAIR_FP16
          constexpr uint32_t P16_EXP_LO = 0x7C00u, P16_EXP_HI = 0x7C000000u;
#else
          constexpr uint32_t P16_EXP_LO = 0x7F80u, P16_EXP_HI = 0x7F800000u;
#endif
          badEpi |= ((outP.x & P16_EXP_LO) == P16_EXP_LO) || ((outP.x & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.y & P16_EXP_LO) == P16_EXP_LO) || ((outP.y & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.z & P16_EXP_LO) == P16_EXP_LO) || ((outP.z & P16_EXP_HI) == P16_EXP_HI) ||
                    ((outP.w & P16_EXP_LO) == P16_EXP_LO) || ((outP.w & P16_EXP_HI) == P16_EXP_HI);
          stCsU4(dstPtr, outP);
        }
        if (k < 3) {
          rCur += 4u;
          if (rCur >= rowsU) {
            if (rowsU >= 4u) { rCur -= rowsU; ++bCur; }
            else { bCur += rCur / rowsU; rCur %= rowsU; }
          }
        }
      }
    }
    if (mt < MT - 1) __syncwarp();
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)pairPtr;
  (void)C; (void)n; (void)r0; (void)rowsU; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

#if LF_MXFP8_GRID_1P256_SM12
// Single-pass zero-scratch C=256 MXFP8 wide gridIn (+ optional fused exact FP32-accum pair bias for HMAX in {4, 8}):
//   - 4-stage power-of-2 2D-TMA SWIZZLE_64B weight ring (ST=4, BM=128, BN=64, 4x2=8w, 2 CTAs/SM <= 49.7 KB SMEM)
//   - Prologue fuses LayerNorm + KITE pre-fmaxf !isfinite + per-32 UE8M0 quant into 32 KB SWIZZLE_64B sX
//     (overlaying 1 KB sSfX + <= 2 KB sB onto stage 3 of sW before stage 3 is issued)
//   - Zero-SMEM, zero-__syncwarp() register-shuffle turn() epilogue -> 120 regs, 0 B stack/spills, 0-ULP bit-exact.
template <bool TR, int HMAX>
static __global__ void __launch_bounds__(256, 2)
mx8GridIn1P256K(const __grid_constant__ CUtensorMap tmW,
                const P16* __restrict__ pair,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const uint16_t* __restrict__ sfW,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                const half* __restrict__ wbT, half* __restrict__ biasOut,
                int heads, int n, int biasStride, bool biasSwap, float biasScale,
                size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int C = 256, NK64 = 4, BM = 128, BN = 64, WM_W = 4, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, ST = 4;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in stage 3");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)3 * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t qBase = (size_t)blockIdx.x * BM;
  const int nt64 = (N + 63) >> 6;
  const int gSteps = nt64 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueW = [&](int gStep) {
    const int s = gStep & 3;
    const int t64 = gStep >> 2, kb = gStep & 3;
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, t64 * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < 3; ++gs) if (gs < gSteps) issueW(gs);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t idx = qBase + (size_t)r;
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 256.f);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / 256.f) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[HMAX > 0 ? HMAX : 1];
      (void)bAcc;
      if constexpr (HMAX > 0) {
#pragma unroll
        for (int h = 0; h < HMAX; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (HMAX > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < HMAX; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (HMAX > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
        const int hLim = heads < HMAX ? heads : HMAX;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * 16; p += 256) {
        const int h = p >> 4, grp8 = p & 15;
        const int rStart = grp8 * 8;
        const size_t idx0 = qBase + (size_t)rStart;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += 256) {
        const int h = p >> 7, r = p & 127;
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && 3 < gSteps) issueW(3);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  const int gateStart = N - Wd;
#else
  const int gateStart = 3 * Wd;
#endif
  bool badEpi = false;

  for (int t64 = 0; t64 < nt64; ++t64) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = t64 * NK64 + kb;
      const int s = gs & 3;
      if (tid == 0 && gs >= 1 && gs - 1 + ST < gSteps) {
        const int prev = gs - 1;
        mb_wait(bars + 8 * (ST + (prev & 3)), (uint32_t)((prev >> 2) & 1));
        issueW(prev + ST);
      }
      const uint16_t* pB = sfW + ((size_t)(t64 >> 1) * NK64 + kb) * 128 + ((t64 & 1) << 6) + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * s, (uint32_t)((gs >> 2) & 1));
      const uint32_t bT = sWbase + (uint32_t)(s * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    }

    const int cBase = t64 * BN + wn * WN;
    if (cBase < N) {
      const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
      float2 gbV[NT];
      if (hasGB) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int gc = cBase + j * 8 + tig * 2;
          gbV[j] = (gc >= gateStart && gc + 1 < N)
              ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
              : make_float2(0.f, 0.f);
        }
      }
      const int cDst = cBase + tig * 8;
      const bool colOk = (cDst < N);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          const bool liveRow = (qRow < prs);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const float* fv = af[mt][j];
            float f0 = hr == 0 ? fv[0] : fv[2];
            float f1 = hr == 0 ? fv[1] : fv[3];
            if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
            const __half2 h = __floats2half2_rn(f0, f1);
            uint32_t u;
            memcpy(&u, &h, 4);
            if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
            hw[j] = u;
          }
          turn(hw);
          if (liveRow && colOk) {
            stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                   make_uint4(hw[0], hw[1], hw[2], hw[3]));
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_GRID_1PWIDE_SM12
// Single-pass zero-scratch C in {320, 384} wide gridIn (BM=96, BN=64, 3x2=6w=192th, 2 CTAs/SM <= 49.7 KB SMEM,
// 0 spills, 128-143 regs): C=320 uses ST=4 (47,680 B), C=384 uses ST=3 (49,712 B).
// 0-ULP bit-exact to 2-pass lnQuantPairGridInK/lnQuantBiasPairGridInK + mx8GridInGemm2PK.
template <int C, bool TR, int HMAX>
static __global__ void __launch_bounds__(192, 2)
mx8GridIn1PWideK(const __grid_constant__ CUtensorMap tmW,
                 const P16* __restrict__ pair, const float* __restrict__ lnScale,
                 const float* __restrict__ lnOffset, const uint16_t* __restrict__ sfW,
                 const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                 const half* __restrict__ wbT, half* __restrict__ biasOut,
                 int heads, int n, int biasStride, bool biasSwap, float biasScale,
                 size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64, BM = 96, BN = 64, WM_W = 3, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int ST = (C <= 320) ? 4 : 3;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in last stage");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)(ST - 1) * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t qBase = (size_t)blockIdx.x * BM;
  const int nt64 = (N + 63) >> 6;
  const int gSteps = nt64 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueW = [&](int s, int t64, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, t64 * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) if (s < gSteps) issueW(s, 0, s);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t idx = qBase + (size_t)r;
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[HMAX > 0 ? HMAX : 1];
      (void)bAcc;
      if constexpr (HMAX > 0) {
#pragma unroll
        for (int h = 0; h < HMAX; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (HMAX > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < HMAX; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (HMAX > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
        const int hLim = heads < HMAX ? heads : HMAX;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * (BM / 8); p += NW * 32) {
        const int h = p / (BM / 8), grp8 = p - h * (BM / 8);
        const int rStart = grp8 * 8;
        const size_t idx0 = qBase + (size_t)rStart;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += NW * 32) {
        const int h = p / BM, r = p - h * BM;
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueW(ST - 1, 0, ST - 1);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
  const int gateStart = 3 * Wd;
  bool badEpi = false;

  int curS = 0, curPh = 0, prevS = 0, prevPh = 0;
  int nextT = 0, nextK = ST;
  while (nextK >= NK64) { nextK -= NK64; ++nextT; }

  for (int t64 = 0; t64 < nt64; ++t64) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = t64 * NK64 + kb;
      if (tid == 0 && gs >= 1 && nextT < nt64) {
        mb_wait(bars + 8 * (ST + prevS), (uint32_t)prevPh);
        issueW(prevS, nextT, nextK);
        if (++nextK == NK64) { nextK = 0; ++nextT; }
      }
      const uint16_t* pB = sfW + ((size_t)(t64 >> 1) * NK64 + kb) * 128 + ((t64 & 1) << 6) + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, (uint32_t)curPh);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prevS = curS; prevPh = curPh;
      if (++curS == ST) { curS = 0; curPh ^= 1; }
    }

    const int cBase = t64 * BN + wn * WN;
    if (cBase < N) {
      const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
      float2 gbV[NT];
      if (hasGB) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int gc = cBase + j * 8 + tig * 2;
          gbV[j] = (gc >= gateStart && gc + 1 < N)
              ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
              : make_float2(0.f, 0.f);
        }
      }
      const int cDst = cBase + tig * 8;
      const bool colOk = (cDst < N);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          const bool liveRow = (qRow < prs);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const float* fv = af[mt][j];
            float f0 = hr == 0 ? fv[0] : fv[2];
            float f1 = hr == 0 ? fv[1] : fv[3];
            if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
            const __half2 h = __floats2half2_rn(f0, f1);
            uint32_t u;
            memcpy(&u, &h, 4);
            if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
            hw[j] = u;
          }
          turn(hw);
          if (liveRow && colOk) {
            stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                   make_uint4(hw[0], hw[1], hw[2], hw[3]));
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_GRID_1P256_SM12
// Match ensureReady's lifetime. The optional kernels can fail independently of the chunked path.
static LF_TLS bool ready1P256 = false;
static bool prep1P256() {
  cudaFuncAttributes a{};
  auto k00 = mx8GridIn1P256K<false, 0>;
  auto k10 = mx8GridIn1P256K<true, 0>;
  if (cudaFuncGetAttributes(&a, k00) != cudaSuccess || cudaFuncGetAttributes(&a, k10) != cudaSuccess ||
      cudaFuncSetAttribute(k00, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k10, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  auto k04 = mx8GridIn1P256K<false, 4>;
  auto k14 = mx8GridIn1P256K<true, 4>;
  auto k08 = mx8GridIn1P256K<false, 8>;
  auto k18 = mx8GridIn1P256K<true, 8>;
  if (cudaFuncGetAttributes(&a, k04) != cudaSuccess || cudaFuncGetAttributes(&a, k14) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k08) != cudaSuccess || cudaFuncGetAttributes(&a, k18) != cudaSuccess ||
      cudaFuncSetAttribute(k04, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k14, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k08, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k18, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif

#if LF_MXFP8_GRID_1PWIDE_SM12
static LF_TLS bool ready1P320 = false;
static LF_TLS bool ready1P384 = false;
template <int C>
static bool prep1PWide() {
  constexpr size_t sm = smem1PWide(C);
  constexpr int NTH = 192;
  auto prep = [](auto k) {
    cudaFuncAttributes a{};
    int blocks = 0;
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, sm) == cudaSuccess &&
           blocks >= 1;
  };
  if (!prep(mx8GridIn1PWideK<C, false, 0>) || !prep(mx8GridIn1PWideK<C, true, 0>)) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep(mx8GridIn1PWideK<C, false, 4>) || !prep(mx8GridIn1PWideK<C, true, 4>) ||
      !prep(mx8GridIn1PWideK<C, false, 8>) || !prep(mx8GridIn1PWideK<C, true, 8>)) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif


template <int K>
static bool prepWidth() {
  cudaFuncAttributes a{};
  auto kIn = mx8GridInGemm2PK<K>;
  auto kOut = mx8GridOutTrChunkGemm2PK<K>;
  if (cudaFuncGetAttributes(&a, kIn) != cudaSuccess || cudaFuncGetAttributes(&a, kOut) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(kIn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(kOut, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8g12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
#if LF_MXFP8_GRID_1P256_SM12
  ready1P256 = prep1P256();
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  ready1P320 = prep1PWide<320>();
  ready1P384 = prep1PWide<384>();
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
  init1PBigReady();
#endif
  return prepWidth<256>() && prepWidth<320>() && prepWidth<384>() && prepWidth<448>() && prepWidth<512>();
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  const int nT = (N + 127) >> 7;
  return encode2D(out, w8, K, nT * 128, 128u);
}

#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
bool encodeWeightMap64(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  bool ok = false;
#if LF_MXFP8_GRID_1P256_SM12
  if (K == 256) ok = ready1P256;
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if (K == 320) ok = ready1P320;
  else if (K == 384) ok = ready1P384;
#endif
  if (!ok) return false;
  const int nT = (N + 127) >> 7;
  return encode2D(out, w8, K, nT * 128, 64u);
}
#endif

void packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream) {
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  const int total = nT * 128 * nk64;
  if (total <= 0) return;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  packRowMajorMx8K<false><<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
#else
  packRowMajorMx8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
#endif
}
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
void packWeightsQk32Vg(const half* W, uint8_t* w8, uint16_t* sfW, unsigned* ovf, cudaStream_t stream) {
  constexpr int K = 256, N = 512;
  constexpr int total = N * (K / 64);
  packRowMajorMx8K<true><<<(total + 255) / 256, 256, 0, stream>>>(W + 512, w8, sfW, K, N, ovf);
}
#endif

template <int C>
static bool launchInActW(const half* act, const CUtensorMap& tmW, const uint16_t* sfW,
                         const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                         size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t st) {
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<C, half><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(act, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInAct(int C, const half* act, const CUtensorMap* tmW, const uint16_t* sfW,
                     const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                     size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  switch (C) {
    case 256: return launchInActW<256>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 320: return launchInActW<320>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 384: return launchInActW<384>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 448: return launchInActW<448>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    case 512: return launchInActW<512>(act, *tmW, sfW, gateBias, qkvgOut, x8, sfX, prs, N, Wd, rChunk, ovf, stream);
    default:  return false;
  }
}

template <int C, bool TR>
static bool launchInPairW(const P16* pair, const float* lnScale, const float* lnOffset,
                          const CUtensorMap& tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    lnQuantPairGridInK<C, TR><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
        pair, x8, sfX, lnScale, lnOffset, n, r0, q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInPair(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                      const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                      uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                      unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchInPairW<CC, true>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
    return launchInPairW<CC, false>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, stream);
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

#if LF_MXFP8_GRID_1P256_SM12
bool launchGridInPair1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!ready1P256 || !tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if (n <= 0 || Wd <= 0 || N <= 0 || (N != 4 * Wd && !(Wd == 256 && N == 768)) || (N & 31) != 0) return false;
#else
  if (n <= 0 || Wd <= 0 || N <= 0 || N != 4 * Wd || (N & 31) != 0) return false;
#endif
  if ((((uintptr_t)qkvgOut) & 15u) != 0) return false;
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)UINT32_MAX) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)((prs + 127u) >> 7);
  if (tr)
    mx8GridIn1P256K<true, 0><<<grid, 256, SMEM_1P256, stream>>>(
        *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  else
    mx8GridIn1P256K<false, 0><<<grid, 256, SMEM_1P256, stream>>>(
        *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  return true;
}
#endif

#if LF_MXFP8_GRID_1PWIDE_SM12
bool launchGridInPair1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                            const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                            int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!((C == 320 && ready1P320) || (C == 384 && ready1P384))) return false;
  if (!tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
  const size_t gridSz = (prs + 95u) / 96u;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if (rangesOverlap(pairP16, pairElems * (size_t)C * sizeof(P16), qkvgOut, prs * (size_t)N * sizeof(half))) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  if (C == 320) {
    if (tr)
      mx8GridIn1PWideK<320, true, 0><<<grid, 192, SMEM_1P320, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PWideK<320, false, 0><<<grid, 192, SMEM_1P320, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  } else {
    if (tr)
      mx8GridIn1PWideK<384, true, 0><<<grid, 192, SMEM_1P384, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PWideK<384, false, 0><<<grid, 192, SMEM_1P384, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  }
  return check1PLaunch(stream);
}
#endif


template <int WD>
static bool launchOutTrW(const P16* g16, const CUtensorMap& tmW, const uint16_t* sfW,
                         P16* pairPtr, uint8_t* x8, uint16_t* sfX,
                         int C, int n, size_t r0, size_t rows, int rChunk, unsigned* ovf, cudaStream_t st) {
  const size_t prs = rows * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)INT32_MAX || rows == 0 || rows > (size_t)UINT32_MAX) return false;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, WD, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, WD, tailCnt)) return false;
  }
  const int nT = (C + 127) >> 7;
  const uint32_t rowsU = (uint32_t)rows;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    quant16RowsMx8K<WD, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(g16, x8, sfX, q0, cnt, cntPad, ovf);
    mx8GridOutTrChunkGemm2PK<WD><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, pairPtr, C, n, r0, rowsU, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridOutTrChunk(int Wd, const void* g16P16, const CUtensorMap* tmW, const uint16_t* sfW,
                          void* pairP16, uint8_t* x8, uint16_t* sfX, int C, int n, size_t r0, size_t rows,
                          int rChunk, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  const P16* g16 = reinterpret_cast<const P16*>(g16P16);
  P16* pairPtr = reinterpret_cast<P16*>(pairP16);
  switch (Wd) {
    case 256: return launchOutTrW<256>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 320: return launchOutTrW<320>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 384: return launchOutTrW<384>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 448: return launchOutTrW<448>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    case 512: return launchOutTrW<512>(g16, *tmW, sfW, pairPtr, x8, sfX, C, n, r0, rows, rChunk, ovf, stream);
    default:  return false;
  }
}

#if LF_MXFP8_GRID_BIAS_SM12
void packBiasWeights(const half* Wb, half* wbT, int C, int heads, int hPad, unsigned* ovf, cudaStream_t stream) {
  const int total = hPad * C;
  if (total <= 0) return;
  packBiasWeightsK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wb, wbT, C, heads, hPad, ovf);
}

template <int C, bool TR, int HMAX>
static bool launchInPairBiasW(const P16* pair, const float* lnScale, const float* lnOffset,
                              const CUtensorMap& tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                              const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                              uint8_t* x8, uint16_t* sfX, int n, int N, int Wd, int rChunk,
                              unsigned* ovf, cudaStream_t st) {
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunk, prs);
  const int tailCnt = (int)(prs % (size_t)rChunk);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt) {
    if (!encode2D(&tmTail, x8, C, tailCnt)) return false;
  }
  const int nT = (N + 127) >> 7;
  for (size_t q0 = 0; q0 < prs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, prs - q0);
    const int cntPad = (cnt + 127) & ~127;
    const CUtensorMap& tmX = (cnt == fullCnt) ? tmFull : tmTail;
    lnQuantBiasPairGridInK<C, TR, HMAX><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
        pair, x8, sfX, lnScale, lnOffset, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale,
        q0, cnt, cntPad, ovf);
    mx8GridInGemm2PK<C><<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
        tmX, tmW, sfX, sfW, gateBias, qkvgOut, N, Wd, q0, cnt, cntPad, ovf);
  }
  return true;
}

bool launchGridInPairBias(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                          const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                          uint8_t* x8, uint16_t* sfX, int n, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t stream) {
  if (!tmW || !wbT || !biasOut || heads <= 0 || heads > 16 || n <= 0) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  auto goH = [&](auto cTag, auto trTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    constexpr bool TRV = decltype(trTag)::value;
    if (heads <= 4)
      return launchInPairBiasW<CC, TRV, 4>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                           heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    if (heads <= 8)
      return launchInPairBiasW<CC, TRV, 8>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                           heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    if (heads <= 12)
      return launchInPairBiasW<CC, TRV, 12>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                            heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
    return launchInPairBiasW<CC, TRV, 16>(pair, lnScale, lnOffset, *tmW, sfW, gateBias, qkvgOut, wbT, biasOut,
                                          heads, biasStride, biasSwap, biasScale, x8, sfX, n, N, Wd, rChunk, ovf, stream);
  };
  auto go = [&](auto cTag) -> bool {
    return tr ? goH(cTag, std::true_type{}) : goH(cTag, std::false_type{});
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

#if LF_MXFP8_GRID_1P256_SM12
bool launchGridInPairBias1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!ready1P256 || !tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || (N != 4 * Wd && !(Wd == 256 && N == 768)) || (N & 31) != 0) return false;
#else
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || N != 4 * Wd || (N & 31) != 0) return false;
#endif
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  if (prs > (size_t)UINT32_MAX) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)((prs + 127u) >> 7);
  if (heads <= 4) {
    if (tr)
      mx8GridIn1P256K<true, 4><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    else
      mx8GridIn1P256K<false, 4><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
  } else {
    if (tr)
      mx8GridIn1P256K<true, 8><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    else
      mx8GridIn1P256K<false, 8><<<grid, 256, SMEM_1P256, stream>>>(
          *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
  }
  return true;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
bool launchGridInPairBias1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                                const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  if (!((C == 320 && ready1P320) || (C == 384 && ready1P384))) return false;
  if (!tmW64 || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
  if (heads <= 0 || heads > 8 || n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const size_t gridSz = (prs + 95u) / 96u;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if ((size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t qBytes = prs * (size_t)N * sizeof(half);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, qkvgOut, qBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(qkvgOut, qBytes, biasOut, bBytes))
    return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr size_t sm = smem1PWide(CC);
    if (heads <= 4) {
      if (tr)
        mx8GridIn1PWideK<CC, true, 4><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else
        mx8GridIn1PWideK<CC, false, 4><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    } else {
      if (tr)
        mx8GridIn1PWideK<CC, true, 8><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else
        mx8GridIn1PWideK<CC, false, 8><<<grid, 192, sm, stream>>>(
            *tmW64, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    }
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else          go(std::integral_constant<int, 384>{});
  return check1PLaunch(stream);
}
#endif
#endif
}  // namespace mx8g12
#endif

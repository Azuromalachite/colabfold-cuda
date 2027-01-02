// mx8grid12_mpfa.inc - Included inside namespace mx8g12 in mx8grid12_mpfa_tu.cu when LF_MPFA12_SM12 != 0.
// Producer-fused C=512, Wd=512 (H=8, D=64) gridIn epilogue writing Q4/K4/sfQ4/sfK4 (with BentHad64)
// + 2t+8u+x zero-shuffle Vt8/sfV + G16 directly from the TMA+MMA gridIn core.
// Zero getenv calls, default-OFF (LF_MPFA12_SM12=0), multi-arch guarded by MX8G12_DEV.
#if LF_MPFA12_SM12

struct FastDivU32 {
  uint32_t d, mul, shift;
#if MX8G12_DEV
  __device__ __forceinline__ void divmod(uint32_t x, uint32_t& q, uint32_t& r) const {
    if (mul == 0u) { q = x >> shift; r = x & (d - 1u); }
    else { q = __umulhi(x, mul) >> shift; r = x - q * d; }
  }
#endif
};
static inline FastDivU32 makeFastDiv(uint32_t d) {
  FastDivU32 fd{d, 0u, 0u};
  if (d <= 1u) return fd;
  if ((d & (d - 1u)) == 0u) {
    fd.mul = 0u;
    fd.shift = (uint32_t)__builtin_ctz(d);
    return fd;
  }
  uint32_t l = 1u;
  while ((1ull << l) < (uint64_t)d) ++l;
  // Since 2^(l-1) < d < 2^l, sh = l-1 yields m in (2^31, 2^32) and exact quotient for all x < 2^31.
  const uint32_t sh = l - 1u;
  const uint64_t m = ((1ull << (32u + sh)) + d - 1u) / d;
  fd.mul = (uint32_t)m;
  fd.shift = sh;
  return fd;
}

static constexpr size_t MPFA_GI4_STG = 2u * 128u * 64u;
static constexpr size_t MPFA_GI4_SMEM3 = 512u + 3u * MPFA_GI4_STG + 64u;
#if LF_GI4_NW8_ST2_SM12
static constexpr size_t MPFA_GI4_SMEM2_NW8 = 2u * MPFA_GI4_STG + 64u;  // 32,832 B (1024B-aligned, 2 CTAs/SM)
static_assert(MPFA_GI4_SMEM2_NW8 >= 8u * 16u * 72u * 2u, "OsV/Os must fit ST=2 SMEM for NW=8");
static_assert(2u * MPFA_GI4_SMEM2_NW8 <= 101376u, "2 CTAs/SM must fit sm_120a opt-in SMEM");
#endif

#if MX8G12_DEV
constexpr uint64_t MPFA_BENT_MASK = 0x963C5AF066CCAA00ULL;

__device__ __forceinline__ void stCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint32_t mpfa_e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ uint32_t mpfa_pack_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm("{\n.reg .b8 b0,b1,b2,b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0,b1,b2,b3};\n}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}
__device__ __forceinline__ uint32_t mpfa_ue4m3_code(float amax) {
  if (!(amax > 0.f) || !isfinite(amax)) return 0x38u;
  const float tgt = fmaxf(amax / 6.0f, 1.0f / 512.0f);
  const __half2 h = __float2half2_rn(tgt);
  uint32_t hu; memcpy(&hu, &h, 4);
  uint32_t c = mpfa_e4m3x2(hu) & 0xFFu;
  if (c == 0x7Fu) c = 0x7Eu;
  if (c == 0x00u) c = 0x01u;
  return c;
}
__device__ __forceinline__ float mpfa_ue4m3_to_f(uint32_t c) {
  uint32_t back;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(back) : "h"((uint16_t)c));
  __half2 h; memcpy(&h, &back, 4);
  return __low2float(h);
}
__device__ __forceinline__ void mpfa_fwht64_lane16(float v[16], int lane, float mul) {
  const int tig = lane & 3;
  const uint32_t m4 = 0xFu << (lane & ~3);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int bit0 = j * 8 + tig * 2;
    if ((MPFA_BENT_MASK >> bit0) & 1ULL) v[j * 2] = -v[j * 2];
    if ((MPFA_BENT_MASK >> (bit0 + 1)) & 1ULL) v[j * 2 + 1] = -v[j * 2 + 1];
  }
#pragma unroll
  for (int len = 1; len < 16; len <<= 1) {
#pragma unroll
    for (int i = 0; i < 16; i += len * 2) {
#pragma unroll
      for (int k = 0; k < len; ++k) {
        const float a = v[i + k], b = v[i + k + len];
        v[i + k] = a + b;
        v[i + k + len] = a - b;
      }
    }
  }
  const float s1 = (tig & 1) ? -1.f : 1.f;
  const float s2 = (tig & 2) ? -1.f : 1.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float p1 = __shfl_xor_sync(m4, v[i], 1);
    v[i] = p1 + s1 * v[i];
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float p2 = __shfl_xor_sync(m4, v[i], 2);
    v[i] = (p2 + s2 * v[i]) * mul;
  }
}
__device__ __forceinline__ int mpfa_vt8_phys(int row32) {
  const int h16 = row32 >> 4, r16 = row32 & 15;
  const int uu = r16 >> 3, tt = (r16 >> 1) & 3, xx = r16 & 1;
  return (h16 << 4) | (tt << 2) | (uu << 1) | xx;
}
__device__ __forceinline__ void gi4_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                        uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ float gi4_e2m1_err2_4(float a, float b, float c, float d, float invS, float s) {
  uint32_t h0, h1;
  asm("{\n.reg .b8 q0, q1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 q0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 q1, %5, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, q0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, q1;\n}\n"
      : "=r"(h0), "=r"(h1) : "f"(a * invS), "f"(b * invS), "f"(c * invS), "f"(d * invS));
  __half2 f01, f23; memcpy(&f01, &h0, 4); memcpy(&f23, &h1, 4);
  const float2 p0 = __half22float2(f01), p1 = __half22float2(f23);
  const float d0 = fmaf(p0.x, s, -a), d1 = fmaf(p0.y, s, -b);
  const float d2 = fmaf(p1.x, s, -c), d3 = fmaf(p1.y, s, -d);
  return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
}
__device__ __forceinline__ uint32_t gi4_pack_e2m1x2(float f0, float f1) {
  uint32_t bw;
  asm("{\n.reg .b8 b0;\ncvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.u32.u8 %0, b0;\n}\n"
      : "=r"(bw) : "f"(f0), "f"(f1));
  return bw;
}
__device__ __forceinline__ float2 gi4_e4m3x2_to_f2(uint32_t lo2) {
  uint32_t b; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"((uint16_t)lo2));
  __half2 h; memcpy(&h, &b, 4); return __half22float2(h);
}
__device__ __forceinline__ float gi4_ue8m0_f(uint32_t sc) {
  if (sc == 0u) return ldexpf(1.0f, -127);
  if (sc >= 0xFFu) return 0.0f;
  return __uint_as_float(sc << 23);
}
__device__ __forceinline__ void gi4_atomicMaxPos(unsigned* addr, float v) {
  if (v > 0.f && isfinite(v)) atomicMax(addr, __float_as_uint(v));
}
#endif

// Padded Pass 1B for C=512: pads each row from n -> nPad ((n+31)&~31), zeroing tail tokens [n, nPad).
template <bool TR>
static __global__ void __launch_bounds__(256, 4)
lnQuantPairMpfa512K(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                    int n, FastDivU32 fdN, size_t r0, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int C = 512, NK64 = 8;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  uint32_t rl, colN;
  fdN.divmod((uint32_t)(qBase + (size_t)loc), rl, colN);
  if (loc >= cnt || colN >= (unsigned)n) {
    uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
    *reinterpret_cast<uint4*>(dstRow + lane * 16) = make_uint4(0, 0, 0, 0);
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t srcRow = TR ? ((size_t)colN * (size_t)n + (r0 + (size_t)rl))
                           : ((r0 + (size_t)rl) * (size_t)n + (size_t)colN);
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
  uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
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
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
  if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)fdN; (void)r0; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

template <bool TR>
static __global__ void __launch_bounds__(256, 2)
lnQuantPairMpfaBias512H2K(const P16* pair, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                          const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                          const half* __restrict__ wbT, half* __restrict__ biasOut,
                          int heads, int n, int biasStride, bool biasSwap, float biasScale,
                          FastDivU32 fdN, size_t r0, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int C = 512, NK64 = 8, HMAX = 8;
  __shared__ __align__(16) half sB[HMAX * 8];
  __shared__ __align__(16) __half2 sW[HMAX * 256];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int h = 0; h < HMAX; ++h) {
    sW[h * 256 + tid] = __ldg(reinterpret_cast<const __half2*>(wbT + h * C) + tid);
  }
  __syncthreads();

  const int blkLoc0 = (int)(blockIdx.x * 8);
  const int loc = blkLoc0 + warp;
  bool badWarp = false;

  uint32_t rl = 0u, colN = 0u;
  const bool inCnt = (loc < cnt);
  if (inCnt) fdN.divmod((uint32_t)(qBase + (size_t)loc), rl, colN);
  const bool live = inCnt && (colN < (unsigned)n);

  if (loc < cntPad && !live) {
    uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
    *reinterpret_cast<uint4*>(dstRow + lane * 16) = make_uint4(0, 0, 0, 0);
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    if (lane < HMAX) sB[lane * 8 + warp] = __float2half(0.f);
  } else if (live) {
    const size_t srcRow = TR ? ((size_t)colN * (size_t)n + (r0 + (size_t)rl))
                             : ((r0 + (size_t)rl) * (size_t)n + (size_t)colN);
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

    float bAcc[HMAX] = {};
    __half2 bAcc2[HMAX];
#pragma unroll
    for (int h = 0; h < HMAX; ++h) bAcc2[h] = __float2half2_rn(0.f);
    uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int c = kb * 64 + lane * 2;
      const int c2 = kb * 32 + lane;
      const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
      const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
      const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
      const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
      badWarp |= !(isfinite(y0) && isfinite(y1));
      const __half2 yh = __floats2half2_rn(y0, y1);
#pragma unroll
      for (int h = 0; h < HMAX; ++h) bAcc2[h] = __hfma2(yh, sW[h * 256 + c2], bAcc2[h]);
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
#pragma unroll
    for (int h = 0; h < HMAX; ++h) {
      const float2 bf = __half22float2(bAcc2[h]);
      bAcc[h] = bf.x + bf.y;
    }
    const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
    if (lane < HMAX) sB[lane * 8 + warp] = __float2half(myB * biasScale);
    if (__any_sync(~0u, badWarp) && lane == 0 && ovf) atomicExch(ovf, 1u);
  } else {
    if (lane < HMAX) sB[lane * 8 + warp] = __float2half(0.f);
  }

  __syncthreads();
  uint32_t rl0 = 0u, col0 = 0u;
  if (blkLoc0 < cnt) fdN.divmod((uint32_t)(qBase + (size_t)blkLoc0), rl0, col0);
  const unsigned gi0 = (unsigned)r0 + rl0;
  if (biasSwap == TR) {
    const bool fast16B = (blkLoc0 + 8 <= cnt) && (col0 + 8u <= (unsigned)n) && ((col0 & 7u) == 0u);
    if (fast16B) {
      if (tid < heads) {
        half* dstB = biasOut + ((size_t)tid * (size_t)n + (size_t)gi0) * (size_t)biasStride + col0;
        *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + tid * 8);
        if (biasStride > n && col0 + 8u == (unsigned)n) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk - col0] = __float2half(0.f);
        }
      }
    } else {
      const int h = tid >> 3, w = tid & 7;
      if (h < heads && blkLoc0 + w < cnt && col0 + (unsigned)w < (unsigned)n) {
        half* dstB = biasOut + ((size_t)h * (size_t)n + (size_t)gi0) * (size_t)biasStride;
        const unsigned jw = col0 + (unsigned)w;
        dstB[jw] = sB[h * 8 + w];
        if (biasStride > n && jw + 1u == (unsigned)n) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    const int h = tid >> 3, w = tid & 7;
    if (h < heads && blkLoc0 + w < cnt && col0 + (unsigned)w < (unsigned)n) {
      const unsigned jw = col0 + (unsigned)w;
      const unsigned piw = TR ? jw : gi0, pjw = TR ? gi0 : jw;
      const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
      half* dstB = biasOut + ((size_t)h * (size_t)n + (size_t)biw) * (size_t)biasStride;
      dstB[bjw] = sB[h * 8 + w];
      if (biasStride > n && bjw + 1u == (unsigned)n) {
        for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
      }
    }
  }
#else
  (void)pair; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset; (void)wbT; (void)biasOut;
  (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)fdN; (void)r0; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// MXFP8 fallback producer for C=512 (used when NVFP4 gridIn path is unavailable).
static __global__ void __launch_bounds__(128, 2)
mx8GridInMpfa512K(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                  const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                  const float* __restrict__ gateBias,
                  uint8_t* __restrict__ qPack, uint8_t* __restrict__ qSf,
                  uint8_t* __restrict__ kPack, uint8_t* __restrict__ kSf,
                  uint8_t* __restrict__ vt8, uint8_t* __restrict__ sfV,
                  half* __restrict__ gOut,
                  int n, int nPad, FastDivU32 fdN, int heads, int Wd, float qScale,
                  size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf, int partMask = 0xF) {
#if MX8G12_DEV
  if (((partMask >> ((int)blockIdx.x >> 2)) & 1) == 0) return;
  constexpr int K = 512, NK64 = K / 64, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  const int N = 4 * Wd;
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
  const int part = cBase / Wd;
  const int h = (cBase - part * Wd) >> 6;
  bool badEpi = false;

  if (part == 0 || part == 1) {
    uint8_t* pDst = (part == 0) ? qPack : kPack;
    uint8_t* sDst = (part == 0) ? qSf : kSf;
    const float mul = (part == 0) ? (qScale * 0.125f) : 0.125f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int locBaseMt = loc0 + wm * WM + mt * 16;
#pragma unroll
      for (int halfRow = 0; halfRow < 2; ++halfRow) {
        const int loc = locBaseMt + g + halfRow * 8;
        if (loc >= cnt) continue;
        uint32_t r, colN;
        fdN.divmod((uint32_t)(qBase + (size_t)loc), r, colN);
        const size_t rh = (size_t)r * (size_t)heads + (size_t)h;
        uint8_t* dp = pDst + (rh * (size_t)nPad + (size_t)colN) * 32;
        uint8_t* sp = sDst + (rh * (size_t)nPad + (size_t)colN) * 4;
        if (colN >= (unsigned)n) {
          *reinterpret_cast<uint2*>(dp + tig * 8) = make_uint2(0, 0);
          sp[tig] = 0x00u;
          continue;
        }
        float v[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float f0 = halfRow ? af[mt][j][2] : af[mt][j][0];
          const float f1 = halfRow ? af[mt][j][3] : af[mt][j][1];
          badEpi |= !(isfinite(f0) && isfinite(f1));
          v[j * 2] = f0; v[j * 2 + 1] = f1;
        }
        mpfa_fwht64_lane16(v, lane, mul);
        float am = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
        const uint32_t sc = mpfa_ue4m3_code(am);
        const float invS = 1.f / mpfa_ue4m3_to_f(sc);
        const uint32_t w0 = mpfa_pack_e2m1x8(v[0]*invS, v[1]*invS, v[2]*invS, v[3]*invS,
                                             v[4]*invS, v[5]*invS, v[6]*invS, v[7]*invS);
        const uint32_t w1 = mpfa_pack_e2m1x8(v[8]*invS, v[9]*invS, v[10]*invS, v[11]*invS,
                                             v[12]*invS, v[13]*invS, v[14]*invS, v[15]*invS);
        *reinterpret_cast<uint2*>(dp + tig * 8) = make_uint2(w0, w1);
        sp[tig] = (uint8_t)sc;
      }
    }
  } else if (part == 2) {
    const int tiles = nPad >> 5;
    uint8_t* OsV = sg + (size_t)warp * (16 * 72 * 2);
#pragma unroll
    for (int mp = 0; mp < 2; ++mp) {
      const int mt0 = mp * 2, mt1 = mt0 + 1;
      const int locTile = loc0 + wm * WM + mt0 * 16;
      if (locTile >= cnt) continue;
      uint32_t r, colBase;
      fdN.divmod((uint32_t)(qBase + (size_t)locTile), r, colBase);
      const unsigned tileIdx = colBase >> 5;
      const size_t rh = (size_t)r * (size_t)heads + (size_t)h;
      const bool liveR[4] = {
        (locTile + g < cnt) && (colBase + g < (unsigned)n),
        (locTile + g + 8 < cnt) && (colBase + g + 8 < (unsigned)n),
        (locTile + g + 16 < cnt) && (colBase + g + 16 < (unsigned)n),
        (locTile + g + 24 < cnt) && (colBase + g + 24 < (unsigned)n)
      };
      const int phys[4] = {
        mpfa_vt8_phys(g), mpfa_vt8_phys(g + 8), mpfa_vt8_phys(g + 16), mpfa_vt8_phys(g + 24)
      };
      uint8_t* vsOut = sfV + (rh * (size_t)tiles + tileIdx) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float vv[4][2] = {
          {liveR[0] ? af[mt0][j][0] : 0.f, liveR[0] ? af[mt0][j][1] : 0.f},
          {liveR[1] ? af[mt0][j][2] : 0.f, liveR[1] ? af[mt0][j][3] : 0.f},
          {liveR[2] ? af[mt1][j][0] : 0.f, liveR[2] ? af[mt1][j][1] : 0.f},
          {liveR[3] ? af[mt1][j][2] : 0.f, liveR[3] ? af[mt1][j][3] : 0.f}
        };
        float am0 = 0.f, am1 = 0.f;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          badEpi |= !(isfinite(vv[rr][0]) && isfinite(vv[rr][1]));
          am0 = fmaxf(am0, fabsf(vv[rr][0]));
          am1 = fmaxf(am1, fabsf(vv[rr][1]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 4));  am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 4));
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 8));  am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 8));
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 16)); am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 16));
        const uint32_t sc0 = ue8m0Of(am0), sc1 = ue8m0Of(am1);
        const float inv0 = ue8m0Inv(sc0), inv1 = ue8m0Inv(sc1);
        const int d0 = j * 8 + tig * 2, d1 = d0 + 1;
        if (g == 0) { vsOut[d0] = (uint8_t)sc0; vsOut[d1] = (uint8_t)sc1; }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const __half2 h2 = __floats2half2_rn(vv[rr][0] * inv0, vv[rr][1] * inv1);
          uint32_t hu; memcpy(&hu, &h2, 4);
          const uint32_t q = mpfa_e4m3x2(hu);
          OsV[d0 * 32 + phys[rr]] = (uint8_t)(q & 0xFFu);
          OsV[d1 * 32 + phys[rr]] = (uint8_t)((q >> 8) & 0xFFu);
        }
      }
      __syncwarp();
      uint8_t* vOut = vt8 + (rh * (size_t)tiles + tileIdx) * 2048u;
#pragma unroll
      for (int u = lane; u < 128; u += 32) {
        stCsU4(reinterpret_cast<uint4*>(vOut + u * 16),
               *reinterpret_cast<const uint4*>(OsV + u * 16));
      }
      if (mp == 0) __syncwarp();
    }
  } else {
    constexpr int LDO = 72;
    const int c8 = (lane & 7) * 8, rL = lane >> 3;
    const int gCol0 = cBase - 3 * Wd;
    half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int locBaseMt = loc0 + wm * WM + mt * 16;
      const bool live0 = (locBaseMt + g < cnt), live1 = (locBaseMt + g + 8 < cnt);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + tig * 2;
        float f0 = af[mt][j][0], f1 = af[mt][j][1], f2 = af[mt][j][2], f3 = af[mt][j][3];
        if (gateBias) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + gCol0 + col));
          f0 += gb.x; f1 += gb.y; f2 += gb.x; f3 += gb.y;
        }
        const __half2 h0 = __floats2half2_rn(f0, f1);
        const __half2 h1 = __floats2half2_rn(f2, f3);
        uint32_t u0, u1; memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
        if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
        if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
        *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
        *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
      }
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          uint32_t r, colN;
          fdN.divmod((uint32_t)(qBase + (size_t)loc), r, colN);
          if (colN < (unsigned)n) {
            stCsU4(reinterpret_cast<uint4*>(gOut + ((size_t)r * (size_t)n + colN) * (size_t)Wd + gCol0 + c8),
                   *reinterpret_cast<const uint4*>(Os + rr * LDO + c8));
          }
        }
      }
      if (mt < MT - 1) __syncwarp();
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)gateBias; (void)qPack; (void)qSf;
  (void)kPack; (void)kSf; (void)vt8; (void)sfV; (void)gOut; (void)n; (void)nPad;
  (void)fdN; (void)heads; (void)Wd; (void)qScale; (void)qBase; (void)cnt; (void)cntPad; (void)ovf; (void)partMask;
#endif
}

static __global__ void __launch_bounds__(256)
gi4AmaxK(const half* __restrict__ W, unsigned* __restrict__ amaxBits) {
#if MX8G12_DEV
  const size_t total = 512u * 2048u;
  const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
  const size_t stride = (size_t)gridDim.x * 256u;
  float mx[4] = {0.f, 0.f, 0.f, 0.f};
  for (size_t i = tid; i < total; i += stride) {
    const int grp = (int)((i & 2047u) >> 9);
    const float v = fabsf(__half2float(W[i]));
    if (isfinite(v)) mx[grp] = fmaxf(mx[grp], v);
  }
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    float m = mx[grp];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if ((threadIdx.x & 31) == 0) gi4_atomicMaxPos(amaxBits + grp, m);
  }
#else
  (void)W; (void)amaxBits;
#endif
}

static __global__ void __launch_bounds__(32)
gi4FinalizeAlphaK(const unsigned* __restrict__ amaxBits, float* __restrict__ dScale) {
#if MX8G12_DEV
  if (threadIdx.x < 4) {
    const float am = __uint_as_float(amaxBits[threadIdx.x]);
    const float aW = (am > 0.f && isfinite(am)) ? fmaxf(1e-6f, fminf(1536.f, 2688.f / am)) : 1.0f;
    dScale[threadIdx.x] = 1.0f / aW;
  }
#else
  (void)amaxBits; (void)dScale;
#endif
}

static __global__ void __launch_bounds__(256)
packGridInNv4K(const half* __restrict__ W, uint8_t* __restrict__ w4, uint32_t* __restrict__ sfW4,
               const float* __restrict__ dScale, unsigned* __restrict__ ovf) {
#if MX8G12_DEV
  constexpr int N = 2048, NK64 = 8;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= N * NK64) return;
  const int rowTot = idx % N, kb = idx / N;
  const int t = rowTot >> 7, cl = rowTot & 127;
  const int grp = t >> 2;
  const float aW = 1.0f / dScale[grp];
  uint8_t* dst = w4 + (size_t)rowTot * 256u + kb * 32u;
  uint32_t sfWord = 0u;
  bool bad = false;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 64 + sub * 16;
    float v[16];
    float am = 0.f;
    for (int i = 0; i < 16; ++i) {
      const float x = __half2float(W[(size_t)(k0 + i) * (size_t)N + (size_t)rowTot]) * aW;
      bad |= !isfinite(x);
      v[i] = isfinite(x) ? x : 0.f;
      am = fmaxf(am, fabsf(v[i]));
    }
    const int baseC = (int)mpfa_ue4m3_code(am);
    int bestC = baseC;
    float bestE = 1e38f;
    for (int dc = -1; dc <= 1; ++dc) {
      const int cc = baseC + dc;
      if (cc < 1 || cc > 0x7E) continue;
      const float sc = mpfa_ue4m3_to_f((uint32_t)cc);
      const float invS = 1.0f / sc;
      float err = 0.f;
      for (int i = 0; i < 16; i += 4)
        err += gi4_e2m1_err2_4(v[i], v[i + 1], v[i + 2], v[i + 3], invS, sc);
      if (err < bestE) { bestE = err; bestC = cc; }
    }
    const float invS = 1.0f / mpfa_ue4m3_to_f((uint32_t)bestC);
    for (int i = 0; i < 16; i += 2)
      dst[sub * 8 + (i >> 1)] = (uint8_t)gi4_pack_e2m1x2(v[i] * invS, v[i + 1] * invS);
    sfWord |= ((uint32_t)bestC << (8 * sub));
  }
  sfW4[((size_t)t * (size_t)NK64 + (size_t)kb) * 128u + (size_t)cl] = sfWord;
  if (bad && ovf) atomicExch(ovf, 1u);
#else
  (void)W; (void)w4; (void)sfW4; (void)dScale; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256, 4)
repackX8ToX4K(const uint8_t* __restrict__ x8, const uint16_t* __restrict__ sfX8,
              uint8_t* __restrict__ x4, uint32_t* __restrict__ sfX4, float* __restrict__ invAX,
              int cnt, int cntPad, int sfStride) {
#if MX8G12_DEV
  const int loc = (int)(blockIdx.x * 8u + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  const int kb = lane >> 2;
  if (loc >= cnt) {
    *reinterpret_cast<uint2*>(x4 + (size_t)loc * 256u + lane * 8) = make_uint2(0u, 0u);
    if ((lane & 3) == 0) sfX4[(size_t)kb * (size_t)cntPad + (size_t)loc] = 0x38383838u;
    if (lane == 0) invAX[loc] = 1.0f;
    return;
  }
  const uint4 raw = ldCsU4(reinterpret_cast<const uint4*>(x8 + (size_t)loc * 512u + lane * 16));
  const uint16_t sfPair = __ldg(sfX8 + (size_t)kb * (size_t)sfStride + (size_t)loc);
  const uint32_t scByte = ((lane & 3) < 2) ? (sfPair & 0xFFu) : ((sfPair >> 8) & 0xFFu);
  const float sf = gi4_ue8m0_f(scByte);
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[16];
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = gi4_e4m3x2_to_f2(words[i] & 0xFFFFu);
    const float2 b = gi4_e4m3x2_to_f2(words[i] >> 16);
    v[i * 4 + 0] = a.x * sf; v[i * 4 + 1] = a.y * sf;
    v[i * 4 + 2] = b.x * sf; v[i * 4 + 3] = b.y * sf;
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i * 4 + 0]), fabsf(v[i * 4 + 1])),
                       fmaxf(fabsf(v[i * 4 + 2]), fabsf(v[i * 4 + 3]))));
  }
  float rowMax = m;
#pragma unroll
  for (int o = 16; o; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(~0u, rowMax, o));
  const float aX = (rowMax > 0.f && isfinite(rowMax)) ? fmaxf(1e-6f, fminf(1536.f, 2688.f / rowMax)) : 1.0f;
  if (lane == 0) invAX[loc] = 1.0f / aX;
  const uint32_t code = mpfa_ue4m3_code(m * aX);
  const float invS = aX / mpfa_ue4m3_to_f(code);
  const uint32_t w0 = mpfa_pack_e2m1x8(v[0]*invS, v[1]*invS, v[2]*invS, v[3]*invS,
                                       v[4]*invS, v[5]*invS, v[6]*invS, v[7]*invS);
  const uint32_t w1 = mpfa_pack_e2m1x8(v[8]*invS, v[9]*invS, v[10]*invS, v[11]*invS,
                                       v[12]*invS, v[13]*invS, v[14]*invS, v[15]*invS);
  stCsU2(reinterpret_cast<uint2*>(x4 + (size_t)loc * 256u + lane * 8), make_uint2(w0, w1));
  const uint32_t c0 = code;
  const uint32_t c1 = __shfl_xor_sync(~0u, code, 1);
  const uint32_t c2 = __shfl_xor_sync(~0u, code, 2);
  const uint32_t c3 = __shfl_xor_sync(~0u, code, 3);
  if ((lane & 3) == 0)
    sfX4[(size_t)kb * (size_t)cntPad + (size_t)loc] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
#else
  (void)x8; (void)sfX8; (void)x4; (void)sfX4; (void)invAX; (void)cnt; (void)cntPad; (void)sfStride;
#endif
}

#if LF_GI4_NW8_ST2_SM12
static __global__ void __launch_bounds__(256, 2)
#else
static __global__ void __launch_bounds__(128, 2)
#endif
mx8GridInMpfa512Nv4St3K(const __grid_constant__ CUtensorMap tmX4, const __grid_constant__ CUtensorMap tmW4,
                        const uint32_t* __restrict__ sfX4, const uint32_t* __restrict__ sfW4,
                        const float* __restrict__ invAX, const float* __restrict__ dScaleW,
                        const float* __restrict__ gateBias,
                        uint8_t* __restrict__ qPack, uint8_t* __restrict__ qSf,
                        uint8_t* __restrict__ kPack, uint8_t* __restrict__ kSf,
                        uint8_t* __restrict__ vt8, uint8_t* __restrict__ sfV,
                        half* __restrict__ gOut,
                        int n, int nPad, FastDivU32 fdN, int heads, int Wd, float qScale,
                        size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf, int partMask) {
#if MX8G12_DEV
  const int t = (int)blockIdx.x;
  const int partTile = t >> 2;
  if (((partMask >> partTile) & 1) == 0) return;

#if LF_GI4_NW8_ST2_SM12
  constexpr int ST = 2, NK128 = 4, NW = 8, WM = 32, MT = 2, NT = 8;
#else
  constexpr int ST = 3, NK128 = 4, NW = 4, WM = 64, MT = 4, NT = 8;
#endif
  constexpr uint32_t A_B4 = 128u * 64u;
  constexpr uint32_t STG_B4 = 2u * A_B4;
  const int N = 4 * Wd;
#if LF_GI4_NW8_ST2_SM12
  extern __shared__ __align__(1024) uint8_t smraw1024[];
  uint8_t* smraw = smraw1024;
  const uint32_t s0 = su(smraw);
  const uint32_t pad = 0u;
#else
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
#endif
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_B4);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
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

  auto issue = [&](int k128) {
    const int s = k128 % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_B4), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_B4);
    tma2(st, &tmX4, fb, k128 * 64, loc0);
    tma2(st + A_B4, &tmW4, fb, k128 * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int k128 = 0; k128 < ST; ++k128) if (k128 < NK128) issue(k128);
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

#pragma unroll
  for (int k128 = 0; k128 < NK128; ++k128) {
    const int s = k128 % ST;
    if (tid == 0 && k128 >= 1 && k128 - 1 + ST < NK128) {
      mb_wait(bars + 8 * (ST + (k128 - 1) % ST), (uint32_t)(((k128 - 1) / ST) & 1));
      issue(k128 - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((k128 / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_B4), bT = aT + A_B4;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int kb = k128 * 2 + kk;
      const uint32_t* pA = sfX4 + (size_t)kb * (size_t)cntPad + (size_t)rA0;
      const uint32_t* pB = sfW4 + ((size_t)t * 8u + (size_t)kb) * 128u + (size_t)rB0;
      uint32_t sA[MT], sB[NT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = __ldg(pA + mt * 16);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = __ldg(pB + nt * 8);
      uint32_t bReg[NT][2];
      uint32_t aReg[2][4];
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
        for (int nt = 0; nt < NT; ++nt) gi4_mma(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= N) return;
  const int part = cBase / Wd;
  const int h = (cBase - part * Wd) >> 6;
  const float dsW = __ldg(dScaleW + part);
  bool badEpi = false;

  if (part == 0 || part == 1) {
    uint8_t* pDst = (part == 0) ? qPack : kPack;
    uint8_t* sDst = (part == 0) ? qSf : kSf;
    const float mul = (part == 0) ? (qScale * 0.125f) : 0.125f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int locBaseMt = loc0 + wm * WM + mt * 16;
#pragma unroll
      for (int halfRow = 0; halfRow < 2; ++halfRow) {
        const int loc = locBaseMt + g + halfRow * 8;
        if (loc >= cnt) continue;
        uint32_t r, colN;
        fdN.divmod((uint32_t)(qBase + (size_t)loc), r, colN);
        const size_t rh = (size_t)r * (size_t)heads + (size_t)h;
        uint8_t* dp = pDst + (rh * (size_t)nPad + (size_t)colN) * 32;
        uint8_t* sp = sDst + (rh * (size_t)nPad + (size_t)colN) * 4;
        if (colN >= (unsigned)n) {
          *reinterpret_cast<uint2*>(dp + tig * 8) = make_uint2(0, 0);
          sp[tig] = 0x00u;
          continue;
        }
        const float rowSc = __ldg(invAX + loc) * dsW;
        float v[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float f0 = (halfRow ? af[mt][j][2] : af[mt][j][0]) * rowSc;
          const float f1 = (halfRow ? af[mt][j][3] : af[mt][j][1]) * rowSc;
          badEpi |= !(isfinite(f0) && isfinite(f1));
          v[j * 2] = f0; v[j * 2 + 1] = f1;
        }
        mpfa_fwht64_lane16(v, lane, mul);
        float am = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) am = fmaxf(am, fabsf(v[e]));
        const uint32_t sc = mpfa_ue4m3_code(am);
        const float invS = 1.f / mpfa_ue4m3_to_f(sc);
        const uint32_t w0 = mpfa_pack_e2m1x8(v[0]*invS, v[1]*invS, v[2]*invS, v[3]*invS,
                                             v[4]*invS, v[5]*invS, v[6]*invS, v[7]*invS);
        const uint32_t w1 = mpfa_pack_e2m1x8(v[8]*invS, v[9]*invS, v[10]*invS, v[11]*invS,
                                             v[12]*invS, v[13]*invS, v[14]*invS, v[15]*invS);
        *reinterpret_cast<uint2*>(dp + tig * 8) = make_uint2(w0, w1);
        sp[tig] = (uint8_t)sc;
      }
    }
  } else if (part == 2) {
    const int tiles = nPad >> 5;
    uint8_t* OsV = sg + (size_t)warp * (16 * 72 * 2);
#pragma unroll
    for (int mp = 0; mp < (MT / 2); ++mp) {
      const int mt0 = mp * 2, mt1 = mt0 + 1;
      const int locTile = loc0 + wm * WM + mt0 * 16;
      if (locTile >= cnt) continue;
      uint32_t r, colBase;
      fdN.divmod((uint32_t)(qBase + (size_t)locTile), r, colBase);
      const unsigned tileIdx = colBase >> 5;
      const size_t rh = (size_t)r * (size_t)heads + (size_t)h;
      const bool liveR[4] = {
        (locTile + g < cnt) && (colBase + g < (unsigned)n),
        (locTile + g + 8 < cnt) && (colBase + g + 8 < (unsigned)n),
        (locTile + g + 16 < cnt) && (colBase + g + 16 < (unsigned)n),
        (locTile + g + 24 < cnt) && (colBase + g + 24 < (unsigned)n)
      };
      const float scR[4] = {
        liveR[0] ? (__ldg(invAX + locTile + g) * dsW) : 0.f,
        liveR[1] ? (__ldg(invAX + locTile + g + 8) * dsW) : 0.f,
        liveR[2] ? (__ldg(invAX + locTile + g + 16) * dsW) : 0.f,
        liveR[3] ? (__ldg(invAX + locTile + g + 24) * dsW) : 0.f
      };
      const int phys[4] = {
        mpfa_vt8_phys(g), mpfa_vt8_phys(g + 8), mpfa_vt8_phys(g + 16), mpfa_vt8_phys(g + 24)
      };
      uint8_t* vsOut = sfV + (rh * (size_t)tiles + tileIdx) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float vv[4][2] = {
          {af[mt0][j][0] * scR[0], af[mt0][j][1] * scR[0]},
          {af[mt0][j][2] * scR[1], af[mt0][j][3] * scR[1]},
          {af[mt1][j][0] * scR[2], af[mt1][j][1] * scR[2]},
          {af[mt1][j][2] * scR[3], af[mt1][j][3] * scR[3]}
        };
        float am0 = 0.f, am1 = 0.f;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          badEpi |= !(isfinite(vv[rr][0]) && isfinite(vv[rr][1]));
          am0 = fmaxf(am0, fabsf(vv[rr][0]));
          am1 = fmaxf(am1, fabsf(vv[rr][1]));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 4));  am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 4));
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 8));  am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 8));
        am0 = fmaxf(am0, __shfl_xor_sync(~0u, am0, 16)); am1 = fmaxf(am1, __shfl_xor_sync(~0u, am1, 16));
        const uint32_t sc0 = ue8m0Of(am0), sc1 = ue8m0Of(am1);
        const float inv0 = ue8m0Inv(sc0), inv1 = ue8m0Inv(sc1);
        const int d0 = j * 8 + tig * 2, d1 = d0 + 1;
        if (g == 0) { vsOut[d0] = (uint8_t)sc0; vsOut[d1] = (uint8_t)sc1; }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const __half2 h2 = __floats2half2_rn(vv[rr][0] * inv0, vv[rr][1] * inv1);
          uint32_t hu; memcpy(&hu, &h2, 4);
          const uint32_t q = mpfa_e4m3x2(hu);
          OsV[d0 * 32 + phys[rr]] = (uint8_t)(q & 0xFFu);
          OsV[d1 * 32 + phys[rr]] = (uint8_t)((q >> 8) & 0xFFu);
        }
      }
      __syncwarp();
      uint8_t* vOut = vt8 + (rh * (size_t)tiles + tileIdx) * 2048u;
#pragma unroll
      for (int u = lane; u < 128; u += 32) {
        stCsU4(reinterpret_cast<uint4*>(vOut + u * 16),
               *reinterpret_cast<const uint4*>(OsV + u * 16));
      }
      if (mp + 1 < (MT / 2)) __syncwarp();
    }
  } else {
    constexpr int LDO = 72;
    const int c8 = (lane & 7) * 8, rL = lane >> 3;
    const int gCol0 = cBase - 3 * Wd;
    half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int locBaseMt = loc0 + wm * WM + mt * 16;
      const bool live0 = (locBaseMt + g < cnt), live1 = (locBaseMt + g + 8 < cnt);
      const float sc0 = live0 ? (__ldg(invAX + locBaseMt + g) * dsW) : 0.f;
      const float sc1 = live1 ? (__ldg(invAX + locBaseMt + g + 8) * dsW) : 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + tig * 2;
        float f0 = af[mt][j][0] * sc0, f1 = af[mt][j][1] * sc0;
        float f2 = af[mt][j][2] * sc1, f3 = af[mt][j][3] * sc1;
        if (gateBias) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + gCol0 + col));
          f0 += gb.x; f1 += gb.y; f2 += gb.x; f3 += gb.y;
        }
        const __half2 h0 = __floats2half2_rn(f0, f1);
        const __half2 h1 = __floats2half2_rn(f2, f3);
        uint32_t u0, u1; memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
        if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
        if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
        *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
        *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
      }
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const int loc = locBaseMt + rr;
        if (loc < cnt) {
          uint32_t r, colN;
          fdN.divmod((uint32_t)(qBase + (size_t)loc), r, colN);
          if (colN < (unsigned)n) {
            stCsU4(reinterpret_cast<uint4*>(gOut + ((size_t)r * (size_t)n + colN) * (size_t)Wd + gCol0 + c8),
                   *reinterpret_cast<const uint4*>(Os + rr * LDO + c8));
          }
        }
      }
      if (mt < MT - 1) __syncwarp();
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX4; (void)tmW4; (void)sfX4; (void)sfW4; (void)invAX; (void)dScaleW; (void)gateBias;
  (void)qPack; (void)qSf; (void)kPack; (void)kSf; (void)vt8; (void)sfV; (void)gOut;
  (void)n; (void)nPad; (void)fdN; (void)heads; (void)Wd; (void)qScale;
  (void)qBase; (void)cnt; (void)cntPad; (void)ovf; (void)partMask;
#endif
}

bool nv4GiReady(cudaStream_t stream) {
  static std::array<std::atomic<int>, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  const int v = cache[dev].load(std::memory_order_acquire) - 1;
  if (v >= 0) return v != 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  int maj = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  if (maj < 12) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  void* tmaSym = nullptr;
  cudaDriverEntryPointQueryResult qr{};
#if CUDART_VERSION >= 12050
  const cudaError_t te = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &tmaSym, 12000, cudaEnableDefault, &qr);
#else
  const cudaError_t te = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &tmaSym, cudaEnableDefault, &qr);
#endif
  if (te != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  if (qr != cudaDriverEntryPointSuccess || !tmaSym) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, mx8GridInMpfa512Nv4St3K) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
#if LF_GI4_NW8_ST2_SM12
  if (a.binaryVersion < 120 || a.maxThreadsPerBlock < 256) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  const bool ok = cudaFuncSetAttribute(mx8GridInMpfa512Nv4St3K,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MPFA_GI4_SMEM2_NW8) == cudaSuccess;
#else
  if (a.binaryVersion < 120 || a.maxThreadsPerBlock < 128) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  const bool ok = cudaFuncSetAttribute(mx8GridInMpfa512Nv4St3K,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MPFA_GI4_SMEM3) == cudaSuccess;
#endif
  if (!ok) (void)cudaGetLastError();
  cache[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}
bool encodeWeightMapNv4(CUtensorMap* out, const uint8_t* w4) {
  return encode2D(out, w4, 256, 2048, 128u);
}
bool packWeightsNv4(const half* W, uint8_t* w4, uint32_t* sfW4, float* dScale, unsigned* amaxBits,
                    unsigned* ovf, cudaStream_t stream) {
  if (cudaMemsetAsync(amaxBits, 0, 4u * sizeof(unsigned), stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  gi4AmaxK<<<64, 256, 0, stream>>>(W, amaxBits);
  if (cudaGetLastError() != cudaSuccess) return false;
  gi4FinalizeAlphaK<<<1, 32, 0, stream>>>(amaxBits, dScale);
  if (cudaGetLastError() != cudaSuccess) return false;
  packGridInNv4K<<<(unsigned)((2048 * 8 + 255) / 256), 256, 0, stream>>>(W, w4, sfW4, dScale, ovf);
  return cudaGetLastError() == cudaSuccess;
}

template <bool TR>
static bool launchMpfaPairW(const P16* pair, const float* lnScale, const float* lnOffset,
                            const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias,
                            const mpfa12::Buffers& b, uint8_t* x8, uint16_t* sfX,
                            size_t r0, int rChunk, unsigned* ovf, cudaStream_t st,
                            const uint8_t* preX8, const uint16_t* preSfX8,
                            const CUtensorMap* tmW4, const uint32_t* sfW4,
                            const float* dScaleW4, uint8_t* x4,
                            uint32_t* sfX4, float* invAX4, int nv4Mask,
                            const uint32_t* preSfX4, const float* preInvAX4,
                            cudaError_t* launchErr) {
  if (launchErr) *launchErr = cudaSuccess;
  const int C = 512, Wd = b.heads * 64, N = 4 * Wd;
  const size_t prsPad = b.rows * (size_t)b.nPad;
  if (prsPad == 0) return true;
  if (prsPad > (size_t)0x7FFFFFFFu) return false;
  const int rChunkAligned = (rChunk & ~127) > 0 ? (rChunk & ~127) : 128;
  const int fullCnt = (int)std::min<size_t>((size_t)rChunkAligned, prsPad);
  const int tailCnt = (int)(prsPad % (size_t)rChunkAligned);
  CUtensorMap tmFull{}, tmTail{};
  if (!encode2D(&tmFull, x8, C, fullCnt)) return false;
  if (tailCnt > 0 && tailCnt != fullCnt && !encode2D(&tmTail, x8, C, tailCnt)) return false;
  const FastDivU32 fdN = makeFastDiv((uint32_t)b.nPad);
  const int nT = (N + 127) >> 7;
  const int allocPadPre = (rChunkAligned + 127) & ~127;
  const bool doNv4All = (nv4Mask == 0xF && tmW4 && sfW4 && dScaleW4 && x4 && sfX4 && invAX4 && nT == 16);
  const bool preHas4 = (preSfX4 != nullptr || preInvAX4 != nullptr);
  const bool prePair4 = (preSfX4 != nullptr && preInvAX4 != nullptr);
  int chIdx = 0;
  for (size_t q0 = 0; q0 < prsPad; q0 += (size_t)rChunkAligned, ++chIdx) {
    const int cnt = (int)std::min<size_t>((size_t)rChunkAligned, prsPad - q0);
    const int cntPad = (cnt + 127) & ~127;
    // Refuse preX8 when it carries NVFP4-packed rows (preHas4) unless all 4 projections run NVFP4 with paired metadata.
    const bool usePre = (preX8 != nullptr && preSfX8 != nullptr && b.biasWbT && b.biasOut) &&
                        (!preHas4 || (prePair4 && doNv4All));
    CUtensorMap tmXPre{};
    if (usePre && !encode2D(&tmXPre, const_cast<uint8_t*>(preX8 + q0 * (size_t)C), C, cnt)) return false;
    const CUtensorMap& tmX = usePre ? tmXPre : ((cnt == fullCnt) ? tmFull : tmTail);
    const uint16_t* sfXUse = usePre ? (preSfX8 + (size_t)chIdx * 8u * (size_t)allocPadPre) : sfX;
    if (!usePre) {
      if (b.biasWbT && b.biasOut) {
        lnQuantPairMpfaBias512H2K<TR><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
            pair, x8, sfX, lnScale, lnOffset, b.biasWbT, b.biasOut, b.heads, b.n, b.biasStride, b.biasSwap, b.biasScale,
            fdN, r0, q0, cnt, cntPad, ovf);
      } else {
        lnQuantPairMpfa512K<TR><<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
            pair, x8, sfX, lnScale, lnOffset, b.n, fdN, r0, q0, cnt, cntPad, ovf);
      }
      const cudaError_t lqErr = cudaGetLastError();
      if (lqErr != cudaSuccess) { if (launchErr) *launchErr = lqErr; return false; }
    }
    const bool doNv4 = (nv4Mask != 0 && tmW4 && sfW4 && dScaleW4 && x4 && sfX4 && invAX4 && nT == 16);
    if (doNv4) {
      const bool usePre4 = (usePre && prePair4 && nv4Mask == 0xF);
      const uint8_t* x4Use = x4;
      const uint32_t* sfX4Use = sfX4;
      const float* invAX4Use = invAX4;
      if (usePre4) {
        x4Use = preX8 + q0 * 256u;
        sfX4Use = preSfX4 + (size_t)chIdx * 8u * (size_t)allocPadPre;
        invAX4Use = preInvAX4 + q0;
      } else {
        const uint8_t* srcX8 = usePre ? (preX8 + q0 * (size_t)C) : x8;
        const int sfStr = usePre ? allocPadPre : cntPad;
        repackX8ToX4K<<<(unsigned)((cntPad + 7) / 8), 256, 0, st>>>(
            srcX8, sfXUse, x4, sfX4, invAX4, cnt, cntPad, sfStr);
        const cudaError_t rpErr = cudaGetLastError();
        if (rpErr != cudaSuccess) { if (launchErr) *launchErr = rpErr; return false; }
      }
      CUtensorMap tmX4{};
      if (!encode2D(&tmX4, x4Use, 256, cntPad, 128u)) return false;
#if LF_GI4_NW8_ST2_SM12
      mx8GridInMpfa512Nv4St3K<<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 256, MPFA_GI4_SMEM2_NW8, st>>>(
#else
      mx8GridInMpfa512Nv4St3K<<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, MPFA_GI4_SMEM3, st>>>(
#endif
          tmX4, *tmW4, sfX4Use, sfW4, invAX4Use, dScaleW4, gateBias,
          b.qPack, b.qSf, b.kPack, b.kSf, b.vt8, b.sfV, b.gOut,
          b.n, b.nPad, fdN, b.heads, Wd, b.qScale, q0, cnt, cntPad, ovf, nv4Mask);
      const cudaError_t nvErr = cudaGetLastError();
      if (nvErr != cudaSuccess) { if (launchErr) *launchErr = nvErr; return false; }
      if (nv4Mask != 0xF) {
        if (!tmW || !sfW) return false;
        mx8GridInMpfa512K<<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
            tmX, *tmW, sfXUse, sfW, gateBias, b.qPack, b.qSf, b.kPack, b.kSf, b.vt8, b.sfV, b.gOut,
            b.n, b.nPad, fdN, b.heads, Wd, b.qScale, q0, cnt, cntPad, ovf, nv4Mask ^ 0xF);
        const cudaError_t mErr = cudaGetLastError();
        if (mErr != cudaSuccess) { if (launchErr) *launchErr = mErr; return false; }
      }
    } else {
      if (!tmW || !sfW) return false;
      mx8GridInMpfa512K<<<dim3((unsigned)nT, (unsigned)(cntPad / 128)), 128, SMEM, st>>>(
          tmX, *tmW, sfXUse, sfW, gateBias, b.qPack, b.qSf, b.kPack, b.kSf, b.vt8, b.sfV, b.gOut,
          b.n, b.nPad, fdN, b.heads, Wd, b.qScale, q0, cnt, cntPad, ovf, 0xF);
      const cudaError_t mErr = cudaGetLastError();
      if (mErr != cudaSuccess) { if (launchErr) *launchErr = mErr; return false; }
    }
  }
  return true;
}

static bool raiseMpfaSmem(cudaStream_t stream) {
  static std::array<std::atomic<int>, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  const int v = cache[dev].load(std::memory_order_acquire) - 1;
  if (v >= 0) return v != 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, mx8GridInMpfa512K) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  if (a.binaryVersion < 120 || a.maxThreadsPerBlock < 128) {
    cache[dev].store(1, std::memory_order_release);
    return false;
  }
  const bool ok = cudaFuncSetAttribute(mx8GridInMpfa512K,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess;
  if (!ok) (void)cudaGetLastError();
  cache[dev].store(ok ? 2 : 1, std::memory_order_release);
  return ok;
}
}  // namespace mx8g12

namespace mpfa12 {
bool producerReady(cudaStream_t stream) {
  return mx8g12::raiseMpfaSmem(stream);
}
bool launchGridInPairMpfa(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                          const void* tmWPtr, const uint16_t* sfW, const float* gateBias,
                          const Buffers& b, uint8_t* x8, uint16_t* sfX,
                          size_t r0, int rChunk, unsigned* ovf, cudaStream_t stream,
                          const uint8_t* preX8, const uint16_t* preSfX8,
                          const void* tmW4Ptr, const uint32_t* sfW4,
                          const float* dScaleW4, uint8_t* x4,
                          uint32_t* sfX4, float* invAX4, int nv4Mask,
                          const uint32_t* preSfX4, const float* preInvAX4,
                          cudaError_t* launchErr) {
  if (launchErr) *launchErr = cudaSuccess;
  if (!pairP16 || !lnScale || !lnOffset || !x8 || !sfX) return false;
  const CUtensorMap* tmW = reinterpret_cast<const CUtensorMap*>(tmWPtr);
  const CUtensorMap* tmW4 = reinterpret_cast<const CUtensorMap*>(tmW4Ptr);
  const bool doNv4All = (nv4Mask == 0xF && tmW4 && sfW4 && dScaleW4 && x4 && sfX4 && invAX4 && b.heads == 8);
  if (!doNv4All && (!tmW || !sfW)) return false;
  if (!mx8g12::raiseMpfaSmem(stream)) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  return tr ? mx8g12::launchMpfaPairW<true>(pair, lnScale, lnOffset, tmW, sfW, gateBias, b, x8, sfX, r0, rChunk, ovf, stream, preX8, preSfX8, tmW4, sfW4, dScaleW4, x4, sfX4, invAX4, nv4Mask, preSfX4, preInvAX4, launchErr)
            : mx8g12::launchMpfaPairW<false>(pair, lnScale, lnOffset, tmW, sfW, gateBias, b, x8, sfX, r0, rChunk, ovf, stream, preX8, preSfX8, tmW4, sfW4, dScaleW4, x4, sfX4, invAX4, nv4Mask, preSfX4, preInvAX4, launchErr);
}
}  // namespace mpfa12
namespace mx8g12 {
#endif

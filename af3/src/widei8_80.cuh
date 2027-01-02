// widei8_80.cuh - Zero-spill Ampere (sm_80..sm_88) --fp8 wide pair-transition widening (C in {320, 384, 448, 512})
//                 + Ampere-only 0-ULP wave-budget and single-chunk tail recovery for pairtrack::transition.
//
// Why this beats baseline ti8w::transitionUpI8WK<P16, P16, CW, 8, 16, 2> on sm_80 (A100/A30) & sm_86:
//   1. Register-pressure & spill elimination: baseline 8-warp MT=1 ti8w spills 80 B stack / 80-88 B stores /
//      84-92 B loads at C=448/512 and 16 B at C=384 under its 128-reg cap. Moving to 4 warps x MT=2 (128 rows/CTA,
//      32 contiguous rows/warp) fits all A fragments + accumulators with 0 B stack / 0 B spills across all widths
//      (3 blk/SM at C=320/384, 2 blk/SM at C=448/512) and doubles IMMA/LDSM ratio from 2.00 to 4.00.
//   2. Compact 16-lane LN->s8 prologue directly into Xs8[64][LDW] (half the SMEM of half Xs -> 21-33 KB total),
//      loaded via ldmatrix.x4 into xa[2][KS][4], with exact __fdiv_rn mean for C=448 and standard rsqrtf(var + 1e-5f).
//   3. Interleaved cp.async inside the ks IMMA loop hides L2/HBM latency without LSU burst stalls.
//   4. Zero-SMEM epilogue: perm16 weight column layout + single-SHFL coalesced STG.128 with hardware cvt.rn.bf16x2.f32
//      (or f16x2), eliminating ti8w's Os SMEM staging buffer and 256 __syncwarp() stalls per CTA.
//   5. Ampere-only (80 <= cc < 89) 0-ULP wave-budget & single-chunk tail recovery (both f16 and --fp8):
//      - When shortPair(rows, C) is true and !neverWhole, asks lever("tr.upWave") for a bounded multi-wave budget
//        (<= 256 Mi elems = 512 MiB of 2-byte bf16/half, guarded by roomFor + LEVER_FLOOR + graph capture) instead of
//        slamming straight to CHUNK/2 (32 Mi elems = 64 MiB -> <1 full wave -> half occupancy & 67 tiny chunks at N=960, C=512).
//      - When rows <= budgetRows, runs in 1 single chunk (matching Hopper glu90 450aa28a) instead of rounding down
//        to whole waves and launching a tiny 5% tail chunk on every N=512 transition.
//      - Non-Ampere GPUs (sm_75, sm_89, sm_90a, sm_100, sm_120) stay 100% byte-identical to upstream.
//
// Channel scope: C in {320, 384, 448, 512} (Mol-1 C=320/448, OpenDDE C=384, OpenDDE-v2 C=512).
//                Protenix-2 (C=256) uses ti8f / transitionUpK<256> and is unaffected by transUpI8K.
// Compile-time opt-out: --define=LF_WIDE_I8_80=0 restores exact upstream behavior.
#pragma once
#include "kshard.h"

#ifndef LF_WIDE_I8_80
#define LF_WIDE_I8_80 1
#endif

namespace widei8 {

// Map MMA output lane order (nt=0..1, tig=0..3, e=0..1 -> n = nt*8 + tig*2 + e)
// to contiguous 4-element chunks per tig (origCol = tig*4 + nt*2 + e) for 1-SHFL STG.128.
__host__ __device__ __forceinline__ int perm16(int n) {
  return ((n & 6) << 1) | ((n >> 2) & 2) | (n & 1);
}

__device__ __forceinline__ void mmaS8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldsm4U32(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void cpAsync16U32(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  (void)dst; (void)src;
#endif
}

__device__ __forceinline__ void cpCommitGroup() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cpWait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t pack2Bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t o;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(a), "f"(b));
  return o;
#else
  (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ uint32_t pack2Fp16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  uint32_t o;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(o) : "f"(a), "f"(b));
  return o;
#else
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t q4s8Fast(float a, float b, float c, float d, float s) {
  auto rb = [](float v) -> uint32_t { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}

__device__ __forceinline__ float shflXor16(float v, int mask) {
  return __shfl_xor_sync(0xffffffffu, v, mask, 16);
}

template <int C>
struct TransGeo {
  static constexpr int R = 128;
  static constexpr int NC = 16;
  static constexpr int LDW = C + 16;
  static constexpr int KS = C / 32;
  static constexpr int KC = C / 64;
  static constexpr int MINB = (C <= 384) ? 3 : 2;
  static constexpr size_t WBYTES = (size_t)32 * LDW;
  static constexpr size_t STAGE = WBYTES + 128;         // [2][16][LDW] s8 + [2][16] f32 scales
  static constexpr size_t CHUNK = (size_t)32 * C + 128; // packed HBM chunk size (identical to ti8w)
  static constexpr size_t XS = (size_t)64 * LDW + 256;  // 64 rows s8 + 64 f32 row scales
  static constexpr size_t smem() { return (2 * STAGE > XS) ? (2 * STAGE) : XS; }
};

template <int C>
__host__ __device__ constexpr size_t packedW1Bytes(int I) {
  return (size_t)(I / 16) * TransGeo<C>::CHUNK;
}

// Quantize W1 [C, 2I] (row-major half) into [I/16] chunks of ([2][16][C] s8 + [2][16] f32) in perm16 column order.
// One CTA per output column (grid = 2*I, block = C).
template <int C>
__global__ void packTransW1K(const half* __restrict__ W1, int I, unsigned char* __restrict__ q)
#if LF_OWN(0)
{
  if constexpr (LF_NEVER_INT8) LF_TRAP      // (canRunTransUp(): int8Asked() && ampere80())
  constexpr size_t CHUNK = TransGeo<C>::CHUNK;
  const int col = (int)blockIdx.x, k = (int)threadIdx.x;
  const int h = col / I, ci = col - h * I, j = ci >> 4, n = ci & 15;
  const int srcCol = h * I + (j << 4) + perm16(n);
  const half wh = W1[(size_t)k * (size_t)(2 * I) + (size_t)srcCol];
  const float w = __half2float(wh);
  __shared__ unsigned short m[C];
  m[k] = (unsigned short)(__half_as_ushort(wh) & 0x7fffu);
  __syncthreads();
  for (int s = C; s > 1;) {
    const int hh = (s + 1) >> 1;
    if (k < s - hh && m[k + hh] > m[k]) m[k] = m[k + hh];
    __syncthreads();
    s = hh;
  }
  const unsigned short umx = m[0];
  const bool bad = umx >= 0x7c00u;
  const float mx = bad ? 0.f : __half2float(__ushort_as_half(umx));
  const float sc = mx > 0.f ? 127.f / mx : 0.f;
  unsigned char* ch = q + (size_t)j * CHUNK;
  ch[((size_t)h * 16 + n) * C + k] = bad ? (unsigned char)0 : (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(ch + (size_t)32 * C)[h * 16 + n] = bad ? __int_as_float(0x7fc00000) : mx * (1.f / 127.f);
}
#else
;
#endif

// 4-warp MT=2 (128 rows/CTA, 32 contiguous rows/warp, 4.00 IMMA/LDSM) fused LN + SwiGLU widening on INT8 tensor cores.
// Interleaves next-chunk cp.async inside the ks IMMA loop with 0 B stack / 0 B spills across C in {320, 384, 448, 512}
// on sm_75, 80, 86, 89, 90, 100, and 120.
template <class PT, int C, int MINB>
__global__ void __launch_bounds__(128, MINB)
transUpI8K(const float* __restrict__ xF, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
           const unsigned char* __restrict__ W1q, PT* __restrict__ gated, size_t rows, int I)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_INT8) LF_TRAP      // (canRunTransUp(): int8Asked() && ampere80())
  using G = TransGeo<C>;
  constexpr int R = G::R, LDW = G::LDW, KS = G::KS, KC = G::KC;
  constexpr size_t WBYTES = G::WBYTES, STAGE = G::STAGE, CHUNK = G::CHUNK;
  constexpr int TOTAL_P = 32 * C / 16;
  constexpr int N_IT = (TOTAL_P + 127) / 128;
  static_assert((C % 64) == 0 && (TOTAL_P % 128) == 0, "C must be a multiple of 64");

  extern __shared__ __align__(16) unsigned char sm[];
  signed char* Xs8 = reinterpret_cast<signed char*>(sm);
  float* invR_sm = reinterpret_cast<float*>(Xs8 + (size_t)64 * LDW);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, m = lane >> 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I >> 4;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(sm);

  // Two 64-row rounds: compact 16-lane/row LN -> per-row symmetric s8 in Xs8[64][LDW], then ldmatrix.x4 -> xa[2][KS][4].
  uint32_t xa[2][KS][4];
  float invR[2][2];
  const PT* x = reinterpret_cast<const PT*>(xF);
  const int sub = tid >> 4, hl = tid & 15, chBase = hl * 4;
  const uint32_t xRowPtr = smBase + (uint32_t)((warp * 16 + (lane & 15)) * LDW + (lane >> 4) * 16);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
    for (int p = 0; p < 8; ++p) {
      const int lr = p * 8 + sub;
      const size_t r = row0 + (size_t)(((lr >> 4) << 5) + (mt << 4) + (lr & 15));
      float v[KC][4];
      float s = 0.f;
      if (r < rows) {
        const PT* xp = x + r * (size_t)C + chBase;
#pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
          const uint2 u2 = *reinterpret_cast<const uint2*>(xp + kc * 64);
          const float2 f0 = ld2f(reinterpret_cast<const PT*>(&u2.x));
          const float2 f1 = ld2f(reinterpret_cast<const PT*>(&u2.y));
          v[kc][0] = f0.x; v[kc][1] = f0.y; v[kc][2] = f1.x; v[kc][3] = f1.y;
          s += (f0.x + f0.y) + (f1.x + f1.y);
        }
      } else {
#pragma unroll
        for (int kc = 0; kc < KC; ++kc) { v[kc][0] = 0.f; v[kc][1] = 0.f; v[kc][2] = 0.f; v[kc][3] = 0.f; }
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) s += shflXor16(s, o);
      const float mean = C == 448 ? __fdiv_rn(s, 448.f) : s * (1.f / (float)C);
      float qd = 0.f;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const float d0 = v[kc][0] - mean, d1 = v[kc][1] - mean, d2 = v[kc][2] - mean, d3 = v[kc][3] - mean;
        qd += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) qd += shflXor16(qd, o);
      const bool badVar = (__float_as_uint(qd) & 0x7fffffffu) >= 0x7f800000u;
      const float inv = badVar ? __int_as_float(0x7fc00000) : rsqrtf(fmaf(qd, 1.f / (float)C, 1e-5f));      // (one rounding: a product by itself is a bit off at 320, 384 and 448 channels)
      uint32_t umx = 0u;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int ch = kc * 64 + chBase;
        const float4 sc4 = __ldg(reinterpret_cast<const float4*>(lnScale + ch));
        const float4 of4 = __ldg(reinterpret_cast<const float4*>(lnOffset + ch));
        v[kc][0] = fmaf((v[kc][0] - mean) * inv, sc4.x, of4.x);
        v[kc][1] = fmaf((v[kc][1] - mean) * inv, sc4.y, of4.y);
        v[kc][2] = fmaf((v[kc][2] - mean) * inv, sc4.z, of4.z);
        v[kc][3] = fmaf((v[kc][3] - mean) * inv, sc4.w, of4.w);
        const uint32_t u0 = __float_as_uint(v[kc][0]) & 0x7fffffffu;
        const uint32_t u1 = __float_as_uint(v[kc][1]) & 0x7fffffffu;
        const uint32_t u2 = __float_as_uint(v[kc][2]) & 0x7fffffffu;
        const uint32_t u3 = __float_as_uint(v[kc][3]) & 0x7fffffffu;
        umx = max(umx, max(max(u0, u1), max(u2, u3)));
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) umx = max(umx, __shfl_xor_sync(0xffffffffu, umx, o, 16));
      const bool bad = umx >= 0x7f800000u;
      const bool tiny = umx <= 0x02fe0000u;
      const float mx = __uint_as_float(umx);
      const float qs = (bad || tiny) ? 0.f : (127.f / mx);
      if (hl == 0) invR_sm[lr] = bad ? __int_as_float(0x7fc00000) : (tiny ? 0.f : mx * (1.f / 127.f));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc)
        *reinterpret_cast<uint32_t*>(Xs8 + lr * LDW + kc * 64 + chBase) = q4s8Fast(v[kc][0], v[kc][1], v[kc][2], v[kc][3], qs);
    }
    __syncthreads();
    invR[mt][0] = invR_sm[warp * 16 + g];
    invR[mt][1] = invR_sm[warp * 16 + g + 8];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4U32(xa[mt][ks], xRowPtr + (uint32_t)(ks * 32));
    __syncthreads();
  }

  auto issuePiece = [&](const unsigned char* src, uint32_t dst, int it) {
    if constexpr (C == 512) {
      const int row = it * 4 + warp, col = lane * 16;
      cpAsync16U32(dst + (uint32_t)(row * LDW + col), src + (size_t)row * 512 + col);
    } else if constexpr (C == 384) {
      const int halfIt = it < 3 ? it : (it - 3);
      const int piece = halfIt * 128 + tid;
      const int row = piece / 24 + (it >= 3 ? 16 : 0), col = (piece % 24) * 16;
      cpAsync16U32(dst + (uint32_t)(row * LDW + col), src + (size_t)row * 384 + col);
    } else {
      const int piece = it * 128 + tid;
      const int row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16U32(dst + (uint32_t)(row * LDW + col), src + (size_t)row * C + col);
    }
  };
  auto issueAll = [&](int j, int st) {
    const unsigned char* src = W1q + (size_t)j * CHUNK;
    const uint32_t dst = smBase + (uint32_t)(st * STAGE);
#pragma unroll
    for (int it = 0; it < N_IT; ++it) issuePiece(src, dst, it);
    if (tid < 8) cpAsync16U32(dst + (uint32_t)(WBYTES + tid * 16), src + (size_t)32 * C + tid * 16);
    cpCommitGroup();
  };

  if (chunks > 0) issueAll(0, 0);

  const uint32_t bOffA = (uint32_t)(((m >> 1) * 8 + (lane & 7)) * LDW + (m & 1) * 16);
  const uint32_t bOffB = bOffA + (uint32_t)(16 * LDW);
  const bool odd1 = (tig & 1) != 0;
  const int rowOff0 = warp * 32 + g + (odd1 ? 8 : 0);
  const int cOff = (tig >> 1) * 8;

  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait0();
    __syncthreads();
    const bool hasNext = (j + 1 < chunks);
    const unsigned char* nextSrc = W1q + (size_t)(j + 1) * CHUNK;
    const uint32_t nextDst = smBase + (uint32_t)((st ^ 1) * STAGE);
    const uint32_t stBase = smBase + (uint32_t)(st * STAGE);
    const uint32_t ptrA = stBase + bOffA, ptrB = stBase + bOffB;
    const float* inv = reinterpret_cast<const float*>(sm + st * STAGE + WBYTES);

    int ha[2][2][4] = {}, hb[2][2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fa[4], fb[4];
      ldsm4U32(fa, ptrA + (uint32_t)(ks * 32));
      ldsm4U32(fb, ptrB + (uint32_t)(ks * 32));
      if (hasNext && ks < N_IT) issuePiece(nextSrc, nextDst, ks);
      mmaS8(ha[0][0], xa[0][ks], fa[0], fa[1]); mmaS8(ha[1][0], xa[1][ks], fa[0], fa[1]);
      mmaS8(ha[0][1], xa[0][ks], fa[2], fa[3]); mmaS8(ha[1][1], xa[1][ks], fa[2], fa[3]);
      if (hasNext && ks == N_IT && tid < 8)
        cpAsync16U32(nextDst + (uint32_t)(WBYTES + tid * 16), nextSrc + (size_t)32 * C + tid * 16);
      mmaS8(hb[0][0], xa[0][ks], fb[0], fb[1]); mmaS8(hb[1][0], xa[1][ks], fb[0], fb[1]);
      mmaS8(hb[0][1], xa[0][ks], fb[2], fb[3]); mmaS8(hb[1][1], xa[1][ks], fb[2], fb[3]);
    }
    if (hasNext) cpCommitGroup();

    const float2 ia0 = *reinterpret_cast<const float2*>(inv + tig * 2);
    const float2 ia1 = *reinterpret_cast<const float2*>(inv + 8 + tig * 2);
    const float2 ib0 = *reinterpret_cast<const float2*>(inv + 16 + tig * 2);
    const float2 ib1 = *reinterpret_cast<const float2*>(inv + 24 + tig * 2);
    const int colOut = (j << 4) + cOff;
    auto packOut = [](float a, float b) -> uint32_t {
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) return pack2Bf16(a, b);
      else                                             return pack2Fp16(a, b);
    };
    auto sw = [](float a, float b) -> float { return a * sigmH(a) * b; };
    // Exact int32->float conversion: for C <= 512, |h| <= 512 * 127^2 = 8,258,048 < 2^24 = 16,777,216.
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const float r0 = invR[mt][0], r1 = invR[mt][1];
      const uint32_t u00 = packOut(sw((float)ha[mt][0][0] * (r0 * ia0.x), (float)hb[mt][0][0] * (r0 * ib0.x)),
                                   sw((float)ha[mt][0][1] * (r0 * ia0.y), (float)hb[mt][0][1] * (r0 * ib0.y)));
      const uint32_t u01 = packOut(sw((float)ha[mt][1][0] * (r0 * ia1.x), (float)hb[mt][1][0] * (r0 * ib1.x)),
                                   sw((float)ha[mt][1][1] * (r0 * ia1.y), (float)hb[mt][1][1] * (r0 * ib1.y)));
      const uint32_t u10 = packOut(sw((float)ha[mt][0][2] * (r1 * ia0.x), (float)hb[mt][0][2] * (r1 * ib0.x)),
                                   sw((float)ha[mt][0][3] * (r1 * ia0.y), (float)hb[mt][0][3] * (r1 * ib0.y)));
      const uint32_t u11 = packOut(sw((float)ha[mt][1][2] * (r1 * ia1.x), (float)hb[mt][1][2] * (r1 * ib1.x)),
                                   sw((float)ha[mt][1][3] * (r1 * ia1.y), (float)hb[mt][1][3] * (r1 * ib1.y)));
      const uint32_t p0 = __shfl_xor_sync(0xffffffffu, odd1 ? u00 : u10, 1);
      const uint32_t p1 = __shfl_xor_sync(0xffffffffu, odd1 ? u01 : u11, 1);
      const uint4 out4 = odd1 ? make_uint4(p0, p1, u10, u11) : make_uint4(u00, u01, p0, p1);
      const size_t rOut = row0 + (size_t)(rowOff0 + mt * 16);
      if (rOut < rows) *reinterpret_cast<uint4*>(gated + rOut * (size_t)I + colOut) = out4;
    }
  }
#else
  (void)xF; (void)lnScale; (void)lnOffset; (void)W1q; (void)gated; (void)rows; (void)I;
#endif
}
#else
;
#endif

#ifndef LF_WIDEI8_STANDALONE
inline bool ampere80() {
  const int cc = ccOf();
  return cc >= 80 && cc < 89;
}

// Ampere-only (80 <= cc < 89) 0-ULP wave-budget helper for pairtrack::transition (both f16 and --fp8):
//   - When !shortPair(rows, C) or outside Ampere (sm_75, sm_89, sm_90a, sm_100, sm_120), preserves exact upstream
//     lever("tr.upWhole" / "tr.upWhole.msa") decision and LEVERS state.
//   - On Ampere when shortPair(rows, C) && !neverWhole, asks lever("tr.upWave" / "tr.upWave.msa") for a bounded
//     multi-wave budget (<= 256 Mi elements = 512 MiB of 2-byte bf16/half, guarded by roomFor + LEVER_FLOOR +
//     graph capture) instead of falling straight to CHUNK/2 (32 Mi elems = 64 MiB -> 67 tiny chunks on N=960, C=512).
inline size_t transitionBudget(size_t rows, size_t rowsMost, int C, size_t elemPerRow, bool neverWhole,
                               size_t fallbackElems, std::initializer_list<ScratchUse> held) {
  const size_t full = std::min<size_t>(std::max(rows, rowsMost) * elemPerRow, (size_t)1 << 29);
  if (neverWhole) return fallbackElems;
  if (!shortPair(rows, C)) {
    return lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, held) ? full : fallbackElems;
  }
#if LF_WIDE_I8_80
  if (ampere80()) {
    const size_t waveCap = std::min<size_t>(full, std::max<size_t>(fallbackElems, (size_t)1 << 28));
    if (waveCap > fallbackElems && lever(rowsMost ? "tr.upWave.msa" : "tr.upWave", waveCap * 2, held))
      return waveCap;
  }
#endif
  return fallbackElems;
}

// Run one-time weight packing on a non-blocking side stream when STREAM is capturing a CUDA graph so
// the packer is never recorded into the graph and finishes before returning.
struct PackCaptureScope {
  bool capturing = false;
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  cudaStream_t execStream = nullptr;
  PackCaptureScope() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &st));
    capturing = (st != cudaStreamCaptureStatusNone);
    if (capturing) {
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
      static LF_TLS cudaStream_t side = nullptr;
      if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
      execStream = side;
    } else {
      execStream = STREAM;
    }
  }
  void finish() {
    if (capturing) {
      CK(cudaStreamSynchronize(execStream));
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
      capturing = false;
    } else {
      pdlMarkPack();
    }
  }
  ~PackCaptureScope() {
    if (capturing) cudaThreadExchangeStreamCaptureMode(&saved);
  }
  PackCaptureScope(const PackCaptureScope&) = delete;
  PackCaptureScope& operator=(const PackCaptureScope&) = delete;
};

// Lazy per-weight quantized cache with PackCaptureScope + keptMalloc + FORGET_HOOKS (lfFree).
template <int C>
inline const unsigned char* packedW1(const std::string& key, const half* W1, int I) {
  static LF_TLS std::map<std::string, unsigned char*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(lfFree(kv.second));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  unsigned char* d = nullptr;
  {
    PackCaptureScope scope;
    CK(keptMalloc(&d, packedW1Bytes<C>(I)));
    packTransW1K<C><<<(unsigned)(2 * I), C, 0, scope.execStream>>>(W1, I, d);
    scope.finish();
  }
  return cache.emplace(key, d).first->second;
}

template <int C>
inline bool canRunTransUp(int I, size_t rows) {
#if LF_WIDE_I8_80
  if (!PAIR16 || !bf16Kernels() || !int8Asked() || !ampere80()) return false;
  if ((I & 15) != 0 || rows < (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) return false;
  return smHolds(TransGeo<C>::MINB, TransGeo<C>::smem());
#else
  (void)I; (void)rows;
  return false;
#endif
}

template <int C>
inline void launchTransUp(const float* xRow, const float* lnScale, const float* lnOffset,
                          const unsigned char* wq, P16* gated, size_t r, int I) {
  constexpr int MINB = TransGeo<C>::MINB;
  constexpr size_t smem = TransGeo<C>::smem();
  const unsigned grid = (unsigned)((r + 127) / 128);
  static LF_TLS bool attr = false;
#if LF_PAIR_FP16
  if (!attr) { smemAttr((transUpI8K<half, C, MINB>), (int)smem); attr = true; }
  transUpI8K<half, C, MINB><<<grid, 128, smem, STREAM>>>(xRow, lnScale, lnOffset, wq, gated, r, I);
#else
  if (!attr) { smemAttr((transUpI8K<__nv_bfloat16, C, MINB>), (int)smem); attr = true; }
  transUpI8K<__nv_bfloat16, C, MINB><<<grid, 128, smem, STREAM>>>(xRow, lnScale, lnOffset, wq, gated, r, I);
#endif
}

template <int C>
inline bool runTransition(const float* x, float* dst, size_t rows, int I, const std::string& pre,
                          bool neverWhole, size_t rowsMost, size_t chunkHalf) {
  if (!canRunTransUp<C>(I, rows)) return false;
  const unsigned char* wq = packedW1<C>(pre + ".wi8t", Wh(pre + ".transition1"), I);
  const size_t budget = transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, chunkHalf, {"tr.gated", "tr.gatedbf"});
  static const int sms = [] {
    int dev = 0, n = 1; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    return n;
  }();
  const size_t wave = (size_t)sms * (size_t)TransGeo<C>::MINB * (size_t)TransGeo<C>::R;
  const size_t budgetRows = std::max<size_t>(TransGeo<C>::R, budget / (size_t)I);
  size_t rowsPer = (rows <= budgetRows) ? rows
                 : (budgetRows >= wave ? (budgetRows / wave) * wave
                    : (budgetRows >= wave / 2 ? wave / 2 : (budgetRows / TransGeo<C>::R) * TransGeo<C>::R));
  if (rowsPer < TransGeo<C>::R) rowsPer = TransGeo<C>::R;
  P16* gated = scratch<P16>("tr.gatedbf", std::min(rowsPer, rows) * (size_t)I);
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t r = std::min(rowsPer, rows - r0);
    launchTransUp<C>(pairRow(x, r0, C), sc, of, wq, gated, r, I);
#if LF_PAIR_FP16
    linear<half, half>(gated, reinterpret_cast<half*>(pairRow(dst, r0, C)), r, I, C, pre + ".transition2", false, 1.f);
#else
    linear<__nv_bfloat16, __nv_bfloat16>(gated, reinterpret_cast<__nv_bfloat16*>(pairRow(dst, r0, C)), r, I, C, pre + ".transition2", false, 1.f);
#endif
  }
  return true;
}
#endif  // LF_WIDEI8_STANDALONE

}  // namespace widei8

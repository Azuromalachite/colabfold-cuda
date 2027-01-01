// diffi4.cuh - Ampere (sm_80..sm_88) INT4 (m16n8k64.s4.s4.s32) RHad256 diffusion FFN engine.
//
// Discovered via Bitter Lesson Marathon Round 15 (48,978 real-data GPU tensor evals, 2e7z -> unseen 1sx3)
// and verified end-to-end across all 5 samples on OpenBind-0 (1sx3 & 2e7z):
//   - Keeping QKVg & Out in INT8 RHad256 while running SwiGLU Up (768->3072->1536) and Down (1536->768)
//     in signed 4-bit INT4 (BK=128, exact same 48 KB SMEM ring as BK=64 INT8!) with ZERO calibration
//     (pure orthonormal H_256 + MSE-optimal Gaussian clip):
//       1sx3 R=1 S=5 (s0..s4): 5/5 beat INT8 HAD256 on pTM/ipTM/ranking; CA-RMSD mean 0.482 A (max 0.654 A)
//       2e7z R=1 S=5 (s0..s4): 5/5 beat INT8 HAD256 on pTM/ipTM/ranking; CA-RMSD mean 0.213 A (max 0.249 A)
//   - 0 B spills (STACK:0 LOCAL:0) on every kernel, LDD_LIBCUDA=0, CUDA-Graph safe, NaN-safe.
//   - Default OFF (LF_DIFF_I4_RHAD256=0). Default mask=12 (Up + Down FFN only).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <tuple>
#include "diffi8.cuh"

#ifndef LF_DIFF_I4_RHAD256
#define LF_DIFF_I4_RHAD256 0
#endif

namespace diffi4 {

#define DI4_DEV __device__ __forceinline__

// Signed 4-bit [-8..7] round-to-nearest-even packers (nibble 0 in bits 0..3).
DI4_DEV uint16_t packS4x4(float a, float b, float c, float d, float qSc) {
  auto qn = [qSc](float v) -> uint16_t { return (uint16_t)(max(-8, min(7, __float2int_rn(v * qSc))) & 0xF); };
  return (uint16_t)(qn(a) | (qn(b) << 4) | (qn(c) << 8) | (qn(d) << 12));
}
DI4_DEV uint32_t packS4x8(const float (&v)[8], float qSc) {
  uint32_t r = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = max(-8, min(7, __float2int_rn(v[i] * qSc)));
    r |= (uint32_t)(q & 0xFu) << (i * 4);
  }
  return r;
}
DI4_DEV uint32_t packS4x8_h2(const uint4& u, float qSc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
  const float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
  return packS4x8(fv, qSc);
}

#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
DI4_DEV void mmaS4(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
DI4_DEV void mmaS4(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
#endif

struct Cfg {
  int mask = 12;     // default 12 = Up (8) + Down (4) FFN only; bit0=qkvg, bit1=out
  float clipQ = 0.85f, clipU = 0.80f, clipO = 0.80f, clipD = 0.75f;
};
inline const Cfg& cfg() {
  static const Cfg c = [] {
    Cfg x;
    if (const char* s = std::getenv("DIFFI4_MASK")) x.mask = std::atoi(s);
    if (const char* s = std::getenv("DIFFI4_CLIP_U")) { float v = (float)std::atof(s); if (v > 0.2f && v <= 1.0f) x.clipU = v; }
    if (const char* s = std::getenv("DIFFI4_CLIP_D")) { float v = (float)std::atof(s); if (v > 0.2f && v <= 1.0f) x.clipD = v; }
    return x;
  }();
  return c;
}

// One-time weight packer: W [K, N] row-major half -> w4 [N, K/2] signed s4 + wSc [N] (rmx * clipW / 7.5).
// Applies exact orthonormal H_256 along K (2 passes, 0 B spills, static-safe for ksharded builds).
template <bool SWIGLU>
__global__ void __launch_bounds__(256)
packWeightI4K(const half* __restrict__ W, uint8_t* __restrict__ w4, float* __restrict__ wSc,
              int K, int N, int I, float clipW)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  const int n = blockIdx.x;
  if (n >= N) return;
  int col = n;
  if constexpr (SWIGLU) {
    const int tile = n / 128, wcol = (n % 128) / 64, r = n % 64;
    const int h = tile * 64 + wcol * 32 + (r & 31);
    col = (r < 32) ? h : (I + h);
  }
  const int tid = threadIdx.x;
  __shared__ float sW[256];
  __shared__ float sm[8];
  __shared__ int sBad;
  if (tid == 0) sBad = 0;
  __syncthreads();
  float mx = 0.f;
  int bad = 0;
  for (int k0 = 0; k0 < K; k0 += 256) {
    const float v = diffi8::wht256_cta256(__half2float(W[(size_t)(k0 + tid) * N + col]), tid, sW);
    if (!isfinite(v)) bad = 1;
    mx = fmaxf(mx, fabsf(v));
  }
  if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0) atomicOr(&sBad, 1);
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sm[tid] : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float rmx = sm[0] * clipW;
  const bool ok = (!sBad && rmx > 1e-30f && isfinite(rmx));
  const float qSc = ok ? (7.5f / rmx) : 0.f;
  if (tid == 0) wSc[n] = sBad ? __int_as_float(0x7fc00000) : (ok ? (rmx * (1.f / 7.5f)) : 0.f);
  uint32_t* dst32 = reinterpret_cast<uint32_t*>(w4 + (size_t)n * (K >> 1));
  for (int k0 = 0; k0 < K; k0 += 256) {
    const float v = diffi8::wht256_cta256(__half2float(W[(size_t)(k0 + tid) * N + col]), tid, sW);
    int q = ok ? max(-8, min(7, __float2int_rn(v * qSc))) : 0;
    uint32_t pack = (uint32_t)(q & 0xFu) << ((tid & 7) * 4);
    pack |= __shfl_xor_sync(0xffffffffu, pack, 1);
    pack |= __shfl_xor_sync(0xffffffffu, pack, 2);
    pack |= __shfl_xor_sync(0xffffffffu, pack, 4);
    if ((tid & 7) == 0) dst32[(k0 + tid) >> 3] = pack;
  }
#else
  (void)W; (void)w4; (void)wSc; (void)K; (void)N; (void)I; (void)clipW; __trap();
#endif
}
#else
;
#endif

// Cold FP32 Had256 INT4 fallback for extreme-magnitude (FP16 overflow), tiny (<1e-2), or non-finite rows.
// Marked static to prevent duplicate-definition link errors across kshard TUs (matching #2187).
static __device__ __noinline__ void quantRowI4F32Cold(const uint4* __restrict__ xr, uint8_t* __restrict__ out4,
                                                      float* __restrict__ outSc, int row, int K, int lane, float clipX) {
  const int n8 = K >> 3;
  float mx = 0.f, chk = 0.f;
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
    diffi8::wht256_lane8(fv, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) { chk += fv[j]; mx = fmaxf(mx, fabsf(fv[j])); }
  }
  const int bad = __any_sync(0xffffffffu, !isfinite(chk));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float rmx = mx * clipX;
  const bool ok = (!bad && rmx > 1e-30f && isfinite(rmx));
  const float qSc = ok ? (7.5f / rmx) : 0.f;
  if (lane == 0) outSc[row] = bad ? __int_as_float(0x7fc00000) : (ok ? (rmx * (1.f / 7.5f)) : 0.f);
  uint32_t* or4 = reinterpret_cast<uint32_t*>(out4 + (size_t)row * (K >> 1));
  for (int i = lane; i < n8; i += 32) {
    uint32_t q = 0u;
    if (ok) {
      const uint4 v = xr[i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
      diffi8::wht256_lane8(fv, lane);
      q = packS4x8(fv, qSc);
    }
    or4[i] = q;
  }
}

// Fast half2 zero-SMEM 1-warp/row FP16 -> signed INT4 (H_256 + clip) quantizer (matches quantRowI8K speed!).
template <int K>
__global__ void __launch_bounds__(128)
quantRowI4K(const half* __restrict__ x, uint8_t* __restrict__ out4, float* __restrict__ outSc, int rows, float clipX)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  static_assert(K % 256 == 0, "K multiple of 256");
  constexpr int VECS = K / 256;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
  uint4 v[VECS];
  __half2 mx2 = __float2half2_rn(0.f);
  __half2 chk = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    v[i] = xr[i * 32 + lane];
    diffi8::wht256_lane8_h2(v[i], lane);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&v[i].x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&v[i].y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&v[i].z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&v[i].w);
    chk = __hadd2(chk, __hadd2(__hadd2(h0, h1), __hadd2(h2, h3)));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3))));
  }
  const float2 cf = __half22float2(chk);
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (__any_sync(0xffffffffu, !isfinite(cf.x + cf.y)) || mx < 1e-2f) {
    quantRowI4F32Cold(xr, out4, outSc, row, K, lane, clipX);
    return;
  }
  const float rmx = mx * clipX;
  const bool ok = (rmx > 1e-30f && isfinite(rmx));
  const float qSc = ok ? (7.5f / rmx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (rmx * (1.f / 7.5f)) : 0.f;
  uint32_t* or4 = reinterpret_cast<uint32_t*>(out4 + (size_t)row * (K >> 1));
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    or4[i * 32 + lane] = ok ? packS4x8_h2(v[i], qSc) : 0u;
  }
#else
  (void)x; (void)out4; (void)outSc; (void)rows; (void)clipX; __trap();
#endif
}
#else
;
#endif

// Unified Ampere INT4 IMMA (m16n8k64.s4.s4.s32) GEMM (SWIGLU=false) & fused 2-branch SwiGLU Up (SWIGLU=true).
template <int BM, int BN, int WM, int WN, int ST, bool SWIGLU, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffI4K(const uint8_t* __restrict__ x, const float* __restrict__ xSc,
        const uint8_t* __restrict__ wt, const float* __restrict__ wSc,
        half* __restrict__ out, int rows, int K, int N, int ldy, float alpha, unsigned* ovf)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && LF_DIFF_I8_ARCH_OK
  constexpr int ROW_B = 64; // 64 bytes = 128 signed INT4 nibbles
  constexpr int NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * ROW_B);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16, NJ = WARP_N / 8;
  constexpr int NP = ((BM + BN) * 4) / NTHR;
  static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile multiples");
  static_assert(!SWIGLU || WARP_N == 64, "SwiGLU pairs 32a + 32b per warp");
  static_assert(((BM + BN) * 4) % NTHR == 0, "exact cp.async pieces");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smBase = diffi8::su32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int rowBytesG = K >> 1;
  const int kc = rowBytesG >> 6;
  const int c16 = tid & 3;
  uint32_t smDst[NP];
  const uint8_t* gPtr[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p, row = piece >> 2;
    smDst[p] = smBase + (uint32_t)diffi8::sw64(row, c16);
    if (row < BM) {
      const int r = m0 + row;
      valid[p] = (r < rows);
      gPtr[p] = x + (size_t)(valid[p] ? r : 0) * rowBytesG + (c16 << 4);
    } else {
      valid[p] = true;
      gPtr[p] = wt + (size_t)(n0 + row - BM) * rowBytesG + (c16 << 4);
    }
  }
  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueNext = [&]() {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      diffi8::cp16(smDst[p] + wrOff, gPtr[p], valid[p]);
      gPtr[p] += ROW_B;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  const uint32_t aSm0 = smBase + (uint32_t)diffi8::sw64(aRow0, aC16);
  const uint32_t aSm1 = smBase + (uint32_t)diffi8::sw64(aRow0, 2 + aC16);
  const uint32_t bSm0 = smBase + (uint32_t)(BM * ROW_B) + (uint32_t)diffi8::sw64(bRow0, bC16);
  const uint32_t bSm1 = smBase + (uint32_t)(BM * ROW_B) + (uint32_t)diffi8::sw64(bRow0, 2 + bC16);

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueNext(); diffi8::cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    diffi8::cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issueNext();
    diffi8::cp_commit();

    uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) diffi8::ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
    diffi8::ldsm4(b[0], bSm0 + rdOff);
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        diffi8::ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) diffi8::ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        diffi8::ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS4(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS4(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) diffi8::ldsm4(b[cur ^ 1], bSm1 + rdOff + (uint32_t)((jj + 1) * 1024));
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS4(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS4(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
  }
  diffi8::cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, q = 2 * (lane & 3);
  constexpr int OUT_W = SWIGLU ? (WARP_N / 2) : WARP_N;
  constexpr int LDO = OUT_W * 2 + 16;
  static_assert((size_t)(WM * WN) * 16 * LDO <= (size_t)RING_BYTES, "epilogue fits in SMEM ring");
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;
  uint32_t bad = 0;

  if constexpr (SWIGLU) {
    float2 sa[4], sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q;
      sa[j] = *reinterpret_cast<const float2*>(wSc + na);
      sb[j] = *reinterpret_cast<const float2*>(wSc + na + 32);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a0_ = (float)acc[i][j][0] * (xs0 * sa[j].x);
        const float a1_ = (float)acc[i][j][1] * (xs0 * sa[j].y);
        const float a2_ = (float)acc[i][j][2] * (xs1 * sa[j].x);
        const float a3_ = (float)acc[i][j][3] * (xs1 * sa[j].y);
        const float b0_ = (float)acc[i][j + 4][0] * (xs0 * sb[j].x);
        const float b1_ = (float)acc[i][j + 4][1] * (xs0 * sb[j].y);
        const float b2_ = (float)acc[i][j + 4][2] * (xs1 * sb[j].x);
        const float b3_ = (float)acc[i][j + 4][3] * (xs1 * sb[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = diffi8::packH2(a0_ * sigm(a0_) * b0_, a1_ * sigm(a1_) * b1_);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = diffi8::packH2(a2_ * sigm(a2_) * b2_, a3_ * sigm(a3_) * b3_);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int hc0 = blockIdx.x * (BN / 2) + wn * 32;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + hc0) * 2 + oc) =
              diffi8::watchStore(*reinterpret_cast<const uint4*>(Os + orow * LDO + oc), bad);
      }
      __syncwarp();
    }
  } else {
    float2 sc[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const float2 v = *reinterpret_cast<const float2*>(wSc + n0 + wn * WARP_N + j * 8 + q);
      sc[j] = make_float2(v.x * alpha, v.y * alpha);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const float y0 = (float)acc[i][j][0] * (xs0 * sc[j].x);
        const float y1 = (float)acc[i][j][1] * (xs0 * sc[j].y);
        const float y2 = (float)acc[i][j][2] * (xs1 * sc[j].x);
        const float y3 = (float)acc[i][j][3] * (xs1 * sc[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = diffi8::packH2(y0, y1);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = diffi8::packH2(y2, y3);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int oc0 = n0 + wn * WARP_N;
      constexpr int CHUNKS_PER_ROW = OUT_W / 8;
      constexpr int ST_ITERS = (16 * CHUNKS_PER_ROW) / 32;
#pragma unroll
      for (int k = 0; k < ST_ITERS; ++k) {
        const int p = lane + k * 32, orow = p / CHUNKS_PER_ROW, oc = (p % CHUNKS_PER_ROW) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + oc0) * 2 + oc) =
              diffi8::watchStore(*reinterpret_cast<const uint4*>(Os + orow * LDO + oc), bad);
      }
      __syncwarp();
    }
  }
  if (bad & 0x80008000u) atomicExch(ovf, 1u);
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)ldy; (void)alpha; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

struct PackedW4 {
  uint8_t* w4 = nullptr;
  float* sc = nullptr;
};

using Key4 = std::tuple<const half*, int, int, int>;
inline std::map<Key4, PackedW4>& cache4() {
  static LF_TLS std::map<Key4, PackedW4> c;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : c) {
        if (kv.second.w4) CK(lfFree(kv.second.w4));
        if (kv.second.sc) CK(lfFree(kv.second.sc));
      }
      c.clear();
    });
    hooked = true;
  }
  return c;
}

inline bool ensureAttrs4() {
  static LF_TLS bool done = false;
  if (done) return true;
  if (capturingNow()) return false;
  smemAttrNamed((diffI4K<128, 128, 4, 2, 3, false, 2>), (size_t)3 * 256 * 64, "diffi4::128x128_st3");
  smemAttrNamed((diffI4K<128, 128, 4, 2, 3, true, 2>),  (size_t)3 * 256 * 64, "diffi4::128x128_sw_st3");
  smemAttrNamed((diffI4K<64, 128, 4, 2, 4, false, 2>),  (size_t)4 * 192 * 64, "diffi4::64x128_8w_st4");
  smemAttrNamed((diffI4K<64, 64, 2, 2, 4, false, 3>),   (size_t)4 * 128 * 64, "diffi4::64x64_4w_st4");
  done = true;
  return true;
}

inline int shapeBit(int K, int N, bool swiglu) {
  if (K == 768 && N == 3072 && !swiglu) return 1;
  if (K == 768 && N == 768  && !swiglu) return 2;
  if (K == 1536 && N == 768 && !swiglu) return 4;
  if (K == 768 && N == 3072 && swiglu)  return 8;
  return 0;
}

inline bool enabledFor(int bit) {
#if LF_DIFF_I4_RHAD256
  return (cfg().mask & bit) != 0;
#else
  (void)bit;
  return false;
#endif
}

inline bool prepareUpReady(const half* wPtr, int rows, int K, int N, int I) {
#if LF_DIFF_I4_RHAD256
  if (!enabledFor(8) || !wPtr || rows < 64 || (K & 255) != 0 || (N & 127) != 0) return false;
  if (!ensureAttrs4()) return false;
  auto& cmap = cache4();
  const Key4 key(wPtr, K, N, 1);
  if (cmap.find(key) != cmap.end()) return true;
  if (capturingNow()) return false;
  const size_t wBytes = (size_t)N * (K >> 1), scBytes = (size_t)N * sizeof(float);
  if (!roomFor(wBytes + scBytes)) return false;
  PackedW4 e;
  if (keptMalloc(&e.w4, wBytes) != cudaSuccess) { cudaGetLastError(); return false; }
  if (keptMalloc(&e.sc, scBytes) != cudaSuccess) { cudaGetLastError(); CK(lfFree(e.w4)); ++MEM_GEN; return false; }
  packWeightI4K<true><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w4, e.sc, K, N, I, cfg().clipU);
  cmap[key] = e;
  return true;
#else
  (void)wPtr; (void)rows; (void)K; (void)N; (void)I;
  return false;
#endif
}

inline bool tryLaunch(const half* wPtr, const half* x16, uint8_t* x4Scratch, float* xScScratch,
                      half* out, int rows, int K, int N, bool swiglu, int I, float alpha, int ldy, bool x4Ready = false) {
#if LF_DIFF_I4_RHAD256
  const Cfg& c = cfg();
  const int bit = shapeBit(K, N, swiglu);
  if (!bit || !(c.mask & bit) || !wPtr || (!x4Ready && !x16) || !x4Scratch || !xScScratch || !out) return false;
  if ((K & 255) != 0 || (N & 127) != 0 || rows < 64) return false;
  if (!ensureAttrs4()) return false;
  const float clip = (bit == 1) ? c.clipQ : (bit == 2) ? c.clipO : (bit == 4) ? c.clipD : c.clipU;
  auto& cmap = cache4();
  const Key4 key(wPtr, K, N, swiglu ? 1 : 0);
  auto it = cmap.find(key);
  const PackedW4* pw = nullptr;
  if (it != cmap.end()) {
    pw = &it->second;
  } else {
    if (capturingNow()) return false;
    const size_t wBytes = (size_t)N * (K >> 1), scBytes = (size_t)N * sizeof(float);
    if (!roomFor(wBytes + scBytes)) return false;
    PackedW4 e;
    if (keptMalloc(&e.w4, wBytes) != cudaSuccess) { cudaGetLastError(); return false; }
    if (keptMalloc(&e.sc, scBytes) != cudaSuccess) { cudaGetLastError(); CK(lfFree(e.w4)); ++MEM_GEN; return false; }
    if (swiglu) packWeightI4K<true><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w4, e.sc, K, N, I, clip);
    else        packWeightI4K<false><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w4, e.sc, K, N, 0, clip);
    pw = &(cmap[key] = e);
  }
  if (!x4Ready) {
    const unsigned qgrid = (unsigned)((rows + 3) / 4);
    if (K == 768) quantRowI4K<768><<<qgrid, 128, 0, STREAM>>>(x16, x4Scratch, xScScratch, rows, clip);
    else          quantRowI4K<1536><<<qgrid, 128, 0, STREAM>>>(x16, x4Scratch, xScScratch, rows, clip);
  }
  unsigned* const ovf = diffi8::launchOverflowFlag();
  if (ldy <= 0) ldy = swiglu ? I : N;
  if (swiglu) {
    const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
    diffI4K<128, 128, 4, 2, 3, true, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x4Scratch, xScScratch, pw->w4, pw->sc, out, rows, K, N, ldy, 1.f, ovf);
  } else if (bit == 1) {
    const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
    diffI4K<128, 128, 4, 2, 3, false, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x4Scratch, xScScratch, pw->w4, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  } else if (bit == 2) {
    const dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
    diffI4K<64, 64, 2, 2, 4, false, 3><<<g, 128, (size_t)4 * 128 * 64, STREAM>>>(x4Scratch, xScScratch, pw->w4, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  } else {
    const dim3 g((unsigned)(N / 128), (unsigned)((rows + 63) / 64));
    diffI4K<64, 128, 4, 2, 4, false, 2><<<g, 256, (size_t)4 * 192 * 64, STREAM>>>(x4Scratch, xScScratch, pw->w4, pw->sc, out, rows, K, N, ldy, alpha, ovf);
  }
  return true;
#else
  (void)wPtr; (void)x16; (void)x4Scratch; (void)xScScratch; (void)out; (void)rows; (void)K; (void)N; (void)swiglu; (void)I; (void)alpha; (void)ldy; (void)x4Ready;
  return false;
#endif
}

#undef DI4_DEV
}  // namespace diffi4

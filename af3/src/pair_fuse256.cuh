// pair_fuse256.cuh - Cross-op pair track fusions for sm_120+ (RTX PRO 6000 Blackwell, !hopperKernels())
// at C=256 (H=8, D=32, both bf16 and float pair):
//   Target A:
//     - triOutTriIn256_8K<PairT, T2In, T2Out> (fp8):
//       triangleOut(Outgoing, transposed pb) + residual add + triIn8(Incoming, e4m3 MMA)
//     - triOutTriIn256_16K<PairT> (--no-fp8):
//       triangleOut(Outgoing, transposed pb) + residual add + triIn16(Incoming, f16 MMA)
//   Target B:
//     - triOutKvBias256E4m3K<PairT, T2> (fp8 & --no-fp8):
//       triangleOut(Incoming) + residual add + kvBias256E4m3K(pairAttention1)
//
// All kernels use 8 warps (256 threads), R=128 rows/block, 96 KB (98,304 B) SMEM (<= 99 KB sm_120 opt-in),
// 100% coalesced warp-per-row 256B/512B/1024B global loads/stores, and B=4 MLP batching in the epilogue.
// Opt-out via AF3_PAIR_FUSE256=0 (or AF3_PAIR_FUSE256_A=0 / AF3_PAIR_FUSE256_B=0).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>
#include <type_traits>

namespace pairfuse256 {

using bf16 = __nv_bfloat16;
using F8   = __nv_fp8_e4m3;

constexpr size_t FUSE_SMEM = 98304;  // 96 KB <= 99 KB sm_120 opt-in limit
constexpr float  XN_SCALE  = 16.f;

inline bool enabled() {
  static const bool on = [] {
    if (const char* e = getenv("AF3_PAIR_FUSE256")) return atoi(e) != 0;
    if (const char* e = getenv("AF3_PAIR_FUSE")) return atoi(e) != 0;
    return true;
  }();
  return on;
}

inline bool targetAEnabled() {
  static const bool on = [] {
    if (!enabled()) return false;
    if (const char* e = getenv("AF3_PAIR_FUSE256_A")) return atoi(e) != 0;
    return true;
  }();
  return on;
}

inline bool targetBEnabled() {
  static const bool on = [] {
    if (!enabled()) return false;
    if (const char* e = getenv("AF3_PAIR_FUSE256_B")) return atoi(e) != 0;
    return true;
  }();
  return on;
}

inline bool useFp8Tin() {
  static const bool on = [] {
    if (const char* e = getenv("AF3_PAIR_FUSE256_FP8_TIN")) return atoi(e) != 0;
    return true;
  }();
  return on;
}

// Handoff state for Target A: triangle(Outgoing) -> triangle(Incoming) at C=256
struct FuseTinState {
  bool want   = false;
  bool done   = false;
  bool fp8    = false;
  bool t2_fp8 = false;
  const float* lnScale  = nullptr;
  const float* lnOffset = nullptr;
  const float* mask     = nullptr;
  const F8*    Wt8      = nullptr;   // fp8 mode: f8a::triTiles8(..., 256)
  float        alpha8   = 1.f;       // fp8 mode: w.inv / XN_SCALE
  const half*  Wt16     = nullptr;   // --no-fp8 mode: triInTiles(..., 256, 16)
  F8*          a8       = nullptr;
  F8*          b8       = nullptr;
  void*        t2       = nullptr;
  int          n        = 0;
  int          np       = 0;
};
inline LF_TLS FuseTinState FUSE_TIN;

// Handoff state for Target B: triangle(Incoming) -> triattn256tma::run(pairAttention1) at C=256
struct FuseKvBiasState {
  bool want = false;
  bool done = false;
  const float* ln_s   = nullptr;
  const float* ln_o   = nullptr;
  const half*  wk     = nullptr;
  const half*  wv_t   = nullptr;
  const half*  wb_t   = nullptr;
  uint8_t*     K_out  = nullptr;
  uint8_t*     V_out  = nullptr;
  half*        B_out  = nullptr;
  int          n      = 0;
  int          n_pad  = 0;
  int          stride = 0;
};
inline LF_TLS FuseKvBiasState FUSE_KVBIAS;

// 256-byte row swizzle for e4m3 [R, 256] (16 chunks of 16B; XOR lower 3 chunk bits with row & 7)
__device__ __forceinline__ int swx8_256(int r, int c) {
  return r * 256 + (((c >> 4) ^ (r & 7)) << 4) + (c & 15);
}
// 256-half row swizzle for FP16 [R, 256] (32 chunks of 8 halves; XOR lower 3 chunk bits with row & 7)
__device__ __forceinline__ int swz256(int row, int col8) {
  return row * 256 + ((col8 ^ (row & 7)) * 8);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(a));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204
#define PF256_FP8_DEVICE 1
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8_256(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8_256(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
#else
#define PF256_FP8_DEVICE 0
#endif

// Shared Phase 1 GEMM: computes OutS[128][256] (half, swizzled swz256) = LN(prod) @ Wout at smem + 32768.
__device__ __forceinline__ void triOutGemmToSmem256(
    const bf16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Woutt,
    size_t plane, size_t row0,
    unsigned char* smem, half* OutS, int warp, int lane) {
  constexpr int C = 256, R = 128, NTH = 256, LDP = R + 8, KS = 16, NC = 16;
  const int g = lane >> 2, tig = lane & 3;

  // Phase 1a: load prod[256][128] into Ps[256][136] (69,632 B) + stat(1,024 B) + nsc(2,048 B) = 72,704 B
  bf16*  Ps   = reinterpret_cast<bf16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + (size_t)C * LDP * sizeof(bf16));
  float* nsc  = stat + 2 * R;
  nsc[threadIdx.x]     = cnScale[threadIdx.x];
  nsc[C + threadIdx.x] = cnOffset[threadIdx.x];
#pragma unroll
  for (int t0 = 0; t0 < C * (R / 8); t0 += NTH) {
    const int t = t0 + (int)threadIdx.x;
    const int c = t >> 4, r = (t & 15) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * plane + (row < plane ? row : 0), row < plane);
  }
  cpCommit(); cpWait<0>();
  __syncthreads();

  auto rowStats = [&](int r, float (&v)[8]) {
    float s = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s * (1.f / 256.f);
    float q = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { const float d = v[k] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) { stat[r] = mean; stat[R + r] = rsqrtf(q * (1.f / 256.f) + 1e-5f); }
  };

  for (int r = 2 * warp; r < R; r += 16) {
    float va[8], vb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + (lane + 32 * k) * LDP + r);
      va[k] = (float)reinterpret_cast<const bf16*>(&w)[0];
      vb[k] = (float)reinterpret_cast<const bf16*>(&w)[1];
    }
    rowStats(r, va);
    rowStats(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[C + k];
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();  // Ps, stat, nsc are dead

  // Phase 1b: W0/W1 [0..16384), OutS [32768..98304) (64 KB, swz256)
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + s * (C * NC * 2)); };
  const int k0 = (int)threadIdx.x >> 1, c0_ = ((int)threadIdx.x & 1) * 8;
  const int sw0 = stageSw<NC>(k0, c0_);
  const int sw1 = stageSw<NC>(k0 + 128, c0_);
  auto issueW = [&](int ch, int st) {
    cpAsync16(Ws(st) + sw0, Woutt + ((size_t)ch * C + k0) * NC + c0_, true);
    cpAsync16(Ws(st) + sw1, Woutt + ((size_t)ch * C + k0 + 128) * NC + c0_, true);
    cpCommit();
  };
  issueW(0, 0);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int ch = 0; ch < 16; ++ch) {
    const int st = ch & 1;
    cpWait<0>();
    __syncthreads();
    if (ch + 1 < 16) issueW(ch + 1, st ^ 1);

    const half* w = Ws(st);
    float acc[2][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], w + stageSw<NC>((ks + 1) * 16 + kl, cl));
      mma16816(acc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(acc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col8 = ch * 2 + nt;
      *reinterpret_cast<half2*>(OutS + swz256(ra, col8) + tig * 2) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(OutS + swz256(rb, col8) + tig * 2) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
  }
  __syncthreads();  // OutS [128][256] is complete; smem [0..32768) is free
}

template <class T2> struct G8Type { using type = uint4; };
template <> struct G8Type<F8> { using type = uint2; };
template <class T2> using G8 = typename G8Type<T2>::type;

struct Float8Vec { float4 lo, hi; };

// Fused coalesced warp-per-row residual update + LayerNorm with B=4 MLP batching (8 elems/lane, C=256).
template <class PairT, class T2, bool TRANSPOSE_OUT, bool OUT_FP8>
__device__ __forceinline__ void triOutEpilogueAndLn256(
    half* OutS, const T2* __restrict__ t2, PairT* __restrict__ pair,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    unsigned char* Xs8, half* Xs16,
    int n, int np, size_t plane, size_t row0, int warp, int lane) {
  constexpr int C = 256, B = 4;
  using PairVec = std::conditional_t<std::is_same_v<PairT, bf16>, uint4, Float8Vec>;
  const float4 s_lo = *reinterpret_cast<const float4*>(lnScale  + lane * 8);
  const float4 s_hi = *reinterpret_cast<const float4*>(lnScale  + lane * 8 + 4);
  const float4 o_lo = *reinterpret_cast<const float4*>(lnOffset + lane * 8);
  const float4 o_hi = *reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4);

  for (int base = 0; base < 16; base += B) {
    size_t  pr[B];
    G8<T2>  gw[B];
    PairVec pw[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int r = warp * 16 + base + b;
      const size_t row = row0 + r;
      pr[b] = SIZE_MAX;
      if (row < plane) {
        const unsigned iq = (unsigned)row / (unsigned)np;
        const unsigned jq = (unsigned)row - iq * (unsigned)np;
        if (iq < (unsigned)n && jq < (unsigned)n) {
          pr[b] = TRANSPOSE_OUT ? ((size_t)jq * n + iq) : ((size_t)iq * n + jq);
          const size_t pad = TRANSPOSE_OUT ? ((size_t)jq * np + iq) : row;
          gw[b] = *reinterpret_cast<const G8<T2>*>(t2 + pad * C + lane * 8);
          if constexpr (std::is_same_v<PairT, bf16>) {
            pw[b] = *reinterpret_cast<const uint4*>(pair + pr[b] * C + lane * 8);
          } else {
            pw[b].lo = *reinterpret_cast<const float4*>(pair + pr[b] * C + lane * 8);
            pw[b].hi = *reinterpret_cast<const float4*>(pair + pr[b] * C + lane * 8 + 4);
          }
        }
      }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const int r = warp * 16 + base + b;
      float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f, f4 = 0.f, f5 = 0.f, f6 = 0.f, f7 = 0.f;
      if (pr[b] != SIZE_MAX) {
        const uint4 ow = *reinterpret_cast<const uint4*>(OutS + swz256(r, lane));
        const float2 out01 = __half22float2(*reinterpret_cast<const half2*>(&ow.x));
        const float2 out23 = __half22float2(*reinterpret_cast<const half2*>(&ow.y));
        const float2 out45 = __half22float2(*reinterpret_cast<const half2*>(&ow.z));
        const float2 out67 = __half22float2(*reinterpret_cast<const half2*>(&ow.w));
        float2 g01, g23, g45, g67;
        if constexpr (sizeof(T2) == 1) {
          t2Dec4<F8>(gw[b].x, g01, g23);
          t2Dec4<F8>(gw[b].y, g45, g67);
        } else {
          g01 = __half22float2(*reinterpret_cast<const half2*>(&gw[b].x));
          g23 = __half22float2(*reinterpret_cast<const half2*>(&gw[b].y));
          g45 = __half22float2(*reinterpret_cast<const half2*>(&gw[b].z));
          g67 = __half22float2(*reinterpret_cast<const half2*>(&gw[b].w));
        }
        if constexpr (std::is_same_v<PairT, bf16>) {
          const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pw[b].x));
          const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pw[b].y));
          const float2 p45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pw[b].z));
          const float2 p67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pw[b].w));
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(
              p01.x + out01.x * sigmH(g01.x), p01.y + out01.y * sigmH(g01.y));
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(
              p23.x + out23.x * sigmH(g23.x), p23.y + out23.y * sigmH(g23.y));
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(
              p45.x + out45.x * sigmH(g45.x), p45.y + out45.y * sigmH(g45.y));
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(
              p67.x + out67.x * sigmH(g67.x), p67.y + out67.y * sigmH(g67.y));
          uint4 uw;
          uw.x = *reinterpret_cast<const uint32_t*>(&b0);
          uw.y = *reinterpret_cast<const uint32_t*>(&b1);
          uw.z = *reinterpret_cast<const uint32_t*>(&b2);
          uw.w = *reinterpret_cast<const uint32_t*>(&b3);
          *reinterpret_cast<uint4*>(pair + pr[b] * C + lane * 8) = uw;
          const float2 r01 = __bfloat1622float2(b0);
          const float2 r23 = __bfloat1622float2(b1);
          const float2 r45 = __bfloat1622float2(b2);
          const float2 r67 = __bfloat1622float2(b3);
          f0 = r01.x; f1 = r01.y; f2 = r23.x; f3 = r23.y;
          f4 = r45.x; f5 = r45.y; f6 = r67.x; f7 = r67.y;
        } else {
          f0 = pw[b].lo.x + out01.x * sigmH(g01.x);
          f1 = pw[b].lo.y + out01.y * sigmH(g01.y);
          f2 = pw[b].lo.z + out23.x * sigmH(g23.x);
          f3 = pw[b].lo.w + out23.y * sigmH(g23.y);
          f4 = pw[b].hi.x + out45.x * sigmH(g45.x);
          f5 = pw[b].hi.y + out45.y * sigmH(g45.y);
          f6 = pw[b].hi.z + out67.x * sigmH(g67.x);
          f7 = pw[b].hi.w + out67.y * sigmH(g67.y);
          *reinterpret_cast<float4*>(pair + pr[b] * C + lane * 8)     = make_float4(f0, f1, f2, f3);
          *reinterpret_cast<float4*>(pair + pr[b] * C + lane * 8 + 4) = make_float4(f4, f5, f6, f7);
        }
      }
      float sum = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
      const float mean = sum * (1.f / 256.f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      f4 -= mean; f5 -= mean; f6 -= mean; f7 -= mean;
      float var = ((f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)) + ((f4 * f4 + f5 * f5) + (f6 * f6 + f7 * f7));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
      const float inv = rsqrtf(var * (1.f / 256.f) + 1e-5f);

      if constexpr (OUT_FP8) {
#if PF256_FP8_DEVICE
        const uint16_t e01 = __nv_cvt_float2_to_fp8x2(
            make_float2((f0 * inv * s_lo.x + o_lo.x) * XN_SCALE, (f1 * inv * s_lo.y + o_lo.y) * XN_SCALE),
            __NV_SATFINITE, __NV_E4M3);
        const uint16_t e23 = __nv_cvt_float2_to_fp8x2(
            make_float2((f2 * inv * s_lo.z + o_lo.z) * XN_SCALE, (f3 * inv * s_lo.w + o_lo.w) * XN_SCALE),
            __NV_SATFINITE, __NV_E4M3);
        const uint16_t e45 = __nv_cvt_float2_to_fp8x2(
            make_float2((f4 * inv * s_hi.x + o_hi.x) * XN_SCALE, (f5 * inv * s_hi.y + o_hi.y) * XN_SCALE),
            __NV_SATFINITE, __NV_E4M3);
        const uint16_t e67 = __nv_cvt_float2_to_fp8x2(
            make_float2((f6 * inv * s_hi.z + o_hi.z) * XN_SCALE, (f7 * inv * s_hi.w + o_hi.w) * XN_SCALE),
            __NV_SATFINITE, __NV_E4M3);
        const uint32_t elo = (uint32_t)e01 | ((uint32_t)e23 << 16);
        const uint32_t ehi = (uint32_t)e45 | ((uint32_t)e67 << 16);
        *reinterpret_cast<uint2*>(Xs8 + swx8_256(r, lane * 8)) = make_uint2(elo, ehi);
#endif
      } else {
        const half2 h0 = __floats2half2_rn(f0 * inv * s_lo.x + o_lo.x, f1 * inv * s_lo.y + o_lo.y);
        const half2 h1 = __floats2half2_rn(f2 * inv * s_lo.z + o_lo.z, f3 * inv * s_lo.w + o_lo.w);
        const half2 h2 = __floats2half2_rn(f4 * inv * s_hi.x + o_hi.x, f5 * inv * s_hi.y + o_hi.y);
        const half2 h3 = __floats2half2_rn(f6 * inv * s_hi.z + o_hi.z, f7 * inv * s_hi.w + o_hi.w);
        __syncwarp();
        *reinterpret_cast<uint4*>(Xs16 + swz256(r, lane)) = {
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3)};
      }
    }
  }
  __syncthreads();
}

// Target A (fp8): triangleOut(Outgoing, transposed pb) + triIn8(Incoming, e4m3 MMA)
template <class PairT, class T2In = half, class T2Out = F8>
__global__ void __launch_bounds__(256, 1) triOutTriIn256_8K(
    const bf16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Woutt, const T2In* __restrict__ t2In, T2Out* __restrict__ t2Out,
    PairT* __restrict__ pair,
    const float* __restrict__ mask,
    const float* __restrict__ lnScaleIn, const float* __restrict__ lnOffsetIn,
    const F8* __restrict__ Wt8In, float alphaIn,
    F8* __restrict__ a8In, F8* __restrict__ b8In,
    int n, int np, size_t plane) {
#if PF256_FP8_DEVICE
  constexpr int C = 256, R = 128, NC = 16, CH = 8, KS = 8, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * NC * C;  // 8,192 B (W0 + W1)
  extern __shared__ __align__(16) unsigned char smem[];
  half* OutS = reinterpret_cast<half*>(smem + 32768);  // 65,536 B [32768..98304)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;

  triOutGemmToSmem256(prod, cnScale, cnOffset, Woutt, plane, row0, smem, OutS, warp, lane);
  triOutEpilogueAndLn256<PairT, T2In, true, true>(
      OutS, t2In, pair, lnScaleIn, lnOffsetIn, smem, nullptr, n, np, plane, row0, warp, lane);

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], smem, warp * 16, ks, lane);
  __syncthreads();  // Xs8 and OutS are dead

  auto W0 = [&](int s) { return smem + s * STAGE; };
  auto W1 = [&](int s) { return W0(s) + NC * C; };
  F8*    Ta  = reinterpret_cast<F8*>(smem + 2 * STAGE);
  F8*    Tb  = Ta + CH * LDT;
  T2Out* T2s = reinterpret_cast<T2Out*>(smem + 2 * STAGE);  // 32 KB (F8) or 64 KB (half) at [16384..]

  const int half_id = (int)threadIdx.x >> 7;
  const int lt = (int)threadIdx.x & 127;
  const int w_nn = lt >> 3, w_c = (lt & 7) * 16;
  const int w_sw0 = swx8_256(w_nn, w_c);
  const int w_sw1 = swx8_256(w_nn, w_c + 128);
  auto issueIn = [&](int j, int st) {
    const size_t t0 = j < 32 ? (size_t)j : (size_t)64 + 2 * (j - 32);
    const size_t t1 = j < 32 ? (size_t)32 + j : t0 + 1;
    const size_t tile = half_id ? t1 : t0;
    unsigned char* dst = half_id ? W1(st) : W0(st);
    const F8* src = Wt8In + (tile * NC + w_nn) * C + w_c;
    cpAsync16(dst + w_sw0, src, true);
    cpAsync16(dst + w_sw1, src + 128, true);
    cpCommit();
  };
  issueIn(0, 0);

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  float m0 = 0.f, m1 = 0.f;
  {
    const size_t qa = row0 + lr0;
    if (qa < plane) {
      const unsigned ia = (unsigned)qa / (unsigned)np, ja = (unsigned)qa - ia * (unsigned)np;
      if (ia < (unsigned)n && ja < (unsigned)n) m0 = mask ? mask[(size_t)ja * n + ia] : 1.f;
    }
    const size_t qb = row0 + lr1;
    if (qb < plane) {
      const unsigned ib = (unsigned)qb / (unsigned)np, jb = (unsigned)qb - ib * (unsigned)np;
      if (ib < (unsigned)n && jb < (unsigned)n) m1 = mask ? mask[(size_t)jb * n + ib] : 1.f;
    }
  }
  const int out_ch = lt >> 4, out_r8 = (lt & 15) * 8;

  for (int it = 0; it < 40; ++it) {
    const int st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < 40) issueIn(it + 1, st ^ 1);

    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[2][4] = {}, q[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, 0, ks, lane);
      ldB8(f1, w1, 0, ks, lane);
      mma8f(p[0], xa[ks], f0[0], f0[1]); mma8f(p[1], xa[ks], f0[2], f0[3]);
      mma8f(q[0], xa[ks], f1[0], f1[1]); mma8f(q[1], xa[ks], f1[2], f1[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) { p[nt][e] *= alphaIn; q[nt][e] *= alphaIn; }

    if (it < 32) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = F8(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = F8(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = F8(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = F8(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      const size_t row = row0 + out_r8;
      if (row < plane) {
        const size_t at = (size_t)(it * CH + out_ch) * plane + row;
        F8* dst = half_id ? b8In : a8In;
        const F8* src = half_id ? Tb : Ta;
        *reinterpret_cast<uint2*>(dst + at) = *reinterpret_cast<const uint2*>(src + out_ch * LDT + out_r8);
      }
    } else {
      if constexpr (std::is_same_v<T2Out, F8>) {
        const int c0 = 2 * (it - 32) * NC;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = c0 + nt * 8 + tig * 2;
          *reinterpret_cast<uint16_t*>(T2s + swx8_256(lr0, c))      = __nv_cvt_float2_to_fp8x2(make_float2(p[nt][0], p[nt][1]), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<uint16_t*>(T2s + swx8_256(lr0, c + NC)) = __nv_cvt_float2_to_fp8x2(make_float2(q[nt][0], q[nt][1]), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<uint16_t*>(T2s + swx8_256(lr1, c))      = __nv_cvt_float2_to_fp8x2(make_float2(p[nt][2], p[nt][3]), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<uint16_t*>(T2s + swx8_256(lr1, c + NC)) = __nv_cvt_float2_to_fp8x2(make_float2(q[nt][2], q[nt][3]), __NV_SATFINITE, __NV_E4M3);
        }
      } else {
        const int col8Base = (it - 32) * 4;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          *reinterpret_cast<half2*>(T2s + swz256(lr0, col8Base + nt)     + tig * 2) = __floats2half2_rn(p[nt][0], p[nt][1]);
          *reinterpret_cast<half2*>(T2s + swz256(lr0, col8Base + nt + 2) + tig * 2) = __floats2half2_rn(q[nt][0], q[nt][1]);
          *reinterpret_cast<half2*>(T2s + swz256(lr1, col8Base + nt)     + tig * 2) = __floats2half2_rn(p[nt][2], p[nt][3]);
          *reinterpret_cast<half2*>(T2s + swz256(lr1, col8Base + nt + 2) + tig * 2) = __floats2half2_rn(q[nt][2], q[nt][3]);
        }
      }
    }
  }
  __syncwarp();
  for (int m = 0; m < 16; ++m) {
    const int r = warp * 16 + m;
    const size_t row = row0 + r;
    if (row < plane) {
      const unsigned iq = (unsigned)row / (unsigned)np, jq = (unsigned)row - iq * (unsigned)np;
      if (iq < (unsigned)n && jq < (unsigned)n) {
        const size_t pad = (size_t)jq * np + iq;
        if constexpr (std::is_same_v<T2Out, F8>) {
          *reinterpret_cast<uint2*>(t2Out + pad * C + lane * 8) = *reinterpret_cast<const uint2*>(T2s + swx8_256(r, lane * 8));
        } else {
          *reinterpret_cast<uint4*>(t2Out + pad * C + lane * 8) = *reinterpret_cast<const uint4*>(T2s + swz256(r, lane));
        }
      }
    }
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2In; (void)t2Out; (void)pair;
  (void)mask; (void)lnScaleIn; (void)lnOffsetIn; (void)Wt8In; (void)alphaIn;
  (void)a8In; (void)b8In; (void)n; (void)np; (void)plane;
#endif
}

// Target A (--no-fp8): triangleOut(Outgoing, transposed pb) + triIn16(Incoming, FP16 MMA, e4m3 a/b, f16 t2)
template <class PairT>
__global__ void __launch_bounds__(256, 1) triOutTriIn256_16K(
    const bf16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Woutt, half* __restrict__ t2,
    PairT* __restrict__ pair,
    const float* __restrict__ mask,
    const float* __restrict__ lnScaleIn, const float* __restrict__ lnOffsetIn,
    const half* __restrict__ Wt16In,
    F8* __restrict__ a8In, F8* __restrict__ b8In,
    int n, int np, size_t plane) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
  constexpr int C = 256, R = 128, NC = 16, CH = 8, KS = 16, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;  // 16,384 B (W0 + W1)
  extern __shared__ __align__(16) unsigned char smem[];
  half* OutS = reinterpret_cast<half*>(smem + 32768);  // 65,536 B [32768..98304)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;

  triOutGemmToSmem256(prod, cnScale, cnOffset, Woutt, plane, row0, smem, OutS, warp, lane);
  triOutEpilogueAndLn256<PairT, half, true, false>(
      OutS, t2, pair, lnScaleIn, lnOffsetIn, nullptr, OutS, n, np, plane, row0, warp, lane);

  uint32_t xa[KS][4];
  const int ld_r = lane & 15, ld_k = lane >> 4;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], OutS + swz256(warp * 16 + ld_r, ks * 2 + ld_k));
  __syncthreads();  // Xs16 is dead

  auto W0 = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * NC; };
  F8*   Ta  = reinterpret_cast<F8*>(smem + 2 * STAGE);
  F8*   Tb  = Ta + CH * LDT;
  half* T2s = reinterpret_cast<half*>(smem + 2 * STAGE);  // 64 KB [32768..98304), used during it=32..39

  const int k0 = (int)threadIdx.x >> 1, c0_ = ((int)threadIdx.x & 1) * 8;
  const int sw0 = stageSw<NC>(k0, c0_);
  const int sw1 = stageSw<NC>(k0 + 128, c0_);
  auto issueIn = [&](int j, int st) {
    const size_t t0 = j < 32 ? (size_t)j : (size_t)64 + 2 * (j - 32);
    const size_t t1 = j < 32 ? (size_t)32 + j : t0 + 1;
    cpAsync16(W0(st) + sw0, Wt16In + (t0 * C + k0) * NC + c0_, true);
    cpAsync16(W0(st) + sw1, Wt16In + (t0 * C + k0 + 128) * NC + c0_, true);
    cpAsync16(W1(st) + sw0, Wt16In + (t1 * C + k0) * NC + c0_, true);
    cpAsync16(W1(st) + sw1, Wt16In + (t1 * C + k0 + 128) * NC + c0_, true);
    cpCommit();
  };
  issueIn(0, 0);

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  float m0 = 0.f, m1 = 0.f;
  {
    const size_t qa = row0 + lr0;
    if (qa < plane) {
      const unsigned ia = (unsigned)qa / (unsigned)np, ja = (unsigned)qa - ia * (unsigned)np;
      if (ia < (unsigned)n && ja < (unsigned)n) m0 = mask ? mask[(size_t)ja * n + ia] : 1.f;
    }
    const size_t qb = row0 + lr1;
    if (qb < plane) {
      const unsigned ib = (unsigned)qb / (unsigned)np, jb = (unsigned)qb - ib * (unsigned)np;
      if (ib < (unsigned)n && jb < (unsigned)n) m1 = mask ? mask[(size_t)jb * n + ib] : 1.f;
    }
  }
  const int half_id = (int)threadIdx.x >> 7;
  const int lt = (int)threadIdx.x & 127;
  const int out_ch = lt >> 4, out_r8 = (lt & 15) * 8;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int it = 0; it < 40; ++it) {
    const int st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < 40) issueIn(it + 1, st ^ 1);

    const half *w0 = W0(st), *w1 = W1(st);
    float p[2][4] = {}, q[2][4] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw<NC>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw<NC>(ks * 16 + kl, cl));
      mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<NC>((ks + 1) * 16 + kl, cl));
      mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
    }

    if (it < 32) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = F8(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = F8(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = F8(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = F8(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      const size_t row = row0 + out_r8;
      if (row < plane) {
        const size_t at = (size_t)(it * CH + out_ch) * plane + row;
        F8* dst = half_id ? b8In : a8In;
        const F8* src = half_id ? Tb : Ta;
        *reinterpret_cast<uint2*>(dst + at) = *reinterpret_cast<const uint2*>(src + out_ch * LDT + out_r8);
      }
    } else {
      const int col8Base = (it - 32) * 4;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        *reinterpret_cast<half2*>(T2s + swz256(lr0, col8Base + nt)     + tig * 2) = __floats2half2_rn(p[nt][0], p[nt][1]);
        *reinterpret_cast<half2*>(T2s + swz256(lr0, col8Base + nt + 2) + tig * 2) = __floats2half2_rn(q[nt][0], q[nt][1]);
        *reinterpret_cast<half2*>(T2s + swz256(lr1, col8Base + nt)     + tig * 2) = __floats2half2_rn(p[nt][2], p[nt][3]);
        *reinterpret_cast<half2*>(T2s + swz256(lr1, col8Base + nt + 2) + tig * 2) = __floats2half2_rn(q[nt][2], q[nt][3]);
      }
    }
  }
  __syncwarp();
  for (int m = 0; m < 16; ++m) {
    const int r = warp * 16 + m;
    const size_t row = row0 + r;
    if (row < plane) {
      const unsigned iq = (unsigned)row / (unsigned)np, jq = (unsigned)row - iq * (unsigned)np;
      if (iq < (unsigned)n && jq < (unsigned)n) {
        const size_t pad = (size_t)jq * np + iq;
        *reinterpret_cast<uint4*>(t2 + pad * C + lane * 8) = *reinterpret_cast<const uint4*>(T2s + swz256(r, lane));
      }
    }
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2; (void)pair;
  (void)mask; (void)lnScaleIn; (void)lnOffsetIn; (void)Wt16In;
  (void)a8In; (void)b8In; (void)n; (void)np; (void)plane;
#endif
}

// Target B (fp8 & --no-fp8): triangleOut(Incoming) + kvBias256E4m3K(pairAttention1, tr=false, swapBias=false)
template <class PairT, class T2>
__global__ void __launch_bounds__(256, 1) triOutKvBias256E4m3K(
    const bf16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Woutt, const T2* __restrict__ t2,
    PairT* __restrict__ pair,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wk, const half* __restrict__ wv_t, const half* __restrict__ wb_t,
    uint8_t* __restrict__ K_out, uint8_t* __restrict__ V_out, half* __restrict__ bias_out,
    int n, int np, size_t plane, int n_pad, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int R = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  half* W0 = reinterpret_cast<half*>(smem);          // 16,384 B (32 x 256)
  half* W1 = reinterpret_cast<half*>(smem + 16384);  // 16,384 B (32 x 256)
  half* Y  = reinterpret_cast<half*>(smem + 32768);  // 65,536 B (128 x 256, swz256)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t row0 = (size_t)blockIdx.x * R;

  triOutGemmToSmem256(prod, cnScale, cnOffset, Woutt, plane, row0, smem, Y, warp, lane);
  triOutEpilogueAndLn256<PairT, T2, false, false>(
      Y, t2, pair, ln_s, ln_o, nullptr, Y, n, np, plane, row0, warp, lane);

  const int wr0 = tid >> 5, wc8 = tid & 31;  // 8 rows x 32 chunks of 8 halves = 256 cols
  auto load_w32 = [&](half* dst, const half* src) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 8 + wr0;
      cpAsync16(dst + swz256(r, wc8), src + r * 256 + wc8 * 8, true);
    }
    cpCommit();
  };
  auto load_wb = [&](half* dst, const half* src) {
    cpAsync16(dst + swz256(wr0, wc8), src + wr0 * 256 + wc8 * 8, true);
    cpCommit();
  };

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;

  const size_t q_lo = row0 + my_row0 + g;
  const size_t q_hi = q_lo + 8;
  bool valid_lo = false, valid_hi = false;
  size_t kv_lo = 0, kv_hi = 0, bi_lo = 0, bi_hi = 0;
  if (q_lo < plane) {
    const unsigned i_lo = (unsigned)q_lo / (unsigned)np, j_lo = (unsigned)q_lo - i_lo * (unsigned)np;
    if (i_lo < (unsigned)n && j_lo < (unsigned)n) {
      valid_lo = true;
      kv_lo = ((size_t)i_lo * 8) * n_pad + j_lo;
      bi_lo = (size_t)i_lo * stride + j_lo;
    }
  }
  if (q_hi < plane) {
    const unsigned i_hi = (unsigned)q_hi / (unsigned)np, j_hi = (unsigned)q_hi - i_hi * (unsigned)np;
    if (i_hi < (unsigned)n && j_hi < (unsigned)n) {
      valid_hi = true;
      kv_hi = ((size_t)i_hi * 8) * n_pad + j_hi;
      bi_hi = (size_t)i_hi * stride + j_hi;
    }
  }
  const size_t head_kv_stride = (size_t)n_pad * 32;
  const size_t head_b_stride  = (size_t)n * stride;

  load_w32(W0, wk);

#pragma unroll 1
  for (int slab = 0; slab < 16; ++slab) {
    if (slab < 7)       load_w32(W1, wk   + (slab + 1) * 32 * 256);
    else if (slab == 7) load_w32(W1, wv_t);
    else if (slab < 15) load_w32(W1, wv_t + (slab - 7) * 32 * 256);
    else                load_wb(W1, wb_t);
    cpWait<1>();
    __syncthreads();

    float acc[4][4] = {{0}};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int k8 = k * 2;
      uint32_t a[4];
      ldsm4(a, Y + swz256(my_row0 + ld_r, k8 + ld_k));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, W0 + swz256(j * 8 + wb_r, k8 + wb_k));
        mma16816(acc[j], a, b0, b1);
      }
    }

    const int h = slab & 7;
    if (slab < 8) {
      if (valid_lo) {
        uint8_t* row_ptr = K_out + kv_lo * 32 + h * head_kv_stride;
        const uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][0], acc[0][1]) | ((uint32_t)pack_e4m3x2(acc[1][0], acc[1][1]) << 16);
        const uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][0], acc[2][1]) | ((uint32_t)pack_e4m3x2(acc[3][0], acc[3][1]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
      if (valid_hi) {
        uint8_t* row_ptr = K_out + kv_hi * 32 + h * head_kv_stride;
        const uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][2], acc[0][3]) | ((uint32_t)pack_e4m3x2(acc[1][2], acc[1][3]) << 16);
        const uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][2], acc[2][3]) | ((uint32_t)pack_e4m3x2(acc[3][2], acc[3][3]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
    } else {
      if (valid_lo) {
        uint8_t* row_ptr = V_out + kv_lo * 32 + h * head_kv_stride;
        const uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][0], acc[1][0]) | ((uint32_t)pack_e4m3x2(acc[0][1], acc[1][1]) << 16);
        const uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][0], acc[3][0]) | ((uint32_t)pack_e4m3x2(acc[2][1], acc[3][1]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
      if (valid_hi) {
        uint8_t* row_ptr = V_out + kv_hi * 32 + h * head_kv_stride;
        const uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][2], acc[1][2]) | ((uint32_t)pack_e4m3x2(acc[0][3], acc[1][3]) << 16);
        const uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][2], acc[3][2]) | ((uint32_t)pack_e4m3x2(acc[2][3], acc[3][3]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
    }
    __syncthreads();
    half* tmp = W0; W0 = W1; W1 = tmp;
  }

  cpWait<0>();
  __syncthreads();
  float fb[4] = {0, 0, 0, 0};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int k8 = k * 2;
    uint32_t a[4];
    ldsm4(a, Y + swz256(my_row0 + ld_r, k8 + ld_k));
    uint32_t b0, b1;
    ldmatrix_x2(b0, b1, W0 + swz256(wb_r, k8 + wb_k));
    mma16816(fb, a, b0, b1);
  }
  constexpr float L2E = 1.4426950408889634f;
  const int h0 = t * 2, h1 = t * 2 + 1;
  if (valid_lo) {
    bias_out[h0 * head_b_stride + bi_lo] = __float2half(fb[0] * L2E);
    bias_out[h1 * head_b_stride + bi_lo] = __float2half(fb[1] * L2E);
  }
  if (valid_hi) {
    bias_out[h0 * head_b_stride + bi_hi] = __float2half(fb[2] * L2E);
    bias_out[h1 * head_b_stride + bi_hi] = __float2half(fb[3] * L2E);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2; (void)pair;
  (void)ln_s; (void)ln_o; (void)wk; (void)wv_t; (void)wb_t;
  (void)K_out; (void)V_out; (void)bias_out; (void)n; (void)np; (void)plane; (void)n_pad; (void)stride;
#endif
}

template <class T2In = half, class T2Out = F8>
inline void launchTriOutTriIn256_8(
    bool pair16, const bf16* prod, const float* cnScale, const float* cnOffset,
    const half* Wout, const T2In* t2In, T2Out* t2Out, float* pair,
    const float* mask, const float* lnScaleIn, const float* lnOffsetIn,
    const F8* Wt8In, float alphaIn, F8* a8In, F8* b8In,
    int n, int np, size_t plane) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((triOutTriIn256_8K<bf16, T2In, T2Out>), (int)FUSE_SMEM);
    smemAttr((triOutTriIn256_8K<float, T2In, T2Out>), (int)FUSE_SMEM);
    attr = true;
  }
  const half* wtOut = triangleOutTiles(Wout, 256, 16);
  const unsigned nb = (unsigned)((plane + 127) / 128);
  if (pair16)
    triOutTriIn256_8K<bf16, T2In, T2Out><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2In, t2Out, reinterpret_cast<bf16*>(pair),
        mask, lnScaleIn, lnOffsetIn, Wt8In, alphaIn, a8In, b8In, n, np, plane);
  else
    triOutTriIn256_8K<float, T2In, T2Out><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2In, t2Out, pair,
        mask, lnScaleIn, lnOffsetIn, Wt8In, alphaIn, a8In, b8In, n, np, plane);
}

inline void launchTriOutTriIn256_16(
    bool pair16, const bf16* prod, const float* cnScale, const float* cnOffset,
    const half* Wout, half* t2, float* pair,
    const float* mask, const float* lnScaleIn, const float* lnOffsetIn,
    const half* Wt16In, F8* a8In, F8* b8In,
    int n, int np, size_t plane) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr(triOutTriIn256_16K<bf16>, (int)FUSE_SMEM);
    smemAttr(triOutTriIn256_16K<float>, (int)FUSE_SMEM);
    attr = true;
  }
  const half* wtOut = triangleOutTiles(Wout, 256, 16);
  const unsigned nb = (unsigned)((plane + 127) / 128);
  if (pair16)
    triOutTriIn256_16K<bf16><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2, reinterpret_cast<bf16*>(pair),
        mask, lnScaleIn, lnOffsetIn, Wt16In, a8In, b8In, n, np, plane);
  else
    triOutTriIn256_16K<float><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2, pair,
        mask, lnScaleIn, lnOffsetIn, Wt16In, a8In, b8In, n, np, plane);
}

template <class T2>
inline void launchTriOutKvBias256(
    bool pair16, const bf16* prod, const float* cnScale, const float* cnOffset,
    const half* Wout, const T2* t2, float* pair,
    const float* ln_s, const float* ln_o,
    const half* wk, const half* wv_t, const half* wb_t,
    uint8_t* K_out, uint8_t* V_out, half* B_out,
    int n, int np, size_t plane, int n_pad, int stride) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((triOutKvBias256E4m3K<bf16, T2>), (int)FUSE_SMEM);
    smemAttr((triOutKvBias256E4m3K<float, T2>), (int)FUSE_SMEM);
    attr = true;
  }
  const half* wtOut = triangleOutTiles(Wout, 256, 16);
  const unsigned nb = (unsigned)((plane + 127) / 128);
  if (pair16)
    triOutKvBias256E4m3K<bf16, T2><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2, reinterpret_cast<bf16*>(pair),
        ln_s, ln_o, wk, wv_t, wb_t, K_out, V_out, B_out, n, np, plane, n_pad, stride);
  else
    triOutKvBias256E4m3K<float, T2><<<nb, 256, FUSE_SMEM, STREAM>>>(
        prod, cnScale, cnOffset, wtOut, t2, pair,
        ln_s, ln_o, wk, wv_t, wb_t, K_out, V_out, B_out, n, np, plane, n_pad, stride);
}

}  // namespace pairfuse256

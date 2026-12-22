// atomffn90e8.cuh - FP8 E4M3 Hopper (sm_90a) 2-CTA/SM atom QKV and FFN kernels (m64n64k32.f16.e4m3.e4m3).
// Included inside namespace affn90 by atomffn90ln.cuh after atomffn90t.cuh.
#pragma once

namespace e8 {

static constexpr float W_TGT = 16.0f;   // per-channel weight target (128 * 16 * 16 = 32768 < 65504 FP16 max)
static constexpr float X_TGT = 16.0f;   // per-row activation target
static constexpr float H_INV = 2.0f;    // SwiGLU hidden E4M3 pre-scale (folded into val wSc / undone in dn wSc)
static constexpr int WUP_E8_B = 128 * 128; // 16,384 B: [128 n][128 k] e4m3
static constexpr int WDN_E8_B = 128 * 64;  //  8,192 B: [128 n][64 k] e4m3
static constexpr int STG_E8_B = WUP_E8_B + WDN_E8_B; // 24,576 B

struct QkvLnE8Params {
  CUtensorMap tm_w;                 // [128 k][128 n][4] uint8 (0=W_q, 1=W_g, 2=W_k, 3=W_v), SWIZZLE_128B
  const half* wSc;                  // [4][128] f16: maxAbs / W_TGT
  float* act;                       // [A][128] f32
  const float *qScale, *qShift;     // [q1][128] f32
  const float *kScale, *kShift;     // [q1][128] f32
  const half *xqIn, *xkIn;          // [A][128] f16 (when PRE_NORMED)
  half *qg, *kv;                    // [A][256] f16
  int A, q1; unsigned invQ; float eps;
  const half *qScale16, *kScale16;
  const __nv_bfloat16 *qShift16, *kShift16;
  const __nv_bfloat16 *actBf16;
  bool cond16, actIn16;
};

struct LnE8Params {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + hasTr2] u8 SW128; tm_dn: [64 k][128 n][nChunks] u8 SW64
  const half* wUpSc;                // [nChunks + hasTr2][128] f16 (val cols pre-multiplied by H_INV)
  const float* wDnSc;               // [128] f32: (maxAbs / W_TGT) / H_INV
  float* act;                       // [A][128] f32
  const half* y;                    // [A][128] f16
  const float *gate, *scale, *shift;// [q1][128] f32
  const float* tg;                  // [q1][128] f32
  const float* postMask;            // [q1] f32 (optional)
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;
  half* act16Out;
  const half *gate16, *scale16, *tg16;
  const __nv_bfloat16 *shift16;
  __nv_bfloat16 *actBf16;
  bool cond16, actIn16, actOut16;
};

struct FfnQkvE8Params {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + hasTr2] u8 SW128; tm_dn: [64 k][128 n][nChunks] u8 SW64
  CUtensorMap tm_qkv;               // next block [128 k][128 n][4] u8 SW128 (0=Q, 1=G, 2=K, 3=V)
  const half* wUpSc;                // [nChunks + hasTr2][128] f16
  const float* wDnSc;               // [128] f32
  const half* qkvWSc;               // [4][128] f16
  float* act;                       // [A][128] f32
  const half* y;                    // [A][128] f16
  const float *gate, *scale, *shift;// [q1][128] f32
  const float* tg;                  // [q1][128] f32
  const float* postMask;            // [q1] f32 (optional)
  const float *qkvQScale, *qkvQShift;
  const float *qkvKScale, *qkvKShift;
  half *qkvQg, *qkvKv;              // [A][256] f16
  int A, q1, nChunks; unsigned invQ; float eps;
  const half *gate16, *scale16, *tg16;
  const __nv_bfloat16 *shift16;
  const half *qkvQScale16, *qkvKScale16;
  const __nv_bfloat16 *qkvQShift16, *qkvKShift16;
  __nv_bfloat16 *actBf16;
  bool cond16, actIn16, actOut16;
};

#if !defined(LF_ATOM90_TU)
__device__ __forceinline__ uint32_t packE4m3x4F(float4 v, float inv) {
  uint16_t lo, hi;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(v.y * inv), "f"(v.x * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(v.w * inv), "f"(v.z * inv));
#else
  lo = 0; hi = 0;
#endif
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// 1 warp per (slice, outChannel) -> 4*128 warps total
__global__ void packAtomQkv4WE8K(const half* __restrict__ wq, const half* __restrict__ wg,
                                 const half* __restrict__ wk, const half* __restrict__ wv,
                                 uint8_t* __restrict__ outW, half* __restrict__ outSc) {
  const int bid = (int)blockIdx.x, lane = (int)threadIdx.x;
  const int sl = bid >> 7, n = bid & 127;
  const half* src = (sl == 0) ? wq : (sl == 1) ? wg : (sl == 2) ? wk : wv;
  const int k0 = lane * 4;
  float4 v;
  v.x = __half2float(src[(size_t)(k0 + 0) * 128 + n]);
  v.y = __half2float(src[(size_t)(k0 + 1) * 128 + n]);
  v.z = __half2float(src[(size_t)(k0 + 2) * 128 + n]);
  v.w = __half2float(src[(size_t)(k0 + 3) * 128 + n]);
  float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  const float inv = (mx > 1e-7f) ? (W_TGT / mx) : 0.f;
  if (lane == 0) outSc[bid] = __float2half_rn(mx * (1.f / W_TGT));
  reinterpret_cast<uint32_t*>(outW + (size_t)bid * 128)[lane] = packE4m3x4F(v, inv);
}

// 1 warp per (slice, outChannel) -> (nChunks + hasTr2)*128 warps total.
// For val channels (sl >= hasTr2 && n >= 64), folds H_INV into outSc so h = silu(g)*v is pre-scaled for E4M3.
__global__ void packAtomFfnWUpE8K(const half* __restrict__ wao, const half* __restrict__ wup,
                                  uint8_t* __restrict__ outW, half* __restrict__ outSc, int H, int hasTr2) {
  const int bid = (int)blockIdx.x, lane = (int)threadIdx.x;
  const int sl = bid >> 7, n = bid & 127;
  const int k0 = lane * 4;
  float4 v;
  bool isVal = false;
  if (hasTr2 && sl == 0) {
    v.x = __half2float(wao[(size_t)(k0 + 0) * 128 + n]);
    v.y = __half2float(wao[(size_t)(k0 + 1) * 128 + n]);
    v.z = __half2float(wao[(size_t)(k0 + 2) * 128 + n]);
    v.w = __half2float(wao[(size_t)(k0 + 3) * 128 + n]);
  } else {
    const int ch = sl - hasTr2;
    isVal = (n >= 64);
    const int col = isVal ? (H + ch * 64 + (n - 64)) : (ch * 64 + n);
    v.x = __half2float(wup[(size_t)(k0 + 0) * (2 * H) + col]);
    v.y = __half2float(wup[(size_t)(k0 + 1) * (2 * H) + col]);
    v.z = __half2float(wup[(size_t)(k0 + 2) * (2 * H) + col]);
    v.w = __half2float(wup[(size_t)(k0 + 3) * (2 * H) + col]);
  }
  float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  const float inv = (mx > 1e-7f) ? (W_TGT / mx) : 0.f;
  if (lane == 0) outSc[bid] = __float2half_rn(mx * (isVal ? (H_INV / W_TGT) : (1.f / W_TGT)));
  reinterpret_cast<uint32_t*>(outW + (size_t)bid * 128)[lane] = packE4m3x4F(v, inv);
}

// 1 warp per output channel j in 0..127: scans ALL H hidden channels for one shared per-output-channel scale,
// then packs [nChunks][128 j][64 k_perm] e4m3 where k_perm = 16*w4 + 2*g + hi maps to h = ch*64 + 16*w4 + g + 8*hi
// (matching zero-shuffle stmatrix.m8n8.x4.trans of [g, g+8] E4M3 pairs into sH SWIZZLE_64B).
__global__ void packAtomFfnWDnE8K(const half* __restrict__ wdn, uint8_t* __restrict__ outW,
                                  float* __restrict__ outSc, int H) {
  const int j = (int)blockIdx.x, lane = (int)threadIdx.x;
  const int nChunks = H >> 6;
  float mx = 0.f;
  for (int h = lane; h < H; h += 32) {
    mx = fmaxf(mx, fabsf(__half2float(wdn[(size_t)h * 128 + j])));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  const float inv = (mx > 1e-7f) ? (W_TGT / mx) : 0.f;
  if (lane == 0) outSc[j] = mx / (W_TGT * H_INV);
  const int w4 = lane >> 3, g = lane & 7;
  for (int ch = 0; ch < nChunks; ++ch) {
    const int hA = ch * 64 + 16 * w4 + g;
    const int hB = hA + 8;
    const float vA = __half2float(wdn[(size_t)hA * 128 + j]) * inv;
    const float vB = __half2float(wdn[(size_t)hB * 128 + j]) * inv;
    uint16_t e = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(vB), "f"(vA));
#endif
    reinterpret_cast<uint16_t*>(outW + ((size_t)ch * 128 + j) * 64)[lane] = e;
  }
}
#endif // !LF_ATOM90_TU

#if !defined(LF_AF3_MAIN_TU)
#if LF_TRI90
__device__ __forceinline__ uint64_t desc64E8(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint32_t packE4m3x4D(float4 v, float inv) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(v.y * inv), "f"(v.x * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(v.w * inv), "f"(v.z * inv));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t packE4m3PairH2(uint32_t hA, uint32_t hB) {
  uint16_t eA, eB;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(hA));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(hB));
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(r) : "r"((uint32_t)eA), "r"((uint32_t)eB));
  return r;
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t h2splat(half h) {
  __half2 v = __half2half2(h); return *reinterpret_cast<const uint32_t*>(&v);
}

template <int SD>
__device__ __forceinline__ void mmaE8h64(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
  }
}

template <int N>
__device__ __forceinline__ float4 selF4(const float4 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 3) return (c == 0) ? a[0] : ((c == 1) ? a[1] : a[2]);
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
template <int N>
__device__ __forceinline__ float selF1(const float (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 3) return (c == 0) ? a[0] : ((c == 1) ? a[1] : a[2]);
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
template <int N>
__device__ __forceinline__ uint2 selU2(const uint2 (&a)[N], int c) {
  if constexpr (N == 1) return a[0];
  else if constexpr (N == 2) return (c == 0) ? a[0] : a[1];
  else if constexpr (N == 3) return (c == 0) ? a[0] : ((c == 1) ? a[1] : a[2]);
  else if constexpr (N == 4) return (c == 0) ? a[0] : ((c == 1) ? a[1] : ((c == 2) ? a[2] : a[3]));
  else return a[c];
}
#endif // LF_TRI90

// 2 CTAs/SM atom QKV (NA=64, 512 thr, REG:64 STACK:0, 82.3 KiB SMEM):
// Each WG stages its 64x128 f16 output into its OWN 16 KiB sW slice using two 8 KiB SWIZZLE_128B halves -> ZERO __syncthreads()!
struct QkvE8Lay64 {
  static constexpr int NA = 64;
  static constexpr int XS = NA * 128;              // 8,192 B: [64][128] e4m3 SWIZZLE_128B
  static constexpr int O_W = 2 * XS;               // 16,384 B
  static constexpr int O_META = O_W + 4 * WUP_E8_B;// 81,920 B
  static constexpr int O_SCK = O_META + NA * 2;    // half sScQ[64], half sScK[64]
  static constexpr int O_BARS = (O_SCK + NA * 2 + 63) & ~63;
  static constexpr int SMEM = O_BARS + 128;        // 82,368 B (2 CTAs/SM = 164.7 KiB <= 228 KiB)
  static_assert(2 * SMEM <= 232448, "atomQkv90LnE8K<64> fits 2 CTAs/SM");
};

template <bool PRE_NORMED, bool FULL, bool S5, bool C16>
__global__ void __launch_bounds__(512, 2) atomQkv90LnE8K(const __grid_constant__ QkvLnE8Params p) {
#if LF_TRI90
  static_assert(!S5 || !PRE_NORMED, "atomQkv90LnE8K S5 requires !PRE_NORMED");
  static_assert(!C16 || S5, "atomQkv90LnE8K C16 requires S5");
  using L = QkvE8Lay64;
  constexpr int NA = L::NA, RW = NA / 16; // RW = 4
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + L::XS;
  uint8_t* sW  = smem + L::O_W;
  half* sScQ = reinterpret_cast<half*>(smem + L::O_META);
  half* sScK = reinterpret_cast<half*>(smem + L::O_SCK);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
#pragma unroll
    for (int s = 0; s < 4; ++s) barInit(full + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_E8_B);
      barExpect(full + s, WUP_E8_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
    }
  }
  const int a0 = (S5 ? (int)blockIdx.x : atomTileIdx5(p.A, p.q1)) * NA;
  const uint32_t gran = (uint32_t)(lane >> 2), sub = (uint32_t)(lane & 3) << 2;
  auto quantStore = [&](float4 v, uint8_t* dst, half* sSc, int srow) __attribute__((always_inline)) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    const float inv = (mx > 1e-7f) ? (X_TGT / mx) : 0.f;
    if (lane == 0) sSc[srow] = __float2half_rn(mx * (1.f / X_TGT));
    const uint32_t off = (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
    *reinterpret_cast<uint32_t*>(dst + off) = packE4m3x4D(v, inv);
  };
  if constexpr (PRE_NORMED) {
    PDL_WAIT();
    PDL_TRIGGER();
    uint2 xqR[RW], xkR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = a0 + warp * RW + r;
      if (FULL || row < p.A) {
        xqR[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
        xkR[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
      } else {
        xqR[r] = make_uint2(0u, 0u); xkR[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r;
      quantStore(u2f4(xqR[r]), sXq, sScQ, srow);
      quantStore(u2f4(xkR[r]), sXk, sScK, srow);
    }
  } else {
    constexpr int NC = S5 ? 2 : RW;
    const int idx0 = a0 + warp * RW;
    const int pos0 = S5 ? (idx0 / 5) : 0;
    const int rem0 = S5 ? (idx0 - pos0 * 5) : 0;
    auto ci = [&](int r) {
      if constexpr (!S5) return r;
      else return (rem0 + r >= 5) ? 1 : 0;
    };
    auto rowOf = [&](int r) {
      if constexpr (!S5) return idx0 + r;
      else { const int d = (rem0 + r >= 5) ? 1 : 0, smp = (rem0 + r) - 5 * d; return smp * p.q1 + pos0 + d; }
    };
    const bool warpOk = S5 && ((p.q1 & 31) == 0);
    auto okOf = [&](int r) {
      if constexpr (FULL) return true;
      else return warpOk ? (idx0 < p.A) : ((idx0 + r) < p.A);
    };
    float4 qs5[C16 ? 1 : NC], qh5[C16 ? 1 : NC], ks5[C16 ? 1 : NC], kh5[C16 ? 1 : NC];
    uint2 qs5h[C16 ? NC : 1], qh5b[C16 ? NC : 1], ks5h[C16 ? NC : 1], kh5b[C16 ? NC : 1];
    const int Q = p.q1;
    if constexpr (S5) {
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const int pr = pos0 + c;
        if constexpr (C16) {
          if (pr < Q) {
            qs5h[c] = __ldca(reinterpret_cast<const uint2*>(p.qScale16 + (size_t)pr * 128) + lane);
            qh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.qShift16 + (size_t)pr * 128) + lane);
            ks5h[c] = __ldca(reinterpret_cast<const uint2*>(p.kScale16 + (size_t)pr * 128) + lane);
            kh5b[c] = __ldca(reinterpret_cast<const uint2*>(p.kShift16 + (size_t)pr * 128) + lane);
          } else {
            qs5h[c] = qh5b[c] = ks5h[c] = kh5b[c] = make_uint2(0u, 0u);
          }
        } else {
          if (pr < Q) {
            qs5[c] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
            qh5[c] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
            ks5[c] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh5[c] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            qs5[c] = qh5[c] = ks5[c] = kh5[c] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = idx0 + r;
        if (FULL || row < p.A) {
          const int pr = fastMod(row, Q, p.invQ);
          qs5[r] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          qh5[r] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
          ks5[r] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
          kh5[r] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
        } else {
          qs5[r] = qh5[r] = ks5[r] = kh5[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    }
    PDL_WAIT();
    PDL_TRIGGER();
    float4 vR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      if (okOf(r)) {
        if constexpr (C16) {
          vR[r] = p.actIn16 ? bf2f4(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128)[lane])
                            : reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        } else {
          vR[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        }
      } else {
        vR[r] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = warp * RW + r;
      float4 fq = make_float4(0.f, 0.f, 0.f, 0.f), fk = make_float4(0.f, 0.f, 0.f, 0.f);
      if (okOf(r)) {
        const float4 v = vR[r];
        const int c = ci(r);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float mi = -mean * inv;
        const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
        float4 qs, qh, ks, kh;
        if constexpr (C16) {
          qs = u2f4(selU2<NC>(qs5h, c)); qh = bf2f4(selU2<NC>(qh5b, c));
          ks = u2f4(selU2<NC>(ks5h, c)); kh = bf2f4(selU2<NC>(kh5b, c));
        } else {
          qs = selF4<NC>(qs5, c); qh = selF4<NC>(qh5, c);
          ks = selF4<NC>(ks5, c); kh = selF4<NC>(kh5, c);
        }
        fq = make_float4(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y), fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w));
        fk = make_float4(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y), fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w));
      }
      quantStore(fq, sXq, sScQ, srow);
      quantStore(fk, sXk, sScK, srow);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_E8_B);
  const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
  const int w4 = warp & 3, mi = lane >> 3, mj = lane & 7;
  uint32_t acc0H[16], acc1H[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaE8h64<0>(acc0H, dSt + 0u,          dSx + 0u);
  mmaE8h64<0>(acc1H, dSt + 512u + 0u,   dSx + 0u);
  mmaE8h64<1>(acc0H, dSt + 2u,          dSx + 2u);
  mmaE8h64<1>(acc1H, dSt + 512u + 2u,   dSx + 2u);
  mmaE8h64<1>(acc0H, dSt + 4u,          dSx + 4u);
  mmaE8h64<1>(acc1H, dSt + 512u + 4u,   dSx + 4u);
  mmaE8h64<1>(acc0H, dSt + 6u,          dSx + 6u);
  mmaE8h64<1>(acc1H, dSt + 512u + 6u,   dSx + 6u);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);
  // Each WG reuses its own 16 KiB sW slice as two 8 KiB SWIZZLE_128B halves: WG-local barrier only!
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const uint32_t sO_u = st;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj;
    const int g16 = (2 * w4 + (mi & 1)) ^ (atom & 7);
    const uint32_t off = (uint32_t)(atom * 128 + (g16 << 4));
    stmT4(sO_u + off,         acc0H[2 * c0 + 0], acc0H[2 * c0 + 1], acc0H[2 * c0 + 2], acc0H[2 * c0 + 3]);
    stmT4(sO_u + 8192u + off, acc1H[2 * c0 + 0], acc1H[2 * c0 + 1], acc1H[2 * c0 + 2], acc1H[2 * c0 + 3]);
  }
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  const uint8_t* sO = sW + wg * WUP_E8_B;
  const half* mySc = (wg < 2) ? sScQ : sScK;
  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
  auto epRow = [&](int srow) {
    const int idx = a0 + srow;
    if constexpr (!S5) return idx;
    const int pos = idx / 5, smp = idx - pos * 5;
    return smp * p.q1 + pos;
  };
  if constexpr (!FULL && S5) {
    if (((p.q1 & 31) == 0) && (a0 + w4 * 16 >= p.A)) return;
  }
  if (FULL || (((a0 + NA <= p.A) || (S5 && ((p.q1 & 31) == 0))) && (((uintptr_t)dstBase & 15) == 0))) {
    const int halfSide = (lane & 15) >> 3;
    const int gCol = lane & 7;
    const int col8 = (lane & 15) * 8;
    const int sub16 = lane >> 4;
    const uint4 ws = __ldg(reinterpret_cast<const uint4*>(p.wSc + wg * 128 + col8));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int srow = w4 * 16 + 2 * j + sub16;
      const uint32_t sx2 = h2splat(mySc[srow]);
      const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4));
      uint4 v = *reinterpret_cast<const uint4*>(sO + off);
      v.x = hmul2u(hmul2u(v.x, ws.x), sx2);
      v.y = hmul2u(hmul2u(v.y, ws.y), sx2);
      v.z = hmul2u(hmul2u(v.z, ws.z), sx2);
      v.w = hmul2u(hmul2u(v.w, ws.w), sx2);
      const int row = epRow(srow);
      *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8) = v;
    }
  } else {
    const int halfSide = lane >> 4;
    const int gCol = (lane >> 1) & 7;
    const int sub8 = (lane & 1) << 3;
    const uint2 ws = __ldg(reinterpret_cast<const uint2*>(p.wSc + wg * 128) + lane);
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const int srow = w4 * 16 + r;
      if (a0 + srow < p.A) {
        const uint32_t sx2 = h2splat(mySc[srow]);
        const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4) + sub8);
        uint2 v = *reinterpret_cast<const uint2*>(sO + off);
        v.x = hmul2u(hmul2u(v.x, ws.x), sx2);
        v.y = hmul2u(hmul2u(v.y, ws.y), sx2);
        const int row = epRow(srow);
        reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = v;
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// 2 CTAs/SM atom FFN (NA=64, 384 thr, setmaxnreg 24/104 -> 29,696 <= 30,720 reg pool, REG:80 STACK:0):
//   C16=true  (8a): bf16 aRegB[8] + NST=3 -> 99.8 KiB SMEM (2 CTAs/SM = 199.7 KiB <= 228 KiB)
//   C16=false (8d): exact fp32 sAct[64][128] + NST=2 -> 108.5 KiB SMEM (2 CTAs/SM = 217.1 KiB <= 228 KiB)
template <bool HAS_TR2, bool C16> struct FfnE8Lay64 {
  static constexpr int NA = 64;
  static constexpr bool ACT_REG = C16;
  static constexpr int NST = C16 ? 3 : 2;
  static constexpr int XS = NA * 128;                 // 8,192 B: [64][128] e4m3 SWIZZLE_128B
  static constexpr int HS = NA * 64;                  // 4,096 B: [64][64]  e4m3 SWIZZLE_64B
  static constexpr int ATT_STR = 272;                 // [64][128] f16 + 16 B pad
  static constexpr int O_X = NST * STG_E8_B;          // 73,728 (C16) or 49,152 (!C16)
  static constexpr int O_ACT = O_X + XS;              // 81,920 (C16) or 57,344 (!C16)
  static constexpr int ACT_B = ACT_REG ? 0 : (NA * 128 * 4); // 0 (C16) or 32,768 (!C16 exact fp32)
  static constexpr int O_H = O_ACT + ACT_B;           // sH[2][64][64] overlapped with sAtt[64][272]
  static constexpr int H_ATT_B = (HAS_TR2 && NA * ATT_STR > 2 * HS) ? (NA * ATT_STR) : (2 * HS);
  static constexpr int O_SC = (O_H + H_ATT_B + 63) & ~63;
  static constexpr int O_BARS = (O_SC + NA * 2 + 63) & ~63;
  static constexpr int SMEM = O_BARS + 256;
  static_assert(2 * SMEM <= 232448, "atomFfn90LnE8K<64> fits 2 CTAs/SM");
  static_assert(2 * NA * ATT_STR <= O_ACT, "atomFfn90LnE8K<64> epilogue scratch fits before sAct");
};

template <bool HAS_TR2, bool FULL, bool S5, bool C16>
__global__ void __launch_bounds__(384, 2) atomFfn90LnE8K(const __grid_constant__ LnE8Params p) {
#if LF_TRI90
  static_assert(!C16 || S5, "atomFfn90LnE8K C16 requires S5");
  using L = FfnE8Lay64<HAS_TR2, C16>;
  constexpr int NA = L::NA, NST = L::NST, RW = NA / 8; // RW = 8
  constexpr int NC = S5 ? 3 : RW;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStg = smem;
  uint8_t* sX   = smem + L::O_X;
  float*   sAct = reinterpret_cast<float*>(smem + L::O_ACT);
  half*    sSc  = reinterpret_cast<half*>(smem + L::O_SC);
  uint64_t* full  = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tm_up), "l"(&p.tm_dn));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_E8_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_E8_B);
        barExpect(full + s, STG_E8_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + WUP_E8_B, &p.tm_dn, full + s, 0, 0, h);
      }
    }
    return;
  }
  // 2 CTAs/SM (__launch_bounds__(384, 2) -> 384*80 = 30,720 CTA reg pool): 256*104 + 128*24 = 29,696 <= 30,720!
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4, w4 = cwarp & 3;
  const int a0 = (S5 ? (int)blockIdx.x : atomTileIdx5(p.A, p.q1)) * NA;
  const int idx0 = a0 + cwarp * RW;
  const int pos0 = S5 ? (idx0 / 5) : 0;
  const int rem0 = S5 ? (idx0 - pos0 * 5) : 0;
  auto ci = [&](int r) {
    if constexpr (!S5) return r;
    else { const int u = rem0 + r; return (u >= 10) ? 2 : ((u >= 5) ? 1 : 0); }
  };
  auto rowOf = [&](int r) {
    if constexpr (!S5) return idx0 + r;
    else { const int u = rem0 + r, d = (u >= 10) ? 2 : ((u >= 5) ? 1 : 0), smp = u - 5 * d; return smp * p.q1 + pos0 + d; }
  };
  const bool warpOk = S5 && ((p.q1 & 31) == 0);
  auto okOf = [&](int r) {
    if constexpr (FULL) return true;
    else return warpOk ? (idx0 < p.A) : ((idx0 + r) < p.A);
  };
  float4 gPre[C16 ? 1 : NC], scPre[C16 ? 1 : NC], shPre[C16 ? 1 : NC];
  uint2 gPreH[C16 ? NC : 1], scPreH[C16 ? NC : 1], shPreB[C16 ? NC : 1];
  uint2 aRegB[L::ACT_REG ? RW : 1];
  const int Q = p.q1;
  auto stActS = [&](int r, int srow, float4 v) __attribute__((always_inline)) {
    if constexpr (L::ACT_REG) aRegB[r] = f42bf2(v);
    else                      reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
  };
  auto ldActS = [&](int r, int srow) __attribute__((always_inline)) -> float4 {
    if constexpr (L::ACT_REG) return bf2f4(aRegB[r]);
    else                      return reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
  };
  {
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      const int row = rowOf(r);
      if constexpr (L::ACT_REG) {
        if (okOf(r)) {
          aRegB[r] = p.actIn16 ? __ldca(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128) + lane)
                               : f42bf2(__ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane));
        } else { aRegB[r] = make_uint2(0u, 0u); }
      } else {
        const float4 v = okOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
      }
    }
    if constexpr (S5) {
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const int pr = pos0 + c;
        if constexpr (C16) {
          if (pr < Q) {
            gPreH[c]  = __ldca(reinterpret_cast<const uint2*>(p.gate16  + (size_t)pr * 128) + lane);
            scPreH[c] = __ldca(reinterpret_cast<const uint2*>(p.scale16 + (size_t)pr * 128) + lane);
            shPreB[c] = __ldca(reinterpret_cast<const uint2*>(p.shift16 + (size_t)pr * 128) + lane);
          } else { gPreH[c] = scPreH[c] = shPreB[c] = make_uint2(0u, 0u); }
        } else {
          if (pr < Q) {
            gPre[c]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
            scPre[c] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
            shPre[c] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
          } else { gPre[c] = scPre[c] = shPre[c] = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int row = idx0 + r;
        if (FULL || row < p.A) {
          const int pr = fastMod(row, Q, p.invQ);
          gPre[r]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[r] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[r] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else { gPre[r] = scPre[r] = shPre[r] = make_float4(0.f, 0.f, 0.f, 0.f); }
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();

  const uint32_t sX_u = su(sX);
  const uint32_t gran = (uint32_t)(lane >> 2), sub = (uint32_t)(lane & 3) << 2;
  const int mi = lane >> 3, mj = lane & 7, g = lane >> 2, q = lane & 3;
  auto quantStoreX = [&](float4 v, int srow) __attribute__((always_inline)) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    const float inv = (mx > 1e-7f) ? (X_TGT / mx) : 0.f;
    if (lane == 0) sSc[srow] = __float2half_rn(mx * (1.f / X_TGT));
    const uint32_t off = (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
    *reinterpret_cast<uint32_t*>(sX + off) = packE4m3x4D(v, inv);
  };

  if constexpr (HAS_TR2) {
    uint8_t* sAtt = smem + L::O_H;
    uint2 yR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      yR[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      quantStoreX(u2f4(yR[r]), cwarp * RW + r);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
    uint32_t attH[16];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(attH, dSt + 0u, dSx + 0u);
    mmaE8h64<1>(attH, dSt + 2u, dSx + 2u);
    mmaE8h64<1>(attH, dSt + 4u, dSx + 4u);
    mmaE8h64<1>(attH, dSt + 6u, dSx + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    const uint2 wTr2Sc2 = __ldg(reinterpret_cast<const uint2*>(p.wUpSc) + lane);
    const float4 wTr2Sc = u2f4(wTr2Sc2);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(attH);
    const uint32_t sAtt_u = su(sAtt);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2),
            attH[2 * c0 + 0], attH[2 * c0 + 1], attH[2 * c0 + 2], attH[2 * c0 + 3]);
    }
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      float4 xn = make_float4(0.f, 0.f, 0.f, 0.f);
      if (okOf(r)) {
        float4 v = ldActS(r, srow);
        const float scY = __half2float(sSc[srow]);
        const float4 dvRaw = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
        const int c = ci(r);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selU2<NC>(gPreH, c)); sc = u2f4(selU2<NC>(scPreH, c)); sh = bf2f4(selU2<NC>(shPreB, c));
        } else {
          gv = selF4<NC>(gPre, c); sc = selF4<NC>(scPre, c); sh = selF4<NC>(shPre, c);
        }
        v.x += (dvRaw.x * wTr2Sc.x * scY) * gv.x;
        v.y += (dvRaw.y * wTr2Sc.y * scY) * gv.y;
        v.z += (dvRaw.z * wTr2Sc.z * scY) * gv.z;
        v.w += (dvRaw.w * wTr2Sc.w * scY) * gv.w;
        stActS(r, srow, v);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float miF = -mean * inv;
        xn = make_float4(fmaf(sc.x, fmaf(v.x, inv, miF), sh.x), fmaf(sc.y, fmaf(v.y, inv, miF), sh.y),
                         fmaf(sc.z, fmaf(v.z, inv, miF), sh.z), fmaf(sc.w, fmaf(v.w, inv, miF), sh.w));
      }
      quantStoreX(xn, srow);
    }
  } else {
    uint2 yR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      yR[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      float4 xn = make_float4(0.f, 0.f, 0.f, 0.f);
      if (okOf(r)) {
        float4 v = ldActS(r, srow);
        const float4 dv = u2f4(yR[r]);
        const int c = ci(r);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selU2<NC>(gPreH, c)); sc = u2f4(selU2<NC>(scPreH, c)); sh = bf2f4(selU2<NC>(shPreB, c));
        } else {
          gv = selF4<NC>(gPre, c); sc = selF4<NC>(scPre, c); sh = selF4<NC>(shPre, c);
        }
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        stActS(r, srow, v);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float miF = -mean * inv;
        xn = make_float4(fmaf(sc.x, fmaf(v.x, inv, miF), sh.x), fmaf(sc.y, fmaf(v.y, inv, miF), sh.y),
                         fmaf(sc.z, fmaf(v.z, inv, miF), sh.z), fmaf(sc.w, fmaf(v.w, inv, miF), sh.w));
      }
      quantStoreX(xn, srow);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  auto ldSx = [&](int c) __attribute__((always_inline)) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(sSc + 8 * c + 2 * q);
  };
  uint32_t o0H[16], o1H[16];
  if (p.nChunks <= wg) {
#pragma unroll
    for (int i = 0; i < 16; ++i) { o0H[i] = 0u; o1H[i] = 0u; }
  }
  uint8_t* sH = smem + L::O_H + wg * L::HS;
  const uint32_t sH_u = su(sH);
  const uint64_t dSx0 = desc128(sX_u), dSh0 = desc64E8(sH_u);
  const int mA = 16 * w4 + g, mB = mA + 8;
  int prevS = -1;
  for (int h = wg; h < p.nChunks; h += 2) {
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    if constexpr (NST == 2) {
      if (prevS >= 0) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceR(o0H); fenceR(o1H);
        if (lane == 0) barArrive(empty + prevS);
        prevS = -1;
      }
    }
    const half* chSc = p.wUpSc + hi * 128;
    const uint32_t wGA = hmul2u(h2splat(__ldg(chSc + mA)), 0x38003800u);
    const uint32_t wGB = hmul2u(h2splat(__ldg(chSc + mB)), 0x38003800u);
    const uint32_t wVA = h2splat(__ldg(chSc + 64 + mA));
    const uint32_t wVB = h2splat(__ldg(chSc + 64 + mB));
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_E8_B);
    const uint64_t dSt = desc128(st);
    uint32_t gvH[16], vvH[16];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(gvH, dSt + 0u, dSx0 + 0u);
    mmaE8h64<1>(gvH, dSt + 2u, dSx0 + 2u);
    mmaE8h64<1>(gvH, dSt + 4u, dSx0 + 4u);
    mmaE8h64<1>(gvH, dSt + 6u, dSx0 + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(vvH, dSt + 512u + 0u, dSx0 + 0u);
    mmaE8h64<1>(vvH, dSt + 512u + 2u, dSx0 + 2u);
    mmaE8h64<1>(vvH, dSt + 512u + 4u, dSx0 + 4u);
    mmaE8h64<1>(vvH, dSt + 512u + 6u, dSx0 + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fenceR(gvH);
    if (prevS >= 0) {
      fenceR(o0H); fenceR(o1H);
      if (lane == 0) barArrive(empty + prevS);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t sxc = ldSx(c);
      uint32_t gA = hmul2u(hmul2u(gvH[2 * c + 0], wGA), sxc);
      uint32_t gB = hmul2u(hmul2u(gvH[2 * c + 1], wGB), sxc);
      uint32_t thA, thB;
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(thA) : "r"(gA));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(thB) : "r"(gB));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(gvH[2 * c + 0]) : "r"(gA), "r"(thA));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(gvH[2 * c + 1]) : "r"(gB), "r"(thB));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(vvH);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 4 * j;
      uint32_t r0 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 0) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 0) + 0], wVA), ldSx(c0 + 0))),
                                   hmul2u(gvH[2 * (c0 + 0) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 0) + 1], wVB), ldSx(c0 + 0))));
      uint32_t r1 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 1) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 1) + 0], wVA), ldSx(c0 + 1))),
                                   hmul2u(gvH[2 * (c0 + 1) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 1) + 1], wVB), ldSx(c0 + 1))));
      uint32_t r2 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 2) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 2) + 0], wVA), ldSx(c0 + 2))),
                                   hmul2u(gvH[2 * (c0 + 2) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 2) + 1], wVB), ldSx(c0 + 2))));
      uint32_t r3 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 3) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 3) + 0], wVA), ldSx(c0 + 3))),
                                   hmul2u(gvH[2 * (c0 + 3) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 3) + 1], wVB), ldSx(c0 + 3))));
      const int atom = 32 * j + 8 * mi + mj;
      stmT4(sH_u + (uint32_t)(atom * 64 + ((w4 ^ ((atom >> 1) & 3)) << 4)), r0, r1, r2, r3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const uint64_t dWd = desc64E8(st + (uint32_t)WUP_E8_B);
    if (h != wg) { fenceR(o0H); fenceR(o1H); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if (h == wg) {
      mmaE8h64<0>(o0H, dWd + 0u,   dSh0 + 0u);
      mmaE8h64<0>(o1H, dWd + 256u, dSh0 + 0u);
    } else {
      mmaE8h64<1>(o0H, dWd + 0u,   dSh0 + 0u);
      mmaE8h64<1>(o1H, dWd + 256u, dSh0 + 0u);
    }
    mmaE8h64<1>(o0H, dWd + 2u,        dSh0 + 2u);
    mmaE8h64<1>(o1H, dWd + 256u + 2u, dSh0 + 2u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    prevS = s;
  }

  float4 tg10[C16 ? 1 : NC];
  uint2 tg10H[C16 ? NC : 1];
  float pm10[NC];
  const float4 wDnSc = __ldg(reinterpret_cast<const float4*>(p.wDnSc) + lane);
  if constexpr (S5) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int pr = pos0 + c;
      if constexpr (C16) {
        if (pr < Q) {
          tg10H[c] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
          pm10[c]  = p.postMask ? __ldg(p.postMask + pr) : 1.f;
        } else { tg10H[c] = make_uint2(0u, 0u); pm10[c] = 1.f; }
      } else {
        if (pr < Q) {
          tg10[c] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
          pm10[c] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
        } else { tg10[c] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[c] = 1.f; }
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = idx0 + r;
      if (FULL || row < p.A) {
        const int pr = fastMod(row, Q, p.invQ);
        tg10[r] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        pm10[r] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
      } else { tg10[r] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[r] = 1.f; }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(o0H); fenceR(o1H);
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  constexpr int OSTRH = L::ATT_STR;
  uint8_t* sO0h = smem;
  uint8_t* sO1h = sO0h + NA * OSTRH;
  const uint32_t myOh_u = su(wg ? sO1h : sO0h);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    stmT4(myOh_u + (uint32_t)(atom * OSTRH + row0 * 2),
          o0H[2 * c0 + 0], o0H[2 * c0 + 1], o0H[2 * c0 + 2], o0H[2 * c0 + 3]);
    stmT4(myOh_u + (uint32_t)(atom * OSTRH + (64 + row0) * 2),
          o1H[2 * c0 + 0], o1H[2 * c0 + 1], o1H[2 * c0 + 2], o1H[2 * c0 + 3]);
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int srow = cwarp * RW + r, row = rowOf(r);
    if (okOf(r)) {
      const float4 v0 = u2f4(*reinterpret_cast<const uint2*>(sO0h + srow * OSTRH + lane * 8));
      const float4 v1 = u2f4(*reinterpret_cast<const uint2*>(sO1h + srow * OSTRH + lane * 8));
      float4 xv = ldActS(r, srow);
      const int c = ci(r);
      float4 tgv;
      if constexpr (C16) tgv = u2f4(selU2<NC>(tg10H, c));
      else               tgv = selF4<NC>(tg10, c);
      xv.x += (v0.x + v1.x) * wDnSc.x * tgv.x;
      xv.y += (v0.y + v1.y) * wDnSc.y * tgv.y;
      xv.z += (v0.z + v1.z) * wDnSc.z * tgv.z;
      xv.w += (v0.w + v1.w) * wDnSc.w * tgv.w;
      if (p.postMask) {
        const float m = selF1<NC>(pm10, c);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      if constexpr (C16) {
        if (p.actOut16) reinterpret_cast<uint2*>(p.actBf16 + (size_t)row * 128)[lane] = f42bf2(xv);
        else            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
      } else {
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
      }
      if (p.act16Out) {
        const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
        reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// 2 CTAs/SM fused Atom Ffn(b) + Qkv(b+1) E8 kernel (NA=64, 384t, S5=true, 100% bit-exact with atomFfn90LnE8K + atomQkv90LnE8K).
template <bool HAS_TR2, bool C16> struct FfnQkvE8Lay64 {
  static constexpr int NA = 64;
  static constexpr bool ACT_REG = C16;
  static constexpr int NST = C16 ? 3 : 2;
  static constexpr int XS = NA * 128;                 // 8,192 B: [64][128] e4m3 SWIZZLE_128B
  static constexpr int HS = NA * 64;                  // 4,096 B: [64][64]  e4m3 SWIZZLE_64B
  static constexpr int ATT_STR = 272;                 // [64][128] f16 + 16 B pad
  static constexpr int O_X = NST * STG_E8_B;          // 73,728 (C16) or 49,152 (!C16)
  static constexpr int O_ACT = O_X + XS;              // 81,920 (C16) or 57,344 (!C16)
  static constexpr int ACT_B = ACT_REG ? 0 : (NA * 128 * 4); // 0 (C16) or 32,768 (!C16)
  static constexpr int O_H = O_ACT + ACT_B;           // 81,920 (C16) or 90,112 (!C16); reused as sXk (8 KiB)
  static constexpr int H_ATT_B = (HAS_TR2 && NA * ATT_STR > 2 * HS) ? (NA * ATT_STR) : (2 * HS);
  static constexpr int O_SC = (O_H + H_ATT_B + 63) & ~63;
  static constexpr int O_SCK = O_SC + NA * 2;
  static constexpr int O_BARS = (O_SCK + NA * 2 + 63) & ~63;
  static constexpr int SMEM = O_BARS + 256;
  static_assert(2 * SMEM <= 232448, "atomFfnQkv90LnE8K<64> fits 2 CTAs/SM");
  static_assert(2 * NA * ATT_STR <= O_X, "atomFfnQkv90LnE8K<64> sO0h+sO1h fits before sXq");
  static_assert(H_ATT_B >= XS && (O_X % 1024) == 0 && (O_H % 1024) == 0, "atomFfnQkv90LnE8K sXq/sXk");
  static_assert(!C16 || (36864 >= 2 * NA * ATT_STR && 53248 + WUP_E8_B <= O_X), "C16 overlapped Q/K slots");
  static_assert(C16 || ((O_ACT % 1024) == 0 && O_ACT + 2 * WUP_E8_B <= O_H && 2 * WUP_E8_B <= O_X), "!C16 QKV slots");
};

template <bool HAS_TR2, bool FULL, bool C16>
__global__ void __launch_bounds__(384, 2) atomFfnQkv90LnE8K(const __grid_constant__ FfnQkvE8Params p) {
#if LF_TRI90
  using L = FfnQkvE8Lay64<HAS_TR2, C16>;
  constexpr int NA = L::NA, NST = L::NST, RW = NA / 8, NC = 3; // RW = 8, S5 = true
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStg = smem;
  uint8_t* sX   = smem + L::O_X;
  float*   sAct = reinterpret_cast<float*>(smem + L::O_ACT);
  half*    sSc  = reinterpret_cast<half*>(smem + L::O_SC);
  half*    sScK = reinterpret_cast<half*>(smem + L::O_SCK);
  uint64_t* full      = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty     = full + NST;
  uint64_t* qkvFull   = empty + NST;
  uint64_t* ffnDone   = qkvFull + 4;
  uint64_t* qkvEpDone = ffnDone + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.tm_up), "l"(&p.tm_dn), "l"(&p.tm_qkv));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4); }
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(qkvFull + s, 1); }
    barInit(ffnDone, 1);
    barInit(qkvEpDone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg_all == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      if constexpr (HAS_TR2) {
        const uint32_t st = su(sStg);
        barExpect(full, WUP_E8_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_E8_B);
        barExpect(full + s, STG_E8_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + WUP_E8_B, &p.tm_dn, full + s, 0, 0, h);
      }
      if constexpr (C16) {
        barWait(ffnDone, 0);
        barExpect(qkvFull + 0, WUP_E8_B); tma3(su(smem + 36864), &p.tm_qkv, qkvFull + 0, 0, 0, 0);
        barExpect(qkvFull + 2, WUP_E8_B); tma3(su(smem + 53248), &p.tm_qkv, qkvFull + 2, 0, 0, 2);
        barWait(qkvEpDone, 0);
        barExpect(qkvFull + 1, WUP_E8_B); tma3(su(smem + 0),     &p.tm_qkv, qkvFull + 1, 0, 0, 1);
        barExpect(qkvFull + 3, WUP_E8_B); tma3(su(smem + 16384), &p.tm_qkv, qkvFull + 3, 0, 0, 3);
      } else {
        barWait(qkvEpDone, 0);
        barExpect(qkvFull + 0, WUP_E8_B); tma3(su(smem + 0),                    &p.tm_qkv, qkvFull + 0, 0, 0, 0);
        barExpect(qkvFull + 2, WUP_E8_B); tma3(su(smem + L::O_ACT),             &p.tm_qkv, qkvFull + 2, 0, 0, 2);
        barExpect(qkvFull + 1, WUP_E8_B); tma3(su(smem + 16384),                &p.tm_qkv, qkvFull + 1, 0, 0, 1);
        barExpect(qkvFull + 3, WUP_E8_B); tma3(su(smem + L::O_ACT + 16384),     &p.tm_qkv, qkvFull + 3, 0, 0, 3);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
  const int wg = __shfl_sync(~0u, wg_all - 1, 0), cwarp = warp - 4, w4 = cwarp & 3;
  const int a0 = (int)blockIdx.x * NA;
  const int idx0 = a0 + cwarp * RW;
  const int pos0 = idx0 / 5;
  const int rem0 = idx0 - pos0 * 5;
  auto ci = [&](int r) {
    const int u = rem0 + r; return (u >= 10) ? 2 : ((u >= 5) ? 1 : 0);
  };
  auto rowOf = [&](int r) {
    const int u = rem0 + r, d = (u >= 10) ? 2 : ((u >= 5) ? 1 : 0), smp = u - 5 * d;
    return smp * p.q1 + pos0 + d;
  };
  const bool warpOk = ((p.q1 & 31) == 0);
  auto okOf = [&](int r) {
    if constexpr (FULL) return true;
    else return warpOk ? (idx0 < p.A) : ((idx0 + r) < p.A);
  };
  float4 gPre[C16 ? 1 : NC], scPre[C16 ? 1 : NC], shPre[C16 ? 1 : NC];
  uint2 gPreH[C16 ? NC : 1], scPreH[C16 ? NC : 1], shPreB[C16 ? NC : 1];
  uint2 aRegB[L::ACT_REG ? RW : 1];
  const int Q = p.q1;
  auto stActS = [&](int r, int srow, float4 v) __attribute__((always_inline)) {
    if constexpr (L::ACT_REG) aRegB[r] = f42bf2(v);
    else                      reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
  };
  auto ldActS = [&](int r, int srow) __attribute__((always_inline)) -> float4 {
    if constexpr (L::ACT_REG) return bf2f4(aRegB[r]);
    else                      return reinterpret_cast<const float4*>(sAct + srow * 128)[lane];
  };
  {
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      const int row = rowOf(r);
      if constexpr (L::ACT_REG) {
        if (okOf(r)) {
          aRegB[r] = p.actIn16 ? __ldca(reinterpret_cast<const uint2*>(p.actBf16 + (size_t)row * 128) + lane)
                               : f42bf2(__ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane));
        } else { aRegB[r] = make_uint2(0u, 0u); }
      } else {
        const float4 v = okOf(r) ? __ldca(reinterpret_cast<const float4*>(p.act + (size_t)row * 128) + lane)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(sAct + srow * 128)[lane] = v;
      }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int pr = pos0 + c;
      if constexpr (C16) {
        if (pr < Q) {
          gPreH[c]  = __ldca(reinterpret_cast<const uint2*>(p.gate16  + (size_t)pr * 128) + lane);
          scPreH[c] = __ldca(reinterpret_cast<const uint2*>(p.scale16 + (size_t)pr * 128) + lane);
          shPreB[c] = __ldca(reinterpret_cast<const uint2*>(p.shift16 + (size_t)pr * 128) + lane);
        } else { gPreH[c] = scPreH[c] = shPreB[c] = make_uint2(0u, 0u); }
      } else {
        if (pr < Q) {
          gPre[c]  = __ldca(reinterpret_cast<const float4*>(p.gate  + (size_t)pr * 128) + lane);
          scPre[c] = __ldca(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
          shPre[c] = __ldca(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
        } else { gPre[c] = scPre[c] = shPre[c] = make_float4(0.f, 0.f, 0.f, 0.f); }
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();

  const uint32_t sX_u = su(sX);
  const uint32_t gran = (uint32_t)(lane >> 2), sub4 = (uint32_t)(lane & 3) << 2;
  const int mi = lane >> 3, mj = lane & 7, g = lane >> 2, q = lane & 3;
  auto quantStoreTo = [&](float4 v, uint8_t* dst, half* scDst, int srow) __attribute__((always_inline)) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    const float inv = (mx > 1e-7f) ? (X_TGT / mx) : 0.f;
    if (lane == 0) scDst[srow] = __float2half_rn(mx * (1.f / X_TGT));
    const uint32_t off = (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub4;
    *reinterpret_cast<uint32_t*>(dst + off) = packE4m3x4D(v, inv);
  };

  if constexpr (HAS_TR2) {
    uint8_t* sAtt = smem + L::O_H;
    uint2 yR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      yR[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      quantStoreTo(u2f4(yR[r]), sX, sSc, cwarp * RW + r);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    const uint64_t dSt = desc128(st), dSx = desc128(sX_u);
    uint32_t attH[16];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(attH, dSt + 0u, dSx + 0u);
    mmaE8h64<1>(attH, dSt + 2u, dSx + 2u);
    mmaE8h64<1>(attH, dSt + 4u, dSx + 4u);
    mmaE8h64<1>(attH, dSt + 6u, dSx + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    const uint2 wTr2Sc2 = __ldg(reinterpret_cast<const uint2*>(p.wUpSc) + lane);
    const float4 wTr2Sc = u2f4(wTr2Sc2);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(attH);
    const uint32_t sAtt_u = su(sAtt);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
      stmT4(sAtt_u + (uint32_t)(atom * L::ATT_STR + (64 * wg + row0) * 2),
            attH[2 * c0 + 0], attH[2 * c0 + 1], attH[2 * c0 + 2], attH[2 * c0 + 3]);
    }
    asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      float4 xn = make_float4(0.f, 0.f, 0.f, 0.f);
      if (okOf(r)) {
        float4 v = ldActS(r, srow);
        const float scY = __half2float(sSc[srow]);
        const float4 dvRaw = u2f4(*reinterpret_cast<const uint2*>(sAtt + srow * L::ATT_STR + lane * 8));
        const int c = ci(r);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selU2<NC>(gPreH, c)); sc = u2f4(selU2<NC>(scPreH, c)); sh = bf2f4(selU2<NC>(shPreB, c));
        } else {
          gv = selF4<NC>(gPre, c); sc = selF4<NC>(scPre, c); sh = selF4<NC>(shPre, c);
        }
        v.x += (dvRaw.x * wTr2Sc.x * scY) * gv.x;
        v.y += (dvRaw.y * wTr2Sc.y * scY) * gv.y;
        v.z += (dvRaw.z * wTr2Sc.z * scY) * gv.z;
        v.w += (dvRaw.w * wTr2Sc.w * scY) * gv.w;
        stActS(r, srow, v);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float miF = -mean * inv;
        xn = make_float4(fmaf(sc.x, fmaf(v.x, inv, miF), sh.x), fmaf(sc.y, fmaf(v.y, inv, miF), sh.y),
                         fmaf(sc.z, fmaf(v.z, inv, miF), sh.z), fmaf(sc.w, fmaf(v.w, inv, miF), sh.w));
      }
      quantStoreTo(xn, sX, sSc, srow);
    }
  } else {
    uint2 yR[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = rowOf(r);
      yR[r] = okOf(r) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int srow = cwarp * RW + r;
      float4 xn = make_float4(0.f, 0.f, 0.f, 0.f);
      if (okOf(r)) {
        float4 v = ldActS(r, srow);
        const float4 dv = u2f4(yR[r]);
        const int c = ci(r);
        float4 gv, sc, sh;
        if constexpr (C16) {
          gv = u2f4(selU2<NC>(gPreH, c)); sc = u2f4(selU2<NC>(scPreH, c)); sh = bf2f4(selU2<NC>(shPreB, c));
        } else {
          gv = selF4<NC>(gPre, c); sc = selF4<NC>(scPre, c); sh = selF4<NC>(shPre, c);
        }
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        stActS(r, srow, v);
        float sum = (v.x + v.y) + (v.z + v.w);
        float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
        const float mean = sum * (1.f / 128.f);
        const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
        const float miF = -mean * inv;
        xn = make_float4(fmaf(sc.x, fmaf(v.x, inv, miF), sh.x), fmaf(sc.y, fmaf(v.y, inv, miF), sh.y),
                         fmaf(sc.z, fmaf(v.z, inv, miF), sh.z), fmaf(sc.w, fmaf(v.w, inv, miF), sh.w));
      }
      quantStoreTo(xn, sX, sSc, srow);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  auto ldSx = [&](int c) __attribute__((always_inline)) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(sSc + 8 * c + 2 * q);
  };
  uint32_t o0H[16], o1H[16];
  if (p.nChunks <= wg) {
#pragma unroll
    for (int i = 0; i < 16; ++i) { o0H[i] = 0u; o1H[i] = 0u; }
  }
  uint8_t* sH = smem + L::O_H + wg * L::HS;
  const uint32_t sH_u = su(sH);
  const uint64_t dSx0 = desc128(sX_u), dSh0 = desc64E8(sH_u);
  const int mA = 16 * w4 + g, mB = mA + 8;
  int prevS = -1;
  for (int h = wg; h < p.nChunks; h += 2) {
    const int hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    if constexpr (NST == 2) {
      if (prevS >= 0) {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceR(o0H); fenceR(o1H);
        if (lane == 0) barArrive(empty + prevS);
        prevS = -1;
      }
    }
    const half* chSc = p.wUpSc + hi * 128;
    const uint32_t wGA = hmul2u(h2splat(__ldg(chSc + mA)), 0x38003800u);
    const uint32_t wGB = hmul2u(h2splat(__ldg(chSc + mB)), 0x38003800u);
    const uint32_t wVA = h2splat(__ldg(chSc + 64 + mA));
    const uint32_t wVB = h2splat(__ldg(chSc + 64 + mB));
    barWait(full + s, (hi / NST) & 1);
    const uint32_t st = su(sStg + s * STG_E8_B);
    const uint64_t dSt = desc128(st);
    uint32_t gvH[16], vvH[16];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(gvH, dSt + 0u, dSx0 + 0u);
    mmaE8h64<1>(gvH, dSt + 2u, dSx0 + 2u);
    mmaE8h64<1>(gvH, dSt + 4u, dSx0 + 4u);
    mmaE8h64<1>(gvH, dSt + 6u, dSx0 + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(vvH, dSt + 512u + 0u, dSx0 + 0u);
    mmaE8h64<1>(vvH, dSt + 512u + 2u, dSx0 + 2u);
    mmaE8h64<1>(vvH, dSt + 512u + 4u, dSx0 + 4u);
    mmaE8h64<1>(vvH, dSt + 512u + 6u, dSx0 + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fenceR(gvH);
    if (prevS >= 0) {
      fenceR(o0H); fenceR(o1H);
      if (lane == 0) barArrive(empty + prevS);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t sxc = ldSx(c);
      uint32_t gA = hmul2u(hmul2u(gvH[2 * c + 0], wGA), sxc);
      uint32_t gB = hmul2u(hmul2u(gvH[2 * c + 1], wGB), sxc);
      uint32_t thA, thB;
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(thA) : "r"(gA));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(thB) : "r"(gB));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(gvH[2 * c + 0]) : "r"(gA), "r"(thA));
      asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(gvH[2 * c + 1]) : "r"(gB), "r"(thB));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceR(vvH);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 4 * j;
      uint32_t r0 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 0) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 0) + 0], wVA), ldSx(c0 + 0))),
                                   hmul2u(gvH[2 * (c0 + 0) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 0) + 1], wVB), ldSx(c0 + 0))));
      uint32_t r1 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 1) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 1) + 0], wVA), ldSx(c0 + 1))),
                                   hmul2u(gvH[2 * (c0 + 1) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 1) + 1], wVB), ldSx(c0 + 1))));
      uint32_t r2 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 2) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 2) + 0], wVA), ldSx(c0 + 2))),
                                   hmul2u(gvH[2 * (c0 + 2) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 2) + 1], wVB), ldSx(c0 + 2))));
      uint32_t r3 = packE4m3PairH2(hmul2u(gvH[2 * (c0 + 3) + 0], hmul2u(hmul2u(vvH[2 * (c0 + 3) + 0], wVA), ldSx(c0 + 3))),
                                   hmul2u(gvH[2 * (c0 + 3) + 1], hmul2u(hmul2u(vvH[2 * (c0 + 3) + 1], wVB), ldSx(c0 + 3))));
      const int atom = 32 * j + 8 * mi + mj;
      stmT4(sH_u + (uint32_t)(atom * 64 + ((w4 ^ ((atom >> 1) & 3)) << 4)), r0, r1, r2, r3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    const uint64_t dWd = desc64E8(st + (uint32_t)WUP_E8_B);
    if (h != wg) { fenceR(o0H); fenceR(o1H); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    if (h == wg) {
      mmaE8h64<0>(o0H, dWd + 0u,   dSh0 + 0u);
      mmaE8h64<0>(o1H, dWd + 256u, dSh0 + 0u);
    } else {
      mmaE8h64<1>(o0H, dWd + 0u,   dSh0 + 0u);
      mmaE8h64<1>(o1H, dWd + 256u, dSh0 + 0u);
    }
    mmaE8h64<1>(o0H, dWd + 2u,        dSh0 + 2u);
    mmaE8h64<1>(o1H, dWd + 256u + 2u, dSh0 + 2u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    prevS = s;
  }

  float4 tg10[C16 ? 1 : NC];
  uint2 tg10H[C16 ? NC : 1];
  float pm10[NC];
  const float4 wDnSc = __ldg(reinterpret_cast<const float4*>(p.wDnSc) + lane);
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const int pr = pos0 + c;
    if constexpr (C16) {
      if (pr < Q) {
        tg10H[c] = __ldg(reinterpret_cast<const uint2*>(p.tg16 + (size_t)pr * 128) + lane);
        pm10[c]  = p.postMask ? __ldg(p.postMask + pr) : 1.f;
      } else { tg10H[c] = make_uint2(0u, 0u); pm10[c] = 1.f; }
    } else {
      if (pr < Q) {
        tg10[c] = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        pm10[c] = p.postMask ? __ldg(p.postMask + pr) : 1.f;
      } else { tg10[c] = make_float4(0.f, 0.f, 0.f, 0.f); pm10[c] = 1.f; }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(o0H); fenceR(o1H);
  if (prevS >= 0 && lane == 0) barArrive(empty + prevS);

  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if constexpr (C16) {
    if (cwarp == 0 && lane == 0) barArrive(ffnDone);
  }
  constexpr int OSTRH = L::ATT_STR;
  uint8_t* sO0h = smem;
  uint8_t* sO1h = sO0h + NA * OSTRH;
  const uint32_t myOh_u = su(wg ? sO1h : sO0h);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = 2 * j;
    const int atom = 8 * (c0 + (mi >> 1)) + mj, row0 = 16 * w4 + 8 * (mi & 1);
    stmT4(myOh_u + (uint32_t)(atom * OSTRH + row0 * 2),
          o0H[2 * c0 + 0], o0H[2 * c0 + 1], o0H[2 * c0 + 2], o0H[2 * c0 + 3]);
    stmT4(myOh_u + (uint32_t)(atom * OSTRH + (64 + row0) * 2),
          o1H[2 * c0 + 0], o1H[2 * c0 + 1], o1H[2 * c0 + 2], o1H[2 * c0 + 3]);
  }
  uint2 qsH[(C16 && HAS_TR2) ? NC : 1], qhB[(C16 && HAS_TR2) ? NC : 1], ksH[(C16 && HAS_TR2) ? NC : 1], khB[(C16 && HAS_TR2) ? NC : 1];
  if constexpr (C16 && HAS_TR2) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const int pr = pos0 + c;
      if (pr < Q) {
        qsH[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvQScale16 + (size_t)pr * 128) + lane);
        qhB[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvQShift16 + (size_t)pr * 128) + lane);
        ksH[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvKScale16 + (size_t)pr * 128) + lane);
        khB[c] = __ldca(reinterpret_cast<const uint2*>(p.qkvKShift16 + (size_t)pr * 128) + lane);
      } else { qsH[c] = qhB[c] = ksH[c] = khB[c] = make_uint2(0u, 0u); }
    }
  }
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");

  uint8_t* sXq = smem + L::O_X;
  uint8_t* sXk = smem + L::O_H;
  half* sScQ = sSc;
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int srow = cwarp * RW + r, row = rowOf(r);
    float4 fq = make_float4(0.f, 0.f, 0.f, 0.f), fk = make_float4(0.f, 0.f, 0.f, 0.f);
    if (okOf(r)) {
      const float4 v0 = u2f4(*reinterpret_cast<const uint2*>(sO0h + srow * OSTRH + lane * 8));
      const float4 v1 = u2f4(*reinterpret_cast<const uint2*>(sO1h + srow * OSTRH + lane * 8));
      float4 xv = ldActS(r, srow);
      const int c = ci(r);
      const int pr = pos0 + c;
      float4 tgv;
      if constexpr (C16) tgv = u2f4(selU2<NC>(tg10H, c));
      else               tgv = selF4<NC>(tg10, c);
      xv.x += (v0.x + v1.x) * wDnSc.x * tgv.x;
      xv.y += (v0.y + v1.y) * wDnSc.y * tgv.y;
      xv.z += (v0.z + v1.z) * wDnSc.z * tgv.z;
      xv.w += (v0.w + v1.w) * wDnSc.w * tgv.w;
      if (p.postMask) {
        const float m = selF1<NC>(pm10, c);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      if constexpr (C16) {
        if (p.actOut16) {
          const uint2 xb = f42bf2(xv);
          reinterpret_cast<uint2*>(p.actBf16 + (size_t)row * 128)[lane] = xb;
          xv = bf2f4(xb);
        } else {
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        }
      } else {
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
      }
      float sum = (xv.x + xv.y) + (xv.z + xv.w);
      float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
#pragma unroll
      for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
      const float mean = sum * (1.f / 128.f);
      const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + p.eps);
      const float miQ = -mean * inv;
      const float n0 = fmaf(xv.x, inv, miQ), n1 = fmaf(xv.y, inv, miQ), n2 = fmaf(xv.z, inv, miQ), n3 = fmaf(xv.w, inv, miQ);
      float4 qs, qh, ks, kh;
      if constexpr (C16 && HAS_TR2) {
        qs = u2f4(selU2<NC>(qsH, c)); qh = bf2f4(selU2<NC>(qhB, c));
        ks = u2f4(selU2<NC>(ksH, c)); kh = bf2f4(selU2<NC>(khB, c));
      } else if constexpr (C16) {
        qs = u2f4(__ldca(reinterpret_cast<const uint2*>(p.qkvQScale16 + (size_t)pr * 128) + lane));
        qh = bf2f4(__ldca(reinterpret_cast<const uint2*>(p.qkvQShift16 + (size_t)pr * 128) + lane));
        ks = u2f4(__ldca(reinterpret_cast<const uint2*>(p.qkvKScale16 + (size_t)pr * 128) + lane));
        kh = bf2f4(__ldca(reinterpret_cast<const uint2*>(p.qkvKShift16 + (size_t)pr * 128) + lane));
      } else {
        qs = __ldca(reinterpret_cast<const float4*>(p.qkvQScale + (size_t)pr * 128) + lane);
        qh = __ldca(reinterpret_cast<const float4*>(p.qkvQShift + (size_t)pr * 128) + lane);
        ks = __ldca(reinterpret_cast<const float4*>(p.qkvKScale + (size_t)pr * 128) + lane);
        kh = __ldca(reinterpret_cast<const float4*>(p.qkvKShift + (size_t)pr * 128) + lane);
      }
      fq = make_float4(fmaf(qs.x, n0, qh.x), fmaf(qs.y, n1, qh.y), fmaf(qs.z, n2, qh.z), fmaf(qs.w, n3, qh.w));
      fk = make_float4(fmaf(ks.x, n0, kh.x), fmaf(ks.y, n1, kh.y), fmaf(ks.z, n2, kh.z), fmaf(ks.w, n3, kh.w));
    }
    quantStoreTo(fq, sXq, sScQ, srow);
    quantStoreTo(fk, sXk, sScK, srow);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 256;\n" ::: "memory");
  if (cwarp == 0 && lane == 0) barArrive(qkvEpDone);

  // ---- Block b+1 QKV: WG 0 runs Q (sl=0) & G (sl=1) on sXq; WG 1 runs K (sl=2) & V (sl=3) on sXk.
  // Overlap G/V WGMMA asynchronously behind Q/K SMEM-read + scale + global-store epilogue!
  const uint64_t dSxQkv = desc128(su(wg == 0 ? sXq : sXk));
  const half* myScQkv = (wg == 0) ? sScQ : sScK;
  half* dstBase = (wg == 0) ? p.qkvQg : p.qkvKv;
  auto epRow = [&](int srow) {
    const int idx = a0 + srow;
    const int pos = idx / 5, smp = idx - pos * 5;
    return smp * p.q1 + pos;
  };
  const bool skipWarp = !FULL && ((p.q1 & 31) == 0) && (a0 + w4 * 16 >= p.A);
  const bool fastEp = FULL || (((a0 + NA <= p.A) || ((p.q1 & 31) == 0)) && (((uintptr_t)dstBase & 15) == 0));
  const int sl0 = wg * 2, sl1 = wg * 2 + 1;
  const uint32_t sW_off0 = C16 ? (wg == 0 ? 36864u : 53248u) : (wg == 0 ? 0u : (uint32_t)L::O_ACT);
  const uint32_t sW_off1 = C16 ? (wg == 0 ? 0u     : 16384u) : (wg == 0 ? 16384u : (uint32_t)(L::O_ACT + 16384));
  auto issueQkvMma = [&](uint32_t (&acc0H)[16], uint32_t (&acc1H)[16], uint32_t st) __attribute__((always_inline)) {
    const uint64_t dSt = desc128(st);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaE8h64<0>(acc0H, dSt + 0u,          dSxQkv + 0u);
    mmaE8h64<0>(acc1H, dSt + 512u + 0u,   dSxQkv + 0u);
    mmaE8h64<1>(acc0H, dSt + 2u,          dSxQkv + 2u);
    mmaE8h64<1>(acc1H, dSt + 512u + 2u,   dSxQkv + 2u);
    mmaE8h64<1>(acc0H, dSt + 4u,          dSxQkv + 4u);
    mmaE8h64<1>(acc1H, dSt + 512u + 4u,   dSxQkv + 4u);
    mmaE8h64<1>(acc0H, dSt + 6u,          dSxQkv + 6u);
    mmaE8h64<1>(acc1H, dSt + 512u + 6u,   dSxQkv + 6u);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };
  auto storeQkvStm = [&](const uint32_t (&acc0H)[16], const uint32_t (&acc1H)[16], uint32_t st) __attribute__((always_inline)) {
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 2 * j;
      const int atom = 8 * (c0 + (mi >> 1)) + mj;
      const int g16 = (2 * w4 + (mi & 1)) ^ (atom & 7);
      const uint32_t off = (uint32_t)(atom * 128 + (g16 << 4));
      stmT4(st + off,         acc0H[2 * c0 + 0], acc0H[2 * c0 + 1], acc0H[2 * c0 + 2], acc0H[2 * c0 + 3]);
      stmT4(st + 8192u + off, acc1H[2 * c0 + 0], acc1H[2 * c0 + 1], acc1H[2 * c0 + 2], acc1H[2 * c0 + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
  };
  auto writeQkvEp = [&](uint32_t sW_off, int sl, int colOff) __attribute__((always_inline)) {
    if (skipWarp) return;
    const uint8_t* sO = smem + sW_off;
    if (fastEp) {
      const int halfSide = (lane & 15) >> 3;
      const int gCol = lane & 7;
      const int col8 = (lane & 15) * 8;
      const int sub16 = lane >> 4;
      const uint4 ws = __ldg(reinterpret_cast<const uint4*>(p.qkvWSc + sl * 128 + col8));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int srow = w4 * 16 + 2 * j + sub16;
        const uint32_t sx2 = h2splat(myScQkv[srow]);
        const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4));
        uint4 v = *reinterpret_cast<const uint4*>(sO + off);
        v.x = hmul2u(hmul2u(v.x, ws.x), sx2);
        v.y = hmul2u(hmul2u(v.y, ws.y), sx2);
        v.z = hmul2u(hmul2u(v.z, ws.z), sx2);
        v.w = hmul2u(hmul2u(v.w, ws.w), sx2);
        const int row = epRow(srow);
        *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col8) = v;
      }
    } else {
      const int halfSide = lane >> 4;
      const int gCol = (lane >> 1) & 7;
      const int sub8 = (lane & 1) << 3;
      const uint2 ws = __ldg(reinterpret_cast<const uint2*>(p.qkvWSc + sl * 128) + lane);
#pragma unroll 4
      for (int r = 0; r < 16; ++r) {
        const int srow = w4 * 16 + r;
        if (a0 + srow < p.A) {
          const uint32_t sx2 = h2splat(myScQkv[srow]);
          const uint32_t off = (uint32_t)(halfSide * 8192 + srow * 128 + ((gCol ^ (srow & 7)) << 4) + sub8);
          uint2 v = *reinterpret_cast<const uint2*>(sO + off);
          v.x = hmul2u(hmul2u(v.x, ws.x), sx2);
          v.y = hmul2u(hmul2u(v.y, ws.y), sx2);
          const int row = epRow(srow);
          reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = v;
        }
      }
    }
  };
  uint32_t acc0H[16], acc1H[16];
  barWait(qkvFull + sl0, 0);
  issueQkvMma(acc0H, acc1H, su(smem + sW_off0));
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);
  storeQkvStm(acc0H, acc1H, su(smem + sW_off0));
  barWait(qkvFull + sl1, 0);
  issueQkvMma(acc0H, acc1H, su(smem + sW_off1));
  writeQkvEp(sW_off0, sl0, 0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceR(acc0H); fenceR(acc1H);
  storeQkvStm(acc0H, acc1H, su(smem + sW_off1));
  writeQkvEp(sW_off1, sl1, 128);
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#endif // !LF_AF3_MAIN_TU

} // namespace e8

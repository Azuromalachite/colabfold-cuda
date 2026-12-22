// atomffn90ln.cuh - fused Hopper (sm_90a) atom-block kernels for the AF3 family:
//   1. atomQkv90LnK<PRE_NORMED>: optional (act += prevY*prevGate; act *= prevMask; xq/xk = adaLN(act)) + 4-WG wgmma
//      producing qg [A, 256] and kv [A, 256] f16 in one kernel (512 threads, 4 parallel WGs, 0 spills, 0 C751x;
//      replaces adaLn2K + cublasGemmStridedBatchedEx(qgkv) and eliminates xq/xk HBM round-trips on non-first blocks).
//   2. atomFfn90LnK<UP, HAS_TR2>: optional Transition2 (gathered @ W_tr2) + (act += att*gate; tn = scale*LN(act)+shift)
//      + ffnUp + SwiGLU (+ optional UP gate) + ffnDown + either deferred f16 out OR in-place (act += out*tg)*postMask
//      (384 threads, 0 spills; collapses all 6 encoder/decoder atom blocks into 3 kernels: atomQkv90LnK -> atomAttentionMMA -> atomFfn90LnK).
#pragma once
#include "../../ef2/src/atomffn90.cuh"

namespace affn90 {

static constexpr int Q4LN_SMEM = 2 * SX_B + 4 * WUP_B + 256; // 164,096 <= 232,448 (sOut overlaps sW after wgmma)
static_assert(Q4LN_SMEM <= 232448, "atomQkv90LnK shared memory");

struct QkvLnParams {
  CUtensorMap tm_w;                 // [128 k][128 n][4] f16 (0=W_q, 1=W_g, 2=W_k, 3=W_v)
  float* act;                       // [A][128] f32 (updated in place when prevY or prevAtt != nullptr)
  const half* prevY;                // [A][128] f16 (nullable)
  const float* prevGate;            // [q1][128] f32 (nullable)
  const half* prevAtt;              // [A][128] f16 (nullable, noResidual blocks)
  const float* prevAttGate;         // [q1][128] f32 (nullable, noResidual blocks)
  const float* prevMask;            // [q1] f32 (nullable)
  const float *qScale, *qShift;     // [q1][128] f32
  const float *kScale, *kShift;     // [q1][128] f32
  const half *xqIn, *xkIn;          // [A][128] f16 (used when PRE_NORMED == true)
  half *qg, *kv;                    // [A][256] f16
  int A, q1; unsigned invQ; float eps;
  const half *qScale16, *kScale16;  // optional [q1][128] f16 pre-sigmoided scales (--approx)
  const __nv_bfloat16 *qShift16, *kShift16; // optional [q1][128] bf16 shifts (--approx)
  const __nv_bfloat16 *actBf16;     // optional [A][128] bf16 internal atom state (--approx)
  bool cond16, actIn16;
};

struct LnParams {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + (HAS_TR2 ? 1 : 0)], tm_dn: [64 k][128 n][nChunks]
  CUtensorMap tm_u;                 // UP: [128 k][64 n][nChunks] f16, box {64, 64, 1}
  float* act;                       // [A][128] f32, updated in place
  const half* y;                    // [A][128] f16: gathered (HAS_TR2) or attention (!HAS_TR2)
  const float *gate, *scale, *shift;// [q1][128] f32
  half* out;                        // [A][128] f16 (non-null: deferAdd; null: apply tg/postMask in place to act)
  half* attOut;                     // [A][128] f16 (non-null: NO_RES && HAS_TR2 && deferAdd: write Transition2 output)
  const float* tg;                  // [q1][128] f32 (used when out == nullptr)
  const float* postMask;            // [q1] f32 (optional, used when out == nullptr)
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;                    // round FFN sum via f16 before adding to act (bit-identical to deferAdd)
  half* act16Out;                   // optional [A][128] f16 copy of updated act (AF3_FUSE_HALVE=1)
  const half *gate16, *scale16, *tg16; // optional [q1][128] f16 pre-sigmoided gates/scales (--approx)
  const __nv_bfloat16 *shift16;     // optional [q1][128] bf16 shift (--approx)
  __nv_bfloat16 *actBf16;           // optional [A][128] bf16 internal atom state (--approx)
  bool cond16, actIn16, actOut16;
};

struct FfnQkvLnParams {
  CUtensorMap tm_up, tm_dn;         // tm_up: [128 k][128 n][nChunks + hasTr2] f16, tm_dn: [64 k][128 n][nChunks] f16
  CUtensorMap tm_qkv;               // next block [128 k][128 n][4] f16 (0=Q, 1=G, 2=K, 3=V)
  float* act;                       // [A][128] f32
  const half* y;                    // [A][128] f16
  const float *gate, *scale, *shift;// [q1][128] f32
  const float* tg;                  // [q1][128] f32
  const float* postMask;            // [q1] f32 (optional)
  const float *qkvQScale, *qkvQShift;
  const float *qkvKScale, *qkvKShift;
  half *qkvQg, *qkvKv;              // [A][256] f16
  int A, q1, nChunks; unsigned invQ; float eps;
  bool roundOut;
  const half *gate16, *scale16, *tg16;
  const __nv_bfloat16 *shift16;
  const half *qkvQScale16, *qkvKScale16;
  const __nv_bfloat16 *qkvQShift16, *qkvKShift16;
  __nv_bfloat16 *actBf16;
  bool cond16, actIn16, actOut16;
};

__device__ __forceinline__ float4 h2f4(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 bf2f4(uint2 u) {
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ uint2 f42bf2(float4 v) {
  uint2 u;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(u.x) : "f"(v.y), "f"(v.x));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(u.y) : "f"(v.w), "f"(v.z));
  return u;
}

#if !defined(LF_AF3_MAIN_TU)
// D[64 x 64 f32] (+)= A[64 x 16 f16] B[16 x 64 f16], both K-major shared-memory descriptors
template <int SD>
__device__ __forceinline__ void mmaSS64(float (&d)[32], uint64_t da, uint64_t db) {
#if LF_TRI90
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
#endif
}
#endif

#if !defined(LF_ATOM90_TU)
// Pack 4 weights [128 k][128 n] -> [4][128 n][128 k] (0=W_q, 1=W_g, 2=W_k, 3=W_v)
__global__ void packAtomQkv4WK(const half* __restrict__ wq, const half* __restrict__ wg,
                               const half* __restrict__ wk, const half* __restrict__ wv, half* __restrict__ out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)4 * 128 * 128) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), sl = (int)(q >> 7);
  const half* src = sl == 0 ? wq : sl == 1 ? wg : sl == 2 ? wk : wv;
  out[t] = src[(size_t)k * 128 + n];
}

// Pack W_tr2 [128][128] (slice 0) + W1 [128][3H] (slices 1..nChunks gate/val, plus u [nChunks][64 n][128 k])
__global__ void packAtomFfnWAttUp3K(const half* __restrict__ wao, const half* __restrict__ wup,
                                    half* __restrict__ outUp, half* __restrict__ outU, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)(2 * H + 128) * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), sl = (int)(q >> 7);
  if (sl == 0) {
    outUp[t] = wao[(size_t)k * 128 + n];
  } else {
    const int ch = sl - 1;
    const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
    outUp[t] = wup[(size_t)k * (3 * H) + col];
    if (n < 64) outU[((size_t)ch * 64 + n) * 128 + k] = wup[(size_t)k * (3 * H) + 2 * H + ch * 64 + n];
  }
}
#endif

#if !defined(LF_AF3_MAIN_TU)
template <bool PRE_NORMED>
__global__ void __launch_bounds__(512, 1) atomQkv90LnK(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = sXq + SX_B;
  uint8_t* sW = sXk + SX_B;
  uint64_t* full = reinterpret_cast<uint64_t*>(sW + 4 * WUP_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = tid >> 7;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) { barInit(full + s, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t st = su(sW + s * WUP_B);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  const int a0 = (int)blockIdx.x * 64;
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      uint2 xq4[4], xk4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          xq4[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk4[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq4[r] = xk4[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq4[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk4[r];
      }
    } else {
      int pr4[4];
      float4 v[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        pr4[r] = (row < p.q1) ? row : (row % p.q1);
        v[r] = (row < p.A) ? reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (p.prevY || p.prevAtt) {
        uint2 pa4[4], py4[4]; float4 pag4[4], pg4[4]; float pm4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            if (p.prevAtt) {
              pa4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevAtt + (size_t)row * 128) + lane);
              pag4[r] = __ldg(reinterpret_cast<const float4*>(p.prevAttGate + (size_t)pr4[r] * 128) + lane);
            }
            if (p.prevY) {
              py4[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)row * 128) + lane);
              pg4[r] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr4[r] * 128) + lane);
            }
            pm4[r] = p.prevMask ? __ldg(p.prevMask + pr4[r]) : 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = a0 + warp * 4 + r;
          if (row < p.A) {
            if (p.prevAtt) {
              const float4 ya = u2f4(pa4[r]);
              v[r].x += ya.x * pag4[r].x; v[r].y += ya.y * pag4[r].y;
              v[r].z += ya.z * pag4[r].z; v[r].w += ya.w * pag4[r].w;
            }
            if (p.prevY) {
              const float4 yy = u2f4(py4[r]);
              v[r].x += yy.x * pg4[r].x; v[r].y += yy.y * pg4[r].y;
              v[r].z += yy.z * pg4[r].z; v[r].w += yy.w * pg4[r].w;
            }
            if (p.prevMask) {
              v[r].x *= pm4[r]; v[r].y *= pm4[r]; v[r].z *= pm4[r]; v[r].w *= pm4[r];
            }
            reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v[r];
          }
        }
      }
      float4 qs4[4], qh4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hq = make_uint2(0u, 0u);
        if (row < p.A) {
          float sum = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
          const float mean = sum * (1.f / 128.f);
          v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
          float ss = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
#pragma unroll
          for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
          const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
          v[r].x *= inv; v[r].y *= inv; v[r].z *= inv; v[r].w *= inv;
          hq = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = a0 + warp * 4 + r;
        if (row < p.A) {
          qs4[r] = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)pr4[r] * 128) + lane);
          qh4[r] = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)pr4[r] * 128) + lane);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int srow = warp * 4 + r;
        const int row = a0 + srow;
        uint2 hk = make_uint2(0u, 0u);
        if (row < p.A) {
          hk = make_uint2(pack2h(qs4[r].x * v[r].x + qh4[r].x, qs4[r].y * v[r].y + qh4[r].y),
                          pack2h(qs4[r].z * v[r].z + qh4[r].z, qs4[r].w * v[r].w + qh4[r].w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  barWait(full + wg, 0);
  const uint32_t sX_u = su(wg < 2 ? sXq : sXk);
  const uint32_t st = su(sW + wg * WUP_B);
  float acc[64];
  fenceF(acc);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(st + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(st + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(st + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(st + 96u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
  mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fenceF(acc);
  __syncthreads(); // sW is now free for sOut!

  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  uint32_t* myOut32 = reinterpret_cast<uint32_t*>(sW + wg * SX_B);
  uint2* myOutU2 = reinterpret_cast<uint2*>(sW + wg * SX_B);
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int u2_idx = (c << 1) | (q >> 1);
    myOut32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
    myOut32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
  }
  if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
  else if (wg == 1) asm volatile("bar.sync 3, 128;\n" ::: "memory");
  else if (wg == 2) asm volatile("bar.sync 4, 128;\n" ::: "memory");
  else asm volatile("bar.sync 5, 128;\n" ::: "memory");

  half* dstBase = (wg < 2) ? p.qg : p.kv;
  const int colOff = (wg & 1) * 128;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int srow = wiw * 16 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      reinterpret_cast<uint2*>(dstBase + (size_t)row * 256 + colOff)[lane] = myOutU2[srow * 32 + (lane ^ (srow & 7))];
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// (UP: Boltz-2's conditioned transition; HAS_TR2: fuse Transition2 [128->128] into slice 0 of tm_up;
//  NO_RES: Chai-1/RF3 parallel block where FFN norms the block input act and adds att*gate + ffn*tg at the end)
template <bool UP, bool HAS_TR2, bool NO_RES = false>
__global__ void __launch_bounds__(384, 1) atomFfn90LnK(const __grid_constant__ LnParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sStg = smem + SX_B;
  constexpr int NST = UP ? 3 : 4, STG_B = affn90::STG_B + (UP ? 16384 : 0);
  constexpr int O_ATT = SX_B + NST * STG_B;
  constexpr int O_BARS = O_ATT + (HAS_TR2 ? SX_B : 0);
  static_assert(O_BARS + 256 <= 232448 && 64 * 132 * 4 * 2 <= O_BARS, "atomFfn90LnK shared memory");
  uint8_t* sAtt = smem + O_ATT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg_all = tid >> 7;
  if (tid == 0) {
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
        barExpect(full, WUP_B);
        tma3(st, &p.tm_up, full, 0, 0, 0);
        tma3(st + 16384u, &p.tm_up, full, 64, 0, 0);
      }
      for (int h = 0; h < p.nChunks; ++h) {
        const int hi = h + (HAS_TR2 ? 1 : 0);
        const int s = hi % NST, u = hi / NST;
        if (u > 0) barWait(empty + s, (u - 1) & 1);
        const uint32_t st = su(sStg + s * STG_B);
        barExpect(full + s, STG_B);
        tma3(st, &p.tm_up, full + s, 0, 0, hi);
        tma3(st + 16384u, &p.tm_up, full + s, 64, 0, hi);
        tma3(st + WUP_B, &p.tm_dn, full + s, 0, 0, h);
        if constexpr (UP) {
          tma3(st + (uint32_t)affn90::STG_B, &p.tm_u, full + s, 0, 0, h);
          tma3(st + (uint32_t)affn90::STG_B + 8192u, &p.tm_u, full + s, 64, 0, h);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int wg = wg_all - 1, cwarp = warp - 4;
  const int a0 = (int)blockIdx.x * 64;
  const uint32_t sX_u = su(sX);
  const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
  const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;

  if constexpr (HAS_TR2) {
    // Load gathered (p.y) -> sX (SWIZZLE_128B); BOTH WGs run mmaSS64 in parallel (0 C7518!) while prefetching act/gate/scale/shift
    uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      y8[r] = (row < p.A) ? __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = y8[r];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    barWait(full, 0);
    const uint32_t st = su(sStg) + (uint32_t)wg * 8192u;
    float att_acc[32];
    fenceF(att_acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS64<0>(att_acc, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS64<1>(att_acc, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

    float4 xr8[8], g8[8], sc8[8], sh8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        if constexpr (!NO_RES) { g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane); }
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(att_acc);
    const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
    const int rA = wiw * 16 + g, rB = rA + 8;
    uint32_t* sAtt32 = reinterpret_cast<uint32_t*>(sAtt);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int u2_idx = (wg * 16) + ((c << 1) | (q >> 1));
      sAtt32[rA * 64 + ((u2_idx ^ (rA & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 0], att_acc[4 * c + 1]);
      sAtt32[rB * 64 + ((u2_idx ^ (rB & 7)) << 1) + (q & 1)] = pack2h(att_acc[4 * c + 2], att_acc[4 * c + 3]);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (wg == 0 && lane == 0) barArrive(empty);
    const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        if constexpr (NO_RES) {
          if (p.attOut) {
            reinterpret_cast<uint2*>(p.attOut + (size_t)row * 128)[lane] = sAttU2[srow * 32 + (lane ^ (srow & 7))];
          }
        } else {
          const float4 dv = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  } else {
    float4 xr8[8], g8[8], sc8[8], sh8[8]; uint2 y8[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int row = a0 + cwarp * 8 + r;
      if (row < p.A) {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        xr8[r] = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        if constexpr (!NO_RES) {
          y8[r] = __ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane);
          g8[r] = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
        }
        sc8[r] = __ldg(reinterpret_cast<const float4*>(p.scale + (size_t)pr * 128) + lane);
        sh8[r] = __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)pr * 128) + lane);
      } else {
        xr8[r] = g8[r] = sc8[r] = sh8[r] = make_float4(0.f, 0.f, 0.f, 0.f); y8[r] = make_uint2(0u, 0u);
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int srow = cwarp * 8 + r;
      const int row = a0 + srow;
      uint2 h2 = make_uint2(0u, 0u);
      if (row < p.A) {
        float4 v = xr8[r];
        if constexpr (!NO_RES) {
          const float4 dv = u2f4(y8[r]), gv = g8[r];
          v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
          reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = v;
        }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
        const float mean = sum * (1.f / 128.f);
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
        const float inv = rsqrtf(ss * (1.f / 128.f) + p.eps);
        const float4 sc = sc8[r], sh = sh8[r];
        h2 = make_uint2(pack2h(sc.x * (v.x * inv) + sh.x, sc.y * (v.y * inv) + sh.y),
                        pack2h(sc.z * (v.z * inv) + sh.z, sc.w * (v.w * inv) + sh.w));
      }
      const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
      *reinterpret_cast<uint2*>(sX + off) = h2;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) { o[i] = 0.f; }

  float uv[32];
  auto issueUp = [&](float (&gv)[64], uint32_t st) {
    fenceF(gv);
    if constexpr (UP) { fenceF(uv); }
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(gv, desc128(sX_u + 0u),         desc128(st + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 32u),        desc128(st + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 64u),        desc128(st + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 96u),        desc128(st + 96u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 0u), desc128(st + 16384u + 0u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 32u),desc128(st + 16384u + 32u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 64u),desc128(st + 16384u + 64u));
    mmaSS128<1>(gv, desc128(sX_u + 8192u + 96u),desc128(st + 16384u + 96u));
    if constexpr (UP) {
      const uint32_t su0 = st + (uint32_t)affn90::STG_B;
      mmaSS64<0>(uv, desc128(sX_u + 0u),         desc128(su0 + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 32u),        desc128(su0 + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 64u),        desc128(su0 + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 96u),        desc128(su0 + 96u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 0u), desc128(su0 + 8192u + 0u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 32u),desc128(su0 + 8192u + 32u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 64u),desc128(su0 + 8192u + 64u));
      mmaSS64<1>(uv, desc128(sX_u + 8192u + 96u),desc128(su0 + 8192u + 96u));
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  };

  if (wg < p.nChunks) {
    float gv[64];
    int h = wg, hi = h + (HAS_TR2 ? 1 : 0), s = hi % NST;
    barWait(full + s, (hi / NST) & 1);
    issueUp(gv, su(sStg + s * STG_B));
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (; h < p.nChunks; h += 2) {
      fenceF(gv);
      if constexpr (UP) { fenceF(uv); }
      uint32_t ha[16];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        auto sw = [&](int c, int k) { const float g = gv[4 * c + k], r = g * sigm(g) * gv[32 + 4 * c + k]; if constexpr (UP) { return r * uv[4 * c + k]; } else { return r; } };
        ha[4 * ks + 0] = pack2h(sw(c0, 0), sw(c0, 1));
        ha[4 * ks + 1] = pack2h(sw(c0, 2), sw(c0, 3));
        ha[4 * ks + 2] = pack2h(sw(c1, 0), sw(c1, 1));
        ha[4 * ks + 3] = pack2h(sw(c1, 2), sw(c1, 3));
      }
      const uint32_t wdn = su(sStg + s * STG_B) + WUP_B;
      fenceR(ha); fenceF(o);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      mmaRS128<1>(o, ha + 0, desc128(wdn + 0u));
      mmaRS128<1>(o, ha + 4, desc128(wdn + 32u));
      mmaRS128<1>(o, ha + 8, desc128(wdn + 64u));
      mmaRS128<1>(o, ha + 12, desc128(wdn + 96u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      const int hn = h + 2;
      if (hn < p.nChunks) {
        const int hni = hn + (HAS_TR2 ? 1 : 0), sn = hni % NST;
        barWait(full + sn, (hni / NST) & 1);
        issueUp(gv, su(sStg + sn * STG_B));
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        s = sn;
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fenceF(o);
        if (lane == 0) barArrive(empty + s);
      }
    }
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  constexpr int OSTR = 132;
  float* sO0 = reinterpret_cast<float*>(smem);
  float* sO1 = sO0 + 64 * OSTR;
  float* myO = wg ? sO1 : sO0;
  const int wiw = cwarp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const int col = 8 * c + 2 * q;
    *reinterpret_cast<float2*>(myO + rA * OSTR + col) = make_float2(o[4 * c + 0], o[4 * c + 1]);
    *reinterpret_cast<float2*>(myO + rB * OSTR + col) = make_float2(o[4 * c + 2], o[4 * c + 3]);
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int srow = cwarp * 8 + r;
    const int row = a0 + srow;
    if (row < p.A) {
      const float4 o0 = reinterpret_cast<const float4*>(sO0 + srow * OSTR)[lane];
      const float4 o1 = reinterpret_cast<const float4*>(sO1 + srow * OSTR)[lane];
      if (p.out) {
        const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
        reinterpret_cast<uint2*>(p.out + (size_t)row * 128)[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
      } else {
        const int pr = (row < p.q1) ? row : (row % p.q1);
        float4 xv = reinterpret_cast<const float4*>(p.act + (size_t)row * 128)[lane];
        if constexpr (NO_RES) {
          const float4 gv = __ldg(reinterpret_cast<const float4*>(p.gate + (size_t)pr * 128) + lane);
          float4 av;
          if constexpr (HAS_TR2) {
            const uint2* sAttU2 = reinterpret_cast<const uint2*>(sAtt);
            av = u2f4(sAttU2[srow * 32 + (lane ^ (srow & 7))]);
          } else {
            av = u2f4(__ldg(reinterpret_cast<const uint2*>(p.y + (size_t)row * 128) + lane));
          }
          xv.x += av.x * gv.x; xv.y += av.y * gv.y; xv.z += av.z * gv.z; xv.w += av.w * gv.w;
        }
        const float4 tgv = __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)pr * 128) + lane);
        if (p.roundOut) {
          const __half2 q0 = __floats2half2_rn(o0.x + o1.x, o0.y + o1.y), q1 = __floats2half2_rn(o0.z + o1.z, o0.w + o1.w);
          const float2 f0 = __half22float2(q0), f1 = __half22float2(q1);
          xv.x += f0.x * tgv.x; xv.y += f0.y * tgv.y; xv.z += f1.x * tgv.z; xv.w += f1.y * tgv.w;
        } else {
          xv.x += (o0.x + o1.x) * tgv.x; xv.y += (o0.y + o1.y) * tgv.y;
          xv.z += (o0.z + o1.z) * tgv.z; xv.w += (o0.w + o1.w) * tgv.w;
        }
        if (p.postMask) {
          const float m = __ldg(p.postMask + pr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        reinterpret_cast<float4*>(p.act + (size_t)row * 128)[lane] = xv;
        if (p.act16Out) {
          const __half2 h0 = __floats2half2_rn(xv.x, xv.y), h1 = __floats2half2_rn(xv.z, xv.w);
          reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128)[lane] =
              make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#include "atomffn90t.cuh"
#include "atomffn90_2cta.cuh"
#else
inline int atomsTileN(size_t A, bool strictRows = false) {
  static const int sms = [] { int d, n; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
  const size_t w64 = ((A + 63) / 64 + sms - 1) / sms;
  const size_t w80 = ((A + 79) / 80 + sms - 1) / sms;
  const size_t w96 = ((A + 95) / 96 + sms - 1) / sms;
  if (!strictRows && w80 >= 4) return 80;
  const size_t r64 = w64 * 64, r80 = w80 * 80, r96 = w96 * 96;
  int bestN = 64; size_t bestR = r64, bestW = w64;
  if (r80 < bestR || (!strictRows && r80 == bestR && w80 < bestW)) { bestN = 80; bestR = r80; bestW = w80; }
  if (r96 < bestR || (!strictRows && r96 == bestR && w96 < bestW)) { bestN = 96; bestR = r96; bestW = w96; }
  return bestN;
}
void tu_launchQkvLn(const QkvLnParams& p, int A, int q1, bool preNormed, bool fresh, cudaStream_t stream, bool usePdl);
void tu_launchFfnLn(const LnParams& p, int A, int q1, bool up, bool hasTr2, bool noResidual, bool attOutNonNull, bool fresh, cudaStream_t stream, bool usePdl);
bool tu_launchFfnQkvLn(const FfnQkvLnParams& p, int A, int q1, bool hasTr2, bool fresh, cudaStream_t stream, bool usePdl);
#endif

#include "atomffn90e8.cuh"
#if defined(LF_AF3_MAIN_TU)
void tu_launchQkvLnE8(const e8::QkvLnE8Params& p, int A, int q1, bool preNormed, bool fresh, cudaStream_t stream, bool usePdl);
void tu_launchFfnLnE8(const e8::LnE8Params& p, int A, int q1, bool hasTr2, bool fresh, cudaStream_t stream, bool usePdl);
bool tu_launchFfnQkvLnE8(const e8::FfnQkvE8Params& p, int A, int q1, bool hasTr2, bool fresh, cudaStream_t stream, bool usePdl);
#endif

#if !defined(LF_ATOM90_TU)
inline bool useQkvLn(int C, int Wd, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AQKV90") && !atoi(getenv("AF3_AQKV90")));
  return on && C == 128 && Wd == 128 && A >= 64;
}

struct PackedQkvE8 { uint8_t* w = nullptr; half* sc = nullptr; };
inline PackedQkvE8 getPackedQkvE8(const half* wq, const half* wg, const half* wk, const half* wv, bool& fresh) {
  static std::map<const half*, PackedQkvE8> packedE8;
  static const bool hookE8 = (FORGET_HOOKS.push_back([] { packedE8.clear(); }), true);
  (void)hookE8;
  auto& pk = packedE8[wq];
  fresh = !pk.w;
  if (!pk.w) {
    pk.w = wpool<uint8_t>((size_t)4 * 128 * 128);
    pk.sc = wpool<half>((size_t)4 * 128);
    e8::packAtomQkv4WE8K<<<4 * 128, 32, 0, STREAM>>>(wq, wg, wk, wv, pk.w, pk.sc);
  }
  return pk;
}
inline half* getPackedQkvF16(const half* wq, const half* wg, const half* wk, const half* wv, bool& fresh) {
  static std::map<const half*, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& pw = packed[wq];
  fresh = !pw;
  if (!pw) {
    pw = wpool<half>((size_t)4 * 128 * 128);
    packAtomQkv4WK<<<(unsigned)(((size_t)4 * 128 * 128 + 255) / 256), 256, 0, STREAM>>>(wq, wg, wk, wv, pw);
  }
  return pw;
}

struct NextQkvDesc {
  const float *qScale, *qShift, *kScale, *kShift;
  const half *qScale16, *kScale16;
  const __nv_bfloat16 *qShift16, *kShift16;
  const half *wq, *wg, *wk, *wv;
  half *qg, *kv;
};

inline void runQkvLn(float* act, const half* prevY, const float* prevGate, const float* prevMask,
                     const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                     const half* xqIn, const half* xkIn, half* qg, half* kv,
                     const half* wq, const half* wg, const half* wk, const half* wv,
                     int A, int q1, float eps, bool preNormed,
                     const half* prevAtt = nullptr, const float* prevAttGate = nullptr,
                     const half* qScale16 = nullptr, const __nv_bfloat16* qShift16 = nullptr,
                     const half* kScale16 = nullptr, const __nv_bfloat16* kShift16 = nullptr,
                     const __nv_bfloat16* actBf16 = nullptr, bool cond16 = false, bool actIn16 = false,
                     bool useE8 = false) {
#if defined(LF_AF3_MAIN_TU)
  static const bool e8Qkv = !(getenv("AF3_ATOM_E8_QKV") && !atoi(getenv("AF3_ATOM_E8_QKV")));
  if (useE8 && e8Qkv && !prevY && !prevAtt && A >= 80) {
    bool fresh = false;
    PackedQkvE8 pk = getPackedQkvE8(wq, wg, wk, wv, fresh);
    e8::QkvLnE8Params pe{};
    pe.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.w, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    pe.wSc = pk.sc; pe.act = act;
    pe.qScale = qScale; pe.qShift = qShift; pe.kScale = kScale; pe.kShift = kShift;
    pe.xqIn = xqIn; pe.xkIn = xkIn; pe.qg = qg; pe.kv = kv;
    pe.A = A; pe.q1 = q1; pe.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; pe.eps = eps;
    pe.qScale16 = qScale16; pe.qShift16 = qShift16; pe.kScale16 = kScale16; pe.kShift16 = kShift16;
    pe.actBf16 = actBf16; pe.cond16 = cond16; pe.actIn16 = actIn16;
    tu_launchQkvLnE8(pe, A, q1, preNormed, fresh, STREAM, pdlOn());
    return;
  }
#else
  (void)useE8;
#endif
  bool fresh = false;
  half* pw = getPackedQkvF16(wq, wg, wk, wv, fresh);
  QkvLnParams p{};
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw, {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.act = act; p.prevY = prevY; p.prevGate = prevGate; p.prevAtt = prevAtt; p.prevAttGate = prevAttGate; p.prevMask = prevMask;
  p.qScale = qScale; p.qShift = qShift; p.kScale = kScale; p.kShift = kShift;
  p.xqIn = xqIn; p.xkIn = xkIn; p.qg = qg; p.kv = kv; p.A = A; p.q1 = q1; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps;
  p.qScale16 = qScale16; p.qShift16 = qShift16; p.kScale16 = kScale16; p.kShift16 = kShift16;
  p.actBf16 = actBf16; p.cond16 = cond16; p.actIn16 = actIn16;
#if defined(LF_AF3_MAIN_TU)
  tu_launchQkvLn(p, A, q1, preNormed, fresh, STREAM, pdlOn());
  return;
#else
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(atomQkv90LnK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    CK(cudaFuncSetAttribute(atomQkv90LnK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LN_SMEM));
    attr = true;
  }
  // Atoms-as-N transposed kernel (NA=80 on 132 SMs, NA=96 on 114 SMs; AF3_AQKVT=0 off, 80/96 force).
  static const int tOn = getenv("AF3_AQKVT") ? atoi(getenv("AF3_AQKVT")) : 1;
  static const bool qkvPre = !(getenv("AF3_ATOM_QKVPRE") && !atoi(getenv("AF3_ATOM_QKVPRE")));
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  if (tOn) {
    static const bool strict = getenv("AF3_AFFNT_STRICT") && atoi(getenv("AF3_AFFNT_STRICT"));
    const int na = (tOn == 80 || tOn == 96) ? tOn : atomsTileN((size_t)A, strict && prevAtt != nullptr);
    if (na == 80 || na == 96) {
      auto launchT = [&](auto tag) {
        constexpr int NA = decltype(tag)::value;
        static LF_TLS bool attrT = false;
        if (!attrT) {
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          if constexpr (NA == 80) {
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<true,  NA, true,  true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
            CK(cudaFuncSetAttribute((atomQkv90LnTK<false, NA, true,  true, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, Q4LNT_SMEM_V<NA>));
          }
          attrT = true;
        }
        const unsigned gridT = (unsigned)((A + NA - 1) / NA);
        static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
        static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
        const bool isS5 = s5Env && qkvPre && !preNormed && q1 > 0 && A == 5 * q1;
        if constexpr (NA == 80) {
          const bool useFull = fullEnv && qkvPre && ((A % NA) == 0) && (q1 >= NA / 16) && (((uintptr_t)qg & 15) == 0) && (((uintptr_t)kv & 15) == 0);
          if (useFull) {
            auto kf = isS5 ? atomQkv90LnTK<false, NA, true, true, true>
                           : (preNormed ? atomQkv90LnTK<true, NA, true, true, false> : atomQkv90LnTK<false, NA, true, true, false>);
            if (pdl && !fresh) pdlLaunch(kf, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
            else kf<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
            return;
          }
        }
        if (isS5) {
          auto ks = atomQkv90LnTK<false, NA, true, false, true>;
          if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
          else ks<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
          return;
        }
        auto k = qkvPre ? (preNormed ? atomQkv90LnTK<true, NA, true, false> : atomQkv90LnTK<false, NA, true, false>)
                        : (preNormed ? atomQkv90LnTK<true, NA, false, false> : atomQkv90LnTK<false, NA, false, false>);
        if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(512), (size_t)Q4LNT_SMEM_V<NA>, p);
        else k<<<gridT, 512, Q4LNT_SMEM_V<NA>, STREAM>>>(p);
      };
      if (na == 96) launchT(std::integral_constant<int, 96>{});
      else          launchT(std::integral_constant<int, 80>{});
      return;
    }
  }
  if (preNormed) atomQkv90LnK<true><<<(unsigned)((A + 63) / 64), 512, Q4LN_SMEM, STREAM>>>(p);
  else           atomQkv90LnK<false><<<(unsigned)((A + 63) / 64), 512, Q4LN_SMEM, STREAM>>>(p);
#endif
}

inline bool useLn(int C, int H, size_t A) {
  static const bool on = hopperKernels() && !(getenv("AF3_AFFN90") && !atoi(getenv("AF3_AFFN90")));
  return on && C == 128 && H >= 64 && (H & 63) == 0 && A >= 64;
}

// W1 [128][3 H] = [a | b | u] (the row stride 3 H) -> the gate / value tiles as packAtomFfnWUpK lays them, and u [nChunks][64 n][128 k]
__global__ void packAtomFfnWUp3K(const half* __restrict__ w, half* __restrict__ outUp, half* __restrict__ outU, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * H * 128;
  if (t >= tot) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 127), ch = (int)(q >> 7);
  const int col = (n < 64) ? (ch * 64 + n) : (H + ch * 64 + (n - 64));
  outUp[t] = w[(size_t)k * (3 * H) + col];
  if (n < 64) outU[((size_t)ch * 64 + n) * 128 + k] = w[(size_t)k * (3 * H) + 2 * H + ch * 64 + n];
}

inline void runLn(float* act, const half* y, const float* gate, const float* scale, const float* shift, half* out,
                  const half* wtr2, const half* wup, const half* wdn,
                  const float* tg, const float* postMask,
                  int A, int q1, int H, float eps, bool up = false,
                  bool noResidual = false, half* attOut = nullptr, bool roundOut = false, half* act16Out = nullptr,
                  const half* gate16 = nullptr, const half* scale16 = nullptr, const __nv_bfloat16* shift16 = nullptr,
                  const half* tg16 = nullptr, __nv_bfloat16* actBf16 = nullptr,
                  bool cond16 = false, bool actIn16 = false, bool actOut16 = false,
                  bool useE8 = false, const NextQkvDesc* nextQkv = nullptr, bool* didNextQkv = nullptr) {
  if (didNextQkv) *didNextQkv = false;
#if defined(LF_AF3_MAIN_TU)
  static const bool fqOn = !(getenv("AF3_ATOM_FQ") && !atoi(getenv("AF3_ATOM_FQ")));
  static const bool e8Ffn = !(getenv("AF3_ATOM_E8_FFN") && !atoi(getenv("AF3_ATOM_E8_FFN")));
  static const bool e8Qkv = !(getenv("AF3_ATOM_E8_QKV") && !atoi(getenv("AF3_ATOM_E8_QKV")));
  if (useE8 && e8Ffn && !up && !noResidual && !out && !attOut && A >= 80) {
    struct PackedE8 { uint8_t *up = nullptr, *dn = nullptr; half* upSc = nullptr; float* dnSc = nullptr; };
    static std::map<const half*, PackedE8> packedE8;
    static const bool hookE8 = (FORGET_HOOKS.push_back([] { packedE8.clear(); }), true);
    (void)hookE8;
    const int nChunks = H / 64;
    const bool hasTr2 = wtr2 != nullptr;
    auto& pk = packedE8[wup];
    const bool fresh = !pk.up;
    if (!pk.up) {
      const int nSl = nChunks + (hasTr2 ? 1 : 0);
      pk.up = wpool<uint8_t>((size_t)nSl * 128 * 128);
      pk.upSc = wpool<half>((size_t)nSl * 128);
      pk.dn = wpool<uint8_t>((size_t)nChunks * 128 * 64);
      pk.dnSc = wpool<float>(128);
      e8::packAtomFfnWUpE8K<<<nSl * 128, 32, 0, STREAM>>>(wtr2, wup, pk.up, pk.upSc, H, hasTr2 ? 1 : 0);
      e8::packAtomFfnWDnE8K<<<128, 32, 0, STREAM>>>(wdn, pk.dn, pk.dnSc, H);
    }
    if (fqOn && nextQkv && didNextQkv && e8Qkv && !act16Out && q1 > 0 && A == 5 * q1 &&
        (!cond16 || nextQkv->qScale16 != nullptr)) {
      bool freshQkv = false;
      PackedQkvE8 pkq = getPackedQkvE8(nextQkv->wq, nextQkv->wg, nextQkv->wk, nextQkv->wv, freshQkv);
      e8::FfnQkvE8Params fq{};
      fq.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      fq.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.dn, {64, 128, (uint64_t)nChunks}, {64, 8192}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      fq.tm_qkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pkq.w, {128, 128, 4}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      fq.wUpSc = pk.upSc; fq.wDnSc = pk.dnSc; fq.qkvWSc = pkq.sc;
      fq.act = act; fq.y = y; fq.gate = gate; fq.scale = scale; fq.shift = shift;
      fq.tg = tg; fq.postMask = postMask;
      fq.qkvQScale = nextQkv->qScale; fq.qkvQShift = nextQkv->qShift;
      fq.qkvKScale = nextQkv->kScale; fq.qkvKShift = nextQkv->kShift;
      fq.qkvQg = nextQkv->qg; fq.qkvKv = nextQkv->kv;
      fq.A = A; fq.q1 = q1; fq.nChunks = nChunks; fq.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; fq.eps = eps;
      fq.gate16 = gate16; fq.scale16 = scale16; fq.shift16 = shift16; fq.tg16 = tg16;
      fq.qkvQScale16 = nextQkv->qScale16; fq.qkvQShift16 = nextQkv->qShift16;
      fq.qkvKScale16 = nextQkv->kScale16; fq.qkvKShift16 = nextQkv->kShift16;
      fq.actBf16 = actBf16; fq.cond16 = cond16; fq.actIn16 = actIn16; fq.actOut16 = actOut16;
      if (tu_launchFfnQkvLnE8(fq, A, q1, hasTr2, fresh || freshQkv, STREAM, pdlOn())) {
        *didNextQkv = true;
        return;
      }
    }
    e8::LnE8Params pe{};
    pe.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {128, 16384}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    pe.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pk.dn, {64, 128, (uint64_t)nChunks}, {64, 8192}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    pe.wUpSc = pk.upSc; pe.wDnSc = pk.dnSc;
    pe.act = act; pe.y = y; pe.gate = gate; pe.scale = scale; pe.shift = shift;
    pe.tg = tg; pe.postMask = postMask;
    pe.A = A; pe.q1 = q1; pe.nChunks = nChunks; pe.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; pe.eps = eps;
    pe.roundOut = roundOut; pe.act16Out = act16Out;
    pe.gate16 = gate16; pe.scale16 = scale16; pe.shift16 = shift16; pe.tg16 = tg16; pe.actBf16 = actBf16;
    pe.cond16 = cond16; pe.actIn16 = actIn16; pe.actOut16 = actOut16;
    tu_launchFfnLnE8(pe, A, q1, hasTr2, fresh, STREAM, pdlOn());
    return;
  }
#else
  (void)useE8; (void)nextQkv;
#endif
  struct Packed { half *up = nullptr, *dn = nullptr, *u = nullptr; bool hasTr2 = false; };
  static std::map<const half*, Packed> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const int nChunks = H / 64;
  const bool hasTr2 = wtr2 != nullptr;
  auto& pk = packed[wup];
  const bool fresh = !pk.up;
  if (!pk.up) {
    pk.hasTr2 = hasTr2;
    pk.up = wpool<half>((size_t)(2 * H + (hasTr2 ? 128 : 0)) * 128);
    pk.dn = wpool<half>((size_t)H * 128);
    if (up) {
      pk.u = wpool<half>((size_t)H * 128);
      if (hasTr2) packAtomFfnWAttUp3K<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, pk.u, H);
      else        packAtomFfnWUp3K<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, pk.u, H);
    } else {
      if (hasTr2) packAtomFfnWAttUpK<<<(unsigned)(((size_t)(2 * H + 128) * 128 + 255) / 256), 256, 0, STREAM>>>(wtr2, wup, pk.up, H);
      else        packAtomFfnWUpK<<<(unsigned)(((size_t)2 * H * 128 + 255) / 256), 256, 0, STREAM>>>(wup, pk.up, H);
    }
    packAtomFfnWDnK<<<(unsigned)(((size_t)H * 128 + 255) / 256), 256, 0, STREAM>>>(wdn, pk.dn, H);
  }
#if defined(LF_AF3_MAIN_TU)
  if (fqOn && nextQkv && didNextQkv && !up && !noResidual && !out && !attOut && !act16Out &&
      (!useE8 || !e8Qkv) && q1 > 0 && A == 5 * q1 && (!cond16 || nextQkv->qScale16 != nullptr)) {
    bool freshQkv = false;
    half* pwq = getPackedQkvF16(nextQkv->wq, nextQkv->wg, nextQkv->wk, nextQkv->wv, freshQkv);
    FfnQkvLnParams fq{};
    fq.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    fq.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.dn, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    fq.tm_qkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pwq, {128, 128, 4}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    fq.act = act; fq.y = y; fq.gate = gate; fq.scale = scale; fq.shift = shift;
    fq.tg = tg; fq.postMask = postMask;
    fq.qkvQScale = nextQkv->qScale; fq.qkvQShift = nextQkv->qShift;
    fq.qkvKScale = nextQkv->kScale; fq.qkvKShift = nextQkv->kShift;
    fq.qkvQg = nextQkv->qg; fq.qkvKv = nextQkv->kv;
    fq.A = A; fq.q1 = q1; fq.nChunks = nChunks; fq.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; fq.eps = eps;
    fq.roundOut = roundOut;
    fq.gate16 = gate16; fq.scale16 = scale16; fq.shift16 = shift16; fq.tg16 = tg16;
    fq.qkvQScale16 = nextQkv->qScale16; fq.qkvQShift16 = nextQkv->qShift16;
    fq.qkvKScale16 = nextQkv->kScale16; fq.qkvKShift16 = nextQkv->kShift16;
    fq.actBf16 = actBf16; fq.cond16 = cond16; fq.actIn16 = actIn16; fq.actOut16 = actOut16;
    if (tu_launchFfnQkvLn(fq, A, q1, hasTr2, fresh || freshQkv, STREAM, pdlOn())) {
      *didNextQkv = true;
      return;
    }
  }
#endif
  LnParams p{};
  p.tm_up = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.up, {128, 128, (uint64_t)(nChunks + (hasTr2 ? 1 : 0))}, {256, 32768}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_dn = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.dn, {64, 128, (uint64_t)nChunks}, {128, 16384}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_u = up ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pk.u, {128, 64, (uint64_t)nChunks}, {256, 16384}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B) : p.tm_dn;
  p.act = act; p.y = y; p.gate = gate; p.scale = scale; p.shift = shift;
  p.out = out; p.attOut = attOut; p.tg = tg; p.postMask = postMask;
  p.A = A; p.q1 = q1; p.nChunks = nChunks; p.invQ = q1 > 0 ? (0xffffffffu / (unsigned)q1) : 0u; p.eps = eps; p.roundOut = roundOut; p.act16Out = act16Out;
  p.gate16 = gate16; p.scale16 = scale16; p.shift16 = shift16; p.tg16 = tg16; p.actBf16 = actBf16;
  p.cond16 = cond16; p.actIn16 = actIn16; p.actOut16 = actOut16;
#if defined(LF_AF3_MAIN_TU)
  tu_launchFfnLn(p, A, q1, up, hasTr2, noResidual, attOut != nullptr, fresh, STREAM, pdlOn());
  return;
#else
  constexpr int SM0_0 = SX_B + 4 * STG_B + 256, SM0_1 = SM0_0 + SX_B;
  constexpr int SM1_0 = SX_B + 3 * (STG_B + 16384) + 256, SM1_1 = SM1_0 + SX_B;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, false, true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<false, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, SM0_1));
    CK(cudaFuncSetAttribute((atomFfn90LnK<true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_0));
    CK(cudaFuncSetAttribute((atomFfn90LnK<true,  true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, SM1_1));
    attr = true;
  }
  // Atoms-as-N transposed kernel (NA=80 on 132 SMs, NA=96 on 114 SMs; AF3_AFFNT=0 off, 80/96 force).
  static const int tOn = getenv("AF3_AFFNT") ? atoi(getenv("AF3_AFFNT")) : 1;
  static const int sactMode = getenv("AF3_ATOM_SACT") ? atoi(getenv("AF3_ATOM_SACT")) : 1; // 0=off, 1=NA80+NA96, 2=NA80 only
  static const bool fullEnv = !(getenv("AF3_ATOM_FULL") && !atoi(getenv("AF3_ATOM_FULL")));
  static const bool regActEnv = !(getenv("AF3_ATOM_REGACT") && !atoi(getenv("AF3_ATOM_REGACT")));
  if (!up && !attOut && (!noResidual || !hasTr2) && tOn) {
    static const bool strict = getenv("AF3_AFFNT_STRICT") && atoi(getenv("AF3_AFFNT_STRICT"));
    const int na = (tOn == 80 || tOn == 96) ? tOn : atomsTileN((size_t)A, strict && noResidual);
    if (na == 80 || na == 96) {
      auto launchT = [&](auto tag) {
        constexpr int NA = decltype(tag)::value;
        using L0 = TLay<NA, false, false>; using L1 = TLay<NA, true, false>;
        using L0S = TLay<NA, false, true>; using L1S = TLay<NA, true, true>;
        using L0R = TLay<NA, false, true, true>; using L1R = TLay<NA, true, true, true>;
        static LF_TLS bool attrT = false;
        if (!attrT) {
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, true,  false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
          CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
          if constexpr (NA == 96) {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
          } else {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true, false, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
          }
          if constexpr (NA == 80) {
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1S::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  false>), cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<false, NA, false, true,  true, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, L0R::SMEM));
            CK(cudaFuncSetAttribute((atomFfn90LnTK<true,  NA, false, true,  true, true,  true>),  cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::SMEM));
          }
          attrT = true;
        }
        const unsigned gridT = (unsigned)((A + NA - 1) / NA);
        static const bool pdl = !(getenv("AF3_ATOM_PDL") && !atoi(getenv("AF3_ATOM_PDL")));
        static const bool s5Env = !(getenv("AF3_ATOM_S5") && !atoi(getenv("AF3_ATOM_S5")));
        const bool useSact = !noResidual && (sactMode == 1 || (sactMode == 2 && NA == 80));
        if (useSact) {
          const bool isS5 = s5Env && regActEnv && q1 > 0 && A == 5 * q1;
          if constexpr (NA == 80) {
            const bool useFull = fullEnv && ((A % NA) == 0) && (q1 >= NA / 8);
            if (useFull) {
              if (regActEnv) {
                const size_t smR = hasTr2 ? L1R::SMEM : L0R::SMEM;
                auto kr = isS5 ? (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, true>  : atomFfn90LnTK<false, NA, false, true, true, true, true>)
                               : (hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, true, false> : atomFfn90LnTK<false, NA, false, true, true, true, false>);
                if (pdl && !fresh) pdlLaunch(kr, dim3(gridT), dim3(384), smR, p);
                else kr<<<gridT, 384, smR, STREAM>>>(p);
                return;
              }
              const size_t sm = hasTr2 ? L1S::SMEM : L0S::SMEM;
              auto kf = hasTr2 ? atomFfn90LnTK<true, NA, false, true, true, false, false> : atomFfn90LnTK<false, NA, false, true, true, false, false>;
              if (pdl && !fresh) pdlLaunch(kf, dim3(gridT), dim3(384), sm, p);
              else kf<<<gridT, 384, sm, STREAM>>>(p);
              return;
            }
          }
          if (isS5) {
            if constexpr (NA == 96) {
              const size_t smS = hasTr2 ? L1S::SMEM : L0S::SMEM;
              auto ks = hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, false, true> : atomFfn90LnTK<false, NA, false, true, false, false, true>;
              if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), smS, p);
              else ks<<<gridT, 384, smS, STREAM>>>(p);
              return;
            } else {
              const size_t smR = hasTr2 ? L1R::SMEM : L0R::SMEM;
              auto ks = hasTr2 ? atomFfn90LnTK<true, NA, false, true, false, true, true> : atomFfn90LnTK<false, NA, false, true, false, true, true>;
              if (pdl && !fresh) pdlLaunch(ks, dim3(gridT), dim3(384), smR, p);
              else ks<<<gridT, 384, smR, STREAM>>>(p);
              return;
            }
          }
          const size_t sm = hasTr2 ? L1S::SMEM : L0S::SMEM;
          auto k = hasTr2 ? atomFfn90LnTK<true, NA, false, true, false> : atomFfn90LnTK<false, NA, false, true, false>;
          if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(384), sm, p);
          else k<<<gridT, 384, sm, STREAM>>>(p);
          return;
        }
        auto k = hasTr2 ? atomFfn90LnTK<true, NA, false, false, false>
               : (noResidual ? atomFfn90LnTK<false, NA, true, false, false> : atomFfn90LnTK<false, NA, false, false, false>);
        const size_t sm = hasTr2 ? L1::SMEM : L0::SMEM;
        if (pdl && !fresh) pdlLaunch(k, dim3(gridT), dim3(384), sm, p);
        else k<<<gridT, 384, sm, STREAM>>>(p);
      };
      if (na == 96) launchT(std::integral_constant<int, 96>{});
      else          launchT(std::integral_constant<int, 80>{});
      return;
    }
  }
  const unsigned grid = (unsigned)((A + 63) / 64);
  if (up) {
    if (hasTr2) atomFfn90LnK<true, true, false><<<grid, 384, SM1_1, STREAM>>>(p);
    else        atomFfn90LnK<true, false, false><<<grid, 384, SM1_0, STREAM>>>(p);
  } else if (noResidual) {
    if (hasTr2) atomFfn90LnK<false, true, true><<<grid, 384, SM0_1, STREAM>>>(p);
    else        atomFfn90LnK<false, false, true><<<grid, 384, SM0_0, STREAM>>>(p);
  } else {
    if (hasTr2) atomFfn90LnK<false, true, false><<<grid, 384, SM0_1, STREAM>>>(p);
    else        atomFfn90LnK<false, false, false><<<grid, 384, SM0_0, STREAM>>>(p);
  }
#endif
}
#endif

}  // namespace affn90

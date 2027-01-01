// v100_occ_tu.cu - Standalone Volta (sm_70) Zero-Shuffle Prefetched Exact triOutPK Kernel.
// Supports TP = half (SCL=5|6, --approx=2) and bf16 (SCL=0, --approx=0), PT = bf16.
// Zero env vars, zero raw exits, 0 B stack frame / 0 B spills, capture-safe, zero new memory.
#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#include "v100_occ.h"

#if LF_V100_OCC

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace v100_occ {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float sigmMufu(float x) {
  x = fminf(fmaxf(x, -88.f), 88.f);
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}
__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// Zero-shuffle direct PTX m8n8k4 accumulator store (replaces 16 __shfl_syncs in m8Retile, 0-byte diff!).
__device__ __forceinline__ void storeD8ZeroShfl(float* Yw, int LDY, int colOff, const float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int pr0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2 = pr0 + 2;
  const int c0  = colOff + 8 * ((lane >> 3) & 1) + (lane & 2);
  *reinterpret_cast<float2*>(Yw + pr0 * LDY + c0)     = make_float2(d[0], d[1]);
  *reinterpret_cast<float2*>(Yw + pr2 * LDY + c0)     = make_float2(d[2], d[3]);
  *reinterpret_cast<float2*>(Yw + pr0 * LDY + c0 + 4) = make_float2(d[4], d[5]);
  *reinterpret_cast<float2*>(Yw + pr2 * LDY + c0 + 4) = make_float2(d[6], d[7]);
}
__device__ __forceinline__ size_t pairOfIdx(size_t q, int n, int np, size_t pp) {
  if (q >= pp) return SIZE_MAX;
  unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
  return (i < (unsigned)n && j < (unsigned)n) ? (size_t)i * (size_t)n + (size_t)j : SIZE_MAX;
}
template <class T> __device__ __forceinline__ float toF16b(T x);
template <> __device__ __forceinline__ float toF16b<half>(half x) { return __half2float(x); }
template <> __device__ __forceinline__ float toF16b<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
#endif

// Exact triOutPK (C=128, WARPS=4, 0-SHFL, uint4 PREFETCH before MMA, sigmMufu)
// REG:110 (down from 255!), 45.1 KB smem, 2 blk/SM (8 warps/SM), 0 B stack/spills!
template <class TP, int SCL>
__global__ void __launch_bounds__(128, 2) triOutOccK(
    const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ WoutT,
    const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int n, int np, size_t cs, unsigned* __restrict__ ovf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  constexpr int C = 128, R = 64, NTH = 128, PV = 8;
  constexpr int LDP = R + PV, LDX = C + 8, CB_PASS = 2, COLS_PASS = 32, LDY = COLS_PASS + 4;
  constexpr float divisor = (float)(1u << SCL);
  constexpr float kNormEps = 1e-5f / (divisor * divisor);
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);            // [32][128] (8 KB)
  half* Xs = Ws + COLS_PASS * C;                       // [64][136] (17.4 KB)
  TP*   Ps = reinterpret_cast<TP*>(Xs + R * LDX);      // [128][72] (18.4 KB) -> reused as Yw[4][16][36]
  float* Ns = reinterpret_cast<float*>(Ps + C * LDP);  // [2][128]  (1 KB)

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int swb  = (brow & 15) << 3;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t tiles = (pp + R - 1) / R;

  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
  constexpr int LPR = COLS_PASS / 8; // 4 threads per row x 8 elements (uint4!)
  const int rl0 = lane / LPR, cl = (lane % LPR) * 8;

  for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const size_t rowBase = tile * R;
    const size_t rp = rowBase + r0_p;
    const bool ok = rp < cs;
    const TP* srcBase = prod + (ok ? rp : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      const int c = c0_p + it * (NTH / (R / PV));
      *reinterpret_cast<uint4*>(Ps + c * LDP + r0_p) =
          ok ? *reinterpret_cast<const uint4*>(srcBase + (size_t)c * cs) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    {
      const int r = threadIdx.x >> 1, cb = (threadIdx.x & 1) * (C / 2);
      float s = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) s += toF16b<TP>(Ps[c * LDP + r]);
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      if constexpr (std::is_same_v<TP, half>) {
        if (ovf && !(lane & 1) && (__float_as_uint(s) & 0x7f800000u) == 0x7f800000u) atomicExch(ovf, 1u);
      }
      const float mean = s * (1.f / 128.f);
      float q = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) { const float d = toF16b<TP>(Ps[c * LDP + r]) - mean; q += d * d; }
      q += __shfl_xor_sync(0xffffffffu, q, 1);
      const float inv = rsqrtf(q * (1.f / 128.f) + kNormEps);
#pragma unroll
      for (int c0 = cb; c0 < cb + C / 2; c0 += 8) {
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = c0 + 2 * e;
          w[e] = pack2((toF16b<TP>(Ps[c * LDP + r]) - mean) * inv * Ns[c] + Ns[C + c],
                       (toF16b<TP>(Ps[(c + 1) * LDP + r]) - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
        }
        *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
    __syncthreads();

    float* Yw = reinterpret_cast<float*>(Ps) + warp * 16 * LDY;
    const half* ar = Xs + (warp * 16 + arow) * LDX;
    const size_t pe0 = pairOfIdx(rowBase + warp * 16 + rl0,     n, np, pp);
    const size_t pe1 = pairOfIdx(rowBase + warp * 16 + rl0 + 8, n, np, pp);
    const size_t rr0 = rowBase + warp * 16 + rl0;
    const size_t rr1 = rr0 + 8;

    for (int p = 0; p < C / 16; p += CB_PASS) {
      const half* srcW = WoutT + (size_t)p * 16 * C;
#pragma unroll
      for (int t = threadIdx.x; t * 8 < COLS_PASS * C; t += NTH)
        *reinterpret_cast<uint4*>(Ws + t * 8) = *reinterpret_cast<const uint4*>(srcW + t * 8);
      const int col = p * 16 + cl;
      uint4 gv0 = make_uint4(0u, 0u, 0u, 0u), pv0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 gv1 = make_uint4(0u, 0u, 0u, 0u), pv1 = make_uint4(0u, 0u, 0u, 0u);
      if (pe0 != SIZE_MAX) {
        gv0 = *reinterpret_cast<const uint4*>(t2 + rr0 * C + col);
        pv0 = *reinterpret_cast<const uint4*>(pair + pe0 * C + col);
      }
      if (pe1 != SIZE_MAX) {
        gv1 = *reinterpret_cast<const uint4*>(t2 + rr1 * C + col);
        pv1 = *reinterpret_cast<const uint4*>(pair + pe1 * C + col);
      }
      __syncthreads();

      const half* br = Ws + brow * C;
      float d8[CB_PASS][8] = {};
#pragma unroll 8
      for (int kb = 0; kb < C / 4; ++kb) {
        const uint2 aa = *reinterpret_cast<const uint2*>(ar + 4 * kb);
        const int o = (4 * kb) ^ swb;
#pragma unroll
        for (int cbi = 0; cbi < CB_PASS; ++cbi) {
          const uint2 bb = *reinterpret_cast<const uint2*>(br + cbi * 16 * C + o);
          mmaM8N8K4(d8[cbi], aa.x, aa.y, bb.x, bb.y);
        }
      }
#pragma unroll
      for (int cbi = 0; cbi < CB_PASS; ++cbi) storeD8ZeroShfl(Yw, LDY, cbi * 16, d8[cbi]);
      __syncwarp();

      auto flushRow = [&](size_t pe, int rl, const uint4& gv, const uint4& pv) {
        if (pe == SIZE_MAX) return;
        const float4 a0 = *reinterpret_cast<const float4*>(Yw + rl * LDY + cl);
        const float4 a1 = *reinterpret_cast<const float4*>(Yw + rl * LDY + cl + 4);
        const half2* gh = reinterpret_cast<const half2*>(&gv);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
        __nv_bfloat162 ob[4];
        const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 gf = __half22float2(gh[k]);
          float2 pf = __bfloat1622float2(pb[k]);
          pf.x += av[2 * k]     * sigmMufu(gf.x);
          pf.y += av[2 * k + 1] * sigmMufu(gf.y);
          ob[k] = __float22bfloat162_rn(pf);
        }
        *reinterpret_cast<uint4*>(pair + pe * C + col) = *reinterpret_cast<const uint4*>(ob);
      };
      flushRow(pe0, rl0,     gv0, pv0);
      flushRow(pe1, rl0 + 8, gv1, pv1);
      __syncthreads();
    }
  }
#endif
}

static constexpr size_t SMEM_TRIOUT = (size_t)(32 * 128 + 64 * 136 + 128 * 72) * 2 + 2 * 128 * 4;

}  // namespace

bool ready() {
  static constexpr int MAX_DEVS = 64;
  static LF_TLS int8_t cached[MAX_DEVS] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) { if (dev < MAX_DEVS) cached[dev] = -1; return false; }
  cudaFuncAttributes a1{}, a2{}, a3{};
  const bool ok =
      (cudaFuncGetAttributes(&a1, triOutOccK<half, 5>) == cudaSuccess && (a1.ptxVersion == 70 || a1.binaryVersion == 70)) &&
      (cudaFuncGetAttributes(&a2, triOutOccK<half, 6>) == cudaSuccess && (a2.ptxVersion == 70 || a2.binaryVersion == 70)) &&
      (cudaFuncGetAttributes(&a3, triOutOccK<__nv_bfloat16, 0>) == cudaSuccess && (a3.ptxVersion == 70 || a3.binaryVersion == 70));
  if (!ok) (void)cudaGetLastError();
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

template <class TP, int SCL>
static inline void launchOutImpl(
    const TP* prod, const float* cnScale, const float* cnOffset,
    const half* WoutT, const half* t2, __nv_bfloat16* pair,
    int n, int np, size_t cs, size_t tiles, unsigned* ovf, int& grid, cudaStream_t stream) {
  if (!grid) {
    int dev = 0, perSm = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, triOutOccK<TP, SCL>, 128, SMEM_TRIOUT);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    grid = std::max(1, perSm) * std::max(1, sms);
  }
  triOutOccK<TP, SCL><<<(unsigned)std::min<size_t>((size_t)grid, tiles), 128, SMEM_TRIOUT, stream>>>(
      prod, cnScale, cnOffset, WoutT, t2, pair, n, np, cs, ovf);
}

bool launchTriOutBf16(
    const void* prod, const float* cnScale, const float* cnOffset,
    const half* WoutT, const half* t2, __nv_bfloat16* pair,
    bool tpIsBf16, int n, int np, size_t cs, int scl, unsigned* ovf, cudaStream_t stream) {
  if (!ready() || !prod || !cnScale || !cnOffset || !WoutT || !t2 || !pair) return false;
  const size_t tiles = ((size_t)np * (size_t)np + 63u) / 64u;
  if (tiles == 0) return false;
  static LF_TLS int g0 = 0, g5 = 0, g6 = 0;
  if (tpIsBf16) {
    if (scl != 0) return false;
    launchOutImpl<__nv_bfloat16, 0>(static_cast<const __nv_bfloat16*>(prod), cnScale, cnOffset, WoutT, t2, pair, n, np, cs, tiles, ovf, g0, stream);
  } else if (scl == 5) {
    launchOutImpl<half, 5>(static_cast<const half*>(prod), cnScale, cnOffset, WoutT, t2, pair, n, np, cs, tiles, ovf, g5, stream);
  } else if (scl == 6) {
    launchOutImpl<half, 6>(static_cast<const half*>(prod), cnScale, cnOffset, WoutT, t2, pair, n, np, cs, tiles, ovf, g6, stream);
  } else {
    return false;
  }
  return true;
}

}  // namespace v100_occ

#endif  // LF_V100_OCC

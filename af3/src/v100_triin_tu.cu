// CUBEANS2, sm_70 triangle input. Reuses the existing transposed weights.
#include "v100_triin.h"

#if LF_V100_TRIIN

#include "v100_ln128.cuh"

namespace v100_triin {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Volta branch of sigmH in common.cuh.
__device__ __forceinline__ float sigmStock(float x) {
  return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// Direct half2 store matching m8n8k4.row.col layout (0 shuffles vs 16 in m8Retile).
__device__ __forceinline__ void storeH8ZeroShfl(half* Yw, int LDY, const float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int pr0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2 = pr0 + 2;
  const int c0  = 8 * ((lane >> 3) & 1) + (lane & 2);
  *reinterpret_cast<half2*>(Yw + pr0 * LDY + c0)     = __floats2half2_rn(d[0], d[1]);
  *reinterpret_cast<half2*>(Yw + pr2 * LDY + c0)     = __floats2half2_rn(d[2], d[3]);
  *reinterpret_cast<half2*>(Yw + pr0 * LDY + c0 + 4) = __floats2half2_rn(d[4], d[5]);
  *reinterpret_cast<half2*>(Yw + pr2 * LDY + c0 + 4) = __floats2half2_rn(d[6], d[7]);
}
__device__ __forceinline__ size_t pairOfIdx(size_t q, int n, int np, size_t pp) {
  if (q >= pp) return SIZE_MAX;
  unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
  return (i < (unsigned)n && j < (unsigned)n) ? (size_t)i * (size_t)n + (size_t)j : SIZE_MAX;
}
#endif

// R=128, LDW=72. Static storage in bytes: 34816 (X) + 9216 (W) + 3072 (H).
template <class PT>
__global__ void __launch_bounds__(128, 2) triInMegaSm70K(
    const PT* __restrict__ pair,
    const float* __restrict__ mask,
    const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset,
    const half* __restrict__ WpgT,  // triInTilesT layout: [10 steps][2 chunks][32 n][128 k swizzled]
    half* __restrict__ a,
    half* __restrict__ b,
    half* __restrict__ t2,
    int n, int np, size_t cs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  constexpr int C = 128, WARPS = 4, MT = 2, R = 16 * MT * WARPS, LDX = C + 8, KBLK = 64, LDW = KBLK + 8, NTH = WARPS * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  __shared__ __align__(16) half sX[R * LDX];
  __shared__ __align__(16) half sW[64 * LDW];
  __shared__ __align__(16) half sH[WARPS][16 * 24];
  static_assert(sizeof(sX) + sizeof(sW) + sizeof(sH) == 47104, "Volta input staging");

  v100_ln128::stage<R, WARPS, LDX>(pair, [&](int r) { return pairOfIdx(row0 + r, n, np, pp); },
                                    lnScale, lnOffset, sX, warp, lane);
  __syncthreads();

  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
  const half* aRow0 = sX + (warp * 16 * MT + arow) * LDX;

  // Preload exact mask values for this lane's output rows in m8n8k4 layout.
  const int pr0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  float m0[MT], m2[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const size_t baseR = row0 + (size_t)(warp * MT + mt) * 16u;
    const size_t idx0 = pairOfIdx(baseR + pr0,     n, np, pp);
    const size_t idx2 = pairOfIdx(baseR + pr0 + 2, n, np, pp);
    m0[mt] = (idx0 != SIZE_MAX) ? (mask ? __ldg(mask + idx0) : 1.f) : 0.f;
    m2[mt] = (idx2 != SIZE_MAX) ? (mask ? __ldg(mask + idx2) : 1.f) : 0.f;
  }

  // WpgT layout (tileTriInTK): [10 steps][64 n][128 k] where k is stored at (k ^ ((n & 15) << 3)).
  // Load logical k in [kBase, kBase + 64) into a shared row of 72 halves.
  auto loadW64 = [&](int sIdx, int kBase) {
    const half* stepW = WpgT + (size_t)sIdx * 64u * (size_t)C;
    // 64 rows * 8 uint4/row = 512 uint4s / 128 threads = 4 uint4s per thread.
#pragma unroll
    for (int i = tid; i < 512; i += NTH) {
      const int nr = i >> 3;          // 0..63 (n within step; chunk=nr>>5, local_n=nr&31)
      const int kc = (i & 7) << 3;    // 0,8,..,56 within KBLK=64
      const int srcK = (kBase + kc) ^ ((nr & 15) << 3);
      *reinterpret_cast<uint4*>(sW + nr * LDW + kc) =
          *reinterpret_cast<const uint4*>(stepW + nr * C + srcK);
    }
  };

  half* yW = sH[warp];
  // In WpgT for sIdx < 8: n = 2*ch is a, n = 2*ch + 1 is b (chunk 0 = proj, chunk 1 = gate).
  auto emitAB16 = [&](int j, int sub16, int mt, const float (&d)[8]) {
    storeH8ZeroShfl(yW, 24, d);
    __syncwarp();
    // 16 cols = 8 'a' cols (even) + 8 'b' cols (odd); write [8 ch][16 rows] coalesced!
    // 32 lanes = 8 ch * 2 (a/b) * 2 (r8=0 or 8) -> exact 1x uint4 per lane!
    const int ch = lane >> 2;          // 0..7
    const int isB = (lane >> 1) & 1;   // 0=a, 1=b
    const int r8 = (lane & 1) << 3;    // 0 or 8
    const size_t gr = row0 + (size_t)(warp * MT + mt) * 16u + (size_t)r8;
    if (gr < cs) {
      const int col = 2 * ch + isB;
      alignas(16) half oh[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) oh[k] = yW[(r8 + k) * 24 + col];
      half* dst = isB ? b : a;
      *reinterpret_cast<uint4*>(dst + (size_t)(j * 16 + sub16 * 8 + ch) * cs + gr) =
          *reinterpret_cast<const uint4*>(oh);
    }
    __syncwarp();
  };
  auto emitT2_16 = [&](int cOff, int mt, const float (&d)[8]) {
    storeH8ZeroShfl(yW, 24, d);
    __syncwarp();
    const int r = lane >> 1, c8 = (lane & 1) << 3;
    const size_t gr = row0 + (size_t)(warp * MT + mt) * 16u + (size_t)r;
    if (gr < pp) {
      *reinterpret_cast<uint4*>(t2 + gr * (size_t)C + cOff + c8) =
          *reinterpret_cast<const uint4*>(yW + r * 24 + c8);
    }
    __syncwarp();
  };

  for (int sIdx = 0; sIdx < 10; ++sIdx) {
    float p0[MT][8] = {}, p1[MT][8] = {}, q0[MT][8] = {}, q1[MT][8] = {};
#pragma unroll
    for (int kIdx = 0; kIdx < 2; ++kIdx) {
      const int kBase = kIdx * KBLK;
      loadW64(sIdx, kBase);
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < KBLK / 4; ++kk) {
        const uint2 b0 = *reinterpret_cast<const uint2*>(sW + ( 0 + brow) * LDW + 4 * kk);
        const uint2 b1 = *reinterpret_cast<const uint2*>(sW + (16 + brow) * LDW + 4 * kk);
        const uint2 b2 = *reinterpret_cast<const uint2*>(sW + (32 + brow) * LDW + 4 * kk);
        const uint2 b3 = *reinterpret_cast<const uint2*>(sW + (48 + brow) * LDW + 4 * kk);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint2 av = *reinterpret_cast<const uint2*>(aRow0 + mt * 16 * LDX + kBase + 4 * kk);
          mmaM8N8K4(p0[mt], av.x, av.y, b0.x, b0.y);
          mmaM8N8K4(p1[mt], av.x, av.y, b1.x, b1.y);
          mmaM8N8K4(q0[mt], av.x, av.y, b2.x, b2.y);
          mmaM8N8K4(q1[mt], av.x, av.y, b3.x, b3.y);
        }
      }
      __syncthreads();
    }

    if (sIdx < 8) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Keep the stock left-to-right products even for nonbinary masks.
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float m = (k & 2) ? m2[mt] : m0[mt];
          p0[mt][k] = p0[mt][k] * sigmStock(q0[mt][k]) * m;
          p1[mt][k] = p1[mt][k] * sigmStock(q1[mt][k]) * m;
        }
        emitAB16(sIdx, 0, mt, p0[mt]);
        emitAB16(sIdx, 1, mt, p1[mt]);
      }
    } else {
      const int cBase = (sIdx - 8) * 64;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        emitT2_16(cBase,      mt, p0[mt]);
        emitT2_16(cBase + 16, mt, p1[mt]);
        emitT2_16(cBase + 32, mt, q0[mt]);
        emitT2_16(cBase + 48, mt, q1[mt]);
      }
    }
  }
#endif
}

template <class PT>
bool readyT() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  static constexpr int MAX_DEVS = 32;
  static thread_local int cached[MAX_DEVS] = {};
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) {
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, triInMegaSm70K<PT>) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  const bool ok = attr.ptxVersion == 70 && attr.sharedSizeBytes >= 47104u;
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

}  // namespace

bool ready() { return readyT<__nv_bfloat16>() && readyT<float>(); }

template <class PT>
bool launch(const float* pair, const float* mask,
            const float* lnScale, const float* lnOffset,
            const half* WpgT,
            half* a, half* b, half* t2,
            int n, int np, size_t cs,
            cudaStream_t stream) {
  if (!readyT<PT>()) return false;
  if (!pair || !lnScale || !lnOffset || !WpgT || !a || !b || !t2) return false;
  if (n <= 0 || np < n || (np & 7) != 0) return false;
  const size_t pp = (size_t)np * (size_t)np;
  if (pp > UINT32_MAX || cs < pp || (cs & 7u) != 0u) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset |
        (uintptr_t)WpgT | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0u) return false;
  constexpr int R = 128;
  const size_t grid = (pp + (size_t)R - 1u) / (size_t)R;
  if (grid == 0u || grid > 0x7fffffffu) return false;
  triInMegaSm70K<PT><<<(unsigned)grid, 128, 0, stream>>>(
      reinterpret_cast<const PT*>(pair), mask, lnScale, lnOffset, WpgT, a, b, t2, n, np, cs);
  return true;
}

template bool launch<__nv_bfloat16>(const float*, const float*, const float*, const float*,
                                    const half*, half*, half*, half*, int, int, size_t, cudaStream_t);
template bool launch<float>(const float*, const float*, const float*, const float*,
                            const half*, half*, half*, half*, int, int, size_t, cudaStream_t);

}  // namespace v100_triin

#endif  // LF_V100_TRIIN

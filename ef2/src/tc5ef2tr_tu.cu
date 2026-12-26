// tc5ef2tr_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) cf-ef2 exact-16-bit C=256 SwiGLU
// pair transition kernels (B2_2P_SW128 primary + A2_1P_N128 0-scratch fallback).
// Auto-globbed by build.sh for cf-ef2. Guarded by LF_TC5_EF2_TRANS (default 1; 0 compiles to an empty TU)
// and __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on non-sm_100a architectures; ready() probes maxThreadsPerBlock==32
// on sm_100a so plain compute_100 PTX stays cleanly off). Zero -lcuda, zero pointer-aliasing qualifiers.
#include "tc5ef2tr.h"

#if LF_TC5_EF2_TRANS
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace tc5ef2tr {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5EF2TR_DEV 1
#else
#define LF_TC5EF2TR_DEV 0
#endif

namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if LF_TC5EF2TR_DEV
__global__ void __launch_bounds__(32) tc5ef2trProbeK() {}
#else
__global__ void tc5ef2trProbeK() {}
#endif

// W1 [256 K][2I] FP16 -> [I/128][256 cols: 128 gate | 128 val][256 K] FP16
__global__ void packW1Up256K(const half* W1, half* out, int I) {
  const size_t total = (size_t)2 * (size_t)I * 256u;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
    const int k = (int)(idx & 255u);
    const size_t rowP = idx >> 8;
    const int g = (int)(rowP >> 8);
    const int j = (int)(rowP & 255u);
    const int col = (j < 128) ? (g * 128 + j) : (I + g * 128 + (j - 128));
    out[idx] = W1[(size_t)k * ((size_t)2 * (size_t)I) + (size_t)col];
  }
}

// W1 [256 K][2I] FP16 -> [I/64][128 cols: 64 gate | 64 val][256 K] FP16
__global__ void packW1Fused128K(const half* W1, half* out, int I) {
  const size_t total = (size_t)2 * (size_t)I * 256u;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
    const int k = (int)(idx & 255u);
    const size_t rowP = idx >> 8;
    const int c = (int)(rowP >> 7);
    const int j = (int)(rowP & 127u);
    const int col = (j < 64) ? (c * 64 + j) : (I + c * 64 + (j - 64));
    out[idx] = W1[(size_t)k * ((size_t)2 * (size_t)I) + (size_t)col];
  }
}

// W2 [I K][256 out] FP32 -> [I/64][256 out cols][64 K] BF16 (direct FP32->BF16, zero FP16 double-rounding)
__global__ void packW2Fused256K(const float* W2, B16* out, int I) {
  const size_t total = (size_t)I * 256u;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
    const int kk = (int)(idx & 63u);
    const size_t rowP = idx >> 6;
    const int c = (int)(rowP >> 8);
    const int n = (int)(rowP & 255u);
    out[idx] = __float2bfloat16_rn(W2[(size_t)(c * 64 + kk) * 256u + (size_t)n]);
  }
}

#if LF_TC5EF2TR_DEV
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ constexpr uint32_t idescB(int M, int N) {
  return (1u << 7) | (1u << 10) | idesc(M, N);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ float sigmTanh(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
  const B162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void lnSync()      { asm volatile("barrier.cta.sync 2, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void arriveEvenRel(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void arriveEvenRelaxed(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tma3_2cta(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  uint32_t b0;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(b0) : "r"(su(m)));
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(b0) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(su(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulkWait() {
  asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mma2(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(su(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void ld16(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr));
}
#define R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : R32_OUT(r) : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef R32_OUT

// CZ #8089048835 overflow-safe exact 2-pass FP32 LayerNorm in-place (BF16 -> FP16 SW128, C=256).
// Exact power-of-2 pre-scaling (INV_C = 2^-8, VSCALE = 2^-4, VSCALE^2 == INV_C): prevents FP32
// overflow on finite BF16 const 3.38e38 (mean <= 3.38e38) AND all-256-ch +/-1.5e19 (var <= 2.25e38).
__device__ __forceinline__ void lnInPlaceF16_256(unsigned char* sA, const float* lnS, int r) {
  constexpr float INV_C  = 1.f / 256.f;
  constexpr float VSCALE = 0.0625f;
  const int rSw = r & 7;
  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      sum0 = fmaf(f0.x, INV_C, fmaf(f1.x, INV_C, fmaf(f2.x, INV_C, fmaf(f3.x, INV_C, sum0))));
      sum1 = fmaf(f0.y, INV_C, fmaf(f1.y, INV_C, fmaf(f2.y, INV_C, fmaf(f3.y, INV_C, sum1))));
    }
  }
  const float mean = sum0 + sum1;

  float q0 = 0.f, q1 = 0.f;
  for (int k = 0; k < 4; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const float d0 = (f0.x - mean) * VSCALE, d1 = (f0.y - mean) * VSCALE;
      const float d2 = (f1.x - mean) * VSCALE, d3 = (f1.y - mean) * VSCALE;
      const float d4 = (f2.x - mean) * VSCALE, d5 = (f2.y - mean) * VSCALE;
      const float d6 = (f3.x - mean) * VSCALE, d7 = (f3.y - mean) * VSCALE;
      q0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, q0))));
      q1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, q1))));
    }
  }
  const float inv = rsqrtf((q0 + q1) + 1e-5f);

  for (int k = 0; k < 4; ++k) {
    unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      uint4* ptr = reinterpret_cast<uint4*>(slab + ((c8 ^ rSw) << 4));
      const uint4 w = *ptr;
      const int ch0 = k * 64 + c8 * 8;
      const float4 sc0 = *reinterpret_cast<const float4*>(lnS + ch0);
      const float4 sc1 = *reinterpret_cast<const float4*>(lnS + ch0 + 4);
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + 256 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + 256 + ch0 + 4);
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const uint32_t o0 = f16x2((f0.x - mean) * inv * sc0.x + of0.x, (f0.y - mean) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2((f1.x - mean) * inv * sc0.z + of0.z, (f1.y - mean) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2((f2.x - mean) * inv * sc1.x + of1.x, (f2.y - mean) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2((f3.x - mean) * inv * sc1.z + of1.z, (f3.y - mean) * inv * sc1.w + of1.w);
      *ptr = make_uint4(o0, o1, o2, o3);
    }
  }
}

__device__ __forceinline__ void relaxedRelease(uint64_t* m, int lane, int rank) {
  fenceBefore(); __syncwarp();
  if (lane == 0) { if (rank == 0) barArrive(m); else arriveEvenRelaxed(m); }
}

__device__ __forceinline__ void releaseRel(uint64_t* m, int rank) {
  if (rank == 0) barArrive(m); else arriveEvenRel(m);
}

__device__ __forceinline__ void swiglu32(const uint32_t* av, const uint32_t* bv, unsigned char* sH, int s2, int rSw) {
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    uint32_t o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a0 = __uint_as_float(av[8 * u + 2 * e]);
      const float a1 = __uint_as_float(av[8 * u + 2 * e + 1]);
      const float b0 = __uint_as_float(bv[8 * u + 2 * e]);
      const float b1 = __uint_as_float(bv[8 * u + 2 * e + 1]);
      o[e] = f2bf2((a0 * sigmTanh(a0)) * b0, (a1 * sigmTanh(a1)) * b1);
    }
    *reinterpret_cast<uint4*>(sH + (((4 * s2 + u) ^ rSw) << 4)) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
#endif

constexpr int TR_NTHR = 320;

struct Tr256Lay {
  static constexpr int SA = 2;
  static constexpr int NW = 4;
  static constexpr uint32_t A_ONE = 65536u;
  static constexpr uint32_t A     = 0u;
  static constexpr uint32_t OUT   = 131072u;   // 2 x 16 KB SW128 (OUT[2] or H[2])
  static constexpr uint32_t W     = 163840u;   // 4 x 16 KB
  static constexpr uint32_t LN    = 229376u;   // 512 floats
  static constexpr uint32_t BAR   = 231424u;
  static constexpr uint32_t BYTES = 231936u;
  static_assert(OUT == A + (uint32_t)SA * A_ONE, "OUT offset");
  static_assert(W == OUT + 32768u, "W offset");
  static_assert(LN == W + (uint32_t)NW * 16384u, "LN offset");
  static_assert(BAR == LN + 2048u, "BAR offset");
  static_assert(BYTES == BAR + 512u && BYTES <= 232448u, "BYTES");
  static_assert((A & 1023u) == 0u && (OUT & 1023u) == 0u && (W & 1023u) == 0u, "1024B align");
};

struct UpSw128Params {
  CUtensorMap mapX, mapW1, mapOut;
  const float* lnScale;
  const float* lnOffset;
  int rows, I;
};

struct Fused1PParams {
  CUtensorMap mapX, mapDst, mapW1, mapW2;
  const float* lnScale;
  const float* lnOffset;
  int rows, I;
};

// =================================================================================================
// 1. Primary (B2_2P_SW128): 2-pass cta_group::2 up-projection + SW128 64-col BF16 TMA store
// =================================================================================================
__global__ void __launch_bounds__(320, 1)
ef2UpSw128_2CtaK(const __grid_constant__ UpSw128Params p) {
#if LF_TC5EF2TR_DEV
  using L = Tr256Lay;
  constexpr int SA = L::SA, NW = L::NW;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar   = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw  = bar;
  uint64_t* aFull = aRaw + SA;
  uint64_t* aFree = aFull + SA;
  uint64_t* wFull = aFree + SA;
  uint64_t* wFree = wFull + NW;
  uint64_t* dFull = wFree + NW;
  uint64_t* dFree = dFull + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(dFree + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int ng = p.I >> 7;
  const int tilesTot = (p.rows + 255) >> 8;
  const int mine = (tilesTot > cid) ? ((tilesTot - cid + ncl - 1) / ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < SA; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1); }
    for (int i = 0; i < NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i)  { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < 256; i += TR_NTHR) {
    lnS[i]       = p.lnScale[i];
    lnS[256 + i] = p.lnOffset[i];
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  if (warp == 8) {
    if (lane == 0) {
      int wseq = 0;
      auto loadA = [&](int t) {
        const int ab = t & 1;
        if (t >= SA) barWait(aFree + ab, ((t - SA) >> 1) & 1);
        const int row0 = (cid + t * ncl) * 256 + 128 * rank;
        barExpect(aRaw + ab, L::A_ONE);
        unsigned char* sA = sm + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < 4; ++k) tma3(sA + (uint32_t)k * 16384u, &p.mapX, 64 * k, row0, 0, aRaw + ab);
      };
      if (mine > 0) loadA(0);
      for (int t = 0; t < mine; ++t) {
        if (t + 1 < mine) loadA(t + 1);
        for (int g = 0; g < ng; ++g) {
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & (NW - 1);
            if (wseq >= NW) barWait(wFree + ws, ((wseq >> 2) - 1) & 1);
            if (rank == 0) barExpect(wFull + ws, 32768u);
            tma3_2cta(sm + L::W + (uint32_t)ws * 16384u, &p.mapW1, 64 * k, 256 * g + 128 * rank, 0, wFull + ws);
          }
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256);
      int wseq = 0, dseq = 0;
      for (int t = 0; t < mine; ++t) {
        const int ab = t & 1;
        barWait(aFull + ab, (t >> 1) & 1);
        fenceAfter();
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        for (int g = 0; g < ng; ++g, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWait(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < 4; ++k, ++wseq) {
            const int ws = wseq & (NW - 1);
            barWait(wFull + ws, (wseq >> 2) & 1);
            fenceAfter();
            const uint32_t xa = aBase + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              mma2(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), ID256, (k + j) > 0);
            commit2(wFree + ws);
          }
          commit2(dFull + db);
        }
        commit2(aFree + ab);
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      const int ab = t & 1;
      barWait(aRaw + ab, (t >> 1) & 1);
      lnInPlaceF16_256(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, r);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) releaseRel(aFull + ab, rank);
    }
  } else {
    const int rl = tid, rSw = rl & 7;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const bool T0 = (tid == 0);
    int dseq = 0, outStep = 0;
    for (int t = 0; t < mine; ++t) {
      const int row0 = (cid + t * ncl) * 256 + 128 * rank;
      for (int g = 0; g < ng; ++g, ++dseq) {
        const int db = dseq & 1;
        barWait(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c2 = 0; c2 < 2; ++c2, ++outStep) {
          const int slot = outStep & 1;
          if (T0) bulkWaitRead<1>();
          epiSync();
          unsigned char* sO = sm + L::OUT + (uint32_t)slot * 16384u + (uint32_t)rl * 128u;
#pragma unroll
          for (int s2 = 0; s2 < 2; ++s2) {
            uint32_t av[32], bv[32];
            ld32(tm + 256u * (uint32_t)db + (uint32_t)(64 * c2 + 32 * s2) + lane0, av);
            ld32(tm + 256u * (uint32_t)db + 128u + (uint32_t)(64 * c2 + 32 * s2) + lane0, bv);
            ldWait();
            if (c2 == 1 && s2 == 1) relaxedRelease(dFree + db, lane, rank);
            // (a padding tile commits no store, so the wait above may leave the last real one still reading its buffer)
            if (row0 < p.rows) swiglu32(av, bv, sO, s2, rSw);
          }
          fenceProxy(); epiSync();
          if (T0 && row0 < p.rows) {
            tmaStore3(&p.mapOut, sm + L::OUT + (uint32_t)slot * 16384u, 128 * g + 64 * c2, row0, 0);
            bulkCommit();
          }
        }
      }
    }
    if (T0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

// =================================================================================================
// 2. 0-Scratch Fallback (A2_1P_N128): single-pass cta_group::2 fused up + SwiGLU + down + residual
// =================================================================================================
__global__ void __launch_bounds__(320, 1)
ef2Fused1PN128_2CtaK(const __grid_constant__ Fused1PParams p) {
#if LF_TC5EF2TR_DEV
  using L = Tr256Lay;
  constexpr int NW = L::NW;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar    = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t* aRaw   = bar;
  uint64_t* aFull  = aRaw + 2;
  uint64_t* aFree  = aFull + 2;
  uint64_t* wFull  = aFree + 2;
  uint64_t* wFree  = wFull + NW;
  uint64_t* d1Full = wFree + NW;
  uint64_t* d1Free = d1Full + 2;
  uint64_t* hFull  = d1Free + 2;
  uint64_t* hFree  = hFull + 2;
  uint64_t* d2Full = hFree + 2;
  uint64_t* d2Free = d2Full + 1;
  uint64_t* dstRaw = d2Free + 1;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(dstRaw + 2);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int nch = p.I >> 6;
  const int tilesTot = (p.rows + 255) >> 8;
  const int mine = (tilesTot > cid) ? ((tilesTot - cid + ncl - 1) / ncl) : 0;

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(su(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 2); barInit(aFree + i, 1); }
    for (int i = 0; i < NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i) { barInit(d1Full + i, 1); barInit(d1Free + i, 8); }
    for (int i = 0; i < 2; ++i) { barInit(hFull + i, 2); barInit(hFree + i, 1); }
    barInit(d2Full, 1); barInit(d2Free, 8);
    for (int i = 0; i < 2; ++i) barInit(dstRaw + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < 256; i += TR_NTHR) {
    lnS[i]       = p.lnScale[i];
    lnS[256 + i] = p.lnOffset[i];
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  if (warp == 8) {
    if (lane == 0) {
      int wseq = 0;
      auto wSlot = [&]() -> int {
        const int ws = wseq & (NW - 1);
        if (wseq >= NW) barWait(wFree + ws, (uint32_t)((wseq >> 2) - 1) & 1u);
        if (rank == 0) barExpect(wFull + ws, 32768u);
        ++wseq;
        return ws;
      };
      auto loadA = [&](int t) {
        const int s = t & 1;
        const int row0 = (cid + t * ncl) * 256 + 128 * rank;
        if (t >= 2) barWait(aFree + s, (uint32_t)((t >> 1) - 1) & 1u);
        barExpect(aRaw + s, L::A_ONE);
        for (int k = 0; k < 4; ++k)
          tma3(sm + L::A + (uint32_t)s * L::A_ONE + (uint32_t)k * 16384u, &p.mapX, 64 * k, row0, 0, aRaw + s);
      };
      auto loadW1 = [&](int pc) {
        for (int k = 0; k < 4; k += 2) {
          const int ws = wSlot();
          unsigned char* dst = sm + L::W + (uint32_t)ws * 16384u;
          tma3_2cta(dst,         &p.mapW1, 64 * k,       64 * rank, pc, wFull + ws);
          tma3_2cta(dst + 8192u, &p.mapW1, 64 * (k + 1), 64 * rank, pc, wFull + ws);
        }
      };
      auto loadW2 = [&](int pc) {
        const int ws = wSlot();
        tma3_2cta(sm + L::W + (uint32_t)ws * 16384u, &p.mapW2, 0, 128 * rank, pc, wFull + ws);
      };
      if (mine > 0) loadA(0);
      for (int t = 0; t < mine; ++t) {
        if (t + 1 < mine) loadA(t + 1);
        loadW1(0);
        for (int pc = 0; pc < nch; ++pc) {
          if (pc + 1 < nch) loadW1(pc + 1);
          loadW2(pc);
        }
      }
    }
  } else if (warp == 9) {
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID128  = idesc(256, 128);
      constexpr uint32_t ID256B = idescB(256, 256);
      int wseq = 0, g1 = 0;
      uint32_t hFullPar = 0u, aBase = base + L::A;

      auto runW1 = [&]() {
        const int b = g1 & 1;
        if (g1 >= 2) { barWait(d1Free + b, (uint32_t)((g1 >> 1) - 1) & 1u); fenceAfter(); }
        const uint32_t d1 = tm + (uint32_t)(128 * b);
        for (int k = 0; k < 4; k += 2, ++wseq) {
          const int ws = wseq & (NW - 1);
          barWait(wFull + ws, (uint32_t)(wseq >> 2) & 1u);
          fenceAfter();
          const uint32_t wb = base + L::W + (uint32_t)ws * 16384u;
          const uint32_t xa0 = aBase + (uint32_t)k * 16384u;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma2(d1, sdesc(xa0 + 32u * j, 16, 1024, SW128), sdesc(wb + 32u * j, 16, 1024, SW128), ID128, (k + j) > 0);
          const uint32_t xa1 = xa0 + 16384u, wb1 = wb + 8192u;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma2(d1, sdesc(xa1 + 32u * j, 16, 1024, SW128), sdesc(wb1 + 32u * j, 16, 1024, SW128), ID128, true);
          commit2(wFree + ws);
        }
        commit2(d1Full + b);
        ++g1;
      };

      for (int t = 0; t < mine; ++t) {
        const int s = t & 1;
        barWait(aFull + s, (uint32_t)(t >> 1) & 1u);
        fenceAfter();
        aBase = base + L::A + (uint32_t)s * L::A_ONE;
        runW1();
        for (int pc = 0; pc < nch; ++pc, ++wseq) {
          if (pc + 1 < nch) {
            runW1();
            if (pc + 1 == nch - 1) commit2(aFree + s);
          }
          const int hs = pc & 1;
          barWait(hFull + hs, (hFullPar >> hs) & 1u);
          hFullPar ^= (1u << hs);
          const int ws = wseq & (NW - 1);
          barWait(wFull + ws, (uint32_t)(wseq >> 2) & 1u);
          if (pc == 0 && t > 0) barWait(d2Free, (uint32_t)(t - 1) & 1u);
          fenceAfter();
          const uint32_t ha = base + L::OUT + (uint32_t)hs * 16384u;
          const uint32_t wb = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            mma2(tm + 256u, sdesc(ha + 32u * j, 16, 1024, SW128), sdesc(wb + 32u * j, 16, 1024, SW128), ID256B,
                 (pc > 0) || (j > 0));
          commit2(wFree + ws);
          commit2(hFree + hs);
          if (pc == nch - 1) commit2(d2Full);
        }
      }
    }
  } else if (warp >= 4 && warp <= 7) {
    const int r = (warp - 4) * 32 + lane;
    for (int t = 0; t < mine; ++t) {
      const int s = t & 1;
      barWait(aRaw + s, (uint32_t)(t >> 1) & 1u);
      lnInPlaceF16_256(sm + L::A + (uint32_t)s * L::A_ONE, lnS, r);
      fenceProxy(); lnSync();
      if (warp == 4 && lane == 0) releaseRel(aFull + s, rank);
    }
  } else {
    const int rl = tid, rSw = rl & 7;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    uint32_t hFreePar = 0u, d1FullPar = 0u, dstPar = 0u;
    for (int t = 0; t < mine; ++t) {
      const int row0 = (cid + t * ncl) * 256 + 128 * rank;
      for (int pc = 0; pc < nch; ++pc) {
        const int hs = pc & 1, b = pc & 1;
        if (pc >= 2) { barWait(hFree + hs, (hFreePar >> hs) & 1u); hFreePar ^= (1u << hs); }
        barWait(d1Full + b, (d1FullPar >> b) & 1u);
        d1FullPar ^= (1u << b);
        fenceAfter();
        const uint32_t d1 = tm + (uint32_t)(128 * b) + lane0;
        unsigned char* sH = sm + L::OUT + (uint32_t)hs * 16384u + (uint32_t)rl * 128u;
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
          uint32_t av[32], bv[32];
          ld32(d1 + (uint32_t)(32 * s2), av);
          ld32(d1 + (uint32_t)(64 + 32 * s2), bv);
          ldWait();
          if (s2 == 1) relaxedRelease(d1Free + b, lane, rank);
          swiglu32(av, bv, sH, s2, rSw);
        }
        fenceProxy(); epiSync();
        if (tid == 0) releaseRel(hFull + hs, rank);
      }
      barWait(hFree + 0, hFreePar & 1u);
      barWait(hFree + 1, (hFreePar >> 1) & 1u);
      hFreePar ^= 3u;
      barWait(d2Full, (uint32_t)t & 1u);
      fenceAfter();
      epiSync();
      if (rl == 0) {
        barExpect(dstRaw + 0, 16384u);
        tma3(sm + L::OUT, &p.mapDst, 0, row0, 0, dstRaw + 0);
        barExpect(dstRaw + 1, 16384u);
        tma3(sm + L::OUT + 16384u, &p.mapDst, 64, row0, 0, dstRaw + 1);
      }
      for (int ck = 0; ck < 4; ++ck) {
        const int s = ck & 1;
        barWait(dstRaw + s, (dstPar >> s) & 1u);
        dstPar ^= (1u << s);
        unsigned char* dstSlab = sm + L::OUT + (uint32_t)s * 16384u + (uint32_t)rl * 128u;
        const uint32_t tCol = tm + 256u + (uint32_t)(64 * ck);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint32_t dv[16];
          ld16(tCol + (uint32_t)(16 * q) + lane0, dv);
          ldWait();
          if (q == 3 && ck == 3) relaxedRelease(d2Free, lane, rank);
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int c8 = 2 * q + u;
            uint4* ptr = reinterpret_cast<uint4*>(dstSlab + ((c8 ^ rSw) << 4));
            const uint4 w = *ptr;
            const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
            const int e0 = 8 * u;
            *ptr = make_uint4(
                f2bf2(f0.x + __uint_as_float(dv[e0 + 0]), f0.y + __uint_as_float(dv[e0 + 1])),
                f2bf2(f1.x + __uint_as_float(dv[e0 + 2]), f1.y + __uint_as_float(dv[e0 + 3])),
                f2bf2(f2.x + __uint_as_float(dv[e0 + 4]), f2.y + __uint_as_float(dv[e0 + 5])),
                f2bf2(f3.x + __uint_as_float(dv[e0 + 6]), f3.y + __uint_as_float(dv[e0 + 7])));
          }
        }
        fenceProxy(); epiSync();
        if (rl == 0) {
          if (row0 < p.rows) {
            tmaStore3(&p.mapDst, sm + L::OUT + (uint32_t)s * 16384u, 64 * ck, row0, 0);
            bulkCommit();
          }
          if (ck + 2 < 4) {
            bulkWaitRead<0>();
            barExpect(dstRaw + s, 16384u);
            tma3(sm + L::OUT + (uint32_t)s * 16384u, &p.mapDst, 64 * (ck + 2), row0, 0, dstRaw + s);
          }
        }
      }
      if (rl == 0) bulkWaitRead<0>();
      epiSync();
    }
    if (rl == 0) bulkWait<0>();
  }

  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)p;
#endif
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "tc5ef2tr: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

template <class Fn>
inline bool setSmem(Fn kern, uint32_t bytes) {
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() { active = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess); }
  ~RelaxedCaptureGuard() { if (active) (void)cudaThreadExchangeStreamCaptureMode(&prev); }
};

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1, cached = -1;
  RelaxedCaptureGuard capGuard;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (dev == cachedDev && cached >= 0) return cached == 1;
  int on = 0, maj = 0, min = 0, sms = 0, optin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      maj == 10 && min == 0 && sms >= 2 && optin >= (int)Tr256Lay::BYTES) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, tc5ef2trProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) {
      bool ok = true;
      ok = ok && setSmem(ef2UpSw128_2CtaK, Tr256Lay::BYTES);
      ok = ok && setSmem(ef2Fused1PN128_2CtaK, Tr256Lay::BYTES);
      if (ok) on = 1;
    }
  }
  if (on != 1) (void)cudaGetLastError();
  cachedDev = dev;
  cached = on;
  return on == 1;
}

void packW1UpLaunch(const half* w1, half* out, int I, cudaStream_t stream) {
  if (!w1 || !out || I < 128 || I > (INT_MAX / 2) || (I & 127) != 0) return;
  const size_t tot = (size_t)2 * (size_t)I * 256u;
  packW1Up256K<<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(w1, out, I);
  ck(cudaGetLastError(), "packW1Up256K");
}

void packW1Fused128Launch(const half* w1, half* out, int I, cudaStream_t stream) {
  if (!w1 || !out || I < 128 || I > (INT_MAX / 2) || (I & 127) != 0) return;
  const size_t tot = (size_t)2 * (size_t)I * 256u;
  packW1Fused128K<<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(w1, out, I);
  ck(cudaGetLastError(), "packW1Fused128K");
}

void packW2Fused256Launch(const float* w2, __nv_bfloat16* out, int I, cudaStream_t stream) {
  if (!w2 || !out || I < 128 || I > (INT_MAX / 2) || (I & 127) != 0) return;
  const size_t tot = (size_t)I * 256u;
  packW2Fused256K<<<(unsigned)((tot + 255u) / 256u), 256, 0, stream>>>(w2, out, I);
  ck(cudaGetLastError(), "packW2Fused256K");
}

bool upSw128Launch(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapOut,
                   const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream) {
  if (!lnScale || !lnOffset || rows <= 0 || rows > INT_MAX - 256 || I < 128 || I > (INT_MAX / 2) ||
      (I & 127) != 0 || sms < 2) return false;
  const unsigned clusters = (unsigned)std::min((rows + 255) >> 8, sms / 2);
  if (!clusters) return false;
  UpSw128Params p{mapX, mapW1, mapOut, lnScale, lnOffset, rows, I};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TR_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = Tr256Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, ef2UpSw128_2CtaK, p), "ef2UpSw128_2CtaK");
  return true;
}

bool fused1PN128Launch(const CUtensorMap& mapX, const CUtensorMap& mapDst,
                       const CUtensorMap& mapW1, const CUtensorMap& mapW2,
                       const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream) {
  if (!lnScale || !lnOffset || rows <= 0 || rows > INT_MAX - 256 || I < 128 || I > (INT_MAX / 2) ||
      (I & 127) != 0 || sms < 2) return false;
  const unsigned clusters = (unsigned)std::min((rows + 255) >> 8, sms / 2);
  if (!clusters) return false;
  Fused1PParams p{mapX, mapDst, mapW1, mapW2, lnScale, lnOffset, rows, I};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(TR_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = Tr256Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, ef2Fused1PN128_2CtaK, p), "ef2Fused1PN128_2CtaK");
  return true;
}

}  // namespace tc5ef2tr
#endif  // LF_TC5_EF2_TRANS

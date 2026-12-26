// tc5af2grid_tu.cu - Standalone B200 (sm_100a) cta_group::2 C=128 AlphaFold 2 grid-attention input kernels.
// Exact 16-bit FP16/BF16 -> FP32 tcgen05 MMA (2-CTA weight splitting, full SW128 TMA staging, 4-group zero-stall
// SW64 TMA Vt8 with 100% bank-conflict-free 32-bit warp-shuffle packing, relaxed dFree cluster releases, and
// overflow-proof power-of-two pre-scaled warp-LN). Zero direct libcuda dependency; pure host stubs when
// LF_TC5_AF2_GRID == 0.
#include "tc5af2grid.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if LF_TC5_AF2_GRID

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5AF2G_DEV 1
#else
#define LF_TC5AF2G_DEV 0
#endif

namespace tc5af2grid {
namespace {

constexpr int TM = 128;

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "tc5af2grid %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

__global__ void kMajorExactK(const half* w, half* t, int K, int N) {
  const size_t e = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  const size_t total = (size_t)K * (size_t)N;
  if (e >= total) return;
  const size_t n = e / (size_t)K;
  const size_t k = e - n * (size_t)K;
  t[e] = w[k * (size_t)N + n];
}

// Capture-safe capability probe: maxThreadsPerBlock == 32 iff sm_100a SASS is resident.
__global__
#if LF_TC5AF2G_DEV
__launch_bounds__(32)
#endif
void tc5af2gridProbeK() {}

struct Grid2Vt8Lay {
  static constexpr uint32_t A     = 0;             // 2 x 32 KB = 64 KB
  static constexpr uint32_t B0    = 65536;         // 32 KB (rank0=Q, rank1=K)
  static constexpr uint32_t B1    = B0 + 32768;    // 32 KB (rank0=V, rank1=Gate)
  static constexpr uint32_t BB    = B1 + 32768;    // 4 KB  (rank0=Wb[0..15], rank1=0)
  static constexpr uint32_t ST0   = BB + 4096;     // 32 KB (Q: 2 x 16 KB SW128)
  static constexpr uint32_t ST1   = ST0 + 32768;   // 32 KB (Gate: 2 x 16 KB SW128)
  static constexpr uint32_t STK   = ST1 + 32768;   // 16 KB (K SW128, then Vt8: 2 x 8 KB SW64)
  static constexpr uint32_t LN    = STK + 16384;   // 1 KB  (lnScale, lnOffset)
  static constexpr uint32_t QB    = LN + 1024;     // 512 B (gateBias)
  static constexpr uint32_t BAR   = QB + 512;      // 512 B
  static constexpr uint32_t BYTES = BAR + 512;     // 219,136 B <= 232,448 B
  static_assert(A == 0u, "A at SMEM base");
  static_assert((ST0 & 1023u) == 0u, "ST0 1024B align");
  static_assert((ST1 & 1023u) == 0u, "ST1 1024B align");
  static_assert((STK & 1023u) == 0u, "STK 1024B align");
  static_assert((BB & 1023u) == 0u, "BB 1024B align");
  static_assert(BYTES <= 232448u, "Grid2Vt8Lay > 232448");
};

struct Grid2F16Lay {
  static constexpr uint32_t A     = 0;             // 2 x 32 KB = 64 KB
  static constexpr uint32_t B0    = 65536;         // 32 KB (rank0=Q, rank1=K)
  static constexpr uint32_t B1    = B0 + 32768;    // 32 KB (rank0=V, rank1=Gate)
  static constexpr uint32_t BB    = B1 + 32768;    // 4 KB  (rank0=Wb[0..15], rank1=0)
  static constexpr uint32_t ST0   = BB + 4096;     // 32 KB (Q / V: 2 x 16 KB SW128)
  static constexpr uint32_t ST1   = ST0 + 32768;   // 32 KB (K / Gate: 2 x 16 KB SW128)
  static constexpr uint32_t LN    = ST1 + 32768;   // 1 KB  (lnScale, lnOffset)
  static constexpr uint32_t QB    = LN + 1024;     // 512 B (gateBias)
  static constexpr uint32_t BAR   = QB + 512;      // 512 B
  static constexpr uint32_t BYTES = BAR + 512;     // 202,752 B <= 232,448 B
  static_assert(A == 0u, "A at SMEM base");
  static_assert((ST0 & 1023u) == 0u, "ST0 1024B align");
  static_assert((ST1 & 1023u) == 0u, "ST1 1024B align");
  static_assert((BB & 1023u) == 0u, "BB 1024B align");
  static_assert(BYTES <= 232448u, "Grid2F16Lay > 232448");
};

#if LF_TC5AF2G_DEV
constexpr int C128 = 128;
constexpr float LOG2E_F = 1.44269504088896340736f;
constexpr uint32_t SW128 = 2;

__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fffULL) |
         ((uint64_t)((lbo >> 4) & 0x3fffULL) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fffULL) << 32) |
         (1ULL << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ uint32_t swOff(int r, int c, int rows) {
  return (uint32_t)((c >> 3) * rows * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArriveCta(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void barExpectCta(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWaitCta(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void barWaitCluster(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void arriveEvenRelease(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void arriveEvenRelaxed(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(sa(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulkWait() {
  asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
#define LF_AF2G_R32(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : LF_AF2G_R32(r) : "r"(addr));
}
__device__ __forceinline__ void ld16(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef LF_AF2G_R32

// Warp-a-row two-pass LayerNorm in place (BF16 -> FP16 in SW128 SMEM).
// Hot loop is 100% branch-free: avoids --use_fast_math FTZ underflow on normal sub-scale constants (e.g. const 2^-120).
// Any row with !isfinite(qd) (e.g. const 3.38e38 or +-1.5e19..+-3.38e38) leaves its BF16 SMEM intact and is recomputed
// in the cold fallback with 2^-7 pre-scaled mean and 2^-72 pre-scaled variance.
__device__ __forceinline__ void warpLnInPlace(unsigned char* Ab, const float sc[4], const float of[4],
                                              int warp, int lane) {
  constexpr float INV_C = 1.f / C128;   // exact 2^-7
  constexpr float S = 0x1p-72f;         // exact 2^-72
  for (int r0 = warp; r0 < TM; r0 += 32) {
    float v[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint2 w = *reinterpret_cast<const uint2*>(Ab + swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8);
      const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
      const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
      v[u][0] = x.x; v[u][1] = x.y; v[u][2] = y.x; v[u][3] = y.y;
    }
    uint32_t badMask = 0u;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      float s = ((v[u][0] + v[u][1]) + v[u][2]) + v[u][3];
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
      const float mean = s * INV_C;
      float qd = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float d = v[u][e] - mean;
        qd = fmaf(d, d, qd);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(0xFFFFFFFFu, qd, o);
      const bool ok = isfinite(qd);
      badMask |= ok ? 0u : (1u << u);
      const float inv = rsqrtf(fmaf(qd, INV_C, 1e-5f));
      uint2 w;
      w.x = f16x2(fmaf((v[u][0] - mean) * inv, sc[0], of[0]),
                  fmaf((v[u][1] - mean) * inv, sc[1], of[1]));
      w.y = f16x2(fmaf((v[u][2] - mean) * inv, sc[2], of[2]),
                  fmaf((v[u][3] - mean) * inv, sc[3], of[3]));
      if (ok) *reinterpret_cast<uint2*>(Ab + swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8) = w;
    }
    if (__builtin_expect(badMask != 0u, 0)) {
#pragma unroll 1
      for (int u = 0; u < 8; ++u) {
        if (!(badMask & (1u << u))) continue;
        const size_t off = swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8;
        const uint2 raw = *reinterpret_cast<const uint2*>(Ab + off);
        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float rv[4] = {x.x, x.y, y.x, y.y};
        float s2 = ((rv[0] * INV_C + rv[1] * INV_C) + rv[2] * INV_C) + rv[3] * INV_C;
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, o);
        const float mean = s2;
        const float ms = mean * S;
        float qs = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float ds = fmaf(rv[e], S, -ms);
          qs = fmaf(ds, ds, qs);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xFFFFFFFFu, qs, o);
        const float vs = qs * INV_C;
        const float inv = rsqrtf(vs == 0.f ? 1e-5f : vs);
        uint2 w;
        w.x = f16x2(fmaf(fmaf(rv[0], S, -ms) * inv, sc[0], of[0]),
                    fmaf(fmaf(rv[1], S, -ms) * inv, sc[1], of[1]));
        w.y = f16x2(fmaf(fmaf(rv[2], S, -ms) * inv, sc[2], of[2]),
                    fmaf(fmaf(rv[3], S, -ms) * inv, sc[3], of[3]));
        *reinterpret_cast<uint2*>(Ab + off) = w;
      }
    }
  }
}
#endif

// Kernel 1: af2GridInTc2Vt8K — cta_group::2 C=128 BF16-pair -> FP16 Q/Gate + E4M3 K + SW64 TMA Vt8.
__global__ void __launch_bounds__(320, 1)
af2GridInTc2Vt8K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapO,
                 const __grid_constant__ CUtensorMap mapK, const __grid_constant__ CUtensorMap mapVt,
                 const float* lnScale, const float* lnOffset,
                 const half* WqT, const half* WbT,
                 half* bias, int n, int NK, int a0, int A, int wa0, int wA, bool tr,
                 int heads, int stride, bool swap, const float* qb) {
#if LF_TC5AF2G_DEV
  using L = Grid2Vt8Lay;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *ldFull = bar, *aFull = bar + 2, *aBoth = bar + 4, *aFree = bar + 6,
           *dFull = bar + 8, *dFree = bar + 10;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 12);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int nbt = (n + TM - 1) / TM;
  const size_t tiles = (size_t)A * (size_t)nbt;
  const size_t pairsTot = (tiles + 1) >> 1;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;
  const bool hasBias = bias != nullptr;
  const bool hasQb = qb != nullptr;
  if (warp == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(ldFull + i, 1); barInit(aFull + i, 4); barInit(aBoth + i, 1);
      barInit(aFree + i, 1);  barInit(dFull + i, 1); barInit(dFree + i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 128 * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::B0 + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WqT + (size_t)(rank * 128 + r) * C128 + c * 8);
    *reinterpret_cast<uint4*>(sm + L::B1 + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WqT + (size_t)(256 + rank * 128 + r) * C128 + c * 8);
  }
  if (hasBias) {
    for (int i = tid; i < 16 * 16; i += 320) {
      const int r = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(sm + L::BB + swOff(r, c, 16)) =
          (rank == 0) ? *reinterpret_cast<const uint4*>(WbT + (size_t)r * C128 + c * 8) : make_uint4(0, 0, 0, 0);
    }
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  float* qbS = reinterpret_cast<float*>(sm + L::QB);
  for (int i = tid; i < C128; i += 320) {
    lnS[i] = lnScale[i]; lnS[C128 + i] = lnOffset[i]; qbS[i] = hasQb ? qb[i] : 0.f;
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);

  auto tileOf = [&](int k, int& a, int& b0, bool& validTile) {
    const size_t t = (((size_t)cid + (size_t)k * (size_t)ncl) << 1) + (size_t)rank;
    validTile = t < tiles;
    if (!validTile) { a = n; b0 = n; return; }
    a = (int)(t / (size_t)nbt); b0 = (int)(t % (size_t)nbt) * TM;
  };

  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int a, b0; bool vt; tileOf(k, a, b0, vt);
        const int b = k & 1;
        if (k >= 2) barWaitCluster(aFree + b, ((k - 2) >> 1) & 1);
        barExpectCta(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        const int c2 = vt ? (a0 + a) : n, c1 = vt ? b0 : n;
        tma3(Ab, &mapP, 0, c1, c2, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, c1, c2, ldFull + b);
      }
    }
  } else if (warp < 4) {
    float sc[4], of[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { sc[e] = lnS[lane * 4 + e]; of[e] = lnS[C128 + lane * 4 + e]; }
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWaitCta(ldFull + b, (k >> 1) & 1);
      warpLnInPlace(sm + L::A + b * 32768, sc, of, warp, lane);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArriveCta(aFull + b);
    }
  } else if (warp == 8) {
    if (lane == 0 && rank == 1) {
#pragma unroll 1
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWaitCta(aFull + b, (k >> 1) & 1);
        arriveEvenRelease(aBoth + b);
      }
    }
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256), ID32 = idesc(256, 32);
      int u0 = 0, u1 = 0;
      auto take = [&](int h, int& u) { if (u > 0) barWaitCluster(dFree + h, (u - 1) & 1); fenceAfter(); ++u; };
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWaitCta(aFull + b, (k >> 1) & 1);
        barWaitCluster(aBoth + b, (k >> 1) & 1);
        fenceAfter();
        const uint32_t Ab = base + L::A + b * 32768;
        auto prod = [&](uint32_t d, uint32_t bAddr, int bRows, uint32_t id) {
#pragma unroll
          for (int s = 0; s < 8; ++s)
            mma2F16(d, sdesc(Ab + (s >> 2) * TM * 128 + (s & 3) * 32, 16, 1024, SW128),
                    sdesc(bAddr + (s >> 2) * bRows * 128 + (s & 3) * 32, 16, 1024, SW128), id, s > 0);
        };
        take(0, u0); prod(tm, base + L::B0, 128, ID256); commit2(dFull + 0);
        take(1, u1); prod(tm + 256, base + L::B1, 128, ID256); commit2(dFull + 1);
        if (hasBias) { take(0, u0); prod(tm, base + L::BB, 16, ID32); commit2(dFull + 0); }
        commit2(aFree + b);
      }
    }
  } else {
    const int sub = warp - 4, rl = sub * 32 + lane;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16;
    const bool T0 = rl == 0;
    const int vhalf = (rl >> 6) * 8192;
    const int t0 = lane & ~9;
    const int role = ((lane >> 2) & 2) | (lane & 1);
    const int sh = role << 3;
    const int p0 = ((sub & 1) << 5) | (t0 & 16) | ((t0 & 6) << 1);
    const int chOff = (role & 1) + ((role & 2) << 1);
    int u0 = 0, u1 = 0;
    auto wait = [&](int h, int& u) { barWaitCluster(dFull + h, u & 1); fenceAfter(); ++u; };
    auto release = [&](int h) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEvenRelaxed(dFree + h); };
    unsigned char* SQ  = sm + L::ST0;
    unsigned char* SG  = sm + L::ST1;
    unsigned char* SKV = sm + L::STK;

    for (int k = 0; k < mine; ++k) {
      int a, b0; bool vt; tileOf(k, a, b0, vt);
      const bool writeOut = vt && (a >= wa0 && a < wa0 + wA);

      // Half 0: Group A = Q (SQ, wait<2>), Group B = K (SKV, wait<1>).
      wait(0, u0);
      if (writeOut) {
        if (T0) bulkWaitRead<2>();
        epiSync();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t x[32]; ld32(tm + lane0 + c * 32, x); ldWait();
          uint32_t w[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) w[e] = f16x2(__uint_as_float(x[2 * e]), __uint_as_float(x[2 * e + 1]));
#pragma unroll
          for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint4*>(SQ + swOff(rl, c * 4 + j, TM)) =
                make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        }
        fenceProxy(); epiSync();
        if (T0) {
          tmaStore3(&mapO, SQ, 0, b0, a - wa0);
          tmaStore3(&mapO, SQ + 16384, 64, b0, a - wa0);
          bulkCommit();
          bulkWaitRead<1>();
        }
        epiSync();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t x[32]; ld32(tm + lane0 + 128 + c * 32, x); ldWait();
          if (c == 3) release(0);
          uint32_t w[8];
#pragma unroll
          for (int e = 0; e < 8; ++e)
            w[e] = e4m3x2(__uint_as_float(x[4 * e]), __uint_as_float(x[4 * e + 1])) |
                   ((uint32_t)e4m3x2(__uint_as_float(x[4 * e + 2]), __uint_as_float(x[4 * e + 3])) << 16);
#pragma unroll
          for (int j = 0; j < 2; ++j)
            *reinterpret_cast<uint4*>(SKV + rl * 128 + (((c * 2 + j) ^ (rl & 7)) << 4)) =
                make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        }
        fenceProxy(); epiSync();
        if (T0) {
          tmaStore3(&mapK, SKV, 0, b0, a - wa0);
          bulkCommit();
        }
      } else {
        release(0);
      }

      // Half 1: Group C = Gate (SG, wait<2>), Group D = Vt8 (SKV, wait<1>, 32-bit BCF shuffle-pack + SW64 TMA).
      wait(1, u1);
      if (writeOut) {
        if (T0) bulkWaitRead<2>();
        epiSync();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t x[32]; ld32(tm + lane0 + 384 + c * 32, x); ldWait();
          uint32_t w[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            float a0f = __uint_as_float(x[2 * e]), a1f = __uint_as_float(x[2 * e + 1]);
            if (hasQb) { a0f += qbS[32 * c + 2 * e]; a1f += qbS[32 * c + 2 * e + 1]; }
            w[e] = f16x2(a0f, a1f);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j)
            *reinterpret_cast<uint4*>(SG + swOff(rl, c * 4 + j, TM)) =
                make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        }
        fenceProxy(); epiSync();
        if (T0) {
          tmaStore3(&mapO, SG, 3 * C128, b0, a - wa0);
          tmaStore3(&mapO, SG + 16384, 3 * C128 + 64, b0, a - wa0);
          bulkCommit();
          bulkWaitRead<1>();
        }
        epiSync();
        const bool inN = (b0 + rl) < n;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t x[32]; ld32(tm + lane0 + 256 + c * 32, x); ldWait();
          if (c == 3) release(1);
          uint16_t ab[16];
#pragma unroll
          for (int e = 0; e < 16; ++e)
            ab[e] = inN ? e4m3x2(__uint_as_float(x[2 * e]), __uint_as_float(x[2 * e + 1])) : 0u;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
              const int eA = 4 * q + pair;
              const uint32_t v4 = (uint32_t)ab[eA] | ((uint32_t)ab[eA + 2] << 16);
              const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, v4, t0);
              const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, v4, t0 | 1);
              const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, v4, t0 | 8);
              const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, v4, t0 | 9);
              const uint32_t packed = ((w0 >> sh) & 0xFFu) |
                                      (((w1 >> sh) & 0xFFu) << 8) |
                                      (((w2 >> sh) & 0xFFu) << 16) |
                                      (((w3 >> sh) & 0xFFu) << 24);
              const int ch = 32 * c + 2 * eA + chOff;
              const int sw = ch * 64 + ((((p0 >> 4) ^ ((ch >> 1) & 3)) << 4) | (p0 & 12));
              *reinterpret_cast<uint32_t*>(SKV + vhalf + sw) = packed;
            }
          }
        }
        fenceProxy(); epiSync();
        if (T0) {
          tmaStore3(&mapVt, SKV, b0, 0, a - wa0);
          if (b0 + 64 < NK) tmaStore3(&mapVt, SKV + 8192, b0 + 64, 0, a - wa0);
          bulkCommit();
        }
      } else {
        release(1);
      }

      if (hasBias) {
        wait(0, u0);
        uint32_t x[16]; ld16(tm + lane0, x); ldWait(); release(0);
        const int bq = b0 + rl;
        if (vt && bq < n) {
          const unsigned ga = (unsigned)(a0 + a), gb = (unsigned)bq;
          const unsigned p = tr ? gb : ga, qq = tr ? ga : gb;
          const size_t i = swap ? qq : p, jj = swap ? p : qq;
#pragma unroll
          for (int h = 0; h < 16; ++h)
            if (h < heads) bias[((size_t)h * (size_t)n + i) * (size_t)stride + jj] = __float2half(LOG2E_F * __uint_as_float(x[h]));
        }
      }
    }
    if (T0) bulkWait<0>();
  }
  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 8) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapP; (void)mapO; (void)mapK; (void)mapVt; (void)lnScale; (void)lnOffset;
  (void)WqT; (void)WbT; (void)bias; (void)n; (void)NK; (void)a0; (void)A; (void)wa0; (void)wA;
  (void)tr; (void)heads; (void)stride; (void)swap; (void)qb;
#endif
}

// Kernel 2: af2GridInTc2F16K — cta_group::2 C=128 BF16-pair -> exact FP16 Q/K/V/Gate (+ optional bias).
__global__ void __launch_bounds__(320, 1)
af2GridInTc2F16K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapO,
                 const float* lnScale, const float* lnOffset,
                 const half* WqT, const half* WbT, half* bias,
                 int n, int a0, int A, int wa0, int wA, bool tr,
                 int heads, int stride, bool swap, const float* qb) {
#if LF_TC5AF2G_DEV
  using L = Grid2F16Lay;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *ldFull = bar, *aFull = bar + 2, *aBoth = bar + 4, *aFree = bar + 6,
           *dFull = bar + 8, *dFree = bar + 10;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 12);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int nbt = (n + TM - 1) / TM;
  const size_t tiles = (size_t)A * (size_t)nbt;
  const size_t pairsTot = (tiles + 1) >> 1;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - (size_t)cid + (size_t)ncl - 1) / (size_t)ncl) : 0;
  const bool hasBias = bias != nullptr;
  const bool hasQb = qb != nullptr;
  if (warp == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(ldFull + i, 1); barInit(aFull + i, 4); barInit(aBoth + i, 1);
      barInit(aFree + i, 1);  barInit(dFull + i, 1); barInit(dFree + i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 128 * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::B0 + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WqT + (size_t)(rank * 128 + r) * C128 + c * 8);
    *reinterpret_cast<uint4*>(sm + L::B1 + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WqT + (size_t)(256 + rank * 128 + r) * C128 + c * 8);
  }
  if (hasBias) {
    for (int i = tid; i < 16 * 16; i += 320) {
      const int r = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(sm + L::BB + swOff(r, c, 16)) =
          (rank == 0) ? *reinterpret_cast<const uint4*>(WbT + (size_t)r * C128 + c * 8) : make_uint4(0, 0, 0, 0);
    }
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  float* qbS = reinterpret_cast<float*>(sm + L::QB);
  for (int i = tid; i < C128; i += 320) {
    lnS[i] = lnScale[i]; lnS[C128 + i] = lnOffset[i]; qbS[i] = hasQb ? qb[i] : 0.f;
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);

  auto tileOf = [&](int k, int& a, int& b0, bool& validTile) {
    const size_t t = (((size_t)cid + (size_t)k * (size_t)ncl) << 1) + (size_t)rank;
    validTile = t < tiles;
    if (!validTile) { a = n; b0 = n; return; }
    a = (int)(t / (size_t)nbt); b0 = (int)(t % (size_t)nbt) * TM;
  };

  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int a, b0; bool vt; tileOf(k, a, b0, vt);
        const int b = k & 1;
        if (k >= 2) barWaitCluster(aFree + b, ((k - 2) >> 1) & 1);
        barExpectCta(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        const int c2 = vt ? (a0 + a) : n, c1 = vt ? b0 : n;
        tma3(Ab, &mapP, 0, c1, c2, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, c1, c2, ldFull + b);
      }
    }
  } else if (warp < 4) {
    float sc[4], of[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { sc[e] = lnS[lane * 4 + e]; of[e] = lnS[C128 + lane * 4 + e]; }
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWaitCta(ldFull + b, (k >> 1) & 1);
      warpLnInPlace(sm + L::A + b * 32768, sc, of, warp, lane);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArriveCta(aFull + b);
    }
  } else if (warp == 8) {
    if (lane == 0 && rank == 1) {
#pragma unroll 1
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWaitCta(aFull + b, (k >> 1) & 1);
        arriveEvenRelease(aBoth + b);
      }
    }
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256), ID32 = idesc(256, 32);
      int u0 = 0, u1 = 0;
      auto take = [&](int h, int& u) { if (u > 0) barWaitCluster(dFree + h, (u - 1) & 1); fenceAfter(); ++u; };
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWaitCta(aFull + b, (k >> 1) & 1);
        barWaitCluster(aBoth + b, (k >> 1) & 1);
        fenceAfter();
        const uint32_t Ab = base + L::A + b * 32768;
        auto prod = [&](uint32_t d, uint32_t bAddr, int bRows, uint32_t id) {
#pragma unroll
          for (int s = 0; s < 8; ++s)
            mma2F16(d, sdesc(Ab + (s >> 2) * TM * 128 + (s & 3) * 32, 16, 1024, SW128),
                    sdesc(bAddr + (s >> 2) * bRows * 128 + (s & 3) * 32, 16, 1024, SW128), id, s > 0);
        };
        take(0, u0); prod(tm, base + L::B0, 128, ID256); commit2(dFull + 0);
        take(1, u1); prod(tm + 256, base + L::B1, 128, ID256); commit2(dFull + 1);
        if (hasBias) { take(0, u0); prod(tm, base + L::BB, 16, ID32); commit2(dFull + 0); }
        commit2(aFree + b);
      }
    }
  } else {
    const int sub = warp - 4, rl = sub * 32 + lane;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16;
    const bool T0 = rl == 0;
    int u0 = 0, u1 = 0;
    auto wait = [&](int h, int& u) { barWaitCluster(dFull + h, u & 1); fenceAfter(); ++u; };
    auto release = [&](int h) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEvenRelaxed(dFree + h); };
    unsigned char* S0 = sm + L::ST0;
    unsigned char* S1 = sm + L::ST1;

    auto emitF16 = [&](unsigned char* S, uint32_t tOff, int colBase, int a, int b0, bool addQb, int relH) {
      if (T0) bulkWaitRead<1>();
      epiSync();
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t x[32]; ld32(tm + lane0 + tOff + c * 32, x); ldWait();
        if (relH >= 0 && c == 3) release(relH);
        uint32_t w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          float a0f = __uint_as_float(x[2 * e]), a1f = __uint_as_float(x[2 * e + 1]);
          if (addQb && hasQb) { a0f += qbS[32 * c + 2 * e]; a1f += qbS[32 * c + 2 * e + 1]; }
          w[e] = f16x2(a0f, a1f);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          *reinterpret_cast<uint4*>(S + swOff(rl, c * 4 + j, TM)) =
              make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
      }
      fenceProxy(); epiSync();
      if (T0) {
        tmaStore3(&mapO, S, colBase, b0, a - wa0);
        tmaStore3(&mapO, S + 16384, colBase + 64, b0, a - wa0);
        bulkCommit();
      }
    };

    for (int k = 0; k < mine; ++k) {
      int a, b0; bool vt; tileOf(k, a, b0, vt);
      const bool writeOut = vt && (a >= wa0 && a < wa0 + wA);

      wait(0, u0);
      if (writeOut) {
        emitF16(S0, 0,   0,    a, b0, false, -1);
        emitF16(S1, 128, C128, a, b0, false, 0);
      } else {
        release(0);
      }

      wait(1, u1);
      if (writeOut) {
        emitF16(S0, 256, 2 * C128, a, b0, false, -1);
        emitF16(S1, 384, 3 * C128, a, b0, true,  1);
      } else {
        release(1);
      }

      if (hasBias) {
        wait(0, u0);
        uint32_t x[16]; ld16(tm + lane0, x); ldWait(); release(0);
        const int bq = b0 + rl;
        if (vt && bq < n) {
          const unsigned ga = (unsigned)(a0 + a), gb = (unsigned)bq;
          const unsigned p = tr ? gb : ga, qq = tr ? ga : gb;
          const size_t i = swap ? qq : p, jj = swap ? p : qq;
#pragma unroll
          for (int h = 0; h < 16; ++h)
            if (h < heads) bias[((size_t)h * (size_t)n + i) * (size_t)stride + jj] = __float2half(LOG2E_F * __uint_as_float(x[h]));
        }
      }
    }
    if (T0) bulkWait<0>();
  }
  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 8) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapP; (void)mapO; (void)lnScale; (void)lnOffset; (void)WqT; (void)WbT; (void)bias;
  (void)n; (void)a0; (void)A; (void)wa0; (void)wA; (void)tr; (void)heads; (void)stride; (void)swap; (void)qb;
#endif
}

}  // namespace

bool ready() {
  static thread_local int cachedDev = -1;
  static thread_local int cachedOn = -1;
  RelaxedCaptureGuard cap;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cachedDev == dev && cachedOn >= 0) return cachedOn != 0;
  cachedDev = dev;
  cachedOn = 0;
  int maj = 0, min = 0, smemOptin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (maj != 10 || min != 0) return false;
  if (cudaDeviceGetAttribute(&smemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (smemOptin < (int)Grid2Vt8Lay::BYTES) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, tc5af2gridProbeK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32) return false;
  if (cudaFuncSetAttribute(af2GridInTc2Vt8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Grid2Vt8Lay::BYTES) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2GridInTc2F16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Grid2F16Lay::BYTES) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  cachedOn = 1;
  return true;
}

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream) {
  if (!w || !t || K <= 0 || N <= 0) return;
  const size_t elems = (size_t)K * (size_t)N;
  const unsigned blocks = (unsigned)((elems + 255u) / 256u);
  kMajorExactK<<<blocks, 256, 0, stream>>>(w, t, K, N);
  ck(cudaGetLastError(), "kMajorExactK");
}

bool gridInTc2Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const CUtensorMap& mapK, const CUtensorMap& mapVt,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream) {
  if (!ready() || n < 1 || n > 1048576 || NK < 64 || (NK & 63) || NK < n || A < 1 || a0 < 0 || a0 + A > n ||
      wa0 < 0 || wA < 1 || wa0 + wA > A || sms < 2 || !lnScale || !lnOffset || !WqT ||
      (bias && (!WbT || heads < 1 || heads > 16 || stride < n)))
    return false;
  const int nbt = (n + TM - 1) / TM;
  const size_t tiles = (size_t)A * (size_t)nbt;
  const size_t pairsTot = (tiles + 1) >> 1;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (clusters == 0u) return false;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(320u, 1u, 1u);
  cfg.dynamicSmemBytes = Grid2Vt8Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, af2GridInTc2Vt8K,
                        mapP, mapO, mapK, mapVt, lnScale, lnOffset, WqT, WbT, bias,
                        n, NK, a0, A, wa0, wA, tr, heads, stride, swap, qb),
     "af2GridInTc2Vt8K");
  return true;
}

bool gridInTc2F16Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream) {
  if (!ready() || n < 1 || n > 1048576 || A < 1 || a0 < 0 || a0 + A > n ||
      wa0 < 0 || wA < 1 || wa0 + wA > A || sms < 2 || !lnScale || !lnOffset || !WqT ||
      (bias && (!WbT || heads < 1 || heads > 16 || stride < n)))
    return false;
  const int nbt = (n + TM - 1) / TM;
  const size_t tiles = (size_t)A * (size_t)nbt;
  const size_t pairsTot = (tiles + 1) >> 1;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  if (clusters == 0u) return false;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(320u, 1u, 1u);
  cfg.dynamicSmemBytes = Grid2F16Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, af2GridInTc2F16K,
                        mapP, mapO, lnScale, lnOffset, WqT, WbT, bias,
                        n, a0, A, wa0, wA, tr, heads, stride, swap, qb),
     "af2GridInTc2F16K");
  return true;
}

}  // namespace tc5af2grid

#else

namespace tc5af2grid {

bool ready() { return false; }

void kMajorExactLaunch(const half*, half*, int, int, cudaStream_t) {}

bool gridInTc2Vt8Launch(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                        const float*, const float*, const half*, const half*,
                        half*, int, int, int, int, int, int,
                        bool, int, int, bool, const float*, int, cudaStream_t) {
  return false;
}

bool gridInTc2F16Launch(const CUtensorMap&, const CUtensorMap&,
                        const float*, const float*, const half*, const half*,
                        half*, int, int, int, int, int,
                        bool, int, int, bool, const float*, int, cudaStream_t) {
  return false;
}

}  // namespace tc5af2grid

#endif

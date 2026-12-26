// tc5glu_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) exact-16-bit wide SwiGLU pair transition.
// Auto-globbed by build.sh. Guarded by LF_TC5_GLU_WIDE (default 1; 0 compiles to an empty TU) and
// __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on non-sm_100a architectures; ready() probes maxThreadsPerBlock==32
// on sm_100a so plain compute_100 PTX stays cleanly off). Zero -lcuda, zero pointer-aliasing qualifiers.
#include "tc5glu.h"

#if LF_TC5_GLU_WIDE
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace tc5glu {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5GLU_DEV 1
#else
#define LF_TC5GLU_DEV 0
#endif

namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if LF_TC5GLU_DEV
__global__ void __launch_bounds__(32) tc5gluProbeK() {}
#else
__global__ void __launch_bounds__(1) tc5gluProbeK() {}
#endif

// Repack W1 [C, 2I] (half) -> [2I, C] (half) grouped in 256-col blocks: 128 gate (a) rows then 128 value (b) rows.
__global__ void packW1UpK(const half* w1, half* out, int C, int I) {
  const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
  const size_t tot = (size_t)2 * (size_t)I * (size_t)C;
  if (idx >= tot) return;
  const int r = (int)(idx / (size_t)C);
  const int k = (int)(idx - (size_t)r * (size_t)C);
  const int g = r >> 8;
  const int sub = r & 255;
  const int col = (sub < 128) ? (g * 128 + sub) : (I + g * 128 + (sub - 128));
  out[idx] = w1[(size_t)k * (size_t)(2 * I) + (size_t)col];
}

constexpr int UP2_NTHR = 320;

template <int C>
struct Up2Lay {
  static constexpr int SA = (C == 256) ? 2 : 1;
  static constexpr int NW = (C == 512) ? 4 : ((C == 448) ? 5 : ((C == 384) ? 6 : ((C == 320) ? 7 : 4)));
  static constexpr uint32_t A_ONE = (uint32_t)C * 256u;
  static constexpr uint32_t A     = 0u;
  static constexpr uint32_t OUT   = A + (uint32_t)SA * A_ONE;
  static constexpr uint32_t W     = OUT + 16384u;          // 2 x 8 KB SW64 (32 cols x 128 rows)
  static constexpr uint32_t LN    = W + (uint32_t)NW * 16384u;
  static constexpr uint32_t BAR   = LN + 4096u;
  static constexpr uint32_t BYTES = BAR + 1024u;
  static_assert((A & 1023u) == 0u && (OUT & 1023u) == 0u && (W & 1023u) == 0u, "1024B align");
  static_assert(BYTES <= 232448u, "Up2Lay exceeds 227 KB");
};

struct Up2Params {
  CUtensorMap mapX;
  CUtensorMap mapW1;
  CUtensorMap mapOut;
  const float* lnScale;
  const float* lnOffset;
  int rows, I;
};

#if LF_TC5GLU_DEV
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  const B162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float siluOneMufu(float a) {
  // Exact negative-tail SiLU with ONLY 1 MUFU op (MUFU.EX2), 0 MUFU.RCP, 0 branches!
  // e = exp(-|a|) in [0, 1]; r = 1/(1+e) via deg-2 Chebyshev seed (exact at e=0) + 1 Newton step
  // (max rel err 1.02e-4 << BF16 3.9e-3; preserves a=-20, b=2^20 -> -0.043212890625; -Inf->0, +Inf->+Inf, NaN->NaN).
  const float e = __expf(-fabsf(a));
  const float y0 = fmaf(e, fmaf(e, fmaf(e, -0.323232323f, 0.808080808f), -0.98989899f), 1.f);
  const float r  = fmaf(y0, fmaf(-(1.f + e), y0, 1.f), y0);
  const float num = (a < 0.f) ? ((a <= -88.f) ? 0.f : a * e) : a;
  return num * r;
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"((uint32_t)0x989680u) : "memory");
}
__device__ __forceinline__ void barWaitCluster(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"((uint32_t)0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// Release-scope cluster arrive onto rank 0 (generic SMEM write -> remote cluster tcgen05 read; once per tile).
__device__ __forceinline__ void arriveEvenRel(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
// Relaxed cluster arrive onto rank 0 (after tcgen05.fence::before_thread_sync on TMEM release: zero MEMBAR.ALL.GPU).
__device__ __forceinline__ void arriveEvenRelaxed(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
// Single-CTA TMA load (local activation tile -> local LN warps).
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
// Native sm_100a 2-CTA TMA load: both CTAs complete onto rank 0's mbarrier (zero wBoth, zero MEMBAR.ALL.GPU).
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
#define LF_TC5GLU_R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : LF_TC5GLU_R32_OUT(r) : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef LF_TC5GLU_R32_OUT

// Exact 2-pass FP32 LayerNorm in-place (BF16 -> FP16). Uses __fdiv_rn(sum, C) so constant 1e20 rows
// stay bit-exact even for non-power-of-two C (320, 384, 448) without FFMA contraction.
template <int C>
__device__ __forceinline__ void lnInPlaceF16(unsigned char* sA, const float* lnS, int r) {
  constexpr int KCH = C / 64;
  constexpr float invC = 1.f / (float)C;
  const int rSw = r & 7;

  float sum0 = 0.f, sum1 = 0.f;
  for (int k = 0; k < KCH; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      sum0 += (f0.x + f1.x) + (f2.x + f3.x);
      sum1 += (f0.y + f1.y) + (f2.y + f3.y);
    }
  }
  const float mean = __fdiv_rn(fmaf(0.5f, sum0, 0.5f * sum1), (float)(C / 2));

  float q0 = 0.f, q1 = 0.f;
  for (int k = 0; k < KCH; ++k) {
    const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
      const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
      q0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, q0))));
      q1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, q1))));
    }
  }
  // Fast path: 100% branch-free; single non-unrolled cold 0x1p-72f retry handles +-3.38e38 mean/var overflow.
  float inv = rsqrtf(fmaf(q0, invC, fmaf(q1, invC, 1e-5f)));
  float scale = 1.f;
  float mUse = mean;
  if (__builtin_expect(!(isfinite(q0) && isfinite(q1)), 0)) {
    scale = 0x1p-72f;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < KCH; ++k) {
      const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 1
      for (int c8 = 0; c8 < 8; ++c8) {
        const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
        const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
        s0 += (f0.x * scale + f1.x * scale) + (f2.x * scale + f3.x * scale);
        s1 += (f0.y * scale + f1.y * scale) + (f2.y * scale + f3.y * scale);
      }
    }
    mUse = __fdiv_rn(fmaf(0.5f, s0, 0.5f * s1), (float)(C / 2));
    float sq0 = 0.f, sq1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < KCH; ++k) {
      const unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 1
      for (int c8 = 0; c8 < 8; ++c8) {
        const uint4 w = *reinterpret_cast<const uint4*>(slab + ((c8 ^ rSw) << 4));
        const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
        const float d0 = fmaf(f0.x, scale, -mUse), d1 = fmaf(f0.y, scale, -mUse);
        const float d2 = fmaf(f1.x, scale, -mUse), d3 = fmaf(f1.y, scale, -mUse);
        const float d4 = fmaf(f2.x, scale, -mUse), d5 = fmaf(f2.y, scale, -mUse);
        const float d6 = fmaf(f3.x, scale, -mUse), d7 = fmaf(f3.y, scale, -mUse);
        sq0 = fmaf(d0, d0, fmaf(d2, d2, fmaf(d4, d4, fmaf(d6, d6, sq0))));
        sq1 = fmaf(d1, d1, fmaf(d3, d3, fmaf(d5, d5, fmaf(d7, d7, sq1))));
      }
    }
    const float eps = (sq0 > 0.f || sq1 > 0.f) ? 0.f : 1e-5f;
    inv = rsqrtf(fmaf(sq0, invC, fmaf(sq1, invC, eps)));
  }

  for (int k = 0; k < KCH; ++k) {
    unsigned char* slab = sA + (uint32_t)k * 16384u + (uint32_t)r * 128u;
#pragma unroll 2
    for (int c8 = 0; c8 < 8; ++c8) {
      uint4* ptr = reinterpret_cast<uint4*>(slab + ((c8 ^ rSw) << 4));
      const uint4 w = *ptr;
      const int ch0 = k * 64 + c8 * 8;
      const float4 sc0 = *reinterpret_cast<const float4*>(lnS + ch0);
      const float4 sc1 = *reinterpret_cast<const float4*>(lnS + ch0 + 4);
      const float4 of0 = *reinterpret_cast<const float4*>(lnS + 512 + ch0);
      const float4 of1 = *reinterpret_cast<const float4*>(lnS + 512 + ch0 + 4);
      const float2 f0 = bf2f(w.x), f1 = bf2f(w.y), f2 = bf2f(w.z), f3 = bf2f(w.w);
      const uint32_t o0 = f16x2(fmaf(f0.x, scale, -mUse) * inv * sc0.x + of0.x, fmaf(f0.y, scale, -mUse) * inv * sc0.y + of0.y);
      const uint32_t o1 = f16x2(fmaf(f1.x, scale, -mUse) * inv * sc0.z + of0.z, fmaf(f1.y, scale, -mUse) * inv * sc0.w + of0.w);
      const uint32_t o2 = f16x2(fmaf(f2.x, scale, -mUse) * inv * sc1.x + of1.x, fmaf(f2.y, scale, -mUse) * inv * sc1.y + of1.y);
      const uint32_t o3 = f16x2(fmaf(f3.x, scale, -mUse) * inv * sc1.z + of1.z, fmaf(f3.y, scale, -mUse) * inv * sc1.w + of1.w);
      *ptr = make_uint4(o0, o1, o2, o3);
    }
  }
}
#endif

template <int C>
__global__ void __launch_bounds__(UP2_NTHR, 1)
tc5GluUpAct2CtaK(const __grid_constant__ Up2Params p) {
#if LF_TC5GLU_DEV
  static_assert(supportedC(C), "supported wide C");
  using L = Up2Lay<C>;
  constexpr int KCH = C / 64;
  constexpr int SA  = L::SA;
  constexpr int NW  = L::NW;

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
    for (int i = 0; i < SA; ++i) { barInit(aRaw + i, 1); barInit(aFull + i, 8); barInit(aFree + i, 1); }
    for (int i = 0; i < NW; ++i) { barInit(wFull + i, 1); barInit(wFree + i, 1); }
    for (int i = 0; i < 2; ++i)  { barInit(dFull + i, 1); barInit(dFree + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C; i += UP2_NTHR) {
    lnS[i]       = p.lnScale[i];
    lnS[512 + i] = p.lnOffset[i];
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();

  const uint32_t tm = tmBase, base = su(sm);

  if (warp == 8) {
    if (lane == 0) {
      int wseq = 0;
      auto loadA = [&](int t) {
        const int ab = (SA == 2) ? (t & 1) : 0;
        if (t >= SA) barWaitCluster(aFree + ab, ((t - SA) / SA) & 1);
        const int row0 = (cid + t * ncl) * 256 + 128 * rank;
        barExpect(aRaw + ab, L::A_ONE);
        unsigned char* sA = sm + L::A + (uint32_t)ab * L::A_ONE;
        for (int k = 0; k < KCH; ++k) {
          tma3(sA + (uint32_t)k * 16384u, &p.mapX, 64 * k, row0, 0, aRaw + ab);
        }
      };
      if constexpr (SA == 2) {
        if (mine > 0) loadA(0);
      }
      for (int t = 0; t < mine; ++t) {
        if constexpr (SA == 2) {
          if (t + 1 < mine) loadA(t + 1);
        } else {
          loadA(t);
        }
        for (int g = 0; g < ng; ++g) {
          for (int k = 0; k < KCH; ++k, ++wseq) {
            const int ws = wseq % NW;
            if (wseq >= NW) barWaitCluster(wFree + ws, (wseq / NW - 1) & 1);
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
        const int ab = (SA == 2) ? (t & 1) : 0;
        barWaitCluster(aFull + ab, (t / SA) & 1);
        const uint32_t aBase = base + L::A + (uint32_t)ab * L::A_ONE;
        for (int g = 0; g < ng; ++g, ++dseq) {
          const int db = dseq & 1;
          if (dseq >= 2) { barWaitCluster(dFree + db, ((dseq - 2) >> 1) & 1); fenceAfter(); }
          const uint32_t dCol = tm + 256u * (uint32_t)db;
          for (int k = 0; k < KCH; ++k, ++wseq) {
            const int ws = wseq % NW;
            barWaitCluster(wFull + ws, (wseq / NW) & 1);
            fenceAfter();
            const uint32_t xa = aBase + (uint32_t)k * 16384u;
            const uint32_t wa = base + L::W + (uint32_t)ws * 16384u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              mma2(dCol, sdesc(xa + 32u * j, 16, 1024, SW128), sdesc(wa + 32u * j, 16, 1024, SW128), ID256, (k + j) > 0);
            }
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
      const int ab = (SA == 2) ? (t & 1) : 0;
      barWait(aRaw + ab, (t / SA) & 1);
      lnInPlaceF16<C>(sm + L::A + (uint32_t)ab * L::A_ONE, lnS, r);
      fenceProxy(); __syncwarp();
      if (lane == 0) arriveEvenRel(aFull + ab);
    }
  } else {
    const int rl = tid;
    const int swRow = (rl >> 1) & 3;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    const bool T0 = (tid == 0);
    int dseq = 0, outStep = 0;
    for (int t = 0; t < mine; ++t) {
      const int row0 = (cid + t * ncl) * 256 + 128 * rank;
      for (int g = 0; g < ng; ++g, ++dseq) {
        const int db = dseq & 1;
        barWaitCluster(dFull + db, (dseq >> 1) & 1);
        fenceAfter();
        for (int c4 = 0; c4 < 4; ++c4, ++outStep) {
          uint32_t av[32], bv[32];
          ld32(tm + 256u * (uint32_t)db + (uint32_t)(32 * c4) + lane0, av);
          ld32(tm + 256u * (uint32_t)db + 128u + (uint32_t)(32 * c4) + lane0, bv);
          ldWait();
          if (c4 == 3) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEvenRelaxed(dFree + db); }
          const int slot = outStep & 1;
          if (T0) bulkWaitRead<1>();
          epiSync();
          unsigned char* sO = sm + L::OUT + (uint32_t)slot * 8192u + (uint32_t)rl * 64u;
          uint32_t o[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const float a0 = __uint_as_float(av[2 * e]);
            const float a1 = __uint_as_float(av[2 * e + 1]);
            const float b0 = __uint_as_float(bv[2 * e]);
            const float b1 = __uint_as_float(bv[2 * e + 1]);
            o[e] = f2bf2(siluOneMufu(a0) * b0, siluOneMufu(a1) * b1);
          }
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<uint4*>(sO + ((u ^ swRow) << 4)) =
                make_uint4(o[4 * u], o[4 * u + 1], o[4 * u + 2], o[4 * u + 3]);
          }
          fenceProxy();
          epiSync();
          if (T0) {
            tmaStore3(&p.mapOut, sm + L::OUT + (uint32_t)slot * 8192u, 128 * g + 32 * c4, row0, 0);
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

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "tc5glu: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

template <class Fn>
inline bool setSmem(Fn kern, uint32_t bytes) {
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

template <int C>
inline bool launchUpT(const Up2Params& p, int sms, cudaStream_t stream) {
  const unsigned clusters = (unsigned)std::min((p.rows + 255) >> 8, sms / 2);
  if (!clusters) return false;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(clusters * 2u, 1u, 1u);
  cfg.blockDim = dim3(UP2_NTHR, 1u, 1u);
  cfg.dynamicSmemBytes = Up2Lay<C>::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = la;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, tc5GluUpAct2CtaK<C>, p), "tc5GluUpAct2CtaK");
  return true;
}

}  // namespace

bool ready() {
  static thread_local int on = -1;
  if (on < 0) {
    on = 0;
    cudaStreamCaptureMode prevMode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prevMode) == cudaSuccess);
    int dev = 0, maj = 0, min = 0, sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        maj == 10 && min == 0 && sms >= 2) {
      cudaFuncAttributes a{};
      if (cudaFuncGetAttributes(&a, tc5gluProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) {
        bool ok = true;
        ok = ok && setSmem(tc5GluUpAct2CtaK<256>, Up2Lay<256>::BYTES);
        ok = ok && setSmem(tc5GluUpAct2CtaK<320>, Up2Lay<320>::BYTES);
        ok = ok && setSmem(tc5GluUpAct2CtaK<384>, Up2Lay<384>::BYTES);
        ok = ok && setSmem(tc5GluUpAct2CtaK<448>, Up2Lay<448>::BYTES);
        ok = ok && setSmem(tc5GluUpAct2CtaK<512>, Up2Lay<512>::BYTES);
        if (ok) on = 1;
      }
    }
    if (on != 1) (void)cudaGetLastError();
    if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&prevMode);
  }
  return on == 1;
}

void packW1UpLaunch(const half* w1, half* out, int C, int I, cudaStream_t stream) {
  if (!w1 || !out || C <= 0 || I < 128 || (I & 127) != 0) return;
  const size_t tot = (size_t)2 * (size_t)I * (size_t)C;
  const unsigned blocks = (unsigned)((tot + 255u) / 256u);
  if (!blocks) return;
  packW1UpK<<<blocks, 256, 0, stream>>>(w1, out, C, I);
  ck(cudaGetLastError(), "packW1UpK");
}

bool upLaunch(int C, const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapOut,
              const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream) {
  if (!supportedC(C) || !lnScale || !lnOffset || rows <= 0 || rows > INT_MAX - 256 || I < 128 || (I & 127) != 0 || sms < 2)
    return false;
  Up2Params p{mapX, mapW1, mapOut, lnScale, lnOffset, rows, I};
  switch (C) {
    case 256: return launchUpT<256>(p, sms, stream);
    case 320: return launchUpT<320>(p, sms, stream);
    case 384: return launchUpT<384>(p, sms, stream);
    case 448: return launchUpT<448>(p, sms, stream);
    case 512: return launchUpT<512>(p, sms, stream);
    default: return false;
  }
}

}  // namespace tc5glu
#endif  // LF_TC5_GLU_WIDE

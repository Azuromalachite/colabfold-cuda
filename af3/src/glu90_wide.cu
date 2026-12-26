// Separate translation unit for single-pass fused 16-bit wide-pair SwiGLU (BM=128, 2 compute WGs + 1 producer WG,
// HACC on W1 & W2, wgWait1() pipelined, CL=1, ZERO FP8 ops). Supports C in {256, 320, 384, 448}.
#include "glu90_wide.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#ifndef LF_GLU90W_PIPE
#define LF_GLU90W_PIPE 1
#endif

namespace glu90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_GLU90W 1
#else
#define LF_GLU90W 0
#endif

#define G90W_DEVI __device__ __forceinline__

struct FusedWideR3Params {
  CUtensorMap tm_w1, tm_w2;
  const __nv_bfloat16* x;
  __nv_bfloat16* dst;
  const float* gamma;
  const float* beta;
  float hsc, inv2;
  long long rows;
  int nt;
};

__global__ void packW1FusedR3F16K(const half* __restrict__ W1, half* __restrict__ out, int C, int I) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)2 * I * C;
  if (idx >= total) return;
  const int r = (int)(idx / C), k = (int)(idx % C);
  const int it = r / 128, sub = r % 128;
  const int col = (sub < 64) ? (it * 64 + sub) : (I + it * 64 + (sub - 64));
  out[idx] = W1[(size_t)k * 2 * I + col];
}

__global__ void packW2FusedR3F16K(const half* __restrict__ W2, half* __restrict__ out, int I, int C) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)C * I;
  if (idx >= total) return;
  const int c = (int)(idx / I), k = (int)(idx % I);
  out[idx] = W2[(size_t)k * C + c];
}

#if LF_GLU90W
G90W_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
G90W_DEVI void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(c) : "memory");
}
G90W_DEVI void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su32(b)) : "memory");
}
G90W_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su32(b)), "r"(bytes) : "memory");
}
G90W_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n L_mw_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra L_mw_%=;\n}\n"
               :: "r"(su32(b)), "r"(phase) : "memory");
}
G90W_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, 0}], [%2];\n"
               :: "r"(su32(dst)), "l"(m), "r"(su32(bar)), "r"(c0), "r"(c1) : "memory");
}
G90W_DEVI void tma3Mcast(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, 0}], [%2], %5;\n"
               :: "r"(su32(dst)), "l"(m), "r"(su32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
G90W_DEVI void mbar_arrive_remote(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(su32(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}
G90W_DEVI uint4 transpose4x4(uint4 v, int q) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.x : v.y, 1);
  const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.z : v.w, 1);
  const uint32_t p0 = (q & 1) ? s01 : v.x, p1 = (q & 1) ? v.y : s01;
  const uint32_t q0 = (q & 1) ? s23 : v.z, q1 = (q & 1) ? v.w : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p0 : q0, 2);
  const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p1 : q1, 2);
  return (q & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
}
G90W_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
G90W_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
G90W_DEVI uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
G90W_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
G90W_DEVI uint32_t addH2ToBf16(uint32_t px, uint32_t ax, float sc) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ax));
  return pack_bf16(fmaf(a.x, sc, bflo(px)), fmaf(a.y, sc, bfhi(px)));
}
G90W_DEVI uint32_t r3SiluMulH2Sc(uint32_t a, uint32_t b, uint32_t scH2) {
  uint32_t h, t, r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(a), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(0x38003800u));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(t));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(b));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(scH2));
  return r;
}
G90W_DEVI uint64_t r3Desc128(uint32_t a) { return ((uint64_t)(a >> 4) & 0x3ffffULL) | (64ULL << 32) | (1ULL << 62); }
G90W_DEVI uint32_t r3Swz128(uint32_t r, uint32_t cb) { return r * 128u + (cb ^ ((r & 7u) << 4)); }
G90W_DEVI void r3WgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
G90W_DEVI void r3WgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
G90W_DEVI void r3WgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
G90W_DEVI void r3WgWait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
G90W_DEVI void r3WgWait2()  { asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); }
template <int N> G90W_DEVI void r3FenceU(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

template <int OA, int OB, int SD>
G90W_DEVI void mma128s16h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\nmov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int OA, int OB, int SD>
G90W_DEVI void mma160s16h(uint32_t (&d)[40], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %40, %44;\nadd.u32 lb, %42, %45;\nmov.b64 da, {la, %41};\nmov.b64 db, {lb, %43};\n"
    "wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
}
template <int OA, int OB, int SD>
G90W_DEVI void mma192s16h(uint32_t (&d)[48], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %48, %52;\nadd.u32 lb, %50, %53;\nmov.b64 da, {la, %49};\nmov.b64 db, {lb, %51};\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
}
template <int OA, int OB, int SD>
G90W_DEVI void mma224s16h(uint32_t (&d)[56], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %56, %60;\nadd.u32 lb, %58, %61;\nmov.b64 da, {la, %57};\nmov.b64 db, {lb, %59};\n"
    "wgmma.mma_async.sync.aligned.m64n224k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),"+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
}
#endif

template <int C>
struct Wide16Cfg {
  static constexpr int KC = C / 64, BI = 64, HW = C / 2, ACC_R = HW / 4;
  static constexpr int W1_NST = (C >= 448) ? 2 : 3;
  static constexpr int H_SLOTS = (C >= 448) ? 1 : 2;
  static constexpr int SX_WG = 64 * C * 2;
  static constexpr int W1_STG = 128 * 64 * 2;
  static constexpr int H_SL = 128 * 64 * 2;
  static constexpr int W2_STG = HW * 64 * 2;
  static constexpr size_t SMEM = (size_t)(2 * SX_WG + W1_NST * W1_STG + H_SLOTS * H_SL + 2 * W2_STG + 256);
};

template <int C, bool CL2 = false>
__global__ void __launch_bounds__(384, 1) glu90FusedWide16R3K(const __grid_constant__ FusedWideR3Params p) {
#if LF_GLU90W
  using G = Wide16Cfg<C>;
  constexpr int KC = G::KC, BI = G::BI, HW = G::HW, ACC_R = G::ACC_R;
  constexpr int W1_NST = G::W1_NST, H_SLOTS = G::H_SLOTS;
  constexpr int SX_WG = G::SX_WG, W1_STG = G::W1_STG, H_SL = G::H_SL, W2_STG = G::W2_STG;
  constexpr bool PIPE = (LF_GLU90W_PIPE != 0) && (H_SLOTS == 2);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem;
  uint8_t* sW1 = sX  + 2 * SX_WG;
  uint8_t* sH  = sW1 + W1_NST * W1_STG;
  uint8_t* sW2 = sH  + H_SLOTS * H_SL;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW2 + 2 * W2_STG);
  uint64_t *w1F = bars, *w1E = bars + W1_NST, *w2F = bars + 2 * W1_NST, *w2E = bars + 2 * W1_NST + 2;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  if (tid == 0) {
    for (int s = 0; s < W1_NST; ++s) { mbar_init(w1F + s, 1); mbar_init(w1E + s, CL2 ? 4 : 2); }
    for (int s = 0; s < 2; ++s)      { mbar_init(w2F + s, 1); mbar_init(w2E + s, CL2 ? 4 : 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  const int NI = p.nt;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int w1s = 0, w2s = 0; uint32_t w1p = 0, w2p = 0;
      auto loadW1 = [&](int it) {
        for (int kc = 0; kc < KC; ++kc) {
          if (w1p) mbar_wait(w1E + w1s, (w1p - 1u) & 1u);
          mbar_expect(w1F + w1s, W1_STG);
          if constexpr (CL2) {
            if (rank == 0u) tma3Mcast(sW1 + w1s * W1_STG, &p.tm_w1, w1F + w1s, kc * 64, it * 128, 3u);
          } else {
            tma3(sW1 + w1s * W1_STG, &p.tm_w1, w1F + w1s, kc * 64, it * 128);
          }
          if (++w1s == W1_NST) { w1s = 0; ++w1p; }
        }
      };
      auto loadW2 = [&](int it) {
        for (int h = 0; h < 2; ++h) {
          if (w2p) mbar_wait(w2E + w2s, (w2p - 1u) & 1u);
          mbar_expect(w2F + w2s, W2_STG);
          if constexpr (CL2) {
            if (rank == 0u) tma3Mcast(sW2 + w2s * W2_STG, &p.tm_w2, w2F + w2s, it * BI, h * HW, 3u);
          } else {
            tma3(sW2 + w2s * W2_STG, &p.tm_w2, w2F + w2s, it * BI, h * HW);
          }
          if (++w2s == 2) { w2s = 0; ++w2p; }
        }
      };
      if constexpr (PIPE) {
        if (NI > 0) {
          loadW1(0);
          for (int it = 1; it < NI; ++it) {
            loadW1(it);
            loadW2(it - 1);
          }
          loadW2(NI - 1);
        }
      } else {
        for (int it = 0; it < NI; ++it) {
          loadW1(it);
          loadW2(it);
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const uint32_t smU = su32(smem);
  constexpr uint32_t O_SX  = 0u;
  constexpr uint32_t O_SW1 = 2u * SX_WG;
  constexpr uint32_t O_SH  = O_SW1 + (uint32_t)(W1_NST * W1_STG);
  constexpr uint32_t O_SW2 = O_SH + (uint32_t)(H_SLOTS * H_SL);
  constexpr uint32_t O_BAR = O_SW2 + 2u * W2_STG;
  auto arriveE = [&](uint32_t barU) {
    if ((tid & 127) == 0) {
      asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(barU) : "memory");
      if constexpr (CL2) {
        uint32_t raddr;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(barU), "r"(peer));
        asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
      }
    }
  };
  auto waitBarU = [](uint32_t barU, uint32_t phase) {
    asm volatile("{\n .reg .pred p;\n L_mw_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra L_mw_%=;\n}\n"
                 :: "r"(barU), "r"(phase) : "memory");
  };
  {
    const long long rowBase = (long long)blockIdx.x * 128 + wg * 64;
    const int r = warp * 16 + (lane >> 1), halfLane = lane & 1;
    const long long gr = (rowBase + r < p.rows) ? (rowBase + r) : (p.rows - 1);
    const uint32_t* pr = reinterpret_cast<const uint32_t*>(p.x) + gr * (C / 2);
    float sum = 0.f, sq = 0.f;
#pragma unroll
    for (int i = halfLane * 4; i < C / 2; i += 8) {
      uint4 v = *reinterpret_cast<const uint4*>(pr + i);
      float x0 = bflo(v.x), x1 = bfhi(v.x), x2 = bflo(v.y), x3 = bfhi(v.y);
      float x4 = bflo(v.z), x5 = bfhi(v.z), x6 = bflo(v.w), x7 = bfhi(v.w);
      sum += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      sq  += x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7;
    }
    sum += __shfl_xor_sync(~0u, sum, 1); sq += __shfl_xor_sync(~0u, sq, 1);
    const float mean = sum * (1.f / C), inv = rsqrtf(fmaxf(sq * (1.f / C) - mean * mean, 0.f) + 1e-5f);
    const float nmr = -mean * inv;
#pragma unroll 1
    for (int kc = 0; kc < KC; ++kc) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = kc * 64 + j * 16 + halfLane * 8;
        uint4 v = *reinterpret_cast<const uint4*>(pr + (col >> 1));
        float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + col));
        float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + col + 4));
        float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + col));
        float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + col + 4));
        uint32_t h0 = pack_h2(fmaf(fmaf(bflo(v.x), inv, nmr), g0.x, b0.x), fmaf(fmaf(bfhi(v.x), inv, nmr), g0.y, b0.y));
        uint32_t h1 = pack_h2(fmaf(fmaf(bflo(v.y), inv, nmr), g0.z, b0.z), fmaf(fmaf(bfhi(v.y), inv, nmr), g0.w, b0.w));
        uint32_t h2 = pack_h2(fmaf(fmaf(bflo(v.z), inv, nmr), g1.x, b1.x), fmaf(fmaf(bfhi(v.z), inv, nmr), g1.y, b1.y));
        uint32_t h3 = pack_h2(fmaf(fmaf(bflo(v.w), inv, nmr), g1.z, b1.z), fmaf(fmaf(bfhi(v.w), inv, nmr), g1.w, b1.w));
        *reinterpret_cast<uint4*>(sX + wg * SX_WG + kc * 8192 + r3Swz128(r, (j * 16 + halfLane * 8) * 2)) = make_uint4(h0, h1, h2, h3);
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\nbarrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  uint32_t acc0[ACC_R], acc1[ACC_R];
#pragma unroll
  for (int i = 0; i < ACC_R; ++i) { acc0[i] = 0u; acc1[i] = 0u; }
  const uint32_t scH2 = pack_h2(p.hsc, p.hsc);
  int w1s = 0, w2s = 0; uint32_t w1p = 0, w2p = 0;
  auto mmaW2 = [&](uint32_t (&acc)[ACC_R], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    r3WgFence();
    if constexpr (HW == 224) {
      mma224s16h<0, 0, 1>(acc, alo, ahi, blo, bhi);
      mma224s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
      mma224s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
      mma224s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
    } else if constexpr (HW == 192) {
      mma192s16h<0, 0, 1>(acc, alo, ahi, blo, bhi);
      mma192s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
      mma192s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
      mma192s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
    } else if constexpr (HW == 160) {
      mma160s16h<0, 0, 1>(acc, alo, ahi, blo, bhi);
      mma160s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
      mma160s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
      mma160s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
    } else {
      mma128s16h<0, 0, 1>(acc, alo, ahi, blo, bhi);
      mma128s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
      mma128s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
      mma128s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
    }
  };
  auto storeAct = [&](int it, uint32_t (&d1)[32]) {
    r3FenceU(d1);
    const int hsl = (H_SLOTS == 1) ? 0 : (it & 1);
    const uint32_t hsU = smU + O_SH + (uint32_t)(hsl * H_SL + wg * 8192);
    const int gg = lane >> 2, qq = lane & 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t v0 = r3SiluMulH2Sc(d1[2 * j + 0], d1[16 + 2 * j + 0], scH2);
      uint32_t v1 = r3SiluMulH2Sc(d1[2 * j + 1], d1[16 + 2 * j + 1], scH2);
      const uint32_t o0 = hsU + r3Swz128(warp * 16 + gg,     (j * 8 + qq * 2) * 2);
      const uint32_t o1 = hsU + r3Swz128(warp * 16 + gg + 8, (j * 8 + qq * 2) * 2);
      asm volatile("st.shared.u32 [%0], %1;\n st.shared.u32 [%2], %3;\n" :: "r"(o0), "r"(v0), "r"(o1), "r"(v1) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\nbarrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  };
  const uint32_t w1FU = smU + O_BAR;
  const uint32_t w1EU = w1FU + (uint32_t)(W1_NST * 8);
  const uint32_t w2FU = w1EU + (uint32_t)(W1_NST * 8);
  const uint32_t w2EU = w2FU + 16u;
  r3FenceU(acc0); r3FenceU(acc1);
  if constexpr (PIPE) {
    // Zero-bubble W1/W2/Act pipeline: issue W2(it-1) before draining W1(it) so Act(it) SFU + bar.sync
    // executes completely hidden behind W2(it-1)'s two m64n{160,192}k16 wgmma groups.
    {
      uint32_t d1[32];
      {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 0>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
      }
      int prevS = w1s;
      if (++w1s == W1_NST) { w1s = 0; ++w1p; }
#pragma unroll 1
      for (int kc = 1; kc < KC; ++kc) {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG + kc * 8192));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
        r3WgWait1();
        arriveE(w1EU + (uint32_t)(prevS * 8));
        prevS = w1s;
        if (++w1s == W1_NST) { w1s = 0; ++w1p; }
      }
      r3WgWait0();
      arriveE(w1EU + (uint32_t)(prevS * 8));
      storeAct(0, d1);
    }
    int pW2s0 = -1, pW2s1 = -1;
#pragma unroll 1
    for (int it = 1; it < NI; ++it) {
      uint32_t d1[32];
      {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 0>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
        if (pW2s0 >= 0) { r3WgWait1(); arriveE(w2EU + (uint32_t)(pW2s0 * 8)); arriveE(w2EU + (uint32_t)(pW2s1 * 8)); }
      }
      int prevS = w1s;
      if (++w1s == W1_NST) { w1s = 0; ++w1p; }
#pragma unroll 1
      for (int kc = 1; kc < KC; ++kc) {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG + kc * 8192));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
        r3WgWait1();
        arriveE(w1EU + (uint32_t)(prevS * 8));
        prevS = w1s;
        if (++w1s == W1_NST) { w1s = 0; ++w1p; }
      }
      const int phsl = (it - 1) & 1;
      uint64_t daH = r3Desc128(smU + O_SH + (uint32_t)(phsl * H_SL + wg * 8192));
      uint32_t aloH = (uint32_t)daH, ahiH = (uint32_t)(daH >> 32);
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db0 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc0, aloH, ahiH, (uint32_t)db0, (uint32_t)(db0 >> 32));
      r3WgCommit();
      pW2s0 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db1 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc1, aloH, ahiH, (uint32_t)db1, (uint32_t)(db1 >> 32));
      r3WgCommit();
      pW2s1 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      r3WgWait2();
      arriveE(w1EU + (uint32_t)(prevS * 8));
      storeAct(it, d1);
    }
    if (pW2s0 >= 0) { r3WgWait0(); arriveE(w2EU + (uint32_t)(pW2s0 * 8)); arriveE(w2EU + (uint32_t)(pW2s1 * 8)); }
    {
      const int phsl = (NI - 1) & 1;
      uint64_t da = r3Desc128(smU + O_SH + (uint32_t)(phsl * H_SL + wg * 8192));
      uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db0 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc0, alo, ahi, (uint32_t)db0, (uint32_t)(db0 >> 32));
      r3WgCommit();
      int s0 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db1 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc1, alo, ahi, (uint32_t)db1, (uint32_t)(db1 >> 32));
      r3WgCommit();
      r3WgWait1();
      arriveE(w2EU + (uint32_t)(s0 * 8));
      r3WgWait0();
      arriveE(w2EU + (uint32_t)(w2s * 8));
    }
  } else {
    auto runW1AndAct = [&](int it, int prevW2s) {
      uint32_t d1[32];
      {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 0>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
        if (prevW2s >= 0) { r3WgWait1(); arriveE(w2EU + (uint32_t)(prevW2s * 8)); }
      }
      int prevS = w1s;
      if (++w1s == W1_NST) { w1s = 0; ++w1p; }
#pragma unroll 1
      for (int kc = 1; kc < KC; ++kc) {
        waitBarU(w1FU + (uint32_t)(w1s * 8), w1p & 1u);
        uint64_t da = r3Desc128(smU + O_SX + (uint32_t)(wg * SX_WG + kc * 8192));
        uint64_t db = r3Desc128(smU + O_SW1 + (uint32_t)(w1s * W1_STG));
        uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
        r3WgFence();
        mma128s16h<0, 0, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<32, 32, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<64, 64, 1>(d1, alo, ahi, blo, bhi);
        mma128s16h<96, 96, 1>(d1, alo, ahi, blo, bhi);
        r3WgCommit();
        r3WgWait1();
        arriveE(w1EU + (uint32_t)(prevS * 8));
        prevS = w1s;
        if (++w1s == W1_NST) { w1s = 0; ++w1p; }
      }
      r3WgWait0();
      arriveE(w1EU + (uint32_t)(prevS * 8));
      storeAct(it, d1);
    };
    runW1AndAct(0, -1);
    for (int it = 1; it < NI; ++it) {
      const int phsl = (H_SLOTS == 1) ? 0 : ((it - 1) & 1);
      uint64_t da = r3Desc128(smU + O_SH + (uint32_t)(phsl * H_SL + wg * 8192));
      uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db0 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc0, alo, ahi, (uint32_t)db0, (uint32_t)(db0 >> 32));
      r3WgCommit();
      int s0 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db1 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc1, alo, ahi, (uint32_t)db1, (uint32_t)(db1 >> 32));
      r3WgCommit();
      r3WgWait1();
      arriveE(w2EU + (uint32_t)(s0 * 8));
      int s1 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      runW1AndAct(it, s1);
    }
    {
      const int phsl = (H_SLOTS == 1) ? 0 : ((NI - 1) & 1);
      uint64_t da = r3Desc128(smU + O_SH + (uint32_t)(phsl * H_SL + wg * 8192));
      uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db0 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc0, alo, ahi, (uint32_t)db0, (uint32_t)(db0 >> 32));
      r3WgCommit();
      int s0 = w2s; if (++w2s == 2) { w2s = 0; ++w2p; }
      waitBarU(w2FU + (uint32_t)(w2s * 8), w2p & 1u);
      uint64_t db1 = r3Desc128(smU + O_SW2 + (uint32_t)(w2s * W2_STG));
      mmaW2(acc1, alo, ahi, (uint32_t)db1, (uint32_t)(db1 >> 32));
      r3WgCommit();
      r3WgWait1();
      arriveE(w2EU + (uint32_t)(s0 * 8));
      r3WgWait0();
      arriveE(w2EU + (uint32_t)(w2s * 8));
    }
  }
  r3FenceU(acc0); r3FenceU(acc1);
  const int g = lane >> 2, q = lane & 3;
  const long long rowBase = (long long)blockIdx.x * 128 + wg * 64;
  const long long r0 = rowBase + warp * 16 + g, r1 = r0 + 8;
  const float inv = p.inv2;
  if constexpr (LF_GLU90W_PIPE) {
    // Coalesced 16-byte (uint4) RMW epilogue via 4x4 lane transpose (bit-exact with scalar 32-bit RMW).
    constexpr int NG = HW / 32;
    const bool v0 = (r0 < p.rows), v1 = (r1 < p.rows);
    uint4* p0a = v0 ? (reinterpret_cast<uint4*>(p.dst + r0 * C) + q) : nullptr;
    uint4* p0b = v0 ? (reinterpret_cast<uint4*>(p.dst + r0 * C + HW) + q) : nullptr;
    uint4* p1a = v1 ? (reinterpret_cast<uint4*>(p.dst + r1 * C) + q) : nullptr;
    uint4* p1b = v1 ? (reinterpret_cast<uint4*>(p.dst + r1 * C + HW) + q) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const uint4 d0a = v0 ? p0a[gg * 4] : z4;
      const uint4 d0b = v0 ? p0b[gg * 4] : z4;
      const uint4 d1a = v1 ? p1a[gg * 4] : z4;
      const uint4 d1b = v1 ? p1b[gg * 4] : z4;
      uint4 pa = transpose4x4(d0a, q);
      pa.x = addH2ToBf16(pa.x, acc0[b + 0], inv);
      pa.y = addH2ToBf16(pa.y, acc0[b + 2], inv);
      pa.z = addH2ToBf16(pa.z, acc0[b + 4], inv);
      pa.w = addH2ToBf16(pa.w, acc0[b + 6], inv);
      const uint4 oa = transpose4x4(pa, q);
      if (v0) p0a[gg * 4] = oa;
      uint4 pb = transpose4x4(d0b, q);
      pb.x = addH2ToBf16(pb.x, acc1[b + 0], inv);
      pb.y = addH2ToBf16(pb.y, acc1[b + 2], inv);
      pb.z = addH2ToBf16(pb.z, acc1[b + 4], inv);
      pb.w = addH2ToBf16(pb.w, acc1[b + 6], inv);
      const uint4 ob = transpose4x4(pb, q);
      if (v0) p0b[gg * 4] = ob;
      uint4 qa = transpose4x4(d1a, q);
      qa.x = addH2ToBf16(qa.x, acc0[b + 1], inv);
      qa.y = addH2ToBf16(qa.y, acc0[b + 3], inv);
      qa.z = addH2ToBf16(qa.z, acc0[b + 5], inv);
      qa.w = addH2ToBf16(qa.w, acc0[b + 7], inv);
      const uint4 o1a = transpose4x4(qa, q);
      if (v1) p1a[gg * 4] = o1a;
      uint4 qb = transpose4x4(d1b, q);
      qb.x = addH2ToBf16(qb.x, acc1[b + 1], inv);
      qb.y = addH2ToBf16(qb.y, acc1[b + 3], inv);
      qb.z = addH2ToBf16(qb.z, acc1[b + 5], inv);
      qb.w = addH2ToBf16(qb.w, acc1[b + 7], inv);
      const uint4 o1b = transpose4x4(qb, q);
      if (v1) p1b[gg * 4] = o1b;
    }
  } else {
    if (r0 < p.rows) {
      uint32_t* o0 = reinterpret_cast<uint32_t*>(p.dst) + r0 * (C / 2);
#pragma unroll
      for (int j = 0; j < HW / 8; ++j) {
        int c = j * 4 + q;
        o0[c] = addH2ToBf16(o0[c], acc0[2 * j], inv);
        o0[HW / 2 + c] = addH2ToBf16(o0[HW / 2 + c], acc1[2 * j], inv);
      }
    }
    if (r1 < p.rows) {
      uint32_t* o1 = reinterpret_cast<uint32_t*>(p.dst) + r1 * (C / 2);
#pragma unroll
      for (int j = 0; j < HW / 8; ++j) {
        int c = j * 4 + q;
        o1[c] = addH2ToBf16(o1[c], acc0[2 * j + 1], inv);
        o1[HW / 2 + c] = addH2ToBf16(o1[HW / 2 + c], acc1[2 * j + 1], inv);
      }
    }
  }
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  }
#endif
}

template <int C>
static void launchOne(const FusedWideR3Params& p, cudaStream_t stream) {
  constexpr size_t SMEM = Wide16Cfg<C>::SMEM;
  static_assert(SMEM <= 232448, "glu90FusedWide16R3K smem");
  const unsigned nb = (unsigned)((p.rows + 127) / 128);
  if constexpr (LF_GLU90W_PIPE) {
    static const bool clOk = [] {
      int dev = 0, cl = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
      return cl != 0;
    }();
    if (clOk && nb >= 2) {
      static thread_local bool readyCl = false;
      if (!readyCl) {
        cudaError_t e = cudaFuncSetAttribute((glu90FusedWide16R3K<C, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        if (e != cudaSuccess) { fprintf(stderr, "glu90FusedWide16R3K<%d,CL2> smem %zu failed: %s\n", C, SMEM, cudaGetErrorString(e)); exit(1); }
        readyCl = true;
      }
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3((nb + 1u) & ~1u);
      cfg.blockDim = dim3(384);
      cfg.dynamicSmemBytes = SMEM;
      cfg.stream = stream;
      cudaLaunchAttribute attr[1]{};
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
      cfg.attrs = attr; cfg.numAttrs = 1;
      cudaError_t e = cudaLaunchKernelEx(&cfg, (glu90FusedWide16R3K<C, true>), p);
      if (e != cudaSuccess) { fprintf(stderr, "glu90FusedWide16R3K<%d,CL2> launch failed: %s\n", C, cudaGetErrorString(e)); exit(1); }
      return;
    }
  }
  static thread_local bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute((glu90FusedWide16R3K<C, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
    if (e != cudaSuccess) { fprintf(stderr, "glu90FusedWide16R3K<%d> smem %zu failed: %s\n", C, SMEM, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
  glu90FusedWide16R3K<C, false><<<nb, 384, SMEM, stream>>>(p);
}

void launchPackFusedR3F16(const half* W1, half* outW1, const half* W2, half* outW2,
                          int C, int I, cudaStream_t stream) {
  const size_t e1 = (size_t)2 * I * C, e2 = (size_t)I * C;
  packW1FusedR3F16K<<<(unsigned)((e1 + 255) / 256), 256, 0, stream>>>(W1, outW1, C, I);
  packW2FusedR3F16K<<<(unsigned)((e2 + 255) / 256), 256, 0, stream>>>(W2, outW2, I, C);
}

void launchFusedWide16R3TU(int C, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const __nv_bfloat16* x, __nv_bfloat16* dst,
                           const float* gamma, const float* beta,
                           float hsc, float inv2, long long rows, int nt,
                           cudaStream_t stream) {
  FusedWideR3Params p{ tm_w1, tm_w2, x, dst, gamma, beta, hsc, inv2, rows, nt };
  if (C == 448)      launchOne<448>(p, stream);
  else if (C == 384) launchOne<384>(p, stream);
  else if (C == 320) launchOne<320>(p, stream);
  else               launchOne<256>(p, stream);
}
}  // namespace glu90

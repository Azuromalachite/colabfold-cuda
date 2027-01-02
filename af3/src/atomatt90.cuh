// atomatt90.cuh - Hopper two-head RS-mode WGMMA atom attention (D=32, KEYS=128, QUERIES=32, HEADS=4).
// One 128-thread WG per adjacent head pair (h0, h0+1), 4 CTAs/SM, 32 KiB SMEM (16 KiB sK SW128 + 16 KiB sV SW128):
//   - Pre-PDL hoist: consecBase, qBias, and all 16 MMA-packed FP16 pairLogitsH uint2 loads (d[64]) issued before PDL_WAIT().
//   - Interior consecutive 128-key subsets (kBase >= 0): 2x 3D TMA (K and V sharing one SW128 L2_128B tensor map).
//   - Boundary / non-consecutive subsets (kBase < 0): inline 128-thread cp.async.cg.16 directly into identical SW128 sK & sV.
//   - Q loaded directly into registers (RS-mode 4x m64n128k16 QK^T, zero sQ SMEM, zero fence.proxy.async).
//   - Single-pass softmax over all 128 keys with ex2.approx.f16x2, followed by dense 8x m64n64k16 PV (no wgmma.sp clock droop!).
//   - Reuses dead sK for overlapped cp.async gate staging and coalesced STG.128 (uint4) output writes.
#pragma once
#include "h90_api.h"
#include "kshard.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include "atomatt90_store.cuh"

namespace atomatt90 {

struct Params {
  CUtensorMap mk;
  const half* qg;
  const float* qBias;
  const half* kvAtomAll;
  const int* q2kIdx;
  const float* q2kMask;
  const int* consecBase;
  const half* pairLogitsH;
  half* out;
  size_t q1;
  int subsets, heads;
  float scale, outScale;
};
// The job's key table as one window rule (atomKeyWindows, atom.cuh): subset ss reads the 128 atom rows from
// min(max(32 ss + kBase, kLo), kHi); rows = the live rows, where the tensor map ends, so the copy engine zero-fills the others.
struct Windows { bool ok = false; int kBase = 0, kLo = 0, kHi = 0, rows = 0; };
struct WinParams {
  CUtensorMap mKv;                  // [256][live rows][samples] f16, box {64, 128, 1}
  const half* qg; const float* qBias; const half* plH; half* out; unsigned* ovf;
  int subsets, kBase, kLo, kHi; float scale, outScale;
};

#if defined(LF_ATOM90_TU)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_ATOMATT90_SM90 1
#else
#define LF_ATOMATT90_SM90 0
#endif

#if LF_ATOMATT90_SM90
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  uint32_t r;
  memcpy(&r, &h, 4);
  return r;
}
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&d)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mma_qk_rs_m64n128k16(float (&d)[64], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}
template <int SD>
__device__ __forceinline__ void mma_pv_dense_m64n64k16(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
    "{%32,%33,%34,%35}, %36, %37, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db), "n"(SD));
}
__device__ __forceinline__ void mma_qk_rs_m64n128k16_h16(uint32_t (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
    : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(db));
}
template <int SD>
__device__ __forceinline__ void mma_pv_dense_m64n64k16_h16(uint32_t (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1, 1;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "l"(db));
  }
}
#endif

template <int ORD>
__global__ void __launch_bounds__(128, 4)
atomAtt2HDenseRsK(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if LF_ATOMATT90_SM90
  __shared__ __align__(1024) uint8_t sm[16384 + 16384 + 64];
  uint8_t* sK = sm;
  uint8_t* sV = sm + 16384;
  uint64_t* barK = reinterpret_cast<uint64_t*>(sV + 16384);
  uint64_t* barV = barK + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int hp = (ORD == 0) ? (int)blockIdx.x : (int)blockIdx.z;
  const int h0 = hp * 2;
  const int hSide = warp >> 1;
  const int myH = h0 + hSide;
  const int wInH = warp & 1;
  const unsigned sample = (ORD == 0) ? (unsigned)blockIdx.y : (unsigned)blockIdx.x;
  const unsigned ssRaw  = (ORD == 0) ? (unsigned)blockIdx.z : (unsigned)blockIdx.y;
  const unsigned ss = (ORD == 0) ? ((unsigned)(p.subsets - 1) - ssRaw) : ssRaw;

  const int kBase = __ldg(p.consecBase + ss);
  const bool tmaOk = (kBase >= 0) && ((size_t)(kBase + 128) <= p.q1);
  if (tid == 0 && tmaOk) {
    barInit(barK, 1);
    barInit(barV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  float2 qbb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qbb[j] = p.qBias ? __ldca(reinterpret_cast<const float2*>(p.qBias + myH * 32 + tig * 2 + j * 8)) : make_float2(0.f, 0.f);
  }
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.pairLogitsH) + (((size_t)ss * p.heads + myH) * 32 + wInH * 16) * 32 + lane;
  float d[64];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const uint2 b2 = __ldca(pl2 + nt * 32);
    const float2 f0 = __half22float2(toH2(b2.x)), f1 = __half22float2(toH2(b2.y));
    d[4 * nt + 0] = f0.x; d[4 * nt + 1] = f0.y;
    d[4 * nt + 2] = f1.x; d[4 * nt + 3] = f1.y;
  }
  int bIdx = 0;
  bool bLive = false;
  if (!tmaOk) {
    const size_t gk = (size_t)ss * 128 + (size_t)tid;
    const int qi = __ldg(p.q2kIdx + gk);
    const float qm = __ldg(p.q2kMask + gk);
    bLive = (qm != 0.f && qi >= 0 && (size_t)qi < p.q1);
    bIdx = bLive ? qi : 0;
  }
  if (tmaOk) __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int Wd = p.heads * 32, W2 = 2 * Wd;
  if (tmaOk) {
    if (tid == 0) {
      barExpect(barK, 16384);
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(su(sK)), "l"(&p.mk), "r"(su(barK)), "r"(h0 * 32), "r"(kBase), "r"((int)sample) : "memory");
      barExpect(barV, 16384);
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(su(sV)), "l"(&p.mk), "r"(su(barV)), "r"(Wd + h0 * 32), "r"(kBase), "r"((int)sample) : "memory");
    }
  } else {
    const half* rowSrc = p.kvAtomAll + ((size_t)sample * p.q1 + (size_t)bIdx) * (unsigned)W2;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int off = tid * 128 + ((c ^ (tid & 7)) << 4);
      cpAsync16(sK + off, rowSrc + h0 * 32 + c * 8, bLive);
      cpAsync16(sV + off, rowSrc + Wd + h0 * 32 + c * 8, bLive);
    }
    cpCommit();
  }

  const float qs = p.scale * LOG2E;
  const int sIdx = (int)(sample * (unsigned)p.subsets + ss);
  const uint32_t i0 = (uint32_t)sIdx * 32u + (uint32_t)(wInH * 16 + g);
  uint32_t qa[2][4];
  {
    const half* q0 = p.qg + (size_t)i0 * W2 + myH * 32 + tig * 2;
    const half* q1p = q0 + 8 * W2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(q0 + j * 8)));
      const float2 a1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(q1p + j * 8)));
      qa[j >> 1][(j & 1) * 2]     = pack2((a0.x + qbb[j].x) * qs, (a0.y + qbb[j].y) * qs);
      qa[j >> 1][(j & 1) * 2 + 1] = pack2((a1.x + qbb[j].x) * qs, (a1.y + qbb[j].y) * qs);
    }
  }

  if (tmaOk) {
    barWait(barK, 0);
  } else {
    cpWait<0>();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  const uint64_t db0 = desc128(su(sK));
  uint32_t q0a[4], q1a[4], q2a[4], q3a[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0a[i] = hSide ? 0u : qa[0][i];
    q1a[i] = hSide ? 0u : qa[1][i];
    q2a[i] = hSide ? qa[0][i] : 0u;
    q3a[i] = hSide ? qa[1][i] : 0u;
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_qk_rs_m64n128k16(d, q0a, db0);
  mma_qk_rs_m64n128k16(d, q1a, db0 + 2ull);
  mma_qk_rs_m64n128k16(d, q2a, db0 + 4ull);
  mma_qk_rs_m64n128k16(d, q3a, db0 + 6ull);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  half* sg = reinterpret_cast<half*>(sK) + warp * 512;
  {
    half* gw = sg + g * 32 + (tig ^ ((g >> 1) & 3)) * 8;
    const half* gs = p.qg + (size_t)i0 * W2 + Wd + myH * 32 + tig * 8;
    cpAsync16(gw, gs, true);
    cpAsync16(gw + 256, gs + 8 * W2, true);
    cpCommit();
  }

  float m0 = d[0], m1 = d[2];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    m0 = fmaxf(m0, fmaxf(d[4 * j + 0], d[4 * j + 1]));
    m1 = fmaxf(m1, fmaxf(d[4 * j + 2], d[4 * j + 3]));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1));
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));

  auto ex2_h2 = [](uint32_t x) -> uint32_t {
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
    return r;
  };
  uint32_t pa[8][4];
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    pa[t][0] = ex2_h2(pack2(d[8 * t + 0] - m0, d[8 * t + 1] - m0));
    pa[t][1] = ex2_h2(pack2(d[8 * t + 2] - m1, d[8 * t + 3] - m1));
    pa[t][2] = ex2_h2(pack2(d[8 * t + 4] - m0, d[8 * t + 5] - m0));
    pa[t][3] = ex2_h2(pack2(d[8 * t + 6] - m1, d[8 * t + 7] - m1));
    const float2 f0 = __half22float2(__hadd2(toH2(pa[t][0]), toH2(pa[t][2])));
    const float2 f1 = __half22float2(__hadd2(toH2(pa[t][1]), toH2(pa[t][3])));
    l0 += f0.x + f0.y;
    l1 += f1.x + f1.y;
  }
  l0 += __shfl_xor_sync(~0u, l0, 1);
  l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1);
  l1 += __shfl_xor_sync(~0u, l1, 2);

  if (tmaOk) barWait(barV, 0);
  const uint64_t dv0 = desc128(su(sV));
  float o[32];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_pv_dense_m64n64k16<0>(o, pa[0], dv0);
#pragma unroll
  for (int t = 1; t < 8; ++t) {
    mma_pv_dense_m64n64k16<1>(o, pa[t], dv0 + (uint64_t)t * 128ull);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  cpWait<0>();
  __syncwarp();
  uint32_t gg0[4], gg1[4];
  half* gr = sg + (lane & 7) * 32 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8;
  ldsm4(gg0, gr);
  ldsm4(gg1, gr + 256);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const float inv0 = p.outScale / l0, inv1 = p.outScale / l1;
  uint32_t* so = reinterpret_cast<uint32_t*>(sg);
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const float2 ga = __half22float2(toH2(gg0[et])), gb = __half22float2(toH2(gg1[et]));
    const float o0 = hSide ? o[16 + 4 * et + 0] : o[4 * et + 0];
    const float o1 = hSide ? o[16 + 4 * et + 1] : o[4 * et + 1];
    const float o2 = hSide ? o[16 + 4 * et + 2] : o[4 * et + 2];
    const float o3 = hSide ? o[16 + 4 * et + 3] : o[4 * et + 3];
    so[g * 16 + et * 4 + tig]       = pack2(o0 * inv0 * sigmH(ga.x), o1 * inv0 * sigmH(ga.y));
    so[(g + 8) * 16 + et * 4 + tig] = pack2(o2 * inv1 * sigmH(gb.x), o3 * inv1 * sigmH(gb.y));
  }
  __syncwarp();
  const uint4* sr = reinterpret_cast<const uint4*>(sg);
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * Wd + myH * 32 + tig * 8)       = sr[g * 4 + tig];
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8) * Wd + myH * 32 + tig * 8) = sr[(g + 8) * 4 + tig];
#endif
}
#else
;
#endif

// --approx FP16-accum variant (2x Hopper WGMMA TC rate on QK & PV, zero half2<->float2 logit conversions, 5 CTAs/SM).
template <int ORD>
__global__ void __launch_bounds__(128, 5)
atomAtt2HDenseRsHaccK(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if LF_ATOMATT90_SM90
  __shared__ __align__(1024) uint8_t sm[16384 + 16384 + 64];
  uint8_t* sK = sm;
  uint8_t* sV = sm + 16384;
  uint64_t* barK = reinterpret_cast<uint64_t*>(sV + 16384);
  uint64_t* barV = barK + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int hp = (ORD == 0) ? (int)blockIdx.x : (int)blockIdx.z;
  const int h0 = hp * 2;
  const int hSide = warp >> 1;
  const int myH = h0 + hSide;
  const int wInH = warp & 1;
  const unsigned sample = (ORD == 0) ? (unsigned)blockIdx.y : (unsigned)blockIdx.x;
  const unsigned ssRaw  = (ORD == 0) ? (unsigned)blockIdx.z : (unsigned)blockIdx.y;
  const unsigned ss = (ORD == 0) ? ((unsigned)(p.subsets - 1) - ssRaw) : ssRaw;

  const int kBase = __ldg(p.consecBase + ss);
  const bool tmaOk = (kBase >= 0) && ((size_t)(kBase + 128) <= p.q1);
  if (tid == 0 && tmaOk) {
    barInit(barK, 1);
    barInit(barV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  uint32_t qbbH[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 qb = p.qBias ? __ldca(reinterpret_cast<const float2*>(p.qBias + myH * 32 + tig * 2 + j * 8)) : make_float2(0.f, 0.f);
    qbbH[j] = pack2(qb.x, qb.y);
  }
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  auto asU32 = [](__half2 h) -> uint32_t { uint32_t r; memcpy(&r, &h, 4); return r; };
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.pairLogitsH) + (((size_t)ss * p.heads + myH) * 32 + wInH * 16) * 32 + lane;
  uint32_t d[32];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const uint2 b2 = __ldca(pl2 + nt * 32);
    d[2 * nt + 0] = b2.x;
    d[2 * nt + 1] = b2.y;
  }
  int bIdx = 0;
  bool bLive = false;
  if (!tmaOk) {
    const size_t gk = (size_t)ss * 128 + (size_t)tid;
    const int qi = __ldg(p.q2kIdx + gk);
    const float qm = __ldg(p.q2kMask + gk);
    bLive = (qm != 0.f && qi >= 0 && (size_t)qi < p.q1);
    bIdx = bLive ? qi : 0;
  }
  if (tmaOk) __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  {
    const int Wd0 = p.heads * 32, W20 = 2 * Wd0;
    if (tmaOk) {
      if (tid == 0) {
        barExpect(barK, 16384);
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                     :: "r"(su(sK)), "l"(&p.mk), "r"(su(barK)), "r"(h0 * 32), "r"(kBase), "r"((int)sample) : "memory");
        barExpect(barV, 16384);
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                     :: "r"(su(sV)), "l"(&p.mk), "r"(su(barV)), "r"(Wd0 + h0 * 32), "r"(kBase), "r"((int)sample) : "memory");
      }
    } else {
      const half* rowSrc = p.kvAtomAll + ((size_t)sample * p.q1 + (size_t)bIdx) * (unsigned)W20;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int off = tid * 128 + ((c ^ (tid & 7)) << 4);
        cpAsync16(sK + off, rowSrc + h0 * 32 + c * 8, bLive);
        cpAsync16(sV + off, rowSrc + Wd0 + h0 * 32 + c * 8, bLive);
      }
      cpCommit();
    }
  }

  const float qs = p.scale * LOG2E;
  uint32_t qa[2][4];
  {
    const int W20 = p.heads * 64;
    const uint32_t i0q = (uint32_t)(sample * (unsigned)p.subsets + ss) * 32u + (uint32_t)(wInH * 16 + g);
    const half* q0 = p.qg + (size_t)i0q * W20 + myH * 32 + tig * 2;
    const half* q1p = q0 + 8 * W20;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 qb = __half22float2(toH2(qbbH[j]));
      const float2 a0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(q0 + j * 8)));
      const float2 a1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(q1p + j * 8)));
      qa[j >> 1][(j & 1) * 2]     = pack2((a0.x + qb.x) * qs, (a0.y + qb.y) * qs);
      qa[j >> 1][(j & 1) * 2 + 1] = pack2((a1.x + qb.x) * qs, (a1.y + qb.y) * qs);
    }
  }

  if (tmaOk) {
    barWait(barK, 0);
  } else {
    cpWait<0>();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
  }

  const uint64_t db0 = desc128(su(sK));
  uint32_t q0a[4], q1a[4], q2a[4], q3a[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0a[i] = hSide ? 0u : qa[0][i];
    q1a[i] = hSide ? 0u : qa[1][i];
    q2a[i] = hSide ? qa[0][i] : 0u;
    q3a[i] = hSide ? qa[1][i] : 0u;
    asm volatile("" : "+r"(q0a[i]), "+r"(q1a[i]), "+r"(q2a[i]), "+r"(q3a[i]));
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_qk_rs_m64n128k16_h16(d, q0a[0], q0a[1], q0a[2], q0a[3], db0);
  mma_qk_rs_m64n128k16_h16(d, q1a[0], q1a[1], q1a[2], q1a[3], db0 + 2ull);
  mma_qk_rs_m64n128k16_h16(d, q2a[0], q2a[1], q2a[2], q2a[3], db0 + 4ull);
  mma_qk_rs_m64n128k16_h16(d, q3a[0], q3a[1], q3a[2], q3a[3], db0 + 6ull);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const int Wd = p.heads * 32, W2 = 2 * Wd;
  const unsigned smp2 = (ORD == 0) ? (unsigned)blockIdx.y : (unsigned)blockIdx.x;
  const unsigned ss2Raw = (ORD == 0) ? (unsigned)blockIdx.z : (unsigned)blockIdx.y;
  const unsigned ss2 = (ORD == 0) ? ((unsigned)(p.subsets - 1) - ss2Raw) : ss2Raw;
  const uint32_t i0 = (uint32_t)(smp2 * (unsigned)p.subsets + ss2) * 32u + (uint32_t)((warp & 1) * 16 + g);
  const int myH2 = ((ORD == 0) ? (int)blockIdx.x : (int)blockIdx.z) * 2 + (warp >> 1);
  half* sg = reinterpret_cast<half*>(sK) + warp * 512;
  {
    half* gw = sg + g * 32 + (tig ^ ((g >> 1) & 3)) * 8;
    const half* gs = p.qg + (size_t)i0 * W2 + Wd + myH2 * 32 + tig * 8;
    cpAsync16(gw, gs, true);
    cpAsync16(gw + 256, gs + 8 * W2, true);
    cpCommit();
  }

  __half2 m0 = toH2(d[0]), m1 = toH2(d[1]);
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) {
    m0 = __hmax2_nan(m0, toH2(d[2 * nt + 0]));
    m1 = __hmax2_nan(m1, toH2(d[2 * nt + 1]));
  }
  __half2 both = __hmax2_nan(__lows2half2(m0, m1), __highs2half2(m0, m1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
  both = __hmax2_nan(both, __float2half2_rn(-65504.f));
  const __half2 m0h = __low2half2(both), m1h = __high2half2(both);

  auto ex2_h2 = [](uint32_t x) -> uint32_t {
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
    return r;
  };
  __half2 s0 = __float2half2_rn(0.f), s1 = __float2half2_rn(0.f);
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    const uint32_t p0 = ex2_h2(asU32(__hsub2(toH2(d[4 * t + 0]), m0h)));
    const uint32_t p1 = ex2_h2(asU32(__hsub2(toH2(d[4 * t + 1]), m1h)));
    const uint32_t p2 = ex2_h2(asU32(__hsub2(toH2(d[4 * t + 2]), m0h)));
    const uint32_t p3 = ex2_h2(asU32(__hsub2(toH2(d[4 * t + 3]), m1h)));
    d[4 * t + 0] = p0; d[4 * t + 1] = p1; d[4 * t + 2] = p2; d[4 * t + 3] = p3;
    s0 = __hadd2(s0, __hadd2(toH2(p0), toH2(p2)));
    s1 = __hadd2(s1, __hadd2(toH2(p1), toH2(p3)));
  }
  const float2 f0 = __half22float2(s0), f1 = __half22float2(s1);
  float l0 = f0.x + f0.y, l1 = f1.x + f1.y;
  l0 += __shfl_xor_sync(~0u, l0, 1);
  l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1);
  l1 += __shfl_xor_sync(~0u, l1, 2);

  if (tmaOk) barWait(barV, 0);
  const uint64_t dv0 = desc128(su(sV));
  uint32_t o[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_pv_dense_m64n64k16_h16<0>(o, d[0], d[1], d[2], d[3], dv0);
#pragma unroll
  for (int t = 1; t < 4; ++t) {
    mma_pv_dense_m64n64k16_h16<1>(o, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv0 + (uint64_t)t * 128ull);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int t = 4; t < 8; ++t) {
    mma_pv_dense_m64n64k16_h16<1>(o, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv0 + (uint64_t)t * 128ull);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
  cpWait<0>();
  __syncwarp();
  uint32_t gg0[4], gg1[4];
  half* gr = sg + (lane & 7) * 32 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8;
  ldsm4(gg0, gr);
  ldsm4(gg1, gr + 256);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

  const float inv0 = p.outScale / l0, inv1 = p.outScale / l1;
  uint32_t* so = reinterpret_cast<uint32_t*>(sg);
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const float2 ga = __half22float2(toH2(gg0[et])), gb = __half22float2(toH2(gg1[et]));
    const float2 oa = __half22float2(toH2(hSide ? o[8 + 2 * et + 0] : o[2 * et + 0]));
    const float2 ob = __half22float2(toH2(hSide ? o[8 + 2 * et + 1] : o[2 * et + 1]));
    so[g * 16 + et * 4 + tig]       = pack2(oa.x * inv0 * sigmH(ga.x), oa.y * inv0 * sigmH(ga.y));
    so[(g + 8) * 16 + et * 4 + tig] = pack2(ob.x * inv1 * sigmH(gb.x), ob.y * inv1 * sigmH(gb.y));
  }
  __syncwarp();
  const uint4* sr = reinterpret_cast<const uint4*>(sg);
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * Wd + myH2 * 32 + tig * 8)       = sr[g * 4 + tig];
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8) * Wd + myH2 * 32 + tig * 8) = sr[(g + 8) * 4 + tig];
#endif
}
#else
;
#endif
// LF_ATOM_WIN6: the same attention with every product and the softmax in f16 registers alone (80 a thread), six blocks an SM: no
// table is read (the window rule gives the rows), the gates come while P V runs, the output goes out through stmatrix. The pair and
// q biases are loaded in front of the PDL wait. A sum past 65,504 raises the fold's overflow flag, and the fold runs again in f32.
// opus-55-opt-h100's atomAttentionWg90K<true, 6, true, true> (#949 and before), with a null q bias allowed.
__global__ void __launch_bounds__(128, 6) atomAttWin6K(const __grid_constant__ WinParams p)
#if LF_OWN(3)
{
#if LF_ATOMATT90_SM90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = (int)blockIdx.y, ss = p.subsets - 1 - (int)blockIdx.z, hBase = (int)blockIdx.x * 2, h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  const bool topH = wiw < 2;        // warps 0, 1 hold head hBase's 32 query rows, warps 2, 3 the next head's
  uint8_t *sK = smem, *sV = sK + 16384;
  uint64_t *bK = reinterpret_cast<uint64_t*>(smem + 32768), *bV = bK + 1;
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  auto asU32 = [](__half2 v) -> uint32_t { uint32_t r; memcpy(&r, &v, 4); return r; };
  auto sg2 = [](uint32_t u) -> uint32_t {
    uint32_t a, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(a));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
  };
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  uint32_t d[32];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); d[2 * nt] = u.x; d[2 * nt + 1] = u.y; }
  float2 qbb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    qbb[j] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + tig * 2 + j * 8)) : make_float2(0.f, 0.f);
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 16384);
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(su(sK)), "l"(&p.mKv), "r"(su(bK)), "r"(hBase * 32), "r"(ks), "r"(sample) : "memory");
    barExpect(bV, 16384);
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(su(sV)), "l"(&p.mKv), "r"(su(bV)), "r"(128 + hBase * 32), "r"(ks), "r"(sample) : "memory");
  }
  const half* qrow = p.qg + (size_t)i0 * 256 + h * 32 + tig * 2;
  const float qs = p.scale * LOG2E;
  uint32_t a[4][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 qb = qbb[k2 * 2 + j];
      const float2 fa = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + k2 * 16 + j * 8)));
      const float2 fb = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + 8 * 256 + k2 * 16 + j * 8)));
      const uint32_t x = pack2((fa.x + qb.x) * qs, (fa.y + qb.y) * qs), y = pack2((fb.x + qb.x) * qs, (fb.y + qb.y) * qs);
      a[k2][j * 2] = topH ? x : 0u;     a[k2][j * 2 + 1] = topH ? y : 0u;       // (the other head's two k steps are zeros)
      a[k2 + 2][j * 2] = topH ? 0u : x; a[k2 + 2][j * 2 + 1] = topH ? 0u : y;
    }
  }
  barWait(bK, 0);
  const uint64_t dk = desc128(su(sK));
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int k = 0; k < 4; ++k) mma_qk_rs_m64n128k16_h16(d, a[k][0], a[k][1], a[k][2], a[k][3], dk + 2ull * (unsigned)k);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  // (the gates' rows, 512 bytes apart: one fetch a row for the head pair while Q K^T runs)
  if (topH && tig == 0)
    asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n" :: "l"(qrow + 128), "l"(qrow + 8 * 256 + 128));
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
  __half2 x0 = toH2(d[0]), x1 = toH2(d[1]);
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) { x0 = __hmax2_nan(x0, toH2(d[2 * nt])); x1 = __hmax2_nan(x1, toH2(d[2 * nt + 1])); }
  __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
  // (an Inf or NaN among the logits: seen here, before the exponentials can hide it)
  bool bad = ((asU32(both) & 0x7c00u) == 0x7c00u) || ((asU32(both) & 0x7c000000u) == 0x7c000000u);
  const __half2 m0 = __low2half2(both), m1 = __high2half2(both);
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(asU32(__hsub2(toH2(d[4 * t + i]), (i & 1) ? m1 : m0))));
      d[4 * t + i] = r;
    }
    const float2 f0 = __half22float2(__hadd2(toH2(d[4 * t]), toH2(d[4 * t + 2])));
    const float2 f1 = __half22float2(__hadd2(toH2(d[4 * t + 1]), toH2(d[4 * t + 3])));
    l0 += f0.x + f0.y; l1 += f1.x + f1.y;
  }
  barWait(bV, 0);
  const uint64_t dv = desc128(su(sV));
  uint32_t o[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_pv_dense_m64n64k16_h16<0>(o, d[0], d[1], d[2], d[3], dv);
#pragma unroll
  for (int t = 1; t < 8; ++t) mma_pv_dense_m64n64k16_h16<1>(o, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv + (uint64_t)t * 128ull);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  uint32_t ga[4], gb[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 128 + et * 8));
    gb[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 8 * 256 + 128 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));
  uint32_t lo[4], hi[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const uint32_t ux = topH ? o[2 * et] : o[8 + 2 * et], uy = topH ? o[2 * et + 1] : o[8 + 2 * et + 1];
    bad = bad || (ux & 0x7c00u) == 0x7c00u || (ux & 0x7c000000u) == 0x7c000000u || (uy & 0x7c00u) == 0x7c00u || (uy & 0x7c000000u) == 0x7c000000u;
    const float2 fx = __half22float2(toH2(ux)), fy = __half22float2(toH2(uy));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(sg2(ga[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(sg2(gb[et])));
  }
  if (bad) atomicExch(p.ovf, 1u);
  // the warp's 16 rows x 32 columns through the K tile, read by nobody now, into two 16-byte stores a thread
  uint8_t* sOut = sK + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#endif
}
#else
;
#endif
#endif

LF_H90_LAUNCH(void tu_launchAtomAtt2HDense(const half* qg, const float* qBias, const half* kvAtomAll,
                             const int* q2kIdx, const float* q2kMask, const int* consecBase,
                             size_t q1, const half* pairLogitsH, half* out,
                             int subsets, int heads, int ns, float scale, float outScale,
                             int ord, cudaStream_t stream, bool usePdl, bool hacc = false));
LF_H90_LAUNCH(void tu_launchAtomWin6(const half* qg, const float* qBias, const half* kvAtomAll, size_t q1, const half* pairLogitsH, half* out,
                       int subsets, int ns, float scale, float outScale, const Windows& w, unsigned* ovf, cudaStream_t stream, bool usePdl));
#if LF_ATOM_ATT_E8
LF_H90_LAUNCH(void tu_launchAtomE8(const half* qg, const half* kv, size_t q1, const half* pl, half* out,
                     int subsets, int ns, float scale, const Windows& w, const ByteOut& bytes,
                     cudaStream_t stream, bool usePdl));
#endif

}  // namespace atomatt90

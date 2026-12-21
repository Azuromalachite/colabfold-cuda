#pragma once
// Two adjacent heads share K/V transactions. Adapted from WARP's
// one-warpgroup probe, revision 28227ab8 in sokrypton/8e7b7edd89aea846acb3cf5aedef4e3d.
/*
----------------------------------------------------------------------------
"THE BEER-WARE LICENSE" (Revision 42):

Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
retain this notice you can do whatever you want with this stuff. If we meet
some day, and you think this stuff is worth it, you can buy me a beer in
return.
----------------------------------------------------------------------------

*/
namespace atomheads {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* b, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void barWait(uint64_t* b, int ph) {
  uint32_t a = su(b);
  asm volatile("{\n.reg .pred p;\nL_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra L_%=;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void mmaQK128(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
               "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
               "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
               "{%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void mmaPV64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// FP16 accumulation and packed softmax adapted from NEON b935cced.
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
struct WgParams {
  CUtensorMap mKv;   // {256, atomCount, S} box {64, 128, 1} SW128
  const half* qg;
  const float* qBias;
  const int* kStart;
  const float* logits;
  half* out;
  int subsets;
  int q1;
  float scale;
};

template <bool BF>
__global__ void __launch_bounds__(128, 4)
atomPairK(const __grid_constant__ WgParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = blockIdx.x, ss = blockIdx.y, wg = blockIdx.z;
  const int hBase = wg * 2, h = hBase + (wiw >> 1);
  const int qRowInSub = (wiw & 1) * 16 + g;
  const int s = sample * p.subsets + ss;
  const uint32_t i0 = (uint32_t)s * 32u + (uint32_t)qRowInSub;

  uint8_t* sK = smem;
  uint8_t* sV = sK + 16384;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + 32768);
  uint64_t* bK = bars + 0;
  uint64_t* bV = bars + 1;

  const int ks = __ldg(p.kStart + ss * 128);
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  diffpdl::depend();
  if (tid == 0) {
    barExpect(bK, 16384);
    tma3(su(sK), &p.mKv, bK, hBase * 32, ks, sample);
    barExpect(bV, 16384);
    tma3(su(sV), &p.mKv, bV, 128 + hBase * 32, ks, sample);
  }
  const float qs = p.scale * 1.4426950408889634f;
  auto q2 = [&](uint32_t row, int e, float2 qb) -> uint32_t {
    float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(p.qg + (size_t)row * 256 + h * 32 + e)));
    return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
  };
  uint32_t qa[2][4];
#pragma unroll
  for (int ks_i = 0; ks_i < 2; ++ks_i) {
    const int e = ks_i * 16 + tig * 2;
    const float2 qb0 = __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + e));
    const float2 qb1 = __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + e + 8));
    qa[ks_i][0] = q2(i0, e, qb0); qa[ks_i][1] = q2(i0 + 8u, e, qb0);
    qa[ks_i][2] = q2(i0, e + 8, qb1); qa[ks_i][3] = q2(i0 + 8u, e + 8, qb1);
  }
  const size_t base = (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  float sv[64];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const size_t at = base + nt * 32;
    float4 f;
    if constexpr (BF) {
      uint2 u = __ldg(reinterpret_cast<const uint2*>(p.logits) + at);
      float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
      float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
      f = make_float4(a.x, a.y, b.x, b.y);
    } else {
      f = __ldg(reinterpret_cast<const float4*>(p.logits) + at);
    }
    sv[4 * nt] = f.x; sv[4 * nt + 1] = f.y;
    sv[4 * nt + 2] = f.z; sv[4 * nt + 3] = f.w;
  }
  // Make Q block diagonal. Each set of 32 rows sees only its head.
  const bool topH = (wiw < 2);
  uint32_t a0[4] = { topH ? qa[0][0] : 0u, topH ? qa[0][1] : 0u, topH ? qa[0][2] : 0u, topH ? qa[0][3] : 0u };
  uint32_t a1[4] = { topH ? qa[1][0] : 0u, topH ? qa[1][1] : 0u, topH ? qa[1][2] : 0u, topH ? qa[1][3] : 0u };
  uint32_t a2[4] = { topH ? 0u : qa[0][0], topH ? 0u : qa[0][1], topH ? 0u : qa[0][2], topH ? 0u : qa[0][3] };
  uint32_t a3[4] = { topH ? 0u : qa[1][0], topH ? 0u : qa[1][1], topH ? 0u : qa[1][2], topH ? 0u : qa[1][3] };
  barWait(bK, 0);
  const uint32_t uK = su(sK);
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(sv[i]));
  wgFence();
  mmaQK128(sv, a0, desc128(uK + 0));
  mmaQK128(sv, a1, desc128(uK + 32));
  mmaQK128(sv, a2, desc128(uK + 64));
  mmaQK128(sv, a3, desc128(uK + 96));
  wgCommit();
  wgWait0();
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(sv[i]));
  float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    m0 = fmaxf(m0, fmaxf(sv[4 * nt], sv[4 * nt + 1]));
    m1 = fmaxf(m1, fmaxf(sv[4 * nt + 2], sv[4 * nt + 3]));
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  uint32_t pa[8][4];
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    float x = exp2f(sv[nt * 4] - m0), y = exp2f(sv[nt * 4 + 1] - m0);
    float z = exp2f(sv[nt * 4 + 2] - m1), w = exp2f(sv[nt * 4 + 3] - m1);
    pa[nt / 2][(nt % 2) * 2] = pack2(x, y);
    pa[nt / 2][(nt % 2) * 2 + 1] = pack2(z, w);
    l0 += x + y; l1 += z + w;
  }
  half2 ga[4], gb[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    ga[et] = __ldg(reinterpret_cast<const half2*>(p.qg + (size_t)i0 * 256 + 128 + h * 32 + e));
    gb[et] = __ldg(reinterpret_cast<const half2*>(p.qg + (size_t)(i0 + 8u) * 256 + 128 + h * 32 + e));
  }
  barWait(bV, 0);
  const uint32_t uV = su(sV);
  float o[32] = {};
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
  wgFence();
#pragma unroll
  for (int t = 0; t < 8; ++t) mmaPV64(o, pa[t], desc128(uV + t * 2048));
  wgCommit();
  wgWait0();
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(1.f, l0), inv1 = fdividef(1.f, l1);
  uint32_t lo[4], hi[4];
  // Keep the output indices static. A runtime offset forces ptxas
  // to put the accumulator array in local memory.
  if (topH) {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int z = 4 * et;
      float2 fa = __half22float2(ga[et]), fb = __half22float2(gb[et]);
      lo[et] = pack2((o[z] * inv0) * sigmH(fa.x), (o[z + 1] * inv0) * sigmH(fa.y));
      hi[et] = pack2((o[z + 2] * inv1) * sigmH(fb.x), (o[z + 3] * inv1) * sigmH(fb.y));
    }
  } else {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int z = 16 + 4 * et;
      float2 fa = __half22float2(ga[et]), fb = __half22float2(gb[et]);
      lo[et] = pack2((o[z] * inv0) * sigmH(fa.x), (o[z + 1] * inv0) * sigmH(fa.y));
      hi[et] = pack2((o[z + 2] * inv1) * sigmH(fb.x), (o[z + 3] * inv1) * sigmH(fb.y));
    }
  }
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

__global__ void __launch_bounds__(128, 5)
atomPairHK(const __grid_constant__ WgParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = blockIdx.x, ss = blockIdx.y, wg = blockIdx.z;
  const int hBase = wg * 2, h = hBase + (wiw >> 1);
  const int qRowInSub = (wiw & 1) * 16 + g;
  const int s = sample * p.subsets + ss;
  const uint32_t i0 = (uint32_t)s * 32u + (uint32_t)qRowInSub;

  uint8_t* sK = smem;
  uint8_t* sV = sK + 16384;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + 32768);
  uint64_t* bK = bars + 0;
  uint64_t* bV = bars + 1;

  const int ks = __ldg(p.kStart + ss * 128);
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  uint32_t d[32];
  const size_t start = (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    uint2 v = __ldg(reinterpret_cast<const uint2*>(p.logits) + start + nt * 32);
    d[nt * 2] = v.x; d[nt * 2 + 1] = v.y;
  }
  __syncthreads();
  diffpdl::depend();
  if (tid == 0) {
    barExpect(bK, 16384);
    tma3(su(sK), &p.mKv, bK, hBase * 32, ks, sample);
    barExpect(bV, 16384);
    tma3(su(sV), &p.mKv, bV, 128 + hBase * 32, ks, sample);
  }
  const float qs = p.scale * 1.4426950408889634f;
  auto q2 = [&](uint32_t row, int e, float2 qb) -> uint32_t {
    float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(p.qg + (size_t)row * 256 + h * 32 + e)));
    return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
  };
  uint32_t qa[2][4];
#pragma unroll
  for (int ks_i = 0; ks_i < 2; ++ks_i) {
    const int e = ks_i * 16 + tig * 2;
    const float2 qb0 = __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + e));
    const float2 qb1 = __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + e + 8));
    qa[ks_i][0] = q2(i0, e, qb0); qa[ks_i][1] = q2(i0 + 8u, e, qb0);
    qa[ks_i][2] = q2(i0, e + 8, qb1); qa[ks_i][3] = q2(i0 + 8u, e + 8, qb1);
  }
  // Make Q block diagonal. Each set of 32 rows sees only its head.
  const bool topH = (wiw < 2);
  uint32_t a0[4] = { topH ? qa[0][0] : 0u, topH ? qa[0][1] : 0u, topH ? qa[0][2] : 0u, topH ? qa[0][3] : 0u };
  uint32_t a1[4] = { topH ? qa[1][0] : 0u, topH ? qa[1][1] : 0u, topH ? qa[1][2] : 0u, topH ? qa[1][3] : 0u };
  uint32_t a2[4] = { topH ? 0u : qa[0][0], topH ? 0u : qa[0][1], topH ? 0u : qa[0][2], topH ? 0u : qa[0][3] };
  uint32_t a3[4] = { topH ? 0u : qa[1][0], topH ? 0u : qa[1][1], topH ? 0u : qa[1][2], topH ? 0u : qa[1][3] };
  barWait(bK, 0);
  const uint32_t uK = su(sK);
  auto toH2 = [](uint32_t u) { half2 r; memcpy(&r,&u,4); return r; };
  auto asU32 = [](half2 h) { uint32_t r; memcpy(&r,&h,4); return r; };
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
  wgFence();
  mma_qk_rs_m64n128k16_h16(d, a0[0], a0[1], a0[2], a0[3], desc128(uK + 0));
  mma_qk_rs_m64n128k16_h16(d, a1[0], a1[1], a1[2], a1[3], desc128(uK + 32));
  mma_qk_rs_m64n128k16_h16(d, a2[0], a2[1], a2[2], a2[3], desc128(uK + 64));
  mma_qk_rs_m64n128k16_h16(d, a3[0], a3[1], a3[2], a3[3], desc128(uK + 96));
  wgCommit();
  wgWait0();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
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
  half2 ga[4], gb[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    ga[et] = __ldg(reinterpret_cast<const half2*>(p.qg + (size_t)i0 * 256 + 128 + h * 32 + e));
    gb[et] = __ldg(reinterpret_cast<const half2*>(p.qg + (size_t)(i0 + 8u) * 256 + 128 + h * 32 + e));
  }
  barWait(bV, 0);
  const uint64_t dv0 = desc128(su(sV));
  uint32_t ho[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_pv_dense_m64n64k16_h16<0>(ho, d[0], d[1], d[2], d[3], dv0);
#pragma unroll
  for (int t = 1; t < 4; ++t) {
    mma_pv_dense_m64n64k16_h16<1>(ho, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv0 + (uint64_t)t * 128ull);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int t = 4; t < 8; ++t) {
    mma_pv_dense_m64n64k16_h16<1>(ho, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv0 + (uint64_t)t * 128ull);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  wgWait0();
  float o[32];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    asm volatile("" : "+r"(ho[i]));
    float2 f = __half22float2(toH2(ho[i]));
    o[i * 2] = f.x;
    o[i * 2 + 1] = f.y;
  }
  const float inv0 = fdividef(1.f, l0), inv1 = fdividef(1.f, l1);
  uint32_t lo[4], hi[4];
  // Keep the output indices static. A runtime offset forces ptxas
  // to put the accumulator array in local memory.
  if (topH) {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int z = 4 * et;
      float2 fa = __half22float2(ga[et]), fb = __half22float2(gb[et]);
      lo[et] = pack2((o[z] * inv0) * sigmH(fa.x), (o[z + 1] * inv0) * sigmH(fa.y));
      hi[et] = pack2((o[z + 2] * inv1) * sigmH(fb.x), (o[z + 3] * inv1) * sigmH(fb.y));
    }
  } else {
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int z = 16 + 4 * et;
      float2 fa = __half22float2(ga[et]), fb = __half22float2(gb[et]);
      lo[et] = pack2((o[z] * inv0) * sigmH(fa.x), (o[z + 1] * inv0) * sigmH(fa.y));
      hi[et] = pack2((o[z + 2] * inv1) * sigmH(fb.x), (o[z + 3] * inv1) * sigmH(fb.y));
    }
  }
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

inline void run(const half* qg, const float* qBias, const half* kv, const int* ids,
                int q1, const float* logits, half* out, int subsets, float scale, bool bf, bool overlap, bool halfPair = false) {
  WgParams p{};
  p.qg = qg; p.qBias = qBias; p.kStart = ids; p.logits = logits; p.out = out;
  p.subsets = subsets; p.q1 = q1; p.scale = scale;
  p.mKv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, kv, {256, (uint64_t)q1, 5},
                      {512, 512ull * q1}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  auto kernel = bf ? atomPairK<true> : atomPairK<false>;
  if (halfPair) kernel = atomPairHK;
  diffpdl::launch(overlap ? diffpdl::AtomAtt : diffpdl::Serial,
                  kernel, dim3(5, subsets, 2), 128, 32768 + 64, p);
}
}  // namespace atomheads

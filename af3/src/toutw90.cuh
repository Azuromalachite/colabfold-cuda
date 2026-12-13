// toutw90.cuh - Hopper (sm_90a) wide-pair triangle-multiplication output kernel (C = 384, 512):
//   pair[i, j, :] += (LN_c(prod[:, i*Lp + j]) @ Wout) * sigmoid(t2[i*Lp + j, :])
// Replaces triangleOutK<384/512> (fused256.cuh) on OpenDDE (384), OpenDDE-v2 (512), and IntelliFold-2 (512).
// Each CTA owns a 64-position tile of one pair row with CTA_SM=2 (<= 112 KB SMEM -> 2 CTAs/SM):
//   - Phase A: 2-stage 16 KB TMA ring streams prod slabs -> ldmatrix.trans transposes to sA (bf16) +
//     accumulates sum/sumSq -> Pass 2 normalizes in-place to e4m3 (AF3_TOUTW90=1, default) or f16 (=2).
//   - Phase C: streams Wout [C (n)][C (k)] via TMA ring (3 stages in FP8, 2 in FP16), runs m64n128k32/k16
//     wgmma while prefetching t2 + pair tiles via TMA, applies pair += acc * sigmoid(t2) in-place -> TMA store.
// Hits 75-86% of H100 PCIe's 1,940 GB/s HBM2e SOL (138 us C=384 / 191 us C=512 at L=261), 0 C751x warnings.
// AF3_TOUTW90=0 disables (triangleOutK); =1 FP8 e4m3 (default); =2 exact FP16.
#pragma once
#include "gin90.cuh"
#include <cuda_fp8.h>

namespace toutw90 {

struct Params {
  CUtensorMap mprod;   // bf16 [C][Lp][Lp], box {64, 1, 64}, 128B swizzle
  CUtensorMap mt2;     // f16  [Lp][Lp][C], box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;      // bf16 [L][L][C],   box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;      // e4m3 or f16 [C (n)][C (k)], box {128/64, 128, 1}, 128B swizzle
  const float* gamma;
  const float* beta;
  const unsigned* mxBits; // device absMax(Wout) bits (FP8 mode; nullptr in FP16 mode)
  int L, Lp, tilesRow, tiles;
  float scA;              // e4m3 activation scale (default 16.f)
};

__device__ __forceinline__ float scaleOf(const unsigned* mxBits) {
  const float mx = __uint_as_float(__ldg(mxBits));
  return mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
}

__global__ void absMaxK(const half* __restrict__ w, unsigned* __restrict__ mxBits, size_t e) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < e; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(mxBits, __float_as_uint(m));
}

// Wout [C (k)][C (n)] f16 -> [C (n)][C (k)] e4m3 at power-of-two scaleOf(mxBits)
__global__ void packW8K(const half* __restrict__ w, uint8_t* __restrict__ out, int C, const unsigned* __restrict__ mxBits) {
  const float sc = scaleOf(mxBits);
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)C * (size_t)C) return;
  const int n = (int)(e / (size_t)C), k = (int)(e % (size_t)C);
  const __nv_fp8_e4m3 v(__half2float(w[(size_t)k * C + n]) * sc);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
  }
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* m, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t colB) {
  return row * 128u + ((((colB >> 4) ^ (row & 7u)) << 4) | (colB & 15u));
}
__device__ __forceinline__ float bflo(uint32_t w) { return __uint_as_float((w & 0xffffu) << 16); }
__device__ __forceinline__ float bfhi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t packH(float a, float b) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ uint32_t packB(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ uint16_t packE8x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ float sigmH(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }

template <int SD> __device__ __forceinline__ void wgmma_f16_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void stepF16(float (&acc)[64], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  wgmma_f16_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
  wgmma_f16_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
  wgmma_f16_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
  wgmma_f16_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  wgmma_commit();
}
template <int SD> __device__ __forceinline__ void stepFp8(float (&acc)[64], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  wgmma_fp8_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
  wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
  wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
  wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  wgmma_commit();
}
#endif

// =========================================================================
// FP8 e4m3 wide-pair triangle output (CTA_SM=2, 112 KB SMEM at C=512, 104 KB at C=384)
// =========================================================================
template <int C>
__global__ void __launch_bounds__(128, 2)
toutW90Fp8K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NSL8 = C / 128, NBLK = C / 128, W_RING = 3;
  constexpr int A_BYTES = NSL * 8192, A8_BYTES = NSL8 * 8192;
  constexpr int PHASE_A = A_BYTES + 16384 + 2 * C * 4;
  constexpr int PHASE_C = A8_BYTES + W_RING * 16384 + 32768;
  constexpr int BAR_O   = (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sProd = sm + A_BYTES;
  float* sG      = reinterpret_cast<float*>(sProd + 16384);
  float* sB      = sG + C;

  uint8_t* sW  = sm + A8_BYTES;
  uint8_t* sT2 = sW + W_RING * 16384;
  uint8_t* sP  = sT2 + 16384;

  uint64_t* bP  = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW  = bP + 2;
  uint64_t* bTP = bW + W_RING;

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
#pragma unroll
    for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
    mbar_init(bTP, 1);
    fence_barrier_init();
    mbar_expect(bP + 0, 8192); tma_load_3d(sProd,        &p.mprod, bP + 0, myJ0, myI, 0);
    mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64);
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    const int cur = sl & 1, ph = (sl >> 1) & 1;
    mbar_wait(bP + cur, ph);
    const uint32_t slabP = sP_u + (uint32_t)(cur * 8192);
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
      const uint32_t chunk = 2 * wiw + (m & 1);
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
      float a0 = bflo(r0), a1 = bfhi(r0), a2 = bflo(r2), a3 = bfhi(r2);
      float b0 = bflo(r1), b1 = bfhi(r1), b2 = bflo(r3), b3 = bfhi(r3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      stsm_x4(slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), r0, r1, r2, r3);
    }
    __syncthreads();
    if (tid == 0 && sl + 2 < NSL) {
      mbar_expect(bP + cur, 8192);
      tma_load_3d(sProd + cur * 8192, &p.mprod, bP + cur, myJ0, myI, (sl + 2) * 64);
    }
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float invC = 1.f / (float)C;
  const float scA = p.scA;
  const float mA = sa * invC, mB = sb * invC;
  const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f) * scA;
  const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f) * scA;

  const uint32_t rl = (uint32_t)(16 * wiw + g);
#pragma unroll
  for (int sl8 = 0; sl8 < NSL8; ++sl8) {
    uint32_t e0[4], e1[4];
#pragma unroll
    for (int half2 = 0; half2 < 2; ++half2) {
      const int sl = sl8 * 2 + half2;
      const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        uint32_t r0, r1, r2, r3;
        ldsm_x4(r0, r1, r2, r3, slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4));
        const int k0 = sl * 64 + ks * 16 + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        uint16_t a0 = packE8x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
        uint16_t a1 = packE8x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
        uint16_t b0 = packE8x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
        uint16_t b1 = packE8x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
        e0[ks] = (uint32_t)a0 | ((uint32_t)a1 << 16);
        e1[ks] = (uint32_t)b0 | ((uint32_t)b1 << 16);
      }
      if (sl8 == 0 && half2 == 0) { __syncthreads(); }
      uint8_t* dst = sA + sl8 * 8192;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t col0 = (uint32_t)(half2 * 64 + ks * 16 + 2 * q);
        const uint32_t oA0 = swz128(rl, col0), oA1 = swz128(rl, col0 + 8);
        *reinterpret_cast<uint16_t*>(dst + oA0) = (uint16_t)(e0[ks] & 0xffffu);
        *reinterpret_cast<uint16_t*>(dst + oA1) = (uint16_t)(e0[ks] >> 16);
        *reinterpret_cast<uint16_t*>(dst + oA0 + 1024) = (uint16_t)(e1[ks] & 0xffffu);
        *reinterpret_cast<uint16_t*>(dst + oA1 + 1024) = (uint16_t)(e1[ks] >> 16);
      }
      __syncthreads();
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW);
  const float alpha = 1.f / (scA * scaleOf(p.mxBits));
  int wTick = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < W_RING; ++s) {
      mbar_expect(bW + s, 16384);
      tma_load_2d(sW + s * 16384, &p.mw, bW + s, s * 128, 0);
    }
  }
  for (int nb = 0; nb < NBLK; ++nb) {
    if (tid == 0) {
      if (nb > 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      mbar_expect(bTP, 32768);
      tma_load_3d(sT2,        &p.mt2, bTP, nb * 128,      myJ0, myI);
      tma_load_3d(sT2 + 8192, &p.mt2, bTP, nb * 128 + 64, myJ0, myI);
      tma_load_3d(sP,         &p.mp,  bTP, nb * 128,      myJ0, myI);
      tma_load_3d(sP + 8192,  &p.mp,  bTP, nb * 128 + 64, myJ0, myI);
    }
    float acc[64];
    {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8<0>(acc, sA_u, sW_u + (uint32_t)(cur * 16384));
      ++wTick;
    }
    for (int ks = 1; ks < NSL8; ++ks) {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8<1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * 16384));
      const int oldT = wTick - 2, nxtT = oldT + W_RING;
      if (ks >= 2 && (nxtT / NSL8) < NBLK) {
        wgmma_wait<2>();
        if (tid == 0) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, 16384);
          tma_load_2d(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * 128);
        }
      }
      ++wTick;
    }
    wgmma_wait<0>();
    if (tid == 0) {
#pragma unroll
      for (int e = 2; e >= 1; --e) {
        const int oldT = wTick - e, nxtT = oldT + W_RING;
        if ((nxtT / NSL8) < NBLK) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, 16384);
          tma_load_2d(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * 128);
        }
      }
    }
    mbar_wait(bTP, nb & 1);
#pragma unroll
    for (int c8 = 0; c8 < 16; ++c8) {
      const uint32_t off = (uint32_t)(c8 >> 3) * 8192u + swz128(rl, (uint32_t)((c8 & 7) * 16)) + 4u * q;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off + 1024));
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + acc[4 * c8 + 0] * alpha * sigmH(ga.x), bfhi(x0) + acc[4 * c8 + 1] * alpha * sigmH(ga.y));
      *r1 = packB(bflo(x1) + acc[4 * c8 + 2] * alpha * sigmH(gb.x), bfhi(x1) + acc[4 * c8 + 3] * alpha * sigmH(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      tma_store_3d(&p.mp, sP,        nb * 128,      myJ0, myI);
      tma_store_3d(&p.mp, sP + 8192, nb * 128 + 64, myJ0, myI);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (tid == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

// =========================================================================
// Exact FP16 wide-pair triangle output (CTA_SM=2, 112 KB SMEM at C=512, 96 KB at C=384)
// =========================================================================
template <int C>
__global__ void __launch_bounds__(128, 2)
toutW90F16K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NBLK = C / 128, W_RING = 2;
  constexpr int A_BYTES = NSL * 8192, W_STG = 16384;
  constexpr int PHASE_A = 16384 + 2 * C * 4;
  constexpr int PHASE_C = W_RING * W_STG + 16384;
  constexpr int BAR_O   = A_BYTES + (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sTail = sm + A_BYTES;
  uint8_t* sProd = sTail;
  float* sG      = reinterpret_cast<float*>(sTail + 16384);
  float* sB      = sG + C;

  uint8_t* sW  = sTail;
  uint8_t* sT2 = sW + W_RING * W_STG;
  uint8_t* sP  = sT2 + 8192;

  uint64_t* bP  = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW  = bP + 2;
  uint64_t* bTP = bW + W_RING;

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
    mbar_init(bW + 0, 1); mbar_init(bW + 1, 1);
    mbar_init(bTP, 1);
    fence_barrier_init();
    mbar_expect(bP + 0, 8192); tma_load_3d(sProd,        &p.mprod, bP + 0, myJ0, myI, 0);
    mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64);
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    const int cur = sl & 1, ph = (sl >> 1) & 1;
    mbar_wait(bP + cur, ph);
    const uint32_t slabP = sP_u + (uint32_t)(cur * 8192);
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
      const uint32_t chunk = 2 * wiw + (m & 1);
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
      float a0 = bflo(r0), a1 = bfhi(r0), a2 = bflo(r2), a3 = bfhi(r2);
      float b0 = bflo(r1), b1 = bfhi(r1), b2 = bflo(r3), b3 = bfhi(r3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      stsm_x4(slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), r0, r1, r2, r3);
    }
    __syncthreads();
    if (tid == 0 && sl + 2 < NSL) {
      mbar_expect(bP + cur, 8192);
      tma_load_3d(sProd + cur * 8192, &p.mprod, bP + cur, myJ0, myI, (sl + 2) * 64);
    }
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float invC = 1.f / (float)C;
  const float mA = sa * invC, mB = sb * invC;
  const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f);
  const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f);

#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4);
      uint32_t r0, r1, r2, r3;
      ldsm_x4(r0, r1, r2, r3, addr);
      const int k0 = sl * 64 + ks * 16 + 2 * q;
      const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
      const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
      uint32_t h0 = packH(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y));
      uint32_t h1 = packH(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y));
      uint32_t h2 = packH(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y));
      uint32_t h3 = packH(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y));
      stsm_x4(addr, h0, h1, h2, h3);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  const uint32_t sW_u = smem_u32(sW);
  const uint32_t rl = (uint32_t)(16 * wiw + g);
  int wTick = 0, tpTick = 0;
  if (tid == 0) {
    mbar_expect(bW + 0, W_STG); tma_load_2d(sW,         &p.mw, bW + 0,  0, 0);
    mbar_expect(bW + 1, W_STG); tma_load_2d(sW + W_STG, &p.mw, bW + 1, 64, 0);
  }
  for (int nb = 0; nb < NBLK; ++nb) {
    if (tid == 0) {
      if (tpTick > 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      mbar_expect(bTP, 16384);
      tma_load_3d(sT2, &p.mt2, bTP, nb * 128, myJ0, myI);
      tma_load_3d(sP,  &p.mp,  bTP, nb * 128, myJ0, myI);
    }
    float acc[64];
    {
      const int cur = wTick & 1, ph = (wTick >> 1) & 1;
      mbar_wait(bW + cur, ph);
      stepF16<0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
      ++wTick;
    }
    for (int ks = 1; ks < NSL; ++ks) {
      const int cur = wTick & 1, ph = (wTick >> 1) & 1;
      mbar_wait(bW + cur, ph);
      stepF16<1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
      const int oldT = wTick - 1, nxtT = oldT + 2;
      if ((nxtT / NSL) < NBLK) {
        wgmma_wait<1>();
        if (tid == 0) {
          const int rslot = oldT & 1;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL) * 64, (nxtT / NSL) * 128);
        }
      }
      ++wTick;
    }
    wgmma_wait<0>();
    if (tid == 0) {
      const int oldT = wTick - 1, nxtT = oldT + 2;
      if ((nxtT / NSL) < NBLK) {
        const int rslot = oldT & 1;
        mbar_expect(bW + rslot, W_STG);
        tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL) * 64, (nxtT / NSL) * 128);
      }
    }
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      if (sub > 0 && tid == 0) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        mbar_expect(bTP, 16384);
        tma_load_3d(sT2, &p.mt2, bTP, nb * 128 + 64, myJ0, myI);
        tma_load_3d(sP,  &p.mp,  bTP, nb * 128 + 64, myJ0, myI);
      }
      mbar_wait(bTP, tpTick & 1);
      ++tpTick;
#pragma unroll
      for (int c8 = 0; c8 < 8; ++c8) {
        const int aIdx = (sub * 8 + c8) * 4;
        const uint32_t off = swz128(rl, (uint32_t)(c8 * 16)) + 4u * q;
        const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off));
        const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off + 1024));
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = packB(bflo(x0) + acc[aIdx + 0] * sigmH(ga.x), bfhi(x0) + acc[aIdx + 1] * sigmH(ga.y));
        *r1 = packB(bflo(x1) + acc[aIdx + 2] * sigmH(gb.x), bfhi(x1) + acc[aIdx + 3] * sigmH(gb.y));
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        tma_store_3d(&p.mp, sP, nb * 128 + sub * 64, myJ0, myI);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    }
  }
  if (tid == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

inline CUtensorMap makeMap2D(CUtensorMapDataType dt, const void* ptr, int cols, int rows, size_t rowBytes, int boxC, int boxR) {
  CUtensorMap m{};
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t es[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(&m, dt, 2, const_cast<void*>(ptr), dims, strides, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "toutw90: cuTensorMapEncodeTiled 2D err %d\n", (int)r); lfExit(1); }
  return m;
}

template <int C>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of,
                const half* Wout, const half* t2, float* pair, int L, int Lp) {
  static const int mode = [] {
    if (!hopperKernels()) return 0;
    if (const char* e = getenv("AF3_TOUTW90")) return atoi(e);
    return fp8TriHopper() ? 1 : 2;
  }();
  if (!mode || !pair16 || (C != 384 && C != 512) || L < h90TriMin() || (Lp % 8)) return false;

  const uint64_t plane = (uint64_t)Lp * (uint64_t)Lp;
  Params p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod,
                       { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C },
                       { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2,
                       { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp },
                       { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                       { (uint64_t)C, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of;
  p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;

  if (mode == 2) {
    p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), C, C, (size_t)C * 2, 64, 128);
    constexpr int sm = (C / 64) * 8192 + ((16384 + 2 * C * 4) > (2 * 16384 + 16384) ? (16384 + 2 * C * 4) : (2 * 16384 + 16384)) + 128;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutW90F16K<C>), (size_t)sm, "toutw90::toutW90F16K"); attr = true; }
    toutW90F16K<C><<<(unsigned)p.tiles, 128, sm, STREAM>>>(p);
    return true;
  }

  static const float scA = [] {
    if (const char* e = getenv("AF3_TOUTW90_SC")) return (float)atof(e);
    return 16.f;
  }();
  static LF_TLS std::map<const half*, std::pair<uint8_t*, unsigned*>> packed;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : packed) { CK(cudaFreeAsync(kv.second.first, STREAM)); CK(cudaFreeAsync(kv.second.second, STREAM)); }
      packed.clear();
    });
    hooked = true;
  }
  auto& w8 = packed[Wout];
  if (!w8.first) {
    const size_t e = (size_t)C * (size_t)C;
    w8.first = poolAllocT<uint8_t>(e);
    w8.second = poolAllocT<unsigned>(16);
    CK(cudaMemsetAsync(w8.second, 0, 64, STREAM));
    absMaxK<<<256, 256, 0, STREAM>>>(Wout, w8.second, e);
    packW8K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(Wout, w8.first, C, w8.second);
  }
  p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, C, C, (size_t)C, 128, 128);
  p.mxBits = w8.second;
  p.scA = scA;
  constexpr int phaseA = (C / 64) * 8192 + 16384 + 2 * C * 4;
  constexpr int phaseC = (C / 128) * 8192 + 3 * 16384 + 32768;
  constexpr int sm = (phaseA > phaseC ? phaseA : phaseC) + 128;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutW90Fp8K<C>), (size_t)sm, "toutw90::toutW90Fp8K"); attr = true; }
  toutW90Fp8K<C><<<(unsigned)p.tiles, 128, sm, STREAM>>>(p);
  return true;
}

} // namespace toutw90

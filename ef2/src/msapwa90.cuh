// msapwa90.cuh - Hopper (sm_90a) fused MSA kernels for ESMFold2.1 (Cm=128, C=256, heads=8, D=16, Hh=32, bf16 msa):
//   1. opmIn90Ef2K:    fuses layerNormVK<128,bf16> + ltGemm(128->64) + opmSplitE4TK into one resident-W (16 KB) wgmma kernel
//                      writing a8/b8 [T*32][S] e4m3 directly with 100% coalesced 256B reads & 16B stores.
//   2. ef2mpwa90:      replaces layerNormVK<128> + Wvg GEMM + pwaHeadK<16,bf16> + output GEMM with the 3-kernel Hopper FP8
//                      TMA/wgmma stack (msaVg8Ef2K -> pwa90Ef2ResV_K/StreamK -> msaOut8Ef2K), writing bf16 residual directly.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>

namespace ef2mpwa90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_EF2_MPWA90 1
#else
#define LF_EF2_MPWA90 0
#endif

#define E90_DEVI __device__ __forceinline__

#if LF_EF2_MPWA90
E90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
E90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
E90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
E90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
E90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
E90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
E90_DEVI void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
E90_DEVI uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
E90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
E90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
E90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
E90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
E90_DEVI float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
E90_DEVI float sigm255(float g) { return fmaf(127.5f, tanhf_(0.5f * g), 127.5f); }
E90_DEVI uint8_t pack_e4m3_1(float a) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(0.f), "f"(a));
  return (uint8_t)(r & 0xffu);
}
E90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
E90_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
E90_DEVI int sw128(int r, int q) { return r * 128 + ((q ^ (r & 7)) << 4); }
E90_DEVI float bflo(uint32_t u) { uint32_t b = u << 16; return __uint_as_float(b); }
E90_DEVI float bfhi(uint32_t u) { uint32_t b = u & 0xffff0000u; return __uint_as_float(b); }
E90_DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

template <int SD>
E90_DEVI void wgmma_ss_n64k16_f16(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "l"(da), "l"(db));
  }
}

template <int SD>
E90_DEVI void wgmma_ss_n128k16_f16(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db));
  }
}

template <int SD>
E90_DEVI void wgmma_ss_n128k32_e4m3(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db));
  }
}
#endif

// =========================================================================
// Part 1: Fused OPM input (LayerNorm<128,bf16> + 128->64 wgmma + mask + e4m3 split)
// =========================================================================
__global__ void packOpmW128x64K(const float* __restrict__ W, half* __restrict__ Wsw) {
#if LF_EF2_MPWA90
  const int c = threadIdx.x; // 0..63
  for (int kb = 0; kb < 2; ++kb) {
    half* dst = Wsw + kb * (64 * 64) + c * 64;
    for (int kl = 0; kl < 64; ++kl) {
      int k = kb * 64 + kl;
      int q = kl >> 3, off = kl & 7;
      dst[((q ^ (c & 7)) << 3) + off] = __float2half_rn(W[k * 64 + c]);
    }
  }
#endif
}

// Persistent 2-WG CTA; Wproj (16 KB) resident in SMEM.
// Each WG processes 64 sequences (s0..s0+63) at one token t -> coalesced 256B reads of m & 16B stores of a8/b8.
__global__ void __launch_bounds__(256, 2)
opmIn90Ef2K(const __nv_bfloat16* __restrict__ m, const float* __restrict__ gamma, const float* __restrict__ beta,
            const float* __restrict__ mask, const half* __restrict__ Wsw,
            uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, int S, int T, float opmSc) {
#if LF_EF2_MPWA90
  // SMEM: sW (16 KB) + 2 * sX (32 KB) + 2 * sOut (2 * 64 * 80 = 10240 B) + sG/sB (1024 B) = 59,392 B (3 CTAs/SM)
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW   = sm;
  uint8_t* sX   = sW + 16384;
  uint8_t* sOut = sX + 32768;
  float* sG     = reinterpret_cast<float*>(sOut + 10240);
  float* sB     = sG + 128;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < 16384 / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(Wsw)[i];
  if (tid < 128) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX   = sX + wg * 16384;
  uint8_t* myOut = sOut + wg * 5120;
  const uint32_t x0U = smem_u32(myX), x1U = x0U + 8192u;
  const uint32_t w0U = smem_u32(sW),  w1U = w0U + 8192u;

  const int st = (S + 63) >> 6;
  const int totalTiles = T * st;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  // 16 lanes per row (8 bf16 = 16 B per lane -> 256 B contiguous row load per half-warp!)
  const int lnCol = lane & 15;          // 0..15 (channels 8*lnCol .. 8*lnCol+7)
  const int lnHalf = lane >> 4;         // 0..1 (2 rows per warp)
  const int kb = lnCol >> 3;            // 0..1
  const int qIdx = lnCol & 7;           // 0..7
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lnCol + e]; bt[e] = sB[8 * lnCol + e]; }

  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  const int cOut = ltid >> 2, qOut = ltid & 3; // cOut in 0..31, qOut in 0..3 (16 seqs)

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int t = tile / st, s0 = (tile % st) * 64;

    // 4 warps × 2 rows/iter × 8 iters = 64 rows
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = wiw * 16 + it * 2 + lnHalf;
      const int sAbs = s0 + r;
      const bool ok = sAbs < S;
      const uint4 raw = ok ? __ldg(reinterpret_cast<const uint4*>(m + ((size_t)sAbs * T + t) * 128) + lnCol) : make_uint4(0, 0, 0, 0);
      float v0 = bflo(raw.x), v1 = bfhi(raw.x), v2 = bflo(raw.y), v3 = bfhi(raw.y);
      float v4 = bflo(raw.z), v5 = bfhi(raw.z), v6 = bflo(raw.w), v7 = bfhi(raw.w);
      float sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
#pragma unroll
      for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      const float mean = sum * (1.f / 128.f);
      float ss = (v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean)
               + (v2 - mean) * (v2 - mean) + (v3 - mean) * (v3 - mean)
               + (v4 - mean) * (v4 - mean) + (v5 - mean) * (v5 - mean)
               + (v6 - mean) * (v6 - mean) + (v7 - mean) * (v7 - mean);
#pragma unroll
      for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss * (1.f / 128.f) + 1e-5f);
      uint4 h = make_uint4(0, 0, 0, 0);
      if (ok) {
        h.x = pack_h2(fmaf((v0 - mean) * inv, gm[0], bt[0]), fmaf((v1 - mean) * inv, gm[1], bt[1]));
        h.y = pack_h2(fmaf((v2 - mean) * inv, gm[2], bt[2]), fmaf((v3 - mean) * inv, gm[3], bt[3]));
        h.z = pack_h2(fmaf((v4 - mean) * inv, gm[4], bt[4]), fmaf((v5 - mean) * inv, gm[5], bt[5]));
        h.w = pack_h2(fmaf((v6 - mean) * inv, gm[6], bt[6]), fmaf((v7 - mean) * inv, gm[7], bt[7]));
      }
      *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(r, qIdx)) = h;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[32];
    wgmma_fence();
    wgmma_ss_n64k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    wgmma_commit();

    const bool ok0 = (s0 + r0) < S, ok1 = (s0 + r1) < S;
    const float m0 = ok0 ? __ldg(mask + (size_t)(s0 + r0) * T + t) * opmSc : 0.f;
    const float m1 = ok1 ? __ldg(mask + (size_t)(s0 + r1) * T + t) * opmSc : 0.f;
    wgmma_wait0();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c0 = k * 8 + tig * 2;
      const uint16_t p0 = pack_e4m3x2(__half2float(__float2half(acc[4 * k + 0])) * m0,
                                      __half2float(__float2half(acc[4 * k + 1])) * m0);
      const uint16_t p1 = pack_e4m3x2(__half2float(__float2half(acc[4 * k + 2])) * m1,
                                      __half2float(__float2half(acc[4 * k + 3])) * m1);
      myOut[(c0 + 0) * 80 + r0] = p0 & 0xffu; myOut[(c0 + 1) * 80 + r0] = p0 >> 8;
      myOut[(c0 + 0) * 80 + r1] = p1 & 0xffu; myOut[(c0 + 1) * 80 + r1] = p1 >> 8;
    }
    named_bar_sync(1 + wg, 128);

    if (s0 + qOut * 16 < S) {
      const size_t dstOff = (size_t)(t * 32 + cOut) * S + s0 + qOut * 16;
      *reinterpret_cast<uint4*>(a8 + dstOff) = *reinterpret_cast<const uint4*>(myOut + cOut * 80 + qOut * 16);
      *reinterpret_cast<uint4*>(b8 + dstOff) = *reinterpret_cast<const uint4*>(myOut + (cOut + 32) * 80 + qOut * 16);
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

inline bool opmInEnabled(int S, int T, int Cm, int Hh, bool m16) {
  static const bool on = fp8TriHopper() && !(getenv("EF2_OPMIN90") && !atoi(getenv("EF2_OPMIN90")));
  return on && m16 && Cm == 128 && Hh == 32 && (S & 15) == 0 && S >= 32 && T >= 16;
}

inline void runOpmIn(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
                     const float* Wproj, uint8_t* a8, uint8_t* b8, int S, int T, float opmSc) {
  static std::map<const float*, half*> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  half*& wsw = cache[Wproj];
  if (!wsw) {
    wsw = wpool<half>(128 * 64);
    packOpmW128x64K<<<1, 64, 0, STREAM>>>(Wproj, wsw);
  }
  constexpr int smem = 16384 + 32768 + 10240 + 1024;
  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(opmIn90Ef2K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const int sm = tri90::smCount();
  const int totalTiles = T * ((S + 63) >> 6);
  const int grid = std::min((totalTiles + 1) >> 1, sm * 2);
  opmIn90Ef2K<<<(unsigned)grid, 256, smem, STREAM>>>(m, gamma, beta, mask, wsw, a8, b8, S, T, opmSc);
}

// 100% 16-bit (--no-fp8) fused OPM input: bf16 LayerNorm<128> + 128->64 FP16 wgmma + mask -> half a/b [S][T][32]
__global__ void __launch_bounds__(256, 2)
opmIn90Ef2F16K(const __nv_bfloat16* __restrict__ m, const float* __restrict__ gamma, const float* __restrict__ beta,
               const float* __restrict__ mask, const half* __restrict__ Wsw,
               half* __restrict__ a, half* __restrict__ b, int S, int T) {
#if LF_EF2_MPWA90
  // SMEM: sW (16 KB) + 2*sX (32 KB) + 2*sOut (2*64*72*2 = 18,432 B) + sG/sB (1024 B) = 68,608 B (3 CTAs/SM)
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW   = sm;
  uint8_t* sX   = sW + 16384;
  half*    sOut = reinterpret_cast<half*>(sX + 32768);
  float*   sG   = reinterpret_cast<float*>(sOut + 2 * 64 * 72);
  float*   sB   = sG + 128;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < 16384 / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(Wsw)[i];
  if (tid < 128) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * 16384;
  half*  myOut = sOut + wg * (64 * 72);
  const uint32_t x0U = smem_u32(myX), x1U = x0U + 8192u;
  const uint32_t w0U = smem_u32(sW),  w1U = w0U + 8192u;

  const int st = (S + 63) >> 6;
  const int totalTiles = T * st;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int lnCol = lane & 15, lnHalf = lane >> 4, kb = lnCol >> 3, qIdx = lnCol & 7;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lnCol + e]; bt[e] = sB[8 * lnCol + e]; }

  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  const int rSt = ltid >> 2, qSt = ltid & 3; // 32 rows x 4 granules (8 halves = 16 B)

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int t = tile / st, s0 = (tile % st) * 64;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = wiw * 16 + it * 2 + lnHalf;
      const int sAbs = s0 + r;
      const bool ok = sAbs < S;
      const uint4 raw = ok ? __ldg(reinterpret_cast<const uint4*>(m + ((size_t)sAbs * T + t) * 128) + lnCol) : make_uint4(0, 0, 0, 0);
      float v0 = bflo(raw.x), v1 = bfhi(raw.x), v2 = bflo(raw.y), v3 = bfhi(raw.y);
      float v4 = bflo(raw.z), v5 = bfhi(raw.z), v6 = bflo(raw.w), v7 = bfhi(raw.w);
      float sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
#pragma unroll
      for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      const float mean = sum * (1.f / 128.f);
      float ss = (v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean)
               + (v2 - mean) * (v2 - mean) + (v3 - mean) * (v3 - mean)
               + (v4 - mean) * (v4 - mean) + (v5 - mean) * (v5 - mean)
               + (v6 - mean) * (v6 - mean) + (v7 - mean) * (v7 - mean);
#pragma unroll
      for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss * (1.f / 128.f) + 1e-5f);
      uint4 h = make_uint4(0, 0, 0, 0);
      if (ok) {
        h.x = pack_h2(fmaf((v0 - mean) * inv, gm[0], bt[0]), fmaf((v1 - mean) * inv, gm[1], bt[1]));
        h.y = pack_h2(fmaf((v2 - mean) * inv, gm[2], bt[2]), fmaf((v3 - mean) * inv, gm[3], bt[3]));
        h.z = pack_h2(fmaf((v4 - mean) * inv, gm[4], bt[4]), fmaf((v5 - mean) * inv, gm[5], bt[5]));
        h.w = pack_h2(fmaf((v6 - mean) * inv, gm[6], bt[6]), fmaf((v7 - mean) * inv, gm[7], bt[7]));
      }
      *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(r, qIdx)) = h;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[32];
    wgmma_fence();
    wgmma_ss_n64k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    wgmma_commit();

    const bool ok0 = (s0 + r0) < S, ok1 = (s0 + r1) < S;
    const float m0 = ok0 ? __ldg(mask + (size_t)(s0 + r0) * T + t) : 0.f;
    const float m1 = ok1 ? __ldg(mask + (size_t)(s0 + r1) * T + t) : 0.f;
    wgmma_wait0();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c0 = k * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + r0 * 72 + c0) = pack_h2(__half2float(__float2half(acc[4 * k + 0])) * m0,
                                                                   __half2float(__float2half(acc[4 * k + 1])) * m0);
      *reinterpret_cast<uint32_t*>(myOut + r1 * 72 + c0) = pack_h2(__half2float(__float2half(acc[4 * k + 2])) * m1,
                                                                   __half2float(__float2half(acc[4 * k + 3])) * m1);
    }
    named_bar_sync(1 + wg, 128);

#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = hr * 32 + rSt;
      if (s0 + r < S) {
        const size_t dstOff = ((size_t)(s0 + r) * T + t) * 32 + qSt * 8;
        *reinterpret_cast<uint4*>(a + dstOff) = *reinterpret_cast<const uint4*>(myOut + r * 72 + qSt * 8);
        *reinterpret_cast<uint4*>(b + dstOff) = *reinterpret_cast<const uint4*>(myOut + r * 72 + 32 + qSt * 8);
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

inline bool opmInEnabled16(int S, int T, int Cm, int Hh, bool m16) {
  static const bool on = hopperKernels() && !(getenv("EF2_OPMIN90_F16") && !atoi(getenv("EF2_OPMIN90_F16")));
  return on && m16 && Cm == 128 && Hh == 32 && S >= 32 && T >= 16;
}

inline void runOpmIn16(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
                       const float* Wproj, half* a, half* b, int S, int T) {
  static std::map<const float*, half*> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  half*& wsw = cache[Wproj];
  if (!wsw) {
    wsw = wpool<half>(128 * 64);
    packOpmW128x64K<<<1, 64, 0, STREAM>>>(Wproj, wsw);
  }
  constexpr int smem = 16384 + 32768 + 2 * 64 * 72 * 2 + 1024;
  static LF_TLS bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(opmIn90Ef2F16K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const int sm = tri90::smCount();
  const int totalTiles = T * ((S + 63) >> 6);
  const int grid = std::min((totalTiles + 1) >> 1, sm * 3);
  opmIn90Ef2F16K<<<(unsigned)grid, 256, smem, STREAM>>>(m, gamma, beta, mask, wsw, a, b, S, T);
}

// =========================================================================
// Part 2: Hopper FP8 MSA Pair-Weighted Averaging (Cm=128, heads=8, D=16, bf16 msa)
// =========================================================================
__global__ void packMsaWeightsEf2K(const float* __restrict__ Wv, const float* __restrict__ Wg,
                                   const float* __restrict__ Wout, const float* __restrict__ gamma,
                                   half* __restrict__ WvSw, half* __restrict__ WgSw,
                                   uint8_t* __restrict__ WoutSw, float* __restrict__ dInvScale) {
#if LF_EF2_MPWA90
  __shared__ float sRed[4];
  const int c = threadIdx.x; // 0..127
  float s2 = 0.f, maxW = 0.f;
  for (int k = 0; k < 128; ++k) {
    float w = Wv[k * 128 + c];
    float gv = gamma[k] * w;
    s2 += gv * gv;
    maxW = fmaxf(maxW, fabsf(w));
  }
  float stdc = sqrtf(s2);
  float scV = (stdc > 1e-4f) ? (16.f / stdc) : 1.f;
  scV = fminf(fmaxf(scV, 0.25f), fminf(256.f, 64.f / fmaxf(maxW, 1e-4f)));
  // Within each 16-ch head, map original c = (h<<4)|(t<<2)|(j<<1)|p to dst = (h<<4)|(j<<3)|(t<<1)|p
  // so wgmma m64n128k16 / m64n128k32 lane tig owns contiguous original channels [4*tig..4*tig+3] with 0 shuffles.
  const int dst = (c & ~14) | ((c & 2) << 2) | ((c & 12) >> 1);
  for (int kb = 0; kb < 2; ++kb) {
    half* dstV = WvSw + kb * (128 * 64) + dst * 64;
    half* dstG = WgSw + kb * (128 * 64) + dst * 64;
    for (int kl = 0; kl < 64; ++kl) {
      int k = kb * 64 + kl;
      int q = kl >> 3, off = kl & 7;
      int swIdx = ((q ^ (dst & 7)) << 3) + off;
      dstV[swIdx] = __float2half_rn(Wv[k * 128 + c] * scV);
      dstG[swIdx] = __float2half_rn(Wg[k * 128 + c]);
    }
  }
  float invSc = 1.f / scV;
  float mx = 0.f;
  for (int o = 0; o < 128; ++o) mx = fmaxf(mx, fabsf(Wout[c * 128 + o] * invSc));
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((c & 31) == 0) sRed[c >> 5] = mx;
  __syncthreads();
  if (c < 4) {
    float v = sRed[c];
    for (int off = 2; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xfu, v, off));
    if (c == 0) sRed[0] = v;
  }
  __syncthreads();
  float wMax = sRed[0];
  float wOutScale = (wMax > 1e-8f) ? (448.f / wMax) : 1.f;
  if (c == 0) *dInvScale = 1.f / wOutScale;
  int q = c >> 4, off = c & 15;
  float mult = wOutScale * invSc;
  for (int o = 0; o < 128; ++o) {
    int swByte = o * 128 + ((q ^ (o & 7)) << 4) + off;
    WoutSw[swByte] = pack_e4m3_1(Wout[c * 128 + o] * mult);
  }
#endif
}

// Softmax over j of flat[(i*T + j)*heads + h] -> w8 [heads][T][T_pad] e4m3 * 256 (0 for j >= T)
__global__ void msaWeights8Ef2K(const float* __restrict__ flat, float* __restrict__ wScratch,
                                uint8_t* __restrict__ w8, int n, int n_pad, int heads) {
#if LF_EF2_MPWA90
  const size_t rowId = blockIdx.x;
  const int h = (int)(rowId / n), i = (int)(rowId % n);
  if (blockDim.x == 32 && n <= 256) {
    const int lane = threadIdx.x;
    float rv[8], mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float v = flat[((size_t)i * n + j) * heads + h]; rv[k] = v; mx = fmaxf(mx, v); }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float inv256 = 256.f / s;
    uint8_t* o8 = w8 + rowId * n_pad;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n_pad) { o8[j] = j < n ? pack_e4m3_1(rv[k] * inv256) : 0; }
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (n <= 4096) ? srow : wScratch + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    float v = flat[((size_t)i * n + j) * heads + h];
    out[j] = v; mx = fmaxf(mx, v);
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  const float inv256 = 256.f / ((red[4] + red[6]) + (red[5] + red[7]));
  uint8_t* o8 = w8 + rowId * n_pad;
  for (int j = threadIdx.x; j < n_pad; j += blockDim.x)
    o8[j] = j < n ? pack_e4m3_1(out[j] * inv256) : 0;
#endif
}

// Kernel 1: fused bf16 LayerNorm<128> + resident Wv (32 KB) + resident Wg (32 KB) -> v8 [8][S_pad*16][n_pad] + sig8 [8][S][n][16]
// SMEM: 32K + 32K + 32K + 20480 + 1024 = 117,760 B (fits cleanly, 1 CTA/SM -> 2 WGs/SM, 2x fewer wgmma passes than D=32)
__global__ void __launch_bounds__(256, 1)
msaVg8Ef2K(const __nv_bfloat16* __restrict__ msa, const float* __restrict__ gamma, const float* __restrict__ beta,
           const half* __restrict__ WvSw, const half* __restrict__ WgSw,
           uint8_t* __restrict__ v8, uint8_t* __restrict__ sig8,
           int S, int S_pad, int n, int n_pad) {
#if LF_EF2_MPWA90
  constexpr int D = 16, WBYTES = 32768, XBYTES = 16384, VBYTES = 8 * 16 * 80; // 10240 B per WG
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sWv = sm;
  uint8_t* sWg = sWv + WBYTES;
  uint8_t* sX  = sWg + WBYTES;
  uint8_t* sV  = sX + 2 * XBYTES;
  float* sG    = reinterpret_cast<float*>(sV + 2 * VBYTES);
  float* sB    = sG + 128;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWv)[i] = reinterpret_cast<const uint4*>(WvSw)[i];
  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWg)[i] = reinterpret_cast<const uint4*>(WgSw)[i];
  if (tid < 128) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * XBYTES;
  uint8_t* myV = sV + wg * VBYTES;
  const uint32_t x0U = smem_u32(myX), x1U = x0U + 8192u;
  const uint32_t wv0U = smem_u32(sWv), wv1U = wv0U + 16384u;
  const uint32_t wg0U = smem_u32(sWg), wg1U = wg0U + 16384u;

  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int lnCol = lane & 15, lnHalf = lane >> 4, kb = lnCol >> 3, qIdx = lnCol & 7;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * lnCol + e]; bt[e] = sB[8 * lnCol + e]; }

  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  // v8 coalesced store: 128 threads = 2 heads × 16 e × 4 qOut (16B each)
  const int hBase = ltid >> 6, eOut = (ltid >> 2) & 15, qOut = ltid & 3;

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = wiw * 16 + it * 2 + lnHalf;
      const int jAbs = j0 + r;
      const bool ok = jAbs < n;
      const uint4 raw = ok ? __ldg(reinterpret_cast<const uint4*>(msa + ((size_t)s * n + jAbs) * 128) + lnCol) : make_uint4(0, 0, 0, 0);
      float v0 = bflo(raw.x), v1 = bfhi(raw.x), v2 = bflo(raw.y), v3 = bfhi(raw.y);
      float v4 = bflo(raw.z), v5 = bfhi(raw.z), v6 = bflo(raw.w), v7 = bfhi(raw.w);
      float sum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
#pragma unroll
      for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      const float mean = sum * (1.f / 128.f);
      float ss = (v0 - mean) * (v0 - mean) + (v1 - mean) * (v1 - mean)
               + (v2 - mean) * (v2 - mean) + (v3 - mean) * (v3 - mean)
               + (v4 - mean) * (v4 - mean) + (v5 - mean) * (v5 - mean)
               + (v6 - mean) * (v6 - mean) + (v7 - mean) * (v7 - mean);
#pragma unroll
      for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss * (1.f / 128.f) + 1e-5f);
      uint4 h = make_uint4(0, 0, 0, 0);
      if (ok) {
        h.x = pack_h2(fmaf((v0 - mean) * inv, gm[0], bt[0]), fmaf((v1 - mean) * inv, gm[1], bt[1]));
        h.y = pack_h2(fmaf((v2 - mean) * inv, gm[2], bt[2]), fmaf((v3 - mean) * inv, gm[3], bt[3]));
        h.z = pack_h2(fmaf((v4 - mean) * inv, gm[4], bt[4]), fmaf((v5 - mean) * inv, gm[5], bt[5]));
        h.w = pack_h2(fmaf((v6 - mean) * inv, gm[6], bt[6]), fmaf((v7 - mean) * inv, gm[7], bt[7]));
      }
      *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(r, qIdx)) = h;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    const bool ok0 = j0 + r0 < n, ok1 = j0 + r1 < n;
    const bool qValid = (j0 + qOut * 16) < n_pad;

    // 1. V projection (all 8 heads x 16 = 128 cols in ONE wgmma pass!) -> v8 [8][S_pad*16][n_pad]
    {
      float acc[64];
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(wv0U));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(wv0U + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(wv0U + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(wv0U + 96));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(wv1U));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(wv1U + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(wv1U + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(wv1U + 96));
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int b = h * 8;
        uint8_t* dst = myV + h * 1280;
        const uint16_t p0 = ok0 ? pack_e4m3x2(acc[b + 0], acc[b + 1]) : 0;
        const uint16_t p1 = ok0 ? pack_e4m3x2(acc[b + 4], acc[b + 5]) : 0;
        const uint16_t q0 = ok1 ? pack_e4m3x2(acc[b + 2], acc[b + 3]) : 0;
        const uint16_t q1 = ok1 ? pack_e4m3x2(acc[b + 6], acc[b + 7]) : 0;
        dst[(tig * 2 + 0) * 80 + r0] = p0 & 0xffu; dst[(tig * 2 + 1) * 80 + r0] = p0 >> 8;
        dst[(tig * 2 + 8) * 80 + r0] = p1 & 0xffu; dst[(tig * 2 + 9) * 80 + r0] = p1 >> 8;
        dst[(tig * 2 + 0) * 80 + r1] = q0 & 0xffu; dst[(tig * 2 + 1) * 80 + r1] = q0 >> 8;
        dst[(tig * 2 + 8) * 80 + r1] = q1 & 0xffu; dst[(tig * 2 + 9) * 80 + r1] = q1 >> 8;
      }
      named_bar_sync(1 + wg, 128);
      if (qValid) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int h = p * 2 + hBase;
          const uint4 vOut = *reinterpret_cast<const uint4*>(myV + h * 1280 + eOut * 80 + qOut * 16);
          *reinterpret_cast<uint4*>(v8 + (((size_t)h * S_pad + s) * D + eOut) * n_pad + j0 + qOut * 16) = vOut;
        }
      }
    }

    // 2. Gate projection (all 8 heads x 16 = 128 cols in ONE wgmma pass!) -> sig8 [8][S][n][16]
    {
      float acc[64];
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(wg0U));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(wg0U + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(wg0U + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(wg0U + 96));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(wg1U));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(wg1U + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(wg1U + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(wg1U + 96));
      wgmma_commit();
      wgmma_wait0();
      const int iAbs0 = j0 + r0, iAbs1 = j0 + r1;
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const int b = h * 8;
        if (ok0) {
          uint32_t out = (uint32_t)__float2uint_rn(sigm255(acc[b + 0]))
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 1])) << 8)
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 4])) << 16)
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 5])) << 24);
          *reinterpret_cast<uint32_t*>(sig8 + (((size_t)h * S + s) * n + iAbs0) * D + tig * 4) = out;
        }
        if (ok1) {
          uint32_t out = (uint32_t)__float2uint_rn(sigm255(acc[b + 2]))
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 3])) << 8)
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 6])) << 16)
                       | ((uint32_t)__float2uint_rn(sigm255(acc[b + 7])) << 24);
          *reinterpret_cast<uint32_t*>(sig8 + (((size_t)h * S + s) * n + iAbs1) * D + tig * 4) = out;
        }
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

struct PwaParams {
  CUtensorMap tmW;     // [heads*n][n_pad] e4m3, box {128, 128}
  CUtensorMap tmV;     // [heads*S_pad*16][n_pad] e4m3, box {128, 128}
  const uint8_t* sig8; // [heads][S][n][16] uint8
  uint8_t* out8;       // [heads][S][n][16] e4m3
  int S, S_pad, n, heads;
  float scale;         // 1 / (256 * 255)
};

// Kernel 2a: pwa90Ef2ResV_K (n <= 1024, SG = 8 sequences per CTA, V resident in SMEM)
__global__ void __launch_bounds__(256, 2)
pwa90Ef2ResV_K(const __grid_constant__ PwaParams p, int chunks) {
#if LF_EF2_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 16, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* barV = bars + 2;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S_pad + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1); mbar_init(barV, 1);
    fence_barrier_init();
    mbar_expect(barV, (uint32_t)(chunks * BBYTES));
    for (int c = 0; c < chunks; ++c)
      tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
    mbar_expect(bars + 0, ABYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, h * p.n);
  }
  __syncthreads();
  mbar_wait(barV, 0);

  uint32_t aPhase[2] = {0, 0};
  int aSlot = 0;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);

  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int wRowBase = h * p.n + i0;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;

    float acc[64];
    {
      int cur = aSlot & 1;
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (chunks > 1) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }
    for (int ch = 1; ch < chunks; ++ch) {
      wgmma_wait0();
      __syncthreads();
      int cur = aSlot & 1;
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (ch + 1 < chunks) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }

    uint32_t sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n) {
        sgR0[ss] = __ldg(reinterpret_cast<const uint32_t*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 4));
      }
      if (sAbs < p.S && r1 < p.n) {
        sgR1[ss] = __ldg(reinterpret_cast<const uint32_t*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 4));
      }
    }
    wgmma_wait0();
    if (ti + 1 < it) __syncthreads();

    const float sc = p.scale;
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) { continue; }
      const int b = ss * 8;
      if (r0 < p.n) {
        const uint32_t g0 = sgR0[ss];
        const uint16_t p0 = pack_e4m3x2(acc[b + 0] * sc * (float)(g0 & 0xffu),        acc[b + 1] * sc * (float)((g0 >> 8) & 0xffu));
        const uint16_t p1 = pack_e4m3x2(acc[b + 4] * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5] * sc * (float)(g0 >> 24));
        *reinterpret_cast<uint32_t*>(p.out8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 4) = (uint32_t)p0 | ((uint32_t)p1 << 16);
      }
      if (r1 < p.n) {
        const uint32_t g0 = sgR1[ss];
        const uint16_t p0 = pack_e4m3x2(acc[b + 2] * sc * (float)(g0 & 0xffu),        acc[b + 3] * sc * (float)((g0 >> 8) & 0xffu));
        const uint16_t p1 = pack_e4m3x2(acc[b + 6] * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7] * sc * (float)(g0 >> 24));
        *reinterpret_cast<uint32_t*>(p.out8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 4) = (uint32_t)p0 | ((uint32_t)p1 << 16);
      }
    }
  }
#endif
}

// Kernel 2b: pwa90Ef2StreamK (n > 1024, 2 ping-pong stages of A + B = 64 KB SMEM)
__global__ void __launch_bounds__(256, 2)
pwa90Ef2StreamK(const __grid_constant__ PwaParams p, int chunks) {
#if LF_EF2_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 16, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + 2 * BBYTES);

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int rem = blockIdx.x / p.heads;
  const int ti = rem % it;
  const int sg = rem / it;
  const int i0 = ti * BM, s0 = sg * SG;
  const int wRowBase = h * p.n + i0, vRowBase = (h * p.S_pad + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, ABYTES + BBYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, wRowBase);
    tma_load_2d(sB, &p.tmV, bars + 0, 0, vRowBase);
  }
  __syncthreads();

  uint32_t phase[2] = {0, 0};
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);

  float acc[64];
  {
    mbar_wait(bars + 0, 0);
    phase[0] = 1;
    if (tid == 0 && chunks > 1) {
      mbar_expect(bars + 1, ABYTES + BBYTES);
      tma_load_2d(sA + ABYTES, &p.tmW, bars + 1, BK, wRowBase);
      tma_load_2d(sB + BBYTES, &p.tmV, bars + 1, BK, vRowBase);
    }
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(sA_u),      desc_sw128(sB_u));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 32), desc_sw128(sB_u + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 64), desc_sw128(sB_u + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 96), desc_sw128(sB_u + 96));
    wgmma_commit();
  }
  for (int ch = 1; ch < chunks; ++ch) {
    wgmma_wait0();
    __syncthreads();
    const int cur = ch & 1, nxt = cur ^ 1;
    mbar_wait(bars + cur, phase[cur]);
    phase[cur] ^= 1;
    if (tid == 0 && ch + 1 < chunks) {
      mbar_expect(bars + nxt, ABYTES + BBYTES);
      tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
      tma_load_2d(sB + nxt * BBYTES, &p.tmV, bars + nxt, (ch + 1) * BK, vRowBase);
    }
    const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BBYTES);
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    wgmma_commit();
  }

  const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  uint32_t sgR0[SG], sgR1[SG];
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs < p.S && r0 < p.n) {
      sgR0[ss] = __ldg(reinterpret_cast<const uint32_t*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 4));
    }
    if (sAbs < p.S && r1 < p.n) {
      sgR1[ss] = __ldg(reinterpret_cast<const uint32_t*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 4));
    }
  }
  wgmma_wait0();

  const float sc = p.scale;
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs >= p.S) { continue; }
    const int b = ss * 8;
    if (r0 < p.n) {
      const uint32_t g0 = sgR0[ss];
      const uint16_t p0 = pack_e4m3x2(acc[b + 0] * sc * (float)(g0 & 0xffu),        acc[b + 1] * sc * (float)((g0 >> 8) & 0xffu));
      const uint16_t p1 = pack_e4m3x2(acc[b + 4] * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5] * sc * (float)(g0 >> 24));
      *reinterpret_cast<uint32_t*>(p.out8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 4) = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
    if (r1 < p.n) {
      const uint32_t g0 = sgR1[ss];
      const uint16_t p0 = pack_e4m3x2(acc[b + 2] * sc * (float)(g0 & 0xffu),        acc[b + 3] * sc * (float)((g0 >> 8) & 0xffu));
      const uint16_t p1 = pack_e4m3x2(acc[b + 6] * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7] * sc * (float)(g0 >> 24));
      *reinterpret_cast<uint32_t*>(p.out8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 4) = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
  }
#endif
}

// Kernel 3: msaOut8Ef2K — e4m3 wgmma over out8 [8][S][n][16] against resident WoutSw (16 KB) -> bf16 residual add into msa
// SMEM: 16 KB Wout + 2 * 8 KB X = 32 KB (4 CTAs/SM!)
__global__ void __launch_bounds__(256, 2)
msaOut8Ef2K(const uint8_t* __restrict__ out8, const uint8_t* __restrict__ WoutSw,
            __nv_bfloat16* __restrict__ msa, const float* __restrict__ dInvScale,
            int S, int n) {
#if LF_EF2_MPWA90
  constexpr int D = 16;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW = sm;             // 16384 B: [128 n][128 k]
  uint8_t* sX = sW + 16384;     // 2 * 8192 B: [64 rows][128 k] per WG

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < 16384 / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  fence_proxy_async();
  __syncthreads();

  const float wScale = *dInvScale;
  uint8_t* myX = sX + wg * 8192;
  const uint32_t xU = smem_u32(myX), wU = smem_u32(sW);
  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int rLd = ltid >> 1, hHalf = ltid & 1; // 64 rows x 2 halves (4 heads per thread)

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;
    const bool okLd = (j0 + rLd) < n;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int h = hHalf * 4 + k;
      const uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)h * S + s) * n + j0 + rLd) * D))
                           : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX + sw128(rLd, h)) = v;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[64];
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(xU),      desc_sw128(wU));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(xU + 32), desc_sw128(wU + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(xU + 64), desc_sw128(wU + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(xU + 96), desc_sw128(wU + 96));
    wgmma_commit();
    wgmma_wait0();

    const int r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    if (r0 < n) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(msa + ((size_t)s * n + r0) * 128);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int idx = k * 4 + tig;
        const uint32_t cur = dst[idx];
        dst[idx] = pack_bf16(fmaf(acc[k * 4 + 0], wScale, bflo(cur)), fmaf(acc[k * 4 + 1], wScale, bfhi(cur)));
      }
    }
    if (r1 < n) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(msa + ((size_t)s * n + r1) * 128);
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int idx = k * 4 + tig;
        const uint32_t cur = dst[idx];
        dst[idx] = pack_bf16(fmaf(acc[k * 4 + 2], wScale, bflo(cur)), fmaf(acc[k * 4 + 3], wScale, bfhi(cur)));
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

struct PackedW {
  half* WvSw = nullptr;
  half* WgSw = nullptr;
  uint8_t* WoutSw = nullptr;
  float* dInvScale = nullptr;
};

inline bool pwaEnabled(int S, int n, int Cm, int heads, int d, bool m16) {
  static const bool on = fp8TriHopper() && !(getenv("EF2_MSAPWA90") && !atoi(getenv("EF2_MSAPWA90")));
  return on && m16 && S >= 32 && n >= 16 && Cm == 128 && heads == 8 && d == 16;
}

inline void makeMap2D128(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "ef2mpwa90: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

inline void runPwa(__nv_bfloat16* msa, const float* flat, int S, int n, const std::string& Bn) {
  const int heads = 8, D = 16, Wd = 128;
  const int n_pad = (n + 31) & ~31;
  const float* Wv = F(Bn + "value");
  const float* Wg = F(Bn + "gate");
  const float* Wout = F(Bn + "output");
  const float* gamma = F(Bn + "normScale");
  const float* beta = F(Bn + "normOffset");

  static std::map<const float*, PackedW> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pw = cache[Wv];
  if (!pw.WvSw) {
    const size_t wSz = 128 * 128;
    pw.WvSw = wpool<half>(wSz);
    pw.WgSw = wpool<half>(wSz);
    pw.WoutSw = wpool<uint8_t>(wSz);
    pw.dInvScale = wpool<float>(1);
    packMsaWeightsEf2K<<<1, 128, 0, STREAM>>>(Wv, Wg, Wout, gamma, pw.WvSw, pw.WgSw, pw.WoutSw, pw.dInvScale);
  }

  float* wScratch = (n > 4096) ? scratch<float>("msa.w", (size_t)heads * n * n) : nullptr;
  uint8_t* w8 = scratch<uint8_t>("msa.w8", (size_t)heads * n * n_pad);
  msaWeights8Ef2K<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(
      flat, wScratch, w8, n, n_pad, heads);

  // Sc chunking: 3 B/elem total; at S=1024, n=261 all 1024 rows take only ~90 MB -> 1 single pass!
  const int maxSc = (int)std::max<size_t>(8, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)n_pad * Wd * 3)));
  const int Sc = std::min(S, (maxSc + 7) & ~7);
  const int Sc_pad = (Sc + 7) & ~7;
  uint8_t* v8   = scratch<uint8_t>("msa.v8",   (size_t)heads * Sc_pad * D * n_pad);
  uint8_t* sig8 = scratch<uint8_t>("msa.sig8", (size_t)heads * Sc * n * D);
  uint8_t* out8 = scratch<uint8_t>("msa.out8", (size_t)heads * Sc * n * D);

  constexpr int smemVg = 2 * 32768 + 2 * 16384 + 2 * 10240 + 1024;
  constexpr int smemOut = 16384 + 2 * 8192;
  constexpr int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
  static LF_TLS bool attrSet = false;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(msaVg8Ef2K,      cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg));
    CK(cudaFuncSetAttribute(msaOut8Ef2K,     cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut));
    CK(cudaFuncSetAttribute(pwa90Ef2ResV_K,  cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 8 * 16384 + 64));
    CK(cudaFuncSetAttribute(pwa90Ef2StreamK, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
    attrSet = true;
  }

  const int sm = tri90::smCount();
  const int chunks = (n + 127) / 128;
  const bool useResV = (chunks <= 8);
  const int smemPwa = useResV ? (2 * 16384 + chunks * 16384 + 64) : smemStream;

  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0);
    const int sc_pad = (sc + 7) & ~7;
    __nv_bfloat16* msaC = msa + (size_t)s0 * n * 128;
    const int totalTiles = sc * ((n + 63) >> 6);
    const int gridVg = std::min((totalTiles + 1) >> 1, sm);
    const int gridOut = std::min((totalTiles + 1) >> 1, sm * 2);

    msaVg8Ef2K<<<(unsigned)gridVg, 256, smemVg, STREAM>>>(msaC, gamma, beta, pw.WvSw, pw.WgSw, v8, sig8, sc, sc_pad, n, n_pad);

    PwaParams pp{};
    makeMap2D128(&pp.tmW, w8, heads * n, n_pad, 128, 128);
    makeMap2D128(&pp.tmV, v8, heads * sc_pad * D, n_pad, 128, 128);
    pp.sig8 = sig8; pp.out8 = out8; pp.S = sc; pp.S_pad = sc_pad; pp.n = n; pp.heads = heads;
    pp.scale = 1.f / (256.f * 255.f);
    const int nsg = (sc + 7) >> 3;
    if (useResV) {
      pwa90Ef2ResV_K<<<(unsigned)(heads * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
    } else {
      const int it = (n + 127) >> 7;
      pwa90Ef2StreamK<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
    }

    msaOut8Ef2K<<<(unsigned)gridOut, 256, smemOut, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, sc, n);
  }
}

}  // namespace ef2mpwa90

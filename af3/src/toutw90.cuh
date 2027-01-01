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
#include "h90_api.h"
#include "kshard.h"
#ifndef LF_TOUT_PR   // (8-bit output: the product slabs in a ring as deep as the bytes phase C will later use allow; 0 = two, the control)
#define LF_TOUT_PR 1
#endif
#ifndef LF_TOUT16_BURST   // (16-bit R2/R3 output, C <= 384: full-slab TMA prod burst + __ldg gamma/beta + full W_RING prefetch under LN; C=448 +5.0% slower at L=1000 so excluded; 0 = 2-slot ring)
#define LF_TOUT16_BURST 1
#endif
#ifndef LF_TRI_KTAIL   // (Mol-1's 320/448: the zero-fill half of the last 128-channel block skipped; 0 = the full block, the control)
#define LF_TRI_KTAIL 1
#endif
#ifndef LF_TOUTW90_B128_512
#define LF_TOUTW90_B128_512 1
#endif
#ifndef LF_TOUTW90_TIN8
#define LF_TOUTW90_TIN8 1   // (Hopper FP8 C=320/448 Mol-1: fuse outgoing toutW90Fp8K into incoming tinw90Fp8K256PP, eliminating the pair HBM read)
#endif
#ifndef LF_TOUTW90_TIN8_MIN
#define LF_TOUTW90_TIN8_MIN 512
#endif
// Compile-time pruning of dead/fallback-covered Hopper wide-pair forms across toutw90_tu.cu,
// tinw90_tu.cu, and ginw90_many_tu.cu (-25 forms, ~1.32 MB sm_90a cubin, 0 B SASS change on every
// surviving kernel; clean fallback on every pruned branch).
#ifndef LF_WIDE90_PRUNE_DEAD
#define LF_WIDE90_PRUNE_DEAD 1
#endif
#if LF_WIDE90_PRUNE_DEAD != 0 && LF_WIDE90_PRUNE_DEAD != 1
#error "LF_WIDE90_PRUNE_DEAD must be 0 or 1"
#endif
#ifndef LF_TOUTW90_3CTA
#define LF_TOUTW90_3CTA 1   // (Hopper FP8 C=320/448 Mol-1: 3-CTA/SM 65 KiB toutW90Fp8K3Cta for K<=128, up to 1,600 tiles, n x ceil(n / 64): 320 tokens)
#endif
#ifndef LF_TOUTW90_3CTA_MAX_TILES
#define LF_TOUTW90_3CTA_MAX_TILES 1600
#endif
#ifndef LF_TOUTW90_GIN8
#define LF_TOUTW90_GIN8 1   // (Hopper FP8 C=320 Mol-1: fuse incoming toutW90Fp8K into row-attention ginw90ManyK<320,3>, eliminating the pair HBM re-read)
#endif
#ifndef LF_TOUTW90_GIN8_MIN
#define LF_TOUTW90_GIN8_MIN 321
#endif
#include "tu_common.cuh"
#include "t2bytes16.h"
#include "wide_hacc90.cuh"
#if !defined(LF_TOUTW90_TU)
#include "gin90.cuh"
#endif
#include <cuda_fp8.h>

namespace toutw90 {

#if !defined(LF_TOUTW90_TU)
inline LF_TLS const void* WIDE_T2_E8_PTR = nullptr;

inline bool willUseFp8T2E8() {
  static const bool t2E8 = true;
  static const int mode = [] {
    if (!hopperKernels()) return 0;
    return fp8TriHopper() ? 1 : 2;
  }();
  return t2E8 && mode == 1;
}
// (t2bytes16.h: run<320, 384, 448>'s 16-bit forms with 16-bit sums)
inline bool willUseBytes16() {
  return LF_T2_BYTES16 && hopperKernels() && !fp8Asked90() && bytes16::MODEL && PAIR16;
}
#if LF_TOUTW90_TIN8
struct FuseTinW8 {
  bool want = false;
  bool done = false;
  int C = 0;
  int n = 0;
  int np = 0;
  int liveIn = 0;
  int slots8 = 0;
  const float* lnSc = nullptr;
  const float* lnOf = nullptr;
  const float* mask = nullptr;
  const uint8_t* wIn40k = nullptr;
  const unsigned* mxBitsIn = nullptr;
  uint8_t* a8 = nullptr;
  uint8_t* b8 = nullptr;
  half* t2 = nullptr;
#if LF_TOUTW90_GIN8
  bool privT2 = false;
#endif
};
inline LF_TLS FuseTinW8 FUSE_TIN8{};

inline bool canFuseTin8(int C, int L, int Lp, const void* a8, const void* b8, const half* t2, const void* pair) {
  if (!FUSE_TIN8.want || FUSE_TIN8.done || FUSE_TIN8.C != C || FUSE_TIN8.n != L || FUSE_TIN8.np != Lp) return false;
  if (C != 320) return false;
  if (!willUseFp8T2E8() || L < h90TriMin() || L < LF_TOUTW90_TIN8_MIN || (Lp & 15) != 0) return false;
  if (FUSE_TIN8.liveIn <= 0 || FUSE_TIN8.liveIn > C || (FUSE_TIN8.liveIn & 31) != 0) return false;
  if (!a8 || !b8 || !t2 || !pair || WIDE_T2_E8_PTR != t2) return false;
  if ((((uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2 | (uintptr_t)pair) & 15u) != 0) return false;
  return FUSE_TIN8.wIn40k != nullptr && FUSE_TIN8.mxBitsIn != nullptr &&
         FUSE_TIN8.lnSc != nullptr && FUSE_TIN8.lnOf != nullptr;
}
#endif
#endif

struct Params {
  CUtensorMap mprod;   // bf16 [C][Lp][Lp], box {64, 1, 64}, 128B swizzle
  CUtensorMap mt2;     // f16  [Lp][Lp][C], box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;      // bf16 [L][L][C],   box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;      // e4m3 or f16 [C (n)][C (k)], box {128/64, 128, 1}, 128B swizzle
  const float* gamma;
  const float* beta;
  const unsigned* mxBits; // device absMax(Wout) bits (FP8 mode; nullptr in FP16 mode)
  const half* t2Ptr;      // f16  [Lp][Lp][C] (for Zero-SMEM LDG.128 epilogue)
  __nv_bfloat16* pPtr;    // bf16 [L][L][C]   (for Zero-SMEM LDG.128/STG.128 epilogue)
  int L, Lp, tilesRow, tiles;
  float scA;              // e4m3 activation scale (default 16.f)
  bool t2b;               // (t2bytes16.h: t2 is C bytes of e4m3 a pair)
  int slabs;              // the 64-plane slabs of the product to read (the LIVE forms): the planes past them are zero, with no weight
  unsigned* pvOvf = nullptr;
};

#if LF_TOUTW90_TIN8
struct ParamsFuse {
  CUtensorMap mprod;      // bf16 [products][Lp][Lp] (transposed: pbT[c, j, i]), box {64, 1, 64}, SWIZZLE_128B
  CUtensorMap mt2;        // e4m3 [Lp][L][C], row pitch Lp*C, box {64, 1, 64}, SWIZZLE_NONE (Phase 1B read)
  CUtensorMap mt2In;      // e4m3 [Lp][Lp][C], box {64, 1, 64}, SWIZZLE_64B  (Phase 2B stmatrix TMA store)
  CUtensorMap mp;         // bf16 [L][L][C],   box {64, 1, 64}, SWIZZLE_128B
  CUtensorMap mwOut;      // e4m3 [C (n)][C (k)], box {128, 128}, 128B swizzle
  const uint8_t* wIn40k;  // pre-swizzled 40/56 KiB/tile incoming weights (SW128 + SW64 tail + stmatrix gate cols)
  const float* gamma;
  const float* beta;
  const unsigned* mxBitsOut;
  const float* lnSc;
  const float* lnOf;
  const float* mask;
  const unsigned* mxBitsIn;
  uint8_t* aIn;
  uint8_t* bIn;
  uint8_t* t2Out;
  int L, Lp, tilesRow, tiles;
  long long cs;
  float scA;
  int slabs;              // live 64-plane slabs of outgoing prod
  int idleIn;             // (C - liveIn) / 32
};
#endif

#if !defined(LF_AF3_MAIN_TU)
#ifndef LF_TOUT8_TMA
#define LF_TOUT8_TMA 1   // (toutW90Fp8K: double-buffered sP at C<=384, sT2 before wait_group, full mprod burst, L2::evict_last on mw)
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS
#define LF_HOPPER_NO_SERIAL_WAITS 1
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS2
#define LF_HOPPER_NO_SERIAL_WAITS2 0
#endif
__device__ __forceinline__ float scaleOf(const unsigned* mxBits) {
  const unsigned b = __ldg(mxBits);
  if (b >= 0x7F800000u) return __uint_as_float(0x7FC00000u);
  return b != 0u ? exp2f(floorf(log2f(448.f / __uint_as_float(b)))) : 1.f;
}

__global__ void absMaxK(const half* __restrict__ w, unsigned* __restrict__ mxBits, size_t e)
#if LF_OWN(0)
{
  unsigned m = 0u;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < e; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(w[i])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(~0u, m, o);
    if (v > m) m = v;
  }
  if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(mxBits, m > 0x7F800000u ? 0x7FC00000u : m);
}
#else
;
#endif

// Wout [C (k)][C (n)] f16 -> [C (n)][C (k)] e4m3 at power-of-two scaleOf(mxBits)
__global__ void packW8K(const half* __restrict__ w, uint8_t* __restrict__ out, int C, const unsigned* __restrict__ mxBits)
#if LF_OWN(0)
{
  const float sc = scaleOf(mxBits);
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)C * (size_t)C) return;
  const int n = (int)(e / (size_t)C), k = (int)(e % (size_t)C);
  const __nv_fp8_e4m3 v(__half2float(w[(size_t)k * C + n]) * sc);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif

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
__device__ __forceinline__ void tma_load_2d_hint(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma_store_3d(const CUtensorMap* m, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint64_t evictLastPolTma() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
#if LF_TOUTW90_3CTA || LF_TOUTW90_TIN8
__device__ __forceinline__ uint64_t evictFirstPolTma() {
  uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
__device__ __forceinline__ void tma_load_3d_hint(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
#endif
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
template <int SD> __device__ __forceinline__ void wgmma_fp8_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}
// (Mol-1's 320 and 448: the last 128-channel block of K and of N is half zero fill. NK k32 steps of the 128-wide K chunk
// (2: its live half), and N64 the m64n64 form for the last output block - its accumulator is the first 32 of the n128
// form's, column for column, which is all the epilogue reads of a half block)
template <int SD, int NK, bool N64> __device__ __forceinline__ void stepFp8X(float (&acc)[64], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (N64) {
    wgmma_fp8_n64<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    if constexpr (NK == 4) {
      wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_fp8_n64<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    }
  } else {
    wgmma_fp8_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    if constexpr (NK == 4) {
      wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_fp8_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    }
  }
  wgmma_commit();
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n160(float (&d)[80], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n160(float (&d)[80], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n192(float (&d)[96], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n192(float (&d)[96], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n224(float (&d)[112], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),"=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),"=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n224(float (&d)[112], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),"=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),"=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n256(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),"=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),"=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),"=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),"=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_fp8_n256(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),"=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),"=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),"=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),"=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),"=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),"=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),"=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(da), "l"(db));
  }
}

template <int BN, int SD> __device__ __forceinline__ void stepF16N(float (&acc)[BN / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 160) {
    wgmma_f16_n160<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n160<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n160<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n160<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 192) {
    wgmma_f16_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 224) {
    wgmma_f16_n224<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n224<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_f16_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16_n256<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

template <int BN, int SD> __device__ __forceinline__ void stepFp8N(float (&acc)[BN / 2], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 160) {
    wgmma_fp8_n160<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n160<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n160<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n160<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 192) {
    wgmma_fp8_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 224) {
    wgmma_fp8_n224<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n224<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_fp8_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_fp8_n256<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_fp8_n256<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_fp8_n256<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

template <int SD> __device__ __forceinline__ void wgmma_f16h_n160(uint32_t (&d)[40], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16h_n192(uint32_t (&d)[48], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16h_n224(uint32_t (&d)[56], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, %56, %57, 0, 1, 1, 0, 0;\n" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),"=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, %56, %57, 1, 1, 1, 0, 0;\n" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),"+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]) : "l"(da), "l"(db));
  }
}
template <int SD> __device__ __forceinline__ void wgmma_f16h_n256(uint32_t (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),"=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),"=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),"+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),"+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63]) : "l"(da), "l"(db));
  }
}
template <int BN, int SD> __device__ __forceinline__ void stepF16NH(uint32_t (&acc)[BN / 4], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  if constexpr (BN == 160) {
    wgmma_f16h_n160<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16h_n160<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16h_n160<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16h_n160<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 192) {
    wgmma_f16h_n192<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16h_n192<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16h_n192<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16h_n192<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else if constexpr (BN == 224) {
    wgmma_f16h_n224<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16h_n224<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16h_n224<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16h_n224<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  } else {
    wgmma_f16h_n256<SD>(acc, desc_sw128(a0), desc_sw128(b0));
    wgmma_f16h_n256<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_f16h_n256<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_f16h_n256<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  }
  wgmma_commit();
}

// Self-inverse 4x4 transpose across 4 lanes q = lane & 3: converts uint4 LDG.128 <-> WGMMA acc column order.
__device__ __forceinline__ uint4 transpose4x4(uint4 v, int q) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.x : v.y, 1);
  const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.z : v.w, 1);
  const uint32_t p0 = (q & 1) ? s01 : v.x, p1 = (q & 1) ? v.y : s01;
  const uint32_t q0 = (q & 1) ? s23 : v.z, q1 = (q & 1) ? v.w : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p0 : q0, 2);
  const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p1 : q1, 2);
  return (q & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
}

__device__ __forceinline__ uint32_t gateAdd2(uint32_t px, uint32_t t2x, float a0, float a1) {
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t2x));
  return packB(bflo(px) + a0 * sigmH(g.x), bfhi(px) + a1 * sigmH(g.y));
}
__device__ __forceinline__ uint32_t gateAdd2H(uint32_t px, uint32_t t2x, uint32_t ax) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ax));
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&t2x));
  return packB(bflo(px) + a.x * sigmH(g.x), bfhi(px) + a.y * sigmH(g.y));
}

template <int C, bool SCALED>
__device__ __forceinline__ void epilogueZeroSmem(
    const float (&acc)[C / 4], const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int myI, int myJ0, int L, int Lp, bool validTile, int colBase, int wiw, int g, int q, float alpha) {
  constexpr int NG = (C / 2) / 32;
  const int r0 = myJ0 + 16 * wiw + g, r1 = r0 + 8;
  const bool v0 = validTile && (r0 < L), v1 = validTile && (r1 < L);
  const half* t2_r0 = v0 ? (t2 + ((size_t)myI * Lp + r0) * C + colBase + q * 8) : nullptr;
  const half* t2_r1 = v1 ? (t2 + ((size_t)myI * Lp + r1) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r1 = v1 ? (pair + ((size_t)myI * L + r1) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 16;
    const size_t off = (size_t)gg * 32;
    const uint4 t20 = v0 ? __ldg(reinterpret_cast<const uint4*>(t2_r0 + off)) : z4;
    const uint4 p0  = v0 ? *reinterpret_cast<const uint4*>(p_r0 + off) : z4;
    const uint4 t21 = v1 ? __ldg(reinterpret_cast<const uint4*>(t2_r1 + off)) : z4;
    const uint4 p1  = v1 ? *reinterpret_cast<const uint4*>(p_r1 + off) : z4;
    const uint4 tg0 = transpose4x4(t20, q);
    const uint4 pg0 = transpose4x4(p0, q);
    uint4 o0;
    if constexpr (SCALED) {
      o0.x = gateAdd2(pg0.x, tg0.x, acc[b + 0] * alpha,  acc[b + 1] * alpha);
      o0.y = gateAdd2(pg0.y, tg0.y, acc[b + 4] * alpha,  acc[b + 5] * alpha);
      o0.z = gateAdd2(pg0.z, tg0.z, acc[b + 8] * alpha,  acc[b + 9] * alpha);
      o0.w = gateAdd2(pg0.w, tg0.w, acc[b + 12] * alpha, acc[b + 13] * alpha);
    } else {
      o0.x = gateAdd2(pg0.x, tg0.x, acc[b + 0],  acc[b + 1]);
      o0.y = gateAdd2(pg0.y, tg0.y, acc[b + 4],  acc[b + 5]);
      o0.z = gateAdd2(pg0.z, tg0.z, acc[b + 8],  acc[b + 9]);
      o0.w = gateAdd2(pg0.w, tg0.w, acc[b + 12], acc[b + 13]);
    }
    const uint4 out0 = transpose4x4(o0, q);
    if (v0) { *reinterpret_cast<uint4*>(p_r0 + off) = out0; }
    const uint4 tg1 = transpose4x4(t21, q);
    const uint4 pg1 = transpose4x4(p1, q);
    uint4 o1;
    if constexpr (SCALED) {
      o1.x = gateAdd2(pg1.x, tg1.x, acc[b + 2] * alpha,  acc[b + 3] * alpha);
      o1.y = gateAdd2(pg1.y, tg1.y, acc[b + 6] * alpha,  acc[b + 7] * alpha);
      o1.z = gateAdd2(pg1.z, tg1.z, acc[b + 10] * alpha, acc[b + 11] * alpha);
      o1.w = gateAdd2(pg1.w, tg1.w, acc[b + 14] * alpha, acc[b + 15] * alpha);
    } else {
      o1.x = gateAdd2(pg1.x, tg1.x, acc[b + 2],  acc[b + 3]);
      o1.y = gateAdd2(pg1.y, tg1.y, acc[b + 6],  acc[b + 7]);
      o1.z = gateAdd2(pg1.z, tg1.z, acc[b + 10], acc[b + 11]);
      o1.w = gateAdd2(pg1.w, tg1.w, acc[b + 14], acc[b + 15]);
    }
    const uint4 out1 = transpose4x4(o1, q);
    if (v1) { *reinterpret_cast<uint4*>(p_r1 + off) = out1; }
  }
}


// =========================================================================
// R2: 1-WG (128 thr, 2 CTAs/SM, <=112 KB SMEM) NBLK=2 (BN=C/2), ZERO __syncthreads() in Phase C,
//     and batched pre-issued LDG.128 for t2+pair overlapped behind final WGMMA!
// =========================================================================
__device__ __forceinline__ uint64_t evictFirstPol() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 ldg128Evict(const void* ptr) {
  uint4 v;
  uint64_t pol = evictFirstPol();
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
  return v;
}
__device__ __forceinline__ void stg128Evict(void* ptr, uint4 v) {
  uint64_t pol = evictFirstPol();
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

#if LF_T2_BYTES16
// (t2bytes16.h: eight gates of e4m3 where eight halves were; widened after the loads are all issued)
__device__ __forceinline__ uint4 t2Load8(const half* t2, size_t rowOff, size_t col) {
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(t2) + rowOff + col));
  return make_uint4(v.x, v.y, 0u, 0u);
}
__device__ __forceinline__ uint4 t2Widen8(const uint4& v) {
  uint4 o;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
  asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(o.x), "=r"(o.y) : "r"(v.x));
  asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(o.z), "=r"(o.w) : "r"(v.y));
#else
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(o.x) : "h"((uint16_t)v.x)); asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(o.y) : "h"((uint16_t)(v.x >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(o.z) : "h"((uint16_t)v.y)); asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(o.w) : "h"((uint16_t)(v.y >> 16)));
#endif
  return o;
}
#endif
template <int C, bool SCALED, bool EVICT = false>
__device__ __forceinline__ void epiloguePreloadR0(
    uint4 (&t20)[(C / 2) / 32], uint4 (&p0)[(C / 2) / 32],
    const half* __restrict__ t2, const __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q, bool t2b = false) {
  constexpr int NG = (C / 2) / 32;
  const bool v0 = (r0 < L);
  const half* t2_r0 = v0 ? (t2 + ((size_t)myI * Lp + r0) * C + colBase + q * 8) : nullptr;
  const __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
    if (t2b) {
      t20[gg] = v0 ? t2Load8(t2, ((size_t)myI * Lp + r0) * C, colBase + q * 8 + off) : z4;
      p0[gg] = v0 ? (EVICT ? ldg128Evict(p_r0 + off) : *reinterpret_cast<const uint4*>(p_r0 + off)) : z4;
      continue;
    }
#endif
    if constexpr (EVICT) {
      t20[gg] = v0 ? ldg128Evict(t2_r0 + off) : z4;
      p0[gg]  = v0 ? ldg128Evict(p_r0 + off)  : z4;
    } else {
      t20[gg] = v0 ? __ldg(reinterpret_cast<const uint4*>(t2_r0 + off)) : z4;
      p0[gg]  = v0 ? *reinterpret_cast<const uint4*>(p_r0 + off) : z4;
    }
  }
}

template <int C, bool SCALED, bool EVICT = false>
__device__ __forceinline__ void epilogueFinish(
    const float (&acc)[C / 4], const uint4 (&t20)[(C / 2) / 32], const uint4 (&p0)[(C / 2) / 32],
    const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q, float alpha) {
  constexpr int NG = (C / 2) / 32;
  const int r1 = r0 + 8;
  const bool v0 = (r0 < L), v1 = (r1 < L);
  const half* t2_r1 = v1 ? (t2 + ((size_t)myI * Lp + r1) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r1 = v1 ? (pair + ((size_t)myI * L + r1) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  // Pre-issue all r1 loads while computing r0!
  uint4 t21[NG], p1[NG];
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const size_t off = (size_t)gg * 32;
    if constexpr (EVICT) {
      t21[gg] = v1 ? ldg128Evict(t2_r1 + off) : z4;
      p1[gg]  = v1 ? ldg128Evict(p_r1 + off)  : z4;
    } else {
      t21[gg] = v1 ? __ldg(reinterpret_cast<const uint4*>(t2_r1 + off)) : z4;
      p1[gg]  = v1 ? *reinterpret_cast<const uint4*>(p_r1 + off) : z4;
    }
  }
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 16;
    const size_t off = (size_t)gg * 32;
    const uint4 tg0 = transpose4x4(t20[gg], q);
    const uint4 pg0 = transpose4x4(p0[gg], q);
    uint4 o0;
    if constexpr (SCALED) {
      o0.x = gateAdd2(pg0.x, tg0.x, acc[b + 0] * alpha,  acc[b + 1] * alpha);
      o0.y = gateAdd2(pg0.y, tg0.y, acc[b + 4] * alpha,  acc[b + 5] * alpha);
      o0.z = gateAdd2(pg0.z, tg0.z, acc[b + 8] * alpha,  acc[b + 9] * alpha);
      o0.w = gateAdd2(pg0.w, tg0.w, acc[b + 12] * alpha, acc[b + 13] * alpha);
    } else {
      o0.x = gateAdd2(pg0.x, tg0.x, acc[b + 0],  acc[b + 1]);
      o0.y = gateAdd2(pg0.y, tg0.y, acc[b + 4],  acc[b + 5]);
      o0.z = gateAdd2(pg0.z, tg0.z, acc[b + 8],  acc[b + 9]);
      o0.w = gateAdd2(pg0.w, tg0.w, acc[b + 12], acc[b + 13]);
    }
    const uint4 out0 = transpose4x4(o0, q);
    if (v0) {
      if constexpr (EVICT) { stg128Evict(p_r0 + off, out0); }
      else { *reinterpret_cast<uint4*>(p_r0 + off) = out0; }
    }
  }
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const int b = gg * 16;
    const size_t off = (size_t)gg * 32;
    const uint4 tg1 = transpose4x4(t21[gg], q);
    const uint4 pg1 = transpose4x4(p1[gg], q);
    uint4 o1;
    if constexpr (SCALED) {
      o1.x = gateAdd2(pg1.x, tg1.x, acc[b + 2] * alpha,  acc[b + 3] * alpha);
      o1.y = gateAdd2(pg1.y, tg1.y, acc[b + 6] * alpha,  acc[b + 7] * alpha);
      o1.z = gateAdd2(pg1.z, tg1.z, acc[b + 10] * alpha, acc[b + 11] * alpha);
      o1.w = gateAdd2(pg1.w, tg1.w, acc[b + 14] * alpha, acc[b + 15] * alpha);
    } else {
      o1.x = gateAdd2(pg1.x, tg1.x, acc[b + 2],  acc[b + 3]);
      o1.y = gateAdd2(pg1.y, tg1.y, acc[b + 6],  acc[b + 7]);
      o1.z = gateAdd2(pg1.z, tg1.z, acc[b + 10], acc[b + 11]);
      o1.w = gateAdd2(pg1.w, tg1.w, acc[b + 14], acc[b + 15]);
    }
    const uint4 out1 = transpose4x4(o1, q);
    if (v1) {
      if constexpr (EVICT) { stg128Evict(p_r1 + off, out1); }
      else { *reinterpret_cast<uint4*>(p_r1 + off) = out1; }
    }
  }
}


#ifndef LF_TOUTW90_ACC_TRANSPOSE
#define LF_TOUTW90_ACC_TRANSPOSE 1
#endif
template <int C, bool EVICT = false>
__device__ __forceinline__ void epilogueFinishH(
    const uint32_t (&acc)[C / 8], const uint4 (&t20)[(C / 2) / 32], const uint4 (&p0)[(C / 2) / 32],
    const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q, bool t2b = false) {
  constexpr int NG = (C / 2) / 32;
  const int r1 = r0 + 8;
  const bool v0 = (r0 < L), v1 = (r1 < L);
  const half* t2_r1 = v1 ? (t2 + ((size_t)myI * Lp + r1) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r1 = v1 ? (pair + ((size_t)myI * L + r1) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 t21[NG], p1[NG];
  // R2/R3 dispatch through 448 channels. In a quad, acc[b + 2*j] in lane q
  // holds channels 8*j + 2*q and +1. Transpose those packed pairs once so
  // both inputs and the result stay in vector load/store order.
  constexpr bool TRANSPOSE_ACC = LF_TOUTW90_ACC_TRANSPOSE && C <= 448;
  auto finish = [&](int b, uint4 gate, uint4 residual) {
    const uint4 a = transpose4x4(make_uint4(acc[b], acc[b + 2], acc[b + 4], acc[b + 6]), q);
#if LF_T2_BYTES16
    if (t2b) gate = t2Widen8(gate);
#endif
    return make_uint4(gateAdd2H(residual.x, gate.x, a.x), gateAdd2H(residual.y, gate.y, a.y),
                      gateAdd2H(residual.z, gate.z, a.z), gateAdd2H(residual.w, gate.w, a.w));
  };
#pragma unroll
  for (int gg = 0; gg < NG; ++gg) {
    const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
    if (t2b) {
      t21[gg] = v1 ? t2Load8(t2, ((size_t)myI * Lp + r1) * C, colBase + q * 8 + off) : z4;
      p1[gg] = v1 ? (EVICT ? ldg128Evict(p_r1 + off) : *reinterpret_cast<const uint4*>(p_r1 + off)) : z4;
    } else
#endif
    if constexpr (EVICT) {
      t21[gg] = v1 ? ldg128Evict(t2_r1 + off) : z4;
      p1[gg]  = v1 ? ldg128Evict(p_r1 + off)  : z4;
    } else {
      t21[gg] = v1 ? __ldg(reinterpret_cast<const uint4*>(t2_r1 + off)) : z4;
      p1[gg]  = v1 ? *reinterpret_cast<const uint4*>(p_r1 + off) : z4;
    }
    // Overlap the second row's loads with work on the first. Keep all
    // lanes in the shuffle even when the store is out of bounds.
    if constexpr (TRANSPOSE_ACC) {
      const uint4 out0 = finish(gg * 8, t20[gg], p0[gg]);
      if (v0) {
        if constexpr (EVICT) { stg128Evict(p_r0 + off, out0); }
        else { *reinterpret_cast<uint4*>(p_r0 + off) = out0; }
      }
    }
  }
  if constexpr (TRANSPOSE_ACC) {
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const size_t off = (size_t)gg * 32;
      const uint4 out1 = finish(gg * 8 + 1, t21[gg], p1[gg]);
      if (v1) {
        if constexpr (EVICT) { stg128Evict(p_r1 + off, out1); }
        else { *reinterpret_cast<uint4*>(p_r1 + off) = out1; }
      }
    }
  } else {
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
      const uint4 tg0 = transpose4x4(t2b ? t2Widen8(t20[gg]) : t20[gg], q);
#else
      const uint4 tg0 = transpose4x4(t20[gg], q);
#endif
      const uint4 pg0 = transpose4x4(p0[gg], q);
      uint4 o0;
      o0.x = gateAdd2H(pg0.x, tg0.x, acc[b + 0]);
      o0.y = gateAdd2H(pg0.y, tg0.y, acc[b + 2]);
      o0.z = gateAdd2H(pg0.z, tg0.z, acc[b + 4]);
      o0.w = gateAdd2H(pg0.w, tg0.w, acc[b + 6]);
      const uint4 out0 = transpose4x4(o0, q);
      if (v0) {
        if constexpr (EVICT) { stg128Evict(p_r0 + off, out0); }
        else { *reinterpret_cast<uint4*>(p_r0 + off) = out0; }
      }
    }
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
      const uint4 tg1 = transpose4x4(t2b ? t2Widen8(t21[gg]) : t21[gg], q);
#else
      const uint4 tg1 = transpose4x4(t21[gg], q);
#endif
      const uint4 pg1 = transpose4x4(p1[gg], q);
      uint4 o1;
      o1.x = gateAdd2H(pg1.x, tg1.x, acc[b + 1]);
      o1.y = gateAdd2H(pg1.y, tg1.y, acc[b + 3]);
      o1.z = gateAdd2H(pg1.z, tg1.z, acc[b + 5]);
      o1.w = gateAdd2H(pg1.w, tg1.w, acc[b + 7]);
      const uint4 out1 = transpose4x4(o1, q);
      if (v1) {
        if constexpr (EVICT) { stg128Evict(p_r1 + off, out1); }
        else { *reinterpret_cast<uint4*>(p_r1 + off) = out1; }
      }
    }
  }
}

#endif

template <int C, bool HACC = false, bool LIVE = false>
__global__ void __launch_bounds__(128, 2)
toutW90F16R2K(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, BN = C / 2, W_RING = (C <= 320 ? 3 : 2);
  constexpr bool USE_BURST = LF_TOUT16_BURST && (C <= 384);
  constexpr int A_BYTES = NSL * 8192, W_STG = BN * 64 * 2;
  constexpr int PHASE_A = 16384 + 2 * C * 4;
  constexpr int PHASE_C = W_RING * W_STG;
  constexpr int BAR_O   = A_BYTES + (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sTail = sm + A_BYTES;
  uint8_t* sProd = sTail;
  float* sG      = reinterpret_cast<float*>(sTail + 16384);
  float* sB      = sG + C;
  uint8_t* sW    = sTail;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + (USE_BURST ? NSL : 2);

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int N = LIVE ? p.slabs : NSL;          // (the slabs read: every one, or the live ones)
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  if constexpr (!USE_BURST) {
    for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  }
  if (tid == 0) {
    if constexpr (USE_BURST) {
      static_assert(NSL * 8192 <= PHASE_C, "toutW90F16R2K burst sProd fits in PHASE_C");
      static_assert((NSL + W_RING) * 8 <= 128, "toutW90F16R2K burst barriers");
#pragma unroll
      for (int s = 0; s < NSL; ++s) { mbar_init(bP + s, 1); }
#pragma unroll
      for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
      fence_barrier_init();
#pragma unroll
      for (int s = 0; s < NSL; ++s) {
        if (LIVE && s >= N) break;
        mbar_expect(bP + s, 8192);
        tma_load_3d(sProd + s * 8192, &p.mprod, bP + s, myJ0, myI, s * 64);
      }
    } else {
      mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
#pragma unroll
      for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
      fence_barrier_init();
      mbar_expect(bP + 0, 8192); tma_load_3d(sProd,        &p.mprod, bP + 0, myJ0, myI, 0);
      if (N > 1) { mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64); }
    }
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    if (LIVE && sl >= N) break;
    const int cur = USE_BURST ? sl : (sl & 1);
    const int ph  = USE_BURST ? 0  : ((sl >> 1) & 1);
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
    if constexpr (!USE_BURST) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
      __syncthreads();
      if (tid == 0 && sl + 2 < N) {
        mbar_expect(bP + cur, 8192);
        tma_load_3d(sProd + cur * 8192, &p.mprod, bP + cur, myJ0, myI, (sl + 2) * 64);
      }
    }
  }
  if constexpr (USE_BURST) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < W_RING; ++s) {
        if (LIVE && s >= 2 * N) break;
        mbar_expect(bW + s, W_STG);
        tma_load_2d(sW + s * W_STG, &p.mw, bW + s, (s % N) * 64, (s / N) * BN);
      }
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
    if (LIVE && sl >= N) break;
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4);
      uint32_t r0, r1, r2, r3;
      ldsm_x4(r0, r1, r2, r3, addr);
      const int k0 = sl * 64 + ks * 16 + 2 * q;
      const float2 g0 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.gamma + k0))     : *reinterpret_cast<const float2*>(sG + k0);
      const float2 c0 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.beta  + k0))     : *reinterpret_cast<const float2*>(sB + k0);
      const float2 g1 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.gamma + k0 + 8)) : *reinterpret_cast<const float2*>(sG + k0 + 8);
      const float2 c1 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.beta  + k0 + 8)) : *reinterpret_cast<const float2*>(sB + k0 + 8);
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
  const int r0 = myJ0 + 16 * wiw + g;
  int wTick = 0;
  if constexpr (!USE_BURST) {
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < W_RING; ++s) {
        if (LIVE && s >= 2 * N) break;
        mbar_expect(bW + s, W_STG);
        tma_load_2d(sW + s * W_STG, &p.mw, bW + s, (s % N) * 64, (s / N) * BN);
      }
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    if constexpr (HACC) {
      uint32_t acc[BN / 4];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16NH<BN, 0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16NH<BN, 1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < 2) {
          if constexpr (W_RING == 3) { wgmma_wait<2>(); } else { wgmma_wait<1>(); }
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      uint4 t20[BN / 32], p0[BN / 32];
      epiloguePreloadR0<C, false>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
      wgmma_wait<0>();
      if (nb == 0 && tid == 0) {
#pragma unroll
        for (int e = W_RING - 1; e >= 1; --e) {
          if (LIVE && e > N) continue;
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / N) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < BN / 4; ++i) asm volatile("" : "+r"(acc[i]));
      tr90::reportWideHacc(acc, r0 < p.L, r0 + 8 < p.L, p.pvOvf);
      epilogueFinishH<C>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
    } else {
      float acc[BN / 2];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16N<BN, 0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16N<BN, 1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < 2) {
          if constexpr (W_RING == 3) { wgmma_wait<2>(); } else { wgmma_wait<1>(); }
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      uint4 t20[BN / 32], p0[BN / 32];
      epiloguePreloadR0<C, false>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q);
      wgmma_wait<0>();
      if (nb == 0 && tid == 0) {
#pragma unroll
        for (int e = W_RING - 1; e >= 1; --e) {
          if (LIVE && e > N) continue;
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / N) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
      }
      epilogueFinish<C, false>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, 1.f);
    }
  }
#endif
}
#else
;
#endif


template <int C, bool HACC = false, bool LIVE = false>
__global__ void __launch_bounds__(128, 2)
toutW90F16R3K(const __grid_constant__ Params p)
#if LF_OWN2(5, 8)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, BN = C / 2, W_RING = (C <= 320 ? 3 : 2);
  constexpr bool USE_BURST = LF_TOUT16_BURST && (C <= 384);
  constexpr int A_BYTES = NSL * 8192, W_STG = BN * 64 * 2;
  constexpr int PHASE_A = W_STG + 2 * C * 4;
  constexpr int PHASE_C = W_RING * W_STG;
  static_assert(PHASE_A <= PHASE_C, "toutW90F16R3K sG/sB fits behind sW[0]");
  constexpr int BAR_O   = A_BYTES + PHASE_C;

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sTail = sm + A_BYTES;
  uint8_t* sProd = sTail;
  float* sG      = reinterpret_cast<float*>(sTail + W_STG);
  float* sB      = sG + C;
  uint8_t* sW    = sTail;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + (USE_BURST ? NSL : 2);

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int N = LIVE ? p.slabs : NSL;          // (the slabs read: every one, or the live ones)
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  if constexpr (!USE_BURST) {
    for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  }
  if (tid == 0) {
    if constexpr (USE_BURST) {
      static_assert(NSL * 8192 <= PHASE_C, "toutW90F16R3K burst sProd fits in PHASE_C");
      static_assert((NSL + W_RING) * 8 <= 128, "toutW90F16R3K burst barriers");
#pragma unroll
      for (int s = 0; s < NSL; ++s) { mbar_init(bP + s, 1); }
#pragma unroll
      for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
      fence_barrier_init();
#pragma unroll
      for (int s = 0; s < NSL; ++s) {
        if (LIVE && s >= N) break;
        mbar_expect(bP + s, 8192);
        tma_load_3d(sProd + s * 8192, &p.mprod, bP + s, myJ0, myI, s * 64);
      }
    } else {
      mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
#pragma unroll
      for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
      fence_barrier_init();
      mbar_expect(bP + 0, 8192); tma_load_3d(sProd,        &p.mprod, bP + 0, myJ0, myI, 0);
      if (N > 1) { mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64); }
    }
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    if (LIVE && sl >= N) break;
    const int cur = USE_BURST ? sl : (sl & 1);
    const int ph  = USE_BURST ? 0  : ((sl >> 1) & 1);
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
    if constexpr (!USE_BURST) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
      __syncthreads();
      if (tid == 0) {
        if (sl + 2 < N) {
          mbar_expect(bP + cur, 8192);
          tma_load_3d(sProd + cur * 8192, &p.mprod, bP + cur, myJ0, myI, (sl + 2) * 64);
        } else if (sl == N - 1) {
          mbar_expect(bW + 0, W_STG);
          tma_load_2d(sW, &p.mw, bW + 0, 0, 0);
        }
      }
    }
  }
  if constexpr (USE_BURST) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < W_RING; ++s) {
        if (LIVE && s >= 2 * N) break;
        mbar_expect(bW + s, W_STG);
        tma_load_2d(sW + s * W_STG, &p.mw, bW + s, (s % N) * 64, (s / N) * BN);
      }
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
    if (LIVE && sl >= N) break;
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4);
      uint32_t r0, r1, r2, r3;
      ldsm_x4(r0, r1, r2, r3, addr);
      const int k0 = sl * 64 + ks * 16 + 2 * q;
      const float2 g0 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.gamma + k0))     : *reinterpret_cast<const float2*>(sG + k0);
      const float2 c0 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.beta  + k0))     : *reinterpret_cast<const float2*>(sB + k0);
      const float2 g1 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.gamma + k0 + 8)) : *reinterpret_cast<const float2*>(sG + k0 + 8);
      const float2 c1 = USE_BURST ? __ldg(reinterpret_cast<const float2*>(p.beta  + k0 + 8)) : *reinterpret_cast<const float2*>(sB + k0 + 8);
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
  const int r0 = myJ0 + 16 * wiw + g;
  int wTick = 0;
  if constexpr (!USE_BURST) {
    if (tid == 0) {
#pragma unroll
      for (int s = 1; s < W_RING; ++s) {
        if (LIVE && s >= 2 * N) break;
        mbar_expect(bW + s, W_STG);
        tma_load_2d(sW + s * W_STG, &p.mw, bW + s, (s % N) * 64, (s / N) * BN);
      }
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    uint4 t20[BN / 32], p0[BN / 32];
    if constexpr (HACC) {
      uint32_t acc[BN / 4];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16NH<BN, 0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
      if (LIVE && N == 1) { epiloguePreloadR0<C, false, true>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b); }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        if (ks == N - 1) {
          epiloguePreloadR0<C, false, true>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
        }
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16NH<BN, 1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < 2) {
          if constexpr (W_RING == 3) { wgmma_wait<2>(); } else { wgmma_wait<1>(); }
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      wgmma_wait<0>();
      if (nb == 0 && tid == 0) {
#pragma unroll
        for (int e = W_RING - 1; e >= 1; --e) {
          if (LIVE && e > N) continue;
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / N) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < BN / 4; ++i) asm volatile("" : "+r"(acc[i]));
      tr90::reportWideHacc(acc, r0 < p.L, r0 + 8 < p.L, p.pvOvf);
      epilogueFinishH<C, true>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
    } else {
      float acc[BN / 2];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16N<BN, 0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
      if (LIVE && N == 1) { epiloguePreloadR0<C, false, true>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q); }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        if (ks == N - 1) {
          epiloguePreloadR0<C, false, true>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q);
        }
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16N<BN, 1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < 2) {
          if constexpr (W_RING == 3) { wgmma_wait<2>(); } else { wgmma_wait<1>(); }
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      wgmma_wait<0>();
      if (nb == 0 && tid == 0) {
#pragma unroll
        for (int e = W_RING - 1; e >= 1; --e) {
          if (LIVE && e > N) continue;
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / N) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
      }
      epilogueFinish<C, false, true>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, 1.f);
    }
  }
#endif
}
#else
;
#endif

#if LF_TOUTW90_B128_512
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD> __device__ __forceinline__ void wgmma_f16h_n128(uint32_t (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n" : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]) : "l"(da), "l"(db));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]) : "l"(da), "l"(db));
  }
}

template <int SD> __device__ __forceinline__ void stepF16H128(uint32_t (&acc)[32], uint32_t a0, uint32_t b0) {
  wgmma_fence();
  wgmma_f16h_n128<SD>(acc, desc_sw128(a0), desc_sw128(b0));
  wgmma_f16h_n128<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
  wgmma_f16h_n128<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
  wgmma_f16h_n128<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
  wgmma_commit();
}

template <int C>
__device__ __forceinline__ void epiloguePreloadB128(
    uint4 (&t20)[4], uint4 (&p0)[4],
    const half* __restrict__ t2, const __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q, bool t2b = false) {
  const bool v0 = (r0 < L);
  const half* t2_r0 = v0 ? (t2 + ((size_t)myI * Lp + r0) * C + colBase + q * 8) : nullptr;
  const __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
    if (t2b) {
      t20[gg] = v0 ? t2Load8(t2, ((size_t)myI * Lp + r0) * C, colBase + q * 8 + off) : z4;
      p0[gg]  = v0 ? ldg128Evict(p_r0 + off) : z4;
      continue;
    }
#endif
    t20[gg] = v0 ? ldg128Evict(t2_r0 + off) : z4;
    p0[gg]  = v0 ? ldg128Evict(p_r0 + off)  : z4;
  }
}

template <int C>
__device__ __forceinline__ void epilogueFinishB128(
    const float (&acc)[64], const uint4 (&t20)[4], const uint4 (&p0)[4],
    const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q) {
  const int r1 = r0 + 8;
  const bool v0 = (r0 < L), v1 = (r1 < L);
  const half* t2_r1 = v1 ? (t2 + ((size_t)myI * Lp + r1) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r1 = v1 ? (pair + ((size_t)myI * L + r1) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 t21[4], p1[4];
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const size_t off = (size_t)gg * 32;
    t21[gg] = v1 ? ldg128Evict(t2_r1 + off) : z4;
    p1[gg]  = v1 ? ldg128Evict(p_r1 + off)  : z4;
  }
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const int b = gg * 16;
    const size_t off = (size_t)gg * 32;
    const uint4 tg0 = transpose4x4(t20[gg], q);
    const uint4 pg0 = transpose4x4(p0[gg], q);
    uint4 o0;
    o0.x = gateAdd2(pg0.x, tg0.x, acc[b + 0],  acc[b + 1]);
    o0.y = gateAdd2(pg0.y, tg0.y, acc[b + 4],  acc[b + 5]);
    o0.z = gateAdd2(pg0.z, tg0.z, acc[b + 8],  acc[b + 9]);
    o0.w = gateAdd2(pg0.w, tg0.w, acc[b + 12], acc[b + 13]);
    const uint4 out0 = transpose4x4(o0, q);
    if (v0) stg128Evict(p_r0 + off, out0);
  }
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const int b = gg * 16;
    const size_t off = (size_t)gg * 32;
    const uint4 tg1 = transpose4x4(t21[gg], q);
    const uint4 pg1 = transpose4x4(p1[gg], q);
    uint4 o1;
    o1.x = gateAdd2(pg1.x, tg1.x, acc[b + 2],  acc[b + 3]);
    o1.y = gateAdd2(pg1.y, tg1.y, acc[b + 6],  acc[b + 7]);
    o1.z = gateAdd2(pg1.z, tg1.z, acc[b + 10], acc[b + 11]);
    o1.w = gateAdd2(pg1.w, tg1.w, acc[b + 14], acc[b + 15]);
    const uint4 out1 = transpose4x4(o1, q);
    if (v1) stg128Evict(p_r1 + off, out1);
  }
}

template <int C>
__device__ __forceinline__ void epilogueFinishB128H(
    const uint32_t (&acc)[32], const uint4 (&t20)[4], const uint4 (&p0)[4],
    const half* __restrict__ t2, __nv_bfloat16* __restrict__ pair,
    int myI, int r0, int L, int Lp, int colBase, int q, bool t2b = false) {
  const int r1 = r0 + 8;
  const bool v0 = (r0 < L), v1 = (r1 < L);
  const half* t2_r1 = v1 ? (t2 + ((size_t)myI * Lp + r1) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r0 = v0 ? (pair + ((size_t)myI * L + r0) * C + colBase + q * 8) : nullptr;
  __nv_bfloat16* p_r1 = v1 ? (pair + ((size_t)myI * L + r1) * C + colBase + q * 8) : nullptr;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 t21[4], p1[4];
  auto finish = [&](int b, uint4 gate, uint4 residual) {
    const uint4 a = transpose4x4(make_uint4(acc[b], acc[b + 2], acc[b + 4], acc[b + 6]), q);
#if LF_T2_BYTES16
    if (t2b) gate = t2Widen8(gate);
#endif
    return make_uint4(gateAdd2H(residual.x, gate.x, a.x), gateAdd2H(residual.y, gate.y, a.y),
                      gateAdd2H(residual.z, gate.z, a.z), gateAdd2H(residual.w, gate.w, a.w));
  };
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const size_t off = (size_t)gg * 32;
#if LF_T2_BYTES16
    if (t2b) {
      t21[gg] = v1 ? t2Load8(t2, ((size_t)myI * Lp + r1) * C, colBase + q * 8 + off) : z4;
      p1[gg]  = v1 ? ldg128Evict(p_r1 + off) : z4;
    } else
#endif
    {
      t21[gg] = v1 ? ldg128Evict(t2_r1 + off) : z4;
      p1[gg]  = v1 ? ldg128Evict(p_r1 + off)  : z4;
    }
    const uint4 out0 = finish(gg * 8, t20[gg], p0[gg]);
    if (v0) stg128Evict(p_r0 + off, out0);
  }
#pragma unroll
  for (int gg = 0; gg < 4; ++gg) {
    const size_t off = (size_t)gg * 32;
    const uint4 out1 = finish(gg * 8 + 1, t21[gg], p1[gg]);
    if (v1) stg128Evict(p_r1 + off, out1);
  }
}
#endif

template <int C, bool HACC = false, bool LIVE = false>
__global__ void __launch_bounds__(128, 2)
toutW90F16R3B128K(const __grid_constant__ Params p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(C % 128 == 0, "toutW90F16R3B128K requires C % 128 == 0");
  constexpr int NSL = C / 64, BN = 128, NBLK = C / BN, W_RING = 2;
  constexpr int A_BYTES = NSL * 8192, W_STG = BN * 64 * 2;
  constexpr int PHASE_A = 16384 + 2 * C * 4;
  constexpr int PHASE_C = W_RING * W_STG;
  static_assert(PHASE_A <= PHASE_C, "toutW90F16R3B128K sG/sB fits behind sW[0]");
  constexpr int BAR_O   = A_BYTES + PHASE_C;

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sTail = sm + A_BYTES;
  uint8_t* sProd = sTail;
  float* sG      = reinterpret_cast<float*>(sTail + W_STG);
  float* sB      = sG + C;
  uint8_t* sW    = sTail;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + 2;

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int N = LIVE ? p.slabs : NSL;
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
#pragma unroll
    for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
    fence_barrier_init();
    mbar_expect(bP + 0, 8192); tma_load_3d(sProd, &p.mprod, bP + 0, myJ0, myI, 0);
    if (N > 1) { mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64); }
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    if (LIVE && sl >= N) break;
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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      if (sl + 2 < N) {
        mbar_expect(bP + cur, 8192);
        tma_load_3d(sProd + cur * 8192, &p.mprod, bP + cur, myJ0, myI, (sl + 2) * 64);
      } else if (sl == N - 1) {
        mbar_expect(bW + 0, W_STG);
        tma_load_2d(sW, &p.mw, bW + 0, 0, 0);
      }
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
    if (LIVE && sl >= N) break;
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
  const int r0 = myJ0 + 16 * wiw + g;
  int wTick = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 1; s < W_RING; ++s) {
      if (LIVE && s >= NBLK * N) break;
      mbar_expect(bW + s, W_STG);
      tma_load_2d(sW + s * W_STG, &p.mw, bW + s, (s % N) * 64, (s / N) * BN);
    }
  }
#pragma unroll 1
  for (int nb = 0; nb < NBLK; ++nb) {
    uint4 t20[4], p0[4];
    if constexpr (HACC) {
      uint32_t acc[32];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16H128<0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
      if (LIVE && N == 1) { epiloguePreloadB128<C>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b); }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        if (ks == N - 1) {
          epiloguePreloadB128<C>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
        }
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16H128<1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < NBLK) {
          wgmma_wait<1>();
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      wgmma_wait<0>();
      if (nb + 1 < NBLK && tid == 0) {
        const int oldT = wTick - 1, nxtT = oldT + W_RING;
        if ((nxtT / N) < NBLK) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
        }
      }
      // Keep accumulator reads by the peak reduction after wgmma.wait_group 0.
#pragma unroll
      for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(acc[i]));
      tr90::reportWideHacc(acc, r0 < p.L, r0 + 8 < p.L, p.pvOvf);
      epilogueFinishB128H<C>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, p.t2b);
    } else {
      float acc[64];
      {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16<0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
        ++wTick;
      }
      if (LIVE && N == 1) { epiloguePreloadB128<C>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q); }
#pragma unroll
      for (int ks = 1; ks < NSL; ++ks) {
        if (LIVE && ks >= N) break;
        if (ks == N - 1) {
          epiloguePreloadB128<C>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q);
        }
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        stepF16<1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
        const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
        if (ks >= (W_RING - 1) && (nxtT / N) < NBLK) {
          wgmma_wait<1>();
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
          }
        }
        ++wTick;
      }
      wgmma_wait<0>();
      if (nb + 1 < NBLK && tid == 0) {
        const int oldT = wTick - 1, nxtT = oldT + W_RING;
        if ((nxtT / N) < NBLK) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % N) * 64, (nxtT / N) * BN);
        }
      }
      epilogueFinishB128<C>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q);
    }
  }
#endif
}
#else
;
#endif
#endif

template <int C>
__global__ void __launch_bounds__(128, 2)
toutW90Fp8R2K(const __grid_constant__ Params p)
#if LF_OWN(2)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NSL8 = (C + 127) / 128, BN = C / 2, W_RING = (C <= 384 ? 3 : 2);
  constexpr int A_BYTES = NSL * 8192, A8_BYTES = NSL8 * 8192, W_STG = BN * 128;
  constexpr int PHASE_A = A_BYTES + 16384 + 2 * C * 4;
  constexpr int PHASE_C = A8_BYTES + W_RING * W_STG;
  constexpr int BAR_O   = (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sProd = sm + A_BYTES;
  float* sG      = reinterpret_cast<float*>(sProd + 16384);
  float* sB      = sG + C;
  uint8_t* sW    = sm + A8_BYTES;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + 2;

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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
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
      if (sl < NSL) {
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
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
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
  const int r0 = myJ0 + 16 * wiw + g;
  int wTick = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < W_RING; ++s) {
      mbar_expect(bW + s, W_STG);
      tma_load_2d(sW + s * W_STG, &p.mw, bW + s, s * 128, 0);
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    float acc[BN / 2];
    {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8N<BN, 0>(acc, sA_u, sW_u + (uint32_t)(cur * W_STG));
      ++wTick;
    }
#pragma unroll
    for (int ks = 1; ks < NSL8; ++ks) {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8N<BN, 1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
      const int oldT = wTick - (W_RING - 1), nxtT = oldT + W_RING;
      if (ks >= (W_RING - 1) && (nxtT / NSL8) < 2) {
        if constexpr (W_RING == 3) { wgmma_wait<2>(); } else { wgmma_wait<1>(); }
        if (tid == 0) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * BN);
        }
      }
      ++wTick;
    }
    uint4 t20[BN / 32], p0[BN / 32];
    epiloguePreloadR0<C, true>(t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q);
    wgmma_wait<0>();
    if (nb == 0 && tid == 0) {
#pragma unroll
      for (int e = W_RING - 1; e >= 1; --e) {
        const int oldT = wTick - e, nxtT = oldT + W_RING;
        if ((nxtT / NSL8) < 2) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * BN);
        }
      }
    }
    epilogueFinish<C, true>(acc, t20, p0, p.t2Ptr, p.pPtr, myI, r0, p.L, p.Lp, nb * BN, q, alpha);
  }
#endif
}
#else
;
#endif


// =========================================================================
// V2 2-WG (256 thr, 1 CTA/SM) NBLK=2 (BN=C/2) W_RING=3 Zero-SMEM Epilogue
// =========================================================================
template <int C>
__global__ void __launch_bounds__(256, 1)
toutW90F16V2K(const __grid_constant__ Params p)
#if LF_OWN(2)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, BN = C / 2, W_RING = 3;
  constexpr int A_WG = NSL * 8192, A_TOT = 2 * A_WG, W_STG = BN * 64 * 2;
  constexpr int PHASE_A = 32768 + 2 * C * 4;
  constexpr int PHASE_C = W_RING * W_STG;
  constexpr int BAR_O   = A_TOT + (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sTail = sm + A_TOT;
  uint8_t* sProd = sTail;
  float* sG      = reinterpret_cast<float*>(sTail + 32768);
  float* sB      = sG + C;
  uint8_t* sW    = sTail;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + 4;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int myTile = (int)blockIdx.x * 2 + wg;
  const bool validTile = (myTile < p.tiles);
  const int safeTile = validTile ? myTile : (p.tiles - 1);
  const int myI = safeTile / p.tilesRow, myJ0 = (safeTile % p.tilesRow) * 64;

  for (int i = tid; i < C; i += 256) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { mbar_init(bP + i, 1); }
#pragma unroll
    for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
    fence_barrier_init();
  }
  __syncthreads();

  uint64_t* myBP = bP + wg * 2;
  uint8_t* mySProd = sProd + wg * 16384;
  if (wiw == 0 && lane == 0) {
    mbar_expect(myBP + 0, 8192); tma_load_3d(mySProd,        &p.mprod, myBP + 0, myJ0, myI, 0);
    mbar_expect(myBP + 1, 8192); tma_load_3d(mySProd + 8192, &p.mprod, myBP + 1, myJ0, myI, 64);
  }

  const uint32_t sP_u = smem_u32(mySProd), sA_wg_u = smem_u32(sA + wg * A_WG);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    const int cur = sl & 1, ph = (sl >> 1) & 1;
    mbar_wait(myBP + cur, ph);
    const uint32_t slabP = sP_u + (uint32_t)(cur * 8192);
    const uint32_t slabA = sA_wg_u + (uint32_t)(sl * 8192);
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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (wiw == 0 && lane == 0 && sl + 2 < NSL) {
      mbar_expect(myBP + cur, 8192);
      tma_load_3d(mySProd + cur * 8192, &p.mprod, myBP + cur, myJ0, myI, (sl + 2) * 64);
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
    const uint32_t slabA = sA_wg_u + (uint32_t)(sl * 8192);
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
  int wTick = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < W_RING; ++s) {
      mbar_expect(bW + s, W_STG);
      tma_load_2d(sW + s * W_STG, &p.mw, bW + s, s * 64, 0);
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    float acc[BN / 2];
    {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepF16N<BN, 0>(acc, sA_wg_u, sW_u + (uint32_t)(cur * W_STG));
      ++wTick;
    }
#pragma unroll
    for (int ks = 1; ks < NSL; ++ks) {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepF16N<BN, 1>(acc, sA_wg_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
      const int oldT = wTick - 2, nxtT = oldT + W_RING;
      if (ks >= 2 && (nxtT / NSL) < 2) {
        wgmma_wait<2>();
        __syncthreads();
        if (tid == 0) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL) * 64, (nxtT / NSL) * BN);
        }
      }
      ++wTick;
    }
    wgmma_wait<0>();
    if (nb == 0) {
      __syncthreads();
      if (tid == 0) {
#pragma unroll
        for (int e = 2; e >= 1; --e) {
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / NSL) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL) * 64, (nxtT / NSL) * BN);
          }
        }
      }
    }
    epilogueZeroSmem<C, false>(acc, p.t2Ptr, p.pPtr, myI, myJ0, p.L, p.Lp, validTile, nb * BN, wiw, g, q, 1.f);
  }
#endif
}
#else
;
#endif

template <int C>
__global__ void __launch_bounds__(256, 1)
toutW90Fp8V2K(const __grid_constant__ Params p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NSL8 = (C + 127) / 128, BN = C / 2, W_RING = 3;
  constexpr int A_WG = NSL * 8192, A_TOT = 2 * A_WG, A8_WG = NSL8 * 8192, W_STG = BN * 128;
  constexpr int PHASE_A = A_TOT + 32768 + 2 * C * 4;
  constexpr int PHASE_C = A_WG + A8_WG + W_RING * W_STG;
  constexpr int BAR_O   = (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sProd = sm + A_TOT;
  float* sG      = reinterpret_cast<float*>(sProd + 32768);
  float* sB      = sG + C;
  uint8_t* sW    = sm + A_WG + A8_WG;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW = bP + 4;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int myTile = (int)blockIdx.x * 2 + wg;
  const bool validTile = (myTile < p.tiles);
  const int safeTile = validTile ? myTile : (p.tiles - 1);
  const int myI = safeTile / p.tilesRow, myJ0 = (safeTile % p.tilesRow) * 64;

  for (int i = tid; i < C; i += 256) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { mbar_init(bP + i, 1); }
#pragma unroll
    for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
    fence_barrier_init();
  }
  __syncthreads();

  uint64_t* myBP = bP + wg * 2;
  uint8_t* mySProd = sProd + wg * 16384;
  if (wiw == 0 && lane == 0) {
    mbar_expect(myBP + 0, 8192); tma_load_3d(mySProd,        &p.mprod, myBP + 0, myJ0, myI, 0);
    mbar_expect(myBP + 1, 8192); tma_load_3d(mySProd + 8192, &p.mprod, myBP + 1, myJ0, myI, 64);
  }

  uint8_t* sA_wg = sA + wg * A_WG;
  const uint32_t sP_u = smem_u32(mySProd), sA_wg_u = smem_u32(sA_wg);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    const int cur = sl & 1, ph = (sl >> 1) & 1;
    mbar_wait(myBP + cur, ph);
    const uint32_t slabP = sP_u + (uint32_t)(cur * 8192);
    const uint32_t slabA = sA_wg_u + (uint32_t)(sl * 8192);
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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (wiw == 0 && lane == 0 && sl + 2 < NSL) {
      mbar_expect(myBP + cur, 8192);
      tma_load_3d(mySProd + cur * 8192, &p.mprod, myBP + cur, myJ0, myI, (sl + 2) * 64);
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
      if (sl < NSL) {
        const uint32_t slabA = sA_wg_u + (uint32_t)(sl * 8192);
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
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
      }
      if (sl8 == 0 && half2 == 0) { asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory"); }
      uint8_t* dst = sA_wg + sl8 * 8192;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t col0 = (uint32_t)(half2 * 64 + ks * 16 + 2 * q);
        const uint32_t oA0 = swz128(rl, col0), oA1 = swz128(rl, col0 + 8);
        *reinterpret_cast<uint16_t*>(dst + oA0) = (uint16_t)(e0[ks] & 0xffffu);
        *reinterpret_cast<uint16_t*>(dst + oA1) = (uint16_t)(e0[ks] >> 16);
        *reinterpret_cast<uint16_t*>(dst + oA0 + 1024) = (uint16_t)(e1[ks] & 0xffffu);
        *reinterpret_cast<uint16_t*>(dst + oA1 + 1024) = (uint16_t)(e1[ks] >> 16);
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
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
      mbar_expect(bW + s, W_STG);
      tma_load_2d(sW + s * W_STG, &p.mw, bW + s, s * 128, 0);
    }
  }
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    float acc[BN / 2];
    {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8N<BN, 0>(acc, sA_wg_u, sW_u + (uint32_t)(cur * W_STG));
      ++wTick;
    }
#pragma unroll
    for (int ks = 1; ks < NSL8; ++ks) {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      stepFp8N<BN, 1>(acc, sA_wg_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * W_STG));
      const int oldT = wTick - 2, nxtT = oldT + W_RING;
      if (ks >= 2 && (nxtT / NSL8) < 2) {
        wgmma_wait<2>();
        __syncthreads();
        if (tid == 0) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, W_STG);
          tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * BN);
        }
      }
      ++wTick;
    }
    wgmma_wait<0>();
    if (nb == 0) {
      __syncthreads();
      if (tid == 0) {
#pragma unroll
        for (int e = 2; e >= 1; --e) {
          const int oldT = wTick - e, nxtT = oldT + W_RING;
          if ((nxtT / NSL8) < 2) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, W_STG);
            tma_load_2d(sW + rslot * W_STG, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * BN);
          }
        }
      }
    }
    epilogueZeroSmem<C, true>(acc, p.t2Ptr, p.pPtr, myI, myJ0, p.L, p.Lp, validTile, nb * BN, wiw, g, q, alpha);
  }
#endif
}
#else
;
#endif


// =========================================================================
// FP8 e4m3 wide-pair triangle output (CTA_SM=2, 112 KB SMEM at C=512, 104 KB at C=384)
// =========================================================================
template <int C, bool T2_E8 = false, bool LIVE = false>
__global__ void __launch_bounds__(128, 2)
toutW90Fp8K(const __grid_constant__ Params p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NSL8 = (C + 127) / 128, NBLK = (C + 127) / 128, W_RING = 3;
  constexpr int A_BYTES = NSL * 8192, A8_BYTES = NSL8 * 8192;
  constexpr bool TMA_OPT = (LF_TOUT8_TMA != 0);
  constexpr int T2_BYTES = (TMA_OPT && T2_E8) ? 8192 : 16384;
  constexpr int P_PING   = (TMA_OPT && T2_E8 && C <= 384) ? 2 : 1;
  constexpr int PHASE_A  = A_BYTES + 16384 + 2 * C * 4;
  constexpr int PHASE_C  = A8_BYTES + W_RING * 16384 + T2_BYTES + P_PING * 16384;
  constexpr int BAR_O    = (PHASE_A > PHASE_C ? PHASE_A : PHASE_C);

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA    = sm;
  uint8_t* sProd = sm + A_BYTES;
  float* sG      = reinterpret_cast<float*>(sProd + 16384);
  float* sB      = sG + C;

  uint8_t* sW  = sm + A8_BYTES;
  uint8_t* sT2 = sW + W_RING * 16384;
  uint8_t* sP0 = sT2 + T2_BYTES;

  uint64_t* bP  = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* bW  = bP + 2;
  uint64_t* bTP = bW + W_RING;
  // (the product ring: slots 0-1 at sProd, the rest past phase A's own bytes and below BAR_O - which phase C's weights,
  // gate and pair take only after the last slab is read)
  constexpr int PA_END = (PHASE_A + 1023) / 1024 * 1024;
  constexpr int NXS = LF_TOUT_PR ? (BAR_O - PA_END) / 8192 : 0;
#ifndef LF_TOUT_PRMAX
#define LF_TOUT_PRMAX 16
#endif
  constexpr int NP0 = 2 + NXS < NSL ? 2 + NXS : NSL;
  constexpr int NP = NP0 < LF_TOUT_PRMAX ? NP0 : (LF_TOUT_PRMAX < 2 ? 2 : LF_TOUT_PRMAX);
  static_assert(NP >= 2 && 6 + (NP - 2) <= 16, "toutW90Fp8K product ring barriers");
  uint8_t* sPX = sm + PA_END;
  uint64_t* bX = bTP + 1;

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int N = LIVE ? p.slabs : NSL, N8 = LIVE ? (p.slabs + 1) / 2 : NSL8;          // (the slabs read: every one, or the live ones)
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  auto ld2Last = [&](void* dst, const CUtensorMap* mw_, uint64_t* bar, int c0, int c1) {
    if constexpr (TMA_OPT) tma_load_2d_hint(dst, mw_, bar, c0, c1, evictLastPolTma());
    else tma_load_2d(dst, mw_, bar, c0, c1);
  };

  for (int i = tid; i < C; i += 128) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
#pragma unroll
    for (int s = 0; s < W_RING; ++s) { mbar_init(bW + s, 1); }
    mbar_init(bTP, 1);
#pragma unroll
    for (int s = 2; s < NP; ++s) { mbar_init(bX + (s - 2), 1); }
    fence_barrier_init();
    mbar_expect(bP + 0, 8192); tma_load_3d(sProd,        &p.mprod, bP + 0, myJ0, myI, 0);
    if (N > 1) { mbar_expect(bP + 1, 8192); tma_load_3d(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64); }
#pragma unroll
    for (int s = 2; s < NP; ++s) {
      if (LIVE && s >= N) break;
      mbar_expect(bX + (s - 2), 8192); tma_load_3d(sPX + (s - 2) * 8192, &p.mprod, bX + (s - 2), myJ0, myI, s * 64);
    }
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < NSL; ++sl) {
    if (LIVE && sl >= N) break;
    const int cur = sl % NP, ph = (sl / NP) & 1;
    mbar_wait(cur < 2 ? bP + cur : bX + (cur - 2), ph);
    const uint32_t slabP = cur < 2 ? sP_u + (uint32_t)(cur * 8192) : smem_u32(sPX) + (uint32_t)((cur - 2) * 8192);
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
    if (sl + NP < N) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
    __syncthreads();   // (kept with no refill left too: without it ptxas serialises phase C's wgmma at 320 - C7511 - and the kernel is 1% slower)
    if (sl + NP < N) {
      if (tid == 0) {
        uint64_t* bc = cur < 2 ? bP + cur : bX + (cur - 2);
        mbar_expect(bc, 8192);
        tma_load_3d(cur < 2 ? sProd + cur * 8192 : sPX + (cur - 2) * 8192, &p.mprod, bc, myJ0, myI, (sl + NP) * 64);
      }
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
    if (LIVE && sl8 >= N8) break;
    uint32_t e0[4], e1[4];
#pragma unroll
    for (int half2 = 0; half2 < 2; ++half2) {
      const int sl = sl8 * 2 + half2;
      if (LIVE ? sl < N : sl < NSL) {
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
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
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
      if (LIVE && s >= N8 * NBLK) break;
      mbar_expect(bW + s, 16384);
      ld2Last(sW + s * 16384, &p.mw, bW + s, (s % N8) * 128, (s / N8) * 128);
    }
  }
  for (int nb = 0; nb < NBLK; ++nb) {
    const bool fullBlk = (nb * 128 + 64 < C);
    uint8_t* sP = sP0 + ((P_PING == 2) ? ((nb & 1) * 16384) : 0);
    if (tid == 0) {
      mbar_expect(bTP, fullBlk ? (T2_E8 ? 24576u : 32768u) : (T2_E8 ? 12288u : 16384u));
      if constexpr (TMA_OPT) {
        tma_load_3d(sT2, &p.mt2, bTP, nb * 128, myJ0, myI);
        if (fullBlk) { tma_load_3d(sT2 + (T2_E8 ? 4096 : 8192), &p.mt2, bTP, nb * 128 + 64, myJ0, myI); }
        if (nb > 0) {
          if constexpr (P_PING == 2) { asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory"); }
          else { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
        }
        tma_load_3d(sP, &p.mp, bTP, nb * 128, myJ0, myI);
        if (fullBlk) { tma_load_3d(sP + 8192, &p.mp, bTP, nb * 128 + 64, myJ0, myI); }
      } else {
        if (nb > 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
        tma_load_3d(sT2,        &p.mt2, bTP, nb * 128,      myJ0, myI);
        if (fullBlk) { tma_load_3d(sT2 + (T2_E8 ? 4096 : 8192), &p.mt2, bTP, nb * 128 + 64, myJ0, myI); }
        tma_load_3d(sP,         &p.mp,  bTP, nb * 128,      myJ0, myI);
        if (fullBlk) { tma_load_3d(sP + 8192,  &p.mp,  bTP, nb * 128 + 64, myJ0, myI); }
      }
    }
    float acc[64];
    constexpr bool TAIL = LF_TRI_KTAIL && (C & 127) != 0;            // (320/448: the last K chunk and the last N block half zero fill)
    const bool tailN = TAIL && nb == NBLK - 1;
#if LF_HOPPER_NO_SERIAL_WAITS2
    if constexpr (!LIVE && (C == 320 || C == 448)) {
      auto runFixedK = [&](auto tailNTag) __attribute__((always_inline)) {
        constexpr bool TN = decltype(tailNTag)::value;
        auto stepK = [&](auto ksTag) __attribute__((always_inline)) {
          constexpr int KS = decltype(ksTag)::value;
          const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
          mbar_wait(bW + cur, ph);
          const uint32_t aK = sA_u + (uint32_t)(KS * 8192), wK = sW_u + (uint32_t)(cur * 16384);
          constexpr bool TK = TAIL && (KS == NSL8 - 1);
          constexpr int SD = (KS == 0) ? 0 : 1;
          if constexpr (TN) {
            if constexpr (TK) { stepFp8X<SD, 2, true>(acc, aK, wK); }
            else              { stepFp8X<SD, 4, true>(acc, aK, wK); }
          } else {
            if constexpr (TK) { stepFp8X<SD, 2, false>(acc, aK, wK); }
            else              { stepFp8<SD>(acc, aK, wK); }
          }
          if constexpr (KS >= 2) {
            const int oldT = wTick - 2, nxtT = oldT + W_RING;
            if ((nxtT / NSL8) < NBLK) {
              wgmma_wait<2>();
              if (tid == 0) {
                const int rslot = oldT % W_RING;
                mbar_expect(bW + rslot, 16384);
                ld2Last(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % NSL8) * 128, (nxtT / NSL8) * 128);
              }
            }
          }
          ++wTick;
        };
        stepK(std::integral_constant<int, 0>{});
        stepK(std::integral_constant<int, 1>{});
        if constexpr (NSL8 > 2) { stepK(std::integral_constant<int, 2>{}); }
        if constexpr (NSL8 > 3) { stepK(std::integral_constant<int, 3>{}); }
        wgmma_wait<0>();
      };
      if (tailN) { runFixedK(std::true_type{}); }
      else       { runFixedK(std::false_type{}); }
    } else
#endif
    {
    {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      const bool tail0 = LIVE && LF_TRI_KTAIL && N == 1;      // (one live slab: half a K chunk)
      if (LIVE && tail0) { if (tailN) stepFp8X<0, 2, true>(acc, sA_u, sW_u + (uint32_t)(cur * 16384)); else stepFp8X<0, 2, false>(acc, sA_u, sW_u + (uint32_t)(cur * 16384)); }
      else if (tailN) stepFp8X<0, 4, true>(acc, sA_u, sW_u + (uint32_t)(cur * 16384));
      else       stepFp8<0>(acc, sA_u, sW_u + (uint32_t)(cur * 16384));
      ++wTick;
    }
#if LF_HOPPER_NO_SERIAL_WAITS
    // For C==320 with LIVE (p.slabs < 5 -> N <= 4 -> N8 <= 2), ks can only be 1 and ks>=2 is impossible:
    // eliminating the runtime loop and dead wait<2> branch avoids ptxas C7511 serialization at REG:96.
    if constexpr (LIVE && C == 320) {
      if (N8 > 1) {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        const uint32_t aK = sA_u + 8192u, wK = sW_u + (uint32_t)(cur * 16384);
        const bool tailK = LF_TRI_KTAIL && (N & 1);
        if (tailN) { if (tailK) stepFp8X<1, 2, true>(acc, aK, wK);  else stepFp8X<1, 4, true>(acc, aK, wK); }
        else       { if (tailK) stepFp8X<1, 2, false>(acc, aK, wK); else stepFp8<1>(acc, aK, wK); }
        ++wTick;
      }
    } else {
      for (int ks = 1; ks < N8; ++ks) {
        const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
        mbar_wait(bW + cur, ph);
        const uint32_t aK = sA_u + (uint32_t)(ks * 8192), wK = sW_u + (uint32_t)(cur * 16384);
        const bool tailK = LIVE ? LF_TRI_KTAIL && (N & 1) && ks == N8 - 1 : TAIL && ks == NSL8 - 1;
        if (tailN) { if (tailK) stepFp8X<1, 2, true>(acc, aK, wK);  else stepFp8X<1, 4, true>(acc, aK, wK); }
        else       { if (tailK) stepFp8X<1, 2, false>(acc, aK, wK); else stepFp8<1>(acc, aK, wK); }
        const int oldT = wTick - 2, nxtT = oldT + W_RING;
        if (ks >= 2 && (nxtT / N8) < NBLK) {
          wgmma_wait<2>();
          if (tid == 0) {
            const int rslot = oldT % W_RING;
            mbar_expect(bW + rslot, 16384);
            ld2Last(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % N8) * 128, (nxtT / N8) * 128);
          }
        }
        ++wTick;
      }
    }
#else
    for (int ks = 1; ks < N8; ++ks) {
      const int cur = wTick % W_RING, ph = (wTick / W_RING) & 1;
      mbar_wait(bW + cur, ph);
      const uint32_t aK = sA_u + (uint32_t)(ks * 8192), wK = sW_u + (uint32_t)(cur * 16384);
      const bool tailK = LIVE ? LF_TRI_KTAIL && (N & 1) && ks == N8 - 1 : TAIL && ks == NSL8 - 1;
      if (tailN) { if (tailK) stepFp8X<1, 2, true>(acc, aK, wK);  else stepFp8X<1, 4, true>(acc, aK, wK); }
      else       { if (tailK) stepFp8X<1, 2, false>(acc, aK, wK); else stepFp8<1>(acc, aK, wK); }
      const int oldT = wTick - 2, nxtT = oldT + W_RING;
      if (ks >= 2 && (nxtT / N8) < NBLK) {
        wgmma_wait<2>();
        if (tid == 0) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, 16384);
          ld2Last(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % N8) * 128, (nxtT / N8) * 128);
        }
      }
      ++wTick;
    }
#endif
    wgmma_wait<0>();
    }
    if (tid == 0) {
#pragma unroll
      for (int e = 2; e >= 1; --e) {
        if (LIVE && e > N8) continue;
        const int oldT = wTick - e, nxtT = oldT + W_RING;
        if ((nxtT / N8) < NBLK) {
          const int rslot = oldT % W_RING;
          mbar_expect(bW + rslot, 16384);
          ld2Last(sW + rslot * 16384, &p.mw, bW + rslot, (nxtT % N8) * 128, (nxtT / N8) * 128);
        }
      }
    }
    mbar_wait(bTP, nb & 1);
#pragma unroll
    for (int c8 = 0; c8 < 16; ++c8) {
      if (!fullBlk && c8 >= 8) break;
      const uint32_t off = (uint32_t)(c8 >> 3) * 8192u + swz128(rl, (uint32_t)((c8 & 7) * 16)) + 4u * q;
      float2 ga, gb;
      if constexpr (T2_E8) {
        const uint32_t toff = (uint32_t)(c8 >> 3) * 4096u + rl * 64u + (uint32_t)((c8 & 7) * 8) + 2u * q;
        const uint16_t ea = *reinterpret_cast<const uint16_t*>(sT2 + toff);
        const uint16_t eb = *reinterpret_cast<const uint16_t*>(sT2 + toff + 512u);
        uint32_t ha, hb;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(ha) : "h"(ea));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hb) : "h"(eb));
        ga = __half22float2(*reinterpret_cast<const __half2*>(&ha));
        gb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
      } else {
        ga = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off));
        gb = __half22float2(*reinterpret_cast<const __half2*>(sT2 + off + 1024));
      }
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
      if (fullBlk) { tma_store_3d(&p.mp, sP + 8192, nb * 128 + 64, myJ0, myI); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (tid == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}
#else
;
#endif

#if LF_TOUTW90_TIN8
// =========================================================================
// Fused outgoing toutW90Fp8K + incoming tinw90W40KStmK (C = 320, K_out <= 128; T2_E8)
// 512 threads: WG0 TMA producer (32 regs) + WG1..WG3 consumers (160 regs, 192 rows/CTA).
// Keeps updated BF16 pair in SMEM (sPair[3]) across outgoing epilogue and
// incoming LayerNorm, eliminating the full BF16 pair HBM read of tri.in.
// Zero-sAtmp register transpose, cross-iteration sProd prefetch behind Phase 2B,
// per-nb sPair barriers, and Phase-2A sWin[1] prefetch into [180..220K].
// Phase 2B streams 40 KiB pre-swizzled weights in 1 cp.async.bulk op,
// overlaps WGMMA(tt+1) with stmatrix.x4 + STG.128 / SW64 TMA gate stores.
// =========================================================================
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void wg_sync(int wg) {
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
template <int N> __device__ __forceinline__ void fenceF_fuse(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void wgmma_fp8_n128_z(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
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
}
#endif

template <int C> struct LayFuse {
  static constexpr int NW = 3, NTH = 128 * (NW + 1);
  static constexpr int K_FULL = C / 128, NSL = C / 64, NSL8 = (C + 127) / 128, NBLK = NSL8;
  static constexpr int NAB = C / 32, NT = NAB + NSL8;
  static constexpr int W_STG_OUT = 2;
  static constexpr int W_STG_IN  = 2;
  static constexpr int SLOT_IN   = 128 * C;          // 40 KiB
  static constexpr int A_IN_WG   = K_FULL * 8192 + 4096; // 20 KiB
  static constexpr int PAIR_WG   = NSL * 8192;       // 40 KiB
  // 3-WG C=320 layout (K_out <= 128, i.e., slabs <= 2, 192 rows/CTA matching tinw90W40KStmK<320,3>):
  // Region 0 [0..60K]:
  //   Phase 1A/1B: sAout[3] (24K: 8K/WG at [0..24K]) + sWout[2] (32K: 2x16K at [24..56K])
  //   Phase 2A/2B: sAin[3]  (60K: 20K/WG at [0..60K], SW128 + SW64 tail)
  // Region 1 [60K..220K] (160K overlay):
  //   Phase 1A: sProd[3] (48K: [84..132K], prefetched during Phase 2B of it-1! ZERO sAtmp!) + sT2[3] ([180..204K])
  //   Phase 1B: sPair[3] (120K: [60..180K], split per-nb!) + sT2[3] (24K: [180..204K])
  //   Phase 2A: sPair[3] read-only + mp TMA store ([60..180K]), OVERLAPPED with sWin[1] prefetch at [180..220K]!
  //   Phase 2B: sOa[3] ([60..84K]) + sProd(it+1) prefetch ([84..132K]) + sWin[0..1] ([140..220K], power-of-2!)
  // Tail [220K..226K]: bars (512B) + sLnSc/sLnOf (2560B) + sGamma/sBeta (2560B) -> 230,912 B <= 232,448 B!
  static constexpr int TAIL_O = NW * A_IN_WG;                  // 61,440 (60 KiB)
  static constexpr int OVERLAY = NW * PAIR_WG + SLOT_IN;       // 163,840 (160 KiB)
  static constexpr int BAR_O  = TAIL_O + OVERLAY;              // 225,280 (220 KiB)
  static constexpr int LN_O   = BAR_O + 512;
  static constexpr int GB_O   = LN_O + 2 * C * 4;
  static constexpr int SMEM   = GB_O + 2 * C * 4;
  static_assert(C == 320 && NW == 3 && (2 * SLOT_IN + NW * 8192 + NW * 16384) <= OVERLAY && SMEM <= 232448, "toutTinW90Fp8K NW=3 SMEM");
};

template <int C, int N_OUT>
__global__ void __launch_bounds__(LayFuse<C>::NTH, 1)
toutTinW90Fp8K(const __grid_constant__ ParamsFuse p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayFuse<C>;
  constexpr int NW = L::NW, NTH = L::NTH;
  constexpr int K_FULL = L::K_FULL, NSL = L::NSL, NBLK = L::NBLK, NAB = L::NAB, NT = L::NT;
  constexpr int W_STG_OUT = L::W_STG_OUT, W_STG_IN = L::W_STG_IN, SLOT_IN = L::SLOT_IN;
  constexpr bool TAIL = LF_TRI_KTAIL && ((C & 127) != 0);

  const int tid = threadIdx.x;
  // In-kernel tail zeroing of aIn & bIn rows j=L..Lp-1 (eliminates 2x cudaMemset2DAsync launches; 0 work when L == Lp!)
  if (p.Lp > p.L) {
    const int liveCh = C - p.idleIn * 32;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const size_t tailVecsPerCh = ((size_t)(p.Lp - p.L) * (size_t)p.Lp) >> 4;
    const size_t totalVecs = (size_t)liveCh * tailVecsPerCh;
    const size_t offB = (size_t)p.L * (size_t)p.Lp;
    for (size_t idx = (size_t)blockIdx.x * (size_t)NTH + (size_t)tid; idx < totalVecs; idx += (size_t)gridDim.x * (size_t)NTH) {
      const size_t ch = idx / tailVecsPerCh;
      const size_t v  = idx - ch * tailVecsPerCh;
      const size_t at = ch * (size_t)p.cs + offB + (v << 4);
      stg128Evict(p.aIn + at, z4);
      stg128Evict(p.bIn + at, z4);
    }
  }

  extern __shared__ __align__(1024) uint8_t sm[];
  // Contiguous sWin[2] at [140..220K] (sTail + 80K):
  //   slot 0 -> [140..180K], slot 1 -> [180..220K] (disjoint from sPair [60..180K]!)
  //   sOa0   -> [60..84K]  (sTail + 0, 3x8K)
  //   sProd0 -> [84..132K] (sTail + 24K, 3x16K, disjoint from Phase 2B sOa + sWin!)
  constexpr int O_PROD = 0, O_PRODE = 6, O_WOF = 7, O_WOE = 9, O_TPF = 11, O_T2E = 14;
  constexpr int O_PF0 = 17, O_PF1 = 20, O_PF2 = 23, O_P1BD = 26, O_P2AD = 27, O_WIF = 28, O_WIE = 30, O_IF = 32;
  uint64_t* const bars = reinterpret_cast<uint64_t*>(sm + L::BAR_O);

  const int group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int items = (p.tiles + NW - 1) / NW;
  const int count = items > (int)blockIdx.x ? (items - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (count <= 0) { return; }

  if (tid < C) {
    float* const sLnSc  = reinterpret_cast<float*>(sm + L::LN_O);
    float* const sGamma = reinterpret_cast<float*>(sm + L::GB_O);
    sLnSc[tid] = p.lnSc[tid]; sLnSc[C + tid] = p.lnOf[tid];
    sGamma[tid] = p.gamma[tid]; sGamma[C + tid] = p.beta[tid];
  }
  if (tid == 0) {
    for (int i = 0; i < NW * 2; ++i) { mbar_init(bars + O_PROD + i, 1); }
    mbar_init(bars + O_PRODE, NW);
    for (int i = 0; i < W_STG_OUT; ++i) { mbar_init(bars + O_WOF + i, 1); mbar_init(bars + O_WOE + i, 4 * NW); }
    for (int i = 0; i < NW; ++i) {
      mbar_init(bars + O_TPF + i, 1); mbar_init(bars + O_T2E + i, 1);
      mbar_init(bars + O_PF0 + i, 1); mbar_init(bars + O_PF1 + i, 1); mbar_init(bars + O_PF2 + i, 1);
    }
    mbar_init(bars + O_P1BD, NW);
    mbar_init(bars + O_P2AD, NW);
    for (int i = 0; i < W_STG_IN; ++i) { mbar_init(bars + O_WIF + i, 1); mbar_init(bars + O_WIE + i, 4 * NW); }
    mbar_init(bars + O_IF, NW);
    fence_barrier_init();
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mt2In));
  }
  __syncthreads();

  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid == 0) {
      const uint64_t polLast = evictLastPolTma();
      uint8_t* const sWout  = sm + NW * 8192;
      uint8_t* const sTail  = sm + L::TAIL_O;
      uint8_t* const sProd0 = sTail + NW * 8192;
      uint8_t* const sPair0 = sTail;
      uint8_t* const sT2_0  = sTail + NW * L::PAIR_WG;
      const uint32_t sWin_u0 = smem_u32(sTail + 2 * SLOT_IN);
      const int liveInP = NAB - p.idleIn;
      const int nlInP   = NT - p.idleIn;
      uint32_t wOutIdx = 0;
      int t2EmptyPh = 0;
      uint32_t wPh0 = 0u, wPh1 = 0u;
      bool wU0 = false, wU1 = false;

      auto issueProd = [&](int iterIdx) {
        const int bTile = ((int)blockIdx.x + iterIdx * (int)gridDim.x) * NW;
#pragma unroll
        for (int sl = 0; sl < N_OUT; ++sl) {
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            const int tw = bTile + w;
            const int j = tw / p.tilesRow, i0 = (tw % p.tilesRow) * 64;
            mbar_expect(bars + O_PROD + w * 2 + sl, 8192u);
            tma_load_3d(sProd0 + (w * 2 + sl) * 8192, &p.mprod, bars + O_PROD + w * 2 + sl, i0, j, sl * 64);
          }
        }
      };

      // Burst mprod for it=0 immediately (it>=1 is prefetched during Phase 2B of it-1!)
      issueProd(0);

      for (int it = 0; it < count; ++it) {
        if (it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
        const int baseTile = ((int)blockIdx.x + it * (int)gridDim.x) * NW;
        auto tileJI = [&](int w, int& j, int& i0) {
          // All three read maps end at j=L. A spare group loads zeros
          // through TMA and still issues the same barrier transactions.
          const int tw = baseTile + w;
          j = tw / p.tilesRow;
          i0 = (tw % p.tilesRow) * 64;
        };

        // Prefetch Wout(nb=0, 1) into [24..56K] and sT2(nb=0) into [180..204K] DURING Phase 1A!
        auto issueWout = [&](int nb) {
          const uint32_t st = wOutIdx & 1u, cyc = wOutIdx >> 1;
          if (cyc > 0) { mbar_wait(bars + O_WOE + st, (cyc - 1) & 1u); }
          mbar_expect(bars + O_WOF + st, 16384u);
          tma_load_2d_hint(sWout + st * 16384, &p.mwOut, bars + O_WOF + st, 0, nb * 128, polLast);
          ++wOutIdx;
        };
        auto issueT2 = [&](int nb, bool fullBlk) {
          const uint32_t bytes = fullBlk ? 8192u : 4096u;
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            int j, i0; tileJI(w, j, i0);
            mbar_expect(bars + O_TPF + w, bytes);
            tma_load_3d(sT2_0 + w * 8192, &p.mt2, bars + O_TPF + w, nb * 128, j, i0);
            if (fullBlk) { tma_load_3d(sT2_0 + w * 8192 + 4096, &p.mt2, bars + O_TPF + w, nb * 128 + 64, j, i0); }
          }
        };
        issueWout(0);
        issueWout(1);
        issueT2(0, true);

        // Wait until consumers finish ldsm_x4_t reading sProd [84..132K] (~15 cycles into it!)
        mbar_wait(bars + O_PRODE, it & 1);

        // Burst sPair[0..2] SPLIT PER-nb (nb=0 first so WGs start updatePair after 48 KiB instead of 120 KiB!)
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int j, i0; tileJI(w, j, i0);
          mbar_expect(bars + O_PF0 + w, 16384u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 0 * 8192, &p.mp, bars + O_PF0 + w, 0, j, i0);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 1 * 8192, &p.mp, bars + O_PF0 + w, 64, j, i0);
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int j, i0; tileJI(w, j, i0);
          mbar_expect(bars + O_PF1 + w, 16384u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 2 * 8192, &p.mp, bars + O_PF1 + w, 128, j, i0);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 3 * 8192, &p.mp, bars + O_PF1 + w, 192, j, i0);
        }
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          int j, i0; tileJI(w, j, i0);
          mbar_expect(bars + O_PF2 + w, 8192u);
          tma_load_3d(sPair0 + w * L::PAIR_WG + 4 * 8192, &p.mp, bars + O_PF2 + w, 256, j, i0);
        }
        // Issue Wout(nb=2) + sT2(nb=1, 2)
        issueWout(2);
#pragma unroll
        for (int nb = 1; nb < NBLK; ++nb) {
#pragma unroll
          for (int w = 0; w < NW; ++w) { mbar_wait(bars + O_T2E + w, t2EmptyPh & 1); }
          ++t2EmptyPh;
          issueT2(nb, nb * 128 + 64 < C);
        }

        auto issueWinSlot = [&](int tt) {
          const int t = tt < liveInP ? tt : tt + p.idleIn;
          if ((tt & 1) == 0) {
            if (wU1) { mbar_wait(bars + O_WIE + 1, wPh1 ^ 1u); }
            mbar_expect(bars + O_WIF + 1, (uint32_t)SLOT_IN);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                         :: "r"(sWin_u0 + (uint32_t)SLOT_IN), "l"(p.wIn40k + (size_t)t * SLOT_IN),
                            "r"((uint32_t)SLOT_IN), "r"(smem_u32(bars + O_WIF + 1)), "l"(polLast) : "memory");
            wPh1 ^= 1u; wU1 = true;
          } else {
            if (wU0) { mbar_wait(bars + O_WIE + 0, wPh0 ^ 1u); }
            mbar_expect(bars + O_WIF + 0, (uint32_t)SLOT_IN);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                         :: "r"(sWin_u0), "l"(p.wIn40k + (size_t)t * SLOT_IN),
                            "r"((uint32_t)SLOT_IN), "r"(smem_u32(bars + O_WIF + 0)), "l"(polLast) : "memory");
            wPh0 ^= 1u; wU0 = true;
          }
        };

        // Wait until Phase 1B finishes reading sT2 [180..204K] -> IMMEDIATELY prefetch sWin(tt=0) into slot 1 [180..220K] during Phase 2A!
        mbar_wait(bars + O_P1BD, it & 1);
        if (nlInP > 0) { issueWinSlot(0); }

        // Wait until all 3 consumers finish Phase 2A (sPair read + mp TMA store read done, sAin ready)
        mbar_wait(bars + O_P2AD, it & 1);

        // Phase 2B: stream remaining 40 KiB pre-swizzled Win tiles into 2-stage ring
        for (int tt = 1; tt < nlInP; ++tt) {
          issueWinSlot(tt);
        }

        // Cross-iteration prefetch: load sProd of it+1 into [84..132K] completely hidden behind last WGMMAs + epilogue of it!
        if (it + 1 < count) { issueProd(it + 1); }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, wiw = wt >> 5, lane = wt & 31;
  const int LIVE_IN = NAB - p.idleIn;
  const int NL_in   = NT - p.idleIn;

  auto slotAB = [](int w, int v) { return 64 * w + (v ^ (w & 1) ^ ((w & 2) << 1)); };
  auto unpackAB = [](uint4 v) {
    return make_uint4(__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420),
                      __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531));
  };

  uint32_t wOutIdx = 0;
  int tpFullPh = 0;
  uint32_t cPh0 = 0u, cPh1 = 0u;

  for (int it = 0; it < count; ++it) {
    const int myTile = ((int)blockIdx.x + it * (int)gridDim.x) * NW + wg;
    const bool validTile = (myTile < p.tiles);
    const int safeTile = validTile ? myTile : (p.tiles - 1);
    const int myJ = safeTile / p.tilesRow, myI0 = (safeTile % p.tilesRow) * 64;

    // -----------------------------------------------------------------
    // Phase 1A: Zero-sAtmp register transpose of mprod (N_OUT slabs) + CenterNorm -> E4M3 sAout[wg] (8 KiB)
    // -----------------------------------------------------------------
    {
      const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
      const uint32_t rl = (uint32_t)(16 * wiw + g);
      uint8_t* const mySAout = sm + wg * 8192;
      const uint32_t sProd_u = smem_u32(sm + L::TAIL_O + NW * 8192 + wg * 16384);
      const float* const sGamma = reinterpret_cast<const float*>(sm + L::GB_O);
      const float* const sBeta  = sGamma + C;
      const float invC = 1.f / (float)C;
      const float scA = p.scA;
      uint32_t rx[N_OUT][4][4];
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int sl = 0; sl < N_OUT; ++sl) {
        mbar_wait(bars + O_PROD + wg * 2 + sl, it & 1);
        const uint32_t slabP = sProd_u + (uint32_t)(sl * 8192);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t chunk = 2 * wiw + (m & 1);
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
          rx[sl][ks][0] = r0; rx[sl][ks][1] = r1; rx[sl][ks][2] = r2; rx[sl][ks][3] = r3;
        }
      }
      // Immediately release sProd [84..132K] so Producer starts bursting sPair[0..2] BEFORE reduction + quantization!
      wg_sync(wg);
      if (wt == 0) { mbar_arrive(bars + O_PRODE); }

#pragma unroll
      for (int sl = 0; sl < N_OUT; ++sl) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const float a0 = bflo(rx[sl][ks][0]), a1 = bfhi(rx[sl][ks][0]), a2 = bflo(rx[sl][ks][2]), a3 = bfhi(rx[sl][ks][2]);
          const float b0 = bflo(rx[sl][ks][1]), b1 = bfhi(rx[sl][ks][1]), b2 = bflo(rx[sl][ks][3]), b3 = bfhi(rx[sl][ks][3]);
          sa += (a0 + a1) + (a2 + a3);
          sb += (b0 + b1) + (b2 + b3);
          va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * invC, mB = sb * invC;
      const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f) * scA;
      const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f) * scA;

#pragma unroll
      for (int half2 = 0; half2 < 2; ++half2) {
        uint32_t e0[4], e1[4];
        if constexpr (N_OUT == 2) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint32_t r0 = rx[half2][ks][0], r1 = rx[half2][ks][1], r2 = rx[half2][ks][2], r3 = rx[half2][ks][3];
            const int k0 = half2 * 64 + ks * 16 + 2 * q;
            const float2 g0 = *reinterpret_cast<const float2*>(sGamma + k0);
            const float2 c0 = *reinterpret_cast<const float2*>(sBeta  + k0);
            const float2 g1 = *reinterpret_cast<const float2*>(sGamma + k0 + 8);
            const float2 c1 = *reinterpret_cast<const float2*>(sBeta  + k0 + 8);
            const uint16_t a0 = packE8x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
            const uint16_t a1 = packE8x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
            const uint16_t b0 = packE8x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
            const uint16_t b1 = packE8x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
            e0[ks] = (uint32_t)a0 | ((uint32_t)a1 << 16);
            e1[ks] = (uint32_t)b0 | ((uint32_t)b1 << 16);
          }
        } else {
          if (half2 == 0) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
              const uint32_t r0 = rx[0][ks][0], r1 = rx[0][ks][1], r2 = rx[0][ks][2], r3 = rx[0][ks][3];
              const int k0 = ks * 16 + 2 * q;
              const float2 g0 = *reinterpret_cast<const float2*>(sGamma + k0);
              const float2 c0 = *reinterpret_cast<const float2*>(sBeta  + k0);
              const float2 g1 = *reinterpret_cast<const float2*>(sGamma + k0 + 8);
              const float2 c1 = *reinterpret_cast<const float2*>(sBeta  + k0 + 8);
              const uint16_t a0 = packE8x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
              const uint16_t a1 = packE8x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
              const uint16_t b0 = packE8x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
              const uint16_t b1 = packE8x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
              e0[ks] = (uint32_t)a0 | ((uint32_t)a1 << 16);
              e1[ks] = (uint32_t)b0 | ((uint32_t)b1 << 16);
            }
          } else {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
          }
        }
        // Wait until all 3 WGs have finished reading sAin [0..60K] of it-1 before writing mySAout [0..24K]
        if (half2 == 0 && it > 0) { mbar_wait(bars + O_IF, (it - 1) & 1); }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const uint32_t col0 = (uint32_t)(half2 * 64 + ks * 16 + 2 * q);
          const uint32_t oA0 = swz128(rl, col0), oA1 = swz128(rl, col0 + 8);
          *reinterpret_cast<uint16_t*>(mySAout + oA0) = (uint16_t)(e0[ks] & 0xffffu);
          *reinterpret_cast<uint16_t*>(mySAout + oA1) = (uint16_t)(e0[ks] >> 16);
          *reinterpret_cast<uint16_t*>(mySAout + oA0 + 1024) = (uint16_t)(e1[ks] & 0xffffu);
          *reinterpret_cast<uint16_t*>(mySAout + oA1 + 1024) = (uint16_t)(e1[ks] >> 16);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wg_sync(wg);
    }

    // -----------------------------------------------------------------
    // Phase 1B: Wout WGMMA (single k-chunk, double-buffered sWout) + per-nb residual update into sPair[wg]
    // -----------------------------------------------------------------
    {
      const int g = lane >> 2, q = lane & 3;
      const uint32_t rl = (uint32_t)(16 * wiw + g);
      const uint32_t sAout_u = smem_u32(sm + wg * 8192);
      const uint32_t sWout_u = smem_u32(sm + NW * 8192);
      uint8_t* const mySPair = sm + L::TAIL_O + wg * L::PAIR_WG;
      uint8_t* const myST2   = sm + L::TAIL_O + NW * L::PAIR_WG + wg * 8192;
      const float alphaOut = 1.f / (p.scA * scaleOf(p.mxBitsOut));
      constexpr bool tailK = (LF_TRI_KTAIL && N_OUT == 1);
      for (int nb = 0; nb < NBLK; ++nb) {
        const bool fullBlk = (nb < K_FULL);
        const bool tailN = TAIL && !fullBlk;
        const uint32_t st = wOutIdx & 1u, ph = (wOutIdx >> 1) & 1u;
        mbar_wait(bars + O_WOF + st, ph);
        const uint32_t wK = sWout_u + st * 16384u;
        float acc[64];
#if LF_HOPPER_NO_SERIAL_WAITS2
        if constexpr (tailK) {
          if (tailN) { stepFp8X<0, 2, true>(acc, sAout_u, wK); wgmma_wait<0>(); }
          else       { stepFp8X<0, 2, false>(acc, sAout_u, wK); wgmma_wait<0>(); }
        } else {
          if (tailN) { stepFp8X<0, 4, true>(acc, sAout_u, wK); wgmma_wait<0>(); }
          else       { stepFp8<0>(acc, sAout_u, wK); wgmma_wait<0>(); }
        }
        fenceF_fuse(acc);
#else
        if constexpr (tailK) {
          if (tailN) { stepFp8X<0, 2, true>(acc, sAout_u, wK); } else { stepFp8X<0, 2, false>(acc, sAout_u, wK); }
        } else {
          if (tailN) { stepFp8X<0, 4, true>(acc, sAout_u, wK); } else { stepFp8<0>(acc, sAout_u, wK); }
        }
        wgmma_wait<0>();
        fenceF_fuse(acc);
#endif
        if (lane == 0) { mbar_arrive(bars + O_WOE + st); }
        ++wOutIdx;

        if (nb == 0) { mbar_wait(bars + O_PF0 + wg, it & 1); }
        else if (nb == 1) { mbar_wait(bars + O_PF1 + wg, it & 1); }
        else { mbar_wait(bars + O_PF2 + wg, it & 1); }
        mbar_wait(bars + O_TPF + wg, tpFullPh & 1);
        ++tpFullPh;
        uint8_t* sP = mySPair + nb * 16384;
#pragma unroll
        for (int c8 = 0; c8 < 16; ++c8) {
          if (!fullBlk && c8 >= 8) { break; }
          const uint32_t off = (uint32_t)(c8 >> 3) * 8192u + swz128(rl, (uint32_t)((c8 & 7) * 16)) + 4u * q;
          const uint32_t toff = (uint32_t)(c8 >> 3) * 4096u + rl * 64u + (uint32_t)((c8 & 7) * 8) + 2u * q;
          const uint16_t ea = *reinterpret_cast<const uint16_t*>(myST2 + toff);
          const uint16_t eb = *reinterpret_cast<const uint16_t*>(myST2 + toff + 512u);
          uint32_t ha, hb;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(ha) : "h"(ea));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hb) : "h"(eb));
          const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&ha));
          const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
          uint32_t* r1 = r0 + 8 * 128 / 4;
          const uint32_t x0 = *r0, x1 = *r1;
          *r0 = packB(bflo(x0) + acc[4 * c8 + 0] * alphaOut * sigmH(ga.x),
                      bfhi(x0) + acc[4 * c8 + 1] * alphaOut * sigmH(ga.y));
          *r1 = packB(bflo(x1) + acc[4 * c8 + 2] * alphaOut * sigmH(gb.x),
                      bfhi(x1) + acc[4 * c8 + 3] * alphaOut * sigmH(gb.y));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_sync(wg);
        if (wt == 0) {
          if (nb + 1 < NBLK) { mbar_arrive(bars + O_T2E + wg); }
          if (validTile) {
            tma_store_3d(&p.mp, sP, nb * 128, myJ, myI0);
            if (fullBlk) { tma_store_3d(&p.mp, sP + 8192, nb * 128 + 64, myJ, myI0); }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      }
      if (wt == 0) { mbar_arrive(bars + O_P1BD); }
      mbar_wait(bars + O_P1BD, it & 1);
    }

    // -----------------------------------------------------------------
    // Phase 2A: Incoming LayerNorm directly from sPair[wg] -> compact sAin[wg] (SW128 + SW64 tail)
    // (Overlaps BOTH mp TMA store AND producer sWin(tt=0) prefetch into slot 1 [180..220K]!)
    // -----------------------------------------------------------------
    {
      const int rowInW = lane >> 3, sub = lane & 7;
      const uint32_t sPair_u = smem_u32(sm + L::TAIL_O + wg * L::PAIR_WG);
      const uint32_t sAin_u  = smem_u32(sm + wg * L::A_IN_WG);
      const uint32_t sA64_u  = sAin_u + (uint32_t)(K_FULL * 8192);
      const float* const sLnSc = reinterpret_cast<const float*>(sm + L::LN_O);
      const float* const sLnOf = sLnSc + C;
      const float invC = 1.f / (float)C;
#pragma unroll 1
      for (int r4 = 0; r4 < 16; r4 += 4) {
        const uint32_t trow = (uint32_t)(16 * wiw + r4 + rowInW);
        const bool ok = (myI0 + (int)trow < p.L);
        uint4 raw[NSL];
        const uint32_t swOff = swz128(trow, (uint32_t)(sub * 16));
#pragma unroll
        for (int sl = 0; sl < NSL; ++sl) {
          if (ok) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(raw[sl].x), "=r"(raw[sl].y), "=r"(raw[sl].z), "=r"(raw[sl].w)
                         : "r"(sPair_u + (uint32_t)(sl * 8192) + swOff));
          } else {
            raw[sl] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        float sm1 = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL; ++sl) {
          const uint32_t w[4] = { raw[sl].x, raw[sl].y, raw[sl].z, raw[sl].w };
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = bflo(w[k]), v1 = bfhi(w[k]);
            sm1 += v0 + v1;
            ss = fmaf(v0, v0, fmaf(v1, v1, ss));
          }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          sm1 += __shfl_xor_sync(0xffffffffu, sm1, o);
          ss  += __shfl_xor_sync(0xffffffffu, ss, o);
        }
        const float mean = sm1 * invC;
        const float rstd = ok ? rsqrtf(fmaxf(ss * invC - mean * mean, 0.f) + 1e-5f) : 0.f;
        const float nmr = -mean * rstd;
        const uint32_t base128 = (trow * 128u + (uint32_t)sub * 8u) ^ ((trow & 7u) << 4);
#pragma unroll
        for (int sl = 0; sl < NSL; ++sl) {
          uint32_t q0 = 0u, q1 = 0u;
          if (ok) {
            const int ch = sl * 64 + (sub << 3);
            const float4 g0 = *reinterpret_cast<const float4*>(sLnSc + ch);
            const float4 g1 = *reinterpret_cast<const float4*>(sLnSc + ch + 4);
            const float4 b0 = *reinterpret_cast<const float4*>(sLnOf + ch);
            const float4 b1 = *reinterpret_cast<const float4*>(sLnOf + ch + 4);
            auto q2 = [&](uint32_t bf, float ga, float gb, float ba, float bb) -> uint32_t {
              return (uint32_t)packE8x2(fmaf(fmaf(bflo(bf), rstd, nmr), ga, ba) * 16.f,
                                        fmaf(fmaf(bfhi(bf), rstd, nmr), gb, bb) * 16.f);
            };
            q0 = q2(raw[sl].x, g0.x, g0.y, b0.x, b0.y) | (q2(raw[sl].y, g0.z, g0.w, b0.z, b0.w) << 16);
            q1 = q2(raw[sl].z, g1.x, g1.y, b1.x, b1.y) | (q2(raw[sl].w, g1.z, g1.w, b1.z, b1.w) << 16);
          }
          const uint32_t addr = (sl < 2 * K_FULL)
              ? (sAin_u + (uint32_t)(sl >> 1) * 8192u + (base128 ^ ((uint32_t)(sl & 1) * 64u)))
              : (sA64_u + trow * 64u + (((uint32_t)sub * 8u) ^ (((trow >> 1) & 3u) << 4)));
          asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" :: "r"(addr), "r"(q0), "r"(q1) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      wg_sync(wg);
      if (wt == 0) {
        if (validTile) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
        mbar_arrive(bars + O_P2AD);
      }
    }

    // -----------------------------------------------------------------
    // Phase 2B: Incoming Win W40K WGMMA (3 WGs = 192 rows/CTA!) overlapped with stmatrix.x4 + SW64 TMA gate store
    // -----------------------------------------------------------------
    {
      const int g = lane >> 2;
      const uint32_t sAin_u  = smem_u32(sm + wg * L::A_IN_WG);
      const uint32_t sA64_u  = sAin_u + (uint32_t)(K_FULL * 8192);
      const uint32_t sWin_u  = smem_u32(sm + L::TAIL_O + 2 * SLOT_IN);
      uint16_t* const mySOa  = reinterpret_cast<uint16_t*>(sm + L::TAIL_O + wg * 8192);
      const float invIn = 1.f / (16.f * scaleOf(p.mxBitsIn));
      const int gi0 = myI0 + 16 * wiw + g, gi1 = gi0 + 8;
      const float m0 = (gi0 < p.L) ? (p.mask ? __ldg(p.mask + (size_t)gi0 * p.L + myJ) : 1.f) : 0.f;
      const float m1 = (gi1 < p.L) ? (p.mask ? __ldg(p.mask + (size_t)gi1 * p.L + myJ) : 1.f) : 0.f;
      bool t2Pending = false;
      float acc[64];

      auto issueIn = [&](int ttIn) {
        const uint32_t s = (uint32_t)((ttIn & 1) ^ 1);
        if (s == 1u) { mbar_wait(bars + O_WIF + 1, cPh1); cPh1 ^= 1u; }
        else { mbar_wait(bars + O_WIF + 0, cPh0); cPh0 ^= 1u; }
        wgmma_fence();
#pragma unroll
        for (int ks = 0; ks < K_FULL; ++ks) {
          const uint32_t aK = sAin_u + (uint32_t)(ks * 8192);
          const uint32_t wK = sWin_u + s * (uint32_t)SLOT_IN + (uint32_t)(ks * 16384);
          if (ks == 0) {
            wgmma_fp8_n128_z(acc, desc_sw128(aK), desc_sw128(wK));
          } else {
            wgmma_fp8_n128<1>(acc, desc_sw128(aK), desc_sw128(wK));
          }
          wgmma_fp8_n128<1>(acc, desc_sw128(aK + 32u), desc_sw128(wK + 32u));
          wgmma_fp8_n128<1>(acc, desc_sw128(aK + 64u), desc_sw128(wK + 64u));
          wgmma_fp8_n128<1>(acc, desc_sw128(aK + 96u), desc_sw128(wK + 96u));
        }
        {
          const uint32_t wK = sWin_u + s * (uint32_t)SLOT_IN + (uint32_t)(K_FULL * 16384);
          wgmma_fp8_n128<1>(acc, desc_sw64(sA64_u),       desc_sw64(wK));
          wgmma_fp8_n128<1>(acc, desc_sw64(sA64_u + 32u), desc_sw64(wK + 32u));
        }
        wgmma_commit();
      };
      auto retireIn = [&](int ttIn) {
        wgmma_wait<0>();
        fenceF_fuse(acc);
        if (lane == 0) { mbar_arrive(bars + O_WIE + (uint32_t)((ttIn & 1) ^ 1)); }
      };

      auto epilogueIn = [&](int tt, auto&& mid, auto&& post) {
        const int t = tt < LIVE_IN ? tt : tt + p.idleIn;
        if (t < NAB) {
          uint32_t r[8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int u = 4 * (h * 8 + j);
              const uint32_t a = (uint32_t)packE8x2(acc[u]     * invIn * sigmH(acc[u + 16] * invIn) * m0,
                                                    acc[u + 2] * invIn * sigmH(acc[u + 18] * invIn) * m1);
              const uint32_t b = (uint32_t)packE8x2(acc[u + 1] * invIn * sigmH(acc[u + 17] * invIn) * m0,
                                                    acc[u + 3] * invIn * sigmH(acc[u + 19] * invIn) * m1);
              r[4 * h + j] = a | (b << 16);
            }
          }
          mid();
          if (validTile) {
            uint4* vec = reinterpret_cast<uint4*>(mySOa + (tt & 1) * 2048);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t dst = smem_u32(vec + slotAB(wiw, h * 32 + lane));
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(dst), "r"(r[4 * h]), "r"(r[4 * h + 1]), "r"(r[4 * h + 2]), "r"(r[4 * h + 3]) : "memory");
            }
            wg_sync(wg);
            const int abCh = wt >> 2, abW16 = wt & 3;
            const int colI = myI0 + abW16 * 16;
            if (colI < p.Lp) {
              const size_t at = (size_t)(t * 32 + abCh) * (size_t)p.cs + (size_t)myJ * (size_t)p.Lp + (size_t)colI;
              stg128Evict(p.aIn + at, unpackAB(vec[slotAB(abW16, 2 * abCh)]));
              stg128Evict(p.bIn + at, unpackAB(vec[slotAB(abW16, 2 * abCh + 1)]));
            }
          }
          post();
        } else {
          const int c0 = (t - NAB) * 128;
          uint32_t o[2][8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (c0 + 64 * h < C) {
#pragma unroll
              for (int c = 0; c < 8; c += 2) {
                const int cc = 8 * h + c;
                const uint32_t eA0 = (uint32_t)packE8x2(acc[4 * cc] * invIn, acc[4 * cc + 1] * invIn);
                const uint32_t eB0 = (uint32_t)packE8x2(acc[4 * cc + 2] * invIn, acc[4 * cc + 3] * invIn);
                const uint32_t eA1 = (uint32_t)packE8x2(acc[4 * (cc + 1)] * invIn, acc[4 * (cc + 1) + 1] * invIn);
                const uint32_t eB1 = (uint32_t)packE8x2(acc[4 * (cc + 1) + 2] * invIn, acc[4 * (cc + 1) + 3] * invIn);
                o[h][c]     = eA0 | (eA1 << 16);
                o[h][c + 1] = eB0 | (eB1 << 16);
              }
            }
          }
          mid();
          if (validTile) {
            if (t2Pending) {
              if (wt == 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
              wg_sync(wg);
              t2Pending = false;
            } else if (tt == LIVE_IN && LIVE_IN > 0) {
              wg_sync(wg);
            }
            const int m = lane >> 3, r8 = lane & 7;
            const int srow = 16 * wiw + r8 + 8 * (m & 1);
            const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              if (c0 + 64 * h < C) {
                const uint32_t sb = smem_u32(mySOa) + (uint32_t)(h * 4096);
#pragma unroll
                for (int c2 = 0; c2 < 2; ++c2) {
                  const uint32_t gran = (uint32_t)(2 * c2 + (m >> 1));
                  const uint32_t at = (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
                  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                               :: "r"(sb + at), "r"(o[h][4 * c2]), "r"(o[h][4 * c2 + 1]),
                                  "r"(o[h][4 * c2 + 2]), "r"(o[h][4 * c2 + 3]) : "memory");
                }
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_sync(wg);
            if (wt == 0) {
              tma_store_3d(&p.mt2In, mySOa, c0, myJ, myI0);
              if (c0 + 64 < C) { tma_store_3d(&p.mt2In, reinterpret_cast<uint8_t*>(mySOa) + 4096, c0 + 64, myJ, myI0); }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            t2Pending = true;
          }
          post();
        }
      };

      if (NL_in > 0) {
        issueIn(0);
        retireIn(0);
#pragma unroll 1
        for (int tt = 0; tt < NL_in - 1; ++tt) { epilogueIn(tt, [&] { issueIn(tt + 1); }, [&] { retireIn(tt + 1); }); }
        epilogueIn(NL_in - 1, [] {}, [] {});
      }
      if (t2Pending && wt == 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      wg_sync(wg);
      if (wt == 0) { mbar_arrive(bars + O_IF); }
    }
  }
  if (wt == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}
#else
;
#endif
#endif

#if LF_TOUTW90_3CTA
// 3-CTA/SM (65 KiB SMEM, 384 threads/SM, +50% occupancy & HBM/TMA MLP over 2-CTA toutW90Fp8K)
// for live-pruned K <= 128 (p.slabs <= 2, N8 == 1) at C=320/448 with T2_E8=true.
// sW [33K..65K] is disjoint from Phase A [0..33K] -> Wout(0,1) prefetched at kernel init!
// sP(0) prefetched into [16K..32K] right after Phase A transpose, before CenterNorm!
template <int C>
__global__ void __launch_bounds__(128, 3)
toutW90Fp8K3Cta(const __grid_constant__ Params p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NBLK = (C + 127) / 128;
  constexpr bool TAIL = LF_TRI_KTAIL && (C & 127) != 0;
  constexpr int W_O = 33 * 1024;           // 33,792 B (1024B-aligned, disjoint from Phase A [0..33K])
  constexpr int BAR_O = W_O + 32768;       // 66,560 B (total 66,624 B -> 3 CTAs/SM = 199,872 <= 232,448)

  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* const sA    = sm;               // [0..16K] -> sA8 [0..8K] + sT2 [8K..16K]
  uint8_t* const sProd = sm + 16384;       // [16K..32K] -> sP [16K..32K]
  float* const sG      = reinterpret_cast<float*>(sm + 32768);
  float* const sB      = sG + 128;
  uint8_t* const sW    = sm + W_O;         // [33K..65K]: 2x16K double-buffered Wout
  uint8_t* const sT2   = sm + 8192;
  uint8_t* const sP    = sm + 16384;

  uint64_t* const bP   = reinterpret_cast<uint64_t*>(sm + BAR_O);
  uint64_t* const bW   = bP + 2;
  uint64_t* const bTP  = bW + 2;
  uint64_t* const bP0  = bTP + 1;

  const int tid = threadIdx.x, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int N = p.slabs; // 1 or 2
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const int myI = tile / p.tilesRow, myJ0 = (tile % p.tilesRow) * 64;

  const uint64_t polFirst = evictFirstPolTma(), polLast = evictLastPolTma();
  sG[tid] = p.gamma[tid];
  sB[tid] = p.beta[tid];
  if (tid == 0) {
    mbar_init(bP + 0, 1); mbar_init(bP + 1, 1);
    mbar_init(bW + 0, 1); mbar_init(bW + 1, 1);
    mbar_init(bTP, 1); mbar_init(bP0, 1);
    fence_barrier_init();
    mbar_expect(bP + 0, 8192u);
    tma_load_3d_hint(sProd, &p.mprod, bP + 0, myJ0, myI, 0, polFirst);
    if (N > 1) {
      mbar_expect(bP + 1, 8192u);
      tma_load_3d_hint(sProd + 8192, &p.mprod, bP + 1, myJ0, myI, 64, polFirst);
    }
    // Prefetch Wout(nb=0, 1) into disjoint [33K..65K] during Phase A!
    mbar_expect(bW + 0, 16384u);
    tma_load_2d_hint(sW, &p.mw, bW + 0, 0, 0, polLast);
    mbar_expect(bW + 1, 16384u);
    tma_load_2d_hint(sW + 16384, &p.mw, bW + 1, 0, 128, polLast);
  }
  __syncthreads();

  const uint32_t sP_u = smem_u32(sProd), sA_u = smem_u32(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
    if (sl >= N) break;
    mbar_wait(bP + sl, 0);
    const uint32_t slabP = sP_u + (uint32_t)(sl * 8192);
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
      const uint32_t chunk = 2 * wiw + (m & 1);
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
      const float a0 = bflo(r0), a1 = bfhi(r0), a2 = bflo(r2), a3 = bfhi(r2);
      const float b0 = bflo(r1), b1 = bfhi(r1), b2 = bflo(r3), b3 = bfhi(r3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      stsm_x4(slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), r0, r1, r2, r3);
    }
  }
  __syncthreads();
  // sProd [16K..32K] is now dead! Prefetch sP(nb=0) into [16K..32K] during CenterNorm!
  if (tid == 0) {
    mbar_expect(bP0, 16384u);
    tma_load_3d_hint(sP,        &p.mp, bP0, 0,  myJ0, myI, polFirst);
    tma_load_3d_hint(sP + 8192, &p.mp, bP0, 64, myJ0, myI, polFirst);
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
  for (int half2 = 0; half2 < 2; ++half2) {
    uint32_t e0[4], e1[4];
    if (half2 < N) {
      const uint32_t slabA = sA_u + (uint32_t)(half2 * 8192);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        uint32_t r0, r1, r2, r3;
        ldsm_x4(r0, r1, r2, r3, slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4));
        const int k0 = half2 * 64 + ks * 16 + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        const uint16_t a0 = packE8x2(fmaf((bflo(r0) - mA) * rA, g0.x, c0.x * scA), fmaf((bfhi(r0) - mA) * rA, g0.y, c0.y * scA));
        const uint16_t a1 = packE8x2(fmaf((bflo(r2) - mA) * rA, g1.x, c1.x * scA), fmaf((bfhi(r2) - mA) * rA, g1.y, c1.y * scA));
        const uint16_t b0 = packE8x2(fmaf((bflo(r1) - mB) * rB, g0.x, c0.x * scA), fmaf((bfhi(r1) - mB) * rB, g0.y, c0.y * scA));
        const uint16_t b1 = packE8x2(fmaf((bflo(r3) - mB) * rB, g1.x, c1.x * scA), fmaf((bfhi(r3) - mB) * rB, g1.y, c1.y * scA));
        e0[ks] = (uint32_t)a0 | ((uint32_t)a1 << 16);
        e1[ks] = (uint32_t)b0 | ((uint32_t)b1 << 16);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) { e0[ks] = 0u; e1[ks] = 0u; }
    }
    if (half2 == 0) { __syncthreads(); }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t col0 = (uint32_t)(half2 * 64 + ks * 16 + 2 * q);
      const uint32_t oA0 = swz128(rl, col0), oA1 = swz128(rl, col0 + 8);
      *reinterpret_cast<uint16_t*>(sA + oA0) = (uint16_t)(e0[ks] & 0xffffu);
      *reinterpret_cast<uint16_t*>(sA + oA1) = (uint16_t)(e0[ks] >> 16);
      *reinterpret_cast<uint16_t*>(sA + oA0 + 1024) = (uint16_t)(e1[ks] & 0xffffu);
      *reinterpret_cast<uint16_t*>(sA + oA1 + 1024) = (uint16_t)(e1[ks] >> 16);
    }
    if (half2 == 1) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }   // (each thread's own writes, before the barrier)
    __syncthreads();
  }

  const uint32_t sW_u = smem_u32(sW);
  const float alpha = 1.f / (scA * scaleOf(p.mxBits));
  const bool tailK = (LF_TRI_KTAIL && N == 1);

  auto runNb = [&](auto nbTag) {
    constexpr int NB = decltype(nbTag)::value;
    constexpr bool fullBlk = (NB * 128 + 64 < C);
    constexpr bool tailN = TAIL && (NB == NBLK - 1);
    constexpr int cur = NB & 1;
    constexpr int wPh = (NB >> 1) & 1;
    if (tid == 0) {
      if constexpr (NB == 0) {
        mbar_expect(bTP, 8192u);
        tma_load_3d_hint(sT2,        &p.mt2, bTP, 0,  myJ0, myI, polFirst);
        tma_load_3d_hint(sT2 + 4096, &p.mt2, bTP, 64, myJ0, myI, polFirst);
      } else {
        mbar_expect(bTP, fullBlk ? 24576u : 12288u);
        tma_load_3d_hint(sT2, &p.mt2, bTP, NB * 128, myJ0, myI, polFirst);
        if constexpr (fullBlk) { tma_load_3d_hint(sT2 + 4096, &p.mt2, bTP, NB * 128 + 64, myJ0, myI, polFirst); }
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        tma_load_3d_hint(sP, &p.mp, bTP, NB * 128, myJ0, myI, polFirst);
        if constexpr (fullBlk) { tma_load_3d_hint(sP + 8192, &p.mp, bTP, NB * 128 + 64, myJ0, myI, polFirst); }
      }
    }
    mbar_wait(bW + cur, wPh);
    float acc[64];
    const uint32_t wK = sW_u + (uint32_t)(cur * 16384);
#if LF_HOPPER_NO_SERIAL_WAITS2
    if (tailK) {
      stepFp8X<0, 2, tailN>(acc, sA_u, wK);
      wgmma_wait<0>();
    } else if constexpr (tailN) {
      stepFp8X<0, 4, true>(acc, sA_u, wK);
      wgmma_wait<0>();
    } else {
      stepFp8<0>(acc, sA_u, wK);
      wgmma_wait<0>();
    }
#else
    if (tailK) {
      stepFp8X<0, 2, tailN>(acc, sA_u, wK);
    } else if constexpr (tailN) {
      stepFp8X<0, 4, true>(acc, sA_u, wK);
    } else {
      stepFp8<0>(acc, sA_u, wK);
    }
    wgmma_wait<0>();
#endif
    if constexpr (NB + 2 < NBLK) {
      if (tid == 0) {
        mbar_expect(bW + cur, 16384u);
        tma_load_2d_hint(sW + cur * 16384, &p.mw, bW + cur, 0, (NB + 2) * 128, polLast);
      }
    }
    if constexpr (NB == 0) { mbar_wait(bP0, 0); }
    mbar_wait(bTP, NB & 1);
#pragma unroll
    for (int c8 = 0; c8 < (fullBlk ? 16 : 8); ++c8) {
      const uint32_t off = (uint32_t)(c8 >> 3) * 8192u + swz128(rl, (uint32_t)((c8 & 7) * 16)) + 4u * q;
      const uint32_t toff = (uint32_t)(c8 >> 3) * 4096u + rl * 64u + (uint32_t)((c8 & 7) * 8) + 2u * q;
      const uint16_t ea = *reinterpret_cast<const uint16_t*>(sT2 + toff);
      const uint16_t eb = *reinterpret_cast<const uint16_t*>(sT2 + toff + 512u);
      uint32_t ha, hb;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(ha) : "h"(ea));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hb) : "h"(eb));
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&ha));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + acc[4 * c8 + 0] * alpha * sigmH(ga.x), bfhi(x0) + acc[4 * c8 + 1] * alpha * sigmH(ga.y));
      *r1 = packB(bflo(x1) + acc[4 * c8 + 2] * alpha * sigmH(gb.x), bfhi(x1) + acc[4 * c8 + 3] * alpha * sigmH(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      tma_store_3d(&p.mp, sP, NB * 128, myJ0, myI);
      if constexpr (fullBlk) { tma_store_3d(&p.mp, sP + 8192, NB * 128 + 64, myJ0, myI); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  };
  runNb(std::integral_constant<int, 0>{});
  runNb(std::integral_constant<int, 1>{});
  runNb(std::integral_constant<int, 2>{});
  if constexpr (NBLK > 3) { runNb(std::integral_constant<int, 3>{}); }
  if (tid == 0) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}
#else
;
#endif
#endif

// =========================================================================
// Exact FP16 wide-pair triangle output (CTA_SM=2, 112 KB SMEM at C=512, 96 KB at C=384)
// =========================================================================
template <int C>
__global__ void __launch_bounds__(128, 2)
toutW90F16K(const __grid_constant__ Params p)
#if LF_OWN(2)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int NSL = C / 64, NBLK = (C + 127) / 128, W_RING = 2;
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
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (the slot's ldmatrix reads before its TMA refill - CZ)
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
      if (nb * 128 + sub * 64 >= C) break;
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
#else
;
#endif
#if defined(LF_TOUTW90_TU)
#define TW90_API
#else
#define TW90_API inline
#endif

TW90_API void launchPackW8TU(const half* Wout, uint8_t* w8, unsigned* mx, int C, cudaStream_t stream) {
  const size_t e = (size_t)C * (size_t)C;
  absMaxK<<<256, 256, 0, stream>>>(Wout, mx, e);
  packW8K<<<(unsigned)((e + 255) / 256), 256, 0, stream>>>(Wout, w8, C, mx);
}

// f(true_type) where some of the product's planes are idle, else f(false_type): the plain form
template <class F> static void withLive(bool live, F&& f) { if (live) f(std::true_type{}); else f(std::false_type{}); }

template <int C>
static void launchF16Impl(int variant, bool hacc, const Params& p, cudaStream_t stream) {
#if LF_TOUTW90_B128_512
  if constexpr (C == 512) {
    if (variant == 4) {
      constexpr int sm = (C / 64) * 8192 + 2 * 128 * 64 * 2 + 128;
      if (hacc) {
        withLive(p.slabs < C / 64, [&](auto live) {
          constexpr bool LV = decltype(live)::value;
          static LF_TLS bool a = false;
          lf_tu::setSmemOnce((toutW90F16R3B128K<C, true, LV>), a, (size_t)sm, "toutw90::toutW90F16R3B128K<H>");
          toutW90F16R3B128K<C, true, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
        });
      } else {
        withLive(p.slabs < C / 64, [&](auto live) {
          constexpr bool LV = decltype(live)::value;
          static LF_TLS bool a = false;
          lf_tu::setSmemOnce((toutW90F16R3B128K<C, false, LV>), a, (size_t)sm, "toutw90::toutW90F16R3B128K");
          toutW90F16R3B128K<C, false, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
        });
      }
      return;
    }
  }
#endif
  // The aligned narrow widths use R3 for 384, R2 for 320 and 448.
  // C=512 uses the B128 form above or the common unaligned fallback.
  if constexpr (C == 384) if (variant == 3) {
    constexpr int BN = C / 2, W_RING = (C <= 320 ? 3 : 2);
    constexpr int sm = (C / 64) * 8192 + W_RING * BN * 64 * 2 + 128;
    if (hacc) {
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90F16R3K<C, true, LV>), a, (size_t)sm, "toutw90::toutW90F16R3K<H>");
        toutW90F16R3K<C, true, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    } else {
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90F16R3K<C, false, LV>), a, (size_t)sm, "toutw90::toutW90F16R3K");
        toutW90F16R3K<C, false, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    }
    return;
  }
  if constexpr (C == 320 || C == 448) if (variant == 2) {
    constexpr int BN = C / 2, W_RING = (C <= 320 ? 3 : 2);
    constexpr int pa = 16384 + 2 * C * 4, pc = W_RING * BN * 64 * 2;
    constexpr int sm = (C / 64) * 8192 + (pa > pc ? pa : pc) + 128;
    if (hacc) {
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90F16R2K<C, true, LV>), a, (size_t)sm, "toutw90::toutW90F16R2K<H>");
        toutW90F16R2K<C, true, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    } else {
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90F16R2K<C, false, LV>), a, (size_t)sm, "toutw90::toutW90F16R2K");
        toutW90F16R2K<C, false, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    }
    return;
  }
  if (variant != 0) {
    fprintf(stderr, "toutw90::launchF16Impl: unsupported variant %d for C=%d (LF_TOUTW90_B128_512=%d)\n",
            variant, C, LF_TOUTW90_B128_512);
    exit(1);
  }
  constexpr int sm = (C / 64) * 8192 + ((16384 + 2 * C * 4) > (2 * 16384 + 16384) ? (16384 + 2 * C * 4) : (2 * 16384 + 16384)) + 128;
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce((toutW90F16K<C>), a, (size_t)sm, "toutw90::toutW90F16K");
  toutW90F16K<C><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
}

template <int C>
static void launchFp8Impl(int variant, bool t2E8, const Params& p, cudaStream_t stream) {
  // Both run() and the deferred GIN8 launch use variant zero.
  if (variant != 0) {
    fprintf(stderr, "toutw90::launchFp8Impl: unsupported variant %d for C=%d\n", variant, C);
    exit(1);
  }
  constexpr bool TMA_OPT = (LF_TOUT8_TMA != 0);
  constexpr int phaseA = (C / 64) * 8192 + 16384 + 2 * C * 4;
#if LF_WIDE90_PRUNE_DEAD
#if defined(LF_TINW90_FP8_C512_T2_E8) && LF_TINW90_FP8_C512_T2_E8
  constexpr bool C512_T2_E8 = true;
#else
  constexpr bool C512_T2_E8 = false;
#endif
  if (t2E8) {
    if constexpr (C != 512 || C512_T2_E8) {
#if LF_TOUTW90_3CTA
      if constexpr (C == 320 || C == 448) {
        if (p.slabs <= 2 && p.slabs > 0 && p.tiles > 0 && p.tiles <= LF_TOUTW90_3CTA_MAX_TILES) {
          constexpr int sm3 = 33 * 1024 + 32768 + 128;
          static LF_TLS bool a3 = false;
          lf_tu::setSmemOnce((toutW90Fp8K3Cta<C>), a3, (size_t)sm3, "toutw90::toutW90Fp8K3Cta");
          toutW90Fp8K3Cta<C><<<(unsigned)p.tiles, 128, sm3, stream>>>(p);
          return;
        }
      }
#endif
      constexpr int t2b = TMA_OPT ? 8192 : 16384;
      constexpr int pping = (TMA_OPT && C <= 384) ? 2 : 1;
      constexpr int phaseC = ((C + 127) / 128) * 8192 + 3 * 16384 + t2b + pping * 16384;
      constexpr int sm = (phaseA > phaseC ? phaseA : phaseC) + 128;
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90Fp8K<C, true, LV>), a, (size_t)sm, "toutw90::toutW90Fp8K<t2e8>");
        toutW90Fp8K<C, true, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    } else {
      fprintf(stderr, "toutw90::launchFp8Impl: t2E8=true pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
      exit(1);
    }
  } else {
    if constexpr (C == 512) {
      constexpr int phaseC = ((C + 127) / 128) * 8192 + 3 * 16384 + 32768;
      constexpr int sm = (phaseA > phaseC ? phaseA : phaseC) + 128;
      withLive(p.slabs < C / 64, [&](auto live) {
        constexpr bool LV = decltype(live)::value;
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutW90Fp8K<C, false, LV>), a, (size_t)sm, "toutw90::toutW90Fp8K");
        toutW90Fp8K<C, false, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
      });
    } else {
      fprintf(stderr, "toutw90::launchFp8Impl: t2E8=false pruned for C=%d (LF_WIDE90_PRUNE_DEAD)\n", C);
      exit(1);
    }
  }
#else
  if (t2E8) {
#if LF_TOUTW90_3CTA
    if constexpr (C == 320 || C == 448) {
      if (p.slabs <= 2 && p.slabs > 0 && p.tiles > 0 && p.tiles <= LF_TOUTW90_3CTA_MAX_TILES) {
        constexpr int sm3 = 33 * 1024 + 32768 + 128;
        static LF_TLS bool a3 = false;
        lf_tu::setSmemOnce((toutW90Fp8K3Cta<C>), a3, (size_t)sm3, "toutw90::toutW90Fp8K3Cta");
        toutW90Fp8K3Cta<C><<<(unsigned)p.tiles, 128, sm3, stream>>>(p);
        return;
      }
    }
#endif
    constexpr int t2b = TMA_OPT ? 8192 : 16384;
    constexpr int pping = (TMA_OPT && C <= 384) ? 2 : 1;
    constexpr int phaseC = ((C + 127) / 128) * 8192 + 3 * 16384 + t2b + pping * 16384;
    constexpr int sm = (phaseA > phaseC ? phaseA : phaseC) + 128;
    withLive(p.slabs < C / 64, [&](auto live) {
      constexpr bool LV = decltype(live)::value;
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutW90Fp8K<C, true, LV>), a, (size_t)sm, "toutw90::toutW90Fp8K<t2e8>");
      toutW90Fp8K<C, true, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
    });
  } else {
    constexpr int phaseC = ((C + 127) / 128) * 8192 + 3 * 16384 + 32768;
    constexpr int sm = (phaseA > phaseC ? phaseA : phaseC) + 128;
    withLive(p.slabs < C / 64, [&](auto live) {
      constexpr bool LV = decltype(live)::value;
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutW90Fp8K<C, false, LV>), a, (size_t)sm, "toutw90::toutW90Fp8K");
      toutW90Fp8K<C, false, LV><<<(unsigned)p.tiles, 128, sm, stream>>>(p);
    });
  }
#endif
}

TW90_API void launchF16TU(int C, int variant, bool hacc, const Params& p, cudaStream_t stream) {
  if (C == 320) launchF16Impl<320>(variant, hacc, p, stream);
  else if (C == 384) launchF16Impl<384>(variant, hacc, p, stream);
  else if (C == 448) launchF16Impl<448>(variant, hacc, p, stream);
  else if (C == 512) launchF16Impl<512>(variant, hacc, p, stream);
  else { fprintf(stderr, "toutw90::launchF16TU: unsupported width %d\n", C); exit(1); }
}

TW90_API void launchFp8TU(int C, int variant, bool t2E8, const Params& p, cudaStream_t stream) {
  if (C == 320) launchFp8Impl<320>(variant, t2E8, p, stream);
  else if (C == 384) launchFp8Impl<384>(variant, t2E8, p, stream);
  else if (C == 448) launchFp8Impl<448>(variant, t2E8, p, stream);
  else if (C == 512) launchFp8Impl<512>(variant, t2E8, p, stream);
  else { fprintf(stderr, "toutw90::launchFp8TU: unsupported width %d\n", C); exit(1); }
}
#if LF_TOUTW90_TIN8
template <int C>
static void launchFp8FuseImpl(const ParamsFuse& p, int sms, cudaStream_t stream) {
  constexpr int sm = LayFuse<C>::SMEM;
  const int items = (p.tiles + LayFuse<C>::NW - 1) / LayFuse<C>::NW;
  const unsigned grid = (unsigned)(items < sms ? items : sms);
  if (p.slabs == 1) {
    static LF_TLS bool a1 = false;
    lf_tu::setSmemOnce((toutTinW90Fp8K<C, 1>), a1, (size_t)sm, "toutw90::toutTinW90Fp8K<1>");
    toutTinW90Fp8K<C, 1><<<grid, LayFuse<C>::NTH, sm, stream>>>(p);
  } else {
    static LF_TLS bool a2 = false;
    lf_tu::setSmemOnce((toutTinW90Fp8K<C, 2>), a2, (size_t)sm, "toutw90::toutTinW90Fp8K<2>");
    toutTinW90Fp8K<C, 2><<<grid, LayFuse<C>::NTH, sm, stream>>>(p);
  }
}
TW90_API void launchFp8FuseTU(int C, const ParamsFuse& p, int sms, cudaStream_t stream) {
  if (C == 320) launchFp8FuseImpl<320>(p, sms, stream);
  else { fprintf(stderr, "toutw90::launchFp8FuseTU: unsupported width %d\n", C); exit(1); }
}
#endif
#undef TW90_API
#else
LF_H90_LAUNCH(void launchPackW8TU(const half* Wout, uint8_t* w8, unsigned* mx, int C, cudaStream_t stream));
LF_H90_LAUNCH(void launchF16TU(int C, int variant, bool hacc, const Params& p, cudaStream_t stream));
LF_H90_LAUNCH(void launchFp8TU(int C, int variant, bool t2E8, const Params& p, cudaStream_t stream));
#if LF_TOUTW90_TIN8
LF_H90_LAUNCH(void launchFp8FuseTU(int C, const ParamsFuse& p, int sms, cudaStream_t stream));
#endif
#endif

#if !defined(LF_TOUTW90_TU)
#if LF_TOUTW90_GIN8
struct DeferGin8 {
  bool want = false;
  bool done = false;
  int C = 0;
  int L = 0;
  const void* pair = nullptr;
  const void* pb = nullptr;
  const void* t2 = nullptr;
  Params p{};
  int variant = 0;
  bool t2E8 = false;
};
inline LF_TLS DeferGin8 DEFER_GIN8{};

inline void flushDeferGin8(cudaStream_t stream) {
  if (DEFER_GIN8.done) {
    launchFp8TU(DEFER_GIN8.C, DEFER_GIN8.variant, DEFER_GIN8.t2E8, DEFER_GIN8.p, stream);
  }
  DEFER_GIN8 = {};
}
#endif
// The planes of a product that are not contracted (live::planes), zero for an output kernel that reads all C
inline void zeroPlanes(__nv_bfloat16* p, size_t plane, int K, int C) {
  if (K < C) CK(cudaMemsetAsync(p + plane * K, 0, plane * (C - K) * sizeof(__nv_bfloat16), STREAM));
}
inline CUtensorMap makeMap2D(CUtensorMapDataType dt, const void* ptr, int cols, int rows, size_t rowBytes, int boxC, int boxR,
                             CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap m{};
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t es[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(&m, dt, 2, const_cast<void*>(ptr), dims, strides, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "toutw90: cuTensorMapEncodeTiled 2D err %d\n", (int)r); lfExit(1); }
  return m;
}

template <int C>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of,
                const half* Wout, const half* t2, float* pair, int L, int Lp, int K = C, int products = C) {
  static const int mode = [] {
    if (!hopperKernels()) return 0;
    return fp8TriHopper() ? 1 : 2;
  }();
  if (!mode || !pair16 || (C != 320 && C != 384 && C != 448 && C != 512) || L < h90TriMin() || (Lp % 8)) return false;

  const uint64_t plane = (uint64_t)Lp * (uint64_t)Lp;
  Params p{};
  p.slabs = K / 64;
#if LF_TOUTW90_B128_512
  static const int v2PreEnv = -1;
  const int v2Pre = (v2PreEnv >= 0) ? v2PreEnv : (mode == 2 ? (C == 384 ? 3 : 2) : 0);
  const bool ptrAlignedPre = (((uintptr_t)t2 & 15) == 0) && (((uintptr_t)pair & 15) == 0);
  const bool useB128_512 = (C == 512 && mode == 2 && v2Pre >= 2 && ptrAlignedPre);
  if (C == 512 && !useB128_512) zeroPlanes(const_cast<__nv_bfloat16*>(prod), plane, K, C);
#else
  if (C == 512) zeroPlanes(const_cast<__nv_bfloat16*>(prod), plane, K, C);      // (its 16-bit form reads every plane)
#endif
  // Only products planes were generated. The last TMA box still spans
  // 64 planes. It supplies zeros for the center-norm stand-ins, with
  // every original output weight, normalization term and stride intact.
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod,
                       { (uint64_t)L, (uint64_t)L, (uint64_t)products },
                       { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const bool t2E8 = (WIDE_T2_E8_PTR == t2);
  WIDE_T2_E8_PTR = nullptr;
  p.t2b = LF_T2_BYTES16 && t2E8 && mode == 2;
  p.mt2   = t2E8
      ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t2,
                   { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp },
                   { (uint64_t)C, (uint64_t)Lp * C },
                   { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE)
      : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2,
                   { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp },
                   { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                   { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                       { (uint64_t)C, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const int v2 = mode == 2 ? (C == 384 ? 3 : 2) : 0;
  const bool ptrAligned = (((uintptr_t)t2 & 15) == 0) && (((uintptr_t)pair & 15) == 0);
  p.gamma = sc; p.beta = of;
  p.t2Ptr = t2; p.pPtr = reinterpret_cast<__nv_bfloat16*>(pair);
  p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;

  if (mode == 2) {
    bool hacc = haccAllowed();
#if defined(LF_AF3_MAIN_TU)
    if (v2 >= 2 && ptrAligned && C <= 448) p.pvOvf = tr90::wideHaccFlag();
#if LF_TOUTW90_B128_512
    if (useB128_512 && LF_TRI512_F16_HACC) p.pvOvf = tr90::wideHaccFlag();
#endif
    hacc = p.pvOvf != nullptr;
#endif
#if LF_TOUTW90_B128_512
    if (p.t2b && !(hacc && v2 >= 2 && ptrAligned && (C <= 448 || C == 512))) { fprintf(stderr, "toutw90: a gate stored as bytes reached a kernel that reads halves\n"); lfExit(1); }
    if (useB128_512) {
      p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), C, C, (size_t)C * 2, 64, 128,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      launchF16TU(C, 4, hacc, p, STREAM);
      CK(cudaGetLastError());
      return true;
    }
#else
    if (p.t2b && !(hacc && v2 >= 2 && ptrAligned && C <= 448)) { fprintf(stderr, "toutw90: a gate stored as bytes reached a kernel that reads halves\n"); lfExit(1); }
#endif
    if (v2 >= 3 && ptrAligned && C <= 448) {
      constexpr int BN = C / 2;
      p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), C, C, (size_t)C * 2, 64, BN,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      launchF16TU(C, 3, hacc, p, STREAM);
      CK(cudaGetLastError());
      return true;
    }
    if (v2 == 2 && ptrAligned && C <= 448) {
      constexpr int BN = C / 2;
      p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), C, C, (size_t)C * 2, 64, BN);
      launchF16TU(C, 2, hacc, p, STREAM);
      CK(cudaGetLastError());
      return true;
    }
    p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), C, C, (size_t)C * 2, 64, 128);
    launchF16TU(C, 0, hacc, p, STREAM);
    return true;
  }

#if LF_WIDE90_PRUNE_DEAD
  // Fallback to triangleOutRun if a pruned FP8 t2E8 combination ever arrives.
  if constexpr (C == 512) {
#if !defined(LF_TINW90_FP8_C512_T2_E8) || !LF_TINW90_FP8_C512_T2_E8
    if (t2E8) return false;
#endif
  } else {
    if (!t2E8) return false;
  }
#endif
  static const float scA = [] {
    return (C == 320 || C == 448) ? 1.f : 16.f;  // Mol-1 center_norm activations exceed 28 (448/16); 1x avoids E4M3 clipping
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
    launchPackW8TU(Wout, w8.first, w8.second, C, STREAM);
  }
  p.mxBits = w8.second;
  p.scA = scA;
#if LF_TOUTW90_TIN8
  if constexpr (C == 320) {
    if (v2 == 0 && t2E8 && p.slabs <= 2 && FUSE_TIN8.want && !FUSE_TIN8.done &&
        FUSE_TIN8.C == C && FUSE_TIN8.n == L && FUSE_TIN8.np == Lp &&
        FUSE_TIN8.t2 == t2 && FUSE_TIN8.a8 && FUSE_TIN8.b8 &&
        FUSE_TIN8.wIn40k && FUSE_TIN8.mxBitsIn && FUSE_TIN8.lnSc && FUSE_TIN8.lnOf &&
        (Lp & 15) == 0 &&
        (((uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)FUSE_TIN8.a8 | (uintptr_t)FUSE_TIN8.b8) & 15u) == 0) {
      static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
      ParamsFuse pf{};
      pf.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod,
                            { (uint64_t)L, (uint64_t)L, (uint64_t)products },
                            { (uint64_t)Lp * 2, plane * 2 },
                            { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      pf.mt2   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t2,
                            { (uint64_t)C, (uint64_t)L, (uint64_t)Lp },
                            { (uint64_t)C, (uint64_t)Lp * C },
                            { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
      pf.mt2In = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, t2,
                            { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp },
                            { (uint64_t)C, (uint64_t)Lp * C },
                            { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
      pf.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                            { (uint64_t)C, (uint64_t)L, (uint64_t)L },
                            { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                            { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      pf.mwOut = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, C, C, (size_t)C, 128, 128);
      pf.wIn40k = FUSE_TIN8.wIn40k;
      pf.gamma = sc; pf.beta = of; pf.mxBitsOut = w8.second; pf.scA = scA;
      pf.lnSc = FUSE_TIN8.lnSc; pf.lnOf = FUSE_TIN8.lnOf; pf.mask = FUSE_TIN8.mask; pf.mxBitsIn = FUSE_TIN8.mxBitsIn;
      pf.aIn = FUSE_TIN8.a8; pf.bIn = FUSE_TIN8.b8; pf.t2Out = reinterpret_cast<uint8_t*>(FUSE_TIN8.t2);
      pf.L = L; pf.Lp = Lp; pf.cs = (long long)plane;
      pf.tilesRow = (L + 63) / 64; pf.tiles = L * pf.tilesRow;
      pf.slabs = p.slabs; pf.idleIn = (C - FUSE_TIN8.liveIn) / 32;
      launchFp8FuseTU(C, pf, sms, STREAM);
      WIDE_T2_E8_PTR = t2;
      FUSE_TIN8.done = true;
      return true;
    }
  }
#endif
  p.mw = makeMap2D(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, C, C, (size_t)C, 128, 128);
#if LF_TOUTW90_GIN8
  if constexpr (C == 320) {
    if (v2 == 0 && t2E8 && p.slabs >= 1 && p.slabs <= 2 && ptrAligned &&
        DEFER_GIN8.want && !DEFER_GIN8.done && DEFER_GIN8.C == C && DEFER_GIN8.L == L &&
        DEFER_GIN8.pair == pair && DEFER_GIN8.pb == prod && DEFER_GIN8.t2 == t2) {
      DEFER_GIN8.p = p;
      DEFER_GIN8.variant = 0;
      DEFER_GIN8.t2E8 = t2E8;
      DEFER_GIN8.done = true;
      return true;
    }
  }
#endif
  launchFp8TU(C, 0, t2E8, p, STREAM);
  return true;
}
#endif

} // namespace toutw90

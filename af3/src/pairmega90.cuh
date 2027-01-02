// pairmega90.cuh - Hopper (sm_90a): All-in-one TF32/FP16 WGMMA mega-fused diffusion pair preparation.
// Fuses:
//   trunkPair16 (bf16[n,n,128]) -> pairFeatures(rel=139) + LN(267) -> W0(TF32) + sparse rel
//   -> 2x plainTransition(TF32, 128->512->SwiGLU->256->128) -> dual-LN(128)
//   -> enc.tp (f32[n,n,16]) + ALL 24x16 dt.biasHalf (f16[16,n,stride]) directly from SMEM pn16!
// Eliminates dt.pn16 (502 MB DRAM write + read + allocation at N=1400) and pairBiasAll6K completely.
#pragma once
#include "kshard.h"

namespace pairmega {

struct PackWeights {
  float *W0_main = nullptr, *W_rel = nullptr, *V_scale = nullptr, *V_off = nullptr;
  float *W1[2] = {nullptr, nullptr}, *W2[2] = {nullptr, nullptr};
  float *Wtp = nullptr;
  half *Wbias = nullptr;
  half **dBiasPtrs = nullptr;
  const float* keyW0 = nullptr; // invalidation key if weights are reloaded
};
inline LF_TLS PackWeights PW;

struct Params {
  const __nv_bfloat16* trunk16;
  const int *res, *tok, *asym, *ent, *sym;
  const float *sc0, *of0, *V_scale, *V_off, *W_rel, *W0_main;
  const float *scT[2], *ofT[2], *W1[2], *W2[2];
  const float *encSc, *encOf, *trSc, *Wtp;
  const half* Wbias;
  float* tp;
  half* const* biasOut;
  int n, stride;
};

struct RowMeta { float negMeanInv, inv; int16_t c0, c1, c2, c3; };
struct MegaSmem {
  float aBuf[2][4][64 * 32]; // 64 KiB
  float xBuf[2][64 * 128];   // 64 KiB
  float gBuf[2][2][64 * 32]; // 32 KiB
  float wBuf[3][128 * 32];   // 48 KiB
  RowMeta meta[128];         //  2 KiB
};
static_assert(sizeof(MegaSmem) + 1024 <= 232448, "pairmega MegaSmem fits");

// Prepack kernels (run once per process/weight-set, < 0.1 ms total)
__global__ void packW0K(const float* __restrict__ W0, const float* __restrict__ sc0, const float* __restrict__ of0,
                        float* __restrict__ W0_main, float* __restrict__ W_rel,
                        float* __restrict__ V_scale, float* __restrict__ V_off)
#if LF_OWN_DIFF_TC
{
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < 4 * 128 * 32) {
    const int kc = tid >> 12, rem = tid & 4095, out = rem >> 5, c32 = rem & 31;
    W0_main[tid] = W0[(kc * 32 + c32) * 128 + out];
  }
  if (tid < 139 * 128) {
    const int r = tid >> 7, out = tid & 127;
    W_rel[tid] = sc0[128 + r] * W0[(128 + r) * 128 + out];
  }
  if (tid < 128) {
    float vs = 0.f, vo = 0.f;
    for (int r = 0; r < 139; ++r) {
      const float w = W0[(128 + r) * 128 + tid];
      vs += sc0[128 + r] * w;
      if (of0) vo += of0[128 + r] * w;
    }
    V_scale[tid] = vs;
    V_off[tid] = vo;
  }
}
#else
;
#endif

__global__ void packTransK(const float* __restrict__ W1raw, const float* __restrict__ W2raw,
                           float* __restrict__ W1p, float* __restrict__ W2p)
#if LF_OWN_DIFF_TC
{
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < 4 * 4 * 128 * 32) {
    const int s = tid >> 14, r1 = tid & 16383, kc = r1 >> 12, r2 = r1 & 4095, out = r2 >> 5, c32 = r2 & 31;
    const int rawOut = (out < 64) ? (s * 64 + out) : (256 + s * 64 + (out - 64));
    W1p[tid] = W1raw[(kc * 32 + c32) * 512 + rawOut];
  }
  if (tid < 4 * 2 * 128 * 32) {
    const int s = tid >> 13, r1 = tid & 8191, kc = r1 >> 12, r2 = r1 & 4095, out = r2 >> 5, c32 = r2 & 31;
    W2p[tid] = W2raw[(s * 64 + kc * 32 + c32) * 128 + out];
  }
}
#else
;
#endif

__global__ void packTpBiasK(const float* __restrict__ WtpRaw, float* __restrict__ WtpP,
                            const half* __restrict__ wb0, const half* __restrict__ wb1,
                            const half* __restrict__ wb2, const half* __restrict__ wb3,
                            const half* __restrict__ wb4, const half* __restrict__ wb5,
                            half* __restrict__ WbiasP)
#if LF_OWN_DIFF_TC
{
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < 4 * 16 * 32) {
    const int kc = tid >> 9, r1 = tid & 511, out = r1 >> 5, c32 = r1 & 31;
    WtpP[tid] = WtpRaw[(kc * 32 + c32) * 16 + out];
  }
  if (tid < 3 * 2 * 128 * 64) {
    const int g3 = tid >> 14, r1 = tid & 16383, hk = r1 >> 13, r2 = r1 & 8191, out = r2 >> 6, c64 = r2 & 63;
    const int sb = g3 * 2 + (out >> 6), o64 = out & 63;
    const half* src = sb == 0 ? wb0 : sb == 1 ? wb1 : sb == 2 ? wb2 : sb == 3 ? wb3 : sb == 4 ? wb4 : wb5;
    WbiasP[tid] = src[(hk * 64 + c64) * 64 + o64];
  }
}
#else
;
#endif

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
__device__ __forceinline__ void cpAsync16_cg(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpAsync16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ int sw128_off(int row, int col32) { int g4 = col32 >> 2, sg4 = g4 ^ (row & 7); return row * 32 + (sg4 << 2) + (col32 & 3); }
__device__ __forceinline__ int sw128_h_off(int row, int col64) { int g8 = col64 >> 3, sg8 = g8 ^ (row & 7); return row * 64 + (sg8 << 3) + (col64 & 7); }
template <int N> __device__ __forceinline__ void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ void loadW128(float* dst, const float* src, int tid) {
  const uint32_t base = su(dst);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = tid + i * 256, row = idx >> 3, g4 = idx & 7, sg4 = g4 ^ (row & 7);
    cpAsync16_ca(base + (uint32_t)((row * 32 + (sg4 << 2)) * 4), src + idx * 4);
  }
}
__device__ __forceinline__ void loadW128H(half* dst, const half* src, int tid) {
  const uint32_t base = su(dst);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int idx = tid + i * 256, row = idx >> 3, g8 = idx & 7, sg8 = g8 ^ (row & 7);
    cpAsync16_ca(base + (uint32_t)((row * 64 + (sg8 << 3)) * 2), src + idx * 8);
  }
}
__device__ __forceinline__ void loadW16(float* dst, const float* src, int tid) {
  if (tid < 128) {
    int row = tid >> 3, g4 = tid & 7, sg4 = g4 ^ (row & 7);
    cpAsync16_ca(su(dst) + (uint32_t)((row * 32 + (sg4 << 2)) * 4), src + tid * 4);
  }
}
template <int SD> __device__ __forceinline__ void wgmma_tf32_n128k8(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) asm volatile("wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]) : "l"(da), "l"(db));
  else asm volatile("wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]) : "l"(da), "l"(db));
}
template <int SD> __device__ __forceinline__ void wgmma_f16_n128k16(float (&d)[64], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 0, 1, 1, 0, 0;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]) : "l"(da), "l"(db));
  else asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]) : "l"(da), "l"(db));
}
template <int SD> __device__ __forceinline__ void wgmma_tf32_n16k8(float (&d)[8], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) asm volatile("wgmma.mma_async.sync.aligned.m64n16k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1;\n" : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]) : "l"(da), "l"(db));
  else asm volatile("wgmma.mma_async.sync.aligned.m64n16k8.f32.tf32.tf32 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;\n" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]) : "l"(da), "l"(db));
}
#endif

static __device__ __forceinline__ uint16_t f16x2ToE4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h2));
  return e;
#else
  (void)h2; return 0u;
#endif
}

template <bool BIAS_E8 = false>
__global__ void __launch_bounds__(256, 1) pairCondMegaBiasK(const __grid_constant__ Params p)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ uint8_t smem_raw[];
  MegaSmem& sm = *reinterpret_cast<MegaSmem*>(smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const uint32_t aBaseU = su(&sm.aBuf[wg][0][0]);
  const uint32_t gBaseU = su(&sm.gBuf[wg][0][0]);
  const uint32_t wBase0 = su(&sm.wBuf[0][0]), wBase1 = su(&sm.wBuf[1][0]), wBase2 = su(&sm.wBuf[2][0]);
  const int nJ = (p.stride + 127) / 128;
  const int totalTiles = p.n * nJ;

  auto gemm128x128 = [&](float (&d)[64], const float* W) __attribute__((always_inline)) {
    loadW128(sm.wBuf[2], W + 2 * 128 * 32, tid); cpAsyncCommit();
    cpAsyncWait<2>(); __syncthreads();
    { const uint64_t da = desc_sw128(aBaseU + 0 * 8192u), db = desc_sw128(wBase0);
      wgFence(); wgmma_tf32_n128k8<0>(d, da, db); wgmma_tf32_n128k8<1>(d, da+2, db+2); wgmma_tf32_n128k8<1>(d, da+4, db+4); wgmma_tf32_n128k8<1>(d, da+6, db+6); wgCommit(); }
    cpAsyncWait<1>(); __syncthreads();
    { const uint64_t da = desc_sw128(aBaseU + 1 * 8192u), db = desc_sw128(wBase1);
      wgFence(); wgmma_tf32_n128k8<1>(d, da, db); wgmma_tf32_n128k8<1>(d, da+2, db+2); wgmma_tf32_n128k8<1>(d, da+4, db+4); wgmma_tf32_n128k8<1>(d, da+6, db+6); wgCommit(); }
    wgWait1(); __syncthreads();
    loadW128(sm.wBuf[0], W + 3 * 128 * 32, tid); cpAsyncCommit();
    cpAsyncWait<1>(); __syncthreads();
    { const uint64_t da = desc_sw128(aBaseU + 2 * 8192u), db = desc_sw128(wBase2);
      wgFence(); wgmma_tf32_n128k8<1>(d, da, db); wgmma_tf32_n128k8<1>(d, da+2, db+2); wgmma_tf32_n128k8<1>(d, da+4, db+4); wgmma_tf32_n128k8<1>(d, da+6, db+6); wgCommit(); }
    cpAsyncWait<0>(); __syncthreads();
    { const uint64_t da = desc_sw128(aBaseU + 3 * 8192u), db = desc_sw128(wBase0);
      wgFence(); wgmma_tf32_n128k8<1>(d, da, db); wgmma_tf32_n128k8<1>(d, da+2, db+2); wgmma_tf32_n128k8<1>(d, da+4, db+4); wgmma_tf32_n128k8<1>(d, da+6, db+6); wgCommit(); }
    wgWait0(); fenceF(d);
  };

  auto lnToABuf = [&](const float (&d)[64], const float* sc, const float* of) __attribute__((always_inline)) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) { s0 += d[4 * nb] + d[4 * nb + 1]; s1 += d[4 * nb + 2] + d[4 * nb + 3]; }
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      float a0 = d[4 * nb] - m0, a1 = d[4 * nb + 1] - m0, b0 = d[4 * nb + 2] - m1, b1 = d[4 * nb + 3] - m1;
      v0 += a0 * a0 + a1 * a1; v1 += b0 * b0 + b1 * b1;
    }
    v0 += __shfl_xor_sync(~0u, v0, 1); v0 += __shfl_xor_sync(~0u, v0, 2);
    v1 += __shfl_xor_sync(~0u, v1, 1); v1 += __shfl_xor_sync(~0u, v1, 2);
    const float inv0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), inv1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const int c = nb * 8 + tig * 2, kc = c >> 5, c32 = c & 31;
      const float2 s2 = __ldg(reinterpret_cast<const float2*>(sc + c));
      const float2 o2 = of ? __ldg(reinterpret_cast<const float2*>(of + c)) : make_float2(0.f, 0.f);
      const int off0 = sw128_off(r0, c32), off1 = sw128_off(r1, c32);
      sm.aBuf[wg][kc][off0 + 0] = (d[4 * nb + 0] - m0) * inv0 * s2.x + o2.x;
      sm.aBuf[wg][kc][off0 + 1] = (d[4 * nb + 1] - m0) * inv0 * s2.y + o2.y;
      sm.aBuf[wg][kc][off1 + 0] = (d[4 * nb + 2] - m1) * inv1 * s2.x + o2.x;
      sm.aBuf[wg][kc][off1 + 1] = (d[4 * nb + 3] - m1) * inv1 * s2.y + o2.y;
    }
  };

  for (int tile = (int)blockIdx.x; tile < totalTiles; tile += (int)gridDim.x) {
    const int ii = tile / nJ, j0 = (tile - ii * nJ) * 128;
    const size_t rowBase = (size_t)ii * p.n;
    {
      __nv_bfloat16* t16S = reinterpret_cast<__nv_bfloat16*>(&sm.xBuf[0][0]);
      const uint32_t t16Base = su(t16S);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 256, lr = idx >> 4, c8 = (idx & 15) << 3, j = j0 + lr;
        if (j < p.n) cpAsync16_cg(t16Base + (uint32_t)idx * 16u, p.trunk16 + (rowBase + j) * 128 + c8);
      }
      cpAsyncCommit();
      loadW128(sm.wBuf[0], p.W0_main + 0 * 128 * 32, tid); cpAsyncCommit();
      loadW128(sm.wBuf[1], p.W0_main + 1 * 128 * 32, tid); cpAsyncCommit();
      cpAsyncWait<2>(); __syncthreads();

      const int gWarp = tid >> 5, col = lane * 4, kc = col >> 5, c32 = col & 31;
      const float4 sc4 = __ldg(reinterpret_cast<const float4*>(p.sc0 + col));
      const float4 of4 = p.of0 ? __ldg(reinterpret_cast<const float4*>(p.of0 + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const int curAsymI = p.asym[ii], curEntI = p.ent[ii], curResI = p.res[ii], curTokI = p.tok[ii], curSymI = p.sym[ii];
#pragma unroll 1
      for (int rr = 0; rr < 16; ++rr) {
        const int lr = gWarp * 16 + rr, wj = j0 + lr;
        const int dwg = lr >> 6, drow = lr & 63;
        if (wj >= p.n) {
          if (lane == 0) sm.meta[lr] = { 0.f, 0.f, 0, 0, -1, 0 };
          *reinterpret_cast<float4*>(&sm.aBuf[dwg][kc][sw128_off(drow, c32)]) = make_float4(0.f, 0.f, 0.f, 0.f);
          continue;
        }
        int c0 = 0, c1 = 0, c2 = -1, c3 = 0, nOnes = 3;
        if (lane == 0) {
          auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
          bool sameChain = curAsymI == p.asym[wj], sameEntity = curEntI == p.ent[wj];
          c0 = sameChain ? clamp(curResI - p.res[wj] + 32, 64) : 65;
          bool sameRes = sameChain && curResI == p.res[wj];
          c1 = 66 + (sameRes ? clamp(curTokI - p.tok[wj] + 32, 64) : 65);
          c2 = sameEntity ? 132 : -1; nOnes = sameEntity ? 4 : 3;
          c3 = 133 + (sameEntity ? clamp(curSymI - p.sym[wj] + 2, 4) : 5);
        }
        nOnes = __shfl_sync(~0u, nOnes, 0);
        uint2 raw = *reinterpret_cast<const uint2*>(t16S + lr * 128 + col);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float s = (f0.x + f0.y) + (f1.x + f1.y);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        s += (float)nOnes; const float mean = s * (1.f / 267.f);
        float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
        float v = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
        float om = 1.f - mean; v += (float)nOnes * (om * om) + (float)(139 - nOnes) * (mean * mean);
        const float inv = rsqrtf(v * (1.f / 267.f) + 1e-5f);
        if (lane == 0) sm.meta[lr] = { -mean * inv, inv, (int16_t)c0, (int16_t)c1, (int16_t)c2, (int16_t)c3 };
        *reinterpret_cast<float4*>(&sm.aBuf[dwg][kc][sw128_off(drow, c32)]) = make_float4(
          d0 * inv * sc4.x + of4.x, d1 * inv * sc4.y + of4.y, d2 * inv * sc4.z + of4.z, d3 * inv * sc4.w + of4.w);
      }
    }
    __syncthreads(); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    float x[64];
    gemm128x128(x, p.W0_main);
    {
      const RowMeta m0 = sm.meta[wg * 64 + r0], m1 = sm.meta[wg * 64 + r1];
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = nb * 8 + tig * 2;
        const float2 vs = __ldg(reinterpret_cast<const float2*>(p.V_scale + c));
        const float2 vo = __ldg(reinterpret_cast<const float2*>(p.V_off + c));
        float2 r0s = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m0.c0 * 128 + c));
        float2 t1  = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m0.c1 * 128 + c));
        float2 t3  = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m0.c3 * 128 + c));
        r0s.x += t1.x + t3.x; r0s.y += t1.y + t3.y;
        if (m0.c2 >= 0) { float2 t2 = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m0.c2 * 128 + c)); r0s.x += t2.x; r0s.y += t2.y; }
        x[4 * nb + 0] += m0.negMeanInv * vs.x + vo.x + m0.inv * r0s.x;
        x[4 * nb + 1] += m0.negMeanInv * vs.y + vo.y + m0.inv * r0s.y;
        float2 r1s = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m1.c0 * 128 + c));
        float2 u1  = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m1.c1 * 128 + c));
        float2 u3  = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m1.c3 * 128 + c));
        r1s.x += u1.x + u3.x; r1s.y += u1.y + u3.y;
        if (m1.c2 >= 0) { float2 u2 = __ldg(reinterpret_cast<const float2*>(p.W_rel + (int)m1.c2 * 128 + c)); r1s.x += u2.x; r1s.y += u2.y; }
        x[4 * nb + 2] += m1.negMeanInv * vs.x + vo.x + m1.inv * r1s.x;
        x[4 * nb + 3] += m1.negMeanInv * vs.y + vo.y + m1.inv * r1s.y;
      }
    }

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      __syncthreads();
      loadW128(sm.wBuf[0], p.W1[k] + 0 * 128 * 32, tid); cpAsyncCommit();
      loadW128(sm.wBuf[1], p.W1[k] + 1 * 128 * 32, tid); cpAsyncCommit();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = nb * 8 + tig * 2;
        *reinterpret_cast<float2*>(&sm.xBuf[wg][r0 * 128 + c]) = make_float2(x[4 * nb + 0], x[4 * nb + 1]);
        *reinterpret_cast<float2*>(&sm.xBuf[wg][r1 * 128 + c]) = make_float2(x[4 * nb + 2], x[4 * nb + 3]);
      }
      lnToABuf(x, p.scT[k], p.ofT[k]);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncthreads();
      auto doSlice = [&](auto sTag) __attribute__((always_inline)) {
        constexpr int s = decltype(sTag)::value;
        float u[64]; gemm128x128(u, p.W1[k] + s * 4 * 128 * 32);
        __syncthreads();
        const float* W2s = p.W2[k] + s * 2 * 128 * 32;
        loadW128(sm.wBuf[1], W2s + 0 * 128 * 32, tid); cpAsyncCommit();
        loadW128(sm.wBuf[2], W2s + 1 * 128 * 32, tid); cpAsyncCommit();
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          const int c = nb * 8 + tig * 2, kc = c >> 5, c32 = c & 31;
          const int off0 = sw128_off(r0, c32), off1 = sw128_off(r1, c32);
          sm.gBuf[wg][kc][off0 + 0] = (u[4 * nb + 0] * ::sigm(u[4 * nb + 0])) * u[32 + 4 * nb + 0];
          sm.gBuf[wg][kc][off0 + 1] = (u[4 * nb + 1] * ::sigm(u[4 * nb + 1])) * u[32 + 4 * nb + 1];
          sm.gBuf[wg][kc][off1 + 0] = (u[4 * nb + 2] * ::sigm(u[4 * nb + 2])) * u[32 + 4 * nb + 2];
          sm.gBuf[wg][kc][off1 + 1] = (u[4 * nb + 3] * ::sigm(u[4 * nb + 3])) * u[32 + 4 * nb + 3];
        }
        cpAsyncWait<1>(); __syncthreads();
        { const uint64_t da = desc_sw128(gBaseU + 0 * 8192u), db = desc_sw128(wBase1);
          if constexpr (s > 0) fenceF(x);
          wgFence(); wgmma_tf32_n128k8<(s == 0 ? 0 : 1)>(x, da, db); wgmma_tf32_n128k8<1>(x, da+2, db+2); wgmma_tf32_n128k8<1>(x, da+4, db+4); wgmma_tf32_n128k8<1>(x, da+6, db+6); wgCommit(); }
        if constexpr (s + 1 < 4) { loadW128(sm.wBuf[0], p.W1[k] + (s + 1) * 4 * 128 * 32, tid); cpAsyncCommit(); }
        cpAsyncWait<0>(); __syncthreads();
        { const uint64_t da = desc_sw128(gBaseU + 1 * 8192u), db = desc_sw128(wBase2);
          wgFence(); wgmma_tf32_n128k8<1>(x, da, db); wgmma_tf32_n128k8<1>(x, da+2, db+2); wgmma_tf32_n128k8<1>(x, da+4, db+4); wgmma_tf32_n128k8<1>(x, da+6, db+6); wgCommit(); }
        wgWait0(); __syncthreads();
        if constexpr (s + 1 < 4) { loadW128(sm.wBuf[1], p.W1[k] + (s + 1) * 4 * 128 * 32 + 128 * 32, tid); cpAsyncCommit(); }
        fenceF(x);
      };
      doSlice(std::integral_constant<int, 0>{}); doSlice(std::integral_constant<int, 1>{});
      doSlice(std::integral_constant<int, 2>{}); doSlice(std::integral_constant<int, 3>{});
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = nb * 8 + tig * 2;
        const float2 rx0 = *reinterpret_cast<const float2*>(&sm.xBuf[wg][r0 * 128 + c]);
        const float2 rx1 = *reinterpret_cast<const float2*>(&sm.xBuf[wg][r1 * 128 + c]);
        x[4 * nb + 0] += rx0.x; x[4 * nb + 1] += rx0.y; x[4 * nb + 2] += rx1.x; x[4 * nb + 3] += rx1.y;
      }
    }

    {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) { s0 += x[4 * nb] + x[4 * nb + 1]; s1 += x[4 * nb + 2] + x[4 * nb + 3]; }
      s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
      s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        float a0 = x[4 * nb] - m0, a1 = x[4 * nb + 1] - m0, b0 = x[4 * nb + 2] - m1, b1 = x[4 * nb + 3] - m1;
        v0 += a0 * a0 + a1 * a1; v1 += b0 * b0 + b1 * b1;
      }
      v0 += __shfl_xor_sync(~0u, v0, 1); v0 += __shfl_xor_sync(~0u, v0, 2);
      v1 += __shfl_xor_sync(~0u, v1, 1); v1 += __shfl_xor_sync(~0u, v1, 2);
      const float inv0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), inv1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
      half* pnS0 = reinterpret_cast<half*>(&sm.xBuf[wg][0]);
      half* pnS1 = pnS0 + 64 * 64;
      __syncthreads();
      loadW16(sm.wBuf[0],           p.Wtp + 0 * 16 * 32, tid);
      loadW16(sm.wBuf[0] + 16 * 32, p.Wtp + 1 * 16 * 32, tid);
      loadW16(sm.wBuf[1],           p.Wtp + 2 * 16 * 32, tid);
      loadW16(sm.wBuf[1] + 16 * 32, p.Wtp + 3 * 16 * 32, tid);
      cpAsyncCommit();
      loadW128H(reinterpret_cast<half*>(sm.wBuf[2]), p.Wbias + 0 * 128 * 64, tid);
      cpAsyncCommit();
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = nb * 8 + tig * 2, kc = c >> 5, c32 = c & 31, hk = c >> 6, c64 = c & 63;
        const float2 es = __ldg(reinterpret_cast<const float2*>(p.encSc + c));
        const float2 eo = p.encOf ? __ldg(reinterpret_cast<const float2*>(p.encOf + c)) : make_float2(0.f, 0.f);
        const float2 ts = __ldg(reinterpret_cast<const float2*>(p.trSc + c));
        const float n00 = (x[4 * nb + 0] - m0) * inv0, n01 = (x[4 * nb + 1] - m0) * inv0;
        const float n10 = (x[4 * nb + 2] - m1) * inv1, n11 = (x[4 * nb + 3] - m1) * inv1;
        const int off0 = sw128_off(r0, c32), off1 = sw128_off(r1, c32);
        sm.aBuf[wg][kc][off0 + 0] = n00 * es.x + eo.x; sm.aBuf[wg][kc][off0 + 1] = n01 * es.y + eo.y;
        sm.aBuf[wg][kc][off1 + 0] = n10 * es.x + eo.x; sm.aBuf[wg][kc][off1 + 1] = n11 * es.y + eo.y;
        half* pn = hk ? pnS1 : pnS0;
        *reinterpret_cast<half2*>(pn + sw128_h_off(r0, c64)) = __floats2half2_rn(n00 * ts.x, n01 * ts.y);
        *reinterpret_cast<half2*>(pn + sw128_h_off(r1, c64)) = __floats2half2_rn(n10 * ts.x, n11 * ts.y);
      }
      cpAsyncWait<1>(); __syncthreads();
      float d16[8]; wgFence();
      { const uint64_t da = desc_sw128(aBaseU + 0 * 8192u), db = desc_sw128(wBase0);
        wgmma_tf32_n16k8<0>(d16, da, db); wgmma_tf32_n16k8<1>(d16, da+2, db+2); wgmma_tf32_n16k8<1>(d16, da+4, db+4); wgmma_tf32_n16k8<1>(d16, da+6, db+6); }
      { const uint64_t da = desc_sw128(aBaseU + 1 * 8192u), db = desc_sw128(wBase0 + 16 * 32 * 4u);
        wgmma_tf32_n16k8<1>(d16, da, db); wgmma_tf32_n16k8<1>(d16, da+2, db+2); wgmma_tf32_n16k8<1>(d16, da+4, db+4); wgmma_tf32_n16k8<1>(d16, da+6, db+6); }
      { const uint64_t da = desc_sw128(aBaseU + 2 * 8192u), db = desc_sw128(wBase1);
        wgmma_tf32_n16k8<1>(d16, da, db); wgmma_tf32_n16k8<1>(d16, da+2, db+2); wgmma_tf32_n16k8<1>(d16, da+4, db+4); wgmma_tf32_n16k8<1>(d16, da+6, db+6); }
      { const uint64_t da = desc_sw128(aBaseU + 3 * 8192u), db = desc_sw128(wBase1 + 16 * 32 * 4u);
        wgmma_tf32_n16k8<1>(d16, da, db); wgmma_tf32_n16k8<1>(d16, da+2, db+2); wgmma_tf32_n16k8<1>(d16, da+4, db+4); wgmma_tf32_n16k8<1>(d16, da+6, db+6); }
      wgCommit(); wgWait0(); fenceF(d16);
      const int jg0 = j0 + wg * 64 + r0, jg1 = j0 + wg * 64 + r1;
      if (jg0 < p.n) {
        *reinterpret_cast<float2*>(p.tp + (rowBase + jg0) * 16 + 0 + tig * 2) = make_float2(d16[0], d16[1]);
        *reinterpret_cast<float2*>(p.tp + (rowBase + jg0) * 16 + 8 + tig * 2) = make_float2(d16[4], d16[5]);
      }
      if (jg1 < p.n) {
        *reinterpret_cast<float2*>(p.tp + (rowBase + jg1) * 16 + 0 + tig * 2) = make_float2(d16[2], d16[3]);
        *reinterpret_cast<float2*>(p.tp + (rowBase + jg1) * 16 + 8 + tig * 2) = make_float2(d16[6], d16[7]);
      }

      const uint64_t dPn0 = desc_sw128(su(pnS0)), dPn1 = desc_sw128(su(pnS1));
      constexpr int LDO = 72;
      half* Os = reinterpret_cast<half*>(&sm.aBuf[wg][0][0]);
      const bool l0 = (jg0 < p.n), l1 = (jg1 < p.n);
      __syncthreads();
      loadW128H(reinterpret_cast<half*>(sm.wBuf[0]), p.Wbias + 1 * 128 * 64, tid); cpAsyncCommit();
#pragma unroll
      for (int g3 = 0; g3 < 3; ++g3) {
        const int b0 = g3 * 8;
        const uint32_t wb0 = (g3 == 0) ? wBase2 : ((g3 == 1) ? wBase1 : wBase0);
        const uint32_t wb1 = (g3 == 0) ? wBase0 : ((g3 == 1) ? wBase2 : wBase1);
        const int nxtBuf = (g3 == 0) ? 1 : 0;
        cpAsyncWait<1>(); __syncthreads();
        if (g3 + 1 < 3) { loadW128H(reinterpret_cast<half*>(sm.wBuf[nxtBuf]), p.Wbias + ((g3 + 1) * 2 + 0) * 128 * 64, tid); cpAsyncCommit(); }
        wgFence();
        { const uint64_t db = desc_sw128(wb0);
          wgmma_f16_n128k16<0>(x, dPn0, db); wgmma_f16_n128k16<1>(x, dPn0+2, db+2); wgmma_f16_n128k16<1>(x, dPn0+4, db+4); wgmma_f16_n128k16<1>(x, dPn0+6, db+6); }
        wgCommit();
        cpAsyncWait<0>(); __syncthreads();
        wgFence();
        { const uint64_t db = desc_sw128(wb1);
          wgmma_f16_n128k16<1>(x, dPn1, db); wgmma_f16_n128k16<1>(x, dPn1+2, db+2); wgmma_f16_n128k16<1>(x, dPn1+4, db+4); wgmma_f16_n128k16<1>(x, dPn1+6, db+6); }
        wgCommit();
        if (g3 + 1 < 3) {
          wgWait1(); __syncthreads();
          const int nxtBuf1 = (g3 == 0) ? 2 : 1;
          loadW128H(reinterpret_cast<half*>(sm.wBuf[nxtBuf1]), p.Wbias + ((g3 + 1) * 2 + 1) * 128 * 64, tid); cpAsyncCommit();
        }
        wgWait0(); fenceF(x);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int o = nb * 8 + tig * 2;
          Os[(o + 0) * LDO + r0] = __float2half(l0 ? x[4 * nb + 0] * LOG2E : 0.f);
          Os[(o + 1) * LDO + r0] = __float2half(l0 ? x[4 * nb + 1] * LOG2E : 0.f);
          Os[(o + 0) * LDO + r1] = __float2half(l1 ? x[4 * nb + 2] * LOG2E : 0.f);
          Os[(o + 1) * LDO + r1] = __float2half(l1 ? x[4 * nb + 3] * LOG2E : 0.f);
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        if constexpr (BIAS_E8) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int idx = ltid + t * 128;
            const int o = idx >> 2, c16 = (idx & 3) << 4, j = j0 + wg * 64 + c16;
            if (j < p.stride) {
              const int b = b0 + (o >> 4), h = o & 15;
              const uint32_t* src = reinterpret_cast<const uint32_t*>(Os + o * LDO + c16);
              uint4 u;
              u.x = (uint32_t)f16x2ToE4m3x2(src[0]) | ((uint32_t)f16x2ToE4m3x2(src[4]) << 16);
              u.y = (uint32_t)f16x2ToE4m3x2(src[1]) | ((uint32_t)f16x2ToE4m3x2(src[5]) << 16);
              u.z = (uint32_t)f16x2ToE4m3x2(src[2]) | ((uint32_t)f16x2ToE4m3x2(src[6]) << 16);
              u.w = (uint32_t)f16x2ToE4m3x2(src[3]) | ((uint32_t)f16x2ToE4m3x2(src[7]) << 16);
              *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.biasOut[b]) + ((size_t)h * p.n + ii) * p.stride + j) = u;
            }
          }
        } else {
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            const int idx = ltid + t * 128;
            const int o = idx >> 3, c8 = (idx & 7) << 3, j = j0 + wg * 64 + c8;
            if (j < p.stride) {
              const int b = b0 + (o >> 4), h = o & 15;
              *reinterpret_cast<uint4*>(p.biasOut[b] + ((size_t)h * p.n + ii) * p.stride + j) =
                *reinterpret_cast<const uint4*>(Os + o * LDO + c8);
            }
          }
        }
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      }
      __syncthreads();
    }
  }
#endif
}
#else
;
#endif

inline void ensurePacked() {
  const std::string P = "diffusion.conditioning", E = "diffusion.encoder", T = "diffusion.transformer";
  const float* w0 = W(P + ".pairCondInitialProjection");
  if (PW.W0_main && PW.keyW0 == w0) return;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      auto fr = [](auto*& ptr) { if (ptr) { CK(cudaFreeAsync(ptr, STREAM)); ptr = nullptr; } };
      fr(PW.W0_main); fr(PW.W_rel); fr(PW.V_scale); fr(PW.V_off);
      for (int k = 0; k < 2; ++k) { fr(PW.W1[k]); fr(PW.W2[k]); }
      fr(PW.Wtp); fr(PW.Wbias); fr(PW.dBiasPtrs); PW.keyW0 = nullptr;
    });
    hooked = true;
  }
  if (!PW.W0_main) {
    CK(keptMalloc(&PW.W0_main, 4 * 128 * 32 * sizeof(float)));
    CK(keptMalloc(&PW.W_rel,   139 * 128 * sizeof(float)));
    CK(keptMalloc(&PW.V_scale, 128 * sizeof(float)));
    CK(keptMalloc(&PW.V_off,   128 * sizeof(float)));
    for (int k = 0; k < 2; ++k) {
      CK(keptMalloc(&PW.W1[k], 4 * 4 * 128 * 32 * sizeof(float)));
      CK(keptMalloc(&PW.W2[k], 4 * 2 * 128 * 32 * sizeof(float)));
    }
    CK(keptMalloc(&PW.Wtp,   4 * 16 * 32 * sizeof(float)));
    CK(keptMalloc(&PW.Wbias, 3 * 2 * 128 * 64 * sizeof(half)));
    CK(keptMalloc(&PW.dBiasPtrs, 24 * sizeof(half*)));
  }
  packW0K<<<(139 * 128 + 255) / 256, 256, 0, STREAM>>>(
    w0, W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"),
    PW.W0_main, PW.W_rel, PW.V_scale, PW.V_off);
  for (int k = 0; k < 2; ++k) {
    const std::string Tk = P + ".pairTransitions." + std::to_string(k);
    packTransK<<<(4 * 4 * 128 * 32 + 255) / 256, 256, 0, STREAM>>>(
      W(Tk + ".ffwTransition1"), W(Tk + ".ffwTransition2"), PW.W1[k], PW.W2[k]);
  }
  packTpBiasK<<<(3 * 2 * 128 * 64 + 255) / 256, 256, 0, STREAM>>>(
    W(E + ".embedTrunkPairCond"), PW.Wtp,
    Wh(T + ".superBlocks.0.pairLogitsProjection"), Wh(T + ".superBlocks.1.pairLogitsProjection"),
    Wh(T + ".superBlocks.2.pairLogitsProjection"), Wh(T + ".superBlocks.3.pairLogitsProjection"),
    Wh(T + ".superBlocks.4.pairLogitsProjection"), Wh(T + ".superBlocks.5.pairLogitsProjection"),
    PW.Wbias);
  PW.keyW0 = w0;
}

template <bool BIAS_E8 = false>
inline void runImpl(const __nv_bfloat16* trunk16, float* tp, half* const* hostBiasPtrs, int n, int stride) {
  ensurePacked();
  CK(cudaMemcpyAsync(PW.dBiasPtrs, hostBiasPtrs, 24 * sizeof(half*), cudaMemcpyHostToDevice, STREAM));
  const std::string P = "diffusion.conditioning", E = "diffusion.encoder", T = "diffusion.transformer";
  Params p{};
  p.trunk16 = trunk16;
  p.res = Idev("batch.features.residueIndex"); p.tok = Idev("batch.features.tokenIndex");
  p.asym = Idev("batch.features.asymId"); p.ent = Idev("batch.features.entityId"); p.sym = Idev("batch.features.symId");
  p.sc0 = W(P + ".pairCondInitialNormScale"); p.of0 = Wopt(P + ".pairCondInitialNormOffset");
  p.V_scale = PW.V_scale; p.V_off = PW.V_off; p.W_rel = PW.W_rel; p.W0_main = PW.W0_main;
  for (int k = 0; k < 2; ++k) {
    const std::string Tk = P + ".pairTransitions." + std::to_string(k);
    p.scT[k] = W(Tk + ".ffwLayerNormScale"); p.ofT[k] = Wopt(Tk + ".ffwLayerNormOffset");
    p.W1[k] = PW.W1[k]; p.W2[k] = PW.W2[k];
  }
  p.encSc = W(E + ".lnormTrunkPairCondScale"); p.encOf = Wopt(E + ".lnormTrunkPairCondOffset");
  p.trSc = W(T + ".pairInputLayerNormScale"); p.Wtp = PW.Wtp; p.Wbias = PW.Wbias;
  p.tp = tp; p.biasOut = PW.dBiasPtrs; p.n = n; p.stride = stride;
  constexpr int smem = (int)sizeof(MegaSmem) + 1024;
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(pairCondMegaBiasK<BIAS_E8>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int nJ = (stride + 127) / 128, totalTiles = n * nJ;
  pairCondMegaBiasK<BIAS_E8><<<(unsigned)std::min(sms, totalTiles), 256, smem, STREAM>>>(p);
}

inline void run(const __nv_bfloat16* trunk16, float* tp, half* const* hostBiasPtrs, int n, int stride) {
  runImpl<false>(trunk16, tp, hostBiasPtrs, n, stride);
}

inline void runE8(const __nv_bfloat16* trunk16, float* tp, uint8_t* const* hostBiasPtrs, int n, int stride) {
  runImpl<true>(trunk16, tp, reinterpret_cast<half* const*>(hostBiasPtrs), n, stride);
}

}  // namespace pairmega

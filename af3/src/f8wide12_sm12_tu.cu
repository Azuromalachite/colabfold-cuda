// f8wide12_sm12_tu.cu - Blackwell (sm_120a / sm_121a) fused wide-channel MXFP8 GridIn -> direct KV8/Vt8 + flash8 attention.
// Self-contained TU omitted on non-Blackwell builds via build.sh omit_sm120; empty when LF_WIDE_F8_SM12 == 0 or LF_PAIR_FP16 != 0.
#include "f8wide12_sm12.h"
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && !(defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120)

#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <mutex>

namespace f8w12 {

#if (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define F8W12_DEV 1
#else
#define F8W12_DEV 0
#endif

#if F8W12_DEV

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_fw_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_fw_%=;\n bra L_fw_%=;\n D_fw_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4m3x4(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return (uint32_t)d;
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t ldCsU32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void stCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};\n" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16A(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d1), "f"(d3));
}

template <int HMAX>
__device__ __forceinline__ float reduceBiasHeads(const float* bAcc, int lane) {
  if constexpr (HMAX == 8) {
    const bool b0 = (lane & 1) != 0;
    float q0 = (b0 ? bAcc[1] : bAcc[0]) + __shfl_xor_sync(~0u, b0 ? bAcc[0] : bAcc[1], 1);
    float q1 = (b0 ? bAcc[3] : bAcc[2]) + __shfl_xor_sync(~0u, b0 ? bAcc[2] : bAcc[3], 1);
    float q2 = (b0 ? bAcc[5] : bAcc[4]) + __shfl_xor_sync(~0u, b0 ? bAcc[4] : bAcc[5], 1);
    float q3 = (b0 ? bAcc[7] : bAcc[6]) + __shfl_xor_sync(~0u, b0 ? bAcc[6] : bAcc[7], 1);
    const bool b1 = (lane & 2) != 0;
    float r0 = (b1 ? q1 : q0) + __shfl_xor_sync(~0u, b1 ? q0 : q1, 2);
    float r1 = (b1 ? q3 : q2) + __shfl_xor_sync(~0u, b1 ? q2 : q3, 2);
    const bool b2 = (lane & 4) != 0;
    float myB = (b2 ? r1 : r0) + __shfl_xor_sync(~0u, b2 ? r0 : r1, 4);
    myB += __shfl_xor_sync(~0u, myB, 8);
    myB += __shfl_xor_sync(~0u, myB, 16);
    return myB;
  } else {
    // HMAX == 12 (uses 16-way butterfly with 0-padded slots 12..15)
    const bool b0 = (lane & 1) != 0;
    float q0 = (b0 ? bAcc[1]  : bAcc[0])  + __shfl_xor_sync(~0u, b0 ? bAcc[0]  : bAcc[1],  1);
    float q1 = (b0 ? bAcc[3]  : bAcc[2])  + __shfl_xor_sync(~0u, b0 ? bAcc[2]  : bAcc[3],  1);
    float q2 = (b0 ? bAcc[5]  : bAcc[4])  + __shfl_xor_sync(~0u, b0 ? bAcc[4]  : bAcc[5],  1);
    float q3 = (b0 ? bAcc[7]  : bAcc[6])  + __shfl_xor_sync(~0u, b0 ? bAcc[6]  : bAcc[7],  1);
    float q4 = (b0 ? bAcc[9]  : bAcc[8])  + __shfl_xor_sync(~0u, b0 ? bAcc[8]  : bAcc[9],  1);
    float q5 = (b0 ? bAcc[11] : bAcc[10]) + __shfl_xor_sync(~0u, b0 ? bAcc[10] : bAcc[11], 1);
    const bool b1 = (lane & 2) != 0;
    float r0 = (b1 ? q1 : q0) + __shfl_xor_sync(~0u, b1 ? q0 : q1, 2);
    float r1 = (b1 ? q3 : q2) + __shfl_xor_sync(~0u, b1 ? q2 : q3, 2);
    float r2 = (b1 ? q5 : q4) + __shfl_xor_sync(~0u, b1 ? q4 : q5, 2);
    float r3 = 0.f;
    const bool b2 = (lane & 4) != 0;
    float s0 = (b2 ? r1 : r0) + __shfl_xor_sync(~0u, b2 ? r0 : r1, 4);
    float s1 = (b2 ? r3 : r2) + __shfl_xor_sync(~0u, b2 ? r2 : r3, 4);
    const bool b3 = (lane & 8) != 0;
    float myB = (b3 ? s1 : s0) + __shfl_xor_sync(~0u, b3 ? s0 : s1, 8);
    myB += __shfl_xor_sync(~0u, myB, 16);
    return myB;
  }
}

__device__ __forceinline__ int kOff16(int r, int c16) { return r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4); }
__device__ __forceinline__ int vOffPre(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ int bSwz64(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) * 8); }

#endif // F8W12_DEV

// ---------------- Weight Packers (KITE pre-fmaxf !isfinite) ----------------
static __global__ void __launch_bounds__(256)
packWeightsK(const half* __restrict__ W, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
             int K, int N, unsigned* __restrict__ ovf) {
#if F8W12_DEV
  const int NT = (N + 127) >> 7;
  const int NK64 = K >> 6;
  const int nRows = NT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  const int t = rowTot >> 7, cl = rowTot & 127;
  uint8_t* dst = w8 + (size_t)rowTot * (size_t)K + kb * 64;
  const size_t sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;
  if (rowTot >= N) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    if (bad) {
      if (ovf) atomicExch(ovf, 1u);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
        dst[sub * 32 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      sfPair |= (uint16_t)(0xFFu << (8 * sub));
    } else {
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W[(size_t)(k0 + i) * (size_t)N + rowTot]);
        dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
      }
      sfPair |= (uint16_t)(code << (8 * sub));
    }
  }
  sfW[sfIdx] = sfPair;
#else
  (void)W; (void)w8; (void)sfW; (void)K; (void)N; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
packBiasK(const half* __restrict__ Wb, half* __restrict__ wbT, int C, int heads, int hPad,
          unsigned* __restrict__ ovf) {
#if F8W12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= hPad * C) return;
  const int h = idx / C, c = idx - h * C;
  if (h >= heads) {
    wbT[idx] = __float2half(0.f);
    return;
  }
  const half hv = Wb[(size_t)c * (size_t)heads + (size_t)h];
  if (!isfinite(__half2float(hv)) && ovf) atomicExch(ovf, 1u);
  wbT[idx] = hv;
#else
  (void)Wb; (void)wbT; (void)C; (void)heads; (void)hPad; (void)ovf;
#endif
}

// ---------------- Fused Row-Aligned Single-Pass GridIn -> Q8 + Interleaved KV8(K8+Vt8) + G16 ----------------
// C=256: BM=128, BN=64, WM_W=4, WN_W=2 (256 thr, 2 CTAs/SM, ST=4, 49,728 B)
// C=384: BM=96,  BN=64, WM_W=3, WN_W=2 (192 thr, 2 CTAs/SM, ST=3, 49,728 B)
// Zero-SMEM 3-shuffle in-warp 32x32 transpose emits Vt8 directly into tile-contiguous 4 KB KV8 blocks!
template <int C, bool TR, int HMAX>
static __global__ void __launch_bounds__((C == 256 ? 256 : 192), 2)
f8wGridIn1PK(const __grid_constant__ CUtensorMap tmW,
             const P16* __restrict__ pair,
             const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
             const uint16_t* __restrict__ sfW,
             const float* __restrict__ gateBias,
             uint8_t* __restrict__ q8Out, uint8_t* __restrict__ kv8Out, half* __restrict__ g16Out,
             float qScale8,
             const half* __restrict__ wbT, half* __restrict__ biasOut,
             int heads, int n, int nk, int biasStride, bool biasSwap, float biasScale,
             size_t r0, size_t rows, int N, int Wd, unsigned* __restrict__ ovf) {
#if F8W12_DEV
  constexpr int NK64 = C / 64;
  constexpr int BM = (C == 256) ? 128 : 96;
  constexpr int BN = 64, WM_W = BM / 32, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = 32, WN = 32, MT = 2, NT = 4;
  constexpr int ST = (C == 256) ? 4 : 3;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in last stage");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)(ST - 1) * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int jBlocks = (nk + BM - 1) / BM;
  const size_t rlLocal = (size_t)blockIdx.x / (size_t)jBlocks;
  const int jBlock = (int)((size_t)blockIdx.x - rlLocal * (size_t)jBlocks);
  const int j0 = jBlock * BM;
  if (rlLocal >= rows) return;

  const int nt64 = (N + 63) >> 6;
  const int gSteps = nt64 * NK64;
  const int nTiles = nk >> 6;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueW = [&](int s, int t64, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, t64 * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST - 1; ++gs) {
      if (gs < gSteps) {
        issueW(gs, gs / NK64, gs % NK64);
      }
    }
  }

  constexpr int RPW = BM / NW;
  constexpr float INV_C = 1.f / (float)C;
  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const int j = j0 + r;
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
    if (j < n) {
      const size_t srcRow = TR ? ((size_t)j * (size_t)n + (r0 + rlLocal))
                               : ((r0 + rlLocal) * (size_t)n + (size_t)j);
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * INV_C;
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * INV_C + 1e-5f);

      float bAcc[HMAX > 0 ? HMAX : 1];
      if constexpr (HMAX > 0) {
#pragma unroll
        for (int hh = 0; hh < HMAX; ++hh) bAcc[hh] = 0.f;
      }
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const int c = kb * 64 + lane * 2;
        const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
        const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
        const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
        const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
        badProl |= !(isfinite(y0) && isfinite(y1));
        if constexpr (HMAX > 0) {
#pragma unroll
          for (int hh = 0; hh < HMAX; ++hh) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + hh * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[hh] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[hh]));
          }
        }
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
      if constexpr (HMAX > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<HMAX>(bAcc, lane);
        const int hLim = heads < HMAX ? heads : HMAX;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
      } else {
        (void)bAcc;
      }
    } else {
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

  if constexpr (HMAX > 0) {
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    constexpr int NTH = NW * 32;
    if (biasSwap == TR) {
      constexpr int GRP_PER_H = BM / 8;
      for (int p = tid; p < heads * GRP_PER_H; p += NTH) {
        const int hh = p / GRP_PER_H, grp8 = p - hh * GRP_PER_H;
        const int rStart = grp8 * 8;
        const int jStart = j0 + rStart;
        if (jStart >= n) continue;
        half* dstB = biasOut + ((size_t)hh * (size_t)n + rlLocal) * (size_t)biasStride;
        if (jStart + 8 <= n) {
          *reinterpret_cast<uint4*>(dstB + jStart) = *reinterpret_cast<const uint4*>(sB + hh * BM + rStart);
          if (biasStride > n && jStart + 8 == n) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
          }
        } else {
          for (int k = 0; jStart + k < n; ++k) dstB[jStart + k] = sB[hh * BM + rStart + k];
          if (biasStride > n) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += NTH) {
        const int hh = p / BM, r = p - hh * BM;
        const int j = j0 + r;
        if (j >= n) continue;
        const size_t piw = TR ? (size_t)j : rlLocal;
        const size_t pjw = TR ? rlLocal : (size_t)j;
        const size_t biw = biasSwap ? pjw : piw;
        const size_t bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)hh * (size_t)n + biw) * (size_t)biasStride;
        dstB[bjw] = sB[hh * BM + r];
        if (biasStride > n && (int)bjw + 1 == n) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)biasStride; (void)biasSwap; (void)biasScale;
  }

  uint32_t sAPack[NK64];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const uint32_t s0_ = (uint32_t)sSfX[kb * BM + rA0];
    const uint32_t s1_ = (uint32_t)sSfX[kb * BM + rA0 + 16];
    sAPack[kb] = s0_ | (s1_ << 16);
  }
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) {
    issueW(ST - 1, (ST - 1) / NK64, (ST - 1) % NK64);
  }

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
  bool badEpi = false;

  int curS = 0, curPh = 0, prevS = 0, prevPh = 0;
  int nextT = 0, nextK = ST;
  while (nextK >= NK64) { nextK -= NK64; ++nextT; }

  const int jWarp = j0 + wm * WM;
  for (int t64 = 0; t64 < nt64; ++t64) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;
    }

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = t64 * NK64 + kb;
      if (tid == 0 && gs >= 1 && nextT < nt64) {
        mb_wait(bars + 8 * (ST + prevS), (uint32_t)prevPh);
        issueW(prevS, nextT, nextK);
        if (++nextK == NK64) { nextK = 0; ++nextT; }
      }
      const uint16_t* pB = sfW + ((size_t)(t64 >> 1) * NK64 + kb) * 128 + ((t64 & 1) << 6) + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, (uint32_t)curPh);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES);
      const uint32_t sA0 = sAPack[kb] & 0xFFFFu;
      const uint32_t sA1 = sAPack[kb] >> 16;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg0[4], aReg1[4];
        ldsm4(aReg0, sXbase + offA(kb, 0, kk));
        ldsm4(aReg1, sXbase + offA(kb, 1, kk));
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          if (kk == 0) {
            mx8<0>(af[0][np_],     aReg0, r[0], r[1], sA0, sBReg[np_]);
            mx8<0>(af[0][np_ + 1], aReg0, r[2], r[3], sA0, sBReg[np_ + 1]);
            mx8<0>(af[1][np_],     aReg1, r[0], r[1], sA1, sBReg[np_]);
            mx8<0>(af[1][np_ + 1], aReg1, r[2], r[3], sA1, sBReg[np_ + 1]);
          } else {
            mx8<1>(af[0][np_],     aReg0, r[0], r[1], sA0, sBReg[np_]);
            mx8<1>(af[0][np_ + 1], aReg0, r[2], r[3], sA0, sBReg[np_ + 1]);
            mx8<1>(af[1][np_],     aReg1, r[0], r[1], sA1, sBReg[np_]);
            mx8<1>(af[1][np_ + 1], aReg1, r[2], r[3], sA1, sBReg[np_ + 1]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prevS = curS; prevPh = curPh;
      if (++curS == ST) { curS = 0; curPh ^= 1; }
    }

    const int cBase = t64 * BN + wn * WN;
    if (cBase < N) {
      int role = 0, cRel = cBase;
      if (cRel >= Wd) { cRel -= Wd; ++role; }
      if (cRel >= Wd) { cRel -= Wd; ++role; }
      if (cRel >= Wd) { cRel -= Wd; ++role; }
      const int h = cRel >> 5;
      if (role == 2) {
        // V -> ZERO-SMEM 3-shuffle in-warp 32x32 transpose directly into tile-contiguous KV8[rl, h, t64_k, 2048 + d*64 + kIn]!
        uint32_t vp0[MT][2], vp1[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int jTok = jWarp + mt * 16 + hr * 8 + g;
            const bool liveTok = (jTok < n);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              const __half2 hv = __floats2half2_rn(hr == 0 ? fv[0] : fv[2], hr == 0 ? fv[1] : fv[3]);
              uint32_t u; memcpy(&u, &hv, 4);
              if (liveTok) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            vp0[mt][hr] = liveTok ? e4m3x4(hw[0], hw[1]) : 0u;
            vp1[mt][hr] = liveTok ? e4m3x4(hw[2], hw[3]) : 0u;
          }
        }
        if (jWarp < nk) {
          const int t64_k = jWarp >> 6;
          const int kInBase = (jWarp & 63) + ((g >= 4) ? 16 : 0);
          const int dOffIn4 = ((g & 1) << 1) | ((g >> 1) & 1);
          const size_t tileBase = (((rlLocal * (size_t)heads + (size_t)h) * (size_t)nTiles + (size_t)t64_k) << 12) + 2048u;
          auto flushHalf = [&](int sub) {
            uint32_t x[4];
            x[0] = sub ? vp1[0][0] : vp0[0][0];
            x[1] = sub ? vp1[0][1] : vp0[0][1];
            x[2] = sub ? vp1[1][0] : vp0[1][0];
            x[3] = sub ? vp1[1][1] : vp0[1][1];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t p = __shfl_xor_sync(~0u, x[k], 4);
              x[k] = ((g & 1) == 0) ? __byte_perm(x[k], p, 0x5140u) : __byte_perm(p, x[k], 0x7362u);
              const uint32_t q = __shfl_xor_sync(~0u, x[k], 8);
              x[k] = ((g & 2) == 0) ? __byte_perm(x[k], q, 0x5410u) : __byte_perm(q, x[k], 0x7632u);
            }
            const uint32_t sA = __shfl_xor_sync(~0u, (g < 4) ? x[2] : x[0], 16);
            const uint32_t sB = __shfl_xor_sync(~0u, (g < 4) ? x[3] : x[1], 16);
            // Emit Vt8 in MMA-K-permuted order per 16 keys: [0,1,8,9], [2,3,10,11], [4,5,12,13], [6,7,14,15]
            // so f8wAttnBf16Sm12K's P accumulators feed directly into mma.m16n8k32 without any shuffle!
            const uint32_t a0 = (g < 4) ? x[0] : sA;
            const uint32_t b0 = (g < 4) ? x[1] : sB;
            const uint32_t a1 = (g < 4) ? sA   : x[2];
            const uint32_t b1 = (g < 4) ? sB   : x[3];
            const uint32_t w0 = __byte_perm(a0, b0, 0x5410u);
            const uint32_t w1 = __byte_perm(a0, b0, 0x7632u);
            const uint32_t w2 = __byte_perm(a1, b1, 0x5410u);
            const uint32_t w3 = __byte_perm(a1, b1, 0x7632u);
            const int d = tig * 8 + sub * 4 + dOffIn4;
            stCsU4(reinterpret_cast<uint4*>(kv8Out + tileBase + (size_t)d * 64u + (size_t)kInBase),
                   make_uint4(w0, w1, w2, w3));
          };
          flushHalf(0);
          flushHalf(1);
        }
      } else if (role == 3) {
        // G -> G16 [rows, n, Wd]
        const int cDst = cRel + tig * 8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int jTok = jWarp + mt * 16 + hr * 8 + g;
            const bool liveTok = (jTok < n);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              float f0 = hr == 0 ? fv[0] : fv[2];
              float f1 = hr == 0 ? fv[1] : fv[3];
              if (gateBias != nullptr) {
                const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + cRel + j * 8 + tig * 2));
                f0 += gb.x; f1 += gb.y;
              }
              const __half2 hv = __floats2half2_rn(f0, f1);
              uint32_t u; memcpy(&u, &hv, 4);
              if (liveTok) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (liveTok) {
              stCsU4(reinterpret_cast<uint4*>(g16Out + (rlLocal * (size_t)n + (size_t)jTok) * (size_t)Wd + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      } else if (role == 0) {
        // Q -> Q8 [rows, n, Wd] pre-scaled by qScale8
        const int cDst = cRel + tig * 8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int jTok = jWarp + mt * 16 + hr * 8 + g;
            const bool liveTok = (jTok < n);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              const float f0 = (hr == 0 ? fv[0] : fv[2]) * qScale8;
              const float f1 = (hr == 0 ? fv[1] : fv[3]) * qScale8;
              const __half2 hv = __floats2half2_rn(f0, f1);
              uint32_t u; memcpy(&u, &hv, 4);
              if (liveTok) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (liveTok) {
              stCsU2(reinterpret_cast<uint2*>(q8Out + (rlLocal * (size_t)n + (size_t)jTok) * (size_t)Wd + cDst),
                     make_uint2(e4m3x4(hw[0], hw[1]), e4m3x4(hw[2], hw[3])));
            }
          }
        }
      } else {
        // role == 1: K -> KV8[rl, h, t64_k, 0 + (j&63)*32 + tig*8] (zero-padded for n <= j < nk!)
        const int dDst = tig * 8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int jTok = jWarp + mt * 16 + hr * 8 + g;
            const bool liveTok = (jTok < n);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              const __half2 hv = __floats2half2_rn(hr == 0 ? fv[0] : fv[2], hr == 0 ? fv[1] : fv[3]);
              uint32_t u; memcpy(&u, &hv, 4);
              if (liveTok) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (jTok < nk) {
              const int t64_k = jTok >> 6;
              const int kIn = jTok & 63;
              const size_t tileBase = (((rlLocal * (size_t)heads + (size_t)h) * (size_t)nTiles + (size_t)t64_k) << 12);
              const uint2 packed = liveTok ? make_uint2(e4m3x4(hw[0], hw[1]), e4m3x4(hw[2], hw[3])) : make_uint2(0u, 0u);
              stCsU2(reinterpret_cast<uint2*>(kv8Out + tileBase + (size_t)kIn * 32u + (size_t)dDst), packed);
            }
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias;
  (void)q8Out; (void)kv8Out; (void)g16Out; (void)qScale8; (void)wbT; (void)biasOut;
  (void)heads; (void)n; (void)nk; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)rows; (void)N; (void)Wd; (void)ovf;
#endif
}

// ---------------- Consumer Attention Kernel: 0-Spill Interleaved-KV8 flash8 (BK=64, BQ=128, D=32) ----------------
// Supports RR=4 (65,536 B, 1 CTA/SM, 2x L2 B reuse) and RR=2 (49,152 B, 2 CTAs/SM for short grids).
template <int RR>
static __global__ void __launch_bounds__(128 * RR, RR == 2 ? 2 : 1)
f8wAttnBf16Sm12K(const uint8_t* __restrict__ Q8, const uint8_t* __restrict__ KV8,
                 const half* __restrict__ G16, const half* __restrict__ bias, int biasStride,
                 __nv_bfloat16* __restrict__ out, int n, int nTiles, int heads, size_t rows,
                 int sw, size_t outRowStride, size_t outPosStride, unsigned* __restrict__ pvOvf) {
#if F8W12_DEV
  constexpr int BQ = 128, BK = 64, LDB = 64, D = 32, MT = 2;
  constexpr size_t STAGE = (size_t)RR * 4096u + (size_t)BQ * LDB * 2u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rows + RR - 1) / RR;
    unsigned b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    unsigned qt = blockIdx.x;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
      const unsigned left = ph - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * (unsigned)sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    rlOut = (size_t)(b % (unsigned)perHead) * RR + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    q0Out = (int)qt * BQ;
  };

  const uint8_t* kvPtr;
  const half* bPtr;
  uint32_t qa[MT][4];
  uint32_t flags = 0u;
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int W = heads * D;
    const int hQi = tid >> 3, hBc = (tid & 7) * 8;
    kvPtr = KV8 + (rl * (size_t)heads + (size_t)h) * (size_t)nTiles * 4096u;
    bPtr  = bias + ((size_t)h * (size_t)n + (size_t)(q0 + hQi)) * (size_t)biasStride + (size_t)hBc;
    const int bLive = n - (q0 + hQi);
    if constexpr (RR == 4) {
      flags = (uint32_t)(0 < bLive) | ((uint32_t)(64 < bLive) << 1) | ((uint32_t)((q0 + warp * 32) < n) << 2);
    } else {
      flags = (uint32_t)(0 < bLive) | ((uint32_t)(32 < bLive) << 1) | ((uint32_t)(64 < bLive) << 2) |
              ((uint32_t)(96 < bLive) << 3) | ((uint32_t)((q0 + warp * 32) < n) << 4);
    }
    const uint8_t* qb = Q8 + (rl * (size_t)n) * (size_t)W + (size_t)(h * D);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
      qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 4 * tig) : 0u;
      qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 4 * tig) : 0u;
      qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 16 + 4 * tig) : 0u;
      qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 16 + 4 * tig) : 0u;
    }
  }

  auto issueFull = [&](uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * 4096u + (size_t)kOff16(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * 4096u + 2048u + (size_t)vOffPre(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR * 4096u + (size_t)bSwz64(hQi, hC8) * 2u);
    cp16A(kDst, kvPtr + (size_t)(hKr * 32 + hKc * 16));
    cp16A(vDst, kvPtr + 2048u + (size_t)(hVr * 64 + hVc * 16));
    if constexpr (RR == 4) {
      const size_t bStep64 = (size_t)64 * (size_t)biasStride;
      const bool ok0 = (flags & 1u) != 0u, ok1 = (flags & 2u) != 0u;
      cp16(bDst, ok0 ? bPtr : bias, ok0);
      cp16(bDst + (uint32_t)(64 * LDB * 2), ok1 ? (bPtr + bStep64) : bias, ok1);
    } else {
      const size_t bStep32 = (size_t)32 * (size_t)biasStride;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const bool ok = ((flags >> r) & 1u) != 0u;
        cp16(bDst + (uint32_t)(r * 32 * LDB * 2), ok ? (bPtr + (size_t)r * bStep32) : bias, ok);
      }
    }
    cpCommit();
    kvPtr += 4096u;
    bPtr  += BK;
  };
  auto issueLast = [&](int j0, uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * 4096u + (size_t)kOff16(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * 4096u + 2048u + (size_t)vOffPre(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR * 4096u + (size_t)bSwz64(hQi, hC8) * 2u);
    // Producer zero-pads KV8 tail to nk, so K8 & Vt8 loads are unconditionally safe!
    cp16A(kDst, kvPtr + (size_t)(hKr * 32 + hKc * 16));
    cp16A(vDst, kvPtr + 2048u + (size_t)(hVr * 64 + hVc * 16));
    const bool bOk = (j0 + hBc) < n;
    if constexpr (RR == 4) {
      const size_t bStep64 = (size_t)64 * (size_t)biasStride;
      const bool ok0 = bOk && ((flags & 1u) != 0u), ok1 = bOk && ((flags & 2u) != 0u);
      cp16(bDst, ok0 ? bPtr : bias, ok0);
      cp16(bDst + (uint32_t)(64 * LDB * 2), ok1 ? (bPtr + bStep64) : bias, ok1);
    } else {
      const size_t bStep32 = (size_t)32 * (size_t)biasStride;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const bool ok = bOk && (((flags >> r) & 1u) != 0u);
        cp16(bDst + (uint32_t)(r * 32 * LDB * 2), ok ? (bPtr + (size_t)r * bStep32) : bias, ok);
      }
    }
    cpCommit();
  };

  if (nTiles > 1) issueFull(0u); else issueLast(0, 0u);

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u};

  auto runTile = [&](int tile, uint32_t soff, auto isLastTag) {
    constexpr bool LAST = decltype(isLastTag)::value;
    cpWait<0>();
    __syncthreads();
    if constexpr (!LAST) {
      const uint32_t nxtSoff = (uint32_t)STAGE - soff;
      if (tile + 2 < nTiles) issueFull(nxtSoff);
      else                   issueLast((tile + 1) * BK, nxtSoff);
    }
    const bool wLive = (RR == 4) ? ((flags & 4u) != 0u) : ((flags & 16u) != 0u);
    if (wLive) {
      const int qm = lane >> 3, l7 = lane & 7;
      const int bRowL = l7 + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR * 4096u + (size_t)((warp * 32 + bRowL) * LDB) * 2u);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rg * 4096u + (size_t)kOff16((qm >> 1) * 8 + l7, qm & 1));
      uint32_t sh[MT][8][2];
      if constexpr (!LAST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4]; ldsm4(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t kb[4]; ldsm4(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      } else {
        const int liveK = n - tile * BK;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4]; ldsm4(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          if (nt * 8 >= liveK) continue;
          uint32_t kb[4]; ldsm4(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        uint32_t bm = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                    asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
        // Safe for all finite FP16 mxH: rn_f16(mxH + 0.25) - mxH <= 0.5, so 2^(bm - (mxH - 8)) <= 2^8.5 = 362.04 < 448 (E4M3 max).
        const uint32_t thr = asU32(__hadd2(asH2(mxH[mt]), asH2(0x34003400u)));
        const bool over = (tile == 0) || (asU32(__hgt2(asH2(bm), asH2(thr))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32(__hmax2(asH2(mxH[mt]), asH2(bm)));
          const float2 mf = __half22float2(asH2(mxH[mt])), nf = __half22float2(asH2(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if constexpr (LAST) { if (t * 32 >= (n - tile * BK)) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t hnPair = asU32(__hsub2(asH2(mxH[mt]), asH2(0x48004800u)));
          const __half2 hn0 = asH2(__byte_perm(hnPair, hnPair, 0x1010u));
          const __half2 hn1 = asH2(__byte_perm(hnPair, hnPair, 0x3232u));
          if constexpr (!LAST) {
            auto ex = [&](int nt, int hr) -> uint32_t {
              return ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0)));
            };
            pa[mt][0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[mt][1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[mt][2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[mt][3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - tile * BK;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32(__hsub2(asH2(sh[mt][nt][hr]), hr ? hn1 : hn0))));
            };
            pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
        }
        const uint32_t Vbase = sb + soff + (uint32_t)((size_t)rg * 4096u + 2048u + (size_t)vOffPre((qm >> 1) * 8 + l7, (t * 2) + (qm & 1)));
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t v1[4]; ldsm4(v1, Vbase + (uint32_t)(et * 8 * BK));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8f(o[mt][et],     pa[mt], v1[0], v1[1]);
            mma8f(o[mt][et + 1], pa[mt], v1[2], v1[3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
        }
      }
    }
  };

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE;
  for (int tile = 0; tile < nTiles - 1; ++tile) {
    runTile(tile, (tile & 1) ? S1 : S0, std::false_type{});
  }
  runTile(nTiles - 1, ((nTiles - 1) & 1) ? S1 : S0, std::true_type{});

  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  const bool wLive = (RR == 4) ? ((flags & 4u) != 0u) : ((flags & 16u) != 0u);
  if (!wLive || !live) return;
  const int W = heads * D;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][1]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][1];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4)       = make_float2(o[mt][et][0] * inv0, o[mt][et][1] * inv0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] * inv1, o[mt][et][3] * inv1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      const uint4 gt = *reinterpret_cast<const uint4*>(G16 + (rl * (size_t)n + (size_t)i) * (size_t)W + (size_t)(h * D + e));
      auto gated = [&](float x, float y, uint32_t f) -> uint32_t {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
        const __nv_bfloat162 z = __floats2bfloat162_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
        const uint32_t zu = *reinterpret_cast<const uint32_t*>(&z);
        bad |= ((zu & 0x7F80u) == 0x7F80u) | ((zu & 0x7F800000u) == 0x7F800000u);
        return zu;
      };
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + (size_t)(h * D + e)) =
        make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)Q8; (void)KV8; (void)G16; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)nTiles; (void)heads; (void)rows; (void)sw; (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

// ---------------- Host TMA Encoder & Per-Device Readiness (LDD_LIBCUDA=0, capture-safe) ----------------
using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn getTmaEncodeFn() {
  static std::atomic<TmaEncodeFn> cached{nullptr};
  TmaEncodeFn fn = cached.load(std::memory_order_acquire);
  if (fn) return fn;
  void* p = nullptr;
  cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
  const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
  const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
    (void)cudaGetLastError();
    return nullptr;
  }
  fn = reinterpret_cast<TmaEncodeFn>(p);
  cached.store(fn, std::memory_order_release);
  return fn;
}

bool encodeWeightMap64(CUtensorMap* out, const uint8_t* w8, int K, int N) {
  if (!out || !w8 || K <= 0 || N <= 0 || (K & 63) != 0) return false;
  TmaEncodeFn fn = getTmaEncodeFn();
  if (!fn) return false;
  const int nT = (N + 127) >> 7;
  const cuuint64_t dims[2] = { (cuuint64_t)K, (cuuint64_t)(nT * 128) };
  const cuuint64_t strides[1] = { (cuuint64_t)K };
  const cuuint32_t box[2] = { 64u, 64u };
  const cuuint32_t elemStr[2] = { 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(w8),
            dims, strides, box, elemStr, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static bool prepKernel(const void* fn, int nThreads, size_t dynSmem, int targetBin, size_t maxSmem, bool& apiErr) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    apiErr = true;
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
      a.maxThreadsPerBlock < nThreads || (size_t)a.sharedSizeBytes + dynSmem > maxSmem) {
    return false;
  }
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dynSmem) != cudaSuccess) {
      apiErr = true;
      (void)cudaGetLastError();
      return false;
    }
  }
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, nThreads, dynSmem) != cudaSuccess) {
    apiErr = true;
    (void)cudaGetLastError();
    return false;
  }
  return blocks >= 1;
}

static std::atomic<int8_t> sDevReady[64]{};
static std::mutex sInitMu;

bool ready(cudaStream_t stream) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone)
      (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  const int8_t cached = sDevReady[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    if (cap == cudaStreamCaptureStatusNone) (void)cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lk(sInitMu);
  const int8_t again = sDevReady[dev].load(std::memory_order_acquire);
  if (again != 0) return again > 0;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int targetBin = prop.major * 10 + prop.minor;
  if ((targetBin != 120 && targetBin != 121) || prop.multiProcessorCount < LF_WIDE_F8_SM12_MIN_SMS ||
      prop.sharedMemPerBlockOptin < SMEM_ATTN_RR4 || !getTmaEncodeFn()) {
    sDevReady[dev].store(-1, std::memory_order_release);
    return false;
  }
  bool apiErr = false;
  const size_t maxS = (size_t)prop.sharedMemPerBlockOptin;
  bool ok = prepKernel((const void*)packWeightsK, 256, 0, targetBin, maxS, apiErr) &&
            prepKernel((const void*)packBiasK, 256, 0, targetBin, maxS, apiErr) &&
            prepKernel((const void*)f8wAttnBf16Sm12K<4>, 512, SMEM_ATTN_RR4, targetBin, maxS, apiErr) &&
            prepKernel((const void*)f8wAttnBf16Sm12K<2>, 256, SMEM_ATTN_RR2, targetBin, maxS, apiErr);
#if (LF_WIDE_F8_SM12 & 1)
  ok = ok &&
       prepKernel((const void*)f8wGridIn1PK<256, false, 0>, 256, SMEM_256, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<256, true,  0>, 256, SMEM_256, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<256, false, 8>, 256, SMEM_256, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<256, true,  8>, 256, SMEM_256, targetBin, maxS, apiErr);
#endif
#if (LF_WIDE_F8_SM12 & 2)
  ok = ok &&
       prepKernel((const void*)f8wGridIn1PK<384, false, 0>,  192, SMEM_384, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<384, true,  0>,  192, SMEM_384, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<384, false, 12>, 192, SMEM_384, targetBin, maxS, apiErr) &&
       prepKernel((const void*)f8wGridIn1PK<384, true,  12>, 192, SMEM_384, targetBin, maxS, apiErr);
#endif
  if (apiErr) return false;
  sDevReady[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
#else
  (void)stream;
  return false;
#endif
}

bool packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream) {
  if (!W || !w8 || !sfW || K <= 0 || N <= 0 || (K & 63) != 0) return false;
  const int nT = (N + 127) >> 7;
  const int total = nT * 128 * (K >> 6);
  packWeightsK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, w8, sfW, K, N, ovf);
  return cudaPeekAtLastError() == cudaSuccess;
}

bool packBiasWeights(const half* Wb, half* wbT, int C, int heads, int hPad, unsigned* ovf, cudaStream_t stream) {
  if (!Wb || !wbT || C <= 0 || heads <= 0 || hPad < heads) return false;
  const int total = hPad * C;
  packBiasK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wb, wbT, C, heads, hPad, ovf);
  return cudaPeekAtLastError() == cudaSuccess;
}

static bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (!a || !b || !aBytes || !bBytes) return false;
  const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
  const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
  if (ua > UINTPTR_MAX - aBytes || ub > UINTPTR_MAX - bBytes) return true;
  return ua < ub + bBytes && ub < ua + aBytes;
}

bool launchGridIn(int C, bool tr, bool fuseBias, const float* pairF,
                  const float* lnScale, const float* lnOffset,
                  const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias,
                  const F8WideBuf& outBuf,
                  const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                  int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
  const P16* pair = reinterpret_cast<const P16*>(pairF);
  if (!pair || !lnScale || !lnOffset || !tmW64 || !sfW || !outBuf.q8 || !outBuf.kv8 || !outBuf.g16) return false;
  if (n <= 0 || n > INT_MAX - 63 || rows == 0 || Wd <= 0 || Wd > 16384 || N != 4 * Wd) return false;
  if (outBuf.nk < ((n + 63) & ~63) || (outBuf.nk & 63) != 0) return false;
  if (fuseBias && (!wbT || !biasOut || biasStride < n || (biasStride & 7) != 0 || r0 != 0 || rows != (size_t)n)) return false;
  if (rows > SIZE_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
  if (prs > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  if (rows > SIZE_MAX / (size_t)heads || rows * (size_t)heads > SIZE_MAX / ((size_t)(outBuf.nk >> 6) * 4096u)) return false;
  const size_t qBytes = prs * (size_t)Wd;
  const size_t gBytes = prs * (size_t)Wd * sizeof(half);
  const size_t kvBytes = rows * (size_t)heads * (size_t)(outBuf.nk >> 6) * 4096u;
  const size_t pairBytes = (size_t)n * (size_t)n * (size_t)C * sizeof(P16);
  const size_t bBytes = fuseBias ? (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half) : 0u;
  if (rangesOverlap(outBuf.q8, qBytes, outBuf.g16, gBytes) ||
      rangesOverlap(outBuf.q8, qBytes, outBuf.kv8, kvBytes) ||
      rangesOverlap(outBuf.g16, gBytes, outBuf.kv8, kvBytes) ||
      rangesOverlap(outBuf.q8, qBytes, pair, pairBytes) ||
      rangesOverlap(outBuf.g16, gBytes, pair, pairBytes) ||
      rangesOverlap(outBuf.kv8, kvBytes, pair, pairBytes)) return false;
  if (fuseBias && (rangesOverlap(biasOut, bBytes, pair, pairBytes) ||
                   rangesOverlap(biasOut, bBytes, outBuf.q8, qBytes) ||
                   rangesOverlap(biasOut, bBytes, outBuf.g16, gBytes) ||
                   rangesOverlap(biasOut, bBytes, outBuf.kv8, kvBytes))) return false;
#if (LF_WIDE_F8_SM12 & 1)
  if (C == 256) {
    if (heads != 8 || Wd != 256 || N != 1024) return false;
    const size_t jBlocks = (size_t)((outBuf.nk + 127) / 128);
    const size_t gridX = rows * jBlocks;
    if (gridX == 0 || gridX > 0x7FFFFFFFu) return false;
    if (fuseBias) {
      if (tr) f8wGridIn1PK<256, true,  8><<<(unsigned)gridX, 256, SMEM_256, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, wbT, biasOut, heads, n, outBuf.nk, biasStride, biasSwap, biasScale, r0, rows, N, Wd, ovf);
      else    f8wGridIn1PK<256, false, 8><<<(unsigned)gridX, 256, SMEM_256, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, wbT, biasOut, heads, n, outBuf.nk, biasStride, biasSwap, biasScale, r0, rows, N, Wd, ovf);
    } else {
      if (tr) f8wGridIn1PK<256, true,  0><<<(unsigned)gridX, 256, SMEM_256, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, nullptr, nullptr, heads, n, outBuf.nk, 0, false, 1.f, r0, rows, N, Wd, ovf);
      else    f8wGridIn1PK<256, false, 0><<<(unsigned)gridX, 256, SMEM_256, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, nullptr, nullptr, heads, n, outBuf.nk, 0, false, 1.f, r0, rows, N, Wd, ovf);
    }
    return cudaPeekAtLastError() == cudaSuccess;
  }
#endif
#if (LF_WIDE_F8_SM12 & 2)
  if (C == 384) {
    if (heads != 12 || Wd != 384 || N != 1536) return false;
    const size_t jBlocks = (size_t)((outBuf.nk + 95) / 96);
    const size_t gridX = rows * jBlocks;
    if (gridX == 0 || gridX > 0x7FFFFFFFu) return false;
    if (fuseBias) {
      if (tr) f8wGridIn1PK<384, true,  12><<<(unsigned)gridX, 192, SMEM_384, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, wbT, biasOut, heads, n, outBuf.nk, biasStride, biasSwap, biasScale, r0, rows, N, Wd, ovf);
      else    f8wGridIn1PK<384, false, 12><<<(unsigned)gridX, 192, SMEM_384, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, wbT, biasOut, heads, n, outBuf.nk, biasStride, biasSwap, biasScale, r0, rows, N, Wd, ovf);
    } else {
      if (tr) f8wGridIn1PK<384, true,  0><<<(unsigned)gridX, 192, SMEM_384, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, nullptr, nullptr, heads, n, outBuf.nk, 0, false, 1.f, r0, rows, N, Wd, ovf);
      else    f8wGridIn1PK<384, false, 0><<<(unsigned)gridX, 192, SMEM_384, stream>>>(*tmW64, pair, lnScale, lnOffset, sfW, gateBias, outBuf.q8, outBuf.kv8, outBuf.g16, outBuf.qScale8, nullptr, nullptr, heads, n, outBuf.nk, 0, false, 1.f, r0, rows, N, Wd, ovf);
    }
    return cudaPeekAtLastError() == cudaSuccess;
  }
#endif
  return false;
}

bool launchAttn(const F8WideBuf& inBuf, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, size_t rows, int sw, size_t outRowStride, size_t outPosStride,
                unsigned* pvOvf, cudaStream_t stream) {
  if (!inBuf.q8 || !inBuf.kv8 || !inBuf.g16 || !bias || !out) return false;
  if (n <= 0 || n > INT_MAX - 63 || inBuf.nk < ((n + 63) & ~63) || (inBuf.nk & 63) != 0) return false;
  if (heads <= 0 || heads > 65535 || rows == 0 || biasStride < n || (biasStride & 7) != 0) return false;
  if ((outRowStride & 7u) != 0 || (outPosStride & 7u) != 0) return false;
  if ((((uintptr_t)inBuf.q8 | (uintptr_t)inBuf.kv8 | (uintptr_t)inBuf.g16 | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
  if (rows > SIZE_MAX / (size_t)n) return false;
  const int nTiles = inBuf.nk >> 6;
  const int W = heads * 32;
  const size_t prs = rows * (size_t)n;
  if (prs > SIZE_MAX / ((size_t)W * sizeof(half))) return false;
  if (rows > SIZE_MAX / (size_t)heads || rows * (size_t)heads > SIZE_MAX / ((size_t)nTiles * 4096u)) return false;
  const size_t qBytes = prs * (size_t)W;
  const size_t gBytes = prs * (size_t)W * sizeof(half);
  const size_t kvBytes = rows * (size_t)heads * (size_t)nTiles * 4096u;
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  const size_t oElems = (rows - 1u) * outRowStride + (size_t)(n - 1) * outPosStride + (size_t)W;
  const size_t oBytes = oElems * sizeof(__nv_bfloat16);
  if (rangesOverlap(out, oBytes, inBuf.q8, qBytes) ||
      rangesOverlap(out, oBytes, inBuf.kv8, kvBytes) ||
      rangesOverlap(out, oBytes, inBuf.g16, gBytes) ||
      rangesOverlap(out, oBytes, bias, bBytes)) return false;
  const bool useRR4 = (rows >= 64);
  const int rr = useRR4 ? 4 : 2;
  const size_t per = (size_t)(65535 / heads) * (size_t)rr;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + 127) / 128), (unsigned)(((r + (size_t)rr - 1) / (size_t)rr) * (size_t)heads));
    const uint8_t* qAt  = inBuf.q8  + at * (size_t)n * (size_t)W;
    const uint8_t* kvAt = inBuf.kv8 + at * (size_t)heads * (size_t)nTiles * 4096u;
    const half*    gAt  = inBuf.g16 + at * (size_t)n * (size_t)W;
    __nv_bfloat16* oAt  = out       + at * outRowStride;
    if (useRR4) {
      f8wAttnBf16Sm12K<4><<<grid, 512, SMEM_ATTN_RR4, stream>>>(qAt, kvAt, gAt, bias, biasStride, oAt, n, nTiles, heads, r, sw, outRowStride, outPosStride, pvOvf);
    } else {
      f8wAttnBf16Sm12K<2><<<grid, 256, SMEM_ATTN_RR2, stream>>>(qAt, kvAt, gAt, bias, biasStride, oAt, n, nTiles, heads, r, sw, outRowStride, outPosStride, pvOvf);
    }
    if (cudaPeekAtLastError() != cudaSuccess) return false;
  }
  return true;
}

} // namespace f8w12

#endif

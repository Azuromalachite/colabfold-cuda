// Standalone TU for BioEmu-2's Hopper (sm_90a) fused WGMMA SwiGLU transitions (LF_BE2_GLU_SM90=0).
// Eliminates materializing h12 [rows, 2*I] in HBM and the separate swigluInterleaved8K kernel launch
// while reading BioEmu-2's existing interleaved-4 w12 mirror directly (zero extra weight VRAM).
//
// Kernels (all 0 B stack frame, 0 B spills, <= 128 regs/thread on sm_90a):
//   - glu90UpK128K<BM, BN>: dedicated 2-stage zero-loop pipeline for C == 128 (atom_block, msa).
//   - glu90UpGenK<BM, BN, 3>: 3-stage zero-bubble wgmma_wait<1> pipeline for C == 256
//     (pairwise_conditioner). Wide compute-bound transitions (C == 768/896) remain on cuBLASLt.
//
// Pure compile-time control by default (LF_BE2_GLU_SM90_ENV=0): zero getenv, zero exit printers,
// zero per-launch locks. Compiles as an empty stub when LF_BE2_GLU_SM90=0 and on non-sm_90a archs.
#include "glu90.h"

#if LF_BE2_GLU_SM90
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#if LF_BE2_GLU_SM90_ENV
#include <cstdio>
#include <cstdlib>
#endif

namespace be2_glu90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_BE2_GLU90_DEV 1
#else
#define LF_BE2_GLU90_DEV 0
#endif

namespace {

#if LF_BE2_GLU90_DEV
static __global__ void __launch_bounds__(32) glu90ProbeK() {}
#else
static __global__ void glu90ProbeK() {}
#endif

#if LF_BE2_GLU90_DEV

#define BE2_GLU90_DEVI static __device__ __forceinline__

BE2_GLU90_DEVI uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

BE2_GLU90_DEVI float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

BE2_GLU90_DEVI float fastSiluF(float x) {
  return x * fastSigm(x);
}

BE2_GLU90_DEVI void cp16(uint32_t dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
}

BE2_GLU90_DEVI void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
BE2_GLU90_DEVI void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

BE2_GLU90_DEVI void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

BE2_GLU90_DEVI void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

BE2_GLU90_DEVI void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
BE2_GLU90_DEVI void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// Zero-instruction compiler barrier so cicc cannot hoist epilogue math above wgmma.wait_group 0.
BE2_GLU90_DEVI void fence_acc32(float (&d)[32]) {
  asm volatile(""
               : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
                 "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
                 "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
                 "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
                 "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]));
}

// SS-mode Hopper WGMMA: D[64 x 64, f32] = A[64 x 16, f16 K-major SMEM] * B[64 x 16, f16 K-major SMEM]^T
template <int OFFA, int OFFB, int SD>
BE2_GLU90_DEVI void wgmma_f16_n64(float (&d)[32], uint32_t alo, uint32_t ahi,
                                  uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
        "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
        "add.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
        "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "da, db, 0, 1, 1, 0, 0;\n}\n"
        : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),
          "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
          "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]),
          "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
          "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
        "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
        "add.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
        "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "da, db, 1, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int SD0>
BE2_GLU90_DEVI void stepUpWgmma64(float (&gate)[32], float (&up)[32],
                                  uint32_t aLo, uint32_t b1Lo, uint32_t b2Lo) {
  constexpr uint32_t dHi = WGMMA_DESC_SW128_HI;
  wgmma_fence();
  wgmma_f16_n64<0,  0,  SD0>(gate, aLo, dHi, b1Lo, dHi);
  wgmma_f16_n64<0,  0,  SD0>(up,   aLo, dHi, b2Lo, dHi);
  wgmma_f16_n64<32, 32, 1>(gate, aLo, dHi, b1Lo, dHi);
  wgmma_f16_n64<32, 32, 1>(up,   aLo, dHi, b2Lo, dHi);
  wgmma_f16_n64<64, 64, 1>(gate, aLo, dHi, b1Lo, dHi);
  wgmma_f16_n64<64, 64, 1>(up,   aLo, dHi, b2Lo, dHi);
  wgmma_f16_n64<96, 96, 1>(gate, aLo, dHi, b1Lo, dHi);
  wgmma_f16_n64<96, 96, 1>(up,   aLo, dHi, b2Lo, dHi);
  wgmma_commit();
}

// Exact SwiGLU / 64 epilogue -> bank-conflict-free swizzled SMEM staging -> coalesced uint4 STG.128.
template <int BM, int BN, int NTHR>
BE2_GLU90_DEVI void storeSwigluEpilogue(uint8_t* dynSmem,
                                        const float (&gate)[32], const float (&up)[32],
                                        half* __restrict__ g, size_t rows, int I,
                                        size_t m0, int n0, int tid, int wgM, int wgN) {
  half* epiH = reinterpret_cast<half*>(dynSmem);
  const int warpInWg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int t = lane & 3;
  const uint32_t rA = static_cast<uint32_t>(wgM * 64 + warpInWg * 16 + gq);
  const uint32_t rB = rA + 8u;
  const uint32_t nBase = static_cast<uint32_t>(wgN * 64);
  constexpr float invS = 1.f / 64.f;
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j) {
    const float v0 = fastSiluF(gate[4u * j + 0u]) * (up[4u * j + 0u] * invS);
    const float v1 = fastSiluF(gate[4u * j + 1u]) * (up[4u * j + 1u] * invS);
    const float v2 = fastSiluF(gate[4u * j + 2u]) * (up[4u * j + 2u] * invS);
    const float v3 = fastSiluF(gate[4u * j + 3u]) * (up[4u * j + 3u] * invS);
    const uint32_t colSwz = nBase + ((j ^ static_cast<uint32_t>(gq)) << 3) + (static_cast<uint32_t>(t) << 1);
    *reinterpret_cast<half2*>(&epiH[rA * static_cast<uint32_t>(BN) + colSwz]) = __floats2half2_rn(v0, v1);
    *reinterpret_cast<half2*>(&epiH[rB * static_cast<uint32_t>(BN) + colSwz]) = __floats2half2_rn(v2, v3);
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  constexpr int VPR_SHIFT = (BN == 128) ? 4 : 3;
  constexpr int VPR_MASK = VPR - 1;
#pragma unroll
  for (int q = tid; q < TOT_V; q += NTHR) {
    const uint32_t r = static_cast<uint32_t>(q >> VPR_SHIFT);
    const uint32_t jAll = static_cast<uint32_t>(q & VPR_MASK);
    const size_t rowG = m0 + static_cast<size_t>(r);
    if (rowG < rows) {
      const uint32_t subN = jAll & ~7u;
      const uint32_t j = jAll & 7u;
      const uint32_t jSwz = j ^ (r & 7u);
      const uint32_t smemHalf = r * static_cast<uint32_t>(BN) + ((subN | jSwz) << 3);
      *reinterpret_cast<uint4*>(g + rowG * static_cast<size_t>(I) +
                                static_cast<size_t>(n0) + (static_cast<size_t>(jAll) << 3)) =
          *reinterpret_cast<const uint4*>(&epiH[smemHalf]);
    }
  }
}

#endif  // LF_BE2_GLU90_DEV

// Dedicated 2-stage zero-loop Hopper WGMMA kernel for C == 128 (atom_block/transition, msa_transition).
// Zero static __shared__ vars -> dynSmem starts at SMEM offset 0 (1024B-aligned for SW128B).
template <int BM, int BN>
__global__ void __launch_bounds__(Glu90Layout<BM, BN, 2>::NTHR, Glu90Layout<BM, BN, 2>::MIN_BLOCKS)
glu90UpK128K(const half* __restrict__ x, const half* __restrict__ w12,
             half* __restrict__ g, size_t rows, int I) {
#if LF_BE2_GLU90_DEV
  using L = Glu90Layout<BM, BN, 2>;
  constexpr int NTHR = L::NTHR;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PB = L::PB;
  constexpr uint32_t SA_B = L::SA_B;
  constexpr uint32_t SB_B = L::SB_B;
  constexpr uint32_t STAGE_B = L::STAGE_B;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);
  constexpr size_t C = 128u;

  const TileCoord tc = swizzleTile(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                   static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const size_t m0 = static_cast<size_t>(tc.tileM) * static_cast<size_t>(BM);
  const int n0 = tc.tileN * BN;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  const uint32_t smBase = su32(dynSmem);

  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t dBase = smBase + swz128Chunk16(r0, c16);

  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    if (m0 + static_cast<size_t>(r0) + static_cast<size_t>(p * R_STEP) < rows) {
      okAMask |= (1u << p);
    }
  }
  const size_t aOff0 = (m0 + static_cast<size_t>(r0)) * C + c8;
  constexpr size_t aRowStep = static_cast<size_t>(R_STEP) * C;

  const int wRow0 = interleaved4W1Row(n0 + static_cast<int>(r0));
  const half* gW10 = w12 + static_cast<size_t>(wRow0) * C + c8;
  constexpr size_t wRowStep = static_cast<size_t>(2 * R_STEP) * C;
  constexpr size_t w2Off = 4u * C;

  auto issue = [&](uint32_t stByte, size_t kOff) {
    const uint32_t dA = dBase + stByte;
    const uint32_t dB1 = dA + SA_B;
    const uint32_t dB2 = dB1 + SB_B;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA + static_cast<uint32_t>(p) * PASS_B,
           ok ? (x + aOff0 + static_cast<size_t>(p) * aRowStep + kOff) : x, ok);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const half* wp = gW10 + static_cast<size_t>(p) * wRowStep + kOff;
      cp16(dB1 + static_cast<uint32_t>(p) * PASS_B, wp, true);
      cp16(dB2 + static_cast<uint32_t>(p) * PASS_B, wp + w2Off, true);
    }
  };

  const int wg = tid >> 7;
  const int wgM = (BM == 128) ? ((BN == 128) ? (wg >> 1) : wg) : 0;
  const int wgN = (BN == 128) ? (wg & 1) : 0;
  const uint32_t aLo0 = wgmmaDescSw128Lo(smBase + static_cast<uint32_t>(wgM) * 8192u);
  const uint32_t b1Lo0 = wgmmaDescSw128Lo(smBase + SA_B + static_cast<uint32_t>(wgN) * 8192u);
  const uint32_t b2Lo0 = wgmmaDescSw128Lo(smBase + SA_B + SB_B + static_cast<uint32_t>(wgN) * 8192u);

  float gate[32];
  float up[32];

  issue(0u, 0u);
  cp_commit();
  issue(STAGE_B, 64u);
  cp_commit();

  cp_wait<1>();
  fence_proxy_async();
  __syncthreads();
  stepUpWgmma64<0>(gate, up, aLo0, b1Lo0, b2Lo0);

  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();
  constexpr uint32_t st1Q = STAGE_B >> 4;
  stepUpWgmma64<1>(gate, up, aLo0 + st1Q, b1Lo0 + st1Q, b2Lo0 + st1Q);

  wgmma_wait<0>();
  fence_acc32(gate);
  fence_acc32(up);
  __syncthreads();

  storeSwigluEpilogue<BM, BN, NTHR>(dynSmem, gate, up, g, rows, I, m0, n0, tid, wgM, wgN);
#else
  (void)x; (void)w12; (void)g; (void)rows; (void)I;
  __trap();
#endif
}

// General 3-stage zero-bubble Hopper WGMMA kernel for any C >= 64 with C % 64 == 0 and I % BN == 0.
template <int BM, int BN, int STAGES>
__global__ void __launch_bounds__(Glu90Layout<BM, BN, STAGES>::NTHR,
                                  Glu90Layout<BM, BN, STAGES>::MIN_BLOCKS)
glu90UpGenK(const half* __restrict__ x, const half* __restrict__ w12,
            half* __restrict__ g, size_t rows, int C, int I) {
#if LF_BE2_GLU90_DEV
  using L = Glu90Layout<BM, BN, STAGES>;
  constexpr int NTHR = L::NTHR;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PB = L::PB;
  constexpr uint32_t SA_B = L::SA_B;
  constexpr uint32_t SB_B = L::SB_B;
  constexpr uint32_t STAGE_B = L::STAGE_B;
  constexpr uint32_t RING_B = L::RING_B;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);

  const TileCoord tc = swizzleTile(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                   static_cast<int>(gridDim.x), static_cast<int>(gridDim.y));
  const size_t m0 = static_cast<size_t>(tc.tileM) * static_cast<size_t>(BM);
  const int n0 = tc.tileN * BN;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  const uint32_t smBase = su32(dynSmem);

  const int kc = C >> 6;
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t dBase = smBase + swz128Chunk16(r0, c16);

  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    if (m0 + static_cast<size_t>(r0) + static_cast<size_t>(p * R_STEP) < rows) {
      okAMask |= (1u << p);
    }
  }
  const size_t cStride = static_cast<size_t>(C);
  const size_t aOff0 = (m0 + static_cast<size_t>(r0)) * cStride + c8;
  const size_t aRowStep = static_cast<size_t>(R_STEP) * cStride;

  const int wRow0 = interleaved4W1Row(n0 + static_cast<int>(r0));
  const half* gW10 = w12 + static_cast<size_t>(wRow0) * cStride + c8;
  const size_t wRowStep = static_cast<size_t>(2 * R_STEP) * cStride;
  const size_t w2Off = 4u * cStride;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = static_cast<size_t>(k) * static_cast<size_t>(BK);
    const uint32_t dA = dBase + stByte;
    const uint32_t dB1 = dA + SA_B;
    const uint32_t dB2 = dB1 + SB_B;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA + static_cast<uint32_t>(p) * PASS_B,
           ok ? (x + aOff0 + static_cast<size_t>(p) * aRowStep + kOff) : x, ok);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const half* wp = gW10 + static_cast<size_t>(p) * wRowStep + kOff;
      cp16(dB1 + static_cast<uint32_t>(p) * PASS_B, wp, true);
      cp16(dB2 + static_cast<uint32_t>(p) * PASS_B, wp + w2Off, true);
    }
  };

  const int wg = tid >> 7;
  const int wgM = (BM == 128) ? ((BN == 128) ? (wg >> 1) : wg) : 0;
  const int wgN = (BN == 128) ? (wg & 1) : 0;
  const uint32_t aLo0 = wgmmaDescSw128Lo(smBase + static_cast<uint32_t>(wgM) * 8192u);
  const uint32_t b1Lo0 = wgmmaDescSw128Lo(smBase + SA_B + static_cast<uint32_t>(wgN) * 8192u);
  const uint32_t b2Lo0 = wgmmaDescSw128Lo(smBase + SA_B + SB_B + static_cast<uint32_t>(wgN) * 8192u);

  float gate[32];
  float up[32];

  // Prologue: issue k=0 -> stage 0 and k=1 -> stage 1 (2 cp.async groups in flight).
  issue(0u, 0);
  cp_commit();
  if (1 < kc) {
    issue(STAGE_B, 1);
  }
  cp_commit();

  // k = 0 (SD=0 initializes accumulators directly with zero MOV overhead).
  cp_wait<1>();
  fence_proxy_async();
  __syncthreads();
  stepUpWgmma64<0>(gate, up, aLo0, b1Lo0, b2Lo0);
  if (2 < kc) {
    issue(2u * STAGE_B, 2);
  }
  cp_commit();

  // Steady-state loop k = 1 .. kc - 1: zero GMMA bubble via wgmma_wait<1>().
  uint32_t rdOff = STAGE_B;
  uint32_t wrOff = 0u;
#pragma unroll 1
  for (int k = 1; k < kc; ++k) {
    cp_wait<1>();
    fence_proxy_async();
    __syncthreads();
    const uint32_t rdQ = rdOff >> 4;
    stepUpWgmma64<1>(gate, up, aLo0 + rdQ, b1Lo0 + rdQ, b2Lo0 + rdQ);
    if (k + 2 < kc) {
      wgmma_wait<1>();
      __syncthreads();
      issue(wrOff, k + 2);
    }
    cp_commit();
    rdOff = nextOff(rdOff);
    wrOff = nextOff(wrOff);
  }

  cp_wait<0>();
  wgmma_wait<0>();
  fence_acc32(gate);
  fence_acc32(up);
  __syncthreads();

  storeSwigluEpilogue<BM, BN, NTHR>(dynSmem, gate, up, g, rows, I, m0, n0, tid, wgM, wgN);
#else
  (void)x; (void)w12; (void)g; (void)rows; (void)C; (void)I;
  __trap();
#endif
}

// ============================================================================
// Host readiness probe and CUDA graph capture safety
// ============================================================================
constexpr int MAX_DEVS = 64;
std::mutex gInitMu;
std::atomic<uint8_t> gDevState[MAX_DEVS];  // 0=uninit, 1=unavailable, 2=ready

bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return st != cudaStreamCaptureStatusNone;
}

template <class K>
bool configureKernel90(K fn, int threads, uint32_t smemBytes, uint32_t maxOptinSmem) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.binaryVersion != 90 || attr.ptxVersion < 90 || attr.numRegs <= 8 ||
      attr.maxThreadsPerBlock < threads || attr.sharedSizeBytes > 1024u ||
      smemBytes + attr.sharedSizeBytes > maxOptinSmem) {
    return false;
  }
  if (smemBytes > 48u * 1024u) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smemBytes)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool initDeviceReady(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const uint8_t cached = gDevState[dev].load(std::memory_order_acquire);
  if (cached != 0u) return cached == 2u;
  if (capturing) return false;

  std::lock_guard<std::mutex> lock(gInitMu);
  const uint8_t again = gDevState[dev].load(std::memory_order_relaxed);
  if (again != 0u) return again == 2u;

  int major = 0, minor = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gDevState[dev].store(1u, std::memory_order_release);
    return false;
  }

  cudaFuncAttributes probeAttr{};
  const bool probeOk =
      (cudaFuncGetAttributes(&probeAttr, glu90ProbeK) == cudaSuccess) &&
      (probeAttr.binaryVersion == 90) &&
      (probeAttr.ptxVersion >= 90) &&
      (probeAttr.maxThreadsPerBlock == 32);
  if (!probeOk) {
    (void)cudaGetLastError();
  }

  const uint32_t maxOptinSmem = (maxSmem > 0) ? static_cast<uint32_t>(maxSmem) : 0u;
  const bool ok =
      eligibleDeviceCC(major, minor) &&
      (maxOptinSmem >= MAX_SMEM_BYTES) &&
      probeOk &&
      configureKernel90(glu90UpK128K<64,  64>,    LayK128_64x64::NTHR,   LayK128_64x64::TOTAL_B,   maxOptinSmem) &&
      configureKernel90(glu90UpK128K<128, 64>,    LayK128_128x64::NTHR,  LayK128_128x64::TOTAL_B,  maxOptinSmem) &&
      configureKernel90(glu90UpK128K<128, 128>,   LayK128_128x128::NTHR, LayK128_128x128::TOTAL_B, maxOptinSmem) &&
      configureKernel90(glu90UpGenK<64,  64,  3>, LayGen_64x64::NTHR,    LayGen_64x64::TOTAL_B,    maxOptinSmem) &&
      configureKernel90(glu90UpGenK<128, 64,  3>, LayGen_128x64::NTHR,   LayGen_128x64::TOTAL_B,   maxOptinSmem) &&
      configureKernel90(glu90UpGenK<128, 128, 3>, LayGen_128x128::NTHR,  LayGen_128x128::TOTAL_B,  maxOptinSmem);

  gDevState[dev].store(ok ? 2u : 1u, std::memory_order_release);
  return ok;
}

#if LF_BE2_GLU_SM90_ENV
struct AtomicTrace {
  std::atomic<uint64_t> k128_64x64{0};
  std::atomic<uint64_t> k128_128x64{0};
  std::atomic<uint64_t> k128_128x128{0};
  std::atomic<uint64_t> gen_64x64{0};
  std::atomic<uint64_t> gen_128x64{0};
  std::atomic<uint64_t> gen_128x128{0};
  std::atomic<uint64_t> fallbacks{0};
  std::atomic<size_t> lastRows{0};
  std::atomic<int> lastC{0};
  std::atomic<int> lastI{0};
};

AtomicTrace gTrace{};

struct TraceExitPrinter {
  ~TraceExitPrinter() {
    if (!traceEnabled()) return;
    const uint64_t a0 = gTrace.k128_64x64.load(std::memory_order_relaxed);
    const uint64_t a1 = gTrace.k128_128x64.load(std::memory_order_relaxed);
    const uint64_t a2 = gTrace.k128_128x128.load(std::memory_order_relaxed);
    const uint64_t g0 = gTrace.gen_64x64.load(std::memory_order_relaxed);
    const uint64_t g1 = gTrace.gen_128x64.load(std::memory_order_relaxed);
    const uint64_t g2 = gTrace.gen_128x128.load(std::memory_order_relaxed);
    const uint64_t fb = gTrace.fallbacks.load(std::memory_order_relaxed);
    const uint64_t total = a0 + a1 + a2 + g0 + g1 + g2;
    if (total == 0 && fb == 0) return;
    std::fprintf(stderr,
                 "[be2_glu90] summary total=%llu (k128=%llu/%llu/%llu gen=%llu/%llu/%llu) "
                 "fallbacks=%llu sites=0x%x last=(rows=%zu C=%d I=%d)\n",
                 static_cast<unsigned long long>(total),
                 static_cast<unsigned long long>(a0),
                 static_cast<unsigned long long>(a1),
                 static_cast<unsigned long long>(a2),
                 static_cast<unsigned long long>(g0),
                 static_cast<unsigned long long>(g1),
                 static_cast<unsigned long long>(g2),
                 static_cast<unsigned long long>(fb),
                 siteMask(),
                 gTrace.lastRows.load(std::memory_order_relaxed),
                 gTrace.lastC.load(std::memory_order_relaxed),
                 gTrace.lastI.load(std::memory_order_relaxed));
  }
};

void recordDispatch(TileKind kind, size_t rows, int C, int I) {
  if (!traceEnabled()) return;
  static TraceExitPrinter printer;
  (void)printer;
  switch (kind) {
    case TileKind::K128_64x64:   gTrace.k128_64x64.fetch_add(1u, std::memory_order_relaxed);   break;
    case TileKind::K128_128x64:  gTrace.k128_128x64.fetch_add(1u, std::memory_order_relaxed);  break;
    case TileKind::K128_128x128: gTrace.k128_128x128.fetch_add(1u, std::memory_order_relaxed); break;
    case TileKind::Gen_64x64:    gTrace.gen_64x64.fetch_add(1u, std::memory_order_relaxed);    break;
    case TileKind::Gen_128x64:   gTrace.gen_128x64.fetch_add(1u, std::memory_order_relaxed);   break;
    case TileKind::Gen_128x128:  gTrace.gen_128x128.fetch_add(1u, std::memory_order_relaxed);  break;
    default:                     gTrace.fallbacks.fetch_add(1u, std::memory_order_relaxed);    break;
  }
  gTrace.lastRows.store(rows, std::memory_order_relaxed);
  gTrace.lastC.store(C, std::memory_order_relaxed);
  gTrace.lastI.store(I, std::memory_order_relaxed);
}
#endif

}  // namespace

#if LF_BE2_GLU_SM90_ENV
bool enabled() {
  static const bool on = parseEnvBool(std::getenv("BE2_GLU_SM90"), true, "BE2_GLU_SM90", stderr);
  return on;
}

bool traceEnabled() {
  static const bool on = parseEnvBool(std::getenv("BE2_GLU_SM90_TRACE"), false, "BE2_GLU_SM90_TRACE", stderr);
  return on;
}

uint32_t siteMask() {
  static const uint32_t mask =
      parseEnvMask(std::getenv("BE2_GLU_SM90_SITES"), GLU90_ALL_SITES, GLU90_ALL_SITES,
                   "BE2_GLU_SM90_SITES", stderr);
  return mask;
}

TraceStats traceStats() {
  TraceStats s{};
  s.k128_64x64   = gTrace.k128_64x64.load(std::memory_order_relaxed);
  s.k128_128x64  = gTrace.k128_128x64.load(std::memory_order_relaxed);
  s.k128_128x128 = gTrace.k128_128x128.load(std::memory_order_relaxed);
  s.gen_64x64    = gTrace.gen_64x64.load(std::memory_order_relaxed);
  s.gen_128x64   = gTrace.gen_128x64.load(std::memory_order_relaxed);
  s.gen_128x128  = gTrace.gen_128x128.load(std::memory_order_relaxed);
  s.fallbacks    = gTrace.fallbacks.load(std::memory_order_relaxed);
  s.lastRows     = gTrace.lastRows.load(std::memory_order_relaxed);
  s.lastC        = gTrace.lastC.load(std::memory_order_relaxed);
  s.lastI        = gTrace.lastI.load(std::memory_order_relaxed);
  return s;
}

void resetTraceStats() {
  gTrace.k128_64x64.store(0u, std::memory_order_relaxed);
  gTrace.k128_128x64.store(0u, std::memory_order_relaxed);
  gTrace.k128_128x128.store(0u, std::memory_order_relaxed);
  gTrace.gen_64x64.store(0u, std::memory_order_relaxed);
  gTrace.gen_128x64.store(0u, std::memory_order_relaxed);
  gTrace.gen_128x128.store(0u, std::memory_order_relaxed);
  gTrace.fallbacks.store(0u, std::memory_order_relaxed);
  gTrace.lastRows.store(0u, std::memory_order_relaxed);
  gTrace.lastC.store(0, std::memory_order_relaxed);
  gTrace.lastI.store(0, std::memory_order_relaxed);
}
#endif

bool canDispatch(size_t rows, int C, int I) {
#if LF_BE2_GLU_SM90_ENV
  if (!enabled()) return false;
  return selectTile(rows, C, I, siteMask()) != TileKind::None;
#else
  return selectTile(rows, C, I, GLU90_ALL_SITES) != TileKind::None;
#endif
}

bool ready(bool capturing) {
#if LF_BE2_GLU_SM90_ENV
  if (!enabled()) return false;
#endif
  return initDeviceReady(capturing);
}

bool launch(const half* x, const half* w12, half* g,
            size_t rows, int C, int I,
            bool capturing, cudaStream_t stream) {
#if LF_BE2_GLU_SM90_ENV
  if (!enabled()) return false;
  const uint32_t mask = siteMask();
#else
  constexpr uint32_t mask = GLU90_ALL_SITES;
#endif
  if (!x || !w12 || !g) {
#if LF_BE2_GLU_SM90_ENV
    recordDispatch(TileKind::None, rows, C, I);
#endif
    return false;
  }
  if (!isAligned16Ptr(x) || !isAligned16Ptr(w12) || !isAligned16Ptr(g)) {
#if LF_BE2_GLU_SM90_ENV
    recordDispatch(TileKind::None, rows, C, I);
#endif
    return false;
  }
  const TileKind kind = selectTile(rows, C, I, mask);
  if (kind == TileKind::None) {
#if LF_BE2_GLU_SM90_ENV
    recordDispatch(TileKind::None, rows, C, I);
#endif
    return false;
  }
  const bool isCap = capturing || streamIsCapturing(stream);
  if (!initDeviceReady(isCap)) {
#if LF_BE2_GLU_SM90_ENV
    recordDispatch(TileKind::None, rows, C, I);
#endif
    return false;
  }

  const GridSpec gs = gridSpecForTile(kind, rows, I);
  const dim3 grid(gs.gridX, gs.gridY);
  switch (kind) {
    case TileKind::K128_64x64:
      glu90UpK128K<64, 64><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, I);
      break;
    case TileKind::K128_128x64:
      glu90UpK128K<128, 64><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, I);
      break;
    case TileKind::K128_128x128:
      glu90UpK128K<128, 128><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, I);
      break;
    case TileKind::Gen_64x64:
      glu90UpGenK<64, 64, 3><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, C, I);
      break;
    case TileKind::Gen_128x64:
      glu90UpGenK<128, 64, 3><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, C, I);
      break;
    case TileKind::Gen_128x128:
      glu90UpGenK<128, 128, 3><<<grid, gs.threads, gs.smemBytes, stream>>>(x, w12, g, rows, C, I);
      break;
    default:
#if LF_BE2_GLU_SM90_ENV
      recordDispatch(TileKind::None, rows, C, I);
#endif
      return false;
  }
#if LF_BE2_GLU_SM90_ENV
  recordDispatch(kind, rows, C, I);
#endif
  return true;
}

}  // namespace be2_glu90
#endif

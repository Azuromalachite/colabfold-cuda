// Standalone Hopper (sm_90a) WGMMA grouped MoE translation unit for OFold (Wave-12C, LF_OFOLD_MOE90).
// Accelerates exact FP16->FP32 groupedUp (Up+Gate+SiLU) and groupedDown using SS-mode wgmma.mma_async
// fed by 16B cp.async.cg.shared.global into SWIZZLE_128B 3-stage SMEM rings (100% CUDA Graph capture safe).
#include "ofold_moe90.h"

#if LF_OFOLD_MOE90
#include "ofold_moe90_policy.h"
#include <atomic>
#include <cmath>
#include <cstdio>

namespace ofo {
namespace moe90 {

// Native sm_90a build probe: launch_bounds(32) is present iff compiled with __CUDA_ARCH_FEAT_SM90_ALL.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__global__ void __launch_bounds__(32) moe90ProbeK() {}
#else
__global__ void moe90ProbeK() {}
#endif

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// Zero-instruction compiler barrier on WGMMA accumulator registers so cicc cannot hoist
// epilogue arithmetic (e.g. expf(-gate[i])) ahead of wgmma_wait<0>().
template <int N>
__device__ __forceinline__ void fence_acc(float (&acc)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    asm volatile("" : "+f"(acc[i]));
  }
}

template <int OFFA, int OFFB, int SD>
__device__ __forceinline__ void wgmma_f16_n64(float (&d)[32], uint32_t alo, uint32_t ahi,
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
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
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
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int OFFA, int OFFB, int SD>
__device__ __forceinline__ void wgmma_f16_n128(float (&d)[64], uint32_t alo, uint32_t ahi,
                                               uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
      "add.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
      "add.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int SD0>
__device__ __forceinline__ void stepUpWgmma64(float (&gate)[32], float (&up)[32],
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

template <int SD0>
__device__ __forceinline__ void stepDownWgmma128(float (&acc)[64], uint32_t aLo, uint32_t bLo) {
  constexpr uint32_t dHi = WGMMA_DESC_SW128_HI;
  wgmma_fence();
  wgmma_f16_n128<0,  0,  SD0>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<32, 32, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<64, 64, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<96, 96, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_commit();
}

template <int SD0>
__device__ __forceinline__ void stepDownWgmma64(float (&acc)[32], uint32_t aLo, uint32_t bLo) {
  constexpr uint32_t dHi = WGMMA_DESC_SW128_HI;
  wgmma_fence();
  wgmma_f16_n64<0,  0,  SD0>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n64<32, 32, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n64<64, 64, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n64<96, 96, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_commit();
}

#if LF_OFOLD_MOE90_S16
__device__ __forceinline__ uint32_t absBitsF32_90(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}

__device__ __forceinline__ uint32_t packS16x2_90(float a, float b) {
  const uint32_t b0 = __float_as_uint(__fadd_rn(fminf(S16_MAX_Q, fmaxf(-S16_MAX_Q, a)), 12582912.f));
  const uint32_t b1 = __float_as_uint(__fadd_rn(fminf(S16_MAX_Q, fmaxf(-S16_MAX_Q, b)), 12582912.f));
  return __byte_perm(b0, b1, 0x5410);
}
#endif
#endif

// Hopper WGMMA Up+Gate+SiLU grouped GEMM:
//   Hb[slot, n] = half(silu((A[row(slot)] @ W1_e^T)[n]) * (A[row(slot)] @ W2_e^T)[n])
// Grid: dim3(N / 64, tiles) -> sibling N-tiles share gathered A rows in L2; consecutive tiles share W1[e]/W2[e].
// Zero static __shared__ vars so dynSmem starts at SMEM offset 0 (1024B-aligned for SWIZZLE_128B).
template <int BM, int BN, int STAGES, bool SHARED>
__global__ void __launch_bounds__(UpSmemLayout<BM, BN, STAGES>::NTHR,
                                  UpSmemLayout<BM, BN, STAGES>::MIN_BLOCKS)
groupedUp90K(const half* __restrict__ A, const int* __restrict__ slotPos,
             const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
             int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
             size_t sharedP, half* __restrict__ Hb) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = UpSmemLayout<BM, BN, STAGES>;
  constexpr int NTHR = L::NTHR;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PB = L::PB;
  constexpr uint32_t SA_B = L::SA_B;
  constexpr uint32_t SB_B = L::SB_B;
  constexpr uint32_t STAGE_B = L::STAGE_B;
  constexpr uint32_t RING_B = L::RING_B;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);

  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int tile = static_cast<int>(blockIdx.y);
  if constexpr (!SHARED) {
    if (tile >= *nTiles) return;
  } else {
    if (static_cast<size_t>(tile) * static_cast<size_t>(BM) >= sharedP) return;
  }
  const int e = SHARED ? 0 : tileExpert[tile];
  const half* w1 = W1 + static_cast<long long>(e) * wStride;
  const half* w2 = W2 + static_cast<long long>(e) * wStride;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  int* rows = reinterpret_cast<int*>(dynSmem + L::ROWS_OFF);

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < BM) {
    const size_t s = static_cast<size_t>(tile) * static_cast<size_t>(BM) + static_cast<size_t>(tid);
    if constexpr (SHARED) {
      rows[tid] = (s < sharedP) ? static_cast<int>(s) : -1;
    } else {
      rows[tid] = slotPos[s];
    }
  }
  __syncthreads();

  const uint32_t smBase = su32(dynSmem);
  const int kc = C >> 6;
  const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t dBase = smBase + swz128Chunk16(r0, c16);

  const half* gA[PA];
  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + static_cast<uint32_t>(p * R_STEP)];
    const bool ok = (r >= 0);
    if (ok) okAMask |= (1u << p);
    gA[p] = A + static_cast<size_t>(ok ? r : 0) * static_cast<size_t>(C) + c8;
  }

  uint32_t okBMask = 0u;
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + static_cast<int>(r0) + p * R_STEP;
    if (n < N) okBMask |= (1u << p);
  }
  const size_t wRowBase = static_cast<size_t>(n0 + static_cast<int>(r0)) * static_cast<size_t>(C) + c8;
  const size_t wRowStep = static_cast<size_t>(R_STEP) * static_cast<size_t>(C);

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
      cp16(dA + static_cast<uint32_t>(p) * PASS_B, ok ? (gA[p] + kOff) : A, ok);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = ((okBMask >> p) & 1u) != 0u;
      const size_t off = wRowBase + static_cast<size_t>(p) * wRowStep + kOff;
      cp16(dB1 + static_cast<uint32_t>(p) * PASS_B, ok ? (w1 + off) : w1, ok);
      cp16(dB2 + static_cast<uint32_t>(p) * PASS_B, ok ? (w2 + off) : w2, ok);
    }
  };

  const int wg = (BM == 128) ? (tid >> 7) : 0;
  const uint32_t aLo0 = wgmmaDescSw128Lo(smBase + static_cast<uint32_t>(wg) * 8192u);
  const uint32_t b1Lo0 = wgmmaDescSw128Lo(smBase + SA_B);
  const uint32_t b2Lo0 = wgmmaDescSw128Lo(smBase + SA_B + SB_B);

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
  fence_acc(gate);
  fence_acc(up);
  __syncthreads();

  // Exact SwiGLU epilogue -> bank-conflict-free swizzled half staging -> coalesced uint4 STG.128.
  half* epiH = reinterpret_cast<half*>(dynSmem);
  const int warpInWg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16 + g);
  const uint32_t rB = rA + 8u;
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j) {
    const float g0 = gate[4u * j + 0u], g1 = gate[4u * j + 1u];
    const float g2 = gate[4u * j + 2u], g3 = gate[4u * j + 3u];
    const float v0 = (g0 / (1.f + expf(-g0))) * up[4u * j + 0u];
    const float v1 = (g1 / (1.f + expf(-g1))) * up[4u * j + 1u];
    const float v2 = (g2 / (1.f + expf(-g2))) * up[4u * j + 2u];
    const float v3 = (g3 / (1.f + expf(-g3))) * up[4u * j + 3u];
    const uint32_t colSwz = ((j ^ static_cast<uint32_t>(g)) << 3) + (static_cast<uint32_t>(t) << 1);
    *reinterpret_cast<half2*>(&epiH[rA * 64u + colSwz]) = __floats2half2_rn(v0, v1);
    *reinterpret_cast<half2*>(&epiH[rB * 64u + colSwz]) = __floats2half2_rn(v2, v3);
  }
  __syncthreads();

  constexpr int TOT_V = BM * (BN / 8);
  for (int q = tid; q < TOT_V; q += NTHR) {
    const uint32_t r = static_cast<uint32_t>(q >> 3);
    const uint32_t j = static_cast<uint32_t>(q & 7);
    const int c = static_cast<int>(j << 3);
    if (rows[r] >= 0 && n0 + c < N) {
      const uint32_t jSwz = j ^ (r & 7u);
      *reinterpret_cast<uint4*>(Hb + (static_cast<size_t>(tile) * static_cast<size_t>(BM) +
                                      static_cast<size_t>(r)) * static_cast<size_t>(N) +
                                     static_cast<size_t>(n0 + c)) =
          *reinterpret_cast<const uint4*>(&epiH[r * 64u + (jSwz << 3)]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)sharedP; (void)Hb;
  __trap();
#endif
}

// Hopper WGMMA Down-projection grouped GEMM:
//   out[slot, n] = float((Hb[slot] @ W3_e^T)[n]) for rows[r] >= 0.
// TILE_X=false -> dim3(N/BN, tiles) for large Hb > L2; TILE_X=true -> dim3(tiles, N/BN) for W3[e] L2 reuse.
template <int BM, int BN, int STAGES, bool TILE_X>
__global__ void __launch_bounds__(DownSmemLayout<BM, BN, STAGES>::NTHR,
                                  DownSmemLayout<BM, BN, STAGES>::MIN_BLOCKS)
groupedDown90K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
               const half* __restrict__ W3, long long wStride, int N, int K,
               const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
               float* __restrict__ out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = DownSmemLayout<BM, BN, STAGES>;
  constexpr int NTHR = L::NTHR;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PB = L::PB;
  constexpr uint32_t SA_B = L::SA_B;
  constexpr uint32_t STAGE_B = L::STAGE_B;
  constexpr uint32_t RING_B = L::RING_B;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);
  constexpr int EPI_LD = L::EPI_LD;

  const int tile = TILE_X ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  const int n0 = (TILE_X ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x)) * BN;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w3 = W3 + static_cast<long long>(e) * wStride;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  int* rows = reinterpret_cast<int*>(dynSmem + L::ROWS_OFF);

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < BM) {
    rows[tid] = slotPos[static_cast<size_t>(tile) * static_cast<size_t>(BM) + static_cast<size_t>(tid)];
  }
  __syncthreads();

  const uint32_t smBase = su32(dynSmem);
  const int kc = K >> 6;
  const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t dBase = smBase + swz128Chunk16(r0, c16);

  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    if (rows[r0 + static_cast<uint32_t>(p * R_STEP)] >= 0) okAMask |= (1u << p);
  }
  uint32_t okBMask = 0u;
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    if (n0 + static_cast<int>(r0) + p * R_STEP < N) okBMask |= (1u << p);
  }

  const size_t hbRowBase = (static_cast<size_t>(tile) * static_cast<size_t>(BM) + static_cast<size_t>(r0)) *
                           static_cast<size_t>(K) + c8;
  const size_t wRowBase = static_cast<size_t>(n0 + static_cast<int>(r0)) * static_cast<size_t>(K) + c8;
  const size_t rowStep = static_cast<size_t>(R_STEP) * static_cast<size_t>(K);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = static_cast<size_t>(k) * static_cast<size_t>(BK);
    const uint32_t dA = dBase + stByte;
    const uint32_t dB = dA + SA_B;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA + static_cast<uint32_t>(p) * PASS_B,
           ok ? (Hb + hbRowBase + static_cast<size_t>(p) * rowStep + kOff) : Hb, ok);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = ((okBMask >> p) & 1u) != 0u;
      cp16(dB + static_cast<uint32_t>(p) * PASS_B,
           ok ? (w3 + wRowBase + static_cast<size_t>(p) * rowStep + kOff) : w3, ok);
    }
  };

  const int wg = (BM == 128) ? (tid >> 7) : 0;
  const uint32_t aLo0 = wgmmaDescSw128Lo(smBase + static_cast<uint32_t>(wg) * 8192u);
  const uint32_t bLo0 = wgmmaDescSw128Lo(smBase + SA_B);

  constexpr int ACC_N = BN / 2;
  float acc[ACC_N];

  // Prologue: prefetch k=0 -> stage 0, k=1 -> stage 1.
  issue(0u, 0);
  cp_commit();
  if (1 < kc) {
    issue(STAGE_B, 1);
  }
  cp_commit();

  // k = 0 (SD=0).
  cp_wait<1>();
  fence_proxy_async();
  __syncthreads();
  if constexpr (BN == 128) {
    stepDownWgmma128<0>(acc, aLo0, bLo0);
  } else {
    stepDownWgmma64<0>(acc, aLo0, bLo0);
  }
  if (2 < kc) {
    issue(2u * STAGE_B, 2);
  }
  cp_commit();

  // Steady-state loop k = 1 .. kc - 1.
  uint32_t rdOff = STAGE_B;
  uint32_t wrOff = 0u;
#pragma unroll 1
  for (int k = 1; k < kc; ++k) {
    cp_wait<1>();
    fence_proxy_async();
    __syncthreads();
    const uint32_t rdQ = rdOff >> 4;
    if constexpr (BN == 128) {
      stepDownWgmma128<1>(acc, aLo0 + rdQ, bLo0 + rdQ);
    } else {
      stepDownWgmma64<1>(acc, aLo0 + rdQ, bLo0 + rdQ);
    }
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
  fence_acc(acc);
  __syncthreads();

  // Bank-conflict-free float2 SMEM staging -> coalesced float4 STG.128 to out[slot, n].
  float* epiF = reinterpret_cast<float*>(dynSmem);
  const int warpInWg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int rA = wg * 64 + warpInWg * 16 + g;
  const int rB = rA + 8;
  constexpr int NJ8 = BN / 8;
#pragma unroll
  for (int j = 0; j < NJ8; ++j) {
    const int col = (j << 3) + (t << 1);
    *reinterpret_cast<float2*>(&epiF[rA * EPI_LD + col]) = make_float2(acc[4 * j + 0], acc[4 * j + 1]);
    *reinterpret_cast<float2*>(&epiF[rB * EPI_LD + col]) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
  }
  __syncthreads();

  constexpr int VPR = BN / 4;
  constexpr int TOT_V = BM * VPR;
  const bool fullN = (n0 + BN <= N);
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR;
    const int c = (q % VPR) * 4;
    if (rows[r] >= 0 && (fullN || n0 + c < N)) {
      *reinterpret_cast<float4*>(out + (static_cast<size_t>(tile) * static_cast<size_t>(BM) +
                                        static_cast<size_t>(r)) * static_cast<size_t>(N) +
                                       static_cast<size_t>(n0 + c)) =
          *reinterpret_cast<const float4*>(&epiF[r * EPI_LD + c]);
    }
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}

#if LF_OFOLD_MOE90_S16
// Hopper WGMMA Down-projection grouped GEMM with exact per-64-col compact YbS16 epilogue:
//   outS16[slot, n] = round_rn_clamp(val * (32767 / amax_64)), yScale[slot, n >> 6] = amax_64 / 32767
// Matches groupedDown80F16S16W6K + combine80S16W6K format bit-for-bit, with register-direct 4-lane
// quad absmax reduction, 0-bank-conflict swizzled int16 SMEM staging, and coalesced STG.128 writes.
template <int BM, int BN, int STAGES, bool TILE_X>
__global__ void __launch_bounds__(DownS16SmemLayout<BM, BN, STAGES>::NTHR,
                                  DownS16SmemLayout<BM, BN, STAGES>::MIN_BLOCKS)
groupedDown90S16K(const half* __restrict__ Hb, const int* __restrict__ slotPos,
                  const half* __restrict__ W3, long long wStride, int N, int K,
                  const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
                  int16_t* __restrict__ outS16, float* __restrict__ yScale) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = DownS16SmemLayout<BM, BN, STAGES>;
  constexpr int NTHR = L::NTHR;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PB = L::PB;
  constexpr uint32_t SA_B = L::SA_B;
  constexpr uint32_t STAGE_B = L::STAGE_B;
  constexpr uint32_t RING_B = L::RING_B;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);

  const int tile = TILE_X ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  const int nTile = TILE_X ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
  const int n0 = nTile * BN;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w3 = W3 + static_cast<long long>(e) * wStride;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  int* rows = reinterpret_cast<int*>(dynSmem + L::ROWS_OFF);

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < BM) {
    rows[tid] = slotPos[static_cast<size_t>(tile) * static_cast<size_t>(BM) + static_cast<size_t>(tid)];
  }
  __syncthreads();

  const uint32_t smBase = su32(dynSmem);
  const int kc = K >> 6;
  const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t dBase = smBase + swz128Chunk16(r0, c16);

  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    if (rows[r0 + static_cast<uint32_t>(p * R_STEP)] >= 0) okAMask |= (1u << p);
  }
  uint32_t okBMask = 0u;
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    if (n0 + static_cast<int>(r0) + p * R_STEP < N) okBMask |= (1u << p);
  }

  const size_t hbRowBase = (static_cast<size_t>(tile) * static_cast<size_t>(BM) + static_cast<size_t>(r0)) *
                           static_cast<size_t>(K) + c8;
  const size_t wRowBase = static_cast<size_t>(n0 + static_cast<int>(r0)) * static_cast<size_t>(K) + c8;
  const size_t rowStep = static_cast<size_t>(R_STEP) * static_cast<size_t>(K);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = static_cast<size_t>(k) * static_cast<size_t>(BK);
    const uint32_t dA = dBase + stByte;
    const uint32_t dB = dA + SA_B;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA + static_cast<uint32_t>(p) * PASS_B,
           ok ? (Hb + hbRowBase + static_cast<size_t>(p) * rowStep + kOff) : Hb, ok);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      const bool ok = ((okBMask >> p) & 1u) != 0u;
      cp16(dB + static_cast<uint32_t>(p) * PASS_B,
           ok ? (w3 + wRowBase + static_cast<size_t>(p) * rowStep + kOff) : w3, ok);
    }
  };

  const int wg = (BM == 128) ? (tid >> 7) : 0;
  const uint32_t aLo0 = wgmmaDescSw128Lo(smBase + static_cast<uint32_t>(wg) * 8192u);
  const uint32_t bLo0 = wgmmaDescSw128Lo(smBase + SA_B);

  constexpr int ACC_N = BN / 2;
  float acc[ACC_N];

  // Prologue: prefetch k=0 -> stage 0, k=1 -> stage 1.
  issue(0u, 0);
  cp_commit();
  if (1 < kc) {
    issue(STAGE_B, 1);
  }
  cp_commit();

  // k = 0 (SD=0).
  cp_wait<1>();
  fence_proxy_async();
  __syncthreads();
  if constexpr (BN == 128) {
    stepDownWgmma128<0>(acc, aLo0, bLo0);
  } else {
    stepDownWgmma64<0>(acc, aLo0, bLo0);
  }
  if (2 < kc) {
    issue(2u * STAGE_B, 2);
  }
  cp_commit();

  // Steady-state loop k = 1 .. kc - 1.
  uint32_t rdOff = STAGE_B;
  uint32_t wrOff = 0u;
#pragma unroll 1
  for (int k = 1; k < kc; ++k) {
    cp_wait<1>();
    fence_proxy_async();
    __syncthreads();
    const uint32_t rdQ = rdOff >> 4;
    if constexpr (BN == 128) {
      stepDownWgmma128<1>(acc, aLo0 + rdQ, bLo0 + rdQ);
    } else {
      stepDownWgmma64<1>(acc, aLo0 + rdQ, bLo0 + rdQ);
    }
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
  fence_acc(acc);
  __syncthreads();

  // Register-direct per-64-col absmax (4-lane quad shuffles) -> swizzled int16 SMEM + scale SMEM.
  int16_t* epiS16 = reinterpret_cast<int16_t*>(dynSmem);
  float* epiSc = reinterpret_cast<float*>(dynSmem + L::EPI_S16_B);
  const int warpInWg = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t rA = static_cast<uint32_t>(wg * 64 + warpInWg * 16 + g);
  const uint32_t rB = rA + 8u;
  constexpr int NG64 = L::NG64;
#pragma unroll
  for (int grp = 0; grp < NG64; ++grp) {
    uint32_t muA = 0u;
    uint32_t muB = 0u;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int j = grp * 8 + jj;
      muA = max(muA, max(absBitsF32_90(acc[4 * j + 0]), absBitsF32_90(acc[4 * j + 1])));
      muB = max(muB, max(absBitsF32_90(acc[4 * j + 2]), absBitsF32_90(acc[4 * j + 3])));
    }
    muA = max(muA, __shfl_xor_sync(0xffffffffu, muA, 1));
    muA = max(muA, __shfl_xor_sync(0xffffffffu, muA, 2));
    muB = max(muB, __shfl_xor_sync(0xffffffffu, muB, 1));
    muB = max(muB, __shfl_xor_sync(0xffffffffu, muB, 2));

    const bool badA = (muA >= S16_INF_BITS);
    const float mxA = __uint_as_float(muA);
    const bool finA = (!badA) && (muA > S16_MIN_ABS_BITS);
    const float invSA = finA ? __fdiv_rn(S16_MAX_Q, mxA) : 0.f;
    const float scA = badA ? __uint_as_float(S16_QNAN_BITS) : (finA ? (mxA * (1.f / S16_MAX_Q)) : 0.f);

    const bool badB = (muB >= S16_INF_BITS);
    const float mxB = __uint_as_float(muB);
    const bool finB = (!badB) && (muB > S16_MIN_ABS_BITS);
    const float invSB = finB ? __fdiv_rn(S16_MAX_Q, mxB) : 0.f;
    const float scB = badB ? __uint_as_float(S16_QNAN_BITS) : (finB ? (mxB * (1.f / S16_MAX_Q)) : 0.f);

    if (t == 0) {
      epiSc[rA * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)] = scA;
      epiSc[rB * static_cast<uint32_t>(NG64) + static_cast<uint32_t>(grp)] = scB;
    }

    const uint32_t grpOff = static_cast<uint32_t>(grp * 64);
#pragma unroll
    for (uint32_t jj = 0; jj < 8u; ++jj) {
      const uint32_t j = static_cast<uint32_t>(grp * 8) + jj;
      const uint32_t qA = finA ? packS16x2_90(acc[4u * j + 0u] * invSA, acc[4u * j + 1u] * invSA) : 0u;
      const uint32_t qB = finB ? packS16x2_90(acc[4u * j + 2u] * invSB, acc[4u * j + 3u] * invSB) : 0u;
      const uint32_t colSwz = grpOff + ((jj ^ static_cast<uint32_t>(g)) << 3) + (static_cast<uint32_t>(t) << 1);
      *reinterpret_cast<uint32_t*>(&epiS16[rA * static_cast<uint32_t>(BN) + colSwz]) = qA;
      *reinterpret_cast<uint32_t*>(&epiS16[rB * static_cast<uint32_t>(BN) + colSwz]) = qB;
    }
  }
  __syncthreads();

  // Coalesced 128-bit STG.128 to outS16[slot, n] and coalesced STG.64/32 to yScale[slot, g64].
  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  const size_t tileSlotBase = static_cast<size_t>(tile) * static_cast<size_t>(BM);
  const bool fullN = (n0 + BN <= N);
#pragma unroll
  for (int q = tid; q < TOT_V; q += NTHR) {
    const uint32_t r = static_cast<uint32_t>(q / VPR);
    const uint32_t j = static_cast<uint32_t>(q % VPR);
    const int c = static_cast<int>(j << 3);
    if (rows[r] >= 0 && (fullN || n0 + c < N)) {
      const uint32_t grpOff = (j & ~7u) << 3;
      const uint32_t jjSwz = (j & 7u) ^ (r & 7u);
      *reinterpret_cast<uint4*>(outS16 + (tileSlotBase + static_cast<size_t>(r)) * static_cast<size_t>(N) +
                                static_cast<size_t>(n0 + c)) =
          *reinterpret_cast<const uint4*>(&epiS16[r * static_cast<uint32_t>(BN) + grpOff + (jjSwz << 3)]);
    }
  }

  const int numG64 = N >> 6;
  const int g64Base = n0 >> 6;
  if (tid < BM && rows[tid] >= 0) {
    const size_t s = tileSlotBase + static_cast<size_t>(tid);
    if constexpr (BN == 128) {
      *reinterpret_cast<float2*>(yScale + s * static_cast<size_t>(numG64) + static_cast<size_t>(g64Base)) =
          *reinterpret_cast<const float2*>(&epiSc[tid * 2]);
    } else {
      yScale[s * static_cast<size_t>(numG64) + static_cast<size_t>(g64Base)] = epiSc[tid];
    }
  }
#else
  (void)Hb; (void)slotPos; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)outS16; (void)yScale;
  __trap();
#endif
}
#endif  // LF_OFOLD_MOE90_S16

namespace {

// With the master switch on, build the two halves independently for comparisons.
#ifndef LF_OFOLD_MOE90_UP
#define LF_OFOLD_MOE90_UP 1
#endif
#ifndef LF_OFOLD_MOE90_DOWN
#define LF_OFOLD_MOE90_DOWN 1
#endif
#ifndef LF_OFOLD_MOE90_TRACE
#define LF_OFOLD_MOE90_TRACE 0
#endif
#if (LF_OFOLD_MOE90_UP != 0 && LF_OFOLD_MOE90_UP != 1) || (LF_OFOLD_MOE90_DOWN != 0 && LF_OFOLD_MOE90_DOWN != 1) || \
    (LF_OFOLD_MOE90_TRACE != 0 && LF_OFOLD_MOE90_TRACE != 1)
#error "LF_OFOLD_MOE90_UP, LF_OFOLD_MOE90_DOWN and LF_OFOLD_MOE90_TRACE must be 0 or 1"
#endif
constexpr bool kUp = LF_OFOLD_MOE90_UP != 0;
constexpr bool kDown = LF_OFOLD_MOE90_DOWN != 0;
constexpr bool kTrace = LF_OFOLD_MOE90_TRACE != 0;

struct TraceCounters {
  std::atomic<uint64_t> upRouted128{0};
  std::atomic<uint64_t> upRouted64{0};
  std::atomic<uint64_t> upShared128{0};
  std::atomic<uint64_t> upShared64{0};
  std::atomic<uint64_t> down128{0};
  std::atomic<uint64_t> down64{0};
#if LF_OFOLD_MOE90_S16
  std::atomic<uint64_t> downS16_128{0};
  std::atomic<uint64_t> downS16_64{0};
  std::atomic<uint64_t> downS16Fallback{0};
#endif
  std::atomic<uint64_t> upFallback{0};
  std::atomic<uint64_t> downFallback{0};
  ~TraceCounters() {
    if (!kTrace) return;
    const uint64_t ur128 = upRouted128.load(std::memory_order_relaxed);
    const uint64_t ur64 = upRouted64.load(std::memory_order_relaxed);
    const uint64_t us128 = upShared128.load(std::memory_order_relaxed);
    const uint64_t us64 = upShared64.load(std::memory_order_relaxed);
    const uint64_t d128 = down128.load(std::memory_order_relaxed);
    const uint64_t d64 = down64.load(std::memory_order_relaxed);
    const uint64_t ufb = upFallback.load(std::memory_order_relaxed);
    const uint64_t dfb = downFallback.load(std::memory_order_relaxed);
    const uint64_t uTot = ur128 + ur64 + us128 + us64;
    const uint64_t dTot = d128 + d64;
#if LF_OFOLD_MOE90_S16
    const uint64_t ds128 = downS16_128.load(std::memory_order_relaxed);
    const uint64_t ds64 = downS16_64.load(std::memory_order_relaxed);
    const uint64_t dsfb = downS16Fallback.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[ofold-moe90] up90=%llu (routed128=%llu routed64=%llu shared128=%llu shared64=%llu) "
                 "down90=%llu (bm128=%llu bm64=%llu) down90_s16=%llu (bm128=%llu bm64=%llu) "
                 "fallback=(up=%llu down=%llu down_s16=%llu)\n",
                 static_cast<unsigned long long>(uTot),
                 static_cast<unsigned long long>(ur128),
                 static_cast<unsigned long long>(ur64),
                 static_cast<unsigned long long>(us128),
                 static_cast<unsigned long long>(us64),
                 static_cast<unsigned long long>(dTot),
                 static_cast<unsigned long long>(d128),
                 static_cast<unsigned long long>(d64),
                 static_cast<unsigned long long>(ds128 + ds64),
                 static_cast<unsigned long long>(ds128),
                 static_cast<unsigned long long>(ds64),
                 static_cast<unsigned long long>(ufb),
                 static_cast<unsigned long long>(dfb),
                 static_cast<unsigned long long>(dsfb));
#else
    std::fprintf(stderr,
                 "[ofold-moe90] up90=%llu (routed128=%llu routed64=%llu shared128=%llu shared64=%llu) "
                 "down90=%llu (bm128=%llu bm64=%llu) fallback=(up=%llu down=%llu)\n",
                 static_cast<unsigned long long>(uTot),
                 static_cast<unsigned long long>(ur128),
                 static_cast<unsigned long long>(ur64),
                 static_cast<unsigned long long>(us128),
                 static_cast<unsigned long long>(us64),
                 static_cast<unsigned long long>(dTot),
                 static_cast<unsigned long long>(d128),
                 static_cast<unsigned long long>(d64),
                 static_cast<unsigned long long>(ufb),
                 static_cast<unsigned long long>(dfb));
#endif
  }
};

inline TraceCounters& trace() {
  static TraceCounters t;
  return t;
}

template <class K>
bool probeKernel90(K kernel, int threads, uint32_t dynSmemBytes) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kernel) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != 90 || a.ptxVersion < 90 || a.numRegs <= 8 ||
      a.maxThreadsPerBlock < threads || a.sharedSizeBytes != 0u) {
    return false;
  }
  if (dynSmemBytes > 49152u) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(dynSmemBytes)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool streamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return cap != cudaStreamCaptureStatusNone;
}

#if LF_OFOLD_MOE90_S16
std::atomic<int> s16State[64] = {};
#endif

}  // namespace

bool ready() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> state[64] = {};
  const int cached = state[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;

  // Never call cudaFuncSetAttribute during stream capture; wait until primed outside capture.
  if (streamCapturing(cudaStreamPerThread)) return false;

  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      (maj * 10 + min) != 90) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }

  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, moe90ProbeK) != cudaSuccess ||
      pa.binaryVersion != 90 || pa.ptxVersion < 90 || pa.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }

  int maxOptinSmem = 0;
  if (cudaDeviceGetAttribute(&maxOptinSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      maxOptinSmem < static_cast<int>(Up128x64Layout::TOTAL_B)) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }

  const bool ok =
      probeKernel90(groupedUp90K<128, 64, 3, false>, Up128x64Layout::NTHR, Up128x64Layout::TOTAL_B) &&
      probeKernel90(groupedUp90K<128, 64, 3, true>,  Up128x64Layout::NTHR, Up128x64Layout::TOTAL_B) &&
      probeKernel90(groupedUp90K<64,  64, 3, false>, Up64x64Layout::NTHR,  Up64x64Layout::TOTAL_B) &&
      probeKernel90(groupedUp90K<64,  64, 3, true>,  Up64x64Layout::NTHR,  Up64x64Layout::TOTAL_B) &&
      probeKernel90(groupedDown90K<128, 128, 3, false>, Down128x128Layout::NTHR, Down128x128Layout::TOTAL_B) &&
      probeKernel90(groupedDown90K<128, 128, 3, true>,  Down128x128Layout::NTHR, Down128x128Layout::TOTAL_B) &&
      probeKernel90(groupedDown90K<64,  128, 3, true>,  Down64x128Layout::NTHR,  Down64x128Layout::TOTAL_B) &&
      probeKernel90(groupedDown90K<64,  64,  3, true>,  Down64x64Layout::NTHR,   Down64x64Layout::TOTAL_B);

#if LF_OFOLD_MOE90_S16
  if (ok) {
    const bool s16Ok =
        probeKernel90(groupedDown90S16K<128, 128, 3, false>, DownS16_128x128Layout::NTHR, DownS16_128x128Layout::TOTAL_B) &&
        probeKernel90(groupedDown90S16K<128, 128, 3, true>,  DownS16_128x128Layout::NTHR, DownS16_128x128Layout::TOTAL_B) &&
        probeKernel90(groupedDown90S16K<64,  128, 3, true>,  DownS16_64x128Layout::NTHR,  DownS16_64x128Layout::TOTAL_B) &&
        probeKernel90(groupedDown90S16K<64,  64,  3, true>,  DownS16_64x64Layout::NTHR,   DownS16_64x64Layout::TOTAL_B);
    s16State[dev].store(s16Ok ? 1 : -1, std::memory_order_release);
  } else {
    s16State[dev].store(-1, std::memory_order_release);
  }
#endif
  state[dev].store(ok ? 1 : -1, std::memory_order_release);
  if (ok && kTrace) (void)trace();
  return ok;
}

bool upEnabled() { return kUp; }
bool downEnabled() { return kDown; }

bool active() {
  return (kUp || kDown) && ready();
}

int chooseBM(size_t np, int C, int Hd) {
  return chooseBmHopper(np, C, Hd);
}

int chooseSharedBM(size_t np, int C, int Hd) {
  return chooseSharedBmHopper(np, C, Hd);
}

bool tryGroupedUp(int bm, bool shared,
                  const half* A, const int* slotPos,
                  const half* W1, const half* W2, long long wStride,
                  int N, int C, const int* tileExpert, const int* nTiles,
                  size_t sharedP, unsigned tiles, half* Hb, cudaStream_t stream) {
  if (!kUp || !ready()) {
    if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!eligibleUpShape(bm, N, C, tiles)) {
    if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!A || !W1 || !W2 || !Hb || (!shared && (!slotPos || !tileExpert || !nTiles))) {
    if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!isAligned16Ptr(A) || !isAligned16Ptr(W1) || !isAligned16Ptr(W2) || !isAligned16Ptr(Hb)) {
    if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!shared && ((wStride & 7LL) != 0LL)) {
    if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (tiles == 0u || (shared && sharedP == 0u)) return true;

  const unsigned nUp = static_cast<unsigned>(N / BN_UP);
  if (bm == 128) {
    if (shared) {
      groupedUp90K<128, 64, 3, true><<<dim3(nUp, tiles), Up128x64Layout::NTHR, Up128x64Layout::TOTAL_B, stream>>>(
          A, nullptr, W1, W2, 0, N, C, nullptr, nullptr, sharedP, Hb);
      if (kTrace) trace().upShared128.fetch_add(1u, std::memory_order_relaxed);
    } else {
      groupedUp90K<128, 64, 3, false><<<dim3(nUp, tiles), Up128x64Layout::NTHR, Up128x64Layout::TOTAL_B, stream>>>(
          A, slotPos, W1, W2, wStride, N, C, tileExpert, nTiles, 0, Hb);
      if (kTrace) trace().upRouted128.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
  }
  if (bm == 64) {
    if (shared) {
      groupedUp90K<64, 64, 3, true><<<dim3(nUp, tiles), Up64x64Layout::NTHR, Up64x64Layout::TOTAL_B, stream>>>(
          A, nullptr, W1, W2, 0, N, C, nullptr, nullptr, sharedP, Hb);
      if (kTrace) trace().upShared64.fetch_add(1u, std::memory_order_relaxed);
    } else {
      groupedUp90K<64, 64, 3, false><<<dim3(nUp, tiles), Up64x64Layout::NTHR, Up64x64Layout::TOTAL_B, stream>>>(
          A, slotPos, W1, W2, wStride, N, C, tileExpert, nTiles, 0, Hb);
      if (kTrace) trace().upRouted64.fetch_add(1u, std::memory_order_relaxed);
    }
    return true;
  }
  if (kTrace) trace().upFallback.fetch_add(1u, std::memory_order_relaxed);
  return false;
}

bool tryGroupedDown(int bm, bool tileX,
                    const half* Hb, const int* slotPos,
                    const half* W3, long long wStride,
                    int N, int K, const int* tileExpert, const int* nTiles,
                    unsigned tiles, float* out, cudaStream_t stream) {
  if (!kDown || !ready()) {
    if (kTrace) trace().downFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!eligibleDownShape(bm, N, K, tiles)) {
    if (kTrace) trace().downFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!Hb || !slotPos || !W3 || !tileExpert || !nTiles || !out) {
    if (kTrace) trace().downFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (!isAligned16Ptr(Hb) || !isAligned16Ptr(W3) || !isAligned16Ptr(out) || ((wStride & 7LL) != 0LL)) {
    if (kTrace) trace().downFallback.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  if (tiles == 0u) return true;

  if (bm == 128) {
    const unsigned nDn = static_cast<unsigned>(N / BN_DN_WIDE);
    if (tileX) {
      groupedDown90K<128, 128, 3, true><<<dim3(tiles, nDn), Down128x128Layout::NTHR, Down128x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, out);
    } else {
      groupedDown90K<128, 128, 3, false><<<dim3(nDn, tiles), Down128x128Layout::NTHR, Down128x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, out);
    }
    if (kTrace) trace().down128.fetch_add(1u, std::memory_order_relaxed);
    return true;
  }
  if (bm == 64) {
    const int bn = chooseDownBnHopper(bm, N);
    if (bn == BN_DN_WIDE) {
      const unsigned nDn = static_cast<unsigned>(N / BN_DN_WIDE);
      groupedDown90K<64, 128, 3, true><<<dim3(tiles, nDn), Down64x128Layout::NTHR, Down64x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, out);
      if (kTrace) trace().down64.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
    if (bn == BN_DN_NARROW) {
      const unsigned nDn = static_cast<unsigned>(N / BN_DN_NARROW);
      groupedDown90K<64, 64, 3, true><<<dim3(tiles, nDn), Down64x64Layout::NTHR, Down64x64Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, out);
      if (kTrace) trace().down64.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
  }
  if (kTrace) trace().downFallback.fetch_add(1u, std::memory_order_relaxed);
  return false;
}

#if LF_OFOLD_MOE90_S16
bool s16Active() {
  if (!kDown || !s16EnvEnabled() || !ready()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  return s16State[dev].load(std::memory_order_acquire) > 0;
}

bool canUseDownS16(size_t P, int C, int Hd, const void* w3Ptr) {
  return s16Active() && eligibleDownS16Call(P, C, Hd, isAligned16Ptr(w3Ptr));
}

int chooseDownS16BM(size_t np, int C, int Hd) {
  return chooseDownS16BmHopper(np, C, Hd);
}

bool tryGroupedDownS16(int bm, bool tileX,
                       const half* Hb, const int* slotPos,
                       const half* W3, long long wStride,
                       int N, int K, const int* tileExpert, const int* nTiles,
                       unsigned tiles, int16_t* outS16, float* yScale, cudaStream_t stream) {
  if (!s16Active()) {
    if constexpr (kTrace) { trace().downS16Fallback.fetch_add(1u, std::memory_order_relaxed); }
    return false;
  }
  if (!eligibleDownShape(bm, N, K, tiles)) {
    if constexpr (kTrace) { trace().downS16Fallback.fetch_add(1u, std::memory_order_relaxed); }
    return false;
  }
  if (!Hb || !slotPos || !W3 || !tileExpert || !nTiles || !outS16 || !yScale) {
    if constexpr (kTrace) { trace().downS16Fallback.fetch_add(1u, std::memory_order_relaxed); }
    return false;
  }
  if (!isAligned16Ptr(Hb) || !isAligned16Ptr(W3) || !isAligned16Ptr(outS16) ||
      !isAligned16Ptr(yScale) || ((wStride & 7LL) != 0LL)) {
    if constexpr (kTrace) { trace().downS16Fallback.fetch_add(1u, std::memory_order_relaxed); }
    return false;
  }
  if (tiles == 0u) return true;

  if (bm == 128) {
    const unsigned nDn = static_cast<unsigned>(N / BN_DN_WIDE);
    if (tileX) {
      groupedDown90S16K<128, 128, 3, true><<<dim3(tiles, nDn), DownS16_128x128Layout::NTHR, DownS16_128x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, outS16, yScale);
    } else {
      groupedDown90S16K<128, 128, 3, false><<<dim3(nDn, tiles), DownS16_128x128Layout::NTHR, DownS16_128x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, outS16, yScale);
    }
    if constexpr (kTrace) { trace().downS16_128.fetch_add(1u, std::memory_order_relaxed); }
    return true;
  }
  if (bm == 64) {
    const int bn = chooseDownBnHopper(bm, N);
    if (bn == BN_DN_WIDE) {
      const unsigned nDn = static_cast<unsigned>(N / BN_DN_WIDE);
      groupedDown90S16K<64, 128, 3, true><<<dim3(tiles, nDn), DownS16_64x128Layout::NTHR, DownS16_64x128Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, outS16, yScale);
      if constexpr (kTrace) { trace().downS16_64.fetch_add(1u, std::memory_order_relaxed); }
      return true;
    }
    if (bn == BN_DN_NARROW) {
      const unsigned nDn = static_cast<unsigned>(N / BN_DN_NARROW);
      groupedDown90S16K<64, 64, 3, true><<<dim3(tiles, nDn), DownS16_64x64Layout::NTHR, DownS16_64x64Layout::TOTAL_B, stream>>>(
          Hb, slotPos, W3, wStride, N, K, tileExpert, nTiles, outS16, yScale);
      if constexpr (kTrace) { trace().downS16_64.fetch_add(1u, std::memory_order_relaxed); }
      return true;
    }
  }
  if constexpr (kTrace) { trace().downS16Fallback.fetch_add(1u, std::memory_order_relaxed); }
  return false;
}
#endif

}  // namespace moe90
}  // namespace ofo
#endif

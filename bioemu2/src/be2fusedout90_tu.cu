// Standalone TU for BioEmu-2's Hopper (sm_90a) fused post-attention atom-stream WGMMA kernel
// (LF_BE2_FUSED_OUT_SM90=0).
//
// Kernel (0 B stack frame, 0 B spills, <= 224 regs/thread, 80 KiB dynSmem -> 2 CTAs/SM = 160 KiB/SM):
//   - postMegaAtom128K (BM=64, 128 threads, 3-slot weight ring W0/W1/W2 + 2-slot gSmem ping-pong G0/G1):
//     fuses proj_o + adaLnGatedAdd + fc1|fc2 + SwiGLU/64 + fc3 (*64) into a single overlapped
//     m64n128k16 Hopper WGMMA kernel, keeping h, hhMid, h12, and g completely off HBM while
//     overlapping fc3(it-1) WGMMA directly with fc1|fc2(it) WGMMA and cp.async weight prefetching,
//     and reusing existing wO / interleaved-4 w12 / w3 mirrors (zero extra weight VRAM).
//
// Pure compile-time control by default (LF_BE2_FUSED_OUT_SM90_ENV=0): zero getenv, zero __cxa_atexit,
// zero pthread_mutex, zero fprintf. Compiles as an empty stub when LF_BE2_FUSED_OUT_SM90=0 and on
// non-sm_90a architectures.
#include "be2fusedout90.h"

#if LF_BE2_FUSED_OUT_SM90
#include <atomic>
#include <cstddef>
#include <cstdint>
#if LF_BE2_FUSED_OUT_SM90_ENV
#include <cstdio>
#include <cstdlib>
#endif

namespace be2_fused_out90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_BE2_FO90_DEV 1
#else
#define LF_BE2_FO90_DEV 0
#endif

namespace {

#if LF_BE2_FO90_DEV
static __global__ void __launch_bounds__(32) fo90ProbeK() {}
#else
static __global__ void fo90ProbeK() {}
#endif

#if LF_BE2_FO90_DEV

#define BE2_FO90_DEVI static __device__ __forceinline__

BE2_FO90_DEVI uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Rule-1 NaN-preserving clampHalf (exact match to net.cuh clampHalf).
BE2_FO90_DEVI float clampHalf(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}

BE2_FO90_DEVI float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

BE2_FO90_DEVI float fastSiluF(float x) {
  return x * fastSigm(x);
}

BE2_FO90_DEVI void cp16(uint32_t dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
}

BE2_FO90_DEVI void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
BE2_FO90_DEVI void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

BE2_FO90_DEVI void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

BE2_FO90_DEVI void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

BE2_FO90_DEVI void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
BE2_FO90_DEVI void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// Zero-instruction compiler barrier so cicc cannot hoist epilogue math above wgmma.wait_group 0.
BE2_FO90_DEVI void fence_acc64(float (&d)[64]) {
  asm volatile(""
               : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
                 "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
                 "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
                 "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
                 "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                 "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
                 "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
                 "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
                 "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
                 "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]));
}

// SS-mode Hopper WGMMA: D[64 x 128, f32] = A[64 x 16, f16 K-major SMEM] * B[128 x 16, f16 K-major SMEM]^T
template <int OFFA, int OFFB, int SD>
BE2_FO90_DEVI void wgmma_f16_n128(float (&d)[64], uint32_t alo, uint32_t ahi,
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
        : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),
          "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
          "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]),
          "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
          "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
          "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]),
          "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
          "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]),
          "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
          "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]),
          "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
          "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]),
          "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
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
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int SD0>
BE2_FO90_DEVI void stepWgmma64x128(float (&acc)[64], uint32_t aLo, uint32_t bLo) {
  constexpr uint32_t dHi = WGMMA_DESC_SW128_HI;
  wgmma_fence();
  wgmma_f16_n128<0,  0,  SD0>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<32, 32, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<64, 64, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_f16_n128<96, 96, 1>(acc, aLo, dHi, bLo, dHi);
  wgmma_commit();
}

#endif  // LF_BE2_FO90_DEV

// ============================================================================
// Post-attention 4-op fused Hopper WGMMA mega-kernel (D == 128, BM == 64):
//   proj_o(128->128) + adaLnGatedAdd + overlapped [fc1|fc2 + SwiGLU/64 + fc3(*64)]
//
// SMEM (80 KiB/CTA, 2 CTAs/SM = 160 KiB/SM + 2 KiB static <= 164 KiB carveout):
//   HH_K0 (8 KiB) | HH_K1 (8 KiB) | G0 (8 KiB) | G1 (8 KiB) | W0 (16 KiB) | W1 (16 KiB) | W2 (16 KiB)
//
// Steady-state Phase 2 pipeline (3-slot weight ring W0=W12_k0, W1=W12_k1, W2=W3 + 2-slot G0/G1):
//   Every weight tile (W0, W1, W2) is prefetched >300 cycles ahead of its WGMMA consumer while
//   draining fc3 before the loop backedge so zero GMMA accumulators cross the backedge live
//   (=> 0 C7517 waits, 0 B stack, 0 B spills, <= 212 regs, 2 CTAs/SM):
//   Loop invariant entering iteration it:
//     - W0(it) is ready & fenced in SMEM; cpQ = [W1(it), W2(it)] (2 groups); wgQ = []
//   Inside iteration it:
//     1) launch fc12_k0(it) (reading HH_K0, W0)
//     2) cp_wait<1> (W1(it) ready) -> launch fc12_k1(it)
//     3) if hasNext: wgmma_wait<1> (W0 free) -> prefetch W0(it+1) behind fc12_k1 + SwiGLU + fc3
//     4) wgmma_wait<0> (work ready, W1 free) -> prefetch W1(it+1) behind SwiGLU + fc3 + fc12_k0
//     5) SwiGLU/64 in registers -> write G_cur (G0/G1) overlapped with W0/W1(it+1) loads
//     6) cp_wait<2> (or <0> on last) -> W2(it) ready -> launch unconditional fc3(it) into tAcc
//     7) wgmma_wait<0> (W2 free) -> if hasNext: prefetch W2(it+1) behind next fc12_k0+k1+SwiGLU,
//        cp_wait<2> (W0(it+1) ready) + fence + __syncthreads() -> restores cpQ = [W1(it+1), W2(it+1)]
// ============================================================================
__global__ void __launch_bounds__(PostMegaLayout64::NTHR, PostMegaLayout64::MIN_BLOCKS)
postMegaAtom128K(const half* __restrict__ hhIn, const half* __restrict__ wO,
                 float* __restrict__ x, const float* __restrict__ cond,
                 const int* __restrict__ map,
                 const half* __restrict__ w12, const half* __restrict__ w3,
                 float* __restrict__ tOut,
                 size_t rows, int I,
                 const int* __restrict__ stepIdxBatch, int stepLayer, size_t condStride) {
#if LF_BE2_FO90_DEV
  using L = PostMegaLayout64;
  constexpr int BM = L::BM;
  constexpr int R_STEP = L::R_STEP;
  constexpr int PA = L::PA;
  constexpr int PW64 = L::PW64;
  constexpr int PW128 = L::PW128;
  constexpr uint32_t PASS_B = static_cast<uint32_t>(R_STEP * 128);
  constexpr uint32_t HALF_W_B = 64u * 128u;  // 8192 B (64 rows x 64 halves)
  constexpr size_t D = 128u;
  constexpr size_t LDC = 768u;

  if (stepIdxBatch) {
    const int stepIdx = __ldg(stepIdxBatch + 0);
    const int stepBatch = __ldg(stepIdxBatch + 1);
    const size_t lb = static_cast<size_t>(stepLayer) * static_cast<size_t>(stepBatch) +
                      static_cast<size_t>(stepIdx);
    cond += lb * condStride;
  }

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  const uint32_t smBase = su32(dynSmem);
  half* hhK0Smem = reinterpret_cast<half*>(dynSmem + L::HH_K0_OFF);
  half* hhK1Smem = reinterpret_cast<half*>(dynSmem + L::HH_K1_OFF);
  half* g0Smem   = reinterpret_cast<half*>(dynSmem + L::G0_OFF);
  half* g1Smem   = reinterpret_cast<half*>(dynSmem + L::G1_OFF);

  const size_t m0 = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int t = lane & 3;

  const uint32_t rCopy = static_cast<uint32_t>(tid >> 3);
  const uint32_t c16 = static_cast<uint32_t>(tid & 7);
  const size_t c8 = static_cast<size_t>(c16) << 3;
  const uint32_t swzCopy = swz128Chunk16(rCopy, c16);

  // Pure scalar descriptor/slot registers (zero local arrays => 0 B stack frame).
  const uint32_t aK0Lo = wgmmaDescSw128Lo(smBase + L::HH_K0_OFF);
  const uint32_t aK1Lo = wgmmaDescSw128Lo(smBase + L::HH_K1_OFF);
  const uint32_t g0Lo  = wgmmaDescSw128Lo(smBase + L::G0_OFF);
  const uint32_t g1Lo  = wgmmaDescSw128Lo(smBase + L::G1_OFF);
  const uint32_t wLo0  = wgmmaDescSw128Lo(smBase + L::W0_OFF);
  const uint32_t wLo1  = wgmmaDescSw128Lo(smBase + L::W1_OFF);
  const uint32_t wLo2  = wgmmaDescSw128Lo(smBase + L::W2_OFF);
  const uint32_t wSlot0 = smBase + L::W0_OFF + swzCopy;
  const uint32_t wSlot1 = smBase + L::W1_OFF + swzCopy;
  const uint32_t wSlot2 = smBase + L::W2_OFF + swzCopy;

  uint32_t okAMask = 0u;
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    if (m0 + static_cast<size_t>(rCopy) + static_cast<size_t>(p * R_STEP) < rows) {
      okAMask |= (1u << p);
    }
  }
  const size_t aOff0 = (m0 + static_cast<size_t>(rCopy)) * D + c8;
  constexpr size_t aRowStep = static_cast<size_t>(R_STEP) * D;

  auto loadWO = [&](uint32_t dB, size_t kOff) {
    const half* wp0 = wO + static_cast<size_t>(rCopy) * D + kOff + c8;
#pragma unroll
    for (int p = 0; p < PW128; ++p) {
      cp16(dB + static_cast<uint32_t>(p) * PASS_B, wp0 + static_cast<size_t>(p) * aRowStep, true);
    }
  };

  const int w12RowBase = interleaved4W1Row(static_cast<int>(rCopy));
  constexpr size_t w12Step = static_cast<size_t>(2 * R_STEP) * D;
  constexpr size_t w2Off = 4u * D;
  auto loadW12 = [&](uint32_t dB1, int ci, size_t kOff) {
    const uint32_t dB2 = dB1 + HALF_W_B;
    const half* wp0 = w12 + static_cast<size_t>(2 * ci + w12RowBase) * D + kOff + c8;
#pragma unroll
    for (int p = 0; p < PW64; ++p) {
      const half* wp = wp0 + static_cast<size_t>(p) * w12Step;
      cp16(dB1 + static_cast<uint32_t>(p) * PASS_B, wp, true);
      cp16(dB2 + static_cast<uint32_t>(p) * PASS_B, wp + w2Off, true);
    }
  };

  const size_t iStride = static_cast<size_t>(I);
  const size_t w3Step = static_cast<size_t>(R_STEP) * iStride;
  auto loadW3 = [&](uint32_t dB, int ci) {
    const half* wp0 = w3 + static_cast<size_t>(rCopy) * iStride + static_cast<size_t>(ci) + c8;
#pragma unroll
    for (int p = 0; p < PW128; ++p) {
      cp16(dB + static_cast<uint32_t>(p) * PASS_B, wp0 + static_cast<size_t>(p) * w3Step, true);
    }
  };

  // ---------------- Phase 1: proj_o (hhIn [64, 128] @ wO [128, 128]^T -> work [64, 128]) ----------------
  {
    const uint32_t dA0 = smBase + L::HH_K0_OFF + swzCopy;
    const uint32_t dA1 = smBase + L::HH_K1_OFF + swzCopy;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA0 + static_cast<uint32_t>(p) * PASS_B,
           ok ? (hhIn + aOff0 + static_cast<size_t>(p) * aRowStep) : hhIn, ok);
    }
    loadWO(wSlot0, 0u);
    cp_commit();
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const bool ok = ((okAMask >> p) & 1u) != 0u;
      cp16(dA1 + static_cast<uint32_t>(p) * PASS_B,
           ok ? (hhIn + aOff0 + static_cast<size_t>(p) * aRowStep + 64u) : hhIn, ok);
    }
    loadWO(wSlot1, 64u);
    cp_commit();
  }

  float work[64];
  cp_wait<1>();
  fence_proxy_async();
  __syncthreads();
  stepWgmma64x128<0>(work, aK0Lo, wLo0);

  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();
  stepWgmma64x128<1>(work, aK1Lo, wLo1);

  wgmma_wait<0>();
  fence_acc64(work);

  // ---------------- Phase 1B: adaLnGatedAdd (x += gate_a * h -> hhMid in SMEM) ----------------
  // Overlap prefetch of ALL THREE weight tiles for it == 0 (W0=W12_k0, W1=W12_k1, W2=W3)
  // directly behind Phase 1B GMEM residual + LayerNorm ALU!
  loadW12(wSlot0, 0, 0u);
  cp_commit();
  loadW12(wSlot1, 0, 64u);
  cp_commit();
  loadW3(wSlot2, 0);
  cp_commit();

  const uint32_t rA = static_cast<uint32_t>(warp * 16 + gq);
  const uint32_t rB = rA + 8u;
  const size_t rowA = m0 + static_cast<size_t>(rA);
  const size_t rowB = m0 + static_cast<size_t>(rB);
  const bool okA = rowA < rows;
  const bool okB = rowB < rows;
  const size_t crA = okA ? (map ? static_cast<size_t>(__ldg(map + rowA)) : rowA) : 0u;
  const size_t crB = okB ? (map ? static_cast<size_t>(__ldg(map + rowB)) : rowB) : 0u;
  const float* condA = cond + crA * LDC;
  const float* condB = cond + crB * LDC;
  float* xRowA = x + rowA * D;
  float* xRowB = x + rowB * D;

  float sumA = 0.f;
  float sumB = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int col = j * 8 + t * 2;
    if (okA) {
      float2 xv = *reinterpret_cast<const float2*>(xRowA + col);
      const float2 gv = __ldg(reinterpret_cast<const float2*>(condA + 256u + col));
      xv.x += gv.x * work[4 * j + 0];
      xv.y += gv.y * work[4 * j + 1];
      *reinterpret_cast<float2*>(xRowA + col) = xv;
      work[4 * j + 0] = xv.x;
      work[4 * j + 1] = xv.y;
      sumA += xv.x + xv.y;
    }
    if (okB) {
      float2 xv = *reinterpret_cast<const float2*>(xRowB + col);
      const float2 gv = __ldg(reinterpret_cast<const float2*>(condB + 256u + col));
      xv.x += gv.x * work[4 * j + 2];
      xv.y += gv.y * work[4 * j + 3];
      *reinterpret_cast<float2*>(xRowB + col) = xv;
      work[4 * j + 2] = xv.x;
      work[4 * j + 3] = xv.y;
      sumB += xv.x + xv.y;
    }
  }
  sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
  sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
  sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
  sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
  const float meanA = sumA * (1.f / 128.f);
  const float meanB = sumB * (1.f / 128.f);

  float varA = 0.f;
  float varB = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (okA) {
      const float d0 = work[4 * j + 0] - meanA;
      const float d1 = work[4 * j + 1] - meanA;
      varA += d0 * d0 + d1 * d1;
    }
    if (okB) {
      const float d2 = work[4 * j + 2] - meanB;
      const float d3 = work[4 * j + 3] - meanB;
      varB += d2 * d2 + d3 * d3;
    }
  }
  varA += __shfl_xor_sync(0xffffffffu, varA, 1);
  varA += __shfl_xor_sync(0xffffffffu, varA, 2);
  varB += __shfl_xor_sync(0xffffffffu, varB, 1);
  varB += __shfl_xor_sync(0xffffffffu, varB, 2);
  const float invA = rsqrtf(varA * (1.f / 128.f) + 1e-5f);
  const float invB = rsqrtf(varB * (1.f / 128.f) + 1e-5f);

  const uint32_t gqU = static_cast<uint32_t>(gq);
  const uint32_t tU = static_cast<uint32_t>(t);
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j) {
    const int col0 = static_cast<int>(j * 8u + tU * 2u);
    const int col1 = col0 + 64;
    const uint32_t colSwz = ((j ^ gqU) << 3) + (tU << 1);
    const uint32_t offA = rA * 64u + colSwz;
    const uint32_t offB = rB * 64u + colSwz;
    if (okA) {
      const float2 a0 = __ldg(reinterpret_cast<const float2*>(condA + 384u + col0));
      const float2 b0 = __ldg(reinterpret_cast<const float2*>(condA + 512u + col0));
      const float2 a1 = __ldg(reinterpret_cast<const float2*>(condA + 384u + col1));
      const float2 b1 = __ldg(reinterpret_cast<const float2*>(condA + 512u + col1));
      const float n0x = (work[4u * j + 0u] - meanA) * invA * (1.f + a0.x) + b0.x;
      const float n0y = (work[4u * j + 1u] - meanA) * invA * (1.f + a0.y) + b0.y;
      const float n1x = (work[32u + 4u * j + 0u] - meanA) * invA * (1.f + a1.x) + b1.x;
      const float n1y = (work[32u + 4u * j + 1u] - meanA) * invA * (1.f + a1.y) + b1.y;
      *reinterpret_cast<half2*>(&hhK0Smem[offA]) = __floats2half2_rn(clampHalf(n0x), clampHalf(n0y));
      *reinterpret_cast<half2*>(&hhK1Smem[offA]) = __floats2half2_rn(clampHalf(n1x), clampHalf(n1y));
    } else {
      *reinterpret_cast<uint32_t*>(&hhK0Smem[offA]) = 0u;
      *reinterpret_cast<uint32_t*>(&hhK1Smem[offA]) = 0u;
    }
    if (okB) {
      const float2 a0 = __ldg(reinterpret_cast<const float2*>(condB + 384u + col0));
      const float2 b0 = __ldg(reinterpret_cast<const float2*>(condB + 512u + col0));
      const float2 a1 = __ldg(reinterpret_cast<const float2*>(condB + 384u + col1));
      const float2 b1 = __ldg(reinterpret_cast<const float2*>(condB + 512u + col1));
      const float n0x = (work[4u * j + 2u] - meanB) * invB * (1.f + a0.x) + b0.x;
      const float n0y = (work[4u * j + 3u] - meanB) * invB * (1.f + a0.y) + b0.y;
      const float n1x = (work[32u + 4u * j + 2u] - meanB) * invB * (1.f + a1.x) + b1.x;
      const float n1y = (work[32u + 4u * j + 3u] - meanB) * invB * (1.f + a1.y) + b1.y;
      *reinterpret_cast<half2*>(&hhK0Smem[offB]) = __floats2half2_rn(clampHalf(n0x), clampHalf(n0y));
      *reinterpret_cast<half2*>(&hhK1Smem[offB]) = __floats2half2_rn(clampHalf(n1x), clampHalf(n1y));
    } else {
      *reinterpret_cast<uint32_t*>(&hhK0Smem[offB]) = 0u;
      *reinterpret_cast<uint32_t*>(&hhK1Smem[offB]) = 0u;
    }
  }

  // Zero-initialize tAcc once before Phase 2 so fc3 uses a single unconditional SD=1 WGMMA
  // with zero SSA phi-node register moves across the loop backedge.
  float tAcc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) tAcc[i] = 0.f;

  // Wait ONLY for W0 (W12[0, k=0..63]); publish hhK0/hhK1 + W0 to async proxy; leave [W1(0), W2(0)] in flight.
  cp_wait<2>();
  fence_proxy_async();
  __syncthreads();

  // ---------------- Phase 2: Overlapped 3-slot W + 2-slot G ping-pong MLP loop ----------------
  const int kChunks = I >> 6;
  constexpr float invS = 1.f / 64.f;
#pragma unroll 1
  for (int it = 0; it < kChunks; ++it) {
    const int ci = it << 6;
    const bool hasNext = (it + 1 < kChunks);
    const bool odd = (it & 1) != 0;
    half* gCurSmem = odd ? g1Smem : g0Smem;
    const uint32_t gCurLo = odd ? g1Lo : g0Lo;

    // 1) Launch fc12_k0(it) (W0(it) already ready & fenced).
    stepWgmma64x128<0>(work, aK0Lo, wLo0);

    // 2) Wait for W1(it) (cpQ: [W1(it), W2(it)] -> [W2(it)]) and accumulate second K half into work.
    cp_wait<1>();
    fence_proxy_async();
    __syncthreads();
    stepWgmma64x128<1>(work, aK1Lo, wLo1);

    // 3) Wait ONLY for fc12_k0(it) so W0 is released while fc12_k1(it) runs; prefetch W0(it+1).
    if (hasNext) {
      wgmma_wait<1>();
      loadW12(wSlot0, ci + 64, 0u);
      cp_commit();
    }

    // 4) Finish fc12_k1(it) -> work ready, W1 released; prefetch W1(it+1) BEFORE SwiGLU.
    wgmma_wait<0>();
    fence_acc64(work);
    if (hasNext) {
      loadW12(wSlot1, ci + 64, 64u);
      cp_commit();
    }

    // 5) SwiGLU/64 in registers -> write G_cur (G0/G1), overlapped with W0(it+1) + W1(it+1) loads!
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const float gA0 = fastSiluF(work[4u * j + 0u]) * (work[32u + 4u * j + 0u] * invS);
      const float gA1 = fastSiluF(work[4u * j + 1u]) * (work[32u + 4u * j + 1u] * invS);
      const float gB0 = fastSiluF(work[4u * j + 2u]) * (work[32u + 4u * j + 2u] * invS);
      const float gB1 = fastSiluF(work[4u * j + 3u]) * (work[32u + 4u * j + 3u] * invS);
      const uint32_t colSwz = ((j ^ gqU) << 3) + (tU << 1);
      *reinterpret_cast<half2*>(&gCurSmem[rA * 64u + colSwz]) = __floats2half2_rn(gA0, gA1);
      *reinterpret_cast<half2*>(&gCurSmem[rB * 64u + colSwz]) = __floats2half2_rn(gB0, gB1);
    }

    // 6) Wait ONLY for W2(it) (prefetched in prior Step 7 or Phase 1B), publish G_cur + W2, launch fc3(it).
    if (hasNext) {
      cp_wait<2>();
    } else {
      cp_wait<0>();
    }
    fence_proxy_async();
    __syncthreads();
    stepWgmma64x128<1>(tAcc, gCurLo, wLo2);

    // 7) Finish fc3(it) before backedge (zero in-flight GMMA across backedge => 0 C7517, ~204 regs),
    //    immediately prefetch W2(it+1) into W2, and await W0(it+1) (already loaded during Steps 3-7).
    wgmma_wait<0>();
    if (hasNext) {
      loadW3(wSlot2, ci + 64);
      cp_commit();
      cp_wait<2>();
      fence_proxy_async();
      __syncthreads();
    } else {
      fence_acc64(tAcc);
    }
  }

  // ---------------- Phase 3: Epilogue (tOut = 64*tAcc, or in-place x += gate_m*(64*tAcc)) ----------------
  if (tOut) {
    float* tRowA = tOut + rowA * D;
    float* tRowB = tOut + rowB * D;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = j * 8 + t * 2;
      if (okA) {
        *reinterpret_cast<float2*>(tRowA + col) = make_float2(64.f * tAcc[4 * j + 0], 64.f * tAcc[4 * j + 1]);
      }
      if (okB) {
        *reinterpret_cast<float2*>(tRowB + col) = make_float2(64.f * tAcc[4 * j + 2], 64.f * tAcc[4 * j + 3]);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int col = j * 8 + t * 2;
      if (okA) {
        float2 xv = *reinterpret_cast<const float2*>(xRowA + col);
        const float2 gm = __ldg(reinterpret_cast<const float2*>(condA + 640u + col));
        xv.x += gm.x * (64.f * tAcc[4 * j + 0]);
        xv.y += gm.y * (64.f * tAcc[4 * j + 1]);
        *reinterpret_cast<float2*>(xRowA + col) = xv;
      }
      if (okB) {
        float2 xv = *reinterpret_cast<const float2*>(xRowB + col);
        const float2 gm = __ldg(reinterpret_cast<const float2*>(condB + 640u + col));
        xv.x += gm.x * (64.f * tAcc[4 * j + 2]);
        xv.y += gm.y * (64.f * tAcc[4 * j + 3]);
        *reinterpret_cast<float2*>(xRowB + col) = xv;
      }
    }
  }
#else
  (void)hhIn; (void)wO; (void)x; (void)cond; (void)map; (void)w12; (void)w3; (void)tOut;
  (void)rows; (void)I; (void)stepIdxBatch; (void)stepLayer; (void)condStride;
  __trap();
#endif
}

// ============================================================================
// Host readiness probe and CUDA graph capture safety (lock-free, zero mutex/atexit)
// ============================================================================
constexpr int MAX_DEVS = 64;
// 0 = uninit, 1 = probing, 2 = unavailable, 3 = ready.
// Trivial zero-init array: zero dynamic ctors, zero __cxa_atexit, zero pthread_mutex.
std::atomic<uint8_t> gDevState[MAX_DEVS];

bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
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
  if (static_cast<uint32_t>(attr.maxDynamicSharedSizeBytes) < smemBytes) {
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
  if (cached >= 2u) return cached == 3u;
  if (capturing) return false;

  uint8_t expected = 0u;
  if (!gDevState[dev].compare_exchange_strong(expected, 1u,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
    while (expected == 1u) {
      expected = gDevState[dev].load(std::memory_order_acquire);
    }
    return expected == 3u;
  }

  int major = 0, minor = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gDevState[dev].store(2u, std::memory_order_release);
    return false;
  }

  cudaFuncAttributes probeAttr{};
  const bool probeOk =
      (cudaFuncGetAttributes(&probeAttr, fo90ProbeK) == cudaSuccess) &&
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
      configureKernel90(postMegaAtom128K, LayPost64::NTHR, LayPost64::TOTAL_B, maxOptinSmem);

  gDevState[dev].store(ok ? 3u : 2u, std::memory_order_release);
  return ok;
}

#if LF_BE2_FUSED_OUT_SM90_ENV
struct AtomicTrace {
  std::atomic<uint64_t> post64{0};
  std::atomic<uint64_t> fallbacks{0};
  std::atomic<size_t> lastRows{0};
  std::atomic<int> lastI{0};
};

AtomicTrace gTrace{};

struct TraceExitPrinter {
  ~TraceExitPrinter() {
    if (!traceEnabled()) return;
    const uint64_t p64 = gTrace.post64.load(std::memory_order_relaxed);
    const uint64_t fb = gTrace.fallbacks.load(std::memory_order_relaxed);
    if (p64 == 0 && fb == 0) return;
    std::fprintf(stderr,
                 "[be2_fused_out90] summary total=%llu (post64=%llu) fallbacks=%llu last=(rows=%zu I=%d)\n",
                 static_cast<unsigned long long>(p64),
                 static_cast<unsigned long long>(p64),
                 static_cast<unsigned long long>(fb),
                 gTrace.lastRows.load(std::memory_order_relaxed),
                 gTrace.lastI.load(std::memory_order_relaxed));
  }
};

void recordPost(bool ok, size_t rows, int I) {
  if (!traceEnabled()) return;
  static TraceExitPrinter printer;
  (void)printer;
  if (ok) gTrace.post64.fetch_add(1u, std::memory_order_relaxed);
  else gTrace.fallbacks.fetch_add(1u, std::memory_order_relaxed);
  gTrace.lastRows.store(rows, std::memory_order_relaxed);
  gTrace.lastI.store(I, std::memory_order_relaxed);
}
#endif

}  // namespace

#if LF_BE2_FUSED_OUT_SM90_ENV
bool enabled() {
  static const bool on = parseEnvBool(std::getenv("BE2_FUSED_OUT_SM90"), true, "BE2_FUSED_OUT_SM90", stderr);
  return on;
}

bool traceEnabled() {
  static const bool on = parseEnvBool(std::getenv("BE2_FUSED_OUT_SM90_TRACE"), false, "BE2_FUSED_OUT_SM90_TRACE", stderr);
  return on;
}

TraceStats traceStats() {
  TraceStats s{};
  s.post64    = gTrace.post64.load(std::memory_order_relaxed);
  s.fallbacks = gTrace.fallbacks.load(std::memory_order_relaxed);
  s.lastRows  = gTrace.lastRows.load(std::memory_order_relaxed);
  s.lastI     = gTrace.lastI.load(std::memory_order_relaxed);
  return s;
}

void resetTraceStats() {
  gTrace.post64.store(0u, std::memory_order_relaxed);
  gTrace.fallbacks.store(0u, std::memory_order_relaxed);
  gTrace.lastRows.store(0u, std::memory_order_relaxed);
  gTrace.lastI.store(0, std::memory_order_relaxed);
}
#endif

bool canDispatchPost(size_t rows, int D, int I, int Co) {
#if LF_BE2_FUSED_OUT_SM90_ENV
  if (!enabled()) return false;
#endif
  return eligiblePostShape(rows, D, I, Co);
}

bool ready(bool capturing) {
#if LF_BE2_FUSED_OUT_SM90_ENV
  if (!enabled()) return false;
#endif
  return initDeviceReady(capturing);
}

bool launchPostMega(const half* hhIn, const half* wO, float* x, const float* cond, const int* map,
                    const half* w12, const half* w3, float* tOut,
                    size_t rows, int D, int I, int Co,
                    const int* stepIdxBatch, int stepLayer, size_t condStride,
                    bool capturing, cudaStream_t stream) {
#if LF_BE2_FUSED_OUT_SM90_ENV
  if (!enabled()) return false;
#endif
  if (!hhIn || !wO || !x || !cond || !w12 || !w3) {
#if LF_BE2_FUSED_OUT_SM90_ENV
    recordPost(false, rows, I);
#endif
    return false;
  }
  if (!isAligned16Ptr(hhIn) || !isAligned16Ptr(wO) || !isAligned16Ptr(w12) || !isAligned16Ptr(w3) ||
      !isAligned8Ptr(x) || !isAligned8Ptr(cond) || (tOut && !isAligned8Ptr(tOut))) {
#if LF_BE2_FUSED_OUT_SM90_ENV
    recordPost(false, rows, I);
#endif
    return false;
  }
  if (stepIdxBatch && (stepLayer < 0 || (condStride & 1u) != 0u)) {
#if LF_BE2_FUSED_OUT_SM90_ENV
    recordPost(false, rows, I);
#endif
    return false;
  }
  if (!eligiblePostShape(rows, D, I, Co)) {
#if LF_BE2_FUSED_OUT_SM90_ENV
    recordPost(false, rows, I);
#endif
    return false;
  }
  const bool isCap = capturing || streamIsCapturing(stream);
  if (!initDeviceReady(isCap)) {
#if LF_BE2_FUSED_OUT_SM90_ENV
    recordPost(false, rows, I);
#endif
    return false;
  }

  const LaunchSpec ls = postLaunchSpec(rows);
  postMegaAtom128K<<<ls.gridX, ls.threads, ls.smemBytes, stream>>>(
      hhIn, wO, x, cond, map, w12, w3, tOut, rows, I, stepIdxBatch, stepLayer, condStride);
#if LF_BE2_FUSED_OUT_SM90_ENV
  recordPost(true, rows, I);
#endif
  return true;
}

}  // namespace be2_fused_out90
#endif

// ofold_flash80.cuh - Ampere+ (sm_80+) Tensor Core FlashAttention for OFold (--model=ofold).
//
// Replaces scalar FP32 SIMT ofo::attnTileK<32> (triAttn H=4 D=32) and ofo::attnTileK<64>
// (diffusion tokRef H=16 D=48, localAtomAttention H=8 D=64) on the default 16-bit OFold path
// (!EXACT) with an mma.sync.m16n8k16 (FP16 inputs, exact FP32 accumulation) online-softmax
// FlashAttention kernel.
//
// Key design choices for sm_80 (A100 108-SM / A30 56-SM):
//   - Direct float* Q/K/V/O interface: zero extra toHalfRowsK launches, zero extra cudaMallocAsync.
//   - Specialized DP in {32, 48, 64} with zero-padding, zero-bank-conflict XOR-swizzled 2-stage
//     K/V SMEM (8 KB / 12 KB / 16 KB static SMEM -> 4..16 CTAs/SM, 0 B stack/spills).
//   - Dynamic shape-only WARPS in {4, 2, 1} (BQ = 64, 32, 16) so every (N, S) cell including
//     localAtomAttention (Lq=32 -> WARPS=2) and S=1 tokRef (N=200/293 -> WARPS=1, N=1000 -> WARPS=2)
//     hits >= 86% wave efficiency on both 108-SM A100 and 56-SM A30.
//   - Hoisted grid-uniform bias/mask dispatch, pre-stepped pointers, branchless full-tile K/V/bias
//     loads, 32-bit ballot key-mask cache when mQ == 0, warp-uniform rescale skip, branchless
//     mSafe exp2f, overlapped V ldmatrix prefetch, exact FP32 online softmax + P*V accumulation,
//     and strict NaN/Inf propagation.
//   - On by default; --define=LF_OFOLD_FLASH80=0 compiles it out completely.
//   - sm_75 portability: all sm_80 PTX guarded by __CUDA_ARCH__ >= 800 + host ptxVersion >= 80 probe.
#pragma once

#ifndef LF_OFOLD_FLASH80
#define LF_OFOLD_FLASH80 1
#endif
#ifndef LF_OFOLD_FLASH80_SMS
#define LF_OFOLD_FLASH80_SMS 0  // lower the long-query cutoffs on smaller GPUs and partitions
#endif
#ifndef LF_OFOLD_FLASH80_HACC
#define LF_OFOLD_FLASH80_HACC 0
#endif
#ifndef LF_OFOLD_FLASH80_V4
#define LF_OFOLD_FLASH80_V4 1
#endif
#ifndef LF_OFOLD_FLASH80_V3
#define LF_OFOLD_FLASH80_V3 (LF_OFOLD_FLASH80_V4)
#endif
#if LF_OFOLD_FLASH80_V4 && !LF_OFOLD_FLASH80_V3
#undef LF_OFOLD_FLASH80_V3
#define LF_OFOLD_FLASH80_V3 1
#endif
#ifndef LF_OFOLD_FLASH80_SPARSE
#define LF_OFOLD_FLASH80_SPARSE 0
#endif
#ifndef LF_OFOLD_FLASH80_SPARSE_MIN_N
#define LF_OFOLD_FLASH80_SPARSE_MIN_N 600
#endif
#ifndef LF_OFOLD_FLASH80_SPARSE_K
#define LF_OFOLD_FLASH80_SPARSE_K 256
#endif
// Wave-6D switches (LF_OFOLD_FLASH80_W6 defaults to 2, Ampere unconditionally + Ada under --fp8, on since batch 37; 0 -> verbatim PR #921 baseline):
//   LF_OFOLD_FLASH80_W6          : 0 off, 1 all eligible devices, 2 Ampere only (plus Ada cc 89 when OFold runtime --fp8 is active) (64KB RR=2 shared-bias cp.async +
//                                  FP16 QK^T / exact FP32 PV + <=1-ULP ex2Deg3 DualPipe-Exp2 +
//                                  V2W6K<48> + HaccW6K<48> + 24KB localAtomW6K + BG=16 Sparse32K)
//   LF_OFOLD_FLASH80_W6_CERT     : 0 (default), 1 (--approx/HACC ONLY: QK-certified __hgeu2
//                                  tile skipping in RR=2 HaccRR2K & HaccW6K<48>; bypasses Sparse32K),
//                                  2 (--approx/HACC ONLY: CertFlash80 for N<SPARSE_MIN_N + HaccW6K<48>,
//                                  keeping L2-swizzled Sparse32K for N>=SPARSE_MIN_N)
//   LF_OFOLD_FLASH80_W6_CERT_TAU : log2 skip threshold in [6, 16] (default 8)
//   LF_OFOLD_FLASH80_W6_CERT_MIN_N : min Lk for certified skipping (default 384)
#ifndef LF_OFOLD_FLASH80_W6
#define LF_OFOLD_FLASH80_W6 2
#endif
#ifndef LF_OFOLD_FLASH80_W6_RR2
#define LF_OFOLD_FLASH80_W6_RR2 1
#endif
#ifndef LF_OFOLD_FLASH80_W6_RR2_1CTA
#define LF_OFOLD_FLASH80_W6_RR2_1CTA 0
#endif
#ifndef LF_OFOLD_FLASH80_RR4
#define LF_OFOLD_FLASH80_RR4 0
#endif
#if LF_OFOLD_FLASH80_RR4
#include <atomic>
#endif

#if LF_OFOLD_FLASH80_W6_RR2_1CTA < 0 || LF_OFOLD_FLASH80_W6_RR2_1CTA > 1
#error "LF_OFOLD_FLASH80_W6_RR2_1CTA must be 0 or 1"
#endif
#ifndef LF_OFOLD_FLASH80_W6_BK32
#define LF_OFOLD_FLASH80_W6_BK32 0
#endif
#if LF_OFOLD_FLASH80_W6_BK32 < 0 || LF_OFOLD_FLASH80_W6_BK32 > 1
#error "LF_OFOLD_FLASH80_W6_BK32 must be 0 or 1"
#endif
#if LF_OFOLD_FLASH80_W6_BK32 && !LF_OFOLD_FLASH80_HACC
#warning "LF_OFOLD_FLASH80_W6_BK32=1 requires LF_OFOLD_FLASH80_HACC=1; BK32 kernel disabled"
#endif
#ifndef LF_OFOLD_FLASH80_BK32_FAST_MASK
#define LF_OFOLD_FLASH80_BK32_FAST_MASK 0
#endif
#if LF_OFOLD_FLASH80_BK32_FAST_MASK < 0 || LF_OFOLD_FLASH80_BK32_FAST_MASK > 1
#error "LF_OFOLD_FLASH80_BK32_FAST_MASK must be 0 or 1"
#elif LF_OFOLD_FLASH80_BK32_FAST_MASK && !(LF_OFOLD_FLASH80_W6_BK32 && LF_OFOLD_FLASH80_HACC)
#warning "LF_OFOLD_FLASH80_BK32_FAST_MASK=1 requires LF_OFOLD_FLASH80_W6_BK32=1 and LF_OFOLD_FLASH80_HACC=1; ignored"
#endif
#ifndef LF_OFOLD_FLASH80_W6_CERT
#define LF_OFOLD_FLASH80_W6_CERT 0
#endif
#ifndef LF_OFOLD_FLASH80_W6_CERT_TAU
#define LF_OFOLD_FLASH80_W6_CERT_TAU 8
#endif
#ifndef LF_OFOLD_FLASH80_W6_CERT_MIN_N
#define LF_OFOLD_FLASH80_W6_CERT_MIN_N 384
#endif
#ifndef LF_OFOLD_FLASH80_V2
#define LF_OFOLD_FLASH80_V2 (LF_OFOLD_FLASH80_HACC || LF_OFOLD_FLASH80_V3 || LF_OFOLD_FLASH80_SPARSE || LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_W6)
#endif

#if LF_OFOLD_FLASH80 || LF_OFOLD_FLASH80_V2

#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>
#include "kshard.h"

namespace ofoldFlash80 {

// useW6FlashNow() admits cc 80/86/87 unconditionally, and cc 89 only under
// OFold runtime --fp8, in mode 2. An LP build also accepts --ofold-w6-attn on later cards.
static constexpr bool skipW6 = LF_NEVER_CC8 && LF_OFOLD_FLASH80_W6 == 2 && !LF_OFOLD_MOE_LP;

#if LF_OFOLD_FLASH80_V2
struct AttnP16 {
  const half *q, *k, *v;
  const half *g;        // optional gate [B*Lq, ldg]
  const float *qBias;   // optional [H*D] bias added to Q in prologue before scaleLog2e
  half *oH;             // FP16 output [B*Lq, ldo] (when non-null)
  float *oF;            // FP32 output [B*Lq, ldo] (when oH == nullptr)
  int B, Lq, Lk, H, D;
  long long ldq, ldk, ldv, ldg, ldo;
  const half *biasH;    // head-major pre-scaled (* kLog2e) [bP, H, Lq, bQ], bK == 1, bQ multiple of 8
  int bP;
  long long bB, bH, bQ;
  const float *mask;    // optional row-indep mask [mP, Lk] (mQ == 0, mK == 1)
  int mP;
  long long mB;
};
#endif

#if defined(LF_AF3_MAIN_TU)

bool tu_ready(cudaStream_t stream);
bool tu_tryLaunch(const ofo::AttnP& p, cudaStream_t stream);
inline bool ready() { return tu_ready(STREAM); }
inline bool tryLaunch(const ofo::AttnP& p) { return tu_tryLaunch(p, STREAM); }

#if LF_OFOLD_FLASH80_V2
bool tu_readyV2(cudaStream_t stream, bool w6Attn);
bool tu_readySparse(cudaStream_t stream);
bool tu_tryLaunch16(const AttnP16& p, cudaStream_t stream, bool w6Attn, bool rtFp8Active, bool sparseAllow,
                    void* (*allocFn)(size_t), void (*freeFn)(void*));
void tu_biasTransposeScaleH(half* dst, const half* src, int B, int Lq, int Lk, int H, int LkPad, cudaStream_t stream);
void tu_biasTransposeScaleF(half* dst, const float* src, int B, int Lq, int Lk, int H, int LkPad, cudaStream_t stream);

inline bool readyV2() {
#if LF_OFOLD_MOE_LP
  return tu_readyV2(STREAM, ofo::OFOLD_W6_ATTN);
#else
  return tu_readyV2(STREAM, false);
#endif
}
inline bool readySparse() { return tu_readySparse(STREAM); }
inline bool canLaunch16(int B, int Lq, int Lk, int H, int D,
                        long long ldq, long long ldk, long long ldv, long long ldg, long long ldo) {
  if (B <= 0 || Lq <= 0 || Lk <= 0 || H <= 0 || H > 32) return false;
  if (B > 65535 || H > 65535 || Lq > 65535 * 16) return false;
  if ((size_t)B * (size_t)((Lq + 15) / 16) > 0x7fffffffu) return false;
  if (D != 32 && D != 48 && D != 64) return false;
  if (((ldq | ldk | ldv | ldg | ldo) & 7) != 0) return false;
  return readyV2();
}
inline void* tuAllocTmp(size_t bytes) { return ofo::tmp<uint8_t>(bytes); }
inline void tuFreeTmp(void* ptr) { ofo::fr(ptr); }
inline bool tryLaunch16(const AttnP16& p) {
  const bool rtFp8 = ofo::useOfoldRuntimeI8();
#if LF_OFOLD_MOE_LP
  return tu_tryLaunch16(p, STREAM, ofo::OFOLD_W6_ATTN, rtFp8, sparseAllowed(), tuAllocTmp, tuFreeTmp);
#else
  return tu_tryLaunch16(p, STREAM, false, rtFp8, sparseAllowed(), tuAllocTmp, tuFreeTmp);
#endif
}
template <class TSrc>
inline void biasTransposeScale(half* dst, const TSrc* src, int B, int Lq, int Lk, int H, int LkPad) {
  if constexpr (std::is_same_v<TSrc, half>) tu_biasTransposeScaleH(dst, src, B, Lq, Lk, H, LkPad, STREAM);
  else tu_biasTransposeScaleF(dst, src, B, Lq, Lk, H, LkPad, STREAM);
}
#endif  // LF_OFOLD_FLASH80_V2

#else  // !LF_AF3_MAIN_TU
#if LF_OFOLD_OWN(0)

#if defined(LF_OFOLD_FLASH80_TU)
#define LF_OFOLD_FLASH80_INLINE static inline
#else
#define LF_OFOLD_FLASH80_INLINE inline
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t ofAsU32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ void mma16816f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Zero-bank-conflict XOR-swizzled offsets (in half elements) for 32-col and 16-col planes.
__device__ __forceinline__ int offA32(int row, int c8) {
  return row * 32 + ((c8 ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ int offB16(int row, int c8) {
  return row * 16 + ((c8 ^ ((row >> 2) & 1)) << 3);
}

// Map (row, col) (col multiple of 4) into planar XOR-swizzled half array with `nrows` rows per plane.
template <int DP>
__device__ __forceinline__ int swizElem(int row, int col, int nrows) {
  if constexpr (DP == 32) {
    return offA32(row, col >> 3) + (col & 7);
  } else if constexpr (DP == 48) {
    if (col < 32) return offA32(row, col >> 3) + (col & 7);
    return nrows * 32 + offB16(row, (col - 32) >> 3) + (col & 7);
  } else {
    if (col < 32) return offA32(row, col >> 3) + (col & 7);
    return nrows * 32 + offA32(row, (col - 32) >> 3) + (col & 7);
  }
}

#endif  // __CUDA_ARCH__ >= 800

// Note: uses explicit ofo::AttnP (no local aliases) for CUDA 12.8 cudafe++ compatibility.
template <int DP, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 4) ? 4 : ((WARPS == 2) ? 8 : 12))
ofoldFlash80K(ofo::AttnP p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 32;
  constexpr int BQ = WARPS * 16;
  constexpr int NT = WARPS * 32;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int KV_HALF = BK * DP;
  constexpr int STAGE_HALF = 2 * KV_HALF;

  static_assert(DP == 32 || DP == 48 || DP == 64, "DP must be 32, 48, or 64");
  static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must be 1, 2, or 4");
  static_assert(BQ * DP <= 2 * STAGE_HALF, "Q prologue fits inside 2-stage KV SMEM");

  __shared__ __align__(16) half kvSmem[2 * STAGE_HALF];
  __shared__ uint32_t maskBitsS[2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  // Grid: (H, nq, B) -> h-inner (100% bias[i,j,h] cache-line reuse), qt-mid (K/V L2 reuse), b-outer.
  const int h = (int)blockIdx.x;
  const int q0 = (int)blockIdx.y * BQ;
  const int b = (int)blockIdx.z;

  const int D = p.D;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const bool fullD = (D == DP);
  const float scaleLog2e = rsqrtf((float)D) * kLog2e;

  // 1) Coalesced float4 Q prologue -> XOR-swizzled half SMEM -> ldmatrix into qa[KD16][4].
  const float* qb = p.q + (size_t)b * Lq * p.ldq + (size_t)h * D;
  constexpr int Q_CHUNKS = BQ * (DP / 4);
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS; idx += NT) {
    const int r = idx / (DP / 4);
    const int col = (idx % (DP / 4)) * 4;
    const int qi = q0 + r;
    uint2 packed = make_uint2(0u, 0u);
    if (qi < Lq && col < D) {
      const float4 fq = *reinterpret_cast<const float4*>(qb + (size_t)qi * p.ldq + col);
      packed.x = ofAsU32(__float22half2_rn(make_float2(fq.x * scaleLog2e, fq.y * scaleLog2e)));
      packed.y = ofAsU32(__float22half2_rn(make_float2(fq.z * scaleLog2e, fq.w * scaleLog2e)));
    }
    *reinterpret_cast<uint2*>(kvSmem + swizElem<DP>(r, col, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[KD16][4];
  {
    const int qr = warp * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    const uint32_t qBase = sptr(kvSmem);
    ldsm4(qa[0], qBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[1], qBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[2], qBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    } else if constexpr (DP == 64) {
      ldsm4(qa[2], qBase + (uint32_t)((BQ * 32 + offA32(qr, c8hi)) * 2));
      ldsm4(qa[3], qBase + (uint32_t)((BQ * 32 + offA32(qr, 2 + c8hi)) * 2));
    }
  }
  // K/V staging reuses the Q tile. Order the last cross-lane ldmatrix
  // reads before any lane starts writing the same shared addresses.
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  // Precompute clamped row pointers outside the K loop so full-tile bias/mask loads are branchless.
  const int i0 = q0 + warp * 16 + g;
  const int i1 = i0 + 8;
  const bool qv0 = i0 < Lq;
  const bool qv1 = i1 < Lq;
  const int i0c = qv0 ? i0 : (Lq - 1);
  const int i1c = qv1 ? i1 : (Lq - 1);

  const bool hasBiasH = (p.biasH != nullptr);
  const bool hasBiasF = (!hasBiasH) && (p.bias != nullptr);
  const long long boHead = (hasBiasH || hasBiasF)
      ? ((long long)(b % p.bP) * p.bB + (long long)h * p.bH)
      : 0LL;
  const long long bK = p.bK;
  const long long bK8 = bK * 8LL;
  const float* bF0 = hasBiasF ? (p.bias + boHead + (long long)i0c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const float* bF1 = hasBiasF ? (p.bias + boHead + (long long)i1c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const half* bH0 = hasBiasH ? (p.biasH + boHead + (long long)i0c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const half* bH1 = hasBiasH ? (p.biasH + boHead + (long long)i1c * p.bQ + (long long)(2 * tig) * bK) : nullptr;

  const bool hasMask = (p.mask != nullptr);
  const bool maskRowIndep = hasMask && (p.mQ == 0);
  const float* maskBatch = hasMask ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const float* maskRow0 = (hasMask && !maskRowIndep) ? (maskBatch + (long long)i0c * p.mQ) : nullptr;
  const float* maskRow1 = (hasMask && !maskRowIndep) ? (maskBatch + (long long)i1c * p.mQ) : nullptr;

  const float* kb = p.k + (size_t)b * Lk * p.ldk + (size_t)h * D;
  const float* vb = p.v + (size_t)b * Lk * p.ldv + (size_t)h * D;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  // Precompute per-thread K/V staging offsets (pure power-of-2 bit shifts for all DP in {32, 48, 64}).
  constexpr int PLANE_A_CHUNKS = BK * 8;  // 256 float4 chunks for cols 0..31
  constexpr int PA_ITERS = PLANE_A_CHUNKS / NT;
  constexpr int PA_RSTEP = NT >> 3;
  const int paR0 = tid >> 3;
  const int paCol = (tid & 7) * 4;
  const float* kbA = kb + (size_t)paR0 * ldk + paCol;
  const float* vbA = vb + (size_t)paR0 * ldv + paCol;
  const size_t kStepRowA = (size_t)PA_RSTEP * ldk;
  const size_t vStepRowA = (size_t)PA_RSTEP * ldv;

  constexpr int PLANE_B_CHUNKS = (DP == 48) ? (BK * 4) : (BK * 8);
  constexpr int PB_ITERS = (DP == 32) ? 0 : (PLANE_B_CHUNKS / NT);
  constexpr int PB_RSTEP = (DP == 48) ? (NT >> 2) : (NT >> 3);
  const int pbR0 = (DP == 48) ? (tid >> 2) : (tid >> 3);
  const int pbCol = 32 + ((DP == 48) ? ((tid & 3) * 4) : ((tid & 7) * 4));
  const float* kbB = (DP == 32) ? nullptr : (kb + (size_t)pbR0 * ldk + pbCol);
  const float* vbB = (DP == 32) ? nullptr : (vb + (size_t)pbR0 * ldv + pbCol);
  const size_t kStepRowB = (size_t)PB_RSTEP * ldk;
  const size_t vStepRowB = (size_t)PB_RSTEP * ldv;

  const size_t kStepTile = (size_t)BK * ldk;
  const size_t vStepTile = (size_t)BK * ldv;

  auto stageKVFull = [&](int j0, int st, const float* kPtrA, const float* vPtrA,
                         const float* kPtrB, const float* vPtrB) {
    half* Kst = kvSmem + st * STAGE_HALF;
    half* Vst = Kst + KV_HALF;
#pragma unroll 2
    for (int k = 0; k < PA_ITERS; ++k) {
      const int r = paR0 + k * PA_RSTEP;
      const float4 fk = *reinterpret_cast<const float4*>(kPtrA + (size_t)k * kStepRowA);
      const float4 fv = *reinterpret_cast<const float4*>(vPtrA + (size_t)k * vStepRowA);
      const int off = offA32(r, paCol >> 3) + (paCol & 7);
      *reinterpret_cast<uint2*>(Kst + off) = make_uint2(
          ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y))),
          ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w))));
      *reinterpret_cast<uint2*>(Vst + off) = make_uint2(
          ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y))),
          ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w))));
    }
    if constexpr (DP > 32) {
#pragma unroll 2
      for (int k = 0; k < PB_ITERS; ++k) {
        const int r = pbR0 + k * PB_RSTEP;
        const float4 fk = *reinterpret_cast<const float4*>(kPtrB + (size_t)k * kStepRowB);
        const float4 fv = *reinterpret_cast<const float4*>(vPtrB + (size_t)k * vStepRowB);
        const int off = swizElem<DP>(r, pbCol, BK);
        *reinterpret_cast<uint2*>(Kst + off) = make_uint2(
            ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y))),
            ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w))));
        *reinterpret_cast<uint2*>(Vst + off) = make_uint2(
            ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y))),
            ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w))));
      }
    }
    if (maskRowIndep && tid < 32) {
      const bool mOk = maskBatch[(long long)(j0 + tid) * p.mK] != 0.f;
      const uint32_t bits = __ballot_sync(0xffffffffu, mOk);
      if (tid == 0) maskBitsS[st] = bits;
    }
  };

  auto stageKVTail = [&](int j0, int st, const float* kPtrA, const float* vPtrA,
                         const float* kPtrB, const float* vPtrB) {
    half* Kst = kvSmem + st * STAGE_HALF;
    half* Vst = Kst + KV_HALF;
#pragma unroll 2
    for (int k = 0; k < PA_ITERS; ++k) {
      const int r = paR0 + k * PA_RSTEP;
      const int j = j0 + r;
      uint2 pk = make_uint2(0u, 0u);
      uint2 pv = make_uint2(0u, 0u);
      if (j < Lk && paCol < D) {
        const float4 fk = *reinterpret_cast<const float4*>(kPtrA + (size_t)k * kStepRowA);
        const float4 fv = *reinterpret_cast<const float4*>(vPtrA + (size_t)k * vStepRowA);
        pk.x = ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y)));
        pk.y = ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w)));
        pv.x = ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y)));
        pv.y = ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w)));
      }
      const int off = offA32(r, paCol >> 3) + (paCol & 7);
      *reinterpret_cast<uint2*>(Kst + off) = pk;
      *reinterpret_cast<uint2*>(Vst + off) = pv;
    }
    if constexpr (DP > 32) {
#pragma unroll 2
      for (int k = 0; k < PB_ITERS; ++k) {
        const int r = pbR0 + k * PB_RSTEP;
        const int j = j0 + r;
        uint2 pk = make_uint2(0u, 0u);
        uint2 pv = make_uint2(0u, 0u);
        if (j < Lk && pbCol < D) {
          const float4 fk = *reinterpret_cast<const float4*>(kPtrB + (size_t)k * kStepRowB);
          const float4 fv = *reinterpret_cast<const float4*>(vPtrB + (size_t)k * vStepRowB);
          pk.x = ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y)));
          pk.y = ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w)));
          pv.x = ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y)));
          pv.y = ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w)));
        }
        const int off = swizElem<DP>(r, pbCol, BK);
        *reinterpret_cast<uint2*>(Kst + off) = pk;
        *reinterpret_cast<uint2*>(Vst + off) = pv;
      }
    }
    if (maskRowIndep && tid < 32) {
      const int mj = j0 + tid;
      const bool mOk = (mj < Lk) && (maskBatch[(long long)mj * p.mK] != 0.f);
      const uint32_t bits = __ballot_sync(0xffffffffu, mOk);
      if (tid == 0) maskBitsS[st] = bits;
    }
  };

  float o[ED8][4];
#pragma unroll
  for (int et = 0; et < ED8; ++et) {
    o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  const int numTiles = (Lk + BK - 1) / BK;
  if (numTiles > 0) {
    if (fullD && BK <= Lk) stageKVFull(0, 0, kbA, vbA, kbB, vbB);
    else stageKVTail(0, 0, kbA, vbA, kbB, vbB);
    __syncthreads();
  }

  const uint32_t smBase = sptr(kvSmem);
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;

  for (int tile = 0; tile < numTiles; ++tile) {
    const int cur = tile & 1;
    const int j0 = tile * BK;
    const bool fullTile = (j0 + BK <= Lk);
    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    const uint32_t mBits = maskRowIndep ? maskBitsS[cur] : 0xffffffffu;

    // 2) Q * K^T in exact FP32.
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < 4) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka[c][0], ka[c][1]);
        mma16816f32(s[nt], qa[1], ka[c][2], ka[c][3]);
      }
    } else if constexpr (DP == 48) {
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], kb0[0], kb0[1]);
        if (nt + 2 < 4) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt + 1], qa[0], ka1[0], ka1[1]);
        mma16816f32(s[nt + 1], qa[1], ka1[2], ka1[3]);
        mma16816f32(s[nt + 1], qa[2], kb0[2], kb0[3]);
        if (nt + 2 < 4) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    } else {  // DP == 64
      const uint32_t kBase1 = kBase + (uint32_t)(BK * 32 * 2);
      uint32_t ka0[4], ka1[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
        ldsm4(ka0, kBase + off);
        ldsm4(ka1, kBase1 + off);
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], ka1[0], ka1[1]);
        mma16816f32(s[nt], qa[3], ka1[2], ka1[3]);
      }
    }

    // 3) Hoisted branchless bias + mask application (zero per-element control flow on full tiles).
    if (fullTile) {
      if (hasBiasH) {
        const half* p0 = bH0;
        const half* p1 = bH1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = fmaf(__half2float(p0[0]), kLog2e, s[nt][0]);
          s[nt][1] = fmaf(__half2float(p0[bK]), kLog2e, s[nt][1]);
          s[nt][2] = fmaf(__half2float(p1[0]), kLog2e, s[nt][2]);
          s[nt][3] = fmaf(__half2float(p1[bK]), kLog2e, s[nt][3]);
          p0 += bK8;
          p1 += bK8;
        }
      } else if (hasBiasF) {
        const float* p0 = bF0;
        const float* p1 = bF1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = fmaf(p0[0], kLog2e, s[nt][0]);
          s[nt][1] = fmaf(p0[bK], kLog2e, s[nt][1]);
          s[nt][2] = fmaf(p1[0], kLog2e, s[nt][2]);
          s[nt][3] = fmaf(p1[bK], kLog2e, s[nt][3]);
          p0 += bK8;
          p1 += bK8;
        }
      }
      if (maskRowIndep) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int k0 = nt * 8 + tig * 2;
          const bool okA = ((mBits >> k0) & 1u) != 0u;
          const bool okB = ((mBits >> (k0 + 1)) & 1u) != 0u;
          s[nt][0] = okA ? s[nt][0] : -INFINITY;
          s[nt][1] = okB ? s[nt][1] : -INFINITY;
          s[nt][2] = okA ? s[nt][2] : -INFINITY;
          s[nt][3] = okB ? s[nt][3] : -INFINITY;
        }
      } else if (hasMask) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jA = j0 + nt * 8 + tig * 2;
          const int jB = jA + 1;
          s[nt][0] = (maskRow0[(long long)jA * p.mK] != 0.f) ? s[nt][0] : -INFINITY;
          s[nt][1] = (maskRow0[(long long)jB * p.mK] != 0.f) ? s[nt][1] : -INFINITY;
          s[nt][2] = (maskRow1[(long long)jA * p.mK] != 0.f) ? s[nt][2] : -INFINITY;
          s[nt][3] = (maskRow1[(long long)jB * p.mK] != 0.f) ? s[nt][3] : -INFINITY;
        }
      }
    } else {
      // Final partial tile (j0 + BK > Lk): bounds-checked loads.
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int k0 = nt * 8 + tig * 2;
        const int jA = j0 + k0;
        const int jB = jA + 1;
        const bool inA = jA < Lk;
        const bool inB = jB < Lk;
        bool okA0, okB0, okA1, okB1;
        if (maskRowIndep) {
          okA0 = okA1 = ((mBits >> k0) & 1u) != 0u;
          okB0 = okB1 = ((mBits >> (k0 + 1)) & 1u) != 0u;
        } else if (!hasMask) {
          okA0 = okA1 = inA;
          okB0 = okB1 = inB;
        } else {
          okA0 = inA && (maskRow0[(long long)jA * p.mK] != 0.f);
          okB0 = inB && (maskRow0[(long long)jB * p.mK] != 0.f);
          okA1 = inA && (maskRow1[(long long)jA * p.mK] != 0.f);
          okB1 = inB && (maskRow1[(long long)jB * p.mK] != 0.f);
        }
        const long long o0 = (long long)nt * bK8;
        const long long o1 = o0 + bK;
        if (hasBiasH) {
          s[nt][0] = okA0 ? fmaf(__half2float(bH0[o0]), kLog2e, s[nt][0]) : -INFINITY;
          s[nt][1] = okB0 ? fmaf(__half2float(bH0[o1]), kLog2e, s[nt][1]) : -INFINITY;
          s[nt][2] = okA1 ? fmaf(__half2float(bH1[o0]), kLog2e, s[nt][2]) : -INFINITY;
          s[nt][3] = okB1 ? fmaf(__half2float(bH1[o1]), kLog2e, s[nt][3]) : -INFINITY;
        } else if (hasBiasF) {
          s[nt][0] = okA0 ? fmaf(bF0[o0], kLog2e, s[nt][0]) : -INFINITY;
          s[nt][1] = okB0 ? fmaf(bF0[o1], kLog2e, s[nt][1]) : -INFINITY;
          s[nt][2] = okA1 ? fmaf(bF1[o0], kLog2e, s[nt][2]) : -INFINITY;
          s[nt][3] = okB1 ? fmaf(bF1[o1], kLog2e, s[nt][3]) : -INFINITY;
        } else {
          s[nt][0] = okA0 ? s[nt][0] : -INFINITY;
          s[nt][1] = okB0 ? s[nt][1] : -INFINITY;
          s[nt][2] = okA1 ? s[nt][2] : -INFINITY;
          s[nt][3] = okB1 ? s[nt][3] : -INFINITY;
        }
      }
    }

    if (hasBiasH) { bH0 += (long long)BK * bK; bH1 += (long long)BK * bK; }
    else if (hasBiasF) { bF0 += (long long)BK * bK; bF1 += (long long)BK * bK; }

    // 4) Exact FP32 online softmax with warp-uniform rescale skip & strict NaN/Inf propagation.
    float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
    mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
    mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float mNew0 = fmaxf(m0, mx0);
    const float mNew1 = fmaxf(m1, mx1);
    const bool r0 = (m0 != -INFINITY) && (mNew0 != m0);
    const bool r1 = (m1 != -INFINITY) && (mNew1 != m1);
    if (__any_sync(0xffffffffu, r0 || r1)) {
      const float alpha0 = r0 ? exp2f(m0 - mNew0) : 1.f;
      const float alpha1 = r1 ? exp2f(m1 - mNew1) : 1.f;
      l0 *= alpha0;
      l1 *= alpha1;
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        o[et][0] *= alpha0;
        o[et][1] *= alpha0;
        o[et][2] *= alpha1;
        o[et][3] *= alpha1;
      }
    }
    m0 = mNew0;
    m1 = mNew1;

    // Branchless all-masked-safe shift: if m == -INF, subtracting 0 keeps -INF -> exp2(-INF)=0
    // while preserving NaN - 0 = NaN -> exp2(NaN)=NaN.
    const float mSafe0 = (m0 == -INFINITY) ? 0.f : m0;
    const float mSafe1 = (m1 == -INFINITY) ? 0.f : m1;

    // 5) Overlapped V ldmatrix prefetch + FP32 exp2f + FP32 row sum + FP32 P*V HMMA.
    float pSum0 = 0.f, pSum1 = 0.f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4];
      ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));

      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      const float pA0 = exp2f(s[nA][0] - mSafe0);
      const float pA1 = exp2f(s[nA][1] - mSafe0);
      const float pA2 = exp2f(s[nA][2] - mSafe1);
      const float pA3 = exp2f(s[nA][3] - mSafe1);
      const float pB0 = exp2f(s[nB][0] - mSafe0);
      const float pB1 = exp2f(s[nB][1] - mSafe0);
      const float pB2 = exp2f(s[nB][2] - mSafe1);
      const float pB3 = exp2f(s[nB][3] - mSafe1);

      pSum0 += (pA0 + pA1) + (pB0 + pB1);
      pSum1 += (pA2 + pA3) + (pB2 + pB3);

      uint32_t pa[4];
      pa[0] = ofAsU32(__float22half2_rn(make_float2(pA0, pA1)));
      pa[1] = ofAsU32(__float22half2_rn(make_float2(pA2, pA3)));
      pa[2] = ofAsU32(__float22half2_rn(make_float2(pB0, pB1)));
      pa[3] = ofAsU32(__float22half2_rn(make_float2(pB2, pB3)));

      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);

      if constexpr (DP == 48) {
        uint32_t vb0[4];
        ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
      } else if constexpr (DP == 64) {
        const uint32_t vBase1 = vBase + (uint32_t)(BK * 32 * 2);
        uint32_t vb0[4], vb1[4];
        ldsm4t(vb0, vBase1 + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(vb1, vBase1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
        mma16816f32(o[6], pa, vb1[0], vb1[1]);
        mma16816f32(o[7], pa, vb1[2], vb1[3]);
      }
    }

    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 1);
    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 2);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 1);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 2);
    l0 += pSum0;
    l1 += pSum1;

    // 6) Stage next tile into the idle SMEM buffer (1 __syncthreads() per tile).
    if (tile + 1 < numTiles) {
      kbA += kStepTile;
      vbA += vStepTile;
      if constexpr (DP > 32) { kbB += kStepTile; vbB += vStepTile; }
      const int nextJ0 = j0 + BK;
      if (fullD && nextJ0 + BK <= Lk) stageKVFull(nextJ0, cur ^ 1, kbA, vbA, kbB, vbB);
      else stageKVTail(nextJ0, cur ^ 1, kbA, vbA, kbB, vbB);
      __syncthreads();
    }
  }

  // 7) Normalize & vectorized float2 epilogue (preserves NaN if l == NaN; outputs 0 if l == 0).
  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);

  if (qv0) {
    float* out0 = p.o + ((size_t)b * Lq + i0) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        *reinterpret_cast<float2*>(out0 + c) = make_float2(o[et][0] * inv0, o[et][1] * inv0);
      } else if (c < D) {
        out0[c] = o[et][0] * inv0;
      }
    }
  }
  if (qv1) {
    float* out1 = p.o + ((size_t)b * Lq + i1) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        *reinterpret_cast<float2*>(out1 + c) = make_float2(o[et][2] * inv1, o[et][3] * inv1);
      } else if (c < D) {
        out1[c] = o[et][2] * inv1;
      }
    }
  }
#else
  (void)p;
#endif  // __CUDA_ARCH__ >= 800
}

#if LF_OFOLD_FLASH80_V2
LF_OFOLD_FLASH80_INLINE bool readyV2();
#endif

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion >= 80 outside capture.
LF_OFOLD_FLASH80_INLINE bool ready() {
  static LF_TLS int state = -1;
  if (state >= 0) return state == 1;
  if (capturingNow()) return false;
  cudaFuncAttributes a{};
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80K<32, 4>);
  if (err != cudaSuccess) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  state = (a.ptxVersion >= 80) ? 1 : 0;
  if (LF_OFOLD_FLASH80_SMS && state) (void)gemm16Sms();  // cache before graph capture
#if LF_OFOLD_FLASH80_V2
  if (state == 1) (void)readyV2();
#endif
  return state == 1;
}

template <int DP>
LF_OFOLD_FLASH80_INLINE void launchDP(const ofo::AttnP& p) {
  int warps;
  if (p.Lq <= 16) {
    warps = 1;
  } else if (p.Lq <= 32) {
    warps = 2;
  } else {
    const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
    const size_t n2 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 31) / 32);
    // Scale down from the A100's blocks per SM. Keep its choice on
    // larger cards, where splitting a tile can double K/V reads.
    constexpr unsigned ref = 108;
    const unsigned sms = LF_OFOLD_FLASH80_SMS ? std::min(ref, (unsigned)gemm16Sms()) : ref;
    if (n4 >= (320ull * sms + ref - 1) / ref) warps = 4;
    else if (n2 >= (290ull * sms + ref - 1) / ref) warps = 2;
    else warps = 1;
  }
  if (warps == 4) {
    dim3 grid(p.H, (p.Lq + 63) / 64, p.B);
    ofoldFlash80K<DP, 4><<<grid, 128, 0, STREAM>>>(p);
  } else if (warps == 2) {
    dim3 grid(p.H, (p.Lq + 31) / 32, p.B);
    ofoldFlash80K<DP, 2><<<grid, 64, 0, STREAM>>>(p);
  } else {
    dim3 grid(p.H, (p.Lq + 15) / 16, p.B);
    ofoldFlash80K<DP, 1><<<grid, 32, 0, STREAM>>>(p);
  }
}

LF_OFOLD_FLASH80_INLINE bool tryLaunch(const ofo::AttnP& p) {
  if (p.D <= 0 || p.D > 64 || p.Lk <= 0 || p.Lq <= 0 || p.B <= 0 || p.H <= 0) return false;
  if (p.B > 65535 || p.H > 65535 || p.Lq > 65535 * 16) return false;
  if ((p.biasH || p.bias) && p.bP <= 0) return false;
  if (p.mask && p.mP <= 0) return false;
  // Require 16-byte alignment & D/stride multiple of 4 for coalesced float4 loads and float2 stores.
  if ((p.D & 3) != 0 || ((p.ldq | p.ldk | p.ldv | p.ldo) & 3) != 0) return false;
  if ((((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | (uintptr_t)p.o) & 15u) != 0) return false;
  if (!ready()) return false;
  if (p.D <= 32) launchDP<32>(p);
  else if (p.D <= 48) launchDP<48>(p);
  else launchDP<64>(p);
  return true;
}

#if LF_OFOLD_FLASH80_V2

// ============================================================================
// Move-37 V2 (-DLF_OFOLD_FLASH80_V2=1) & HACC (-DLF_OFOLD_FLASH80_HACC=1):
//   - Native FP16 Q/K/V/G/O interface (2x lower HBM traffic, zero F2FP in K loop)
//   - Pre-transposed unit-stride (* kLog2e) biasH [bP, H, Lq, LkPad] (100% coalesced half2)
//   - Multi-stage cp.async.cg.shared.global overlap (BK=64/32, STAGES=3/2, 0 B spills)
//   - Bias prefetch before Q*K^T to hide L2 latency behind HMMA
//   - V2 Exact: HMMA.16816.F32 QK^T & PV + 50/50 ex2.approx.f16x2 & 1-ULP ex2Poly3H2
//   - HACC: Pure 16-bit HMMA.16816.F16 QK^T & PV + 2-op zero-SFU Schraudolph exp2 +
//           lazy hRise=2.0 rescale + simultaneous MT=2 K/V reuse + strict NaN/Inf epilogue
//   - Fused sigmoid(gH) * o -> half* oH epilogue (kills mulSigVec4K/mulSigToHalf/toHalf)
// ============================================================================
// (AttnP16 is defined at the top of namespace ofoldFlash80 so LF_AF3_MAIN_TU and ofold_flash80_tu.cu share it.)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ __half2 v2AsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t v2AsU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ float v2SigmF(float x) {
#if LF_OFOLD_FLASH80_V3
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
  return fmaf(t, 0.5f, 0.5f);
#else
  return 1.f / (1.f + __expf(-x));
#endif
}

__device__ __forceinline__ void v2Mma16816f16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void v2CpAsync16Full(uint32_t smemAddr, const void* gmemPtr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smemAddr), "l"(gmemPtr) : "memory");
}
__device__ __forceinline__ void v2CpAsync16Pred(uint32_t smemAddr, const void* gmemPtr, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smemAddr), "l"(gmemPtr), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void v2CpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void v2CpAsyncWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint32_t v2Ex2HwH2(uint32_t d) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(d));
  return r;
}

// Exhaustively verified <= 1-ULP (96.2% 0-ULP vs FP64) HFMA2 minimax exp2(d) on [-14, 0], NaN-safe, -INF -> +0.0h.
__device__ __forceinline__ uint32_t v2Ex2Poly3H2(uint32_t d) {
  const __half2 u = __hmax2_nan(v2AsH2(d), v2AsH2(0xCB80CB80u));
  const __half2 magic = v2AsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(v2AsH2(0x2B272B27u), f, v2AsH2(0x33C133C1u));
  p = __hfma2(p, f, v2AsH2(0x398C398Cu));
  p = __hfma2(p, f, v2AsH2(0x3C003C00u));
  const uint32_t exp2n = (v2AsU32(t) & 0x001F001Fu) << 10;
  return v2AsU32(__hmul2(p, v2AsH2(exp2n)));
}

// 2-op zero-SFU Schraudolph exp2(d) * ~0.269 (scaled for overflow-free FP16 P*V up to Lk=2000+, -INF -> +0.0h).
__device__ __forceinline__ uint32_t v2Ex2Fast0344(uint32_t d) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(d), "r"(0x00400040u), "r"(0x03440344u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(r) : "r"(r));
  return r;
}

#if LF_OFOLD_FLASH80_W6
// Within one half step of rounded exp2(d) for finite half d <= +6.
// The online kernels allow a rise of 4. Local attention subtracts the row max.
// -Inf maps to zero. __hmax2_nan propagates NaNs.
__device__ __forceinline__ uint32_t w6Ex2Deg3(uint32_t d) {
  const __half2 u = __hmax2_nan(v2AsH2(d), v2AsH2(0xCE00CE00u)); // clamp at -24
  const __half2 magic = v2AsH2(0x64186418u);                     // 1024 + 24
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(v2AsH2(0x070B070Bu), f, v2AsH2(0x0FC10FC1u));
  p = __hfma2(p, f, v2AsH2(0x158C158Cu));
  p = __hfma2(p, f, v2AsH2(0x18001800u));                        // 2^-9 * 2^f
  const uint32_t exp2n = (v2AsU32(t) & 0x001F001Fu) << 10;       // 2^(n + 9), zero for n = -24
  return v2AsU32(__hmul2(p, v2AsH2(exp2n)));                     // 2^(n + f)
}

// Fused HMMA.16816.F16 pair + overlapped ALU HADD2 row-sum accumulation.
__device__ __forceinline__ void w6MmaPairAccLsum(
    uint32_t* o2, uint32_t* o3, __half2& ls0, __half2& ls1,
    const uint32_t* pa, uint32_t vb0, uint32_t vb1, uint32_t vb2, uint32_t vb3) {
  uint32_t l0 = v2AsU32(ls0), l1 = v2AsU32(ls1);
  asm volatile(
      "{\n\t"
      ".reg .b32 t0, t1;\n\t"
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%6,%7,%8,%9}, {%10,%11}, {%0,%1};\n\t"
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3}, {%6,%7,%8,%9}, {%12,%13}, {%2,%3};\n\t"
      "add.f16x2 t0, %6, %8;\n\t"
      "add.f16x2 t1, %7, %9;\n\t"
      "add.f16x2 %4, %4, t0;\n\t"
      "add.f16x2 %5, %5, t1;\n\t"
      "}"
      : "+r"(o2[0]), "+r"(o2[1]), "+r"(o3[0]), "+r"(o3[1]),
        "+r"(l0), "+r"(l1)
      : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
        "r"(vb0), "r"(vb1), "r"(vb2), "r"(vb3));
  ls0 = v2AsH2(l0);
  ls1 = v2AsH2(l1);
}

// Conflict-free Rule-1 non-finite check over a 64 x DP SMEM V tile (executed ONLY on skipped tiles).
template <int DP>
__device__ __forceinline__ bool w6VTileNonFinite(uint32_t vBase, int lane) {
  constexpr int N_CHUNKS = (64 * DP * 2) / 512;  // 8 for D=32 (4096 B), 12 for D=48 (6144 B)
  __half2 acc = v2AsH2(0u);
#pragma unroll
  for (int s = 0; s < N_CHUNKS; ++s) {
    uint32_t a0, a1, a2, a3;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(vBase + (uint32_t)(s * 512 + lane * 16)));
    const __half2 m0 = __hmax2_nan(__habs2(v2AsH2(a0)), __habs2(v2AsH2(a1)));
    const __half2 m1 = __hmax2_nan(__habs2(v2AsH2(a2)), __habs2(v2AsH2(a3)));
    acc = __hmax2_nan(acc, __hmax2_nan(m0, m1));
  }
  const uint32_t mx = v2AsU32(acc);
  const bool bad = ((mx & 0x7FFFu) >= 0x7C00u) || (((mx >> 16) & 0x7FFFu) >= 0x7C00u);
  return __any_sync(0xffffffffu, bad);
}

// XOR-swizzled offset (in half elements) for 64-col shared bias tile (zero bank conflicts).
__device__ __forceinline__ int w6OffB64(int row, int c8) {
  return row * 64 + ((c8 ^ (row & 7)) << 3);
}
#endif  // LF_OFOLD_FLASH80_W6

template <int DP>
__device__ __forceinline__ int v2SwizElem8(int row, int c8, int nrows) {
  if constexpr (DP == 32) {
    return offA32(row, c8);
  } else if constexpr (DP == 48) {
    if (c8 < 4) return offA32(row, c8);
    return nrows * 32 + offB16(row, c8 - 4);
  } else {
    if (c8 < 4) return offA32(row, c8);
    return nrows * 32 + offA32(row, c8 - 4);
  }
}

template <int DP, int BK, int NT, bool FULL>
__device__ __forceinline__ void v2StageKV16(
    uint32_t kStageBase, uint32_t vStageBase,
    const half* __restrict__ kBaseG, const half* __restrict__ vBaseG,
    long long ldk, long long ldv, int j0, int Lk, int tid) {
  constexpr int PA_CHUNKS = BK * 4;
  constexpr int PA_ITERS = PA_CHUNKS / NT;
  constexpr int PA_RSTEP = NT >> 2;
  const int paR0 = tid >> 2;
  const int paC8 = tid & 3;
#pragma unroll
  for (int it = 0; it < PA_ITERS; ++it) {
    const int r = paR0 + it * PA_RSTEP;
    const uint32_t offB = (uint32_t)(offA32(r, paC8) * 2);
    const half* kg = kBaseG + (size_t)r * ldk + paC8 * 8;
    const half* vg = vBaseG + (size_t)r * ldv + paC8 * 8;
    if constexpr (FULL) {
      v2CpAsync16Full(kStageBase + offB, kg);
      v2CpAsync16Full(vStageBase + offB, vg);
    } else {
      const bool ok = (j0 + r) < Lk;
      v2CpAsync16Pred(kStageBase + offB, kg, ok);
      v2CpAsync16Pred(vStageBase + offB, vg, ok);
    }
  }
  if constexpr (DP == 48) {
    constexpr int PB_CHUNKS = BK * 2;
    constexpr int PB_ITERS = PB_CHUNKS / NT;
    constexpr int PB_RSTEP = NT >> 1;
    const int pbR0 = tid >> 1;
    const int pbC8 = tid & 1;
    const uint32_t planeOff = (uint32_t)(BK * 32 * 2);
#pragma unroll
    for (int it = 0; it < PB_ITERS; ++it) {
      const int r = pbR0 + it * PB_RSTEP;
      const uint32_t offB = planeOff + (uint32_t)(offB16(r, pbC8) * 2);
      const half* kg = kBaseG + (size_t)r * ldk + (32 + pbC8 * 8);
      const half* vg = vBaseG + (size_t)r * ldv + (32 + pbC8 * 8);
      if constexpr (FULL) {
        v2CpAsync16Full(kStageBase + offB, kg);
        v2CpAsync16Full(vStageBase + offB, vg);
      } else {
        const bool ok = (j0 + r) < Lk;
        v2CpAsync16Pred(kStageBase + offB, kg, ok);
        v2CpAsync16Pred(vStageBase + offB, vg, ok);
      }
    }
  } else if constexpr (DP == 64) {
    const uint32_t planeOff = (uint32_t)(BK * 32 * 2);
#pragma unroll
    for (int it = 0; it < PA_ITERS; ++it) {
      const int r = paR0 + it * PA_RSTEP;
      const uint32_t offB = planeOff + (uint32_t)(offA32(r, paC8) * 2);
      const half* kg = kBaseG + (size_t)r * ldk + (32 + paC8 * 8);
      const half* vg = vBaseG + (size_t)r * ldv + (32 + paC8 * 8);
      if constexpr (FULL) {
        v2CpAsync16Full(kStageBase + offB, kg);
        v2CpAsync16Full(vStageBase + offB, vg);
      } else {
        const bool ok = (j0 + r) < Lk;
        v2CpAsync16Pred(kStageBase + offB, kg, ok);
        v2CpAsync16Pred(vStageBase + offB, vg, ok);
      }
    }
  }
}

template <int BK, bool HAS_MASK>
__device__ __forceinline__ void v2StageMaskBits(
    uint32_t* maskS, const float* __restrict__ maskBatch, int j0, int Lk, int tid, int NT) {
  if constexpr (HAS_MASK) {
    if constexpr (BK == 64) {
      if (tid < 64) {
        const int mj = j0 + tid;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((tid & 31) == 0) maskS[tid >> 5] = bits;
      }
      if (NT == 32) {
        const int mj2 = j0 + 32 + tid;
        const bool ok2 = (mj2 < Lk) && (maskBatch[mj2] != 0.f);
        const uint32_t bits2 = __ballot_sync(0xffffffffu, ok2);
        if (tid == 0) maskS[1] = bits2;
      }
    } else {
      if (tid < 32) {
        const int mj = j0 + tid;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if (tid == 0) maskS[0] = bits;
      }
    }
  }
}

#if LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_W6
template <int BQ>
__device__ __forceinline__ void v4DecodeBHQ(int lin, int B, int Lq, int& b, int& q0) {
  constexpr int BG = 16;
  const int nqBlk = (Lq + BQ - 1) / BQ;
  const int stripSz = BG * nqBlk;
  const int strip = lin / stripSz;
  const int rem = lin - strip * stripSz;
  const int b0 = strip * BG;
  const int curBG = (B - b0 < BG) ? (B - b0) : BG;
  const int qbIdx = rem / curBG;
  b = b0 + (rem - qbIdx * curBG);
  q0 = qbIdx * BQ;
}
#endif

#endif  // __CUDA_ARCH__ >= 800

// Coalesced tiled transpose + * kLog2e + zero-pad:
//   src [B, Lq, Lk, H] (half or float) -> dst [B, H, Lq, LkPad] (half)
// Explicit TSrc types (half, float) for CUDA 12.8 cudafe++ compatibility.
template <class TSrc, int H_FIXED>
__global__ void __launch_bounds__(256)
biasTransposeScaleK(half* __restrict__ dst, const TSrc* __restrict__ src,
                    int Lq, int Lk, int H, int LkPad) {
  __shared__ half sm[32][33];
  const int tid = (int)threadIdx.x;
  const int j0 = (int)blockIdx.x * 32;
  const int i  = (int)blockIdx.y;
  const int b  = (int)blockIdx.z;
  const int hDim = (H_FIXED > 0) ? H_FIXED : H;
  const int nRead = (Lk - j0 > 32) ? 32 : ((Lk > j0) ? (Lk - j0) : 0);
  const int totalIn = nRead * hDim;
  const TSrc* __restrict__ srcRow = src + (((size_t)b * Lq + i) * Lk + j0) * hDim;
  for (int idx = tid; idx < totalIn; idx += 256) {
    int dj, hh;
    if constexpr (H_FIXED == 4)       { dj = idx >> 2; hh = idx & 3; }
    else if constexpr (H_FIXED == 8)  { dj = idx >> 3; hh = idx & 7; }
    else if constexpr (H_FIXED == 16) { dj = idx >> 4; hh = idx & 15; }
    else                              { dj = idx / hDim; hh = idx - dj * hDim; }
    float v;
    if constexpr (std::is_same_v<TSrc, half>) v = __half2float(srcRow[idx]);
    else v = srcRow[idx];
    sm[dj][hh] = __float2half_rn(v * 1.4426950408889634f);
  }
  __syncthreads();
  const int tx = tid & 31;
  const int ty = tid >> 5;
  const int jOut = j0 + tx;
  if (jOut < LkPad) {
    const bool valid = (jOut < Lk);
    const size_t headStride = (size_t)Lq * (size_t)LkPad;
    half* __restrict__ dstBase = dst + ((size_t)b * hDim * headStride) + (size_t)i * LkPad + jOut;
    for (int hh = ty; hh < hDim; hh += 8) {
      dstBase[(size_t)hh * headStride] = valid ? sm[tx][hh] : __float2half_rn(0.f);
    }
  }
}

template <class TSrc>
LF_OFOLD_FLASH80_INLINE void biasTransposeScale(half* dst, const TSrc* src, int B, int Lq, int Lk, int H, int LkPad) {
  if (!B || !Lq || !Lk || !H) return;
  dim3 grid((LkPad + 31) / 32, Lq, B);
  if constexpr (std::is_same_v<TSrc, half>) {
    if (H == 4)       biasTransposeScaleK<half, 4><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else if (H == 8)  biasTransposeScaleK<half, 8><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else if (H == 16) biasTransposeScaleK<half, 16><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else              biasTransposeScaleK<half, 0><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
  } else {
    if (H == 4)       biasTransposeScaleK<float, 4><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else if (H == 8)  biasTransposeScaleK<float, 8><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else if (H == 16) biasTransposeScaleK<float, 16><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
    else              biasTransposeScaleK<float, 0><<<grid, 256, 0, STREAM>>>(dst, src, Lq, Lk, H, LkPad);
  }
}

// V2 Exact-Grade FlashAttention Kernel (explicit ofoldFlash80::AttnP16 for CUDA 12.8).
template <int DP, int WARPS, int BK, int STAGES, bool HAS_MASK, bool PREF_BIAS, int MIN_BLKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
ofoldFlash80V2K(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = WARPS * 32;
  constexpr int BQ = WARPS * 16;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int NT8 = BK / 8;
  constexpr int NK16 = BK / 16;
  constexpr int KV_HALF = BK * DP;
  constexpr int STAGE_HALF = 2 * KV_HALF;
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  static_assert(BQ * DP <= STAGES * STAGE_HALF, "Q prologue fits in KV SMEM");

  __shared__ __align__(16) half kvSmem[STAGES * STAGE_HALF];
  __shared__ uint32_t maskBitsS[STAGES][2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

#if LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_W6  // match launch16Masked::makeGrid on the D=64 fallback too
  int b, q0;
  v4DecodeBHQ<BQ>((int)blockIdx.x, p.B, p.Lq, b, q0);
  const int h = (int)blockIdx.y;
#else
  const int q0 = (int)blockIdx.x * BQ;
  const int h  = (int)blockIdx.y;
  const int b  = (int)blockIdx.z;
#endif

  const int D  = p.D;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const float scaleLog2e = rsqrtf((float)D) * kLog2e;

  // 1) Coalesced half Q prologue (with optional qBias) -> XOR-swizzled SMEM -> ldmatrix.
  const half* qb = p.q + (size_t)b * Lq * p.ldq + (size_t)h * D;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
  constexpr int Q_CHUNKS8 = BQ * (DP / 8);
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS8; idx += NT) {
    const int r = idx / (DP / 8);
    const int c8 = idx % (DP / 8);
    const int col = c8 * 8;
    const int qi = q0 + r;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (qi < Lq && col < D) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(kvSmem + v2SwizElem8<DP>(r, c8, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[KD16][4];
  const uint32_t smBase = sptr(kvSmem);
  {
    const int qr = warp * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[0], smBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[1], smBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[2], smBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    } else if constexpr (DP == 64) {
      ldsm4(qa[2], smBase + (uint32_t)((BQ * 32 + offA32(qr, c8hi)) * 2));
      ldsm4(qa[3], smBase + (uint32_t)((BQ * 32 + offA32(qr, 2 + c8hi)) * 2));
    }
  }
  // K/V staging reuses the Q tile. Order the last cross-lane ldmatrix
  // reads before any lane starts writing the same shared addresses.
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  const int i0 = q0 + warp * 16 + g;
  const int i1 = i0 + 8;
  const int i0c = (i0 < Lq) ? i0 : (Lq - 1);
  const int i1c = (i1 < Lq) ? i1 : (Lq - 1);
  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bRow0 = p.biasH + boHead + (long long)i0c * p.bQ + tig * 2;
  const half* bRow1 = p.biasH + boHead + (long long)i1c * p.bQ + tig * 2;

  const float* maskBatch = HAS_MASK ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const half* kb = p.k + (size_t)b * Lk * p.ldk + (size_t)h * D;
  const half* vb = p.v + (size_t)b * Lk * p.ldv + (size_t)h * D;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  // Prime multi-stage cp.async pipeline (2 tiles in flight before loop).
  const int numTiles = (Lk + BK - 1) / BK;
  const int primeTiles = (numTiles < 2) ? numTiles : 2;
  for (int t = 0; t < primeTiles; ++t) {
    const uint32_t kSt = smBase + (uint32_t)(t * STAGE_HALF * 2);
    const uint32_t vSt = kSt + (uint32_t)(KV_HALF * 2);
    const int j0 = t * BK;
    if (j0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(kSt, vSt, kb + (size_t)j0 * ldk, vb + (size_t)j0 * ldv, ldk, ldv, j0, Lk, tid);
    else v2StageKV16<DP, BK, NT, false>(kSt, vSt, kb + (size_t)j0 * ldk, vb + (size_t)j0 * ldv, ldk, ldv, j0, Lk, tid);
    v2StageMaskBits<BK, HAS_MASK>(maskBitsS[t], maskBatch, j0, Lk, tid, NT);
    v2CpAsyncCommit();
  }
  if (primeTiles >= 2) v2CpAsyncWait<1>();
  else if (primeTiles == 1) v2CpAsyncWait<0>();
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  float o[ED8][4];
#pragma unroll
  for (int et = 0; et < ED8; ++et) {
    o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  int cur = 0;

  for (int tile = 0; tile < numTiles; ++tile) {
    const int j0 = tile * BK;
    const bool fullTile = (j0 + BK <= Lk);

    if constexpr (STAGES == 3) {
      const int preTile = tile + 2;
      if (preTile < numTiles) {
        const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
        const int pj0 = preTile * BK;
        const uint32_t pkSt = smBase + (uint32_t)(freeSt * STAGE_HALF * 2);
        const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
        if (pj0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
        else v2StageKV16<DP, BK, NT, false>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
        v2StageMaskBits<BK, HAS_MASK>(maskBitsS[freeSt], maskBatch, pj0, Lk, tid, NT);
        v2CpAsyncCommit();
      }
    }

    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    const uint32_t mLo = HAS_MASK ? maskBitsS[cur][0] : 0xffffffffu;
    const uint32_t mHi = (HAS_MASK && BK == 64) ? maskBitsS[cur][1] : 0xffffffffu;

    // Optional bias prefetch BEFORE Q*K^T so L2 fetch overlaps HMMA completely.
    uint32_t bh0[PREF_BIAS ? NT8 : 1], bh1[PREF_BIAS ? NT8 : 1];
    if constexpr (PREF_BIAS) {
      if (fullTile) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
#if LF_OFOLD_FLASH80_V4
          bh0[nt] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
          bh1[nt] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
#else
          bh0[nt] = *reinterpret_cast<const uint32_t*>(bRow0 + nt * 8);
          bh1[nt] = *reinterpret_cast<const uint32_t*>(bRow1 + nt * 8);
#endif
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const int jA = j0 + nt * 8 + tig * 2;
          if (jA < Lk) {
#if LF_OFOLD_FLASH80_V4
            bh0[nt] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
            bh1[nt] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
#else
            bh0[nt] = *reinterpret_cast<const uint32_t*>(bRow0 + nt * 8);
            bh1[nt] = *reinterpret_cast<const uint32_t*>(bRow1 + nt * 8);
#endif
          } else {
            bh0[nt] = 0u; bh1[nt] = 0u;
          }
        }
      }
    }

    // 2) Q * K^T in exact FP32.
    float s[NT8][4];
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt) {
      s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka[c][0], ka[c][1]);
        mma16816f32(s[nt], qa[1], ka[c][2], ka[c][3]);
      }
    } else if constexpr (DP == 48) {
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], kb0[0], kb0[1]);
        if (nt + 2 < NT8) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt + 1], qa[0], ka1[0], ka1[1]);
        mma16816f32(s[nt + 1], qa[1], ka1[2], ka1[3]);
        mma16816f32(s[nt + 1], qa[2], kb0[2], kb0[3]);
        if (nt + 2 < NT8) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    } else {
      const uint32_t kBase1 = kBase + (uint32_t)(BK * 32 * 2);
      uint32_t ka0[4], ka1[4];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
        ldsm4(ka0, kBase + off);
        ldsm4(ka1, kBase1 + off);
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], ka1[0], ka1[1]);
        mma16816f32(s[nt], qa[3], ka1[2], ka1[3]);
      }
    }

    // 3) Coalesced unit-stride pre-scaled half2 bias + mask.
    if (fullTile) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        float2 b0, b1;
        if constexpr (PREF_BIAS) {
          b0 = __half22float2(v2AsH2(bh0[nt]));
          b1 = __half22float2(v2AsH2(bh1[nt]));
        } else {
#if LF_OFOLD_FLASH80_V4
          b0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow0 + nt * 8)));
          b1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow1 + nt * 8)));
#else
          b0 = __half22float2(*reinterpret_cast<const __half2*>(bRow0 + nt * 8));
          b1 = __half22float2(*reinterpret_cast<const __half2*>(bRow1 + nt * 8));
#endif
        }
        s[nt][0] += b0.x; s[nt][1] += b0.y;
        s[nt][2] += b1.x; s[nt][3] += b1.y;
        if constexpr (HAS_MASK) {
          const uint32_t mb = (nt < 4) ? mLo : mHi;
          const int bit = (nt & 3) * 8 + tig * 2;
          const bool okA = ((mb >> bit) & 1u) != 0u;
          const bool okB = ((mb >> (bit + 1)) & 1u) != 0u;
          s[nt][0] = okA ? s[nt][0] : -INFINITY;
          s[nt][1] = okB ? s[nt][1] : -INFINITY;
          s[nt][2] = okA ? s[nt][2] : -INFINITY;
          s[nt][3] = okB ? s[nt][3] : -INFINITY;
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        bool okA, okB;
        if constexpr (HAS_MASK) {
          const uint32_t mb = (nt < 4) ? mLo : mHi;
          const int bit = (nt & 3) * 8 + tig * 2;
          okA = ((mb >> bit) & 1u) != 0u;
          okB = ((mb >> (bit + 1)) & 1u) != 0u;
        } else {
          okA = jA < Lk;
          okB = (jA + 1) < Lk;
        }
        if constexpr (PREF_BIAS) {
          const float2 b0 = __half22float2(v2AsH2(bh0[nt]));
          const float2 b1 = __half22float2(v2AsH2(bh1[nt]));
          s[nt][0] = okA ? (s[nt][0] + b0.x) : -INFINITY;
          s[nt][1] = okB ? (s[nt][1] + b0.y) : -INFINITY;
          s[nt][2] = okA ? (s[nt][2] + b1.x) : -INFINITY;
          s[nt][3] = okB ? (s[nt][3] + b1.y) : -INFINITY;
        } else if (okA || okB) {
          const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(bRow0 + nt * 8));
          const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(bRow1 + nt * 8));
          s[nt][0] = okA ? (s[nt][0] + b0.x) : -INFINITY;
          s[nt][1] = okB ? (s[nt][1] + b0.y) : -INFINITY;
          s[nt][2] = okA ? (s[nt][2] + b1.x) : -INFINITY;
          s[nt][3] = okB ? (s[nt][3] + b1.y) : -INFINITY;
        } else {
          s[nt][0] = -INFINITY; s[nt][1] = -INFINITY;
          s[nt][2] = -INFINITY; s[nt][3] = -INFINITY;
        }
      }
    }
    bRow0 += BK;
    bRow1 += BK;

    // 4) Exact FP32 online softmax max + rescale.
    float mx0 = fmaxf(s[0][0], s[0][1]);
    float mx1 = fmaxf(s[0][2], s[0][3]);
#pragma unroll
    for (int nt = 1; nt < NT8; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float mNew0 = fmaxf(m0, mx0);
    const float mNew1 = fmaxf(m1, mx1);
    const bool r0 = (m0 != -INFINITY) && (mNew0 != m0);
    const bool r1 = (m1 != -INFINITY) && (mNew1 != m1);
    if (__any_sync(0xffffffffu, r0 || r1)) {
      const float alpha0 = r0 ? exp2f(m0 - mNew0) : 1.f;
      const float alpha1 = r1 ? exp2f(m1 - mNew1) : 1.f;
      l0 *= alpha0;
      l1 *= alpha1;
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        o[et][0] *= alpha0; o[et][1] *= alpha0;
        o[et][2] *= alpha1; o[et][3] *= alpha1;
      }
    }
    m0 = mNew0;
    m1 = mNew1;
    const float mSafe0 = (m0 == -INFINITY) ? 0.f : m0;
    const float mSafe1 = (m1 == -INFINITY) ? 0.f : m1;

    // 5) 50/50 ex2.approx.f16x2 (SFU) + 1-ULP ex2Poly3H2 (HFMA2) + FP32 P*V HMMA.
    __half2 pSumH0 = __float2half2_rn(0.f);
    __half2 pSumH1 = __float2half2_rn(0.f);
#pragma unroll
    for (int t = 0; t < NK16; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4];
      ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));

      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      uint32_t pa[4];
      const uint32_t d0 = v2AsU32(__float22half2_rn(make_float2(s[nA][0] - mSafe0, s[nA][1] - mSafe0)));
      const uint32_t d1 = v2AsU32(__float22half2_rn(make_float2(s[nA][2] - mSafe1, s[nA][3] - mSafe1)));
      const uint32_t d2 = v2AsU32(__float22half2_rn(make_float2(s[nB][0] - mSafe0, s[nB][1] - mSafe0)));
      const uint32_t d3 = v2AsU32(__float22half2_rn(make_float2(s[nB][2] - mSafe1, s[nB][3] - mSafe1)));
      pa[0] = v2Ex2HwH2(d0);
      pa[1] = v2Ex2HwH2(d1);
      pa[2] = v2Ex2Poly3H2(d2);
      pa[3] = v2Ex2Poly3H2(d3);

      pSumH0 = __hadd2(pSumH0, __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
      pSumH1 = __hadd2(pSumH1, __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));

      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);

      if constexpr (DP == 48) {
        uint32_t vb0[4];
        ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
      } else if constexpr (DP == 64) {
        const uint32_t vBase1 = vBase + (uint32_t)(BK * 32 * 2);
        uint32_t vb0[4], vb1[4];
        ldsm4t(vb0, vBase1 + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(vb1, vBase1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
        mma16816f32(o[6], pa, vb1[0], vb1[1]);
        mma16816f32(o[7], pa, vb1[2], vb1[3]);
      }
    }

    const float2 ps0f = __half22float2(pSumH0);
    const float2 ps1f = __half22float2(pSumH1);
    float pSum0 = ps0f.x + ps0f.y;
    float pSum1 = ps1f.x + ps1f.y;
    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 1);
    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 2);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 1);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 2);
    l0 += pSum0;
    l1 += pSum1;

    if (tile + 1 < numTiles) {
      if constexpr (STAGES == 2) {
        if (tile + 2 < numTiles) {
          if constexpr (WARPS > 1) __syncthreads();
          else __syncwarp();
          const int pj0 = (tile + 2) * BK;
          const uint32_t pkSt = smBase + (uint32_t)(cur * STAGE_HALF * 2);
          const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
          if (pj0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
          else v2StageKV16<DP, BK, NT, false>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
          v2StageMaskBits<BK, HAS_MASK>(maskBitsS[cur], maskBatch, pj0, Lk, tid, NT);
          v2CpAsyncCommit();
          v2CpAsyncWait<1>();
        } else {
          v2CpAsyncWait<0>();
        }
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur ^= 1;
      } else {
        if (tile + 2 < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur = (cur + 1 == 3) ? 0 : (cur + 1);
      }
    }
  }

  // 6) Epilogue: normalize + optional fused sigmoid(gH) -> half2 (or float2) store.
  const bool hasG = (p.g != nullptr);
  const bool outHalf = (p.oH != nullptr);
  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);

  if (i0 < Lq) {
    const half* g0 = hasG ? (p.g + ((size_t)b * Lq + i0) * p.ldg + (size_t)h * D) : nullptr;
    half* oh0  = outHalf ? (p.oH + ((size_t)b * Lq + i0) * p.ldo + (size_t)h * D) : nullptr;
    float* of0 = outHalf ? nullptr : (p.oF + ((size_t)b * Lq + i0) * p.ldo + (size_t)h * D);
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        float v0 = o[et][0] * inv0;
        float v1 = o[et][1] * inv0;
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
      }
    }
  }
  if (i1 < Lq) {
    const half* g1 = hasG ? (p.g + ((size_t)b * Lq + i1) * p.ldg + (size_t)h * D) : nullptr;
    half* oh1  = outHalf ? (p.oH + ((size_t)b * Lq + i1) * p.ldo + (size_t)h * D) : nullptr;
    float* of1 = outHalf ? nullptr : (p.oF + ((size_t)b * Lq + i1) * p.ldo + (size_t)h * D);
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        float v0 = o[et][2] * inv1;
        float v1 = o[et][3] * inv1;
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
      }
    }
  }
#else
  (void)p;
#endif  // __CUDA_ARCH__ >= 800
}

#if LF_OFOLD_FLASH80_HACC
// Pure 16-bit HMMA.16816.F16 QK^T & PV + 2-op zero-SFU Schraudolph exp2 + lazy hRise=2.0 rescale +
// simultaneous MT K/V reuse + strict NaN/Inf epilogue propagation (explicit ofoldFlash80::AttnP16).
template <int DP, int WARPS, int MT, int BK, int STAGES, bool HAS_MASK, int MIN_BLKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
ofoldFlash80HaccK(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = WARPS * 32;
  constexpr int BQ = WARPS * MT * 16;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int NT8 = BK / 8;
  constexpr int NK16 = BK / 16;
  constexpr int KV_HALF = BK * DP;
  constexpr int STAGE_HALF = 2 * KV_HALF;
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  static_assert(BQ * DP <= STAGES * STAGE_HALF, "Q prologue fits in KV SMEM");

  __shared__ __align__(16) half kvSmem[STAGES * STAGE_HALF];
  __shared__ uint32_t maskBitsS[STAGES][2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

#if LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_W6  // match launch16Masked::makeGrid on the D=64 fallback too
  int b, q0;
  v4DecodeBHQ<BQ>((int)blockIdx.x, p.B, p.Lq, b, q0);
  const int h = (int)blockIdx.y;
#else
  const int q0 = (int)blockIdx.x * BQ;
  const int h  = (int)blockIdx.y;
  const int b  = (int)blockIdx.z;
#endif

  const int D  = p.D;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const float scaleLog2e = rsqrtf((float)D) * kLog2e;

  const half* qb = p.q + (size_t)b * Lq * p.ldq + (size_t)h * D;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
  constexpr int Q_CHUNKS8 = BQ * (DP / 8);
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS8; idx += NT) {
    const int r = idx / (DP / 8);
    const int c8 = idx % (DP / 8);
    const int col = c8 * 8;
    const int qi = q0 + r;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (qi < Lq && col < D) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(kvSmem + v2SwizElem8<DP>(r, c8, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[MT][KD16][4];
  const uint32_t smBase = sptr(kvSmem);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int qr = (warp * MT + mt) * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[mt][0], smBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[mt][1], smBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[mt][2], smBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    } else if constexpr (DP == 64) {
      ldsm4(qa[mt][2], smBase + (uint32_t)((BQ * 32 + offA32(qr, c8hi)) * 2));
      ldsm4(qa[mt][3], smBase + (uint32_t)((BQ * 32 + offA32(qr, 2 + c8hi)) * 2));
    }
  }
  // K/V staging reuses the Q tile. Order the last cross-lane ldmatrix
  // reads before any lane starts writing the same shared addresses.
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bBase = p.biasH + boHead + tig * 2;
  const long long bQ = p.bQ;
#if LF_OFOLD_FLASH80_V3
  const half* bRow0[MT];
  const half* bRow1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int bi0 = q0 + (warp * MT + mt) * 16 + g;
    const int bi1 = bi0 + 8;
    const int bi0c = (bi0 < Lq) ? bi0 : (Lq - 1);
    const int bi1c = (bi1 < Lq) ? bi1 : (Lq - 1);
    bRow0[mt] = bBase + (long long)bi0c * bQ;
    bRow1[mt] = bBase + (long long)bi1c * bQ;
  }
#endif

  const float* maskBatch = HAS_MASK ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const half* kb = p.k + (size_t)b * Lk * p.ldk + (size_t)h * D;
  const half* vb = p.v + (size_t)b * Lk * p.ldv + (size_t)h * D;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  const int numTiles = (Lk + BK - 1) / BK;
  const int primeTiles = (numTiles < 2) ? numTiles : 2;
  for (int t = 0; t < primeTiles; ++t) {
    const uint32_t kSt = smBase + (uint32_t)(t * STAGE_HALF * 2);
    const uint32_t vSt = kSt + (uint32_t)(KV_HALF * 2);
    const int j0 = t * BK;
    if (j0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(kSt, vSt, kb + (size_t)j0 * ldk, vb + (size_t)j0 * ldv, ldk, ldv, j0, Lk, tid);
    else v2StageKV16<DP, BK, NT, false>(kSt, vSt, kb + (size_t)j0 * ldk, vb + (size_t)j0 * ldv, ldk, ldv, j0, Lk, tid);
    v2StageMaskBits<BK, HAS_MASK>(maskBitsS[t], maskBatch, j0, Lk, tid, NT);
    v2CpAsyncCommit();
  }
  if (primeTiles >= 2) v2CpAsyncWait<1>();
  else if (primeTiles == 1) v2CpAsyncWait<0>();
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  uint32_t o[MT][ED8][2];
  __half2 lsH0[MT], lsH1[MT], mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt]  = v2AsH2(0xFC00FC00u);
    lsH0[mt] = v2AsH2(0u);
    lsH1[mt] = v2AsH2(0u);
#pragma unroll
    for (int et = 0; et < ED8; ++et) { o[mt][et][0] = 0u; o[mt][et][1] = 0u; }
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const __half2 hRise = __float2half2_rn(2.f);
  int cur = 0;

  for (int tile = 0; tile < numTiles; ++tile) {
    const int j0 = tile * BK;
    const bool fullTile = (j0 + BK <= Lk);

    if constexpr (STAGES == 3) {
      const int preTile = tile + 2;
      if (preTile < numTiles) {
        const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
        const int pj0 = preTile * BK;
        const uint32_t pkSt = smBase + (uint32_t)(freeSt * STAGE_HALF * 2);
        const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
        if (pj0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
        else v2StageKV16<DP, BK, NT, false>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
        v2StageMaskBits<BK, HAS_MASK>(maskBitsS[freeSt], maskBatch, pj0, Lk, tid, NT);
        v2CpAsyncCommit();
      }
    }

    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    const uint32_t mLo = HAS_MASK ? maskBitsS[cur][0] : 0xffffffffu;
    const uint32_t mHi = (HAS_MASK && BK == 64) ? maskBitsS[cur][1] : 0xffffffffu;

    uint32_t sh[MT][NT8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#if LF_OFOLD_FLASH80_V3
      const half* p0 = bRow0[mt];
      const half* p1 = bRow1[mt];
      bRow0[mt] += BK;
      bRow1[mt] += BK;
#else
      const int bi0 = q0 + (warp * MT + mt) * 16 + g;
      const int bi1 = bi0 + 8;
      const int bi0c = (bi0 < Lq) ? bi0 : (Lq - 1);
      const int bi1c = (bi1 < Lq) ? bi1 : (Lq - 1);
      const half* p0 = bBase + (long long)bi0c * bQ + j0;
      const half* p1 = bBase + (long long)bi1c * bQ + j0;
#endif
      if (fullTile) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
#if LF_OFOLD_FLASH80_V4
          sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
          sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
#else
          sh[mt][nt][0] = *reinterpret_cast<const uint32_t*>(p0 + nt * 8);
          sh[mt][nt][1] = *reinterpret_cast<const uint32_t*>(p1 + nt * 8);
#endif
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const int jA = j0 + nt * 8 + tig * 2;
          if (jA < Lk) {
#if LF_OFOLD_FLASH80_V4
            sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
            sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
#else
            sh[mt][nt][0] = *reinterpret_cast<const uint32_t*>(p0 + nt * 8);
            sh[mt][nt][1] = *reinterpret_cast<const uint32_t*>(p1 + nt * 8);
#endif
          } else {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          }
        }
      }
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
        }
      }
    } else if constexpr (DP == 48) {
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
          v2Mma16816f16(sh[mt][nt], qa[mt][2], kb0[0], kb0[1]);
        }
        if (nt + 2 < NT8) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][2], kb0[2], kb0[3]);
        }
        if (nt + 2 < NT8) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    } else {
      const uint32_t kBase1 = kBase + (uint32_t)(BK * 32 * 2);
      uint32_t ka0[4], ka1[4];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
        ldsm4(ka0, kBase + off);
        ldsm4(ka1, kBase1 + off);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
          v2Mma16816f16(sh[mt][nt], qa[mt][2], ka1[0], ka1[1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][3], ka1[2], ka1[3]);
        }
      }
    }

    if constexpr (HAS_MASK) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (!fullTile) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < NT8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      const __half2 diff = __hsub2(v2AsH2(bm[mt]), mxh[mt]);
      overBits |= v2AsU32(__hgtu2(diff, hRise));
    }

    if (tile == 0 || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = (tile == 0) ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (tile != 0) {
          const __half2 oldM = mxh[mt];
          uint32_t sc2 = v2Ex2HwH2(v2AsU32(__hsub2(oldM, nm)));
          if ((v2AsU32(oldM) & 0xffffu) == 0xFC00u) sc2 &= 0xffff0000u;
          if ((v2AsU32(oldM) >> 16) == 0xFC00u)     sc2 &= 0x0000ffffu;
          const __half2 hc0 = v2AsH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = v2AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < ED8; ++et) {
            o[mt][et][0] = v2AsU32(__hmul2(v2AsH2(o[mt][et][0]), hc0));
            o[mt][et][1] = v2AsU32(__hmul2(v2AsH2(o[mt][et][1]), hc1));
          }
          lsH0[mt] = __hmul2(lsH0[mt], hc0);
          lsH1[mt] = __hmul2(lsH1[mt], hc1);
        }
        mxh[mt] = nm;
      }
    }

    __half2 hm0[MT], hm1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t u = v2AsU32(mxh[mt]);
      if ((u & 0xffffu) == 0xFC00u) u &= 0xffff0000u;
      if ((u >> 16) == 0xFC00u)     u &= 0x0000ffffu;
      hm0[mt] = v2AsH2(__byte_perm(u, u, 0x1010u));
      hm1[mt] = v2AsH2(__byte_perm(u, u, 0x3232u));
    }

#pragma unroll
    for (int t = 0; t < NK16; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4];
      ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      uint32_t vb0[4], vb1[4];
      if constexpr (DP == 48) {
        ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
      } else if constexpr (DP == 64) {
        const uint32_t vBase1 = vBase + (uint32_t)(BK * 32 * 2);
        ldsm4t(vb0, vBase1 + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(vb1, vBase1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      }
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t pa[4];
        pa[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][0]), hm0[mt])));
        pa[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][1]), hm1[mt])));
        pa[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), hm0[mt])));
        pa[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][1]), hm1[mt])));

        lsH0[mt] = __hadd2(lsH0[mt], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        lsH1[mt] = __hadd2(lsH1[mt], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));

        v2Mma16816f16(o[mt][0], pa, va0[0], va0[1]);
        v2Mma16816f16(o[mt][1], pa, va0[2], va0[3]);
        v2Mma16816f16(o[mt][2], pa, va1[0], va1[1]);
        v2Mma16816f16(o[mt][3], pa, va1[2], va1[3]);
        if constexpr (DP == 48) {
          v2Mma16816f16(o[mt][4], pa, vb0[0], vb0[1]);
          v2Mma16816f16(o[mt][5], pa, vb0[2], vb0[3]);
        } else if constexpr (DP == 64) {
          v2Mma16816f16(o[mt][4], pa, vb0[0], vb0[1]);
          v2Mma16816f16(o[mt][5], pa, vb0[2], vb0[3]);
          v2Mma16816f16(o[mt][6], pa, vb1[0], vb1[1]);
          v2Mma16816f16(o[mt][7], pa, vb1[2], vb1[3]);
        }
      }
    }

    if (tile + 1 < numTiles) {
      if constexpr (STAGES == 2) {
        if (tile + 2 < numTiles) {
          if constexpr (WARPS > 1) __syncthreads();
          else __syncwarp();
          const int pj0 = (tile + 2) * BK;
          const uint32_t pkSt = smBase + (uint32_t)(cur * STAGE_HALF * 2);
          const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
          if (pj0 + BK <= Lk) v2StageKV16<DP, BK, NT, true>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
          else v2StageKV16<DP, BK, NT, false>(pkSt, pvSt, kb + (size_t)pj0 * ldk, vb + (size_t)pj0 * ldv, ldk, ldv, pj0, Lk, tid);
          v2StageMaskBits<BK, HAS_MASK>(maskBitsS[cur], maskBatch, pj0, Lk, tid, NT);
          v2CpAsyncCommit();
          v2CpAsyncWait<1>();
        } else {
          v2CpAsyncWait<0>();
        }
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur ^= 1;
      } else {
        if (tile + 2 < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur = (cur + 1 == 3) ? 0 : (cur + 1);
      }
    }
  }

  const bool hasG = (p.g != nullptr);
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
#if LF_OFOLD_FLASH80_V4
  int linE = (int)blockIdx.x;
  asm("" : "+r"(linE));
  int bE, q0E;
  v4DecodeBHQ<BQ>(linE, p.B, Lq, bE, q0E);
#else
  const int bE = b;
  const int q0E = q0;
#endif
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float2 l0f = __half22float2(lsH0[mt]);
    const float2 l1f = __half22float2(lsH1[mt]);
    float l0 = l0f.x + l0f.y;
    float l1 = l1f.x + l1f.y;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    const float2 mf = __half22float2(mxh[mt]);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));

    const int i0 = q0E + (warp * MT + mt) * 16 + g;
    const int i1 = i0 + 8;
    if (i0 < Lq) {
      const half* g0 = hasG ? (p.g + ((size_t)bE * Lq + i0) * p.ldg + (size_t)h * D) : nullptr;
      half* oh0  = outHalf ? (p.oH + ((size_t)bE * Lq + i0) * p.ldo + (size_t)h * D) : nullptr;
      float* of0 = outHalf ? nullptr : (p.oF + ((size_t)bE * Lq + i0) * p.ldo + (size_t)h * D);
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        const int c = et * 8 + tig * 2;
        if (c + 1 < D) {
          const float2 ov = __half22float2(v2AsH2(o[mt][et][0]));
          float v0 = bad0 ? qNan : (ov.x * inv0);
          float v1 = bad0 ? qNan : (ov.y * inv0);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
            v0 *= v2SigmF(gf.x);
            v1 *= v2SigmF(gf.y);
          }
          if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
          else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
    }
    if (i1 < Lq) {
      const half* g1 = hasG ? (p.g + ((size_t)bE * Lq + i1) * p.ldg + (size_t)h * D) : nullptr;
      half* oh1  = outHalf ? (p.oH + ((size_t)bE * Lq + i1) * p.ldo + (size_t)h * D) : nullptr;
      float* of1 = outHalf ? nullptr : (p.oF + ((size_t)bE * Lq + i1) * p.ldo + (size_t)h * D);
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        const int c = et * 8 + tig * 2;
        if (c + 1 < D) {
          const float2 ov = __half22float2(v2AsH2(o[mt][et][1]));
          float v0 = bad1 ? qNan : (ov.x * inv1);
          float v1 = bad1 ? qNan : (ov.y * inv1);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
            v0 *= v2SigmF(gf.x);
            v1 *= v2SigmF(gf.y);
          }
          if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
          else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif  // __CUDA_ARCH__ >= 800
}
#endif  // LF_OFOLD_FLASH80_HACC

#if LF_OFOLD_FLASH80_SPARSE

// ============================================================================
// Move-37 Wave-3 Opt-In Top-K Block-Sparse D=32 Pair Attention
// (-DLF_OFOLD_FLASH80_SPARSE=1, default 0; active for D==32 && Lq>=600 && Lk>=600):
//   - Stage 1a (sparsePoolKVK): 1-pass coalesced K/V block pooling (KB=32, zero
//     second pass via E[x^2]-E[x]^2 variance radius) -> kBlk [B, H, nkBlk, 32]
//     (half) + kRad [B, H, nkBlk] (float, NaN on any non-finite K or V, -INF on
//     all-masked block).
//   - Stage 1b (sparseAggBiasK): vectorized uint4 biasH block max (QB=64*MT, KB=32)
//     amortized across all B rows (bP==1 -> ~10 us on A30!), preserving NaN/+Inf.
//   - Stage 2 (ofoldFlash80Sparse32K): fused in-CTA 128-thread top-K block scorer
//     & parallel rank-ballot selector (zero BlkIdx HBM traffic, NaN -> +Inf priority,
//     always keeps unmasked diagonal blocks) + 3-stage cp.async indirect-gather
//     BK_SLAB=64 (2x KB=32) FlashAttention (25 KB SMEM -> >= 4 CTAs/SM on sm_80).
// ============================================================================
[[maybe_unused]] constexpr int SP_KB = 32;
[[maybe_unused]] constexpr int SP_MAX_NK_BLK = 128;  // Lk <= 4096
#if LF_OFOLD_FLASH80_V4
[[maybe_unused]] constexpr int SP_NK_KEEP =
    (LF_OFOLD_FLASH80_SPARSE_K >= 256) ? 8 :
    ((LF_OFOLD_FLASH80_SPARSE_K >= 192) ? 6 : 4);  // 8*32=256, 6*32=192, or 4*32=128 keys
[[maybe_unused]] constexpr int SP_STAGES = (SP_NK_KEEP >= 6) ? 3 : 2;
// For K=128 (NK_KEEP=4), MT=1 (BQ=64 -> 2 diag blocks) preserves 2 long-range contact blocks (50% long-range)!
[[maybe_unused]] constexpr int SP_MT_HACC = (SP_NK_KEEP >= 6) ? 2 : 1;
#else
[[maybe_unused]] constexpr int SP_NK_KEEP = (LF_OFOLD_FLASH80_SPARSE_K >= 256) ? 8 : 6;  // 8*32=256 or 6*32=192 keys
[[maybe_unused]] constexpr int SP_STAGES = 2;
[[maybe_unused]] constexpr int SP_MT_HACC = 2;
#endif
static_assert((SP_NK_KEEP & 1) == 0 && SP_NK_KEEP >= 4 && SP_NK_KEEP <= 16,
              "SP_NK_KEEP must be an even block count in [4, 16]");

__device__ __forceinline__ uint32_t v2NonFinBitsH2(uint32_t u) {
  return ((u & 0x7C007C00u) + 0x04000400u) & 0x80008000u;
}

#if LF_OFOLD_FLASH80_V4
// V4 Coalesced 4-Head K/V Block Pooler (H == 4, D == 32):
// Each warp reads 1 entire contiguous row of K (lanes 0..15 = 256 B = 2 cache lines) and
// V (lanes 16..31 = 256 B = 2 cache lines) in a SINGLE LDG.128 instruction per row.
// 4 warps/CTA x 8 rows/warp = 32-row block, 2.1 KB SMEM -> >= 16 CTAs/SM, 0 B spills.
template <bool HAS_MASK>
__global__ void __launch_bounds__(128, 8)
sparsePoolKV4K(const half* __restrict__ k, const half* __restrict__ v,
               const float* __restrict__ mask,
               half* __restrict__ kBlkOut, float* __restrict__ kRadOut,
               int B, int Lk, long long ldk, long long ldv,
               int mP, long long mB, int nkBlk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float sumS[4][16][8];
  __shared__ uint32_t nfS[4][4];
  __shared__ uint32_t mBitsS;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kb = (int)blockIdx.x;
  const int b  = (int)blockIdx.y;
  if (kb >= nkBlk || b >= B) return;

  const int j0 = kb * SP_KB;
  const bool fullBlk = (j0 + SP_KB <= Lk);
  if (warp == 0) {
    uint32_t mb;
    if constexpr (HAS_MASK) {
      const float* maskBatch = mask + (long long)(b % mP) * mB;
      const int j = j0 + lane;
      const bool ok = (fullBlk || j < Lk) && (maskBatch[j] != 0.f);
      mb = __ballot_sync(0xffffffffu, ok);
    } else {
      const int rem = Lk - j0;
      mb = fullBlk ? 0xffffffffu : ((rem >= 32) ? 0xffffffffu : ((rem > 0) ? ((1u << rem) - 1u) : 0u));
    }
    if (lane == 0) mBitsS = mb;
  }
  __syncthreads();

  const uint32_t mBits = mBitsS;
  const int cnt = __popc(mBits);
  const bool isV = (lane >= 16);
  const int l16 = lane & 15;
  const half* basePtr = isV
      ? (v + (size_t)b * (size_t)Lk * (size_t)ldv + (size_t)l16 * 8)
      : (k + (size_t)b * (size_t)Lk * (size_t)ldk + (size_t)l16 * 8);
  const long long ld = isV ? ldv : ldk;

  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint32_t nfBits = 0u;

  if (mBits != 0u) {
    const bool allValid = (mBits == 0xffffffffu);
#pragma unroll 2
    for (int it = 0; it < 8; ++it) {
      const int r = warp + it * 4;
      if (allValid || ((mBits >> r) & 1u)) {
        const uint4 u = *reinterpret_cast<const uint4*>(basePtr + (size_t)(j0 + r) * (size_t)ld);
        nfBits |= v2NonFinBitsH2(u.x) | v2NonFinBitsH2(u.y) | v2NonFinBitsH2(u.z) | v2NonFinBitsH2(u.w);
        if (!isV) {
          const float2 f0 = __half22float2(v2AsH2(u.x));
          const float2 f1 = __half22float2(v2AsH2(u.y));
          const float2 f2 = __half22float2(v2AsH2(u.z));
          const float2 f3 = __half22float2(v2AsH2(u.w));
          s[0] += f0.x; s[1] += f0.y; s[2] += f1.x; s[3] += f1.y;
          s[4] += f2.x; s[5] += f2.y; s[6] += f3.x; s[7] += f3.y;
        }
      }
    }
  }

  // Combine K (lanes 0..15) and V (lanes 16..31) non-finite bits per head (4 lanes/head).
  nfBits |= __shfl_xor_sync(0xffffffffu, nfBits, 16);
  nfBits |= __shfl_xor_sync(0xffffffffu, nfBits, 1);
  nfBits |= __shfl_xor_sync(0xffffffffu, nfBits, 2);
  if (!isV) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sumS[warp][l16][i] = s[i];
    if ((l16 & 3) == 0) nfS[warp][l16 >> 2] = nfBits;
  }
  __syncthreads();

  if (warp == 0 && lane < 16) {
    const int h = lane >> 2;
    const int c8 = lane & 3;
    const float invCnt = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    float tot[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      tot[i] = ((sumS[0][lane][i] + sumS[1][lane][i]) + (sumS[2][lane][i] + sumS[3][lane][i])) * invCnt;
    }
    const size_t blkOff = ((size_t)b * 4u + (size_t)h) * (size_t)nkBlk + (size_t)kb;
    uint4 packed;
    packed.x = v2AsU32(__float22half2_rn(make_float2(tot[0], tot[1])));
    packed.y = v2AsU32(__float22half2_rn(make_float2(tot[2], tot[3])));
    packed.z = v2AsU32(__float22half2_rn(make_float2(tot[4], tot[5])));
    packed.w = v2AsU32(__float22half2_rn(make_float2(tot[6], tot[7])));
    *reinterpret_cast<uint4*>(kBlkOut + blkOff * 32 + c8 * 8) = packed;
    if (c8 == 0) {
      const uint32_t anyNf = nfS[0][h] | nfS[1][h] | nfS[2][h] | nfS[3][h];
      if (anyNf != 0u) kRadOut[blkOff] = __int_as_float(0x7fc00000);
      else if (cnt == 0) kRadOut[blkOff] = -INFINITY;
      else kRadOut[blkOff] = 0.f;
    }
  }
#else
  (void)k; (void)v; (void)mask; (void)kBlkOut; (void)kRadOut;
  (void)B; (void)Lk; (void)ldk; (void)ldv; (void)mP; (void)mB; (void)nkBlk;
#endif
}
#endif  // LF_OFOLD_FLASH80_V4


template <bool HAS_MASK>
__global__ void __launch_bounds__(128, 4)
sparsePoolKVK(const half* __restrict__ k, const half* __restrict__ v,
              const float* __restrict__ mask,
              half* __restrict__ kBlkOut, float* __restrict__ kRadOut,
              int B, int Lk, int H, long long ldk, long long ldv,
              int mP, long long mB, int nkBlk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int warp = (int)threadIdx.x >> 5;
  const int lane = (int)threadIdx.x & 31;
  const int r0 = lane >> 2;    // 0..7 (8 rows per warp step)
  const int c8 = lane & 3;     // 0..3 (4 uint4 chunks = 32 dims)
  const int kb = (int)blockIdx.x;
  const int b  = (int)blockIdx.y;
  if (kb >= nkBlk || b >= B) return;

  const int j0 = kb * SP_KB;
  const bool fullBlk = (j0 + SP_KB <= Lk);
  const float* maskBatch = HAS_MASK ? (mask + (long long)(b % mP) * mB) : nullptr;
  const half* kBatch = k + (size_t)b * (size_t)Lk * (size_t)ldk;
  const half* vBatch = v + (size_t)b * (size_t)Lk * (size_t)ldv;

  // Pre-evaluate 4 row-validity flags once across all heads for this (b, kb)
  bool rowOk[4];
  int localCnt = 0;
#pragma unroll
  for (int rt = 0; rt < 4; ++rt) {
    const int j = j0 + rt * 8 + r0;
    const bool ok = (fullBlk || j < Lk) && (!HAS_MASK || (maskBatch[j] != 0.f));
    rowOk[rt] = ok;
    localCnt += ok ? 1 : 0;
  }
  int cnt = localCnt;
  cnt += __shfl_xor_sync(0xffffffffu, cnt, 4);
  cnt += __shfl_xor_sync(0xffffffffu, cnt, 8);
  cnt += __shfl_xor_sync(0xffffffffu, cnt, 16);
  const float invCnt = (cnt > 0) ? (1.f / (float)cnt) : 0.f;

  for (int h = warp; h < H; h += 4) {
    const half* kBase = kBatch + (size_t)h * 32 + c8 * 8;
    const half* vBase = vBatch + (size_t)h * 32 + c8 * 8;
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t nfBits = 0u;

#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
      if (rowOk[rt]) {
        const int j = j0 + rt * 8 + r0;
        const uint4 ku = *reinterpret_cast<const uint4*>(kBase + (size_t)j * (size_t)ldk);
        const uint4 vu = *reinterpret_cast<const uint4*>(vBase + (size_t)j * (size_t)ldv);
        nfBits |= v2NonFinBitsH2(ku.x) | v2NonFinBitsH2(ku.y) | v2NonFinBitsH2(ku.z) | v2NonFinBitsH2(ku.w) |
                  v2NonFinBitsH2(vu.x) | v2NonFinBitsH2(vu.y) | v2NonFinBitsH2(vu.z) | v2NonFinBitsH2(vu.w);
        const float2 k0 = __half22float2(v2AsH2(ku.x));
        const float2 k1 = __half22float2(v2AsH2(ku.y));
        const float2 k2 = __half22float2(v2AsH2(ku.z));
        const float2 k3 = __half22float2(v2AsH2(ku.w));
        s[0] += k0.x; s[1] += k0.y; s[2] += k1.x; s[3] += k1.y;
        s[4] += k2.x; s[5] += k2.y; s[6] += k3.x; s[7] += k3.y;
      }
    }

    const bool blkNonFin = (__any_sync(0xffffffffu, nfBits != 0u) != 0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] += __shfl_xor_sync(0xffffffffu, s[i], 4);
      s[i] += __shfl_xor_sync(0xffffffffu, s[i], 8);
      s[i] += __shfl_xor_sync(0xffffffffu, s[i], 16);
    }

    const size_t blkOff = ((size_t)b * (size_t)H + (size_t)h) * (size_t)nkBlk + (size_t)kb;
    if (r0 == 0) {
      uint4 packed;
      packed.x = v2AsU32(__float22half2_rn(make_float2(s[0] * invCnt, s[1] * invCnt)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(s[2] * invCnt, s[3] * invCnt)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(s[4] * invCnt, s[5] * invCnt)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(s[6] * invCnt, s[7] * invCnt)));
      *reinterpret_cast<uint4*>(kBlkOut + blkOff * 32 + c8 * 8) = packed;
    }
    if (lane == 0) {
      if (blkNonFin) kRadOut[blkOff] = __int_as_float(0x7fc00000);
      else if (cnt == 0) kRadOut[blkOff] = -INFINITY;
      else kRadOut[blkOff] = 0.f;
    }
  }
#else
  (void)k; (void)v; (void)mask; (void)kBlkOut; (void)kRadOut;
  (void)B; (void)Lk; (void)H; (void)ldk; (void)ldv; (void)mP; (void)mB; (void)nkBlk;
#endif
}

template <int QB>
__global__ void __launch_bounds__(32, 8)
sparseAggBiasK(const half* __restrict__ biasH, float* __restrict__ bMaxOut,
               int H, int Lq, int Lk, long long bB, long long bH, long long bQ,
               int nqBlk, int nkBlk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = (int)threadIdx.x & 31;
  const int kb = (int)blockIdx.x;
  const int qb = (int)blockIdx.y;
  const int bh = (int)blockIdx.z;
  if (kb >= nkBlk) return;

  const int bp = bh / H;
  const int h  = bh - bp * H;
  const int k0 = kb * SP_KB;
  constexpr int ROWS_PER_LANE = QB / 32;

  __half2 mxH = v2AsH2(0xFC00FC00u);  // (-Inf, -Inf)
  const half* headBase = biasH + (long long)bp * bB + (long long)h * bH;
  const bool fullK = (k0 + SP_KB <= Lk);
#pragma unroll
  for (int ri = 0; ri < ROWS_PER_LANE; ++ri) {
    const int q = qb * QB + ri * 32 + lane;
    if (q < Lq) {
      const half* row = headBase + (long long)q * bQ + k0;
      if (fullK) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(row);
        const uint4 v1 = *reinterpret_cast<const uint4*>(row + 8);
        const uint4 v2 = *reinterpret_cast<const uint4*>(row + 16);
        const uint4 v3 = *reinterpret_cast<const uint4*>(row + 24);
        __half2 m0 = __hmax2_nan(__hmax2_nan(v2AsH2(v0.x), v2AsH2(v0.y)), __hmax2_nan(v2AsH2(v0.z), v2AsH2(v0.w)));
        __half2 m1 = __hmax2_nan(__hmax2_nan(v2AsH2(v1.x), v2AsH2(v1.y)), __hmax2_nan(v2AsH2(v1.z), v2AsH2(v1.w)));
        __half2 m2 = __hmax2_nan(__hmax2_nan(v2AsH2(v2.x), v2AsH2(v2.y)), __hmax2_nan(v2AsH2(v2.z), v2AsH2(v2.w)));
        __half2 m3 = __hmax2_nan(__hmax2_nan(v2AsH2(v3.x), v2AsH2(v3.y)), __hmax2_nan(v2AsH2(v3.z), v2AsH2(v3.w)));
        mxH = __hmax2_nan(mxH, __hmax2_nan(__hmax2_nan(m0, m1), __hmax2_nan(m2, m3)));
      } else {
        for (int t = 0; t < SP_KB && (k0 + t) < Lk; ++t) {
          const half hv = row[t];
          mxH = __hmax2_nan(mxH, __halves2half2(hv, hv));
        }
      }
    }
  }
  uint32_t mU = v2AsU32(mxH);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mU = v2AsU32(__hmax2_nan(v2AsH2(mU), v2AsH2(__shfl_xor_sync(0xffffffffu, mU, off))));
  }
  if (lane == 0) {
    const float2 mf = __half22float2(v2AsH2(mU));
    const bool anyBad = isnan(mf.x) || isnan(mf.y) || (isinf(mf.x) && mf.x > 0.f) || (isinf(mf.y) && mf.y > 0.f);
    const size_t o = ((size_t)bh * (size_t)nqBlk + (size_t)qb) * (size_t)nkBlk + (size_t)kb;
    bMaxOut[o] = anyBad ? __int_as_float(0x7fc00000) : fmaxf(mf.x, mf.y);
  }
#else
  (void)biasH; (void)bMaxOut; (void)H; (void)Lq; (void)Lk; (void)bB; (void)bH; (void)bQ; (void)nqBlk; (void)nkBlk;
#endif
}

template <int NT, bool HAS_MASK>
__device__ __forceinline__ void spStageSlab64(
    uint32_t kStageBase, uint32_t vStageBase, uint32_t* maskSlot,
    const half* __restrict__ kbPtr, const half* __restrict__ vbPtr,
    const float* __restrict__ maskBatch, long long ldk, long long ldv,
    int blk0, int blk1, int Lk, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int RSTEP = NT >> 2;  // 32 for NT=128, 16 for NT=64
  constexpr int RITERS = 32 / RSTEP;
  const int r0 = tid >> 2;
  const int c8 = tid & 3;
  const int j0 = blk0 * SP_KB;
  const int j1 = blk1 * SP_KB;
  const bool full0 = (j0 + SP_KB <= Lk);
  const bool full1 = (j1 + SP_KB <= Lk);
  if (full0 && full1) {
#pragma unroll
    for (int it = 0; it < RITERS; ++it) {
      const int r = r0 + it * RSTEP;
      const uint32_t off0 = (uint32_t)(offA32(r, c8) * 2);
      const uint32_t off1 = (uint32_t)(offA32(32 + r, c8) * 2);
      v2CpAsync16Full(kStageBase + off0, kbPtr + (size_t)(j0 + r) * (size_t)ldk + c8 * 8);
      v2CpAsync16Full(vStageBase + off0, vbPtr + (size_t)(j0 + r) * (size_t)ldv + c8 * 8);
      v2CpAsync16Full(kStageBase + off1, kbPtr + (size_t)(j1 + r) * (size_t)ldk + c8 * 8);
      v2CpAsync16Full(vStageBase + off1, vbPtr + (size_t)(j1 + r) * (size_t)ldv + c8 * 8);
    }
  } else {
#pragma unroll
    for (int it = 0; it < RITERS; ++it) {
      const int r = r0 + it * RSTEP;
      const uint32_t off0 = (uint32_t)(offA32(r, c8) * 2);
      const uint32_t off1 = (uint32_t)(offA32(32 + r, c8) * 2);
      const bool ok0 = (j0 + r) < Lk;
      const bool ok1 = (j1 + r) < Lk;
      v2CpAsync16Pred(kStageBase + off0, kbPtr + (size_t)(j0 + r) * (size_t)ldk + c8 * 8, ok0);
      v2CpAsync16Pred(vStageBase + off0, vbPtr + (size_t)(j0 + r) * (size_t)ldv + c8 * 8, ok0);
      v2CpAsync16Pred(kStageBase + off1, kbPtr + (size_t)(j1 + r) * (size_t)ldk + c8 * 8, ok1);
      v2CpAsync16Pred(vStageBase + off1, vbPtr + (size_t)(j1 + r) * (size_t)ldv + c8 * 8, ok1);
    }
  }
  if constexpr (HAS_MASK) {
    if (tid < 64) {
      const int mj = (tid < 32) ? (j0 + tid) : (j1 + (tid - 32));
      const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
      const uint32_t bits = __ballot_sync(0xffffffffu, ok);
      if ((tid & 31) == 0) maskSlot[tid >> 5] = bits;
    }
  }
#else
  (void)kStageBase; (void)vStageBase; (void)maskSlot; (void)kbPtr; (void)vbPtr;
  (void)maskBatch; (void)ldk; (void)ldv; (void)blk0; (void)blk1; (void)Lk; (void)tid;
#endif
}

// Explicit template arguments (bool, int, int, int, bool) and explicit ofoldFlash80::AttnP16 for CUDA 12.8 cudafe++.
// WARPS=4 (NT=128), BQ = 64*MT (128 for HACC MT=2 matching dense HaccK KV reuse; 64 for V2 MT=1),
// BK = 64 (2 x KB=32), STAGES = 2 (17.6 KB SMEM -> >= 4 CTAs/SM on sm_80, 0 B spills).
template <bool USE_HACC, int MT, int STAGES, int NK_KEEP, bool HAS_MASK>
__global__ void __launch_bounds__(128, 4)
ofoldFlash80Sparse32K(ofoldFlash80::AttnP16 p,
                      const half* __restrict__ kBlk,
                      const float* __restrict__ kRad,
                      const float* __restrict__ bMax,
                      int nqBlk, int nkBlk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WARPS = 4;
  constexpr int NT = 128;
  constexpr int BQ = WARPS * MT * 16;  // 64 (MT=1) or 128 (MT=2)
  constexpr int BK = 64;
  constexpr int NT8 = BK / 8;   // 8
  constexpr int NK16 = BK / 16; // 4
  constexpr int KV_HALF = BK * 32;
  constexpr int STAGE_HALF = 2 * KV_HALF;
  constexpr int NUM_SLABS = NK_KEEP / 2;
  static_assert(MT == 1 || MT == 2, "MT must be 1 or 2");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert(USE_HACC || MT == 1, "FP32 V2 sparse uses MT=1");
  static_assert(BQ * 32 <= STAGES * STAGE_HALF, "Q prologue fits in kvSmem");

  __shared__ __align__(16) half kvSmem[STAGES * STAGE_HALF];  // 16,384 B (STAGES=2) or 24,576 B (STAGES=3)
  __shared__ uint32_t maskBitsS[STAGES][2];
  __shared__ int32_t blkIdxS[NK_KEEP];
  __shared__ float qSumS[WARPS][32];
  __shared__ float scoreS[SP_MAX_NK_BLK];
  __shared__ uint32_t selMaskS[4];
  __shared__ uint32_t qBadWarpS[WARPS];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

#if LF_OFOLD_FLASH80_W6
  int b, q0, qb;
  {
    int linS = (int)blockIdx.x;
    v4DecodeBHQ<BQ>(linS, p.B, p.Lq, b, q0);
    qb = q0 / BQ;
  }
  const int h  = (int)blockIdx.y;
#else
  const int b  = (int)blockIdx.x;
  const int qb = (int)blockIdx.y;
  const int q0 = qb * BQ;
  const int h  = (int)blockIdx.z;
#endif

  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const float scaleLog2e = rsqrtf(32.f) * kLog2e;

  // 1) Coalesced half Q prologue -> XOR-swizzled kvSmem + register-accumulated Q mean (0 LDS re-reads).
  const half* qbPtr = p.q + (size_t)b * (size_t)Lq * (size_t)p.ldq + (size_t)h * 32;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * 32) : nullptr;
  const int c8q = tid & 3;
  const int r0q = (tid & 31) >> 2;
  float qs8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint32_t qBadBits = 0u;
  constexpr int Q_ITERS = (BQ * 4) / NT;  // 2 for BQ=64, 4 for BQ=128
#pragma unroll
  for (int it = 0; it < Q_ITERS; ++it) {
    const int idx = tid + it * NT;
    const int r = idx >> 2;
    const int col = c8q * 8;
    const int qi = q0 + r;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (qi < Lq) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qbPtr + (size_t)qi * (size_t)p.ldq + col);
      qBadBits |= v2NonFinBitsH2(raw.x) | v2NonFinBitsH2(raw.y) | v2NonFinBitsH2(raw.z) | v2NonFinBitsH2(raw.w);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        if (!isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f1.x) || !isfinite(f1.y) ||
            !isfinite(f2.x) || !isfinite(f2.y) || !isfinite(f3.x) || !isfinite(f3.y)) {
          qBadBits |= 1u;
        }
      }
      const float s0 = f0.x * scaleLog2e, s1 = f0.y * scaleLog2e;
      const float s2 = f1.x * scaleLog2e, s3 = f1.y * scaleLog2e;
      const float s4 = f2.x * scaleLog2e, s5 = f2.y * scaleLog2e;
      const float s6 = f3.x * scaleLog2e, s7 = f3.y * scaleLog2e;
      qs8[0] += s0; qs8[1] += s1; qs8[2] += s2; qs8[3] += s3;
      qs8[4] += s4; qs8[5] += s5; qs8[6] += s6; qs8[7] += s7;
      packed.x = v2AsU32(__float22half2_rn(make_float2(s0, s1)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(s2, s3)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(s4, s5)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(s6, s7)));
    }
    *reinterpret_cast<uint4*>(kvSmem + offA32(r, c8q)) = packed;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qs8[i] += __shfl_xor_sync(0xffffffffu, qs8[i], 4);
    qs8[i] += __shfl_xor_sync(0xffffffffu, qs8[i], 8);
    qs8[i] += __shfl_xor_sync(0xffffffffu, qs8[i], 16);
  }
  if (r0q == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) qSumS[warp][c8q * 8 + i] = qs8[i];
  }
  const uint32_t wBad = (__any_sync(0xffffffffu, qBadBits != 0u) != 0) ? 1u : 0u;
  if (lane == 0) qBadWarpS[warp] = wBad;
  __syncthreads();

  // 2) Load Q fragments into qa[MT][2][4] + combine Q mean (1 barrier total so far!).
  const uint32_t smBase = sptr(kvSmem);
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int qr = (warp * MT + mt) * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[mt][0], smBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[mt][1], smBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
  }

  const int nqValid = (Lq - q0 < BQ) ? (Lq - q0) : BQ;
  const float invNq = (nqValid > 0) ? (1.f / (float)nqValid) : 0.f;
  const bool qAnyBad = ((qBadWarpS[0] | qBadWarpS[1] | qBadWarpS[2] | qBadWarpS[3]) != 0u);

  // 3) Fast block scoring across nkBlk <= 128 (NaN -> +Inf, always keep unmasked diag).
  const size_t bhBlkOff = ((size_t)b * (size_t)p.H + (size_t)h) * (size_t)nkBlk;
  const half* kBlkBH = kBlk + bhBlkOff * 32;
  const float* kRadBH = kRad + bhBlkOff;
  const int bp = b % p.bP;
  const float* bMaxRow = bMax + (((size_t)bp * (size_t)p.H + (size_t)h) * (size_t)nqBlk + (size_t)qb) * (size_t)nkBlk;
  const bool isSquare = (Lq == Lk);
  const int diagLo = qb * (BQ / SP_KB);
  const int diagHi = diagLo + (BQ / SP_KB);

#if LF_OFOLD_FLASH80_V4
  // V4 4-lane-per-block vectorized uint4 scoring: scores 32 blocks in 1 iteration across 4 warps!
  const int subIdx = lane >> 2;   // 0..7 (8 blocks scored in parallel per warp)
  const int subLane = lane & 3;   // 0..3 (8 dims per lane = 32 dims total)
  float qm[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = subLane * 8 + i;
    qm[i] = ((qSumS[0][d] + qSumS[1][d]) + (qSumS[2][d] + qSumS[3][d])) * invNq;
  }
  for (int kbBase = warp * 8; kbBase < nkBlk; kbBase += WARPS * 8) {
    const int kb = kbBase + subIdx;
    float dot = 0.f;
    if (kb < nkBlk) {
      const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kBlkBH + (size_t)kb * 32 + subLane * 8));
      const float2 k0 = __half22float2(v2AsH2(ku.x));
      const float2 k1 = __half22float2(v2AsH2(ku.y));
      const float2 k2 = __half22float2(v2AsH2(ku.z));
      const float2 k3 = __half22float2(v2AsH2(ku.w));
      dot = fmaf(qm[0], k0.x, fmaf(qm[1], k0.y, fmaf(qm[2], k1.x, fmaf(qm[3], k1.y,
            fmaf(qm[4], k2.x, fmaf(qm[5], k2.y, fmaf(qm[6], k3.x, qm[7] * k3.y)))))));
    }
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    if (subLane == 0 && kb < nkBlk) {
      const float kr = __ldg(kRadBH + kb);
      const float bb = __ldg(bMaxRow + kb);
      float sc;
      if (qAnyBad || isnan(dot) || isinf(dot) || isnan(kr) || (isinf(kr) && kr > 0.f) ||
          isnan(bb) || (isinf(bb) && bb > 0.f)) {
        sc = INFINITY;
      } else if (kr < 0.f) {
        sc = -INFINITY;
      } else {
        sc = dot + bb;
        if (isSquare && kb >= diagLo && kb < diagHi) sc = fmaxf(sc, 1e30f);
      }
      scoreS[kb] = sc;
    }
  }
#else
  const float qMeanD = (qSumS[0][lane] + qSumS[1][lane] + qSumS[2][lane] + qSumS[3][lane]) * invNq;
  for (int kb = warp; kb < nkBlk; kb += WARPS) {
    float dot = qMeanD * __half2float(kBlkBH[(size_t)kb * 32 + lane]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) {
      const float kr = kRadBH[kb];
      const float bb = bMaxRow[kb];
      float sc;
      if (qAnyBad || isnan(dot) || isinf(dot) || isnan(kr) || (isinf(kr) && kr > 0.f) ||
          isnan(bb) || (isinf(bb) && bb > 0.f)) {
        sc = INFINITY;
      } else if (kr < 0.f) {
        sc = -INFINITY;
      } else {
        sc = dot + bb;
        if (isSquare && kb >= diagLo && kb < diagHi) sc = fmaxf(sc, 1e30f);
      }
      scoreS[kb] = sc;
    }
  }
#endif
  __syncthreads();

  // 4) Parallel Top-K -> strictly ascending blkIdxS[0..NK_KEEP-1].
  // Fast register-shfl 1-barrier path for nkBlk <= 32 (N <= 1024); general ballot path for (32, 128].
  if (nkBlk <= 32) {
    if (warp == 0) {
      const float myS = (lane < nkBlk) ? scoreS[lane] : -INFINITY;
      int rank = 0;
      for (int j = 0; j < nkBlk; ++j) {
        const float oS = __shfl_sync(0xffffffffu, myS, j);
        rank += ((oS > myS) || (oS == myS && j < lane)) ? 1 : 0;
      }
      const uint32_t bits = __ballot_sync(0xffffffffu, (lane < nkBlk) && (rank < NK_KEEP));
      const int idx = __popc(bits & ((1u << lane) - 1u));
      if (((bits >> lane) & 1u) != 0u && idx < NK_KEEP) blkIdxS[idx] = lane;
    }
    __syncthreads();
  } else {
    const int nWords = (nkBlk + 31) >> 5;
    for (int w = warp; w < nWords; w += WARPS) {
      const int kb = w * 32 + lane;
      bool keep = false;
      if (kb < nkBlk) {
        const float myS = scoreS[kb];
        int rank = 0;
        for (int j = 0; j < nkBlk; ++j) {
          const float oS = scoreS[j];
          rank += ((oS > myS) || (oS == myS && j < kb)) ? 1 : 0;
        }
        keep = (rank < NK_KEEP);
      }
      const uint32_t wBits = __ballot_sync(0xffffffffu, keep);
      if (lane == 0) selMaskS[w] = wBits;
    }
    __syncthreads();
    if (warp == 0) {
      int outPos = 0;
      for (int w = 0; w < nWords; ++w) {
        const uint32_t bits = selMaskS[w];
        const bool has = ((bits >> lane) & 1u) != 0u;
        const int idx = outPos + __popc(bits & ((1u << lane) - 1u));
        if (has && idx < NK_KEEP) blkIdxS[idx] = w * 32 + lane;
        outPos += __popc(bits);
      }
    }
    __syncthreads();
  }

  // 5) Prime cp.async pipeline for slabs 0 and 1 (each slab = 64 keys = 2 x KB=32).
  const half* kbPtr = p.k + (size_t)b * (size_t)Lk * (size_t)p.ldk + (size_t)h * 32;
  const half* vbPtr = p.v + (size_t)b * (size_t)Lk * (size_t)p.ldv + (size_t)h * 32;
  const float* maskBatch = HAS_MASK ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  for (int sIdx = 0; sIdx < 2; ++sIdx) {
    const uint32_t kSt = smBase + (uint32_t)(sIdx * STAGE_HALF * 2);
    const uint32_t vSt = kSt + (uint32_t)(KV_HALF * 2);
    spStageSlab64<NT, HAS_MASK>(kSt, vSt, maskBitsS[sIdx], kbPtr, vbPtr, maskBatch, ldk, ldv,
                                blkIdxS[2 * sIdx], blkIdxS[2 * sIdx + 1], Lk, tid);
    v2CpAsyncCommit();
  }
  v2CpAsyncWait<1>();
  __syncthreads();

  const long long boHead = (long long)bp * p.bB + (long long)h * p.bH;
  const half* bBase = p.biasH + boHead + tig * 2;
  const long long bQ = p.bQ;
  const half* bRow0Base[MT];
  const half* bRow1Base[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int bi0 = q0 + (warp * MT + mt) * 16 + g;
    const int bi1 = bi0 + 8;
    bRow0Base[mt] = bBase + (long long)((bi0 < Lq) ? bi0 : (Lq - 1)) * bQ;
    bRow1Base[mt] = bBase + (long long)((bi1 < Lq) ? bi1 : (Lq - 1)) * bQ;
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  int cur = 0;

  if constexpr (USE_HACC) {
    uint32_t o[MT][4][2];
    __half2 lsH0[MT], lsH1[MT], mxh[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mxh[mt]  = v2AsH2(0xFC00FC00u);
      lsH0[mt] = v2AsH2(0u);
      lsH1[mt] = v2AsH2(0u);
#pragma unroll
      for (int et = 0; et < 4; ++et) { o[mt][et][0] = 0u; o[mt][et][1] = 0u; }
    }
    const __half2 hRise = __float2half2_rn(2.f);

    for (int slab = 0; slab < NUM_SLABS; ++slab) {
      if constexpr (STAGES == 3) {
        if (slab + 2 < NUM_SLABS) {
          const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
          const uint32_t pkSt = smBase + (uint32_t)(freeSt * STAGE_HALF * 2);
          const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
          spStageSlab64<NT, HAS_MASK>(pkSt, pvSt, maskBitsS[freeSt], kbPtr, vbPtr, maskBatch, ldk, ldv,
                                      blkIdxS[2 * (slab + 2)], blkIdxS[2 * (slab + 2) + 1], Lk, tid);
          v2CpAsyncCommit();
        }
      }

      const int j0 = blkIdxS[2 * slab] * SP_KB;
      const int j1 = blkIdxS[2 * slab + 1] * SP_KB;
      const bool full0 = (j0 + SP_KB <= Lk);
      const bool full1 = (j1 + SP_KB <= Lk);
      const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
      const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
      const uint32_t mLo = HAS_MASK ? maskBitsS[cur][0] : 0xffffffffu;
      const uint32_t mHi = HAS_MASK ? maskBitsS[cur][1] : 0xffffffffu;

      uint32_t sh[MT][NT8][2];
      if (full0 && full1) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0Base[mt] + j0 + nt * 8));
            sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1Base[mt] + j0 + nt * 8));
          }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][4 + nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0Base[mt] + j1 + nt * 8));
            sh[mt][4 + nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1Base[mt] + j1 + nt * 8));
          }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const half* p0a = bRow0Base[mt] + j0;
          const half* p1a = bRow1Base[mt] + j0;
          const half* p0b = bRow0Base[mt] + j1;
          const half* p1b = bRow1Base[mt] + j1;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            if (j0 + nt * 8 + tig * 2 < Lk) {
              sh[mt][nt][0] = *reinterpret_cast<const uint32_t*>(p0a + nt * 8);
              sh[mt][nt][1] = *reinterpret_cast<const uint32_t*>(p1a + nt * 8);
            } else { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            if (j1 + nt * 8 + tig * 2 < Lk) {
              sh[mt][4 + nt][0] = *reinterpret_cast<const uint32_t*>(p0b + nt * 8);
              sh[mt][4 + nt][1] = *reinterpret_cast<const uint32_t*>(p1b + nt * 8);
            } else { sh[mt][4 + nt][0] = 0xFC00FC00u; sh[mt][4 + nt][1] = 0xFC00FC00u; }
          }
        }
      }

      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
        }
      }

      if constexpr (HAS_MASK) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const uint32_t mb = (nt < 4) ? mLo : mHi;
          const int bit = (nt & 3) * 8 + tig * 2;
          const uint32_t keepB = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                                 (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
          const uint32_t ninf = (~keepB) & 0xFC00FC00u;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & keepB) | ninf;
            sh[mt][nt][1] = (sh[mt][nt][1] & keepB) | ninf;
          }
        }
      } else if (!full0 || !full1) {
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const int jA = ((nt < 4) ? j0 : j1) + (nt & 3) * 8 + tig * 2;
          const uint32_t keepB = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
          const uint32_t ninf = (~keepB) & 0xFC00FC00u;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & keepB) | ninf;
            sh[mt][nt][1] = (sh[mt][nt][1] & keepB) | ninf;
          }
        }
      }

      uint32_t bm[MT], overBits = 0u;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < NT8; ++nt) {
          x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
          x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
        }
        bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                     v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
        overBits |= v2AsU32(__hgtu2(__hsub2(v2AsH2(bm[mt]), mxh[mt]), hRise));
      }

      if (slab == 0 || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t m = bm[mt];
          m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
          m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
          const __half2 nm = (slab == 0) ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
          if (slab != 0) {
            const __half2 oldM = mxh[mt];
            uint32_t sc2 = v2Ex2HwH2(v2AsU32(__hsub2(oldM, nm)));
            if ((v2AsU32(oldM) & 0xffffu) == 0xFC00u) sc2 &= 0xffff0000u;
            if ((v2AsU32(oldM) >> 16) == 0xFC00u)     sc2 &= 0x0000ffffu;
            const __half2 hc0 = v2AsH2(__byte_perm(sc2, sc2, 0x1010u));
            const __half2 hc1 = v2AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[mt][et][0] = v2AsU32(__hmul2(v2AsH2(o[mt][et][0]), hc0));
              o[mt][et][1] = v2AsU32(__hmul2(v2AsH2(o[mt][et][1]), hc1));
            }
            lsH0[mt] = __hmul2(lsH0[mt], hc0);
            lsH1[mt] = __hmul2(lsH1[mt], hc1);
          }
          mxh[mt] = nm;
        }
      }

      __half2 hm0[MT], hm1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t mu = v2AsU32(mxh[mt]);
        if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
        if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
        hm0[mt] = v2AsH2(__byte_perm(mu, mu, 0x1010u));
        hm1[mt] = v2AsH2(__byte_perm(mu, mu, 0x3232u));
      }

#pragma unroll
      for (int t = 0; t < NK16; ++t) {
        const int vRow = t * 16 + vRowBase;
        uint32_t va0[4], va1[4];
        ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        const int nA = 2 * t;
        const int nB = 2 * t + 1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t pa[4];
          pa[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][0]), hm0[mt])));
          pa[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][1]), hm1[mt])));
          pa[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), hm0[mt])));
          pa[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][1]), hm1[mt])));
#if LF_OFOLD_FLASH80_W6
          v2Mma16816f16(o[mt][0], pa, va0[0], va0[1]);
          v2Mma16816f16(o[mt][1], pa, va0[2], va0[3]);
          w6MmaPairAccLsum(o[mt][2], o[mt][3], lsH0[mt], lsH1[mt], pa, va1[0], va1[1], va1[2], va1[3]);
#else
          lsH0[mt] = __hadd2(lsH0[mt], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
          lsH1[mt] = __hadd2(lsH1[mt], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
          v2Mma16816f16(o[mt][0], pa, va0[0], va0[1]);
          v2Mma16816f16(o[mt][1], pa, va0[2], va0[3]);
          v2Mma16816f16(o[mt][2], pa, va1[0], va1[1]);
          v2Mma16816f16(o[mt][3], pa, va1[2], va1[3]);
#endif
        }
      }

      if (slab + 1 < NUM_SLABS) {
        if constexpr (STAGES == 2) {
          if (slab + 2 < NUM_SLABS) {
            __syncthreads();
            const uint32_t pkSt = smBase + (uint32_t)(cur * STAGE_HALF * 2);
            const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
            spStageSlab64<NT, HAS_MASK>(pkSt, pvSt, maskBitsS[cur], kbPtr, vbPtr, maskBatch, ldk, ldv,
                                        blkIdxS[2 * (slab + 2)], blkIdxS[2 * (slab + 2) + 1], Lk, tid);
            v2CpAsyncCommit();
            v2CpAsyncWait<1>();
          } else {
            v2CpAsyncWait<0>();
          }
          __syncthreads();
          cur ^= 1;
        } else {
          if (slab + 2 < NUM_SLABS) v2CpAsyncWait<1>();
          else v2CpAsyncWait<0>();
          __syncthreads();
          cur = (cur + 1 == 3) ? 0 : (cur + 1);
        }
      }
    }

    const bool hasG = (p.g != nullptr);
    const bool outHalf = (p.oH != nullptr);
    const float qNan = __int_as_float(0x7fc00000);
#if LF_OFOLD_FLASH80_W6
    int bE, q0E;
    {
      int linE = (int)blockIdx.x;
      asm volatile("" : "+r"(linE));
      v4DecodeBHQ<BQ>(linE, p.B, Lq, bE, q0E);
    }
#else
    const int bE = b;
    const int q0E = q0;
#endif
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
      l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int i0 = q0E + (warp * MT + mt) * 16 + g;
      const int i1 = i0 + 8;
      if (i0 < Lq) {
        const half* g0 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)h * 32) : nullptr;
        half* oh0  = outHalf ? (p.oH + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 32) : nullptr;
        float* of0 = outHalf ? nullptr : (p.oF + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 32);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 ov = __half22float2(v2AsH2(o[mt][et][0]));
          float v0 = bad0 ? qNan : (ov.x * inv0);
          float v1 = bad0 ? qNan : (ov.y * inv0);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
            v0 *= v2SigmF(gf.x);
            v1 *= v2SigmF(gf.y);
          }
          if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
          else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        const half* g1 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)h * 32) : nullptr;
        half* oh1  = outHalf ? (p.oH + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 32) : nullptr;
        float* of1 = outHalf ? nullptr : (p.oF + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 32);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 ov = __half22float2(v2AsH2(o[mt][et][1]));
          float v0 = bad1 ? qNan : (ov.x * inv1);
          float v1 = bad1 ? qNan : (ov.y * inv1);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
            v0 *= v2SigmF(gf.x);
            v1 *= v2SigmF(gf.y);
          }
          if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
          else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  } else {
    float o[4][4];
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f; }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;

    for (int slab = 0; slab < NUM_SLABS; ++slab) {
      if constexpr (STAGES == 3) {
        if (slab + 2 < NUM_SLABS) {
          const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
          const uint32_t pkSt = smBase + (uint32_t)(freeSt * STAGE_HALF * 2);
          const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
          spStageSlab64<NT, HAS_MASK>(pkSt, pvSt, maskBitsS[freeSt], kbPtr, vbPtr, maskBatch, ldk, ldv,
                                      blkIdxS[2 * (slab + 2)], blkIdxS[2 * (slab + 2) + 1], Lk, tid);
          v2CpAsyncCommit();
        }
      }

      const int j0 = blkIdxS[2 * slab] * SP_KB;
      const int j1 = blkIdxS[2 * slab + 1] * SP_KB;
      const bool full0 = (j0 + SP_KB <= Lk);
      const bool full1 = (j1 + SP_KB <= Lk);
      const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
      const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
      const uint32_t mLo = HAS_MASK ? maskBitsS[cur][0] : 0xffffffffu;
      const uint32_t mHi = HAS_MASK ? maskBitsS[cur][1] : 0xffffffffu;

      uint32_t bh0[NT8], bh1[NT8];
      const half* p0a = bRow0Base[0] + j0;
      const half* p1a = bRow1Base[0] + j0;
      if (full0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          bh0[nt] = *reinterpret_cast<const uint32_t*>(p0a + nt * 8);
          bh1[nt] = *reinterpret_cast<const uint32_t*>(p1a + nt * 8);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (j0 + nt * 8 + tig * 2 < Lk) {
            bh0[nt] = *reinterpret_cast<const uint32_t*>(p0a + nt * 8);
            bh1[nt] = *reinterpret_cast<const uint32_t*>(p1a + nt * 8);
          } else { bh0[nt] = 0u; bh1[nt] = 0u; }
        }
      }
      const half* p0b = bRow0Base[0] + j1;
      const half* p1b = bRow1Base[0] + j1;
      if (full1) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          bh0[4 + nt] = *reinterpret_cast<const uint32_t*>(p0b + nt * 8);
          bh1[4 + nt] = *reinterpret_cast<const uint32_t*>(p1b + nt * 8);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (j1 + nt * 8 + tig * 2 < Lk) {
            bh0[4 + nt] = *reinterpret_cast<const uint32_t*>(p0b + nt * 8);
            bh1[4 + nt] = *reinterpret_cast<const uint32_t*>(p1b + nt * 8);
          } else { bh0[4 + nt] = 0u; bh1[4 + nt] = 0u; }
        }
      }

      float s[NT8][4];
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) { s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f; }
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0][0], ka[c][0], ka[c][1]);
        mma16816f32(s[nt], qa[0][1], ka[c][2], ka[c][3]);
      }

#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const float2 b0 = __half22float2(v2AsH2(bh0[nt]));
        const float2 b1 = __half22float2(v2AsH2(bh1[nt]));
        bool okA, okB;
        if constexpr (HAS_MASK) {
          const uint32_t mb = (nt < 4) ? mLo : mHi;
          const int bit = (nt & 3) * 8 + tig * 2;
          okA = ((mb >> bit) & 1u) != 0u;
          okB = ((mb >> (bit + 1)) & 1u) != 0u;
        } else {
          const int jA = ((nt < 4) ? j0 : j1) + (nt & 3) * 8 + tig * 2;
          okA = jA < Lk;
          okB = (jA + 1) < Lk;
        }
        s[nt][0] = okA ? (s[nt][0] + b0.x) : -INFINITY;
        s[nt][1] = okB ? (s[nt][1] + b0.y) : -INFINITY;
        s[nt][2] = okA ? (s[nt][2] + b1.x) : -INFINITY;
        s[nt][3] = okB ? (s[nt][3] + b1.y) : -INFINITY;
      }

      float mx0 = fmaxf(s[0][0], s[0][1]);
      float mx1 = fmaxf(s[0][2], s[0][3]);
#pragma unroll
      for (int nt = 1; nt < NT8; ++nt) {
        mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

      const float mNew0 = fmaxf(m0, mx0);
      const float mNew1 = fmaxf(m1, mx1);
      const bool r0 = (m0 != -INFINITY) && (mNew0 != m0);
      const bool r1 = (m1 != -INFINITY) && (mNew1 != m1);
      if (__any_sync(0xffffffffu, r0 || r1)) {
        const float alpha0 = r0 ? exp2f(m0 - mNew0) : 1.f;
        const float alpha1 = r1 ? exp2f(m1 - mNew1) : 1.f;
        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          o[et][0] *= alpha0; o[et][1] *= alpha0;
          o[et][2] *= alpha1; o[et][3] *= alpha1;
        }
      }
      m0 = mNew0;
      m1 = mNew1;
      const float mSafe0 = (m0 == -INFINITY) ? 0.f : m0;
      const float mSafe1 = (m1 == -INFINITY) ? 0.f : m1;

      __half2 pSumH0 = __float2half2_rn(0.f);
      __half2 pSumH1 = __float2half2_rn(0.f);
#pragma unroll
      for (int t = 0; t < NK16; ++t) {
        const int vRow = t * 16 + vRowBase;
        uint32_t va0[4], va1[4];
        ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        const int nA = 2 * t;
        const int nB = 2 * t + 1;
        uint32_t pa[4];
        const uint32_t d0 = v2AsU32(__float22half2_rn(make_float2(s[nA][0] - mSafe0, s[nA][1] - mSafe0)));
        const uint32_t d1 = v2AsU32(__float22half2_rn(make_float2(s[nA][2] - mSafe1, s[nA][3] - mSafe1)));
        const uint32_t d2 = v2AsU32(__float22half2_rn(make_float2(s[nB][0] - mSafe0, s[nB][1] - mSafe0)));
        const uint32_t d3 = v2AsU32(__float22half2_rn(make_float2(s[nB][2] - mSafe1, s[nB][3] - mSafe1)));
        pa[0] = v2Ex2HwH2(d0);
        pa[1] = v2Ex2HwH2(d1);
        pa[2] = v2Ex2Poly3H2(d2);
        pa[3] = v2Ex2Poly3H2(d3);
        pSumH0 = __hadd2(pSumH0, __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1 = __hadd2(pSumH1, __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
        mma16816f32(o[0], pa, va0[0], va0[1]);
        mma16816f32(o[1], pa, va0[2], va0[3]);
        mma16816f32(o[2], pa, va1[0], va1[1]);
        mma16816f32(o[3], pa, va1[2], va1[3]);
      }
      const float2 ps0f = __half22float2(pSumH0);
      const float2 ps1f = __half22float2(pSumH1);
      float pSum0 = ps0f.x + ps0f.y;
      float pSum1 = ps1f.x + ps1f.y;
      pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 1);
      pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 2);
      pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 1);
      pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 2);
      l0 += pSum0;
      l1 += pSum1;

      if (slab + 1 < NUM_SLABS) {
        if constexpr (STAGES == 2) {
          if (slab + 2 < NUM_SLABS) {
            __syncthreads();
            const uint32_t pkSt = smBase + (uint32_t)(cur * STAGE_HALF * 2);
            const uint32_t pvSt = pkSt + (uint32_t)(KV_HALF * 2);
            spStageSlab64<NT, HAS_MASK>(pkSt, pvSt, maskBitsS[cur], kbPtr, vbPtr, maskBatch, ldk, ldv,
                                        blkIdxS[2 * (slab + 2)], blkIdxS[2 * (slab + 2) + 1], Lk, tid);
            v2CpAsyncCommit();
            v2CpAsyncWait<1>();
          } else {
            v2CpAsyncWait<0>();
          }
          __syncthreads();
          cur ^= 1;
        } else {
          if (slab + 2 < NUM_SLABS) v2CpAsyncWait<1>();
          else v2CpAsyncWait<0>();
          __syncthreads();
          cur = (cur + 1 == 3) ? 0 : (cur + 1);
        }
      }
    }

    const bool hasG = (p.g != nullptr);
    const bool outHalf = (p.oH != nullptr);
    const float qNan = __int_as_float(0x7fc00000);
    const bool bad0 = isnan(m0) || (isinf(m0) && m0 > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(m1) || (isinf(m1) && m1 > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    const int i0 = q0 + warp * 16 + g;
    const int i1 = i0 + 8;
    if (i0 < Lq) {
      const half* g0 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)h * 32) : nullptr;
      half* oh0  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 32) : nullptr;
      float* of0 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 32);
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = bad0 ? qNan : (o[et][0] * inv0);
        float v1 = bad0 ? qNan : (o[et][1] * inv0);
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
      }
    }
    if (i1 < Lq) {
      const half* g1 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)h * 32) : nullptr;
      half* oh1  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 32) : nullptr;
      float* of1 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 32);
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = bad1 ? qNan : (o[et][2] * inv1);
        float v1 = bad1 ? qNan : (o[et][3] * inv1);
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
      }
    }
  }
#else
  (void)p; (void)kBlk; (void)kRad; (void)bMax; (void)nqBlk; (void)nkBlk;
#endif  // __CUDA_ARCH__ >= 800
}

LF_OFOLD_FLASH80_INLINE bool readySparse() {
  static LF_TLS int state = -1;
  if (state >= 0) return state == 1;
  if (capturingNow()) return false;
  cudaFuncAttributes a{};
#if LF_OFOLD_FLASH80_HACC
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80Sparse32K<true, SP_MT_HACC, SP_STAGES, SP_NK_KEEP, true>);
#else
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80Sparse32K<false, 1, SP_STAGES, SP_NK_KEEP, true>);
#endif
  if (err != cudaSuccess) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  state = (a.ptxVersion >= 80) ? 1 : 0;
  return state == 1;
}

template <bool HAS_MASK>
LF_OFOLD_FLASH80_INLINE bool tryLaunchSparse32(const AttnP16& p) {
  if (!sparseAllowed()) return false;
  if (p.D != 32 || p.Lq < LF_OFOLD_FLASH80_SPARSE_MIN_N || p.Lk < LF_OFOLD_FLASH80_SPARSE_MIN_N) return false;
  const int nkBlk = (p.Lk + SP_KB - 1) / SP_KB;
  if (nkBlk <= SP_NK_KEEP || nkBlk > SP_MAX_NK_BLK) return false;
  if (p.bP <= 0 || p.bP * p.H > 65535) return false;
  if (!readySparse()) return false;

#if LF_OFOLD_FLASH80_HACC
  constexpr int SP_QB = 64 * SP_MT_HACC;
#else
  constexpr int SP_QB = 64;
#endif
  const int nqBlk = (p.Lq + SP_QB - 1) / SP_QB;
  const size_t nKBlk = (size_t)p.B * (size_t)p.H * (size_t)nkBlk;
  const size_t nBiasBlk = (size_t)p.bP * (size_t)p.H * (size_t)nqBlk * (size_t)nkBlk;
  half* kBlk = ofo::tmp<half>(nKBlk * 32);
  float* kRad = ofo::tmp<float>(nKBlk);
  float* bMax = ofo::tmp<float>(nBiasBlk);

  dim3 gridK(nkBlk, p.B, 1);
#if LF_OFOLD_FLASH80_V4
  if (p.H == 4) {
    sparsePoolKV4K<HAS_MASK><<<gridK, 128, 0, STREAM>>>(
        p.k, p.v, p.mask, kBlk, kRad, p.B, p.Lk, p.ldk, p.ldv, p.mP, p.mB, nkBlk);
  } else
#endif
  {
    sparsePoolKVK<HAS_MASK><<<gridK, 128, 0, STREAM>>>(
        p.k, p.v, p.mask, kBlk, kRad, p.B, p.Lk, p.H, p.ldk, p.ldv, p.mP, p.mB, nkBlk);
  }

  dim3 gridB(nkBlk, nqBlk, p.bP * p.H);
  sparseAggBiasK<SP_QB><<<gridB, 32, 0, STREAM>>>(
      p.biasH, bMax, p.H, p.Lq, p.Lk, p.bB, p.bH, p.bQ, nqBlk, nkBlk);

#if LF_OFOLD_FLASH80_W6
  dim3 gridS((unsigned)nqBlk * (unsigned)p.B, (unsigned)p.H, 1u);
#else
  dim3 gridS(p.B, nqBlk, p.H);
#endif
#if LF_OFOLD_FLASH80_HACC
  ofoldFlash80Sparse32K<true, SP_MT_HACC, SP_STAGES, SP_NK_KEEP, HAS_MASK><<<gridS, 128, 0, STREAM>>>(p, kBlk, kRad, bMax, nqBlk, nkBlk);
#else
  ofoldFlash80Sparse32K<false, 1, SP_STAGES, SP_NK_KEEP, HAS_MASK><<<gridS, 128, 0, STREAM>>>(p, kBlk, kRad, bMax, nqBlk, nkBlk);
#endif

  ofo::fr(bMax);
  ofo::fr(kRad);
  ofo::fr(kBlk);
  return true;
}

#endif  // LF_OFOLD_FLASH80_SPARSE

#if LF_OFOLD_FLASH80_V4
// ============================================================================
// Move-37 V4 Dedicated One-Shot Zero-Loop LocalAtom FlashAttention (D == 64, Lq <= 32, Lk <= 128):
//   - Immediately launches cp.async for ALL K[0..127] (16 KB) + V[0..63] (8 KB) at cycle 0
//     while Q (4 KB) + 128-bit mask are loaded in parallel into aliased smemV1.
//   - Launches cp.async for V[64..127] (8 KB) right after ldsm4(Q), then waits ONLY for K.
//   - Single-pass EXACT global softmax over all 128 keys with ZERO online rescaling, overlapping
//     exp2/pSum computation behind V0/V1 arrival.
//   - Sample-inner L2 grid (ns, H, nw) keeps biasH[w,h] (8 KB) & mask[w] 100% L2-resident across NS!
//   - 32.0 KB SMEM -> 5 CTAs/SM on 164 KB sm_80, 0 B stack/spills, strict NaN/Inf propagation.
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool FULL>
__device__ __forceinline__ void v4StageOne64x64(
    uint32_t dstBase, const half* __restrict__ srcBase, long long ld, int j0, int Lk, int tid) {
  const int r0 = tid >> 2;  // 0..15 (64 threads -> 16 rows/iter x 4 iters = 64 rows)
  const int c8 = tid & 3;   // 0..3
  constexpr uint32_t planeOff = (uint32_t)(64 * 32 * 2);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 16;
    const uint32_t offA = (uint32_t)(offA32(r, c8) * 2);
    if constexpr (FULL) {
      const half* row = srcBase + (size_t)(j0 + r) * (size_t)ld;
      v2CpAsync16Full(dstBase + offA, row + c8 * 8);
      v2CpAsync16Full(dstBase + planeOff + offA, row + (32 + c8 * 8));
    } else {
      const int jr = j0 + r;
      const bool ok = jr < Lk;
      const half* row = srcBase + (size_t)(ok ? jr : (Lk - 1)) * (size_t)ld;
      v2CpAsync16Pred(dstBase + offA, row + c8 * 8, ok);
      v2CpAsync16Pred(dstBase + planeOff + offA, row + (32 + c8 * 8), ok);
    }
  }
}
#endif

// Explicit template arguments (bool, bool) and explicit ofoldFlash80::AttnP16 for CUDA 12.8 cudafe++.
template <bool USE_HACC, bool HAS_MASK>
__global__ void __launch_bounds__(64, 4)
localAtomFlash80K(ofoldFlash80::AttnP16 p, int nw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) half smemK0[64 * 64];  // 8,192 B
  __shared__ __align__(16) half smemK1[64 * 64];  // 8,192 B
  __shared__ __align__(16) half smemV0[64 * 64];  // 8,192 B
  __shared__ __align__(16) half smemV1[64 * 64];  // 8,192 B (Q prologue [0..4095 B], then V[64..127])
  __shared__ uint32_t maskBitsS[4];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int s = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int w = (int)blockIdx.z;
  const int b = s * nw + w;

  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;
  const half* kb = p.k + (size_t)b * (size_t)Lk * (size_t)ldk + (size_t)h * 64;
  const half* vb = p.v + (size_t)b * (size_t)Lk * (size_t)ldv + (size_t)h * 64;

  const uint32_t smK0 = sptr(smemK0);
  const uint32_t smK1 = sptr(smemK1);
  const uint32_t smV0 = sptr(smemV0);
  const uint32_t smV1 = sptr(smemV1);

  // 1) Cycle-0 asynchronous prefetch: launch ALL K[0..127] (group 0) and V[0..63] (group 1) immediately!
  const bool fullK = (Lk == 128);
  if (fullK) {
    v4StageOne64x64<true>(smK0, kb, ldk, 0, Lk, tid);
    v4StageOne64x64<true>(smK1, kb, ldk, 64, Lk, tid);
    v2CpAsyncCommit();
    v4StageOne64x64<true>(smV0, vb, ldv, 0, Lk, tid);
    v2CpAsyncCommit();
  } else {
    if (Lk >= 64) v4StageOne64x64<true>(smK0, kb, ldk, 0, Lk, tid);
    else v4StageOne64x64<false>(smK0, kb, ldk, 0, Lk, tid);
    v4StageOne64x64<false>(smK1, kb, ldk, 64, Lk, tid);
    v2CpAsyncCommit();
    if (Lk >= 64) v4StageOne64x64<true>(smV0, vb, ldv, 0, Lk, tid);
    else v4StageOne64x64<false>(smV0, vb, ldv, 0, Lk, tid);
    v2CpAsyncCommit();
  }

  // 2) Overlapped Q prologue (into smemV1) + 128-bit key mask ballot while K & V0 stream from HBM.
  const float scaleLog2e = rsqrtf(64.f) * kLog2e;
  const half* qb = p.q + (size_t)b * (size_t)Lq * (size_t)p.ldq + (size_t)h * 64;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * 64) : nullptr;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 64;
    const int r = idx >> 3;      // 0..31
    const int c8 = idx & 7;      // 0..7
    const int col = c8 * 8;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (r < Lq) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)r * (size_t)p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(smemV1 + v2SwizElem8<64>(r, c8, 32)) = packed;
  }
  if constexpr (HAS_MASK) {
    const float* maskBatch = p.mask + (long long)(b % p.mP) * p.mB;
    const int jA = warp * 64 + lane;
    const int jB = jA + 32;
    const uint32_t bA = __ballot_sync(0xffffffffu, (jA < Lk) && (maskBatch[jA] != 0.f));
    const uint32_t bB = __ballot_sync(0xffffffffu, (jB < Lk) && (maskBatch[jB] != 0.f));
    if (lane == 0) {
      maskBitsS[warp * 2 + 0] = bA;
      maskBitsS[warp * 2 + 1] = bB;
    }
  }
  __syncthreads();

  uint32_t qa[4][4];
  {
    const int qr = warp * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[0], smV1 + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[1], smV1 + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    ldsm4(qa[2], smV1 + (uint32_t)((32 * 32 + offA32(qr, c8hi)) * 2));
    ldsm4(qa[3], smV1 + (uint32_t)((32 * 32 + offA32(qr, 2 + c8hi)) * 2));
  }
  __syncthreads();

  // 3) Launch V[64..127] (group 2) into smemV1, then wait ONLY for K[0..127] (group 0)!
  if (fullK) v4StageOne64x64<true>(smV1, vb, ldv, 64, Lk, tid);
  else v4StageOne64x64<false>(smV1, vb, ldv, 64, Lk, tid);
  v2CpAsyncCommit();
  v2CpAsyncWait<2>();
  __syncthreads();

  const int i0 = warp * 16 + g;
  const int i1 = i0 + 8;
  const int i0c = (i0 < Lq) ? i0 : (Lq - 1);
  const int i1c = (i1 < Lq) ? i1 : (Lq - 1);
  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bRow0 = p.biasH + boHead + (long long)i0c * p.bQ + tig * 2;
  const half* bRow1 = p.biasH + boHead + (long long)i1c * p.bQ + tig * 2;

  const uint32_t m0 = HAS_MASK ? maskBitsS[0] : 0xffffffffu;
  const uint32_t m1 = HAS_MASK ? maskBitsS[1] : 0xffffffffu;
  const uint32_t m2 = HAS_MASK ? maskBitsS[2] : 0xffffffffu;
  const uint32_t m3 = HAS_MASK ? maskBitsS[3] : 0xffffffffu;

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  constexpr uint32_t kPlaneOff = (uint32_t)(64 * 32 * 2);

  if constexpr (USE_HACC) {
    // 4A) Pure FP16 one-shot QK^T + split bias prefetch + single-pass global softmax (ZERO online rescaling!).
    uint32_t sh[16][2];
    if (fullK) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
        sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        if (nt * 8 + tig * 2 < Lk) {
          sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
          sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
        } else {
          sh[nt][0] = 0xFC00FC00u;
          sh[nt][1] = 0xFC00FC00u;
        }
      }
    }

    uint32_t ka0[4], ka1[4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
      ldsm4(ka0, smK0 + off);
      ldsm4(ka1, smK0 + kPlaneOff + off);
      v2Mma16816f16(sh[nt], qa[0], ka0[0], ka0[1]);
      v2Mma16816f16(sh[nt], qa[1], ka0[2], ka0[3]);
      v2Mma16816f16(sh[nt], qa[2], ka1[0], ka1[1]);
      v2Mma16816f16(sh[nt], qa[3], ka1[2], ka1[3]);
    }
    if (fullK) {
#pragma unroll
      for (int nt = 8; nt < 16; ++nt) {
        sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
        sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
      }
    } else {
#pragma unroll
      for (int nt = 8; nt < 16; ++nt) {
        if (nt * 8 + tig * 2 < Lk) {
          sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
          sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
        } else {
          sh[nt][0] = 0xFC00FC00u;
          sh[nt][1] = 0xFC00FC00u;
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
      ldsm4(ka0, smK1 + off);
      ldsm4(ka1, smK1 + kPlaneOff + off);
      v2Mma16816f16(sh[8 + nt], qa[0], ka0[0], ka0[1]);
      v2Mma16816f16(sh[8 + nt], qa[1], ka0[2], ka0[3]);
      v2Mma16816f16(sh[8 + nt], qa[2], ka1[0], ka1[1]);
      v2Mma16816f16(sh[8 + nt], qa[3], ka1[2], ka1[3]);
    }

    if constexpr (HAS_MASK) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const uint32_t mb = (nt < 4) ? m0 : ((nt < 8) ? m1 : ((nt < 12) ? m2 : m3));
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
        sh[nt][0] = (sh[nt][0] & keep) | ninf;
        sh[nt][1] = (sh[nt][1] & keep) | ninf;
      }
    } else if (!fullK) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int jA = nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
        sh[nt][0] = (sh[nt][0] & keep) | ninf;
        sh[nt][1] = (sh[nt][1] & keep) | ninf;
      }
    }

    // Exact single-pass global max across all 128 keys -> in-place exp2 overlapped behind V0/V1!
    __half2 x0 = v2AsH2(sh[0][0]), x1 = v2AsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 16; ++nt) {
      x0 = __hmax2_nan(x0, v2AsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, v2AsH2(sh[nt][1]));
    }
    uint32_t mU = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                      v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
    mU = v2AsU32(__hmax2_nan(v2AsH2(mU), v2AsH2(__shfl_xor_sync(0xffffffffu, mU, 1))));
    mU = v2AsU32(__hmax2_nan(v2AsH2(mU), v2AsH2(__shfl_xor_sync(0xffffffffu, mU, 2))));
    const __half2 mxh = v2AsH2(mU);
    uint32_t mSafeU = mU;
    if ((mSafeU & 0xffffu) == 0xFC00u) mSafeU &= 0xffff0000u;
    if ((mSafeU >> 16) == 0xFC00u)     mSafeU &= 0x0000ffffu;
    const __half2 hm0 = v2AsH2(__byte_perm(mSafeU, mSafeU, 0x1010u));
    const __half2 hm1 = v2AsH2(__byte_perm(mSafeU, mSafeU, 0x3232u));

    __half2 lsH0 = v2AsH2(0u), lsH1 = v2AsH2(0u);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      sh[nt][0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[nt][0]), hm0)));
      sh[nt][1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[nt][1]), hm1)));
      lsH0 = __hadd2(lsH0, v2AsH2(sh[nt][0]));
      lsH1 = __hadd2(lsH1, v2AsH2(sh[nt][1]));
    }

    uint32_t o[8][2];
#pragma unroll
    for (int et = 0; et < 8; ++et) { o[et][0] = 0u; o[et][1] = 0u; }

    // 5A) Single merged wait for V[0..127] (both V0 & V1 overlapped behind QK^T + softmax; saves 1 BAR.SYNC!)
    v2CpAsyncWait<0>();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, smV0 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, smV0 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, smV0 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, smV0 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[2 * t][0], sh[2 * t][1], sh[2 * t + 1][0], sh[2 * t + 1][1]};
      v2Mma16816f16(o[0], pa, va0[0], va0[1]);
      v2Mma16816f16(o[1], pa, va0[2], va0[3]);
      v2Mma16816f16(o[2], pa, va1[0], va1[1]);
      v2Mma16816f16(o[3], pa, va1[2], va1[3]);
      v2Mma16816f16(o[4], pa, vb0[0], vb0[1]);
      v2Mma16816f16(o[5], pa, vb0[2], vb0[3]);
      v2Mma16816f16(o[6], pa, vb1[0], vb1[1]);
      v2Mma16816f16(o[7], pa, vb1[2], vb1[3]);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, smV1 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, smV1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, smV1 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, smV1 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[8 + 2 * t][0], sh[8 + 2 * t][1], sh[8 + 2 * t + 1][0], sh[8 + 2 * t + 1][1]};
      v2Mma16816f16(o[0], pa, va0[0], va0[1]);
      v2Mma16816f16(o[1], pa, va0[2], va0[3]);
      v2Mma16816f16(o[2], pa, va1[0], va1[1]);
      v2Mma16816f16(o[3], pa, va1[2], va1[3]);
      v2Mma16816f16(o[4], pa, vb0[0], vb0[1]);
      v2Mma16816f16(o[5], pa, vb0[2], vb0[3]);
      v2Mma16816f16(o[6], pa, vb1[0], vb1[1]);
      v2Mma16816f16(o[7], pa, vb1[2], vb1[3]);
    }

    // 7A) Normalize + fused sigmoid(gH) epilogue with strict Rule-1 NaN/Inf propagation.
    const float2 l0f = __half22float2(lsH0);
    const float2 l1f = __half22float2(lsH1);
    float l0 = l0f.x + l0f.y;
    float l1 = l1f.x + l1f.y;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float2 mf = __half22float2(mxh);
    const float qNan = __int_as_float(0x7fc00000);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    const bool hasG = (p.g != nullptr);
    const bool outHalf = (p.oH != nullptr);

    if (i0 < Lq) {
      const half* g0 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)h * 64) : nullptr;
      half* oh0  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64) : nullptr;
      float* of0 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 ov = __half22float2(v2AsH2(o[et][0]));
        float v0 = bad0 ? qNan : (ov.x * inv0);
        float v1 = bad0 ? qNan : (ov.y * inv0);
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
      }
    }
    if (i1 < Lq) {
      const half* g1 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)h * 64) : nullptr;
      half* oh1  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64) : nullptr;
      float* of1 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 ov = __half22float2(v2AsH2(o[et][1]));
        float v0 = bad1 ? qNan : (ov.x * inv1);
        float v1 = bad1 ? qNan : (ov.y * inv1);
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
      }
    }
  } else {
    // 4B) Exact FP32-accum one-shot QK^T + single-pass global softmax + 50/50 ex2/ex2Poly3H2 (ZERO rescaling!).
    float s[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f; }
    uint32_t ka0[4], ka1[4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
      ldsm4(ka0, smK0 + off);
      ldsm4(ka1, smK0 + kPlaneOff + off);
      mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
      mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
      mma16816f32(s[nt], qa[2], ka1[0], ka1[1]);
      mma16816f32(s[nt], qa[3], ka1[2], ka1[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
      ldsm4(ka0, smK1 + off);
      ldsm4(ka1, smK1 + kPlaneOff + off);
      mma16816f32(s[8 + nt], qa[0], ka0[0], ka0[1]);
      mma16816f32(s[8 + nt], qa[1], ka0[2], ka0[3]);
      mma16816f32(s[8 + nt], qa[2], ka1[0], ka1[1]);
      mma16816f32(s[8 + nt], qa[3], ka1[2], ka1[3]);
    }

    if (fullK) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const float2 b0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow0 + nt * 8)));
        const float2 b1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow1 + nt * 8)));
        s[nt][0] += b0.x; s[nt][1] += b0.y;
        s[nt][2] += b1.x; s[nt][3] += b1.y;
        if constexpr (HAS_MASK) {
          const uint32_t mb = (nt < 4) ? m0 : ((nt < 8) ? m1 : ((nt < 12) ? m2 : m3));
          const int bit = (nt & 3) * 8 + tig * 2;
          const bool okA = ((mb >> bit) & 1u) != 0u;
          const bool okB = ((mb >> (bit + 1)) & 1u) != 0u;
          s[nt][0] = okA ? s[nt][0] : -INFINITY;
          s[nt][1] = okB ? s[nt][1] : -INFINITY;
          s[nt][2] = okA ? s[nt][2] : -INFINITY;
          s[nt][3] = okB ? s[nt][3] : -INFINITY;
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int jA = nt * 8 + tig * 2;
        bool okA, okB;
        if constexpr (HAS_MASK) {
          const uint32_t mb = (nt < 4) ? m0 : ((nt < 8) ? m1 : ((nt < 12) ? m2 : m3));
          const int bit = (nt & 3) * 8 + tig * 2;
          okA = ((mb >> bit) & 1u) != 0u;
          okB = ((mb >> (bit + 1)) & 1u) != 0u;
        } else {
          okA = jA < Lk;
          okB = (jA + 1) < Lk;
        }
        if (okA || okB) {
          const float2 b0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow0 + nt * 8)));
          const float2 b1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bRow1 + nt * 8)));
          s[nt][0] = okA ? (s[nt][0] + b0.x) : -INFINITY;
          s[nt][1] = okB ? (s[nt][1] + b0.y) : -INFINITY;
          s[nt][2] = okA ? (s[nt][2] + b1.x) : -INFINITY;
          s[nt][3] = okB ? (s[nt][3] + b1.y) : -INFINITY;
        } else {
          s[nt][0] = -INFINITY; s[nt][1] = -INFINITY;
          s[nt][2] = -INFINITY; s[nt][3] = -INFINITY;
        }
      }
    }

    float mx0 = fmaxf(s[0][0], s[0][1]);
    float mx1 = fmaxf(s[0][2], s[0][3]);
#pragma unroll
    for (int nt = 1; nt < 16; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mSafe0 = (mx0 == -INFINITY) ? 0.f : mx0;
    const float mSafe1 = (mx1 == -INFINITY) ? 0.f : mx1;

    // Precompute all 16 exp2 half2 pairs & pSum while V0/V1 finish arriving -> s[16][4] is now DEAD!
    uint32_t pH[16][2];
    __half2 pSumH0 = __float2half2_rn(0.f);
    __half2 pSumH1 = __float2half2_rn(0.f);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      const uint32_t d0 = v2AsU32(__float22half2_rn(make_float2(s[nA][0] - mSafe0, s[nA][1] - mSafe0)));
      const uint32_t d1 = v2AsU32(__float22half2_rn(make_float2(s[nA][2] - mSafe1, s[nA][3] - mSafe1)));
      const uint32_t d2 = v2AsU32(__float22half2_rn(make_float2(s[nB][0] - mSafe0, s[nB][1] - mSafe0)));
      const uint32_t d3 = v2AsU32(__float22half2_rn(make_float2(s[nB][2] - mSafe1, s[nB][3] - mSafe1)));
      pH[nA][0] = v2Ex2HwH2(d0);
      pH[nA][1] = v2Ex2HwH2(d1);
      pH[nB][0] = v2Ex2Poly3H2(d2);
      pH[nB][1] = v2Ex2Poly3H2(d3);
      pSumH0 = __hadd2(pSumH0, __hadd2(v2AsH2(pH[nA][0]), v2AsH2(pH[nB][0])));
      pSumH1 = __hadd2(pSumH1, __hadd2(v2AsH2(pH[nA][1]), v2AsH2(pH[nB][1])));
    }

    float o[8][4];
#pragma unroll
    for (int et = 0; et < 8; ++et) { o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f; }

    v2CpAsyncWait<0>();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, smV0 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, smV0 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, smV0 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, smV0 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {pH[2 * t][0], pH[2 * t][1], pH[2 * t + 1][0], pH[2 * t + 1][1]};
      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);
      mma16816f32(o[4], pa, vb0[0], vb0[1]);
      mma16816f32(o[5], pa, vb0[2], vb0[3]);
      mma16816f32(o[6], pa, vb1[0], vb1[1]);
      mma16816f32(o[7], pa, vb1[2], vb1[3]);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, smV1 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, smV1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, smV1 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, smV1 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {pH[8 + 2 * t][0], pH[8 + 2 * t][1], pH[8 + 2 * t + 1][0], pH[8 + 2 * t + 1][1]};
      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);
      mma16816f32(o[4], pa, vb0[0], vb0[1]);
      mma16816f32(o[5], pa, vb0[2], vb0[3]);
      mma16816f32(o[6], pa, vb1[0], vb1[1]);
      mma16816f32(o[7], pa, vb1[2], vb1[3]);
    }

    const float2 ps0f = __half22float2(pSumH0);
    const float2 ps1f = __half22float2(pSumH1);
    float l0 = ps0f.x + ps0f.y;
    float l1 = ps1f.x + ps1f.y;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
    const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);
    const bool hasG = (p.g != nullptr);
    const bool outHalf = (p.oH != nullptr);

    if (i0 < Lq) {
      const half* g0 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)h * 64) : nullptr;
      half* oh0  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64) : nullptr;
      float* of0 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = o[et][0] * inv0;
        float v1 = o[et][1] * inv0;
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh0 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
      }
    }
    if (i1 < Lq) {
      const half* g1 = hasG ? (p.g + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)h * 64) : nullptr;
      half* oh1  = outHalf ? (p.oH + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64) : nullptr;
      float* of1 = outHalf ? nullptr : (p.oF + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64);
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = o[et][2] * inv1;
        float v1 = o[et][3] * inv1;
        if (hasG) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
          v0 *= v2SigmF(gf.x);
          v1 *= v2SigmF(gf.y);
        }
        if (outHalf) *reinterpret_cast<__half2*>(oh1 + c) = __float22half2_rn(make_float2(v0, v1));
        else *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
      }
    }
  }
#else
  (void)p; (void)nw;
#endif  // __CUDA_ARCH__ >= 800
}
#endif  // LF_OFOLD_FLASH80_V4

#if LF_OFOLD_FLASH80_W6

// ============================================================================
// Move-37 Wave-6D Flash80 Suite (-DLF_OFOLD_FLASH80_W6=1, default 0):
//   1) Exact 16-bit D=32: ofoldFlash80V2RR2K (64KB 2-stage RR=2 BQ=128 BK=64
//      shared-bias cp.async + ldsm4, FP16 QK^T, exact FP32 PV, lazy hRise=4.0
//      exact exp2f rescale, 37.5% <=1-ULP w6Ex2Deg3 DualPipe-Exp2, cp.async G
//      + coalesced STG.128 O epilogue). 2 CTAs/SM = 16 warps/SM on 164KB sm_80.
//   2) Max D=32: ofoldFlash80HaccRR2K (same 64KB RR=2 shared-bias architecture,
//      HMMA.16816.F16 QK^T & PV, 2-op v2Ex2Fast0344, fused w6MmaPairAccLsum,
//      optional CERT_TAU>0 W6CertTileMap + __hgeu2 QK-certified tile skipping
//      + Rule-1 SMEM V finite check).
//   3) Exact & Max D=48 (and D=32 fallback): ofoldFlash80V2W6K / ofoldFlash80HaccW6K
//      (peeled full/tail loop, SMEM-staged biasH for WARPS=2 MT=1 32KB 5c/SM,
//      w6Ex2Deg3 DualPipe-Exp2, coalesced STG.128 O, optional CERT_TAU for HaccW6K).
//   4) LocalAtom D=64: localAtomFlash80W6K (24KB 3-slab -> 6 CTAs/SM = 12w/SM,
//      (H, ns, nw) DRAM-coalesced grid, cp.async G + STG.128 O, Exact FP16 QK^T
//      + exact FP32 PV + 37.5% w6Ex2Deg3 DualPipe-Exp2).
// ============================================================================

struct W6CertTileMap {
  uint32_t packed;  // bits 0..9: d0, bits 10..19: s2+1 (0=unused), bits 20..29: s3+1 (0=unused)

  __host__ __device__ __forceinline__ void init(int qb, int nf, uint16_t seed0, uint16_t seed1) {
    const int d0 = (2 * qb < nf) ? (2 * qb) : (nf - 1);
    const int d1 = (d0 + 1 < nf) ? (d0 + 1) : 0;
    const int q2 = (d0 + 2 < nf) ? (d0 + 2) : (d0 + 2 - nf);
    const int q3 = (d0 + 3 < nf) ? (d0 + 3) : (d0 + 3 - nf);
    int a = ((int)seed0 < nf && (int)seed0 != d0 && (int)seed0 != d1) ? (int)seed0 : -1;
    int b = ((int)seed1 < nf && (int)seed1 != d0 && (int)seed1 != d1 && (int)seed1 != a) ? (int)seed1 : -1;
    int s2 = -1, s3 = -1;
    if (a == q2) {
      if (b >= 0 && b != q3) s3 = b;
    } else if (a == q3) {
      if (b >= 0 && b != q2) s2 = b;
    } else if (b == q2) {
      if (a >= 0) s3 = a;
    } else if (b == q3) {
      if (a >= 0) s2 = a;
    } else {
      s2 = a;
      s3 = b;
    }
    packed = ((uint32_t)d0 & 0x3FFu)
           | (((uint32_t)(s2 + 1) & 0x3FFu) << 10)
           | (((uint32_t)(s3 + 1) & 0x3FFu) << 20);
  }

  __host__ __device__ __forceinline__ int at(int step, int nf) const {
    const int d0 = (int)(packed & 0x3FFu);
    const int s2 = (int)((packed >> 10) & 0x3FFu) - 1;
    const int s3 = (int)((packed >> 20) & 0x3FFu) - 1;
    const int p2 = (d0 + 2 < nf) ? (d0 + 2) : (d0 + 2 - nf);
    const int p3 = (d0 + 3 < nf) ? (d0 + 3) : (d0 + 3 - nf);
    int kb = d0 + step;
    if (kb >= nf) kb -= nf;
    if (s2 >= 0) kb = (kb == p2) ? s2 : ((kb == s2) ? p2 : kb);
    if (s3 >= 0) kb = (kb == p3) ? s3 : ((kb == s3) ? p3 : kb);
    return kb;
  }
};

// 1-Sync Shared-Bias Top-2 Non-Diagonal Seed Finder (portable sm_75/80/86, 96 B SMEM, 0 B spills).
__global__ void __launch_bounds__(256, 2)
ofoldCertBiasSeedK(const half* __restrict__ biasH, long long bH, long long bQ,
                   uint16_t* __restrict__ seedOut, int Lq, int Lk, int H) {
  if constexpr (skipW6) LF_TRAP
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int nq = (Lq + 127) >> 7;
  if (qb >= nq || h >= H) return;

  const int nFull = Lk >> 6;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int q0 = qb << 7;
  const int diag0 = (2 * qb < nFull) ? (2 * qb) : (nFull - 1);
  const int diag1 = (diag0 + 1 < nFull) ? (diag0 + 1) : 0;

  const half* biasHead = biasH + (long long)h * bH;
  const int rBase = lane >> 3;
  const int col8 = (lane & 7) << 3;

  float bestV0 = -1e30f, bestV1 = -1e30f;
  uint16_t bestK0 = 0xFFFFu, bestK1 = 0xFFFFu;

  for (int kb = warp; kb < nFull; kb += 8) {
    if (kb == diag0 || kb == diag1) continue;
    const int k0 = (kb << 6) + col8;
    float tmax = -1e30f;
    for (int s = 0; s < 32; ++s) {
      const int qi = q0 + rBase + (s << 2);
      if (qi < Lq) {
        const uint4 v = *reinterpret_cast<const uint4*>(biasHead + (long long)qi * bQ + k0);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ws[i]));
          if (isfinite(f2.x)) tmax = fmaxf(tmax, f2.x);
          if (isfinite(f2.y)) tmax = fmaxf(tmax, f2.y);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    if (lane == 0) {
      if (tmax > bestV0) {
        bestV1 = bestV0; bestK1 = bestK0;
        bestV0 = tmax;   bestK0 = (uint16_t)kb;
      } else if (tmax > bestV1) {
        bestV1 = tmax;   bestK1 = (uint16_t)kb;
      }
    }
  }

  __shared__ float sVal[16];
  __shared__ uint16_t sKey[16];
  if (lane == 0) {
    sVal[warp * 2 + 0] = bestV0;
    sKey[warp * 2 + 0] = bestK0;
    sVal[warp * 2 + 1] = bestV1;
    sKey[warp * 2 + 1] = bestK1;
  }
  __syncthreads();

  if (tid == 0) {
    float gV0 = -1e30f, gV1 = -1e30f;
    uint16_t gK0 = 0xFFFFu, gK1 = 0xFFFFu;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float v = sVal[i];
      const uint16_t k = sKey[i];
      if (k == 0xFFFFu) continue;
      if (v > gV0) {
        gV1 = gV0; gK1 = gK0;
        gV0 = v;   gK0 = k;
      } else if (v > gV1) {
        gV1 = v;   gK1 = k;
      }
    }
    const size_t outIdx = ((size_t)h * (size_t)nq + (size_t)qb) * 2u;
    seedOut[outIdx + 0u] = gK0;
    seedOut[outIdx + 1u] = gK1;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool ANTI_CSE>
__device__ __forceinline__ void w6DecodeRR2(int numRP, int Lq, int& rp, int& q0, int& h) {
  constexpr int RPG = 8;
  unsigned bx = blockIdx.x, by = blockIdx.y;
  if constexpr (ANTI_CSE) {
    asm volatile("" : "+r"(bx), "+r"(by));
  }
  const int nqBlk = (Lq + 127) >> 7;
  const int stripSz = RPG * nqBlk;
  const int strip = (int)bx / stripSz;
  const int rem = (int)bx - strip * stripSz;
  const int rp0 = strip * RPG;
  const int curG = (numRP - rp0 < RPG) ? (numRP - rp0) : RPG;
  const int qb = rem / curG;
  rp = rp0 + (rem - qb * curG);
  q0 = qb << 7;
  h = (int)by;
}

template <bool FULL>
__device__ __forceinline__ void w6StageOne64x64(
    uint32_t dstBase, const half* __restrict__ srcBase, long long ld, int j0, int Lk, int tid) {
  const int r0 = tid >> 2;
  const int c8 = tid & 3;
  constexpr uint32_t planeOff = (uint32_t)(64 * 32 * 2);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 16;
    const uint32_t offA = (uint32_t)(offA32(r, c8) * 2);
    if constexpr (FULL) {
      const half* row = srcBase + (size_t)(j0 + r) * (size_t)ld;
      v2CpAsync16Full(dstBase + offA, row + c8 * 8);
      v2CpAsync16Full(dstBase + planeOff + offA, row + (32 + c8 * 8));
    } else {
      const int jr = j0 + r;
      const bool ok = jr < Lk;
      const half* row = srcBase + (size_t)(ok ? jr : (Lk - 1)) * (size_t)ld;
      v2CpAsync16Pred(dstBase + offA, row + c8 * 8, ok);
      v2CpAsync16Pred(dstBase + planeOff + offA, row + (32 + c8 * 8), ok);
    }
  }
}
#endif

// ============================================================================
// 1) Exact 16-bit 64 KB RR=2 Shared-Bias D=32 Kernel (2 CTAs/SM = 16w/SM on sm_80)
//    FP16 HMMA QK^T directly on SMEM-staged biasH (4x less bias traffic) +
//    Exact FP32 HMMA PV + lazy hRise=4.0 exact exp2f rescale + 37.5% <=1-ULP
//    w6Ex2Deg3 DualPipe-Exp2 + overlapped cp.async G + coalesced STG.128 O!
// ============================================================================
template <bool HAS_MASK>
__global__ void __launch_bounds__(256, 2)
ofoldFlash80V2RR2K(ofoldFlash80::AttnP16 p) {
  if constexpr (skipW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, RR = 2, MT = 2, BK = 64, BQ = 128;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);  // 16,384 B
  constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK * 2);          // 16,384 B
  constexpr uint32_t STAGE    = KV_BYTES + B_BYTES;               // 32,768 B
  static_assert(2 * STAGE == 65536, "64 KB exact 2-stage SMEM");
  extern __shared__ __align__(16) unsigned char dynSmem[];
  __shared__ uint32_t maskBitsS[2][RR][2];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7;
  const int tr = tid & 127;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const uint32_t smBase = sptr(dynSmem);

  const int numRP = (p.B + 1) >> 1;
  const int Lq = p.Lq;
  const int Lk = p.Lk;

  uint32_t bQMask, kvOff, bOff, mOff = 0u;
  uint32_t qa[MT][2][4];
  {
    int rp, q0, h;
    w6DecodeRR2<false>(numRP, Lq, rp, q0, h);
    const int rlRaw = rp * 2 + rg;
    const int rl = (rlRaw < p.B) ? rlRaw : (p.B - 1);
    const int kvRow0 = tr >> 2;
    const int kvC8   = tr & 3;
    const int bRow0  = tid >> 3;
    const int bC8    = tid & 7;
    bQMask = (((q0 + bRow0)      < Lq) ? 1u : 0u)
           | (((q0 + bRow0 + 32) < Lq) ? 2u : 0u)
           | (((q0 + bRow0 + 64) < Lq) ? 4u : 0u)
           | (((q0 + bRow0 + 96) < Lq) ? 8u : 0u);
    kvOff = (uint32_t)(((size_t)rl * (size_t)Lk + (size_t)kvRow0) * (size_t)p.ldk + (size_t)h * D + kvC8 * 8);
    bOff  = (uint32_t)((long long)h * p.bH + (long long)((q0 + bRow0 < Lq) ? (q0 + bRow0) : 0) * p.bQ + bC8 * 8);
    if constexpr (HAS_MASK) mOff = (uint32_t)((long long)(rl % p.mP) * p.mB);
    const half* kbBase = p.k + kvOff;
    const half* vbBase = p.v + kvOff;
    const half* bBase  = p.biasH + bOff;

    // Prime stage 0 immediately while loading Q into stage 1!
    const uint32_t kSt0 = smBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vSt0 = kSt0 + (uint32_t)(BK * D * 2);
    const uint32_t bSt0 = smBase + KV_BYTES;
    const bool full0 = (BK <= Lk);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
      if (full0) {
        v2CpAsync16Full(kSt0 + off, kbBase + (size_t)(it * 32) * (size_t)p.ldk);
        v2CpAsync16Full(vSt0 + off, vbBase + (size_t)(it * 32) * (size_t)p.ldv);
      } else {
        const bool ok = r < Lk;
        v2CpAsync16Pred(kSt0 + off, ok ? (kbBase + (size_t)(it * 32) * (size_t)p.ldk) : kbBase, ok);
        v2CpAsync16Pred(vSt0 + off, ok ? (vbBase + (size_t)(it * 32) * (size_t)p.ldv) : vbBase, ok);
      }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int qr = bRow0 + it * 32;
      const bool ok = (((bQMask >> it) & 1u) != 0u) && (full0 || (bC8 * 8 < Lk));
      v2CpAsync16Pred(bSt0 + (uint32_t)(w6OffB64(qr, bC8) * 2),
                      ok ? (bBase + (long long)(it * 32) * p.bQ) : bBase, ok);
    }
    if constexpr (HAS_MASK) {
      const float* maskBatch = p.mask + mOff;
      if (tr < 64) {
        const bool ok = (tr < Lk) && (maskBatch[tr] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((tr & 31) == 0) maskBitsS[0][rg][tr >> 5] = bits;
      }
    }
    v2CpAsyncCommit();

    const float scaleLog2e = rsqrtf(32.f) * kLog2e;
    const half* qb = p.q + (size_t)rl * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
    const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
    half* Qs = reinterpret_cast<half*>(dynSmem + STAGE) + (size_t)rg * BQ * D;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const int qi = q0 + r;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (qi < Lq) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + kvC8 * 8);
        float2 f0 = __half22float2(v2AsH2(raw.x));
        float2 f1 = __half22float2(v2AsH2(raw.y));
        float2 f2 = __half22float2(v2AsH2(raw.z));
        float2 f3 = __half22float2(v2AsH2(raw.w));
        if (qBiasH) {
          const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8);
          const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8 + 4);
          f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
          f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        }
        packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
        packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
        packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
        packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
      }
      *reinterpret_cast<uint4*>(Qs + offA32(r, kvC8)) = packed;
    }
    __syncthreads();

    const uint32_t qSm = smBase + STAGE + (uint32_t)(rg * BQ * D * 2);
    const int c8hi = lane >> 4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = (warp * MT + mt) * 16 + (lane & 15);
      ldsm4(qa[mt][0], qSm + (uint32_t)(offA32(qr, c8hi) * 2));
      ldsm4(qa[mt][1], qSm + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    }
  }

  auto issueStage = [&](int j0, int st, bool fullTile) {
    int tidI = (int)threadIdx.x;
    asm volatile("" : "+r"(tidI));
    const int rgI = tidI >> 7, trI = tidI & 127;
    const int kvRow0 = trI >> 2, kvC8 = trI & 3;
    const int bRow0 = tidI >> 3, bC8 = tidI & 7;
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kSt = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t vSt = kSt + (uint32_t)(BK * D * 2);
    const uint32_t bSt = stBase + KV_BYTES;
    const size_t jOff = (size_t)kvOff + (size_t)j0 * (size_t)p.ldk;
    const half* kPtr = p.k + jOff;
    const half* vPtr = p.v + jOff;
    const half* bBaseI = p.biasH + bOff;
    const half* bPtr = bBaseI + j0;
    const size_t kStep = (size_t)32 * (size_t)p.ldk;
    const long long bStep = 32LL * p.bQ;
    if (fullTile) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t off = (uint32_t)(offA32(kvRow0 + it * 32, kvC8) * 2);
        v2CpAsync16Full(kSt + off, kPtr);
        v2CpAsync16Full(vSt + off, vPtr);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((bQMask >> it) & 1u) != 0u;
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int r = kvRow0 + it * 32;
        const bool ok = (j0 + r) < Lk;
        const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
        v2CpAsync16Pred(kSt + off, ok ? kPtr : p.k, ok);
        v2CpAsync16Pred(vSt + off, ok ? vPtr : p.v, ok);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = (((bQMask >> it) & 1u) != 0u) && ((j0 + bC8 * 8) < Lk);
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    }
    if constexpr (HAS_MASK) {
      if (trI < 64) {
        const float* maskBatch = p.mask + mOff;
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((trI & 31) == 0) maskBitsS[st][rgI][trI >> 5] = bits;
      }
    }
    v2CpAsyncCommit();
  };

  const int numTiles = (Lk + BK - 1) / BK;

  float o[MT][4][4];
  float l0[MT], l1[MT];
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = v2AsH2(0xFC00FC00u);
    l0[mt] = 0.f; l1[mt] = 0.f;
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[mt][et][0] = 0.f; o[mt][et][1] = 0.f; o[mt][et][2] = 0.f; o[mt][et][3] = 0.f; }
  }

  const __half2 hRise = __float2half2_rn(4.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    int laneC = (int)threadIdx.x & 31;
    asm volatile("" : "+r"(laneC));
    const int kRowL = laneC & 7;
    const int kC8 = laneC >> 3;
    const int vRowBase = ((laneC >> 3) & 1) * 8 + (laneC & 7);
    const int vC = laneC >> 4;
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kBase = stBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vBase = kBase + (uint32_t)(BK * D * 2);
    const uint32_t bBase = stBase + KV_BYTES;

    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = (warp * MT + mt) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(w6OffB64(brow, nt + (lane >> 4)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }

    uint32_t ka[2][4];
    ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt & 1;
      if (nt + 1 < 8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
        v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
      }
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[st][rg][0];
      const uint32_t mHi = maskBitsS[st][rg][1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (isLast) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      overBits |= v2AsU32(__hgtu2(__hsub2(v2AsH2(bm[mt]), mxh[mt]), hRise));
    }

    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = isFirst ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (!isFirst) {
          const float2 mf = __half22float2(mxh[mt]);
          const float2 nf = __half22float2(nm);
          const float c0 = (mf.x == -INFINITY && !isnan(nf.x)) ? 0.f : exp2f(mf.x - nf.x);
          const float c1 = (mf.y == -INFINITY && !isnan(nf.y)) ? 0.f : exp2f(mf.y - nf.y);
          l0[mt] *= c0;
          l1[mt] *= c1;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
        }
        mxh[mt] = nm;
      }
    }

    auto getHm = [&](int mt, __half2& h0, __half2& h1) {
      uint32_t mu = v2AsU32(mxh[mt]);
      if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
      if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
      h0 = v2AsH2(__byte_perm(mu, mu, 0x1010u));
      h1 = v2AsH2(__byte_perm(mu, mu, 0x3232u));
    };

    // 37.5% (3/8) exact <=1-ULP w6Ex2Deg3 (FMA) + 62.5% (5/8) MUFU.EX2.F16 (SFU) + exact FP32 PV.
    // Reuse single pa[4] across mt=0,1 to stay <= 128 regs with 0 B spills on sm_80/sm_86!
    __half2 pSumH0[MT], pSumH1[MT];
    pSumH0[0] = pSumH1[0] = pSumH0[1] = pSumH1[1] = v2AsH2(0u);
    uint32_t va0[4], va1[4];
    ldsm4t(va0, vBase + (uint32_t)(offA32(vRowBase, vC) * 2));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      uint32_t pa[4];
      {
        __half2 h0, h1;
        getHm(0, h0, h1);
        pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nA][0]), h0)));
        pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nA][1]), h1)));
        pa[2] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nB][0]), h0)));
        pa[3] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[0][nB][1]), h1)));
        pSumH0[0] = __hadd2(pSumH0[0], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1[0] = __hadd2(pSumH1[0], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
        mma16816f32(o[0][0], pa, va0[0], va0[1]);
        mma16816f32(o[0][1], pa, va0[2], va0[3]);
        mma16816f32(o[0][2], pa, va1[0], va1[1]);
        mma16816f32(o[0][3], pa, va1[2], va1[3]);
      }
      {
        __half2 h0, h1;
        getHm(1, h0, h1);
        pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[1][nA][0]), h0)));
        pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[1][nA][1]), h1)));
        pa[2] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[1][nB][0]), h0)));
        pa[3] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[1][nB][1]), h1)));
        pSumH0[1] = __hadd2(pSumH0[1], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1[1] = __hadd2(pSumH1[1], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
        mma16816f32(o[1][0], pa, va0[0], va0[1]);
        mma16816f32(o[1][1], pa, va0[2], va0[3]);
        if (t + 1 < 4) ldsm4t(va0, vBase + (uint32_t)(offA32((t + 1) * 16 + vRowBase, vC) * 2));
        mma16816f32(o[1][2], pa, va1[0], va1[1]);
        mma16816f32(o[1][3], pa, va1[2], va1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 ps0 = __half22float2(pSumH0[mt]);
      const float2 ps1 = __half22float2(pSumH1[mt]);
      float s0 = ps0.x + ps0.y;
      float s1 = ps1.x + ps1.y;
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      l0[mt] += s0;
      l1[mt] += s1;
    }
  };

  for (int tile = 0; tile < numTiles - 1; ++tile) {
    const int st = tile & 1;
    v2CpAsyncWait<0>();
    __syncthreads();
    const int nj0 = (tile + 1) * BK;
    issueStage(nj0, st ^ 1, nj0 + BK <= Lk);
    computeTile(st, tile == 0, false, tile * BK);
  }

  // Final tile overlapped with coalesced cp.async G prefetch into idle stage (st ^ 1).
  const int lastTile = numTiles - 1;
  const int lastSt = lastTile & 1;
  v2CpAsyncWait<0>();
  __syncthreads();
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    int rpG, q0G, hG;
    w6DecodeRR2<true>(numRP, Lq, rpG, q0G, hG);
    const int rlG = (rpG * 2 + rg < p.B) ? (rpG * 2 + rg) : (p.B - 1);
    const int kvRow0 = tr >> 2, kvC8 = tr & 3;
    const half* gb = p.g + (size_t)rlG * (size_t)Lq * (size_t)p.ldg + (size_t)hG * D;
    const uint32_t gSt = smBase + ((lastSt ^ 1) ? STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const bool ok = (q0G + r) < Lq;
      v2CpAsync16Pred(gSt + (uint32_t)((r * D + kvC8 * 8) * 2),
                      gb + (size_t)(ok ? (q0G + r) : 0) * (size_t)p.ldg + kvC8 * 8, ok);
    }
    v2CpAsyncCommit();
  }
  computeTile(lastSt, numTiles == 1, (lastTile * BK + BK) > Lk, lastTile * BK);

  if (hasG) v2CpAsyncWait<0>();
  __syncthreads();
  int rpE, q0E, hE;
  w6DecodeRR2<true>(numRP, Lq, rpE, q0E, hE);
  const int rlRaw = rpE * 2 + rg;
  if (rlRaw >= p.B) return;

  const half* Gs = reinterpret_cast<const half*>(dynSmem + ((lastSt ^ 1) ? STAGE : 0u)) + (size_t)rg * BQ * D;
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    half* Ys = reinterpret_cast<half*>(dynSmem + (lastSt ? STAGE : 0u)) + (size_t)(tid >> 5) * 32 * (D + 8);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v00 = bad0 ? qNan : (o[mt][et][0] * inv0);
        float v01 = bad0 ? qNan : (o[mt][et][1] * inv0);
        float v10 = bad1 ? qNan : (o[mt][et][2] * inv1);
        float v11 = bad1 ? qNan : (o[mt][et][3] * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g) * (D + 8) + c)     = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + c) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)rlRaw * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
    for (int rBase = 0; rBase < 32; rBase += 8) {
      const int r = rBase + g;
      const int c = tig * 8;
      const int qi = q0E + warp * 32 + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
      const int i0 = q0E + r0;
      const int i1 = q0E + r1;
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)rlRaw * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad0 ? qNan : (o[mt][et][0] * inv0);
          float v1 = bad0 ? qNan : (o[mt][et][1] * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)rlRaw * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad1 ? qNan : (o[mt][et][2] * inv1);
          float v1 = bad1 ? qNan : (o[mt][et][3] * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif
}

// ============================================================================

#if LF_OFOLD_MOE_LP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool ANTI_CSE>
__device__ __forceinline__ void w6DecodeRR2_64(int numRP, int Lq, int& rp, int& q0, int& h) {
  constexpr int RPG = 8;
  unsigned bx = blockIdx.x, by = blockIdx.y;
  if constexpr (ANTI_CSE) {
    asm volatile("" : "+r"(bx), "+r"(by));
  }
  const int nqBlk = (Lq + 63) >> 6;
  const int stripSz = RPG * nqBlk;
  const int strip = (int)bx / stripSz;
  const int rem = (int)bx - strip * stripSz;
  const int rp0 = strip * RPG;
  const int curG = (numRP - rp0 < RPG) ? (numRP - rp0) : RPG;
  const int qb = rem / curG;
  rp = rp0 + (rem - qb * curG);
  q0 = qb << 6;
  h = (int)by;
}
#endif

// 48 KB 2-CTA/SM RR=2 Shared-Bias D=32 Kernel for sm_89 / sm_120a (100 KiB SMEM/SM).
// Preserves exact V2RR2K arithmetic (FP16 QK^T + biasH, exact FP32 PV, hRise=4.0, w6Ex2Deg3).
template <bool HAS_MASK>
__global__ void __launch_bounds__(256, 2)
ofoldFlash80V2RR2_48K(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, RR = 2, MT = 1, BK = 64, BQ = 64;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);  // 16,384 B
  constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK * 2);          //  8,192 B
  constexpr uint32_t STAGE    = KV_BYTES + B_BYTES;               // 24,576 B
  static_assert(2 * STAGE == 49152, "48 KB exact 2-stage SMEM");
  extern __shared__ __align__(16) unsigned char dynSmem[];
  __shared__ uint32_t maskBitsS[2][RR][2];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7;
  const int tr = tid & 127;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const uint32_t smBase = sptr(dynSmem);

  const int numRP = (p.B + 1) >> 1;
  const int Lq = p.Lq;
  const int Lk = p.Lk;

  uint32_t bQMask, kvOff, mOff = 0u;
  size_t bOff;
  uint32_t qa[MT][2][4];
  {
    int rp, q0, h;
    w6DecodeRR2_64<false>(numRP, Lq, rp, q0, h);
    const int rlRaw = rp * 2 + rg;
    const int rl = (rlRaw < p.B) ? rlRaw : (p.B - 1);
    const int kvRow0 = tr >> 2;
    const int kvC8   = tr & 3;
    const int bRow0  = tid >> 3;
    const int bC8    = tid & 7;
    bQMask = (((q0 + bRow0)      < Lq) ? 1u : 0u)
           | (((q0 + bRow0 + 32) < Lq) ? 2u : 0u);
    kvOff = (uint32_t)(((size_t)rl * (size_t)Lk + (size_t)kvRow0) * (size_t)p.ldk + (size_t)h * D + kvC8 * 8);
    bOff  = (size_t)h * (size_t)p.bH + (size_t)((q0 + bRow0 < Lq) ? (q0 + bRow0) : 0) * (size_t)p.bQ + (size_t)bC8 * 8u;
    if constexpr (HAS_MASK) mOff = (uint32_t)((long long)(rl % p.mP) * p.mB);
    const half* kbBase = p.k + kvOff;
    const half* vbBase = p.v + kvOff;
    const half* bBase  = p.biasH + bOff;

    const uint32_t kSt0 = smBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vSt0 = kSt0 + (uint32_t)(BK * D * 2);
    const uint32_t bSt0 = smBase + KV_BYTES;
    const bool full0 = (BK <= Lk);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
      if (full0) {
        v2CpAsync16Full(kSt0 + off, kbBase + (size_t)(it * 32) * (size_t)p.ldk);
        v2CpAsync16Full(vSt0 + off, vbBase + (size_t)(it * 32) * (size_t)p.ldv);
      } else {
        const bool ok = r < Lk;
        v2CpAsync16Pred(kSt0 + off, ok ? (kbBase + (size_t)(it * 32) * (size_t)p.ldk) : p.k, ok);
        v2CpAsync16Pred(vSt0 + off, ok ? (vbBase + (size_t)(it * 32) * (size_t)p.ldv) : p.v, ok);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int qr = bRow0 + it * 32;
      const bool ok = (((bQMask >> it) & 1u) != 0u) && (full0 || (bC8 * 8 < Lk));
      v2CpAsync16Pred(bSt0 + (uint32_t)(w6OffB64(qr, bC8) * 2),
                      ok ? (bBase + (long long)(it * 32) * p.bQ) : p.biasH, ok);
    }
    if constexpr (HAS_MASK) {
      const float* maskBatch = p.mask + mOff;
      if (tr < 64) {
        const bool ok = (tr < Lk) && (maskBatch[tr] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((tr & 31) == 0) maskBitsS[0][rg][tr >> 5] = bits;
      }
    }
    v2CpAsyncCommit();

    const float scaleLog2e = rsqrtf(32.f) * kLog2e;
    const half* qb = p.q + (size_t)rl * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
    const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
    half* Qs = reinterpret_cast<half*>(dynSmem + STAGE) + (size_t)rg * BQ * D;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const int qi = q0 + r;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (qi < Lq) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + kvC8 * 8);
        float2 f0 = __half22float2(v2AsH2(raw.x));
        float2 f1 = __half22float2(v2AsH2(raw.y));
        float2 f2 = __half22float2(v2AsH2(raw.z));
        float2 f3 = __half22float2(v2AsH2(raw.w));
        if (qBiasH) {
          const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8);
          const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8 + 4);
          f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
          f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        }
        packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
        packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
        packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
        packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
      }
      *reinterpret_cast<uint4*>(Qs + offA32(r, kvC8)) = packed;
    }
    __syncthreads();

    const uint32_t qSm = smBase + STAGE + (uint32_t)(rg * BQ * D * 2);
    const int c8hi = lane >> 4;
    const int qr = warp * 16 + (lane & 15);
    ldsm4(qa[0][0], qSm + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[0][1], qSm + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
  }

  auto issueStage = [&](int j0, int st, bool fullTile) {
    int tidI = (int)threadIdx.x;
    asm volatile("" : "+r"(tidI));
    const int rgI = tidI >> 7, trI = tidI & 127;
    const int kvRow0 = trI >> 2, kvC8 = trI & 3;
    const int bRow0 = tidI >> 3, bC8 = tidI & 7;
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kSt = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t vSt = kSt + (uint32_t)(BK * D * 2);
    const uint32_t bSt = stBase + KV_BYTES;
    const size_t jOff = (size_t)kvOff + (size_t)j0 * (size_t)p.ldk;
    const half* kPtr = p.k + jOff;
    const half* vPtr = p.v + jOff;
    const half* bBaseI = p.biasH + bOff;
    const half* bPtr = bBaseI + j0;
    const size_t kStep = (size_t)32 * (size_t)p.ldk;
    const long long bStep = 32LL * p.bQ;
    if (fullTile) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t off = (uint32_t)(offA32(kvRow0 + it * 32, kvC8) * 2);
        v2CpAsync16Full(kSt + off, kPtr);
        v2CpAsync16Full(vSt + off, vPtr);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = ((bQMask >> it) & 1u) != 0u;
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : p.biasH, ok);
        bPtr += bStep;
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int r = kvRow0 + it * 32;
        const bool ok = (j0 + r) < Lk;
        const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
        v2CpAsync16Pred(kSt + off, ok ? kPtr : p.k, ok);
        v2CpAsync16Pred(vSt + off, ok ? vPtr : p.v, ok);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = (((bQMask >> it) & 1u) != 0u) && ((j0 + bC8 * 8) < Lk);
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : p.biasH, ok);
        bPtr += bStep;
      }
    }
    if constexpr (HAS_MASK) {
      if (trI < 64) {
        const float* maskBatch = p.mask + mOff;
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((trI & 31) == 0) maskBitsS[st][rgI][trI >> 5] = bits;
      }
    }
    v2CpAsyncCommit();
  };

  const int numTiles = (Lk + BK - 1) / BK;
  float o[4][4] = {};
  float l0 = 0.f, l1 = 0.f;
  __half2 mxh = v2AsH2(0xFC00FC00u);
  const __half2 hRise = __float2half2_rn(4.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    int laneC = (int)threadIdx.x & 31;
    asm volatile("" : "+r"(laneC));
    const int kRowL = laneC & 7;
    const int kC8 = laneC >> 3;
    const int vRowBase = ((laneC >> 3) & 1) * 8 + (laneC & 7);
    const int vC = laneC >> 4;
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kBase = stBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vBase = kBase + (uint32_t)(BK * D * 2);
    const uint32_t bBase = stBase + KV_BYTES;

    uint32_t sh[8][2];
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t r4[4];
      ldsm4(r4, bBase + (uint32_t)(w6OffB64(brow, nt + (lane >> 4)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1];
      sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    uint32_t ka[2][4];
    ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt & 1;
      if (nt + 1 < 8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
      v2Mma16816f16(sh[nt], qa[0][0], ka[c][0], ka[c][1]);
      v2Mma16816f16(sh[nt], qa[0][1], ka[c][2], ka[c][3]);
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[st][rg][0];
      const uint32_t mHi = maskBitsS[st][rg][1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
        sh[nt][0] = (sh[nt][0] & keep) | ninf;
        sh[nt][1] = (sh[nt][1] & keep) | ninf;
      }
    } else if (isLast) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
        sh[nt][0] = (sh[nt][0] & keep) | ninf;
        sh[nt][1] = (sh[nt][1] & keep) | ninf;
      }
    }

    __half2 x0 = v2AsH2(sh[0][0]), x1 = v2AsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
      x0 = __hmax2_nan(x0, v2AsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, v2AsH2(sh[nt][1]));
    }
    uint32_t bm = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                      v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
    const uint32_t overBits = v2AsU32(__hgtu2(__hsub2(v2AsH2(bm), mxh), hRise));

    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
      bm = v2AsU32(__hmax2_nan(v2AsH2(bm), v2AsH2(__shfl_xor_sync(0xffffffffu, bm, 1))));
      bm = v2AsU32(__hmax2_nan(v2AsH2(bm), v2AsH2(__shfl_xor_sync(0xffffffffu, bm, 2))));
      const __half2 nm = isFirst ? v2AsH2(bm) : __hmax2_nan(mxh, v2AsH2(bm));
      if (!isFirst) {
        const float2 mf = __half22float2(mxh);
        const float2 nf = __half22float2(nm);
        const float c0 = (mf.x == -INFINITY && !isnan(nf.x)) ? 0.f : exp2f(mf.x - nf.x);
        const float c1 = (mf.y == -INFINITY && !isnan(nf.y)) ? 0.f : exp2f(mf.y - nf.y);
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          o[et][0] *= c0; o[et][1] *= c0;
          o[et][2] *= c1; o[et][3] *= c1;
        }
      }
      mxh = nm;
    }

    uint32_t mu = v2AsU32(mxh);
    if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
    if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
    const __half2 h0 = v2AsH2(__byte_perm(mu, mu, 0x1010u));
    const __half2 h1 = v2AsH2(__byte_perm(mu, mu, 0x3232u));

    __half2 pSumH0 = v2AsH2(0u), pSumH1 = v2AsH2(0u);
    uint32_t va0[4], va1[4];
    ldsm4t(va0, vBase + (uint32_t)(offA32(vRowBase, vC) * 2));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      uint32_t pa[4];
      pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[nA][0]), h0)));
      pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[nA][1]), h1)));
      pa[2] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[nB][0]), h0)));
      pa[3] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[nB][1]), h1)));
      pSumH0 = __hadd2(pSumH0, __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
      pSumH1 = __hadd2(pSumH1, __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      if (t + 1 < 4) ldsm4t(va0, vBase + (uint32_t)(offA32((t + 1) * 16 + vRowBase, vC) * 2));
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);
    }
    const float2 ps0 = __half22float2(pSumH0);
    const float2 ps1 = __half22float2(pSumH1);
    float s0 = ps0.x + ps0.y;
    float s1 = ps1.x + ps1.y;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0;
    l1 += s1;
  };

  for (int tile = 0; tile < numTiles - 1; ++tile) {
    const int st = tile & 1;
    v2CpAsyncWait<0>();
    __syncthreads();
    const int nj0 = (tile + 1) * BK;
    issueStage(nj0, st ^ 1, nj0 + BK <= Lk);
    computeTile(st, tile == 0, false, tile * BK);
  }

  const int lastTile = numTiles - 1;
  const int lastSt = lastTile & 1;
  v2CpAsyncWait<0>();
  __syncthreads();
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    int rpG, q0G, hG;
    w6DecodeRR2_64<true>(numRP, Lq, rpG, q0G, hG);
    const int rlG = (rpG * 2 + rg < p.B) ? (rpG * 2 + rg) : (p.B - 1);
    const int kvRow0 = tr >> 2, kvC8 = tr & 3;
    const half* gb = p.g + (size_t)rlG * (size_t)Lq * (size_t)p.ldg + (size_t)hG * D;
    const uint32_t gSt = smBase + ((lastSt ^ 1) ? STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const bool ok = (q0G + r) < Lq;
      v2CpAsync16Pred(gSt + (uint32_t)((r * D + kvC8 * 8) * 2),
                      gb + (size_t)(ok ? (q0G + r) : 0) * (size_t)p.ldg + kvC8 * 8, ok);
    }
    v2CpAsyncCommit();
  }
  computeTile(lastSt, numTiles == 1, (lastTile * BK + BK) > Lk, lastTile * BK);

  if (hasG) v2CpAsyncWait<0>();
  __syncthreads();
  int rpE, q0E, hE;
  w6DecodeRR2_64<true>(numRP, Lq, rpE, q0E, hE);
  const int rlRaw = rpE * 2 + rg;
  if (rlRaw >= p.B) return;

  const half* Gs = reinterpret_cast<const half*>(dynSmem + ((lastSt ^ 1) ? STAGE : 0u)) + (size_t)rg * BQ * D;
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    half* Ys = reinterpret_cast<half*>(dynSmem + (lastSt ? STAGE : 0u)) + (size_t)(tid >> 5) * 16 * (D + 8);
    const float2 mf = __half22float2(mxh);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int c = et * 8 + tig * 2;
      float v00 = bad0 ? qNan : (o[et][0] * inv0);
      float v01 = bad0 ? qNan : (o[et][1] * inv0);
      float v10 = bad1 ? qNan : (o[et][2] * inv1);
      float v11 = bad1 ? qNan : (o[et][3] * inv1);
      if (hasG) {
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
        v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
        v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
      }
      *reinterpret_cast<__half2*>(Ys + g * (D + 8) + c)       = __float22half2_rn(make_float2(v00, v01));
      *reinterpret_cast<__half2*>(Ys + (g + 8) * (D + 8) + c) = __float22half2_rn(make_float2(v10, v11));
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)rlRaw * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
    for (int rBase = 0; rBase < 16; rBase += 8) {
      const int r = rBase + g;
      const int c = tig * 8;
      const int qi = q0E + warp * 16 + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      }
    }
  } else {
    const float2 mf = __half22float2(mxh);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const int i0 = q0E + r0;
    const int i1 = q0E + r1;
    if (i0 < Lq) {
      float* of0 = p.oF + ((size_t)rlRaw * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = bad0 ? qNan : (o[et][0] * inv0);
        float v1 = bad0 ? qNan : (o[et][1] * inv0);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
          v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
        }
        *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
      }
    }
    if (i1 < Lq) {
      float* of1 = p.oF + ((size_t)rlRaw * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v0 = bad1 ? qNan : (o[et][2] * inv1);
        float v1 = bad1 ? qNan : (o[et][3] * inv1);
        if (hasG) {
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
          v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
      }
    }
  }
#else
  (void)p;
#endif
}
#endif  // LF_OFOLD_MOE_LP

// 2) Max-Mode 64 KB RR=2 Shared-Bias D=32 Kernel (+ Optional CertFlash80 __hgeu2 Skip)
//    CERT_TAU == 0: 100% dense shared-bias RR=2 HACC (0 skipped tiles).
//    CERT_TAU  > 0: Diagonal + Top-2 bias-seeded cyclic bijection (W6CertTileMap) +
//                   warp-32 __hgeu2 QK-certified tile skipping + Rule-1 SMEM V finite check.
// ============================================================================
template <bool HAS_MASK, int CERT_TAU>
__global__ void __launch_bounds__(256, 2)
ofoldFlash80HaccRR2K(ofoldFlash80::AttnP16 p, const uint16_t* __restrict__ seedKb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, RR = 2, MT = 2, BK = 64, BQ = 128;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);  // 16,384 B
  constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK * 2);          // 16,384 B
  constexpr uint32_t STAGE    = KV_BYTES + B_BYTES;               // 32,768 B
  static_assert(2 * STAGE == 65536, "64 KB exact 2-stage SMEM");
  extern __shared__ __align__(16) unsigned char dynSmem[];
  __shared__ uint32_t maskBitsS[2][RR][2];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7;
  const int tr = tid & 127;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const uint32_t smBase = sptr(dynSmem);

  const int numRP = (p.B + 1) >> 1;
  const int Lq = p.Lq;
  const int Lk = p.Lk;

  const int nFull = Lk >> 6;
  const int numTiles = (Lk + BK - 1) >> 6;
  const bool nTail = (numTiles > nFull);

  uint32_t bQMask, kvOff, bOff, mOff = 0u;
  W6CertTileMap tmap;
  uint32_t qa[MT][2][4];
  {
    int rp, q0, h;
    w6DecodeRR2<false>(numRP, Lq, rp, q0, h);
    const int rlRaw = rp * 2 + rg;
    const int rl = (rlRaw < p.B) ? rlRaw : (p.B - 1);
    const int kvRow0 = tr >> 2;
    const int kvC8   = tr & 3;
    const int bRow0  = tid >> 3;
    const int bC8    = tid & 7;
    bQMask = (((q0 + bRow0)      < Lq) ? 1u : 0u)
           | (((q0 + bRow0 + 32) < Lq) ? 2u : 0u)
           | (((q0 + bRow0 + 64) < Lq) ? 4u : 0u)
           | (((q0 + bRow0 + 96) < Lq) ? 8u : 0u);
    kvOff = (uint32_t)(((size_t)rl * (size_t)Lk + (size_t)kvRow0) * (size_t)p.ldk + (size_t)h * D + kvC8 * 8);
    bOff  = (uint32_t)((long long)h * p.bH + (long long)((q0 + bRow0 < Lq) ? (q0 + bRow0) : 0) * p.bQ + bC8 * 8);
    if constexpr (HAS_MASK) mOff = (uint32_t)((long long)(rl % p.mP) * p.mB);
    const half* kbBase = p.k + kvOff;
    const half* vbBase = p.v + kvOff;
    const half* bBase  = p.biasH + bOff;

    if constexpr (CERT_TAU > 0) {
      const int qb = q0 >> 7;
      const int nq = (Lq + 127) >> 7;
      uint16_t sd0 = 0xFFFFu, sd1 = 0xFFFFu;
      if (seedKb != nullptr) {
        const size_t sIdx = ((size_t)h * (size_t)nq + (size_t)qb) * 2u;
        sd0 = seedKb[sIdx + 0u];
        sd1 = seedKb[sIdx + 1u];
      }
      tmap.init(qb, nFull, sd0, sd1);
      tmap.packed = __shfl_sync(0xffffffffu, tmap.packed, 0);
    } else {
      (void)seedKb;
      tmap.packed = 0u;
    }

    const int firstJ0 = (CERT_TAU > 0) ? (tmap.at(0, nFull) * BK) : 0;
    const bool full0 = (CERT_TAU > 0) ? true : (BK <= Lk);
    const uint32_t kSt0 = smBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vSt0 = kSt0 + (uint32_t)(BK * D * 2);
    const uint32_t bSt0 = smBase + KV_BYTES;
    const half* kPtr0 = kbBase + (size_t)firstJ0 * (size_t)p.ldk;
    const half* vPtr0 = vbBase + (size_t)firstJ0 * (size_t)p.ldv;
    const half* bPtr0 = bBase + firstJ0;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
      if (full0) {
        v2CpAsync16Full(kSt0 + off, kPtr0 + (size_t)(it * 32) * (size_t)p.ldk);
        v2CpAsync16Full(vSt0 + off, vPtr0 + (size_t)(it * 32) * (size_t)p.ldv);
      } else {
        const bool ok = (firstJ0 + r) < Lk;
        v2CpAsync16Pred(kSt0 + off, ok ? (kPtr0 + (size_t)(it * 32) * (size_t)p.ldk) : kbBase, ok);
        v2CpAsync16Pred(vSt0 + off, ok ? (vPtr0 + (size_t)(it * 32) * (size_t)p.ldv) : vbBase, ok);
      }
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int qr = bRow0 + it * 32;
      const bool ok = (((bQMask >> it) & 1u) != 0u) && (full0 || ((firstJ0 + bC8 * 8) < Lk));
      v2CpAsync16Pred(bSt0 + (uint32_t)(w6OffB64(qr, bC8) * 2),
                      ok ? (bPtr0 + (long long)(it * 32) * p.bQ) : bBase, ok);
    }
    if constexpr (HAS_MASK) {
      const float* maskBatch = p.mask + mOff;
      if (tr < 64) {
        const int mj = firstJ0 + tr;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((tr & 31) == 0) maskBitsS[0][rg][tr >> 5] = bits;
      }
    }
    v2CpAsyncCommit();

    const float scaleLog2e = rsqrtf(32.f) * kLog2e;
    const half* qb = p.q + (size_t)rl * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
    const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
    half* Qs = reinterpret_cast<half*>(dynSmem + STAGE) + (size_t)rg * BQ * D;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const int qi = q0 + r;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (qi < Lq) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + kvC8 * 8);
        float2 f0 = __half22float2(v2AsH2(raw.x));
        float2 f1 = __half22float2(v2AsH2(raw.y));
        float2 f2 = __half22float2(v2AsH2(raw.z));
        float2 f3 = __half22float2(v2AsH2(raw.w));
        if (qBiasH) {
          const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8);
          const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8 + 4);
          f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
          f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        }
        packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
        packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
        packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
        packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
      }
      *reinterpret_cast<uint4*>(Qs + offA32(r, kvC8)) = packed;
    }
    __syncthreads();

    const uint32_t qSm = smBase + STAGE + (uint32_t)(rg * BQ * D * 2);
    const int c8hi = lane >> 4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = (warp * MT + mt) * 16 + (lane & 15);
      ldsm4(qa[mt][0], qSm + (uint32_t)(offA32(qr, c8hi) * 2));
      ldsm4(qa[mt][1], qSm + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    }
  }

  auto issueStage = [&](int j0, int st, bool fullTile) {
    int tidI = (int)threadIdx.x;
    asm volatile("" : "+r"(tidI));
    const int rgI = tidI >> 7, trI = tidI & 127;
    const int kvRow0 = trI >> 2, kvC8 = trI & 3;
    const int bRow0 = tidI >> 3, bC8 = tidI & 7;
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kSt = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t vSt = kSt + (uint32_t)(BK * D * 2);
    const uint32_t bSt = stBase + KV_BYTES;
    const size_t jOff = (size_t)kvOff + (size_t)j0 * (size_t)p.ldk;
    const half* kPtr = p.k + jOff;
    const half* vPtr = p.v + jOff;
    const half* bBaseI = p.biasH + bOff;
    const half* bPtr = bBaseI + j0;
    const size_t kStep = (size_t)32 * (size_t)p.ldk;
    const long long bStep = 32LL * p.bQ;
    if (fullTile) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t off = (uint32_t)(offA32(kvRow0 + it * 32, kvC8) * 2);
        v2CpAsync16Full(kSt + off, kPtr);
        v2CpAsync16Full(vSt + off, vPtr);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((bQMask >> it) & 1u) != 0u;
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int r = kvRow0 + it * 32;
        const bool ok = (j0 + r) < Lk;
        const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
        v2CpAsync16Pred(kSt + off, ok ? kPtr : p.k, ok);
        v2CpAsync16Pred(vSt + off, ok ? vPtr : p.v, ok);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = (((bQMask >> it) & 1u) != 0u) && ((j0 + bC8 * 8) < Lk);
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(bRow0 + it * 32, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    }
    if constexpr (HAS_MASK) {
      if (trI < 64) {
        const float* maskBatch = p.mask + mOff;
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((trI & 31) == 0) maskBitsS[st][rgI][trI >> 5] = bits;
      }
    }
    v2CpAsyncCommit();
  };

  uint32_t o[MT][4][2];
  __half2 lsH0[MT], lsH1[MT], mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt]  = v2AsH2(0xFC00FC00u);
    lsH0[mt] = v2AsH2(0u);
    lsH1[mt] = v2AsH2(0u);
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[mt][et][0] = 0u; o[mt][et][1] = 0u; }
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const __half2 hRise = __float2half2_rn(2.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? STAGE : 0u);
    const uint32_t kBase = stBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vBase = kBase + (uint32_t)(BK * D * 2);
    const uint32_t bBase = stBase + KV_BYTES;

    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = (warp * MT + mt) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(w6OffB64(brow, nt + (lane >> 4)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }

    uint32_t ka[2][4];
    ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt & 1;
      if (nt + 1 < 8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
        v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
      }
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[st][rg][0];
      const uint32_t mHi = maskBitsS[st][rg][1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (isLast) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u, liveBits = 0u;
    const __half2 hSkip = __float2half2_rn(-(float)CERT_TAU);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      const __half2 diff = __hsub2(v2AsH2(bm[mt]), mxh[mt]);
      overBits |= v2AsU32(__hgtu2(diff, hRise));
      if constexpr (CERT_TAU > 0) {
        liveBits |= v2AsU32(__hgeu2(diff, hSkip));
      }
    }

    if constexpr (CERT_TAU > 0) {
      if (!isFirst && !__any_sync(0xffffffffu, liveBits != 0u)) {
        if (!w6VTileNonFinite<32>(vBase, lane)) return;
      }
    }

    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = isFirst ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (!isFirst) {
          const __half2 oldM = mxh[mt];
          uint32_t sc2 = v2Ex2HwH2(v2AsU32(__hsub2(oldM, nm)));
          if ((v2AsU32(oldM) & 0xffffu) == 0xFC00u) sc2 &= 0xffff0000u;
          if ((v2AsU32(oldM) >> 16) == 0xFC00u)     sc2 &= 0x0000ffffu;
          const __half2 hc0 = v2AsH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = v2AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = v2AsU32(__hmul2(v2AsH2(o[mt][et][0]), hc0));
            o[mt][et][1] = v2AsU32(__hmul2(v2AsH2(o[mt][et][1]), hc1));
          }
          lsH0[mt] = __hmul2(lsH0[mt], hc0);
          lsH1[mt] = __hmul2(lsH1[mt], hc1);
        }
        mxh[mt] = nm;
      }
    }

    __half2 hm0[MT], hm1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t mu = v2AsU32(mxh[mt]);
      if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
      if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
      hm0[mt] = v2AsH2(__byte_perm(mu, mu, 0x1010u));
      hm1[mt] = v2AsH2(__byte_perm(mu, mu, 0x3232u));
    }

    uint32_t va0[4], va1[4];
    ldsm4t(va0, vBase + (uint32_t)(offA32(vRowBase, vC) * 2));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      uint32_t pa0[4], pa1[4];
      pa0[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nA][0]), hm0[0])));
      pa0[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nA][1]), hm1[0])));
      pa0[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nB][0]), hm0[0])));
      pa0[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nB][1]), hm1[0])));
      pa1[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nA][0]), hm0[1])));
      pa1[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nA][1]), hm1[1])));
      pa1[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nB][0]), hm0[1])));
      pa1[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nB][1]), hm1[1])));

      v2Mma16816f16(o[0][0], pa0, va0[0], va0[1]);
      v2Mma16816f16(o[0][1], pa0, va0[2], va0[3]);
      v2Mma16816f16(o[1][0], pa1, va0[0], va0[1]);
      v2Mma16816f16(o[1][1], pa1, va0[2], va0[3]);
      if (t + 1 < 4) ldsm4t(va0, vBase + (uint32_t)(offA32((t + 1) * 16 + vRowBase, vC) * 2));
      w6MmaPairAccLsum(o[0][2], o[0][3], lsH0[0], lsH1[0], pa0, va1[0], va1[1], va1[2], va1[3]);
      w6MmaPairAccLsum(o[1][2], o[1][3], lsH0[1], lsH1[1], pa1, va1[0], va1[1], va1[2], va1[3]);
    }
  };

  for (int step = 0; step < numTiles - 1; ++step) {
    const int st = step & 1;
    v2CpAsyncWait<0>();
    __syncthreads();
    if constexpr (CERT_TAU > 0) {
      if (nTail && step == numTiles - 2) issueStage(nFull * BK, st ^ 1, false);
      else issueStage(tmap.at(step + 1, nFull) * BK, st ^ 1, true);
    } else {
      const int nj0 = (step + 1) * BK;
      issueStage(nj0, st ^ 1, nj0 + BK <= Lk);
    }
    computeTile(st, step == 0, false, 0);
  }

  const int lastTile = numTiles - 1;
  const int lastSt = lastTile & 1;
  v2CpAsyncWait<0>();
  __syncthreads();
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    int rpG, q0G, hG;
    w6DecodeRR2<true>(numRP, Lq, rpG, q0G, hG);
    const int rlG = (rpG * 2 + rg < p.B) ? (rpG * 2 + rg) : (p.B - 1);
    const int kvRow0 = tr >> 2, kvC8 = tr & 3;
    const half* gb = p.g + (size_t)rlG * (size_t)Lq * (size_t)p.ldg + (size_t)hG * D;
    const uint32_t gSt = smBase + ((lastSt ^ 1) ? STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const bool ok = (q0G + r) < Lq;
      v2CpAsync16Pred(gSt + (uint32_t)((r * D + kvC8 * 8) * 2),
                      gb + (size_t)(ok ? (q0G + r) : 0) * (size_t)p.ldg + kvC8 * 8, ok);
    }
    v2CpAsyncCommit();
  }
  const int lastJ0 = (CERT_TAU > 0) ? (nTail ? (nFull * BK) : (tmap.at(lastTile, nFull) * BK)) : (lastTile * BK);
  computeTile(lastSt, numTiles == 1, nTail, lastJ0);

  if (hasG) v2CpAsyncWait<0>();
  __syncthreads();
  int rpE, q0E, hE;
  w6DecodeRR2<true>(numRP, Lq, rpE, q0E, hE);
  const int rlRaw = rpE * 2 + rg;
  if (rlRaw >= p.B) return;

  const half* Gs = reinterpret_cast<const half*>(dynSmem + ((lastSt ^ 1) ? STAGE : 0u)) + (size_t)rg * BQ * D;
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    half* Ys = reinterpret_cast<half*>(dynSmem + (lastSt ? STAGE : 0u)) + (size_t)(tid >> 5) * 32 * (D + 8);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
        const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
        float v00 = bad0 ? qNan : (o0.x * inv0);
        float v01 = bad0 ? qNan : (o0.y * inv0);
        float v10 = bad1 ? qNan : (o1.x * inv1);
        float v11 = bad1 ? qNan : (o1.y * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g) * (D + 8) + c)     = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + c) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)rlRaw * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
    for (int rBase = 0; rBase < 32; rBase += 8) {
      const int r = rBase + g;
      const int c = tig * 8;
      const int qi = q0E + warp * 32 + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
      const int i0 = q0E + r0;
      const int i1 = q0E + r1;
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)rlRaw * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
          float v0 = bad0 ? qNan : (o0.x * inv0);
          float v1 = bad0 ? qNan : (o0.y * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)rlRaw * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
          float v0 = bad1 ? qNan : (o1.x * inv1);
          float v1 = bad1 ? qNan : (o1.y * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p; (void)seedKb;
#endif
}

// ============================================================================
#if LF_OFOLD_FLASH80_W6_BK32 && LF_OFOLD_FLASH80_HACC
// 2b) 48 KB 3-Stage RR=2 BK=32 Shared-Bias HACC D=32 Kernel (2 CTAs/SM = 16w/SM on 100 KB SMEM GPUs).
//     Uses 49,152 B dynamic SMEM (3 stages x 16,384 B) and offA32 16 KB Ys staging (0 B stack/spills at -O1/-O3).
template <bool HAS_MASK>
__global__ void __launch_bounds__(256, 2)
ofoldFlash80HaccRR2Bk32K(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, RR = 2, MT = 2, BK = 32, BQ = 128, ST = 3, NT = 4;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);  //  8,192 B
  constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK * 2);          //  8,192 B
  constexpr uint32_t STAGE    = KV_BYTES + B_BYTES;               // 16,384 B
  static_assert(ST * STAGE == 49152, "48 KB exact 3-stage SMEM");
  extern __shared__ __align__(16) unsigned char dynSmem[];
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  static constexpr int kMaxMaskTiles = 64;
  __shared__ uint32_t maskBitsS[HAS_MASK ? RR : 1][HAS_MASK ? kMaxMaskTiles : 1];
#else
  __shared__ uint32_t maskBitsS[ST][RR];
#endif

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7;
  const int tr = tid & 127;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const uint32_t smBase = sptr(dynSmem);

  const int numRP = (p.B + 1) >> 1;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const int nFull = Lk >> 5;
  const int numTiles = (Lk + BK - 1) >> 5;
  const bool nTail = (numTiles > nFull);

  uint32_t bQMask, kvOff, bOff, mOff = 0u;
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  uint32_t missLocal = 0u;
  const bool useProMask = HAS_MASK && (numTiles <= kMaxMaskTiles);
#endif
  uint32_t qa[MT][2][4];
  {
    int rp, q0, h;
    w6DecodeRR2<false>(numRP, Lq, rp, q0, h);
    const int rlRaw = rp * 2 + rg;
    const int rl = (rlRaw < p.B) ? rlRaw : (p.B - 1);
    const int kvRow0 = tr >> 2;
    const int kvC8 = tr & 3;
    const int bRow0 = tid >> 2;
    const int bC8 = tid & 3;
    bQMask = (((q0 + bRow0) < Lq) ? 1u : 0u) |
             (((q0 + bRow0 + 64) < Lq) ? 2u : 0u);
    kvOff = (uint32_t)(((size_t)rl * (size_t)Lk + (size_t)kvRow0) * (size_t)p.ldk + (size_t)h * D + kvC8 * 8);
    bOff = (uint32_t)((long long)h * p.bH + (long long)((q0 + bRow0 < Lq) ? (q0 + bRow0) : 0) * p.bQ + bC8 * 8);
    if constexpr (HAS_MASK) mOff = (uint32_t)((long long)(rl % p.mP) * p.mB);
    const half* kbBase = p.k + kvOff;
    const half* vbBase = p.v + kvOff;
    const half* bBase = p.biasH + bOff;

    const bool full0 = (BK <= Lk);
    const uint32_t kSt0 = smBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vSt0 = kSt0 + (uint32_t)(BK * D * 2);
    const uint32_t bSt0 = smBase + KV_BYTES;
    const uint32_t kvSmOff = (uint32_t)(offA32(kvRow0, kvC8) * 2);
    if (full0) {
      v2CpAsync16Full(kSt0 + kvSmOff, kbBase);
      v2CpAsync16Full(vSt0 + kvSmOff, vbBase);
    } else {
      const bool ok = kvRow0 < Lk;
      v2CpAsync16Pred(kSt0 + kvSmOff, ok ? kbBase : p.k, ok);
      v2CpAsync16Pred(vSt0 + kvSmOff, ok ? vbBase : p.v, ok);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int qr = bRow0 + it * 64;
      const bool ok = (((bQMask >> it) & 1u) != 0u) && (full0 || ((bC8 * 8) < Lk));
      v2CpAsync16Pred(bSt0 + (uint32_t)(offA32(qr, bC8) * 2),
                      ok ? (bBase + (long long)(it * 64) * p.bQ) : bBase, ok);
    }
    if constexpr (HAS_MASK) {
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
      if (!useProMask && tr < 32) {
        const float* maskBatch = p.mask + mOff;
        const bool ok = (tr < Lk) && (maskBatch[tr] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if (tr == 0) maskBitsS[rg][0] = bits;
      }
#else
      if (tr < 32) {
        const float* maskBatch = p.mask + mOff;
        const bool ok = (tr < Lk) && (maskBatch[tr] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if (tr == 0) maskBitsS[0][rg] = bits;
      }
#endif
    }
    v2CpAsyncCommit();

    const float scaleLog2e = rsqrtf(32.f) * kLog2e;
    const half* qb = p.q + (size_t)rl * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
    const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
    half* Qs = reinterpret_cast<half*>(dynSmem + STAGE) + (size_t)rg * BQ * D;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const int qi = q0 + r;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (qi < Lq) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + kvC8 * 8);
        float2 f0 = __half22float2(v2AsH2(raw.x));
        float2 f1 = __half22float2(v2AsH2(raw.y));
        float2 f2 = __half22float2(v2AsH2(raw.z));
        float2 f3 = __half22float2(v2AsH2(raw.w));
        if (qBiasH) {
          const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8);
          const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8 + 4);
          f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
          f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        }
        packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
        packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
        packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
        packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
      }
      *reinterpret_cast<uint4*>(Qs + offA32(r, kvC8)) = packed;
    }
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
    if constexpr (HAS_MASK) {
      if (useProMask) {
        const float* maskBatch = p.mask + mOff;
        for (int t = warp; t < numTiles; t += 4) {
          const int mj = t * 32 + lane;
          const bool ok = (mj < Lk) && (__ldg(maskBatch + mj) != 0.f);
          const uint32_t bits = __ballot_sync(0xffffffffu, ok);
          if (lane == 0) {
            maskBitsS[rg][t] = bits;
            if (t < numTiles - 1) missLocal |= ~bits;
          }
        }
      }
    }
#endif
    __syncthreads();

    const uint32_t qSm = smBase + STAGE + (uint32_t)(rg * BQ * D * 2);
    const int c8hi = lane >> 4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = (warp * MT + mt) * 16 + (lane & 15);
      ldsm4(qa[mt][0], qSm + (uint32_t)(offA32(qr, c8hi) * 2));
      ldsm4(qa[mt][1], qSm + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    }
  }

  auto issueStage = [&](int j0, int st, bool fullTile) {
    int tidI = (int)threadIdx.x;
    asm volatile("" : "+r"(tidI));
    const int rgI = tidI >> 7, trI = tidI & 127;
    const int kvRow0 = trI >> 2, kvC8 = trI & 3;
    const int bRow0 = tidI >> 2, bC8 = tidI & 3;
    const uint32_t stBase = smBase + (uint32_t)st * STAGE;
    const uint32_t kSt = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t vSt = kSt + (uint32_t)(BK * D * 2);
    const uint32_t bSt = stBase + KV_BYTES;
    const size_t jOff = (size_t)kvOff + (size_t)j0 * (size_t)p.ldk;
    const half* kPtr = p.k + jOff;
    const half* vPtr = p.v + jOff;
    const half* bBaseI = p.biasH + bOff;
    const half* bPtr = bBaseI + j0;
    const uint32_t kvSmOff = (uint32_t)(offA32(kvRow0, kvC8) * 2);
    const long long bStep = 64LL * p.bQ;
    if (fullTile) {
      v2CpAsync16Full(kSt + kvSmOff, kPtr);
      v2CpAsync16Full(vSt + kvSmOff, vPtr);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = ((bQMask >> it) & 1u) != 0u;
        v2CpAsync16Pred(bSt + (uint32_t)(offA32(bRow0 + it * 64, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    } else {
      const bool okKv = (j0 + kvRow0) < Lk;
      v2CpAsync16Pred(kSt + kvSmOff, okKv ? kPtr : p.k, okKv);
      v2CpAsync16Pred(vSt + kvSmOff, okKv ? vPtr : p.v, okKv);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = (((bQMask >> it) & 1u) != 0u) && ((j0 + bC8 * 8) < Lk);
        v2CpAsync16Pred(bSt + (uint32_t)(offA32(bRow0 + it * 64, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    }
    if constexpr (HAS_MASK) {
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
      if (!useProMask && trI < 32) {
        const float* maskBatch = p.mask + mOff;
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if (trI == 0) maskBitsS[rgI][st] = bits;
      }
#else
      if (trI < 32) {
        const float* maskBatch = p.mask + mOff;
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if (trI == 0) maskBitsS[st][rgI] = bits;
      }
#endif
    }
    v2CpAsyncCommit();
  };

#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  bool allFull = false;
  if (numTiles > 1) {
    if constexpr (HAS_MASK) {
      const int anyMiss = __syncthreads_or(missLocal != 0u);
      allFull = useProMask && (anyMiss == 0);
    } else {
      __syncthreads();
    }
    issueStage(BK, 1, 2 * BK <= Lk);
  }
#else
  if (numTiles > 1) {
    __syncthreads();
    issueStage(BK, 1, 2 * BK <= Lk);
  }
#endif

  uint32_t o[MT][4][2];
  __half2 lsH0[MT], lsH1[MT], mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = v2AsH2(0xFC00FC00u);
    lsH0[mt] = v2AsH2(0u);
    lsH1[mt] = v2AsH2(0u);
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[mt][et][0] = 0u; o[mt][et][1] = 0u; }
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const __half2 hRise = __float2half2_rn(2.f);

#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  auto computeTileImpl = [&](int st, bool isFirst, bool isLast, int j0, bool doMask, bool skipAllOnes, int mIdx) {
#else
  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
#endif
    const uint32_t stBase = smBase + (uint32_t)st * STAGE;
    const uint32_t kBase = stBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vBase = kBase + (uint32_t)(BK * D * 2);
    const uint32_t bBase = stBase + KV_BYTES;

    uint32_t sh[MT][NT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = (warp * MT + mt) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(offA32(brow, nt + (lane >> 4)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }

    uint32_t ka[2][4];
    ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c = nt & 1;
      if (nt + 1 < NT) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
        v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
      }
    }

    if constexpr (HAS_MASK) {
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
      if (doMask) {
        const uint32_t mb = maskBitsS[rg][mIdx];
        if (!skipAllOnes || mb != 0xffffffffu) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int bit = nt * 8 + tig * 2;
            const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                                  (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
            const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
              sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
            }
          }
        }
      }
#else
      const uint32_t mb = maskBitsS[st][rg];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int bit = nt * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
#endif
    } else if (isLast) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < NT; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      overBits |= v2AsU32(__hgtu2(__hsub2(v2AsH2(bm[mt]), mxh[mt]), hRise));
    }

    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = isFirst ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (!isFirst) {
          const __half2 oldM = mxh[mt];
          uint32_t sc2 = v2Ex2HwH2(v2AsU32(__hsub2(oldM, nm)));
          if ((v2AsU32(oldM) & 0xffffu) == 0xFC00u) sc2 &= 0xffff0000u;
          if ((v2AsU32(oldM) >> 16) == 0xFC00u) sc2 &= 0x0000ffffu;
          const __half2 hc0 = v2AsH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = v2AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = v2AsU32(__hmul2(v2AsH2(o[mt][et][0]), hc0));
            o[mt][et][1] = v2AsU32(__hmul2(v2AsH2(o[mt][et][1]), hc1));
          }
          lsH0[mt] = __hmul2(lsH0[mt], hc0);
          lsH1[mt] = __hmul2(lsH1[mt], hc1);
        }
        mxh[mt] = nm;
      }
    }

    __half2 hm0[MT], hm1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t mu = v2AsU32(mxh[mt]);
      if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
      if ((mu >> 16) == 0xFC00u) mu &= 0x0000ffffu;
      hm0[mt] = v2AsH2(__byte_perm(mu, mu, 0x1010u));
      hm1[mt] = v2AsH2(__byte_perm(mu, mu, 0x3232u));
    }

    uint32_t va0[4], va1[4];
    ldsm4t(va0, vBase + (uint32_t)(offA32(vRowBase, vC) * 2));
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      ldsm4t(va1, vBase + (uint32_t)(offA32(t * 16 + vRowBase, 2 + vC) * 2));
      const int nA = 2 * t, nB = 2 * t + 1;
      uint32_t pa0[4], pa1[4];
      pa0[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nA][0]), hm0[0])));
      pa0[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nA][1]), hm1[0])));
      pa0[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nB][0]), hm0[0])));
      pa0[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[0][nB][1]), hm1[0])));
      pa1[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nA][0]), hm0[1])));
      pa1[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nA][1]), hm1[1])));
      pa1[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nB][0]), hm0[1])));
      pa1[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[1][nB][1]), hm1[1])));
      v2Mma16816f16(o[0][0], pa0, va0[0], va0[1]);
      v2Mma16816f16(o[0][1], pa0, va0[2], va0[3]);
      v2Mma16816f16(o[1][0], pa1, va0[0], va0[1]);
      v2Mma16816f16(o[1][1], pa1, va0[2], va0[3]);
      if (t + 1 < 2) ldsm4t(va0, vBase + (uint32_t)(offA32(16 + vRowBase, vC) * 2));
      w6MmaPairAccLsum(o[0][2], o[0][3], lsH0[0], lsH1[0], pa0, va1[0], va1[1], va1[2], va1[3]);
      w6MmaPairAccLsum(o[1][2], o[1][3], lsH0[1], lsH1[1], pa1, va1[0], va1[1], va1[2], va1[3]);
    }
  };

#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  if constexpr (HAS_MASK) {
    if (allFull) {
      for (int step = 0; step < numTiles - 1; ++step) {
        const int st = step % ST;
        const int pf = step + 2;
        if (pf < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        __syncthreads();
        if (pf < numTiles) issueStage(pf * BK, pf % ST, (pf + 1) * BK <= Lk);
        computeTileImpl(st, step == 0, false, 0, false, false, 0);
      }
    } else if (useProMask) {
      for (int step = 0; step < numTiles - 1; ++step) {
        const int st = step % ST;
        const int pf = step + 2;
        if (pf < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        __syncthreads();
        if (pf < numTiles) issueStage(pf * BK, pf % ST, (pf + 1) * BK <= Lk);
        computeTileImpl(st, step == 0, false, 0, true, true, step);
      }
    } else {
      for (int step = 0; step < numTiles - 1; ++step) {
        const int st = step % ST;
        const int pf = step + 2;
        if (pf < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        __syncthreads();
        if (pf < numTiles) issueStage(pf * BK, pf % ST, (pf + 1) * BK <= Lk);
        computeTileImpl(st, step == 0, false, 0, true, false, st);
      }
    }
  } else {
    for (int step = 0; step < numTiles - 1; ++step) {
      const int st = step % ST;
      const int pf = step + 2;
      if (pf < numTiles) v2CpAsyncWait<1>();
      else v2CpAsyncWait<0>();
      __syncthreads();
      if (pf < numTiles) issueStage(pf * BK, pf % ST, (pf + 1) * BK <= Lk);
      computeTileImpl(st, step == 0, false, 0, false, false, 0);
    }
  }
#else
  for (int step = 0; step < numTiles - 1; ++step) {
    const int st = step % ST;
    const int pf = step + 2;
    if (pf < numTiles) v2CpAsyncWait<1>();
    else v2CpAsyncWait<0>();
    __syncthreads();
    if (pf < numTiles) issueStage(pf * BK, pf % ST, (pf + 1) * BK <= Lk);
    computeTile(st, step == 0, false, 0);
  }
#endif

  const int lastTile = numTiles - 1;
  const int lastSt = lastTile % ST;
  const int gStIdx = (lastSt + 1) % ST;
  v2CpAsyncWait<0>();
  __syncthreads();
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    int rpG, q0G, hG;
    w6DecodeRR2<true>(numRP, Lq, rpG, q0G, hG);
    const int rlG = (rpG * 2 + rg < p.B) ? (rpG * 2 + rg) : (p.B - 1);
    const int kvRow0G = tr >> 2, kvC8G = tr & 3;
    const half* gb = p.g + (size_t)rlG * (size_t)Lq * (size_t)p.ldg + (size_t)hG * D;
    const uint32_t gSt = smBase + (uint32_t)gStIdx * STAGE + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0G + it * 32;
      const bool ok = (q0G + r) < Lq;
      v2CpAsync16Pred(gSt + (uint32_t)((r * D + kvC8G * 8) * 2),
                      gb + (size_t)(ok ? (q0G + r) : 0) * (size_t)p.ldg + kvC8G * 8, ok);
    }
    v2CpAsyncCommit();
  }
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  computeTileImpl(lastSt, numTiles == 1, nTail, lastTile * BK, HAS_MASK, useProMask, useProMask ? lastTile : lastSt);
#else
  computeTile(lastSt, numTiles == 1, nTail, lastTile * BK);
#endif

  if (hasG) v2CpAsyncWait<0>();
  __syncthreads();
  int rpE, q0E, hE;
  w6DecodeRR2<true>(numRP, Lq, rpE, q0E, hE);
  const int rlRaw = rpE * 2 + rg;
  if (rlRaw >= p.B) return;

  const half* Gs = reinterpret_cast<const half*>(dynSmem + (uint32_t)gStIdx * STAGE) + (size_t)rg * BQ * D;
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    // Bank-conflict-free 16 KB offA32 Ys fits strictly inside lastSt STAGE (16,384 B).
    half* Ys = reinterpret_cast<half*>(dynSmem + (uint32_t)lastSt * STAGE) + (size_t)(tid >> 5) * 32 * 32;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
        const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
        float v00 = bad0 ? qNan : (o0.x * inv0);
        float v01 = bad0 ? qNan : (o0.y * inv0);
        float v10 = bad1 ? qNan : (o1.x * inv1);
        float v11 = bad1 ? qNan : (o1.y * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + offA32(mt * 16 + g, et) + tig * 2) = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + offA32(mt * 16 + g + 8, et) + tig * 2) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)rlRaw * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
    for (int rBase = 0; rBase < 32; rBase += 8) {
      const int r = rBase + g;
      const int qi = q0E + warp * 32 + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + tig * 8) =
            *reinterpret_cast<const uint4*>(Ys + offA32(r, tig));
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int r0 = (warp * MT + mt) * 16 + g;
      const int r1 = r0 + 8;
      const int i0 = q0E + r0;
      const int i1 = q0E + r1;
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)rlRaw * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
          float v0 = bad0 ? qNan : (o0.x * inv0);
          float v1 = bad0 ? qNan : (o0.y * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)rlRaw * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
          float v0 = bad1 ? qNan : (o1.x * inv1);
          float v1 = bad1 ? qNan : (o1.y * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif
}
#endif  // LF_OFOLD_FLASH80_W6_BK32 && LF_OFOLD_FLASH80_HACC

// 3) Exact 16-bit W6 Kernel for D=48 (Token Refiner) & D=32 Fallback:
//    FP16 HMMA QK^T directly on biasH + Exact FP32 HMMA PV + lazy hRise=4.0
//    exact exp2f rescale + w6Ex2Deg3 DualPipe-Exp2 (37.5% MT=2, 25% MT=1) +
//    peeled full/tail loop + SMEM biasH staging when (STAGE_B) + STG.128 O.
// ============================================================================
template <int DP, int WARPS, int MT, int BK, int STAGES, bool HAS_MASK, bool STAGE_B, int MIN_BLKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
ofoldFlash80V2W6K(ofoldFlash80::AttnP16 p) {
  if constexpr (skipW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = WARPS * 32;
  constexpr int BQ = WARPS * MT * 16;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int NT8 = BK / 8;
  constexpr int NK16 = BK / 16;
  constexpr int KV_HALF = BK * DP;
  constexpr int B_HALF  = STAGE_B ? (BQ * BK) : 0;
  constexpr int STAGE_HALF = 2 * KV_HALF + B_HALF;
  static_assert(DP == 32 || DP == 48, "V2W6K supports DP in {32, 48}");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert(!STAGE_B || (BK == 64 && BQ == 32 && NT == 64), "STAGE_B expects BQ=32 BK=64 NT=64");
  static_assert(BQ * DP <= STAGES * STAGE_HALF, "Q prologue fits in kvSmem");

  __shared__ __align__(16) half kvSmem[STAGES * STAGE_HALF];
  __shared__ uint32_t maskBitsS[STAGES][2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  int b, q0;
  v4DecodeBHQ<BQ>((int)blockIdx.x, p.B, p.Lq, b, q0);
  const int h = (int)blockIdx.y;

  const int D = p.D;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const float scaleLog2e = rsqrtf((float)D) * kLog2e;

  const half* qb = p.q + (size_t)b * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
  constexpr int Q_CHUNKS8 = BQ * (DP / 8);
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS8; idx += NT) {
    const int r = idx / (DP / 8);
    const int c8 = idx % (DP / 8);
    const int col = c8 * 8;
    const int qi = q0 + r;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (qi < Lq && col < D) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(kvSmem + v2SwizElem8<DP>(r, c8, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[MT][KD16][4];
  const uint32_t smBase = sptr(kvSmem);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int qr = (warp * MT + mt) * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[mt][0], smBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[mt][1], smBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[mt][2], smBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    }
  }
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bHead = p.biasH + boHead;
  const long long bQ = p.bQ;

  const float* maskBatch = HAS_MASK ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const half* kb = p.k + (size_t)b * (size_t)Lk * (size_t)p.ldk + (size_t)h * D;
  const half* vb = p.v + (size_t)b * (size_t)Lk * (size_t)p.ldv + (size_t)h * D;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  auto stageTile = [&](int j0, int st, bool full) {
    const uint32_t kSt = smBase + (uint32_t)(st * STAGE_HALF * 2);
    const uint32_t vSt = kSt + (uint32_t)(KV_HALF * 2);
    if (full) v2StageKV16<DP, BK, NT, true>(kSt, vSt, kb + (size_t)j0 * (size_t)ldk, vb + (size_t)j0 * (size_t)ldv, ldk, ldv, j0, Lk, tid);
    else v2StageKV16<DP, BK, NT, false>(kSt, vSt, kb + (size_t)j0 * (size_t)ldk, vb + (size_t)j0 * (size_t)ldv, ldk, ldv, j0, Lk, tid);
    if constexpr (STAGE_B) {
      const uint32_t bSt = vSt + (uint32_t)(KV_HALF * 2);
      const int br0 = tid >> 3;  // 0..7 (8 rows/step x 4 steps = 32 rows)
      const int bc8 = tid & 7;   // 0..7
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int qr = br0 + it * 8;
        const bool ok = ((q0 + qr) < Lq) && (full || (j0 + bc8 * 8 < Lk));
        const int qi = ok ? (q0 + qr) : 0;
        const int kj = ok ? (j0 + bc8 * 8) : 0;
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(qr, bc8) * 2), bHead + (long long)qi * bQ + kj, ok);
      }
    }
    v2StageMaskBits<BK, HAS_MASK>(maskBitsS[st], maskBatch, j0, Lk, tid, NT);
    v2CpAsyncCommit();
  };

  const int numTiles = (Lk + BK - 1) / BK;
  const int primeTiles = (numTiles < 2) ? numTiles : 2;
  for (int t = 0; t < primeTiles; ++t) {
    const int j0 = t * BK;
    stageTile(j0, t, j0 + BK <= Lk);
  }
  if (primeTiles >= 2) v2CpAsyncWait<1>();
  else if (primeTiles == 1) v2CpAsyncWait<0>();
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  float o[MT][ED8][4];
  float l0[MT], l1[MT];
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = v2AsH2(0xFC00FC00u);
    l0[mt] = 0.f; l1[mt] = 0.f;
#pragma unroll
    for (int et = 0; et < ED8; ++et) { o[mt][et][0] = 0.f; o[mt][et][1] = 0.f; o[mt][et][2] = 0.f; o[mt][et][3] = 0.f; }
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const __half2 hRise = __float2half2_rn(4.f);
  int cur = 0;

  auto runTile = [&](int tile, bool fullTile) {
    const int j0 = tile * BK;
    if constexpr (STAGES == 3) {
      const int preTile = tile + 2;
      if (preTile < numTiles) {
        const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
        const int pj0 = preTile * BK;
        stageTile(pj0, freeSt, pj0 + BK <= Lk);
      }
    }

    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    uint32_t sh[MT][NT8][2];
    if constexpr (STAGE_B) {
      const uint32_t bBase = vBase + (uint32_t)(KV_HALF * 2);
      const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(w6OffB64(brow, nt + (lane >> 4)) * 2));
        sh[0][nt][0] = r4[0]; sh[0][nt][1] = r4[1];
        sh[0][nt + 1][0] = r4[2]; sh[0][nt + 1][1] = r4[3];
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int bi0 = q0 + (warp * MT + mt) * 16 + g;
        const int bi1 = bi0 + 8;
        const half* p0 = bHead + (long long)((bi0 < Lq) ? bi0 : (Lq - 1)) * bQ + j0 + tig * 2;
        const half* p1 = bHead + (long long)((bi1 < Lq) ? bi1 : (Lq - 1)) * bQ + j0 + tig * 2;
        if (fullTile) {
#pragma unroll
          for (int nt = 0; nt < NT8; ++nt) {
            sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
            sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < NT8; ++nt) {
            if (j0 + nt * 8 + tig * 2 < Lk) {
              sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
              sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
            } else {
              sh[mt][nt][0] = 0xFC00FC00u;
              sh[mt][nt][1] = 0xFC00FC00u;
            }
          }
        }
      }
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
        }
      }
    } else {  // DP == 48
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
          v2Mma16816f16(sh[mt][nt], qa[mt][2], kb0[0], kb0[1]);
        }
        if (nt + 2 < NT8) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][2], kb0[2], kb0[3]);
        }
        if (nt + 2 < NT8) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[cur][0];
      const uint32_t mHi = (BK == 64) ? maskBitsS[cur][1] : 0xffffffffu;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (!fullTile) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < NT8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      overBits |= v2AsU32(__hgtu2(__hsub2(v2AsH2(bm[mt]), mxh[mt]), hRise));
    }

    if (tile == 0 || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = (tile == 0) ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (tile != 0) {
          const float2 mf = __half22float2(mxh[mt]);
          const float2 nf = __half22float2(nm);
          const float c0 = (mf.x == -INFINITY && !isnan(nf.x)) ? 0.f : exp2f(mf.x - nf.x);
          const float c1 = (mf.y == -INFINITY && !isnan(nf.y)) ? 0.f : exp2f(mf.y - nf.y);
          l0[mt] *= c0;
          l1[mt] *= c1;
#pragma unroll
          for (int et = 0; et < ED8; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
        }
        mxh[mt] = nm;
      }
    }

    __half2 pSumH0[MT], pSumH1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      pSumH0[mt] = v2AsH2(0u);
      pSumH1[mt] = v2AsH2(0u);
    }

#pragma unroll
    for (int t = 0; t < NK16; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4];
      ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      if constexpr (DP == 48) {
        ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
      }
      const int nA = 2 * t;
      const int nB = 2 * t + 1;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t mu = v2AsU32(mxh[mt]);
        if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
        if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
        const __half2 h0 = v2AsH2(__byte_perm(mu, mu, 0x1010u));
        const __half2 h1 = v2AsH2(__byte_perm(mu, mu, 0x3232u));
        uint32_t pa[4];
        pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][0]), h0)));
        pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][1]), h1)));
        if constexpr (MT == 2) {
          if (mt == 0) pa[2] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), h0)));
          else         pa[2] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), h0)));
        } else {
          pa[2] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), h0)));
        }
        pa[3] = w6Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][1]), h1)));

        pSumH0[mt] = __hadd2(pSumH0[mt], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1[mt] = __hadd2(pSumH1[mt], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));

        mma16816f32(o[mt][0], pa, va0[0], va0[1]);
        mma16816f32(o[mt][1], pa, va0[2], va0[3]);
        mma16816f32(o[mt][2], pa, va1[0], va1[1]);
        mma16816f32(o[mt][3], pa, va1[2], va1[3]);
        if constexpr (DP == 48) {
          mma16816f32(o[mt][4], pa, vb0[0], vb0[1]);
          mma16816f32(o[mt][5], pa, vb0[2], vb0[3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 ps0 = __half22float2(pSumH0[mt]);
      const float2 ps1 = __half22float2(pSumH1[mt]);
      float s0 = ps0.x + ps0.y;
      float s1 = ps1.x + ps1.y;
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      l0[mt] += s0;
      l1[mt] += s1;
    }

    if (tile + 1 < numTiles) {
      if constexpr (STAGES == 2) {
        if (tile + 2 < numTiles) {
          if constexpr (WARPS > 1) __syncthreads();
          else __syncwarp();
          const int pj0 = (tile + 2) * BK;
          stageTile(pj0, cur, pj0 + BK <= Lk);
          v2CpAsyncWait<1>();
        } else {
          v2CpAsyncWait<0>();
        }
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur ^= 1;
      } else {
        if (tile + 2 < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur = (cur + 1 == 3) ? 0 : (cur + 1);
      }
    }
  };

  // Peeled hot full-tile loop + single optional partial tail tile.
  const int numFull = Lk / BK;
  for (int tile = 0; tile < numFull; ++tile) {
    runTile(tile, true);
  }
  if (numFull < numTiles) {
    runTile(numFull, false);
  }

  int bE, q0E;
  {
    int linE = (int)blockIdx.x;
    asm volatile("" : "+r"(linE));
    v4DecodeBHQ<BQ>(linE, p.B, Lq, bE, q0E);
  }
  unsigned hEu = blockIdx.y;
  asm volatile("" : "+r"(hEu));
  const int hE = (int)hEu;

  const bool hasG = (p.g != nullptr);
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    if constexpr (WARPS > 1) __syncthreads();
    else __syncwarp();
    constexpr int YSTRIDE = DP + 8;
    half* Ys = kvSmem + (size_t)warp * (MT * 16) * YSTRIDE;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int i0 = q0E + (warp * MT + mt) * 16 + g;
      const int i1 = i0 + 8;
      const half* g0 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + (i0 < Lq ? i0 : (Lq - 1))) * (size_t)p.ldg + (size_t)hE * D) : nullptr;
      const half* g1 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + (i1 < Lq ? i1 : (Lq - 1))) * (size_t)p.ldg + (size_t)hE * D) : nullptr;
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        const int c = et * 8 + tig * 2;
        float v00 = bad0 ? qNan : (o[mt][et][0] * inv0);
        float v01 = bad0 ? qNan : (o[mt][et][1] * inv0);
        float v10 = bad1 ? qNan : (o[mt][et][2] * inv1);
        float v11 = bad1 ? qNan : (o[mt][et][3] * inv1);
        if (hasG) {
          const float2 gf0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(g0 + c)));
          const float2 gf1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(g1 + c)));
          v00 *= v2SigmF(gf0.x); v01 *= v2SigmF(gf0.y);
          v10 *= v2SigmF(gf1.x); v11 *= v2SigmF(gf1.y);
        }
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g) * YSTRIDE + c)     = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g + 8) * YSTRIDE + c) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)bE * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
    constexpr int C8_PER_ROW = DP / 8;  // 4 for D=32, 6 for D=48
    constexpr int TOT_CHUNKS = (MT * 16) * C8_PER_ROW;
#pragma unroll
    for (int idx = lane; idx < TOT_CHUNKS; idx += 32) {
      const int r = idx / C8_PER_ROW;
      const int c = (idx % C8_PER_ROW) * 8;
      const int qi = q0E + warp * (MT * 16) + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * YSTRIDE + c);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int i0 = q0E + (warp * MT + mt) * 16 + g;
      const int i1 = i0 + 8;
      if (i0 < Lq) {
        const half* g0 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)hE * D) : nullptr;
        float* of0 = p.oF + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < ED8; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad0 ? qNan : (o[mt][et][0] * inv0);
          float v1 = bad0 ? qNan : (o[mt][et][1] * inv0);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
            v0 *= v2SigmF(gf.x); v1 *= v2SigmF(gf.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        const half* g1 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)hE * D) : nullptr;
        float* of1 = p.oF + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < ED8; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad1 ? qNan : (o[mt][et][2] * inv1);
          float v1 = bad1 ? qNan : (o[mt][et][3] * inv1);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
            v0 *= v2SigmF(gf.x); v1 *= v2SigmF(gf.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif
}

// ============================================================================
// 4) Max-Mode W6 Kernel for D=32 (24KB 3-stage) & D=48 Token Refiner:
//    Peeled full/tail loop + SMEM-staged biasH (D=48 WARPS=2 MT=1: 32KB 5c/SM) +
//    fused w6MmaPairAccLsum + STG.128 O + optional CERT_TAU>0 diagonal-first
//    cyclic traversal + __hgeu2 QK-certified tile skipping + Rule-1 V finite check.
// ============================================================================
template <int DP, int WARPS, int MT, int BK, int STAGES, bool HAS_MASK, bool STAGE_B, int CERT_TAU, int MIN_BLKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
ofoldFlash80HaccW6K(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = WARPS * 32;
  constexpr int BQ = WARPS * MT * 16;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int NT8 = BK / 8;
  constexpr int NK16 = BK / 16;
  constexpr int KV_HALF = BK * DP;
  constexpr int B_HALF  = STAGE_B ? (BQ * BK) : 0;
  constexpr int STAGE_HALF = 2 * KV_HALF + B_HALF;
  static_assert(DP == 32 || DP == 48, "HaccW6K supports DP in {32, 48}");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert(!STAGE_B || (DP == 48 && BK == 64 && BQ == 32 && NT == 64), "STAGE_B expects DP=48 BQ=32 BK=64 NT=64");
  static_assert(BQ * DP <= STAGES * STAGE_HALF, "Q prologue fits in kvSmem");

  __shared__ __align__(16) half kvSmem[STAGES * STAGE_HALF];
  __shared__ uint32_t maskBitsS[STAGES][2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  int b, q0;
  v4DecodeBHQ<BQ>((int)blockIdx.x, p.B, p.Lq, b, q0);
  const int h = (int)blockIdx.y;

  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const float scaleLog2e = rsqrtf((float)DP) * kLog2e;

  const half* qb = p.q + (size_t)b * (size_t)Lq * (size_t)p.ldq + (size_t)h * DP;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * DP) : nullptr;
  constexpr int C8_ROW = DP / 8;
  constexpr int Q_CHUNKS8 = BQ * C8_ROW;
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS8; idx += NT) {
    const int r = idx / C8_ROW;
    const int c8 = idx % C8_ROW;
    const int col = c8 * 8;
    const int qi = q0 + r;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (qi < Lq) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(kvSmem + v2SwizElem8<DP>(r, c8, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[MT][KD16][4];
  const uint32_t smBase = sptr(kvSmem);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int qr = (warp * MT + mt) * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[mt][0], smBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[mt][1], smBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[mt][2], smBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    }
  }
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bHead = p.biasH + boHead;
  const long long bQ = p.bQ;

  const float* maskBatch = HAS_MASK ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const half* kb = p.k + (size_t)b * (size_t)Lk * (size_t)p.ldk + (size_t)h * DP;
  const half* vb = p.v + (size_t)b * (size_t)Lk * (size_t)p.ldv + (size_t)h * DP;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  const int numFull = Lk / BK;
  const int numTiles = (Lk + BK - 1) / BK;
  const int diag0 = (CERT_TAU > 0 && numFull > 0) ? ((q0 / BK < numFull) ? (q0 / BK) : (numFull - 1)) : 0;
  auto tileJ0 = [&](int step) -> int {
    if (step >= numFull) return numFull * BK;
    if constexpr (CERT_TAU > 0) {
      int t = diag0 + step;
      if (t >= numFull) t -= numFull;
      return t * BK;
    } else {
      return step * BK;
    }
  };

  auto stageTile = [&](int j0, int st, bool full) {
    const uint32_t kSt = smBase + (uint32_t)(st * STAGE_HALF * 2);
    const uint32_t vSt = kSt + (uint32_t)(KV_HALF * 2);
    if (full) v2StageKV16<DP, BK, NT, true>(kSt, vSt, kb + (size_t)j0 * (size_t)ldk, vb + (size_t)j0 * (size_t)ldv, ldk, ldv, j0, Lk, tid);
    else v2StageKV16<DP, BK, NT, false>(kSt, vSt, kb + (size_t)j0 * (size_t)ldk, vb + (size_t)j0 * (size_t)ldv, ldk, ldv, j0, Lk, tid);
    if constexpr (STAGE_B) {
      const uint32_t bSt = vSt + (uint32_t)(KV_HALF * 2);
      const int br0 = tid >> 3;
      const int bc8 = tid & 7;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int qr = br0 + it * 8;
        const bool ok = ((q0 + qr) < Lq) && (full || (j0 + bc8 * 8 < Lk));
        const int qi = ok ? (q0 + qr) : 0;
        const int kj = ok ? (j0 + bc8 * 8) : 0;
        v2CpAsync16Pred(bSt + (uint32_t)(w6OffB64(qr, bc8) * 2), bHead + (long long)qi * bQ + kj, ok);
      }
    }
    v2StageMaskBits<BK, HAS_MASK>(maskBitsS[st], maskBatch, j0, Lk, tid, NT);
    v2CpAsyncCommit();
  };

  const int primeTiles = (numTiles < 2) ? numTiles : 2;
  for (int t = 0; t < primeTiles; ++t) {
    stageTile(tileJ0(t), t, t < numFull);
  }
  if (primeTiles >= 2) v2CpAsyncWait<1>();
  else if (primeTiles == 1) v2CpAsyncWait<0>();
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  uint32_t o[MT][ED8][2];
  __half2 lsH0[MT], lsH1[MT], mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt]  = v2AsH2(0xFC00FC00u);
    lsH0[mt] = v2AsH2(0u);
    lsH1[mt] = v2AsH2(0u);
#pragma unroll
    for (int et = 0; et < ED8; ++et) { o[mt][et][0] = 0u; o[mt][et][1] = 0u; }
  }

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const __half2 hRise = __float2half2_rn(2.f);
  const __half2 hSkip = __float2half2_rn(-(float)CERT_TAU);
  int cur = 0;

  auto runStep = [&](int step, bool fullTile) {
    const int j0 = tileJ0(step);
    if constexpr (STAGES == 3) {
      const int preStep = step + 2;
      if (preStep < numTiles) {
        const int freeSt = (cur + 2 >= 3) ? (cur - 1) : (cur + 2);
        stageTile(tileJ0(preStep), freeSt, preStep < numFull);
      }
    }

    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    uint32_t sh[MT][NT8][2];
    if constexpr (STAGE_B) {
      const uint32_t bBase = vBase + (uint32_t)(KV_HALF * 2);
      const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(w6OffB64(brow, nt + (lane >> 4)) * 2));
        sh[0][nt][0] = r4[0]; sh[0][nt][1] = r4[1];
        sh[0][nt + 1][0] = r4[2]; sh[0][nt + 1][1] = r4[3];
      }
    } else {
      const half* bCol = bHead + j0 + tig * 2;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int bi0 = q0 + (warp * MT + mt) * 16 + g;
        const int bi1 = bi0 + 8;
        const half* p0 = bCol + (long long)((bi0 < Lq) ? bi0 : (Lq - 1)) * bQ;
        const half* p1 = bCol + (long long)((bi1 < Lq) ? bi1 : (Lq - 1)) * bQ;
        if (fullTile) {
#pragma unroll
          for (int nt = 0; nt < NT8; ++nt) {
            sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
            sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < NT8; ++nt) {
            if (j0 + nt * 8 + tig * 2 < Lk) {
              sh[mt][nt][0] = __ldg(reinterpret_cast<const uint32_t*>(p0 + nt * 8));
              sh[mt][nt][1] = __ldg(reinterpret_cast<const uint32_t*>(p1 + nt * 8));
            } else {
              sh[mt][nt][0] = 0xFC00FC00u;
              sh[mt][nt][1] = 0xFC00FC00u;
            }
          }
        }
      }
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < NT8) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[c][0], ka[c][1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[c][2], ka[c][3]);
        }
      }
    } else {
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < NT8; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
          v2Mma16816f16(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
          v2Mma16816f16(sh[mt][nt], qa[mt][2], kb0[0], kb0[1]);
        }
        if (nt + 2 < NT8) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
          v2Mma16816f16(sh[mt][nt + 1], qa[mt][2], kb0[2], kb0[3]);
        }
        if (nt + 2 < NT8) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[cur][0];
      const uint32_t mHi = (BK == 64) ? maskBitsS[cur][1] : 0xffffffffu;
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = (nt & 3) * 8 + tig * 2;
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (!fullTile) {
#pragma unroll
      for (int nt = 0; nt < NT8; ++nt) {
        const int jA = j0 + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u, liveBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < NT8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      const __half2 diff = __hsub2(v2AsH2(bm[mt]), mxh[mt]);
      overBits |= v2AsU32(__hgtu2(diff, hRise));
      if constexpr (CERT_TAU > 0) {
        liveBits |= v2AsU32(__hgeu2(diff, hSkip));
      }
    }

    bool doPV = true;
    if constexpr (CERT_TAU > 0) {
      if (step != 0 && !__any_sync(0xffffffffu, liveBits != 0u)) {
        if (!w6VTileNonFinite<DP>(vBase, lane)) doPV = false;
      }
    }

    if (doPV) {
      if (step == 0 || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t m = bm[mt];
          m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
          m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
          const __half2 nm = (step == 0) ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
          if (step != 0) {
            const __half2 oldM = mxh[mt];
            uint32_t sc2 = v2Ex2HwH2(v2AsU32(__hsub2(oldM, nm)));
            if ((v2AsU32(oldM) & 0xffffu) == 0xFC00u) sc2 &= 0xffff0000u;
            if ((v2AsU32(oldM) >> 16) == 0xFC00u)     sc2 &= 0x0000ffffu;
            const __half2 hc0 = v2AsH2(__byte_perm(sc2, sc2, 0x1010u));
            const __half2 hc1 = v2AsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
            for (int et = 0; et < ED8; ++et) {
              o[mt][et][0] = v2AsU32(__hmul2(v2AsH2(o[mt][et][0]), hc0));
              o[mt][et][1] = v2AsU32(__hmul2(v2AsH2(o[mt][et][1]), hc1));
            }
            lsH0[mt] = __hmul2(lsH0[mt], hc0);
            lsH1[mt] = __hmul2(lsH1[mt], hc1);
          }
          mxh[mt] = nm;
        }
      }

      __half2 hm0[MT], hm1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t u = v2AsU32(mxh[mt]);
        if ((u & 0xffffu) == 0xFC00u) u &= 0xffff0000u;
        if ((u >> 16) == 0xFC00u)     u &= 0x0000ffffu;
        hm0[mt] = v2AsH2(__byte_perm(u, u, 0x1010u));
        hm1[mt] = v2AsH2(__byte_perm(u, u, 0x3232u));
      }

#pragma unroll
      for (int t = 0; t < NK16; ++t) {
        const int vRow = t * 16 + vRowBase;
        uint32_t va0[4], va1[4], vb0[4];
        ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        if constexpr (DP == 48) {
          ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
        }
        const int nA = 2 * t;
        const int nB = 2 * t + 1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t pa[4];
          pa[0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][0]), hm0[mt])));
          pa[1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nA][1]), hm1[mt])));
          pa[2] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][0]), hm0[mt])));
          pa[3] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[mt][nB][1]), hm1[mt])));
          v2Mma16816f16(o[mt][0], pa, va0[0], va0[1]);
          v2Mma16816f16(o[mt][1], pa, va0[2], va0[3]);
          if constexpr (DP == 32) {
            w6MmaPairAccLsum(o[mt][2], o[mt][3], lsH0[mt], lsH1[mt], pa, va1[0], va1[1], va1[2], va1[3]);
          } else {
            v2Mma16816f16(o[mt][2], pa, va1[0], va1[1]);
            v2Mma16816f16(o[mt][3], pa, va1[2], va1[3]);
            w6MmaPairAccLsum(o[mt][4], o[mt][5], lsH0[mt], lsH1[mt], pa, vb0[0], vb0[1], vb0[2], vb0[3]);
          }
        }
      }
    }

    if (step + 1 < numTiles) {
      if constexpr (STAGES == 2) {
        if (step + 2 < numTiles) {
          if constexpr (WARPS > 1) __syncthreads();
          else __syncwarp();
          stageTile(tileJ0(step + 2), cur, (step + 2) < numFull);
          v2CpAsyncWait<1>();
        } else {
          v2CpAsyncWait<0>();
        }
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur ^= 1;
      } else {
        if (step + 2 < numTiles) v2CpAsyncWait<1>();
        else v2CpAsyncWait<0>();
        if constexpr (WARPS > 1) __syncthreads();
        else __syncwarp();
        cur = (cur + 1 == 3) ? 0 : (cur + 1);
      }
    }
  };

  for (int step = 0; step < numFull; ++step) {
    runStep(step, true);
  }
  if (numFull < numTiles) {
    runStep(numFull, false);
  }

  const bool hasG = (p.g != nullptr);
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  int bE, q0E;
  {
    int linE = (int)blockIdx.x;
    asm volatile("" : "+r"(linE));
    v4DecodeBHQ<BQ>(linE, p.B, Lq, bE, q0E);
  }
  const int hE = (int)blockIdx.y;
  if (outHalf) {
    if constexpr (WARPS > 1) __syncthreads();
    else __syncwarp();
    constexpr int YSTRIDE = DP + 8;  // 40 or 56
    half* Ys = kvSmem + (size_t)warp * (MT * 16) * YSTRIDE;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int i0 = q0E + (warp * MT + mt) * 16 + g;
      const int i1 = i0 + 8;
      const half* g0 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + (i0 < Lq ? i0 : (Lq - 1))) * (size_t)p.ldg + (size_t)hE * DP) : nullptr;
      const half* g1 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + (i1 < Lq ? i1 : (Lq - 1))) * (size_t)p.ldg + (size_t)hE * DP) : nullptr;
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
        const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
        float v00 = bad0 ? qNan : (o0.x * inv0);
        float v01 = bad0 ? qNan : (o0.y * inv0);
        float v10 = bad1 ? qNan : (o1.x * inv1);
        float v11 = bad1 ? qNan : (o1.y * inv1);
        if (hasG) {
          const float2 gf0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(g0 + c)));
          const float2 gf1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(g1 + c)));
          v00 *= v2SigmF(gf0.x); v01 *= v2SigmF(gf0.y);
          v10 *= v2SigmF(gf1.x); v11 *= v2SigmF(gf1.y);
        }
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g) * YSTRIDE + c)     = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g + 8) * YSTRIDE + c) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)bE * (size_t)Lq * (size_t)p.ldo + (size_t)hE * DP;
    constexpr int TOT_CHUNKS = (MT * 16) * C8_ROW;
#pragma unroll
    for (int idx = lane; idx < TOT_CHUNKS; idx += 32) {
      const int r = idx / C8_ROW;
      const int c = (idx % C8_ROW) * 8;
      const int qi = q0E + warp * (MT * 16) + r;
      if (qi < Lq) {
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * YSTRIDE + c);
      }
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 l0f = __half22float2(lsH0[mt]);
      const float2 l1f = __half22float2(lsH1[mt]);
      float l0 = l0f.x + l0f.y;
      float l1 = l1f.x + l1f.y;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
      const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
      const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
      const int i0 = q0E + (warp * MT + mt) * 16 + g;
      const int i1 = i0 + 8;
      if (i0 < Lq) {
        const half* g0 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldg + (size_t)hE * DP) : nullptr;
        float* of0 = p.oF + ((size_t)bE * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)hE * DP;
#pragma unroll
        for (int et = 0; et < ED8; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o0 = __half22float2(v2AsH2(o[mt][et][0]));
          float v0 = bad0 ? qNan : (o0.x * inv0);
          float v1 = bad0 ? qNan : (o0.y * inv0);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g0 + c));
            v0 *= v2SigmF(gf.x); v1 *= v2SigmF(gf.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        const half* g1 = hasG ? (p.g + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldg + (size_t)hE * DP) : nullptr;
        float* of1 = p.oF + ((size_t)bE * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)hE * DP;
#pragma unroll
        for (int et = 0; et < ED8; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o1 = __half22float2(v2AsH2(o[mt][et][1]));
          float v0 = bad1 ? qNan : (o1.x * inv1);
          float v1 = bad1 ? qNan : (o1.y * inv1);
          if (hasG) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(g1 + c));
            v0 *= v2SigmF(gf.x); v1 *= v2SigmF(gf.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif
}

// ============================================================================
// 5) Wave-6D 24 KB 3-Slab LocalAtom FlashAttention (D == 64, Lq <= 32, Lk <= 128):
//    - 24 KB SMEM -> 6 CTAs/SM (12 warps/SM, +20% occupancy on 164 KB sm_80).
//    - (H, ns, nw) grid: contiguous 1024 B DRAM rows across H=8 AND L2-hot biasH[w].
//    - Overlapped cp.async for K0, V0, K1, V1, AND G + coalesced STG.128 O epilogue.
//    - Exact mode (USE_HACC=false): FP16 QK^T + exact FP32 PV + 37.5% w6Ex2Deg3.
// ============================================================================
template <bool USE_HACC, bool HAS_MASK>
__global__ void __launch_bounds__(64, 6)
localAtomFlash80W6K(ofoldFlash80::AttnP16 p, int nw) {
  if constexpr (skipW6) LF_TRAP
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) half smem0[64 * 64];  // 8,192 B: K[0..63] -> V[64..127]
  __shared__ __align__(16) half smem1[64 * 64];  // 8,192 B: V[0..63] -> O staging
  __shared__ __align__(16) half smem2[64 * 64];  // 8,192 B: Q[0..31] -> K[64..127] -> G[0..31]
#if !LF_OFOLD_MOE_LP
  __shared__ uint32_t maskBitsS[4];
#endif

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int h = (int)blockIdx.x;
  const int s = (int)blockIdx.y;
  const int w = (int)blockIdx.z;
  const int b = s * nw + w;

  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;
  const half* kb = p.k + (size_t)b * (size_t)Lk * (size_t)ldk + (size_t)h * 64;
  const half* vb = p.v + (size_t)b * (size_t)Lk * (size_t)ldv + (size_t)h * 64;

  const uint32_t sm0 = sptr(smem0);
  const uint32_t sm1 = sptr(smem1);
  const uint32_t sm2 = sptr(smem2);

  // 1) Cycle-0 prefetch: K[0..63] -> smem0 (group 0), V[0..63] -> smem1 (group 1).
  const bool fullK = (Lk == 128);
  if (fullK) {
    w6StageOne64x64<true>(sm0, kb, ldk, 0, Lk, tid);
    v2CpAsyncCommit();
    w6StageOne64x64<true>(sm1, vb, ldv, 0, Lk, tid);
    v2CpAsyncCommit();
  } else {
    if (Lk >= 64) w6StageOne64x64<true>(sm0, kb, ldk, 0, Lk, tid);
    else w6StageOne64x64<false>(sm0, kb, ldk, 0, Lk, tid);
    v2CpAsyncCommit();
    if (Lk >= 64) w6StageOne64x64<true>(sm1, vb, ldv, 0, Lk, tid);
    else w6StageOne64x64<false>(sm1, vb, ldv, 0, Lk, tid);
    v2CpAsyncCommit();
  }

  // 2) Overlapped Q -> smem2 + 128-bit mask ballot.
  const float scaleLog2e = rsqrtf(64.f) * kLog2e;
  const half* qb = p.q + (size_t)b * (size_t)Lq * (size_t)p.ldq + (size_t)h * 64;
  const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * 64) : nullptr;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 64;
    const int r = idx >> 3;
    const int c8 = idx & 7;
    const int col = c8 * 8;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (r < Lq) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)r * (size_t)p.ldq + col);
      float2 f0 = __half22float2(v2AsH2(raw.x));
      float2 f1 = __half22float2(v2AsH2(raw.y));
      float2 f2 = __half22float2(v2AsH2(raw.z));
      float2 f3 = __half22float2(v2AsH2(raw.w));
      if (qBiasH) {
        const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + col);
        const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + col + 4);
        f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
        f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
      }
      packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
      packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
      packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
      packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
    }
    *reinterpret_cast<uint4*>(smem2 + v2SwizElem8<64>(r, c8, 32)) = packed;
  }
#if !LF_OFOLD_MOE_LP
  if constexpr (HAS_MASK) {
    const float* maskBatch = p.mask + (long long)(b % p.mP) * p.mB;
    const int jA = warp * 64 + lane;
    const int jB = jA + 32;
    const uint32_t bA = __ballot_sync(0xffffffffu, (jA < Lk) && (maskBatch[jA] != 0.f));
    const uint32_t bB = __ballot_sync(0xffffffffu, (jB < Lk) && (maskBatch[jB] != 0.f));
    if (lane == 0) {
      maskBitsS[warp * 2 + 0] = bA;
      maskBitsS[warp * 2 + 1] = bB;
    }
  }
#endif
  __syncthreads();

  uint32_t qa[4][4];
  {
    const int qr = warp * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    ldsm4(qa[0], sm2 + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[1], sm2 + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    ldsm4(qa[2], sm2 + (uint32_t)((32 * 32 + offA32(qr, c8hi)) * 2));
    ldsm4(qa[3], sm2 + (uint32_t)((32 * 32 + offA32(qr, 2 + c8hi)) * 2));
  }
  __syncthreads();

  // 3) Launch K[64..127] -> smem2 (group 2), wait ONLY for K[0..63] (group 0)!
  if (fullK) w6StageOne64x64<true>(sm2, kb, ldk, 64, Lk, tid);
  else w6StageOne64x64<false>(sm2, kb, ldk, 64, Lk, tid);
  v2CpAsyncCommit();
  v2CpAsyncWait<2>();
  __syncthreads();

  const int i0 = warp * 16 + g;
  const int i1 = i0 + 8;
  const int i0c = (i0 < Lq) ? i0 : (Lq - 1);
  const int i1c = (i1 < Lq) ? i1 : (Lq - 1);
  const long long boHead = (long long)(b % p.bP) * p.bB + (long long)h * p.bH;
  const half* bRow0 = p.biasH + boHead + (long long)i0c * p.bQ + tig * 2;
  const half* bRow1 = p.biasH + boHead + (long long)i1c * p.bQ + tig * 2;

#if LF_OFOLD_MOE_LP
  uint32_t m0 = 0xffffffffu, m1 = 0xffffffffu, m2 = 0xffffffffu, m3 = 0xffffffffu;
  if constexpr (HAS_MASK) {
    const float* maskBatch = p.mask + (long long)(b % p.mP) * p.mB;
    m0 = __ballot_sync(0xffffffffu, (lane < Lk) && (maskBatch[lane] != 0.f));
    m1 = __ballot_sync(0xffffffffu, (lane + 32 < Lk) && (maskBatch[lane + 32] != 0.f));
    m2 = __ballot_sync(0xffffffffu, (lane + 64 < Lk) && (maskBatch[lane + 64] != 0.f));
    m3 = __ballot_sync(0xffffffffu, (lane + 96 < Lk) && (maskBatch[lane + 96] != 0.f));
  }
#else
  const uint32_t m0 = HAS_MASK ? maskBitsS[0] : 0xffffffffu;
  const uint32_t m1 = HAS_MASK ? maskBitsS[1] : 0xffffffffu;
  const uint32_t m2 = HAS_MASK ? maskBitsS[2] : 0xffffffffu;
  const uint32_t m3 = HAS_MASK ? maskBitsS[3] : 0xffffffffu;
#endif

  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  constexpr uint32_t kPlaneOff = (uint32_t)(64 * 32 * 2);

  // 4) QK[0..63] in FP16 directly accumulated on biasH[0..63].
  uint32_t sh[16][2];
  if (fullK) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
      sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      if (nt * 8 + tig * 2 < Lk) {
        sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
        sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
      } else {
        sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
      }
    }
  }
  uint32_t ka0[4], ka1[4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
    ldsm4(ka0, sm0 + off);
    ldsm4(ka1, sm0 + kPlaneOff + off);
    v2Mma16816f16(sh[nt], qa[0], ka0[0], ka0[1]);
    v2Mma16816f16(sh[nt], qa[1], ka0[2], ka0[3]);
    v2Mma16816f16(sh[nt], qa[2], ka1[0], ka1[1]);
    v2Mma16816f16(sh[nt], qa[3], ka1[2], ka1[3]);
  }
  __syncthreads();

  // 5) smem0 is free -> launch V[64..127] -> smem0 (group 3), wait for V[0..63] + K[64..127]!
  if (fullK) w6StageOne64x64<true>(sm0, vb, ldv, 64, Lk, tid);
  else w6StageOne64x64<false>(sm0, vb, ldv, 64, Lk, tid);
  v2CpAsyncCommit();
  v2CpAsyncWait<1>();
  __syncthreads();

  // 6) QK[64..127] from smem2.
  if (fullK) {
#pragma unroll
    for (int nt = 8; nt < 16; ++nt) {
      sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
      sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
    }
  } else {
#pragma unroll
    for (int nt = 8; nt < 16; ++nt) {
      if (nt * 8 + tig * 2 < Lk) {
        sh[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(bRow0 + nt * 8));
        sh[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(bRow1 + nt * 8));
      } else {
        sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
    ldsm4(ka0, sm2 + off);
    ldsm4(ka1, sm2 + kPlaneOff + off);
    v2Mma16816f16(sh[8 + nt], qa[0], ka0[0], ka0[1]);
    v2Mma16816f16(sh[8 + nt], qa[1], ka0[2], ka0[3]);
    v2Mma16816f16(sh[8 + nt], qa[2], ka1[0], ka1[1]);
    v2Mma16816f16(sh[8 + nt], qa[3], ka1[2], ka1[3]);
  }
  __syncthreads();

  // 7) smem2 is free -> launch coalesced cp.async G[0..31] -> smem2 (group 4) overlapped with softmax + PV!
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    const half* gb = p.g + (size_t)b * (size_t)Lq * (size_t)p.ldg + (size_t)h * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 64;
      const int r = idx >> 3;
      const int c8 = idx & 7;
      const bool ok = r < Lq;
      v2CpAsync16Pred(sm2 + (uint32_t)((r * 64 + c8 * 8) * 2),
                      gb + (size_t)(ok ? r : 0) * (size_t)p.ldg + c8 * 8, ok);
    }
    v2CpAsyncCommit();
  }

  if constexpr (HAS_MASK) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const uint32_t mb = (nt < 4) ? m0 : ((nt < 8) ? m1 : ((nt < 12) ? m2 : m3));
      const int bit = (nt & 3) * 8 + tig * 2;
      const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                            (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
      const uint32_t ninf = (~keep) & 0xFC00FC00u;
      sh[nt][0] = (sh[nt][0] & keep) | ninf;
      sh[nt][1] = (sh[nt][1] & keep) | ninf;
    }
  } else if (!fullK) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int jA = nt * 8 + tig * 2;
      const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
      const uint32_t ninf = (~keep) & 0xFC00FC00u;
      sh[nt][0] = (sh[nt][0] & keep) | ninf;
      sh[nt][1] = (sh[nt][1] & keep) | ninf;
    }
  }

  // Exact single-pass global max across all 128 keys -> ZERO online rescaling!
  __half2 x0 = v2AsH2(sh[0][0]), x1 = v2AsH2(sh[0][1]);
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) {
    x0 = __hmax2_nan(x0, v2AsH2(sh[nt][0]));
    x1 = __hmax2_nan(x1, v2AsH2(sh[nt][1]));
  }
  uint32_t mU = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                    v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
  mU = v2AsU32(__hmax2_nan(v2AsH2(mU), v2AsH2(__shfl_xor_sync(0xffffffffu, mU, 1))));
  mU = v2AsU32(__hmax2_nan(v2AsH2(mU), v2AsH2(__shfl_xor_sync(0xffffffffu, mU, 2))));
  const __half2 mxh = v2AsH2(mU);
  uint32_t mSafeU = mU;
  if ((mSafeU & 0xffffu) == 0xFC00u) mSafeU &= 0xffff0000u;
  if ((mSafeU >> 16) == 0xFC00u)     mSafeU &= 0x0000ffffu;
  const __half2 hm0 = v2AsH2(__byte_perm(mSafeU, mSafeU, 0x1010u));
  const __half2 hm1 = v2AsH2(__byte_perm(mSafeU, mSafeU, 0x3232u));

  __half2 lsH0 = v2AsH2(0u), lsH1 = v2AsH2(0u);
  if constexpr (USE_HACC) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      sh[nt][0] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[nt][0]), hm0)));
      sh[nt][1] = v2Ex2Fast0344(v2AsU32(__hsub2(v2AsH2(sh[nt][1]), hm1)));
      lsH0 = __hadd2(lsH0, v2AsH2(sh[nt][0]));
      lsH1 = __hadd2(lsH1, v2AsH2(sh[nt][1]));
    }
    uint32_t o[8][2];
#pragma unroll
    for (int et = 0; et < 8; ++et) { o[et][0] = 0u; o[et][1] = 0u; }

    // V[0..63] is ALREADY ready in smem1! Compute PV[0..63] while V[64..127] & G finish streaming!
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, sm1 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, sm1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, sm1 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, sm1 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[2 * t][0], sh[2 * t][1], sh[2 * t + 1][0], sh[2 * t + 1][1]};
      v2Mma16816f16(o[0], pa, va0[0], va0[1]); v2Mma16816f16(o[1], pa, va0[2], va0[3]);
      v2Mma16816f16(o[2], pa, va1[0], va1[1]); v2Mma16816f16(o[3], pa, va1[2], va1[3]);
      v2Mma16816f16(o[4], pa, vb0[0], vb0[1]); v2Mma16816f16(o[5], pa, vb0[2], vb0[3]);
      v2Mma16816f16(o[6], pa, vb1[0], vb1[1]); v2Mma16816f16(o[7], pa, vb1[2], vb1[3]);
    }
    v2CpAsyncWait<0>();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, sm0 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, sm0 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, sm0 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, sm0 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[8 + 2 * t][0], sh[8 + 2 * t][1], sh[8 + 2 * t + 1][0], sh[8 + 2 * t + 1][1]};
      v2Mma16816f16(o[0], pa, va0[0], va0[1]); v2Mma16816f16(o[1], pa, va0[2], va0[3]);
      v2Mma16816f16(o[2], pa, va1[0], va1[1]); v2Mma16816f16(o[3], pa, va1[2], va1[3]);
      v2Mma16816f16(o[4], pa, vb0[0], vb0[1]); v2Mma16816f16(o[5], pa, vb0[2], vb0[3]);
      v2Mma16816f16(o[6], pa, vb1[0], vb1[1]); v2Mma16816f16(o[7], pa, vb1[2], vb1[3]);
    }

    const float2 l0f = __half22float2(lsH0);
    const float2 l1f = __half22float2(lsH1);
    float l0 = l0f.x + l0f.y;
    float l1 = l1f.x + l1f.y;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float2 mf = __half22float2(mxh);
    const float qNan = __int_as_float(0x7fc00000);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    if (p.oH != nullptr) {
      constexpr int YSTRIDE = 72;
      half* Ys = smem1 + (size_t)warp * 16 * YSTRIDE;
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 o0 = __half22float2(v2AsH2(o[et][0]));
        const float2 o1 = __half22float2(v2AsH2(o[et][1]));
        float v00 = bad0 ? qNan : (o0.x * inv0);
        float v01 = bad0 ? qNan : (o0.y * inv0);
        float v10 = bad1 ? qNan : (o1.x * inv1);
        float v11 = bad1 ? qNan : (o1.y * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i0 * 64 + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i1 * 64 + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + g * YSTRIDE + c)       = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (g + 8) * YSTRIDE + c) = __float22half2_rn(make_float2(v10, v11));
      }
      __syncwarp();
      half* outBase = p.oH + (size_t)b * (size_t)Lq * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = lane + it * 32;
        const int r = idx >> 3;
        const int c = (idx & 7) * 8;
        const int qi = warp * 16 + r;
        if (qi < Lq) {
          *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
              *reinterpret_cast<const uint4*>(Ys + r * YSTRIDE + c);
        }
      }
    } else {
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o0 = __half22float2(v2AsH2(o[et][0]));
          float v0 = bad0 ? qNan : (o0.x * inv0), v1 = bad0 ? qNan : (o0.y * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i0 * 64 + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          const int c = et * 8 + tig * 2;
          const float2 o1 = __half22float2(v2AsH2(o[et][1]));
          float v0 = bad1 ? qNan : (o1.x * inv1), v1 = bad1 ? qNan : (o1.y * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i1 * 64 + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  } else {
    // Exact 16-bit: 37.5% (6/16) <=1-ULP w6Ex2Deg3 + 62.5% (10/16) MUFU.EX2.F16 + Exact FP32 PV.
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const uint32_t d0 = v2AsU32(__hsub2(v2AsH2(sh[nt][0]), hm0));
      const uint32_t d1 = v2AsU32(__hsub2(v2AsH2(sh[nt][1]), hm1));
      if ((nt & 3) == 3) {
        sh[nt][0] = w6Ex2Deg3(d0);
        sh[nt][1] = w6Ex2Deg3(d1);
      } else if ((nt & 3) == 2) {
        sh[nt][0] = v2Ex2HwH2(d0);
        sh[nt][1] = w6Ex2Deg3(d1);
      } else {
        sh[nt][0] = v2Ex2HwH2(d0);
        sh[nt][1] = v2Ex2HwH2(d1);
      }
      lsH0 = __hadd2(lsH0, v2AsH2(sh[nt][0]));
      lsH1 = __hadd2(lsH1, v2AsH2(sh[nt][1]));
    }
    float o[8][4];
#pragma unroll
    for (int et = 0; et < 8; ++et) { o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f; }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, sm1 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, sm1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, sm1 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, sm1 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[2 * t][0], sh[2 * t][1], sh[2 * t + 1][0], sh[2 * t + 1][1]};
      mma16816f32(o[0], pa, va0[0], va0[1]); mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]); mma16816f32(o[3], pa, va1[2], va1[3]);
      mma16816f32(o[4], pa, vb0[0], vb0[1]); mma16816f32(o[5], pa, vb0[2], vb0[3]);
      mma16816f32(o[6], pa, vb1[0], vb1[1]); mma16816f32(o[7], pa, vb1[2], vb1[3]);
    }
    v2CpAsyncWait<0>();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4], vb0[4], vb1[4];
      ldsm4t(va0, sm0 + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, sm0 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      ldsm4t(vb0, sm0 + kPlaneOff + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(vb1, sm0 + kPlaneOff + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const uint32_t pa[4] = {sh[8 + 2 * t][0], sh[8 + 2 * t][1], sh[8 + 2 * t + 1][0], sh[8 + 2 * t + 1][1]};
      mma16816f32(o[0], pa, va0[0], va0[1]); mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]); mma16816f32(o[3], pa, va1[2], va1[3]);
      mma16816f32(o[4], pa, vb0[0], vb0[1]); mma16816f32(o[5], pa, vb0[2], vb0[3]);
      mma16816f32(o[6], pa, vb1[0], vb1[1]); mma16816f32(o[7], pa, vb1[2], vb1[3]);
    }

    const float2 l0f = __half22float2(lsH0);
    const float2 l1f = __half22float2(lsH1);
    float l0 = l0f.x + l0f.y;
    float l1 = l1f.x + l1f.y;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float2 mf = __half22float2(mxh);
    const float qNan = __int_as_float(0x7fc00000);
    const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0) || isinf(l0);
    const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1) || isinf(l1);
    const float inv0 = bad0 ? qNan : ((l0 == 0.f) ? 0.f : (1.f / l0));
    const float inv1 = bad1 ? qNan : ((l1 == 0.f) ? 0.f : (1.f / l1));
    if (p.oH != nullptr) {
      constexpr int YSTRIDE = 72;
      half* Ys = smem1 + (size_t)warp * 16 * YSTRIDE;
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        float v00 = bad0 ? qNan : (o[et][0] * inv0);
        float v01 = bad0 ? qNan : (o[et][1] * inv0);
        float v10 = bad1 ? qNan : (o[et][2] * inv1);
        float v11 = bad1 ? qNan : (o[et][3] * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i0 * 64 + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i1 * 64 + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + g * YSTRIDE + c)       = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (g + 8) * YSTRIDE + c) = __float22half2_rn(make_float2(v10, v11));
      }
      __syncwarp();
      half* outBase = p.oH + (size_t)b * (size_t)Lq * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = lane + it * 32;
        const int r = idx >> 3;
        const int c = (idx & 7) * 8;
        const int qi = warp * 16 + r;
        if (qi < Lq) {
          *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
              *reinterpret_cast<const uint4*>(Ys + r * YSTRIDE + c);
        }
      }
    } else {
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)b * (size_t)Lq + i0) * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad0 ? qNan : (o[et][0] * inv0), v1 = bad0 ? qNan : (o[et][1] * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i0 * 64 + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)b * (size_t)Lq + i1) * (size_t)p.ldo + (size_t)h * 64;
#pragma unroll
        for (int et = 0; et < 8; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad1 ? qNan : (o[et][2] * inv1), v1 = bad1 ? qNan : (o[et][3] * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(smem2 + i1 * 64 + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p; (void)nw;
#endif
}

LF_OFOLD_FLASH80_INLINE bool probeW6OnDevice() {
  if (LF_OFOLD_FLASH80_W6 == 0) return false;
  const int cc = ofo::currentDeviceCc();
  if (LF_OFOLD_FLASH80_W6 == 2) {
    return cc == 80 || cc == 86 || cc == 87 ||
           (LF_OFOLD_ADA_FP8_ELIGIBLE && cc == 89);
  }
  return cc >= 80;
}

LF_OFOLD_FLASH80_INLINE bool useW6FlashNow() {
  if (LF_OFOLD_FLASH80_W6 == 0) return false;
  const int cc = ofo::currentDeviceCc();
  if (LF_OFOLD_FLASH80_W6 == 2) {
    if (cc == 80 || cc == 86 || cc == 87) return true;
#if LF_OFOLD_ADA_FP8_ELIGIBLE
    if (cc == 89) {
#if defined(LF_OFOLD_FLASH80_TU)
      if (ofo::ofoldRtFp8Active()) return true;
#else
      if (ofo::useOfoldRuntimeI8()) return true;
#endif
    }
#endif
  } else if (cc >= 80) {
    return true;
  }
#if LF_OFOLD_MOE_LP
  return ofo::OFOLD_W6_ATTN && cc >= 80;
#else
  return false;
#endif
}

#if LF_OFOLD_MOE_LP
LF_OFOLD_FLASH80_INLINE bool readyW6RR2_48K() {
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
  static LF_TLS int state[64] = {};
  if (state[dev] != 0) return state[dev] > 0;
  if (capturingNow()) return false;
  if (cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)2 * 49152u) {
    cudaGetLastError();
    state[dev] = -1;
    return false;
  }
  cudaFuncAttributes a0{}, a1{};
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80V2RR2_48K<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80V2RR2_48K<false>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80 && a0.numRegs > 4 && a1.numRegs > 4;
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80V2RR2_48K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80V2RR2_48K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess;
    if (ok) {
      if (cudaFuncSetAttribute(ofoldFlash80V2RR2_48K<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
      if (cudaFuncSetAttribute(ofoldFlash80V2RR2_48K<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
    }
  }
  if (!ok) {
    cudaGetLastError();
    state[dev] = -1;
    return false;
  }
  state[dev] = 1;
  return true;
}
#endif

#if LF_OFOLD_FLASH80_W6_BK32 && LF_OFOLD_FLASH80_HACC
inline bool readyW6RR2Bk32() {
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (dev < 0 || dev >= 64) return false;
  static LF_TLS int stateBuf[64] = {};
  int& state = stateBuf[dev];
  if (state != 0) return state > 0;
  if (capturingNow()) return false;
  if (cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  if ((size_t)perSm < (size_t)2 * 49152u) {
    state = -1;
    return false;
  }
  cudaFuncAttributes a0{}, a1{};
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80HaccRR2Bk32K<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80HaccRR2Bk32K<false>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80 && a0.numRegs > 4 && a1.numRegs > 4;
#if LF_OFOLD_FLASH80_BK32_FAST_MASK
  if (ok) {
    int resSm = 0;
    const size_t staticSm = a0.sharedSizeBytes > a1.sharedSizeBytes ? a0.sharedSizeBytes : a1.sharedSizeBytes;
    if (cudaDeviceGetAttribute(&resSm, cudaDevAttrReservedSharedMemoryPerBlock, dev) != cudaSuccess || resSm < 0) {
      cudaGetLastError();
      ok = false;
    } else if ((size_t)perSm < (size_t)2 * (49152u + staticSm + (size_t)resSm)) {
      ok = false;
    }
  }
#endif
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80HaccRR2Bk32K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2Bk32K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess;
    if (ok) {
      if (cudaFuncSetAttribute(ofoldFlash80HaccRR2Bk32K<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
      if (cudaFuncSetAttribute(ofoldFlash80HaccRR2Bk32K<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
    }
  }
  if (!ok) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  state = 1;
  return true;
}
#endif

// Static hardware capability probe for 64 KB RR=2 kernels (>= 2 CTAs/SM on 164 KB sm_80).
LF_OFOLD_FLASH80_INLINE bool readyW6RR2() {
#if LF_OFOLD_MOE_LP
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
  static LF_TLS int stateBuf[64] = {};
  int& state = stateBuf[dev];
  if (state != 0) return state > 0;
  if (capturingNow()) return false;
  if (cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)(LF_OFOLD_FLASH80_W6_RR2_1CTA ? 1 : 2) * 65536u) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  cudaFuncAttributes a0{}, a1{};
#if LF_OFOLD_FLASH80_HACC
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80HaccRR2K<true, 0>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80HaccRR2K<false, 0>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80 && a0.numRegs > 4 && a1.numRegs > 4;
#if LF_OFOLD_FLASH80_W6_CERT
  if (ok) {
    cudaFuncAttributes ac0{}, ac1{};
    ok = cudaFuncGetAttributes(&ac0, ofoldFlash80HaccRR2K<true, LF_OFOLD_FLASH80_W6_CERT_TAU>) == cudaSuccess &&
         cudaFuncGetAttributes(&ac1, ofoldFlash80HaccRR2K<false, LF_OFOLD_FLASH80_W6_CERT_TAU>) == cudaSuccess &&
         ac0.ptxVersion >= 80 && ac1.ptxVersion >= 80 && ac0.numRegs > 4 && ac1.numRegs > 4;
  }
#endif
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80HaccRR2K<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
#if LF_OFOLD_FLASH80_W6_CERT
    ok = ok &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<true, LF_OFOLD_FLASH80_W6_CERT_TAU>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<false, LF_OFOLD_FLASH80_W6_CERT_TAU>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
#endif
  }
#else
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80V2RR2K<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80V2RR2K<false>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80 && a0.numRegs > 4 && a1.numRegs > 4;
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80V2RR2K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80V2RR2K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
  }
#endif
  if (!ok) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  state = 1;
  return true;
#else
  static LF_TLS int state = -1;
  if (state >= 0) return state == 1;
  if (capturingNow()) return false;
  int dev = 0, perSm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)(LF_OFOLD_FLASH80_W6_RR2_1CTA ? 1 : 2) * 65536u) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  cudaFuncAttributes a0{}, a1{};
#if LF_OFOLD_FLASH80_HACC
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80HaccRR2K<true, 0>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80HaccRR2K<false, 0>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80;
#if LF_OFOLD_FLASH80_W6_CERT
  if (ok) {
    cudaFuncAttributes ac0{}, ac1{};
    ok = cudaFuncGetAttributes(&ac0, ofoldFlash80HaccRR2K<true, LF_OFOLD_FLASH80_W6_CERT_TAU>) == cudaSuccess &&
         cudaFuncGetAttributes(&ac1, ofoldFlash80HaccRR2K<false, LF_OFOLD_FLASH80_W6_CERT_TAU>) == cudaSuccess &&
         ac0.ptxVersion >= 80 && ac1.ptxVersion >= 80;
  }
#endif
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80HaccRR2K<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
#if LF_OFOLD_FLASH80_W6_CERT
    ok = ok &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<true, LF_OFOLD_FLASH80_W6_CERT_TAU>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80HaccRR2K<false, LF_OFOLD_FLASH80_W6_CERT_TAU>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
#endif
  }
#else
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80V2RR2K<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80V2RR2K<false>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80;
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80V2RR2K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80V2RR2K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
  }
#endif
  if (!ok) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  state = 1;
  return true;
#endif
}

#endif  // LF_OFOLD_FLASH80_W6

#if LF_OFOLD_FLASH80_RR4
// ============================================================================
// Exact 16-bit 96 KB RR=4 Shared-Bias D=32 Kernel (independent of skipW6!)
//   RR=4, BQ=128, BK=64, WARPS_PER_ROW=4, MT=2, STAGES=2, 512 thr, 1 CTA/SM
//   (16 warps/SM on sm_120a/sm_89/sm_80; 98,304 B dyn + 64 B static maskBitsS).
//   0-ULP vs ofoldFlash80V2RR2K.
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t rr4Ex2Deg3(uint32_t d) {
  const __half2 u = __hmax2_nan(v2AsH2(d), v2AsH2(0xCE00CE00u));
  const __half2 magic = v2AsH2(0x64186418u);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(v2AsH2(0x070B070Bu), f, v2AsH2(0x0FC10FC1u));
  p = __hfma2(p, f, v2AsH2(0x158C158Cu));
  p = __hfma2(p, f, v2AsH2(0x18001800u));
  const uint32_t exp2n = (v2AsU32(t) & 0x001F001Fu) << 10;
  return v2AsU32(__hmul2(p, v2AsH2(exp2n)));
}
__device__ __forceinline__ int rr4OffB64(int row, int c8) {
  return row * 64 + ((c8 ^ (row & 7)) << 3);
}
template <bool ANTI_CSE>
__device__ __forceinline__ void rr4Decode(int numRP, int Lq, int& rp, int& q0, int& h) {
  constexpr int RPG = 8;
  unsigned bx = blockIdx.x, by = blockIdx.y;
  if constexpr (ANTI_CSE) asm volatile("" : "+r"(bx), "+r"(by));
  const int nqBlk = (Lq + 127) >> 7;
  const int stripSz = RPG * nqBlk;
  const int strip = (int)bx / stripSz;
  const int rem = (int)bx - strip * stripSz;
  const int rp0 = strip * RPG;
  const int curG = (numRP - rp0 < RPG) ? (numRP - rp0) : RPG;
  const int qb = rem / curG;
  rp = rp0 + (rem - qb * curG);
  q0 = qb << 7;
  h = (int)by;
}
#endif

template <bool HAS_MASK>
__global__ void __launch_bounds__(512, 1)
ofoldFlash80V2RR4K(ofoldFlash80::AttnP16 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, RR = 4, MT = 2, BK = 64, BQ = 128;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);  // 32,768 B
  constexpr uint32_t B_BYTES  = (uint32_t)(BQ * BK * 2);          // 16,384 B
  constexpr uint32_t STAGE    = KV_BYTES + B_BYTES;               // 49,152 B
  static_assert(2 * STAGE == 98304, "96 KB exact 2-stage SMEM");
  extern __shared__ __align__(16) unsigned char dynSmem[];
  __shared__ uint32_t maskBitsS[2][RR][2];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7;
  const int tr = tid & 127;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const uint32_t smBase = sptr(dynSmem);

  const int numRP = (p.B + 3) >> 2;
  const int Lq = p.Lq;
  const int Lk = p.Lk;

  uint32_t qa[MT][2][4];
  {
    int rp, q0, h;
    rr4Decode<false>(numRP, Lq, rp, q0, h);
    const int rlRaw = rp * 4 + rg;
    const int rl = (rlRaw < p.B) ? rlRaw : (p.B - 1);
    const int kvRow0 = tr >> 2;
    const int kvC8   = tr & 3;
    const int bRow0  = tid >> 3;
    const int bC8    = tid & 7;
    const size_t kvOff0 = ((size_t)rl * (size_t)Lk + (size_t)kvRow0) * (size_t)p.ldk + (size_t)h * D + (size_t)(kvC8 * 8);
    const size_t bOff0  = (size_t)((long long)h * p.bH + (long long)((q0 + bRow0 < Lq) ? (q0 + bRow0) : 0) * p.bQ + bC8 * 8);
    const half* kbBase = p.k + kvOff0;
    const half* vbBase = p.v + kvOff0;
    const half* bBase  = p.biasH + bOff0;

    const uint32_t kSt0 = smBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vSt0 = kSt0 + (uint32_t)(BK * D * 2);
    const uint32_t bSt0 = smBase + KV_BYTES;
    const bool full0 = (BK <= Lk);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = kvRow0 + it * 32;
      const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
      if (full0) {
        v2CpAsync16Full(kSt0 + off, kbBase + (size_t)(it * 32) * (size_t)p.ldk);
        v2CpAsync16Full(vSt0 + off, vbBase + (size_t)(it * 32) * (size_t)p.ldv);
      } else {
        const bool ok = r < Lk;
        v2CpAsync16Pred(kSt0 + off, ok ? (kbBase + (size_t)(it * 32) * (size_t)p.ldk) : kbBase, ok);
        v2CpAsync16Pred(vSt0 + off, ok ? (vbBase + (size_t)(it * 32) * (size_t)p.ldv) : vbBase, ok);
      }
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int qr = bRow0 + it * 64;
      const bool ok = ((q0 + qr) < Lq) && (full0 || (bC8 * 8 < Lk));
      v2CpAsync16Pred(bSt0 + (uint32_t)(rr4OffB64(qr, bC8) * 2),
                      ok ? (bBase + (long long)(it * 64) * p.bQ) : bBase, ok);
    }
    if constexpr (HAS_MASK) {
      const float* maskBatch = p.mask + (size_t)((long long)(rl % p.mP) * p.mB);
      if (tr < 64) {
        const bool ok = (tr < Lk) && (maskBatch[tr] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((tr & 31) == 0) maskBitsS[0][rg][tr >> 5] = bits;
      }
    }
    v2CpAsyncCommit();

    const float scaleLog2e = rsqrtf(32.f) * kLog2e;
    const half* qb = p.q + (size_t)rl * (size_t)Lq * (size_t)p.ldq + (size_t)h * D;
    const float* qBiasH = p.qBias ? (p.qBias + (size_t)h * D) : nullptr;
    half* Qs = reinterpret_cast<half*>(dynSmem + STAGE) + (size_t)rg * BQ * D;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const int qi = q0 + r;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (qi < Lq) {
        const uint4 raw = *reinterpret_cast<const uint4*>(qb + (size_t)qi * (size_t)p.ldq + kvC8 * 8);
        float2 f0 = __half22float2(v2AsH2(raw.x));
        float2 f1 = __half22float2(v2AsH2(raw.y));
        float2 f2 = __half22float2(v2AsH2(raw.z));
        float2 f3 = __half22float2(v2AsH2(raw.w));
        if (qBiasH) {
          const float4 b0 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8);
          const float4 b1 = *reinterpret_cast<const float4*>(qBiasH + kvC8 * 8 + 4);
          f0.x += b0.x; f0.y += b0.y; f1.x += b0.z; f1.y += b0.w;
          f2.x += b1.x; f2.y += b1.y; f3.x += b1.z; f3.y += b1.w;
        }
        packed.x = v2AsU32(__float22half2_rn(make_float2(f0.x * scaleLog2e, f0.y * scaleLog2e)));
        packed.y = v2AsU32(__float22half2_rn(make_float2(f1.x * scaleLog2e, f1.y * scaleLog2e)));
        packed.z = v2AsU32(__float22half2_rn(make_float2(f2.x * scaleLog2e, f2.y * scaleLog2e)));
        packed.w = v2AsU32(__float22half2_rn(make_float2(f3.x * scaleLog2e, f3.y * scaleLog2e)));
      }
      *reinterpret_cast<uint4*>(Qs + offA32(r, kvC8)) = packed;
    }
    __syncthreads();

    const uint32_t qSm = smBase + STAGE + (uint32_t)(rg * BQ * D * 2);
    const int c8hi = lane >> 4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = (warp * MT + mt) * 16 + (lane & 15);
      ldsm4(qa[mt][0], qSm + (uint32_t)(offA32(qr, c8hi) * 2));
      ldsm4(qa[mt][1], qSm + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    }
  }

  auto issueStage = [&](int j0, int st, bool fullTile) {
    int tidI = (int)threadIdx.x;
    asm volatile("" : "+r"(tidI));
    const int rgI = tidI >> 7, trI = tidI & 127;
    const int kvRow0 = trI >> 2, kvC8 = trI & 3;
    const int bRow0 = tidI >> 3, bC8 = tidI & 7;
    int rpI, q0I, hI;
    rr4Decode<true>(numRP, Lq, rpI, q0I, hI);
    const int rlRawI = rpI * 4 + rgI;
    const int rlI = (rlRawI < p.B) ? rlRawI : (p.B - 1);
    const uint32_t stBase = sptr(dynSmem) + (st ? STAGE : 0u);
    const uint32_t kSt = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t vSt = kSt + (uint32_t)(BK * D * 2);
    const uint32_t bSt = stBase + KV_BYTES;
    const size_t jOff = ((size_t)rlI * (size_t)Lk + (size_t)(j0 + kvRow0)) * (size_t)p.ldk + (size_t)hI * D + (size_t)(kvC8 * 8);
    const half* kPtr = p.k + jOff;
    const half* vPtr = p.v + jOff;
    const half* bBaseI = p.biasH + (size_t)((long long)hI * p.bH + (long long)((q0I + bRow0 < Lq) ? (q0I + bRow0) : 0) * p.bQ + bC8 * 8);
    const half* bPtr = bBaseI + j0;
    const size_t kStep = (size_t)32 * (size_t)p.ldk;
    const long long bStep = 64LL * p.bQ;
    if (fullTile) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const uint32_t off = (uint32_t)(offA32(kvRow0 + it * 32, kvC8) * 2);
        v2CpAsync16Full(kSt + off, kPtr);
        v2CpAsync16Full(vSt + off, vPtr);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = (q0I + bRow0 + it * 64) < Lq;
        v2CpAsync16Pred(bSt + (uint32_t)(rr4OffB64(bRow0 + it * 64, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int r = kvRow0 + it * 32;
        const bool ok = (j0 + r) < Lk;
        const uint32_t off = (uint32_t)(offA32(r, kvC8) * 2);
        v2CpAsync16Pred(kSt + off, ok ? kPtr : p.k, ok);
        v2CpAsync16Pred(vSt + off, ok ? vPtr : p.v, ok);
        kPtr += kStep; vPtr += kStep;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const bool ok = ((q0I + bRow0 + it * 64) < Lq) && ((j0 + bC8 * 8) < Lk);
        v2CpAsync16Pred(bSt + (uint32_t)(rr4OffB64(bRow0 + it * 64, bC8) * 2), ok ? bPtr : bBaseI, ok);
        bPtr += bStep;
      }
    }
    if constexpr (HAS_MASK) {
      if (trI < 64) {
        const float* maskBatch = p.mask + (size_t)((long long)(rlI % p.mP) * p.mB);
        const int mj = j0 + trI;
        const bool ok = (mj < Lk) && (maskBatch[mj] != 0.f);
        const uint32_t bits = __ballot_sync(0xffffffffu, ok);
        if ((trI & 31) == 0) maskBitsS[st][rgI][trI >> 5] = bits;
      }
    }
    v2CpAsyncCommit();
  };

  const int numTiles = (Lk + BK - 1) / BK;

  float o[MT][4][4];
  float l0[MT], l1[MT];
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = v2AsH2(0xFC00FC00u);
    l0[mt] = 0.f; l1[mt] = 0.f;
#pragma unroll
    for (int et = 0; et < 4; ++et) { o[mt][et][0] = 0.f; o[mt][et][1] = 0.f; o[mt][et][2] = 0.f; o[mt][et][3] = 0.f; }
  }

  auto computeTile = [&](int st, bool isFirst, bool isLast, int tileIdx) {
    int laneC = (int)threadIdx.x & 31;
    asm volatile("" : "+r"(laneC));
    const int kRowL = laneC & 7;
    const int kC8 = laneC >> 3;
    const int vRowBase = ((laneC >> 3) & 1) * 8 + (laneC & 7);
    const int vC = laneC >> 4;
    const uint32_t stBase = sptr(dynSmem) + (st ? STAGE : 0u);
    const uint32_t kBase = stBase + (uint32_t)(rg * 2 * BK * D * 2);
    const uint32_t vBase = kBase + (uint32_t)(BK * D * 2);
    const uint32_t bBase = stBase + KV_BYTES;

    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = (warp * MT + mt) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, bBase + (uint32_t)(rr4OffB64(brow, nt + (lane >> 4)) * 2));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }

    uint32_t ka[4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      ldsm4(ka, kBase + (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        v2Mma16816f16(sh[mt][nt], qa[mt][0], ka[0], ka[1]);
        v2Mma16816f16(sh[mt][nt], qa[mt][1], ka[2], ka[3]);
      }
    }

    if constexpr (HAS_MASK) {
      const uint32_t mLo = maskBitsS[st][rg][0];
      const uint32_t mHi = maskBitsS[st][rg][1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t mb = (nt < 4) ? mLo : mHi;
        const int bit = ((nt & 3) << 3) + (tig << 1);
        const uint32_t keep = (((mb >> bit) & 1u) ? 0x0000ffffu : 0u) |
                              (((mb >> (bit + 1)) & 1u) ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    } else if (isLast) {
      const int j0L = tileIdx * BK;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jA = j0L + nt * 8 + tig * 2;
        const uint32_t keep = (jA < Lk ? 0x0000ffffu : 0u) | ((jA + 1) < Lk ? 0xffff0000u : 0u);
        const uint32_t ninf = (~keep) & 0xFC00FC00u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sh[mt][nt][0] = (sh[mt][nt][0] & keep) | ninf;
          sh[mt][nt][1] = (sh[mt][nt][1] & keep) | ninf;
        }
      }
    }

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = v2AsH2(sh[mt][0][0]), x1 = v2AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) {
        x0 = __hmax2_nan(x0, v2AsH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, v2AsH2(sh[mt][nt][1]));
      }
      bm[mt] = v2AsU32(__hmax2_nan(v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x5410u)),
                                   v2AsH2(__byte_perm(v2AsU32(x0), v2AsU32(x1), 0x7632u))));
      overBits |= v2AsU32(__hgtu2(__hsub2(v2AsH2(bm[mt]), mxh[mt]), v2AsH2(0x44004400u)));
    }

    if (isFirst || __any_sync(0xffffffffu, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
        m = v2AsU32(__hmax2_nan(v2AsH2(m), v2AsH2(__shfl_xor_sync(0xffffffffu, m, 2))));
        const __half2 nm = isFirst ? v2AsH2(m) : __hmax2_nan(mxh[mt], v2AsH2(m));
        if (!isFirst) {
          const float2 mf = __half22float2(mxh[mt]);
          const float2 nf = __half22float2(nm);
          const float c0 = (mf.x == -INFINITY && !isnan(nf.x)) ? 0.f : exp2f(mf.x - nf.x);
          const float c1 = (mf.y == -INFINITY && !isnan(nf.y)) ? 0.f : exp2f(mf.y - nf.y);
          l0[mt] *= c0;
          l1[mt] *= c1;
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
        }
        mxh[mt] = nm;
      }
    }

    auto getHm = [&](int mt, __half2& h0, __half2& h1) {
      uint32_t mu = v2AsU32(mxh[mt]);
      if ((mu & 0xffffu) == 0xFC00u) mu &= 0xffff0000u;
      if ((mu >> 16) == 0xFC00u)     mu &= 0x0000ffffu;
      h0 = v2AsH2(__byte_perm(mu, mu, 0x1010u));
      h1 = v2AsH2(__byte_perm(mu, mu, 0x3232u));
    };

    __half2 pSumH0[MT], pSumH1[MT];
    pSumH0[0] = pSumH1[0] = pSumH0[1] = pSumH1[1] = v2AsH2(0u);
    uint32_t va0[4], va1[4];
    ldsm4t(va0, vBase + (uint32_t)(offA32(vRowBase, vC) * 2));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int vRow = t * 16 + vRowBase;
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));
      const int nA = 2 * t, nB = 2 * t + 1;
      uint32_t pa[4];
      {
        __half2 h0, h1; getHm(0, h0, h1);
        pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nA][0]), h0)));
        pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nA][1]), h1)));
        pa[2] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[0][nB][0]), h0)));
        pa[3] = rr4Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[0][nB][1]), h1)));
        pSumH0[0] = __hadd2(pSumH0[0], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1[0] = __hadd2(pSumH1[0], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
        mma16816f32(o[0][0], pa, va0[0], va0[1]);
        mma16816f32(o[0][1], pa, va0[2], va0[3]);
        mma16816f32(o[0][2], pa, va1[0], va1[1]);
        mma16816f32(o[0][3], pa, va1[2], va1[3]);
      }
      {
        __half2 h0, h1; getHm(1, h0, h1);
        pa[0] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[1][nA][0]), h0)));
        pa[1] = v2Ex2HwH2(v2AsU32(__hsub2(v2AsH2(sh[1][nA][1]), h1)));
        pa[2] = rr4Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[1][nB][0]), h0)));
        pa[3] = rr4Ex2Deg3(v2AsU32(__hsub2(v2AsH2(sh[1][nB][1]), h1)));
        pSumH0[1] = __hadd2(pSumH0[1], __hadd2(v2AsH2(pa[0]), v2AsH2(pa[2])));
        pSumH1[1] = __hadd2(pSumH1[1], __hadd2(v2AsH2(pa[1]), v2AsH2(pa[3])));
        mma16816f32(o[1][0], pa, va0[0], va0[1]);
        mma16816f32(o[1][1], pa, va0[2], va0[3]);
        if (t + 1 < 4) ldsm4t(va0, vBase + (uint32_t)(offA32((t + 1) * 16 + vRowBase, vC) * 2));
        mma16816f32(o[1][2], pa, va1[0], va1[1]);
        mma16816f32(o[1][3], pa, va1[2], va1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 ps0 = __half22float2(pSumH0[mt]);
      const float2 ps1 = __half22float2(pSumH1[mt]);
      float s0 = ps0.x + ps0.y, s1 = ps1.x + ps1.y;
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      l0[mt] += s0; l1[mt] += s1;
    }
  };

  for (int tile = 0; tile < numTiles - 1; ++tile) {
    const int st = tile & 1;
    v2CpAsyncWait<0>();
    __syncthreads();
    const int nj0 = (tile + 1) * BK;
    issueStage(nj0, st ^ 1, nj0 + BK <= Lk);
    computeTile(st, tile == 0, false, tile);
  }

  const int lastTile = numTiles - 1;
  const int lastSt = lastTile & 1;
  v2CpAsyncWait<0>();
  __syncthreads();
  const bool hasG = (p.g != nullptr);
  if (hasG) {
    int rpG, q0G, hG;
    rr4Decode<true>(numRP, Lq, rpG, q0G, hG);
    const int rlG = (rpG * 4 + rg < p.B) ? (rpG * 4 + rg) : (p.B - 1);
    const int kvRow0 = tr >> 2, kvC8 = tr & 3;
    const half* gb = p.g + (size_t)rlG * (size_t)Lq * (size_t)p.ldg + (size_t)hG * D;
    const uint32_t gSt = sptr(dynSmem) + ((lastSt ^ 1) ? STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = kvRow0 + it * 32;
      const bool ok = (q0G + r) < Lq;
      v2CpAsync16Pred(gSt + (uint32_t)((r * D + kvC8 * 8) * 2),
                      gb + (size_t)(ok ? (q0G + r) : 0) * (size_t)p.ldg + kvC8 * 8, ok);
    }
    v2CpAsyncCommit();
  }
  computeTile(lastSt, numTiles == 1, (lastTile * BK + BK) > Lk, lastTile);

  if (hasG) v2CpAsyncWait<0>();
  __syncthreads();
  int rpE, q0E, hE;
  rr4Decode<true>(numRP, Lq, rpE, q0E, hE);
  const int rlRaw = rpE * 4 + rg;
  if (rlRaw >= p.B) return;

  const half* Gs = reinterpret_cast<const half*>(dynSmem + ((lastSt ^ 1) ? STAGE : 0u)) + (size_t)rg * BQ * D;
  const bool outHalf = (p.oH != nullptr);
  const float qNan = __int_as_float(0x7fc00000);
  if (outHalf) {
    half* Ys = reinterpret_cast<half*>(dynSmem + (lastSt ? STAGE : 0u)) + (size_t)(tid >> 5) * 32 * (D + 8);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int r0 = (warp * MT + mt) * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int c = et * 8 + tig * 2;
        float v00 = bad0 ? qNan : (o[mt][et][0] * inv0);
        float v01 = bad0 ? qNan : (o[mt][et][1] * inv0);
        float v10 = bad1 ? qNan : (o[mt][et][2] * inv1);
        float v11 = bad1 ? qNan : (o[mt][et][3] * inv1);
        if (hasG) {
          const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
          const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
          v00 *= v2SigmF(g0.x); v01 *= v2SigmF(g0.y);
          v10 *= v2SigmF(g1.x); v11 *= v2SigmF(g1.y);
        }
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g) * (D + 8) + c)     = __float22half2_rn(make_float2(v00, v01));
        *reinterpret_cast<__half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + c) = __float22half2_rn(make_float2(v10, v11));
      }
    }
    __syncwarp();
    half* outBase = p.oH + (size_t)rlRaw * (size_t)Lq * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
    for (int rBase = 0; rBase < 32; rBase += 8) {
      const int r = rBase + g, c = tig * 8, qi = q0E + warp * 32 + r;
      if (qi < Lq)
        *reinterpret_cast<uint4*>(outBase + (size_t)qi * (size_t)p.ldo + c) =
            *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 mf = __half22float2(mxh[mt]);
      const bool bad0 = isnan(mf.x) || (isinf(mf.x) && mf.x > 0.f) || isnan(l0[mt]) || isinf(l0[mt]);
      const bool bad1 = isnan(mf.y) || (isinf(mf.y) && mf.y > 0.f) || isnan(l1[mt]) || isinf(l1[mt]);
      const float inv0 = bad0 ? qNan : ((l0[mt] == 0.f) ? 0.f : (1.f / l0[mt]));
      const float inv1 = bad1 ? qNan : ((l1[mt] == 0.f) ? 0.f : (1.f / l1[mt]));
      const int r0 = (warp * MT + mt) * 16 + g, r1 = r0 + 8;
      const int i0 = q0E + r0, i1 = q0E + r1;
      if (i0 < Lq) {
        float* of0 = p.oF + ((size_t)rlRaw * (size_t)Lq + (size_t)i0) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad0 ? qNan : (o[mt][et][0] * inv0);
          float v1 = bad0 ? qNan : (o[mt][et][1] * inv0);
          if (hasG) {
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r0 * D + c));
            v0 *= v2SigmF(g0.x); v1 *= v2SigmF(g0.y);
          }
          *reinterpret_cast<float2*>(of0 + c) = make_float2(v0, v1);
        }
      }
      if (i1 < Lq) {
        float* of1 = p.oF + ((size_t)rlRaw * (size_t)Lq + (size_t)i1) * (size_t)p.ldo + (size_t)hE * D;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int c = et * 8 + tig * 2;
          float v0 = bad1 ? qNan : (o[mt][et][2] * inv1);
          float v1 = bad1 ? qNan : (o[mt][et][3] * inv1);
          if (hasG) {
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(Gs + r1 * D + c));
            v0 *= v2SigmF(g1.x); v1 *= v2SigmF(g1.y);
          }
          *reinterpret_cast<float2*>(of1 + c) = make_float2(v0, v1);
        }
      }
    }
  }
#else
  (void)p;
#endif
}

LF_OFOLD_FLASH80_INLINE bool readyV2RR4() {
#if !LF_OFOLD_FLASH80_HACC
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  static std::atomic<int> state[64] = {};
  const int cur = state[dev].load(std::memory_order_acquire);
  if (cur != 0) return cur > 0;
  if (capturingNow()) return false;
  int maxOptin = 0, perSm = 0;
  // Gate strictly to <=100 KiB SMEM parts (sm_86/sm_89/sm_120): on >=128 KiB parts (e.g. A100 sm_80),
  // RR2K runs 2 CTAs/SM (16 warps/SM) and outperforms 1-CTA/SM RR4K.
  if (cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      maxOptin < 98304 || perSm >= 131072) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes a0{}, a1{};
  int occ0 = 0, occ1 = 0;
  bool ok = cudaFuncGetAttributes(&a0, ofoldFlash80V2RR4K<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&a1, ofoldFlash80V2RR4K<false>) == cudaSuccess &&
            a0.ptxVersion >= 80 && a1.ptxVersion >= 80 &&
            a0.numRegs <= 128 && a1.numRegs <= 128 &&
            a0.localSizeBytes == 0 && a1.localSizeBytes == 0;
  if (ok) {
    ok = cudaFuncSetAttribute(ofoldFlash80V2RR4K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) == cudaSuccess &&
         cudaFuncSetAttribute(ofoldFlash80V2RR4K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) == cudaSuccess &&
         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, ofoldFlash80V2RR4K<true>,  512, 98304) == cudaSuccess &&
         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, ofoldFlash80V2RR4K<false>, 512, 98304) == cudaSuccess &&
         occ0 >= 1 && occ1 >= 1;
  }
  if (!ok) { (void)cudaGetLastError(); state[dev].store(-1, std::memory_order_release); return false; }
  state[dev].store(1, std::memory_order_release);
  return true;
#else
  return false;
#endif
}

template <bool HAS_MASK>
LF_OFOLD_FLASH80_INLINE bool canLaunchV2RR4(const AttnP16& p) {
  if (LF_OFOLD_FLASH80_HACC || p.D != 32 || p.bP != 1 || p.B < 32 || p.ldk != p.ldv) return false;
  if (p.Lq <= 0 || p.Lk <= 0 || p.H <= 0 || p.bQ < ((p.Lk + 7) & ~7)) return false;
  if (p.bH < (long long)p.Lq * p.bQ || ((p.bQ | p.bH) & 7) != 0) return false;
  if (p.ldq < 0 || p.ldk < 0 || p.ldg < 0 || p.ldo < 0) return false;
  if (((p.ldq | p.ldk | p.ldg | p.ldo) & 7) != 0) return false;
  if (!p.q || !p.k || !p.v || !p.biasH) return false;
  if (p.oH == nullptr && (p.oF == nullptr || (((uintptr_t)p.oF) & 7u) != 0)) return false;
  if ((((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | (uintptr_t)p.biasH |
        (uintptr_t)p.oH | (uintptr_t)p.g | (uintptr_t)p.qBias) & 15u) != 0) return false;
  size_t prod = 0;
  if (__builtin_mul_overflow((size_t)p.B, (size_t)p.Lk, &prod) ||
      __builtin_mul_overflow(prod, (size_t)p.ldk, &prod)) return false;
  if (__builtin_mul_overflow((size_t)p.B, (size_t)p.Lq, &prod) ||
      __builtin_mul_overflow(prod, (size_t)p.ldq, &prod)) return false;
  if (__builtin_mul_overflow((size_t)p.H, (size_t)p.bH, &prod)) return false;
  if constexpr (HAS_MASK) {
    if (!p.mask || p.mP <= 0 || p.mB < 0) return false;
    if (__builtin_mul_overflow((size_t)p.mP, (size_t)p.mB, &prod)) return false;
  }
  return readyV2RR4();
}
#endif  // LF_OFOLD_FLASH80_RR4

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion >= 80 outside capture.
LF_OFOLD_FLASH80_INLINE bool readyV2() {
#if LF_OFOLD_MOE_LP
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
  static LF_TLS int stateBuf[64] = {};
  int& state = stateBuf[dev];
  if (state != 0) return state > 0;
  if (capturingNow()) return false;
  cudaFuncAttributes a{};
#if LF_OFOLD_FLASH80_HACC
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80HaccK<32, 4, 2, 64, 3, true, 4>);
#else
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80V2K<32, 4, 64, 3, true, true, 4>);
#endif
  if (err != cudaSuccess) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  bool ok = (a.ptxVersion >= 80 && a.numRegs > 4);
#if LF_OFOLD_FLASH80_W6
  if (ok && (ofo::useW6OnDevice(LF_OFOLD_FLASH80_W6) || ofo::currentDeviceCc() >= 80)) {
    cudaFuncAttributes aw{}, aw2{};
#if LF_OFOLD_FLASH80_HACC
    err = cudaFuncGetAttributes(&aw, localAtomFlash80W6K<true, true>);
    cudaError_t err2 = cudaFuncGetAttributes(&aw2, ofoldFlash80HaccW6K<48, 4, 2, 64, 3, true, false, 0, 3>);
#else
    err = cudaFuncGetAttributes(&aw, localAtomFlash80W6K<false, true>);
    cudaError_t err2 = cudaFuncGetAttributes(&aw2, ofoldFlash80V2W6K<48, 4, 2, 64, 3, true, false, 3>);
#endif
    if (err != cudaSuccess || err2 != cudaSuccess) { cudaGetLastError(); ok = false; }
    else ok = (aw.ptxVersion >= 80 && aw2.ptxVersion >= 80 && aw.numRegs > 4 && aw2.numRegs > 4);
  }
#endif
#if LF_OFOLD_FLASH80_V4
  if (ok && !(ofo::useW6OnDevice(LF_OFOLD_FLASH80_W6) || ofo::currentDeviceCc() >= 80)) {
    cudaFuncAttributes a4{};
#if LF_OFOLD_FLASH80_HACC
    err = cudaFuncGetAttributes(&a4, localAtomFlash80K<true, true>);
#else
    err = cudaFuncGetAttributes(&a4, localAtomFlash80K<false, true>);
#endif
    if (err != cudaSuccess) { cudaGetLastError(); ok = false; }
    else ok = (a4.ptxVersion >= 80 && a4.numRegs > 4);
  }
#endif
  state = ok ? 1 : -1;
#if LF_OFOLD_FLASH80_W6 && LF_OFOLD_FLASH80_W6_RR2
  if (state == 1 && probeW6OnDevice()) (void)readyW6RR2();
  if (state == 1 && ofo::currentDeviceCc() >= 80) (void)readyW6RR2_48K();
#endif
#if LF_OFOLD_FLASH80_RR4
  if (state == 1) (void)readyV2RR4();
#endif
#else
  static LF_TLS int state = -1;
  if (state >= 0) return state == 1;
  if (capturingNow()) return false;
  cudaFuncAttributes a{};
#if LF_OFOLD_FLASH80_HACC
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80HaccK<32, 4, 2, 64, 3, true, 4>);
#else
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80V2K<32, 4, 64, 3, true, true, 4>);
#endif
  if (err != cudaSuccess) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  bool ok = (a.ptxVersion >= 80);
#if LF_OFOLD_FLASH80_W6
  if (ok && probeW6OnDevice()) {
    cudaFuncAttributes aw{}, aw2{};
#if LF_OFOLD_FLASH80_HACC
    err = cudaFuncGetAttributes(&aw, localAtomFlash80W6K<true, true>);
    cudaError_t err2 = cudaFuncGetAttributes(&aw2, ofoldFlash80HaccW6K<48, 4, 2, 64, 3, true, false, 0, 3>);
#else
    err = cudaFuncGetAttributes(&aw, localAtomFlash80W6K<false, true>);
    cudaError_t err2 = cudaFuncGetAttributes(&aw2, ofoldFlash80V2W6K<48, 4, 2, 64, 3, true, false, 3>);
#endif
    if (err != cudaSuccess || err2 != cudaSuccess) { cudaGetLastError(); ok = false; }
    else ok = (aw.ptxVersion >= 80 && aw2.ptxVersion >= 80);
  }
#endif
#if LF_OFOLD_FLASH80_V4
  if (ok && !ofo::useW6OnDevice(LF_OFOLD_FLASH80_W6)) {
    cudaFuncAttributes a4{};
#if LF_OFOLD_FLASH80_HACC
    err = cudaFuncGetAttributes(&a4, localAtomFlash80K<true, true>);
#else
    err = cudaFuncGetAttributes(&a4, localAtomFlash80K<false, true>);
#endif
    if (err != cudaSuccess) { cudaGetLastError(); ok = false; }
    else ok = (a4.ptxVersion >= 80);
  }
#endif
  state = ok ? 1 : 0;
#if LF_OFOLD_FLASH80_W6 && LF_OFOLD_FLASH80_W6_RR2
  if (state == 1 && probeW6OnDevice()) (void)readyW6RR2();
#endif
#if LF_OFOLD_FLASH80_RR4
  if (state == 1) (void)readyV2RR4();
#endif
#endif
#if LF_OFOLD_FLASH80_SPARSE
  if (state == 1) (void)readySparse();
#endif
  return state == 1;
}

LF_OFOLD_FLASH80_INLINE bool canLaunch16(int B, int Lq, int Lk, int H, int D,
                        long long ldq, long long ldk, long long ldv, long long ldg, long long ldo) {
  if (B <= 0 || Lq <= 0 || Lk <= 0 || H <= 0 || H > 32) return false;
  if (B > 65535 || H > 65535 || Lq > 65535 * 16) return false;
  if ((size_t)B * (size_t)((Lq + 15) / 16) > 0x7fffffffu) return false;
  if (D != 32 && D != 48 && D != 64) return false;
  if (((ldq | ldk | ldv | ldg | ldo) & 7) != 0) return false;
  return readyV2();
}

template <bool HAS_MASK>
LF_OFOLD_FLASH80_INLINE void launch16Masked(const AttnP16& p) {
#if LF_OFOLD_FLASH80_V4 || LF_OFOLD_FLASH80_W6
  auto makeGrid = [&](int bq) -> dim3 {
    const unsigned nq = (unsigned)((p.Lq + bq - 1) / bq);
    return dim3(nq * (unsigned)p.B, (unsigned)p.H, 1u);
  };
#else
  auto makeGrid = [&](int bq) -> dim3 {
    return dim3((unsigned)((p.Lq + bq - 1) / bq), (unsigned)p.H, (unsigned)p.B);
  };
#endif
  if (p.D == 32) {
#if LF_OFOLD_FLASH80_W6
    if (useW6FlashNow()) {
      auto makeGridRR2 = [&]() -> dim3 {
        const unsigned nq = (unsigned)((p.Lq + 127) / 128);
        const unsigned numRP = (unsigned)((p.B + 1) / 2);
        return dim3(nq * numRP, (unsigned)p.H, 1u);
      };
      const bool rr2Ok = (LF_OFOLD_FLASH80_W6_RR2 != 0 && p.bP == 1 && p.B >= 16 && p.ldk == p.ldv &&
                          (size_t)p.B * (size_t)p.Lk * (size_t)p.ldk <= 0x7fffffffu &&
                          (size_t)p.H * (size_t)p.bH <= 0x7fffffffu &&
                          (!HAS_MASK || (size_t)p.mP * (size_t)p.mB <= 0x7fffffffu) &&
                          readyW6RR2());
#if LF_OFOLD_FLASH80_HACC
#if LF_OFOLD_FLASH80_W6_CERT == 1
      if (rr2Ok && sparseAllowed() && p.Lk >= LF_OFOLD_FLASH80_W6_CERT_MIN_N && p.Lk >= 256 && p.Lk <= 65408) {
        const int nq = (p.Lq + 127) / 128;
        uint16_t* seedBuf = ofo::tmp<uint16_t>((size_t)p.H * (size_t)nq * 2u);
        dim3 sGrid((unsigned)nq, (unsigned)p.H, 1u);
        ofoldCertBiasSeedK<<<sGrid, 256, 0, STREAM>>>(p.biasH, p.bH, p.bQ, seedBuf, p.Lq, p.Lk, p.H);
        ofoldFlash80HaccRR2K<HAS_MASK, LF_OFOLD_FLASH80_W6_CERT_TAU><<<makeGridRR2(), 256, 65536, STREAM>>>(p, seedBuf);
        ofo::fr(seedBuf);
        return;
      }
      if (!rr2Ok && sparseAllowed() && p.Lk >= LF_OFOLD_FLASH80_W6_CERT_MIN_N && p.Lk >= 256) {
        const size_t n8c = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
        if (n8c >= 320) {
          ofoldFlash80HaccW6K<32, 4, 2, 64, 3, HAS_MASK, false, LF_OFOLD_FLASH80_W6_CERT_TAU, 4><<<makeGrid(128), 128, 0, STREAM>>>(p);
          return;
        }
      }
#endif
#if LF_OFOLD_FLASH80_SPARSE
      if (tryLaunchSparse32<HAS_MASK>(p)) return;
#endif
#if LF_OFOLD_FLASH80_W6_CERT >= 2
      if (rr2Ok && sparseAllowed() && p.Lk >= LF_OFOLD_FLASH80_W6_CERT_MIN_N && p.Lk >= 256 && p.Lk <= 65408) {
        const int nq = (p.Lq + 127) / 128;
        uint16_t* seedBuf = ofo::tmp<uint16_t>((size_t)p.H * (size_t)nq * 2u);
        dim3 sGrid((unsigned)nq, (unsigned)p.H, 1u);
        ofoldCertBiasSeedK<<<sGrid, 256, 0, STREAM>>>(p.biasH, p.bH, p.bQ, seedBuf, p.Lq, p.Lk, p.H);
        ofoldFlash80HaccRR2K<HAS_MASK, LF_OFOLD_FLASH80_W6_CERT_TAU><<<makeGridRR2(), 256, 65536, STREAM>>>(p, seedBuf);
        ofo::fr(seedBuf);
        return;
      }
      if (!rr2Ok && sparseAllowed() && p.Lk >= LF_OFOLD_FLASH80_W6_CERT_MIN_N && p.Lk >= 256) {
        const size_t n8c = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
        if (n8c >= 320) {
          ofoldFlash80HaccW6K<32, 4, 2, 64, 3, HAS_MASK, false, LF_OFOLD_FLASH80_W6_CERT_TAU, 4><<<makeGrid(128), 128, 0, STREAM>>>(p);
          return;
        }
      }
#endif
#if LF_OFOLD_FLASH80_W6_BK32
      if (LF_OFOLD_FLASH80_W6_RR2 != 0 && p.bP == 1 && p.B >= 16 && p.ldk == p.ldv &&
          p.bQ >= 0 && p.bH >= 0 && (!HAS_MASK || (p.mP > 0 && p.mB >= 0)) &&
          ((p.bQ | p.bH) & 7) == 0 && ((p.ldq | p.ldk | p.ldg | p.ldo) & 7) == 0 &&
          (size_t)p.Lq * (size_t)p.bQ <= (size_t)p.bH &&
          (p.oH != nullptr || (p.oF != nullptr && (((uintptr_t)p.oF) & 7u) == 0)) &&
          (((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | (uintptr_t)p.oH |
            (uintptr_t)p.biasH | (uintptr_t)p.g | (uintptr_t)p.qBias) & 15u) == 0 &&
          (size_t)p.B * (size_t)p.Lk * (size_t)p.ldk <= 0x7fffffffu &&
          (size_t)p.H * (size_t)p.bH <= 0x7fffffffu &&
          (!HAS_MASK || (size_t)p.mP * (size_t)p.mB <= 0x7fffffffu) &&
          readyW6RR2Bk32()) {
        ofoldFlash80HaccRR2Bk32K<HAS_MASK><<<makeGridRR2(), 256, 49152, STREAM>>>(p);
        return;
      }
#endif
      if (rr2Ok) {
        ofoldFlash80HaccRR2K<HAS_MASK, 0><<<makeGridRR2(), 256, 65536, STREAM>>>(p, nullptr);
        return;
      }
      {
        const size_t n8w = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
        if (n8w >= 320) {
          ofoldFlash80HaccW6K<32, 4, 2, 64, 3, HAS_MASK, false, 0, 4><<<makeGrid(128), 128, 0, STREAM>>>(p);
          return;
        }
      }
#else  // Exact 16-bit W6 D=32
      if (rr2Ok) {
        ofoldFlash80V2RR2K<HAS_MASK><<<makeGridRR2(), 256, 65536, STREAM>>>(p);
        return;
      }
#if LF_OFOLD_MOE_LP
      if (ofo::OFOLD_W6_ATTN && LF_OFOLD_FLASH80_W6_RR2 != 0 && p.bP == 1 && p.B >= 16 && p.ldk == p.ldv &&
          p.bQ >= 0 && p.bH >= 0 && p.mB >= 0 &&
          ((p.bQ | p.bH) & 7) == 0 &&
          (size_t)p.Lq * (size_t)p.bQ <= (size_t)p.bH &&
          (((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | (uintptr_t)p.oH |
            (uintptr_t)p.biasH | (uintptr_t)p.g | (uintptr_t)p.qBias) & 15u) == 0 &&
          (size_t)p.B * (size_t)p.Lk * (size_t)p.ldk <= 0x7fffffffu &&
          (size_t)p.H * (size_t)p.bH <= 0x7fffffffu &&
          (!HAS_MASK || (size_t)p.mP * (size_t)p.mB <= 0x7fffffffu) &&
          readyW6RR2_48K()) {
        const unsigned nq64 = (unsigned)((p.Lq + 63) / 64);
        const unsigned numRP64 = (unsigned)((p.B + 1) / 2);
        ofoldFlash80V2RR2_48K<HAS_MASK><<<dim3(nq64 * numRP64, (unsigned)p.H, 1u), 256, 49152, STREAM>>>(p);
        return;
      }
#endif
      const size_t n8W6 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
      const size_t n4W6 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
      if (n8W6 >= 320) {
        ofoldFlash80V2W6K<32, 4, 2, 64, 3, HAS_MASK, false, 4><<<makeGrid(128), 128, 0, STREAM>>>(p);
      } else if (n4W6 >= 320) {
        ofoldFlash80V2W6K<32, 4, 1, 64, 3, HAS_MASK, false, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
      } else {
        ofoldFlash80V2W6K<32, 2, 1, 64, 2, HAS_MASK, false, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
      }
      return;
#endif
    }
#endif  // LF_OFOLD_FLASH80_W6
#if LF_OFOLD_FLASH80_SPARSE
    if (tryLaunchSparse32<HAS_MASK>(p)) return;
#endif
#if LF_OFOLD_FLASH80_HACC
    const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
    const size_t n8 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
    if (n8 >= 320) {
      ofoldFlash80HaccK<32, 4, 2, 64, 3, HAS_MASK, 4><<<makeGrid(128), 128, 0, STREAM>>>(p);
    } else if (n4 >= 320) {
      ofoldFlash80HaccK<32, 4, 1, 64, 3, HAS_MASK, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
    } else {
      ofoldFlash80HaccK<32, 2, 1, 64, 2, HAS_MASK, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
    }
#else
#if LF_OFOLD_FLASH80_RR4
    if (canLaunchV2RR4<HAS_MASK>(p)) {
      const unsigned nq = (unsigned)((p.Lq + 127) / 128);
      const unsigned numRP = (unsigned)((p.B + 3) / 4);
      ofoldFlash80V2RR4K<HAS_MASK><<<dim3(nq * numRP, (unsigned)p.H, 1u), 512, 98304, STREAM>>>(p);
      return;
    }
#endif
    const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
    if (n4 >= 320) {
      ofoldFlash80V2K<32, 4, 64, 3, HAS_MASK, true, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
    } else {
      ofoldFlash80V2K<32, 2, 64, 2, HAS_MASK, true, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
    }
#endif
  } else if (p.D == 48) {
#if LF_OFOLD_FLASH80_W6
    if (useW6FlashNow()) {
      if (p.Lq <= 16) {
#if LF_OFOLD_FLASH80_HACC
        ofoldFlash80HaccW6K<48, 1, 1, 32, 3, HAS_MASK, false, 0, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
#else
        ofoldFlash80V2W6K<48, 1, 1, 32, 3, HAS_MASK, false, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
#endif
      } else {
        const size_t n8 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
        const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
        const size_t n2 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 31) / 32);
#if LF_OFOLD_FLASH80_HACC
#if LF_OFOLD_FLASH80_W6_CERT > 0
        if (sparseAllowed() && p.Lk >= LF_OFOLD_FLASH80_W6_CERT_MIN_N && p.Lk >= 256) {
          if (n8 >= 310) {
            ofoldFlash80HaccW6K<48, 4, 2, 64, 3, HAS_MASK, false, LF_OFOLD_FLASH80_W6_CERT_TAU, 3><<<makeGrid(128), 128, 0, STREAM>>>(p);
          } else if (n4 >= 310) {
            ofoldFlash80HaccW6K<48, 2, 2, 64, 2, HAS_MASK, false, LF_OFOLD_FLASH80_W6_CERT_TAU, 6><<<makeGrid(64), 64, 0, STREAM>>>(p);
          } else if (n2 >= 290) {
            ofoldFlash80HaccW6K<48, 2, 1, 64, 2, HAS_MASK, true, LF_OFOLD_FLASH80_W6_CERT_TAU, 5><<<makeGrid(32), 64, 0, STREAM>>>(p);
          } else {
            ofoldFlash80HaccW6K<48, 1, 1, 32, 3, HAS_MASK, false, 0, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
          }
          return;
        }
#endif
        if (n8 >= 310) {
          ofoldFlash80HaccW6K<48, 4, 2, 64, 3, HAS_MASK, false, 0, 3><<<makeGrid(128), 128, 0, STREAM>>>(p);
        } else if (n4 >= 310) {
          ofoldFlash80HaccW6K<48, 2, 2, 64, 2, HAS_MASK, false, 0, 6><<<makeGrid(64), 64, 0, STREAM>>>(p);
        } else if (n2 >= 290) {
          ofoldFlash80HaccW6K<48, 2, 1, 64, 2, HAS_MASK, true, 0, 5><<<makeGrid(32), 64, 0, STREAM>>>(p);
        } else {
          ofoldFlash80HaccW6K<48, 1, 1, 32, 3, HAS_MASK, false, 0, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
        }
#else  // Exact 16-bit W6 D=48
        if (n8 >= 310) {
          ofoldFlash80V2W6K<48, 4, 2, 64, 3, HAS_MASK, false, 3><<<makeGrid(128), 128, 0, STREAM>>>(p);
        } else if (n4 >= 310) {
          ofoldFlash80V2W6K<48, 4, 1, 64, 3, HAS_MASK, false, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
        } else if (n2 >= 290) {
          ofoldFlash80V2W6K<48, 2, 1, 64, 2, HAS_MASK, true, 5><<<makeGrid(32), 64, 0, STREAM>>>(p);
        } else {
          ofoldFlash80V2W6K<48, 1, 1, 32, 3, HAS_MASK, false, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
        }
#endif
      }
      return;
    }
#endif
#if LF_OFOLD_FLASH80_V4 && LF_OFOLD_FLASH80_HACC
    if (p.Lq <= 16) {
      ofoldFlash80HaccK<48, 1, 1, 32, 3, HAS_MASK, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
    } else {
      const size_t n8 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 127) / 128);
      const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
      const size_t n2 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 31) / 32);
      if (n8 >= 310) {
        ofoldFlash80HaccK<48, 4, 2, 64, 3, HAS_MASK, 3><<<makeGrid(128), 128, 0, STREAM>>>(p);
      } else if (n4 >= 310) {
        ofoldFlash80HaccK<48, 2, 2, 64, 2, HAS_MASK, 6><<<makeGrid(64), 64, 0, STREAM>>>(p);
      } else if (n2 >= 290) {
        ofoldFlash80HaccK<48, 2, 1, 64, 2, HAS_MASK, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
      } else {
        ofoldFlash80HaccK<48, 1, 1, 32, 3, HAS_MASK, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
      }
    }
#else
    int warps;
    if (p.Lq <= 16) warps = 1;
    else if (p.Lq <= 32) warps = 2;
    else {
      const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
      const size_t n2 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 31) / 32);
      if (n4 >= 320) warps = 4;
      else if (n2 >= 290) warps = 2;
      else warps = 1;
    }
    if (warps == 4) {
#if LF_OFOLD_FLASH80_HACC
      ofoldFlash80HaccK<48, 4, 1, 64, 3, HAS_MASK, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
#else
      ofoldFlash80V2K<48, 4, 64, 3, HAS_MASK, false, 4><<<makeGrid(64), 128, 0, STREAM>>>(p);
#endif
    } else if (warps == 2) {
#if LF_OFOLD_FLASH80_HACC
      ofoldFlash80HaccK<48, 2, 1, 64, 2, HAS_MASK, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
#else
      ofoldFlash80V2K<48, 2, 64, 2, HAS_MASK, true, 6><<<makeGrid(32), 64, 0, STREAM>>>(p);
#endif
    } else {
#if LF_OFOLD_FLASH80_HACC
      ofoldFlash80HaccK<48, 1, 1, 32, 3, HAS_MASK, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
#else
      ofoldFlash80V2K<48, 1, 32, 3, HAS_MASK, false, 8><<<makeGrid(16), 32, 0, STREAM>>>(p);
#endif
    }
#endif
  } else {  // D == 64 (localAtomAttention: Lq=32, Lk=128)
#if LF_OFOLD_FLASH80_W6
    if (useW6FlashNow() && p.Lq <= 32 && p.Lk <= 128) {
      const bool sampleSwiz = (p.bP > 0 && p.B > p.bP && (p.B % p.bP) == 0);
      const int nw = sampleSwiz ? p.bP : p.B;
      const int ns = sampleSwiz ? (p.B / p.bP) : 1;
      dim3 grid((unsigned)p.H, (unsigned)ns, (unsigned)nw);
#if LF_OFOLD_FLASH80_HACC
      localAtomFlash80W6K<true, HAS_MASK><<<grid, 64, 0, STREAM>>>(p, nw);
#else
      localAtomFlash80W6K<false, HAS_MASK><<<grid, 64, 0, STREAM>>>(p, nw);
#endif
      return;
    }
#endif
#if LF_OFOLD_FLASH80_V4
    if (p.Lq <= 32 && p.Lk <= 128) {
      const bool sampleSwiz = (p.bP > 0 && p.B > p.bP && (p.B % p.bP) == 0);
      const int nw = sampleSwiz ? p.bP : p.B;
      const int ns = sampleSwiz ? (p.B / p.bP) : 1;
      dim3 grid((unsigned)ns, (unsigned)p.H, (unsigned)nw);
#if LF_OFOLD_FLASH80_HACC
      localAtomFlash80K<true, HAS_MASK><<<grid, 64, 0, STREAM>>>(p, nw);
#else
      localAtomFlash80K<false, HAS_MASK><<<grid, 64, 0, STREAM>>>(p, nw);
#endif
      return;
    }
#endif
#if LF_OFOLD_FLASH80_HACC
    ofoldFlash80HaccK<64, 2, 1, 64, 2, HAS_MASK, 4><<<makeGrid(32), 64, 0, STREAM>>>(p);
#else
    ofoldFlash80V2K<64, 2, 64, 2, HAS_MASK, false, 4><<<makeGrid(32), 64, 0, STREAM>>>(p);
#endif
  }
}

LF_OFOLD_FLASH80_INLINE bool tryLaunch16(const AttnP16& p) {
  if (!p.biasH || (!p.oH && !p.oF)) return false;
  if ((p.bQ & 7) != 0) return false;
  if (!canLaunch16(p.B, p.Lq, p.Lk, p.H, p.D, p.ldq, p.ldk, p.ldv, p.g ? p.ldg : 0, p.ldo)) return false;
  const uintptr_t outPtr = p.oH ? (uintptr_t)p.oH : (uintptr_t)p.oF;
  if ((((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | outPtr | (uintptr_t)p.biasH) & 15u) != 0) return false;
  if (p.g && (((uintptr_t)p.g) & 15u) != 0) return false;
  if (p.qBias && (((uintptr_t)p.qBias) & 15u) != 0) return false;
  if (p.mask) launch16Masked<true>(p);
  else launch16Masked<false>(p);
  return true;
}

#endif  // LF_OFOLD_FLASH80_V2

#undef LF_OFOLD_FLASH80_INLINE
#endif  // LF_OFOLD_OWN(0)
#endif  // !LF_AF3_MAIN_TU

}  // namespace ofoldFlash80

#endif  // LF_OFOLD_FLASH80 || LF_OFOLD_FLASH80_V2

// mpfa12.h - GeForce RTX 50-series (sm_120a) producer-fused NVFP4 QK4 + MXFP8 PV8
// (2t+8u+x zero-shuffle Vt8, RR=2, BQ2=128, BK=32, 3-stage pipeline) pair-grid attention
// for IntelliFold-2 (C=512, H=8, D=64, --approx=2). Requires the MXFP8 grid input producer.
#pragma once
// Read the grid switch here so both the standalone consumer and the producer see it first.
#ifndef LF_MXFP8_GRID_SM12
#define LF_MXFP8_GRID_SM12 1      // (FoldBench, RTX PRO 6000, default mode, two seeds: on for the four models that passed, MXFP8_WIDE_MODEL)
#endif
#ifndef LF_MPFA12_SM12
#define LF_MPFA12_SM12 1
#endif
#if LF_MPFA12_SM12 < 0 || LF_MPFA12_SM12 > 1
#error "LF_MPFA12_SM12 must be 0 or 1"
#endif

// Without mx8grid12_mpfa_tu.cu's producer there is no MPFA entry point to call.
#if LF_MPFA12_SM12 && !LF_MXFP8_GRID_SM12
#undef LF_MPFA12_SM12
#define LF_MPFA12_SM12 0
#endif

#ifndef LF_MPFA12_RR3_SM12
#define LF_MPFA12_RR3_SM12 0
#endif
#if LF_MPFA12_RR3_SM12 != 0 && LF_MPFA12_RR3_SM12 != 1
#error "LF_MPFA12_RR3_SM12 must be 0 or 1"
#endif

// Without an explicit #1856 experiment, use both changes together only
// for the R21 mode and card. Defining either switch retains the old matrix.
#if !defined(LF_MPFA_STATIC_PRIO_SM12) && !defined(LF_IF2_PRO188_SM12) && LF_MPFA12_SM12 && !LF_MPFA12_RR3_SM12
#define LF_IF2_R21_DEFAULT 1
#else
#define LF_IF2_R21_DEFAULT 0
#endif

#ifndef LF_MPFA_STATIC_PRIO_SM12
#define LF_MPFA_STATIC_PRIO_SM12 0
#endif
#if LF_MPFA_STATIC_PRIO_SM12 != 0 && LF_MPFA_STATIC_PRIO_SM12 != 1
#error "LF_MPFA_STATIC_PRIO_SM12 must be 0 or 1"
#endif

#ifndef LF_IF2_PRO188_SM12
#define LF_IF2_PRO188_SM12 LF_IF2_R21_DEFAULT
#endif
#if LF_IF2_PRO188_SM12 != 0 && LF_IF2_PRO188_SM12 != 1
#error "LF_IF2_PRO188_SM12 must be 0 or 1"
#endif

#if LF_MPFA12_SM12
#include "h90_api.h"
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mpfa12 {
constexpr int D = 64;
constexpr int BQ = 64;
constexpr int BQ2 = 128;
constexpr int BK = 32;
constexpr int RR = 2;
constexpr int WARPS = 4;

// Per-row padded K/V/scale layout + 128-query bias tile (3 stages = 59,520 B, 1 CTA/SM on sm_120).
constexpr size_t PQ4_P_KST = (size_t)BK * 48u;
constexpr size_t PQ4_P_VST = (size_t)D * 48u;
constexpr size_t PQ4_P_RST = PQ4_P_KST + PQ4_P_VST + (size_t)BK * 4u + (size_t)D;
constexpr size_t PQ4_M2_BST = (size_t)BQ2 * 80u;
constexpr size_t PQ4_M2_STG = (size_t)RR * PQ4_P_RST + PQ4_M2_BST;
constexpr size_t PQ4_M2_SMEM = 3u * PQ4_M2_STG;

struct Buffers {
  uint8_t* qPack;   // [rows, H, nPad, 32] (NVFP4 e2m1)
  uint8_t* qSf;     // [rows, H, nPad, 4]  (ue4m3)
  uint8_t* kPack;   // [rows, H, nPad, 32]
  uint8_t* kSf;     // [rows, H, nPad, 4]
  uint8_t* vt8;     // [rows, H, nPad/32, 64, 32] with 2t+8u+x perm inside each 16-key half
  uint8_t* sfV;     // [rows, H, nPad/32, 64] (ue8m0)
  half* gOut;       // [rows, n, H*64] (half, gate+bias already applied)
  int n;
  int nPad;
  int heads;
  size_t rows;
  float qScale;     // 1/sqrt(64) * LOG2E
  int useFp4;       // 1 = PQ4 (always 1 in this trimmed module)
  int useRht;       // 1 = BentHad64 on Q & K before FP4 quant
  const half* biasWbT = nullptr;
  half* biasOut = nullptr;
  int biasStride = 0;
  bool biasSwap = false;
  float biasScale = 1.f;
};

// Shared card check for the 170-SM GeForce and the 188-SM RTX PRO 6000 Workstation and Server Edition.
// Cache device properties only. The model and mode are selected per job.
LF_SM120_FALSE(bool geforce12(cudaStream_t stream, bool proOnly = false));
LF_SM120_FALSE(bool ready(cudaStream_t stream));
LF_SM120_FALSE(bool producerReady(cudaStream_t stream));

// Launch fused producer attention (writes Bf16 or Half directly, or E4M3 + UE8M0 sfG8 when sfG8 != nullptr).
LF_SM120_ACTION(void launchAttnBf16(const Buffers& b, const half* bias, int biasStride, __nv_bfloat16* out,
                    size_t outRowStride, size_t outPosStride, int sw, unsigned* pvOvf, cudaStream_t stream,
                    uint8_t* sfG8 = nullptr));
LF_SM120_ACTION(void launchAttnHalf(const Buffers& b, const half* bias, int biasStride, half* out,
                    size_t outRowStride, size_t outPosStride, int sw, unsigned* pvOvf, cudaStream_t stream,
                    uint8_t* sfG8 = nullptr));

// Fused producer entrypoint (implemented in mx8grid12_mpfa_tu.cu using mx8GridInMpfa512* kernels).
LF_SM120_FALSE(bool launchGridInPairMpfa(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                          const void* tmW, const uint16_t* sfW, const float* gateBias,
                          const Buffers& b, uint8_t* x8, uint16_t* sfX,
                          size_t r0, int rChunk, unsigned* ovf, cudaStream_t stream,
                          const uint8_t* preX8 = nullptr, const uint16_t* preSfX8 = nullptr,
                          const void* tmW4 = nullptr, const uint32_t* sfW4 = nullptr,
                          const float* dScaleW4 = nullptr, uint8_t* x4 = nullptr,
                          uint32_t* sfX4 = nullptr, float* invAX4 = nullptr,
                          int nv4Mask = 0, const uint32_t* preSfX4 = nullptr, const float* preInvAX4 = nullptr,
                          cudaError_t* launchErr = nullptr));
}  // namespace mpfa12
#endif

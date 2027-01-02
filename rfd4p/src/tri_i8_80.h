// Ampere (sm_80..sm_88) INT8 IMMA + RHad64 Triangle Input (C=384, H=256) for RFD4-Proteina.
// Flat POD Params structs + standalone TU launch entrypoints (zero common.cuh bloat in TU).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#ifndef __CUDACC_RTC__
#include <type_traits>
#endif

#ifndef LF_RFD4P_I8_TRI80
#define LF_RFD4P_I8_TRI80 0
#endif

#ifndef LF_RFD4P_TRIIN8_SM89
#define LF_RFD4P_TRIIN8_SM89 0
#endif
#if LF_RFD4P_TRIIN8_SM89 < 0 || LF_RFD4P_TRIIN8_SM89 > 1
#error "LF_RFD4P_TRIIN8_SM89 must be 0 or 1"
#endif

#ifndef LF_RFD4P_CONTR_FP8_SM89
#define LF_RFD4P_CONTR_FP8_SM89 0
#endif
#if LF_RFD4P_CONTR_FP8_SM89 < 0 || LF_RFD4P_CONTR_FP8_SM89 > 2
#error "LF_RFD4P_CONTR_FP8_SM89 must be 0, 1, or 2"
#endif
#if LF_RFD4P_CONTR_FP8_SM89 && !LF_RFD4P_TRIIN8_SM89
#error "LF_RFD4P_CONTR_FP8_SM89 requires LF_RFD4P_TRIIN8_SM89=1"
#endif

#ifndef LF_RFD4P_TRIIN_WHOLEK_SM89
#define LF_RFD4P_TRIIN_WHOLEK_SM89 0
#endif
#if LF_RFD4P_TRIIN_WHOLEK_SM89 < 0 || LF_RFD4P_TRIIN_WHOLEK_SM89 > 1
#error "LF_RFD4P_TRIIN_WHOLEK_SM89 must be 0 or 1"
#endif
#if LF_RFD4P_TRIIN_WHOLEK_SM89 && !(LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89)
#error "LF_RFD4P_TRIIN_WHOLEK_SM89 requires LF_RFD4P_CONTR_FP8_SM89 and LF_RFD4P_TRIIN8_SM89=1"
#endif

#ifndef LF_RFD4P_GATE_U8_SM89
#define LF_RFD4P_GATE_U8_SM89 0
#endif
#if LF_RFD4P_GATE_U8_SM89 < 0 || LF_RFD4P_GATE_U8_SM89 > 1
#error "LF_RFD4P_GATE_U8_SM89 must be 0 or 1"
#endif
#if LF_RFD4P_GATE_U8_SM89 && !LF_RFD4P_TRIIN8_SM89
#error "LF_RFD4P_GATE_U8_SM89 requires LF_RFD4P_TRIIN8_SM89=1"
#endif

#ifndef LF_RFD4P_TRIOUT_ZS_SM89
#define LF_RFD4P_TRIOUT_ZS_SM89 0
#endif
#if LF_RFD4P_TRIOUT_ZS_SM89 < 0 || LF_RFD4P_TRIOUT_ZS_SM89 > 1
#error "LF_RFD4P_TRIOUT_ZS_SM89 must be 0 or 1"
#endif
#if LF_RFD4P_TRIOUT_ZS_SM89 && !LF_RFD4P_GATE_U8_SM89
#error "LF_RFD4P_TRIOUT_ZS_SM89 requires LF_RFD4P_GATE_U8_SM89=1"
#endif

#define LF_RFD4P_I8_TRI_ANY (LF_RFD4P_I8_TRI80 || LF_RFD4P_TRIIN8_SM89)

namespace rfd4p {
namespace tri_i8_80 {

inline constexpr int TRI_C = 384;
inline constexpr int TRI_H = 256;
// Guarded to N >= 256 (pairs >= 65,536): below N=256 exact 16-bit triInK is faster on sm_80.
inline constexpr int TRI_IN_MIN_N = 256;
inline constexpr size_t TRI_IN_MIN_PAIRS = (size_t)TRI_IN_MIN_N * (size_t)TRI_IN_MIN_N;
inline constexpr int TRI_IN_NAB64 = TRI_H / 16;                 // 16 tiles of BN=64 (a/b proj 32 + gate 32)
inline constexpr int TRI_IN_NG64  = TRI_C / 64;                 //  6 tiles of BN=64 (linear_g)
inline constexpr int TRI_IN_NT64  = TRI_IN_NAB64 + TRI_IN_NG64; // 22 tiles total (1408 cols)

// Packed triIn INT8 slab (16-byte aligned, single contiguous allocation):
//   [0 .. 540,672)         W_q: [22 tiles][6 blk64][64 n][64 k] int8 (RHad64 along K=384; linear_g in nperm32 order)
//   [540,672 .. 546,304)   sW:  [1408] float per-column scale
inline constexpr size_t TRI_IN_WQ_BYTES     = (size_t)TRI_IN_NT64 * 64u * (size_t)TRI_C;  // 540,672 B
inline constexpr size_t TRI_IN_SW_BYTES     = (size_t)TRI_IN_NT64 * 64u * sizeof(float);  //   5,632 B
inline constexpr size_t TRI_IN_PACKED_BYTES = TRI_IN_WQ_BYTES + TRI_IN_SW_BYTES;          // 546,304 B

static_assert((TRI_IN_WQ_BYTES & 15u) == 0 && (TRI_IN_PACKED_BYTES & 15u) == 0,
              "all slab sections must be 16-byte aligned");

// Flat POD structs (GCC 11 / nvcc ABI identical, no inheritance).
struct TriInPackParams {
  const float* ap;      // [256, 384] f32
  const float* ag;      // [256, 384] f32
  const float* bp;      // [256, 384] f32
  const float* bg;      // [256, 384] f32
  const float* gl;      // [384, 384] f32
  uint8_t*     packed;  // [TRI_IN_PACKED_BYTES]
};

struct TriInRunParams {
  const half*    X;        // [pairs_raw, 384] raw z (when stats != nullptr) or pre-normed zNorm
  const float*   mask;     // [pairs_raw] optional pairMask
  const float2*  stats;    // [pairs_raw] optional (mean, invStd) for RAW LN
  const float*   lnW;      // [384] optional layer_norm_in.weight (used when stats != nullptr)
  const float*   lnB;      // [384] optional layer_norm_in.bias   (used when stats != nullptr)
  const uint8_t* packed;   // [TRI_IN_PACKED_BYTES]
  half*          a;        // [256][cs] channel-major
  half*          b;        // [256][cs] channel-major
  half*          t2;       // [pp][384] row-major linear_g output
  size_t         pp;       // number of places (pairs or gnp*gnp)
  size_t         cs;       // plane stride (multiple of 8, >= pp)
  unsigned       gn;       // 0 if unpadded, else n
  unsigned       gnp;      // 0 if unpadded, else padded grid dim (>= n)
  int            nGroups;  // 0 => auto (1, 2, or 4 for >=91% wave fill on A100/A30)
  uint8_t*       a8;       // optional e4m3 output [256][cs] (used when launchTriInF8 is called)
  uint8_t*       b8;       // optional e4m3 output [256][cs]
  uint8_t*       t2u8;     // optional post-sigmoid UNORM8 gate output [pp][384] (255 = qNaN)
  float          abScale;  // global e4m3 scale for a8/b8
  int            transposeAB;  // 0 => outgoing (linear), 1 => incoming (transpose a8/b8, keep t2 original)
};

#ifndef __CUDACC_RTC__
static_assert(std::is_standard_layout_v<TriInPackParams> && std::is_trivially_copyable_v<TriInPackParams>,
              "TriInPackParams must be flat POD");
static_assert(std::is_standard_layout_v<TriInRunParams> && std::is_trivially_copyable_v<TriInRunParams>,
              "TriInRunParams must be flat POD");

bool triInKernelReady();
void packTriInWeights(const TriInPackParams& p, cudaStream_t stream);
bool launchTriIn(const TriInRunParams& p, cudaStream_t stream);
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
bool triInF8KernelReady();
bool launchTriInF8(const TriInRunParams& p, cudaStream_t stream);
#endif
#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
bool triInGateU8KernelReady();
bool launchTriInGateU8(const TriInRunParams& p, cudaStream_t stream);
#if LF_RFD4P_CONTR_FP8_SM89
bool triInF8GateU8KernelReady();
bool launchTriInF8GateU8(const TriInRunParams& p, cudaStream_t stream);
#endif
#endif
#endif

}  // namespace tri_i8_80
}  // namespace rfd4p

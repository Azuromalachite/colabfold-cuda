// Gen-2 Per-rg4 SeerAttention (Q11_srK8+886) Producer Metadata & Selector Contract
// LF_FL_SP_SEER defaults to 1. AF3 gates eligible sparse passes on --approx=2 --spatt.
// Set LF_FL_SP_SEER=0 to exclude the box selector.
//   - spBufDev()   : 1,048,640 B (16 u32 header + 512 * 16 * 32 per-rg4 itemMask[(g * heads + h) * 32 + qt])
//   - buf[0] == 2u : per-rg4 itemMask mode (consumer unions g | (g+1) on PAIR8 tail before popcount)
//   - Producer     : vectorized zero-conflict SMEM reductions emit per-row FP16 qMean (256B) + exact E4M3 K box
//                    (256B {kMin,kMax} via 4-way uint32 LDS.32 + __vminu4/__vmaxu4) directly from Ys SMEM
//                    in parallel with TMA store (0 atomics, 0 cudaMemset, 0 extra SMEM, 0 extra barriers).
//   - v2 Selector  : biasTileK<BIAS_T> + biasMaskK + seerRg4MaskK (defined in flash90_4x4_8_tu.cu),
//                    with per-rg4 uncertain-row dense fallback (LF_FL_SP_SEER_FB_TAU=12 log2 units).
//   - v3 (#1126) reuses the same allocation sizes for qBox and bLse.
//     The mean selector and 16-bit producers retain their FP16 buffers.
#pragma once
#include "af2_only.h"
#include "seer16_adapt.h"
#include "bilinear_qk32.h"

#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL16_SP_SEER
#define LF_FL16_SP_SEER 1   // --approx=2, OpenBind-0 in 16 bits; FoldBench, six seeds: DockQ x100 +0.83 [-0.24, +2.06]
#endif
// The byte producer, the grid-out launcher and the sparse dispatcher must agree.
#ifndef LF_FL16_SEER_BYTES
#define LF_FL16_SEER_BYTES 0
#endif
#ifndef LF_FL8_SP_SEER_4K
#define LF_FL8_SP_SEER_4K 1   // --approx=2 in 8 bits; FoldBench, twelve seeds, DockQ x100: OpenBind-0 +0.44 [-0.07, +1.17], Boltz-2 +0.04, RoseTTAFold3 -0.01
#endif
// AF2 eight-bit pair attention is opt-in and uses the 64-bit mean selector only.
// Keep its enable independent of the sixteen-bit consumer.
#ifndef LF_AF2_SEER
#define LF_AF2_SEER 0
#endif
#define LF_AF2_SEER8_ON (LF_AF2_SEER != 0 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0)
#define LF_AF2_SEER16_ON (LF_AF2_SEER16 != 0 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0)
#define LF_AF2_SEER_ON (LF_AF2_SEER8_ON || LF_AF2_SEER16_ON)
#ifndef LF_AF2_MSA16_SP
#define LF_AF2_MSA16_SP 0
#endif
#define LF_AF2_MSA16_SP_ON (LF_AF2_MSA16_SP != 0 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SEER_WIDE != 0)
#ifndef LF_AF2_MSA8_SP
#define LF_AF2_MSA8_SP 0
#endif
#if LF_AF2_MSA8_SP != 0 && LF_AF2_MSA8_SP != 1
#error "LF_AF2_MSA8_SP must be 0 or 1"
#endif
#define LF_AF2_MSA8_SP_ON (LF_AF2_MSA8_SP != 0 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0 && LF_FL8_SEER_WIDE != 0)
#ifndef LF_FL8_SEER_4K_MIN_N
#define LF_FL8_SEER_4K_MIN_N 900
#endif
// Hopper only, experimental 577..768 band (WARP C367). Model bits as in
// LF_FL_SEER8_MODELS, also requires joint selection on that model.
// Test the unfiltered band first, without an early-pass density decision.
#ifndef LF_FL8_SEER_SHORT
#define LF_FL8_SEER_SHORT 0
#endif
#if LF_FL8_SEER_SHORT < 0 || LF_FL8_SEER_SHORT > 7
#error "LF_FL8_SEER_SHORT must be a model mask in 0..7"
#endif
#ifndef LF_FL_SEER_VARISO
#define LF_FL_SEER_VARISO 0
#endif
#ifndef LF_FL8_SEER_4K_K
#define LF_FL8_SEER_4K_K (LF_FL_SEER_VARISO ? 4 : 6)
#endif
// Wide gated pair attention. Bits 1 and 2 select the Mol-1 and OpenDDE
// pairformers. Bit 4 selects Mol-1 MSA blocks' 14-head pair attention.
// Bit 8 selects the Protenix-2 pairformer (eight heads).
#ifndef LF_FL8_SEER_WIDE
#define LF_FL8_SEER_WIDE 8
#endif
// #1366 uses every token in the means. The existing wide selector uses
// alternating tokens with opposite parity on adjacent rows.
#ifndef LF_FL8_SEER_WIDE_ALL
#define LF_FL8_SEER_WIDE_ALL 0
#endif
#ifndef LF_FL8_SEER_WIDE_MIN_N
#define LF_FL8_SEER_WIDE_MIN_N 900
#endif
#ifndef LF_FL8_SEER_WIDE_K
#define LF_FL8_SEER_WIDE_K 6
#endif
#ifndef LF_FL8_SEER_WIDE_REDUX
#define LF_FL8_SEER_WIDE_REDUX 0
#endif
#if LF_FL8_SEER_WIDE && LF_FL8_SEER_WIDE_MIN_N < 700
#error "LF_FL8_SEER_WIDE_MIN_N: the gated kernel's sparse form starts at 700 tokens"
#endif
#if LF_FL8_SEER_WIDE && !LF_FL8_SP_SEER_4K
#error "LF_FL8_SEER_WIDE needs LF_FL8_SP_SEER_4K (the 64-bit tile masks)"
#endif
// R9, H200, six paired seeds. Protenix-2 only. Whole-set mean DockQ x100
// -0.08 [-0.47, +0.21], folded -0.27 [-1.70, +0.67]. Ligand success unchanged.
#ifndef LF_FL16_SEER_WIDE
#define LF_FL16_SEER_WIDE 1 // Bits 1 Protenix-2, 2 Mol-1, 4 OpenDDE
#endif
// Preserve the explicit model override used by earlier builds. WIDE=0
// still compiles the path out. The 8-bit selector uses different bits.
#ifndef LF_FL16_SEER_WIDE_MODELS
#define LF_FL16_SEER_WIDE_MODELS LF_FL16_SEER_WIDE
#endif
#if LF_FL16_SEER_WIDE < 0 || LF_FL16_SEER_WIDE > 7 || LF_FL16_SEER_WIDE_MODELS < 0 || LF_FL16_SEER_WIDE_MODELS > 7
#error "LF_FL16_SEER_WIDE and LF_FL16_SEER_WIDE_MODELS are three-bit masks"
#endif
#ifndef LF_FL16_SEER_WIDE_MIN_N
#define LF_FL16_SEER_WIDE_MIN_N 961
#endif
#ifndef LF_FL16_SEER_WIDE_K
#define LF_FL16_SEER_WIDE_K 6
#endif
#ifndef LF_FL16_SEER_WIDE_STRIDE
#define LF_FL16_SEER_WIDE_STRIDE 4
#endif
#include "seer_d64.h"
#if LF_FL64_SEER_H8
#include "seer_d64_h8.h"
#endif
#ifndef LF_FL64_SEER_MIN_N
#define LF_FL64_SEER_MIN_N 961
#endif
#ifndef LF_FL64_SEER_K
#define LF_FL64_SEER_K 6
#endif
#ifndef LF_FL64_SEER_STRIDE
#define LF_FL64_SEER_STRIDE 4
#endif
#ifndef LF_FL64_SEER_JOINT
#define LF_FL64_SEER_JOINT 0        // 1: fresh-every-call joint per-item softmax-mass selector for D=64 (Chai-1, --approx=2 only)
#endif
#ifndef LF_FL64_SEER_JOINT_F
#define LF_FL64_SEER_JOINT_F 70     // D=64 cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL64_SEER_JOINT_T
#define LF_FL64_SEER_JOINT_T 75     // D=64 marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL64_SEER_JOINT_MAX_K
#define LF_FL64_SEER_JOINT_MAX_K 64
#endif
#ifndef LF_FL64_SEER_JOINT_MIN_K
#define LF_FL64_SEER_JOINT_MIN_K 3
#endif
#ifndef LF_FL64_SEER_SCAN
#define LF_FL64_SEER_SCAN 0         // 0: scan sampled tokens (stride) in D=64 joint selector; 1: scan all tokens
#endif
#if LF_FL64_SEER_JOINT && !LF_FL64_SEER
#error "LF_FL64_SEER_JOINT requires LF_FL64_SEER=1"
#endif
#ifndef LF_FL64_SEER8
#define LF_FL64_SEER8 1              // 1: fresh-every-call joint sparse packed-key 8-bit D=64 (Chai-1 d64v8, --approx=2 --spatt only; passed FoldBench, round R11)
#endif
#ifndef LF_FL64_SEER8_MIN_N
#define LF_FL64_SEER8_MIN_N 961      // length floor for packed-key 8-bit Chai-1
#endif
#ifndef LF_FL64_SEER8_JOINT_F
#define LF_FL64_SEER8_JOINT_F 70     // 8-bit D=64 cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL64_SEER8_JOINT_T
#define LF_FL64_SEER8_JOINT_T 75     // 8-bit D=64 marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL64_SEER8_JOINT_MAX_K
#define LF_FL64_SEER8_JOINT_MAX_K 64
#endif
#ifndef LF_FL64_SEER8_JOINT_MIN_K
#define LF_FL64_SEER8_JOINT_MIN_K 3
#endif
#ifndef LF_FL64_SEER8_STRIDE
#define LF_FL64_SEER8_STRIDE 4
#endif
#ifndef LF_FL64_SEER8_SCAN
#define LF_FL64_SEER8_SCAN 0         // 0: scan sampled tokens (stride) in packed 8-bit D=64 selector; 1: scan all tokens
#endif
#ifndef LF_FL8_SP_SEER_SM100
#define LF_FL8_SP_SEER_SM100 0  // #1355, B200
#endif
#include "seer_sm12.h"
#ifndef LF_FL8_SEER_JOINT_F
#define LF_FL8_SEER_JOINT_F (LF_FL_SEER_VARISO ? 55 : 70)  // 8-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL8_SEER_JOINT_T
#define LF_FL8_SEER_JOINT_T (LF_FL_SEER_VARISO ? 120 : 75) // 8-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL16_SEER_JOINT_F
#define LF_FL16_SEER_JOINT_F (LF_FL_SEER_VARISO ? 55 : 70) // 16-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL16_SEER_JOINT_T
#define LF_FL16_SEER_JOINT_T (LF_FL_SEER_VARISO ? 110 : 60) // 16-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL_SEER_JOINT_MIN_K
#define LF_FL_SEER_JOINT_MIN_K 3
#endif
#ifndef LF_FL8_SEER_JOINT_MAX_K
#define LF_FL8_SEER_JOINT_MAX_K 64 // max tiles per item (64 = uncapped WARP F/T policy)
#endif
// GENIE #1399 isolated the cap from the joint selection algorithm.
// Limit the experiment to the measured 8-bit model and length interval.
#ifndef LF_FL8_SEER_OB_CAP6
#define LF_FL8_SEER_OB_CAP6 0
#endif
#ifndef LF_FL16_SEER_JOINT_MAX_K
#define LF_FL16_SEER_JOINT_MAX_K 64 // max tiles per item (64 = uncapped WARP F/T policy)
#endif
// Own-row 64-key tile forcing for 4-head LF_FL_SEER_JOINT (default 3 = both 8-bit & 16-bit own-row pinned,
// matching existing spDiag=2u / WARP C364 OWN=1; bit 0 = 8-bit, bit 1 = 16-bit; 0 disables own-row forcing).
#ifndef LF_FL_SEER_JOINT_OWN
#define LF_FL_SEER_JOINT_OWN 3
#endif
// Derived defaults for LF_FL16_SEER_ADAPT (primary switch & schedule bounds in seer16_adapt.h).
#ifndef LF_FL16_SEER_ADAPT_K0
#define LF_FL16_SEER_ADAPT_K0 LF_FL16_SEER_K
#endif
#ifndef LF_FL16_SEER_ADAPT_EK
#define LF_FL16_SEER_ADAPT_EK LF_FL16_SEER_K
#endif
#ifndef LF_FL16_SEER_ADAPT_F0
#define LF_FL16_SEER_ADAPT_F0 LF_FL16_SEER_JOINT_F
#endif
#ifndef LF_FL16_SEER_ADAPT_F1
#define LF_FL16_SEER_ADAPT_F1 LF_FL16_SEER_ADAPT_F0
#endif
#ifndef LF_FL16_SEER_ADAPT_T0
#define LF_FL16_SEER_ADAPT_T0 LF_FL16_SEER_JOINT_T
#endif
#ifndef LF_FL16_SEER_ADAPT_EF
#define LF_FL16_SEER_ADAPT_EF LF_FL16_SEER_JOINT_F
#endif
#ifndef LF_FL16_SEER_ADAPT_ET
#define LF_FL16_SEER_ADAPT_ET LF_FL16_SEER_JOINT_T
#endif
#ifndef LF_FL_SEER_WIDE_JOINT
#define LF_FL_SEER_WIDE_JOINT 1      // 1: joint per-item softmax-mass selector for wide 8-bit (LF_FL8_SEER_WIDE) & 16-bit (LF_FL16_SEER_WIDE)
#endif
// After the wide 8-bit joint F/T selection, cover any unrepresented chains
// with a whole tile. This can add keys beyond JOINT_MAX_K. Experimental.
#ifndef LF_FL8_SEER_WIDE_CHAINS
#define LF_FL8_SEER_WIDE_CHAINS 0
#endif
#if LF_FL8_SEER_WIDE_CHAINS && (!LF_FL8_SEER_WIDE || !LF_FL_SEER_WIDE_JOINT)
#error "LF_FL8_SEER_WIDE_CHAINS requires the wide 8-bit joint selector"
#endif
// Wide 8-bit joint selector peak preservation (seerWideJointMaskK only):
// 0: default mean over the work item's query tiles.
// 1: after F/T selection, pin each query tile's best non-diagonal key tile if omitted.
// 2: rank by max over the work item's query tiles instead of mean, same F/T policy.
#ifndef LF_FL8_SEER_WIDE_PEAK
#define LF_FL8_SEER_WIDE_PEAK 0
#endif
#if LF_FL8_SEER_WIDE_PEAK < 0 || LF_FL8_SEER_WIDE_PEAK > 2
#error "LF_FL8_SEER_WIDE_PEAK must be 0, 1, or 2"
#endif
#if LF_FL8_SEER_WIDE_PEAK && (!LF_FL8_SEER_WIDE || !LF_FL_SEER_WIDE_JOINT)
#error "LF_FL8_SEER_WIDE_PEAK requires the wide 8-bit joint selector"
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_F
#define LF_FL8_SEER_WIDE_JOINT_F 70  // wide 8-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_T
#define LF_FL8_SEER_WIDE_JOINT_T 75  // wide 8-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL8_SEER_WIDE_JOINT_MAX_K
#define LF_FL8_SEER_WIDE_JOINT_MAX_K 64
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_F
#define LF_FL16_SEER_WIDE_JOINT_F 70 // wide 16-bit cumulative softmax mass floor (pct)
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_T
#define LF_FL16_SEER_WIDE_JOINT_T 75 // wide 16-bit marginal tile threshold past floor (mass * tiles >= T/100)
#endif
#ifndef LF_FL16_SEER_WIDE_JOINT_MAX_K
#define LF_FL16_SEER_WIDE_JOINT_MAX_K 64
#endif
#ifndef LF_FL_SEER_WIDE_JOINT_MIN_K
#define LF_FL_SEER_WIDE_JOINT_MIN_K 3
#endif
#define LF_FL_SEER_MEAN64 (LF_FL16_SP_SEER != 0 || LF_FL8_SP_SEER_4K != 0 || LF_FL16_SEER_WIDE != 0 || LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0 || LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12)
#if (LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT) && !LF_FL_SEER_MEAN64
#error "LF_FL_SEER_JOINT / LF_FL_SEER_WIDE_JOINT require LF_FL_SEER_MEAN64"
#endif
// First-principles tile-scoring upgrade (default 0 => compiled out, 0 SASS diff vs stock):
//   - 1-scalar isotropic second-cumulant variance (VarIso): (ln 2 / (2*D)) * max(0, qSqMean*kSqMean - ||qMean||^2*||kMean||^2)
//   - Symmetric 50/50 bias tile reduction (bBlend50 = 0.5*(bLse + bMax + log2(kCnt)), 0 extra HBM loads)
//   - Calibrated Joint softmax temperature (BETA_PCT), optional per-row averaging (PERROW), and residual-weighted QuadGreedy (QG)
#ifndef LF_FL_SEER_JOINT_BETA_PCT
#define LF_FL_SEER_JOINT_BETA_PCT 60
#endif
#ifndef LF_FL_SEER_JOINT_QG
#define LF_FL_SEER_JOINT_QG 1
#endif
#ifndef LF_FL_SEER_JOINT_PERROW
#define LF_FL_SEER_JOINT_PERROW 2
#endif
#ifndef LF_FL_SEER_JOINT_MIN_QT
#define LF_FL_SEER_JOINT_MIN_QT 40
#endif
#include "seer_box_config.h"

#if defined(LF_FL_SEER_WIDE_SAFE) && (LF_FL_SEER_WIDE_SAFE != 0 && LF_FL_SEER_WIDE_SAFE != 1)
#error "LF_FL_SEER_WIDE_SAFE must be 0 or 1"
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON && !LF_FL_SP_SEER
#error "LF_FL_SEER_WIDE_SAFE requires LF_FL_SP_SEER=1"
#endif

#if LF_FL_SP_SEER != 0
#if defined(__CUDACC__) || !defined(LF_SEER_META_HOST_TEST)
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
#if LF_FL_SP_SEER_V3 && !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU) && !defined(LF_SEER_KERNEL_TU)
#include <map>
#endif

#ifndef LF_QK_BALANCE
#define LF_QK_BALANCE 0
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

#if defined(LF_AF2_SP) && LF_AF2_SP && LF_FL_SP_SEER
#include "af2_soft_mask.h"
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON && !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU) && (!defined(LF_SEER_KERNEL_TU) || defined(LF_FL8_4X4_HOT) || defined(LF_SEER_WIDE_TU))
#include "seer_wide_safe.h"
#if !LF_FL8_SEER_WIDE || !LF_FL16_SEER_WIDE || !LF_FL_SEER_WIDE_JOINT || (defined(LF_FL_SP_PASSES) && !LF_FL_SP_PASSES)
#error "LF_FL_SEER_WIDE_SAFE requires LF_FL_SP_SEER, LF_FL_SP_PASSES, LF_FL8_SEER_WIDE, LF_FL16_SEER_WIDE, and LF_FL_SEER_WIDE_JOINT"
#endif
#endif

namespace seer {
#if LF_AF2_SEER != 0 && LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
// Share the mask address with the launcher in the 4x4 tail units, without
// changing the device parameter layout. Its final allocation also holds one ticket.
inline thread_local uint32_t* af2Mask8 = nullptr;
#endif
#if LF_AF2_MSA8_SP_ON
// Share the packed-KV MSA8 mask and pre-allocated dynamic-scheduler ticket with
// the 4x4 tail units (which include this header with LF_SEER_KERNEL_TU=1).
inline thread_local uint32_t* af2Msa8Mask = nullptr;
inline thread_local uint32_t* af2Msa8Ticket = nullptr;
#endif

// The job gate checks the model before allocating the mean buffers. Both
// producers and the selector must then admit the same interval.
inline constexpr bool short8Band(int n) { return LF_FL8_SEER_SHORT && n >= 577 && n <= 768; }
inline constexpr int mean8MinN(int n) { return short8Band(n) ? 577 : LF_FL8_SEER_4K_MIN_N; }

#if LF_FL8_SEER_WIDE_CHAINS
// Kernel arguments are copied into the graph. No per-launch allocations or
// pointers back into the job whose graph is captured.
struct WideFloor {
  static constexpr int CAP = 8;
  uint64_t pinned;
  uint64_t mask[CAP];
  int count;
};
#else
using WideFloor = uint64_t;
#endif

static constexpr int MAX_N     = 2048;
static constexpr int MAX_TILES = 32;
static constexpr int MAX_RG4   = 512;
static constexpr int MAX_H     = 16;
// The metadata selector only launches with four heads. Other paths share SP_BUF_BYTES.
static constexpr int SELECTOR_HEADS = 4;
// Per-buffer half element count for qMean / kMean:
// [n][tiles][128] half means, plus [n][tiles][4] float sqMean (= 8 halfs/tile) under LF_FL_SEER_VARISO.
inline constexpr size_t meanMetaElems(int n, int tiles) {
  const size_t base = static_cast<size_t>(n) * static_cast<size_t>(tiles) * (SELECTOR_HEADS * 32u);
#if LF_FL_SEER_VARISO
  return base + static_cast<size_t>(n) * static_cast<size_t>(tiles) * (SELECTOR_HEADS * 2u);
#else
  return base;
#endif
}
static constexpr size_t SP_BUF_BYTES = (16u + (size_t)MAX_RG4 * MAX_H * MAX_TILES) * sizeof(uint32_t); // 1,048,640 B
#if LF_FL_SEER_MEAN64
static constexpr int MAX_N16     = 4096;
static constexpr int MAX_TILES16 = 64;
static constexpr int MAX_RG4_16  = 1024;
static constexpr size_t SP_BUF64_BYTES = 16u * sizeof(uint32_t) + (size_t)MAX_RG4_16 * SELECTOR_HEADS * MAX_TILES16 * sizeof(uint64_t); // 2,097,216 B
#if LF_AF2_SEER != 0 && LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
inline uint32_t* af2Ticket8() { return af2Mask8 + SP_BUF64_BYTES / sizeof(uint32_t); }
#endif
#endif
// The monomer stores packed K8 with V16. Other jobs retain the V8T-only test.
inline bool af2V16(bool v8tRefused) {
#if LF_AF2_SEER != 0 && LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0
  return v8tRefused && af2Mask8 != nullptr;
#else
  (void)v8tRefused;
  return false;
#endif
}

// Q/K E4M3 scale contract matching tout90.cuh & goutggin90.cuh (#949 LF_QK_BALANCE):
//   LF_QK_BALANCE==0: Q scaled by 0.25*qs, K scaled by 4.0 -> product 1.0*qs.
//   LF_QK_BALANCE==1: Q scaled by 2.0*qs,  K scaled by 0.5 -> product 1.0*qs (product-invariant).
// Centralized here so any non-reciprocal Q/K scale change updates Seer in one place.
static constexpr float Q_SCALE_FACTOR = LF_QK_BALANCE ? 2.0f : 0.25f;
static constexpr float K_SCALE_FACTOR = LF_QK_BALANCE ? 0.5f : 4.0f;
static constexpr float QK_LOGIT_CORR  = 1.0f / (Q_SCALE_FACTOR * K_SCALE_FACTOR);

#if LF_FL_SP_SEER_V3 != 0
using SeerQ = uint16_t;
#else
using SeerQ = half;
#endif

#ifdef __CUDACC__
__device__ __forceinline__ float e4m3ToF(uint8_t b) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
}

#if LF_FL_SP_SEER_V3 != 0
// Fused producer helper 1 (v3): FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B exact {qMin, qMax} E4M3.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, SIMD sign-magnitude bijection + __vminu4/__vmaxu4).
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, uint16_t* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  uint32_t mn = 0xffffffffu, mx = 0x00000000u;
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      const uint32_t s = w & 0x80808080u;
      const uint32_t m = s - (s >> 7);
      const uint32_t ord = w ^ (m | 0x80808080u);
      mn = __vminu4(mn, ord);
      mx = __vmaxu4(mx, ord);
    }
  } else {
    const int c4 = (h << 5) + d4;
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      const int r = ((i >> 1) << 3) + (rGrp << 1) + (i & 1);
      if (r < tLen) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
        const uint32_t s = w & 0x80808080u;
        const uint32_t m = s - (s >> 7);
        const uint32_t ord = w ^ (m | 0x80808080u);
        mn = __vminu4(mn, ord);
        mx = __vmaxu4(mx, ord);
      }
    }
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
    const uint32_t neg = (~ord) & 0x80808080u;
    const uint32_t m = neg - (neg >> 7);
    return ord ^ (m | 0x80808080u);
  };
  const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
  const uint32_t sh = (uint32_t)(rGrp << 3);
  const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
  const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}
#endif

// Needed by mean and 16-bit producers in a v3 build too.
__device__ __forceinline__ void unpackE4m3x4ToF(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"((uint16_t)(w & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"((uint16_t)(w >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h01));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h23));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
#else
  f0 = e4m3ToF((uint8_t)(w & 0xffu));
  f1 = e4m3ToF((uint8_t)((w >> 8) & 0xffu));
  f2 = e4m3ToF((uint8_t)((w >> 16) & 0xffu));
  f3 = e4m3ToF((uint8_t)(w >> 24));
#endif
}

// Fused producer helper 1 (v2): FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B coalesced FP16 qMean.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, hardware cvt.rn.f16x2.e4m3x2, FP32 accumulation).
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#if LF_FL_SEER_VARISO
  float sq = 0.f;
#endif
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
#if LF_FL_SEER_VARISO
      sq = fmaf(f0, f0, sq); sq = fmaf(f1, f1, sq); sq = fmaf(f2, f2, sq); sq = fmaf(f3, f3, sq);
#endif
    }
  } else {
    const int c4 = (h << 5) + d4;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
#if LF_FL_SEER_VARISO
      sq = fmaf(f0, f0, sq); sq = fmaf(f1, f1, sq); sq = fmaf(f2, f2, sq); sq = fmaf(f3, f3, sq);
#endif
    }
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    s3 += __shfl_xor_sync(0xffffffffu, s3, o);
  }
#if LF_FL_SEER_VARISO
  const float invLen = 1.f / fmaxf((float)tLen, 1.f);
  const float sv = (rGrp < 2) ? ((rGrp == 0) ? s0 : s1) : ((rGrp == 2) ? s2 : s3);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      __float2half_rn(sv * invLen);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); }
  if (lane == 0) {
    float* sqOut = reinterpret_cast<float*>(seerQ + (size_t)n * (size_t)T * 128u);
    sqOut[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 4u + (size_t)h] = sq * invLen;
  }
#else
  const float sv = (rGrp < 2) ? ((rGrp == 0) ? s0 : s1) : ((rGrp == 2) ? s2 : s3);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      __float2half_rn(sv / fmaxf((float)tLen, 1.f));
#endif
}
#endif

#ifndef LF_FL16_SEER_MIN_N
#define LF_FL16_SEER_MIN_N 961      // (OpenBind-0, H100: the trunk +1.5% at 900 tokens, -5% at 961, -4% at 1,000, -9% at 1,400)
#endif
#ifndef LF_AF2_SEER16
#define LF_AF2_SEER16 0
#endif
#ifndef LF_FL16_SEER_K
#define LF_FL16_SEER_K (LF_FL_SEER_VARISO ? 4 : 6)
#endif

#ifdef __CUDACC__
#if LF_FL16_SP_SEER != 0
// 16-bit Fused producer helper 1: FP16 Ys (pack16=true: SW64 [4h][64][64B]; pack16=false: SW128 2x[64][128B]) -> 256B FP16 qMean.
__device__ __forceinline__ void emitQ16(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pack16, float qMul) {
  const int h = c >> 5, lane = c & 31;
  const int d2 = (lane & 15) << 1, rGrp = lane >> 4;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f;
#if LF_FL_SEER_VARISO
  float sq = 0.f;
#endif
  const int chunk = d2 >> 3, sub = (d2 & 7) << 1;
  if (pack16) {
    const uint8_t* base = Ys + (h << 12) + sub;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 6) + ((chunk ^ ((r >> 1) & 3)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
#if LF_FL_SEER_VARISO
      sq = fmaf(f.x, f.x, sq); sq = fmaf(f.y, f.y, sq);
#endif
    }
  } else {
    const uint8_t* base = Ys + ((h >> 1) << 13) + sub;
    const int ch = ((h & 1) << 2) + chunk;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 7) + ((ch ^ (r & 7)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
#if LF_FL_SEER_VARISO
      sq = fmaf(f.x, f.x, sq); sq = fmaf(f.y, f.y, sq);
#endif
    }
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
#if LF_FL_SEER_VARISO
  const float invLen = 1.f / fmaxf((float)tLen, 1.f);
  const float sv = (rGrp == 0) ? s0 : s1;
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d2 + rGrp)] =
      __float2half_rn(sv * (qMul * invLen));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); }
  if (lane == 0) {
    float* sqOut = reinterpret_cast<float*>(seerQ + (size_t)n * (size_t)T * 128u);
    sqOut[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 4u + (size_t)h] = sq * ((qMul * qMul) * invLen);
  }
#else
  const float sv = (rGrp == 0) ? s0 : s1;
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d2 + rGrp)] =
      __float2half_rn(sv * (qMul / fmaxf((float)tLen, 1.f)));
#endif
}
// 16-bit Fused producer helper 2: FP16 Ys -> 256B coalesced FP16 tile-mean k_mean (stored in seerK buffer).
__device__ __forceinline__ void emitK16(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c, bool pack16) {
  emitQ16(Ys, reinterpret_cast<half*>(seerK), row, j0, n, T, c, pack16, 1.f);
}
#endif
// Fused producer helper 2: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced exact {kMin, kMax} E4M3.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, SIMD sign-magnitude bijection + __vminu4/__vmaxu4).
__device__ __forceinline__ void emitK8(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  const uint8_t* base = Ys + (h << 11);
  uint32_t mn = 0xffffffffu, mx = 0x00000000u;
#pragma unroll 4
  for (int r = rGrp; r < tLen; r += 4) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
    const uint32_t s = w & 0x80808080u;
    const uint32_t m = s - (s >> 7);
    const uint32_t ord = w ^ (m | 0x80808080u);
    mn = __vminu4(mn, ord);
    mx = __vmaxu4(mx, ord);
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
    const uint32_t neg = (~ord) & 0x80808080u;
    const uint32_t m = neg - (neg >> 7);
    return ord ^ (m | 0x80808080u);
  };
  const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
  const uint32_t sh = (uint32_t)(rGrp << 3);
  const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
  const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
  seerK[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}
template <bool Enabled>
__device__ __forceinline__ void emitK8Hot(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) {
    const int h = c >> 5, lane = c & 31;
    const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
    if (n - j0 < 64) return emitK8(Ys, seerK, row, j0, n, T, c);
    constexpr int tLen = 64;
    const uint8_t* base = Ys + (h << 11);
    auto ordered = [&](int r) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      uint32_t sign;
      asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(sign) : "r"(w));
      return w ^ (sign | 0x80808080u);
    };
    // Lanes 0/2 and 1/3 are independent pairs of unsigned 16-bit values.
    uint32_t lo02 = 0xffffffffu, lo13 = 0xffffffffu, hi02 = 0, hi13 = 0;
    // Each u16 selects its high byte regardless of the low-byte tie breaker.
  #pragma unroll 8
    for (int r = rGrp; r < tLen; r += 8) {
      const uint32_t a = ordered(r);
      const uint32_t b = ordered(r + 4);
      lo02 = __vimin3_u16x2(lo02, a << 8, b << 8);
      lo13 = __vimin3_u16x2(lo13, a, b);
      hi02 = __vimax3_u16x2(hi02, a << 8, b << 8);
      hi13 = __vimax3_u16x2(hi13, a, b);
    }
    uint32_t mn = __byte_perm(lo02, lo13, 0x7351), mx = __byte_perm(hi02, hi13, 0x7351);
  #pragma unroll
    for (int o = 8; o <= 16; o <<= 1) {
      mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
      mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
      const uint32_t neg = (~ord) & 0x80808080u;
      const uint32_t m = neg - (neg >> 7);
      return ord ^ (m | 0x80808080u);
    };
    const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
    const uint32_t sh = (uint32_t)(rGrp << 3);
    const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
    const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
    seerK[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
        (uint16_t)bMn | ((uint16_t)bMx << 8);
    return;
  }
#endif
  emitK8(Ys, seerK, row, j0, n, T, c);
}
template <bool Enabled>
__device__ __forceinline__ void emitQ8Hot(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (Enabled) {
    const int h = c >> 5, lane = c & 31;
    const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
    const int tLen = min(64, n - j0);
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#if LF_FL_SEER_VARISO
    float sq = 0.f;
#endif
    if (pkQ) {
      const uint8_t* base = Ys + (h << 11);
  #pragma unroll 4
      for (int r = rGrp; r < tLen; r += 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
        float f0, f1, f2, f3;
        unpackE4m3x4ToF(w, f0, f1, f2, f3);
        s0 += f0; s1 += f1; s2 += f2; s3 += f3;
#if LF_FL_SEER_VARISO
        sq = fmaf(f0, f0, sq); sq = fmaf(f1, f1, sq); sq = fmaf(f2, f2, sq); sq = fmaf(f3, f3, sq);
#endif
      }
    } else {
      const int c4 = (h << 5) + d4;
  #pragma unroll 4
      for (int r = rGrp; r < tLen; r += 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
        float f0, f1, f2, f3;
        unpackE4m3x4ToF(w, f0, f1, f2, f3);
        s0 += f0; s1 += f1; s2 += f2; s3 += f3;
#if LF_FL_SEER_VARISO
        sq = fmaf(f0, f0, sq); sq = fmaf(f1, f1, sq); sq = fmaf(f2, f2, sq); sq = fmaf(f3, f3, sq);
#endif
      }
    }
    // A lane needs one of the four channel sums. Send the other lane its two partials first.
    const bool odd = rGrp & 1;
    const float a = (odd ? s1 : s0) + __shfl_xor_sync(0xffffffffu, odd ? s0 : s1, 8);
    const float b = (odd ? s3 : s2) + __shfl_xor_sync(0xffffffffu, odd ? s2 : s3, 8);
    const float sv = (rGrp < 2 ? a : b) + __shfl_xor_sync(0xffffffffu, rGrp < 2 ? b : a, 16);
#if LF_FL_SEER_VARISO
    const float invLen = 1.f / fmaxf((float)tLen, 1.f);
    seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
        __float2half_rn(sv * invLen);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); }
    if (lane == 0) {
      float* sqOut = reinterpret_cast<float*>(seerQ + (size_t)n * (size_t)T * 128u);
      sqOut[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 4u + (size_t)h] = sq * invLen;
    }
#else
    seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
        __float2half_rn(sv / fmaxf((float)tLen, 1.f));
#endif
    return;
  }
#endif
  emitQ8(Ys, seerQ, row, j0, n, T, c, pkQ);
}

// Keep the kernel parameter type and offsets unchanged. Only the 8-bit
// box producer receives a qBox allocation. The 4K selector uses FP16
// means, as do the independent 16-bit and Q16_BYTES entry points.
template <class Params>
__device__ __forceinline__ bool useBox8(const Params& p) {
#if LF_FL8_SP_SEER_4K != 0
  return !p.seerMean8;
#else
  (void)p;
  return true;
#endif
}

template <bool Hot, bool Defer = false, class Params>
__device__ __forceinline__ void emitQ8Selected(const uint8_t* ys, const Params& p,
                                              int row, int j0, int n, int t, int c, bool pkQ) {
#if LF_FL_SP_SEER_V3
  if (useBox8(p)) {
    if constexpr (!Defer) emitQ8(ys, reinterpret_cast<uint16_t*>(p.seerQ), row, j0, n, t, c, pkQ);
    return;
  }
#endif
  emitQ8Hot<Hot>(ys, p.seerQ, row, j0, n, t, c, pkQ);
}

#if LF_FL8_SP_SEER_4K != 0
// 8-bit Fused producer helper 2b: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced FP16 tile-mean k_mean (stored in seerK buffer).
__device__ __forceinline__ void emitK8Mean(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
  emitQ8(Ys, reinterpret_cast<half*>(seerK), row, j0, n, T, c, true);
}
#endif
#endif

#if LF_FL_SEER_MEAN64 && !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU)
void launchBiasMaxTile16TU(const half* bias, int n, int stride, int tiles, int heads,
                           float* bMax, cudaStream_t stream);
bool biasMaxTile16ReadyTU();
#endif

#if !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU) && !defined(LF_SEER_KERNEL_TU)
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      SeerQ* qMeta, uint16_t* kBox, float* rowLse, float* bTile, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream);
#if LF_FL_SEER_MEAN64
inline LF_TLS uint64_t FL16_CHAIN_FLOOR_MASK = 0ull;
#if LF_FL8_SEER_OB_CAP6 && LF_FL_SEER_JOINT && LF_FL8_SP_SEER_4K
inline LF_TLS bool OB_CAP6_ON = false;
#endif
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK, uint64_t chainFloor,
                          half* qMean, const half* kMean, float* bMax,
                          uint32_t* spBuf, cudaStream_t stream);
#if LF_FL_SEER_JOINT
void launchJointMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                               uint32_t spDiag, int massFloorPct, int thrPct, int minKeep, int maxKeep, bool pinLast,
                               uint64_t chainFloor, half* qMean, const half* kMean,
                               float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#if LF_FL16_SEER_WIDE != 0
#if LF_AF2_MSA16_SP_ON
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream,
                                bool rectRows = false);
#else
void launchWide16MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, int topK, uint64_t chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
void launchWide16SafeSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                int stride, int heads, seer_wide_safe::ChainFloorSpec chainFloor,
                                bool qBytes, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#endif
#endif
#if LF_FL64_SEER != 0
#if LF_FL64_SEER_H8
cudaError_t launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                    int stride, int heads, int topK, uint64_t chainFloor,
                                    bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream
#if LF_BILINEAR_QK_D32 != 0
                                    , bool qk32 = false
#endif
                                    );
#else
void launchD64MeanSelectorTU(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                             int stride, int heads, int topK, uint64_t chainFloor,
                             bool f8, float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream
#if LF_BILINEAR_QK_D32 != 0
                             , bool qk32 = false
#endif
                             );
#endif
#endif
#if LF_FL64_SEER8 != 0
#if LF_FL64_SEER_H8
cudaError_t launchD64Pack8JointSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                          int n, int stride, int heads, uint64_t chainFloor,
                                          float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#else
void launchD64Pack8JointSelectorTU(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                   int n, int stride, int heads, uint64_t chainFloor,
                                   float qScale, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#endif
#endif

#if defined(__CUDACC__) || !defined(LF_SEER_META_HOST_TEST)
inline void ckCuda(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "seer_meta: %s\n", cudaGetErrorString(e));
    exit(1);
  }
}

struct MetaBuf {
#if LF_FL_SP_SEER_V3 != 0
  uint16_t* qBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 {qMin, qMax} (16 MiB)
#else
  half*     qMean   = nullptr; // [MAX_N][MAX_TILES][128] FP16 (16 MiB)
#endif
  uint16_t* kBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 {kMin, kMax} (16 MiB)
  float*    rowLse  = nullptr; // [SELECTOR_HEADS][MAX_N][MAX_TILES] FP32 (1 MiB)
#if LF_FL_SP_SEER_V3 != 0
  float*    bLse    = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] FP32 (16 KiB)
#else
  float*    bMax    = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] FP32 (16 KiB)
#endif
  uint8_t*  tileBad = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] (4 KiB)
  uint32_t* mask886 = nullptr; // [SELECTOR_HEADS][MAX_TILES] (512 B)
};

inline MetaBuf& metaDev() {
#if LF_FL_SP_SEER_V3 != 0
  static thread_local std::map<int, MetaBuf> m;
  int dev = 0;
  ckCuda(cudaGetDevice(&dev));
  MetaBuf& mb = m[dev];
  if (!mb.qBox) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    ckCuda(cudaMalloc(&mb.qBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&mb.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&mb.rowLse,  (size_t)SELECTOR_HEADS * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&mb.bLse,    (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&mb.tileBad, (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&mb.mask886, (size_t)SELECTOR_HEADS * MAX_TILES * sizeof(uint32_t)));
  }
  return mb;
#else
  static LF_TLS MetaBuf m{};
  if (!m.qMean) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
#if LF_FL_SEER_VARISO
    ckCuda(cudaMalloc(&m.qMean,   (elems + (size_t)MAX_N * MAX_TILES * 8u) * sizeof(half)));
#else
    ckCuda(cudaMalloc(&m.qMean,   elems * sizeof(half)));
#endif
    ckCuda(cudaMalloc(&m.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&m.rowLse,  (size_t)SELECTOR_HEADS * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.bMax,    (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.tileBad, (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&m.mask886, (size_t)SELECTOR_HEADS * MAX_TILES * sizeof(uint32_t)));
  }
  return m;
#endif
}

inline void launchSelector(const half* bias, bool biasT, int n, int stride, int heads,
                           uint32_t* spBuf, cudaStream_t stream) {
  auto& m = metaDev();
#if LF_FL_SP_SEER_V3 != 0
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qBox, m.kBox, m.rowLse, m.bLse, m.tileBad, m.mask886, spBuf, stream);
#else
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qMean, m.kBox, m.rowLse, m.bMax, m.tileBad, m.mask886, spBuf, stream);
#endif
}
#endif
#if LF_FL_SEER_MEAN64
struct MetaBuf16 {
  half*     qMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  half*     kMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  float*    bMax    = nullptr; // [4][MAX_TILES16][MAX_TILES16] FP32 (64 KiB)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [MAX_RG4_16][4][64] u64 (2.1 MiB)
};
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
bool meanSelectorBlackwellReady(int cc);
void launchMeanSelectorBlackwellTU(const half* bias, int n, int rows, int stride, int topK, uint64_t chainFloor,
                                    bool computeBias, half* qMean, const half* kMean, float* bMax,
                                    uint32_t* spBuf, cudaStream_t stream);
#endif
inline MetaBuf16& metaDev16() {
  static LF_TLS MetaBuf16 m{};
  return m;
}
#if LF_FL8_SEER_WIDE
// One allocation on the first eager packed call. Bias maxima precede the masks [ceil(n/4)][heads][64].
// Both stacks use the same stream, so each launch can reuse the maximum
// allocation. Match each enabled head count exactly, never by capacity.
struct MetaWide {
  float* bMax = nullptr;
  uint32_t* sp = nullptr;
  int n = 0, heads = 0, msaHeads = 0;
  bool (*prepare)(int, int, int) = nullptr;
#if LF_FL8_SEER_WIDE_CHAINS
  WideFloor floor{};
#endif
#if LF_AF2_MSA8_SP_ON
  int maxRg4 = 0, maxH = 0;
  bool rectRows = false;
  bool lastLaunchUsed = false;
  uint32_t* ticket = nullptr;
#endif
  bool ready(int length, int h) {
    if (length != n || (h != heads && h != msaHeads)) return false;
    if (sp) return true;
    const auto alloc = prepare;
    prepare = nullptr;  // No retries after a refusal or inside capture.
    return alloc && alloc(n, heads, msaHeads);
  }
};
inline MetaWide& metaWide() { static LF_TLS MetaWide m{}; return m; }
#if LF_AF2_MSA8_SP_ON
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          WideFloor chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream,
                          int rows = 0, bool rectRows = false);
#else
void launchWideSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads, int topK,
                          WideFloor chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif  // LF_AF2_MSA8_SP_ON
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
void launchWide8SafeSelectorTU(const uint8_t* q8, const uint8_t* kv, const half* bias, int n, int stride, int heads,
                               seer_wide_safe::ChainFloorSpec chainFloor, float* bMax, uint32_t* spBuf, cudaStream_t stream);
#endif
#endif
inline bool launchMeanSelector(const half* bias, bool biasT, int n, int stride, int heads, cudaStream_t stream,
                               int minN = LF_FL16_SEER_MIN_N, int topK = LF_FL16_SEER_K) {
  auto& m = metaDev16();
  if (!m.spBuf64 || !bias || heads != SELECTOR_HEADS || n < minN || n > MAX_N16 ||
      stride < n || (n + 63) / 64 < 4) return false;
  launchMeanSelectorTU(bias, biasT, n, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                       m.qMean, m.kMean, m.bMax, m.spBuf64, stream);
  return true;
}
#if LF_FL16_SEER_ADAPT != 0
inline int interpPos16(int v0, int v1, int blk, int s0, int s1) {
  if (blk < s0 || blk >= s1 || s1 <= s0) return v0;
  const int den = (s1 - 1 > s0) ? (s1 - 1 - s0) : 1;
  const int num = blk - s0;
  const int a = (v0 > 0) ? v0 : 0;
  const int b = (v1 > 0) ? v1 : 0;
  return (a * (den - num) + b * num + den / 2) / den;
}
inline int adapt16TopK(int blk, int pass, int nBlks) {
  const int kBase = (LF_FL16_SEER_K >= 3) ? LF_FL16_SEER_K : 3;
  if (blk < 0) return kBase;
  if (LF_FL16_SEER_ADAPT == 2 && pass < LF_FL16_SEER_ADAPT_R_LATE) {
    return (LF_FL16_SEER_ADAPT_EK >= 3) ? LF_FL16_SEER_ADAPT_EK : 3;
  }
  const int tot = (nBlks > 0) ? nBlks : 48;
  const int s1 = (tot > LF_FL16_SEER_ADAPT_TAIL) ? (tot - LF_FL16_SEER_ADAPT_TAIL) : tot;
  if (blk >= s1) return (LF_FL16_SEER_ADAPT_K0 >= 3) ? LF_FL16_SEER_ADAPT_K0 : 3;
  const int k = interpPos16(LF_FL16_SEER_ADAPT_K0, LF_FL16_SEER_ADAPT_K1, blk, LF_FL16_SEER_ADAPT_S0, s1);
  return (k >= 3) ? k : 3;
}
inline void adapt16JointFT(int blk, int pass, int nBlks, int& flrPct, int& thrPct) {
  if (blk < 0) { flrPct = LF_FL16_SEER_JOINT_F; thrPct = LF_FL16_SEER_JOINT_T; return; }
  if (LF_FL16_SEER_ADAPT == 2 && pass < LF_FL16_SEER_ADAPT_R_LATE) {
    flrPct = LF_FL16_SEER_ADAPT_EF;
    thrPct = LF_FL16_SEER_ADAPT_ET;
    return;
  }
  const int f0 = LF_FL16_SEER_ADAPT_F0 > 0 ? LF_FL16_SEER_ADAPT_F0 : LF_FL16_SEER_JOINT_F;
  const int f1 = (LF_FL16_SEER_ADAPT_F1 > 0 && LF_FL16_SEER_ADAPT_F1 < f0) ? LF_FL16_SEER_ADAPT_F1 : f0;
  const int t0 = LF_FL16_SEER_ADAPT_T0 > 0 ? LF_FL16_SEER_ADAPT_T0 : LF_FL16_SEER_JOINT_T;
  const int t1 = (LF_FL16_SEER_ADAPT_T1 > t0) ? LF_FL16_SEER_ADAPT_T1 : t0;
  const int tot = (nBlks > 0) ? nBlks : 48;
  const int s1 = (tot > LF_FL16_SEER_ADAPT_TAIL) ? (tot - LF_FL16_SEER_ADAPT_TAIL) : tot;
  if (blk >= s1) { flrPct = f0; thrPct = t0; return; }
  flrPct = interpPos16(f0, f1, blk, LF_FL16_SEER_ADAPT_S0, s1);
  thrPct = interpPos16(t0, t1, blk, LF_FL16_SEER_ADAPT_S0, s1);
}
#endif
#if LF_FL_SEER_JOINT
inline bool launchJointMeanSelector(const half* bias, bool biasT, int n, int stride, int heads,
                                    bool is8, cudaStream_t stream,
                                    int minN = LF_FL16_SEER_MIN_N
#if LF_FL16_SEER_ADAPT != 0
                                    , int massFloorPctOverride = -1, int thrPctOverride = -1
#endif
                                    ) {
  auto& m = metaDev16();
  if (!m.spBuf64 || !bias || heads != SELECTOR_HEADS || n < minN || n > MAX_N16 ||
      stride < n || (n + 63) / 64 < 4) return false;
#if LF_FL16_SEER_ADAPT != 0
  const int massFloorPct = (massFloorPctOverride > 0) ? massFloorPctOverride : (is8 ? LF_FL8_SEER_JOINT_F : LF_FL16_SEER_JOINT_F);
  const int thrPct       = (thrPctOverride > 0)       ? thrPctOverride       : (is8 ? LF_FL8_SEER_JOINT_T : LF_FL16_SEER_JOINT_T);
  const int minKeep      = (LF_FL_SEER_JOINT_MIN_K >= 3) ? LF_FL_SEER_JOINT_MIN_K : 3;
#else
  const int massFloorPct = is8 ? LF_FL8_SEER_JOINT_F : LF_FL16_SEER_JOINT_F;
  const int thrPct       = is8 ? LF_FL8_SEER_JOINT_T : LF_FL16_SEER_JOINT_T;
  const int minKeep      = LF_FL_SEER_JOINT_MIN_K;
#endif
  int maxKeep = is8 ? LF_FL8_SEER_JOINT_MAX_K : LF_FL16_SEER_JOINT_MAX_K;
#if LF_FL8_SEER_OB_CAP6 && LF_FL8_SP_SEER_4K
  // The selector starts with mandatory pins. Only cap further picks.
  if (OB_CAP6_ON && is8 && n >= 1000 && n <= 1400 && maxKeep > 6) maxKeep = 6;
#endif
  const int last         = ((n - 1) & 63) + 1;
  const uint32_t spDiag  = ((LF_FL_SEER_JOINT_OWN & (is8 ? 1 : 2)) != 0) ? 2u : 0u;
  // Match consumer tail-tile pinning: 8-bit pins tiles-1 for LAST<64 (last<=48); 16-bit pins when n%64!=0.
  const bool pinLast     = is8 ? (last <= 48) : ((n & 63) != 0);
  launchJointMeanSelectorTU(bias, biasT, n, stride, heads, spDiag, massFloorPct, thrPct,
                            minKeep, maxKeep, pinLast, FL16_CHAIN_FLOOR_MASK,
                            m.qMean, m.kMean, m.bMax, m.spBuf64, stream);
  return true;
}
#endif
#if LF_FL16_SEER_WIDE || LF_FL64_SEER || LF_FL64_SEER8
// The host launchers live in the D32 and D16/64 units. Only AF3 owns
// the allocator. Other programs leave the callback empty and run dense.
template<class Meta>
inline bool chunkReady(Meta& m, int n, int row0) {
  if (row0 != 0) return m.biasReady;
  if (m.bMax) return true;
  if (!m.prepare || n != m.pendingN) return false;
  auto prepare = m.prepare;
  m.prepare = nullptr;  // never retry during capture
  return prepare(n);
}
#endif
#if LF_FL16_SEER_WIDE != 0
struct MetaBuf16Wide {
  float*    bMax    = nullptr; // [MAX_H][MAX_TILES16][MAX_TILES16] FP32 (256 KiB at H=16)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [maxRg4][maxH][MAX_TILES16] u64
  int       maxRg4  = 0;
  int       maxH    = 0;
  int       pendingN = 0;      // one allocation attempt, at the first eligible eager launch
  bool      (*prepare)(int) = nullptr;
  bool      biasReady = false; // chunk zero of this grid produced bMax
  bool      used = false;      // at least one selector was issued in this group
#if LF_AF2_MSA16_SP_ON
  bool      rectRows = false;      // rectangular MSA rows (rows != n; row axis is sequence index)
  int       minNOverride = 0;      // per-call minN override when rectRows is armed
  bool      lastLaunchUsed = false; // set by runGated16 when sparse mask actually engaged
#endif
};
inline MetaBuf16Wide& metaDev16Wide() {
  static LF_TLS MetaBuf16Wide m{};
  return m;
}
inline bool launchWide16MeanSelector(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                     int stride, int heads, bool qBytes, float qScale, cudaStream_t stream,
                                     int minN = LF_FL16_SEER_WIDE_MIN_N, int topK = LF_FL16_SEER_WIDE_K) {
  auto& m = metaDev16Wide();
#if LF_AF2_MSA16_SP_ON
  const bool rect = m.rectRows;
  const int effMinN = (rect && m.minNOverride > 0) ? m.minNOverride : minN;
  if (!qkvg || !bias || heads <= 4 || heads > MAX_H ||
      n < 1 || n < effMinN || n > MAX_N16 || stride < n ||
      rows < 1 || rows > MAX_RG4_16 * 4) return false;
  const bool badRows = rect ? (chunkRow0 != 0)
                            : (rows > n || chunkRow0 < 0 || chunkRow0 > n - rows);
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (badRows || tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return false;
  if (!chunkReady(m, n, chunkRow0) || !m.spBuf64 || !m.bMax ||
      m.maxRg4 < 1 || m.maxRg4 > MAX_RG4_16 || rg4 > m.maxRg4 ||
      m.maxH <= 4 || m.maxH > MAX_H || heads > m.maxH) return false;
  launchWide16MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                             qBytes, qScale, m.bMax, m.spBuf64, stream, rect);
#else
  if (!qkvg || !bias || heads <= 4 || heads > MAX_H ||
      n < 1 || n < minN || n > MAX_N16 || stride < n ||
      rows < 1 || rows > n || chunkRow0 < 0 || chunkRow0 > n - rows) return false;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return false;
  if (!chunkReady(m, n, chunkRow0) || !m.spBuf64 || !m.bMax ||
      m.maxRg4 < 1 || m.maxRg4 > MAX_RG4_16 || rg4 > m.maxRg4 ||
      m.maxH <= 4 || m.maxH > MAX_H || heads > m.maxH) return false;
  launchWide16MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                             qBytes, qScale, m.bMax, m.spBuf64, stream);
#endif
  m.biasReady = m.used = true;
  return true;
}
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
inline bool launchWide16SafeMeanSelector(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                         int stride, int heads, bool qBytes, float qScale, cudaStream_t stream) {
  auto& m = metaDev16Wide();
  const auto& st = seer_wide_safe::STATE;
  if (chunkRow0 == 0) m.biasReady = false;
  const int rg4 = (rows + 3) / 4;
  if (!st.active || st.is8Bit || !qkvg || !bias || heads != st.heads || heads <= 4 || heads > MAX_H ||
      n != st.n || rows < 1 || chunkRow0 < 0 || chunkRow0 + rows > n ||
      n < LF_FL_SEER_WIDE_SAFE_MIN_N16 || n > LF_FL_SEER_WIDE_SAFE_MAX_N ||
      stride < n || (n + 63) / 64 < 4) return false;
  if (!m.spBuf64 || !m.bMax || rg4 > m.maxRg4 || heads > m.maxH) return false;
  if (chunkRow0 != 0 && !m.biasReady) return false;
  launchWide16SafeSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, st.chainFloor,
                             qBytes, qScale, m.bMax, m.spBuf64, stream);
  m.biasReady = m.used = true;
  return true;
}
#endif
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
struct MetaBufD64 {
  float*    bMax    = nullptr; // [4 or 8][MAX_TILES16][MAX_TILES16] FP32 (64 or 128 KiB)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [maxRg4][4 or 8][MAX_TILES16] u64
  int       maxRg4  = 0;
#if LF_FL64_SEER_H8
  int       maxH    = 0;       // pre-allocated head count (4 or 8)
  uint32_t* spTicket = nullptr; // per-device dynamic atomic ticket for stream64x2x2K
#endif
  int       pendingN = 0;      // one allocation attempt, at the first eligible eager launch
  bool      (*prepare)(int) = nullptr;
  bool      biasReady = false; // chunk zero of this grid produced bMax
  bool      used = false;      // at least one selector was issued in this group
  bool      packedOnly = false; // R11 must not enable the R2 path on a fallback
};
inline MetaBufD64& metaDevD64() {
  static LF_TLS MetaBufD64 m{};
  return m;
}
#if LF_FL64_SEER != 0
inline bool launchD64MeanSelector(const half* qkvg, const half* bias, int n, int rows, int chunkRow0,
                                  int stride, int heads, bool f8, float qScale, cudaStream_t stream,
                                  int minN = LF_FL64_SEER_MIN_N, int topK = LF_FL64_SEER_K
#if LF_BILINEAR_QK_D32 != 0
                                  , bool qk32 = false
#endif
#if LF_FL64_SEER_H8
                                  , cudaError_t* errOut = nullptr
#endif
                                  ) {
  auto& m = metaDevD64();
#if LF_FL64_SEER_H8
  if (errOut) *errOut = cudaSuccess;
  if (heads == 4 && LF_FL64_SEER_AUTO && (f8 || m.packedOnly)) return false;
  if (heads == 8 && !seer_d64::h8Enabled()) return false;
#if LF_BILINEAR_QK_D32 != 0
  const bool isQk32 = qk32;
#else
  constexpr bool isQk32 = false;
#endif
  if (!qkvg || !bias || !m.spBuf64 || !m.bMax) return false;
  if (!seer_d64::chunkArgsValid(n, rows, chunkRow0, stride, heads, minN, m.maxRg4, m.maxH, m.biasReady, isQk32))
    return false;
  const cudaError_t err = launchD64MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK,
                                                  FL16_CHAIN_FLOOR_MASK, f8, qScale, m.bMax, m.spBuf64, stream
#if LF_BILINEAR_QK_D32 != 0
                                                  , qk32
#endif
                                                  );
  if (err != cudaSuccess) {
    if (errOut) *errOut = err;
    return false;
  }
  m.biasReady = m.used = true;
  return true;
#else
  if (LF_FL64_SEER_AUTO && (f8 || m.packedOnly)) return false;
  if (!qkvg || !bias || heads != SELECTOR_HEADS ||
      n < 1 || n < minN || n > MAX_N16 || stride < n ||
      rows < 1 || rows > n || chunkRow0 < 0 || chunkRow0 > n - rows) return false;
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return false;
  if (!chunkReady(m, n, chunkRow0) || !m.spBuf64 || !m.bMax ||
      m.maxRg4 < 1 || m.maxRg4 > MAX_RG4_16 || rg4 > m.maxRg4) return false;
  launchD64MeanSelectorTU(qkvg, bias, n, rows, chunkRow0, stride, heads, topK, FL16_CHAIN_FLOOR_MASK,
                          f8, qScale, m.bMax, m.spBuf64, stream
#if LF_BILINEAR_QK_D32 != 0
                          , qk32
#endif
                          );
  m.biasReady = m.used = true;
  return true;
#endif
}
#endif
#if LF_FL64_SEER8 != 0
inline bool launchD64Pack8JointSelector(const uint8_t* q8, const uint8_t* kvPack, const half* bias,
                                        int n, int stride, int heads, float qScale, cudaStream_t stream,
#if LF_FL64_SEER_H8
                                        int minN = LF_FL64_SEER8_MIN_N, cudaError_t* errOut = nullptr) {
#else
                                        int minN = LF_FL64_SEER8_MIN_N) {
#endif
  auto& m = metaDevD64();
#if LF_FL64_SEER_H8
  if (errOut) *errOut = cudaSuccess;
  if (heads == 8 && !seer_d64::h8Enabled()) return false;
  if (!q8 || !kvPack || !bias || !m.spBuf64 || !m.bMax) return false;
  if (!seer_d64::chunkArgsValid(n, n, 0, stride, heads, minN, m.maxRg4, m.maxH, false, false))
    return false;
  const cudaError_t err = launchD64Pack8JointSelectorTU(q8, kvPack, bias, n, stride, heads, FL16_CHAIN_FLOOR_MASK,
                                                        qScale, m.bMax, m.spBuf64, stream);
  if (err != cudaSuccess) {
    if (errOut) *errOut = err;
    return false;
  }
  m.biasReady = m.used = true;
  return true;
#else
  if (!q8 || !kvPack || !bias || heads != SELECTOR_HEADS ||
      n < 1 || n < minN || n > MAX_N16 || stride < n) return false;
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (tiles < 4 || tiles > MAX_TILES16 || rg4 < 1 || rg4 > MAX_RG4_16) return false;
  if (!chunkReady(m, n, 0) || !m.spBuf64 || !m.bMax ||
      m.maxRg4 < 1 || m.maxRg4 > MAX_RG4_16 || rg4 > m.maxRg4) return false;
  launchD64Pack8JointSelectorTU(q8, kvPack, bias, n, stride, heads, FL16_CHAIN_FLOOR_MASK,
                                qScale, m.bMax, m.spBuf64, stream);
  m.biasReady = m.used = true;
  return true;
#endif
}
#endif
#endif
#endif
#endif

}  // namespace seer
#endif

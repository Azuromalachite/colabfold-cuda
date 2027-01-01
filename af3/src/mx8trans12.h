// mx8trans12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum) fused SwiGLU
// pair transition (C=128, I%32==0): separate translation unit (mx8trans12_tu.cu) so af3.cu's unit is untouched and
// --define=LF_MXFP8_TRANS_SM12=0 restores r3-base SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_TRANS_SM12=0 : compiled out. The kernel needs --archs=120a (RTX 50) or
//                             --archs=121a (DGX Spark GB10, CUDA 12.9+); plain sm_120/sm_121 safely probes off
//   -DLF_MXFP8_TRANS_SM12=1 : (the default) on sm_120a / sm_121a for OpenBind-0 and Boltz-2 (without --approx).
//                             FoldBench, RTX PRO 6000, two seeds: OpenBind-0 and Boltz-2 passed in default mode;
//                             RosettaFold3 did not, twice, nor OpenBind-0 with --approx (-1.04 [-2.11, -0.13],
//                             pre-goutMx8Trans12K), so LF_MXFP8_TRANS_SM12_APPROX defaults to 0 until re-scored.
//   -DLF_MXFP8_TRANS_SM12=2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
#ifndef LF_MXFP8_TRANS_SM12
#define LF_MXFP8_TRANS_SM12 1
#endif
#ifndef LF_MXFP8_TRANS_SM12_APPROX
#define LF_MXFP8_TRANS_SM12_APPROX 0  // 0: default (legacy goutTrans8hSm12K under --fp8 --approx); 1: allow MXFP8 (+ goutMx8Trans12K) on MXFP8_TRANS_MODEL under --fp8 --approx (pending FoldBench re-score)
#endif
#if LF_MXFP8_TRANS_SM12_APPROX < 0 || LF_MXFP8_TRANS_SM12_APPROX > 1
#error "LF_MXFP8_TRANS_SM12_APPROX must be 0 or 1"
#endif
#ifndef LF_MXFP8_TRANS_HEADS
#define LF_MXFP8_TRANS_HEADS 1      // the kernel writes the single track's pair logits too, as the f16 one (LF_TRANS_HEADS); 0: lnHeadsK reads the pair again
#endif
#ifndef LF_MX8TR_WAVES
#define LF_MX8TR_WAVES 1            // under 114 SMs a launch of over one block an SM and under a wave goes as one block an SM; 0: always 2 x 8 warps an SM
#endif
#ifndef LF_MX8TR_WAVES_SM12
#define LF_MX8TR_WAVES_SM12 1       // 1: extend waveForm to high-SM sm_120 (sms >= 170: RTX 5090 / PRO 6000); 0: stock sms < 114 only
#endif
#ifndef LF_GOUT_MX8TR_SM12
#define LF_GOUT_MX8TR_SM12 1        // 1: fuse pairAttention2 (col) gridOutGK/gridOutK + mx8Trans12K (+ NH=16 lnHeadsK) on sm_120a/sm_121a
#endif
#ifndef LF_GOUT_MX8TR_SM12_SMS
#define LF_GOUT_MX8TR_SM12_SMS 0    // min SM count for fused goutMx8Trans12K (0: all sm_120a/sm_121a)
#endif
#ifndef LF_GOUT_MX8TR_SM12_MIN
#define LF_GOUT_MX8TR_SM12_MIN 1    // min sequence length n for fused goutMx8Trans12K
#endif
#ifndef LF_GOUT_MX8TR_HEADS_SM12
#define LF_GOUT_MX8TR_HEADS_SM12 1  // 1: also fuse NH=16 TRANS_HEADS (lnHeadsK<128,16>) epilogue off Z_new in SMEM
#endif
#if LF_MXFP8_TRANS_SM12
#include "h90_api.h"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mx8tr12 {
constexpr int C = 128, NC = 32;
constexpr int STG = 12672;          // one NC=32 chunk image: W1a(4096) + W1b(4096) + W2(4096) + s1a/s1b/s2(384)
constexpr size_t SMEM = 38016;      // NST=3 stages overlaid with 16,896 B LN & 16,384 B epilogue (<= 50,176 B -> 2 CTAs/SM!)
constexpr int HEADS = 16;
// the pair logits' LayerNorm and weight [C][HEADS] (lnHeadsK's), and where they go, [HEADS][rows]
struct Heads { const float *scale = nullptr, *offset = nullptr; const half* w = nullptr; float* out = nullptr; };

// Returns true iff this binary carries sm_120a or sm_121a SASS for mx8Trans12K (verified via runtime probe launch-bound == 32),
// AND raises dynamic SMEM for both P16 and float instantiations. Called once eagerly (never during capture).
LF_SM120_FALSE(bool ready());

// Packs W1 f16 [C][2*I] (a's cols then b's) and W2 f16 [I][C] into (I/NC) * STG bytes of pre-swizzled, pre-permuted
// MXFP8 chunk images (e4m3 + per-32 UE8M0 scales). Executed once per weight.
LF_SM120_ACTION(void packWeights(const half* W1, const half* W2, uint8_t* img, int I, cudaStream_t stream, unsigned* ovf = nullptr));

// Launches mx8Trans12K<PT>: x += SwiGLU(LN(x) W1) W2 (rows, C=128, I%32==0). Traps any non-finite LN/SwiGLU/acc to *ovf.
// heads (a bf16 pair only): the rows' pair logits as well, lnHeadsK's bytes.
LF_SM120_ACTION(void launch(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const uint8_t* wimg,
            size_t rows, int I, unsigned* pvOvf, cudaStream_t stream, const Heads* heads = nullptr));

#if LF_GOUT_MX8TR_SM12
constexpr size_t GOUT_SMEM = 49152; // 32 KB Zmid + 16 KB staged weights -> 2 CTAs/SM (16 warps/SM) on sm_120a/sm_121a
// Verifies native sm_120a/sm_121a SASS (probe launch-bound == 32 and ptxVersion in {120, 121}) and raises dynamic SMEM
// on the current device for all fused goutMx8Trans12K forms. Must be called outside CUDA graph capture.
LF_SM120_FALSE(bool readyGout());

// Launches fused GridCol Out (+ optional go12::GATE_OUT12 gate recompute) + MXFP8 SwiGLU pairTransition (+ optional NH=16 lnHeadsK).
// 0-ULP bit-exact to stock go12::gridOutGK/gridOutK(tr=true) + mx8Trans12K<P16, NH> on BF16 pairs (C=128, I%32==0).
LF_SM120_ACTION(void launchGout(bool makeGate,
                const half* gathered, const half* Wout, const float* ob,
                const half* Wq, const float* goGamma, const float* goBeta, const float* qb,
                float* pair, const float* lnScale, const float* lnOffset,
                const uint8_t* wimg,
                int n, size_t r0Chunk, size_t rowsChunk, int I, unsigned* pvOvf,
                const Heads* heads, cudaStream_t stream));
#endif
}  // namespace mx8tr12
#endif

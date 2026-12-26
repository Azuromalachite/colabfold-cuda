// mx8grid12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// L2-chunked 2-pass wide gridAttention input projection (gridIn: fused BF16 LN+quant or half act quant -> half qkvgOut
// with optional fused gateBias) and strided chunked column output projection (gridOut trOutChunk: BF16 g16 -> BF16 pair +=).
// Separate translation unit (mx8grid12_tu.cu) so af3.cu's unit is untouched and --define=LF_MXFP8_GRID_SM12=0 restores
// base pure-SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_GRID_SM12=0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   -DLF_MXFP8_GRID_SM12=1 : active on sm_120a / sm_121a in `default` and `--fp8 --approx` (fp8Tensor()) for wide
//                            C >= LF_MXFP8_GRID_MIN_C (default 256); excludes confidence.* / ddeConfidence.*,
//                            C=128, --no-fp8*, --f32, and non-sm_120a/121a cards 100% untouched.
#pragma once
#ifndef LF_MXFP8_GRID_SM12
#define LF_MXFP8_GRID_SM12 1      // (FoldBench, RTX PRO 6000, default mode, two seeds: on for the four models that passed, MXFP8_WIDE_MODEL)
#endif
#ifndef LF_MXFP8_GRID_MIN_C
#define LF_MXFP8_GRID_MIN_C 256
#endif
#if LF_MXFP8_GRID_SM12
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8g12 {
constexpr uint32_t A_BYTES = 128u * 64u;
constexpr uint32_t B_BYTES = 128u * 64u;
constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
constexpr size_t SMEM = 512u + (size_t)3 * STG_BYTES + 6u * 8u;  // 49,712 B <= 50,176 B -> 2 CTAs/SM

// Returns true iff this binary carries sm_120a or sm_121a SASS (verified via runtime probe launch-bound == 32),
// resolves cuTensorMapEncodeTiled, and raises dynamic SMEM for all wide mx8GridInGemm2PK / mx8GridOutGemm2PK kernels.
bool ready();

// Encodes a 2D SWIZZLE_64B TMA descriptor for packed weight tensor w8 [((N+127)/128)*128, K].
bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int K, int N);

// Packs row-major half W[K, N] -> MXFP8 w8[NT*128, K] + sfW[NT, K/64, 128] uint16.
// Zero-pads columns >= N when N is not a multiple of 128. Elementwise !isfinite check traps into *ovf.
void packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream);

// Launches L2-chunked 2-pass MXFP8 wide gridIn from already-normed half act[prs, C] -> half qkvgOut[prs, N]
// (+ optional fused gateBias[Wd] on columns [3*Wd, 4*Wd)). Pre-encodes full+tail TMA maps before launching any chunk.
bool launchGridInAct(int C, const half* act, const CUtensorMap* tmW, const uint16_t* sfW,
                     const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                     size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t stream);

// Launches L2-chunked 2-pass MXFP8 wide gridIn directly from P16 (BF16) pair (fused FP32 LayerNorm + KITE check +
// per-32 UE8M0 quant -> TMA GEMM -> half qkvgOut[rows*n, N] + optional fused gateBias[Wd]).
// TR=false reads pair[(r0*n + q)*C]; TR=true reads transposed pair[((q%n)*n + r0 + q/n)*C].
bool launchGridInPair(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                      const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                      uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                      unsigned* ovf, cudaStream_t stream);

// Launches L2-chunked 2-pass MXFP8 wide gridOut for strided chunked column direction (trOutChunk):
// reads contiguous P16 g16[rows*n, Wd] and accumulates FP32 product + P16 residual into
// pairP16[((q/rows)*n + r0 + (q%rows))*C]. Replaces cuBLAS linearStrided wmma_bf16_32x32 fallback.
bool launchGridOutTrChunk(int Wd, const void* g16P16, const CUtensorMap* tmW, const uint16_t* sfW,
                          void* pairP16, uint8_t* x8, uint16_t* sfX, int C, int n, size_t r0, size_t rows,
                          int rChunk, unsigned* ovf, cudaStream_t stream);
}  // namespace mx8g12
#endif

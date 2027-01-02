// f8l128.h - GeForce Blackwell (sm_120 / sm_121) 128x2 BK=64 swizzled-Bias FP8 (e4m3) grid attention.
// Separate translation unit (f8l128_tu.cu) so af3.cu's device code is untouched and --define=LF_F8L128_SM12=0
// restores stock flash8 SASS 100% bit-exact.
//
// Geometry: WARPS=4, MT=2, RR=2, BQ=128, BK=64, swizzled Bias LDB=64 -> STAGE = 24,576 B, SMEM = 49,152 B
// (2 CTAs/SM = 16 warps/SM, 128 regs/thread, 0 B spills). Halves K/V LDSM and L2 reads vs 64x3 (LDB=72) while
// staying 0-ULP bit-exact to flash8<4, 64, 1, 3> for both SPEC=false and SPEC=true (per-16-row max/rescale).
#pragma once
#ifndef LF_F8L128_SM12
#define LF_F8L128_SM12 1
#endif
// Opt-in 1-CTA/SM RR=4 (512 threads = 16 warps/SM, 64 KB SMEM, 0 B spills, 0-ULP bit-exact):
// halves Bias reads (16 KB shared across 4 rows vs 2) and cuts cp.async issue count 6 -> 4/thread.
#ifndef LF_F8L128_RR4_SM12
#define LF_F8L128_RR4_SM12 0
#endif
#ifndef LF_F8L128_RR4_MIN_N
#define LF_F8L128_RR4_MIN_N 500
#endif
// Six rows per CTA (384 threads, 80 KB shared). Warm comparisons won from
// 993 through 1400 on RTX PRO 6000 (188 SMs, RDK) and 993-1400 on RTX 5090 (170 SMs).
// 0 off, 1 opt in on any sm_120, 2 automatic on the measured 170-SM and 188-SM parts.
#ifndef LF_F8L128_RR6_SM12
#define LF_F8L128_RR6_SM12 2
#endif
#if LF_F8L128_RR6_SM12 < 0 || LF_F8L128_RR6_SM12 > 2
#error "LF_F8L128_RR6_SM12 must be 0, 1 or 2"
#endif
#ifndef LF_F8L128_RR6_MIN_N
#if LF_F8L128_RR6_SM12 == 2
#define LF_F8L128_RR6_MIN_N 993
#else
#define LF_F8L128_RR6_MIN_N 640
#endif
#endif
#ifndef LF_F8L128_SM89
#define LF_F8L128_SM89 1
#endif
#if LF_F8L128_SM12 || LF_F8L128_SM89
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
#include <cstdio>
#include <cstdlib>
#endif

namespace f8l128 {
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BK = 64;
constexpr int RR = 2;
constexpr int BQ = 16 * MT * WARPS;   // 128 queries/CTA
constexpr int LDB = 64;               // swizzled Bias (zero bank conflicts, fits 2 CTAs/SM in 48 KB)
constexpr size_t STAGE = (size_t)RR * (BK * 32 + 32 * BK) + (size_t)BQ * LDB * 2;  // 24,576 B
constexpr size_t SMEM = 2 * STAGE;                                                  // 49,152 B

#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool ready() { return false; }
#if LF_F8L128_SM89
inline bool readySm89() { return false; }
#endif
inline void launchLines(bool, const half*, const uint8_t*, const uint8_t*, const half*,
                        int, half*, int, int, int, size_t, int, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchLines called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
inline void launchGrid(bool, bool, const half*, const uint8_t*, const uint8_t*,
                       const half*, int, half*, int, int, int, size_t,
                       int, bool, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchGrid called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
#if LF_F8L128_SM12 && LF_F8L128_RR4_SM12
constexpr int RR4 = 4;
constexpr size_t STAGE_RR4 = (size_t)RR4 * (BK * 32 + 32 * BK) + (size_t)BQ * LDB * 2;
constexpr size_t SMEM_RR4 = 2 * STAGE_RR4;
static_assert(SMEM_RR4 == 65536 && SMEM_RR4 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS * RR4 * 16 * (32 * 4 + 32) <= SMEM_RR4, "epilogue Es fits stages");
inline bool readyRR4() { return false; }
inline void launchLinesRR4(bool, const half*, const uint8_t*, const uint8_t*, const half*,
                           int, half*, int, int, int, size_t, int, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchLinesRR4 called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
inline void launchGridRR4(bool, bool, const half*, const uint8_t*, const uint8_t*,
                          const half*, int, half*, int, int, int, size_t,
                          int, bool, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchGridRR4 called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
#endif
#if LF_F8L128_SM12 && LF_F8L128_RR6_SM12
constexpr int RR6 = 6;
constexpr int WARPS6 = 2;
constexpr int MT6 = 4;
constexpr size_t STAGE_RR6 = (size_t)RR6 * (BK * 32 + 32 * BK) + (size_t)BQ * LDB * 2;
constexpr size_t SMEM_RR6 = 2 * STAGE_RR6;
static_assert(SMEM_RR6 == 81920 && SMEM_RR6 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS6 * RR6 * 16 * (32 * 4 + 32) <= SMEM_RR6, "epilogue Es fits stages");
inline bool readyRR6() { return false; }
inline void launchLinesRR6(bool, const half*, const uint8_t*, const uint8_t*, const half*,
                           int, half*, int, int, int, size_t, int, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchLinesRR6 called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
inline void launchGridRR6(bool, bool, const half*, const uint8_t*, const uint8_t*,
                          const half*, int, half*, int, int, int, size_t,
                          int, bool, cudaStream_t) {
  std::fprintf(stderr, "Error: f8l128::launchGridRR6 called in build without sm_89/sm_120 kernels\n");
  std::abort();
}
#endif
#else
// Returns true iff native sm_12x device code is present and dynamic SMEM is configured for all 6 instantiations.
bool ready();
#if LF_F8L128_SM89
// Returns true iff native sm_89 device code is present and dynamic SMEM is configured for all 6 instantiations.
bool readySm89();
#endif

void launchLines(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                 int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                 cudaStream_t stream);

void launchGrid(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                int sw, bool qgPack, cudaStream_t stream);
#if LF_F8L128_SM12 && LF_F8L128_RR4_SM12
constexpr int RR4 = 4;
constexpr size_t STAGE_RR4 = (size_t)RR4 * (BK * 32 + 32 * BK) + (size_t)BQ * LDB * 2;  // 32,768 B
constexpr size_t SMEM_RR4 = 2 * STAGE_RR4;                                               // 65,536 B (1 CTA/SM)
static_assert(SMEM_RR4 == 65536 && SMEM_RR4 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS * RR4 * 16 * (32 * 4 + 32) <= SMEM_RR4, "epilogue Es fits stages");

bool readyRR4();

void launchLinesRR4(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                    int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                    cudaStream_t stream);

void launchGridRR4(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, bool qgPack, cudaStream_t stream);
#endif
#if LF_F8L128_SM12 && LF_F8L128_RR6_SM12
constexpr int RR6 = 6;
constexpr int WARPS6 = 2;
constexpr int MT6 = 4;
constexpr size_t STAGE_RR6 = (size_t)RR6 * (BK * 32 + 32 * BK) + (size_t)BQ * LDB * 2;  // 40,960 B
constexpr size_t SMEM_RR6 = 2 * STAGE_RR6;                                               // 81,920 B (80 KB, 1 CTA/SM)
static_assert(SMEM_RR6 == 81920 && SMEM_RR6 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS6 * RR6 * 16 * (32 * 4 + 32) <= SMEM_RR6, "epilogue Es fits stages");

bool readyRR6();

void launchLinesRR6(bool spec, const half* q, const uint8_t* K8, const uint8_t* Vt8, const half* bias,
                    int biasStride, half* out, int n, int NK, int heads, size_t rows, int sw,
                    cudaStream_t stream);

void launchGridRR6(bool spec, bool nogate, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, bool qgPack, cudaStream_t stream);
#endif
#endif
}  // namespace f8l128
#endif

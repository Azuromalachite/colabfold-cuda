#pragma once
#include "af2_only.h"
#include "bilin_qk16_flags.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_FL400_Q6FOLD_EXACT
#define LF_FL400_Q6FOLD_EXACT 1
#endif
#ifndef LF_FL400_Q6FOLD_E8
#define LF_FL400_Q6FOLD_E8 0
#endif
// This variant uses mma.sync.m16n8k32 with E4M3 inputs and FP16 accumulation (PTX 8.7).
#if LF_FL400_Q6FOLD_E8 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define LF_FL400_Q6FOLD_E8_OK 1
#else
#define LF_FL400_Q6FOLD_E8_OK 0
#endif
#ifndef LF_FLASH90_GATED_SHORT
#define LF_FLASH90_GATED_SHORT 1
#endif
#ifndef LF_FLASH90_GATED_MED
#define LF_FLASH90_GATED_MED 1
#endif
#ifndef LF_FLASH90_GATED_HACC
#define LF_FLASH90_GATED_HACC 0
#endif
#ifndef LF_FLASH90_NOGATE_SHORT
#define LF_FLASH90_NOGATE_SHORT 1
#endif
#ifndef LF_FLASH90_NOGATE_MED
#define LF_FLASH90_NOGATE_MED 1
#endif
#ifndef LF_FL16_4X2_BS
#define LF_FL16_4X2_BS 1
#endif
#ifndef LF_FL16_4X2_MIN_N
#define LF_FL16_4X2_MIN_N 449
#endif
#ifndef LF_FL16_4X2_MAX_N
#define LF_FL16_4X2_MAX_N 640
#endif
#ifndef LF_FLASH64_4X2
#define LF_FLASH64_4X2 0
#endif
#ifndef LF_PV_VSCALE_K
#define LF_PV_VSCALE_K 5
#endif
#ifndef LF_STREAM_PACK_MIN
#define LF_STREAM_PACK_MIN 577
#endif
#include "p2_pv8_e5.h"
#ifndef LF_MOL1_PV8_E5
#define LF_MOL1_PV8_E5 0
#endif

namespace fl90 {
struct Params;
void launchStreamRows16TU(const Params& p, int sms, int last, bool useQq, bool rowHeads, int nst,
                          cudaStream_t stream, bool usePdl);
bool launchStreamRows16_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                              int haccMode, cudaStream_t stream, bool usePdl);
bool launchStreamRows16_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl);
#if LF_FL16_4X2_BS
bool launchStreamRows16_4x2BsTU(const Params& p, int sms, int last, bool rowHeads,
                                cudaStream_t stream, bool usePdl);
#endif
void launchStreamRows16_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl);
#if LF_BILINEAR_QK_D16
void launchStreamRows16_4x4Qk16TU(const Params& p, int sms, int last, bool rowHeads,
                                  cudaStream_t stream, bool usePdl);
#endif
void launchStreamRows8TU(const Params& p, int sms, int last, int prefix, bool useQq, bool rowHeads,
                         cudaStream_t stream, bool usePdl);
bool launchStreamRows8_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                             int haccMode, cudaStream_t stream, bool usePdl);
bool launchStreamRows8_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl);
void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl, bool pv8E5);
#if LF_AF2_ONLY_ON
inline void launchStream64x4x2TU(const Params&, bool, int, cudaStream_t, bool) {
  fprintf(stderr, "fl90: D=64 4x2 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
#else
void launchStream64x4x2TU(const Params& p, bool f8, int sms, cudaStream_t stream, bool usePdl);
#endif
void launchBalancedQueriesTU(const Params& p, int sms, bool e8, cudaStream_t stream, bool usePdl);
void launchKeepKVTU(const Params& p, bool e8, int last, cudaStream_t stream, bool usePdl);
void launchKeepKVHaccTU(const Params& p, int sms, bool e8, int last, cudaStream_t stream, bool usePdl);
// Probe the same specialization and cluster geometry that will consume the byte views.
bool q6FoldBytesReadyTU(cudaStream_t stream);
void launchKeepKVHaccTailTU(const Params& p, const CUtensorMap& mTBias, const CUtensorMap& mTQ,
                            int sms, cudaStream_t stream, bool usePdl);
void launchKeepKVHaccTail8TU(const Params& p, const CUtensorMap& mTBias, const CUtensorMap& mTQ,
                             int sms, cudaStream_t stream, bool usePdl);
bool launchShortGated32TU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                          void* out, int n, int heads, size_t rows, float scale,
                          size_t ors, size_t ops, float outSc, int sms,
                          cudaStream_t stream, bool usePdl);
bool launchShortGated32HaccTU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                              void* out, int n, int heads, size_t rows, float scale,
                              size_t ors, size_t ops, float outSc, unsigned* pvOvf, int sms,
                              cudaStream_t stream, bool usePdl);
bool launchMedGated32TU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                        void* out, int n, int heads, size_t rows, float scale,
                        size_t ors, size_t ops, float outSc, int sms,
                        cudaStream_t stream, bool usePdl);
bool launchMedGated32HaccTU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                            void* out, int n, int heads, size_t rows, float scale,
                            size_t ors, size_t ops, float outSc, unsigned* pvOvf, int sms,
                            cudaStream_t stream, bool usePdl);
bool launchShortNogate32TU(bool e8, bool useHacc, const half* qkvg, const half* bias, int stride,
                           half* out, int n, int heads, size_t rows, float scale,
                           size_t ors, size_t ops, unsigned* pvOvf, int sms,
                           cudaStream_t stream, bool usePdl);
bool launchMedNogate32TU(bool e8, bool useHacc, const half* qkvg, const half* bias, int stride,
                         half* out, int n, int heads, size_t rows, float scale,
                         size_t ors, size_t ops, unsigned* pvOvf, int sms,
                         cudaStream_t stream, bool usePdl);
}  // namespace fl90

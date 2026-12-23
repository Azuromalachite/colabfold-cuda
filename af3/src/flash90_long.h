#pragma once
#include <cuda_runtime.h>

namespace fl90 {
struct Params;
void launchStreamRows16TU(const Params& p, int sms, int last, bool useQq, bool rowHeads, int nst,
                          cudaStream_t stream, bool usePdl);
void launchStreamRows16_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                              int haccMode, cudaStream_t stream, bool usePdl);
void launchStreamRows16_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl);
void launchStreamRows16_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl);
void launchStreamRows16_4x4B8TU(const Params& p, int sms, int last, bool rowHeads,
                                cudaStream_t stream, bool usePdl);
void launchStreamRows8TU(const Params& p, int sms, int last, int prefix, bool useQq, bool rowHeads,
                         cudaStream_t stream, bool usePdl);
void launchStreamRows8_4x2TU(const Params& p, int sms, int last, bool rowHeads, bool oddSolo,
                             int haccMode, cudaStream_t stream, bool usePdl);
void launchStreamRows8_4x3TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl);
void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl);
void launchStreamRows8_4x4B8TU(const Params& p, int sms, int last, bool rowHeads, bool gatherE8,
                               cudaStream_t stream, bool usePdl);
void launchBalancedQueriesTU(const Params& p, int sms, bool e8, cudaStream_t stream, bool usePdl);
void launchKeepKVTU(const Params& p, bool e8, int last, cudaStream_t stream, bool usePdl);
void launchKeepKVHaccTU(const Params& p, int sms, bool e8, int last, cudaStream_t stream, bool usePdl);
void launchKeepKVHaccTailTU(const Params& p, const CUtensorMap& mTBias, const CUtensorMap& mTQ,
                            int sms, bool e8, cudaStream_t stream, bool usePdl);
}  // namespace fl90

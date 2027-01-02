#pragma once
// Thin host boundary between af3.cu and the diffusion/sampler driver unit (diffusion_driver_tu.cu).
// Keeps diffusion.cuh, sampler.cuh and their 40 device headers out of af3.cu's host compilation
// while kshard7_tu.cu owns LF_DT_OFF, its writers and the LF_OWN_DIFF kernels.
#include "sampler_options.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "spec_picard_switch.h"

#ifndef LF_TLS
#define LF_TLS
#endif

enum class DiffLow16 { Off, Full, Mixed, PrepOnly };
struct DiffusionFold;

inline LF_TLS bool DIFF_HALF = false;     // the denoiser's transformer in f16 (set by --fast)
inline LF_TLS float DIFF_LOW16_MODEL = 0.f;
inline LF_TLS const float* DIFF_EXTRA_BIAS = nullptr;
inline LF_TLS bool DIFF_BIAS_E8_ROWS5 = false;
inline LF_TLS bool GRAPHS = true;
inline LF_TLS bool CHAI_SECOND_ORDER = false;

namespace diffdrv {

DiffusionFold* createFold();
void destroyFold(DiffusionFold* df);
struct FoldDeleter { void operator()(DiffusionFold* df) const { destroyFold(df); } };
using FoldPtr = std::unique_ptr<DiffusionFold, FoldDeleter>;
inline FoldPtr makeFold() { return FoldPtr(createFold()); }

bool foldTransformerCondHalf();
bool hasModelSlabs();
void setupModel(const std::string& m, bool haveWeights, bool fast);
void rewarmAfterForget(bool fast);
void preparePerInput(bool fast);
void resetInputFold();
void resetInputBg80();
void resetJobBg80Used();
void setBg80MinRows(size_t rows);
void configureForModel(const std::string& m, bool framesEmpty, bool embeddingsOnly, int requestedSamples);
void ensurePreparedAdaFp8(bool fast);
void clearCache();
void dropCondPair();
void resetServedJob();
void preload();

DiffLow16 planDiffLow16(int steps, const DiffusionOptions& opt);
size_t prepBytes(size_t pairs, int n, bool streamBias, bool keepBias16);
size_t biasBytes(int n, bool keepBias16);
void sharedBuffers(int n);

void prepare(DiffusionFold& df, const float* single, const float* pair, const float* targetFeat,
             const float* seqMask, int n, bool pair16, DiffLow16 low16);
void destroyGraph(DiffusionFold& df, bool sync);
void clearTrunkPair(DiffusionFold& df);
bool hasPre(const DiffusionFold& df);
void clearPre(DiffusionFold& df);

float* denoiseOnce(const float* single, const float* pair, const float* sIn, const float* seqMask,
                   const float* posNoisy, float noise);
std::vector<float> runAf3Sampler(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                 DiffusionFold& df, const DiffusionOptions& opt);

}  // namespace diffdrv

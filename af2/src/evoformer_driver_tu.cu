// Separate host driver unit for AF2's Evoformer and template embedding (evoformer.cuh, templates.cuh).
#if defined(__CUDA_ARCH__)
// Empty device pass: every kernel launched here belongs to kshard1..7_tu.cu or standalone *_tu.cu.
#else
#define LF_KSHARD -1
#define LF_AF2_EVO_HOST 1
#include "af2.cu"
#endif

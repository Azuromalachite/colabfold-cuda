// Host-only instantiations for the pair track. Include exactly the prefix
// of trunk.cuh through pairtrack.cuh, without the template or MSA stacks.
#ifndef __CUDA_ARCH__
#define LF_HOST_UNIT 6
#define LF_KSHARD -1
#define LF_DIFF_OWNER 0
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LF_DIFFUSION_TU_SPLIT 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)      // (as in af3.cu)
#include "kshard.h"
#include <optional>
#include "pairtrack.cuh"
#define LF_PAIR_INST template
#include "pair_driver.h"
#endif

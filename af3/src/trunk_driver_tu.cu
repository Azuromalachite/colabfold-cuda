// The host code of AF3's trunk (trunk_driver.h), beside the driver and not in it: together they took the host compiler 80 s.
// No kernel stands here, so the device compiler reads an empty file.
#ifndef __CUDA_ARCH__
#define LF_HOST_UNIT 5
#define LF_KSHARD -1
#define LF_DIFF_OWNER 0
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LF_DIFFUSION_TU_SPLIT 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)      // (as in af3.cu)
#include "trunk.cuh"
#define LF_TRUNK_INST template
#include "trunk_driver.h"
#endif

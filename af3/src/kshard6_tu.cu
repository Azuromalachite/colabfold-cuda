// The AF3 driver's remaining kernels, those of LF_OWN(0) (kshard.h: LF_ZERO_PART).
#define LF_KSHARD 6
#define LF_DIFF_OWNER 0
#include "af3.cu"
#if !LF_KSHARD_EXPLICIT
#include "diffusion_driver_tu.cu"
#endif
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/6.inc"
#endif

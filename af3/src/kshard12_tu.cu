// Extra AF3 kernel shard 12: flashGridHalf + triInBlockedGemm80K + atom.cuh / swigluK / flashGrid2R64K_40k.
#define LF_KSHARD 12
#define LF_DIFF_OWNER 0
#include "af3.cu"
#if !LF_KSHARD_EXPLICIT
#include "diffusion_driver_tu.cu"
#endif
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/12.inc"
#endif

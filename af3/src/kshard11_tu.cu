// Extra AF3 kernel shard 11: triIn256K (Hopper-heavy) + SM80/SM120-heavy opmOut80K / atomFfnLn80K / gridIn16RegFused80K.
#define LF_KSHARD 11
#define LF_DIFF_OWNER 0
#include "af3.cu"
#if !LF_KSHARD_EXPLICIT
#include "diffusion_driver_tu.cu"
#endif
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/11.inc"
#endif

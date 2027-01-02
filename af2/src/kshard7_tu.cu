// Extra AF2 kernel shard 7: first half of gridInK (from part 2), lnGemmK (from part 4), and outLn90K (from part 1).
#define LF_KSHARD 7
#include "af2.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/7.inc"
#endif

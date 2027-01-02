// Extra AF2 kernel shard 8: second half of gridInK (from part 2) under explicit instantiation.
// When LF_KSHARD_EXPLICIT is 0, kshard7_tu.cu compiles all gridInK forms and this TU is empty.
#if LF_KSHARD_EXPLICIT
#define LF_KSHARD 8
#include "af2.cu"
#include "kshard_forms/8.inc"
#endif

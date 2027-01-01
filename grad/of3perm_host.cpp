// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_OF3_PERM_HOST) && LF_GRAD_OF3_PERM_HOST
#ifdef __CUDACC__
#error "Compile of3perm_host.cpp as C++"
#endif
#define LF_GRAD_OF3_PERM_HOST_IMPL 1
#include "of3perm.h"
#endif

// The 8-bit 4x4 forms that folds launch by default (flash90_4x4_8_hot.h): a unit of their own, so a fold's first
// triangle attention loads their code instead of a 10-14 MB 4x4 unit (lazy loading loads a unit's whole module at the
// first launch of any of its kernels). The same file, the same kernels; the 4x4 units declare these forms extern.
// Dense packed FP8 gate copies and the 4x4 gate/output transposes.
// 1 keeps the existing staging policy. 2 also uses the paired slot here,
// unless the caller set LF_FL8_P8_GSMEM explicitly.
#ifndef LF_FL8_GATE_L2
#define LF_FL8_GATE_L2 0
#endif
#if LF_FL8_GATE_L2 < 0 || LF_FL8_GATE_L2 > 2
#error "LF_FL8_GATE_L2 expects 0, 1 or 2"
#endif
#if LF_FL8_GATE_L2 == 2 && !defined(LF_FL8_P8_GSMEM)
#define LF_FL8_P8_GSMEM 1
#endif
#define LF_FL8_4X4_HOT 1
#define FL8_4X4_LAST 0      // (as a tail unit: what the common unit emits is only declared here)
#include "flash90_4x4_8_tu.cu"


namespace fl90 {
#define FL8_HOT_DEFINE(...) template F8x4<__VA_ARGS__>::T fl8HotK<F8x4<__VA_ARGS__>>();
FL8_4X4_HOT_UNGATED_LIST(FL8_HOT_DEFINE)
}  // namespace fl90

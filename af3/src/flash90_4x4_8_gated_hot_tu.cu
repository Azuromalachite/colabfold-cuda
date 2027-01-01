// The gated (heads > 4) 8-bit 4x4 hot forms (flash90_4x4_8_hot.h: FL8_4X4_HOT_GATED): a unit of their own so
// 4-head chosen-model builds can omit them cleanly while full builds compile them in parallel with ungated hot forms.
#ifndef LF_FL8_GATE_L2
#define LF_FL8_GATE_L2 0
#endif
#if LF_FL8_GATE_L2 < 0 || LF_FL8_GATE_L2 > 2
#error "LF_FL8_GATE_L2 expects 0, 1 or 2"
#endif
#if LF_FL8_GATE_L2 == 2 && !defined(LF_FL8_P8_GSMEM)
#define LF_FL8_P8_GSMEM 1
#endif
#define LF_FL8_4X4_GATED_HOT 1
#define FL8_4X4_LAST 0
#include "flash90_4x4_8_tu.cu"

namespace fl90 {
#define FL8_HOT_DEFINE(...) template F8x4<__VA_ARGS__>::T fl8HotK<F8x4<__VA_ARGS__>>();
FL8_4X4_HOT_GATED(FL8_HOT_DEFINE)
}  // namespace fl90

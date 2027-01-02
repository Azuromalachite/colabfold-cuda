#pragma once
// The weight packer, the pair producer and the reader must agree on compact rows.
#ifndef LF_FG2R64_SM12
#define LF_FG2R64_SM12 1
#endif
#ifndef LF_CHAI_QK32_SM12
#define LF_CHAI_QK32_SM12 0
#endif
#if LF_CHAI_QK32_SM12 != 0 && LF_CHAI_QK32_SM12 != 1
#error "LF_CHAI_QK32_SM12 must be 0 or 1"
#endif

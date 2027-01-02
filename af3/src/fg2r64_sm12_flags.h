#pragma once
// The weight packer, the pair producer and the reader must agree on compact rows.
#ifndef LF_FG2R64_SM12
#define LF_FG2R64_SM12 1
#endif
// Chai-1, --fp8 --approx=2, from 768 tokens: queries and keys of rank 32. On by itself with 188 SMs (RTX PRO 6000) alone,
// where FoldBench passed (88 interface targets, six seeds: mean DockQ -0.0011 [-0.0051, +0.0034], ligand top +1.1 points
// [+0.0, +3.2]). An explicit 1 takes every card of this family.
#ifndef LF_CHAI_QK32_SM12
#define LF_CHAI_QK32_SM12 1
#define LF_CHAI_QK32_SM12_AUTO 1
#else
#define LF_CHAI_QK32_SM12_AUTO 0
#endif
#if LF_CHAI_QK32_SM12 != 0 && LF_CHAI_QK32_SM12 != 1
#error "LF_CHAI_QK32_SM12 must be 0 or 1"
#endif

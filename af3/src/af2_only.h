// af2_only.h - compile-time defaults for standalone cf-af2 (LF_AF2_ONLY=1).
// Prunes Hopper attention and pair-fusion forms that AlphaFold2 cannot reach
// (E5M2 PV8, RF3 16-bit trim, D=64, wide-head SeerAttention, unbiased goutgGin,
// SwiGLU goutTrans, gatherE8, and sparse forms when all AF2 selectors are off)
// without changing any live kernel's SASS or blocking opt-in AF2 switches
// (LF_AF2_SEER, LF_AF2_SEER16, LF_AF2_GG_HACC, LF_AF2_MULTI_VSMOOTH, LF_AF2_PV8T).
// Joint af3+af2 builds omit LF_AF2_ONLY so both ports share objects cleanly.
#pragma once

#ifndef LF_AF2_MSA8_SP
#define LF_AF2_MSA8_SP 0
#endif
#if LF_AF2_MSA8_SP != 0 && LF_AF2_MSA8_SP != 1
#error "LF_AF2_MSA8_SP must be 0 or 1"
#endif

#if defined(LF_AF2_ONLY) && LF_AF2_ONLY
#define LF_AF2_ONLY_ON 1

#ifndef LF_AF2_SEER
#define LF_AF2_SEER 0
#endif
#ifndef LF_AF2_SEER16
#define LF_AF2_SEER16 0
#endif
#ifndef LF_AF2_MSA16_SP
#define LF_AF2_MSA16_SP 0
#endif

// AF2 never enables E5M2 PV8, RF3 16-bit rounding, wide-head Seer, or D=64 Seer.
#ifndef LF_FL8_PV8_E5
#define LF_FL8_PV8_E5 0
#endif
#ifndef LF_TRIM16_RF3
#define LF_TRIM16_RF3 0
#endif
#if LF_AF2_MSA8_SP == 0
#ifndef LF_FL8_SEER_WIDE
#define LF_FL8_SEER_WIDE 0
#endif
#endif
#if LF_AF2_MSA16_SP == 0
#ifndef LF_FL16_SEER_WIDE
#define LF_FL16_SEER_WIDE 0
#endif
#endif
#ifndef LF_FL64_SEER
#define LF_FL64_SEER 0
#endif
#ifndef LF_FL64_SEER8
#define LF_FL64_SEER8 0
#endif
#if defined(LF_AF2_SEER_SM12) && LF_AF2_SEER_SM12
#ifndef LF_FL8_SP_SEER_SM12
#define LF_FL8_SP_SEER_SM12 1
#endif
#else
#ifndef LF_FL8_SP_SEER_SM12
#define LF_FL8_SP_SEER_SM12 0
#endif
#endif
#if LF_AF2_MSA16_SP == 0 && LF_AF2_MSA8_SP == 0
#ifndef LF_FL_SEER_WIDE_JOINT
#define LF_FL_SEER_WIDE_JOINT 0
#endif
#endif

// Keep LF_FL_SP_SEER=1, LF_FL8_SP_SEER_4K=1, and LF_FL_SEER_JOINT=1 so ParamsGG/ParamsTG layouts
// and dense streamRows8_4x4K device code (and surviving live kernel SASS) stay bit-identical.
// Prune sparse kernel instantiations via LF_FL_SP_PASSES / LF_FL16_SP_SEER when AF2 Seer is off.
#if LF_AF2_SEER16 == 0 && !LF_AF2_SP
#ifndef LF_FL16_SP_SEER
#define LF_FL16_SP_SEER 0
#endif
#endif
#if LF_AF2_SEER == 0 && LF_AF2_SEER16 == 0 && !LF_AF2_SP && (!defined(LF_AF2_SEER_SM12) || !LF_AF2_SEER_SM12) && LF_AF2_MSA16_SP == 0 && LF_AF2_MSA8_SP == 0
#ifndef LF_FL_SP_PASSES
#define LF_FL_SP_PASSES 0
#endif
#endif

#else
#define LF_AF2_ONLY_ON 0
#endif

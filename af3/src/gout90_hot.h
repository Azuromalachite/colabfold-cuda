// gout90_hot.h - the C = 128 grid-out / transition forms that folds launch by default, held by gout90_hot_tu.cu (explicit
// instantiation) and declared for gout90_tu.cu (extern template), so a fold loads their code without the rest of that
// unit's 12.7 MB module. A form left out only stays in gout90_tu.cu.
#pragma once
#include "af2_only.h"
// Share the edge form with rectangular grids. Zero restores separate code.
#ifndef LF_GT3_EDGE
#define LF_GT3_EDGE 1
#endif
#if LF_GT3_EDGE
#define GOUT90_HOT_GT3_FLAT(X)
#else
#define GOUT90_HOT_GT3_FLAT(X) \
  X(FT3, gout90::ParamsT, true, true, true, true, true)
#endif

// 2: retain the full-grid transition with a bias. 1: also share that form.
#ifndef LF_GT90_EDGE
#define LF_GT90_EDGE 2
#endif
#if LF_GT90_EDGE
#define GOUT90_HOT_GT90_FLAT(X)
#else
#define GOUT90_HOT_GT90_FLAT(X) \
  X(FT90, false, gout90::ParamsT, false, true, true, true, false)
#endif

// 2: keep both folded non-K136 forms. 1: also share the unbiased one.
#ifndef LF_GG_EDGE
#define LF_GG_EDGE 2
#endif
#if LF_GG_EDGE == 1
#define GOUT90_HOT_GG_FLAT(X)
#else
#define GOUT90_HOT_GG_FLAT(X) \
  X(FGG, false, false, gout90::ParamsGG, true, true, false, false, false, false, false, 2, false, false, false, false, false)
#endif

#if LF_AF2_ONLY_ON
#define GOUT90_HOT_BASE(X) \
  X(FG90, 3, 5)
#else
#define GOUT90_HOT_BASE(X) \
  GOUT90_HOT_GG_FLAT(X) \
  X(FGG, false, false, gout90::ParamsGGE, true, true, false, false, false, false, false, 2, false, false, false, false, false) \
  X(FGG, false, false, gout90::ParamsGGE, true, true, false, false, true, false, false, 2, false, false, false, false, false) \
  X(FGG, false, false, gout90::ParamsGGE, true, true, false, true, true, false, false, 2, false, false, false, false, false) \
  X(FGG, true, true, gout90::ParamsGG, true, true, false, false, true, true, true, 3, true, false, true, false, false) \
  X(FGG, true, true, gout90::ParamsGGE, true, true, false, false, true, false, false, 2, false, false, false, false, false) \
  GOUT90_HOT_GT90_FLAT(X) \
  X(FT90, false, gout90::ParamsTE, false, true, true, true, false) \
  GOUT90_HOT_GT3_FLAT(X) \
  X(FT3, gout90::ParamsTE, true, true, true, true, false) \
  X(FT3, gout90::ParamsTE, true, true, true, true, true) \
  X(FG90, 3, 5)
#endif

#if LF_TRIM16_RF3 && !(defined(LF_BUILD_NO_TRIM16) && LF_BUILD_NO_TRIM16) && !LF_AF2_ONLY_ON
#define GOUT90_HOT_TRIM(X) \
  X(FGG, false, false, gout90::ParamsGG, true, true, false, true, true, true, false, 2, false, true, false, true, false) \
  X(FT3F, gout90::ParamsT, true, true, false, true) \
  X(FT3F, gout90::ParamsTE, true, true, false, true)
#else
#define GOUT90_HOT_TRIM(X)
#endif

#if LF_FL_SP_SEER != 0 && (!defined(LF_FL_SP_PASSES) || LF_FL_SP_PASSES != 0) && !LF_AF2_ONLY_ON
#define GOUT90_HOT_SEER(X) \
  X(FGG, true, true, gout90::ParamsGG, true, true, false, false, true, true, true, 3, true, false, true, false, true)
#else
#define GOUT90_HOT_SEER(X)
#endif

#define GOUT90_HOT_LIST(X) \
  GOUT90_HOT_BASE(X) \
  GOUT90_HOT_TRIM(X) \
  GOUT90_HOT_SEER(X)

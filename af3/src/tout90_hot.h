// tout90_hot.h - the C = 128 triangle-multiply forms that folds launch by default, held by tout90_hot_tu.cu (explicit
// instantiation) and declared for tout90_tu.cu (extern template), so a fold loads their code without the rest of that
// unit's module. A form left out only stays in tout90_tu.cu.
#pragma once
#include "af2_only.h"
#if LF_AF2_ONLY_ON
#define TOUT90_HOT_BASE(X) \
  X(FTG, false, false, 3, false, 0, false, false, false, false, false, 2, false, false, false) \
  X(FTG, false, false, 3, false, 2, false, false, false, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, true, 3, false, false, false) \
  X(FTT16, true, true, false, false) \
  X(FTT16, true, true, true, false)
#else
#define TOUT90_HOT_BASE(X) \
  X(FTG, false, false, 3, false, 0, false, false, false, false, false, 2, false, false, false) \
  X(FTG, false, false, 3, false, 2, false, false, false, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 0, true, true, false, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, true, 3, false, false, false) \
  X(FTT3, false, false) \
  X(FTT16, true, true, false, false) \
  X(FTT16, true, true, true, false) \
  X(FTT8H, 0) \
  X(FTT8H, 1) \
  X(FTT8H, 2)
#endif

#if LF_TRIM16_RF3 && !(defined(LF_BUILD_NO_TRIM16) && LF_BUILD_NO_TRIM16)
#define TOUT90_HOT_TRIM(X) \
  X(FTG, false, false, 3, true, 0, true, false, false, true, false, 2, false, true, false) \
  X(FTG, false, false, 3, true, 2, true, false, false, true, false, 2, false, true, false) \
  X(FTT3, true, true)
#else
#define TOUT90_HOT_TRIM(X)
#endif

#if LF_FL_SP_SEER != 0 && (!defined(LF_FL_SP_PASSES) || LF_FL_SP_PASSES != 0)
#define TOUT90_HOT_SEER(X) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, false, 2, false, false, true) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, true, 3, false, false, true)
#else
#define TOUT90_HOT_SEER(X)
#endif

// Two pairs have just one layout in HOT_BASE. With shared packing, keep
// both accessors in this module so the ordinary unit emits no second copy.
#if LF_TOUTGIN_PACK
#if LF_AF2_ONLY_ON
#define TOUT90_HOT_PACK(X) \
  X(FTG, true, true, 3, true, 0, false, true, true, false, false, 2, false, false, false)
#else
#define TOUT90_HOT_PACK(X) \
  X(FTG, true, true, 3, true, 2, true, true, false, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 0, false, true, true, false, false, 2, false, false, false)
#endif
#else
#define TOUT90_HOT_PACK(X)
#endif

#if !LF_AF2_ONLY_ON && LF_TT8H_DZ
#define TOUT90_HOT_DZ(X) X(FTT8HDz, 2)
#else
#define TOUT90_HOT_DZ(X)
#endif

#define TOUT90_HOT_LIST(X) \
  TOUT90_HOT_BASE(X) \
  TOUT90_HOT_DZ(X) \
  TOUT90_HOT_PACK(X) \
  TOUT90_HOT_TRIM(X) \
  TOUT90_HOT_SEER(X)

// flash90_4x4_16_hot.h - the 16-bit 4x4 triangle attention forms that folds launch by default, held by
// flash90_4x4_16_hot_tu.cu (explicit instantiation) and declared for the four 16-bit units (extern template), so a fold
// loads their code without the rest of those units' modules. A form left out only stays where it was.
#pragma once
// Use the same compile-time options for the owning unit and all four callers.
#if LF_FL16_4X4_UNIFIED
#define FL16_4X4_HOT_BASE(X) \
  X(32, false, true, true, false, 2, false, false) \
  X(0, false, true, true, false, 0, false, false) \
  X(0, false, true, true, false, 1, false, false)

#if LF_TRIM16_RF3 && !(defined(LF_BUILD_NO_TRIM16) && LF_BUILD_NO_TRIM16)
#define FL16_4X4_HOT_TRIM(X) \
  X(0, true, true, true, false, 2, false, true) \
  X(0, true, true, true, true, 2, false, true) \
  X(0, true, true, true, false, 0, false, true) \
  X(0, true, true, true, true, 0, false, true) \
  X(0, true, true, true, false, 1, false, true) \
  X(0, true, true, true, true, 1, false, true)
#else
#define FL16_4X4_HOT_TRIM(X)
#endif
#else
#define FL16_4X4_HOT_BASE(X) \
  X(32, false, true, true, false, 2, false, false) \
  X(48, false, true, true, false, 0, false, false) \
  X(64, false, true, true, false, 1, false, false)

#if LF_TRIM16_RF3 && !(defined(LF_BUILD_NO_TRIM16) && LF_BUILD_NO_TRIM16)
#define FL16_4X4_HOT_TRIM(X) \
  X(32, true, true, true, false, 2, false, true) \
  X(32, true, true, true, true, 2, false, true) \
  X(48, true, true, true, false, 0, false, true) \
  X(48, true, true, true, true, 0, false, true) \
  X(64, true, true, true, false, 1, false, true) \
  X(64, true, true, true, true, 1, false, true)
#else
#define FL16_4X4_HOT_TRIM(X)
#endif
#endif

#define FL16_4X4_HOT_LIST(X) \
  FL16_4X4_HOT_BASE(X) \
  FL16_4X4_HOT_TRIM(X)

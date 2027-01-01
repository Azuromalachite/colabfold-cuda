// flash90_4x4_8_hot.h - the 8-bit 4x4 triangle attention forms that folds launch by default, held by
// flash90_4x4_8_hot_tu.cu (explicit instantiation) and declared for the four 8-bit units (extern template), so a fold
// loads their code without the rest of those units' modules. A form left out only stays where it was.
#pragma once
// Use the same compile-time options for the owning unit and all four callers.
#if LF_FL8_4X4_UNIFIED
#if LF_FL8_PV8_E5 == 0 || LF_FL8_PV8_E5 == 2
#define FL8_4X4_HOT_GATED(X) \
  X(16, false, true, 2, true, true, false, 0, true, false) \
  X(32, false, true, 2, true, true, false, 2, true, false) \
  X(64, false, true, 2, true, true, false, 0, true, false) \
  X(64, false, true, 2, true, true, false, 0, true, false, -1, true) \
  X(64, false, true, 2, true, true, false, 1, true, false)
#else
#define FL8_4X4_HOT_GATED(X)
#endif

#if LF_FL8_PV8_E5 != 0
#define FL8_4X4_HOT_E5(X) \
  X(16, true, true, 2, true, true, false, 0, false, false, 1) \
  X(16, true, true, 2, true, true, true, 0, false, false, 0) \
  X(16, true, true, 2, true, true, true, 0, false, false, 1) \
  X(32, true, true, 2, true, true, false, 2, false, false) \
  X(32, true, true, 2, true, true, true, 2, false, false) \
  X(64, true, true, 2, true, true, false, 0, false, false) \
  X(64, true, true, 2, true, true, true, 0, false, false) \
  X(64, true, true, 2, true, true, false, 1, false, false) \
  X(64, true, true, 2, true, true, true, 1, false, false)
#else
#define FL8_4X4_HOT_E5(X)
#endif

// The remainder-two path can omit the triple body. Remainder one still needs PAIR8=2.
#if LF_FL8_PV8_E5 != 0 && LF_FL8_EPILOGUE_OPT && LF_FL8_4X4_OPT
#define FL8_4X4_HOT_PAIR(X) \
  X(32, true, true, 2, true, true, false, 1, false, false) \
  X(32, true, true, 2, true, true, true, 1, false, false)
#else
#define FL8_4X4_HOT_PAIR(X)
#endif

#if LF_FL8_PV8_E5 != 0 && LF_FL_SP_PASSES != 0
#define FL8_4X4_HOT_SPARSE(X) \
  X(64, true, true, 2, true, true, false, 0, false, true) \
  X(64, true, true, 2, true, true, true, 0, false, true) \
  X(64, true, true, 2, true, true, false, 1, false, true) \
  X(64, true, true, 2, true, true, true, 1, false, true)
#else
#define FL8_4X4_HOT_SPARSE(X)
#endif
#else
#if LF_FL8_PV8_E5 == 0 || LF_FL8_PV8_E5 == 2
#define FL8_4X4_HOT_GATED(X) \
  X(16, false, true, 2, true, true, false, 0, true, false) \
  X(32, false, true, 2, true, true, false, 2, true, false) \
  X(48, false, true, 2, true, true, false, 0, true, false) \
  X(48, false, true, 2, true, true, false, 0, true, false, -1, true) \
  X(64, false, true, 2, true, true, false, 1, true, false)
#else
#define FL8_4X4_HOT_GATED(X)
#endif

#if LF_FL8_PV8_E5 != 0
#define FL8_4X4_HOT_E5(X) \
  X(16, true, true, 2, true, true, false, 0, false, false, 1) \
  X(16, true, true, 2, true, true, true, 0, false, false, 0) \
  X(16, true, true, 2, true, true, true, 0, false, false, 1) \
  X(32, true, true, 2, true, true, false, 2, false, false) \
  X(32, true, true, 2, true, true, true, 2, false, false) \
  X(48, true, true, 2, true, true, false, 0, false, false) \
  X(48, true, true, 2, true, true, true, 0, false, false) \
  X(64, true, true, 2, true, true, false, 1, false, false) \
  X(64, true, true, 2, true, true, true, 1, false, false)
#else
#define FL8_4X4_HOT_E5(X)
#endif

// The remainder-two path can omit the triple body. Remainder one still needs PAIR8=2.
#if LF_FL8_PV8_E5 != 0 && LF_FL8_EPILOGUE_OPT && LF_FL8_4X4_OPT
#define FL8_4X4_HOT_PAIR(X) \
  X(32, true, true, 2, true, true, false, 1, false, false) \
  X(32, true, true, 2, true, true, true, 1, false, false)
#else
#define FL8_4X4_HOT_PAIR(X)
#endif

#if LF_FL8_PV8_E5 != 0 && LF_FL_SP_PASSES != 0
#define FL8_4X4_HOT_SPARSE(X) \
  X(48, true, true, 2, true, true, false, 0, false, true) \
  X(48, true, true, 2, true, true, true, 0, false, true) \
  X(64, true, true, 2, true, true, false, 1, false, true) \
  X(64, true, true, 2, true, true, true, 1, false, true)
#else
#define FL8_4X4_HOT_SPARSE(X)
#endif
#endif

#define FL8_4X4_HOT_UNGATED_LIST(X) \
  FL8_4X4_HOT_E5(X) \
  FL8_4X4_HOT_PAIR(X) \
  FL8_4X4_HOT_SPARSE(X)

#define FL8_4X4_HOT_LIST(X) \
  FL8_4X4_HOT_GATED(X) \
  FL8_4X4_HOT_UNGATED_LIST(X)

#pragma once

// #1359. Compile the selector in both AF3 translation units. Keep explicitly
// requested experiments unchanged (1 with LF_GRID_F32_APPROX_SM12=0 is the R4
// benchmark arm; 2 also admits other 128-channel models, including on SM121).
#ifndef LF_AF2_SEER_SM12
#define LF_AF2_SEER_SM12 0
#endif
#if LF_AF2_SEER_SM12 != 0 && LF_AF2_SEER_SM12 != 1
#error "LF_AF2_SEER_SM12 must be 0 or 1"
#endif
// build.sh passes AF2 flags to every port. Only its pair driver includes the
// AF2 side of fl90::prepareSeer16. Keep the shared kernel unit independent.
#if defined(LF_PAIR90_TU_SPLIT) && LF_AF2_SEER_SM12
#define LF_AF2_SEER_SM12_TU 1
#else
#define LF_AF2_SEER_SM12_TU 0
#endif
#ifndef LF_FL8_SP_SEER_SM12
#if defined(LF_AF3_MAIN_TU) || defined(LF_SEER_KERNEL_TU) || LF_AF2_SEER_SM12_TU
#define LF_FL8_SP_SEER_SM12 1
#define LF_SEER_SM12_AUTO 1
#else
#define LF_FL8_SP_SEER_SM12 0
#endif
#endif
#ifndef LF_SEER_SM12_AUTO
#define LF_SEER_SM12_AUTO 0
#endif
#ifndef LF_FL8_SP_SEER_SM12_MODELS
#define LF_FL8_SP_SEER_SM12_MODELS 7  // 1 OpenBind-0, 2 Boltz-2, 4 RoseTTAFold3
#endif

namespace seer {

constexpr bool sm12AutoEligible(int cc, int n, bool modelAllowed) {
  return cc == 120 && modelAllowed && n >= 961;
}

constexpr bool sm12ExplicitEligible(int cc, int mode, bool modelAllowed) {
  return mode != 0 && (cc == 120 || cc == 121) && (modelAllowed || mode >= 2);
}

}  // namespace seer

// RF3's seven Hopper trims were scored together. The original build settings
// still apply to every other input and to builds with LF_TRIM16_RF3=0.
#pragma once
#include "af2_only.h"
#include <cstdio>
#include <type_traits>
#include <unistd.h>
#ifndef LF_TRIM16_RF3
#define LF_TRIM16_RF3 1
#endif
#ifndef LF_BUILD_NO_TRIM16
#define LF_BUILD_NO_TRIM16 0
#endif
// (OpenBind-0 on Hopper too: the same seven settings, scored on it alone)
#ifndef LF_TRIM16_OB0
#define LF_TRIM16_OB0 1
#endif
#ifndef LF_TRIM16_SM89
#define LF_TRIM16_SM89 1
#endif
#ifndef LF_TRIM16_SM89_LN
#define LF_TRIM16_SM89_LN 0
#endif

namespace trim16 {
#if LF_TRIM16_RF3
// Set for every input on its host thread. The separate launch units read
// this flag before capture. No device branch or kernel argument is needed.
inline thread_local bool rf3 = false;
#else
inline constexpr bool rf3 = false;
#endif

// A launch site's static attribute flag belongs inside the generic lambda
// so each kernel specialization initializes its own shared memory limit.
template <bool Eligible = true, class Launch>
inline void dispatch(Launch&& launch) {
#if LF_TRIM16_RF3
  if constexpr (Eligible) {
    if (rf3) {
#if LF_BUILD_NO_TRIM16
      fprintf(stderr, "cf-af3 was built without trim16 (rosettafold3/openbind0)\n");
      fflush(stderr);
      _exit(1);
#else
      launch(std::true_type{});
      return;
#endif
    }
  }
#endif
  launch(std::false_type{});
}
}  // namespace trim16

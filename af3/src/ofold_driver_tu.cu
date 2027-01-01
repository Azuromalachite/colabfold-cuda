// OFold driver and private kernels. As in af3.cu, the flash80 implementation lives in its own unit;
// pairfuse80 kernels compile in kshard8_tu.cu and lin80/moe kernels compile in kshard9_tu.cu.
#ifndef LF_OFOLD_SHARD
#define LF_OFOLD_SHARD 0
#endif
#if LF_OFOLD_SHARD == 0
#define LF_HOST_UNIT 2
#endif
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LF_COMMON_KERNEL_DECLS 1
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../cpp/featurise/run_flags.h"
#include "ofold_driver.h"
#include "common.cuh"
#include "confidence_output.cuh"
#include "sampler_options.h"
#include "sampler_shared.cuh"
#include "profile.cuh"
#if defined(LF_BUILD_NO_OFOLD)      // (build.sh --models= without ofold: this file keeps only the shared host functions it owns)
void ofo::configurePrecision(ProcessSettings&) {}
int ofo::ofoldMain(int, char**) { fprintf(stderr, "this cf-af3 was built without OFold (build.sh --models=)\n"); return 1; }
#else
#include "ofold.cuh"

#if LF_OFOLD_OWN(0)
void ofo::configurePrecision(ProcessSettings& s) {
  // Save the explicit --no-fp8 request before deriving OFold's effective precision.
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  ofo::mx8lt::userNoFp8() = s.noFp8;
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  ofo::dmx8::userNoFp8() = s.noFp8;
#endif
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  ofo::moe120::userNoFp8() = s.noFp8;
#endif
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  const bool keepSpatt = s.spatt && s.approx >= 2 && !s.f32;
#endif
#if LF_OFOLD_RUNTIME_FP8
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  if (s.approx && !keepSpatt) fprintf(stderr, "OFold ignores --approx and uses its own precision settings\n");
#else
  if (s.approx) fprintf(stderr, "OFold ignores --approx and uses its own precision settings\n");
#endif
  const bool explicitFp8 = s.fp8Asked && !s.noFp8 && !s.f32;
  s.fp8Asked = explicitFp8;
  s.noFp8 = !explicitFp8;
  s.hopper8 = false;
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  s.approx = keepSpatt ? 2 : 0;
  s.spatt = keepSpatt;
#else
  s.approx = 0;
#endif
#else
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  if (s.fp8Asked || (s.approx && !keepSpatt)) fprintf(stderr, "OFold ignores --fp8 and --approx and uses its own precision settings\n");
#else
  if (s.fp8Asked || s.approx) fprintf(stderr, "OFold ignores --fp8 and --approx and uses its own precision settings\n");
#endif
  s.noFp8 = true;
  s.fp8Asked = s.hopper8 = false;
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  s.approx = keepSpatt ? 2 : 0;
  s.spatt = keepSpatt;
#else
  s.approx = 0;
#endif
#endif
}
#endif
#endif      // LF_BUILD_NO_OFOLD

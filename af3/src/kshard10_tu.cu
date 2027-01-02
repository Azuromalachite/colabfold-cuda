// AF3's standalone Tensor Core and auxiliary diffusion kernels (LF_OWN_DIFF_TC; none reference LF_DT_OFF).
#define LF_KSHARD -1
#define LF_DIFF_OWNER 0
#define LF_DIFF_TC_OWNER 1
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "diffusion_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/10.inc"
#if LF_DIFF_I4_RHAD256
// Opt-in diffi4 variants absent from the generated stock kernel list.
template __global__ void diffi4::packWeightI4K<true>(const half*, uint8_t*, float*, int, int, int, float);
template __global__ void diffi4::packWeightI4K<false>(const half*, uint8_t*, float*, int, int, int, float);
template __global__ void diffi4::quantRowI4K<768>(const half*, uint8_t*, float*, int, float);
template __global__ void diffi4::quantRowI4K<1536>(const half*, uint8_t*, float*, int, float);
template __global__ void diffi4::diffI4K<128, 128, 4, 2, 3, true, 2>(
    const uint8_t*, const float*, const uint8_t*, const float*, half*, int, int, int, int, float, unsigned*);
template __global__ void diffi4::diffI4K<64, 128, 4, 2, 4, false, 2>(
    const uint8_t*, const float*, const uint8_t*, const float*, half*, int, int, int, int, float, unsigned*);
#endif
#endif

// AF3's diffusion and sampler kernels (LF_OWN_DIFF), including LF_DT_OFF, its writers, and rigidAlignK.
#define LF_KSHARD 7
#define LF_DIFF_OWNER 1
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "diffusion_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/7.inc"
#if LF_DIFF_I4_RHAD256
// Opt-in variants absent from the generated stock kernel list.
template __global__ void diffi4::packWeightI4K<true>(const half*, uint8_t*, float*, int, int, int, float);
template __global__ void diffi4::packWeightI4K<false>(const half*, uint8_t*, float*, int, int, int, float);
template __global__ void diffi4::quantRowI4K<768>(const half*, uint8_t*, float*, int, float);
template __global__ void diffi4::quantRowI4K<1536>(const half*, uint8_t*, float*, int, float);
template __global__ void diffi4::diffI4K<128, 128, 4, 2, 3, true, 2>(
    const uint8_t*, const float*, const uint8_t*, const float*, half*, int, int, int, int, float, unsigned*);
template __global__ void diffi4::diffI4K<64, 128, 4, 2, 4, false, 2>(
    const uint8_t*, const float*, const uint8_t*, const float*, half*, int, int, int, int, float, unsigned*);
template __global__ void gatedAddAdaLnSamples80I8K<true, false, false, false, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
template __global__ void gatedAddAdaLnSamples80I8K<false, false, false, false, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
#if LF_ACTBF_SM8X
template __global__ void gatedAddAdaLnSamples80I8K<true, false, false, true, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
template __global__ void gatedAddAdaLnSamples80I8K<false, false, false, true, true>(
    float*, __half const*, __half const*, int, __half const*, __half const*, int, signed char*, float*, int,
    __half const*, __half const*, signed char*, float*, __half const*, __half const*, __half*);
#endif
#endif
#if LF_ORBIT_DEC90
template __global__ void orbitEulerK<4>(
    float*, float const*, float const*, int const*, float const*, float const*, float const*,
    float4*, float const*, StepScalar const*, int*, int, size_t, size_t,
#if CUDART_VERSION >= 12040
    cudaGraphConditionalHandle
#else
    unsigned long long
#endif
);
#endif
#endif

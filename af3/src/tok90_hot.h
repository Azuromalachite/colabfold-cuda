// Each list expands as extern templates at the call sites and as definitions in one owning unit.
// Keep the VT8 forms separate so a long VT8 call loads neither the other hot forms nor
// the remaining VT8 forms. The tile tail of 17 through 32 uses <48, SHORT_LAST=true> in 5s3q.
#pragma once
// The last tile 16 or 48 keys wide (LF_TOK_TAIL2 0 alone)
#if LF_TOK_TAIL2
#define TOK90_HOT_TAIL_RUN2X2(X)
#define TOK90_HOT_TAIL_VT8(X)
#else
#define TOK90_HOT_TAIL_RUN2X2(X) \
  X(tk90::M32Params, tk90::KM32<true, 16, true>) \
  X(tk90::M32Params, tk90::KM32<true, 16, false>) \
  X(tk90::M32Params, tk90::KM32<true, 48, true>) \
  X(tk90::M32Params, tk90::KM32<true, 48, false>) \
  X(tk90::M32Params, tk90::KM32<false, 16, true>) \
  X(tk90::M32Params, tk90::KM32<false, 16, false>) \
  X(tk90::M32Params, tk90::KM32<false, 48, true>) \
  X(tk90::M32Params, tk90::KM32<false, 48, false>) \
  X(tk90::Params, tk90::K5s2q<true, 48, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 48, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, false, false, false>)
#define TOK90_HOT_TAIL_VT8(X) \
  X(tk90::VtParams, tk90::K6wgVt<true, 16, true>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 48, true>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 16, false>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 48, false>) \
  X(tk90::VtParams, tk90::K6wgVt<false, 16, false>) \
  X(tk90::VtParams, tk90::K6wgVt<false, 48, false>)
#endif
#define TOK90_HOT_R400(X) \
  X(tk90::R2TailParams, tk90::KR400<true>) \
  X(tk90::R2TailParams, tk90::KR400<false>)
#define TOK90_HOT_L112(X) \
  X(tk90::R2TailParams, tk90::KL112<true, true, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, false, false>)
// Both output modules reach these five pipelines. Only this unit owns the kernels.
#if LF_TOK_2X2_SHARED == 2 && LF_TOK_TAIL2
#define TOK90_HOT_SHARED2X2(X) \
  X(tk90::Params, tk90::K2x2<false, false, false, false>) \
  X(tk90::Params, tk90::K2x2<false, false, false, true>) \
  X(tk90::Params, tk90::K2x2<true, true, false, false>) \
  X(tk90::Params, tk90::K2x2<true, true, true, false>) \
  X(tk90::Params, tk90::K2x2<true, true, true, true>)
#else
#define TOK90_HOT_SHARED2X2(X)
#endif
#if LF_TOK_7WG_SHARED && LF_TOK_TAIL2
#define TOK90_HOT_7WG600(X) \
  X(tk90::Params, tk90::K7wg600<false, 0, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 0, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 0, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 0, false, false, false>)
#else
#define TOK90_HOT_7WG600(X) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 32, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, false, false, false>)
#endif
#define TOK90_HOT_RUN2X2(X) \
  TOK90_HOT_SHARED2X2(X) \
  X(tk90::M32Params, tk90::KM32<true, 32, true>) \
  X(tk90::M32Params, tk90::KM32<true, 32, false>) \
  X(tk90::M32Params, tk90::KM32<true, 64, true>) \
  X(tk90::M32Params, tk90::KM32<true, 64, false>) \
  X(tk90::M32Params, tk90::KM32<false, 32, true>) \
  X(tk90::M32Params, tk90::KM32<false, 32, false>) \
  X(tk90::M32Params, tk90::KM32<false, 64, true>) \
  X(tk90::M32Params, tk90::KM32<false, 64, false>) \
  X(tk90::Params, tk90::K5s2q<true, 64, true, true>) \
  X(tk90::Params, tk90::K5s2q<true, 64, true, false>) \
  X(tk90::Params, tk90::K5s2q<true, 32, false, false>) \
  X(tk90::Params, tk90::K5s2q<true, 64, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 64, true, true>) \
  X(tk90::Params, tk90::K5s2q<false, 64, true, false>) \
  X(tk90::Params, tk90::K5s2q<false, 32, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 64, false, false>) \
  X(tk90::Params, tk90::K5s3q<true, true, true, true>) \
  X(tk90::Params, tk90::K5s3q<true, true, true, false>) \
  X(tk90::Params, tk90::K5s3q<true, true, false, true>) \
  X(tk90::Params, tk90::K5s3q<true, true, false, false>) \
  X(tk90::Params, tk90::K5s3q<true, false, false, true>) \
  X(tk90::Params, tk90::K5s3q<true, false, false, false>) \
  X(tk90::Params, tk90::K5s3q<false, true, true, true>) \
  X(tk90::Params, tk90::K5s3q<false, true, true, false>) \
  X(tk90::Params, tk90::K5s3q<false, true, false, true>) \
  X(tk90::Params, tk90::K5s3q<false, true, false, false>) \
  X(tk90::Params, tk90::K5s3q<false, false, false, true>) \
  X(tk90::Params, tk90::K5s3q<false, false, false, false>) \
  TOK90_HOT_7WG600(X) \
  TOK90_HOT_TAIL_RUN2X2(X)
#define TOK90_HOT_VT8(X) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 16, true, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 48, true, true>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 48, true, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 64, true, false>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 32, true>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 64, true>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 16, false, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 48, false, true>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 48, false, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<true, 64, false, false>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 32, false>) \
  X(tk90::VtParams, tk90::K6wgVt<true, 64, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<false, 16, false, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<false, 48, false, true>) \
  X(tk90::VtParams, tk90::K5s3qVt<false, 48, false, false>) \
  X(tk90::VtParams, tk90::K5s3qVt<false, 64, false, false>) \
  X(tk90::VtParams, tk90::K6wgVt<false, 32, false>) \
  X(tk90::VtParams, tk90::K6wgVt<false, 64, false>) \
  TOK90_HOT_TAIL_VT8(X)
#define TOK90_HOT_EXTERN(P, ...) extern template void tokLaunchForm<__VA_ARGS__, P>(dim3, dim3, size_t, const P&, cudaStream_t, bool);
#define TOK90_HOT_DEFINE(P, ...) template void tokLaunchForm<__VA_ARGS__, P>(dim3, dim3, size_t, const P&, cudaStream_t, bool);

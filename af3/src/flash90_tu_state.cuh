// Shared host-side state and tiny device helpers for Hopper flash90 grid-attention TUs.
// Using inline thread_local in a named namespace ensures all flash90_d* TUs share one
// thread-local instance (zero private-variable ODR mismatches across weak header functions).
#pragma once
#define LF_FLASH90_TU 1
#include "af2_only.h"
#include "tu_common.cuh"

static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}

namespace fl90_tu {
inline thread_local cudaStream_t gStream = cudaStreamPerThread;
inline thread_local bool gPdl3 = true;
inline thread_local bool gApprox = false;
inline thread_local unsigned* gPvOvf = nullptr;
}  // namespace fl90_tu

#define STREAM fl90_tu::gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool pdlOn() { return fl90_tu::gPdl3; }
static inline bool approxOn() { return fl90_tu::gApprox; }
#if defined(LF_D16_PVOVF) && LF_D16_PVOVF
static inline unsigned* d16PvOvf() { return fl90_tu::gPvOvf; }
#endif
#if defined(LF_D32_PVOVF) && LF_D32_PVOVF
static inline unsigned* d32PvOvf() { return fl90_tu::gPvOvf; }
#endif
static inline int trunkPdlMask() { return fl90_tu::gPdl3 ? (1 << 3) : 0; }

namespace tc5a {
inline decltype(lf_tu::tmaEncoder()) encoder() { return lf_tu::tmaEncoder(); }
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

template <int BIT, class K, class... Args>
static inline void trunkPdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, fl90_tu::gStream, fl90_tu::gPdl3, std::forward<Args>(args)...);
}

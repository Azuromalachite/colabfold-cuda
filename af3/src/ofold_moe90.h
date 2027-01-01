// Standalone Hopper (sm_90a) WGMMA grouped MoE accelerator interface for OFold (Wave-12C).
// On by default: the same bytes as the Ampere kernels, which stay for the other cards. --define=LF_OFOLD_MOE90=0 leaves it out, and so does
// a build without an sm_90 image.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#if defined(LF_BUILD_NO_H90_ATTN)
#undef LF_OFOLD_MOE90
#define LF_OFOLD_MOE90 0
#endif
#ifndef LF_OFOLD_MOE90
#define LF_OFOLD_MOE90 1
#endif
#if LF_OFOLD_MOE90 != 0 && LF_OFOLD_MOE90 != 1
#error "LF_OFOLD_MOE90 must be 0 or 1"
#endif

// Default-OFF Hopper compact 16-bit YbS16 (int16 + per-64-col float scale) Down-projection extension.
#ifndef LF_OFOLD_MOE90_S16
#define LF_OFOLD_MOE90_S16 0
#endif
#if LF_OFOLD_MOE90_S16 != 0 && LF_OFOLD_MOE90_S16 != 1
#error "LF_OFOLD_MOE90_S16 must be 0 or 1"
#endif
#ifndef LF_OFOLD_MOE90_S16_ENV
#define LF_OFOLD_MOE90_S16_ENV 0
#endif
#if LF_OFOLD_MOE90_S16_ENV != 0 && LF_OFOLD_MOE90_S16_ENV != 1
#error "LF_OFOLD_MOE90_S16_ENV must be 0 or 1"
#endif

#if LF_OFOLD_MOE90
namespace ofo {
namespace moe90 {

// Probes sm_90a cubin availability and raises dynamic SMEM once per device (outside capture).
bool ready();

// Returns true iff Hopper sm_90a kernels are ready and runtime controls allow at least one of Up/Down.
bool active();
bool upEnabled();
bool downEnabled();

// Hopper-tuned monotonic BM selection for routed and shared experts.
int chooseBM(size_t np, int C, int Hd);
int chooseSharedBM(size_t np, int C, int Hd);

// Hopper WGMMA fused Up+Gate+SiLU grouped GEMM: Hb[slot, n] = half(silu(A @ W1_e^T) * (A @ W2_e^T)).
// Returns true if dispatched on Hopper WGMMA; false means caller must run sm_80 fallback.
bool tryGroupedUp(int bm, bool shared,
                  const half* A, const int* slotPos,
                  const half* W1, const half* W2, long long wStride,
                  int N, int C, const int* tileExpert, const int* nTiles,
                  size_t sharedP, unsigned tiles, half* Hb, cudaStream_t stream);

// Hopper WGMMA Down-projection grouped GEMM: out[slot, n] = float(Hb @ W3_e^T).
// Returns true if dispatched on Hopper WGMMA; false means caller must run sm_80 fallback.
bool tryGroupedDown(int bm, bool tileX,
                    const half* Hb, const int* slotPos,
                    const half* W3, long long wStride,
                    int N, int K, const int* tileExpert, const int* nTiles,
                    unsigned tiles, float* out, cudaStream_t stream);

#if LF_OFOLD_MOE90_S16
// Returns true iff Hopper sm_90a compact YbS16 Down kernels are ready and enabled.
bool s16Active();

// Preflight check before allocating compact YbS16 scratch buffers for an OFold MoE call.
bool canUseDownS16(size_t P, int C, int Hd, const void* w3Ptr);

// Hopper-tuned monotonic BM for compact YbS16 Down (always 64 or 128; 128 only when C % 128 == 0).
int chooseDownS16BM(size_t np, int C, int Hd);

// Hopper WGMMA Down-projection grouped GEMM writing compact int16_t YbS16 + per-64-col float yScale.
// Returns true if dispatched on Hopper WGMMA; false if preconditions are not satisfied.
bool tryGroupedDownS16(int bm, bool tileX,
                       const half* Hb, const int* slotPos,
                       const half* W3, long long wStride,
                       int N, int K, const int* tileExpert, const int* nTiles,
                       unsigned tiles, int16_t* outS16, float* yScale, cudaStream_t stream);
#endif

}  // namespace moe90
}  // namespace ofo
#endif

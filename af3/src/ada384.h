// The 384-channel pair block (OpenDDE) in 8 bits (Ada and opt-in SM12): ada384_{pair,trans,attn}_tu.cu, run by ada384.cuh
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "deadqk.h"
#ifndef LF_ADA384_REFINER
#define LF_ADA384_REFINER 0      // OpenDDE's refiner, whose pair the denoiser reads next: 0 all of it in 16-bit, 1 its last block, 2 none
#endif
#ifndef LF_ADA384
#define LF_ADA384 1      // 0: the pair's updates one by one (pairtrack.cuh)
#endif
#ifndef LF_ADA384_SM12
#define LF_ADA384_SM12 0
#endif
#if LF_ADA384_SM12 < 0 || LF_ADA384_SM12 > 1
#error "LF_ADA384_SM12 must be 0 or 1"
#endif
#if LF_ADA384_SM12 && defined(LF_AF3_MAIN_TU)
#include <mutex>
#include <string>
#endif
#if defined(LF_BUILD_NO_ADA384) && LF_BUILD_NO_ADA384
#include <cstdio>
#include <unistd.h>
#define LF_ADA384_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "Error: ada384::%s requires an sm_89 image (or sm_120 with LF_ADA384_SM12)\n", __func__); \
  std::fflush(stderr); \
  _exit(1); \
}
#define LF_ADA384_FALSE(...) inline __VA_ARGS__ { return false; }
#else
#define LF_ADA384_ACTION(...) __VA_ARGS__
#define LF_ADA384_FALSE(...) __VA_ARGS__
#endif
namespace ada384 {
#if LF_ADA384_SM12
inline bool checked(cudaError_t e) {
  if (e == cudaSuccess) return true;
  (void)cudaGetLastError();
  return false;
}

// Called under the readiness lock, before any pack or launch. Each unit has its own image.
struct KernelChecks {
  int cc, maxSmem;
  template <class K> bool probe(K k) const {
    cudaFuncAttributes a{};
    return checked(cudaFuncGetAttributes(&a, k)) && a.binaryVersion == cc && a.ptxVersion >= cc && a.maxThreadsPerBlock == 32;
  }
  template <class K> bool kernel(K k, int threads, int dyn = 0) const {
    cudaFuncAttributes a{};
    if (!checked(cudaFuncGetAttributes(&a, k)) || a.binaryVersion != cc || a.ptxVersion < cc ||
        a.numRegs <= 4 || a.maxThreadsPerBlock < threads ||
        dyn > maxSmem || a.sharedSizeBytes > (size_t)(maxSmem - dyn)) return false;
    if (dyn && (!checked(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn)) ||
                !checked(cudaFuncGetAttributes(&a, k)))) return false;
    return a.maxDynamicSharedSizeBytes >= dyn;
  }
};
LF_ADA384_FALSE(bool attnReady(const KernelChecks& check));
LF_ADA384_FALSE(bool pairReady(const KernelChecks& check));
LF_ADA384_FALSE(bool transReady(const KernelChecks& check));
#if defined(LF_AF3_MAIN_TU) && LF_ADA384 && !LF_PAIR_FP16
inline bool ready(int cc = 0);
inline bool captureReady(const std::string& pre, int n, bool pending);
struct PackRelease {
  int previous = -1;
  PackRelease();
  ~PackRelease();
};
#endif
#endif
using half = __half;
using F8 = __nv_fp8_e4m3;
constexpr int C = 384, HEADS = 12;
constexpr float XN = 2.f;      // a normalised row's scale in E4M3
struct Attn { F8 *Q, *K, *V, *G, *bias; int NK, NQ; };      // [row, head, n, 32], K and V to NK keys; bias [head, NQ, NK]
struct Heads { const float *sc, *of; const F8* W; const float* inv; float* out; };      // the single track's 16 pair logits; out null: none
struct Next { const float *mask, *sc, *of; const F8* W; float alpha; F8 *a, *b, *t2; };      // the next block's outgoing triangle; a null: none
LF_ADA384_ACTION(void triIn(const float* pair, const float* mask, const float* sc, const float* of, const F8* W, F8* a, F8* b, F8* t2, int n, int np, float alpha, unsigned* ovf, cudaStream_t s));
// (the product in E4M3, and what a stored 1 stands for in each tile of 64 x 64 pairs and channel: scale[tiles][tiles][C])
LF_ADA384_ACTION(void product(const F8* A, const F8* B, F8* out, float* scale, int np, unsigned* ovf, cudaStream_t s));
LF_ADA384_ACTION(void triOutIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* mask, const float* sc,
              const float* of, const F8* Win, F8* a, F8* b, F8* t2In, int n, int np, float alphaOut, float eps, float alphaIn, unsigned* ovf, cudaStream_t s));
LF_ADA384_ACTION(void triOutRowIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* sc, const float* of,
                 const F8* Wq, const F8* Wb, const float* bInv, const Attn& o, int n, int np, float alphaOut, float eps, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s));
LF_ADA384_ACTION(void attn(const Attn& a, F8* out, int n, unsigned* ovf, cudaStream_t s));
#if LF_DEAD_QK_HEADS
LF_ADA384_ACTION(void attnLive(const Attn& a, F8* out, int n, int liveHeads, unsigned* ovf, cudaStream_t s));
#endif
LF_ADA384_ACTION(void rowOutColIn(const F8* out, const F8* Wo, float* pair, const float* sc, const float* of, const F8* Wq, const F8* Wb, const float* bInv, const Attn& o,
                 int n, float alphaOut, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s));
LF_ADA384_ACTION(void colOutTrans(const F8* out, const F8* Wo, float alphaO, float* pair, const float* sc, const float* of, const F8* W1, const F8* W2, int n, int np, int I,
                 float a1, float a2, const Heads& h, const Next& x, unsigned* ovf, cudaStream_t s));
LF_ADA384_ACTION(void absMax(const half* W, size_t n, unsigned* top, cudaStream_t s));
LF_ADA384_ACTION(void packTN(const half* W, F8* out, int K, int N, float sc, cudaStream_t s));
LF_ADA384_ACTION(void packTriIn(const half* Wp, const half* Wg, const half* Wl, F8* out, float sc, cudaStream_t s));
LF_ADA384_ACTION(void packBias(const half* W, F8* out, float* inv, cudaStream_t s));
LF_ADA384_ACTION(void packW1(const half* W, F8* out, int I, float s, cudaStream_t st));
LF_ADA384_ACTION(void packW2(const half* W, F8* out, int I, float s, cudaStream_t st));
}  // namespace ada384

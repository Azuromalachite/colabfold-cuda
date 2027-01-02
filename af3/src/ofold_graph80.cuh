// OFold Full CUDA Graph V2 & Zero-Sync Runtime Pipeline (on by default; --define=LF_OFOLD_GRAPH_V2=0 leaves it out).
//
// Targets host launch overhead, inter-recycle/inter-sample synchronization bubbles,
// uncaptured trunk/confidence pairformer regions, and single-threaded host confidence reductions:
//   1. Runtime priming outside capture: probes optional OFold acceleration modules before any
//      stream capture begins so captured passes never diverge from eager passes.
//   2. Full Trunk Graph V2:
//      - Pre-staged zero-sync MsaPass upload (eliminates per-recycle D2H tokGroup copy, cudaMalloc,
//        sync H2D copies, cudaStreamSynchronize, and cudaFree between recycles).
//      - Dedicated maxS-sized MsaWork slab outside TempArena so variable mp.S never perturbs
//        TempArena offsets or invalidates captured graphs.
//      - Captures pair_recycle + templateEmbedder, all msaTrunk triangle_pair_update blocks,
//        and single_recycle + pairformerStack into strictly-keyed CUDA Graphs.
//   3. Full Diffusion Step Graph V2 (sampleOfoldV2):
//      - Pre-uploads per-step EDM scalars and fuses centroidAugmentNoise + sigma param update +
//        denoiseCore + step-index advance into a single CUDA Graph per noise regime (hi=1, hi=0).
//      - 1 cudaGraphLaunch per diffusion step with zero host-side per-step kernel launches.
//   4. Confidence Graph V2 + GPU Reductions + Overlapped Output:
//      - Deterministic fixed-tree GPU distogram -> contact probability reduction (eliminates
//        256 MB D2H + 64M host exp on T=1000; zero floating-point atomics).
//      - Captures confidence_pairformer_stack + deterministic GPU pLDDT/PAE/gterm/tmTerm
//        reductions into one CUDA Graph across samples, skips dead pde/resolved work when
//        !oracle, caches contactText once across samples, and overlaps sample I/O with the next
//        sample's GPU confidence pass.
//
// Rules enforced:
//   - 0 getenv(), 0 lfExit(1) (job-safe lfFailJob / fallback).
//   - Zero floating-point atomicAdd: every GPU reduction uses a deterministic fixed tree.
//   - Strict NaN/Inf propagation through GPU reductions and host pTM/ipTM aggregation.
//   - Automatically bypassed when !GRAPHS || STAGES || ::prof::on (e.g. --profile / --stages).
//   - Strict full-pointer + shape + weight-id + arenaEpoch + memGen graph cache keys with
//     ArenaCaptureMiss rollback, ARENA_RELEASE_HOOKS, FORGET_HOOKS, and exception-safe RAII guards.
#pragma once

#ifndef LF_OFOLD_GRAPH_V2
#define LF_OFOLD_GRAPH_V2 1
#endif

#if LF_OFOLD_GRAPH_V2

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <numeric>
#include <string>
#include <vector>

namespace ofo {
namespace graph80 {

// ---------------------------------------------------------------- 1. Runtime Priming & Safe Capture

inline void primeAllReady() {
  if (capturingNow()) return;
#if defined(LF_OFOLD_FLASH80) && LF_OFOLD_FLASH80
  (void)ofoldFlash80::ready();
#endif
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2
  (void)ofoldFlash80::readyV2();
#endif
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2 && \
    defined(LF_OFOLD_FLASH80_SPARSE) && LF_OFOLD_FLASH80_SPARSE
  (void)ofoldFlash80::readySparse();
#endif
#if defined(LF_OFOLD_MOE80_ANY) && LF_OFOLD_MOE80_ANY
  (void)moe80::ready80();
#endif
#if (defined(LF_OFOLD_LIN80) && LF_OFOLD_LIN80) || \
    (defined(LF_OFOLD_LIN80_I8) && LF_OFOLD_LIN80_I8) || \
    (defined(LF_OFOLD_LIN80_I8_V2) && LF_OFOLD_LIN80_I8_V2) || \
    (defined(LF_OFOLD_LIN80_I8_V3) && LF_OFOLD_LIN80_I8_V3) || \
    (defined(LF_OFOLD_TRIMULT80_I8) && LF_OFOLD_TRIMULT80_I8) || \
    (defined(LF_OFOLD_RUNTIME_FP8) && LF_OFOLD_RUNTIME_FP8)
  (void)lin80::ready80();
  (void)lin80::state().ensureLt();
#endif
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80 && \
    defined(LF_OFOLD_PAIRFUSE80_V3) && LF_OFOLD_PAIRFUSE80_V3
  (void)pairfuse80::ready80();
#endif
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
  (void)mx8lt::st().ready();
#endif
#if LF_OFOLD_FLASH90
  ofo::flash90::prime();
#endif
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  ofo::spatt::primeReady();
#endif
}

inline uint64_t arenaEpochNow() {
#if LF_OFOLD_GRAPH
  return tempArena().epoch;
#else
  return 0ull;
#endif
}

inline const void* weightIdentityPtr() {
  const Wp w = P_("pairformer_stack/blocks/pair_attention/hidden_norm/weight");
  return w.h ? (const void*)w.h : (const void*)w.f;
}

inline uint64_t weightIdentityTag() {
  const uintptr_t p = reinterpret_cast<uintptr_t>(weightIdentityPtr());
  const uint64_t nh = (uint64_t)HALF.size();
  uint64_t tag = ((uint64_t)p) ^ (nh * 0x9e3779b97f4a7c15ull);
#if LF_OFOLD_MOE_LP
  tag ^= ((uint64_t)OFOLD_LP_MODE * 0xbf58476d1ce4e5b9ull);
  tag ^= ((uint64_t)(OFOLD_COMPACT ? 1 : 0) * 0x94d049bb133111ebull);
  tag ^= ((uint64_t)(OFOLD_CARVEOUT ? 1 : 0) * 0x2545f4914f6cdd1dull);
  tag ^= ((uint64_t)(OFOLD_W6_ATTN ? 1 : 0) * 0x517cc1b727220a95ull);
  tag ^= ((uint64_t)(OFOLD_TRUNK_ONLY_I8 ? 1 : 0) * 0x9e3779b185ebca87ull);
#if LF_OFOLD_MOE80_W6
  const auto& reg = moe80::packedMoeRegistry();
  tag ^= reinterpret_cast<uintptr_t>(reg.slab) ^ (reg.generation * 0xd6e8feb86659fd93ull);
#endif
#endif
#if LF_OFOLD_RUNTIME_FP8
  tag ^= ((uint64_t)(useOfoldRuntimeI8() ? 1 : 0) * 0x3c6ef372fe94f82bull);
  tag ^= (OFOLD_I8_PACK_GEN * 0xa0761d6478bd642full);
#endif
#if LF_OFOLD_FLASH90
  tag ^= ((uint64_t)ofo::flash90::modeMask() * 0x7f4a7c159e3779b9ull);
#endif
#if LF_OFOLD_MOE_ZEROYBH
  tag ^= (((uint64_t)LF_OFOLD_MOE_ZEROYBH << 32) | (uint64_t)LF_OFOLD_MOE_ZEROYBH_MAXPAGE) * 0x6a09e667f3bcc909ull;
#endif
  return tag;
}

// Job-safe device allocation helper (zero lfExit(1)).
template <class T>
inline T* allocDevV2(size_t count, const char* what, bool optional = false) {
  if (count > SIZE_MAX / sizeof(T)) {
    lfFailJob(std::string("ofold graph80: allocation size overflow for ") + what);
  }
  const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
  void* p = nullptr;
  cudaError_t err = devMalloc(&p, bytes);
  if (optional && err != cudaSuccess && err != cudaErrorMemoryAllocation) CK(err);
  if (err != cudaSuccess) {
    cudaGetLastError();
#if LF_OFOLD_GRAPH
    tempArena().releaseIdle();
#endif
    trimPool();
    err = devMalloc(&p, bytes);
  }
  if (err != cudaSuccess) {
    cudaGetLastError();
    if (optional && err == cudaErrorMemoryAllocation) return nullptr;
    scratchReportOOM(what, bytes);
    lfFailJob(std::string("ofold graph80: out of device memory for ") + what);
  }
  return static_cast<T*>(p);
}

inline void freeDevV2(void*& p, bool quiet = false) {
  if (!p) return;
  cudaError_t err = lfFree(p);
  p = nullptr;
  if (quiet) {
    if (err != cudaSuccess) cudaGetLastError();
  } else {
    CK(err);
  }
}

// Captures `fn()` into an instantiated cudaGraphExec_t on STREAM.
// Handles ArenaCaptureMiss cleanly with TempArena rollback, never leaves STREAM stuck in
// capture mode on exception, and returns nullptr on capture error for clean eager fallback.
template <class Fn>
inline cudaGraphExec_t tryCaptureGraphV2(Fn&& fn) {
#if !LF_OFOLD_GRAPH
  (void)fn;
  return nullptr;
#else
  if (capturingNow()) return nullptr;
  // t.emb and later d.atomCond remain live across replays. Each captured
  // body borrows those arrays and releases only its own scratch on STREAM.
  const size_t liveMark = tempArena().live.size();
  cudaGraph_t g = nullptr;
  cudaError_t err = cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  bool captureAborted = false;
  try {
    fn();
  } catch (const ArenaCaptureMiss&) {
    captureAborted = true;
  } catch (...) {
    cudaGraph_t bad = nullptr;
    (void)cudaStreamEndCapture(STREAM, &bad);
    if (bad) (void)cudaGraphDestroy(bad);
    cudaGetLastError();
    tempArena().rollbackLive(liveMark);
    throw;
  }
  err = cudaStreamEndCapture(STREAM, &g);
  if (captureAborted || err != cudaSuccess || !g || tempArena().live.size() != liveMark) {
    cudaGetLastError();
    if (g) (void)cudaGraphDestroy(g);
    tempArena().rollbackLive(liveMark);
    return nullptr;
  }
  cudaGraphExec_t exec = nullptr;
  err = cudaGraphInstantiate(&exec, g, 0);
  (void)cudaGraphDestroy(g);
  if (err != cudaSuccess || !exec) {
    cudaGetLastError();
    return nullptr;
  }
  return exec;
#endif
}

// Batch-free pointers from FOLD_OWNED with at most ONE stream sync instead of N syncs.
inline void freeOwnedBatch(std::initializer_list<void*> ptrs) {
  bool any = false;
  for (void* p : ptrs) {
    if (!p) continue;
    for (void* q : FOLD_OWNED) {
      if (q == p) { any = true; break; }
    }
    if (any) break;
  }
  if (!any) return;
  CK(cudaStreamSynchronize(STREAM));
  for (void* p : ptrs) {
    if (!p) continue;
    for (auto it = FOLD_OWNED.begin(); it != FOLD_OWNED.end(); ++it) {
      if (*it == p) {
        FOLD_OWNED.erase(it);
        CK(lfFree(p));
        break;
      }
    }
  }
}

// ---------------------------------------------------------------- 2. Device Kernels (0 B spills, sm_75+)

struct StepEntry {
  float injected;
  float pendingCoef;
  float cin;
  float cskip;
  float cout;
  float cnoise;
  uint32_t step1;
  uint32_t _pad;
};

#if LF_OFOLD_GRAPH
// Bit-exact device-indexed counterpart of sampler.cuh::centroidAugmentNoiseK + SigmaParams update.
// Reads step index from *dStepIdx so the entire diffusion step (augment + denoiseCore + advance)
// lives inside ONE captured CUDA Graph with zero host-side per-step kernel launches.
template <bool HAS_PENDING>
__global__ void __launch_bounds__(1024) ofoldStepAugmentK(
    float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
    float* __restrict__ c, const float* __restrict__ rotAll, const uint64_t* __restrict__ seeds,
    const float* __restrict__ denoised, const StepEntry* __restrict__ stepTab,
    const int* __restrict__ dStepIdx, SigmaParams* __restrict__ dParams,
    int ns, size_t atoms) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float s[4][32];
  __shared__ float ck[3];
  const int idx = *dStepIdx;
  const StepEntry e = stepTab[idx];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    dParams->cin = e.cin;
    dParams->cskip = e.cskip;
    dParams->cout = e.cout;
    dParams->cnoise = e.cnoise;
  }
  const size_t k = (size_t)blockIdx.x;
  float* xs = x + k * atoms * 3;
  float* nsPtr = noisy + k * atoms * 3;
  if constexpr (HAS_PENDING) {
    const float* ds = denoised + k * atoms * 3;
    const float scale = e.pendingCoef;
    for (size_t i = threadIdx.x; i < atoms * 3; i += blockDim.x) {
      xs[i] = nsPtr[i] + scale * (nsPtr[i] - ds[i]);
    }
    __syncthreads();
  }
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    if (__ldg(mask + i)) {
      a0 += xs[i * 3];
      a1 += xs[i * 3 + 1];
      a2 += xs[i * 3 + 2];
      a3 += 1.f;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    a2 += __shfl_xor_sync(0xffffffffu, a2, o);
    a3 += __shfl_xor_sync(0xffffffffu, a3, o);
  }
  if (lane == 0) {
    s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3;
  }
  __syncthreads();
  if (warp == 0) {
    const int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(0xffffffffu, v0, o);
      v1 += __shfl_xor_sync(0xffffffffu, v1, o);
      v2 += __shfl_xor_sync(0xffffffffu, v2, o);
      v3 += __shfl_xor_sync(0xffffffffu, v3, o);
    }
    if (lane < 3) {
      const float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
      ck[lane] = cv;
    }
  }
  __syncthreads();
  const float* r = rotAll + ((size_t)idx * (size_t)ns + k) * 12;
  const float r0 = __ldg(r),     r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  const float c0 = ck[0], c1 = ck[1], c2 = ck[2];
  const uint64_t seed = __ldg(seeds + k);
  const uint32_t step = e.step1;
  const float injected = e.injected;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    const bool live = __ldg(mask + i) != 0.f;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      const float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    nsPtr[i * 3]     = v0 + injected * gaussian(seed, step, i * 3);
    nsPtr[i * 3 + 1] = v1 + injected * gaussian(seed, step, i * 3 + 1);
    nsPtr[i * 3 + 2] = v2 + injected * gaussian(seed, step, i * 3 + 2);
  }
}
#else
;
#endif

__global__ void ofoldStepAdvanceK(int* __restrict__ dStepIdx) 
#if LF_OFOLD_OWN(0)
{
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    ++(*dStepIdx);
  }
}
#else
;
#endif
#endif

// Deterministic fixed-tree warp reduction helpers (sm_75+ portable, zero atomics).
__device__ __forceinline__ double warpSumF64(double v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warpSumF32(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warpMaxF32(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Keep the same lane-strided maximum and double sums. Round each logit sum
// to float before the expf, as the separate transpose and add did.
__device__ __forceinline__ float distContactWarp(const float* ij, const float* ji, int B) {
  const int lane = threadIdx.x & 31;
  double tot = 0.0, c = 0.0;
  if (B == 64) {
    constexpr double step = (21.6875 - 2.3125) / 64.0;
    const float a = __fadd_rn(ji[lane], ij[lane]);
    const float b = __fadd_rn(ji[lane + 32], ij[lane + 32]);
    const float mx = warpMaxF32(fmaxf(fmaxf(-INFINITY, a), b));
    const double e = (double)expf(a - mx);
    tot = e + (double)expf(b - mx);
    // All bins in the second half are above the cutoff.
    if (2.3125 + step * ((double)lane + 0.5) < 8.0) c = e;
  } else {
    const double step = (21.6875 - 2.3125) / (double)B;
    float mx = -INFINITY;
    for (int b = lane; b < B; b += 32) mx = fmaxf(mx, __fadd_rn(ji[b], ij[b]));
    mx = warpMaxF32(mx);
    for (int b = lane; b < B; b += 32) {
      const double e = (double)expf(__fadd_rn(ji[b], ij[b]) - mx);
      tot += e;
      if (2.3125 + step * ((double)b + 0.5) < 8.0) c += e;
    }
  }
  tot = warpSumF64(tot);
  c = warpSumF64(c);
  return (float)(c / tot);
}

// Each unordered pair has one forward offset d <= T/2. For an even T,
// exactly opposite rows tie, so only the smaller row owns that offset.
__global__ void __launch_bounds__(256) distContactWarpK(
    const float* __restrict__ distLogits, const float* __restrict__ pairMask,
    float* __restrict__ contactOut, unsigned T, int B) 
#if LF_OFOLD_OWN(0)
{
  const unsigned d = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (d > T / 2) return;
  for (unsigned i = blockIdx.y; i < T; i += gridDim.y) {
    if (2 * d == T && i >= T / 2) continue;
    const unsigned j = i + d < T ? i + d : i + d - T;
    const size_t q = (size_t)i * T + j, qt = (size_t)j * T + i;
    const bool live = pairMask[q] != 0.f, liveT = pairMask[qt] != 0.f;
    float v = 0.f;
    if (live || liveT) v = distContactWarp(distLogits + q * B, distLogits + qt * B, B);
    if ((threadIdx.x & 31) == 0) {
      contactOut[q] = live ? v : 0.f;
      if (d != 0) contactOut[qt] = liveT ? v : 0.f;
    }
  }
}
#else
;
#endif

// GPU pLDDT expectation over [0, 100]: 1 warp per atom.
// Matches ofold.cuh::plddtOf; propagates NaN/+Inf/all-(-Inf) cleanly.
__global__ void __launch_bounds__(256) plddtReduceWarpK(
    const float* __restrict__ logits, float* __restrict__ plddtOut, int A, int bins) 
#if LF_OFOLD_OWN(0)
{
  const int a = (int)(((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5);
  if (a >= A) return;
  const int lane = threadIdx.x & 31;
  const float* l = logits + (size_t)a * (size_t)bins;
  float mx = -INFINITY;
  for (int b = lane; b < bins; b += 32) mx = fmaxf(mx, l[b]);
  mx = warpMaxF32(mx);
  const double scale = 100.0 / (double)bins;
  double s = 0.0, e = 0.0;
  for (int b = lane; b < bins; b += 32) {
    const double p = (double)expf(l[b] - mx);
    s += p;
    e += p * ((double)b + 0.5) * scale;
  }
  s = warpSumF64(s);
  e = warpSumF64(e);
  if (lane == 0) plddtOut[a] = (float)(e / s);
}
#else
;
#endif

// Fused GPU PAE + global TM term + per-chain-pair interface TM term: 1 warp per (i, j) pair.
// Replaces BOTH host loops (ofold.cuh::ofoldScores AND ptm::interfaceTerm) in one HBM read pass.
__global__ void __launch_bounds__(256) paeGtermTmReduceWarpK(
    const float* __restrict__ paeLogits, const float* __restrict__ tokMask,
    const int* __restrict__ chainOf, const float* __restrict__ tmTab,
    const float* __restrict__ centres, const double* __restrict__ gWeight,
    float* __restrict__ paeOut, double* __restrict__ gtermOut, float* __restrict__ tmTermOut,
    int T, int B, int nc, size_t first, size_t count) 
#if LF_OFOLD_OWN(0)
{
  const size_t q = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;
  if (q >= count) return;
  const int lane = threadIdx.x & 31;
  const size_t pair = first + q;
  const int i = (int)(pair / (size_t)T);
  const int j = (int)(pair - (size_t)i * (size_t)T);
  const bool tokOk = (tokMask[i] != 0.f) && (tokMask[j] != 0.f);
  const int ca = chainOf[i];
  const int cb = chainOf[j];
  const bool chainOk = (ca >= 0) && (cb >= 0);
  if (!tokOk && !chainOk) {
    if (lane == 0) {
      paeOut[q] = 0.f;
      gtermOut[q] = 0.0;
      tmTermOut[q] = 0.f;
    }
    return;
  }
  const float* l = paeLogits + pair * (size_t)B;
  float mx = -INFINITY;
  for (int b = lane; b < B; b += 32) mx = fmaxf(mx, l[b]);
  mx = warpMaxF32(mx);
  double totD = 0.0, eD = 0.0, tmD = 0.0;
  float totF = 0.f, wF = 0.f;
  const float* tab = chainOk ? (tmTab + ((size_t)ca * (size_t)nc + (size_t)cb) * (size_t)B) : nullptr;
  for (int b = lane; b < B; b += 32) {
    const float pf = expf(l[b] - mx);
    if (tokOk) {
      const double pd = (double)pf;
      totD += pd;
      eD += pd * (double)centres[b];
      tmD += pd * gWeight[b];
    }
    if (chainOk) {
      totF += pf;
      wF += pf * tab[b];
    }
  }
  if (tokOk) {
    totD = warpSumF64(totD);
    eD = warpSumF64(eD);
    tmD = warpSumF64(tmD);
  }
  if (chainOk) {
    totF = warpSumF32(totF);
    wF = warpSumF32(wF);
  }
  if (lane == 0) {
    paeOut[q] = tokOk ? (float)(eD / totD) : 0.f;
    gtermOut[q] = tokOk ? (tmD / totD) : 0.0;
    tmTermOut[q] = chainOk ? (wF / totF) : 0.f;
  }
}
#else
;
#endif

// ---------------------------------------------------------------- 3. Graph V2 Cache State & Lifecycle

struct TrunkV2Key {
  int T = 0, A = 0, Cs = 0, Cz = 0, NT = 0;
  bool z16 = false, exact = false;
#if LF_OFOLD_FLASH90
  bool allTokLive = false;
#endif
  const void* s = nullptr;
  const void* sInit = nullptr;
  const void* z = nullptr;
  const void* zInit = nullptr;
  const void* bonds = nullptr;
  const void* buckets = nullptr;
  const void* pairMask = nullptr;
  const void* mask2T = nullptr;
  const void* pairGroup = nullptr;
  const void* tokGroup = nullptr;
  const void* tokMask = nullptr;
  const void* tDist = nullptr;
  const void* tPb = nullptr;
  const void* tUv = nullptr;
  const void* tFr = nullptr;
  const void* tRt = nullptr;
  const void* sameChainMask = nullptr;
  uint64_t weightTag = 0, arenaEpoch = 0, memGen = 0;
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  ofo::spatt::GraphKeyFields spattKey{};
#endif
  bool operator==(const TrunkV2Key& o) const {
    return T == o.T && A == o.A && Cs == o.Cs && Cz == o.Cz && NT == o.NT &&
           z16 == o.z16 && exact == o.exact &&
#if LF_OFOLD_FLASH90
           allTokLive == o.allTokLive &&
#endif
           s == o.s && sInit == o.sInit && z == o.z && zInit == o.zInit &&
           bonds == o.bonds && buckets == o.buckets &&
           pairMask == o.pairMask && mask2T == o.mask2T && pairGroup == o.pairGroup &&
           tokGroup == o.tokGroup && tokMask == o.tokMask &&
           tDist == o.tDist && tPb == o.tPb && tUv == o.tUv && tFr == o.tFr &&
           tRt == o.tRt && sameChainMask == o.sameChainMask &&
           weightTag == o.weightTag && arenaEpoch == o.arenaEpoch && memGen == o.memGen
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
           && spattKey == o.spattKey
#endif
           ;
  }
};

struct DenoiseV2Key {
  int T = 0, A = 0, AP = 0, NW = 0, NS = 0;
  int Cs = 0, Cz = 0, Ca = 0, Ct = 0, Hatom = 0, Htok = 0, nTok = 0;
  bool exact = false;
#if LF_OFOLD_FLASH90
  bool allTokLive = false;
#endif
  const void* dX = nullptr;
  const void* dNoisy = nullptr;
  const void* dMask = nullptr;
  const void* dC = nullptr;
  const void* dRot = nullptr;
  const void* dSeeds = nullptr;
  const void* dDen = nullptr;
  const void* dStepTab = nullptr;
  const void* dStepIdx = nullptr;
  const void* dParams = nullptr;
  const void* atomMask = nullptr;
  const void* tokStart = nullptr;
  const void* tokList = nullptr;
  const void* atomTok = nullptr;
  const void* keyValid = nullptr;
  const void* single = nullptr;
  const void* atomCond = nullptr;
  const void* encBias = nullptr;
  const void* decBias = nullptr;
  const void* tokBias = nullptr;
  const void* tokBiasH = nullptr;
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2
  const void* encBiasH = nullptr;
  const void* decBiasH = nullptr;
  int tokBiasStride = 0;
#endif
  const void* groupsNS = nullptr;
  const void* validNS = nullptr;
  const void* tokGroupsNS = nullptr;
  const void* tokValidNS = nullptr;
  const void* kGatherNS = nullptr;
  uint64_t weightTag = 0, arenaEpoch = 0, memGen = 0;
  bool operator==(const DenoiseV2Key& o) const {
    return T == o.T && A == o.A && AP == o.AP && NW == o.NW && NS == o.NS &&
           Cs == o.Cs && Cz == o.Cz && Ca == o.Ca && Ct == o.Ct &&
           Hatom == o.Hatom && Htok == o.Htok && nTok == o.nTok && exact == o.exact &&
#if LF_OFOLD_FLASH90
           allTokLive == o.allTokLive &&
#endif
           dX == o.dX && dNoisy == o.dNoisy && dMask == o.dMask && dC == o.dC &&
           dRot == o.dRot && dSeeds == o.dSeeds && dDen == o.dDen &&
           dStepTab == o.dStepTab && dStepIdx == o.dStepIdx && dParams == o.dParams &&
           atomMask == o.atomMask && tokStart == o.tokStart && tokList == o.tokList &&
           atomTok == o.atomTok && keyValid == o.keyValid &&
           single == o.single && atomCond == o.atomCond &&
           encBias == o.encBias && decBias == o.decBias &&
           tokBias == o.tokBias && tokBiasH == o.tokBiasH &&
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2
           encBiasH == o.encBiasH && decBiasH == o.decBiasH && tokBiasStride == o.tokBiasStride &&
#endif
           groupsNS == o.groupsNS && validNS == o.validNS &&
           tokGroupsNS == o.tokGroupsNS && tokValidNS == o.tokValidNS && kGatherNS == o.kGatherNS &&
           weightTag == o.weightTag && arenaEpoch == o.arenaEpoch && memGen == o.memGen;
  }
};

struct ConfV2Key {
  int T = 0, A = 0, AP = 0, Cs = 0, Cz = 0, Ce = 0, Bp = 0, Bpae = 0, nc = 0;
  bool z16 = false, exact = false;
#if LF_OFOLD_FLASH90
  bool allTokLive = false;
#endif
  const void* s = nullptr;
  const void* z = nullptr;
  const void* emb = nullptr;
  const void* coords = nullptr;
  const void* repAtom = nullptr;
  const void* atomTok = nullptr;
  const void* atomSlot = nullptr;
  const void* pairMask = nullptr;
  const void* mask2T = nullptr;
  const void* pairGroup = nullptr;
  const void* tokGroup = nullptr;
  const void* tokMask = nullptr;
  const void* chainOf = nullptr;
  const void* tmTab = nullptr;
  const void* centres = nullptr;
  const void* gWeight = nullptr;
  const void* plddtOut = nullptr;
  const void* paeOut = nullptr;
  const void* gtermOut = nullptr;
  const void* tmTermOut = nullptr;
  uint64_t weightTag = 0, arenaEpoch = 0, memGen = 0;
  bool operator==(const ConfV2Key& o) const {
    return T == o.T && A == o.A && AP == o.AP && Cs == o.Cs && Cz == o.Cz && Ce == o.Ce &&
           Bp == o.Bp && Bpae == o.Bpae && nc == o.nc && z16 == o.z16 && exact == o.exact &&
#if LF_OFOLD_FLASH90
           allTokLive == o.allTokLive &&
#endif
           s == o.s && z == o.z && emb == o.emb && coords == o.coords &&
           repAtom == o.repAtom && atomTok == o.atomTok && atomSlot == o.atomSlot &&
           pairMask == o.pairMask && mask2T == o.mask2T && pairGroup == o.pairGroup &&
           tokGroup == o.tokGroup && tokMask == o.tokMask &&
           chainOf == o.chainOf && tmTab == o.tmTab && centres == o.centres && gWeight == o.gWeight &&
           plddtOut == o.plddtOut && paeOut == o.paeOut && gtermOut == o.gtermOut && tmTermOut == o.tmTermOut &&
           weightTag == o.weightTag && arenaEpoch == o.arenaEpoch && memGen == o.memGen;
  }
};

struct GraphV2State {
  static constexpr int MAX_MSA_PAIR = 8;

  // Trunk graphs
  TrunkV2Key trunkKey{};
  bool trunkWarmed = false;
  bool pairRecTemplRefused = false;
  bool msaPairRefused[MAX_MSA_PAIR] = {};
  bool trunkPfRefused = false;
  cudaGraphExec_t pairRecTemplExec = nullptr;
  cudaGraphExec_t msaPairExec[MAX_MSA_PAIR] = {};
  cudaGraphExec_t trunkPfExec = nullptr;

  // Diffusion step graphs
  DenoiseV2Key diffKey{};
  bool diffWarmed[2] = {false, false};
  bool diffRefused[2] = {false, false};
  cudaGraphExec_t diffExec[2] = {nullptr, nullptr};
#if LF_OFOLD_GRAPH
  SigmaParams* dParams = nullptr;
#endif
  StepEntry* dStepTab = nullptr;
  size_t stepTabCap = 0;
  int* dStepIdx = nullptr;

  // Confidence graph
  ConfV2Key confKey{};
  bool confWarmed = false;
  bool confRefused = false;
  cudaGraphExec_t confExec = nullptr;

  bool hooked = false;

  static void destroyExec(cudaGraphExec_t& e, bool quiet) {
    if (!e) return;
    cudaError_t err = cudaGraphExecDestroy(e);
    e = nullptr;
    if (quiet) {
      if (err != cudaSuccess) cudaGetLastError();
    } else {
      CK(err);
    }
  }

  void destroyTrunkGraphs(bool quiet = false) {
    destroyExec(pairRecTemplExec, quiet);
    for (int i = 0; i < MAX_MSA_PAIR; ++i) {
      destroyExec(msaPairExec[i], quiet);
      msaPairRefused[i] = false;
    }
    destroyExec(trunkPfExec, quiet);
    trunkWarmed = false;
    pairRecTemplRefused = false;
    trunkPfRefused = false;
    trunkKey = TrunkV2Key{};
  }

  void destroyDiffGraphs(bool quiet = false) {
    for (int i = 0; i < 2; ++i) {
      destroyExec(diffExec[i], quiet);
      diffWarmed[i] = false;
      diffRefused[i] = false;
    }
    diffKey = DenoiseV2Key{};
  }

  void destroyConfGraphs(bool quiet = false) {
    destroyExec(confExec, quiet);
    confWarmed = false;
    confRefused = false;
    confKey = ConfV2Key{};
  }

  void destroyAllGraphs(bool quiet = false) {
    destroyTrunkGraphs(quiet);
    destroyDiffGraphs(quiet);
    destroyConfGraphs(quiet);
  }

  void destroyAllResources(bool quiet = false) {
    if (!capturingNow() && (dStepTab || dStepIdx
#if LF_OFOLD_GRAPH
        || dParams
#endif
        )) {
      cudaError_t err = cudaStreamSynchronize(STREAM);
      if (quiet) { if (err != cudaSuccess) cudaGetLastError(); } else CK(err);
    }
    destroyAllGraphs(quiet);
#if LF_OFOLD_GRAPH
    if (dParams) { void* p = dParams; freeDevV2(p, quiet); dParams = nullptr; }
#endif
    if (dStepTab) { void* p = dStepTab; freeDevV2(p, quiet); dStepTab = nullptr; stepTabCap = 0; }
    if (dStepIdx) { void* p = dStepIdx; freeDevV2(p, quiet); dStepIdx = nullptr; }
  }
};

inline GraphV2State& state() {
  static LF_TLS GraphV2State st;
  if (!st.hooked) {
    st.hooked = true;
#if LF_OFOLD_GRAPH
    ARENA_RELEASE_HOOKS.push_back([] { state().destroyAllGraphs(); });
#endif
    FORGET_HOOKS.push_back([] { state().destroyAllResources(); });
#if LF_OFOLD_RUNTIME_FP8
    registerOfoldI8ClearHook([] { state().destroyAllGraphs(); });
#endif
  }
  return st;
}

struct FoldGuardV2 {
  ~FoldGuardV2() {
    state().destroyAllGraphs(std::uncaught_exceptions() > 0);
  }
};

// ---------------------------------------------------------------- 4. Zero-Sync MSA Pre-Staging & Dedicated MsaWork

// Pre-stage all passes when they fit, otherwise use two slots or one on a tight device.
// This eliminates the per-recycle D2H tokGroup copy, cudaMalloc,
// synchronous H2D copies, cudaStreamSynchronize, and cudaFree between trunk passes.
struct MsaStagingV2 {
  static constexpr size_t PRELOAD_CAP_BYTES = (size_t)256 << 20;

  int T = 0;
  int maxS = 0;
  bool preloadedAll = false;
  void* devSlab = nullptr;
  std::vector<MsaPass> passes;
  // Host backing kept alive until end of recycle loop so async H2D never reads freed host memory.
  std::vector<int> hTok, hDel, hGrp;
  std::vector<float> hVal;
  // Ring fallback state when total > PRELOAD_CAP_BYTES.
  std::vector<int> modHost;
  std::vector<float> tokMaskHost;
  std::vector<int> ringTok[2], ringDel[2], ringGrp[2];
  std::vector<float> ringVal[2];
  MsaPass ringPass[2] = {};
  cudaEvent_t ringDone[2] = {nullptr, nullptr};
  size_t ringSlots = 1;

  static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  template <class HostT>
  void init(const Ctx& c, const HostT& h, const std::vector<std::vector<int>>& rows) {
    T = c.T;
    maxS = 0;
    size_t sumS = 0;
    for (const auto& r : rows) {
      maxS = std::max(maxS, (int)r.size());
      sumS += r.size();
    }
    if (rows.empty() || T <= 0 || maxS <= 0) return;

    // Derive token modality directly on host (identical to buildCtx; zero D2H copy of c.tokGroup).
    modHost.resize(T);
    tokMaskHost.resize(T);
    for (int t = 0; t < T; ++t) {
      const float* f = &h.tokFeat[(size_t)t * h.FT];
      int best = 0;
      for (int k = 1; k < NTOK; ++k) if (f[k] > f[best]) best = k;
      const int cat = CLASS_MONOMER[best];
      modHost[t] = cat == 1 ? 0 : cat == 3 ? 1 : cat == 2 ? 2 : 3;
      tokMaskHost[t] = h.tokMask[t] ? 1.f : 0.f;
    }

    const size_t totalElems = sumS * (size_t)T;
    const size_t bTok = align256(totalElems * sizeof(int));
    const size_t bDel = align256(totalElems * sizeof(int));
    const size_t bGrp = align256(totalElems * sizeof(int));
    const size_t bVal = align256(totalElems * sizeof(float));
    const size_t totalBytes = bTok + bDel + bGrp + bVal;

    const size_t sb = align256((size_t)maxS * (size_t)T * sizeof(int));
    const size_t slotBytes = sb * 4;
    if (totalBytes <= PRELOAD_CAP_BYTES)
      devSlab = allocDevV2<uint8_t>(totalBytes, "ofold msa staging", totalBytes > slotBytes);
    if (devSlab) {
      preloadedAll = true;
      hTok.resize(totalElems);
      hDel.resize(totalElems);
      hGrp.resize(totalElems);
      hVal.resize(totalElems);
      passes.resize(rows.size());
      uint8_t* base = static_cast<uint8_t*>(devSlab);
      int* dTok = reinterpret_cast<int*>(base);
      int* dDel = reinterpret_cast<int*>(base + bTok);
      int* dGrp = reinterpret_cast<int*>(base + bTok + bDel);
      float* dVal = reinterpret_cast<float*>(base + bTok + bDel + bGrp);
      size_t off = 0;
      for (size_t p = 0; p < rows.size(); ++p) {
        const int S = (int)rows[p].size();
        passes[p].S = S;
        passes[p].tok = dTok + off;
        passes[p].del = dDel + off;
        passes[p].groups = dGrp + off;
        passes[p].valid = dVal + off;
        for (int s = 0; s < S; ++s) {
          const int srcRow = rows[p][s];
          const size_t srcBase = (size_t)srcRow * (size_t)T;
          const size_t dstBase = off + (size_t)s * (size_t)T;
          std::memcpy(hTok.data() + dstBase, h.msaTok.data() + srcBase, (size_t)T * sizeof(int));
          std::memcpy(hDel.data() + dstBase, h.msaDel.data() + srcBase, (size_t)T * sizeof(int));
          std::memcpy(hGrp.data() + dstBase, modHost.data(), (size_t)T * sizeof(int));
          std::memcpy(hVal.data() + dstBase, tokMaskHost.data(), (size_t)T * sizeof(float));
        }
        off += (size_t)S * (size_t)T;
      }
      CK(cudaMemcpyAsync(dTok, hTok.data(), totalElems * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dDel, hDel.data(), totalElems * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dGrp, hGrp.data(), totalElems * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dVal, hVal.data(), totalElems * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    } else {
      preloadedAll = false;
      if (rows.size() > 1 && (totalBytes > PRELOAD_CAP_BYTES || totalBytes > slotBytes * 2))
        devSlab = allocDevV2<uint8_t>(slotBytes * 2, "ofold msa ring", true);
      ringSlots = devSlab ? 2u : 1u;
      if (!devSlab) devSlab = allocDevV2<uint8_t>(slotBytes, "ofold msa slot");
      uint8_t* base = static_cast<uint8_t*>(devSlab);
      for (size_t k = 0; k < ringSlots; ++k) {
        uint8_t* sbBase = base + (size_t)k * slotBytes;
        ringPass[k].tok = reinterpret_cast<int*>(sbBase);
        ringPass[k].del = reinterpret_cast<int*>(sbBase + sb);
        ringPass[k].groups = reinterpret_cast<int*>(sbBase + sb * 2);
        ringPass[k].valid = reinterpret_cast<float*>(sbBase + sb * 3);
        CK(cudaEventCreateWithFlags(&ringDone[k], cudaEventDisableTiming));
      }
    }
  }

  template <class HostT>
  MsaPass preparePass(size_t p, const HostT& h, const std::vector<int>& passRows) {
    if (preloadedAll) return passes[p];
    const size_t slot = p % ringSlots;
    if (p >= ringSlots) CK(cudaEventSynchronize(ringDone[slot]));
    const int S = (int)passRows.size();
    const size_t n = (size_t)S * (size_t)T;
    ringTok[slot].resize(n);
    ringDel[slot].resize(n);
    ringGrp[slot].resize(n);
    ringVal[slot].resize(n);
    for (int s = 0; s < S; ++s) {
      const size_t srcBase = (size_t)passRows[s] * (size_t)T;
      const size_t dstBase = (size_t)s * (size_t)T;
      std::memcpy(ringTok[slot].data() + dstBase, h.msaTok.data() + srcBase, (size_t)T * sizeof(int));
      std::memcpy(ringDel[slot].data() + dstBase, h.msaDel.data() + srcBase, (size_t)T * sizeof(int));
      std::memcpy(ringGrp[slot].data() + dstBase, modHost.data(), (size_t)T * sizeof(int));
      std::memcpy(ringVal[slot].data() + dstBase, tokMaskHost.data(), (size_t)T * sizeof(float));
    }
    ringPass[slot].S = S;
    CK(cudaMemcpyAsync(ringPass[slot].tok, ringTok[slot].data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(ringPass[slot].del, ringDel[slot].data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(ringPass[slot].groups, ringGrp[slot].data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(ringPass[slot].valid, ringVal[slot].data(), n * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    return ringPass[slot];
  }

  void markPassQueued(size_t p) {
    if (!preloadedAll) CK(cudaEventRecord(ringDone[p % ringSlots], STREAM));
  }

  void release(bool quiet = false) {
    if (devSlab || ringDone[0] || ringDone[1]) {
      cudaError_t err = cudaStreamSynchronize(STREAM);
      if (quiet) { if (err != cudaSuccess) cudaGetLastError(); } else CK(err);
    }
    for (int k = 0; k < 2; ++k) {
      if (ringDone[k]) {
        cudaError_t err = cudaEventDestroy(ringDone[k]);
        ringDone[k] = nullptr;
        if (quiet) { if (err != cudaSuccess) cudaGetLastError(); } else CK(err);
      }
    }
    freeDevV2(devSlab, quiet);
    passes.clear();
    hTok.clear(); hDel.clear(); hGrp.clear(); hVal.clear();
  }
  ~MsaStagingV2() { release(true); }
};

// Dedicated maxS-sized MSA working slab outside TempArena so TempArena is 100% empty when
// entering each msaTrunk triangle_pair_update block and single_recycle + pairformerStack.
// Fallback to tmpf() runs the exact same arithmetic (0-bit divergence).
struct MsaWorkV2 {
  static constexpr size_t MAX_SLAB_BYTES = (size_t)512 << 20;
  void* slab = nullptr;
  float* query = nullptr;
  float* m = nullptr;
  float* score = nullptr;
  float* root = nullptr;
  float* mm = nullptr;
  float* count = nullptr;
  bool active = false;

  static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  void init(int T, int maxS, int Cm) {
    if (T <= 0 || maxS <= 0 || Cm <= 0) return;
    const size_t bQ = align256((size_t)T * (size_t)Cm * sizeof(float));
    const size_t bM = align256((size_t)maxS * (size_t)T * (size_t)Cm * sizeof(float));
    const size_t bSc = align256((size_t)maxS * sizeof(float));
    const size_t bRt = align256((size_t)maxS * sizeof(float));
    const size_t bMm = align256((size_t)maxS * (size_t)T * sizeof(float));
    const size_t bCt = align256((size_t)T * (size_t)T * sizeof(float));
    const size_t total = bQ + bM + bSc + bRt + bMm + bCt;
    if (total > MAX_SLAB_BYTES) return;
    void* p = nullptr;
    cudaError_t err = devMalloc(&p, total);
    if (err != cudaSuccess) {
      cudaGetLastError();
#if LF_OFOLD_GRAPH
      tempArena().releaseIdle();
#endif
      err = devMalloc(&p, total);
    }
    if (err != cudaSuccess) {
      cudaGetLastError();
      return;   // Graceful fallback to tmpf() without OOM (bit-identical math).
    }
    slab = p;
    uint8_t* base = static_cast<uint8_t*>(slab);
    query = reinterpret_cast<float*>(base);
    m     = reinterpret_cast<float*>(base + bQ);
    score = reinterpret_cast<float*>(base + bQ + bM);
    root  = reinterpret_cast<float*>(base + bQ + bM + bSc);
    mm    = reinterpret_cast<float*>(base + bQ + bM + bSc + bRt);
    count = reinterpret_cast<float*>(base + bQ + bM + bSc + bRt + bMm);
    active = true;
  }

  void release(bool quiet = false) {
    if (slab) {
      cudaError_t err = cudaStreamSynchronize(STREAM);
      if (quiet) { if (err != cudaSuccess) cudaGetLastError(); } else CK(err);
      freeDevV2(slab, quiet);
    }
    query = m = score = root = mm = count = nullptr;
    active = false;
  }
  ~MsaWorkV2() { release(true); }
};

// ---------------------------------------------------------------- 5. Full Trunk Graph V2

template <class PT>
inline void msaTrunkV2T(const Ctx& c, const MsaPass& mp, PT* z, const float* emb, int Ce, int Cz,
                        const float* mask2T, MsaWorkV2& work, bool allowGraph, bool warmed,
                        bool anotherPass, cudaGraphExec_t* msaPairExec, bool* msaPairRefused,
                        int maxPairExec) {
  if (!work.active) {
    msaTrunk(c, mp, z, emb, Ce, Cz, mask2T);
    return;
  }
  const L p{"msa_trunk/"};
  const int Cm = p.dim("msa_projection/weight", 0), Wd = p.dim("msa_projection/weight", 1);
  const int S = mp.S, T = c.T;
  const size_t R = (size_t)S * (size_t)T;
  float* query = work.query;
  float* m = work.m;
  lin(emb, p("token_projection/weight"), query, T, Ce, Cm);
  msaEmbedK<<<blocks(R * (size_t)Cm), 256, 0, STREAM>>>(m, p("msa_projection/weight"), mp.tok, mp.del, query, S, T, Cm, Wd);
  const L g = p.sub("row_gate");
  const int Hg = rowGateWidth(g);
#if LF_OFOLD_MSA_ROWCHUNK
  float* score = work.score;
  float* root = work.root;
  msaRowGate(c, g, query, m, mp.tok, mp.del, S, T, Cm, Hg, score, root, false);
#else
  float* hid = msaGateHidden(c, g, query, m, S, Cm, Hg);
  float* score = work.score;
  float* root = work.root;
  rowGateK<<<S, 256, 0, STREAM>>>(hid, mp.tok, mp.del, c.queryTok, c.polyMask, c.tokMask, S, T, Hg,
                                  g("score_projection/weight"), g("score_projection/bias"), score);
  rowWeightsK<<<1, 256, 0, STREAM>>>(score, root, S, c.anyPolymer ? 1 : 0);
  fr(hid);
#endif
  float* mm = work.mm;
  float* count = work.count;
  outerMaskK<<<blocks(R), 256, 0, STREAM>>>(mm, root, c.tokMask, S, T);
  gemmTN(mm, mm, count, T, T, S, T, T, T);

  auto runPairBlock = [&](int slot, const L& tpu) {
    auto body = [&] {
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80
      if (!pairfuse80::tryPairUpdate(tpu, z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                                     , c.allTokLive
#endif
                                     ))
#endif
        pairUpdate(tpu, z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                   , c.allTokLive
#endif
                   );
    };
    if (allowGraph && warmed && slot < maxPairExec) {
      if (anotherPass && !msaPairExec[slot] && !msaPairRefused[slot]) {
        msaPairExec[slot] = tryCaptureGraphV2(body);
        if (!msaPairExec[slot]) msaPairRefused[slot] = true;
      }
      if (msaPairExec[slot]) { CK(cudaGraphLaunch(msaPairExec[slot], STREAM)); return; }
    }
    body();
  };

  const int nb = dimP("msa_trunk/blocks/outer_product_mean/msa_norm/weight", 0);
  for (int b = 0; b < nb; ++b) {
    const L lp{"msa_trunk/blocks/", b};
    opm(lp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
    pairWeightedAverage(lp.sub("msa_update/msa_pair_weighted_averaging"), m, z, c.pairMask, S, T, Cm, Cz);
    moeTransition(lp.sub("msa_update/transition"), m, R, Cm, mp.groups, mp.valid);
    runPairBlock(b, lp.sub("triangle_pair_update"));
  }
  const L fp = p.sub("final_pair_update");
  opm(fp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
  runPairBlock(nb, fp.sub("triangle_pair_update"));
}

template <class PT>
inline void trunkPassV2T(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T,
                         MsaWorkV2& msaWork, bool allowGraph,
                         std::map<std::string, std::vector<float>>* taps, int cycle, bool anotherPass) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)c.T * (size_t)c.T;
  PT* z = t.Z<PT>();
  const bool useGraph = allowGraph && !taps;

  auto& st = state();
  TrunkV2Key cur{};
  if (useGraph) {
    cur.T = c.T; cur.A = c.A; cur.Cs = t.Cs; cur.Cz = t.Cz; cur.NT = c.NT;
    cur.z16 = t.z16; cur.exact = EXACT;
#if LF_OFOLD_FLASH90
    cur.allTokLive = c.allTokLive;
#endif
    cur.s = t.s; cur.sInit = t.sInit; cur.z = t.z; cur.zInit = t.zInit;
    if (t.factoredInit(c.T)) { cur.bonds = c.bonds; cur.buckets = c.buckets; }
    cur.pairMask = c.pairMask; cur.mask2T = mask2T; cur.pairGroup = c.pairGroup;
    cur.tokGroup = c.tokGroup; cur.tokMask = c.tokMask;
    cur.tDist = c.tDist; cur.tPb = c.tPb; cur.tUv = c.tUv; cur.tFr = c.tFr;
    cur.tRt = c.tRt; cur.sameChainMask = c.sameChainMask;
    cur.weightTag = weightIdentityTag();
    cur.arenaEpoch = arenaEpochNow();
    cur.memGen = MEM_GEN;
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
    cur.spattKey = ofo::spatt::graphKeyFields(c.allTokLive);
#endif
    if (!(cur == st.trunkKey)) {
      st.destroyTrunkGraphs();
      st.trunkKey = cur;
    }
  }

  auto runPairRecAndTemplate = [&] {
    XT* zn = tmp<XT>(P * (size_t)t.Cz);
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, t.Cz, P_("pair_recycle_norm/weight"), P_("pair_recycle_norm/bias")))
#endif
      ln(z, zn, P, t.Cz, P_("pair_recycle_norm/weight"), P_("pair_recycle_norm/bias"));
    restorePairInit(c, t, z);
    linInto(zn, P_("pair_recycle_projection/weight"), z, P, t.Cz, t.Cz);
    fr(zn);
    if (c.NT) templateEmbedder(c, z, t.Cz, mask2T);
  };

  if (useGraph && st.trunkWarmed) {
    if (anotherPass && !st.pairRecTemplExec && !st.pairRecTemplRefused) {
      st.pairRecTemplExec = tryCaptureGraphV2(runPairRecAndTemplate);
      if (!st.pairRecTemplExec) st.pairRecTemplRefused = true;
    }
    if (st.pairRecTemplExec) CK(cudaGraphLaunch(st.pairRecTemplExec, STREAM));
    else runPairRecAndTemplate();
  } else {
    runPairRecAndTemplate();
  }

  msaTrunkV2T<PT>(c, mp, z, t.emb, t.Ce, t.Cz, mask2T, msaWork, useGraph, st.trunkWarmed, anotherPass,
                  st.msaPairExec, st.msaPairRefused, GraphV2State::MAX_MSA_PAIR);
  if (taps) (*taps)["msa_pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * (size_t)t.Cz);

  auto runSingleAndPairformer = [&] {
#if LF_OFOLD_FUSE_ELEM
    const Wp srw = P_("single_recycle_projection/weight");
    if (!EXACT && srw.h) {
      half* snH = tmp<half>((size_t)c.T * (size_t)t.Cs);
      ln(t.s, snH, c.T, t.Cs, P_("single_recycle_norm/weight"), P_("single_recycle_norm/bias"));
      copyD(t.s, t.sInit, (size_t)c.T * (size_t)t.Cs);
      lin(snH, srw, t.s, c.T, t.Cs, t.Cs, nullptr, 1.f);
      fr(snH);
    } else
#endif
    {
      float* sn = tmpf((size_t)c.T * (size_t)t.Cs);
      ln(t.s, sn, c.T, t.Cs, P_("single_recycle_norm/weight"), P_("single_recycle_norm/bias"));
      copyD(t.s, t.sInit, (size_t)c.T * (size_t)t.Cs);
      lin(sn, P_("single_recycle_projection/weight"), t.s, c.T, t.Cs, t.Cs, nullptr, 1.f);
      fr(sn);
    }
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryPairformerStack("pairformer_stack/", t.s, z, c.T, c, mask2T))
#endif
      pairformerStack("pairformer_stack/", t.s, z, c.T, c, mask2T);
  };

  if (useGraph && st.trunkWarmed) {
    if (anotherPass && !st.trunkPfExec && !st.trunkPfRefused) {
      st.trunkPfExec = tryCaptureGraphV2(runSingleAndPairformer);
      if (!st.trunkPfExec) st.trunkPfRefused = true;
    }
    if (st.trunkPfExec) CK(cudaGraphLaunch(st.trunkPfExec, STREAM));
    else runSingleAndPairformer();
  } else {
    runSingleAndPairformer();
    if (useGraph) {
      st.trunkWarmed = true;
      if (st.trunkKey == cur) {
        st.trunkKey.arenaEpoch = arenaEpochNow();
        st.trunkKey.memGen = MEM_GEN;
      }
    }
  }

  if (taps) {
    (*taps)["single_" + std::to_string(cycle)] = down(t.s, (size_t)c.T * (size_t)t.Cs);
    (*taps)["pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * (size_t)t.Cz);
  }
}

inline void trunkPassV2(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T,
                        MsaWorkV2& msaWork, bool allowGraph,
                        std::map<std::string, std::vector<float>>* taps, int cycle, bool anotherPass) {
  if (t.z16) trunkPassV2T<__nv_bfloat16>(c, t, mp, mask2T, msaWork, allowGraph, taps, cycle, anotherPass);
  else trunkPassV2T<float>(c, t, mp, mask2T, msaWork, allowGraph, taps, cycle, anotherPass);
}

// ---------------------------------------------------------------- 6. Full Diffusion Step Graph V2

inline std::vector<float> sampleOfoldV2(const Ctx& c, DenoiseCtx& d, float* den,
                                        int steps, const std::vector<uint64_t>& seeds,
                                        const std::vector<float>& mask,
                                        const DiffusionOptions& opt, bool allowGraph) {
  // Fall back to standard sample() if any non-standard sampler dialect / hook / multistep / motif /
  // guidance is active, or if LF_OFOLD_GRAPH arena/denoiseCore is unavailable.
#if !LF_OFOLD_GRAPH
  (void)allowGraph;
  return runSampler(steps, seeds, mask, [&](const float* noisy, float tHat, const float*) -> const float* {
    denoise(c, d, noisy, tHat, den, (int)seeds.size());
    return den;
  }, 0.8, 1.0, 1.003, 1.5, {}, opt);
#else
  const std::string S = "trunk.dialect.sampler.";
  const bool fallback = !allowGraph || steps < 2 || opt.multistep
#if LF_ALGO_PHI_TAPER
                        || opt.gammaMinOverride >= 0.0 || opt.gammaTaperHi > 0.0
#endif
                        || (bool)FRAME_HOOK || !opt.motifSlots.empty() ||
                        guidanceActive() ||
                        M.has(S + "gamma0") || M.has(S + "scheduleTail") || M.flag("trunk.dialect.realignSampler") ||
                        M.flag("trunk.dialect.chaiSampler") || M.has("trunk.dialect.samplerGammaTokenCutoff");
  if (fallback) {
    return runSampler(steps, seeds, mask, [&](const float* noisy, float tHat, const float*) -> const float* {
      denoise(c, d, noisy, tHat, den, (int)seeds.size());
      return den;
    }, 0.8, 1.0, 1.003, 1.5, {}, opt);
  }
  if (!validateDiffusionOptions(opt, steps)) return {};

  const int ns = (int)seeds.size();
  const size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * (size_t)ns;
  const double gamma0 = opt.churn ? 0.8 : 0.0;
  const double gammaMin = 1.0, noiseScale = 1.003;
  const double stepScale = opt.stepScale > 0 ? opt.stepScale : 1.5;
  const double sigmaMin = 0.0004;
  const double sigmaMax = SAMPLER_SIGMA_MAX > 0 ? SAMPLER_SIGMA_MAX : 160.0;
  const double rho = 7.0;

  std::vector<double> levels((size_t)steps + 1);
  for (int k = 0; k <= steps; ++k) {
    levels[k] = opt.geometric
        ? 16.0 * std::exp(std::log(sigmaMax) + (double)k / steps * (std::log(sigmaMin) - std::log(sigmaMax)))
        : noiseSchedule((double)k / steps, 16.0, sigmaMin, sigmaMax, rho);
  }
  if (opt.splitAt > 0) {
    const double top = std::log(16.0 * sigmaMax), mid = std::log(opt.splitAt), bottom = std::log(16.0 * sigmaMin);
    for (int k = 0; k <= steps; ++k) {
      levels[k] = std::exp(k <= opt.splitAbove
          ? top + (double)k / opt.splitAbove * (mid - top)
          : mid + (double)(k - opt.splitAbove) / (steps - opt.splitAbove) * (bottom - mid));
    }
  }

  std::vector<float> rot((size_t)steps * (size_t)ns * 12);
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < steps; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1.0 / std::max(1e-10, norm(v0));
      for (int dd = 0; dd < 3; ++dd) e0[dd] = v0[dd] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int dd = 0; dd < 3; ++dd) w[dd] = v1[dd] - e0[dd] * dot;
      double s1 = 1.0 / std::max(1e-10, norm(w));
      for (int dd = 0; dd < 3; ++dd) e1[dd] = w[dd] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1];
      e2[1] = e0[2] * e1[0] - e0[0] * e1[2];
      e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * (size_t)ns + (size_t)k) * 12];
      for (int dd = 0; dd < 3; ++dd) { r[dd] = (float)e0[dd]; r[3 + dd] = (float)e1[dd]; r[6 + dd] = (float)e2[dd]; }
      for (int dd = 0; dd < 3; ++dd) r[9 + dd] = (float)normal();
    }
  }

  std::vector<StepEntry> stepTab((size_t)steps);
  std::vector<int> stepHi((size_t)steps);
  double prevCoef = 0.0, lastCoef = 0.0;
  const float sd2 = SIGMA_DATA * SIGMA_DATA;
  for (int s = 0; s < steps; ++s) {
    const double previous = levels[s], level = levels[s + 1];
    const float tHat = (float)(previous * (1.0 + (level > gammaMin ? gamma0 : 0.0)));
    const double injected = (level > gammaMin && gamma0 != 0.0)
        ? noiseScale * std::sqrt(std::max(0.0, (double)tHat * (double)tHat - previous * previous))
        : 0.0;
    const double coef = opt.exponential
        ? std::pow(level / (double)tHat, stepScale) - 1.0
        : stepScale * (level - (double)tHat) / (double)tHat;
    StepEntry e{};
    e.injected = (float)injected;
    e.pendingCoef = s > 0 ? (float)prevCoef : 0.f;
    e.cin = 1.f / sqrtf(tHat * tHat + sd2);
    e.cskip = sd2 / (tHat * tHat + sd2);
    e.cout = tHat * SIGMA_DATA / sqrtf(tHat * tHat + sd2);
    e.cnoise = (logf(tHat) - logf(SIGMA_DATA)) * 0.25f;
    e.step1 = (uint32_t)(s + 1);
    e._pad = 0u;
    stepTab[s] = e;
    stepHi[s] = (tHat >= 16.f) ? 1 : 0;
    prevCoef = coef;
    lastCoef = coef;
  }

  // Prepare sample buffers & denoiseBatch BEFORE any capture.
  denoiseBatch(c, d, ns);
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", (size_t)ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), (size_t)ns * sizeof(uint64_t), cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dNoisy = scratch<float>("sample.noisy", all3);
  float* dC = scratch<float>("sample.centroid", (size_t)3 * (size_t)ns);

  auto& st = state();
  if (!st.dParams) st.dParams = allocDevV2<SigmaParams>(1, "ofold graph80 sigma params");
  if (!st.dStepIdx) st.dStepIdx = allocDevV2<int>(1, "ofold graph80 step index");
  if (st.stepTabCap < (size_t)steps) {
    if (st.dStepTab) {
      st.destroyDiffGraphs();
      CK(cudaStreamSynchronize(STREAM));
      void* p = st.dStepTab;
      freeDevV2(p);
      st.dStepTab = nullptr;
      st.stepTabCap = 0;
    }
    st.dStepTab = allocDevV2<StepEntry>((size_t)steps, "ofold graph80 step table");
    st.stepTabCap = (size_t)steps;
  }
  CK(cudaMemcpyAsync(st.dStepTab, stepTab.data(), (size_t)steps * sizeof(StepEntry), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemsetAsync(st.dStepIdx, 0, sizeof(int), STREAM));

  DenoiseV2Key cur{};
  cur.T = c.T; cur.A = c.A; cur.AP = c.AP; cur.NW = c.NW; cur.NS = ns;
  cur.Cs = d.Cs; cur.Cz = d.Cz; cur.Ca = d.Ca; cur.Ct = d.Ct;
  cur.Hatom = d.Hatom; cur.Htok = d.Htok; cur.nTok = d.nTok; cur.exact = EXACT;
#if LF_OFOLD_FLASH90
  cur.allTokLive = c.allTokLive;
#endif
  cur.dX = dX; cur.dNoisy = dNoisy; cur.dMask = dMask; cur.dC = dC;
  cur.dRot = dRot; cur.dSeeds = dSeeds; cur.dDen = den;
  cur.dStepTab = st.dStepTab; cur.dStepIdx = st.dStepIdx; cur.dParams = st.dParams;
  cur.atomMask = c.atomMask; cur.tokStart = c.tokStart; cur.tokList = c.tokList;
  cur.atomTok = c.atomTok; cur.keyValid = c.keyValid;
  cur.single = d.single; cur.atomCond = d.atomCond; cur.encBias = d.encBias; cur.decBias = d.decBias;
  cur.tokBias = d.tokBias; cur.tokBiasH = d.tokBiasH;
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2
  cur.encBiasH = d.encBiasH; cur.decBiasH = d.decBiasH; cur.tokBiasStride = d.tokBiasStride;
#endif
  cur.groupsNS = d.groupsNS; cur.validNS = d.validNS;
  cur.tokGroupsNS = d.tokGroupsNS; cur.tokValidNS = d.tokValidNS; cur.kGatherNS = d.kGatherNS;
  cur.weightTag = weightIdentityTag();
  cur.arenaEpoch = arenaEpochNow();
  cur.memGen = MEM_GEN;
  if (!(cur == st.diffKey)) {
    st.destroyDiffGraphs();
    st.diffKey = cur;
  }

  auto runStepBody = [&](bool hasPending, int hi) {
    if (hasPending) {
      ofoldStepAugmentK<true><<<ns, 1024, 0, STREAM>>>(
          dX, dNoisy, dMask, dC, dRot, dSeeds, den, st.dStepTab, st.dStepIdx, st.dParams, ns, atoms);
    } else {
      ofoldStepAugmentK<false><<<ns, 1024, 0, STREAM>>>(
          dX, dNoisy, dMask, dC, dRot, dSeeds, den, st.dStepTab, st.dStepIdx, st.dParams, ns, atoms);
    }
    denoiseCore(c, d, dNoisy, hi != 0, st.dParams, den, ns);
    ofoldStepAdvanceK<<<1, 1, 0, STREAM>>>(st.dStepIdx);
  };

  // Step 0 (step=1): eager warmup to prime all lazy weight caches, cuBLAS plans, and TempArena slabs.
  {
    const int hi0 = stepHi[0];
    runStepBody(false, hi0);
    st.diffWarmed[hi0] = true;
    if (hi0 == 1) st.diffWarmed[0] = true;   // high-noise allocations/weights are a strict superset of low-noise
    if (!st.diffExec[1 - hi0] && st.diffKey == cur) {
      st.diffKey.arenaEpoch = arenaEpochNow();
      st.diffKey.memGen = MEM_GEN;
    }
  }

  // Steps 1..steps-1: 1 captured CUDA Graph launch per step (zero host-side per-step kernel launches).
  for (int s = 1; s < steps; ++s) {
    const int hi = stepHi[s];
    if (!st.diffWarmed[hi]) {
      runStepBody(true, hi);
      st.diffWarmed[hi] = true;
      if (!st.diffExec[1 - hi] && st.diffKey == cur) {
        st.diffKey.arenaEpoch = arenaEpochNow();
        st.diffKey.memGen = MEM_GEN;
      }
      continue;
    }
    if (s + 1 < steps && !st.diffExec[hi] && !st.diffRefused[hi]) {
      st.diffExec[hi] = tryCaptureGraphV2([&] { runStepBody(true, hi); });
      if (!st.diffExec[hi]) st.diffRefused[hi] = true;
    }
    if (st.diffExec[hi]) {
      CK(cudaGraphLaunch(st.diffExec[hi], STREAM));
    } else {
      runStepBody(true, hi);
    }
  }

  eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, den, (float)lastCoef, all3);
  return download(dX, all3);
#endif
}

// ---------------------------------------------------------------- 7. GPU Distogram Contact + Confidence Graph V2

// Computes contact probabilities P(d < 8 A) [T*T] directly on GPU from distogram logits.
// Avoids 256 MB D2H download and 64M host exp() calls on T=1000.
inline std::vector<float> distogramContactV2(const Ctx& c, const Trunk& t) {
  const size_t P = (size_t)c.T * (size_t)c.T;
  if (!P) return {};
  const int B = dimP("distogram_head/projection/weight", 0);
  float* lg = tmpf(P * (size_t)B);
  if (t.z16) lin(t.Z<__nv_bfloat16>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  else lin(t.Z<float>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  float* dContact = tmpf(P);
  const dim3 grid(blocks((size_t)c.T / 2 + 1, 8), (unsigned)std::min(c.T, 65535));
  distContactWarpK<<<grid, 256, 0, STREAM>>>(lg, c.pairMask, dContact, (unsigned)c.T, B);
  fr(lg);
  std::vector<float> contact = down(dContact, P);
  fr(dContact);
  return contact;
}

// Persistent device buffers for multi-sample GPU confidence reduction + CUDA Graph replay.
#ifndef LF_OFOLD_CONF_V2_MAX_PAIRS
#define LF_OFOLD_CONF_V2_MAX_PAIRS 0  // zero tries one full output slab first
#endif
struct ConfV2Workspace {
  int T = 0, A = 0, AP = 0, Bp = 0, Bpae = 0, nc = 0;
  size_t pairCapacity = 0;
  float* dCoords = nullptr;
  int* dChainOf = nullptr;
  float* dTmTab = nullptr;
  float* dCentres = nullptr;
  double* dGWeight = nullptr;
  float* dPlddt = nullptr;
  float* dPae = nullptr;
  double* dGterm = nullptr;
  float* dTmTerm = nullptr;
  void* slab = nullptr;
  // Host backing kept alive until release() so async H2D copies never read freed stack memory.
  std::vector<int> hChainOf;
  std::vector<float> hCentres;
  std::vector<double> hGWeight;
  std::vector<float> hTmTab;

  static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  void init(const Ctx& c, const ptm::Layout& L, int liveTokens) {
    T = c.T; A = c.A; AP = c.AP;
    Bp = dimP("confidence_head/atom_projector/plddt_weight", 2);
    Bpae = dimP("confidence_head/pair_projector/pae_projection/weight", 0);
    nc = L.nc();
    const size_t P = (size_t)T * (size_t)T;
    hChainOf = L.of;
    hCentres.resize(Bpae);
    for (int b = 0; b < Bpae; ++b) hCentres[b] = 32.f / (float)Bpae * ((float)b + 0.5f);
    const double d0 = ptm::d0(liveTokens);
    hGWeight.resize(Bpae);
    for (int b = 0; b < Bpae; ++b) {
      const double cb = (double)hCentres[b];
      hGWeight[b] = 1.0 / (1.0 + cb * cb / (d0 * d0));
    }
    hTmTab = ptm::tables(L, hCentres.data(), Bpae);

    const size_t bCoords  = align256((size_t)AP * 3 * sizeof(float));
    const size_t bChainOf = align256((size_t)T * sizeof(int));
    const size_t bTmTab   = align256(hTmTab.size() * sizeof(float));
    const size_t bCentres = align256((size_t)Bpae * sizeof(float));
    const size_t bGWeight = align256((size_t)Bpae * sizeof(double));
    const size_t bPlddt   = align256((size_t)A * sizeof(float));
    const size_t fixed = bCoords + bChainOf + bTmTab + bCentres + bGWeight + bPlddt;
    pairCapacity = P;
#if LF_OFOLD_CONF_V2_MAX_PAIRS > 0
    pairCapacity = std::min(pairCapacity, (size_t)LF_OFOLD_CONF_V2_MAX_PAIRS);
#endif
    // The three pair outputs use 16 bytes per pair. If they won't fit,
    // stream one MiB at a time. Keep the projection and warp sums unchanged.
    const size_t small = std::min(pairCapacity, (size_t)65536);
    auto allocate = [&](size_t count, bool optional) {
      const size_t bytes = fixed + 2 * align256(count * sizeof(float)) + align256(count * sizeof(double));
      return allocDevV2<uint8_t>(bytes, "ofold confidence v2 workspace", optional);
    };
    slab = allocate(pairCapacity, pairCapacity > small);
    if (!slab) {
      pairCapacity = small;
      slab = allocate(pairCapacity, false);
    }
    const size_t bPae = align256(pairCapacity * sizeof(float));
    const size_t bGterm = align256(pairCapacity * sizeof(double));
    uint8_t* p = static_cast<uint8_t*>(slab);
    dCoords  = reinterpret_cast<float*>(p);  p += bCoords;
    dChainOf = reinterpret_cast<int*>(p);    p += bChainOf;
    dTmTab   = reinterpret_cast<float*>(p);  p += bTmTab;
    dCentres = reinterpret_cast<float*>(p);  p += bCentres;
    dGWeight = reinterpret_cast<double*>(p); p += bGWeight;
    dPlddt   = reinterpret_cast<float*>(p);  p += bPlddt;
    dPae     = reinterpret_cast<float*>(p);  p += bPae;
    dGterm   = reinterpret_cast<double*>(p); p += bGterm;
    dTmTerm  = reinterpret_cast<float*>(p);

    if (T > 0) CK(cudaMemcpyAsync(dChainOf, hChainOf.data(), (size_t)T * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    if (!hTmTab.empty()) CK(cudaMemcpyAsync(dTmTab, hTmTab.data(), hTmTab.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    if (Bpae > 0) {
      CK(cudaMemcpyAsync(dCentres, hCentres.data(), (size_t)Bpae * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dGWeight, hGWeight.data(), (size_t)Bpae * sizeof(double), cudaMemcpyHostToDevice, STREAM));
    }
  }

  void release(bool quiet = false) {
    state().destroyConfGraphs(quiet);
    if (slab) {
      cudaError_t err = cudaStreamSynchronize(STREAM);
      if (quiet) { if (err != cudaSuccess) cudaGetLastError(); } else CK(err);
      freeDevV2(slab, quiet);
    }
    dCoords = dTmTab = dCentres = dPlddt = dPae = dTmTerm = nullptr;
    dChainOf = nullptr;
    dGWeight = dGterm = nullptr;
  }
  ~ConfV2Workspace() { release(true); }
};

struct ConfSampleGpuOut {
  std::vector<float> plddt;
  std::vector<float> pae;
  std::vector<double> gterm;
  std::vector<float> term;

  void copyPairs(const ConfV2Workspace& ws, size_t first, size_t count) {
    CK(cudaMemcpyAsync(pae.data() + first, ws.dPae, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(gterm.data() + first, ws.dGterm, count * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(term.data() + first, ws.dTmTerm, count * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  }
};

template <class PT>
inline void confidenceCoreV2T(const Ctx& c, const Trunk& t, const float* mask2T, const ConfV2Workspace& ws,
                              ConfSampleGpuOut* streamed) {
  using XT = typename XOf<PT>::T;
  const L h{"confidence_head/"};
  const size_t P = (size_t)c.T * (size_t)c.T;
  float* s = tmpf((size_t)c.T * (size_t)t.Cs);
  PT* z = tmp<PT>(P * (size_t)t.Cz);
  clipK<<<blocks((size_t)c.T * (size_t)t.Cs), 256, 0, STREAM>>>(s, t.s, (size_t)c.T * (size_t)t.Cs, 512.f);
  ln(s, s, c.T, t.Cs, h("single_norm/weight"), h("single_norm/bias"));
  copyT(z, t.Z<PT>(), P * (size_t)t.Cz);
  {
    float* l = tmpf((size_t)c.T * (size_t)t.Cz);
    float* r = tmpf((size_t)c.T * (size_t)t.Cz);
    lin(t.emb, h("pair_embedder/pair_left_projection/weight"), l, c.T, t.Ce, t.Cz);
    lin(t.emb, h("pair_embedder/pair_right_projection/weight"), r, c.T, t.Ce, t.Cz);
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      confPairK<__nv_bfloat16><<<blocks(P * (size_t)t.Cz), 256, 0, STREAM>>>(
          z, l, r, ws.dCoords, c.repAtom, h("pair_embedder/distance_one_hot_projection/weight"),
          h("pair_embedder/distance_projection/weight"), c.T, t.Cz);
    } else {
      confPairK<float><<<blocks(P * (size_t)t.Cz), 256, 0, STREAM>>>(
          z, l, r, ws.dCoords, c.repAtom, h("pair_embedder/distance_one_hot_projection/weight"),
          h("pair_embedder/distance_projection/weight"), c.T, t.Cz);
    }
    fr(l); fr(r);
  }
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryPairformerStack("confidence_pairformer_stack/", s, z, c.T, c, mask2T))
#endif
    pairformerStack("confidence_pairformer_stack/", s, z, c.T, c, mask2T);

  // pLDDT logits -> GPU reduction (skips dead resolved logits when !oracle).
  float* sn = tmpf((size_t)c.T * (size_t)t.Cs);
  float* pa = tmpf((size_t)c.AP * (size_t)ws.Bp);
  ln(s, sn, c.T, t.Cs, h("atom_projector/plddt_norm/weight"), h("atom_projector/plddt_norm/bias"));
  atomProjK<<<blocks((size_t)c.A * (size_t)ws.Bp), 256, 0, STREAM>>>(
      pa, sn, c.atomTok, c.atomSlot, h("atom_projector/plddt_weight"), c.A, t.Cs, ws.Bp);
  plddtReduceWarpK<<<blocks((size_t)c.A * (size_t)32u, 256), 256, 0, STREAM>>>(pa, ws.dPlddt, c.A, ws.Bp);
  fr(sn); fr(pa); fr(s);

  // PAE logits -> fused GPU PAE + gterm + interface tmTerm reduction (skips dead pde when !oracle).
  XT* zn = tmp<XT>(P * (size_t)t.Cz);
#if defined(LF_OFOLD_PAIRFUSE80) && LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, t.Cz, h("pair_projector/pae_norm/weight"), h("pair_projector/pae_norm/bias")))
#endif
    ln(z, zn, P, t.Cz, h("pair_projector/pae_norm/weight"), h("pair_projector/pae_norm/bias"));
  // The normalized pair is independent. Reuse the old pair's storage
  // for logits on the same stream, including during graph capture.
  fr(z);
  float* lg = tmpf(P * (size_t)ws.Bpae);
  lin(zn, h("pair_projector/pae_projection/weight"), lg, P, t.Cz, ws.Bpae);
  fr(zn);
  for (size_t first = 0; first < P; first += ws.pairCapacity) {
    const size_t count = std::min(ws.pairCapacity, P - first);
    paeGtermTmReduceWarpK<<<blocks(count * (size_t)32u, 256), 256, 0, STREAM>>>(
        lg, c.tokMask, ws.dChainOf, ws.dTmTab, ws.dCentres, ws.dGWeight,
        ws.dPae, ws.dGterm, ws.dTmTerm, c.T, ws.Bpae, ws.nc, first, count);
    if (streamed) streamed->copyPairs(ws, first, count);
  }
  fr(lg);
}

inline ConfSampleGpuOut runConfidenceSampleV2(const Ctx& c, const Trunk& t, const float* xsHost,
                                              const float* mask2T, const ConfV2Workspace& ws,
                                              bool allowGraph, bool anotherSample) {
  const size_t P = (size_t)c.T * (size_t)c.T;
  ConfSampleGpuOut out;
  out.plddt.resize((size_t)c.A);
  out.pae.resize(P);
  out.gterm.resize(P);
  out.term.resize(P);
  // Streamed copies target this sample's host vectors. Never capture them.
  ConfSampleGpuOut* streamed = ws.pairCapacity < P ? &out : nullptr;
  CK(cudaMemcpyAsync(ws.dCoords, xsHost, (size_t)c.AP * 3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));

  auto body = [&] {
    if (t.z16) confidenceCoreV2T<__nv_bfloat16>(c, t, mask2T, ws, streamed);
    else confidenceCoreV2T<float>(c, t, mask2T, ws, streamed);
  };

  if (allowGraph && !streamed) {
    auto& st = state();
    ConfV2Key cur{};
    cur.T = c.T; cur.A = c.A; cur.AP = c.AP; cur.Cs = t.Cs; cur.Cz = t.Cz; cur.Ce = t.Ce;
    cur.Bp = ws.Bp; cur.Bpae = ws.Bpae; cur.nc = ws.nc;
    cur.z16 = t.z16; cur.exact = EXACT;
#if LF_OFOLD_FLASH90
    cur.allTokLive = c.allTokLive;
#endif
    cur.s = t.s; cur.z = t.z; cur.emb = t.emb; cur.coords = ws.dCoords;
    cur.repAtom = c.repAtom; cur.atomTok = c.atomTok; cur.atomSlot = c.atomSlot;
    cur.pairMask = c.pairMask; cur.mask2T = mask2T; cur.pairGroup = c.pairGroup;
    cur.tokGroup = c.tokGroup; cur.tokMask = c.tokMask;
    cur.chainOf = ws.dChainOf; cur.tmTab = ws.dTmTab; cur.centres = ws.dCentres; cur.gWeight = ws.dGWeight;
    cur.plddtOut = ws.dPlddt; cur.paeOut = ws.dPae; cur.gtermOut = ws.dGterm; cur.tmTermOut = ws.dTmTerm;
    cur.weightTag = weightIdentityTag();
    cur.arenaEpoch = arenaEpochNow();
    cur.memGen = MEM_GEN;
    if (!(cur == st.confKey)) {
      st.destroyConfGraphs();
      st.confKey = cur;
    }
    if (!st.confWarmed) {
      body();
      st.confWarmed = true;
      if (st.confKey == cur) {
        st.confKey.arenaEpoch = arenaEpochNow();
        st.confKey.memGen = MEM_GEN;
      }
    } else {
      if (anotherSample && !st.confExec && !st.confRefused) {
        st.confExec = tryCaptureGraphV2(body);
        if (!st.confExec) st.confRefused = true;
      }
      if (st.confExec) CK(cudaGraphLaunch(st.confExec, STREAM));
      else body();
    }
  } else {
    body();
  }

  if (c.A > 0) CK(cudaMemcpyAsync(out.plddt.data(), ws.dPlddt, (size_t)c.A * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  if (P > 0 && !streamed) out.copyPairs(ws, 0, P);
  CK(cudaStreamSynchronize(STREAM));
  return out;
}

// ---------------------------------------------------------------- 8. Host Score Assembly & Cached Parallel JSON Output

inline OfoldOut ofoldOutputsFromContact(const Host& h, const std::string& dir, std::vector<float>&& contact) {
  OfoldOut o;
  const int T = h.T;
  std::ifstream in(dir + "/confidence.template.json");
  if (!in) lfFailJob("no " + dir + "/confidence.template.json (cpp/featurise writes it with the OFold input)");
  // Json::parse ends the PROCESS on a short file (Json::value: lfExit), after the fold is paid for and with a server's
  // other jobs waiting. The featuriser's reader throws instead, so it goes first and a bad template fails this job alone.
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  try { (void)lf::parseJson(text); }
  catch (const std::runtime_error& e) { lfFailJob("ofold: bad JSON in confidence.template.json (" + std::string(e.what()) + ")"); }
  o.ref = Json::parse(text);
  for (const char* name : {"tokens", "token_chain_ids", "token_res_ids"}) {
    const Json* col = o.ref.get(name);
    if (!col || (int)col->arr.size() != T) {
      lfFailJob("confidence.template.json needs " + std::to_string(T) + " entries for " + name);
    }
  }
  const Json* atoms = o.ref.get("atoms");
  if (!atoms || (int)atoms->arr.size() != h.A) {
    lfFailJob("confidence.template.json needs " + std::to_string(h.A) + " atom rows");
  }
  for (auto& row : atoms->arr) {
    // [slot, chain, residue, component, atom, element, molecule, hetero] (cpp/featurise/ofold_features.h); a row of
    // another shape was read past its end, and a number no int holds is undefined when it is cast to one
    const auto& v = row.arr;
    const auto isInt = [](const Json& j) { return j.t == Json::NUM && std::fabs(j.num) <= 2e9; };
    if (row.t != Json::ARR || v.size() < 8 || v[0].t != Json::NUM || v[1].t != Json::STR || !isInt(v[2]) || v[3].t != Json::STR ||
        v[4].t != Json::STR || v[5].t != Json::STR || !isInt(v[6]) || (v[7].t != Json::NUM && v[7].t != Json::BOOL))
      lfFailJob("ofold: bad atom row in confidence.template.json");
    // Every output path indexes plddt and atomTok by slot (not only the CIF writer). The test is on the
    // double, so NaN, negatives and fractions fail it too.
    if (!(v[0].num >= 0 && v[0].num < (double)h.A) || v[0].num != std::floor(v[0].num))
      lfFailJob("ofold: bad atom slot in confidence.template.json");
    ScoreAtom a;
    a.slot = (size_t)v[0].num; a.chain = v[1].str; a.seq = (int)v[2].num; a.res = a.comp = v[3].str; a.name = v[4].str;
    a.element = v[5].str; a.molecule = (int)v[6].num; a.het = v[7].num != 0; a.icode = ' ';
    o.atoms.push_back(a);
  }
  o.chains = scoreChains(o.atoms);
  o.isLigand.resize(T);
  o.live.resize(T);
  std::vector<float> rp((size_t)T * 3);
  std::vector<char> rl(T);
  for (int t = 0; t < T; ++t) {
    const float* f = &h.tokFeat[(size_t)t * h.FT];
    int best = 0;
    for (int k = 1; k < NTOK; ++k) if (f[k] > f[best]) best = k;
    o.isLigand[t] = CLASS_MONOMER[best] == 0;
    o.live[t] = h.tokMask[t] ? 1.f : 0.f;
    const int a = h.rep[t];
    rl[t] = a >= 0 && a < h.A && h.refMask[a];
    for (int d = 0; d < 3; ++d) rp[(size_t)t * 3 + d] = rl[t] ? h.pos[(size_t)a * 3 + d] : 0.f;
  }
  o.frame = ptm::frameMask(T, o.isLigand.data(), h.chain.data(), h.resIdx.data(), rp.data(), rl.data());
  for (int t = 0; t < T; ++t) if (!h.tokMask[t]) o.frame[t] = 0;
  o.L = ptm::layout(h.chain.data(), o.live.data(), T);
  o.contact = std::move(contact);
  return o;
}

inline OfoldScores ofoldScoresFromGpu(const Host& h, const OfoldOut& o, ConfSampleGpuOut&& gpu, const float* x) {
  OfoldScores r;
  const int T = h.T;
  r.plddt = std::move(gpu.plddt);
  int na = 0;
  for (const auto& a : o.atoms) { r.meanPlddt += r.plddt[a.slot]; ++na; }
  r.meanPlddt /= std::max(na, 1);
  r.pae = std::move(gpu.pae);
  r.term = std::move(gpu.term);

  double bp = -INFINITY, bi = -INFINITY;
  bool ptmNan = false, iptmNan = false;
  const bool multi = o.L.nc() > 1;
  for (int i = 0; i < T; ++i) {
    if (!o.frame[i]) continue;
    double sa = 0.0, si = 0.0;
    int na2 = 0, ni = 0;
    const double* grow = gpu.gterm.data() + (size_t)i * (size_t)T;
    const int ci = h.chain[i];
    for (int j = 0; j < T; ++j) {
      if (!h.tokMask[j]) continue;
      const double gij = grow[j];
      sa += gij; ++na2;
      if (h.chain[j] != ci) { si += gij; ++ni; }
    }
    if (na2) {
      const double m = sa / na2;
      if (std::isnan(m)) ptmNan = true;
      else if (m > bp) bp = m;
    }
    if (ni) {
      const double m = si / ni;
      if (std::isnan(m)) iptmNan = true;
      else if (m > bi) bi = m;
    }
  }
  r.ptm = (!ptmNan && std::isfinite(bp)) ? bp : NAN;
  r.iptm = (multi && !iptmNan && std::isfinite(bi)) ? bi : NAN;
  r.ss = { hasClash(o.atoms, o.chains, x), fractionDisordered(o.atoms, o.chains, x) };
  r.ranking = rankingScore(r.ptm, r.iptm, r.ss);
  return r;
}

struct ConfTextCache {
  std::vector<int> order;
  std::vector<std::string> contactText;
  std::string tail;
  std::vector<double> maxContact;
  std::vector<std::string> chainIds;
  int nc = 0;

  void build(const Host& h, const OfoldOut& o) {
    const int T = h.T;
    order.clear();
    order.reserve(T);
    for (const auto& v : o.ref.get("tokens")->arr) order.push_back((int)v.num);
    contactText = ofoldMatrixText(o.contact, order);

    const auto& ids = o.ref.get("token_chain_ids")->arr;
    const auto& res = o.ref.get("token_res_ids")->arr;
    tail = ",\n \"token_chain_ids\": [";
    for (int i = 0; i < T; ++i) { if (i) tail += ", "; tail += "\"" + ids[i].str + "\""; }
    tail += "],\n \"token_res_ids\": [";
    for (int i = 0; i < T; ++i) { if (i) tail += ", "; tail += std::to_string((int)res[i].num); }
    tail += "]}\n";

    nc = o.L.nc();
    chainIds.resize(nc);
    for (int t = 0; t < T; ++t) if (o.L.of[order[t]] >= 0) chainIds[o.L.of[order[t]]] = ids[t].str;

    maxContact.assign((size_t)nc * (size_t)nc, NAN);
    for (int i = 0; i < T; ++i) {
      const int a = o.L.of[i];
      if (a < 0) continue;
      for (int k = i + 1; k < T; ++k) {
        const int b = o.L.of[k];
        if (b < 0 || (a == b && std::abs(h.resIdx[i] - h.resIdx[k]) <= 6)) continue;
        double& m = maxContact[(size_t)a * (size_t)nc + (size_t)b];
        const double v = o.contact[(size_t)i * (size_t)T + (size_t)k];
        if (!(m >= v)) { m = v; maxContact[(size_t)b * (size_t)nc + (size_t)a] = v; }
      }
    }
  }
};

// Keep contact text across samples and use the same formatter for each PAE.
inline void writeOfoldConfidencesCached(
    const std::string& pdbPath, const Host& h, const OfoldOut& o, const OfoldScores& r,
    const ConfTextCache& tc) {
  const std::string stem = stemOf(pdbPath);
  const int T = h.T;

  const auto paeText = ofoldMatrixText(r.pae, tc.order);

  std::string head;
  head.reserve(o.atoms.size() * 16 + 128);
  head += "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) { if (k) head += ", "; head += "\"" + o.atoms[k].chain + "\""; }
  head += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) head += ", ";
    char b[64];
    auto e = std::to_chars(b, b + sizeof b, r.plddt[o.atoms[k].slot], std::chars_format::fixed, 2);
    head.append(b, e.ptr);
  }
  head += "],\n \"contact_probs\": ";

  FILE* f = openOut(stem + "_confidences.json", "w");
  fwrite(head.data(), 1, head.size(), f);
  for (const auto& piece : tc.contactText) fwrite(piece.data(), 1, piece.size(), f);
  const char* mid = ",\n \"pae\": ";
  fwrite(mid, 1, std::strlen(mid), f);
  for (const auto& piece : paeText) fwrite(piece.data(), 1, piece.size(), f);
  fwrite(tc.tail.data(), 1, tc.tail.size(), f);
  closeOut(f, stem + "_confidences.json");

  const int nc = tc.nc;
  const ptm::Chains cs = ptm::chainScores(r.term.data(), T, o.L, o.frame.data());
  auto num = [](double v) {
    char b[32];
    if (std::isfinite(v)) snprintf(b, sizeof b, "%.2f", v);
    else snprintf(b, sizeof b, "null");
    return std::string(b);
  };
  auto list = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (size_t a = 0; a < v.size(); ++a) s += (a ? ", " : "") + num(v[a]);
    return s + "]";
  };
  auto mat = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (int a = 0; a < nc; ++a) {
      s += a ? ", [" : "[";
      for (int b = 0; b < nc; ++b) s += (b ? ", " : "") + num(v[(size_t)a * (size_t)nc + (size_t)b]);
      s += "]";
    }
    return s + "]";
  };
  std::vector<double> chainPl(nc, 0.0), cnt(nc, 0.0), paeMin((size_t)nc * (size_t)nc, INFINITY);
  for (const auto& a : o.atoms) {
    const int t = h.atomTok[a.slot], k = o.L.of[t];
    if (k >= 0) { chainPl[k] += r.plddt[a.slot]; cnt[k] += 1.0; }
  }
  for (int k = 0; k < nc; ++k) chainPl[k] = cnt[k] ? chainPl[k] / cnt[k] : NAN;
  for (int i = 0; i < T; ++i) {
    const int a = o.L.of[i];
    if (a < 0 || !o.frame[i]) continue;
    const float* prow = r.pae.data() + (size_t)i * (size_t)T;
    for (int k = 0; k < T; ++k) {
      const int b = o.L.of[k];
      if (b < 0) continue;
      double& mn = paeMin[(size_t)a * (size_t)nc + (size_t)b];
      if ((double)prow[k] < mn) mn = (double)prow[k];
    }
  }
  std::string s = "{\n  \"chain_ids\": [";
  for (int a = 0; a < nc; ++a) s += (a ? ", \"" : "\"") + tc.chainIds[a] + "\"";
  s += "],\n  \"chain_pair_iptm\": " + mat(cs.pair) + ",\n  \"chain_pair_max_contact\": " + mat(tc.maxContact) +
       ",\n  \"chain_plddt\": " + list(chainPl) + ",\n  \"chain_ptm\": " + list(cs.ptm) + ",\n";
  if (nc > 1) s += "  \"chain_iptm\": " + list(cs.iptm) + ",\n";
  s += "  \"chain_pair_pae_min\": " + mat(paeMin) + ",\n";
  if (std::isfinite(r.iptm)) s += "  \"iptm\": " + num(r.iptm) + ",\n";
  char tailBuf[256];
  snprintf(tailBuf, sizeof tailBuf,
           "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
           r.ptm, r.ranking, r.ss.disordered, r.ss.clash ? 1.0 : 0.0, r.meanPlddt);
  s += tailBuf;
  f = openOut(stem + "_summary_confidences.json", "w");
  fwrite(s.data(), 1, s.size(), f);
  closeOut(f, stem + "_summary_confidences.json");
}

}  // namespace graph80
}  // namespace ofo

#endif  // LF_OFOLD_GRAPH_V2

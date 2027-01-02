// preg_anchor.h - Opt-in CuBeans-evolved Adaptive Temporal Anchor Compression for preG conditioning.
//
// Default OFF (-DLF_PREG_ANCHOR=0): compiles to empty inline stubs with 0 SASS kernels.
// Enable with --define=LF_PREG_ANCHOR=1 (runtime gated by --approx + haccAllowed() + !PV_HACC_OFF/HOLD).
// Formal Bean v0.5.3 spec: af3/src/bean/preg_anchor.bean
// Standalone TU:           af3/src/preg_anchor_tu.cu
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_PREG_ANCHOR
#define LF_PREG_ANCHOR 0
#endif

#if LF_PREG_ANCHOR

#include <vector>

namespace preg_anchor {

// Conservative supported noise-level count range: bounds host Gram matrices (2 * S^2 * 8 B <= 16 MiB)
// and GPU/host sketch buffer (2 * S * 1024 * 8 B <= 16 MiB). Outside [kMinS, kMaxS], ordinary window runs.
constexpr int kMinS = 16;
constexpr int kMaxS = 1024;

struct Plan {
  bool active = false;
  int S = 0, n = 0, Cc = 0, ldn = 0, ldr = 0;
  int nSlots = 0;      // 5 (4 anchor slots [0..3] + interp slot 4) or 3 (2 anchor slots [0..1] + interp slot 2)
  int batchSize = 0;   // 3 (when nSlots==5) or 2 (when nSlots==3)
  std::vector<int> anchors;         // sorted anchor step indices: 0 = a_0 < ... < a_{K-1} = S-1
  std::vector<int> stepAnchorIdx;   // step s -> anchor index j if exact/reused anchor, else -1
  std::vector<int> stepLeftIdx;     // step s -> left anchor index j (anchors[j] < s < anchors[j+1])
  std::vector<float> tNorm;         // Gram-optimal affine weight t* in [0, 1] for gNorm
  std::vector<float> tRaw;          // Gram-optimal affine weight t* in [0, 1] for gRaw
  int loadedAnc[4] = { -1, -1, -1, -1 };

  void reset() {
    active = false;
    S = n = Cc = ldn = ldr = nSlots = batchSize = 0;
    anchors.clear();
    stepAnchorIdx.clear();
    stepLeftIdx.clear();
    tNorm.clear();
    tRaw.clear();
    invalidate();
  }

  void invalidate() {
    for (int i = 0; i < 4; ++i) loadedAnc[i] = -1;
  }

  int findSlot(int ancIdx) const {
    const int nAncSlots = nSlots - 1;
    for (int i = 0; i < nAncSlots && i < 4; ++i)
      if (loadedAnc[i] == ancIdx) return i;
    return -1;
  }
};

// Sketch buffer size in bytes for buildPlan (2 * S * 1024 doubles + 256 B aligned flag).
size_t sketchBytes(int S);

// Verify all device kernels compiled cleanly for the active CUDA device (per-device cached).
bool ready();

// 1-pass Folded-Rademacher P=1024 sketch + data-driven discontinuity detection + greedy
// error-bounded anchor selection + Gram-optimal affine weights tNorm/tRaw.
// Runs outside CUDA graph capture.
// Returns cudaSuccess with out.active == false (ordinary stock fallback) on non-finite inputs,
// non-smooth schedules (K > 60% S), poor approximation, or unsupported shapes; returns any real
// CUDA failure from memset, launch, copy, or stream sync so callers propagate it via CK(...).
cudaError_t buildPlan(cudaStream_t stream,
                      const half* dCn, const half* dCondT,
                      int S, int n, int Cc, int ldn, int ldr,
                      int nSlots, uint8_t* dSketchBuf, Plan& out);

// Coalesced uint4 gather of kCount in [1..3] arbitrary anchor steps (a0, a1, a2) from
// dCn / dCondT into contiguous dCnWin / dCondTWin buffers.
cudaError_t gatherAnchors3(cudaStream_t stream,
                           const half* dCn, const half* dCondT,
                           half* dCnWin, half* dCondTWin,
                           int a0, int a1, int a2, int kCount, size_t perLevel);

// Fused streaming FP32-accumulated 2-anchor affine interpolation covering both gNorm and gRaw
// in one launch, with live-masked bitwise NaN/Inf detection into pvOvf.
cudaError_t lerp2Fused(cudaStream_t stream,
                       const half* gNBase, const half* gRBase,
                       size_t elemsN, size_t elemsR,
                       int slotA, int slotB, int slotOut,
                       float tN, float tR,
                       unsigned* pvOvf);

}  // namespace preg_anchor

#endif

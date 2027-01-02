// tri_quad.h - Self-Certifying Exact-Weight (w_k = 1.0, zero token mixing)
// Strided-k Quadrature Triangle Contraction (LF_TRI_QUAD=0, default OFF, --approx=2 --spatt, sm_80+).
//
// Formal Bean spec: af3/src/bean/tri_quad.bean
// Standalone TU:    af3/src/tri_quad_tu.cu
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRI_QUAD
#define LF_TRI_QUAD 0
#endif

// Max 64-pixel probe LayerNorm relative error threshold in thousandths (60 = 0.060).
#ifndef LF_TRI_QUAD_EPS_MILLE
#define LF_TRI_QUAD_EPS_MILLE 60
#endif

// Maximum allowed stride S in {2, 4, 8, 16}.
#ifndef LF_TRI_QUAD_MAX_S
#define LF_TRI_QUAD_MAX_S 16
#endif

// Minimum live token length n to activate strided-k quadrature.
#ifndef LF_TRI_QUAD_MIN_N
#define LF_TRI_QUAD_MIN_N 512
#endif

// Max fraction of total card memory (cardBytes() / DIV) allowed for the fold-level pack buffer.
#ifndef LF_TRI_QUAD_MEM_DIV
#define LF_TRI_QUAD_MEM_DIV 16
#endif

#if LF_TRI_QUAD

namespace triquad {

inline constexpr const char* workKey = "triquad.ws";
inline constexpr int MAX_SLOTS = 256;

#ifndef LF_TLS
#define LF_TLS
#endif

struct Slot {
  uint64_t jobGen;
  int np;
  int nLive;
  int C;
  bool outgoing;
  int stride;
};

struct State {
  uint64_t jobGen = 0;
  bool foldOn = false;
  bool passOn = false;
  int nLive = 0;
  int np = 0;
  int C = 0;
  int passIdx = 0;
  int callIdx = 0;
  int capIdx = 0;
  Slot slots[MAX_SLOTS];
  // Per-fold telemetry (eager passes)
  int cntS1 = 0, cntS2 = 0, cntS4 = 0, cntS8 = 0, cntS16 = 0;
};

inline LF_TLS State ST{};
inline LF_TLS bool modelOn = false;

inline bool eligible(int cc, int nLive, int np, size_t cs, int C) {
  return cc >= 80 && C == 128 && nLive >= LF_TRI_QUAD_MIN_N && np >= nLive &&
         (np % 16) == 0 && cs == (size_t)np * (size_t)np;
}

inline size_t scratchBytes(int np, int nLive, int C) {
  // Layout inside workBuf:
  //   [0 .. 1024):         pixErr (4 * 64 floats = 1024 B)
  //   [1024 .. 164864):    prbScr (64 * 5 * 128 floats = 163840 B)
  //   [164864 .. +half):   pA (C * np * ksPad(2) * 2 B)
  //   [+half .. +2*half):  pB (C * np * ksPad(2) * 2 B)
  const int kExact2 = (nLive + 1) / 2;
  const int ksPad2 = (kExact2 + 7) & ~7;
  const size_t hdr = 1024u + 64u * 5u * 128u * sizeof(float);
  const size_t one = ((size_t)C * (size_t)np * (size_t)ksPad2 * 2u + 255u) & ~size_t(255);
  return hdr + 2u * one;
}

bool ready();
void beginFold(int nLive, int np, int C, bool enable);
void beginPass(int pass, int lastPass);
void endFold();
void forget();

// Attempts self-certifying strided-k contraction for triContractBf16.
// Returns true if executed (stride > 1), false to fall back cleanly to stock dense cublasLtMatmul.
bool tryRun(cudaStream_t stream, bool outgoing, int np, size_t cs, int C, float alpha,
            const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
            unsigned char* workBuf, size_t workBytes, unsigned* pvOvf);

}  // namespace triquad

#endif

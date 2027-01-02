#pragma once
#include <cstdint>

#ifndef LF_AF2_COLTR90_E8HACC
#define LF_AF2_COLTR90_E8HACC 1
#endif
#if LF_AF2_COLTR90_E8HACC != 0 && LF_AF2_COLTR90_E8HACC != 1
#error "LF_AF2_COLTR90_E8HACC must be 0 or 1"
#endif

#if LF_AF2_COLTR90_E8HACC
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef LF_AF2_LASTROUND
#define LF_AF2_LASTROUND 1
#endif

namespace coltr90_e8 {

struct Params {
  CUtensorMap tm_o;     // O8 e4m3 [rows][256]: box {128, 64, 1}, SW128B
  CUtensorMap tm_msa;   // msa bf16 [rows][256]: box {64, 64, 1}, SW128B (load & store)
  CUtensorMap tm_wo;    // Wo K-major e4m3 [256 n][256 k]: box {128, 256, 1}, SW128B
  CUtensorMap tm_w1;    // W1 K-major e4m3 [1024 n][256 k]: box {128, 128, 1}, SW128B
  CUtensorMap tm_w2;    // W2 K-major e4m3 (K-permuted) [256 n][1024 k]: box {128, 256, 1}, SW128B
  const float* bo;      // [256] ColAttn output bias
  const float* lnS;     // [256] transition input LN scale
  const float* lnO;     // [256] transition input LN offset
  const float* b1;      // [1024] transition1 bias
  const float* b2;      // [256] transition2 bias
  unsigned* pvOvf;      // FP16 accum overflow sentinel
  float outScale;       // wo.inv / msa90::OUT_E8_SCALE
  float s1m;            // (w1.inv / f8m::XN_SCALE) * E8_MID_SCALE
  float s2;             // w2.inv / E8_MID_SCALE
  float midScale;       // msatr90_3wg::E8_MID_SCALE (4.f)
  long long rows;
  int tiles;
  int full, units;      // set by launcher (64-row units, whole rounds)
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_launchE8Hacc(const Params*, int, cudaStream_t) {
  std::fprintf(stderr, "coltr90_e8::tu_launchE8Hacc requires an sm_90a image\n");
  std::exit(1);
}
#else
void tu_launchE8Hacc(const Params* p, int sms, cudaStream_t stream);
#endif

}  // namespace coltr90_e8
#endif

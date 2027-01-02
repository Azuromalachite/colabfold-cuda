// colpack16_90.h - Hopper (sm_90a) 0-ULP exact 16-bit packed contiguous MSA Column Attention (LF_AF2_COLPACK16).
//   1. qkvg90ColPackK:        weight-resident (128 KiB DIRECT-permuted W) 2-WG BM=128 FP32-accum FP16 QKVG ->
//                             contiguous [col, h] 96 KiB [Q16_sw64 | K16_sw64 | V16_sw64] + 32 KiB [G16_lin]
//                             via direct coalesced uint4 stores (197,760 <= 232,448 B SMEM, 0 spills, 0 C751x).
//   2. colFlash90F16PackK_F32: 5-WG (1 TMA prod + 4 consumers) 2-slot single 96 KiB 1D bulk TMA load,
//                             exact FP32-accum m64n40k16.f32.f16.f16 + overlapped QK(t+1)/ex2/PV(0..3) +
//                             exact ex2.approx.f16x2 + early cp.async G16 + tanh.approx.f32 gate +
//                             3D TMA bulk store BF16 O (231,552 <= 232,448 B SMEM, 0 spills, 0 C751x).
// Exact 16-bit only. Default 2 packs 508 or 512 live rows. 1 allows 64 to 512, 0 disables.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <algorithm>
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif

#ifndef LF_AF2_COLPACK16
#define LF_AF2_COLPACK16 2
#endif
#if LF_AF2_COLPACK16 < 0 || LF_AF2_COLPACK16 > 2
#error "LF_AF2_COLPACK16 must be 0, 1 or 2"
#endif

namespace colpack16 {

constexpr int MIN_ROWS = 64;
constexpr int MAX_ROWS = 512;
inline constexpr bool acceptsRows(int rowsN) {
  // Both measured shapes use eight tiles. Only 508 needs padding.
  return LF_AF2_COLPACK16 == 2 ? (rowsN == 508 || rowsN == 512) :
         LF_AF2_COLPACK16 == 1 && rowsN >= MIN_ROWS && rowsN <= MAX_ROWS;
}

#if LF_AF2_COLPACK16

struct QkvgColPack16Params {
  CUtensorMap mx;          // xn16 [L, N, 256] fp16 -> {256, N, L} SW128B, box {64, 64, 1}
  CUtensorMap mw;          // wk   [1024, 256] fp16 -> {256, 1024, 1} SW128B, box {64, 256, 1}
  const half* bias;        // [1024] FP16 bias (biasFor(..., true))
  uint8_t* qkvPack;        // [L * 8, 3 * KT * 4096]
  uint8_t* gPack;          // [L * 8, KT * 4096]
  int L, N, KT, totalKT;
  int tiles, ctasPerGrp;
  int secBytes, itemBytes; // secBytes = KT * 4096, itemBytes = 3 * secBytes
  float qScale;            // scale * LOG2E
};

struct ColFlashF16ExactParams {
  CUtensorMap mo;          // out [N, L, 256] bf16 -> {256, L, N} SWIZZLE_NONE, box {32, 1, 64}
  const uint8_t* qkvPack;  // [L * 8, 3 * KT * 4096]
  const uint8_t* gPack;    // [L * 8, KT * 4096]
  int L, N, KT, items;
  int secBytes, itemBytes; // secBytes = KT * 4096, itemBytes = 3 * secBytes
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline bool tu_ready(cudaStream_t) { return false; }
inline void tu_launchQkvgColPack16(const QkvgColPack16Params*, int, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1);
}
inline void tu_launchColFlashF16Exact(const ColFlashF16ExactParams*, int, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1);
}
#else
bool tu_ready(cudaStream_t stream);
void tu_launchQkvgColPack16(const QkvgColPack16Params* p, int sms, cudaStream_t stream);
void tu_launchColFlashF16Exact(const ColFlashF16ExactParams* p, int sms, cudaStream_t stream);
#endif

#if !defined(LF_COLPACK16_90_TU)

inline bool on() {
  static const bool hw = hopperKernels();
  return hw && !lfmath::allowApprox() && !f8m::on();
}

inline int smCount() {
  static LF_TLS int lastDev = -1;
  static LF_TLS int sms = 0;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  if (dev != lastDev) {
    int s = 0;
    if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    sms = s;
    lastDev = dev;
  }
  return sms;
}

inline size_t bufBytes(int L, int N) {
  const int KT = (N + 63) / 64;
  return (size_t)L * 8u * (size_t)(4 * KT * 4096);
}

inline bool wantTrans(bool msaOnes, int rowsN, size_t rows, int L, int C, int Wp, int H, int D, bool roomOk) {
  return on() && msaOnes && roomOk && C == 256 && Wp == 256 && H == 8 && D == 32 &&
         acceptsRows(rowsN) && L >= 1 &&
         rows > 2048 && rows <= (size_t)0x7fffffff && smCount() >= 4 && tu_ready(STREAM);
}

inline bool canRun(bool msaOnes, int C, int Wp, int H, int D, int rowsN, int L) {
  return on() && msaOnes && C == 256 && Wp == 256 && H == 8 && D == 32 &&
         acceptsRows(rowsN) && L >= 1 && smCount() >= 4 && tu_ready(STREAM);
}

inline void warm(const half* wQkvg, const float* qkvgBias) {
  if (!on() || !wQkvg) return;
  if (!tu_ready(STREAM)) return;
  (void)ptc::kMajor(wQkvg, 256, 1024);
  if (qkvgBias) (void)biasFor(qkvgBias, 1024, true);
}

inline bool run(const half* xn16, const half* wQkvg, const float* qkvgBias,
                uint8_t* colBuf, __nv_bfloat16* out, int L, int N, float scale) {
  if (!xn16 || !wQkvg || !colBuf || !out) return false;
  if ((((uintptr_t)xn16 | (uintptr_t)colBuf | (uintptr_t)out) & 15u) != 0u) return false;
  const int sms = smCount();
  if (sms < 4 || !tu_ready(STREAM)) return false;

  constexpr float kLog2E = 1.44269504088896340736f;
  const int KT = (N + 63) / 64;
  const int totalKT = L * KT;
  const int tiles = (totalKT + 1) / 2;
  const int secBytes = KT * 4096;
  const int itemBytes = 3 * secBytes;
  const size_t qkvBytes = (size_t)L * 8u * (size_t)itemBytes;
  uint8_t* qkvPack = colBuf;
  uint8_t* gPack = colBuf + qkvBytes;

  const half* wk = ptc::kMajor(wQkvg, 256, 1024);
  const half* bias16 = qkvgBias ? reinterpret_cast<const half*>(biasFor(qkvgBias, 1024, true)) : nullptr;

  QkvgColPack16Params qp{};
  qp.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, xn16,
                     { 256ull, (uint64_t)N, (uint64_t)L },
                     { 256ull * 2ull, (uint64_t)N * 256ull * 2ull },
                     { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wk,
                     { 256ull, 8ull, 128ull },
                     { 256ull * 2ull, 8ull * 256ull * 2ull },
                     { 64u, 2u, 32u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.bias = bias16;
  qp.qkvPack = qkvPack;
  qp.gPack = gPack;
  qp.L = L; qp.N = N; qp.KT = KT; qp.totalKT = totalKT;
  qp.tiles = tiles; qp.ctasPerGrp = std::min(tiles, sms / 4);
  qp.secBytes = secBytes; qp.itemBytes = itemBytes;
  qp.qScale = scale * kLog2E;
  tu_launchQkvgColPack16(&qp, sms, STREAM);
  CK(cudaGetLastError());

  ColFlashF16ExactParams fp{};
  fp.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out,
                     { 256ull, (uint64_t)L, (uint64_t)N },
                     { 256ull * 2ull, (uint64_t)L * 256ull * 2ull },
                     { 32u, 1u, 64u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  fp.qkvPack = qkvPack;
  fp.gPack = gPack;
  fp.L = L; fp.N = N; fp.KT = KT; fp.items = L * 8;
  fp.secBytes = secBytes; fp.itemBytes = itemBytes;
  tu_launchColFlashF16Exact(&fp, sms, STREAM);
  CK(cudaGetLastError());
  return true;
}

inline __nv_bfloat16* runScratch(const half* xn16, const half* wQkvg, const float* qkvgBias,
                                 uint8_t* colBuf, __nv_bfloat16* out, int L, int N, float scale) {
  return run(xn16, wQkvg, qkvgBias, colBuf, out, L, N, scale) ? out : nullptr;
}

#endif  // !defined(LF_COLPACK16_90_TU)
#else   // !LF_AF2_COLPACK16
inline constexpr bool on() { return false; }
inline constexpr size_t bufBytes(int, int) { return 0; }
inline constexpr bool wantTrans(bool, int, size_t, int, int, int, int, int, bool) { return false; }
inline constexpr bool canRun(bool, int, int, int, int, int, int) { return false; }
inline void warm(const half*, const float*) {}
inline __nv_bfloat16* runScratch(const half*, const half*, const float*, uint8_t*, __nv_bfloat16*, int, int, float) { return nullptr; }
#endif  // LF_AF2_COLPACK16

}  // namespace colpack16

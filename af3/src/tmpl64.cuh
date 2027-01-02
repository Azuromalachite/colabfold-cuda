#pragma once
#include "kshard.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <algorithm>

#ifndef TMPL64_PDL_WAIT
#ifdef PDL_WAIT
#define TMPL64_PDL_WAIT() PDL_WAIT()
#define TMPL64_PDL_TRIGGER() PDL_TRIGGER()
#else
#define TMPL64_PDL_WAIT() do {} while (0)
#define TMPL64_PDL_TRIGGER() do {} while (0)
#endif
#endif

namespace tmpl64 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TMPL64 1
#else
#define LF_TMPL64 0
#endif

constexpr int C = 64;
constexpr int KS = C / 16;  // 4
constexpr float LOG2E_F = 1.4426950408889634f;

#ifndef TMPL64_DEVI
#define TMPL64_DEVI __device__ __forceinline__
#endif

#if LF_TMPL64

// ---- PTX / Hopper sm_90a primitives ----
TMPL64_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TMPL64_DEVI void barInit(uint64_t* b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory"); }
TMPL64_DEVI void barExpect(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory"); }
TMPL64_DEVI void barWait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nL_WAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra L_WAIT_%=;\n}\n"
               :: "r"(su(b)), "r"(ph) : "memory");
}
TMPL64_DEVI void barSync(int id) { asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(id) : "memory"); }
TMPL64_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TMPL64_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
TMPL64_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
TMPL64_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
TMPL64_DEVI void pfTmap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }

TMPL64_DEVI void tma3Load(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TMPL64_DEVI void tma3Store(const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// K-major, 128B swizzle descriptor: rows of 128B, 8-row groups 1024B apart
TMPL64_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
TMPL64_DEVI uint32_t swz128(uint32_t row, uint32_t colB) { return row * 128u + (colB ^ ((row & 7u) << 4)); }
TMPL64_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
TMPL64_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TMPL64_DEVI float sigmF(float x) {
  float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
TMPL64_DEVI uint32_t packH2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
TMPL64_DEVI uint32_t packB2(float lo, float hi) {
  return cvtBf16x2(hi, lo);
}
TMPL64_DEVI void fenceR4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
TMPL64_DEVI void fenceR16(uint32_t (&d)[16]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
                    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]) :: "memory");
}
TMPL64_DEVI void fenceF32(float (&d)[32]) {
  asm volatile("" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                    "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                    "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                    "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]) :: "memory");
}
TMPL64_DEVI void fenceF4(float (&d)[4]) {
  asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) :: "memory");
}

// Register-A m64n64k16.f32.f16.f16
template <int OFF, int SD>
TMPL64_DEVI void mmaRS64F(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}

// Register-A m64n64k16.f32.bf16.bf16 (overflow-free transition W2 even at hidden > 65,504!)
template <int OFF, int SD>
TMPL64_DEVI void mmaRS64F_bf16(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int BLK>
TMPL64_DEVI void chain64F_bf16(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64F_bf16<BLK * 8192 +  0, 0>(acc, fa[0], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 32, 1>(acc, fa[1], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 64, 1>(acc, fa[2], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 96, 1>(acc, fa[3], lo, hi);
}
template <int BLK>
TMPL64_DEVI void chain64F_bf16_add(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64F_bf16<BLK * 8192 +  0, 1>(acc, fa[0], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 32, 1>(acc, fa[1], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 64, 1>(acc, fa[2], lo, hi);
  mmaRS64F_bf16<BLK * 8192 + 96, 1>(acc, fa[3], lo, hi);
}

// Register-A m64n64k16.f16.f16.f16
template <int OFF, int SD>
TMPL64_DEVI void mmaRS64H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}

// Register-A m64n8k16.f32.f16.f16 (4-head bias)
template <int OFF, int SD>
TMPL64_DEVI void mmaRS8F(float (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}

// Shared-A x Shared-B m64n64k16.f32.f16.f16 (for gathered @ Wout, zero register-A load!)
template <int OFFA, int OFFB, int SD>
TMPL64_DEVI void mmaSS64F(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(alo),"r"(ahi),"r"(blo),"r"(bhi),"n"(OFFA >> 4),"n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(alo),"r"(ahi),"r"(blo),"r"(bhi),"n"(OFFA >> 4),"n"(OFFB >> 4));
  }
}

template <int BLK>
TMPL64_DEVI void chain64F(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64F<BLK * 8192 +  0, 0>(acc, fa[0], lo, hi);
  mmaRS64F<BLK * 8192 + 32, 1>(acc, fa[1], lo, hi);
  mmaRS64F<BLK * 8192 + 64, 1>(acc, fa[2], lo, hi);
  mmaRS64F<BLK * 8192 + 96, 1>(acc, fa[3], lo, hi);
}
template <int BLK>
TMPL64_DEVI void chain64F_add(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64F<BLK * 8192 +  0, 1>(acc, fa[0], lo, hi);
  mmaRS64F<BLK * 8192 + 32, 1>(acc, fa[1], lo, hi);
  mmaRS64F<BLK * 8192 + 64, 1>(acc, fa[2], lo, hi);
  mmaRS64F<BLK * 8192 + 96, 1>(acc, fa[3], lo, hi);
}
template <int BLK>
TMPL64_DEVI void chain64H(uint32_t (&acc)[16], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64H<BLK * 8192 +  0, 0>(acc, fa[0], lo, hi);
  mmaRS64H<BLK * 8192 + 32, 1>(acc, fa[1], lo, hi);
  mmaRS64H<BLK * 8192 + 64, 1>(acc, fa[2], lo, hi);
  mmaRS64H<BLK * 8192 + 96, 1>(acc, fa[3], lo, hi);
}
TMPL64_DEVI void chain8F(float (&ab)[4], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS8F< 0, 0>(ab, fa[0], lo, hi);
  mmaRS8F<32, 1>(ab, fa[1], lo, hi);
  mmaRS8F<64, 1>(ab, fa[2], lo, hi);
  mmaRS8F<96, 1>(ab, fa[3], lo, hi);
}
TMPL64_DEVI void chainSS64F(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  mmaSS64F< 0,  0, 0>(acc, alo, ahi, blo, bhi);
  mmaSS64F<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mmaSS64F<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mmaSS64F<96, 96, 1>(acc, alo, ahi, blo, bhi);
}

// ---- Register-level LayerNorm helpers ----
// Normalizes raw bf16x2 fragments `fa[4][4]` in-place into f16x2 fragments `fa[4][4]`
TMPL64_DEVI void lnFragsInPlace(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int q) {
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  const float mA = sa * (1.f / 64.f), mB = sb * (1.f / 64.f);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float rA = rsqrtf(va * (1.f / 64.f) + 1e-5f), rB = rsqrtf(vb * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = *reinterpret_cast<const float2*>(sG + k0),     c0 = *reinterpret_cast<const float2*>(sB + k0);
    const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
    fa[ks][0] = packH2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = packH2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = packH2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = packH2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}

// Load 64x64 bf16 [pos][ch] (128B swizzle at `src`) via ldmatrix.x4 and LN -> f16 fragments fa[4][4]
TMPL64_DEVI void loadLn64(uint32_t (&fa)[KS][4], uint32_t src, const float* sG, const float* sB, int wiw, int lane, int q) {
  const int m = lane >> 3, r8 = lane & 7;
  const int row = 16 * wiw + 8 * (m & 1) + r8;
  const uint32_t swzRow = (uint32_t)(row & 7);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t ch = (uint32_t)(2 * ks + (m >> 1));
    const uint32_t addr = src + (uint32_t)row * 128u + ((ch ^ swzRow) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(addr) : "memory");
  }
  lnFragsInPlace(fa, sG, sB, q);
}

// Load 64x64 bf16 [ch][pos] (channel-major, 128B swizzle at `src`) via ldmatrix.x4.trans and LN -> f16 fragments fa[4][4]
TMPL64_DEVI void loadProdLn64(uint32_t (&fa)[KS][4], uint32_t src, const float* sG, const float* sB, int wiw, int lane, int q) {
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t chunk = (uint32_t)(2 * wiw + (m & 1));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t ch = (uint32_t)(16 * ks + 8 * (m >> 1) + r8);
    const uint32_t addr = src + ch * 128u + ((chunk ^ (ch & 7u)) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(addr) : "memory");
  }
  lnFragsInPlace(fa, sG, sB, q);
}

// Transpose 64x64 f32 acc (rows=pos, cols=ch) gated by gAcc (p*sigm(g)), masking pos >= n to 0,
// into channel-major [64 ch][64 pos] bf16 (128B swizzle at `dst`) via 4x stmatrix.m8n8.x4.trans!
TMPL64_DEVI void storeTransPlaneBf16(uint32_t dst, const float (&pAcc)[32], const float (&gAcc)[32],
                                     int pos0, int n, int wiw, int lane, int g) {
  const bool ok0 = (pos0 + 16 * wiw + g) < n;
  const bool ok1 = (pos0 + 16 * wiw + g + 8) < n;
  const int m = lane >> 3, r8 = lane & 7;
  const uint32_t chunk = (uint32_t)(2 * wiw + (m & 1));
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int nb0 = 2 * kb, nb1 = 2 * kb + 1;
    uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
    if (ok0) {
      v0 = packB2(pAcc[4 * nb0 + 0] * sigmF(gAcc[4 * nb0 + 0]), pAcc[4 * nb0 + 1] * sigmF(gAcc[4 * nb0 + 1]));
      v2 = packB2(pAcc[4 * nb1 + 0] * sigmF(gAcc[4 * nb1 + 0]), pAcc[4 * nb1 + 1] * sigmF(gAcc[4 * nb1 + 1]));
    }
    if (ok1) {
      v1 = packB2(pAcc[4 * nb0 + 2] * sigmF(gAcc[4 * nb0 + 2]), pAcc[4 * nb0 + 3] * sigmF(gAcc[4 * nb0 + 3]));
      v3 = packB2(pAcc[4 * nb1 + 2] * sigmF(gAcc[4 * nb1 + 2]), pAcc[4 * nb1 + 3] * sigmF(gAcc[4 * nb1 + 3]));
    }
    const uint32_t ch = (uint32_t)(16 * kb + 8 * (m >> 1) + r8);
    const uint32_t addr = dst + ch * 128u + ((chunk ^ (ch & 7u)) << 4);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
  }
}

// Helper: store 4-head bias (x LOG2E once, inline zero-pad to p.stride)
template <bool TR, bool SWAP>
TMPL64_DEVI void storeBias4(half* bias, const float (&ab)[4], int row, int pos0, int n, int stride, int wiw, int g, int q) {
  if (q < 2) {
    const int jA = pos0 + 16 * wiw + g;
    const int jB = jA + 8;
    if constexpr (!TR || SWAP) {
      if (jA < stride) {
        const float s0 = (jA < n) ? (LOG2E_F * ab[0]) : 0.f;
        const float s1 = (jA < n) ? (LOG2E_F * ab[1]) : 0.f;
        bias[((size_t)(2 * q)     * n + row) * stride + jA] = __float2half_rn(s0);
        bias[((size_t)(2 * q + 1) * n + row) * stride + jA] = __float2half_rn(s1);
      }
      if (jB < stride) {
        const float s2 = (jB < n) ? (LOG2E_F * ab[2]) : 0.f;
        const float s3 = (jB < n) ? (LOG2E_F * ab[3]) : 0.f;
        bias[((size_t)(2 * q)     * n + row) * stride + jB] = __float2half_rn(s2);
        bias[((size_t)(2 * q + 1) * n + row) * stride + jB] = __float2half_rn(s3);
      }
    } else {
      if (jA < n) {
        bias[((size_t)(2 * q)     * n + jA) * stride + row] = __float2half_rn(LOG2E_F * ab[0]);
        bias[((size_t)(2 * q + 1) * n + jA) * stride + row] = __float2half_rn(LOG2E_F * ab[1]);
        if (row == n - 1) {
          for (int jp = n; jp < stride; ++jp) {
            bias[((size_t)(2 * q)     * n + jA) * stride + jp] = __float2half_rn(0.f);
            bias[((size_t)(2 * q + 1) * n + jA) * stride + jp] = __float2half_rn(0.f);
          }
        }
      }
      if (jB < n) {
        bias[((size_t)(2 * q)     * n + jB) * stride + row] = __float2half_rn(LOG2E_F * ab[2]);
        bias[((size_t)(2 * q + 1) * n + jB) * stride + row] = __float2half_rn(LOG2E_F * ab[3]);
        if (row == n - 1) {
          for (int jp = n; jp < stride; ++jp) {
            bias[((size_t)(2 * q)     * n + jB) * stride + jp] = __float2half_rn(0.f);
            bias[((size_t)(2 * q + 1) * n + jB) * stride + jp] = __float2half_rn(0.f);
          }
        }
      }
    }
  }
}

// Helper: stage 64x64 f32 acc as half into 128B-swizzled sY and TMA store to 3D {256, n, n}
TMPL64_DEVI void stageStoreQkvgF(uint8_t* sY, uint32_t sYu, const CUtensorMap* mo, int blk, int pos0, int row,
                                 float (&acc)[32], uint32_t rl, int q, int wg, bool issuer) {
  fenceF32(acc);
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
    *reinterpret_cast<uint32_t*>(sY + off)        = packH2(acc[4 * nb + 0], acc[4 * nb + 1]);
    *reinterpret_cast<uint32_t*>(sY + off + 1024) = packH2(acc[4 * nb + 2], acc[4 * nb + 3]);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  barSync(1 + wg);
  if (issuer) {
    tma3Store(mo, sYu, blk * 64, pos0, row);
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
}

// Helper: run QKVG (4x64) + bias (4) from register-A `fa[4][4]` into mo + bias (exact FP32 accum)
// Optional `onSpFree()` callback fires right after Q commits and the second `wait_group.read 1` completes
// (only Q may still be in flight, so prior sP store is guaranteed finished -> overlap next tile TMA!)
template <bool TR, bool SWAP, class OnSpFree>
TMPL64_DEVI void runQkvgBiasFromFa(const uint32_t (&fa)[KS][4], uint8_t* sY0, uint8_t* sY1, uint32_t sY0u, uint32_t sY1u,
                                   const CUtensorMap* mo, half* bias, int row, int pos0, int n, int stride,
                                   uint32_t wlo, uint32_t whi, uint32_t blo, uint32_t bhi,
                                   uint32_t rl, int wiw, int g, int q, int wg, bool issuer, OnSpFree onSpFree) {
  float accA[32], accB[32], ab[4];
  wgFence();
  chain64F<0>(accA, fa, wlo, whi); wgCommit();
  wgFence();
  chain64F<1>(accB, fa, wlo, whi); wgCommit();
  wgWait1();
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
  barSync(1 + wg);
  stageStoreQkvgF(sY0, sY0u, mo, 0, pos0, row, accA, rl, q, wg, issuer);

  wgFence();
  chain64F<2>(accA, fa, wlo, whi); wgCommit();
  wgWait1();
  if (issuer) {
    asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    onSpFree();
  }
  barSync(1 + wg);
  stageStoreQkvgF(sY1, sY1u, mo, 1, pos0, row, accB, rl, q, wg, issuer);

  wgFence();
  chain64F<3>(accB, fa, wlo, whi); wgCommit();
  wgWait1();
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
  barSync(1 + wg);
  stageStoreQkvgF(sY0, sY0u, mo, 2, pos0, row, accA, rl, q, wg, issuer);

  wgFence();
  chain8F(ab, fa, blo, bhi); wgCommit();
  wgWait1();
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
  barSync(1 + wg);
  stageStoreQkvgF(sY1, sY1u, mo, 3, pos0, row, accB, rl, q, wg, issuer);

  wgWait0();
  fenceF4(ab);
  storeBias4<TR, SWAP>(bias, ab, row, pos0, n, stride, wiw, g, q);
}
#endif  // LF_TMPL64

// ============================================================================
// Weight packing kernels (original unpadded layouts -> resident 128B-friendly K-major)
// ============================================================================
// Pack [64, 64] (in, out) -> K-major [64 out][64 in]
__global__ void packKMajor64K(const half* __restrict__ src, half* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 64 * 64) return;
  const int o = e >> 6, k = e & 63;
  dst[e] = src[k * 64 + o];
}
#else
;
#endif
// Pack TriIn Wp[64, 128] + Wgate[64, 128] (interleaved 2c / 2c+1) -> K-major [256][64]:
//   [0..63] = Wp even (a), [64..127] = Wg even (ga), [128..191] = Wp odd (b), [192..255] = Wg odd (gb)
__global__ void packTriPg64K(const half* __restrict__ wp, const half* __restrict__ wg, half* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 256 * 64) return;
  const int n = e >> 6, k = e & 63;
  const int blk = n >> 6, c = n & 63;
  const int col = 2 * c + (blk >> 1);
  dst[e] = (blk & 1) ? wg[k * 128 + col] : wp[k * 128 + col];
}
#else
;
#endif
// Pack Q, K, V, G (Q, K, G are (out, in) [64, 64]; V is (in, out) [64, 64]) -> K-major [256][64]
__global__ void packQkvg64K(const half* __restrict__ wq, const half* __restrict__ wk,
                            const half* __restrict__ wv, const half* __restrict__ wg, half* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 256 * 64) return;
  const int n = e >> 6, k = e & 63;
  const int blk = n >> 6, o = n & 63;
  if      (blk == 0) dst[e] = wq[o * 64 + k];
  else if (blk == 1) dst[e] = wk[o * 64 + k];
  else if (blk == 2) dst[e] = wv[k * 64 + o];
  else               dst[e] = wg[o * 64 + k];
}
#else
;
#endif
// Pack pairBiasProjection [64, 4] (in, out) -> K-major [8][64] (rows 4..7 zero)
__global__ void packBias64K(const half* __restrict__ wb, half* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 8 * 64) return;
  const int h = e >> 6, k = e & 63;
  dst[e] = (h < 4) ? wb[k * 4 + h] : __float2half_rn(0.f);
}
#else
;
#endif
// Pack transition1 [64, 256] (in, [a0..127 | b0..127]) -> K-major [256][64]:
//   [0..63]=a[0..63], [64..127]=b[0..63], [128..191]=a[64..127], [192..255]=b[64..127]
__global__ void packTransW1_64K(const half* __restrict__ w1, half* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 256 * 64) return;
  const int n = e >> 6, k = e & 63;
  const int blk = n >> 6, c = n & 63;
  const int col = (blk == 0) ? c : (blk == 1) ? (128 + c) : (blk == 2) ? (64 + c) : (192 + c);
  dst[e] = w1[k * 256 + col];
}
#else
;
#endif
// Pack transition2 [128, 64] (in, out) -> two K-major BF16 slabs [2][64 out][64 k]:
//   slab 0: k = 0..63, slab 1: k = 64..127 (BF16 matches m64n64k16.f32.bf16.bf16 -> overflow-free!)
__global__ void packTransW2_64K(const half* __restrict__ w2, __nv_bfloat16* __restrict__ dst)
#if LF_OWN(1)
{
  const int e = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 2 * 64 * 64) return;
  const int sl = e >> 12, rem = e & 4095, o = rem >> 6, k = rem & 63;
  dst[e] = __float2bfloat16(__half2float(w2[(sl * 64 + k) * 64 + o]));
}
#else
;
#endif

// ============================================================================
// Proof Kernel #0: gin64K (standalone LN -> QKVG + bias, exact FP32 accum)
// ============================================================================
struct Gin64Params {
  CUtensorMap mp, mo, mw, mwb;
  const float *gamma, *beta;
  half* bias;
  int n, stride, tilesRow, tiles;
};

template <int R = 3, int NST = 2>
struct Gin64Lay {
  static constexpr int P_STG = 8192, Y_STG = 8192;
  static constexpr int P_O = 0, Y_O = R * NST * P_STG;
  static constexpr int W_O = Y_O + R * 2 * Y_STG, WB_O = W_O + 32768;
  static constexpr int GB_O = WB_O + 1024, BAR_O = GB_O + 2 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST, bool TR, bool SWAP>
__global__ void __launch_bounds__(R * 128, 1) gin64K(const __grid_constant__ Gin64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = Gin64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWb = smem + L::WB_O;
  float* sG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sB = sG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  if (tid == 0) {
    pfTmap(&p.mp); pfTmap(&p.mo); pfTmap(&p.mw); pfTmap(&p.mwb);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768 + 1024);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sW) + b * 8192, &p.mw, wBar, 0, b * 64, 0);
    tma3Load(su(sWb), &p.mwb, wBar, 0, 0, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueP = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    const uint32_t dst = su(smem) + L::P_O + (uint32_t)s * L::P_STG;
    barExpect(full + s, L::P_STG);
    if constexpr (!TR) tma3Load(dst, &p.mp, full + s, 0, pos0, row);
    else               tma3Load(dst, &p.mp, full + s, 0, row, pos0);
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueP(k);

  const uint64_t dw = desc128(su(sW)), dwb = desc128(su(sWb));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32), blo = (uint32_t)dwb, bhi = (uint32_t)(dwb >> 32);
  uint8_t* sY0 = smem + L::Y_O + (wg * 2) * L::Y_STG;
  uint8_t* sY1 = sY0 + L::Y_STG;
  const uint32_t sY0u = su(sY0), sY1u = su(sY1), rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));
    uint32_t fa[KS][4];
    loadLn64(fa, su(smem) + L::P_O + (uint32_t)s * L::P_STG, sG, sB, wiw, lane, q);
    barSync(1 + wg);
    if (issuer && k + NST < nIter) issueP(k + NST);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    runQkvgBiasFromFa<TR, SWAP>(fa, sY0, sY1, sY0u, sY1u, &p.mo, p.bias, row, pos0, p.n, p.stride,
                                wlo, whi, blo, bhi, rl, wiw, g, q, wg, issuer, [] {});
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Kernel #1: tin64K — TriOut (or standalone TriIn) LN -> a, b [64][Lp][Lp] bf16
//   Zero-pads BOTH j >= n (inline) AND i >= n (tiles loop row = 0..Lp-1, skipping mp load when row >= n)!
// ============================================================================
struct Tin64Params {
  CUtensorMap mp;      // pair bf16 {64, n, n}
  CUtensorMap ma, mb;  // planes bf16 {Lp, Lp, 64}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mw;      // packed W_pg K-major half {64, 256, 1}, box {64, 64, 1}, 128B swizzle
  const float *gamma, *beta;
  int n, Lp, tilesRow, tiles;  // tilesRow = (Lp + 63)/64, tiles = Lp * tilesRow
};

template <int R = 3, int NST = 2>
struct Tin64Lay {
  static constexpr int P_STG = 8192, AB_STG = 8192;
  static constexpr int P_O = 0, AB_O = R * NST * P_STG;
  static constexpr int W_O = AB_O + R * 2 * AB_STG;
  static constexpr int GB_O = W_O + 32768, BAR_O = GB_O + 2 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST, bool TRANSPOSE>
__global__ void __launch_bounds__(R * 128, 1) tin64K(const __grid_constant__ Tin64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = Tin64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sB = sG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  if (tid == 0) {
    pfTmap(&p.mp); pfTmap(&p.ma); pfTmap(&p.mb); pfTmap(&p.mw);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sW) + b * 8192, &p.mw, wBar, 0, b * 64, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueP = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    if (row < p.n) {
      barExpect(full + s, L::P_STG);
      const uint32_t dst = su(smem) + L::P_O + (uint32_t)s * L::P_STG;
      if constexpr (!TRANSPOSE) tma3Load(dst, &p.mp, full + s, 0, pos0, row);
      else                      tma3Load(dst, &p.mp, full + s, 0, row, pos0);
    } else {
      barExpect(full + s, 0);  // immediate arrival for zero-pad tail row!
    }
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueP(k);

  const uint64_t dw = desc128(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  const uint32_t sAu = su(smem) + L::AB_O + (uint32_t)(wg * 2) * L::AB_STG;
  const uint32_t sBu = sAu + L::AB_STG;

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    if (row >= p.n) {
      if (issuer && k + NST < nIter) issueP(k + NST);
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + wg);
      // Zero 8 KiB in sA and store to both ma and mb
      uint4* zA = reinterpret_cast<uint4*>(smem + L::AB_O + (wg * 2) * L::AB_STG);
      for (int i = (tid & 127); i < 512; i += 128) zA[i] = make_uint4(0u, 0u, 0u, 0u);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        tma3Store(&p.ma, sAu, pos0, row, 0);
        tma3Store(&p.mb, sAu, pos0, row, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      continue;
    }

    uint32_t fa[KS][4];
    loadLn64(fa, su(smem) + L::P_O + (uint32_t)s * L::P_STG, sG, sB, wiw, lane, q);
    barSync(1 + wg);
    if (issuer && k + NST < nIter) issueP(k + NST);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);

    float pA[32], gA[32];
    wgFence();
    chain64F<0>(pA, fa, wlo, whi); chain64F<1>(gA, fa, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneBf16(sAu, pA, gA, pos0, p.n, wiw, lane, g);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.ma, sAu, pos0, row, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    wgFence();
    chain64F<2>(pA, fa, wlo, whi); chain64F<3>(gA, fa, wlo, whi); wgCommit();
    wgWait0();
    fenceF32(pA); fenceF32(gA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneBf16(sBu, pA, gA, pos0, p.n, wiw, lane, g);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mb, sBu, pos0, row, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Kernel #2: toutgTin64K — TriOut epilogue + residual + TriIn transposed a', b'
//   Tile (col j, rows i0..i0+63):
//     Reads prod_T[0..63, j, i0..i0+63] (from contract(b, a) = prod_out[0..63, i0..i0+63, j])
//     Reads & updates pair[i0..i0+63, j] in-place (3D box {64, 1, 64} at (0, j, i0))
//     Writes TriIn transposed a'[0..63, j, i0..i0+63], b'[0..63, j, i0..i0+63]
//     Also zero-pads j >= n (row >= n) and i >= n (pos >= n) in a', b'!
// ============================================================================
struct ToutgTin64Params {
  CUtensorMap mprod;   // prod_T bf16 {Lp, Lp, 64}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mp;      // pair bf16 {64, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap ma, mb;  // next planes bf16 {Lp, Lp, 64}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mwo;     // Wout K-major half {64, 64, 1}, box {64, 64, 1}
  CUtensorMap mwg;     // WgatingLinear K-major half {64, 64, 1}, box {64, 64, 1}
  CUtensorMap mwin;    // TriIn packed W_pg K-major half {64, 256, 1}, box {64, 64, 1}
  const float *cG, *cB;     // TriOut centerNormScale/Offset
  const float *lG, *lB;     // TriOut leftNormInputScale/Offset (for gatingLinear)
  const float *inG, *inB;   // TriIn leftNormInputScale/Offset
  int n, Lp, tilesRow, tiles;  // tilesRow = (Lp+63)/64, tiles = Lp * tilesRow
};

template <int R = 3, int NST = 2>
struct ToutgTin64Lay {
  static constexpr int STG = 16384;   // 8 KiB prod + 8 KiB pair
  static constexpr int AB_STG = 8192; // 2 slots/WG
  static constexpr int S_O = 0, AB_O = R * NST * STG;
  static constexpr int WO_O = AB_O + R * 2 * AB_STG;
  static constexpr int WG_O = WO_O + 8192;
  static constexpr int WIN_O = WG_O + 8192;
  static constexpr int GB_O = WIN_O + 32768;  // 6 * 64 floats = 1536 B
  static constexpr int BAR_O = GB_O + 6 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) toutgTin64K(const __grid_constant__ ToutgTin64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = ToutgTin64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sWo = smem + L::WO_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sWin = smem + L::WIN_O;
  float* sCG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sCB = sCG + C;
  float* sLG = sCB + C;
  float* sLB = sLG + C;
  float* sIG = sLB + C;
  float* sIB = sIG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) {
    sCG[tid] = p.cG[tid]; sCB[tid] = p.cB[tid];
    sLG[tid] = p.lG[tid]; sLB[tid] = p.lB[tid];
    sIG[tid] = p.inG[tid]; sIB[tid] = p.inB[tid];
  }
  if (tid == 0) {
    pfTmap(&p.mprod); pfTmap(&p.mp); pfTmap(&p.ma); pfTmap(&p.mb);
    pfTmap(&p.mwo); pfTmap(&p.mwg); pfTmap(&p.mwin);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 8192 + 8192 + 32768);
    tma3Load(su(sWo), &p.mwo, wBar, 0, 0, 0);
    tma3Load(su(sWg), &p.mwg, wBar, 0, 0, 0);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sWin) + b * 8192, &p.mwin, wBar, 0, b * 64, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, i0 = (t % p.tilesRow) * 64;
    if (col < p.n) {
      const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
      barExpect(full + s, L::STG);
      tma3Load(st,        &p.mprod, full + s, i0, col, 0);
      tma3Load(st + 8192, &p.mp,    full + s, 0, col, i0);
    } else {
      barExpect(full + s, 0);
    }
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dwg = desc128(su(sWg)), dwin = desc128(su(sWin));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t glo = (uint32_t)dwg, ghi = (uint32_t)(dwg >> 32);
  const uint32_t ilo = (uint32_t)dwin, ihi = (uint32_t)(dwin >> 32);
  const uint32_t sAu = su(smem) + L::AB_O + (uint32_t)(wg * 2) * L::AB_STG;
  const uint32_t sBu = sAu + L::AB_STG;
  const uint32_t rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, i0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    if (col >= p.n) {
      if (issuer && k + NST < nIter) issueTile(k + NST);
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barSync(1 + wg);
      uint4* zA = reinterpret_cast<uint4*>(smem + L::AB_O + (wg * 2) * L::AB_STG);
      for (int i = (tid & 127); i < 512; i += 128) zA[i] = make_uint4(0u, 0u, 0u, 0u);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        tma3Store(&p.ma, sAu, i0, col, 0);
        tma3Store(&p.mb, sAu, i0, col, 0);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      continue;
    }

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    // 1. Center LN(prod_T) -> Wout, Left LN(pair) -> Wg
    uint32_t fp[KS][4], fl[KS][4];
    loadProdLn64(fp, st, sCG, sCB, wiw, lane, q);
    loadLn64(fl, st + 8192, sLG, sLB, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

    float outA[32], gateA[32];
    wgFence();
    chain64F<0>(outA, fp, olo, ohi);
    chain64F<0>(gateA, fl, glo, ghi);
    wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

    // 2. Update pair in sP in-place AND keep updated bf16x2 in fp[ks][0..3] for TriIn LN!
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *r0, x1 = *r1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0] * sigmF(gateA[4 * nb + 0]),
                                 bfhi(x0) + outA[4 * nb + 1] * sigmF(gateA[4 * nb + 1]));
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2] * sigmF(gateA[4 * nb + 2]),
                                 bfhi(x1) + outA[4 * nb + 3] * sigmF(gateA[4 * nb + 3]));
      *r0 = y0; *r1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, col, i0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // 3. TriIn LN directly on updated bf16x2 fragments in registers (ZERO sP re-read!)
    lnFragsInPlace(fp, sIG, sIB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    // 4. TriIn a' and b' -> transposed TMA store to ma, mb
    wgFence();
    chain64F<0>(outA, fp, ilo, ihi); chain64F<1>(gateA, fp, ilo, ihi); wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneBf16(sAu, outA, gateA, i0, p.n, wiw, lane, g);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.ma, sAu, i0, col, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    wgFence();
    chain64F<2>(outA, fp, ilo, ihi); chain64F<3>(gateA, fp, ilo, ihi); wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);
    if (issuer) asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
    barSync(1 + wg);
    storeTransPlaneBf16(sBu, outA, gateA, i0, p.n, wiw, lane, g);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mb, sBu, i0, col, 0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        // Ensure sP store has read stage s before reusing stage s!
        asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
        issueTile(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Kernel #3: toutGin64K — TriIn epilogue + residual + Row pairAttention1 QKVG + bias
//   Tile (row i, cols j0..j0+63):
//     Reads natural prod[0..63, i, j0..j0+63] (from contract(b', a'))
//     Reads & updates pair[i, j0..j0+63] in-place
//     Computes Row QKVG + Row bias directly off updated pair in registers!
// ============================================================================
struct ToutGin64Params {
  CUtensorMap mprod;   // prod bf16 {Lp, Lp, 64}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mp;      // pair bf16 {64, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mo;      // qkvg half {256, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mwo;     // TriIn Wout K-major {64, 64, 1}
  CUtensorMap mwg;     // TriIn WgatingLinear K-major {64, 64, 1}
  CUtensorMap mwq;     // Row Wqkvg K-major {64, 256, 1}
  CUtensorMap mwb;     // Row Wbias K-major {64, 8, 1}
  const float *cG, *cB, *lG, *lB, *aG, *aB;
  half* bias;
  int n, stride, tilesRow, tiles;  // tilesRow = (n+63)/64, tiles = n * tilesRow
};

template <int R = 3, int NST = 2>
struct ToutGin64Lay {
  static constexpr int STG = 16384, Y_STG = 8192;
  static constexpr int S_O = 0, Y_O = R * NST * STG;
  static constexpr int WO_O = Y_O + R * 2 * Y_STG;
  static constexpr int WG_O = WO_O + 8192;
  static constexpr int WQ_O = WG_O + 8192;
  static constexpr int WB_O = WQ_O + 32768;
  static constexpr int GB_O = WB_O + 1024;
  static constexpr int BAR_O = GB_O + 6 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) toutGin64K(const __grid_constant__ ToutGin64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = ToutGin64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sWo = smem + L::WO_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sWq = smem + L::WQ_O;
  uint8_t* sWb = smem + L::WB_O;
  float* sCG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sCB = sCG + C;
  float* sLG = sCB + C;
  float* sLB = sLG + C;
  float* sAG = sLB + C;
  float* sAB = sAG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) {
    sCG[tid] = p.cG[tid]; sCB[tid] = p.cB[tid];
    sLG[tid] = p.lG[tid]; sLB[tid] = p.lB[tid];
    sAG[tid] = p.aG[tid]; sAB[tid] = p.aB[tid];
  }
  if (tid == 0) {
    pfTmap(&p.mprod); pfTmap(&p.mp); pfTmap(&p.mo);
    pfTmap(&p.mwo); pfTmap(&p.mwg); pfTmap(&p.mwq); pfTmap(&p.mwb);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 8192 + 8192 + 32768 + 1024);
    tma3Load(su(sWo), &p.mwo, wBar, 0, 0, 0);
    tma3Load(su(sWg), &p.mwg, wBar, 0, 0, 0);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sWq) + b * 8192, &p.mwq, wBar, 0, b * 64, 0);
    tma3Load(su(sWb), &p.mwb, wBar, 0, 0, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    tma3Load(st,        &p.mprod, full + s, pos0, row, 0);
    tma3Load(st + 8192, &p.mp,    full + s, 0, pos0, row);
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dwg = desc128(su(sWg));
  const uint64_t dwq = desc128(su(sWq)), dwb = desc128(su(sWb));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t glo = (uint32_t)dwg, ghi = (uint32_t)(dwg >> 32);
  const uint32_t wlo = (uint32_t)dwq, whi = (uint32_t)(dwq >> 32);
  const uint32_t blo = (uint32_t)dwb, bhi = (uint32_t)(dwb >> 32);
  uint8_t* sY0 = smem + L::Y_O + (wg * 2) * L::Y_STG;
  uint8_t* sY1 = sY0 + L::Y_STG;
  const uint32_t sY0u = su(sY0), sY1u = su(sY1), rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, pos0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    uint32_t fp[KS][4], fl[KS][4];
    loadProdLn64(fp, st, sCG, sCB, wiw, lane, q);
    loadLn64(fl, st + 8192, sLG, sLB, wiw, lane, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

    float outA[32], gateA[32];
    wgFence();
    chain64F<0>(outA, fp, olo, ohi);
    chain64F<0>(gateA, fl, glo, ghi);
    wgCommit();
    wgWait0();
    fenceF32(outA); fenceF32(gateA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fl[ks]); }

#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *r0, x1 = *r1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0] * sigmF(gateA[4 * nb + 0]),
                                 bfhi(x0) + outA[4 * nb + 1] * sigmF(gateA[4 * nb + 1]));
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2] * sigmF(gateA[4 * nb + 2]),
                                 bfhi(x1) + outA[4 * nb + 3] * sigmF(gateA[4 * nb + 3]));
      *r0 = y0; *r1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, pos0, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    lnFragsInPlace(fp, sAG, sAB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    runQkvgBiasFromFa<false, false>(fp, sY0, sY1, sY0u, sY1u, &p.mo, p.bias, row, pos0, p.n, p.stride,
                                    wlo, whi, blo, bhi, rl, wiw, g, q, wg, issuer,
                                    [&] { if (k + NST < nIter) issueTile(k + NST); });
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Kernel #4: goutgGin64K — Row pairAttention1 outProj + residual + Col pairAttention2 QKVG + bias
//   Tile (col c, rows r0..r0+63):
//     Reads gathered1[r0..r0+63, c] (half, already gated by D16 flash!, box {64, 1, 64} on {64, n, n})
//     Reads & updates pair[r0..r0+63, c] (bf16, box {64, 1, 64} on {64, n, n})
//     Computes Col QKVG [(c*n + r)*256] + Col bias directly off updated pair in registers!
// ============================================================================
struct GoutgGin64Params {
  CUtensorMap mx;   // gathered1 half {64, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mp;   // pair bf16 {64, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mo;   // col qkvg half {256, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mwo;  // Row Wout1 K-major {64, 64, 1}
  CUtensorMap mwq;  // Col Wqkvg2 K-major {64, 256, 1}
  CUtensorMap mwb;  // Col Wbias2 K-major {64, 8, 1}
  const float *aG, *aB;
  half* bias;
  int n, stride, tilesRow, tiles;
};

template <int R = 3, int NST = 2>
struct GoutgGin64Lay {
  static constexpr int STG = 16384, Y_STG = 8192;
  static constexpr int S_O = 0, Y_O = R * NST * STG;
  static constexpr int WO_O = Y_O + R * 2 * Y_STG;
  static constexpr int WQ_O = WO_O + 8192;
  static constexpr int WB_O = WQ_O + 32768;
  static constexpr int GB_O = WB_O + 1024;
  static constexpr int BAR_O = GB_O + 2 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST, bool SWAP>
__global__ void __launch_bounds__(R * 128, 1) goutgGin64K(const __grid_constant__ GoutgGin64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = GoutgGin64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sWo = smem + L::WO_O;
  uint8_t* sWq = smem + L::WQ_O;
  uint8_t* sWb = smem + L::WB_O;
  float* sAG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sAB = sAG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) { sAG[tid] = p.aG[tid]; sAB[tid] = p.aB[tid]; }
  if (tid == 0) {
    pfTmap(&p.mx); pfTmap(&p.mp); pfTmap(&p.mo);
    pfTmap(&p.mwo); pfTmap(&p.mwq); pfTmap(&p.mwb);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 8192 + 32768 + 1024);
    tma3Load(su(sWo), &p.mwo, wBar, 0, 0, 0);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sWq) + b * 8192, &p.mwq, wBar, 0, b * 64, 0);
    tma3Load(su(sWb), &p.mwb, wBar, 0, 0, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, r0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    tma3Load(st,        &p.mx, full + s, 0, col, r0);
    tma3Load(st + 8192, &p.mp, full + s, 0, col, r0);
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dwq = desc128(su(sWq)), dwb = desc128(su(sWb));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t wlo = (uint32_t)dwq, whi = (uint32_t)(dwq >> 32);
  const uint32_t blo = (uint32_t)dwb, bhi = (uint32_t)(dwb >> 32);
  uint8_t* sY0 = smem + L::Y_O + (wg * 2) * L::Y_STG;
  uint8_t* sY1 = sY0 + L::Y_STG;
  const uint32_t sY0u = su(sY0), sY1u = su(sY1), rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int col = t / p.tilesRow, r0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    float outA[32];
    const uint64_t dx = desc128(st);
    wgFence();
    chainSS64F(outA, (uint32_t)dx, (uint32_t)(dx >> 32), olo, ohi);
    wgCommit();
    wgWait0();
    fenceF32(outA);

    uint32_t fp[KS][4];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* p0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* p1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *p0, x1 = *p1;
      const uint32_t y0 = packB2(bflo(x0) + outA[4 * nb + 0], bfhi(x0) + outA[4 * nb + 1]);
      const uint32_t y1 = packB2(bflo(x1) + outA[4 * nb + 2], bfhi(x1) + outA[4 * nb + 3]);
      *p0 = y0; *p1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, col, r0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    lnFragsInPlace(fp, sAG, sAB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    runQkvgBiasFromFa<true, SWAP>(fp, sY0, sY1, sY0u, sY1u, &p.mo, p.bias, col, r0, p.n, p.stride,
                                  wlo, whi, blo, bhi, rl, wiw, g, q, wg, issuer,
                                  [&] { if (k + NST < nIter) issueTile(k + NST); });
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Kernel #5: goutTrans64K — Col pairAttention2 outProj + residual + pairTransition (64->128->64 SwiGLU)
//   Tile (row r, cols c0..c0+63):
//     TR_GATH=true:  gathered2 is [col c][row r][64] (flash trOut=false!) -> box {64, 1, 64} at (0, r, c0)
//     TR_GATH=false: gathered2 is [row r][col c][64] (flash trOut=true!)  -> box {64, 64, 1} at (0, c0, r)
//     Transition hidden is pure f16 fragments + FP32 W2 accumulation (safe up to hidden > 15,000!)
// ============================================================================
struct GoutTrans64Params {
  CUtensorMap mx;   // gathered2 half {64, n, n}
  CUtensorMap mp;   // pair bf16 {64, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mwo;  // Col Wout2 K-major {64, 64, 1}
  CUtensorMap mw1;  // Transition W1 K-major {64, 256, 1}, box {64, 64, 1}
  CUtensorMap mw2;  // Transition W2 K-major {64, 128, 1}, box {64, 64, 1} (slab 0: k=0..63, slab 1: k=64..127)
  const float *tG, *tB;
  int n, tilesRow, tiles;
};

template <int R = 3, int NST = 2>
struct GoutTrans64Lay {
  static constexpr int STG = 16384;   // 8 KiB gathered + 8 KiB pair
  static constexpr int S_O = 0;
  static constexpr int WO_O = R * NST * STG;
  static constexpr int W1_O = WO_O + 8192;
  static constexpr int W2_O = W1_O + 32768;
  static constexpr int GB_O = W2_O + 16384;
  static constexpr int BAR_O = GB_O + 2 * C * 4;
  static constexpr int SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
  static constexpr int NTHR = R * 128;
};

template <int R, int NST, bool TR_GATH>
__global__ void __launch_bounds__(R * 128, 1) goutTrans64K(const __grid_constant__ GoutTrans64Params p)
#if LF_OWN(1)
{
#if LF_TMPL64
  using L = GoutTrans64Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su(smem_raw) & 1023u)) & 1023u);
  uint8_t* sWo = smem + L::WO_O;
  uint8_t* sW1 = smem + L::W1_O;
  uint8_t* sW2 = smem + L::W2_O;
  float* sTG = reinterpret_cast<float*>(smem + L::GB_O);
  float* sTB = sTG + C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + R * NST;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < C) { sTG[tid] = p.tG[tid]; sTB[tid] = p.tB[tid]; }
  if (tid == 0) {
    pfTmap(&p.mx); pfTmap(&p.mp); pfTmap(&p.mwo); pfTmap(&p.mw1); pfTmap(&p.mw2);
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 8192 + 32768 + 16384);
    tma3Load(su(sWo), &p.mwo, wBar, 0, 0, 0);
#pragma unroll
    for (int b = 0; b < 4; ++b) tma3Load(su(sW1) + b * 8192, &p.mw1, wBar, 0, b * 64, 0);
    tma3Load(su(sW2),        &p.mw2, wBar, 0,  0, 0);
    tma3Load(su(sW2) + 8192, &p.mw2, wBar, 0, 64, 0);
  }
  __syncthreads();

  const int strideG = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + strideG - 1) / strideG : 0;
  const bool issuer = (wiw == 0 && lane == 0);

  auto issueTile = [&](int k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, c0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    barExpect(full + s, L::STG);
    if constexpr (TR_GATH) tma3Load(st, &p.mx, full + s, 0, row, c0);
    else                   tma3Load(st, &p.mx, full + s, 0, c0, row);
    tma3Load(st + 8192, &p.mp, full + s, 0, c0, row);
  };
  barWait(wBar, 0);
  TMPL64_PDL_WAIT();
  TMPL64_PDL_TRIGGER();
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issueTile(k);

  const uint64_t dwo = desc128(su(sWo)), dw1 = desc128(su(sW1)), dw2 = desc128(su(sW2));
  const uint32_t olo = (uint32_t)dwo, ohi = (uint32_t)(dwo >> 32);
  const uint32_t w1lo = (uint32_t)dw1, w1hi = (uint32_t)(dw1 >> 32);
  const uint32_t w2lo = (uint32_t)dw2, w2hi = (uint32_t)(dw2 >> 32);
  const uint32_t rl = (uint32_t)(16 * wiw + g);

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * strideG, s = wg * NST + (k % NST);
    const int row = t / p.tilesRow, c0 = (t % p.tilesRow) * 64;
    barWait(full + s, (uint32_t)((k / NST) & 1));

    const uint32_t st = su(smem) + L::S_O + (uint32_t)s * L::STG;
    uint8_t* sP = smem + L::S_O + s * L::STG + 8192;

    // 1. gathered2 @ Wout2
    float accA[32], accB[32];
    const uint64_t dx = desc128(st);
    wgFence();
    chainSS64F(accA, (uint32_t)dx, (uint32_t)(dx >> 32), olo, ohi);
    wgCommit();
    wgWait0();
    fenceF32(accA);

    // 2. pair_mid = pair + gathered2 @ Wout2 (stored in sP and kept in fp[4][4] for LN!)
    uint32_t fp[KS][4];
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* p0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* p1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *p0, x1 = *p1;
      const uint32_t y0 = packB2(bflo(x0) + accA[4 * nb + 0], bfhi(x0) + accA[4 * nb + 1]);
      const uint32_t y1 = packB2(bflo(x1) + accA[4 * nb + 2], bfhi(x1) + accA[4 * nb + 3]);
      *p0 = y0; *p1 = y1;
      const int ks = nb >> 1, hi2 = (nb & 1) << 1;
      fp[ks][hi2 + 0] = y0;
      fp[ks][hi2 + 1] = y1;
    }

    // 3. LN(pair_mid) in registers -> W1 (a0..63, b0..63) -> SwiGLU -> fh0[4][4] -> W2 slab 0
    lnFragsInPlace(fp, sTG, sTB, q);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fp[ks]);

    wgFence();
    chain64F<0>(accA, fp, w1lo, w1hi);
    chain64F<1>(accB, fp, w1lo, w1hi);
    wgCommit();
    wgWait0();
    fenceF32(accA); fenceF32(accB);

    uint32_t fh[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = 2 * ks + 1;
      auto sw = [](float a, float b) { return (a * sigmF(a)) * b; };
      fh[ks][0] = packB2(sw(accA[4 * nb0 + 0], accB[4 * nb0 + 0]), sw(accA[4 * nb0 + 1], accB[4 * nb0 + 1]));
      fh[ks][1] = packB2(sw(accA[4 * nb0 + 2], accB[4 * nb0 + 2]), sw(accA[4 * nb0 + 3], accB[4 * nb0 + 3]));
      fh[ks][2] = packB2(sw(accA[4 * nb1 + 0], accB[4 * nb1 + 0]), sw(accA[4 * nb1 + 1], accB[4 * nb1 + 1]));
      fh[ks][3] = packB2(sw(accA[4 * nb1 + 2], accB[4 * nb1 + 2]), sw(accA[4 * nb1 + 3], accB[4 * nb1 + 3]));
      fenceR4(fh[ks]);
    }

    // 4. Overlap W2 slab 0 (BF16->FP32 into outF) with W1 second half (a64..127, b64..127)!
    float outF[32];
    wgFence();
    chain64F_bf16<0>(outF, fh, w2lo, w2hi);
    chain64F<2>(accA, fp, w1lo, w1hi);
    chain64F<3>(accB, fp, w1lo, w1hi);
    wgCommit();
    wgWait0();
    fenceF32(outF); fenceF32(accA); fenceF32(accB);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { fenceR4(fp[ks]); fenceR4(fh[ks]); }

    // 5. SwiGLU second half -> BF16 fh[4][4] -> W2 slab 1 accumulated in FP32 into outF!
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = 2 * ks + 1;
      auto sw = [](float a, float b) { return (a * sigmF(a)) * b; };
      fh[ks][0] = packB2(sw(accA[4 * nb0 + 0], accB[4 * nb0 + 0]), sw(accA[4 * nb0 + 1], accB[4 * nb0 + 1]));
      fh[ks][1] = packB2(sw(accA[4 * nb0 + 2], accB[4 * nb0 + 2]), sw(accA[4 * nb0 + 3], accB[4 * nb0 + 3]));
      fh[ks][2] = packB2(sw(accA[4 * nb1 + 0], accB[4 * nb1 + 0]), sw(accA[4 * nb1 + 1], accB[4 * nb1 + 1]));
      fh[ks][3] = packB2(sw(accA[4 * nb1 + 2], accB[4 * nb1 + 2]), sw(accA[4 * nb1 + 3], accB[4 * nb1 + 3]));
      fenceR4(fh[ks]);
    }
    wgFence();
    chain64F_bf16_add<1>(outF, fh, w2lo, w2hi);
    wgCommit();
    wgWait0();
    fenceF32(outF);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fh[ks]);

    // 6. pair_final = pair_mid + outF -> TMA store back to pair!
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t off = swz128(rl, (uint32_t)(nb * 16)) + 4u * q;
      uint32_t* p0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* p1 = reinterpret_cast<uint32_t*>(sP + off + 1024);
      const uint32_t x0 = *p0, x1 = *p1;
      *p0 = packB2(bflo(x0) + outF[4 * nb + 0], bfhi(x0) + outF[4 * nb + 1]);
      *p1 = packB2(bflo(x1) + outF[4 * nb + 2], bfhi(x1) + outF[4 * nb + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      tma3Store(&p.mp, st + 8192, 0, c0, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueTile(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#else
;
#endif

// ============================================================================
// Host launchers (compiled when included inside af3/src with TMPL64_AF3_HOST)
//   - Capture-safe weight packing cached per original unpadded weight pointer + wRound16(16)
//   - Cleaned up automatically via FORGET_HOOKS
//   - Separate smemAttrNamed per template specialization, launched via trunkPdlLaunch<1>
// ============================================================================
#ifdef TMPL64_AF3_HOST

inline int smCount64() {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return sms;
}

template <class Fn>
inline void runPackSafe(Fn fn) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    fn(STREAM);
    pdlMarkPack();          // (the kernel after it reads the weight before its PDL_WAIT: launched ordinarily - CODEX)
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    fn(side);
    CK(cudaStreamSynchronize(side));
  }
}

inline const half* cachedKMajor64(const half* src) {
  static LF_TLS std::map<const half*, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  auto it = m.find(src);
  if (it != m.end()) return it->second;
  half* d = nullptr; CK(keptMalloc(&d, 64 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packKMajor64K<<<16, 256, 0, st>>>(src, d); });
  return m[src] = d;
}

inline const half* cachedTriPg64(const half* wp, const half* wg) {
  using Key = std::pair<const half*, const half*>;
  static LF_TLS std::map<Key, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  const Key key{ wp, wg };
  auto it = m.find(key);
  if (it != m.end()) return it->second;
  half* d = nullptr; CK(keptMalloc(&d, 256 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packTriPg64K<<<64, 256, 0, st>>>(wp, wg, d); });
  return m[key] = d;
}

inline const half* cachedQkvg64(const half* wq, const half* wk, const half* wv, const half* wg) {
  using Key = std::tuple<const half*, const half*, const half*, const half*>;
  static LF_TLS std::map<Key, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  const Key key{ wq, wk, wv, wg };
  auto it = m.find(key);
  if (it != m.end()) return it->second;
  half* d = nullptr; CK(keptMalloc(&d, 256 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packQkvg64K<<<64, 256, 0, st>>>(wq, wk, wv, wg, d); });
  return m[key] = d;
}

inline const half* cachedBias64(const half* wb) {
  static LF_TLS std::map<const half*, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  auto it = m.find(wb);
  if (it != m.end()) return it->second;
  half* d = nullptr; CK(keptMalloc(&d, 8 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packBias64K<<<2, 256, 0, st>>>(wb, d); });
  return m[wb] = d;
}

inline const half* cachedTransW1_64(const half* w1) {
  static LF_TLS std::map<const half*, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  auto it = m.find(w1);
  if (it != m.end()) return it->second;
  half* d = nullptr; CK(keptMalloc(&d, 256 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packTransW1_64K<<<64, 256, 0, st>>>(w1, d); });
  return m[w1] = d;
}

inline const __nv_bfloat16* cachedTransW2_64(const half* w2) {
  static LF_TLS std::map<const half*, __nv_bfloat16*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : m) CK(cudaFreeAsync(e.second, STREAM)); m.clear(); }); hooked = true; }
  auto it = m.find(w2);
  if (it != m.end()) return it->second;
  __nv_bfloat16* d = nullptr; CK(keptMalloc(&d, 128 * 64 * 2));
  runPackSafe([&](cudaStream_t st) { packTransW2_64K<<<32, 256, 0, st>>>(w2, d); });
  return m[w2] = d;
}

inline void launchGin64(const __nv_bfloat16* pair, const float* aG, const float* aB,
                        const half* Wq, const half* Wk, const half* Wv, const half* Wgq, const half* Wb,
                        half* qkvgOut, half* biasOut, int n, int stride, bool tr, bool swapBias) {
  constexpr int R = 3, NST = 2;
  Gin64Params p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                    { 128, (uint64_t)n * 128 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvgOut, { 256, (uint64_t)n, (uint64_t)n },
                    { 512, (uint64_t)n * 512 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedQkvg64(Wq, Wk, Wv, Wgq), { 64, 256, 1 },
                    { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedBias64(Wb), { 64, 8, 1 },
                     { 128, 1024 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = aG; p.beta = aB; p.bias = biasOut;
  p.n = n; p.stride = stride; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow;
  constexpr size_t SM = Gin64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  auto go = [&](auto trTag, auto swTag) {
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(gin64K<R, NST, TR, SW>, SM, "tmpl64::gin64K"); attr = true; }
    trunkPdlLaunch<1>(gin64K<R, NST, TR, SW>, gr, dim3(R * 128), SM, p);
  };
  if (!tr) go(std::false_type{}, std::false_type{});
  else if (swapBias) go(std::true_type{}, std::true_type{});
  else go(std::true_type{}, std::false_type{});
}

inline void launchTin64(const __nv_bfloat16* pair, const half* Wp, const half* Wgate,
                        const float* lG, const float* lB, __nv_bfloat16* a, __nv_bfloat16* b,
                        int n, int Lp, bool transpose = false) {
  constexpr int R = 3, NST = 2;
  const uint64_t plane = (uint64_t)Lp * (uint64_t)Lp;
  Tin64Params p{};
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                    { 128, (uint64_t)n * 128 },
                    transpose ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, a, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                    { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                    { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedTriPg64(Wp, Wgate), { 64, 256, 1 },
                    { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = lG; p.beta = lB;
  p.n = n; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow;
  constexpr size_t SM = Tin64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  if (!transpose) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(tin64K<R, NST, false>, SM, "tmpl64::tin64K<false>"); attr = true; }
    trunkPdlLaunch<1>(tin64K<R, NST, false>, gr, dim3(R * 128), SM, p);
  } else {
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttrNamed(tin64K<R, NST, true>, SM, "tmpl64::tin64K<true>"); attrT = true; }
    trunkPdlLaunch<1>(tin64K<R, NST, true>, gr, dim3(R * 128), SM, p);
  }
}

inline void launchToutgTin64(const __nv_bfloat16* prodT, __nv_bfloat16* pair,
                             const float* cG, const float* cB, const half* Wout,
                             const float* lG, const float* lB, const half* Wg,
                             const half* inWp, const half* inWgate, const float* inG, const float* inB,
                             __nv_bfloat16* aNext, __nv_bfloat16* bNext, int n, int Lp) {
  constexpr int R = 3, NST = 2;
  const uint64_t plane = (uint64_t)Lp * (uint64_t)Lp;
  ToutgTin64Params p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)n, (uint64_t)n, 64 },
                       { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, aNext, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                       { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, bNext, { (uint64_t)Lp, (uint64_t)Lp, 64 },
                       { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wout), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wg), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedTriPg64(inWp, inWgate), { 64, 256, 1 },
                       { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.cG = cG; p.cB = cB; p.lG = lG; p.lB = lB; p.inG = inG; p.inB = inB;
  p.n = n; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow;
  constexpr size_t SM = ToutgTin64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(toutgTin64K<R, NST>, SM, "tmpl64::toutgTin64K"); attr = true; }
  trunkPdlLaunch<1>(toutgTin64K<R, NST>, gr, dim3(R * 128), SM, p);
}

inline void launchToutGin64(const __nv_bfloat16* prod, __nv_bfloat16* pair,
                            const float* cG, const float* cB, const half* Wout,
                            const float* lG, const float* lB, const half* Wg,
                            const float* aG, const float* aB,
                            const half* Wq, const half* Wk, const half* Wv, const half* Wgq, const half* Wb,
                            half* qkvgOut, half* biasOut, int n, int Lp, int stride) {
  constexpr int R = 3, NST = 2;
  const uint64_t plane = (uint64_t)Lp * (uint64_t)Lp;
  ToutGin64Params p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)n, (uint64_t)n, 64 },
                       { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                       { 128, (uint64_t)n * 128 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvgOut, { 256, (uint64_t)n, (uint64_t)n },
                       { 512, (uint64_t)n * 512 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wout), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wg), { 64, 64, 1 },
                       { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwq   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedQkvg64(Wq, Wk, Wv, Wgq), { 64, 256, 1 },
                       { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedBias64(Wb), { 64, 8, 1 },
                       { 128, 1024 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.cG = cG; p.cB = cB; p.lG = lG; p.lB = lB; p.aG = aG; p.aB = aB; p.bias = biasOut;
  p.n = n; p.stride = stride; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow;
  constexpr size_t SM = ToutGin64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(toutGin64K<R, NST>, SM, "tmpl64::toutGin64K"); attr = true; }
  trunkPdlLaunch<1>(toutGin64K<R, NST>, gr, dim3(R * 128), SM, p);
}

inline void launchGoutgGin64(const half* gathered, __nv_bfloat16* pair, const half* Wout1,
                             const float* aG2, const float* aB2,
                             const half* Wq2, const half* Wk2, const half* Wv2, const half* Wgq2, const half* Wb2,
                             half* qkvgOut2, half* biasOut2, int n, int stride, bool swapBias) {
  constexpr int R = 3, NST = 2;
  GoutgGin64Params p{};
  p.mx  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { 64, (uint64_t)n, (uint64_t)n },
                     { 128, (uint64_t)n * 128 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                     { 128, (uint64_t)n * 128 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvgOut2, { 256, (uint64_t)n, (uint64_t)n },
                     { 512, (uint64_t)n * 512 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wout1), { 64, 64, 1 },
                     { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedQkvg64(Wq2, Wk2, Wv2, Wgq2), { 64, 256, 1 },
                     { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedBias64(Wb2), { 64, 8, 1 },
                     { 128, 1024 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.aG = aG2; p.aB = aB2; p.bias = biasOut2;
  p.n = n; p.stride = stride; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow;
  constexpr size_t SM = GoutgGin64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  if (swapBias) {
    static LF_TLS bool attrS = false;
    if (!attrS) { smemAttrNamed(goutgGin64K<R, NST, true>, SM, "tmpl64::goutgGin64K<true>"); attrS = true; }
    trunkPdlLaunch<1>(goutgGin64K<R, NST, true>, gr, dim3(R * 128), SM, p);
  } else {
    static LF_TLS bool attrN = false;
    if (!attrN) { smemAttrNamed(goutgGin64K<R, NST, false>, SM, "tmpl64::goutgGin64K<false>"); attrN = true; }
    trunkPdlLaunch<1>(goutgGin64K<R, NST, false>, gr, dim3(R * 128), SM, p);
  }
}

inline void launchGoutTrans64(const half* gathered, __nv_bfloat16* pair, const half* Wout2,
                              const float* tG, const float* tB, const half* W1, const half* W2,
                              int n, bool trGath = true) {
  constexpr int R = 3, NST = 2;
  GoutTrans64Params p{};
  p.mx  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { 64, (uint64_t)n, (uint64_t)n },
                     { 128, (uint64_t)n * 128 },
                     trGath ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 },
                     CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { 64, (uint64_t)n, (uint64_t)n },
                     { 128, (uint64_t)n * 128 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedKMajor64(Wout2), { 64, 64, 1 },
                     { 128, 8192 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, cachedTransW1_64(W1), { 64, 256, 1 },
                     { 128, 32768 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, cachedTransW2_64(W2), { 64, 128, 1 },
                     { 128, 16384 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tG = tG; p.tB = tB;
  p.n = n; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow;
  constexpr size_t SM = GoutTrans64Lay<R, NST>::SMEM;
  const dim3 gr((unsigned)std::min((p.tiles + R - 1) / R, smCount64()));
  if (trGath) {
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttrNamed(goutTrans64K<R, NST, true>, SM, "tmpl64::goutTrans64K<true>"); attrT = true; }
    trunkPdlLaunch<1>(goutTrans64K<R, NST, true>, gr, dim3(R * 128), SM, p);
  } else {
    static LF_TLS bool attrF = false;
    if (!attrF) { smemAttrNamed(goutTrans64K<R, NST, false>, SM, "tmpl64::goutTrans64K<false>"); attrF = true; }
    trunkPdlLaunch<1>(goutTrans64K<R, NST, false>, gr, dim3(R * 128), SM, p);
  }
}

#endif  // TMPL64_AF3_HOST

}  // namespace tmpl64

// colpack16_90_kern.cuh - sm_90a device kernels for 0-ULP exact 16-bit packed contiguous MSA Column Attention (LF_AF2_COLPACK16).
// Included ONLY from af2/src/msa_colpack90_tu.cu when LF_AF2_COLPACK16 != 0.
#pragma once
#include <map>
#include <type_traits>
#include <utility>

namespace colpack16 {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CP16_DEVI __device__ __forceinline__

CP16_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CP16_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
CP16_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
CP16_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
CP16_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
CP16_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
CP16_DEVI void barArrive(uint64_t* b) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }\n" :: "r"(su(b)) : "memory");
}
CP16_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}
CP16_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CP16_DEVI void tmaBulk1D(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}
CP16_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int R> CP16_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> CP16_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
CP16_DEVI void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CP16_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CP16_DEVI void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
CP16_DEVI void wgWait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

template <int N> CP16_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> CP16_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
CP16_DEVI uint64_t desc128(uint32_t a) {
  return ((uint64_t)(a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
CP16_DEVI uint64_t desc64(uint32_t a) {
  return ((uint64_t)(a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)32 << 32) | ((uint64_t)2 << 62);
}
CP16_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
CP16_DEVI uint32_t packB(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
CP16_DEVI uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm volatile("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
CP16_DEVI float sigf(float v) {
  float th;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v));
  return fmaf(0.5f, th, 0.5f);
}
CP16_DEVI void lanes4x4w(int tig, uint32_t (&a)[4]) {
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[0] : a[1], 1);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[2] : a[3], 1);
  uint32_t b0 = (tig & 1) ? t0 : a[0], b1 = (tig & 1) ? a[1] : t0;
  uint32_t b2 = (tig & 1) ? t1 : a[2], b3 = (tig & 1) ? a[3] : t1;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b0 : b2, 2);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b1 : b3, 2);
  a[0] = (tig & 2) ? s0 : b0; a[1] = (tig & 2) ? s1 : b1;
  a[2] = (tig & 2) ? b2 : s0; a[3] = (tig & 2) ? b3 : s1;
}

// ---- WGMMA primitives ----
#define CP16_REGS \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
  "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
  "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
  "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
  "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
  "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"
#define CP16_OUTS(R) \
  R(d[0]), R(d[1]), R(d[2]), R(d[3]), R(d[4]), R(d[5]), R(d[6]), R(d[7]), \
  R(d[8]), R(d[9]), R(d[10]), R(d[11]), R(d[12]), R(d[13]), R(d[14]), R(d[15]), \
  R(d[16]), R(d[17]), R(d[18]), R(d[19]), R(d[20]), R(d[21]), R(d[22]), R(d[23]), \
  R(d[24]), R(d[25]), R(d[26]), R(d[27]), R(d[28]), R(d[29]), R(d[30]), R(d[31]), \
  R(d[32]), R(d[33]), R(d[34]), R(d[35]), R(d[36]), R(d[37]), R(d[38]), R(d[39]), \
  R(d[40]), R(d[41]), R(d[42]), R(d[43]), R(d[44]), R(d[45]), R(d[46]), R(d[47]), \
  R(d[48]), R(d[49]), R(d[50]), R(d[51]), R(d[52]), R(d[53]), R(d[54]), R(d[55]), \
  R(d[56]), R(d[57]), R(d[58]), R(d[59]), R(d[60]), R(d[61]), R(d[62]), R(d[63]), \
  R(d[64]), R(d[65]), R(d[66]), R(d[67]), R(d[68]), R(d[69]), R(d[70]), R(d[71]), \
  R(d[72]), R(d[73]), R(d[74]), R(d[75]), R(d[76]), R(d[77]), R(d[78]), R(d[79]), \
  R(d[80]), R(d[81]), R(d[82]), R(d[83]), R(d[84]), R(d[85]), R(d[86]), R(d[87]), \
  R(d[88]), R(d[89]), R(d[90]), R(d[91]), R(d[92]), R(d[93]), R(d[94]), R(d[95]), \
  R(d[96]), R(d[97]), R(d[98]), R(d[99]), R(d[100]), R(d[101]), R(d[102]), R(d[103]), \
  R(d[104]), R(d[105]), R(d[106]), R(d[107]), R(d[108]), R(d[109]), R(d[110]), R(d[111]), \
  R(d[112]), R(d[113]), R(d[114]), R(d[115]), R(d[116]), R(d[117]), R(d[118]), R(d[119]), \
  R(d[120]), R(d[121]), R(d[122]), R(d[123]), R(d[124]), R(d[125]), R(d[126]), R(d[127])
#define CP16_MMA256(SCALES, R) \
  asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n" \
               "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n" \
               "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n" \
               "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 " CP16_REGS ", da, db, " SCALES ";\n}\n" \
               : CP16_OUTS(R) \
               : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4))

template <int OFFA, int OFFB, int SD>
CP16_DEVI void mma256F16(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    CP16_MMA256("0, 1, 1, 0, 0", "=f");
  } else {
    CP16_MMA256("1, 1, 1, 0, 0", "+f");
  }
}
#undef CP16_MMA256
#undef CP16_OUTS
#undef CP16_REGS

template <int STAGE, int... I>
CP16_DEVI void chainF16(float (&acc)[128], uint64_t a, uint64_t b, std::integer_sequence<int, I...>) {
  (mma256F16<(I / 4) * 16384 + (I % 4) * 32,
             STAGE * 65536 + (I / 4) * 32768 + (I % 4) * 32,
             (STAGE == 0 && I == 0) ? 0 : 1>(acc, (uint32_t)a, (uint32_t)(a >> 32),
                                             (uint32_t)b, (uint32_t)(b >> 32)), ...);
}

template <int STAGE>
CP16_DEVI void consumeF16(float (&acc)[128], uint32_t sx, uint64_t dw, uint64_t* full,
                          uint64_t* empty, int slot, int phase, int cw, int tid) {
  barWait(full + slot, phase);
  const uint64_t dx = desc128(sx + (uint32_t)slot * 32768u + (uint32_t)cw * 8192u);
  wgFence();
  chainF16<STAGE>(acc, dx, dw, std::make_integer_sequence<int, 8>{});
  wgCommit();
  wgWait0();
  fenceF(acc);
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(cw + 1) : "memory");
  if ((tid & 127) == 0) barArrive(empty + slot);
}

template <int SD>
CP16_DEVI void mmaS_F16_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
  }
}

CP16_DEVI void mmaOL_F32(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(l[0]),"+f"(l[1]),"+f"(l[2]),"+f"(l[3])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(b));
}
#undef CP16_DEVI
#endif

// =================================================================================================
// Kernel 1: qkvg90ColPackK
//   Exact twin of qkvg90WResK<false> (128 KiB resident DIRECT-permuted W, 2x 32 KiB X, 197,760 B SMEM):
//   Direct coalesced uint4 global stores into SW64 Q/K/V (qkvPack) and linear G16 (gPack): zero SMEM
//   buffering, zero epilogue barriers, zero shuffles.
// =================================================================================================
struct LayQkvgColPack16 {
  static constexpr int K = 256, BN = 256, BM = 128, NCWG = 2, NTHR = 384;
  static constexpr int W_BYTES  = K * BN * 2;                  // 131,072 B
  static constexpr int X_SLOT   = 32768;                       //  32,768 B (2 K-slabs x 2 WGs x 8 KiB)
  static constexpr int O_X      = W_BYTES;                     // 131,072 B
  static constexpr int O_B      = O_X + 2 * X_SLOT;            // 196,608 B
  static constexpr int O_BAR    = O_B + BN * sizeof(float);    // 197,632 B
  static constexpr int SMEM     = O_BAR + 128;                 // 197,760 <= 232,448
};
static_assert(LayQkvgColPack16::SMEM == 197760 && LayQkvgColPack16::SMEM <= 232448, "qkvg90ColPackK SMEM");
static_assert(LayQkvgColPack16::O_X % 1024 == 0 && LayQkvgColPack16::O_BAR % 8 == 0, "qkvg90ColPackK align");
static_assert(128 * 40 + 256 * 232 <= 65536, "qkvg90ColPackK reg budget");

__global__ void __launch_bounds__(LayQkvgColPack16::NTHR, 1)
qkvg90ColPackK(const __grid_constant__ QkvgColPack16Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQkvgColPack16;
  extern __shared__ __align__(1024) uint8_t smem[];
  float* sb = reinterpret_cast<float*>(smem + L::O_B);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::O_BAR);
  uint64_t *wReady = bars, *full = bars + 1, *empty = bars + 3;

  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int colGrp = (int)blockIdx.x % 4, cta = (int)blockIdx.x / 4, n0 = colGrp * L::BN;
  const int iters = (p.tiles - cta + p.ctasPerGrp - 1) / p.ctasPerGrp;

  if (tid < L::BN) sb[tid] = p.bias ? __half2float(p.bias[n0 + tid]) : 0.f;
  if (tid == 0) {
    barInit(wReady, 1);
#pragma unroll
    for (int s = 0; s < 2; ++s) { barInit(full + s, 1); barInit(empty + s, 2); }
    barInitFence();
    prefetchMap(&p.mx);
    prefetchMap(&p.mw);
    barExpect(wReady, L::W_BYTES);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        tma3(su(smem) + (uint32_t)kc * 32768u + (uint32_t)j * 8192u, &p.mw, wReady, kc * 64, 2 * j, n0 / 8);
      }
    }
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (tid == 0) {
      const uint32_t uX0 = su(smem + L::O_X);
      for (int i = 0; i < iters * 2; ++i) {
        const int slot = i & 1, epoch = i >> 1;
        if (i >= 2) barWait(empty + slot, (epoch - 1) & 1);
        const int tile = cta + epoch * p.ctasPerGrp;
        const int k0 = slot * 128;
        const int lin0 = tile * 2;
        const int lin1 = (lin0 + 1 < p.totalKT) ? (lin0 + 1) : (p.totalKT - 1);
        const int col0 = lin0 / p.KT, kt0 = lin0 - col0 * p.KT;
        const int col1 = lin1 / p.KT, kt1 = lin1 - col1 * p.KT;
        const uint32_t dst = uX0 + (uint32_t)slot * L::X_SLOT;
        barExpect(full + slot, L::X_SLOT);
        tma3(dst,          &p.mx, full + slot, k0,      kt0 * 64, col0);
        tma3(dst + 8192u,  &p.mx, full + slot, k0,      kt1 * 64, col1);
        tma3(dst + 16384u, &p.mx, full + slot, k0 + 64, kt0 * 64, col0);
        tma3(dst + 24576u, &p.mx, full + slot, k0 + 64, kt1 * 64, col1);
      }
    }
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int rl = warp * 16 + g;
  const uint32_t sw64 = ((uint32_t)rl >> 1) & 3u;
  const uint32_t chunkOff = ((colGrp < 3) ? ((uint32_t)q ^ sw64) : (uint32_t)q) * 16u;
  const uint32_t uX0 = su(smem + L::O_X);
  const uint64_t dw = desc128(su(smem));

  barWait(wReady, 0);
  for (int t = 0; t < iters; ++t) {
    float acc[128];
    consumeF16<0>(acc, uX0, dw, full, empty, 0, t & 1, cw, tid);
    consumeF16<1>(acc, uX0, dw, full, empty, 1, t & 1, cw, tid);

    const int tile = cta + t * p.ctasPerGrp;
    const int lin = tile * 2 + cw;
    if (lin >= p.totalKT) continue;
    const int col = lin / p.KT;
    const int kt = lin - col * p.KT;

    const size_t headStride = (colGrp < 3) ? (size_t)p.itemBytes : (size_t)p.secBytes;
    uint8_t* colPtr = (colGrp < 3)
        ? (p.qkvPack + (size_t)col * 8u * (size_t)p.itemBytes + (size_t)colGrp * (size_t)p.secBytes + (size_t)kt * 4096u)
        : (p.gPack   + (size_t)col * 8u * (size_t)p.secBytes  + (size_t)kt * 4096u);

#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const uint32_t rowByteOff = (uint32_t)(rl + side * 8) * 64u + chunkOff;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        uint32_t r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int cc = j * 8 + b;
          const int c0 = b * 32 + q * 8 + j * 2;
          uint32_t v = packH(__fadd_rn(acc[4 * cc + 2 * side], sb[c0]),
                             __fadd_rn(acc[4 * cc + 2 * side + 1], sb[c0 + 1]));
          if (colGrp == 0) {
            const float2 f = __half22float2(asH2(v));
            v = packH(f.x * p.qScale, f.y * p.qScale);
          }
          r[j] = v;
        }
        *reinterpret_cast<uint4*>(colPtr + (size_t)b * headStride + rowByteOff) = make_uint4(r[0], r[1], r[2], r[3]);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: colFlash90F16PackK_F32<FULL8>
//   5-WG (1 TMA prod + 4 consumers), 2-slot 96 KiB 1D bulk TMA load of [Q16_sw64 | K16_sw64 | V16_sw64],
//   exact FP32-accum m64n40k16.f32.f16.f16, Placement B1 1-Q-tile overlapped schedule (Q*K(kt+1) overlapped
//   with VHMNMX/rescale/ex2(0) + interleaved ex2(1..3)/PV(0..2)), exact ex2.approx.f16x2, early cp.async G16,
//   exact tanh.approx.f32 gate, 3D TMA bulk store BF16 O (231,552 <= 232,448 B SMEM, 0 spills, 0 C751x).
// =================================================================================================
struct LayColFlashF16Exact {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 2;
  static constexpr int SLOT_B   = 98304;                       // 96 KiB = 3 x 32 KiB (supports N <= 512)
  static constexpr int O_STG_WG = 8192;                        // 2 Q-tiles x 4096 B per WG (aliases G16 -> O BF16)
  static constexpr int SLOT_O   = 0;                           // 196,608 B (2 x 96 KiB)
  static constexpr int OSTG_O   = NST * SLOT_B;                //  32,768 B (4 WGs x 8192 B)
  static constexpr int ONES_O   = OSTG_O + NCWG * O_STG_WG;    //   2,048 B (0x3C00 = 1.0h, < 262,144 LBO limit)
  static constexpr int BAR_O    = ONES_O + 2048;               //     128 B
  static constexpr int SMEM     = BAR_O + 128;                 // 231,552 <= 232,448
};
static_assert(LayColFlashF16Exact::SMEM == 231552 && LayColFlashF16Exact::SMEM <= 232448, "colFlash90F16PackK_F32 SMEM");
static_assert(LayColFlashF16Exact::ONES_O < (1 << 18), "colFlash90F16PackK_F32 ONES_O LBO");
static_assert(128 * 24 + 512 * 112 <= 65536, "colFlash90F16PackK_F32 reg budget");

template <bool FULL8>
__global__ void __launch_bounds__(LayColFlashF16Exact::NTHR, 1)
colFlash90F16PackK_F32(const __grid_constant__ ColFlashF16ExactParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColFlashF16Exact;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sSlot = smem + L::SLOT_O;
  uint64_t* bars      = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* slotFull  = bars;
  uint64_t* slotEmpty = slotFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);

  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::ONES_O)[tid] = 0x3C003C00u;
  if (tid == 0) {
    for (int s = 0; s < L::NST; ++s) { barInit(slotFull + s, 1); barInit(slotEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.mo);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (wg == L::NCWG) {
    regsDec<24>();
    if ((warp & 3) == 0 && lane == 0) {
      const uint32_t iBytes = FULL8 ? (uint32_t)L::SLOT_B : (uint32_t)p.itemBytes;
      const int st = (int)gridDim.x;
      for (int it = 0, item = (int)blockIdx.x; item < p.items; ++it, item += st) {
        const int s = it & 1;
        if (it >= L::NST) barWait(slotEmpty + s, ((it >> 1) - 1) & 1);
        const uint8_t* src = p.qkvPack + (size_t)item * (size_t)iBytes;
        barExpect(slotFull + s, iBytes);
        tmaBulk1D(su(sSlot + s * L::SLOT_B), src, iBytes, slotFull + s);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg;
  const int qTile0 = cw, qTile1 = cw + 4;
  const bool hasQ0 = FULL8 ? true : (qTile0 < p.KT);
  const bool hasQ1 = FULL8 ? true : (qTile1 < p.KT);
  const bool elect = ((threadIdx.x & 127) == 0);
  const uint32_t onesU = su(smem + L::ONES_O);
  const bool hasTail = (p.N & 63) != 0;

  for (int it = 0, item = (int)blockIdx.x; item < p.items; ++it, item += (int)gridDim.x) {
    const int s = it & 1;
    if (!hasQ0) {
      if (elect) { barWait(slotFull + s, (it >> 1) & 1); barArrive(slotEmpty + s); }
      continue;
    }
    barWait(slotFull + s, (it >> 1) & 1);

    const uint32_t secB = FULL8 ? 32768u : (uint32_t)p.secBytes;
    const uint32_t slotA = su(sSlot + s * L::SLOT_B);
    const uint32_t kBaseA = slotA + secB;
    const uint32_t vBaseA = slotA + 2u * secB;
    const uint32_t vStart0 = (vBaseA >> 4) + ((onesU - vBaseA) << 12);
    constexpr uint32_t VD_DN = (64u << 16) - 64u;
    uint8_t* myOstg = smem + L::OSTG_O + cw * L::O_STG_WG;
    const uint32_t myOstgU = su(myOstg);

    auto stageOutF32 = [&](uint8_t* tileBuf, const float (&o)[16], const float (&l)[4]) __attribute__((always_inline)) {
      const int wiw = (threadIdx.x >> 5) & 3, l0_ = threadIdx.x & 31, g = l0_ >> 2, tig = l0_ & 3;
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int lr = wiw * 16 + side * 8 + g;
        uint4* slotPtr = reinterpret_cast<uint4*>(tileBuf + (size_t)lr * 64u + (size_t)tig * 16u);
        const uint4 gv = *slotPtr;
        uint32_t gw[4] = { gv.x, gv.y, gv.z, gv.w };
        lanes4x4w(tig, gw);
        const float inv = side ? inv1 : inv0;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float ox = o[4 * et + 2 * side], oy = o[4 * et + 2 * side + 1];
          const float2 g2 = __half22float2(asH2(gw[et]));
          r[et] = packB(ox * inv * sigf(g2.x), oy * inv * sigf(g2.y));
        }
        lanes4x4w(tig, r);
        *slotPtr = make_uint4(r[0], r[1], r[2], r[3]);
      }
    };

    auto prefetchG = [&](bool withQ1) __attribute__((always_inline)) {
      if (it > 0) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }
      const int ltid = threadIdx.x & 127;
      const uint8_t* gItemB = p.gPack + (size_t)item * (size_t)secB;
      const uint8_t* g0Src = gItemB + (size_t)qTile0 * 4096u + (size_t)ltid * 16u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + (uint32_t)ltid * 16u),         "l"(g0Src)        : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 2048u + (uint32_t)ltid * 16u), "l"(g0Src + 2048) : "memory");
      if (withQ1) {
        const uint8_t* g1Src = gItemB + (size_t)qTile1 * 4096u + (size_t)ltid * 16u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 4096u + (uint32_t)ltid * 16u), "l"(g1Src)        : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(myOstgU + 6144u + (uint32_t)ltid * 16u), "l"(g1Src + 2048) : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // 1-Q-tile per pass, 2-buffer s0/s1 Placement B1 (only 52 WGMMA regs <= 96 -> 0 spills, 0 C751x!):
    //   1. Launch Q*K(kt+1) -> Sprev BEFORE VHMNMX so Q*K(kt+1) overlaps VHMNMX + rescale + kk=0 ex2h2!
    //   2. Interleave kk=0..3 (4x ex2h2 -> wgFence -> mmaOL_F32(kk)) so ex2h2(1..3) overlaps mmaOL_F32(0..2)
    //      by hard register dependency (ptxas cannot hoist wgWait0 above mmaOL_F32(3)!).
    const int nPass = FULL8 ? 2 : (hasQ1 ? 2 : 1);
#pragma unroll 1
    for (int pass = 0; pass < nPass; ++pass) {
      const int qt = pass ? qTile1 : qTile0;
      const uint64_t dq0 = desc64(slotA + (uint32_t)qt * 4096u);
      const uint64_t dq1 = dq0 + 2ull;
      float o[16], l[4];
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) l[i] = 0.f;
      __half2 peaks = __float2half2_rn(-INFINITY), thresh{};

      auto launchS = [&](uint32_t (&S)[16], int kt) __attribute__((always_inline)) {
        const uint64_t dk0 = desc64(kBaseA + (uint32_t)kt * 4096u);
        const uint64_t dk1 = dk0 + 2ull;
        wgFence();
        mmaS_F16_SS_h<0>(S, dq0, dk0);
        mmaS_F16_SS_h<1>(S, dq1, dk1);
        wgCommit();
      };

      auto stepB1 = [&](int kt, uint32_t (&Scur)[16], uint32_t (&Sprev)[16],
                        auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        constexpr bool IS_LAST  = decltype(lastTag)::value;
        if constexpr (!IS_LAST) {
          launchS(Sprev, kt + 1);  // overlaps with VHMNMX + rescale + kk=0 ex2h2!
        }
        if constexpr (IS_LAST) {
          if (hasTail) {
            const int tig = threadIdx.x & 3;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
              const int jg = kt * 64 + nb * 8 + tig * 2;
              if (jg >= p.N) {
                Scur[2 * nb]     = (Scur[2 * nb]     & 0xFFFF0000u) | 0xFC00u;
                Scur[2 * nb + 1] = (Scur[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u;
              }
              if (jg + 1 >= p.N) {
                Scur[2 * nb]     = (Scur[2 * nb]     & 0xFFFFu) | 0xFC000000u;
                Scur[2 * nb + 1] = (Scur[2 * nb + 1] & 0xFFFFu) | 0xFC000000u;
              }
            }
          }
        }
        __half2 x0 = asH2(Scur[0]), x1 = asH2(Scur[1]);
#pragma unroll
        for (int nb = 1; nb < 8; ++nb) {
          x0 = __hmax2(x0, asH2(Scur[2 * nb]));
          x1 = __hmax2(x1, asH2(Scur[2 * nb + 1]));
        }
        if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(thresh)) | __hgt2_mask(x1, __high2half2(thresh)))) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          if constexpr (!IS_FIRST) { both = __hmax2(both, peaks); }
          const float2 nf = __half22float2(both);
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(peaks);
            const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[4 * et + 0] *= c0; o[4 * et + 1] *= c0;
              o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
            }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          thresh = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
          peaks = both;
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t vStart = vStart0 + (uint32_t)kt * (256u - (4096u << 12));
        const uint32_t vMin = (vStart - 3u * VD_DN) & 0x3fffffffu;
        const uint64_t vd3 = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
        const uint64_t vd[4] = {
          vd3 + (uint64_t)(3u * VD_DN),
          vd3 + (uint64_t)(2u * VD_DN),
          vd3 + (uint64_t)VD_DN,
          vd3,
        };
        fenceF(o); fenceF(l);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          Scur[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(Scur[4 * kk + 0]), p0)));
          Scur[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(Scur[4 * kk + 2]), p0)));
          Scur[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(Scur[4 * kk + 1]), p1)));
          Scur[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(Scur[4 * kk + 3]), p1)));
          asm volatile("" : "+r"(Scur[4 * kk + 0]), "+r"(Scur[4 * kk + 1]),
                            "+r"(Scur[4 * kk + 2]), "+r"(Scur[4 * kk + 3]) :: "memory");
          wgFence();
          mmaOL_F32(l, o, Scur + 4 * kk, vd[kk]);
        }
        wgCommit();
        if constexpr (IS_FIRST) {
          if (pass == 0) prefetchG(hasQ1);
        }
        wgWait0();
        fenceR(Scur); fenceF(o); fenceF(l);
        if constexpr (!IS_LAST) { fenceR(Sprev); }
      };

      if constexpr (FULL8) {
        uint32_t s0[16], s1[16];
        launchS(s0, 0);
        wgWait0();
        fenceR(s0);
        stepB1(0, s0, s1, std::true_type{}, std::false_type{});
#pragma unroll 1
        for (int kt = 1; kt < 7; kt += 2) {
          stepB1(kt,     s1, s0, std::false_type{}, std::false_type{});
          stepB1(kt + 1, s0, s1, std::false_type{}, std::false_type{});
        }
        stepB1(7, s1, s0, std::false_type{}, std::true_type{});
      } else {
        // Edge path (KT < 8): 1-buffer s0[16] loop (36 WGMMA regs <= 96 -> 0 spills, 0 C751x!).
        uint32_t s0[16];
#pragma unroll 1
        for (int kt = 0; kt < p.KT; ++kt) {
          launchS(s0, kt);
          wgWait0();
          fenceR(s0);
          const bool isFirst = (kt == 0);
          const bool isLast  = (kt == p.KT - 1);
          if (isLast && hasTail) {
            const int tig = threadIdx.x & 3;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
              const int jg = kt * 64 + nb * 8 + tig * 2;
              if (jg >= p.N) {
                s0[2 * nb]     = (s0[2 * nb]     & 0xFFFF0000u) | 0xFC00u;
                s0[2 * nb + 1] = (s0[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u;
              }
              if (jg + 1 >= p.N) {
                s0[2 * nb]     = (s0[2 * nb]     & 0xFFFFu) | 0xFC000000u;
                s0[2 * nb + 1] = (s0[2 * nb + 1] & 0xFFFFu) | 0xFC000000u;
              }
            }
          }
          __half2 x0 = asH2(s0[0]), x1 = asH2(s0[1]);
#pragma unroll
          for (int nb = 1; nb < 8; ++nb) {
            x0 = __hmax2(x0, asH2(s0[2 * nb]));
            x1 = __hmax2(x1, asH2(s0[2 * nb + 1]));
          }
          if (isFirst || __any_sync(~0u, __hgt2_mask(x0, __low2half2(thresh)) | __hgt2_mask(x1, __high2half2(thresh)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if (!isFirst) both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if (!isFirst) {
              const float2 of = __half22float2(peaks);
              const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[4 * et + 0] *= c0; o[4 * et + 1] *= c0;
                o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
              }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            thresh = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
          const uint32_t vStart = vStart0 + (uint32_t)kt * (256u - (4096u << 12));
          const uint32_t vMin = (vStart - 3u * VD_DN) & 0x3fffffffu;
          const uint64_t vd3 = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
          const uint64_t vd[4] = {
            vd3 + (uint64_t)(3u * VD_DN),
            vd3 + (uint64_t)(2u * VD_DN),
            vd3 + (uint64_t)VD_DN,
            vd3,
          };
          fenceF(o); fenceF(l);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            s0[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(s0[4 * kk + 0]), p0)));
            s0[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(s0[4 * kk + 2]), p0)));
            s0[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(s0[4 * kk + 1]), p1)));
            s0[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(s0[4 * kk + 3]), p1)));
            asm volatile("" : "+r"(s0[4 * kk + 0]), "+r"(s0[4 * kk + 1]),
                              "+r"(s0[4 * kk + 2]), "+r"(s0[4 * kk + 3]) :: "memory");
            wgFence();
            mmaOL_F32(l, o, s0 + 4 * kk, vd[kk]);
          }
          wgCommit();
          if (isFirst && pass == 0) prefetchG(hasQ1);
          wgWait0();
          fenceR(s0); fenceF(o); fenceF(l);
        }
      }

      if (pass == 0) {
        if (nPass == 1) {
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
          if (elect) barArrive(slotEmpty + s);
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        stageOutF32(myOstg, o, l);
      } else {
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) barArrive(slotEmpty + s);
        stageOutF32(myOstg + 4096, o, l);
      }
    }

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (elect) {
      const int col = item >> 3, h = item & 7;
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(myOstgU), "r"(h * 32), "r"(col), "r"(qTile0 * 64) : "memory");
      if (hasQ1) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mo), "r"(myOstgU + 4096u), "r"(h * 32), "r"(col), "r"(qTile1 * 64) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (hasQ0 && elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <class K>
bool enableKernel(K kern, size_t bytes, int nthr, int minTotalRegs) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) return false;
  if (a.binaryVersion != 90 || a.numRegs * nthr < minTotalRegs) return false;
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

}  // namespace

bool tu_ready(cudaStream_t stream) {
  static thread_local std::map<int, bool> devices;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  auto it = devices.find(dev);
  if (it != devices.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
  bool ok = false;
  if (major == 9 && minor == 0) {
    ok = enableKernel(qkvg90ColPackK, LayQkvgColPack16::SMEM, LayQkvgColPack16::NTHR, 128 * 40 + 256 * 232) &&
         enableKernel(colFlash90F16PackK_F32<true>,  LayColFlashF16Exact::SMEM, LayColFlashF16Exact::NTHR, 128 * 24 + 512 * 112) &&
         enableKernel(colFlash90F16PackK_F32<false>, LayColFlashF16Exact::SMEM, LayColFlashF16Exact::NTHR, 128 * 24 + 512 * 112);
  }
  return devices.emplace(dev, ok).first->second;
}

void tu_launchQkvgColPack16(const QkvgColPack16Params* p, int sms, cudaStream_t stream) {
  (void)sms;
  const unsigned grid = (unsigned)(4 * p->ctasPerGrp);
  qkvg90ColPackK<<<grid, LayQkvgColPack16::NTHR, LayQkvgColPack16::SMEM, stream>>>(*p);
}

void tu_launchColFlashF16Exact(const ColFlashF16ExactParams* p, int sms, cudaStream_t stream) {
  const unsigned grid = (unsigned)std::min(p->items, sms);
  if (p->KT == 8) {
    colFlash90F16PackK_F32<true> <<<grid, LayColFlashF16Exact::NTHR, LayColFlashF16Exact::SMEM, stream>>>(*p);
  } else {
    colFlash90F16PackK_F32<false><<<grid, LayColFlashF16Exact::NTHR, LayColFlashF16Exact::SMEM, stream>>>(*p);
  }
}

}  // namespace colpack16

// colattn90_tu.cu - Hopper (sm_90a) zero-bias double-buffered resident-KV MSA column attention (LF_AF2_COLATTN90).
// Eliminates flash90K's 128 KB all-zero bias buffer, bias TMA loads, bias ldmatrix/adds, and 4x K/V HBM reloads
// across query tiles for n <= 512 (covering ColabFold's default 508 MSA rows + 4 template rows = 512).
//
// Persistent CTAs (4 WGs = 512 threads, 128-reg budget, 0 spills, 0 C7512 WGMMA serialization, 166 KB SMEM):
// - Work item = (residue l, head h), ordered l * heads + h so adjacent CTAs read all 8 heads of one residue
//   together from the same 2 KB row of qkvg[s][l][4*W] with L2_256B TMA promotion.
// - Two 64 KB resident K/V banks (each holds up to 8 tiles x (4 KB K + 4 KB V), SWIZZLE_64B): all 4 WGs
//   cooperatively prefetch item k+1's K/V tiles into bank b^1 while computing item k from bank b.
// - One 8 KB Q/G slot per WG (32 KB total): each WG loads Q & G into registers, syncs within its 128 threads,
//   and immediately prefetches the next pass's Q/G into the same slot while running the inner K/V loop.
// - Pipelined WGMMA overlap: separate P[16] and S[16] register arrays let mmaOL(t-1), mmaS(t), and ex2h2(t)
//   overlap concurrently without serialization; exact FP32 P[V | 1] accumulation (m64n40k16.f32.f16.f16),
//   identical speculative softmax, tanh.approx gate, and paired-lane 2-XOR register-to-global transpose.
#include "colattn90.h"
#include "../../af3/src/tu_common.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace colattn90 {

#if LF_AF2_COLATTN90

static constexpr int D = 32;
static constexpr int BQ = 64, BK = 64;
static constexpr int MAX_T = 8;                        // up to 512 positions (8 x 64) resident per bank
static constexpr int KV_B = BK * D * 2;                // 4,096 B per K or V tile
static constexpr int KV_TILE = 2 * KV_B;               // 8,192 B per (K, V) tile
static constexpr int KV_BANK = MAX_T * KV_TILE;        // 65,536 B per resident K/V bank
static constexpr int QG_WG = 2 * KV_B;                 // 8,192 B per WG (4 KB Q + 4 KB G)

static constexpr int O_KV   = 0;                       // 2 * 65,536 = 131,072 B
static constexpr int O_ONES = O_KV + 2 * KV_BANK;      // 131,072 .. 133,120 (2,048 B; >= every vS and < 256 KB)
static constexpr int O_QG   = O_ONES + 2048;           // 133,120 .. 165,888 (32,768 B; 1 slot/WG)
static constexpr int O_BARS = O_QG + 4 * QG_WG;        // 165,888 .. 166,064 (22 x 8 B = 176 B)
static constexpr int SMEM_BYTES = O_BARS + 256;        // 166,144 B <= 232,448 B
static constexpr int NTHR = 4 * 128;                   // 4 WGs, full 128-reg/thread budget (zero C7512)
static_assert(O_ONES < (1 << 18), "colattn90 O_ONES must fit 14-bit WGMMA LBO");
static_assert(SMEM_BYTES <= 232448, "colattn90 shared memory exceeds H100 limit");

struct Params {
  CUtensorMap mkv;   // qkvg f16 [rows][n][4W], box {32, 64, 1}, SWIZZLE_64B (K & V)
  CUtensorMap mqg;   // qkvg f16 [rows][n][4W], box {32, 64, 1}, SWIZZLE_NONE (Q & G)
  void* out;
  size_t outRowStride, outPosStride;
  int n, heads, rows, totalItems;
  float scale;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CA90_DEVI __device__ __forceinline__

CA90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CA90_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
CA90_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
CA90_DEVI uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
CA90_DEVI uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
CA90_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
CA90_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
CA90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
CA90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
CA90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
CA90_DEVI void readsDone() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
}
CA90_DEVI void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
CA90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
CA90_DEVI void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int N> CA90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> CA90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
CA90_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
CA90_DEVI void mmaS0(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1, 0;\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
                 "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
CA90_DEVI void mmaS1(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
CA90_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

template <class OT>
__global__ void __launch_bounds__(NTHR, 1) colAttn90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* kvFull  = reinterpret_cast<uint64_t*>(smem + O_BARS);        // 2 * MAX_T = 16
  uint64_t* kvEmpty = kvFull + 2 * MAX_T;                                // 2
  uint64_t* qgFull  = kvEmpty + 2;                                       // 4 (one per WG)

  const int tid = threadIdx.x;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int warp = (tid >> 5) & 3;
  const int lane = tid & 31;
  const int n = p.n;
  const int tiles = (n + BK - 1) / BK;
  const int nPass = (tiles + 3) >> 2;          // 1 for n <= 256, 2 for 257..512
  const int Wd = p.heads * D;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mkv), "l"(&p.mqg));
    for (int i = 0; i < 2 * MAX_T; ++i) barInit(kvFull + i, 1);
    for (int i = 0; i < 2; ++i) barInit(kvEmpty + i, 16);   // 4 WGs x 4 warps
    for (int i = 0; i < 4; ++i) barInit(qgFull + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  {
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + O_ONES);
    for (int i = tid; i < 512; i += NTHR) o[i] = 0x3C003C00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  const int nIter = (int)blockIdx.x < p.totalItems
      ? (p.totalItems - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x
      : 0;
  if (nIter == 0) return;

  const uint32_t qgDst = su(smem + O_QG + wg * QG_WG);
  auto loadQG = [&](int itemIdx, int passIdx) {
    const int qt = passIdx * 4 + wg;
    if (qt < tiles) {
      const int row = itemIdx / p.heads;
      const int hOff = (itemIdx - row * p.heads) * D;
      barExpect(qgFull + wg, QG_WG);
      tma3(qgDst,        &p.mqg, qgFull + wg, hOff,          qt * BQ, row);
      tma3(qgDst + KV_B, &p.mqg, qgFull + wg, 3 * Wd + hOff, qt * BQ, row);
    }
  };
  auto loadKV = [&](int itemIdx, int bank) {
    const int row = itemIdx / p.heads;
    const int hOff = (itemIdx - row * p.heads) * D;
    const uint32_t bankBase = su(smem + O_KV + bank * KV_BANK);
    for (int t = wg; t < tiles; t += 4) {
      uint64_t* fb = kvFull + bank * MAX_T + t;
      const uint32_t kt = bankBase + (uint32_t)(t * KV_TILE);
      barExpect(fb, KV_TILE);
      tma3(kt,        &p.mkv, fb, Wd + hOff,     t * BK, row);
      tma3(kt + KV_B, &p.mkv, fb, 2 * Wd + hOff, t * BK, row);
    }
  };

  if (warp == 0 && lane == 0) {
    loadQG((int)blockIdx.x, 0);
    loadKV((int)blockIdx.x, 0);
  }

  const int g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g;
  const float qs = p.scale * 1.44269504088896340736f;
  const uint32_t onesSu = su(smem + O_ONES);
  const bool hasTail = (n & (BK - 1)) != 0;

  uint32_t qgPhase = 0;
  for (int k = 0; k < nIter; ++k) {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    const int row = item / p.heads;
    const int h = item - row * p.heads;
    const int kvBank = k & 1;
    const uint32_t kvPhase = (uint32_t)((k >> 1) & 1);
    const uint32_t bankBase = su(smem + O_KV + kvBank * KV_BANK);

    for (int pass = 0; pass < nPass; ++pass) {
      const int qt = pass * 4 + wg;
      const int q0 = qt * BQ;

      uint32_t qa[2][4];
      uint32_t ga[4], gb[4];
      if (qt < tiles) {
        barWait(qgFull + wg, qgPhase);
        qgPhase ^= 1u;
        const half* Qs = reinterpret_cast<const half*>(smem + O_QG + wg * QG_WG);
        const half* Gs = Qs + BQ * D;
        auto q2 = [&](int r, int e) -> uint32_t {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
          return pack2(f.x * qs, f.y * qs);
        };
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int e = ks * 16 + tig * 2;
          qa[ks][0] = q2(ql,     e);
          qa[ks][1] = q2(ql + 8, e);
          qa[ks][2] = q2(ql,     e + 8);
          qa[ks][3] = q2(ql + 8, e + 8);
        }
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int e = et * 8 + tig * 2;
          ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
          gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
        }
        readsDone();
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      if (warp == 0 && lane == 0) {
        const int nk = (pass + 1 < nPass) ? k : (k + 1);
        const int np = (pass + 1 < nPass) ? (pass + 1) : 0;
        if (nk < nIter) loadQG((int)blockIdx.x + nk * (int)gridDim.x, np);
        if (pass == 0 && k + 1 < nIter) {
          const int nextBank = kvBank ^ 1;
          if (k >= 1) barWait(kvEmpty + nextBank, (uint32_t)(((k - 1) >> 1) & 1));
          loadKV((int)blockIdx.x + (k + 1) * (int)gridDim.x, nextBank);
        }
      }

      if (qt < tiles) {
        float o[16], l[4];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = 0.f;

        __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
        uint32_t P[16];

        auto attendTile = [&](int t, auto firstTag, auto lastTag) __attribute__((always_inline)) {
          constexpr bool IS_FIRST = decltype(firstTag)::value;
          constexpr bool IS_LAST = decltype(lastTag)::value;
          const uint32_t kS = bankBase + (uint32_t)(t * KV_TILE);
          const uint32_t vS = kS + KV_B;
          if (pass == 0) barWait(kvFull + kvBank * MAX_T + t, kvPhase);

          uint32_t S[16];
          wgFence();
          mmaS0(S, qa[0], desc64(kS));
          mmaS1(S, qa[1], desc64(kS + 32));
          wgCommit();
          wgWait0();
          fenceR(S);
          if constexpr (!IS_FIRST) { fenceR(P); fenceF(o); fenceF(l); }

          if constexpr (IS_LAST) {
            if (hasTail) {
#pragma unroll
              for (int nb = 0; nb < 8; ++nb) {
                const int jg = t * BK + nb * 8 + tig * 2;
                if (jg >= n) {
                  S[2 * nb]     = (S[2 * nb]     & 0xFFFF0000u) | 0xFC00u;
                  S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u;
                }
                if (jg + 1 >= n) {
                  S[2 * nb]     = (S[2 * nb]     & 0xFFFFu) | 0xFC000000u;
                  S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u;
                }
              }
            }
          }

          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < 8; ++nb) {
            x0 = __hmax2(x0, asH2(S[2 * nb]));
            x1 = __hmax2(x1, asH2(S[2 * nb + 1]));
          }
          if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (!IS_FIRST) both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (!IS_FIRST) {
              const float2 of = __half22float2(peaks);
              const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[4 * et]     *= c0; o[4 * et + 1] *= c0;
                o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
              }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }

          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
          const uint32_t start = (vS >> 4) + ((onesSu - vS) << 12);
          fenceF(o); fenceF(l);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            P[4 * kk + 0] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 0]), p0)));
            P[4 * kk + 2] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 2]), p0)));
            P[4 * kk + 1] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 1]), p1)));
            P[4 * kk + 3] = ex2h2(asU32(__hsub2(asH2(S[4 * kk + 3]), p1)));
            asm volatile("" : "+r"(P[4 * kk + 0]), "+r"(P[4 * kk + 1]), "+r"(P[4 * kk + 2]), "+r"(P[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL(l, o, P + 4 * kk, vd);
          }
          wgCommit();
        };

        if (tiles == 1) {
          attendTile(0, std::true_type{}, std::true_type{});
        } else {
          attendTile(0, std::true_type{}, std::false_type{});
#pragma unroll 1
          for (int t = 1; t < tiles - 1; ++t) attendTile(t, std::false_type{}, std::false_type{});
          attendTile(tiles - 1, std::false_type{}, std::true_type{});
        }
        wgWait0();
        fenceR(P); fenceF(o); fenceF(l);

        // Epilogue: o / l * sigmoid(gate), paired-lane 2-XOR register-to-global transpose (bit-exact to flash90K ZERO_Y).
        const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
        auto cv = [](float x, float y) -> uint32_t {
          if constexpr (std::is_same_v<OT, half>) {
            const half2 hv = __floats2half2_rn(x, y);
            return *reinterpret_cast<const uint32_t*>(&hv);
          } else {
            const __nv_bfloat162 bv = __floats2bfloat162_rn(x, y);
            return *reinterpret_cast<const uint32_t*>(&bv);
          }
        };
        auto sg = [](float v) {
          float th;
          asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v));
          return fmaf(0.5f, th, 0.5f);
        };
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const float inv = side ? inv1 : inv0;
          const int i = q0 + warp * 16 + side * 8 + g;
          uint32_t r[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float ox = o[4 * et + 2 * side], oy = o[4 * et + 2 * side + 1];
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = cv(ox * inv * sg(gv.x), oy * inv * sg(gv.y));
          }
          const size_t dst = (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + (size_t)h * D;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const bool odd = (tig & 1) != 0;
            const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? r[2 * j] : r[2 * j + 1], 1);
            const uint2 pair = odd ? make_uint2(other, r[2 * j + 1]) : make_uint2(r[2 * j], other);
            if (i < n) {
              *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + dst + j * 16 + (tig & 1) * 8 + (tig & 2) * 2) = pair;
            }
          }
        }
      }
    }
    if (lane == 0) barArrive(kvEmpty + kvBank);
  }
#endif
}

bool run(const half* qkvg, void* out, int n, int heads, size_t rows, float scale,
         size_t outRowStride, size_t outPosStride, size_t inRowStride, size_t inPosStride,
         bool bf16Out, cudaStream_t stream, bool usePdl) {
  if (n < 64 || n > MAX_T * BK || heads < 1 || heads > 16 || rows < 8) return false;
  if ((inRowStride & 7) != 0 || (inPosStride & 7) != 0) return false;
  const size_t W = (size_t)heads * D;
  static const int sms = [] {
    int dev = 0, s = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
    return s;
  }();
  static thread_local bool attrReady = false;
  if (!attrReady) {
    cudaFuncSetAttribute(colAttn90K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(colAttn90K<half>,          cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    attrReady = true;
  }
  const std::array<uint64_t, 3> dims = { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows };
  const std::array<uint64_t, 2> strides = { (uint64_t)inPosStride * 2, (uint64_t)inRowStride * 2 };
  Params p{};
  p.mkv = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, (uint32_t)BK, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mqg = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, (uint32_t)BQ, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.out = out;
  p.outRowStride = outRowStride;
  p.outPosStride = outPosStride;
  p.n = n;
  p.heads = heads;
  p.rows = (int)rows;
  p.totalItems = (int)rows * heads;
  p.scale = scale;
  const unsigned grid = (unsigned)std::min(p.totalItems, sms);
  if (bf16Out) lf_tu::launchPdl(colAttn90K<__nv_bfloat16>, dim3(grid), dim3(NTHR), SMEM_BYTES, stream, usePdl, p);
  else         lf_tu::launchPdl(colAttn90K<half>,          dim3(grid), dim3(NTHR), SMEM_BYTES, stream, usePdl, p);
  return true;
}

#else

bool run(const half*, void*, int, int, size_t, float, size_t, size_t, size_t, size_t, bool, cudaStream_t, bool) {
  return false;
}

#endif

}  // namespace colattn90

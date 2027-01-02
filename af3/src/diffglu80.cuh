// diffglu80.cuh - Ampere (sm_80..sm_87) exact FP16-input / FP32-accum fused SwiGLU up-projection for the
// diffusion token transformer:
//   out[r, h] = silu((X @ W1a)[r, h]) * (X @ W1b)[r, h]
//
// Replaces 8-warp glu80::upK (2.67 MMAs/ldsm, %5 ring division, rematerialized SMEM swizzles) with a 4-warp
// (2x2) 4.00-4.80 MMAs/ldsm mainloop featuring mi-outer/nj-inner A operand-collector reuse, branchless power-of-2
// / compare-wrap ring stepping, precomputed u32 SMEM offsets (+1024 B ldmatrix / +2048 B cp.async immediate
// strides), contiguous [I/64][C/32][128][32] packed weights, 2D L2 CTA swizzle, and straggler-aware wave-matched
// tile selection (BM in {96, 128, 160, 192}) across 164 KB sm_80 (ST=4) and 100 KB sm_86/sm_87 (ST=2/3).
//
// Bit-exact (0-ULP / identical PDB output) parity with glu80::upK<half, true>.
// Opt out at compile time with -DLF_DIFFGLU80_SM80=0.
//
// Pure-16-bit Ampere Rescue (default OFF, independently switchable):
//   - LF_DIFF16_BOLTZ_UP_SM80 (default 1): Exact FP16-in / FP32-accum 4-warp (2x2) fused 3-branch SwiGLU
//     up-projection (upSwiglu3_80K, BN3=96, H_tile=32, BM in {96, 128, 160, 192, 224}) for Boltz-2
//     (ffwAToB: out[r, h] = silu(X Wa) * (X Wb) * (X Wu)), eliminating the [rows, 3*I] FP16 intermediate
//     HBM round-trip and unfused swigluK<half, true> launches.
//   - LF_DIFF16_OPENDDE_SM80 (default 0): Rescues 2-branch upSwiglu80K on wide/long models (OpenDDE-v2
//     N=1000 S=5 & N=960 S=1) where trunk C=512 sets SCRATCH_DIRECT=true, replacing !SCRATCH_DIRECT /
//     roomFor() / lazy 24-alloc cache with static (shape, card) wave-fill dispatch (cardBytes >= 11 GiB,
//     rows >= 768, >= 85% wave fill on A100/A30), a single load-time pre-primed contiguous heldPool() slab
//     with evict()-before-alloc + FORGET_HOOKS + clean OOM decline (0 lfFailJob/lfExit), and ptxVersion in [80, 89).
#pragma once
#include "kshard.h"
#include "tc5diffup.h"

#if LF_TC5_DIFF_UP && defined(LF_AF3_MAIN_TU)
namespace tc5diffup {
// Wh() gave us only the address. Check linear()'s element count on a pack
// miss and decline if any name for that address has inconsistent metadata.
inline bool validW1(const half* w, size_t elements) {
  bool found = false;
  for (const auto& [name, ptr] : WH) {
    if (ptr != w) continue;
    if (!hasW(name) || lenW(name) != elements) return false;
    found = true;
  }
  return found;
}
}  // namespace tc5diffup
#endif

#ifndef LF_DIFFGLU80_SM80
#define LF_DIFFGLU80_SM80 1
#endif
#ifndef LF_DIFFGLU80_SM89
#define LF_DIFFGLU80_SM89 1
#endif
#ifndef LF_DIFFGLU80_SM12
#define LF_DIFFGLU80_SM12 1
#endif
#ifndef LF_DIFF16_BOLTZ_UP_SM80
#define LF_DIFF16_BOLTZ_UP_SM80 1
#endif
#ifndef LF_DIFF16_OPENDDE_SM80
#define LF_DIFF16_OPENDDE_SM80 0
#endif

#define LF_DIFFGLU80_SLAB_SM80 (LF_DIFF16_BOLTZ_UP_SM80 || LF_DIFF16_OPENDDE_SM80)

namespace diffglu80 {

constexpr int BK = 32;
constexpr int BN = 128;
constexpr int NTHR = 128;
#if LF_DIFF16_BOLTZ_UP_SM80
constexpr int BN3 = 96;
[[maybe_unused]] constexpr int UP3_SLAB_MIN_ROWS = 512;
#endif
#if LF_DIFF16_OPENDDE_SM80
[[maybe_unused]] constexpr int UP2_SLAB_MIN_ROWS = 768;
#endif

#define DGLU80_DEV __device__ __forceinline__

DGLU80_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DGLU80_DEV int sw32(int row, int c8) { return row * 32 + (c8 ^ (((row >> 1) & 3) << 3)); }
DGLU80_DEV uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

// Guard sm_80+ PTX cleanly so T4 (sm_75) builds with 0 errors and 0 B spills.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
DGLU80_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DGLU80_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DGLU80_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DGLU80_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
DGLU80_DEV void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
DGLU80_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
DGLU80_DEV void cp_commit() {}
template <int N> DGLU80_DEV void cp_wait() {}
DGLU80_DEV void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
DGLU80_DEV void mmaH(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// Pack row-major W [C][2*I] into contiguous [I/64][C/32][128][32] SwiGLU tiles.
// Tile nt covers hidden cols [nt*64 .. nt*64+63] with rows:
//   0..31: W1a(nt*64+0..31), 32..63: W1b(nt*64+0..31), 64..95: W1a(nt*64+32..63), 96..127: W1b(nt*64+32..63).
__global__ void __launch_bounds__(256)
packW80K(const half* __restrict__ W, int C, int I, half* __restrict__ out)
#if LF_OWN_DIFF_TC
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t N = (size_t)(2 * I);
  const size_t tot = (size_t)C * N;
  if (e >= tot) return;
  const int k_in = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int row = (int)(r1 & 127);
  const size_t r2 = r1 >> 7;
  const int kc = C >> 5;
  const int kt = (int)(r2 % (size_t)kc);
  const int nt = (int)(r2 / (size_t)kc);
  const int k = kt * 32 + k_in;
  const int wn = row >> 6, loc = row & 63;
  const int h = nt * 64 + wn * 32 + (loc & 31);
  const int col = (loc < 32) ? h : (I + h);
  out[e] = W[(size_t)k * N + (size_t)col];
}
#else
;
#endif

// 4-warp (2x2) exact FP16-input / FP32-accum HMMA mainloop for BN=128, BM in {96, 128, 160, 192}, ST in {2, 3, 4}.
template <int BM, int ST>
DGLU80_DEV void mainloop4w(const half* __restrict__ X, const half* __restrict__ Wt,
                           int m0, int rows, int K, uint8_t* smem,
                           float (&acc)[BM / 32][8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int MI = BM / 32;
  constexpr int NJ = BN / 32;          // 4
  constexpr int PA = BM / 32;
  constexpr int PB = BN / 32;          // 4
  constexpr uint32_t STAGE_B = (uint32_t)((BM + BN) * BK * 2);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK * 2);
  constexpr size_t B_KSTRIDE = 4096;   // 128 * 32 halves per K-chunk

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int kc = K >> 5;

  const uint32_t smBase = su32(smem);
  const int c8 = (tid & 3) << 3, r0cp = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0cp, c8) * 2);
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)(sw32(r0cp, c8) * 2);

  const int rBaseA = m0 + r0cp;
  const half* gB = Wt + (size_t)r0cp * 32 + c8;
  // Precompute per-piece A pointers & validity predicates once before the K-loop (0 IMAD.WIDE in inner loop).
  // For BM=192 (PA=6, tight 255-reg budget), store 1 base pointer + 32-row stride + 6-bit validity mask.
  const half* gA[BM <= 160 ? PA : 1];
  bool okA[BM <= 160 ? PA : 1];
  const half* gA0_192 = nullptr;
  const size_t rowStride32 = (size_t)32 * (size_t)K;
  uint32_t okMask192 = 0u;
  if constexpr (BM <= 160) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int r = rBaseA + p * 32;
      okA[p] = (r < rows);
      gA[p] = X + (size_t)(okA[p] ? r : 0) * (size_t)K + c8;
    }
  } else {
    gA0_192 = X + (size_t)(rBaseA < rows ? rBaseA : 0) * (size_t)K + c8;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      if (rBaseA + p * 32 < rows) okMask192 |= (1u << p);
    }
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    if constexpr ((STAGE_B & (STAGE_B - 1u)) == 0u && (ST & (ST - 1)) == 0)
      return (o + STAGE_B) & (RING_B - 1u);
    else {
      o += STAGE_B;
      return (o == RING_B) ? 0u : o;
    }
  };

  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOffA = (size_t)k * 32;
    const uint32_t dstA = dA0 + stByte;
    if constexpr (BM <= 160) {
#pragma unroll
      for (int p = 0; p < PA; ++p) cp16(dstA + (uint32_t)(p * 2048), gA[p] + kOffA, okA[p]);
    } else {
      const half* aPtr = gA0_192 + kOffA;
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = ((okMask192 & (1u << p)) != 0u);
        cp16(dstA + (uint32_t)(p * 2048), ok ? (aPtr + (size_t)p * rowStride32) : gA0_192, ok);
      }
    }
    const half* bPtr = gB + (size_t)k * B_KSTRIDE;
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)(p * 2048), bPtr + p * 1024, true);
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  uint32_t af[2][4], bf[NJ][4];
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) ldsm4(bf[nj], bBase + (uint32_t)(nj * 1024));
    ldsm4(af[0], aBase);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      if (mi + 1 < MI) ldsm4(af[(mi + 1) & 1], aBase + (uint32_t)((mi + 1) * 1024));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        mmaH(acc[mi][2 * nj],     af[mi & 1], bf[nj][0], bf[nj][1]);
        mmaH(acc[mi][2 * nj + 1], af[mi & 1], bf[nj][2], bf[nj][3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)X; (void)Wt; (void)m0; (void)rows; (void)K; (void)smem; (void)acc; __trap();
#endif
}

template <int BM>
DGLU80_DEV void upCtaCoords(int rows, int I, int& nt, int& m0) {
  const int nT = I >> 6, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  nt = rem / gm;
  m0 = (mBase + (rem - nt * gm)) * BM;
}

// Exact FP16-input / FP32-accum 2-branch SwiGLU up-projection: out[r, h] = silu((X @ W1a)[r, h]) * (X @ W1b)[r, h].
// Bit-for-bit parity with glu80::upK<half, true>, 0 B spills on sm_75..sm_120.
template <int BM, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
upSwiglu80K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ out,
            int rows, int C, int I)
#if LF_OWN_DIFF_TC
{
  constexpr int LDO = 40;  // 4 warps * 16 rows * 40 * 2 B = 5,120 B << SMEM
  static_assert(4 * 16 * LDO * 2 <= ST * (BM + BN) * BK * 2, "upSwiglu80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (active()/sm80SlabOk())
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  float acc[MI][8][4] = {};
  {
    int nt, m0;
    upCtaCoords<BM>(rows, I, nt, m0);
    mainloop4w<BM, ST>(X, Wp + (size_t)nt * (size_t)C * BN, m0, rows, C, smem, acc);
  }
  __syncthreads();
  int nt, m0;
  upCtaCoords<BM>(rows, I, nt, m0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * 64 + wn * 32, c8 = (lane & 3) * 8, rL = lane >> 2;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");  // keep per-mi epilogue live range tight (0 B spills on BM=192)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* pa = acc[mi][j];
      const float* pb = acc[mi][j + 4];
      const float v0 = pa[0] * sigm(pa[0]) * pb[0];
      const float v1 = pa[1] * sigm(pa[1]) * pb[1];
      const float v2 = pa[2] * sigm(pa[2]) * pb[2];
      const float v3 = pa[3] * sigm(pa[3]) * pb[3];
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(v0, v1);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(v2, v3);
    }
    __syncwarp();
    const int r0 = m0 + wm * (MI * 16) + mi * 16 + rL;
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)r0 * (size_t)I + c0 + c8) =
          *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)(r0 + 8) * (size_t)I + c0 + c8) =
          *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
    if (mi + 1 < MI) __syncwarp();
  }
#else
  (void)X; (void)Wp; (void)out; (void)rows; (void)C; (void)I; __trap();
#endif
}
#else
;
#endif

#if LF_DIFF16_BOLTZ_UP_SM80
// Pack row-major 3-branch W [C][3*I] into contiguous [I/32][C/32][96][32] SwiGLU3 tiles.
// Tile nt covers hidden cols [nt*32 .. nt*32+31] with rows:
//   wn=0 (0..47):  0..15 Wa(0..15), 16..31 Wb(0..15), 32..47 Wu(0..15)
//   wn=1 (48..95): 48..63 Wa(16..31), 64..79 Wb(16..31), 80..95 Wu(16..31).
// 1 CTA per (nt, kt) chunk, 256 threads, 0 integer divisions, 100% coalesced writes.
__global__ void __launch_bounds__(256)
packW3_80K(const half* __restrict__ W, int C, int I, half* __restrict__ out)
#if LF_OWN_DIFF_TC
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const int kc = C >> 5;
  const int bid = (int)blockIdx.x;
  const int nt = bid / kc;
  const int kt = bid - nt * kc;
  const size_t N = (size_t)(3 * I);
  half* dst = out + (size_t)bid * 3072u;
#pragma unroll
  for (int it = 0; it < 12; ++it) {
    const int idx = it * 256 + (int)threadIdx.x;  // 0..3071
    const int row = idx >> 5;                     // 0..95
    const int k_in = idx & 31;                    // 0..31
    const int wn = (row >= 48) ? 1 : 0;
    const int loc = row - wn * 48;                // 0..47
    const int br = loc >> 4;                      // 0=Wa, 1=Wb, 2=Wu
    const int h = nt * 32 + wn * 16 + (loc & 15);
    const int k = kt * 32 + k_in;
    dst[idx] = W[(size_t)k * N + (size_t)(br * I + h)];
  }
#else
  (void)W; (void)C; (void)I; (void)out; __trap();
#endif
}
#else
;
#endif

// 4-warp (2x2) exact FP16-input / FP32-accum HMMA mainloop for BN3=96 (3-branch SwiGLU),
// BM in {96, 128, 160, 192, 224}, ST in {2, 3, 4}.
// Every warp owns MI = BM/32 M-tiles x NJ = 3 ldmatrix.x4 B-tiles (16 Wa + 16 Wb + 16 Wu cols),
// holding all 3 branches for the exact same 16 output columns in registers with 0 cross-warp sync.
template <int BM, int ST>
DGLU80_DEV void mainloop4w3(const half* __restrict__ X, const half* __restrict__ Wt,
                            int m0, int rows, int K, uint8_t* smem,
                            float (&acc)[BM / 32][6][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int MI = BM / 32;
  constexpr int NJ = BN3 / 32;          // 3 (48 cols/warp = 16 Wa + 16 Wb + 16 Wu)
  constexpr int PA = BM / 32;
  constexpr int PB = BN3 / 32;          // 3 (96 rows = 3 x 32 cp.async passes)
  constexpr uint32_t STAGE_B = (uint32_t)((BM + BN3) * BK * 2);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK * 2);
  constexpr size_t B_KSTRIDE = 3072;    // 96 * 32 halves per K-chunk

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int kc = K >> 5;

  const uint32_t smBase = su32(smem);
  const int c8 = (tid & 3) << 3, r0cp = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0cp, c8) * 2);
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)(sw32(r0cp, c8) * 2);

  const int rBaseA = m0 + r0cp;
  const half* gB = Wt + (size_t)r0cp * 32 + c8;
  const half* gA[BM <= 192 ? PA : 1];
  bool okA[BM <= 192 ? PA : 1];
  const half* gA0_hi = nullptr;
  const size_t rowStride32 = (size_t)32 * (size_t)K;
  uint32_t okMaskHi = 0u;
  if constexpr (BM <= 192) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int r = rBaseA + p * 32;
      okA[p] = (r < rows);
      gA[p] = X + (size_t)(okA[p] ? r : 0) * (size_t)K + c8;
    }
  } else {
    gA0_hi = X + (size_t)(rBaseA < rows ? rBaseA : 0) * (size_t)K + c8;
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      if (rBaseA + p * 32 < rows) okMaskHi |= (1u << p);
    }
  }

  // sw32(row, c8) is invariant under +16/+48 row shifts (48 >> 1 = 24 == 0 mod 4), so
  // bOff0 + nj * 1024 (nj = 0, 1, 2) has 0 bank conflicts with constant immediate offsets.
  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * 48 + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    if constexpr ((STAGE_B & (STAGE_B - 1u)) == 0u && (ST & (ST - 1)) == 0)
      return (o + STAGE_B) & (RING_B - 1u);
    else {
      o += STAGE_B;
      return (o == RING_B) ? 0u : o;
    }
  };

  auto issue = [&](uint32_t stByte) {
    const uint32_t dstA = dA0 + stByte;
    if constexpr (BM <= 192) {
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        cp16(dstA + (uint32_t)(p * 2048), gA[p], okA[p]);
        gA[p] += 32;
      }
    } else {
      const half* aPtr = gA0_hi;
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = ((okMaskHi & (1u << p)) != 0u);
        cp16(dstA + (uint32_t)(p * 2048), ok ? (aPtr + (size_t)p * rowStride32) : gA0_hi, ok);
      }
      gA0_hi += 32;
    }
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)(p * 2048), gB + p * 1024, true);
    gB += B_KSTRIDE;
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  uint32_t af[2][4], bf[NJ][4];
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) ldsm4(bf[nj], bBase + (uint32_t)(nj * 1024));
    ldsm4(af[0], aBase);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      if (mi + 1 < MI) ldsm4(af[(mi + 1) & 1], aBase + (uint32_t)((mi + 1) * 1024));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        mmaH(acc[mi][2 * nj],     af[mi & 1], bf[nj][0], bf[nj][1]);
        mmaH(acc[mi][2 * nj + 1], af[mi & 1], bf[nj][2], bf[nj][3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)X; (void)Wt; (void)m0; (void)rows; (void)K; (void)smem; (void)acc; __trap();
#endif
}

template <int BM>
DGLU80_DEV void up3CtaCoords(int rows, int I, int& nt, int& m0) {
  const int nT = I >> 5, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  nt = rem / gm;
  m0 = (mBase + (rem - nt * gm)) * BM;
}

// Exact FP16-input / FP32-accum 3-branch SwiGLU up-projection (Boltz-2 ffwAToB):
//   out[r, h] = silu((X @ Wa)[r, h]) * (X @ Wb)[r, h] * (X @ Wu)[r, h]
// 0 B spills on sm_75..sm_120, >= 2 CTAs/SM on 164 KB sm_80, exact IEEE NaN/Inf propagation.
template <int BM, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
upSwiglu3_80K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ out,
              int rows, int C, int I)
#if LF_OWN_DIFF_TC
{
  constexpr int LDO = 16;  // 4 warps * 16 rows * 16 halves * 2 B = 2,048 B; 0-conflict LDS.128
  static_assert(4 * 16 * LDO * 2 <= ST * (BM + BN3) * BK * 2, "upSwiglu3_80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  float acc[MI][6][4] = {};
  {
    int nt, m0;
    up3CtaCoords<BM>(rows, I, nt, m0);
    mainloop4w3<BM, ST>(X, Wp + (size_t)nt * (size_t)C * BN3, m0, rows, C, smem, acc);
  }
  __syncthreads();
  int nt, m0;
  up3CtaCoords<BM>(rows, I, nt, m0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * 32 + wn * 16;
  const int rL = lane >> 1, c8 = (lane & 1) * 8;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");  // keep per-mi epilogue live range tight (0 B spills)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float* pa = acc[mi][j];
      const float* pb = acc[mi][j + 2];
      const float* pu = acc[mi][j + 4];
      const float v0 = pa[0] * sigmH(pa[0]) * pb[0] * pu[0];
      const float v1 = pa[1] * sigmH(pa[1]) * pb[1] * pu[1];
      const float v2 = pa[2] * sigmH(pa[2]) * pb[2] * pu[2];
      const float v3 = pa[3] * sigmH(pa[3]) * pb[3] * pu[3];
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(v0, v1);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(v2, v3);
    }
    __syncwarp();
    const int r0 = m0 + wm * (MI * 16) + mi * 16 + rL;
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)r0 * (size_t)I + c0 + c8) =
          *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
    if (mi + 1 < MI) __syncwarp();
  }
#else
  (void)X; (void)Wp; (void)out; (void)rows; (void)C; (void)I; __trap();
#endif
}
#else
;
#endif
#endif  // LF_DIFF16_BOLTZ_UP_SM80

#if LF_DIFFGLU80_SLAB_SM80
// Choose once from the weights' own name, before the first pack. On Ampere --fp8
// requests INT8. Its per-job DIFF_I8_MODEL flag is only set after weights load.
enum class SlabModel { None, OpenDDE, Boltz2 };
inline LF_TLS SlabModel slabModel = SlabModel::None;
inline void setSlabModel(const std::string& name) {
  slabModel = SlabModel::None;
  if (!DIFF_HALF || proc().f32 || int8Asked()) return;
  if (LF_DIFF16_OPENDDE_SM80 && (name == "opendde_v2" || name == "opendde")) slabModel = SlabModel::OpenDDE;
  if (LF_DIFF16_BOLTZ_UP_SM80 && name == "boltz2") slabModel = SlabModel::Boltz2;
}

// Static Ampere (sm_80..sm_87) readiness with static card VRAM floor (>= 11 GiB, what a 12 GB card reports: protects 8 and 10 GB cards
// without any per-fold SCRATCH_DIRECT / roomFor() free-memory dependence).
inline bool sm80SlabOk() {
  if (slabModel == SlabModel::None || !DIFF_HALF) return false;
  static const bool ok = [] {
    const int cc = ccOf();
    return bf16Kernels() && cc >= 80 && cc < 89 &&
           cardBytes() >= (11ull << 30) &&
           smHolds(2, (size_t)3 * (128 + BN) * BK * 2);
  }();
  return ok;
}

// Loaded-code portability: probe cudaFuncGetAttributes ptxVersion in [80, 89) before raising SMEM.
// Never throws / never calls lfFailJob: unprobed capture or incompatible PTX cleanly returns false.
template <class Fn>
inline bool probeSm80Attr(Fn fn, size_t smemBytes, const char* name, int& state) {
  if (state != 0) return state == 1;
  if (capturingNow()) return false;
  if (smemBytes > 0 && !smHolds(1, smemBytes)) { state = -1; return false; }
  cudaFuncAttributes a{};
  const cudaError_t err = cudaFuncGetAttributes(&a, fn);
  if (err != cudaSuccess || a.ptxVersion < 80 || a.ptxVersion >= 89) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (smemBytes > 0) smemAttrNamed(fn, smemBytes, name);
  state = 1;
  return true;
}

struct SlabSpec {
  const half* W = nullptr;
  int C = 0;
  int I = 0;
  bool up3 = false;
};

using SlabKey = std::tuple<const half*, int, int, int>;  // (W, C, I, up3)

struct SlabCache {
  wide_ada_slab::HeldSlab storage{};
  uint8_t* slab = nullptr;  // typed view into storage.ptr
  bool     hooked = false;
  bool     prepared = false;
  bool     declined = false;
  std::map<SlabKey, const half*> entries;

  void evict() {
    wide_ada_slab::freeHeldSlabOne(storage);
    slab = nullptr;
    prepared = false;
    declined = false;
    entries.clear();
  }

  void decline() {
    evict();
    declined = true;
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS SlabCache SLAB;

// Prepare ONE contiguous heldPool() slab for all eligible diffusion transition weights via wide_ada_slab
// (tracks MODEL_SLAB_HELD_BYTES symmetrically and propagates non-OOM CUDA errors via CK).
// - If previously declined (OOM / incompatible PTX / ineligible), returns false until FORGET_HOOKS resets.
// - Pre-builds the lookup map before taking the GPU slab so host OOM cannot strand the slab.
// - Calls SLAB.evict() BEFORE allocating replacement (peak-VRAM bound).
// - On OOM: caches declined=true and returns false (ZERO lfFailJob/lfExit).
inline bool prepareSlab(const std::vector<SlabSpec>& specs) {
  SLAB.ensureHook();
  if (SLAB.declined) return false;
  if (specs.empty()) { SLAB.prepared = true; return true; }

  struct UniqSpec {
    SlabSpec spec;
    const half** slot = nullptr;
  };
  std::vector<UniqSpec> uniq;
  uniq.reserve(specs.size());
  // Deduplicate directly into the eventual lookup map. Allocate every node before
  // taking the GPU slab, so a host allocation failure cannot strand the slab.
  decltype(SLAB.entries) entries;
  size_t totalBytes = 0;
  for (const auto& s : specs) {
    if (!s.W || s.C <= 0 || s.I <= 0) continue;
    const SlabKey k(s.W, s.C, s.I, s.up3 ? 1 : 0);
    auto [it, inserted] = entries.emplace(k, nullptr);
    if (inserted) {
      uniq.push_back({s, &it->second});
      const size_t cols = (size_t)(s.up3 ? 3 : 2) * (size_t)s.I;
      totalBytes += wide_ada_slab::alignUp256((size_t)s.C * cols * sizeof(half));
    }
  }
  if (uniq.empty()) { SLAB.prepared = true; return true; }

  // O(1) reuse if every weight is already resident.
  bool reuse = (SLAB.slab != nullptr);
  if (reuse) {
    for (const auto& kv : entries) {
      if (!SLAB.entries.count(kv.first)) { reuse = false; break; }
    }
  }
  if (reuse) { SLAB.prepared = true; return true; }

  if (capturingNow()) return false;

  // Probe packer ptxVersion in [80, 89) before allocating slab.
  for (const auto& u : uniq) {
    if (u.spec.up3) {
#if LF_DIFF16_BOLTZ_UP_SM80
      static LF_TLS int stP3 = 0;
      if (!probeSm80Attr(packW3_80K, 0, "diffglu80::packW3_80K", stP3)) { SLAB.decline(); return false; }
#else
      SLAB.decline();
      return false;
#endif
    } else {
      static LF_TLS int stP2 = 0;
      if (!probeSm80Attr(packW80K, 0, "diffglu80::packW80K", stP2)) { SLAB.decline(); return false; }
    }
  }

  // Evict prior slab BEFORE allocating replacement so old and new slabs never coexist.
  SLAB.evict();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    SLAB.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& u : uniq) {
    const auto& s = u.spec;
    half* dst = reinterpret_cast<half*>(guard.slab.ptr + off);
    const size_t cols = (size_t)(s.up3 ? 3 : 2) * (size_t)s.I;
    const size_t nel = (size_t)s.C * cols;
    off += wide_ada_slab::alignUp256(nel * sizeof(half));
    if (s.up3) {
#if LF_DIFF16_BOLTZ_UP_SM80
      const unsigned nblks = (unsigned)((s.I >> 5) * (s.C >> 5));
      packW3_80K<<<nblks, 256, 0, STREAM>>>(s.W, s.C, s.I, dst);
#endif
    } else {
      packW80K<<<blocks(nel), 256, 0, STREAM>>>(s.W, s.C, s.I, dst);
    }
    CK(cudaGetLastError());  // (a launch that failed is a fault, not a full card)
    *u.slot = dst;           // std::map insertions keep earlier nodes in place
  }
  pdlMarkPack();
  SLAB.entries.swap(entries);
  SLAB.storage = guard.release();
  SLAB.slab = SLAB.storage.ptr;
  SLAB.prepared = true;
  return true;
}

inline const half* lookupSlab(const half* W, int C, int I, bool up3) {
  if (SLAB.declined || !SLAB.slab) return nullptr;
  auto it = SLAB.entries.find(SlabKey(W, C, I, up3 ? 1 : 0));
  return (it != SLAB.entries.end()) ? it->second : nullptr;
}

// Exact SM load-balance wave efficiency for static >= 85% gate.
inline bool waveOk(int ctas, int sms, int ctasPerSm) {
  if (ctas < sms || sms <= 0 || ctasPerSm <= 0) return false;
  const int maxPerSm = (ctas + sms - 1) / sms;
  const float eff = (float)ctas / (float)(maxPerSm * sms);
  const float waves = (float)ctas / (float)(sms * ctasPerSm);
  return eff >= 0.85f || waves >= 6.0f;
}
#endif  // LF_DIFFGLU80_SLAB_SM80

inline bool active() {
#if LF_DIFFGLU80_SM80
  static const bool ok = [] {
    const int cc = ccOf();
    return bf16Kernels() && ((cc >= 80 && cc < 89) || (LF_DIFFGLU80_SM89 && cc == 89) || (LF_DIFFGLU80_SM12 && (cc == 120 || cc == 121))) &&
           smHolds(2, (size_t)3 * (128 + BN) * BK * 2);
  }();
  return ok && !SCRATCH_DIRECT;
#else
  return false;
#endif
}

inline bool has164kSmem() {
  static const bool big = smHolds(2, (size_t)4 * (192 + BN) * BK * 2);  // 80 KB x 2 = 160 KB <= 164 KB
  return big;
}

inline const half* packedWeight(const half* W, int C, int I) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(W, C, I);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const size_t nel = (size_t)C * (size_t)(2 * I);
  const size_t bytes = nel * sizeof(half);
  if (!roomFor(bytes)) return nullptr;
  half* dst = poolAllocT<half>(nel);
  packW80K<<<blocks(nel), 256, 0, STREAM>>>(W, C, I, dst);
  pdlMarkPack();
  return cache[key] = dst;
}

// Straggler-aware wave-cost metric (lower is better) for 2-blocks/SM occupancy, anchored to smCount.
inline float tileWaveScore(int rows, int I, int bm, float perf, int sms) {
  const int mt = (rows + bm - 1) / bm;
  const int nt = I >> 6;
  const int ctas = mt * nt;
  const int cap = sms * 2;
  const int fullW = ctas / cap;
  const int rem = ctas % cap;
  float effW = (float)fullW;
  if (rem > 0) {
    const int maxOnSm = (rem + sms - 1) / sms;  // 1 or 2
    effW += (maxOnSm == 1) ? 0.62f : 1.00f;
  }
  return effW * (float)(2 * bm * BN) / perf;
}

inline int selectUpBm(int rows, int I, bool bigSmem) {
  const int sms = gemm16Sms();
  struct Cand { int bm; float perf; };
  const Cand cands[4] = {
    {  96, 0.95f },
    { 128, 1.02f },
    { 160, bigSmem ? 1.08f : 1.06f },
    { 192, bigSmem ? 1.08f : 1.05f },
  };
  int bestBm = 160;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const float sc = tileWaveScore(rows, I, c.bm, c.perf, sms);
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return bestBm;
}

template <int BM, int ST, int MINB>
inline void launchUpTile(const half* X, const half* Wp, half* out, int rows, int C, int I) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN) * BK * 2;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((upSwiglu80K<BM, ST, MINB>), smem, "diffglu80::upSwiglu80K"); attr = true; }
  const unsigned ctas = (unsigned)((I >> 6) * ((rows + BM - 1) / BM));
  upSwiglu80K<BM, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, out, rows, C, I);
}

#if LF_DIFF16_OPENDDE_SM80
// Wave-fill-verified tile selector for 2-branch upSwiglu80K (prefers >= 85% SM wave fill on 108/56 SMs).
inline int selectUpBmSafe(int rows, int I, bool bigSmem) {
  const int sms = gemm16Sms();
  const int nt = I >> 6;
  struct Cand { int bm; float perf; };
  const Cand cands[4] = {
    {  96, 0.95f },
    { 128, 1.02f },
    { 160, bigSmem ? 1.08f : 1.06f },
    { 192, bigSmem ? 1.08f : 1.05f },
  };
  int bestBm = 0;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const int ctas = nt * ((rows + c.bm - 1) / c.bm);
    if (!waveOk(ctas, sms, 2)) continue;
    const float sc = tileWaveScore(rows, I, c.bm, c.perf, sms);
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return bestBm;
}

template <int BM, int ST, int MINB>
inline bool probeUp2Tile() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN) * BK * 2;
  static LF_TLS int st = 0;
  return probeSm80Attr((upSwiglu80K<BM, ST, MINB>), smem, "diffglu80::upSwiglu80K", st);
}

inline bool probeAllUp2Tiles() {
  static LF_TLS int stP2 = 0;
  if (!probeSm80Attr(packW80K, 0, "diffglu80::packW80K", stP2)) return false;
  if (has164kSmem()) {
    return probeUp2Tile<192, 4, 2>() && probeUp2Tile<160, 4, 2>() &&
           probeUp2Tile<128, 4, 2>() && probeUp2Tile< 96, 4, 2>();
  }
  return probeUp2Tile<192, 2, 2>() && probeUp2Tile<160, 2, 2>() &&
         probeUp2Tile<128, 3, 2>() && probeUp2Tile< 96, 3, 2>();
}

inline bool probeUp2Variant(int rows, int I) {
  const bool big = has164kSmem();
  const int bm = selectUpBmSafe(rows, I, big);
  if (bm == 0) return false;
  if (big) {
    if      (bm == 192) return probeUp2Tile<192, 4, 2>();
    else if (bm == 160) return probeUp2Tile<160, 4, 2>();
    else if (bm == 128) return probeUp2Tile<128, 4, 2>();
    else                return probeUp2Tile< 96, 4, 2>();
  }
  if      (bm == 192) return probeUp2Tile<192, 2, 2>();
  else if (bm == 160) return probeUp2Tile<160, 2, 2>();
  else if (bm == 128) return probeUp2Tile<128, 3, 2>();
  else                return probeUp2Tile< 96, 3, 2>();
}

inline bool up2SlabShapeOk(int rows, int C, int I) {
  if (!sm80SlabOk() || rows < UP2_SLAB_MIN_ROWS || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  return selectUpBmSafe(rows, I, has164kSmem()) != 0;
}

template <int BM, int ST, int MINB>
inline bool launchUp2SlabTile(const half* X, const half* Wp, half* out, int rows, int C, int I) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN) * BK * 2;
  if (!probeUp2Tile<BM, ST, MINB>()) return false;
  const unsigned ctas = (unsigned)((I >> 6) * ((rows + BM - 1) / BM));
  upSwiglu80K<BM, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, out, rows, C, I);
  return true;
}

inline bool runUpSwigluSlab(const half* X, const half* W1, half* out, int rows, int C, int I) {
  if (!sm80SlabOk() || rows < UP2_SLAB_MIN_ROWS || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const half* Wp = lookupSlab(W1, C, I, false);
  if (!Wp) return false;
  const bool big = has164kSmem();
  const int bm = selectUpBmSafe(rows, I, big);
  if (bm == 0) return false;
  if (big) {
    if      (bm == 192) return launchUp2SlabTile<192, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) return launchUp2SlabTile<160, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) return launchUp2SlabTile<128, 4, 2>(X, Wp, out, rows, C, I);
    else                return launchUp2SlabTile< 96, 4, 2>(X, Wp, out, rows, C, I);
  }
  if      (bm == 192) return launchUp2SlabTile<192, 2, 2>(X, Wp, out, rows, C, I);
  else if (bm == 160) return launchUp2SlabTile<160, 2, 2>(X, Wp, out, rows, C, I);
  else if (bm == 128) return launchUp2SlabTile<128, 3, 2>(X, Wp, out, rows, C, I);
  else                return launchUp2SlabTile< 96, 3, 2>(X, Wp, out, rows, C, I);
}
#endif  // LF_DIFF16_OPENDDE_SM80

#if LF_DIFF16_BOLTZ_UP_SM80
inline float tileWaveScore3(int rows, int I, int bm, int occ, float perf, int sms) {
  const int mt = (rows + bm - 1) / bm;
  const int nt = I >> 5;
  const int ctas = mt * nt;
  const int cap = sms * occ;
  const int fullW = ctas / cap;
  const int rem = ctas % cap;
  float effW = (float)fullW;
  if (rem > 0) {
    const int maxOnSm = (rem + sms - 1) / sms;
    effW += (float)maxOnSm / (float)occ * (maxOnSm == 1 ? 1.18f : 1.00f);
  }
  return effW * (float)(occ * bm * BN3) / perf;
}

inline int selectUp3Bm(int rows, int I, bool bigSmem) {
  const int sms = gemm16Sms();
  const int nt = I >> 5;
  struct Cand { int bm; int occ; float perf; };
  const Cand cands[5] = {
    {  96, bigSmem ? 3 : 2, 0.94f },
    { 128, 2,               1.01f },
    { 160, 2,               bigSmem ? 1.07f : 1.04f },
    { 192, 2,               bigSmem ? 1.10f : 1.05f },
    { 224, 2,               bigSmem ? 1.12f : 1.04f },
  };
  int bestBm = 0;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const int ctas = nt * ((rows + c.bm - 1) / c.bm);
    if (!waveOk(ctas, sms, c.occ)) continue;
    const float sc = tileWaveScore3(rows, I, c.bm, c.occ, c.perf, sms);
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return bestBm;
}

template <int BM, int ST, int MINB>
inline bool probeUp3Tile() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN3) * BK * 2;
  static LF_TLS int st = 0;
  return probeSm80Attr((upSwiglu3_80K<BM, ST, MINB>), smem, "diffglu80::upSwiglu3_80K", st);
}

inline bool probeAllUp3Tiles() {
  static LF_TLS int stP3 = 0;
  if (!probeSm80Attr(packW3_80K, 0, "diffglu80::packW3_80K", stP3)) return false;
  if (has164kSmem()) {
    return probeUp3Tile<224, 4, 2>() && probeUp3Tile<192, 4, 2>() &&
           probeUp3Tile<160, 4, 2>() && probeUp3Tile<128, 4, 2>() &&
           probeUp3Tile< 96, 4, 2>();
  }
  return probeUp3Tile<224, 2, 2>() && probeUp3Tile<192, 2, 2>() &&
         probeUp3Tile<160, 3, 2>() && probeUp3Tile<128, 3, 2>() &&
         probeUp3Tile< 96, 3, 2>();
}

inline bool probeUp3Variant(int rows, int I) {
  const bool big = has164kSmem();
  const int bm = selectUp3Bm(rows, I, big);
  if (bm == 0) return false;
  if (big) {
    if      (bm == 224) return probeUp3Tile<224, 4, 2>();
    else if (bm == 192) return probeUp3Tile<192, 4, 2>();
    else if (bm == 160) return probeUp3Tile<160, 4, 2>();
    else if (bm == 128) return probeUp3Tile<128, 4, 2>();
    else                return probeUp3Tile< 96, 4, 2>();
  }
  if      (bm == 224) return probeUp3Tile<224, 2, 2>();
  else if (bm == 192) return probeUp3Tile<192, 2, 2>();
  else if (bm == 160) return probeUp3Tile<160, 3, 2>();
  else if (bm == 128) return probeUp3Tile<128, 3, 2>();
  else                return probeUp3Tile< 96, 3, 2>();
}

inline bool up3ShapeOk(int rows, int C, int I) {
  if (!sm80SlabOk() || rows < UP3_SLAB_MIN_ROWS || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 31) != 0) return false;
  return selectUp3Bm(rows, I, has164kSmem()) != 0;
}

template <int BM, int ST, int MINB>
inline bool launchUp3Tile(const half* X, const half* Wp, half* out, int rows, int C, int I) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN3) * BK * 2;
  if (!probeUp3Tile<BM, ST, MINB>()) return false;
  const unsigned ctas = (unsigned)((I >> 5) * ((rows + BM - 1) / BM));
  upSwiglu3_80K<BM, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, out, rows, C, I);
  return true;
}

inline bool runUpSwiglu3(const half* X, const half* W1, half* out, int rows, int C, int I) {
  if (!sm80SlabOk() || rows < UP3_SLAB_MIN_ROWS || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 31) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const half* Wp = lookupSlab(W1, C, I, true);
  if (!Wp) return false;
  const bool big = has164kSmem();
  const int bm = selectUp3Bm(rows, I, big);
  if (bm == 0) return false;
  if (big) {
    if      (bm == 224) return launchUp3Tile<224, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 192) return launchUp3Tile<192, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) return launchUp3Tile<160, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) return launchUp3Tile<128, 4, 2>(X, Wp, out, rows, C, I);
    else                return launchUp3Tile< 96, 4, 2>(X, Wp, out, rows, C, I);
  }
  if      (bm == 224) return launchUp3Tile<224, 2, 2>(X, Wp, out, rows, C, I);
  else if (bm == 192) return launchUp3Tile<192, 2, 2>(X, Wp, out, rows, C, I);
  else if (bm == 160) return launchUp3Tile<160, 3, 2>(X, Wp, out, rows, C, I);
  else if (bm == 128) return launchUp3Tile<128, 3, 2>(X, Wp, out, rows, C, I);
  else                return launchUp3Tile< 96, 3, 2>(X, Wp, out, rows, C, I);
}
#endif  // LF_DIFF16_BOLTZ_UP_SM80

#if LF_DIFFGLU80_SLAB_SM80
// Load-time (and post-FORGET_HOOKS) priming: probes all eligible tiles/packers, packs only weights
// this build & card can launch, preflights upfront room once at load, and cleanly declines on OOM
// (zero lfFailJob/lfExit, zero per-fold roomFor() dependence, identical across cold/--serve/capture).
inline void prepareModel() {
  if (!sm80SlabOk()) return;
  SLAB.ensureHook();
  if (SLAB.prepared || SLAB.declined) return;
  if (capturingNow()) return;

  const std::string Tn = "diffusion.transformer";
  if (!M.has(Tn + ".channels") || !M.has(Tn + ".blocksPerSuperBlock")) {
    SLAB.decline();
    return;
  }
  const int C = (int)M.meta(Tn + ".channels");
  const int perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock");
  const int factor = M.has(Tn + ".transitionFactor") ? (int)M.meta(Tn + ".transitionFactor") : 2;
  const int I = C * factor;
  if (C <= 0 || (C & 31) != 0 || perSuper <= 0 || I <= 0) {
    SLAB.decline();
    return;
  }

  struct NamedTarget {
    std::string w1;
    int C = 0;
    int I = 0;
    bool up3 = false;
  };
  std::vector<NamedTarget> targets;
  std::vector<std::string> cold;
  std::set<std::tuple<std::string, int, int, int>> seen;
  size_t estSlabBytes = 0;
  [[maybe_unused]] bool anyUp3 = false;
  [[maybe_unused]] bool anyUp2 = false;

  for (int sb = 0; hasW(Tn + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection"); ++sb) {
    for (int k = 0; k < perSuper; ++k) {
      const std::string B = Tn + ".superBlocks." + std::to_string(sb) + ".blocks." + std::to_string(k);
      const std::string f1 = B + ".ffwTransition1";
      if (!hasW(f1)) continue;
      const bool upB = hasW(B + ".ffwAToB");
      if (upB != (slabModel == SlabModel::Boltz2)) continue;
      if (upB) {
#if LF_DIFF16_BOLTZ_UP_SM80
        const std::string fUp = B + ".ffwAToB";
        if ((I & 31) != 0 || lenW(f1) != (size_t)C * (size_t)(2 * I) || lenW(fUp) != (size_t)C * (size_t)I) continue;
        bool u = false;
        const std::string w1B = upGatedTransition1(B, C, I, u);
        if (!u || lenW(w1B) != (size_t)C * (size_t)(3 * I)) continue;
        if (seen.insert({w1B, C, I, 1}).second) {
          targets.push_back({w1B, C, I, true});
          cold.push_back(f1);
          cold.push_back(fUp);
          cold.push_back(w1B);
          estSlabBytes += wide_ada_slab::alignUp256((size_t)C * (size_t)(3 * I) * sizeof(half));
          anyUp3 = true;
        }
#endif
      } else {
#if LF_DIFF16_OPENDDE_SM80
        if ((I & 63) != 0 || lenW(f1) != (size_t)C * (size_t)(2 * I)) continue;
        if (seen.insert({f1, C, I, 0}).second) {
          targets.push_back({f1, C, I, false});
          cold.push_back(f1);
          estSlabBytes += wide_ada_slab::alignUp256((size_t)C * (size_t)(2 * I) * sizeof(half));
          anyUp2 = true;
        }
#endif
      }
    }
  }
  if (targets.empty()) { SLAB.decline(); return; }

  // Pre-probe packer + all card tile variants before allocating any memory.
#if LF_DIFF16_BOLTZ_UP_SM80
  if (anyUp3 && !probeAllUp3Tiles()) { SLAB.decline(); return; }
#endif
#if LF_DIFF16_OPENDDE_SM80
  if (anyUp2 && !probeAllUp2Tiles()) { SLAB.decline(); return; }
#endif

  // Upfront load-time room check covering both the packed slab and any cold f16 mirrors/concats.
  const size_t estTotal = estSlabBytes + coldHalfBytes(cold);
  if (estTotal > 0 && !roomFor(estTotal)) {
    SLAB.decline();
    return;
  }

  std::vector<SlabSpec> specs;
  specs.reserve(targets.size());
  for (const auto& t : targets) {
    const half* W = Wh(t.w1);
    if (!W) { SLAB.decline(); return; }
    specs.push_back({ W, t.C, t.I, t.up3 });
  }
  prepareSlab(specs);
}

// 1-bool pre-fold guard (no-op once prepared or declined at load; re-primes eagerly after FORGET_HOOKS).
inline void ensurePrepared() {
  SLAB.ensureHook();
  if (!SLAB.prepared && !SLAB.declined && !capturingNow()) prepareModel();
}
#endif  // LF_DIFFGLU80_SLAB_SM80

inline bool runUpSwiglu(const half* X, const half* W1, half* out, int rows, int C, int I) {
#if LF_TC5_DIFF_UP && defined(LF_AF3_MAIN_TU)
  // CC 100 is intentionally outside active(). A miss leaves both GEMMs to the caller.
  if (ccOf() == 100) return tc5diffup::run(X, W1, out, rows, C, I);
#endif
#if LF_DIFF16_OPENDDE_SM80
  if (slabModel == SlabModel::OpenDDE && sm80SlabOk()) {
    // On a short tail or a declined pack let the caller try its usual upPlainW.
    return runUpSwigluSlab(X, W1, out, rows, C, I);
  }
#endif
  const int cc = ccOf();
  if (!active() || ((cc == 89 || cc == 120 || cc == 121) && rows < 1536) || rows <= 0 || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const half* Wp = packedWeight(W1, C, I);
  if (!Wp) return false;
  const bool big = has164kSmem();
  const int bm = selectUpBm(rows, I, big);
  if (big) {
    if      (bm == 192) launchUpTile<192, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) launchUpTile<160, 4, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) launchUpTile<128, 4, 2>(X, Wp, out, rows, C, I);
    else                launchUpTile< 96, 4, 2>(X, Wp, out, rows, C, I);
  } else {
    if      (bm == 192) launchUpTile<192, 2, 2>(X, Wp, out, rows, C, I);
    else if (bm == 160) launchUpTile<160, 2, 2>(X, Wp, out, rows, C, I);
    else if (bm == 128) launchUpTile<128, 3, 2>(X, Wp, out, rows, C, I);
    else                launchUpTile< 96, 3, 2>(X, Wp, out, rows, C, I);
  }
  return true;
}

#undef DGLU80_DEV
}  // namespace diffglu80

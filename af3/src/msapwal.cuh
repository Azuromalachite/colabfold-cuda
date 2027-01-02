// msapwal.cuh - the MSA's pair-weighted averaging taken on the LayerNorm'd rows, the whole step in one kernel (sm_80 and
// later, f16 rows, eight heads over 64 MSA channels, heads of 32 or wider).
//   msa[s][i] += (sigmoid(ln[s][i] Wg) * sum_j w[h][i][j] (ln[s][j] Wv)) Wout
// The value projection is linear, so the weighted sum commutes with it: sum_j w[h][i][j] (ln[s][j] Wv_h) =
// (sum_j w[h][i][j] ln[s][j]) Wv_h. msapwa.cuh's form projects first - a GEMM that writes [rows, tokens, 2 heads D] (2 GB at
// 7,721 x 261 of 8 x 32), a kernel that reads it and writes [rows, tokens, heads D], and a GEMM that reads that: 10.8 ms a
// block on an A100, every step at the card's memory rate. Here the sum is taken on the 64-channel rows a head (twice the
// products where heads x 64 = 2 heads D: Boltz-2, Chai-1) and nothing wider than the rows it reads and the MSA it adds to
// ever leaves the block: its operand is 0.26 GB, in L2 across a row group's token tiles.
// A block is 16 tokens i, SG = 2 alignment rows s and all eight heads, a warp a head: the keys j in chunks of 32 (the
// weights' rows of each head and the rows' 64 channels by cp.async, the rows read by ldmatrix.trans), then the three
// projections on the tensor cores out of shared memory, their weights read from the device in fragment order (pack).
#pragma once
#include "kshard.h"
#ifndef LF_MSAPWAL_SM12
#define LF_MSAPWAL_SM12 1   // RTX PRO 6000 trunk at 200 / 400 tokens: Chai-1 -16.0 / -8.6%, Boltz-2 -11.2 / -2.7%
#endif
namespace pwal {
// whether an SM holds this many blocks of this much shared memory (the donor's common.cuh smHolds)
inline bool smHolds(int blocksAnSm, size_t bytes) {
  static const int perSm = [] { int dev = 0, v = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return v; }();
  return (size_t)perSm >= blocksAnSm * (bytes + 1024);
}
constexpr int R = 16, KC = 32, CM = 64, HW = 8, SG = 2, N = SG * CM, NT = N / 8, LDA = KC * 2 + 16, LDB = CM * 2 + 16;
template <int D> struct Geo {
  static constexpr int WD = HW * D, LDG = WD * 2 + 16;
  static constexpr size_t STAGE = (size_t)HW * R * LDA + (size_t)SG * KC * LDB, TB = (size_t)HW * SG * R * LDB, GB = (size_t)SG * R * LDG;
  static constexpr size_t WORK = 2 * STAGE > TB ? (2 * STAGE > GB ? 2 * STAGE : GB) : (TB > GB ? TB : GB);
  static constexpr size_t smem() { return WORK + (size_t)SG * R * LDB; }
  // the fragment-ordered weights: [head][k step of 16][8 columns][lane] and the output's [8 columns][k step][lane], two words each
  static constexpr size_t PV = (size_t)HW * (CM / 16) * (D / 8) * 32, PO = (size_t)(CM / 8) * (WD / 16) * 32;
};
// W [K][Nw] f16 row-major -> a lane's B fragments of mma.m16n8k16 for the 8 columns from n0 and the 16 k from k0
template <int D> __global__ void packK(const half* __restrict__ Wv, const half* __restrict__ Wg, const half* __restrict__ Wo,
                                       uint2* __restrict__ Pv, uint2* __restrict__ Pg, uint2* __restrict__ Po)
#if LF_OWN(5)
{
  if constexpr ((D == 64 && LF_NEVER_CC8) || (D == 32 && (LF_ON_SM90A || LF_ON_SM100A))) LF_TRAP      // (has(): cc 8 or (cc 12 && D==32), !hopperKernels())
  using G = Geo<D>;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  auto frag = [](const half* W, int ld, int k0, int n) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(W);
    auto two = [&](int k) { return (uint32_t)u[(size_t)k * ld + n] | (uint32_t)u[(size_t)(k + 1) * ld + n] << 16; };
    return make_uint2(two(k0), two(k0 + 8));
  };
  if (e < G::PV) {
    const int lane = e % 32, t = (int)(e / 32), nt = t % (D / 8), ks = (t / (D / 8)) % (CM / 16), h = t / ((D / 8) * (CM / 16));
    const int k0 = ks * 16 + (lane & 3) * 2, n = h * D + nt * 8 + (lane >> 2);
    Pv[e] = frag(Wv, G::WD, k0, n); Pg[e] = frag(Wg, G::WD, k0, n);
  }
  if (e < G::PO) {
    const int lane = e % 32, t = (int)(e / 32), ks = t % (G::WD / 16), nt = t / (G::WD / 16);
    Po[e] = frag(Wo, CM, ks * 16 + (lane & 3) * 2, nt * 8 + (lane >> 2));
  }
}
#else
;
#endif
template <int D, bool G_DIRECT = false, class MT = float>
__global__ void __launch_bounds__(HW * 32, 2) pwalK(const half* __restrict__ ln, const half* __restrict__ w, const uint2* __restrict__ Pv,
    const uint2* __restrict__ Pg, const uint2* __restrict__ Po, float* __restrict__ msa, int S, int n, int ldw, const float* __restrict__ mask)
#if LF_OWN(1)
{
  if constexpr ((D == 64 && LF_NEVER_CC8) || (D == 32 && (LF_ON_SM90A || LF_ON_SM100A)) || (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8)) LF_TRAP      // (has(): cc 8 or (cc 12 && D==32), !hopperKernels(); msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  using G = Geo<D>;
  constexpr int LDG = G::LDG, WD = G::WD;
  constexpr size_t STAGE = G::STAGE;
  static_assert(CM / 8 == HW && D % 8 == 0 && (HW * R * KC / 8) % (HW * 32) == 0 && (SG * KC * CM / 8) % (HW * 32) == 0 && SG * R * CM / 8 == HW * 32, "whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Ls = sm + G::WORK;                       // this block's own rows (the gate's operand): [SG][16 i][64]
  const int it = (n + R - 1) / R, ti = blockIdx.x % it, sg = blockIdx.x / it, i0 = ti * R, s0 = sg * SG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  auto issue = [&](int k0, int st) {
    int i0L = i0, s0L = s0;
    if constexpr (G_DIRECT) asm volatile("" : "+r"(i0L), "+r"(s0L), "+r"(k0));
    unsigned char* dst = sm + st * STAGE;
#pragma unroll
    for (int p = threadIdx.x; p < HW * R * KC / 8; p += HW * 32) {
      const int r = p / (KC / 8), q = p % (KC / 8), j = k0 + q * 8, h = r / R, i = i0L + r % R;
      const bool ok = i < n && j < ldw;
      cpAsync16(dst + r * LDA + q * 16, w + ((size_t)h * n + (ok ? i : 0)) * ldw + (ok ? j : 0), ok);
    }
    unsigned char* db = dst + HW * R * LDA;
#pragma unroll
    for (int p = threadIdx.x; p < SG * KC * CM / 8; p += HW * 32) {
      const int q = p % (CM / 8), row = p / (CM / 8), j = k0 + row % KC, s = s0L + row / KC;
      // (mask [S][n], or null: a value row it zeroes - chai-1's - is a key not read. Zeros and ones only: a fractional
      // one would count as 1 here, where msaMaskedHeads8K multiplies by it)
      const bool ok = s < S && j < n && (!mask || mask[(size_t)s * n + j] != 0.f);
      cpAsync16(db + row * LDB + q * 16, ln + ((size_t)(ok ? s : 0) * n + (ok ? j : 0)) * CM + q * 8, ok);
    }
    cpCommit();
  };
  {
    const int row = threadIdx.x / (CM / 8), q = threadIdx.x % (CM / 8), s = s0 + row / R, i = i0 + row % R;
    const bool ok = s < S && i < n;
    cpAsync16(Ls + row * LDB + q * 16, ln + ((size_t)(ok ? s : 0) * n + (ok ? i : 0)) * CM + q * 8, ok);
  }
  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }
  const int chunks = (n + KC - 1) / KC;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), nl = lane >> 4;
  issue(0, 0);
#pragma unroll 1
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch & 1;
    cpWait<0>();
    __syncthreads();
    if (ch + 1 < chunks) issue((ch + 1) * KC, st ^ 1);
    const unsigned char* As = sm + st * STAGE; const unsigned char* Bs = As + HW * R * LDA;
#pragma unroll
    for (int ks = 0; ks < KC / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        const int c = (nt + nl) * 8;
        uint32_t vb[4];
        ldsm4t(vb, Bs + ((c / CM) * KC + ks * 16 + kl) * LDB + (c % CM) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
  }
  __syncthreads();                                        // (every warp out of the stages: the averaged rows go over them)
  // the head's averaged rows T [h][s][16 i][64] as halves, the A operand of the value projection
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    unsigned char* tr = sm + ((size_t)(warp * SG + nt / (CM / 8)) * R + g) * LDB + ((nt % (CM / 8)) * 8 + tig * 2) * 2;
    *reinterpret_cast<half2*>(tr) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
    *reinterpret_cast<half2*>(tr + 8 * LDB) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
  }
  __syncthreads();
  unsigned char* Gb = G_DIRECT ? (sm + G::WORK + (size_t)SG * R * LDB) : sm;
  if constexpr (G_DIRECT) {
    // Stream 2 nt columns at a time directly into extra SMEM (sm_80 164 KiB keeps 2 CTAs/SM: 2*(76800+1024)=155648 B),
    // dropping peak accumulator regs 128 -> 32 and cutting the 176 B (172/172 B spill) stack spill to 0 B (0/0) with zero extra barriers.
#pragma unroll
    for (int nt0 = 0; nt0 < D / 8; nt0 += 2) {
      float va[SG][2][4], ga[SG][2][4];
#pragma unroll
      for (int mt = 0; mt < SG; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          va[mt][nt][0] = va[mt][nt][1] = va[mt][nt][2] = va[mt][nt][3] = 0.f;
          ga[mt][nt][0] = ga[mt][nt][1] = ga[mt][nt][2] = ga[mt][nt][3] = 0.f;
        }
      }
#pragma unroll
      for (int ks = 0; ks < CM / 16; ++ks) {
        uint32_t at[SG][4], al[SG][4];
#pragma unroll
        for (int mt = 0; mt < SG; ++mt) {
          ldsm4(at[mt], sm + ((size_t)(warp * SG + mt) * R + (lane & 15)) * LDB + ks * 32 + (lane >> 4) * 16);
          ldsm4(al[mt], Ls + (mt * R + (lane & 15)) * LDB + ks * 32 + (lane >> 4) * 16);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const size_t f = ((size_t)(warp * (CM / 16) + ks) * (D / 8) + nt0 + nt) * 32 + lane;
          const uint2 bv = Pv[f], bg = Pg[f];
#pragma unroll
          for (int mt = 0; mt < SG; ++mt) { mma16816(va[mt][nt], at[mt], bv.x, bv.y); mma16816(ga[mt][nt], al[mt], bg.x, bg.y); }
        }
      }
#pragma unroll
      for (int mt = 0; mt < SG; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          unsigned char* gr = Gb + (size_t)(mt * R + g) * LDG + (warp * D + (nt0 + nt) * 8 + tig * 2) * 2;
          *reinterpret_cast<half2*>(gr) = __floats2half2_rn(va[mt][nt][0] * ::sigmH(ga[mt][nt][0]), va[mt][nt][1] * ::sigmH(ga[mt][nt][1]));
          *reinterpret_cast<half2*>(gr + 8 * LDG) = __floats2half2_rn(va[mt][nt][2] * ::sigmH(ga[mt][nt][2]), va[mt][nt][3] * ::sigmH(ga[mt][nt][3]));
        }
      }
    }
    __syncthreads();
  } else {
    float va[SG][D / 8][4], ga[SG][D / 8][4];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) {
#pragma unroll
      for (int nt = 0; nt < D / 8; ++nt) { va[mt][nt][0] = va[mt][nt][1] = va[mt][nt][2] = va[mt][nt][3] = 0.f; ga[mt][nt][0] = ga[mt][nt][1] = ga[mt][nt][2] = ga[mt][nt][3] = 0.f; }
    }
    // (a k step's A fragments of every row group first, then each weight fragment read once for them all: the fragment loads
    // sit behind the shared loads' memory clobbers and would otherwise be repeated a row group)
#pragma unroll
    for (int ks = 0; ks < CM / 16; ++ks) {
      uint32_t at[SG][4], al[SG][4];
#pragma unroll
      for (int mt = 0; mt < SG; ++mt) {
        ldsm4(at[mt], sm + ((size_t)(warp * SG + mt) * R + (lane & 15)) * LDB + ks * 32 + (lane >> 4) * 16);
        ldsm4(al[mt], Ls + (mt * R + (lane & 15)) * LDB + ks * 32 + (lane >> 4) * 16);
      }
#pragma unroll
      for (int nt = 0; nt < D / 8; ++nt) {
        const size_t f = ((size_t)(warp * (CM / 16) + ks) * (D / 8) + nt) * 32 + lane;
        const uint2 bv = Pv[f], bg = Pg[f];
#pragma unroll
        for (int mt = 0; mt < SG; ++mt) { mma16816(va[mt][nt], at[mt], bv.x, bv.y); mma16816(ga[mt][nt], al[mt], bg.x, bg.y); }
      }
    }
    __syncthreads();                                        // (T read by every warp: the gated values go over it)
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) {
#pragma unroll
      for (int nt = 0; nt < D / 8; ++nt) {
        unsigned char* gr = sm + (size_t)(mt * R + g) * LDG + (warp * D + nt * 8 + tig * 2) * 2;
        *reinterpret_cast<half2*>(gr) = __floats2half2_rn(va[mt][nt][0] * ::sigmH(ga[mt][nt][0]), va[mt][nt][1] * ::sigmH(ga[mt][nt][1]));
        *reinterpret_cast<half2*>(gr + 8 * LDG) = __floats2half2_rn(va[mt][nt][2] * ::sigmH(ga[mt][nt][2]), va[mt][nt][3] * ::sigmH(ga[mt][nt][3]));
      }
    }
    __syncthreads();
  }
  // the output projection: this warp's 8 of the 64 MSA channels, over all heads' gated values
  float oa[SG][4];
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) { oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < WD / 16; ++ks) {
    uint32_t a[SG][4];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { ldsm4(a[mt], Gb + (size_t)(mt * R + (lane & 15)) * LDG + ks * 32 + (lane >> 4) * 16); }
    const uint2 b = Po[((size_t)warp * (WD / 16) + ks) * 32 + lane];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { mma16816(oa[mt], a[mt], b.x, b.y); }
  }
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) {
    const int s = s0 + mt, r0 = i0 + g, r1 = r0 + 8;
    if (s < S) {
      if (r0 < n) msaAdd2<MT>(msa, (((size_t)s * n + r0) * CM + warp * 8 + tig * 2) >> 1, oa[mt][0], oa[mt][1]);
      if (r1 < n) msaAdd2<MT>(msa, (((size_t)s * n + r1) * CM + warp * 8 + tig * 2) >> 1, oa[mt][2], oa[mt][3]);
    }
  }
}
#else
;
#endif
// whether this card, MSA width and head shape have the kernel: an Ampere-class card, eight heads over 64 channels, and heads
// of 32 or wider (narrower, the sum on the rows is four or more times the products of the sum on the values)
inline bool has(int Cm, int heads, int d, int n) {
  // (and to 512 tokens: against msapwa.cuh's chain its time a block goes as -0.39 n + 6.7e-4 n^2 us on an A100 at 7,721 rows -
  // Boltz-2's trunk -56 ms at 261 tokens, -21 at 522, +374 at 1,044: the doubled products overtake the bytes saved near 580)
#if LF_MSAPWAL_SM12
  const int ccM = ccMajor();
  if ((ccM != 8 && !(ccM == 12 && d == 32)) || hopperKernels() || Cm != CM || heads != HW || (d != 32 && d != 64) || n > 512) return false;
#else
  if (ccMajor() != 8 || hopperKernels() || Cm != CM || heads != HW || (d != 32 && d != 64) || n > 512) return false;
#endif
  return smHolds(2, d == 32 ? Geo<32>::smem() : Geo<64>::smem());
}
template <int D>
inline void launch(const half* ln, const half* w, const half* Wv, const half* Wg, const half* Wo, float* msa, int S, int n, int ldw, const float* mask, bool m16 = false) {
  using G = Geo<D>;
  const size_t nb = (size_t)((n + R - 1) / R) * ((S + SG - 1) / SG);
  if (nb >= (1ull << 31)) { fprintf(stderr, "pwal: %zu blocks\n", nb); lfExit(1); }
  uint2* P = scratch<uint2>("msaatt.pwal", 2 * G::PV + G::PO);
  packK<D><<<blocks(std::max(G::PV, G::PO), 256), 256, 0, STREAM>>>(Wv, Wg, Wo, P, P + G::PV, P + 2 * G::PV);
#if LF_MSA_BF16
  if (m16) {
    if constexpr (D == 64) {
      static const bool directG = smHolds(2, G::smem() + G::GB);
      if (directG) {
        constexpr size_t smD = G::smem() + G::GB;
        static LF_TLS bool attrD16 = false;
        if (!attrD16) { smemAttr((pwalK<D, true, __nv_bfloat16>), (int)smD); attrD16 = true; }
        pwalK<D, true, __nv_bfloat16><<<(unsigned)nb, HW * 32, smD, STREAM>>>(ln, w, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldw, mask);
        return;
      }
    }
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttr((pwalK<D, false, __nv_bfloat16>), (int)G::smem()); attr16 = true; }
    pwalK<D, false, __nv_bfloat16><<<(unsigned)nb, HW * 32, G::smem(), STREAM>>>(ln, w, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldw, mask);
    return;
  }
#else
  (void)m16;
#endif
  if constexpr (D == 64) {
    static const bool directG = smHolds(2, G::smem() + G::GB);
    if (directG) {
      constexpr size_t smD = G::smem() + G::GB;
      static LF_TLS bool attrD = false;
      if (!attrD) { smemAttr((pwalK<D, true, float>), (int)smD); attrD = true; }
      pwalK<D, true, float><<<(unsigned)nb, HW * 32, smD, STREAM>>>(ln, w, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldw, mask);
      return;
    }
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((pwalK<D, false, float>), (int)G::smem()); attr = true; }
  pwalK<D, false, float><<<(unsigned)nb, HW * 32, G::smem(), STREAM>>>(ln, w, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldw, mask);
}
// ln [S][n][64]; w [8][n][ldw], its columns from n zero; Wv, Wg [64][8 d]; Wo [8 d][64]; msa [S][n][64] f32/bf16, added to;
// mask: null, or [S][n] of 0 / 1 - the rows whose VALUES count (the gate reads every row)
inline void run(const half* ln, const half* w, const half* Wv, const half* Wg, const half* Wo, float* msa, int S, int n, int ldw, int d,
                const float* mask = nullptr, bool m16 = false) {
  if (d == 32) launch<32>(ln, w, Wv, Wg, Wo, msa, S, n, ldw, mask, m16);
  else launch<64>(ln, w, Wv, Wg, Wo, msa, S, n, ldw, mask, m16);
}
}  // namespace pwal
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(1) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void pwal::pwalK<32, false, __nv_bfloat16>(const half*, const half*, const uint2*, const uint2*, const uint2*, float*, int, int, int, const float*);
template __global__ void pwal::pwalK<64, false, __nv_bfloat16>(const half*, const half*, const uint2*, const uint2*, const uint2*, float*, int, int, int, const float*);
template __global__ void pwal::pwalK<64, true, __nv_bfloat16>(const half*, const half*, const uint2*, const uint2*, const uint2*, float*, int, int, int, const float*);
#endif

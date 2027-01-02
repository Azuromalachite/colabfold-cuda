// msaatt8.cuh - fused MSA pair-weighted-averaging front end and back end for the AF3 family's 64-channel MSA, 8 heads of
// D = 8 (AF3, OpenBind-0) or D = 32 (Boltz-2, RoseTTAFold3, Chai-1), f16:
// 1) vgToHeadsK: [v, gate] = ln @ [Wv, Wg] with msaVToHeads' layout change in the same kernel - v straight into the head layout
//    vh[h][j][s][0..D) (zero rows for the padded tokens [n, ldw)) and the gate into gate[s][j][Wd], never v [S][n][Wd] written
//    and read back. A block is 4 adjacent tokens x 64 MSA rows x 64 of the Wd output columns (blockIdx.z: Wd / 64 of them).
// 2) fromHeadsOutK: msaFromHeads (o * sigmoid(gate), rounded to f16 there as it was) + the output projection (Wd -> 64) + msa +=,
//    never the gated [S][n][Wd] tensor. The Wd contraction runs as Wd / 64 chunks of 64 into one f32 accumulator.
// (D = 8: opus-55-opt-h100 c5e708ff, merge review R48, without its programmatic-dependent-launch hooks; D = 32: R49's 16-bit core
// on mma.sync - the donor's own is Hopper's wgmma with e4m3 intermediates, msapwa90.cuh, not this.) The arithmetic is cuBLAS's:
// mma16816 with f32 accumulation, v and the gate rounded to f16 where cuBLAS rounded them, msa += the projection in f32.
#pragma once
#include "kshard.h"
namespace msa8 {

constexpr int R = 64, C = 64, LDA = C * 2 + 16, LDB = C * 2 + 16, STAGE_B = 2 * R * LDA;
constexpr size_t SMEM_VG = (size_t)2 * C * LDB + (size_t)2 * R * LDA + (size_t)R * LDA;   // 46,080 B
template <int D> constexpr size_t smemOut() { return (size_t)8 * D * LDB + (size_t)2 * STAGE_B; }   // 46,080 / 73,728 B

// Chai-1 applies the coverage mask to the rounded values only. The gate reads every row.
__device__ __forceinline__ uint4 maskValues8(uint4 v, float m) {
  const half2 mh = __float2half2_rn(m);
  half2* h = reinterpret_cast<half2*>(&v);
#pragma unroll
  for (int k = 0; k < 4; ++k) h[k] = __hmul2(h[k], mh);
  return v;
}

template <int D, bool MASKED>
__global__ void __launch_bounds__(128, 4)
vgToHeadsK(const half* __restrict__ ln, const half* __restrict__ Wv, const half* __restrict__ Wg,
           half* __restrict__ vh, half* __restrict__ gate, int sc, int n, int ldw, const float* __restrict__ mask)
#if LF_OWN(4)
{
  constexpr int BT = 4, WD = 8 * D, HL = C / D;                // HL: the heads in a block's 64 columns
  const int j0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R, col0 = (int)blockIdx.z * C, h0 = col0 / D;
  const int nj = min(BT, ldw - j0);
  if (nj <= 0) return;
  const int nReal = max(0, min(BT, n - j0));
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bv   = sm;
  unsigned char* Bg   = Bv + (size_t)C * LDB;
  unsigned char* As   = Bg + (size_t)C * LDB;
  unsigned char* sOut = As + (size_t)2 * R * LDA;

  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

  if (nReal > 0) {
#pragma unroll
    for (int p = tid; p < C * (C / 8); p += 128) {
      const int k = p >> 3, q = p & 7;
      cpAsync16(Bv + k * LDB + q * 16, Wv + (size_t)k * WD + col0 + q * 8, true);
      cpAsync16(Bg + k * LDB + q * 16, Wg + (size_t)k * WD + col0 + q * 8, true);
    }
  }
  // the padded token columns [n, ldw): zero rows of vh (the weighted sum's K runs over them)
  for (int t = nReal; t < nj; ++t) {
    const int j = j0 + t;
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (int p = tid; p < HL * R * (D / 8); p += 128) {
      const int hl = p / (R * (D / 8)), rq = p % (R * (D / 8)), r = rq / (D / 8), q = rq % (D / 8);
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(vh + (((size_t)(h0 + hl) * ldw + j) * sc + (s0 + r)) * D + q * 8) = z;
    }
  }
  if (nReal == 0) return;

  auto loadAs = [&](unsigned char* dst, int t) {
    const int j = j0 + t;
#pragma unroll
    for (int p = tid; p < R * (C / 8); p += 128) {
      const int lr = p >> 3, q = p & 7;
      const int s = s0 + lr;
      cpAsync16(dst + lr * LDA + q * 16, ln + ((size_t)(s < sc ? s : 0) * n + j) * C + q * 8, s < sc);
    }
  };
  loadAs(As, 0);
  cpCommit();

  for (int t = 0; t < nReal; ++t) {
    const int j = j0 + t;
    unsigned char* curAs = As + (size_t)(t & 1) * R * LDA;
    if (t + 1 < nReal) {
      loadAs(As + (size_t)((t + 1) & 1) * R * LDA, t + 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    // 1) v = ln @ Wv -> vh[h][j][s0..s0+63][0..D)
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bv + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    // staged [hl][r][D] (8,192 B): column nt * 8 + e of the block is head hl = (nt * 8) / D, element (nt * 8) % D + e
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int hl = nt * 8 / D, e = nt * 8 % D + tig * 2;
      *reinterpret_cast<half2*>(sOut + ((hl * R + sa) * D + e) * 2) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + ((hl * R + sb) * D + e) * 2) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    for (int p = tid; p < HL * R * (D / 8); p += 128) {
      const int hl = p / (R * (D / 8)), rq = p % (R * (D / 8)), r = rq / (D / 8), q = rq % (D / 8);
      if (s0 + r < sc) {
        uint4 v = *reinterpret_cast<const uint4*>(sOut + p * 16);
        if constexpr (MASKED) v = maskValues8(v, mask[(size_t)(s0 + r) * n + j]);
        *reinterpret_cast<uint4*>(vh + (((size_t)(h0 + hl) * ldw + j) * sc + (s0 + r)) * D + q * 8) = v;
      }
    }
    __syncthreads();

    // 2) gate = ln @ Wg -> gate[s0..s0+63][j][col0..col0+63]
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bg + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<half2*>(sOut + sa * LDA + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + sb * LDA + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(gate + ((size_t)(s0 + r) * n + j) * WD + col0 + q * 8) =
            *reinterpret_cast<const uint4*>(sOut + r * LDA + q * 16);
    }
    if (t + 1 < nReal) __syncthreads();
  }
}
#else
;
#endif

template <int D, class MT = float>
__global__ void __launch_bounds__(128, D == 8 ? 4 : 2)
fromHeadsOutK(const half* __restrict__ oh, const half* __restrict__ gate,
              const half* __restrict__ Wout, float* __restrict__ msa, int sc, int n)
#if LF_OWN(3)
{
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  constexpr int BT = 4, WD = 8 * D, KC = WD / C;              // KC: the contraction's 64-wide chunks
  const int i0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int ni = min(BT, n - i0);
  if (ni <= 0) return;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bw     = sm;                                  // Wout [WD][64]
  unsigned char* sStage = Bw + (size_t)WD * LDB;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

  for (int p = tid; p < WD * (C / 8); p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bw + k * LDB + q * 16, Wout + (size_t)k * C + q * 8, true);
  }
  // a stage: o and the gate for token i, MSA rows s0.., contraction columns kc * 64..
  auto loadStage = [&](unsigned char* st, int t, int kc) {
    const int i = i0 + t;
    unsigned char* sO = st;
    unsigned char* sG = st + (size_t)R * LDA;
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int q = p / R, r = p % R, s = s0 + r;
      const int col = kc * C + q * 8, h = col / D, e = col % D;
      cpAsync16(sO + r * LDA + q * 16, oh + (((size_t)h * n + i) * sc + (s < sc ? s : 0)) * D + e, s < sc);
    }
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7, s = s0 + r;
      cpAsync16(sG + r * LDA + q * 16, gate + ((size_t)(s < sc ? s : 0) * n + i) * WD + kc * C + q * 8, s < sc);
    }
  };
  const int steps = ni * KC;
  loadStage(sStage, 0, 0);
  cpCommit();

  float acc[8][4];
  for (int it = 0; it < steps; ++it) {
    const int t = it / KC, kc = it % KC, i = i0 + t;
    unsigned char* curSt = sStage + (size_t)(it & 1) * STAGE_B;
    if (it + 1 < steps) {
      loadStage(sStage + (size_t)((it + 1) & 1) * STAGE_B, (it + 1) / KC, (it + 1) % KC);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    unsigned char* sO = curSt;
    unsigned char* sG = curSt + (size_t)R * LDA;
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      uint4 ov = *reinterpret_cast<const uint4*>(sO + r * LDA + q * 16);
      uint4 gv = *reinterpret_cast<const uint4*>(sG + r * LDA + q * 16);
      const half2* op2 = reinterpret_cast<const half2*>(&ov);
      const half2* gp2 = reinterpret_cast<const half2*>(&gv);
      uint4 rv;
      half2* rp2 = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
        rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
      }
      *reinterpret_cast<uint4*>(sO + r * LDA + q * 16) = rv;
    }
    __syncthreads();

    if (kc == 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, sO + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bw + (kc * C + ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    __syncthreads();
    if (kc + 1 < KC) continue;

    // the token's 64 x 64 f32 update, through the dead stage (float [64][68], 17,408 B) for coalesced msa += writes
    float* sF = reinterpret_cast<float*>(curSt);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(sF + sa * 68 + c) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(sF + sb * 68 + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    const int rBase = tid >> 4, c4 = tid & 15;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float4 cur[4], add[4];
      const int rb0 = b * 32 + rBase;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rb0 + k * 8;
        if (s0 + r < sc) {
          cur[k] = msaLoad4<MT>(msa, ((size_t)(s0 + r) * n + i) * (C >> 2) + c4);
          add[k] = reinterpret_cast<const float4*>(sF + r * 68)[c4];
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rb0 + k * 8;
        if (s0 + r < sc) {
          cur[k].x += add[k].x; cur[k].y += add[k].y; cur[k].z += add[k].z; cur[k].w += add[k].w;
          msaStore4<MT>(msa, ((size_t)(s0 + r) * n + i) * (C >> 2) + c4, cur[k]);
        }
      }
    }
    if (it + 1 < steps) __syncthreads();
  }
}
#else
;
#endif

// whether the fused forms take this head width on this card (the 32-wide back end's 72 KB of shared memory)
inline bool fits(int d) { return d == 8 ? fitsSmem(smemOut<8>()) : d == 32 && fitsSmem(smemOut<32>()); }

template <int D, bool MASKED = false>
inline void runVgToHeads(const half* ln, const half* Wv, const half* Wg, half* vh, half* gate, int sc, int n, int ldw,
                         const float* mask = nullptr) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((vgToHeadsK<D, MASKED>), SMEM_VG); attr = true; }
  dim3 grid((unsigned)((ldw + 3) / 4), (unsigned)((sc + R - 1) / R), 8 * D / C);
  vgToHeadsK<D, MASKED><<<grid, 128, SMEM_VG, STREAM>>>(ln, Wv, Wg, vh, gate, sc, n, ldw, mask);
  CK(cudaGetLastError());
}

template <int D>
inline void runFromHeadsOut(const half* oh, const half* gate, const half* Wout, float* msa, int sc, int n, bool m16 = false) {
  dim3 grid((unsigned)((n + 3) / 4), (unsigned)((sc + R - 1) / R));
#if LF_MSA_BF16
  if (m16) {
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttr((fromHeadsOutK<D, __nv_bfloat16>), smemOut<D>()); attr16 = true; }
    fromHeadsOutK<D, __nv_bfloat16><<<grid, 128, smemOut<D>(), STREAM>>>(oh, gate, Wout, msa, sc, n);
    CK(cudaGetLastError());
    return;
  }
#else
  (void)m16;
#endif
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((fromHeadsOutK<D, float>), smemOut<D>()); attr = true; }
  fromHeadsOutK<D, float><<<grid, 128, smemOut<D>(), STREAM>>>(oh, gate, Wout, msa, sc, n);
  CK(cudaGetLastError());
}

}  // namespace msa8
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(3) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void msa8::fromHeadsOutK<8, __nv_bfloat16>(const half*, const half*, const half*, float*, int, int);
template __global__ void msa8::fromHeadsOutK<32, __nv_bfloat16>(const half*, const half*, const half*, float*, int, int);
#endif

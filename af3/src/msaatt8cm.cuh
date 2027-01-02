// msaatt8.cuh - fused MSA pair-weighted-averaging front-end and back-end for AF3 (Cm=64) & Mol-1 (Cm=192), heads=8, d=8, Wd=64, f16.
// 1) vgToHeadsK<CM, FUSE_LN>: fuses (optional f32 LayerNorm) + [v, gate] = ln @ [Wv, Wg] + msaVToHeadsV.
//    Tiles BT=4 adjacent tokens x R=64 MSA rows per CTA: loads Wv+Wg once, double-buffers ln (or fuses LN directly from f32 msa),
//    and writes full 512B contiguous head bursts to vh[h][j][s][0..7] and 128B aligned lines to gate[s][j][0..63] (zero-filling [n, ldw)).
// 2) fromHeadsOutK<CM>: fuses msaFromHeadsV (oh * sigmoid(gate)) + outputProjection (64 -> CM) + msa +=.
//    Loads Wout once, double-buffers oh + gate, applies sigmH in-place, runs mma16816, and updates f32 msa in 256B coalesced bursts.
#pragma once
#include "kshard.h"
namespace msa8cm {

constexpr int R = 64, WD = 64, LDB = WD * 2 + 16;

template <int CM, bool FUSE_LN = false>
constexpr size_t smemVg() {
  constexpr int LDA = CM * 2 + 16;
  constexpr int AS_STG = FUSE_LN ? 1 : 2;
  return (size_t)2 * CM * LDB + (size_t)AS_STG * R * LDA + (size_t)R * LDB;
}
template <int CM>
constexpr size_t smemOut() {
  constexpr int CB = CM / 64;
  return (size_t)CB * WD * LDB + (size_t)2 * (2 * R * LDB) + (CM == 64 ? 0 : (size_t)R * 68 * 4);
}

template <int CM, bool FUSE_LN = false, class MT = float>
__global__ void __launch_bounds__(128, CM == 64 ? 4 : 2)
vgToHeadsK(const half* __restrict__ ln, const float* __restrict__ msa,
           const float* __restrict__ gamma, const float* __restrict__ beta,
           const half* __restrict__ Wv, const half* __restrict__ Wg,
           half* __restrict__ vh, half* __restrict__ gate,
           int sc, int n, int ldw)
#if LF_OWN(4)
{
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  static_assert(CM == 64 || CM == 192, "msa8::vgToHeadsK supports CM=64 or CM=192");
  constexpr int BT = 4, LDA = CM * 2 + 16, KSTEPS = CM / 16, Q8 = CM / 8;
  const int j0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int nj = min(BT, ldw - j0);
  if (nj <= 0) return;
  const int nReal = max(0, min(BT, n - j0));
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bv   = sm;
  unsigned char* Bg   = Bv + (size_t)CM * LDB;
  unsigned char* As   = Bg + (size_t)CM * LDB;
  unsigned char* sOut = As + (size_t)(FUSE_LN ? 1 : 2) * R * LDA;

  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

  if (nReal > 0) {
#pragma unroll
    for (int p = tid; p < CM * (WD / 8); p += 128) {
      const int k = p >> 3, q = p & 7;
      cpAsync16(Bv + k * LDB + q * 16, Wv + k * WD + q * 8, true);
      cpAsync16(Bg + k * LDB + q * 16, Wg + k * WD + q * 8, true);
    }
    if constexpr (FUSE_LN) cpCommit();
  }
  PDL_WAIT();

  // Zero-fill any padded token columns [n, ldw) directly in vh.
  for (int t = nReal; t < nj; ++t) {
    const int j = j0 + t;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      if (s0 + r < sc) {
        *reinterpret_cast<uint4*>(vh + (((size_t)h * ldw + j) * sc + (s0 + r)) * 8) = z;
      }
    }
  }
  if (nReal == 0) { PDL_TRIGGER(); return; }

  auto loadAs = [&](unsigned char* dst, int t) {
    const int j = j0 + t;
    if constexpr (FUSE_LN) {
      constexpr int SL = CM / 64;  // 3 slabs of 16 float4s = 192 floats
      const int hw = tid >> 4, hl = tid & 15;
#pragma unroll
      for (int rb = 0; rb < R / 8; ++rb) {
        const int lr = rb * 8 + hw, s = s0 + lr;
        const bool ok = (s < sc);
        float v[SL * 4];
        float sum = 0.f;
        if (ok) {
          const size_t base4 = (((size_t)s * n + j) * CM) >> 2;
#pragma unroll
          for (int sl = 0; sl < SL; ++sl) {
            const float4 f = msaLoad4<MT>(msa, base4 + sl * 16 + hl);
            v[sl * 4 + 0] = f.x; v[sl * 4 + 1] = f.y; v[sl * 4 + 2] = f.z; v[sl * 4 + 3] = f.w;
            sum += (f.x + f.y) + (f.z + f.w);
          }
        } else {
#pragma unroll
          for (int i = 0; i < SL * 4; ++i) { v[i] = 0.f; }
        }
#pragma unroll
        for (int o = 8; o; o >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, o); }
        const float mean = sum * (1.f / (float)CM);
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < SL * 4; ++i) { const float d = v[i] - mean; sq += d * d; }
#pragma unroll
        for (int o = 8; o; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); }
        if (ok) {
          const float inv = rsqrtf(sq * (1.f / (float)CM) + 1e-5f);
#pragma unroll
          for (int sl = 0; sl < SL; ++sl) {
            const int c0 = (sl * 16 + hl) * 4;
            const float4 gv = __ldg(reinterpret_cast<const float4*>(gamma + c0));
            const float4 bv = __ldg(reinterpret_cast<const float4*>(beta + c0));
            const half2 h0 = __floats2half2_rn(fmaf((v[sl * 4 + 0] - mean) * inv, gv.x, bv.x),
                                               fmaf((v[sl * 4 + 1] - mean) * inv, gv.y, bv.y));
            const half2 h1 = __floats2half2_rn(fmaf((v[sl * 4 + 2] - mean) * inv, gv.z, bv.z),
                                               fmaf((v[sl * 4 + 3] - mean) * inv, gv.w, bv.w));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(dst + lr * LDA + c0 * 2) = u;
          }
        } else {
          const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll
          for (int sl = 0; sl < SL; ++sl) {
            *reinterpret_cast<uint2*>(dst + lr * LDA + (sl * 16 + hl) * 8) = z2;
          }
        }
      }
    } else {
#pragma unroll
      for (int p = tid; p < R * Q8; p += 128) {
        const int lr = p / Q8, q = p - lr * Q8;
        const int s = s0 + lr;
        cpAsync16(dst + lr * LDA + q * 16, ln + ((size_t)(s < sc ? s : 0) * n + j) * CM + q * 8, s < sc);
      }
    }
  };
  if constexpr (!FUSE_LN) {
    loadAs(As, 0);
    cpCommit();
  }

  for (int t = 0; t < nReal; ++t) {
    const int j = j0 + t;
    unsigned char* curAs = FUSE_LN ? As : (As + (size_t)(t & 1) * R * LDA);
    if constexpr (FUSE_LN) {
      loadAs(As, t);
      if (t == 0) { cpWait<0>(); }
    } else {
      if (t + 1 < nReal) {
        loadAs(As + (size_t)((t + 1) & 1) * R * LDA, t + 1);
        cpCommit();
        cpWait<1>();
      } else {
        cpWait<0>();
      }
    }
    __syncthreads();

    // 1) v = ln @ Wv -> vh[h][j][s0..s0+63][0..7]
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bv + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    // Stage transposed [h=0..7][r=0..63][e=0..7] (8,192 B inside 9,216 B sOut): nt == head h!
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<half2*>(sOut + (nt * R + sa) * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + (nt * R + sb) * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      if (s0 + r < sc) {
        *reinterpret_cast<uint4*>(vh + (((size_t)h * ldw + j) * sc + (s0 + r)) * 8) =
            *reinterpret_cast<const uint4*>(sOut + p * 16);
      }
    }
    __syncthreads();

    // 2) gate = ln @ Wg -> gate[s0..s0+63][j][0..63]
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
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
      *reinterpret_cast<half2*>(sOut + sa * LDB + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + sb * LDB + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    if (t + 1 == nReal) PDL_TRIGGER();
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      if (s0 + r < sc) {
        *reinterpret_cast<uint4*>(gate + ((size_t)(s0 + r) * n + j) * WD + q * 8) =
            *reinterpret_cast<const uint4*>(sOut + r * LDB + q * 16);
      }
    }
    if (t + 1 < nReal) __syncthreads();
  }
}
#else
;
#endif

template <int CM, class MT = float>
__global__ void __launch_bounds__(128, CM == 64 ? 4 : 2)
fromHeadsOutK(const half* __restrict__ oh, const half* __restrict__ gate,
              const half* __restrict__ Wout, float* __restrict__ msa,
              int sc, int n)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  static_assert(CM == 64 || CM == 192, "msa8::fromHeadsOutK supports CM=64 or CM=192");
  constexpr int BT = 4, CB = CM / 64, STAGE_B = 2 * R * LDB;
  const int i0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int ni = min(BT, n - i0);
  if (ni <= 0) return;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bw     = sm;
  unsigned char* sStage = Bw + (size_t)CB * WD * LDB;
  float* sFExtra        = reinterpret_cast<float*>(sStage + (size_t)2 * STAGE_B);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

#pragma unroll
  for (int cb = 0; cb < CB; ++cb) {
#pragma unroll
    for (int p = tid; p < WD * (WD / 8); p += 128) {
      const int k = p >> 3, q = p & 7;
      cpAsync16(Bw + (size_t)cb * WD * LDB + k * LDB + q * 16, Wout + (size_t)k * CM + cb * 64 + q * 8, true);
    }
  }
  PDL_WAIT();
  auto loadStage = [&](unsigned char* st, int t) {
    const int i = i0 + t;
    unsigned char* sO = st;
    unsigned char* sG = st + (size_t)R * LDB;
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      const int s = s0 + r;
      cpAsync16(sO + r * LDB + h * 16, oh + (((size_t)h * n + i) * sc + (s < sc ? s : 0)) * 8, s < sc);
    }
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      const int s = s0 + r;
      cpAsync16(sG + r * LDB + q * 16, gate + ((size_t)(s < sc ? s : 0) * n + i) * WD + q * 8, s < sc);
    }
  };
  loadStage(sStage, 0);
  cpCommit();

  for (int t = 0; t < ni; ++t) {
    const int i = i0 + t;
    unsigned char* curSt = sStage + (size_t)(t & 1) * STAGE_B;
    if (t + 1 < ni) {
      loadStage(sStage + (size_t)((t + 1) & 1) * STAGE_B, t + 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    unsigned char* sO = curSt;
    unsigned char* sG = curSt + (size_t)R * LDB;
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      uint4 ov = *reinterpret_cast<const uint4*>(sO + r * LDB + q * 16);
      uint4 gv = *reinterpret_cast<const uint4*>(sG + r * LDB + q * 16);
      const half2* op2 = reinterpret_cast<const half2*>(&ov);
      const half2* gp2 = reinterpret_cast<const half2*>(&gv);
      uint4 rv;
      half2* rp2 = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
        rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
      }
      *reinterpret_cast<uint4*>(sO + r * LDB + q * 16) = rv;
    }
    __syncthreads();

    // For CM=64 reuse dead curSt (18,432 B) as float sF[64][68]; for CM=192 keep sO alive across CB=3 via sFExtra.
    float* sF = (CM == 64) ? reinterpret_cast<float*>(curSt) : sFExtra;
    const int rBase = tid >> 4, c4 = tid & 15;
#pragma unroll
    for (int cb = 0; cb < CB; ++cb) {
      unsigned char* bwC = Bw + (size_t)cb * WD * LDB;
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        ldsm4(a, sO + (warp * 16 + (lane & 15)) * LDB + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t vb[4];
          ldsm4t(vb, bwC + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
          mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
        }
      }
      if constexpr (CM == 64) { __syncthreads(); }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        *reinterpret_cast<float2*>(sF + sa * 68 + c) = make_float2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<float2*>(sF + sb * 68 + c) = make_float2(acc[nt][2], acc[nt][3]);
      }
      __syncthreads();

      // Batch 4 rows' msa loads up front before storing to break the LDG->STG aliasing chain.
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float4 cur[4], add[4];
        const int rb0 = b * 32 + rBase;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = rb0 + k * 8;
          if (s0 + r < sc) {
            cur[k] = msaLoad4<MT>(msa, ((((size_t)(s0 + r) * n + i) * CM + cb * 64) >> 2) + c4);
            add[k] = reinterpret_cast<const float4*>(sF + r * 68)[c4];
          }
        }
        if (cb + 1 == CB && b == 1 && t + 1 == ni) { PDL_TRIGGER(); }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = rb0 + k * 8;
          if (s0 + r < sc) {
            cur[k].x += add[k].x; cur[k].y += add[k].y; cur[k].z += add[k].z; cur[k].w += add[k].w;
            msaStore4<MT>(msa, ((((size_t)(s0 + r) * n + i) * CM + cb * 64) >> 2) + c4, cur[k]);
          }
        }
      }
      if (cb + 1 < CB) { __syncthreads(); }
    }
    if (t + 1 < ni) __syncthreads();
  }
}
#else
;
#endif

inline void runVgToHeads(const half* ln, const half* Wv, const half* Wg,
                         half* vh, half* gate, int sc, int n, int ldw, int Cm = 64) {
  dim3 grid((unsigned)((ldw + 3) / 4), (unsigned)((sc + R - 1) / R));
  if (Cm == 64) {
    pdlLaunch(vgToHeadsK<64, false>, grid, dim3(128), smemVg<64, false>(), ln, (const float*)nullptr, (const float*)nullptr, (const float*)nullptr, Wv, Wg, vh, gate, sc, n, ldw);
  } else {
    static LF_TLS bool attr192 = false;
    if (!attr192) { CK(cudaFuncSetAttribute(vgToHeadsK<192, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemVg<192, false>())); attr192 = true; }
    pdlLaunch(vgToHeadsK<192, false>, grid, dim3(128), smemVg<192, false>(), ln, (const float*)nullptr, (const float*)nullptr, (const float*)nullptr, Wv, Wg, vh, gate, sc, n, ldw);
  }
  CK(cudaGetLastError());
}

inline void runVgToHeadsLn192(const float* msa, const float* gamma, const float* beta,
                              const half* Wv, const half* Wg,
                              half* vh, half* gate, int sc, int n, int ldw, bool m16 = false) {
  dim3 grid((unsigned)((ldw + 3) / 4), (unsigned)((sc + R - 1) / R));
#if LF_MSA_BF16
  if (m16) {
    static LF_TLS bool attr16 = false;
    if (!attr16) { CK(cudaFuncSetAttribute((vgToHeadsK<192, true, __nv_bfloat16>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemVg<192, true>())); attr16 = true; }
    pdlLaunch(vgToHeadsK<192, true, __nv_bfloat16>, grid, dim3(128), smemVg<192, true>(), (const half*)nullptr, msa, gamma, beta, Wv, Wg, vh, gate, sc, n, ldw);
    CK(cudaGetLastError());
    return;
  }
#else
  (void)m16;
#endif
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((vgToHeadsK<192, true, float>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemVg<192, true>())); attr = true; }
  pdlLaunch(vgToHeadsK<192, true, float>, grid, dim3(128), smemVg<192, true>(), (const half*)nullptr, msa, gamma, beta, Wv, Wg, vh, gate, sc, n, ldw);
  CK(cudaGetLastError());
}

inline void runFromHeadsOut(const half* oh, const half* gate, const half* Wout,
                            float* msa, int sc, int n, int Cm = 64, bool m16 = false) {
  dim3 grid((unsigned)((n + 3) / 4), (unsigned)((sc + R - 1) / R));
#if LF_MSA_BF16
  if (m16) {
    if (Cm == 64) {
      pdlLaunch(fromHeadsOutK<64, __nv_bfloat16>, grid, dim3(128), smemOut<64>(), oh, gate, Wout, msa, sc, n);
    } else {
      static LF_TLS bool attr192_16 = false;
      if (!attr192_16) { CK(cudaFuncSetAttribute((fromHeadsOutK<192, __nv_bfloat16>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemOut<192>())); attr192_16 = true; }
      pdlLaunch(fromHeadsOutK<192, __nv_bfloat16>, grid, dim3(128), smemOut<192>(), oh, gate, Wout, msa, sc, n);
    }
    CK(cudaGetLastError());
    return;
  }
#else
  (void)m16;
#endif
  if (Cm == 64) {
    pdlLaunch(fromHeadsOutK<64, float>, grid, dim3(128), smemOut<64>(), oh, gate, Wout, msa, sc, n);
  } else {
    static LF_TLS bool attr192 = false;
    if (!attr192) { CK(cudaFuncSetAttribute((fromHeadsOutK<192, float>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemOut<192>())); attr192 = true; }
    pdlLaunch(fromHeadsOutK<192, float>, grid, dim3(128), smemOut<192>(), oh, gate, Wout, msa, sc, n);
  }
  CK(cudaGetLastError());
}

}  // namespace msa8cm
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(4) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void msa8cm::vgToHeadsK<192, true, __nv_bfloat16>(const half*, const float*, const float*, const float*, const half*, const half*, half*, half*, int, int, int);
#endif
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(0) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void msa8cm::fromHeadsOutK<64, __nv_bfloat16>(const half*, const half*, const half*, float*, int, int);
template __global__ void msa8cm::fromHeadsOutK<192, __nv_bfloat16>(const half*, const half*, const half*, float*, int, int);
#endif

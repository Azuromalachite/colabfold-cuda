// The diffusion transformer's transition on an Ampere card: its widening product (768 -> 2 x 1,536) and SwiGLU in one INT8
// kernel. The adaptive LayerNorm writes its row s8 at the row's own maximum (a byte an element, the scale after the row:
// LDX bytes a row); the weight is s8 a column at the column's maximum, [n][k]; the product is m16n8k32 s8 MMAs and the
// epilogue swish(a) * b in f16 - the [a | b] row of 3,072 is never written, and a block's 64 columns a warp are 32 of
// a and the 32 of b they gate. On an A100 at 1,305 rows: 27 us a call against the f16 product's 34.5 + SwiGLU's 5.5-6
// (arithmetic 7.4 GOP at the s8 pipe's 620 TOP/s: 12 us; bytes 1 + 2.4 + 4 MB). A fixed scale does NOT hold (1/16: ligand
// bonds 0.046 -> 0.086 A); the row's own does (dev/af3.md).
#pragma once
#include "../../ef2/src/i8mma.cuh"

namespace upi8 {
constexpr int K = 768, I = 1536, LDX = K + 16;
constexpr int WM = 2, RM = 5, KC = 64, ST = 3, BM = WM * RM * 16, LD = KC + 16;
// P parts a row: [a | b], or [a | b | u] (Boltz-2's conditioned up-gate: swish(a) * b * u). A warp's columns are CN / P
// n-tiles of each part: a block is eight warps (sixteen spill their 120 accumulators), 128 columns of the output or 64.
template <int P> struct Geo {
  static constexpr int N = P * I, CN = P == 2 ? 8 : 6, WN = 4, CP = CN / P;
  static constexpr int BN = WN * CN * 8, TH = WM * WN * 32;
  // (...and, after the stages, a warp's 16 x CP * 8 output tile of f16 staged for 16-byte stores: ti8w's form - the RTX PRO
  // 6000 agent's 3cd92b7 - where a thread stored each gated pair with a four-byte store)
  static constexpr int LDO = CP * 16 + 16;
  static constexpr size_t STAGE = (size_t)(BM + BN) * LD, OUT = ST * STAGE, SMEM = OUT + (size_t)WM * WN * 16 * LDO;
};

// W f16 [k][n] -> s8 [n][k] at 127 / the column's maximum, and the column's step after the bytes (float [N])
__global__ void packK(const half* __restrict__ W, int8_t* __restrict__ Q, int N) {
  const int n = blockIdx.x * 128 + threadIdx.x;
  if (n >= N) return;
  float mx = 0.f;
  for (int k = 0; k < K; ++k) mx = fmaxf(mx, fabsf(__half2float(W[(size_t)k * N + n])));
  const float sc = mx > 0.f ? 127.f / mx : 0.f;
  for (int k = 0; k < K; ++k) Q[(size_t)n * K + k] = (int8_t)rintf(__half2float(W[(size_t)k * N + n]) * sc);
  reinterpret_cast<float*>(Q + (size_t)N * K)[n] = mx / 127.f;
}

template <int P>
__global__ void __launch_bounds__(Geo<P>::TH, 1) upK(const int8_t* __restrict__ X, const int8_t* __restrict__ W, half* __restrict__ Y, int M) {
  using G = Geo<P>;
  constexpr int N = G::N, CN = G::CN, WN = G::WN, CP = G::CP, BN = G::BN, TH = G::TH;
  constexpr size_t STAGE = G::STAGE;
  extern __shared__ __align__(16) unsigned char sm[];
  constexpr int NT = (N + BN - 1) / BN;
  const int bn = blockIdx.x % NT, bm = blockIdx.x / NT;
  const int m0 = bm * BM, i0 = bn * (BN / P);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN;
  constexpr int Q = KC / 16, PA = (BM * Q + TH - 1) / TH, PB = (BN * Q + TH - 1) / TH;
  // (a piece a thread: 16 bytes of an activation row, or of a weight column - block column bc is 32 of a then the 32 of b)
  auto piece = [&](int k0, int st, int sl) {
    unsigned char* dst = sm + st * STAGE;
    if (sl < PA) {
      const int p = threadIdx.x + sl * TH;
      if (p < BM * Q) {
        const int r = p / Q, q = p % Q;
        const bool ok = m0 + r < M;
        cpAsync16(dst + r * LD + q * 16, X + (size_t)(ok ? m0 + r : 0) * LDX + k0 + q * 16, ok);
      }
    } else {
      const int p = threadIdx.x + (sl - PA) * TH;
      if (p < BN * Q) {
        const int bc = p / Q, q = p % Q;
        const int wc = bc % (CN * 8);
        const int n = (wc / (CP * 8)) * I + i0 + (bc / (CN * 8)) * (CP * 8) + wc % (CP * 8);
        cpAsync16(dst + (BM + bc) * LD + q * 16, W + (size_t)n * K + k0 + q * 16, true);
      }
    }
  };
  int acc[RM][CN][4];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int t = 0; t < CN; ++t) { acc[r][t][0] = 0; acc[r][t][1] = 0; acc[r][t][2] = 0; acc[r][t][3] = 0; }
  }
  constexpr int CH = K / KC;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
#pragma unroll
    for (int sl = 0; sl < PA + PB; ++sl) piece(s * KC, s, sl);
    cpCommit();
  }
#pragma unroll 1
  for (int ch = 0; ch < CH; ++ch) {
    const int st = ch % ST;
    cpWait<ST - 2>();
    __syncthreads();
    const bool more = ch + ST - 1 < CH;
    const int nk0 = (ch + ST - 1) * KC, nst = (ch + ST - 1) % ST;
    const unsigned char* As = sm + st * STAGE;
    const unsigned char* Bs = As + BM * LD;
#pragma unroll
    for (int ks = 0; ks < KC / 32; ++ks) {
      uint32_t a[RM][4], vb[CN / 2][4];
#pragma unroll
      for (int r = 0; r < RM; ++r) { ldsm4(a[r], As + ((wm * RM + r) * 16 + (lane & 15)) * LD + ks * 32 + (lane >> 4) * 16); }
#pragma unroll
      for (int nt = 0; nt < CN; nt += 2) { ldsm4(vb[nt / 2], Bs + ((wn * CN + nt + (lane >> 4)) * 8 + (lane & 7)) * LD + ks * 32 + ((lane >> 3) & 1) * 16); }
#pragma unroll
      for (int r = 0; r < RM; ++r) {
#pragma unroll
        for (int nt = 0; nt < CN; nt += 2) { ti8::mmaS8(acc[r][nt], a[r], vb[nt / 2][0], vb[nt / 2][1]); ti8::mmaS8(acc[r][nt + 1], a[r], vb[nt / 2][2], vb[nt / 2][3]); }
        // (the next chunk's loads a piece between the products: issued in one burst behind the barrier every warp queues for
        // the SM's load pipe ahead of its products - 43 -> 40 us here, as in ESMFold2's fused transition)
        if (more) {
#pragma unroll
          for (int sl = 0; sl < PA + PB; ++sl) { if (sl * (KC / 32) * RM / (PA + PB) == ks * RM + r) piece(nk0, nst, sl); }
        }
      }
    }
    cpCommit();
  }
  const float* cs = reinterpret_cast<const float*>(W + (size_t)N * K);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int r0 = m0 + (wm * RM + r) * 16 + g, r1 = r0 + 8;
    const float s0 = r0 < M ? *reinterpret_cast<const float*>(X + (size_t)r0 * LDX + K) : 0.f;
    const float s1 = r1 < M ? *reinterpret_cast<const float*>(X + (size_t)r1 * LDX + K) : 0.f;
#pragma unroll
    for (int nt = 0; nt < CP; ++nt) {
      const int c = i0 + wn * (CP * 8) + nt * 8 + tig * 2;
      const float2 ca = __ldg(reinterpret_cast<const float2*>(cs + c)), cb = __ldg(reinterpret_cast<const float2*>(cs + I + c));
      const float a0 = (float)acc[r][nt][0] * (s0 * ca.x), a1 = (float)acc[r][nt][1] * (s0 * ca.y);
      const float a2 = (float)acc[r][nt][2] * (s1 * ca.x), a3 = (float)acc[r][nt][3] * (s1 * ca.y);
      float b0 = (float)acc[r][nt + CP][0] * (s0 * cb.x), b1 = (float)acc[r][nt + CP][1] * (s0 * cb.y);
      float b2 = (float)acc[r][nt + CP][2] * (s1 * cb.x), b3 = (float)acc[r][nt + CP][3] * (s1 * cb.y);
      if constexpr (P == 3) {
        const float2 cu = __ldg(reinterpret_cast<const float2*>(cs + 2 * I + c));
        b0 *= (float)acc[r][nt + 2 * CP][0] * (s0 * cu.x); b1 *= (float)acc[r][nt + 2 * CP][1] * (s0 * cu.y);
        b2 *= (float)acc[r][nt + 2 * CP][2] * (s1 * cu.x); b3 *= (float)acc[r][nt + 2 * CP][3] * (s1 * cu.y);
      }
      unsigned char* Os = sm + G::OUT + (size_t)warp * 16 * G::LDO;
      const int ob = (nt * 8 + tig * 2) * 2;
      *reinterpret_cast<half2*>(Os + g * G::LDO + ob) = __floats2half2_rn(a0 * sigmH(a0) * b0, a1 * sigmH(a1) * b1);
      *reinterpret_cast<half2*>(Os + (g + 8) * G::LDO + ob) = __floats2half2_rn(a2 * sigmH(a2) * b2, a3 * sigmH(a3) * b3);
    }
    {
      __syncwarp();
      const unsigned char* Os = sm + G::OUT + (size_t)warp * 16 * G::LDO;
      const int rb = m0 + (wm * RM + r) * 16, cb0 = i0 + wn * (CP * 8);
#pragma unroll
      for (int k = 0; k < CP / 2; ++k) {
        const int p = lane + k * 32, orow = p / CP, oc = (p % CP) * 16;
        if (rb + orow < M)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(Y) + ((size_t)(rb + orow) * I + cb0) * 2 + oc) = *reinterpret_cast<const uint4*>(Os + orow * G::LDO + oc);
      }
      __syncwarp();
    }
  }
}

inline bool has() { static const bool on = int8Tensor() && ccMajor() == 8 && !fp8TriHopper() && smHolds(1, Geo<3>::SMEM); return on; }
template <int P> inline void launch(const int8_t* X, const int8_t* W, half* Y, size_t rows) {
  using G = Geo<P>;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(upK<P>, (int)G::SMEM); attr = true; }
  upK<P><<<(unsigned)((rows + BM - 1) / BM * ((G::N + G::BN - 1) / G::BN)), G::TH, G::SMEM, STREAM>>>(X, W, Y, (int)rows);
}
inline void run(const int8_t* X, const int8_t* W, half* Y, size_t rows, bool up) { if (up) launch<3>(X, W, Y, rows); else launch<2>(X, W, Y, rows); }
inline size_t packedBytes(bool up) { const size_t N = (up ? 3 : 2) * (size_t)I; return N * K + N * 4; }
}  // namespace upi8

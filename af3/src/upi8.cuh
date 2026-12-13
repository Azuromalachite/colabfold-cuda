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
constexpr int K = 768, I = 1536, N = 2 * I, LDX = K + 16;
constexpr int WM = 2, WN = 4, RM = 5, CN = 8, KC = 64, ST = 3;
constexpr int BM = WM * RM * 16, BN = WN * CN * 8, TH = WM * WN * 32, LD = KC + 16;
constexpr size_t STAGE = (size_t)(BM + BN) * LD, SMEM = ST * STAGE;

// W f16 [k][n] -> s8 [n][k] at 127 / the column's maximum, and the column's step after the bytes (float [N])
__global__ void packK(const half* __restrict__ W, int8_t* __restrict__ Q) {
  const int n = blockIdx.x * 128 + threadIdx.x;
  if (n >= N) return;
  float mx = 0.f;
  for (int k = 0; k < K; ++k) mx = fmaxf(mx, fabsf(__half2float(W[(size_t)k * N + n])));
  const float sc = mx > 0.f ? 127.f / mx : 0.f;
  for (int k = 0; k < K; ++k) Q[(size_t)n * K + k] = (int8_t)rintf(__half2float(W[(size_t)k * N + n]) * sc);
  reinterpret_cast<float*>(Q + (size_t)N * K)[n] = mx / 127.f;
}

__global__ void __launch_bounds__(TH, 1) upK(const int8_t* __restrict__ X, const int8_t* __restrict__ W, half* __restrict__ Y, int M) {
  extern __shared__ __align__(16) unsigned char sm[];
  constexpr int NT = (N + BN - 1) / BN;
  const int bn = blockIdx.x % NT, bm = blockIdx.x / NT;
  const int m0 = bm * BM, i0 = bn * (BN / 2);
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
        const int n = ((bc >> 5) & 1) * I + i0 + (bc >> 6) * 32 + (bc & 31);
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
    for (int nt = 0; nt < CN / 2; ++nt) {
      const int c = i0 + wn * (CN * 4) + nt * 8 + tig * 2;
      const float2 ca = __ldg(reinterpret_cast<const float2*>(cs + c)), cb = __ldg(reinterpret_cast<const float2*>(cs + I + c));
      const float a0 = (float)acc[r][nt][0] * (s0 * ca.x), a1 = (float)acc[r][nt][1] * (s0 * ca.y);
      const float a2 = (float)acc[r][nt][2] * (s1 * ca.x), a3 = (float)acc[r][nt][3] * (s1 * ca.y);
      const float b0 = (float)acc[r][nt + CN / 2][0] * (s0 * cb.x), b1 = (float)acc[r][nt + CN / 2][1] * (s0 * cb.y);
      const float b2 = (float)acc[r][nt + CN / 2][2] * (s1 * cb.x), b3 = (float)acc[r][nt + CN / 2][3] * (s1 * cb.y);
      if (r0 < M) *reinterpret_cast<half2*>(Y + (size_t)r0 * I + c) = __floats2half2_rn(a0 * sigmH(a0) * b0, a1 * sigmH(a1) * b1);
      if (r1 < M) *reinterpret_cast<half2*>(Y + (size_t)r1 * I + c) = __floats2half2_rn(a2 * sigmH(a2) * b2, a3 * sigmH(a3) * b3);
    }
  }
}

inline bool has() { static const bool on = ccMajor() == 8 && !fp8TriHopper() && smHolds(1, SMEM); return on; }
inline void run(const int8_t* X, const int8_t* W, half* Y, size_t rows) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(upK, (int)SMEM); attr = true; }
  upK<<<(unsigned)((rows + BM - 1) / BM * ((N + BN - 1) / BN)), TH, SMEM, STREAM>>>(X, W, Y, (int)rows);
}
}  // namespace upi8

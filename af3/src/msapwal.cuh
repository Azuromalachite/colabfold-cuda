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
#include "../../ef2/src/i8mma.cuh"
namespace pwal {
constexpr int R = 16, KC = 32, CM = 64, HW = 8, SG = 2, N = SG * CM, NT = N / 8, LDA = KC * 2 + 16, LDB = CM * 2 + 16;
constexpr int KC8 = 64, LD8 = KC8 + 16;
constexpr size_t STAGE8 = (size_t)(HW * R + SG * CM) * LD8;
template <int D> struct Geo {
  static constexpr int WD = HW * D, LDG = WD * 2 + 16;
  static constexpr size_t STAGE = (size_t)HW * R * LDA + (size_t)SG * KC * LDB, TB = (size_t)HW * SG * R * LDB, GB = (size_t)SG * R * LDG;
  static constexpr size_t WORK = 2 * STAGE > TB ? (2 * STAGE > GB ? 2 * STAGE : GB) : (TB > GB ? TB : GB);
  static constexpr size_t smem() { return WORK + (size_t)SG * R * LDB; }
  // the s8 averaging's stages (three of them: the weights' 16 rows a head and the rows' 64 channels, KC8 keys of bytes each)
  static constexpr size_t W3 = 3 * STAGE8, WORK8 = W3 > TB ? (W3 > GB ? W3 : GB) : (TB > GB ? TB : GB);
  static constexpr size_t smem8() { return WORK8 + (size_t)SG * R * LDB; }
  // the fragment-ordered weights: [head][k step of 16][8 columns][lane] and the output's [8 columns][k step][lane], two words each
  static constexpr size_t PV = (size_t)HW * (CM / 16) * (D / 8) * 32, PO = (size_t)(CM / 8) * (WD / 16) * 32;
};
// W [K][Nw] f16 row-major -> a lane's B fragments of mma.m16n8k16 for the 8 columns from n0 and the 16 k from k0
template <int D> __global__ void packK(const half* __restrict__ Wv, const half* __restrict__ Wg, const half* __restrict__ Wo,
                                       uint2* __restrict__ Pv, uint2* __restrict__ Pg, uint2* __restrict__ Po) {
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
template <int D>
__global__ void __launch_bounds__(HW * 32, 2) pwalK(const half* __restrict__ ln, const half* __restrict__ w, const uint2* __restrict__ Pv,
    const uint2* __restrict__ Pg, const uint2* __restrict__ Po, float* __restrict__ msa, int S, int n, int ldw, const float* __restrict__ mask) {
  using G = Geo<D>;
  constexpr int LDG = G::LDG, WD = G::WD;
  constexpr size_t STAGE = G::STAGE;
  static_assert(CM / 8 == HW && D % 8 == 0 && (HW * R * KC / 8) % (HW * 32) == 0 && (SG * KC * CM / 8) % (HW * 32) == 0 && SG * R * CM / 8 == HW * 32, "whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Ls = sm + G::WORK;                       // this block's own rows (the gate's operand): [SG][16 i][64]
  const int it = (n + R - 1) / R, ti = blockIdx.x % it, sg = blockIdx.x / it, i0 = ti * R, s0 = sg * SG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  auto issue = [&](int k0, int st) {
    unsigned char* dst = sm + st * STAGE;
#pragma unroll
    for (int p = threadIdx.x; p < HW * R * KC / 8; p += HW * 32) {
      const int r = p / (KC / 8), q = p % (KC / 8), j = k0 + q * 8, h = r / R, i = i0 + r % R;
      const bool ok = i < n && j < ldw;
      cpAsync16(dst + r * LDA + q * 16, w + ((size_t)h * n + (ok ? i : 0)) * ldw + (ok ? j : 0), ok);
    }
    unsigned char* db = dst + HW * R * LDA;
#pragma unroll
    for (int p = threadIdx.x; p < SG * KC * CM / 8; p += HW * 32) {
      const int q = p % (CM / 8), row = p / (CM / 8), j = k0 + row % KC, s = s0 + row / KC;
      // (mask [S][n], or null: a value row it zeroes - chai-1's - is a key not read)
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
  // the output projection: this warp's 8 of the 64 MSA channels, over all heads' gated values
  float oa[SG][4];
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) { oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < WD / 16; ++ks) {
    uint32_t a[SG][4];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { ldsm4(a[mt], sm + (size_t)(mt * R + (lane & 15)) * LDG + ks * 32 + (lane >> 4) * 16); }
    const uint2 b = Po[((size_t)warp * (WD / 16) + ks) * 32 + lane];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { mma16816(oa[mt], a[mt], b.x, b.y); }
  }
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) {
    const int s = s0 + mt, r0 = i0 + g, r1 = r0 + 8;
    if (s < S) {
      if (r0 < n) { float2* o = reinterpret_cast<float2*>(msa + ((size_t)s * n + r0) * CM + warp * 8 + tig * 2); float2 x = *o; x.x += oa[mt][0]; x.y += oa[mt][1]; *o = x; }
      if (r1 < n) { float2* o = reinterpret_cast<float2*>(msa + ((size_t)s * n + r1) * CM + warp * 8 + tig * 2); float2 x = *o; x.x += oa[mt][2]; x.y += oa[mt][3]; *o = x; }
    }
  }
}
// the s8 operands of pwal8K's averaging. A row s of ln [n][64] -> ln8 [s][c][ldj]: a channel's keys j along its bytes, on a grid
// at that (s, c)'s own maximum, the step in sz [s][64]; a key the mask zeroes, and the padding to ldj, zero.
__global__ void __launch_bounds__(256) lnS8K(const half* __restrict__ ln, const float* __restrict__ mask, int8_t* __restrict__ ln8, float* __restrict__ sz, int n, int ldj) {
  extern __shared__ __align__(16) unsigned char sm[];     // the row's [n][64] halves, then a channel's four partial maxima
  half* X = reinterpret_cast<half*>(sm); float* mx4 = reinterpret_cast<float*>(sm + (size_t)n * CM * 2);
  const int s = blockIdx.x, c = threadIdx.x & 63, ph = threadIdx.x >> 6;
  const float* mk = mask ? mask + (size_t)s * n : nullptr;
  for (int p = threadIdx.x; p < n * (CM / 8); p += 256) {
    const int j = p / (CM / 8);
    cpAsync16(sm + (size_t)p * 16, ln + (size_t)s * n * CM + (size_t)p * 8, !mk || mk[j] != 0.f);      // (a masked key: zeros)
  }
  cpCommit(); cpWait<0>();
  __syncthreads();
  float mx = 0.f;
  for (int j = ph; j < n; j += 4) mx = fmaxf(mx, fabsf(__half2float(X[j * CM + c])));
  mx4[threadIdx.x] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(mx4[c], mx4[c + 64]), fmaxf(mx4[c + 128], mx4[c + 192]));
  const float q = mx > 0.f ? 127.f / mx : 0.f;
  if (ph == 0) sz[(size_t)s * CM + c] = mx * (1.f / 127.f);
  // 16 keys of this thread's channel a store
  for (int j0 = ph * 16; j0 < ldj; j0 += 64) {
    uint32_t wd[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      uint32_t v = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int j = j0 + e * 4 + b;
        if (j < n) v |= (__float_as_uint(__half2float(X[j * CM + c]) * q + 12582912.f) & 255u) << (8 * b);
      }
      wd[e] = v;
    }
    *reinterpret_cast<uint4*>(ln8 + ((size_t)s * CM + c) * ldj + j0) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
  }
}
// a weight row w [h][i][ldw] -> w8 [h][i][ldj] at the row's maximum, the step in sw [h][i]
__global__ void wS8K(const half* __restrict__ w, int8_t* __restrict__ w8, float* __restrict__ sw, int n, int ldw, int ldj) {
  const half* x = w + (size_t)blockIdx.x * ldw; float mx = 0.f;
  for (int j = threadIdx.x; j < n; j += 32) mx = fmaxf(mx, fabsf(__half2float(x[j])));
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  const float q = mx > 0.f ? 127.f / mx : 0.f;
  if (threadIdx.x == 0) sw[blockIdx.x] = mx * (1.f / 127.f);
  int8_t* o = w8 + (size_t)blockIdx.x * ldj;
  for (int j = threadIdx.x; j < ldj; j += 32) o[j] = j < n ? (int8_t)__float2int_rn(__half2float(x[j]) * q) : (int8_t)0;
}
template <int D>
__global__ void __launch_bounds__(HW * 32, 2) pwal8K(const half* __restrict__ ln, const int8_t* __restrict__ ln8, const float* __restrict__ sz,
    const int8_t* __restrict__ w8, const float* __restrict__ sw, const uint2* __restrict__ Pv,
    const uint2* __restrict__ Pg, const uint2* __restrict__ Po, float* __restrict__ msa, int S, int n, int ldj) {
  using G = Geo<D>;
  constexpr int LDG = G::LDG, WD = G::WD;
  constexpr size_t STAGE = STAGE8;
  static_assert(CM / 8 == HW && D % 8 == 0 && SG * R * CM / 8 == HW * 32 && (HW * R * KC8 / 16) % (HW * 32) == 0 && (SG * CM * KC8 / 16) % (HW * 32) == 0, "whole 16-byte pieces a thread");
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Ls = sm + G::WORK8;                      // this block's own rows (the gate's operand): [SG][16 i][64] f16
  const int it = (n + R - 1) / R, ti = blockIdx.x % it, sg = blockIdx.x / it, i0 = ti * R, s0 = sg * SG;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  auto issue = [&](int k0, int st) {
    unsigned char* dst = sm + st * STAGE;
#pragma unroll
    for (int p = threadIdx.x; p < HW * R * KC8 / 16; p += HW * 32) {
      const int r = p / (KC8 / 16), q = p % (KC8 / 16), h = r / R, i = i0 + r % R;
      const bool ok = i < n;
      cpAsync16(dst + r * LD8 + q * 16, w8 + ((size_t)h * n + (ok ? i : 0)) * ldj + k0 + q * 16, ok);
    }
    unsigned char* db = dst + HW * R * LD8;
#pragma unroll
    for (int p = threadIdx.x; p < SG * CM * KC8 / 16; p += HW * 32) {
      const int r = p / (KC8 / 16), q = p % (KC8 / 16), s = s0 + r / CM;
      const bool ok = s < S;
      cpAsync16(db + r * LD8 + q * 16, ln8 + ((size_t)(ok ? s : 0) * CM + r % CM) * ldj + k0 + q * 16, ok);
    }
    cpCommit();
  };
  {
    const int row = threadIdx.x / (CM / 8), q = threadIdx.x % (CM / 8), s = s0 + row / R, i = i0 + row % R;
    const bool ok = s < S && i < n;
    cpAsync16(Ls + row * LDB + q * 16, ln + ((size_t)(ok ? s : 0) * n + (ok ? i : 0)) * CM + q * 8, ok);
  }
  int acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0; acc[t][1] = 0; acc[t][2] = 0; acc[t][3] = 0; }
  const int steps = (n + 31) / 32, chunks = (steps * 32 + KC8 - 1) / KC8;
  issue(0, 0);
  if (chunks > 1) issue(KC8, 1); else cpCommit();
#pragma unroll 1
  for (int ch = 0; ch < chunks; ++ch) {
    const int st = ch % 3;
    cpWait<1>();
    __syncthreads();
    if (ch + 2 < chunks) issue((ch + 2) * KC8, (ch + 2) % 3); else cpCommit();
    const unsigned char* As = sm + st * STAGE; const unsigned char* Bs = As + HW * R * LD8;
#pragma unroll
    for (int ks = 0; ks < KC8 / 32; ++ks) {
      if (ch * (KC8 / 32) + ks >= steps) break;              // (the last chunk's steps past the keys)
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LD8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t vb[4];
        ldsm4(vb, Bs + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LD8 + ks * 32 + ((lane >> 3) & 1) * 16);
        ti8::mmaS8(acc[nt], a, vb[0], vb[1]); ti8::mmaS8(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();                                        // (every warp out of the stages: the averaged rows go over them)
  // the head's averaged rows T [h][s][16 i][64] as halves, the A operand of the value projection
  const float sw0 = __ldg(sw + (size_t)warp * n + min(i0 + g, n - 1)), sw1 = __ldg(sw + (size_t)warp * n + min(i0 + g + 8, n - 1));
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    unsigned char* tr = sm + ((size_t)(warp * SG + nt / (CM / 8)) * R + g) * LDB + ((nt % (CM / 8)) * 8 + tig * 2) * 2;
    const int sq = min(s0 + nt / (CM / 8), S - 1);
    const float2 cz = __ldg(reinterpret_cast<const float2*>(sz + (size_t)sq * CM + (nt % (CM / 8)) * 8 + tig * 2));
    *reinterpret_cast<half2*>(tr) = __floats2half2_rn((float)acc[nt][0] * (sw0 * cz.x), (float)acc[nt][1] * (sw0 * cz.y));
    *reinterpret_cast<half2*>(tr + 8 * LDB) = __floats2half2_rn((float)acc[nt][2] * (sw1 * cz.x), (float)acc[nt][3] * (sw1 * cz.y));
  }
  __syncthreads();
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
  // the output projection: this warp's 8 of the 64 MSA channels, over all heads' gated values
  float oa[SG][4];
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) { oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f; }
#pragma unroll
  for (int ks = 0; ks < WD / 16; ++ks) {
    uint32_t a[SG][4];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { ldsm4(a[mt], sm + (size_t)(mt * R + (lane & 15)) * LDG + ks * 32 + (lane >> 4) * 16); }
    const uint2 b = Po[((size_t)warp * (WD / 16) + ks) * 32 + lane];
#pragma unroll
    for (int mt = 0; mt < SG; ++mt) { mma16816(oa[mt], a[mt], b.x, b.y); }
  }
#pragma unroll
  for (int mt = 0; mt < SG; ++mt) {
    const int s = s0 + mt, r0 = i0 + g, r1 = r0 + 8;
    if (s < S) {
      if (r0 < n) { float2* o = reinterpret_cast<float2*>(msa + ((size_t)s * n + r0) * CM + warp * 8 + tig * 2); float2 x = *o; x.x += oa[mt][0]; x.y += oa[mt][1]; *o = x; }
      if (r1 < n) { float2* o = reinterpret_cast<float2*>(msa + ((size_t)s * n + r1) * CM + warp * 8 + tig * 2); float2 x = *o; x.x += oa[mt][2]; x.y += oa[mt][3]; *o = x; }
    }
  }
}
// whether this card, MSA width and head shape have the kernel: an Ampere-class card, eight heads over 64 channels, and heads
// of 32 or wider (narrower, the sum on the rows is four or more times the products of the sum on the values)
// (the s8 averaging: two of its blocks an SM, and lnS8K's row of n x 64 halves in one block's shared memory)
inline bool has8(int d, int n) {
  return int8Tensor() && smHolds(2, d == 32 ? Geo<32>::smem8() : Geo<64>::smem8()) && smHolds(1, (size_t)n * CM * 2 + 256 * 4);
}
inline bool has(int Cm, int heads, int d, int n) {
  if (ccMajor() != 8 || hopperKernels() || Cm != CM || heads != HW || (d != 32 && d != 64)) return false;
  // (the f16 averaging to 512 tokens: against msapwa.cuh's chain its time a block goes as -0.39 n + 6.7e-4 n^2 us on an A100 at
  // 7,721 rows - Boltz-2's trunk -56 ms at 261 tokens, -21 at 522, +374 at 1,044: the doubled products overtake the bytes
  // saved near 580. The s8 averaging stays ahead: Boltz-2's trunk -4.8% at 522 tokens and -3.2% at 1,044)
  if (has8(d, n)) return true;
  return n <= 512 && smHolds(2, d == 32 ? Geo<32>::smem() : Geo<64>::smem());
}
template <int D>
inline void launch(const half* ln, const half* w, const half* Wv, const half* Wg, const half* Wo, float* msa, int S, int n, int ldw, const float* mask) {
  using G = Geo<D>;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((pwalK<D>), (int)G::smem()); attr = true; }
  uint2* P = scratch<uint2>("msaatt.pwal", 2 * G::PV + G::PO);
  packK<D><<<blocks(std::max(G::PV, G::PO), 256), 256, 0, STREAM>>>(Wv, Wg, Wo, P, P + G::PV, P + 2 * G::PV);
  const size_t nb = (size_t)((n + R - 1) / R) * ((S + SG - 1) / SG);
  if (nb >= (1ull << 31)) { fprintf(stderr, "pwal: %zu blocks\n", nb); lfExit(1); }
  if (has8(D, n)) {      // (the averaging on the INT8 tensor cores: 2.5 ms against 4.3 at 7,721 x 261)
    static LF_TLS bool attr8 = false;
    if (!attr8) { smemAttr((pwal8K<D>), (int)G::smem8()); attr8 = true; }
    const int ldj = (n + KC8 - 1) / KC8 * KC8;
    int8_t* ln8 = scratch<int8_t>("msaatt.ln8", (size_t)S * CM * ldj);
    int8_t* w8 = scratch<int8_t>("msaatt.w8", (size_t)HW * n * ldj);
    float* sc = scratch<float>("msaatt.s8", (size_t)S * CM + (size_t)HW * n);
    const size_t lsm = (size_t)n * CM * 2 + 256 * 4;
    smemAttr(lnS8K, (int)lsm);                               // (raised only: a longer fold's row)
    lnS8K<<<(unsigned)S, 256, lsm, STREAM>>>(ln, mask, ln8, sc, n, ldj);
    wS8K<<<(unsigned)(HW * n), 32, 0, STREAM>>>(w, w8, sc + (size_t)S * CM, n, ldw, ldj);
    pwal8K<D><<<(unsigned)nb, HW * 32, G::smem8(), STREAM>>>(ln, ln8, sc, w8, sc + (size_t)S * CM, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldj);
    return;
  }
  pwalK<D><<<(unsigned)nb, HW * 32, G::smem(), STREAM>>>(ln, w, P, P + G::PV, P + 2 * G::PV, msa, S, n, ldw, mask);
}
// ln [S][n][64]; w [8][n][ldw], its columns from n zero; Wv, Wg [64][8 d]; Wo [8 d][64]; msa [S][n][64] f32, added to;
// mask: null, or [S][n] of 0 / 1 - the rows whose VALUES count (the gate reads every row)
inline void run(const half* ln, const half* w, const half* Wv, const half* Wg, const half* Wo, float* msa, int S, int n, int ldw, int d,
                const float* mask = nullptr) {
  if (d == 32) launch<32>(ln, w, Wv, Wg, Wo, msa, S, n, ldw, mask);
  else launch<64>(ln, w, Wv, Wg, Wo, msa, S, n, ldw, mask);
}
}  // namespace pwal

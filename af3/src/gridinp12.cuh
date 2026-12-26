// gridinp12.cuh - the triangle attention's q, k, v and pair bias on sm_120, two blocks an SM (included by fusedtriangle.cuh)
//
// gridInK<128, 512, 8, bf16, ..., VT16, NOGATE> with 8-bit queries: the same products in the same order, the same bytes. That kernel
// seats one block of eight warps an SM, and a barrier a weight stage keeps the eight in step: while they normalise, load or
// store, the tensor cores stand still. This one takes 48 KB - the stages and rows unpadded and swizzled, the results narrowed to
// e4m3 before the shared memory and v transposed on the way - so two blocks, out of step, share an SM.
// -DLF_GRID_IN_P12=0: gridInK
#pragma once
#ifndef LF_GRID_IN_P12
#define LF_GRID_IN_P12 1
#endif
namespace gp12 {
constexpr int WARPS = 8, NC = 64, C = 128, NQ = 512, WQ = 128;
constexpr size_t STAGE = (size_t)C * NC * 2, SMEM = 3 * STAGE;     // stage 0; stage 1; the bytes to store, a KB a warp - or, first, the rows over the last two
static_assert(STAGE + (size_t)WARPS * 16 * C * 2 <= SMEM && 2 * STAGE + (size_t)WARPS * 16 * NC <= SMEM, "gridInPK: 48 KB");
// out: the queries, WQ bytes at the head of each position's NQ halves; k8 [position][WQ]; vt8 [grid row][WQ][NK]; q0, rows: whole grid rows
template <bool BIAS>
__global__ void __launch_bounds__(WARPS * 32, 2) gridInPK(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wq, uint8_t* __restrict__ out, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
    int n, int row0, int rows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap, float q8s) {
#if LF_GRID_IN_P12 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200      // (not LF_LN8's switch: this kernel has no other form)
  constexpr int NTH = WARPS * 32, KS = C / 16, CHUNKS = 3 * WQ / NC, ITEMS = CHUNKS + (BIAS ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + warp * 16 * C * 2;
  uint8_t* Ys = smem + 2 * STAGE + warp * 16 * NC;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };           // row r, channel c
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };                          // k, column c (whole eights)
  auto yAt = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  const unsigned per = ((unsigned)n + 15) / 16, tiles = per * (unsigned)rows, nk = ((unsigned)n + 63u) & ~63u;
  // weight item j: columns 64 j .. of Wq's q, k and v, then the bias projection
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  static_assert(C * (NC / 8) % NTH == 0 && C * 2 == NTH, "whole stages");
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + st * STAGE;
    if (BIAS && j == CHUNKS) {
      const int k = (int)threadIdx.x >> 1, c = ((int)threadIdx.x & 1) * 8;
      cpAsync16(d + k * 48 + c * 2, Wb + k * 16 + c, true);
    } else {
#pragma unroll
      for (int it = 0; it < C * (NC / 8) / NTH; ++it) {
        const int k = k0 + it * (NTH / (NC / 8));
        cpAsync16(d + wAt(k, c0), Wq + k * NQ + j * NC + c0, true);
      }
    }
    cpCommit();
  };
  float4 sc[8], of[8];
  ln8Weights(lnScale, lnOffset, lane, sc, of);
  const unsigned t = blockIdx.x * WARPS + warp;          // the warp's tile: 16 positions of one grid row, p0 .. p0 + len
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0, p0 = live ? (t - gr * per) * 16 : 0, G = (unsigned)row0 + gr;
  const int len = !live ? 0 : p0 + 16 > (unsigned)n ? n - (int)p0 : 16;
  int st = 0;
  issueW(0, 0);
  {
    ln8Rows8<16, 1>([&](int r) {
        const bool ok = r < len;
        const __nv_bfloat16* x = pair + (!ok ? 0 : tr ? (size_t)(p0 + r) * n + G : (size_t)G * n + p0 + r) * C;
        return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
      }, sc, of, 0, lane,
      [&](int r, int c, float4 y) {
        const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
        *reinterpret_cast<uint2*>(Xs + xAt(r, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      });
    __syncwarp();
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    const size_t pos = (size_t)gr * n + p0;
    for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
      cpWait<0>();
      __syncthreads();                                   // (the first: every warp's fragments are read, stage 1 is free)
      if (j + 1 < ITEMS) issueW(j + 1, st ^ 1);
      const unsigned char* w = smem + st * STAGE;
      float acc[NC / 8][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < NC / 16; ++n2) {
          const int cur = (ks * (NC / 16) + n2) & 1;
          if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
          mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
        }
      }
      const float qs = j * NC < WQ ? q8s : 0.f;
      auto e2 = [&](float a, float b) -> uint32_t {      // gridInK's f16, for a query times the attention's scale in f16 again, then e4m3
        half2 h = __floats2half2_rn(a, b);
        if (qs != 0.f) { const float2 x = __half22float2(h); h = __floats2half2_rn(x.x * qs, x.y * qs); }
        return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      };
      const int cc = (j * NC) % WQ;
      if (j * NC < 2 * WQ) {                             // q, k: 16 bytes a store
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<uint16_t*>(Ys + yAt(g, c)) = (uint16_t)e2(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<uint16_t*>(Ys + yAt(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
        }
        __syncwarp();
        uint8_t* dst = j * NC < WQ ? out + pos * NQ * 2 : k8 + pos * WQ;
        const size_t ld = j * NC < WQ ? NQ * 2 : WQ;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = i * 8 + g;
          if (r < len) *reinterpret_cast<uint4*>(dst + r * ld + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt(r, tig * 16));
        }
      } else {                                           // v: [column][16 keys], word i of a column its keys 2i, 2i + 1, 2i + 8, 2i + 9
        const bool odd = g & 1, a = g < len, b = g + 8 < len;
        uint32_t m[NC / 8];                              // the lane's (row g, row g + 8) of column c and, high, of column c + 1
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const uint32_t x = a ? e2(acc[nt][0], acc[nt][1]) : 0u, y = b ? e2(acc[nt][2], acc[nt][3]) : 0u;
          m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
        }
#pragma unroll
        for (int nt = 0; nt < NC / 8; nt += 2) {         // rows g and g ^ 1 meet: the even row's lane takes column c, the odd row's c + 1
          const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16 : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
          const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu, his = e ? got >> 16 : got & 0xFFFFu;
            const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;       // (even row's two keys, odd row's)
            const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
            *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + odd) * 16 + (g >> 1) * 4) = wd;
          }
        }
        __syncwarp();
        if (live) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
            *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
            if (p0 + 16 >= (unsigned)n)                  // (a grid row's last tile zeroes the padding)
              for (unsigned q = p0 + 16; q < nk; q += 16) *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
          }
        }
      }
      __syncwarp();
    }
    if constexpr (BIAS) {
      cpWait<0>();
      __syncthreads();
      const half* w = reinterpret_cast<const half*>(smem + st * STAGE);
      float acc[2][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + kl * 24 + cl);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * 24 + cl);
        mma16816(acc[0], xa[ks], f[cur][0], f[cur][1]);
      }
      if (swap == tr) {                                  // the attention's own order: four halves a lane (the row's stride is whole eights)
        half* Bs = reinterpret_cast<half*>(Ys);          // [8 heads][20]
        Bs[tig * 40 + g] = __float2half(LOG2E * acc[0][0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E * acc[0][1]);
        Bs[tig * 40 + g + 8] = __float2half(LOG2E * acc[0][2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * acc[0][3]);
        __syncwarp();
        const int h = lane & 7, e = (lane >> 3) * 4;
        if (h < heads && e < len)
          *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
          if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E * acc[0][e]);
        }
      }
    }
  }
#endif
}
// tokens from which v is written transposed (vt8): gridInK's 240, where a grid row's last tile of 16 costs it less than the pass it saves. gridInPK pads
// nothing and transposes on the way: from 96 (2-5% of a pair block at 100 to 239 tokens; 64 loses 3%)
#if LF_GRID_IN_P12
inline int minTokens() { return ccOf() == 120 && gemm16Sms() < 114 && !lfmath::allowApprox() && gridQ8Built() ? 96 : 240; }
#else
inline int minTokens() { return 240; }
#endif
#if LF_GRID_IN_P12
// the whole call or nothing (false: gridInK). want: what gridInAt has settled - VT16, NOGATE, a bf16 pair, e4m3 queries, f32 sums
inline bool run(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, half* out, int n, size_t q0, size_t rows, bool tr,
                const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi, float qs) {
  if (ccOf() != 120 || gemm16Sms() >= 114 || qs == 0.f || wlo != 0 || whi < rows || !kv8 || !vt8 || !fitsSmem(SMEM)) return false;
  if (bias && (heads > 8 || stride % 8 || !Wb)) return false;
  if (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb | (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15) return false;
  static LF_TLS int ptx = -1;
  if (ptx < 0) {
    if (capturingNow()) return false;                    // (a kernel first met inside a capture is refused in the graph; pass 0 is eager)
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, gridInPK<true>)); ptx = a.ptxVersion;
    if (ptx == 120) { smemAttr(gridInPK<true>, SMEM); smemAttr(gridInPK<false>, SMEM); }
  }
  if (ptx != 120) return false;
  const unsigned g = (unsigned)(rows / n), grid = (g * (((unsigned)n + 15) / 16) + WARPS - 1) / WARPS;
  auto go = [&](auto B) {
    gridInPK<decltype(B)::value><<<grid, 32 * WARPS, SMEM, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset, Wq,
      reinterpret_cast<uint8_t*>(out), kv8, vt8, n, (int)(q0 / n), (int)g, tr, Wb, bias, heads, stride, swap, qs); };
  if (bias) go(std::true_type{}); else go(std::false_type{});
  return true;
}
#endif
}  // namespace gp12

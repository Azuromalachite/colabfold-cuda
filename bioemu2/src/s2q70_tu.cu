// s2q70_tu.cu - Dedicated TU for BioEmu-2 Volta (sm_70) fused s2qAtomSwigluK kernel.
// Compiles cleanly on sm_70 (m8n8k4 body) and sm_75+ (empty body, host ready() declines).
#include "s2q70.h"
#if LF_BE2_S2Q_SM70

namespace be2_s2q70 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define LF_BE2_S2Q_SM70_DEV 1
static __global__ void __launch_bounds__(32) s2q70ProbeK() {}
#else
#define LF_BE2_S2Q_SM70_DEV 0
static __global__ void s2q70ProbeK() {}
#endif

constexpr int BM = 64, BN = 128, THREADS = 256;

#if LF_BE2_S2Q_SM70_DEV
__device__ __forceinline__ float fastSigm(float x) {
  // Volta has no tanh.approx: the stock kernel's fastSigm takes sigm(x) on __CUDA_ARCH__ < 750.
  return 1.f / (1.f + expf(-x));
}
__device__ __forceinline__ float fastSiluF(float x) { return x * fastSigm(x); }

__device__ __forceinline__ void divModRow(size_t r, int d, size_t& q, size_t& rem) {
  if (r <= UINT32_MAX) {
    const unsigned ur = (unsigned)r, ud = (unsigned)d;
    const unsigned uq = ur / ud;
    q = uq;
    rem = ur - uq * ud;
  } else {
    q = r / (size_t)d;
    rem = r - q * (size_t)d;
  }
}

__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif  // LF_BE2_S2Q_SM70_DEV

// Pack fc1/fc2 columns [768..895] of FP32 weights [I, 896] into contiguous FP16 w12Atom[2*I, 128] in the
// interleaved w12 row order the stock interleave4ToHalfK + swigluS2QInterleaved8K use:
// rows 8g+0..3 = fc1 rows 4g..4g+3, rows 8g+4..7 = fc2 rows 4g..4g+3.
__global__ void __launch_bounds__(256, 4)
packW12AtomFromF32K(const float* __restrict__ w1, const float* __restrict__ w2,
                    half* __restrict__ w12Atom, int I) {
  const size_t total = (size_t)(2 * I) * 32u;  // 32 x float4 per row (128 columns)
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx >> 5);
  const int c = (int)((idx & 31u) << 2);
  const float* src = ((row >> 2) & 1) ? w2 : w1;
  const int srcRow = (row >> 3) * 4 + (row & 3);
  const float* sp = src + (size_t)srcRow * 896u + 768u + (size_t)c;
  float4 v;
  if ((((uintptr_t)sp) & 15u) == 0u) {
    v = __ldg(reinterpret_cast<const float4*>(sp));
  } else {
    v = make_float4(__ldg(sp), __ldg(sp + 1), __ldg(sp + 2), __ldg(sp + 3));
  }
  const __half2 h0 = __floats2half2_rn(v.x, v.y);
  const __half2 h1 = __floats2half2_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&h0);
  u.y = *reinterpret_cast<const unsigned*>(&h1);
  *reinterpret_cast<uint2*>(w12Atom + (size_t)row * 128u + (size_t)c) = u;
}

// One CTA: BM=64 atom rows x BN=128 w12 rows (64 g columns), 8 warps (2 warps x 32 rows, 4 warps x 32 w12 rows).
// K=128 is staged in two 64-column halves so the shared tiles take (64+128)*64*2 = 24 KiB, which fits three CTAs
// per SM at 75 registers: enough resident threads to hide the epilogue's global loads. Tiles are swizzled at
// 4-half (8 B) chunks so every uint2 fragment load is bank-conflict-free.
__global__ void __launch_bounds__(THREADS, 3)
s2qFusedK(const half* __restrict__ xa, const half* __restrict__ slab,
          const half* __restrict__ h12U, const half* __restrict__ h12Vb,
          const float2* __restrict__ atomScale, const int* __restrict__ atomTok, const int* __restrict__ atomPad,
          half* __restrict__ g, size_t rBase, int rCount, int sBase, int N, int T, int I) {
#if LF_BE2_S2Q_SM70_DEV
  __shared__ __align__(16) half smem[(BM + BN) * 64];
  half* As = smem;
  half* Bs = smem + BM * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;
  auto swz = [](int row, int col) { return col ^ ((row & 15) << 2); };
  const int wm = warp & 1, wn = warp >> 1;                  // 2 x 4 warps: 32 rows x 32 w12 rows
  const int low2 = lane & 3, rb = (lane >> 2) & 1, cbc = (lane >> 3) & 1, hi = lane >> 4;
  float d[2][2][8] = {};
#pragma unroll 1
  for (int st = 0; st < 2; ++st) {
    const int kbase = st * 64;
#pragma unroll
    for (int q = tid; q < BM * 16; q += THREADS) {
      const int row = q >> 4, c = (q & 15) << 2;
      uint2 v = make_uint2(0, 0);
      if (r0 + row < rCount) v = *reinterpret_cast<const uint2*>(xa + (size_t)(r0 + row) * 128u + (size_t)(kbase + c));
      *reinterpret_cast<uint2*>(As + row * 64 + swz(row, c)) = v;
    }
#pragma unroll
    for (int q = tid; q < BN * 16; q += THREADS) {
      const int row = q >> 4, c = (q & 15) << 2;
      uint2 v = *reinterpret_cast<const uint2*>(slab + (size_t)(n0 + row) * 128u + (size_t)(kbase + c));
      *reinterpret_cast<uint2*>(Bs + row * 64 + swz(row, c)) = v;
    }
    __syncthreads();
#pragma unroll 8
    for (int kb = 0; kb < 16; ++kb) {
      const int k = kb << 2;
      uint2 af[2], bf[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int row = wm * 32 + mt * 16 + 8 * rb + low2 + 4 * hi;
        af[mt] = *reinterpret_cast<const uint2*>(As + row * 64 + swz(row, k));
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int row = wn * 32 + nt * 16 + 8 * cbc + low2 + 4 * hi;
        bf[nt] = *reinterpret_cast<const uint2*>(Bs + row * 64 + swz(row, k));
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          mmaM8N8K4(d[mt][nt], af[mt].x, af[mt].y, bf[nt].x, bf[nt].y);
    }
    __syncthreads();
  }

  // Stage the f16-rounded h12Atom tile (the shared buffer is free after the K loop) and run the same vectorized
  // SwiGLU epilogue as the stock kernel, with the atom values read from shared instead of global.
  half* H = smem;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rowLocal = wm * 32 + mt * 16 + 8 * rb + (lane & 1) + (i & 2) + 4 * hi;
        const int colLocal = wn * 32 + nt * 16 + 8 * cbc + (i & 4) + (lane & 2) + (i & 1);
        H[rowLocal * 128 + colLocal] = __float2half_rn(d[mt][nt][i]);
      }
  __syncthreads();

  constexpr float invS = 1.f / 64.f;
  const int i8 = I >> 3;
  const int nG8 = (BN / 2) / 8;  // 8 uint4 groups of 8 g columns per CTA
#pragma unroll
  for (int it = 0; it < (BM * nG8) / THREADS; ++it) {
    const int q = tid + it * THREADS;
    const int lr = q / nG8, c8 = q - lr * nG8;
    const int rl = r0 + lr;
    if (rl >= rCount) continue;
    const size_t r = rBase + (size_t)rl;
    size_t s, al;
    divModRow(r, N, s, al);
    const int pad = __ldg(atomPad + (int)al);
    const int tok = pad ? __ldg(atomTok + (int)al) : 0;
    const int cr = pad ? tok : T;
    const int uIdx = pad ? (int)((s - (size_t)sBase) * (size_t)T + (size_t)tok) : -1;
    const float2 sc = __ldg(atomScale + r);
    const float k1 = sc.x, k2 = sc.y;
    const uint4 a0 = *reinterpret_cast<const uint4*>(H + lr * 128 + 16 * c8);
    const uint4 a1 = *reinterpret_cast<const uint4*>(H + lr * 128 + 16 * c8 + 8);
    const int c8g = n0 / 16 + c8;                                         // global uint4 group within the row
    const size_t g8 = (size_t)rl * (size_t)i8 + (size_t)c8g;              // uint4 index into g [rCount, I]
    const size_t uOff = (size_t)uIdx * (size_t)i8 + (size_t)c8g;
    const size_t vOff = (size_t)cr * (size_t)i8 + (size_t)c8g;
    const size_t bOff = (((size_t)T + 1) + (size_t)cr) * (size_t)i8 + (size_t)c8g;
    const uint4 u0 = uIdx >= 0 ? __ldg(reinterpret_cast<const uint4*>(h12U) + 2 * uOff) : make_uint4(0, 0, 0, 0);
    const uint4 u1 = uIdx >= 0 ? __ldg(reinterpret_cast<const uint4*>(h12U) + 2 * uOff + 1) : make_uint4(0, 0, 0, 0);
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(h12Vb) + 2 * vOff);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(h12Vb) + 2 * vOff + 1);
    const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(h12Vb) + 2 * bOff);
    const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(h12Vb) + 2 * bOff + 1);
    auto h2f = [](unsigned x) -> float2 { return __half22float2(*reinterpret_cast<const __half2*>(&x)); };
    const float2 vf0 = h2f(v0.x), vf1 = h2f(v0.y), vf2 = h2f(v0.z), vf3 = h2f(v0.w);
    const float2 vf4 = h2f(v1.x), vf5 = h2f(v1.y), vf6 = h2f(v1.z), vf7 = h2f(v1.w);
    const float2 bf0 = h2f(b0.x), bf1 = h2f(b0.y), bf2 = h2f(b0.z), bf3 = h2f(b0.w);
    const float2 bf4 = h2f(b1.x), bf5 = h2f(b1.y), bf6 = h2f(b1.z), bf7 = h2f(b1.w);
    auto comb = [&](unsigned ax, unsigned ux, float2 vf, float2 bf) -> float2 {
      const float2 af = h2f(ax), uf = h2f(ux);
      return make_float2(af.x + k1 * uf.x + k2 * vf.x + bf.x, af.y + k1 * uf.y + k2 * vf.y + bf.y);
    };
    const float2 x0 = comb(a0.x, u0.x, vf0, bf0), x1 = comb(a0.y, u0.y, vf1, bf1);
    const float2 y0 = comb(a0.z, u0.z, vf2, bf2), y1 = comb(a0.w, u0.w, vf3, bf3);
    const float2 x2 = comb(a1.x, u1.x, vf4, bf4), x3 = comb(a1.y, u1.y, vf5, bf5);
    const float2 y2 = comb(a1.z, u1.z, vf6, bf6), y3 = comb(a1.w, u1.w, vf7, bf7);
    const __half2 o0 = __floats2half2_rn(fastSiluF(x0.x) * (y0.x * invS), fastSiluF(x0.y) * (y0.y * invS));
    const __half2 o1 = __floats2half2_rn(fastSiluF(x1.x) * (y1.x * invS), fastSiluF(x1.y) * (y1.y * invS));
    const __half2 o2 = __floats2half2_rn(fastSiluF(x2.x) * (y2.x * invS), fastSiluF(x2.y) * (y2.y * invS));
    const __half2 o3 = __floats2half2_rn(fastSiluF(x3.x) * (y3.x * invS), fastSiluF(x3.y) * (y3.y * invS));
    uint4 out;
    out.x = *reinterpret_cast<const unsigned*>(&o0); out.y = *reinterpret_cast<const unsigned*>(&o1);
    out.z = *reinterpret_cast<const unsigned*>(&o2); out.w = *reinterpret_cast<const unsigned*>(&o3);
    reinterpret_cast<uint4*>(g)[g8] = out;
  }
#else
  (void)xa; (void)slab; (void)h12U; (void)h12Vb; (void)atomScale; (void)atomTok; (void)atomPad;
  (void)g; (void)rBase; (void)rCount; (void)sBase; (void)N; (void)T; (void)I;
#endif
}

Ready ready() {
  Ready out{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return out; }
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return out;
  }
  if (maj * 10 + min != 70) return out;
  cudaFuncAttributes p{}, pk{};
  if (cudaFuncGetAttributes(&p, s2q70ProbeK) != cudaSuccess || p.ptxVersion >= 75 || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return out;
  }
  if (cudaFuncGetAttributes(&pk, s2qFusedK) != cudaSuccess || pk.ptxVersion >= 75 || pk.numRegs <= 4) {
    (void)cudaGetLastError();
    return out;
  }
  out.fused = true;
  return out;
}

size_t packedBytes(int I) {
  return (size_t)2 * (size_t)I * 128u * sizeof(half);
}

void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream) {
  const size_t total = (size_t)(2 * I) * 32u;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  packW12AtomFromF32K<<<grid, 256, 0, stream>>>(w1, w2, out, I);
}

cudaError_t launchChecked(const half* xa, const half* slab, const half* h12U, const half* h12Vb,
                          const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
                          size_t rBase, int rCount, int sBase, int N, int T, int I, cudaStream_t stream) {
  if (rCount <= 0 || I <= 0 || (I & 63) != 0 || N <= 0 || T <= 0) return cudaErrorInvalidConfiguration;
  const int nTiles = I / 64;                        // BN = 128 w12 rows = 64 g columns
  const int mTiles = 1 + (rCount - 1) / BM;
  if (nTiles > 65535 || mTiles > 65535) return cudaErrorInvalidConfiguration;
  s2qFusedK<<<dim3((unsigned)nTiles, (unsigned)mTiles), THREADS, 0, stream>>>(
      xa, slab, h12U, h12Vb, atomScale, atomTok, atomPad, g, rBase, rCount, sBase, N, T, I);
  return cudaGetLastError();
}

}  // namespace be2_s2q70
#endif

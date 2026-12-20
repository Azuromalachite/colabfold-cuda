#pragma once
// Included inside affn90 by atomffn90ln.cuh.
// Adapted from Fable and WARP 8d6a71ff. Two blocks per SM.
// Each warpgroup projects Q or G first and K or V second.
// Reuse the Q input as output storage after both groups finish.
// Eight rows per warp share up to three positions across five samples.
struct Q2Lay {
  static constexpr int O_XK = SX_B, O_WA = 2 * SX_B, O_WB = O_WA + WUP_B, O_S = O_WB + WUP_B;
  static constexpr int O_BARS = O_S + SX_B;
  static constexpr int SMEM = O_BARS + 64;
  static constexpr int THREADS = 256;
};
static_assert(2 * (Q2Lay::SMEM + 1024) <= 233472, "atomQkv90Ln2K shared memory");

// With the previous residual already applied, each block reads
// 64 valid rows. A final half tile overlaps only on the input side.
template <bool PRE_NORMED, bool FOLDED = false, bool HALF_TAIL = false>
__global__ void __launch_bounds__(256, 2) atomQkv90Ln2K(const __grid_constant__ QkvLnParams p) {
#if LF_TRI90
  static_assert(!FOLDED || !PRE_NORMED);
  static_assert(!HALF_TAIL || FOLDED);
  constexpr bool S5 = !PRE_NORMED;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sXq = smem;
  uint8_t* sXk = smem + Q2Lay::O_XK;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + Q2Lay::O_BARS);     // [2]: a warpgroup's weight slot
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(~0u, tid >> 7, 0);
  const uint32_t slot = su(smem) + (uint32_t)(wg ? Q2Lay::O_WB : Q2Lay::O_WA);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.tm_w));
    barInit(full, 1); barInit(full + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#pragma unroll
    for (int s = 0; s < 2; ++s) {          // W_q -> warpgroup 0's slot, W_g -> warpgroup 1's
      const uint32_t st = su(smem) + (uint32_t)(s ? Q2Lay::O_WB : Q2Lay::O_WA);
      barExpect(full + s, WUP_B);
      tma3(st, &p.tm_w, full + s, 0, 0, s);
      tma3(st + 16384u, &p.tm_w, full + s, 64, 0, s);
    }
  }
  // groupAtomTiles requires a multiple of 32 rows per sample.
  // Shift only the last block back by 32 on an incomplete tile.
  const bool shifted = HALF_TAIL && blockIdx.x == gridDim.x - 1;
  const int a0 = (int)blockIdx.x * 64 - (shifted ? 32 : 0);
  {
    const uint32_t slab = (uint32_t)(lane >> 4), col8 = (uint32_t)(lane & 15);
    const uint32_t gran = col8 >> 1, sub = (col8 & 1u) << 3;
    if constexpr (PRE_NORMED) {
      uint2 xq8[8], xk8[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = a0 + warp * 8 + r;
        if (row < p.A) {
          xq8[r] = __ldg(reinterpret_cast<const uint2*>(p.xqIn + (size_t)row * 128) + lane);
          xk8[r] = __ldg(reinterpret_cast<const uint2*>(p.xkIn + (size_t)row * 128) + lane);
        } else {
          xq8[r] = xk8[r] = make_uint2(0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int srow = warp * 8 + r;
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = xq8[r];
        *reinterpret_cast<uint2*>(sXk + off) = xk8[r];
      }
    } else {
      // eight sample-fastest rows a warp: at most three positions (the third only when s0 >= 3)
      constexpr int NC = 3;
      const int idx0 = a0 + warp * 8;
      const int pos0 = idx0 / 5;
      const int s0   = idx0 - pos0 * 5;
      auto dpOf  = [&](int r) { const int off = s0 + r; return (off >= 10) ? 2 : (off >= 5) ? 1 : 0; };
      auto rowOf = [&](int r) {
        const int dp = dpOf(r), sample = s0 + r - dp * 5;
        return sample * p.q1 + pos0 + dp;
      };
      auto liveOf = [&](int r) { return FOLDED || pos0 + dpOf(r) < p.q1; };
      auto selC = [&](const auto& arr, auto rTag) {
        constexpr int r = decltype(rTag)::value;
        if constexpr (r % 5 == 0) return arr[r / 5];
        else return (s0 >= 5 - (r % 5)) ? arr[r / 5 + 1] : arr[r / 5];
      };
      float4 qs[NC], qh[NC], ks[NC], kh[NC];
#pragma unroll
      for (int d = 0; d < NC; ++d) {
        const int pr = pos0 + d;
        if ((d < 2 || s0 >= 3) && (FOLDED || pr < p.q1)) {
          qs[d] = __ldca(reinterpret_cast<const float4*>(p.qScale + (size_t)pr * 128) + lane);
          qh[d] = __ldca(reinterpret_cast<const float4*>(p.qShift + (size_t)pr * 128) + lane);
        } else {
          qs[d] = qh[d] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      // Defer K conditioning until the previous residual is applied.
      auto loadK = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int d = 0; d < NC; ++d) {
          const int pr = pos0 + d;
          if ((d < 2 || s0 >= 3) && (FOLDED || pr < p.q1)) {
            ks[d] = __ldca(reinterpret_cast<const float4*>(p.kScale + (size_t)pr * 128) + lane);
            kh[d] = __ldca(reinterpret_cast<const float4*>(p.kShift + (size_t)pr * 128) + lane);
          } else {
            ks[d] = kh[d] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      };
      if (FOLDED || !p.prevY) loadK();
      float4 v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        v[r] = liveOf(r) ? reinterpret_cast<const float4*>(p.act + (size_t)rowOf(r) * 128)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      if (!FOLDED && p.prevY) {
        uint2 py8[8]; float4 pg[NC]; float pm[NC];
#pragma unroll
        for (int d = 0; d < NC; ++d) {
          const int pr = pos0 + d;
          if ((d < 2 || s0 >= 3) && pr < p.q1) {
            pg[d] = __ldg(reinterpret_cast<const float4*>(p.prevGate + (size_t)pr * 128) + lane);
            pm[d] = p.prevMask ? __ldg(p.prevMask + pr) : 1.f;
          } else {
            pg[d] = make_float4(0.f, 0.f, 0.f, 0.f); pm[d] = 1.f;
          }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (liveOf(r)) py8[r] = __ldg(reinterpret_cast<const uint2*>(p.prevY + (size_t)rowOf(r) * 128) + lane);
        }
        auto applyPrev = [&](auto rTag) {
          constexpr int r = decltype(rTag)::value;
          if (liveOf(r)) {
            const float4 pgr = selC(pg, rTag);
            const float4 yy = u2f4(py8[r]);
            v[r].x += yy.x * pgr.x; v[r].y += yy.y * pgr.y;
            v[r].z += yy.z * pgr.z; v[r].w += yy.w * pgr.w;
            if (p.prevMask) {
              const float pmr = selC(pm, rTag);
              v[r].x *= pmr; v[r].y *= pmr; v[r].z *= pmr; v[r].w *= pmr;
            }
            reinterpret_cast<float4*>(p.act + (size_t)rowOf(r) * 128)[lane] = v[r];
          }
        };
        applyPrev(std::integral_constant<int, 0>{}); applyPrev(std::integral_constant<int, 1>{});
        applyPrev(std::integral_constant<int, 2>{}); applyPrev(std::integral_constant<int, 3>{});
        applyPrev(std::integral_constant<int, 4>{}); applyPrev(std::integral_constant<int, 5>{});
        applyPrev(std::integral_constant<int, 6>{}); applyPrev(std::integral_constant<int, 7>{});
        loadK();
      }
      float red[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) red[r] = (v[r].x + v[r].y) + (v[r].z + v[r].w);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float mean = red[r] * (1.f / 128.f);
        v[r].x -= mean; v[r].y -= mean; v[r].z -= mean; v[r].w -= mean;
        red[r] = (v[r].x * v[r].x + v[r].y * v[r].y) + (v[r].z * v[r].z + v[r].w * v[r].w);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int r = 0; r < 8; ++r) red[r] += __shfl_xor_sync(~0u, red[r], o);
      }
      auto storeQk = [&](auto rTag) {
        constexpr int r = decltype(rTag)::value;
        const int srow = warp * 8 + r;
        uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
        if (liveOf(r)) {
          float4 qsr, qhr, ksr, khr;
          qsr = selC(qs, rTag); qhr = selC(qh, rTag); ksr = selC(ks, rTag); khr = selC(kh, rTag);
          const float inv = rsqrtf(red[r] * (1.f / 128.f) + p.eps);
          const float vx = v[r].x * inv, vy = v[r].y * inv, vz = v[r].z * inv, vw = v[r].w * inv;
          hq = make_uint2(pack2h(qsr.x * vx + qhr.x, qsr.y * vy + qhr.y),
                          pack2h(qsr.z * vz + qhr.z, qsr.w * vw + qhr.w));
          hk = make_uint2(pack2h(ksr.x * vx + khr.x, ksr.y * vy + khr.y),
                          pack2h(ksr.z * vz + khr.z, ksr.w * vw + khr.w));
        }
        const uint32_t off = slab * 8192u + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4) + sub;
        *reinterpret_cast<uint2*>(sXq + off) = hq;
        *reinterpret_cast<uint2*>(sXk + off) = hk;
      };
      storeQk(std::integral_constant<int, 0>{}); storeQk(std::integral_constant<int, 1>{});
      storeQk(std::integral_constant<int, 2>{}); storeQk(std::integral_constant<int, 3>{});
      storeQk(std::integral_constant<int, 4>{}); storeQk(std::integral_constant<int, 5>{});
      storeQk(std::integral_constant<int, 6>{}); storeQk(std::integral_constant<int, 7>{});
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  float acc[64];
  auto product = [&](uint32_t sX_u) __attribute__((always_inline)) {
    fenceF(acc);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mmaSS128<0>(acc, desc128(sX_u + 0u),         desc128(slot + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 32u),        desc128(slot + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 64u),        desc128(slot + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 96u),        desc128(slot + 96u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 0u), desc128(slot + 16384u + 0u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 32u),desc128(slot + 16384u + 32u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 64u),desc128(slot + 16384u + 64u));
    mmaSS128<1>(acc, desc128(sX_u + 8192u + 96u),desc128(slot + 16384u + 96u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fenceF(acc);
  };
  const int wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int rA = wiw * 16 + g, rB = rA + 8;
  uint8_t* stg = smem + (wg ? 0 : Q2Lay::O_S);          // warpgroup 0: the spare tile; warpgroup 1: Xq, dead after the first pair
  auto stageAndStore = [&](half* dstBase) __attribute__((always_inline)) {
    // The first two warps of each group cover the preceding
    // block's rows. Suppress both staging and stores for those warps.
    if (shifted && wiw < 2) return;
    const int colOff = wg * 128;
    const uint4* myOutU4 = reinterpret_cast<const uint4*>(stg);
    if constexpr (FOLDED) {
      // Four 8x8 matrices cover a 16x16 patch. Lane groups 0/1
      // name the first eight columns and groups 2/3 the next eight.
      const int row = wiw * 16 + (lane & 15);
      const int cell = (lane >> 4) ^ (row & 7);
#pragma unroll
      for (int c = 0; c < 16; c += 2) {
        uint32_t a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = pack2h(acc[4 * c + 2 * i], acc[4 * c + 2 * i + 1]);
        const uint32_t addr = su(stg) + row * 256 + ((c ^ cell) << 4);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::
                     "r"(addr), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
      }
    } else {
      uint32_t* myOut32 = reinterpret_cast<uint32_t*>(stg);
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        myOut32[rA * 64 + ((c ^ (rA & 7)) << 2) + q] = pack2h(acc[4 * c + 0], acc[4 * c + 1]);
        myOut32[rB * 64 + ((c ^ (rB & 7)) << 2) + q] = pack2h(acc[4 * c + 2], acc[4 * c + 3]);
      }
    }
    // Warp wiw stages and drains only its own 16 rows. The XOR
    // permutes columns inside each row, never across warp boundaries.
    __syncwarp();
    const int col16 = lane & 15, sub = lane >> 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int srow = wiw * 16 + 2 * j + sub;
      const int idx = a0 + srow;
      if constexpr (S5) {
        const int pos = idx / 5, samp = idx - pos * 5;
        if (FOLDED || pos < p.q1) {
          const int row = samp * p.q1 + pos;
          *reinterpret_cast<uint4*>(dstBase + (size_t)row * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
        }
      } else {
        if (idx < p.A) {
          *reinterpret_cast<uint4*>(dstBase + (size_t)idx * 256 + colOff + col16 * 8) = myOutU4[srow * 16 + (col16 ^ (srow & 7))];
        }
      }
    }
  };

  // first pair: q (warpgroup 0) and g (warpgroup 1) from Xq
  barWait(full + wg, 0);
  product(su(sXq));
  if ((tid & 127) == 0) {      // the slot is free: W_k (warpgroup 0) / W_v (warpgroup 1)
    barExpect(full + wg, WUP_B);
    tma3(slot, &p.tm_w, full + wg, 0, 0, 2 + wg);
    tma3(slot + 16384u, &p.tm_w, full + wg, 64, 0, 2 + wg);
  }
  __syncthreads();             // Xq is dead in both warpgroups
  stageAndStore(p.qg);
  // second pair: k and v from Xk
  barWait(full + wg, 1);
  product(su(sXk));
  __syncwarp();   // All lanes finished reading their warp's first tile.
  stageAndStore(p.kv);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

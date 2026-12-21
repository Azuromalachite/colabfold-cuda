#pragma once
// Included in dgemm90. Like Fable and WARP, retain FP16 Q/K while
// projecting V and gate from E4M3 operands with FP32 accumulators.
// Use a 144 by 192 tile to cover seven row tiles in 112 blocks.
// Assign opposite block orders to the two products so the extra
// tiles of a partial wave land on different SMs. No device table.

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int SD> __device__ __forceinline__ void wgmma_fp8_n144(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
               "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%"
               "53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
               : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void stepVG144(float (&acc)[72], uint32_t a, uint32_t b) {
  wgmma_fence();
  wgmma_fp8_n144<SD>(acc, desc_sw128(a), desc_sw128(b));
#pragma unroll
  for (int i = 1; i < 4; i++)
    wgmma_fp8_n144<1>(acc, desc_sw128(a + 32 * i), desc_sw128(b + 32 * i));
  wgmma_commit();
}
// Same signed row and column scaling as WARP's INT8 experiment.
// The worst dot product is 768 * 127^2 < 2^24, so conversion of
// the S32 accumulator to FP32 is exact before rescaling.
template <int SD> __device__ __forceinline__ void wgmma_i8_n144(int (&d)[72], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k32.s32.s8.s8 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
               "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%"
               "53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, %74;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                 "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
                 "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
                 "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
                 "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
                 "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
                 "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]),
                 "+r"(d[64]), "+r"(d[65]), "+r"(d[66]), "+r"(d[67]), "+r"(d[68]), "+r"(d[69]), "+r"(d[70]), "+r"(d[71])
               : "l"(da), "l"(db), "n"(SD));
}
template <int SD> __device__ __forceinline__ void stepI144(int (&acc)[72], uint32_t a, uint32_t b) {
  wgmma_fence();
  wgmma_i8_n144<SD>(acc, desc_sw128(a), desc_sw128(b));
#pragma unroll
  for (int i = 1; i < 4; i++)
    wgmma_i8_n144<1>(acc, desc_sw128(a + 32 * i), desc_sw128(b + 32 * i));
  wgmma_commit();
}
#endif
struct MixedQkv144P {
  CUtensorMap x, w, v, g, tmOut64;
  half* out;
  uint8_t* vt;
  int tiles, tokens;
  float scale;
};
template <bool VT>
__global__ void __launch_bounds__(512, 1) mixedQkv144K(const __grid_constant__ MixedQkv144P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int ST = 4, A = 144 * 128, B = 192 * 128, M = 144;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t *x = sm, *w = x + ST * A;
  uint8_t* y = w + ST * B;
  uint64_t *full = reinterpret_cast<uint64_t*>(y + M * 384), *empty = full + ST;
  const int tid = threadIdx.x, wg = tid / 128, warp = tid / 32 % 4, lane = tid % 32;
  const int bid = blockIdx.x, stride = gridDim.x;
  if (tid == 384) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 12);
    }
    fence_barrier_init();
  }
  __syncthreads();
  // The weight panel is immutable. Overlap its read with normalization.
  if (tid == 384) {
    mbar_expect(full, A + B);
    tma_load_2d(w, &p.w, full, 0, (bid % 8) * 192);
  }
  diffpdl::depend();
  const int numQ = (p.tiles + stride - 1 - bid) / stride;
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (tid != 384)
      return;
    int u = 0;
#pragma unroll
    for (int kind = 0; kind < 2; ++kind) {
      for (int b = kind ? stride - 1 - bid : bid; b < p.tiles; b += stride) {
        const int tile = b, m = tile / 8, n = tile % 8;
#pragma unroll 1
        for (int ch = 0; ch < (kind ? 6 : 12); ++ch, ++u) {
          const int s = u % ST;
          if (u >= ST)
            mbar_wait(empty + s, (u / ST - 1) & 1);
          if (u) {
            mbar_expect(full + s, A + B);
            tma_load_2d(w + s * B, kind ? &p.g : &p.w, full + s, ch * (kind ? 128 : 64), n * 192);
          }
          tma_load_2d(x + s * A, kind ? &p.v : &p.x, full + s, ch * (kind ? 128 : 64), m * 144);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
  const uint32_t ax = smem_u32(x), aw = smem_u32(w + wg * 8192);
#pragma unroll
  for (int kind = 0; kind < 2; ++kind) {
    for (int b = kind ? stride - 1 - bid : bid, i = 0; b < p.tiles; b += stride, ++i) {
      const int tile = b;
      float acc[72];
      // A Q/K tile consumes twelve panels. A V/gate tile consumes
      // six and can start at either slot zero or slot two.
      const int offset = kind ? numQ * 12 + i * 6 : i * 12;
      const int first = offset % ST;
      mbar_wait(full + first, (offset / ST) & 1);
      if (kind)
        stepVG144<0>(acc, aw + first * B, ax + first * A);
      else
        stepF16<144, 0>(acc, aw + first * B, ax + first * A);
#pragma unroll
      for (int ch = 1; ch < (kind ? 6 : 12); ++ch) {
        const int s = (offset + ch) % ST;
        mbar_wait(full + s, ((offset + ch) / ST) & 1);
        if (kind)
          stepVG144<1>(acc, aw + s * B, ax + s * A);
        else
          stepF16<144, 1>(acc, aw + s * B, ax + s * A);
        wgmma_wait<1>();
        if (!lane)
          qkvRelease(empty + (offset + ch - 1) % ST);
      }
      wgmma_wait<0>();
      if (!lane)
        qkvRelease(empty + (offset + (kind ? 5 : 11)) % ST);
      const int n0 = kind * 1536 + tile % 8 * 192, m0 = tile / 8 * 144;
      if constexpr (VT) {
        if (kind && tile % 8 < 4) {
          const int c = tile % 8 * 192 + wg * 64 + warp * 16;
          const int head = c / 48, d = (c % 48) / 8;
          const int n = p.tokens, nt = (n + 63) / 64;
          const float sc = p.scale / 16.f;
          auto pack = [=](float lo, float hi) {
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e) : "f"(hi * sc), "f"(lo * sc));
            return e;
          };
          // One 144-row CTA can straddle two samples. Each accumulator
          // group owns eight rows, aligned to half of a 16-key segment.
          const int first = m0 / n;
          const int start = m0 - first * n;
#pragma unroll
          for (int j = 0; j < 18; ++j) {
            if (m0 + 8 * j < 5 * n) {
              const int next = start + 8 * j >= n;
              const int t = start + 8 * j - next * n;
              uint8_t* ptr = p.vt + (((first + next) * 16 + head) * nt + t / 64) * 3072 +
                             d * 512 + (t / 16 % 4) * 128 + lane * 4 + (t / 8 % 2) * 2;
              const float* a = acc + 4 * j;
              *reinterpret_cast<uint16_t*>(ptr) = pack(a[0], a[1]);
              *reinterpret_cast<uint16_t*>(ptr + 512) = pack(a[2], a[3]);
            }
          }
          continue;
        }
      }
      if (kind) {
#pragma unroll
        for (int i = 0; i < 72; ++i)
          acc[i] *= p.scale;
      }
      // Each warpgroup writes 64 columns. Wait for the previous store
      // only when its shared buffer is about to be reused.
      if (warp == 0 && lane == 0)
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      auto base = y + wg * M * 128;
      const int mtx = lane >> 3;
      const uint32_t gran = 2 * warp + (mtx & 1);
#pragma unroll
      for (int j = 0; j < M / 16; ++j) {
        const int row = j * 16 + 8 * (mtx >> 1) + (lane & 7);
        const float* v = acc + 8 * j;
        stsm_x4_t(smem_u32(base) + 128 * row + ((gran ^ (row & 7)) << 4), pack_h2(v[0], v[1]), pack_h2(v[2], v[3]),
                  pack_h2(v[4], v[5]), pack_h2(v[6], v[7]));
      }
      asm volatile("fence.proxy.async.shared::cta; bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      if (warp == 0 && lane == 0) {
        tma_store_2d(&p.tmOut64, base, n0 + wg * 64, m0);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
  }
  if (!warp && !lane)
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}
template <bool VT = false>
inline void launchMixedQkv144(const half* x, const half* w, const uint8_t* v, const uint8_t* g, half* out, int rows,
                              float scale, uint8_t* vt = nullptr, int tokens = 0) {
  constexpr int smem = 4 * 336 * 128 + 144 * 384 + 128;
  auto k = mixedQkv144K<VT>;
  static LF_TLS bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    init = true;
  }
  MixedQkv144P p{};
  p.vt = vt; p.tokens = tokens;
  p.tiles = ((rows + 143) / 144) * 8;
  p.out = out;
  p.scale = scale;
  makeMap2D(&p.x, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, 768, rows, 1536, 64, 144);
  makeMap2D(&p.w, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, 768, 1536, 1536, 64, 192);
  makeMap2D(&p.v, CU_TENSOR_MAP_DATA_TYPE_UINT8, v, 768, rows, 768, 128, 144);
  makeMap2D(&p.g, CU_TENSOR_MAP_DATA_TYPE_UINT8, g, 768, 1536, 768, 128, 192);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, 3072, rows, 6144, 64, 144);
  // This launcher requires at least fourteen row tiles.
  diffpdl::launch(diffpdl::Projection, k, dim3(112), 512, smem, p);
}

// OpenBind approximate QKVG. Scale each activation row and output channel
// independently, keeping the product in FP32 until the final store.
struct ScaledQkv144P {
  CUtensorMap x, w, tmOut64, tmQK;
  const float *xs, *ws;
  uint8_t* vt;
  int tiles, tokens;
  int rows;
  const float* qBias;
  float qscale;
};
template <bool VT, bool Wide = false, bool I8 = false, bool Rotate = false, bool QK8 = false>
__global__ void __launch_bounds__(512, 1) scaledQkv144K(const __grid_constant__ ScaledQkv144P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int ST = 4, A = 144 * 128, B = 192 * 128, M = 144;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t *x = sm, *w = x + ST * A;
  uint8_t* y = w + ST * B;
  uint64_t *full = reinterpret_cast<uint64_t*>(y + M * 384), *empty = full + ST;
  const int tid = threadIdx.x, wg = tid / 128, warp = tid / 32 % 4, lane = tid % 32;
  const int bid = blockIdx.x, stride = gridDim.x;
  // Sweep row tiles first to share the weight panel across CTAs.
  auto coords = [&](int b) {
    if constexpr (Rotate) return qkvWaveTile(b);
    return make_int2(b % (p.tiles / 16), b / (p.tiles / 16));
  };
  if constexpr (Wide) {
    if (tid == 384)
      asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1];" :: "l"(&p.x), "l"(&p.w));
  }
  if (tid == 384) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 12);
    }
    fence_barrier_init();
  }
  __syncthreads();
  // The weight panel is immutable. Overlap its read with normalization.
  if (tid == 384) {
    mbar_expect(full, A + B);
    tma_load_2d(w, &p.w, full, 0, coords(bid).y * 192);
  }
  diffpdl::depend();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;");
    if (tid != 384) return;
    int u = 0;
    for (int b = bid; b < p.tiles; b += stride) {
      const auto mn = coords(b);
#pragma unroll
      for (int ch = 0; ch < 6; ++ch, ++u) {
        const int s = u % ST;
        if (u >= ST) mbar_wait(empty + s, (u / ST - 1) & 1);
        if (u) {
          mbar_expect(full + s, A + B);
          tma_load_2d(w + s * B, &p.w, full + s, ch * 128, mn.y * 192);
        }
        tma_load_2d(x + s * A, &p.x, full + s, ch * 128, mn.x * 144);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
  const uint32_t ax = smem_u32(x), aw = smem_u32(w + wg * 8192);
  for (int b = bid, offset = 0; b < p.tiles; b += stride, offset += 6) {
    const auto mn = coords(b);
    const int m0 = mn.x * 144, n0 = mn.y * 192;
    const int col = n0 + wg * 64 + warp * 16 + (lane >> 2);
    float2 rs[18];
    float w0, w1, bias0 = 0.f, bias1 = 0.f;
    auto readScale = [&]() {
      w0 = p.ws[col];
      w1 = p.ws[col + 8];
      if (QK8 && col < 768) {
        bias0 = p.qBias[col] * p.qscale;
        bias1 = p.qBias[col + 8] * p.qscale;
        w0 *= p.qscale;
        w1 *= p.qscale;
      }
#pragma unroll
      for (int j = 0; j < 18; ++j) {
        int r = m0 + (lane & 3) * 2 + 8 * j;
        rs[j] = r < p.rows ? *reinterpret_cast<const float2*>(p.xs + r) : make_float2(0,0);
      }
    };
    if constexpr (!Wide) readScale();
    std::conditional_t<I8, int, float> raw[72];
    const int first = offset % ST;
    mbar_wait(full + first, (offset / ST) & 1);
    if constexpr (I8) stepI144<0>(raw, aw + first * B, ax + first * A);
    else stepVG144<0>(raw, aw + first * B, ax + first * A);
    if constexpr (Wide) readScale();
#pragma unroll
    for (int ch = 1; ch < 6; ++ch) {
      const int s = (offset + ch) % ST;
      mbar_wait(full + s, ((offset + ch) / ST) & 1);
      if constexpr (I8) stepI144<1>(raw, aw + s * B, ax + s * A);
      else stepVG144<1>(raw, aw + s * B, ax + s * A);
      wgmma_wait<1>();
      if (!lane) qkvRelease(empty + (offset + ch - 1) % ST);
    }
    wgmma_wait<0>();
    if (!lane) qkvRelease(empty + (offset + 5) % ST);
    float acc[72];
#pragma unroll
    for (int j = 0; j < 18; ++j) {
      acc[4*j] = float(raw[4*j]) * (w0 * rs[j].x) + bias0;
      acc[4*j+1] = float(raw[4*j+1]) * (w0 * rs[j].y) + bias0;
      acc[4*j+2] = float(raw[4*j+2]) * (w1 * rs[j].x) + bias1;
      acc[4*j+3] = float(raw[4*j+3]) * (w1 * rs[j].y) + bias1;
    }

      if constexpr (VT) {
        if (mn.y >= 8 && mn.y < 12) {
          const int c = (mn.y - 8) * 192 + wg * 64 + warp * 16;
          const int head = c / 48, d = (c % 48) / 8;
          const int n = p.tokens, nt = (n + 63) / 64;
          const float sc = 1.f / 16.f;
          auto pack = [=](float lo, float hi) {
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e) : "f"(hi * sc), "f"(lo * sc));
            return e;
          };
          // One 144-row CTA can straddle two samples. Each accumulator
          // group owns eight rows, aligned to half of a 16-key segment.
          const int first = m0 / n;
          const int start = m0 - first * n;
          auto address = [&](int j) {
            const int next = start + 8 * j >= n;
            const int t = start + 8 * j - next * n;
            return p.vt + (((first + next) * 16 + head) * nt + t / 64) * 3072 +
                   d * 512 + (t / 16 % 4) * 128 + lane * 4 + (t / 8 % 2) * 2;
          };
          auto single = [&](int j) {
            if (m0 + 8 * j >= 5 * n) return;
            uint8_t* ptr = address(j);
            const float* a = acc + 4 * j;
            *reinterpret_cast<uint16_t*>(ptr) = pack(a[0], a[1]);
            *reinterpret_cast<uint16_t*>(ptr + 512) = pack(a[2], a[3]);
          };
          // NEON X134 pairs adjacent eight-row groups in each 16-key
          // segment. Align once per interior tile. When a sample starts
          // eight rows off the boundary, peel the first and last groups.
          auto pair = [&](int j) {
            uint8_t* ptr = address(j);
            const float* a = acc + 4 * j;
            *reinterpret_cast<uint32_t*>(ptr) = pack(a[0], a[1]) | (uint32_t(pack(a[4], a[5])) << 16);
            *reinterpret_cast<uint32_t*>(ptr + 512) = pack(a[2], a[3]) | (uint32_t(pack(a[6], a[7])) << 16);
          };
          if (Wide && n % 16 == 0) {
            // With aligned samples even the final pair fits. The CTA may
            // span two samples, but a 16-key segment never does.
#pragma unroll
            for (int j = 0; j < 18; j += 2)
              if (m0 + 8 * j < 5 * n) pair(j);
          } else if (Wide && start + M <= n) {
            if (start & 8) {
              single(0);
#pragma unroll
              for (int j = 1; j < 17; j += 2) pair(j);
              single(17);
            } else {
#pragma unroll
              for (int j = 0; j < 18; j += 2) pair(j);
            }
          } else {
            // A tile crossing samples may also cross the padded tail.
#pragma unroll
            for (int j = 0; j < 18; ++j) single(j);
          }
          continue;
        }
      }
      // Each warpgroup writes 64 columns. Wait for the previous store
      // only when its shared buffer is about to be reused.
      if (warp == 0 && lane == 0)
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      if constexpr (QK8) {
        // Three warpgroups jointly write four 48-channel heads. Wait for
        // both previous TMA stores before reusing either shared slab.
        asm volatile("bar.sync 4, 384;" ::: "memory");
        if (n0 < 1536) {
          const int group = lane >> 2;
          const int head = (4 * wg + warp) / 3, part = (4 * wg + warp) % 3;
          const int row = 2 * (lane & 3) + (group & 1);
          const int sub = ((head & 1) * 4 + part) ^ row;
          uint8_t* slab = y + (head >> 1) * M * 128;
          const int word = (group & 4) + 4 * (group & 2);
          // Transpose the four packed bytes per lane into row order.
#pragma unroll
          for (int j = 0; j < 18; ++j) {
            const float* t = acc + 4 * j;
            uint32_t v = uint32_t(__nv_fp8x2_e4m3(make_float2(t[0], t[1])).__x) |
                        (uint32_t(__nv_fp8x2_e4m3(make_float2(t[2], t[3])).__x) << 16);
            uint32_t r = __shfl_xor_sync(~0u, v, 4);
            uint32_t u = (group & 1) ? __byte_perm(r, v, 0x7351) : __byte_perm(v, r, 0x6240);
            r = __shfl_xor_sync(~0u, u, 8);
            uint32_t val = (group & 2) ? __byte_perm(r, u, 0x7632) : __byte_perm(u, r, 0x5410);
            *reinterpret_cast<uint32_t*>(slab + (8 * j + row) * 128 + 16 * sub + word) = val;
          }
          // The second K32 instruction reads all sixteen padding bytes.
          if (part == 2) {
            for (int r = lane; r < M; r += 32)
              *reinterpret_cast<uint4*>(slab + r * 128 + 16 * (((head & 1) * 4 + 3) ^ (r & 7))) = make_uint4(0,0,0,0);
          }
          asm volatile("fence.proxy.async.shared::cta; bar.sync 4, 384;" ::: "memory");
          if (wg < 2 && !warp && !lane) {
            tma_store_2d(&p.tmQK, y + wg * M * 128, mn.y * 256 + wg * 128, m0);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          }
          continue;
        }
      }
      auto base = y + wg * M * 128;
      const int mtx = lane >> 3;
      const uint32_t gran = 2 * warp + (mtx & 1);
#pragma unroll
      for (int j = 0; j < M / 16; ++j) {
        const int row = j * 16 + 8 * (mtx >> 1) + (lane & 7);
        const float* v = acc + 8 * j;
        stsm_x4_t(smem_u32(base) + 128 * row + ((gran ^ (row & 7)) << 4), pack_h2(v[0], v[1]), pack_h2(v[2], v[3]),
                  pack_h2(v[4], v[5]), pack_h2(v[6], v[7]));
      }
      asm volatile("fence.proxy.async.shared::cta; bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
      if (warp == 0 && lane == 0) {
        tma_store_2d(&p.tmOut64, base, n0 + wg * 64, m0);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
  }
  if (!warp && !lane)
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}

template<bool VT = false, bool I8 = false>
inline void launchScaledQkv144(const uint8_t* v, const uint8_t* g, const float* xs, const float* ws,
                       half* out, int rows, uint8_t* vt = nullptr, int tokens = 0,
                       uint8_t* qk = nullptr, const float* qb = nullptr) {
  constexpr int smem = 4 * 336 * 128 + 144 * 384 + 128;
  static const bool wide = VT && !getenv("AF3_DISABLE_VT_WIDE");
  auto k = wide ? scaledQkv144K<VT, VT, I8> : scaledQkv144K<VT, false, I8>;
  bool rotate = false;
  if constexpr (VT && I8) {
    static const bool enabled = !getenv("AF3_DISABLE_QKV_ROTATE");
    const int rowTiles = (rows + 143) / 144;
    rotate = enabled && wide && rowTiles >= 21 && rowTiles % 7 == 0;
    if (rotate) k = scaledQkv144K<true, true, true, true>;
  }
  if constexpr (VT && I8) {
    if (qk) k = rotate ? scaledQkv144K<true, true, true, true, true>
                       : scaledQkv144K<true, true, true, false, true>;
  }
  static LF_TLS bool init[4] = {};
  bool& ready = init[rotate + 2 * (qk != nullptr)];
  if (!ready) {
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ready = true;
  }
  ScaledQkv144P p{};
  if (qk) {
    p.qBias = qb;
    p.qscale = 1.44269504f / sqrtf(48.f);
    makeMap2D(&p.tmQK, CU_TENSOR_MAP_DATA_TYPE_UINT8, qk, 2048, rows, 2048, 128, 144);
  }
  p.vt = vt; p.tokens = tokens; p.rows = rows;
  p.tiles = ((rows + 143) / 144) * 16;
  p.xs = xs; p.ws = ws;
  makeMap2D(&p.x, CU_TENSOR_MAP_DATA_TYPE_UINT8, v, 768, rows, 768, 128, 144);
  makeMap2D(&p.w, CU_TENSOR_MAP_DATA_TYPE_UINT8, g, 768, 3072, 768, 128, 192);
  makeMap2D(&p.tmOut64, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, 3072, rows, 6144, 64, 144);
  diffpdl::launch(diffpdl::Projection, k, dim3(112), 512, smem, p);
}

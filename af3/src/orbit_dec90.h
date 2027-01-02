// Fused final-decoder-block LayerNorm + 128->3 position update projection on Hopper (sm_90a).
// Opt-in compile-time switch (LF_ORBIT_DEC90=0 default).
#pragma once
#ifndef LF_ORBIT_DEC90
#define LF_ORBIT_DEC90 0
#endif
#if LF_ORBIT_DEC90 != 0 && LF_ORBIT_DEC90 != 1
#error "LF_ORBIT_DEC90 must be 0 or 1"
#endif

#if LF_ORBIT_DEC90
namespace affn90 {

struct OrbitDecSpec {
  float* upd = nullptr;
  const float* mask = nullptr;
  const float* scale = nullptr;
  const float* offset = nullptr;
  const float* wp = nullptr;
  int stride = 0;
  bool launched = false;
};

#if !defined(LF_ATOM90_TU)
inline LF_TLS OrbitDecSpec orbitDec{};
#endif

// Each final-decoder warp already holds four consecutive channels per lane (lane*4 .. lane*4+3).
// Keep eulerMaskLnStepK's exact per-lane reduction order and load the 128-channel coefficients
// once per warp before the epilogue row loop.
template <int STRIDE, class Params>
struct OrbitProjection {
  static_assert(STRIDE == 0 || STRIDE == 4, "bad decoder update stride");
  float sc[4], of[4], wp0[4], wp1[4], wp2[4];

  __device__ __forceinline__ void load(const Params& p, int lane) {
    if constexpr (STRIDE != 0) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = lane * 4 + j;
        sc[j] = __ldg(p.orbitScale + ch);
        of[j] = p.orbitOffset ? __ldg(p.orbitOffset + ch) : 0.f;
        wp0[j] = __ldg(p.orbitWp + ch * 3);
        wp1[j] = __ldg(p.orbitWp + ch * 3 + 1);
        wp2[j] = __ldg(p.orbitWp + ch * 3 + 2);
      }
    }
  }

  __device__ __forceinline__ void write(const Params& p, int lane, int row, int qi, float4 xv) const {
    const float qm = __ldg(p.orbitMask + qi);
    xv.x *= qm; xv.y *= qm; xv.z *= qm; xv.w *= qm;
    float s = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / 128.f);
    const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
    float v = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
    const float l0 = fmaf(d0 * inv, sc[0], of[0]);
    const float l1 = fmaf(d1 * inv, sc[1], of[1]);
    const float l2 = fmaf(d2 * inv, sc[2], of[2]);
    const float l3 = fmaf(d3 * inv, sc[3], of[3]);
    float u0 = fmaf(l0, wp0[0], fmaf(l1, wp0[1], fmaf(l2, wp0[2], l3 * wp0[3])));
    float u1 = fmaf(l0, wp1[0], fmaf(l1, wp1[1], fmaf(l2, wp1[2], l3 * wp1[3])));
    float u2 = fmaf(l0, wp2[0], fmaf(l1, wp2[1], fmaf(l2, wp2[2], l3 * wp2[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      u0 += __shfl_xor_sync(0xffffffffu, u0, o);
      u1 += __shfl_xor_sync(0xffffffffu, u1, o);
      u2 += __shfl_xor_sync(0xffffffffu, u2, o);
    }
    if (lane == 0) {
      reinterpret_cast<float4*>(p.orbitUpd)[row] = make_float4(u0, u1, u2, 0.f);
    }
  }
};

}  // namespace affn90
#endif

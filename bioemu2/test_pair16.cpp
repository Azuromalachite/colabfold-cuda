// Standalone C++17 host policy & numerical mirror unit test for BioEmu-2 BF16 pair trunk (LF_BE2_PAIR16).
// Compiles cleanly in all 3 switch states without CUDA headers:
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror bioemu2/test_pair16.cpp -o /tmp/test_pair16_off
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_PAIR16=1 bioemu2/test_pair16.cpp -o /tmp/test_pair16_on
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_BE2_PAIR16=1 -DLF_BE2_PAIR16_ENV=1 bioemu2/test_pair16.cpp -o /tmp/test_pair16_env
#undef NDEBUG
#include "src/pair16_policy.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#ifndef LF_BE2_PAIR16
#define LF_BE2_PAIR16 0
#endif
#if LF_BE2_PAIR16 != 0 && LF_BE2_PAIR16 != 1
#error "LF_BE2_PAIR16 must be 0 or 1"
#endif

#ifndef LF_BE2_PAIR16_ENV
#define LF_BE2_PAIR16_ENV 0
#endif
#if LF_BE2_PAIR16_ENV != 0 && LF_BE2_PAIR16_ENV != 1
#error "LF_BE2_PAIR16_ENV must be 0 or 1"
#endif

namespace {

using namespace be2_pair16;

// Exact IEEE-754 float32 -> BF16 round-to-nearest-even (matching __float2bfloat16_rn).
uint16_t f32ToBf16Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t exp = u & 0x7f800000u;
  const uint32_t frac = u & 0x007fffffu;
  if (exp == 0x7f800000u) {
    if (frac != 0u) return (uint16_t)((u >> 16) | 0x0040u);  // quiet NaN
    return (uint16_t)(u >> 16);                              // +/-Inf
  }
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t roundingBias = 0x7fffu + lsb;
  u += roundingBias;
  return (uint16_t)(u >> 16);
}

float bf16BitsToF32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// IEEE-754 float32 -> FP16 round-to-nearest-even (matching __float2half_rn for normal/subnormal/zero/inf/nan).
float roundFp16(float f) {
  if (!std::isfinite(f)) return f;
  if (f == 0.f) return f;
  const float sign = std::signbit(f) ? -1.f : 1.f;
  const float af = std::fabs(f);
  if (af > 65504.f) return sign * std::numeric_limits<float>::infinity();
  if (af < std::ldexp(1.f, -24)) {
    const float q = std::nearbyint(af * std::ldexp(1.f, 24));
    return sign * std::ldexp(q, -24);
  }
  int exp = 0;
  (void)std::frexp(af, &exp);  // af = m * 2^exp, m in [0.5, 1)
  const int p = exp - 1;                 // leading bit exponent
  if (p < -14) {
    const float q = std::nearbyint(af * std::ldexp(1.f, 24));
    return sign * std::ldexp(q, -24);
  }
  const float scale = std::ldexp(1.f, 10 - p);
  const float q = std::nearbyint(af * scale);
  return sign * (q / scale);
}

double relRms(const std::vector<float>& got, const std::vector<float>& ref) {
  assert(got.size() == ref.size());
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = (double)got[i] - (double)ref[i];
    num += d * d;
    den += (double)ref[i] * (double)ref[i];
  }
  if (den == 0.0) return std::sqrt(num);
  return std::sqrt(num / den);
}

TrunkConfig hopperCfg(int T) {
  TrunkConfig c{};
  c.fast = true;
  c.T = T;
  c.C = 256;
  c.ccMajor = 9;
  c.ccMinor = 0;
  c.sms = 132;
  c.fused256Fits = true;
  c.fused256Big = true;
  c.bf16Mma = true;
  c.m8Runnable = false;
  c.hopper = true;
  c.fp8TriHopper = false;
  c.fp8Tensor = false;
  c.hasOutIn16 = true;
  c.outIn16MinT = OUTIN16_MIN_T;
  c.fitsWhole = true;
  c.envEnabled = true;
  return c;
}

TrunkConfig ampereCfg(int T) {
  TrunkConfig c = hopperCfg(T);
  c.ccMajor = 8;
  c.ccMinor = 0;
  c.sms = 108;
  c.hopper = false;
  return c;
}

void testEligibilityAndDispatch() {
  // --f32 ALWAYS disabled regardless of GPU or T.
  for (int T : {68, 80, 256, 350, 600, 900, 1400}) {
    TrunkConfig h = hopperCfg(T);
    h.fast = false;
    assert(!usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::Disabled);
    TrunkConfig a = ampereCfg(T);
    a.fast = false;
    assert(!usePair16(a));
    assert(selectBlockPath(a) == PairBlockPath::Disabled);
  }

  // Below MIN_T (80): T=20 (rna-dna), 68 (6mrr), 74 (smiles), 79 stay on FP32 path.
  for (int T : {0, 1, 20, 68, 74, 79}) {
    assert(!usePair16(hopperCfg(T)));
    assert(selectBlockPath(hopperCfg(T)) == PairBlockPath::Disabled);
    assert(!usePair16(ampereCfg(T)));
    assert(selectBlockPath(ampereCfg(T)) == PairBlockPath::Disabled);
  }

  // Wrong channel width, pre-Ampere (Volta/Turing), m8Runnable, insufficient SMEM, env disabled.
  {
    TrunkConfig c = hopperCfg(600);
    c.C = 128;
    assert(!usePair16(c));
    c = hopperCfg(600);
    c.bf16Mma = false;
    c.ccMajor = 7;
    c.ccMinor = 5;
    c.hopper = false;
    assert(!usePair16(c));
    c = hopperCfg(600);
    c.m8Runnable = true;
    assert(!usePair16(c));
    c = hopperCfg(600);
    c.fused256Fits = false;
    assert(!usePair16(c));
    c = hopperCfg(600);
    c.fused256Big = false;
    assert(!usePair16(c));
    c = hopperCfg(600);
    c.envEnabled = false;
    assert(!usePair16(c));
  }

  // Hopper sm_90a default 16-bit dispatch across sizes.
  for (int T : {80, 83, 156, 199, 256, 349}) {
    TrunkConfig h = hopperCfg(T);
    assert(usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::Standard16);
  }
  for (int T : {350, 400, 600, 900, 1001, 1400}) {
    TrunkConfig h = hopperCfg(T);
    assert(usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::HopperBlocks16);
    assert(!needsTransition2F32(h.hopper));
  }
  // Hopper with < 114 SMs or without OutIn16 falls back to Standard16 (triOutGated + triOutTrans16).
  {
    TrunkConfig h = hopperCfg(600);
    h.sms = 113;
    assert(selectBlockPath(h) == PairBlockPath::Standard16);
    h = hopperCfg(600);
    h.hasOutIn16 = false;
    assert(selectBlockPath(h) == PairBlockPath::Standard16);
  }

  // Hopper sm_90a --fp8 dispatch: NEVER uses uncalibrated ESMFold2-Fast E4M3 scales (blocks8/tri8).
  // For T >= OUTIN16_MIN_T (350), fold admission commits z16; at block time, fitsWhole=true runs
  // HopperBlocks16 and a late memory refusal (fitsWhole=false) routes to BlockedFused16 + allowF8=false
  // (never Disabled -> Standard16 or triOutGated E4M3). For T < 350 or sms < 114 or !hasOutIn16,
  // fold admission stays disabled (untouched stock BF16).
  for (int T : {80, 83, 156, 199, 255, 256, 349}) {
    TrunkConfig h = hopperCfg(T);
    h.fp8TriHopper = true;
    assert(!usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::Disabled);
  }
  for (int T : {350, 600, 900, 1001, 1400}) {
    TrunkConfig h = hopperCfg(T);
    h.fp8TriHopper = true;
    assert(usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::HopperBlocks16);
    assert(resolveCommittedBlockPath(h) == PairBlockPath::HopperBlocks16);
    // Late block-time memory refusal after fold admission committed z16:
    h.fitsWhole = false;
    assert(usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::BlockedFused16);
    assert(resolveCommittedBlockPath(h) == PairBlockPath::BlockedFused16);
    h.fitsWhole = true;
    h.sms = 113;
    assert(!usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::Disabled);
    // Defensive check: if pairBlocksFast16 ever receives Disabled, resolveCommittedBlockPath routes to BlockedFused16.
    assert(resolveCommittedBlockPath(h) == PairBlockPath::BlockedFused16);
    h.sms = 132;
    h.hasOutIn16 = false;
    assert(!usePair16(h));
    assert(selectBlockPath(h) == PairBlockPath::Disabled);
    assert(resolveCommittedBlockPath(h) == PairBlockPath::BlockedFused16);
  }

  // Ampere sm_80, Ada sm_89, Blackwell sm_120: Standard16 and needsTransition2F32 == true.
  for (int T : {80, 83, 199, 256, 600, 900, 1001, 1400}) {
    TrunkConfig a = ampereCfg(T);
    assert(usePair16(a));
    assert(selectBlockPath(a) == PairBlockPath::Standard16);
    assert(needsTransition2F32(a.hopper));
    // Ada / Blackwell default (--no-fp8, fp8Tensor=false) uses Standard16;
    // explicit --fp8 (fp8Tensor=true) stays disabled (untouched stock BF16) to avoid uncalibrated E4M3/MXFP8 paths.
    TrunkConfig ada = ampereCfg(T);
    ada.ccMajor = 8;
    ada.ccMinor = 9;
    ada.fp8Tensor = false;
    assert(usePair16(ada));
    assert(selectBlockPath(ada) == PairBlockPath::Standard16);
    assert(needsTransition2F32(ada.hopper));
    ada.fp8Tensor = true;
    assert(!usePair16(ada));
    assert(selectBlockPath(ada) == PairBlockPath::Disabled);
    TrunkConfig blk = ampereCfg(T);
    blk.ccMajor = 12;
    blk.ccMinor = 0;
    blk.fp8Tensor = true;
    assert(!usePair16(blk));
    assert(selectBlockPath(blk) == PairBlockPath::Disabled);
  }

  // Hopper float-view generalization: non-native widths (512, 2048) still materialize f/.../transition2
  // on Hopper because tri90::useTrans declines them and the BF16 fallback calls Wbf() via W.
  assert(!needsTransition2F32(true, 1024, 1024));
  assert(needsTransition2F32(true, 512, 1024));
  assert(needsTransition2F32(true, 2048, 1024));
  assert(needsTransition2F32(false, 1024, 1024));
  assert(needsTransition2F32(false, 512, 1024));

  // OOM protection: !fitsWhole routes to BlockedFused16 on both Hopper and Ampere.
  {
    TrunkConfig h = hopperCfg(1400);
    h.fitsWhole = false;
    assert(selectBlockPath(h) == PairBlockPath::BlockedFused16);
    TrunkConfig a = ampereCfg(1400);
    a.fitsWhole = false;
    assert(selectBlockPath(a) == PairBlockPath::BlockedFused16);
  }

  // Transition fusion guard (I == 1024).
  assert(canFuseTransition(1024));
  assert(!canFuseTransition(512));
  assert(!canFuseTransition(2048));
  assert(std::strcmp(pathName(PairBlockPath::HopperBlocks16), "hopper_blocks16") == 0);
}

void testPaddingAndBudgets() {
  struct Case { int T, p8, p16, p64; bool flatSelf; };
  const Case cases[] = {
    {68,   72,   80,   128, false},
    {80,   80,   80,   128, true},
    {83,   88,   96,   128, false},
    {156,  160,  160,  192, false},
    {199,  200,  208,  256, false},
    {256,  256,  256,  256, true},
    {350,  352,  352,  384, false},
    {600,  600,  608,  640, true},
    {900,  904,  912,  960, false},
    {1001, 1008, 1008, 1024, false},
    {1400, 1400, 1408, 1408, true},
  };
  for (const auto& c : cases) {
    assert(pad8(c.T) == c.p8);
    assert(pad16(c.T) == c.p16);
    assert(pad64(c.T) == c.p64);
    assert((c.p8 % 8) == 0 && c.p8 >= c.T && c.p8 - c.T < 8);
    assert((c.p16 % 16) == 0 && c.p16 >= c.T && c.p16 - c.T < 16);
    assert((c.p64 % 64) == 0 && c.p64 >= c.T && c.p64 - c.T < 64);
    assert(isFlatOutIn16(c.T, c.T) == c.flatSelf);
    if (c.p64 != c.T) assert(!isFlatOutIn16(c.T, c.p64));
    // Hopper BF16 (3 planes, no t2) is strictly smaller than Ampere BF16 (5 planes, with t2) for large T.
    const size_t hopB = wholeScratchBytes(c.T, 256, true, false);
    const size_t ampB = wholeScratchBytes(c.T, 256, false, false);
    const size_t f8B  = wholeScratchBytes(c.T, 256, false, true);
    assert(hopB > 0 && ampB > 0 && f8B > 0);
    if (c.T >= 256) assert(hopB < ampB);
    assert(f8B < ampB);
  }
  // Recycle chunking caps at 128K rows (128 MB FP32 temp) while preserving full Pn coverage.
  assert(recycleChunkRows(68u * 68u) == 68u * 68u);
  assert(recycleChunkRows(256u * 256u) == 256u * 256u);
  assert(recycleChunkRows(600u * 600u) == RECYCLE_CHUNK_ROWS);
  assert(recycleChunkRows(1400u * 1400u) == RECYCLE_CHUNK_ROWS);
}

void testBf16SpecialValuesAndRoundTrip() {
  // Exact tie-to-even verification for BF16 rounding.
  // 1.0f = 0x3f800000; 1 ULP in BF16 = 0x00010000; halfway = 0x00008000.
  {
    uint32_t tieEvenDown = 0x3f808000u;  // LSB=0 -> rounds to 0x3f80
    uint32_t tieEvenUp   = 0x3f818000u;  // LSB=1 -> rounds to 0x3f82
    float fDown = 0.f, fUp = 0.f;
    std::memcpy(&fDown, &tieEvenDown, 4);
    std::memcpy(&fUp, &tieEvenUp, 4);
    assert(f32ToBf16Bits(fDown) == 0x3f80u);
    assert(f32ToBf16Bits(fUp) == 0x3f82u);
  }
  // Special values: +0, -0, +Inf, -Inf, NaN.
  assert(f32ToBf16Bits(0.f) == 0x0000u);
  assert(f32ToBf16Bits(-0.f) == 0x8000u);
  assert(f32ToBf16Bits(std::numeric_limits<float>::infinity()) == 0x7f80u);
  assert(f32ToBf16Bits(-std::numeric_limits<float>::infinity()) == 0xff80u);
  assert(std::isnan(bf16BitsToF32(f32ToBf16Bits(std::numeric_limits<float>::quiet_NaN()))));
}

void testBridgeNumericalParity() {
  constexpr int C = 256;
  constexpr int H = 8;
  constexpr int rows = 37;  // non-power-of-two, non-multiple-of-8
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 1.f);

  std::vector<float> zRef(rows * C), zInit(rows * C), recOut(rows * C);
  std::vector<float> lnScale(C), lnBias(C), projW(H * C), opmAdd(rows * C), opmBias(C);
  for (auto& v : zRef) v = nd(rng);
  for (auto& v : zInit) v = nd(rng);
  for (auto& v : recOut) v = 0.3f * nd(rng);
  for (auto& v : lnScale) v = 1.f + 0.1f * nd(rng);
  for (auto& v : lnBias) v = 0.1f * nd(rng);
  for (auto& v : projW) v = 0.1f * nd(rng);
  for (auto& v : opmAdd) v = 0.25f * nd(rng);
  for (auto& v : opmBias) v = 0.05f * nd(rng);

  // 1. Pass-0 all-zero z: lnBf16ToHalf must match FP32 lnTo<half> BIT-EXACTLY.
  {
    std::vector<uint16_t> z0(rows * C, 0u);
    for (int r = 0; r < rows; ++r) {
      float s16 = 0.f;
      for (int c = 0; c < C; ++c) s16 += bf16BitsToF32(z0[r * C + c]);
      const float mean = s16 / (float)C;
      const float inv = 1.f / std::sqrt(1e-5f);
      for (int c = 0; c < C; ++c) {
        const float yBf = roundFp16((bf16BitsToF32(z0[r * C + c]) - mean) * inv * lnScale[c] + lnBias[c]);
        const float yFp = roundFp16((0.f - 0.f) * inv * lnScale[c] + lnBias[c]);
        assert(yBf == yFp);
      }
    }
  }

  // 2. addToBf16 (z_recycle with zInit != nullptr) vs FP32 reference.
  std::vector<uint16_t> z16(rows * C);
  std::vector<float> zRecRef(rows * C), zRecGot(rows * C);
  for (int i = 0; i < rows * C; ++i) {
    zRecRef[i] = zInit[i] + recOut[i];
    z16[i] = f32ToBf16Bits(zInit[i] + recOut[i]);
    zRecGot[i] = bf16BitsToF32(z16[i]);
  }
  const double errRec = relRms(zRecGot, zRecRef);
  assert(errRec < 3.5e-3);

  // 3. lnBf16ToHalf vs FP32 lnTo<half>.
  std::vector<float> lnRef(rows * C), lnGot(rows * C);
  for (int r = 0; r < rows; ++r) {
    float sr = 0.f, sg = 0.f;
    for (int c = 0; c < C; ++c) {
      sr += zRecRef[r * C + c];
      sg += bf16BitsToF32(z16[r * C + c]);
    }
    const float mr = sr / C, mg = sg / C;
    float vr = 0.f, vg = 0.f;
    for (int c = 0; c < C; ++c) {
      const float dr = zRecRef[r * C + c] - mr;
      const float dg = bf16BitsToF32(z16[r * C + c]) - mg;
      vr += dr * dr;
      vg += dg * dg;
    }
    const float invr = 1.f / std::sqrt(vr / C + 1e-5f);
    const float invg = 1.f / std::sqrt(vg / C + 1e-5f);
    for (int c = 0; c < C; ++c) {
      lnRef[r * C + c] = roundFp16((zRecRef[r * C + c] - mr) * invr * lnScale[c] + lnBias[c]);
      lnGot[r * C + c] = roundFp16((bf16BitsToF32(z16[r * C + c]) - mg) * invg * lnScale[c] + lnBias[c]);
    }
  }
  const double errLn = relRms(lnGot, lnRef);
  assert(errLn < 3.5e-3);

  // 4. pwaNormProjBf16 vs FP32 pwaNormProjK.
  std::vector<float> pwaRef(rows * H, 0.f), pwaGot(rows * H, 0.f);
  for (int r = 0; r < rows; ++r) {
    float sr = 0.f, sg = 0.f;
    for (int c = 0; c < C; ++c) {
      sr += zRecRef[r * C + c];
      sg += bf16BitsToF32(z16[r * C + c]);
    }
    const float mr = sr / C, mg = sg / C;
    float vr = 0.f, vg = 0.f;
    for (int c = 0; c < C; ++c) {
      const float dr = zRecRef[r * C + c] - mr;
      const float dg = bf16BitsToF32(z16[r * C + c]) - mg;
      vr += dr * dr;
      vg += dg * dg;
    }
    const float invr = 1.f / std::sqrt(vr / C + 1e-5f);
    const float invg = 1.f / std::sqrt(vg / C + 1e-5f);
    for (int h = 0; h < H; ++h) {
      float dr = 0.f, dg = 0.f;
      for (int c = 0; c < C; ++c) {
        const float xr = (zRecRef[r * C + c] - mr) * invr * lnScale[c] + lnBias[c];
        const float xg = (bf16BitsToF32(z16[r * C + c]) - mg) * invg * lnScale[c] + lnBias[c];
        dr += xr * projW[h * C + c];
        dg += xg * projW[h * C + c];
      }
      pwaRef[r * H + h] = dr;
      pwaGot[r * H + h] = dg;
    }
  }
  const double errPwa = relRms(pwaGot, pwaRef);
  assert(errPwa < 4.5e-3);

  // 5. addBiasIntoBf16 (single-rounding OPM update) vs FP32 reference and vs naive 2-rounding.
  std::vector<float> opmRef(rows * C), opmSingleGot(rows * C), opmDoubleGot(rows * C);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < C; ++c) {
      const int idx = r * C + c;
      opmRef[idx] = zRecRef[idx] + opmAdd[idx] + opmBias[c];
      // Single fused FP32 add + single RN round to BF16 (our addBiasIntoBf16K kernel).
      const uint16_t s16 = f32ToBf16Bits(bf16BitsToF32(z16[idx]) + opmAdd[idx] + opmBias[c]);
      opmSingleGot[idx] = bf16BitsToF32(s16);
      // Naive 2-step BF16 update (GEMM beta=1 -> BF16, then bias add -> BF16).
      const uint16_t tmp16 = f32ToBf16Bits(bf16BitsToF32(z16[idx]) + opmAdd[idx]);
      const uint16_t d16 = f32ToBf16Bits(bf16BitsToF32(tmp16) + opmBias[c]);
      opmDoubleGot[idx] = bf16BitsToF32(d16);
    }
  }
  const double errOpmSingle = relRms(opmSingleGot, opmRef);
  const double errOpmDouble = relRms(opmDoubleGot, opmRef);
  assert(errOpmSingle < 3.5e-3);
  assert(errOpmSingle <= errOpmDouble + 1e-4);

  // 6. Multi-pass 4-recycle synthetic trunk parity check (zInit + recycle + 4x OPM + 48x residual).
  // Use independent per-layer residuals (matching real distinct layer weights, not repeated biased sub-ULP steps).
  std::vector<float> zPassRef(rows * C, 0.f);
  std::vector<uint16_t> zPass16(rows * C, 0u);
  for (int pass = 0; pass < 4; ++pass) {
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < C; ++c) {
        const int idx = r * C + c;
        const float delta = 0.1f * zPassRef[idx];
        const float delta16 = 0.1f * bf16BitsToF32(zPass16[idx]);
        zPassRef[idx] = zInit[idx] + delta;
        zPass16[idx] = f32ToBf16Bits(zInit[idx] + delta16);
      }
    }
    for (int m = 0; m < 4; ++m) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < C; ++c) {
          const int idx = r * C + c;
          const float u = 0.1f * nd(rng);
          const float b = 0.02f * opmBias[c];
          zPassRef[idx] += u + b;
          zPass16[idx] = f32ToBf16Bits(bf16BitsToF32(zPass16[idx]) + u + b);
        }
      }
    }
    for (int b = 0; b < 48; ++b) {
      for (int i = 0; i < rows * C; ++i) {
        const float upd = 0.15f * nd(rng);
        zPassRef[i] += upd;
        zPass16[i] = f32ToBf16Bits(bf16BitsToF32(zPass16[i]) + upd);
      }
    }
  }
  std::vector<float> zFinalOut(rows * C);
  for (int i = 0; i < rows * C; ++i) zFinalOut[i] = bf16BitsToF32(zPass16[i]);
  // Theoretical BF16 random-walk RMS after 52 iid residual roundings is ~sqrt(52/2) * 2.25e-3 ~= 1.15e-2.
  const double err4Pass = relRms(zFinalOut, zPassRef);
  assert(err4Pass < 2.0e-2);
}

void testScopedValueRaiiAndUnwinding() {
  bool pair16 = false;
  bool z16Active = false;
  bool int8Held = false;

  // Normal scope exit restores all three guards (including INT8_HELD for Ampere --fp8).
  {
    ScopedValue<bool> gZ(z16Active, true);
    assert(z16Active);
    {
      ScopedValue<bool> gP(pair16, true);
      ScopedValue<bool> gI(int8Held, true);
      assert(pair16 && int8Held);
    }
    assert(!pair16 && !int8Held);
    assert(z16Active);
  }
  assert(!z16Active && !pair16 && !int8Held);

  // Exception unwinding (simulating JobFailure / OOM mid-trunk in --serve) restores all three guards cleanly.
  bool caught = false;
  try {
    ScopedValue<bool> gZ(z16Active, true);
    ScopedValue<bool> gP(pair16, true);
    ScopedValue<bool> gI(int8Held, true);
    assert(z16Active && pair16 && int8Held);
    throw std::runtime_error("simulated JobFailure mid-trunk");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  assert(caught);
  assert(!z16Active && !pair16 && !int8Held);

  // Nested guard when outer already true restores outer value (not blindly false).
  pair16 = true;
  int8Held = true;
  {
    ScopedValue<bool> gP(pair16, true);
    ScopedValue<bool> gI(int8Held, true);
    assert(pair16 && int8Held);
  }
  assert(pair16 && int8Held);
  pair16 = false;
  int8Held = false;
}

void testFailClosedEnvParsers() {
  assert(parseEnvToggle(nullptr) == EnvToggle::Unset);
  assert(parseEnvToggle("") == EnvToggle::Unset);
  assert(parseEnvToggle("0") == EnvToggle::Disabled);
  assert(parseEnvToggle("1") == EnvToggle::Enabled);

  assert(envToggleActive(nullptr));
  assert(envToggleActive(""));
  assert(envToggleActive("1"));
  assert(!envToggleActive("0"));

  // Fail closed on every invalid value.
  for (const char* bad : {"2", "-1", "true", "false", "yes", "no", " 1", "1 ", "01", "0x1", "on"}) {
    assert(parseEnvToggle(bad) == EnvToggle::Invalid);
    assert(!envToggleActive(bad));
    assert(!envTraceActive(bad));
  }

  assert(envTraceActive("1"));
  assert(!envTraceActive(nullptr));
  assert(!envTraceActive(""));
  assert(!envTraceActive("0"));

  // BE2_PAIR16_OUTIN16_MINL strict parser.
  bool ok = false;
  assert(parseEnvOutIn16MinT(nullptr, 350, ok) == 350 && ok);
  assert(parseEnvOutIn16MinT("", 350, ok) == 350 && ok);
  assert(parseEnvOutIn16MinT("64", 350, ok) == 64 && ok);
  assert(parseEnvOutIn16MinT("350", 350, ok) == 350 && ok);
  assert(parseEnvOutIn16MinT("65536", 350, ok) == 65536 && ok);

  for (const char* bad : {"0", "63", "65537", "-350", "+350", "350 ", " 350", "abc", "350a", "999999999999999999999"}) {
    ok = true;
    const int v = parseEnvOutIn16MinT(bad, 350, ok);
    assert(!ok && v == INT_MAX);
  }
}

}  // namespace

int main() {
  testEligibilityAndDispatch();
  testPaddingAndBudgets();
  testBf16SpecialValuesAndRoundTrip();
  testBridgeNumericalParity();
  testScopedValueRaiiAndUnwinding();
  testFailClosedEnvParsers();

  const char* mode =
#if !LF_BE2_PAIR16
      "default_off";
#elif LF_BE2_PAIR16_ENV
      "compile_on_env";
#else
      "compile_on_pure";
#endif
  std::printf("PASS: test_pair16 (LF_BE2_PAIR16=%d, ENV=%d, mode=%s)\n",
              LF_BE2_PAIR16, LF_BE2_PAIR16_ENV, mode);
  return 0;
}

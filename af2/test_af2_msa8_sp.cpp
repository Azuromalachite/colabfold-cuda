// Offline CPU-only regression test for af2/src/af2_msa8_sp.h (Hopper 8-bit Packed-KV AF2
// Main MSA Row Attention block-sparse SeerAttention).
//
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA8_SP=1 -DLF_AF2_MSA8_SP_ENV=1 af2/test_af2_msa8_sp.cpp -o /tmp/test_af2_msa8_sp_on && /tmp/test_af2_msa8_sp_on
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA8_SP=1 -DLF_AF2_MSA8_SP_ENV=0 af2/test_af2_msa8_sp.cpp -o /tmp/test_af2_msa8_sp_env0 && /tmp/test_af2_msa8_sp_env0
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA8_SP=0 af2/test_af2_msa8_sp.cpp -o /tmp/test_af2_msa8_sp_off && /tmp/test_af2_msa8_sp_off

#include "src/af2_msa8_sp.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

static constexpr const char* kMainMsa = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias";
static constexpr const char* kExtraMsa = "evoformer/extra_msa_stack/msa_row_attention_with_pair_bias";
static constexpr const char* kMainCol = "evoformer/evoformer_iteration/msa_column_attention";
static constexpr const char* kMainTri = "evoformer/evoformer_iteration/triangle_attention_starting_node";

static af2msa8sp::FoldPolicy validPolicy(int L = 1024, int rows = 512, int passes = 4) {
  af2msa8sp::FoldPolicy p{};
  p.cc = 90;
  p.hopperReady = true;
  p.L = L;
  p.rows = rows;
  p.fast = true;
  p.pair16 = true;
  p.msa16Bf16 = true;
  p.fp8Msa = true;
  p.rowPackReady = true;
  p.tight = false;
  p.warm = false;
  p.hasOracle = false;
  p.writeFrames = false;
  p.saveEmbeddings = false;
  p.dropout = false;
  p.tolerance = 0.0;
  p.passes = passes;
  p.pvHaccOff = false;
  p.pvHaccHold = false;
  p.sparseApprox2 = true;
  p.hasAsymId = true;
  return p;
}

// IEEE-like E4M3 (OCP FP8 E4M3FN) encode/decode for exact CPU packed-KV layout & scale checks.
static uint8_t floatToE4m3(float x) {
  if (!std::isfinite(x)) return 0x7fu;
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float ax = std::fabs(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax == 0.0f) return sign;
  int bestCode = 0;
  float bestErr = std::numeric_limits<float>::infinity();
  for (int code = 0; code <= 0x7e; ++code) {
    const int exp = (code >> 3) & 0xf;
    const int man = code & 0x7;
    const float val = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                                 : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    const float err = std::fabs(val - ax);
    if (err < bestErr) {
      bestErr = err;
      bestCode = code;
    }
  }
  return static_cast<uint8_t>(sign | static_cast<uint8_t>(bestCode));
}

static float e4m3ToFloat(uint8_t b) {
  if ((b & 0x7fu) == 0x7fu) return std::numeric_limits<float>::quiet_NaN();
  const float s = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0xf;
  const int man = b & 0x7;
  const float val = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                               : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  return s * val;
}

static void testEligibilityPolicy() {
  // Valid boundaries: L in [900, 2047], rows in [128, 4096].
  assert(af2msa8sp::foldPolicyAllowed(validPolicy(900, 128, 2)));
  assert(af2msa8sp::foldPolicyAllowed(validPolicy(1000, 256, 4)));
  assert(af2msa8sp::foldPolicyAllowed(validPolicy(1400, 512, 4)));
  assert(af2msa8sp::foldPolicyAllowed(validPolicy(1800, 516, 4)));
  assert(af2msa8sp::foldPolicyAllowed(validPolicy(2047, 4096, 4)));

  // Reject out-of-range L (below 900 or above LF_AF2_ROWPACK ceiling 2047).
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(0, 512, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(-1, 512, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(384, 512, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(899, 512, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(2048, 512, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(4096, 512, 4)));

  // Reject rows < 128 (fallback!) and rows > 4096.
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, 0, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, 1, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, 64, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, 127, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, 4097, 4)));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(1024, -64, 4)));

  // Reject every single disallowed flag / architecture / mode.
  { auto p = validPolicy(); p.cc = 80; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.cc = 89; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.cc = 100; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.cc = 120; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.hopperReady = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.fast = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pair16 = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.msa16Bf16 = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.fp8Msa = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.rowPackReady = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tight = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.warm = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.hasOracle = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.writeFrames = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.saveEmbeddings = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.dropout = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tolerance = 0.1; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.passes = 1; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.passes = 0; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pvHaccOff = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pvHaccHold = true; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.sparseApprox2 = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.hasAsymId = false; assert(!af2msa8sp::foldPolicyAllowed(p)); }

  // Invalid custom bounds rejected.
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(), 384, 2047, 128));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(), 900, 2048, 128));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(), 1500, 1200, 128));
  assert(!af2msa8sp::foldPolicyAllowed(validPolicy(), 900, 2047, 0));
}

static void testSkipBlocksAndPassSchedule() {
  // skipB = 2: blocks 0 and 1 MUST stay dense; blocks 2..47 eligible.
  assert(af2msa8sp::skipBlocks() == 2);
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 0, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 1, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(af2msa8sp::callShapeEligible(kMainMsa, 47, 2047, 2048, 8, 32, 256, 4096, false, false));

  // Non-Main-MSA prefixes rejected.
  assert(!af2msa8sp::callShapeEligible(kExtraMsa, 2, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainCol, 2, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainTri, 2, 1200, 1200, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(nullptr, 2, 1200, 1200, 8, 32, 256, 512, false, false));

  // Bad shapes / masks / dropout / alignment rejected.
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 899, 904, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 2048, 2048, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1192, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1204, 8, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 4, 32, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 16, 256, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 64, 512, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 256, 64, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 256, 127, false, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 256, 512, true, false));
  assert(!af2msa8sp::callShapeEligible(kMainMsa, 2, 1200, 1200, 8, 32, 256, 512, false, true));

  // Final pass MUST always be dense.
  assert(af2msa8sp::sparsePassLimit(1, -1) == 0);
  assert(af2msa8sp::sparsePassLimit(2, -1) == 1);
  assert(af2msa8sp::sparsePassLimit(4, -1) == 3);
  assert(af2msa8sp::sparsePassLimit(4, 2) == 2);
  assert(af2msa8sp::sparsePassLimit(4, 10) == 3);
  assert(af2msa8sp::sparsePassLimit(4, 0) == 0);

  for (int passes : {2, 3, 4, 6, 10}) {
    for (int pass = 0; pass < passes; ++pass) {
      const bool elig = af2msa8sp::passEligible(pass, passes, -1, false, false);
      assert(elig == (pass < passes - 1));
      assert(!af2msa8sp::passEligible(pass, passes, -1, true, false));
      assert(!af2msa8sp::passEligible(pass, passes, -1, false, true));
    }
    assert(!af2msa8sp::passEligible(passes - 1, passes, -1, false, false));
    assert(!af2msa8sp::passEligible(passes - 1, passes, 99, false, false));
  }
}

static void testBufferLayoutAndOverflow() {
  // Rectangular sizing uses actual rg4 = ceil(rows / 4), NOT n.
  for (int rows : {1, 4, 5, 128, 256, 508, 512, 513, 516, 1024, 4096}) {
    const auto lay = af2msa8sp::wideBufLayout(rows, af2msa8sp::HEADS);
    assert(lay.ok);
    const int expRg4 = (rows + 3) / 4;
    assert(lay.rg4 == expRg4);
    assert(lay.heads == 8);
    assert(lay.bMaxElems == 8u * 64u * 64u);
    assert(lay.bMaxBytes == 8u * 64u * 64u * sizeof(float));
    assert((lay.spBufOffset % af2msa8sp::SP_BUF_ALIGN) == 0u);
    assert(lay.spBufOffset >= lay.bMaxBytes);
    assert(lay.spBufBytes == 64u + static_cast<size_t>(expRg4) * 8u * 64u * sizeof(uint64_t));
    assert((lay.ticketOffset % af2msa8sp::SP_BUF_ALIGN) == 0u);
    assert(lay.ticketOffset >= lay.spBufOffset + lay.spBufBytes);
    assert(lay.ticketBytes == 64u);
    assert(lay.totalBytes == lay.ticketOffset + lay.ticketBytes);
  }
  assert(!af2msa8sp::wideBufLayout(0, 8).ok);
  assert(!af2msa8sp::wideBufLayout(4097, 8).ok);
  assert(!af2msa8sp::wideBufLayout(512, 4).ok);
  assert(!af2msa8sp::wideBufLayout(512, 17).ok);

  // Overflow guards.
  size_t out = 0;
  assert(!af2msa8sp::checkedMulSize(std::numeric_limits<size_t>::max(), 2u, out));
  assert(!af2msa8sp::checkedAddSize(std::numeric_limits<size_t>::max(), 1u, out));
  assert(!af2msa8sp::checkedAlignUp(std::numeric_limits<size_t>::max(), 64u, out));
  assert(!af2msa8sp::checkedAlignUp(128u, 0u, out));
  assert(!af2msa8sp::checkedAlignUp(128u, 48u, out));
  assert(!af2msa8sp::wideBufLayoutFromDims(std::numeric_limits<size_t>::max(), 8u, 64u).ok);

  // Preconditions refuse capture, negative device, already allocated, or no room.
  assert(af2msa8sp::allocPreconditionOk(false, 0, false, 512, 8, true));
  assert(!af2msa8sp::allocPreconditionOk(true, 0, false, 512, 8, true));
  assert(!af2msa8sp::allocPreconditionOk(false, -1, false, 512, 8, true));
  assert(!af2msa8sp::allocPreconditionOk(false, 0, true, 512, 8, true));
  assert(!af2msa8sp::allocPreconditionOk(false, 0, false, 512, 8, false));

  // Rectangular wideSelectorArgsValid checks.
  assert(af2msa8sp::wideSelectorArgsValid(true, 1200, 512, 1200, 8, 1200, 128, 8));
  assert(af2msa8sp::wideSelectorArgsValid(true, 900, 2048, 904, 8, 900, 512, 8));
  assert(!af2msa8sp::wideSelectorArgsValid(false, 1200, 512, 1200, 8, 1200, 128, 8));
  assert(!af2msa8sp::wideSelectorArgsValid(true, 1200, 512, 1200, 8, 1000, 128, 8));
  assert(!af2msa8sp::wideSelectorArgsValid(true, 1200, 516, 1200, 8, 1200, 128, 8));  // rg4=129 > maxRg4=128
  assert(!af2msa8sp::wideSelectorArgsValid(true, 1200, 512, 1192, 8, 1200, 128, 8));
  assert(!af2msa8sp::wideSelectorArgsValid(true, 2048, 512, 2048, 8, 2048, 128, 8));
}

static void testPackedKvLayoutAndScaleMath() {
  // 1. Scale math: Q8 . K8 == (Q_true . K_true) * attnScale * log2(e), matching bMax in log2(e) units.
  const double attnScale = 1.0 / std::sqrt(static_cast<double>(af2msa8sp::D_HEAD));
  const double expected = attnScale * static_cast<double>(af2msa8sp::LOG2E_VAL);
  for (int exp = -6; exp <= 4; ++exp) {
    const double wInv = std::ldexp(1.0, exp);
    const double eff = af2msa8sp::effectiveQKLogitScale(wInv, 16.0, attnScale);
    assert(std::fabs(eff - expected) < 1e-12 * expected);
  }

  // Numerical end-to-end dot-product parity through E4M3 quantization vs exact log2(e) logit + bMax.
  {
    const double wInv = 0.5;
    const double xnScale = 16.0;
    const double mmaGain = xnScale / wInv;
    const float sQ = static_cast<float>(af2msa8sp::packQScale(wInv, xnScale, attnScale));
    const float sK = static_cast<float>(af2msa8sp::packKScale(wInv, xnScale));
    float dotExact = 0.0f;
    float dotE4m3 = 0.0f;
    for (int d = 0; d < 32; ++d) {
      const float qTrue = 0.4f * std::sin(0.31f * static_cast<float>(d + 1));
      const float kTrue = 0.5f * std::cos(0.27f * static_cast<float>(d + 2));
      dotExact += qTrue * kTrue;
      const uint8_t q8 = floatToE4m3(static_cast<float>(qTrue * mmaGain) * sQ);
      const uint8_t k8 = floatToE4m3(static_cast<float>(kTrue * mmaGain) * sK);
      dotE4m3 += e4m3ToFloat(q8) * e4m3ToFloat(k8);
    }
    const float biasRaw = 0.75f;
    const float bMaxLog2 = biasRaw * af2msa8sp::LOG2E_VAL;
    const float scoreRef = dotExact * static_cast<float>(attnScale) * af2msa8sp::LOG2E_VAL + bMaxLog2;
    const float scoreE4m3 = dotE4m3 + bMaxLog2;
    assert(std::fabs(scoreE4m3 - scoreRef) < 0.05f);
  }

  // 2. Byte-exact round-trip of qg8 and kvPack K8 swizzle (rowqkvg90PackK -> seerWideJointMaskK).
  const int L = 130;   // 3 tiles (64, 64, 2)
  const int rows = 6;  // rg4 = 2 (rg=0 has 4 rows, rg=1 has 2 rows)
  const int tiles = af2msa8sp::tileCount(L);
  const int rg4 = af2msa8sp::rowGroupCount(rows);
  constexpr int H = af2msa8sp::HEADS;
  constexpr int D = af2msa8sp::D_HEAD;
  constexpr int W = H * D;

  std::vector<uint8_t> qg8(static_cast<size_t>(rows) * L * (2 * W), 0xCCu);
  std::vector<uint8_t> kvPack(static_cast<size_t>(rg4) * tiles * H * 16384u, 0xDDu);

  auto valQ = [](int r, int pos, int h, int d) -> uint8_t {
    return static_cast<uint8_t>((r * 37 + pos * 13 + h * 7 + d * 3 + 1) & 0x7eu);
  };
  auto valK = [](int r, int pos, int h, int d) -> uint8_t {
    return static_cast<uint8_t>((r * 29 + pos * 17 + h * 11 + d * 5 + 3) & 0x7eu);
  };

  // Producer write: exact formulas from msa_rowqkvg90_tu.cu::rowqkvg90PackK!
  for (int rg = 0; rg < rg4; ++rg) {
    for (int kt = 0; kt < tiles; ++kt) {
      const int k0 = kt * 64;
      for (int cw = 0; cw < 4; ++cw) {
        const int rMsa = rg * 4 + cw;
        if (rMsa >= rows) continue;
        for (int tok = 0; tok < 64 && k0 + tok < L; ++tok) {
          const int pos = k0 + tok;
          const uint32_t swP = (static_cast<uint32_t>(tok) >> 2) & 1u;
          for (int halfJ = 0; halfJ < 2; ++halfJ) {
            for (int nb = 0; nb < 16; ++nb) {
              const int hh = nb >> 2;
              const int h = halfJ * 4 + hh;
              for (int tig = 0; tig < 4; ++tig) {
                for (int pair = 0; pair < 2; ++pair) {
                  const int d = 8 * (nb & 3) + 2 * tig + pair;
                  // Q write to qg8 [N, L, 512]
                  qg8[af2msa8sp::qg8ByteOffset(rMsa, pos, L, h, d, false)] = valQ(rMsa, pos, h, d);
                  // K write using rowqkvg90PackK's exact swP formula:
                  const uint32_t off = ((((static_cast<uint32_t>(nb >> 1) & 1u) ^ swP) << 4) +
                                        ((static_cast<uint32_t>(nb & 1) << 3) + 2u * static_cast<uint32_t>(tig) +
                                         static_cast<uint32_t>(pair)));
                  const size_t kAddr =
                      (((static_cast<size_t>(rg) * tiles + kt) * H + h) * 16384u) +
                      static_cast<size_t>(cw) * 2048u + static_cast<size_t>(tok) * 32u + off;
                  assert(kAddr == af2msa8sp::kvPackKByteOffset(rg, cw, kt, tiles, h, tok, d));
                  kvPack[kAddr] = valK(rMsa, pos, h, d);
                }
              }
            }
          }
        }
      }
    }
  }

  // Consumer read: exact formulas from flash90_4x4_8_tu.cu::seerWideJointMaskK (uint2 = 8 bytes)!
  for (int rg = 0; rg < rg4; ++rg) {
    for (int h = 0; h < H; ++h) {
      for (int t = 0; t < tiles; ++t) {
        const int len = std::min(64, L - t * 64);
        for (int rr = 0; rr < 4; ++rr) {
          const int r = rg * 4 + rr;
          if (r >= rows) break;
          for (int c8 = 0; c8 < 32; c8 += 8) {
            const uint8_t* qr =
                qg8.data() + (static_cast<size_t>(r) * L + static_cast<size_t>(t * 64)) * (2 * W) + h * 32 + c8;
            const uint8_t* kr =
                kvPack.data() + ((static_cast<size_t>(rg) * tiles + t) * H + h) * 16384u + rr * 2048u;
            for (int tok = 0; tok < len; ++tok) {
              const uint8_t* qPtr = qr + static_cast<size_t>(tok) * (2 * W);
              const uint8_t* kPtr = kr + static_cast<size_t>(tok) * 32u + static_cast<size_t>(c8 ^ ((tok & 4) << 2));
              for (int e = 0; e < 8; ++e) {
                assert(qPtr[e] == valQ(r, t * 64 + tok, h, c8 + e));
                assert(kPtr[e] == valK(r, t * 64 + tok, h, c8 + e));
              }
            }
          }
        }
      }
    }
  }
}

static void testChainFloorMasks() {
  // 1. Monomer (L = 1000, single chain): has full 64-residue tiles -> floor = 0.
  {
    std::vector<int> asym(1000, 1);
    assert(af2msa8sp::computeChainFloorMask(asym.data(), 1000) == 0ull);
  }
  // 2. Short monomer (< 64 residues): no full tile -> tile 0 pinned.
  {
    std::vector<int> asym(45, 1);
    assert(af2msa8sp::computeChainFloorMask(asym.data(), 45) == 1ull);
  }
  // 3. Multimer: chain A (900 res) + short peptide chain B (40 res, residues 900..939 spanning tiles 14 & 15).
  {
    std::vector<int> asym(940, 1);
    for (int i = 900; i < 940; ++i) asym[i] = 2;
    const uint64_t m = af2msa8sp::computeChainFloorMask(asym.data(), 940);
    // Tile 14 = [896..959] (mixed A+B), wait 940 ends at 939 so all of chain B is in tile 14!
    assert(m == (1ull << 14));
  }
  // 4. Multimer: short chain crossing a 64-residue boundary (residues 630..650 -> tiles 9 and 10).
  {
    std::vector<int> asym(1024, 1);
    for (int i = 630; i < 650; ++i) asym[i] = 2;
    for (int i = 650; i < 1024; ++i) asym[i] = 3;
    const uint64_t m = af2msa8sp::computeChainFloorMask(asym.data(), 1024);
    assert(m == ((1ull << 9) | (1ull << 10)));
  }
  // 5. Multimer: two long chains (600 + 600 = 1200 res): both own full 64-residue tiles -> floor = 0.
  {
    std::vector<int> asym(1200, 1);
    for (int i = 600; i < 1200; ++i) asym[i] = 2;
    assert(af2msa8sp::computeChainFloorMask(asym.data(), 1200) == 0ull);
  }
  // 6. Null / invalid length safe.
  assert(af2msa8sp::computeChainFloorMask(nullptr, 1000) == 0ull);
  std::vector<int> tiny(4, 1);
  assert(af2msa8sp::computeChainFloorMask(tiny.data(), 0) == 0ull);
  assert(af2msa8sp::computeChainFloorMask(tiny.data(), 2048) == 0ull);
}

// Reference CPU model of rectangular seerWideJointMaskK + jointPhaseB/C + getItemMask + summarizeSpBuf.
static void testRectangularJointSelectorAndSpDiagZero() {
  struct Case {
    int L;
    int rows;
  };
  // Cover all qt1 % 4 remainders, LAST in {16, 32, 48, 64}, even & odd rg4, rows < L and rows > L!
  const Case cases[] = {
      {900, 128},   // tiles=15 (rem 3), LAST=16, rg4=32 (even), rows < L
      {1000, 512},  // tiles=16 (rem 0), LAST=48, rg4=128 (even), rows < L
      {1050, 512},  // tiles=17 (rem 1), LAST=32, rg4=128 (even -> PAIR8=2!), rows < L
      {1050, 516},  // tiles=17 (rem 1), LAST=32, rg4=129 (odd -> no PAIR8), rows < L
      {1100, 256},  // tiles=18 (rem 2), LAST=16, rg4=64 (even -> PAIR8=1!), rows < L
      {1200, 2048}, // tiles=19 (rem 3), LAST=48, rg4=512, rows > L! (stress spDiag=0!)
      {1400, 512},  // tiles=22 (rem 2), LAST=64, rg4=128 (even -> PAIR8=1!), rows < L
      {1800, 512},  // tiles=29 (rem 1), LAST=16, rg4=128 (no PAIR8 since LAST!=32), rows < L
      {2047, 512},  // tiles=32 (rem 0), LAST=64, rg4=128, max LF_AF2_ROWPACK length!
  };

  for (const auto& c : cases) {
    const int L = c.L;
    const int rows = c.rows;
    const int tiles = af2msa8sp::tileCount(L);
    const int rg4 = af2msa8sp::rowGroupCount(rows);
    constexpr int H = af2msa8sp::HEADS;
    const auto lay = af2msa8sp::wideBufLayout(rows, H);
    assert(lay.ok);

    // Build synthetic spBuf with canary bytes before/after to verify zero out-of-bounds writes.
    const size_t pad = 64u;
    std::vector<uint8_t> raw(pad + lay.totalBytes + pad, 0xA5u);
    std::memset(raw.data() + pad, 0, lay.totalBytes);
    uint32_t* spBuf = reinterpret_cast<uint32_t*>(raw.data() + pad + lay.spBufOffset);
    uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + af2msa8sp::SP_HEADER_U32);
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    const uint32_t spDiag = af2msa8sp::rectSpDiag();
    assert(spDiag == 0u);

    // Write header as seerWideJointMaskK / jointPhaseC does.
    spBuf[0] = af2msa8sp::JOINT_TAG;
    spBuf[1] = spDiag;
    spBuf[2] = static_cast<uint32_t>(tiles);
    spBuf[3] = static_cast<uint32_t>(H);

    // Give every work item a tight 3-tile mask {0, 1, 2} (plus tail if last <= 48).
    // Crucially, for rg where (rg*4 >> 6) >= 3 (e.g. rows=2048 -> rg=256..511, rt=16..31),
    // spDiag == 0 MUST NOT set bit rt!
    const int last = ((L - 1) & 63) + 1;
    const bool pinLast = (last <= 48);
    const uint64_t tailBit = pinLast ? (1ull << (tiles - 1)) : 0ull;
    const uint64_t baseMask = (0x7ull | tailBit) & fullM;

    const bool needPair = af2msa8sp::jointNeedsPair(tiles, rg4, false);
    const int rem4 = tiles & 3;
    const bool skipTrips = (rem4 == 0) || (rem4 == 2 && needPair);
    const int nTrips = skipTrips ? 0 : (rem4 == 1 ? 4 : (rem4 == 2 ? 2 : 1));
    auto tripOff = [rem4](int ti) -> int {
      if (rem4 == 1) return ti == 0 ? 0 : (ti == 1 ? 2 : (ti == 2 ? 3 : 6));
      if (rem4 == 2) return ti * 3;
      return 0;
    };
    const int nQuads = tiles >> 2;

    for (int rg = 0; rg < rg4; ++rg) {
      for (int h = 0; h < H; ++h) {
        for (int qi = 0; qi < nQuads; ++qi) {
          size_t off = 0;
          assert(af2msa8sp::maskSlotOffsetChecked(rg, rg4, h, H, qi, off));
          itemMask[off] = baseMask;
        }
        for (int ti = 0; ti < nTrips; ++ti) {
          const int q0 = tiles - 3 - tripOff(ti);
          if (q0 < 0) continue;
          const int slot = af2msa8sp::jointSlotIndex(tiles, q0, true, false);
          assert(slot >= af2msa8sp::JOINT_TRIP);
          size_t off = 0;
          assert(af2msa8sp::maskSlotOffsetChecked(rg, rg4, h, H, slot, off));
          itemMask[off] = baseMask;
        }
        if (needPair) {
          size_t off = 0;
          assert(af2msa8sp::maskSlotOffsetChecked(rg, rg4, h, H, af2msa8sp::JOINT_PAIR, off));
          itemMask[off] = baseMask;
        }
      }
    }

    // Verify canaries untouched (no OOB writes for rectangular rg4 > tiles!).
    for (size_t i = 0; i < pad; ++i) assert(raw[i] == 0xA5u);
    for (size_t i = pad + lay.totalBytes; i < raw.size(); ++i) assert(raw[i] == 0xA5u);

    // Verify spDiag == 0 did NOT pin sequence index tile (rg*4 >> 6) on rows > 192!
    if (rows > 256) {
      const int highRg = rg4 - 1;
      const int seqDiagTile = (highRg * 4) >> 6;
      if (seqDiagTile >= 3 && seqDiagTile < tiles - 1) {
        size_t off = 0;
        assert(af2msa8sp::maskSlotOffsetChecked(highRg, rg4, 0, H, 0, off));
        assert(((itemMask[off] >> seqDiagTile) & 1ull) == 0ull);
      }
    }

    // Verify summarizeSpBuf matches exact consumer work-item count and kept tiles.
    const auto sum = af2msa8sp::summarizeSpBuf(spBuf, lay.spBufBytes, L, rows, H);
    assert(sum.valid);
    assert(sum.tag == af2msa8sp::JOINT_TAG);
    assert(sum.spDiag == 0u);
    assert(sum.tiles == tiles);
    assert(sum.heads == H);
    const int expKept = af2msa8sp::popcount64(baseMask);
    assert(std::fabs(sum.meanKept - static_cast<double>(expKept)) < 1e-9);
    assert(std::fabs(sum.keptPct - (100.0 * expKept / static_cast<double>(tiles))) < 1e-9);
  }
}

#if LF_AF2_MSA8_SP
struct FakeWideMeta {
  float* bMax = nullptr;
  uint32_t* sp = nullptr;
  int n = 0, heads = 0, msaHeads = 0;
  int maxRg4 = 0, maxH = 0;
  bool rectRows = false;
  bool lastLaunchUsed = false;
  uint32_t* ticket = nullptr;
};

struct FakeCudaEnv {
  int curDev = 0;
  int allocCount = 0;
  int freeCount = 0;
  int liveAllocs = 0;
  bool failMalloc = false;
  bool throwAsymRead = false;
  bool throwMidFold = false;
  uint64_t fl16ChainFloor = 0ull;
  bool sparsePass = false;
  FakeWideMeta mw{};

  float* fakeMalloc(size_t bytes) {
    if (failMalloc) return nullptr;
    ++allocCount;
    ++liveAllocs;
    return reinterpret_cast<float*>(new uint8_t[bytes]);
  }
  void fakeFree(float* p) {
    if (!p) return;
    ++freeCount;
    --liveAllocs;
    delete[] reinterpret_cast<uint8_t*>(p);
  }
  void releaseBuf(int expectedDev) {
    auto& st = af2msa8sp::state();
    if (st.ownsWideBuf && mw.bMax) {
      const int prevDev = curDev;
      bool switched = false;
      if (st.allocDev >= 0 && prevDev != st.allocDev) {
        curDev = st.allocDev;
        switched = true;
      }
      assert(curDev == expectedDev);
      fakeFree(mw.bMax);
      if (switched) curDev = prevDev;
      mw = {};
    }
    if (st.ownsChainFloor) {
      fl16ChainFloor = 0ull;
    }
    af2msa8sp::foldReset();
  }
};

// Mirrors foldInput() PLUMB exception-safety contract (commit a813fa601) end-to-end.
static void runSimulatedFold(FakeCudaEnv& env, int L, int rows, bool seerOwnsFloor,
                             bool forceFoldBeginFail = false, int switchDevBeforeExit = -1,
                             bool runtimeEnabled = true) {
  af2msa8sp::foldReset();
  const auto pol = validPolicy(L, rows, 4);
  bool active = false;
  const int spEnd = af2msa8sp::sparsePassLimit(pol.passes, -1);

  if (runtimeEnabled && spEnd > 0 && af2msa8sp::foldPolicyAllowed(pol)) {
    const auto lay = af2msa8sp::wideBufLayout(rows, af2msa8sp::HEADS);
    const bool alreadyAlloc = (env.mw.bMax != nullptr || env.mw.sp != nullptr || env.mw.n != 0);
    if (af2msa8sp::allocPreconditionOk(false, env.curDev, alreadyAlloc, rows, af2msa8sp::HEADS, true)) {
      // PLUMB RULE: compute ownsFloor & localChainFloor BEFORE lfMalloc!
      const bool ownsFloor = !seerOwnsFloor;
      uint64_t localChainFloor = 0ull;
      if (ownsFloor) {
        if (env.throwAsymRead) {
          throw std::runtime_error("simulated M.i(asym_id) failure before lfMalloc");
        }
        std::vector<int> asym(L, 1);
        localChainFloor = af2msa8sp::computeChainFloorMask(asym.data(), L);
      }
      float* b = env.fakeMalloc(lay.totalBytes);
      if (b) {
        struct LocalBufGuard {
          FakeCudaEnv& env;
          float* ptr;
          ~LocalBufGuard() noexcept {
            if (ptr) env.fakeFree(ptr);
          }
        } localGuard{env, b};
        const int devArg = forceFoldBeginFail ? -1 : env.curDev;
        active = af2msa8sp::foldBegin(pol, true, devArg, lay.rg4, lay.heads, true, ownsFloor, runtimeEnabled);
        if (active) {
          env.mw = {};
          env.mw.bMax = b;
          env.mw.sp = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + lay.spBufOffset);
          env.mw.n = L;
          env.mw.heads = af2msa8sp::HEADS;
          env.mw.msaHeads = af2msa8sp::HEADS;
          env.mw.maxRg4 = lay.rg4;
          env.mw.maxH = lay.heads;
          env.mw.ticket = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + lay.ticketOffset);
          if (ownsFloor) env.fl16ChainFloor = localChainFloor;
          localGuard.ptr = nullptr;
        } else {
          localGuard.ptr = nullptr;
          env.fakeFree(b);
        }
      }
    }
  }

  const int allocDev = env.curDev;
  struct FoldGuard {
    bool active;
    FakeCudaEnv& env;
    int allocDev;
    ~FoldGuard() noexcept {
      if (active) env.releaseBuf(allocDev);
    }
  } foldGuard{active, env, allocDev};

  // Simulate 4 passes: passes 0, 1 eager sparse; capture pass 1; pass 2 replay sparse; pass 3 eager dense.
  for (int pass = 0; pass < pol.passes; ++pass) {
    const bool passSp = active && af2msa8sp::passEligible(pass, pol.passes, -1, false, false);
    if (active) {
      if (af2msa8sp::isPassActive() != passSp) {
        af2msa8sp::clearCaptured();
      }
      af2msa8sp::setPassActive(passSp);
    }
    if (pass == 2 && active) {
      // Simulated graph replay
      af2msa8sp::recordReplay();
      continue;
    }
    for (int blk = 0; blk < 48; ++blk) {
      const bool shapeOk = af2msa8sp::isPassActive() &&
          af2msa8sp::callShapeEligible(kMainMsa, blk, L, ((L + 7) / 8) * 8, 8, 32, 256, rows, false, false);
      const bool armSp = shapeOk &&
          af2msa8sp::canArmCall(env.curDev, L, rows, 8, env.mw.bMax != nullptr && env.mw.sp != nullptr && env.mw.n == L);
      struct Scope {
        FakeCudaEnv& env;
        bool armed;
        bool prevSp;
        bool prevRect;
        ~Scope() {
          if (armed) {
            env.sparsePass = prevSp;
            env.mw.rectRows = prevRect;
          }
        }
      } scope{env, armSp, env.sparsePass, env.mw.rectRows};
      if (armSp) {
        env.sparsePass = true;
        env.mw.rectRows = true;
        env.mw.lastLaunchUsed = true;
      }
      if (env.throwMidFold && pass == 0 && blk == 10) {
        if (switchDevBeforeExit >= 0) env.curDev = switchDevBeforeExit;
        throw std::runtime_error("simulated mid-fold exception");
      }
      af2msa8sp::recordLaunch(armSp && env.mw.lastLaunchUsed, false);
    }
    if (pass == 1 && pass + 1 < spEnd) {
      af2msa8sp::beginCapture();
      for (int blk = 0; blk < 48; ++blk) {
        const bool isSp = active && (blk >= af2msa8sp::skipBlocks());
        af2msa8sp::recordLaunch(isSp, true);
      }
      af2msa8sp::endCapture(true);
    }
  }
  if (switchDevBeforeExit >= 0) env.curDev = switchDevBeforeExit;
}

static void testExceptionSafetyAndLifecycle() {
  // 1. Throw BEFORE lfMalloc (e.g. M.i("asym_id") or std::map throws): 0 allocs, 0 leaks, preserved floor!
  {
    FakeCudaEnv env{};
    env.fl16ChainFloor = 0x1234ull;
    env.throwAsymRead = true;
    bool caught = false;
    try {
      runSimulatedFold(env, 1200, 512, false);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(env.allocCount == 0 && env.freeCount == 0 && env.liveAllocs == 0);
    assert(env.mw.bMax == nullptr && env.mw.sp == nullptr && env.mw.n == 0);
    assert(env.fl16ChainFloor == 0x1234ull);
    assert(!af2msa8sp::isFoldActive());
  }

  // 2. OOM on lfMalloc: 0 leaks, 0 TLS mutations, preserved floor!
  {
    FakeCudaEnv env{};
    env.fl16ChainFloor = 0x5678ull;
    env.failMalloc = true;
    runSimulatedFold(env, 1200, 512, false);
    assert(env.allocCount == 0 && env.freeCount == 0 && env.liveAllocs == 0);
    assert(env.mw.bMax == nullptr && env.mw.sp == nullptr && env.mw.n == 0);
    assert(env.fl16ChainFloor == 0x5678ull);
    assert(!af2msa8sp::isFoldActive());
  }

  // 3. foldBegin fails after lfMalloc: buffer freed immediately, 0 leaks, TLS untouched!
  {
    FakeCudaEnv env{};
    env.fl16ChainFloor = 0x9ABCull;
    runSimulatedFold(env, 1200, 512, false, /*forceFoldBeginFail=*/true);
    assert(env.allocCount == 1 && env.freeCount == 1 && env.liveAllocs == 0);
    assert(env.mw.bMax == nullptr && env.mw.sp == nullptr && env.mw.n == 0);
    assert(env.fl16ChainFloor == 0x9ABCull);
    assert(!af2msa8sp::isFoldActive());
  }

  // 4. Mid-fold exception + device switch: RAII restores SPARSE_PASS, rectRows, frees on allocDev, restores curDev!
  {
    FakeCudaEnv env{};
    env.curDev = 0;
    env.sparsePass = false;
    env.throwMidFold = true;
    bool caught = false;
    try {
      runSimulatedFold(env, 1200, 512, /*seerOwnsFloor=*/false, false, /*switchDevBeforeExit=*/1);
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(env.allocCount == 1 && env.freeCount == 1 && env.liveAllocs == 0);
    assert(env.curDev == 1);  // restored caller's device after freeing on allocDev=0
    assert(!env.sparsePass);
    assert(env.mw.bMax == nullptr && env.mw.sp == nullptr && !env.mw.rectRows && env.mw.n == 0);
    assert(env.fl16ChainFloor == 0ull);
    assert(!af2msa8sp::isFoldActive());
  }

  // 5. Existing seerAf2Job owns FL16_CHAIN_FLOOR_MASK: our fold MUST NOT overwrite or clear it!
  {
    FakeCudaEnv env{};
    env.fl16ChainFloor = 0xDEADull;
    runSimulatedFold(env, 1200, 512, /*seerOwnsFloor=*/true);
    assert(env.allocCount == 1 && env.freeCount == 1 && env.liveAllocs == 0);
    assert(env.fl16ChainFloor == 0xDEADull);
  }

  // 6. Normal 4-pass fold counts: 3 sparse passes x 46 = 138 sparse, 3 x 2 + 48 = 54 dense (total = 192)!
  {
    af2msa8sp::foldReset();
    const auto pol = validPolicy(1200, 512, 4);
    assert(af2msa8sp::foldBegin(pol, true, 0, 128, 8, true, true));
    // Pass 0 (eager sparse)
    af2msa8sp::setPassActive(true);
    for (int b = 0; b < 48; ++b) af2msa8sp::recordLaunch(b >= 2, false);
    // Pass 1 (eager sparse) + capture
    for (int b = 0; b < 48; ++b) af2msa8sp::recordLaunch(b >= 2, false);
    af2msa8sp::beginCapture();
    for (int b = 0; b < 48; ++b) af2msa8sp::recordLaunch(b >= 2, true);
    af2msa8sp::endCapture(true);
    // Pass 2 (replay sparse)
    af2msa8sp::recordReplay();
    // Pass 3 (final pass dense)
    af2msa8sp::clearCaptured();
    af2msa8sp::setPassActive(false);
    for (int b = 0; b < 48; ++b) af2msa8sp::recordLaunch(false, false);

    assert(af2msa8sp::sparseCalls() == 138u);
    assert(af2msa8sp::denseCalls() == 54u);
    assert(af2msa8sp::sparseCalls() + af2msa8sp::denseCalls() == 192u);

    // Retry resets counts cleanly.
    af2msa8sp::resetCallsOnRetry();
    assert(af2msa8sp::sparseCalls() == 0u);
    assert(af2msa8sp::denseCalls() == 0u);
    assert(!af2msa8sp::isPassActive());
    af2msa8sp::foldReset();
  }

  // 7. Device mismatch refuses arming.
  {
    af2msa8sp::foldReset();
    assert(af2msa8sp::foldBegin(validPolicy(1200, 512, 4), true, 0, 128, 8, true, true));
    af2msa8sp::setPassActive(true);
    assert(af2msa8sp::canArmCall(0, 1200, 512, 8, true));
    assert(!af2msa8sp::canArmCall(1, 1200, 512, 8, true));
    assert(!af2msa8sp::canArmCall(0, 1200, 512, 8, false));
    assert(!af2msa8sp::canArmCall(0, 1200, 516, 8, true));  // rg4=129 > maxRg4=128
    af2msa8sp::foldReset();
  }

#if LF_AF2_MSA8_SP_ENV
  // 8. Fail-closed env parser, whitespace trimming, stderr diagnostic, and process-once latch.
  {
    auto checkParse = [](const char* raw, bool defVal, bool expVal, bool expInvalid) {
      bool inv = false;
      const bool got = af2msa8sp::parseEnvBool(raw, defVal, &inv);
      assert(got == expVal);
      assert(inv == expInvalid);
    };
    // Unset uses default.
    checkParse(nullptr, true, true, false);
    checkParse(nullptr, false, false, false);
    // Clean disable spellings (including leading/trailing whitespace and case-insensitive tokens).
    checkParse("0", true, false, false);
    checkParse("00", true, false, false);
    checkParse(" 0", true, false, false);
    checkParse("0 ", true, false, false);
    checkParse(" \t0\r\n", true, false, false);
    checkParse("-0", true, false, false);
    checkParse("+0", true, false, false);
    checkParse("false", true, false, false);
    checkParse("FALSE", true, false, false);
    checkParse(" off ", true, false, false);
    checkParse("no", true, false, false);
    checkParse("disable", true, false, false);
    checkParse("DISABLED", true, false, false);
    // Clean enable spellings.
    checkParse("1", false, true, false);
    checkParse(" 1 ", false, true, false);
    checkParse("true", false, true, false);
    checkParse("TRUE", false, true, false);
    checkParse("on", false, true, false);
    checkParse("yes", false, true, false);
    checkParse("enable", false, true, false);
    checkParse("enabled", false, true, false);
    checkParse("+42", false, true, false);
    checkParse("-1", false, true, false);
    checkParse("99999999999999999999999999", false, true, false);
    // Empty, whitespace-only, hex, or unrecognized values MUST fail closed and flag invalid.
    checkParse("", true, false, true);
    checkParse("   ", true, false, true);
    checkParse("0x0", true, false, true);
    checkParse("0x1", true, false, true);
    checkParse("1foo", true, false, true);
    checkParse("0foo", true, false, true);
    checkParse("+", true, false, true);
    checkParse("-", true, false, true);
    checkParse("not_a_number", true, false, true);
    checkParse("flase", true, false, true);

    // readEnvBool honors env values and emits a stderr warning only on invalid values.
    auto checkRead = [](const char* val, bool expVal, bool expWarn) {
      if (val) setenv("AF2_MSA8_SP", val, 1);
      else unsetenv("AF2_MSA8_SP");
      FILE* tmp = std::tmpfile();
      assert(tmp != nullptr);
      const bool got = af2msa8sp::readEnvBool("AF2_MSA8_SP", true, tmp);
      std::rewind(tmp);
      char buf[256]{};
      const size_t nRead = std::fread(buf, 1, sizeof(buf) - 1, tmp);
      std::fclose(tmp);
      assert(got == expVal);
      if (expWarn) {
        assert(nRead > 0);
        assert(std::strstr(buf, "failing closed") != nullptr);
      } else {
        assert(nRead == 0);
      }
    };
    checkRead(nullptr, true, false);
    checkRead("0", false, false);
    checkRead("0 ", false, false);
    checkRead("false", false, false);
    checkRead("off", false, false);
    checkRead("no", false, false);
    checkRead("disable", false, false);
    checkRead("1", true, false);
    checkRead("0x0", false, true);
    checkRead("", false, true);
    checkRead("not_a_number", false, true);
    unsetenv("AF2_MSA8_SP");

    // Disabled runtime flag blocks foldBegin cleanly.
    assert(!af2msa8sp::foldBegin(validPolicy(1200, 512, 4), true, 0, 128, 8, true, true,
                                 /*runtimeEnabled=*/false));

    // Process-once latch: unset before first latch, then verify later setenv does not change it.
    unsetenv("AF2_MSA8_SP");
    unsetenv("AF2_MSA8_SP_TRACE");
    const bool latchedEn = af2msa8sp::envEnabled();
    const bool latchedTr = af2msa8sp::envTraceEnabled();
    assert(latchedEn);
    assert(latchedTr == (LF_AF2_MSA8_SP_TRACE != 0));
    setenv("AF2_MSA8_SP", "0", 1);
    setenv("AF2_MSA8_SP_TRACE", latchedTr ? "0" : "1", 1);
    assert(af2msa8sp::envEnabled() == latchedEn);
    assert(af2msa8sp::envTraceEnabled() == latchedTr);
    unsetenv("AF2_MSA8_SP");
    unsetenv("AF2_MSA8_SP_TRACE");
  }
#endif
}
#else
static void testDefaultOffStubs() {
  assert(!af2msa8sp::envEnabled());
  assert(!af2msa8sp::envTraceEnabled());
  assert(!af2msa8sp::foldBegin(validPolicy(), true, 0, 128, 8, true, true));
  assert(!af2msa8sp::isFoldActive());
  assert(!af2msa8sp::isPassActive());
  assert(!af2msa8sp::canArmCall(0, 1200, 512, 8, true));
  assert(af2msa8sp::sparseCalls() == 0u);
  assert(af2msa8sp::denseCalls() == 0u);
}
#endif

}  // namespace

int main() {
  testEligibilityPolicy();
  testSkipBlocksAndPassSchedule();
  testBufferLayoutAndOverflow();
  testPackedKvLayoutAndScaleMath();
  testChainFloorMasks();
  testRectangularJointSelectorAndSpDiagZero();
#if LF_AF2_MSA8_SP
  testExceptionSafetyAndLifecycle();
  std::printf("PASS: test_af2_msa8_sp (LF_AF2_MSA8_SP=1, ENV=%d)\n", LF_AF2_MSA8_SP_ENV);
#else
  testDefaultOffStubs();
  std::printf("PASS: test_af2_msa8_sp (LF_AF2_MSA8_SP=0 default-OFF)\n");
#endif
  return 0;
}

// Offline CPU-only regression for af3/src/deep_msa_plan.h.
// g++ -std=c++17 -O2 -Wall -Wextra -Werror af3/test_deep_msa_plan.cpp -o /tmp/test_deep_msa_plan && /tmp/test_deep_msa_plan
// Also test with: -DLF_OPM8_SM89=0 -DLF_MSA80=0
#include "src/deep_msa_plan.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static DeepMsaInputs makeFixture(uint64_t seed, double freeBytes) {
  DeepMsaInputs in;
  in.n = 352;
  in.C = 256;
  in.Cm = 128;
  in.outerCh = 32;
  in.rawRows = 16384;
  in.numMsa = 1024;
  in.native = true;
  in.hasMsaBlocks = true;
  in.fast = true;
  in.pair16 = true;
  in.ccMajor = 8;
  in.cc = 80;
  in.fitsOpmOut80Smem = true;
  in.msa80 = true;  // explicit for sm_80 fusedOut80 fixtures; raw compile-time default checked in test 7
  in.pendingBytes = 360000000.0;
  in.freeBytes = freeBytes;
  in.spareKeptBytes = 0.0;
  in.shortPairRoom = freeBytes;
  in.seeds = {seed};
  in.lastPass = 0;
  return in;
}

static bool near(double a, double b) {
  return std::fabs(a - b) < 1e-3;
}

int main() {
  // 1. Drift guard: msaNativeDrawCount == lf::msaNativeRows(...).size() across 256+ cases.
  int checked = 0;
  const uint64_t edgeSeeds[] = {0ULL, 1ULL, 42ULL, 35846ULL, 95978ULL, 0x1234567800008c06ULL, 0xffffffffffffffffULL};
  for (uint64_t sd : edgeSeeds) {
    for (int pass = 0; pass < 8; ++pass) {
      for (int rows : {0, 1, 128, 1024, 16384}) {
        for (int cut : {0, 64, 1024, 16384}) {
          const int got = msaNativeDrawCount((uint32_t)sd, pass, rows, cut);
          const int want = (int)lf::msaNativeRows((uint32_t)sd, pass, rows, cut).size();
          assert(got == want);
          ++checked;
        }
      }
    }
  }
  for (uint64_t sd = 100; sd < 132; ++sd) {
    for (int pass = 0; pass < 4; ++pass) {
      assert(msaNativeDrawCount(sd, pass, 4096, 4096) == (int)lf::msaNativeRows(sd, pass, 4096, 4096).size());
      ++checked;
    }
  }
  assert(msaNativeDrawCount(35846ULL, 0, 16384, 16384) == 16384);
  assert(msaNativeDrawCount(95978ULL, 0, 16384, 16384) == 128);
  assert(checked >= 256);

  // 2. R1 veto (seed=35846, 4.10 GB) refused + exact passing control at 4,318,710,272 B.
  {
    const auto r1 = computeDeepMsaPlan(makeFixture(35846ULL, 4100000000.0));
    assert(r1.applies && !r1.fits);
    assert(r1.maxDeep == 16384 && r1.maxShallow == 0);
    assert(near(r1.mandatoryBytes, 4318710272.0));
    const auto ok = computeDeepMsaPlan(makeFixture(35846ULL, 4318710272.0));
    assert(ok.fits && ok.clampShortPair);
  }

  // 3. R2 B1 (seed=35846, 4.25 GB) refused; pair16=false and sm_75 exact checks.
  {
    const auto b1 = computeDeepMsaPlan(makeFixture(35846ULL, 4250000000.0));
    assert(!b1.fits && near(b1.mandatoryBytes, 4318710272.0));

    auto fp32Pair = makeFixture(35846ULL, 4380000000.0);
    fp32Pair.pair16 = false;
    const auto p32 = computeDeepMsaPlan(fp32Pair);
    assert(!p32.fits && near(p32.mandatoryBytes, 4382149120.0));

    auto sm75 = makeFixture(35846ULL, 4500000000.0);
    sm75.ccMajor = 7;
    sm75.cc = 75;
    sm75.fitsOpmOut80Smem = false;
    const auto r75 = computeDeepMsaPlan(sm75);
    // 4,318,710,272 + opm.Pp (134,086,656) + opm.X (67,043,328) = 4,519,840,256
    assert(!r75.fits && near(r75.mandatoryBytes, 4519840256.0));
  }

  // 4. R2 B2 (seed=95978, draws S=128 <= OPM_SHALLOW) refused at 4.10 GB and 4.30 GB; control passes.
  {
    const auto b2a = computeDeepMsaPlan(makeFixture(95978ULL, 4100000000.0));
    assert(b2a.applies && !b2a.fits);
    assert(b2a.maxShallow == 128 && b2a.maxDeep == 0);
    assert(near(b2a.mandatoryBytes, 4320152064.0));

    const auto b2b = computeDeepMsaPlan(makeFixture(95978ULL, 4300000000.0));
    assert(!b2b.fits);

    const auto b2ok = computeDeepMsaPlan(makeFixture(95978ULL, 4320152064.0));
    assert(b2ok.fits && b2ok.clampShortPair);
  }

  // 5. Mixed shallow + deep multi-seed draw picks max(shallowPeak, deepPeak).
  {
    auto mix = makeFixture(95978ULL, 4319000000.0);
    mix.seeds = {95978ULL, 35846ULL};
    const auto rm = computeDeepMsaPlan(mix);
    assert(rm.maxShallow == 128 && rm.maxDeep == 16384);
    assert(!rm.fits && near(rm.mandatoryBytes, 4320152064.0));
  }

  // 6. High-word 64-bit seed truncation parity matches af3.cu:1262.
  {
    const auto lo = computeDeepMsaPlan(makeFixture(35846ULL, 4250000000.0));
    const auto hi = computeDeepMsaPlan(makeFixture((0x12345678ULL << 32) | 35846ULL, 4250000000.0));
    assert(lo.maxDeep == hi.maxDeep && lo.maxShallow == hi.maxShallow);
    assert(near(lo.mandatoryBytes, hi.mandatoryBytes));
  }

  // 7. R2 M1: LF_OPM8_SM89 / LF_MSA80 compile-time defaults and runtime padded FP8 dims vs f16 fallback.
  {
    const DeepMsaInputs rawDef;
    assert(rawDef.opm8Sm89 == (LF_OPM8_SM89 != 0));
    assert(rawDef.msa80 == (LF_MSA80 != 0));
    auto ada = makeFixture(35846ULL, 10e9);
    ada.opm8Sm89 = rawDef.opm8Sm89;
    ada.msa80 = rawDef.msa80;
    ada.C = 128;
    ada.Cm = 64;
    ada.ccMajor = 8;
    ada.cc = 89;
    ada.fp8Tensor = true;
    ada.allowApprox = true;
    ada.rawRows = 16383;  // non-multiple of 64 -> Sp8 pads to 16384
    ada.seeds = {};       // force maxDeep = rawRows = 16383
    const auto rDef = computeDeepMsaPlan(ada);
#if LF_OPM8_SM89
    assert(ada.opm8Sm89 == true);
    const double expectOp8 = 2.0 * 352 * 32 * 16384;
    const double expectNorm = 352.0 * 352 * 4;
    const size_t per = (size_t)352 * 32 * 32;
    const size_t biMin = std::max<size_t>(1, std::min<size_t>(352, ada.chunkElems / per));
    const double expectWork = LF_MSA80 ? ((double)biMin * per * 2.0) : (2.0 * biMin * per * 2.0 + (double)biMin * 352 * 128 * 4.0);
    assert(near(rDef.opmPeakBytes, expectOp8 + expectNorm + expectWork));
#else
    assert(ada.opm8Sm89 == false);
    const double expectOp16 = 2.0 * 16383 * 352 * 32 * 2.0;
    const double expectNorm = 352.0 * 352 * 4;
    const size_t per = (size_t)352 * 32 * 32;
    const size_t biMin = std::max<size_t>(1, std::min<size_t>(352, ada.chunkElems / per));
    const double expectWork = LF_MSA80 ? ((double)biMin * per * 2.0) : (2.0 * biMin * per * 2.0 + (double)biMin * 352 * 128 * 4.0);
    assert(near(rDef.opmPeakBytes, expectOp16 + expectNorm + expectWork));
#endif
    auto adaOff = ada;
    adaOff.opm8Sm89 = false;
    adaOff.msa80 = true;
    const auto rOff = computeDeepMsaPlan(adaOff);
    auto adaOn = ada;
    adaOn.opm8Sm89 = true;
    adaOn.msa80 = true;
    const auto rOn = computeDeepMsaPlan(adaOn);
    assert(rOff.opmPeakBytes > rOn.opmPeakBytes);  // 2 B/elem f16 > 1 B/elem padded FP8

    auto adaBias = adaOn;
    adaBias.hasProjBias = true;
    const auto rBias = computeDeepMsaPlan(adaBias);
    assert(near(rBias.opmPeakBytes, rOff.opmPeakBytes));  // bias disables plain opm8
  }

  // 8. Hopper fused OPM (opm8Fused, opm16Fused, opmP8) and Blackwell sm_120 opm12Mx8 lower-bound semantics.
  {
    auto h90 = makeFixture(35846ULL, 10e9);
    h90.n = 256;
    h90.C = 128;
    h90.Cm = 64;
    h90.ccMajor = 9;
    h90.cc = 90;
    h90.hopperKernels = true;
    h90.fp8TriHopper = true;
    h90.seeds = {};  // maxDeep = 16384
    const auto r8f = computeDeepMsaPlan(h90);
    const double expect8f = 2.0 * 256 * 32 * 16384 + 256.0 * 256 * 4;
    assert(near(r8f.opmPeakBytes, expect8f));

    auto h16f = h90;
    h16f.fp8TriHopper = false;
    const auto r16f = computeDeepMsaPlan(h16f);
    // 16-bit fused uses 2 B/elem vs opm.Pt fallback; np16=256, Sp16=16384 -> 2*256*32*16384*2 + norm
    const double expect16f = 2.0 * 256 * 32 * 16384 * 2.0 + 256.0 * 256 * 4;
    assert(near(r16f.opmPeakBytes, expect16f));

    // opm16_3Wg np16 check at n=210 (ceil_24 = 216 < ceil_16 = 224)
    auto h16_3wg = h16f;
    h16_3wg.n = 210;
    h16_3wg.allowApprox = true;
    const auto r3wg = computeDeepMsaPlan(h16_3wg);
    assert(near(r3wg.opmPeakBytes, 2.0 * 216 * 32 * 16384 * 2.0 + 210.0 * 210 * 4));

    // Hopper opmP8 (plainOpm8 + fusedOut90 when fusedShape fails, e.g. C=256)
    auto hP8 = h90;
    hP8.C = 256;
    const auto rP8 = computeDeepMsaPlan(hP8);
    assert(rP8.opmPeakBytes > expect8f);  // includes opm.Pt

    // Blackwell sm_120 opm12Mx8 skips opm.Pt when smaller.
    auto b120 = makeFixture(35846ULL, 10e9);
    b120.n = 256;
    b120.C = 128;
    b120.Cm = 64;
    b120.ccMajor = 12;
    b120.cc = 120;
    b120.opm12Mx8 = true;
    b120.seeds = {};
    const auto r12 = computeDeepMsaPlan(b120);
    b120.opm12Mx8 = false;
    const auto r12No = computeDeepMsaPlan(b120);
    assert(r12.opmPeakBytes <= r12No.opmPeakBytes);
  }

#if LF_OPM_FUSED_WIDE_SM12
  // Wide MXFP8 packs all rows, independently of the space used by the chunked fallback.
  for (int cc : {120, 121}) {
    auto w = makeFixture(35846ULL, 32e9);
    w.cc = cc;
    w.ccMajor = 12;
    w.n = 2048;
    w.C = 320;
    w.rawRows = 4096;
    w.seeds.clear();
    w.opm12Mx8 = true;
    const double mib = 1024.0 * 1024.0;
    // Operand pair 1024 MiB, norm 16 MiB, packed L/R 512 MiB and factors 16 MiB.
    assert(near(computeDeepMsaPlan(w).opmPeakBytes, (1024 + 16 + 512 + 16) * mib));
    w.opm12Mx8 = false;
    assert(near(computeDeepMsaPlan(w).opmPeakBytes, (1024 + 16 + 128) * mib));
    // If packing uses less than the fallback, still budget the latter in case a probe fails.
    w.rawRows = 1152;
    w.n = 512;
    const auto fallback = computeDeepMsaPlan(w);
    w.opm12Mx8 = true;
    assert(near(computeDeepMsaPlan(w).opmPeakBytes, fallback.opmPeakBytes));
  }
  assert(wideOpmScratch(2049, 4097).bytes() == (129u * 512u + 513u * 128u) * (4224u + 33u * 4u));
#endif

  // 9. Real-world card regimes.
  {
    // Live 24 GB L4 Mol-1 1234t x 16,384 (pair=448, Cm=192, O=32, pairMixer=true, sm_89)
    DeepMsaInputs l4;
    l4.n = 1234; l4.C = 448; l4.Cm = 192; l4.outerCh = 32;
    l4.rawRows = 16384; l4.numMsa = 1024; l4.native = true; l4.pairMixer = true;
    l4.hasMsaBlocks = true; l4.fast = true; l4.pair16 = true;
    l4.ccMajor = 8; l4.cc = 89; l4.fitsOpmOut80Smem = true;
    l4.freeBytes = 19.8e9; l4.shortPairRoom = 19.8e9;
    l4.seeds = {35846ULL};  // full 16,384 draw
    const auto l4Full = computeDeepMsaPlan(l4);
    assert(!l4Full.fits);
    // Shallower seed (draw ~10k? let's find one deterministically <= 10000)
    uint64_t shallowSeed = 0;
    for (uint64_t s = 1; s < 1000; ++s) {
      int d = msaNativeDrawCount((uint32_t)s, 0, 16384, 16384);
      if (d > 512 && d < 10000) { shallowSeed = s; break; }
    }
    assert(shallowSeed > 0);
    l4.seeds = {shallowSeed};
    const auto l4Shallow = computeDeepMsaPlan(l4);
    assert(l4Shallow.fits && l4Shallow.clampShortPair);

    // Mol-1 762t x 16,384: post-weight free budgets representative of 15 / 25 / 29 GB cards
    // (msa=9.738G, lr=1.598G, pt=0.134G, mand=11.995G, msa+lr+ord11=22.782G)
    DeepMsaInputs m762;
    m762.n = 762; m762.C = 448; m762.Cm = 192; m762.outerCh = 32;
    m762.rawRows = 16384; m762.numMsa = 1024; m762.native = true; m762.pairMixer = true;
    m762.hasMsaBlocks = true; m762.fast = true; m762.pair16 = true;
    m762.ccMajor = 9; m762.cc = 90; m762.hopperKernels = true;
    m762.seeds = {35846ULL};
    m762.freeBytes = 11.5e9; m762.shortPairRoom = 10.0e9;
    assert(!computeDeepMsaPlan(m762).fits);
    m762.freeBytes = 22.0e9; m762.shortPairRoom = 20.0e9;
    const auto m25 = computeDeepMsaPlan(m762);
    assert(m25.fits && m25.clampShortPair);
    m762.freeBytes = 26.0e9; m762.shortPairRoom = 24.0e9;
    const auto m29 = computeDeepMsaPlan(m762);
    assert(m29.fits && !m29.clampShortPair && m29.deepMsaFloor > 0);

    // Chai-1 600t x 16,384 in 16 GB (total_ord=7.515G) and 550t x 16,384 in 12 GB (total_ord=6.805G)
    DeepMsaInputs c600;
    c600.n = 600; c600.C = 128; c600.Cm = 64; c600.outerCh = 32;
    c600.rawRows = 16384; c600.numMsa = 1024; c600.chai = true;
    c600.hasMsaBlocks = true; c600.fast = true; c600.pair16 = true;
    c600.ccMajor = 8; c600.cc = 89;
    c600.freeBytes = 13.0e9; c600.shortPairRoom = 11.0e9;
    const auto rc600 = computeDeepMsaPlan(c600);
    assert(rc600.fits && !rc600.clampShortPair && rc600.deepMsaFloor > 0);

    DeepMsaInputs c550 = c600;
    c550.n = 550; c550.freeBytes = 8.5e9; c550.shortPairRoom = 6.5e9;
    const auto rc550 = computeDeepMsaPlan(c550);
    assert(rc550.fits && rc550.clampShortPair);

    // Near the 24 GB limit: 1,384 tokens x 16,384 rows, grouped 8 x 8.
    DeepMsaInputs grouped = c600;
    grouped.n = 1384; grouped.C = 256; grouped.outerCh = 64;
    grouped.pendingBytes = 100e6; grouped.spareKeptBytes = 1.28e9; grouped.pendingCache = 550e6;
    grouped.freeBytes = 20.9e9; grouped.shortPairRoom = 19e9;
    const auto legacy = computeDeepMsaPlan(grouped);
    assert(!legacy.fits);
    grouped.chaiGroupedHalf = true;
    const auto rescued = computeDeepMsaPlan(grouped);
    assert(rescued.fits && rescued.clampShortPair && rescued.clampRem == 1 && rescued.deepMsaFloor == 0);
    const double saved = 2.0 * 16384 * grouped.n * 64 - 4.0 * grouped.chunkElems - grouped.pendingCache;
    assert(legacy.needBytes - rescued.needBytes == saved);
    grouped.freeBytes = rescued.needBytes - 1;
    assert(!computeDeepMsaPlan(grouped).fits);
    grouped.freeBytes += 1;
    assert(computeDeepMsaPlan(grouped).fits);
    grouped.ccMajor = 7;
    assert(!computeDeepMsaPlan(grouped).fits);
    grouped.ccMajor = 8; grouped.fast = false;
    assert(!computeDeepMsaPlan(grouped).fits);
    grouped.fast = true; grouped.freeBytes = grouped.shortPairRoom = 40e9;
    const auto plenty = computeDeepMsaPlan(grouped);
    grouped.chaiGroupedHalf = false;
    const auto oldPlenty = computeDeepMsaPlan(grouped);
    assert(plenty.fits && plenty.needBytes == legacy.needBytes && plenty.leftBytes == oldPlenty.leftBytes);
    assert(plenty.deepMsaFloor == oldPlenty.deepMsaFloor && plenty.clampRem == oldPlenty.clampRem);

    // Mol-1 1000t shallow (rows=1024) untouched
    auto shallow = m762;
    shallow.n = 1000; shallow.rawRows = 1024;
    const auto rSh = computeDeepMsaPlan(shallow);
    assert(!rSh.applies && rSh.fits && !rSh.clampShortPair && rSh.deepMsaFloor == 0);
  }

  // 10. Edge cases.
  {
    auto negPass = makeFixture(35846ULL, 4250000000.0);
    negPass.lastPass = -1;
    const auto rNeg = computeDeepMsaPlan(negPass);
    assert(rNeg.maxDeep == 16384 && !rNeg.fits);

    auto exactOrd = makeFixture(95978ULL, 10e9);
    const double pair = 352.0 * 352 * 256 * 4;
    const double msa = 16384.0 * 352 * 131 * 4;
    const double operands = 2.0 * 16384 * 352 * 32 * 2;
    exactOrd.pendingBytes = 0;
    exactOrd.shortPairRoom = msa + operands + 6.0 * pair;
    exactOrd.pendingCache = 12345.0;
    const auto rEq = computeDeepMsaPlan(exactOrd);
    assert(rEq.fits && !rEq.clampShortPair && rEq.deepMsaFloor == (size_t)(operands + 6.0 * pair) + 12345);

    auto deepNegLeft = makeFixture(95978ULL, 10e9);
    deepNegLeft.shortPairRoom = 0;
    const auto rClamp1 = computeDeepMsaPlan(deepNegLeft);
    assert(rClamp1.fits && rClamp1.clampShortPair && rClamp1.clampRem == 1);

    auto msaFree = makeFixture(35846ULL, 10e9);
    msaFree.hasMsaBlocks = false;
    msaFree.outerCh = 0;
    const auto rFree = computeDeepMsaPlan(msaFree);
    assert(rFree.applies && rFree.fits && near(rFree.opmPeakBytes, 0.0));

    auto paired = makeFixture(35846ULL, 10e9);
    paired.msaPairedBits = true;
    const auto rUnpaired = computeDeepMsaPlan(makeFixture(35846ULL, 10e9));
    const auto rPaired = computeDeepMsaPlan(paired);
    assert(near(rPaired.mandatoryBytes - rUnpaired.mandatoryBytes, 16384.0 * 352 * 4));

    DeepMsaInputs chaiCap;
    chaiCap.n = 256; chaiCap.C = 128; chaiCap.Cm = 64; chaiCap.outerCh = 32;
    chaiCap.rawRows = 20000; chaiCap.numMsa = 1024; chaiCap.chai = true;
    chaiCap.hasMsaBlocks = true; chaiCap.fast = true; chaiCap.freeBytes = 50e9; chaiCap.shortPairRoom = 50e9;
    assert(computeDeepMsaPlan(chaiCap).rows == CHAI_MSA_DEPTH);

    auto lowNumMsa = makeFixture(35846ULL, 1.0);
    lowNumMsa.numMsa = 512;
    assert(!computeDeepMsaPlan(lowNumMsa).applies && computeDeepMsaPlan(lowNumMsa).fits);
  }

  // 11. BF16 t.msa (in.msa16): halves t.msa bytes (rows * n * Cm * 2 savings) while keeping int/mask/del unchanged.
  {
    DeepMsaInputs m = makeFixture(35846ULL, 20.0e9);
    m.n = 1234; m.C = 448; m.Cm = 192; m.outerCh = 32;
    m.rawRows = 16384; m.numMsa = 1024; m.pairMixer = true;
    m.ccMajor = 8; m.cc = 80;
    m.freeBytes = 16.0e9; m.shortPairRoom = 14.0e9;
    m.msa16 = false;
    const auto r32 = computeDeepMsaPlan(m);
    assert(!r32.fits);
    m.msa16 = true;
    const auto r16 = computeDeepMsaPlan(m);
    const double savedMol1 = 16384.0 * 1234 * 192 * 2.0;  // 7,763,566,592 B (~7.76 GB)
    assert(near(r32.mandatoryBytes - r16.mandatoryBytes, savedMol1));
    assert(r16.fits);

    DeepMsaInputs c;
    c.n = 600; c.C = 128; c.Cm = 64; c.outerCh = 32;
    c.rawRows = 16384; c.numMsa = 1024; c.chai = true;
    c.hasMsaBlocks = true; c.fast = true; c.pair16 = true;
    c.ccMajor = 8; c.cc = 80; c.freeBytes = 15.0e9; c.shortPairRoom = 13.0e9;
    const auto c32 = computeDeepMsaPlan(c);
    c.msa16 = true;
    const auto c16 = computeDeepMsaPlan(c);
    assert(near(c32.mandatoryBytes - c16.mandatoryBytes, 16384.0 * 600 * 64 * 2.0));
  }

  std::cout << "test_deep_msa_plan PASS (LF_OPM8_SM89=" << LF_OPM8_SM89
            << ", LF_MSA80=" << LF_MSA80
            << ", draw_drift_checks=" << checked << ")\n";
  return 0;
}

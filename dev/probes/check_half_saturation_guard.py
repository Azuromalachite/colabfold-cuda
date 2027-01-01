#!/usr/bin/env python3
"""Check a bitwise half-precision saturation guard against every input it can see.

A guard of the shape `(u & 0x7FFF) + K` sets bit 15 exactly when a 16-bit float
exceeds some bound, and it is cheap enough that kernels use it per element. It is
also the kind of predicate a handful of synthetic cases cannot settle: what breaks
one is NaN payloads, both infinities, the bound itself, its negation, and
subnormals, and a short case list usually covers two of them.

The input space is 65,536 values, so it does not need sampling. This enumerates it
for the scalar guard, and enumerates the packed `half2` form as 65,536 pairs, which
is 131,072 lane checks covering every pattern in each lane.

  check_half_saturation_guard.py                         # E4M3's 448.0, asserted
  check_half_saturation_guard.py --bound 240 --report    # another bound, K derived
  check_half_saturation_guard.py --addend 0x2100 --bound 447.9 --report

Only the E4M3 pair is asserted; any other bound or addend needs --report and exits 1
without it, so a custom run cannot be mistaken for a passing assertion.

The derived K uses the largest finite half <= the bound, because the comparison is
strict: (_Float16)447.9 rounds up to 448, and a K from that pattern would let +-448
through -- the values a bound just under 448 exists to catch.

Pure Python: struct.unpack('<e', ...) reads the half, so there is no compiler and no
GPU in the way. Exit 0 when guard and reference agree everywhere; 1 on any
disagreement, with the first few printed as bits, value, guard, want.
"""
import argparse
import math
import struct

E4M3_BOUND, E4M3_ADDEND = 448.0, 0x20FF
EDGES = (0x5EFF, 0x5F00, 0x5F01, 0x7BFF, 0x7C00, 0x7E00, 0xDF00, 0xDF01, 0xFC00, 0x0001, 0x0000)


def half(bits):
    """The IEEE half that `bits` denotes."""
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def want_flag(bits, bound):
    """Whether a saturation guard must trip on `bits`: NaN, either infinity, or |x| > bound."""
    x = half(bits)
    if math.isnan(x) or math.isinf(x):
        return True
    return abs(x) > bound


def derive_addend(bound):
    """K for `bound`, taken from the largest finite half that does not exceed it."""
    best = None
    for bits in range(0x7C00):            # finite magnitudes only, sign clear
        if half(bits) <= bound:
            best = bits if best is None or half(bits) > half(best) else best
    if best is None:
        raise SystemExit(f"no finite half is <= {bound!r}; pick a larger bound.")
    return 0x8000 - best - 1


def check_scalar(addend, bound, show):
    bad = flagged = nans = infs = 0
    for u in range(0x10000):
        want = want_flag(u, bound)
        if want:
            flagged += 1
            x = half(u)
            nans += math.isnan(x)
            infs += math.isinf(x)
        if ((((u & 0x7FFF) + addend) & 0x8000) != 0) != want:
            if bad < show:
                print(f"  MISMATCH bits=0x{u:04X} value={half(u)!r} want={want}")
            bad += 1
    print(f"scalar: patterns=65536 flagged={flagged} (nan={nans} inf={infs}) "
          f"mismatches={bad} {'FAIL' if bad else 'PASS'}")
    return bad


def check_packed(addend, bound, show):
    """The half2 form, as two independent 16-bit fields.

    Pairing u with 0xFFFF-u puts every pattern in each lane across the 65,536 pairs.
    The lanes cannot contaminate each other while 0x7FFF + K <= 0xFFFE, since the low
    lane's carry then stops inside its own field; that bound is checked, not assumed.
    """
    carry_free = (0x7FFF + addend) <= 0xFFFE
    packed_k = (addend << 16) | addend
    bad = 0
    for u in range(0x10000):
        lo, hi = u, 0xFFFF - u
        r = (((hi << 16) | lo) & 0x7FFF7FFF) + packed_k
        for bits, got in ((lo, (r & 0x8000) != 0), (hi, (r & 0x80000000) != 0)):
            if got != want_flag(bits, bound):
                if bad < show:
                    print(f"  PACKED MISMATCH lane bits=0x{bits:04X} value={half(bits)!r}")
                bad += 1
    print(f"packed: pairs=65536 lane_checks=131072 mismatches={bad} "
          f"{'FAIL' if bad else 'PASS'}   (0x7FFF+K = 0x{0x7FFF + addend:04X} "
          f"{'<=' if carry_free else '>'} 0xFFFE, lanes {'independent' if carry_free else 'NOT independent'})")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bound", type=float, default=E4M3_BOUND, help="the bound |x| must not exceed")
    ap.add_argument("--addend", type=lambda s: int(s, 0), default=None,
                    help="the guard's addend; derived from --bound when omitted")
    ap.add_argument("--report", action="store_true", help="print results and assert nothing")
    ap.add_argument("--show", type=int, default=8, help="how many mismatches to print")
    args = ap.parse_args()

    addend = args.addend if args.addend is not None else derive_addend(args.bound)
    print(f"guard: (u & 0x7FFF) + 0x{addend:04X}, bit 15 set iff |x| > {args.bound:g}")
    for bits in EDGES:
        flag = (((bits & 0x7FFF) + addend) & 0x8000) != 0
        print(f"  0x{bits:04X}  {half(bits)!r:<12} guard={int(flag)}")

    bad = check_scalar(addend, args.bound, args.show)
    bad += check_packed(addend, args.bound, args.show)

    if args.report:
        return
    if args.bound != E4M3_BOUND or addend != E4M3_ADDEND:
        raise SystemExit("Nothing is asserted for a custom guard: re-run with --report.")
    if bad:
        raise AssertionError(
            f"the guard (u & 0x7FFF) + 0x{addend:04X} disagrees with |x| > {args.bound:g}; "
            "if the new behaviour is right, update E4M3_BOUND/E4M3_ADDEND and the caller together.")
    print("\nok: the E4M3 guard holds on all 65,536 half patterns, scalar and packed.")


if __name__ == "__main__":
    main()

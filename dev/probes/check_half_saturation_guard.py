#!/usr/bin/env python3
"""Check a bitwise half-precision saturation guard against every input it can see.

A guard of the shape `(u & 0x7FFF) + K` sets bit 15 exactly when a 16-bit float
exceeds some bound, and it is cheap enough that kernels use it per element. It is
also the kind of predicate a handful of synthetic cases cannot settle: the classes
that break one are NaN payloads, both infinities, the bound itself, its negation,
and subnormals, and a 7-case test usually covers two of them.

The input space is 65,536 values, so it does not need sampling at all. This
enumerates it and compares the guard against a reference computed in float.

  check_half_saturation_guard.py                         # E4M3's 448.0, asserted
  check_half_saturation_guard.py --bound 240 --report    # another bound, K derived
  check_half_saturation_guard.py --addend 0x2100 --bound 447.9 --report

Only the E4M3 pair is asserted; any other bound or addend needs --report and
exits 1 without it, so a custom run cannot be mistaken for a passing assertion.
The derived K uses the largest finite half <= the bound, because the comparison
is strict: (_Float16)447.9 rounds up to 448, and a K from that pattern would let
+-448 through -- the values a bound just under 448 exists to catch.

It needs a C++17 compiler with `_Float16` and no GPU. Exit 0 when the guard and the
reference agree on all 65,536 patterns; 1 on any disagreement, with the first few
printed as `bits`, `value`, `guard`, `want`.
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

# (bound, addend): the guard `(u & 0x7FFF) + addend` must set bit 15 iff |half(u)| > bound.
E4M3_BOUND, E4M3_ADDEND = 448.0, 0x20FF

SOURCE = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
int main() {
  long bad = 0, flagged = 0, nans = 0, infs = 0;
  for (uint32_t u = 0; u <= 0xFFFFu; ++u) {
    uint16_t bits = (uint16_t)u;
    _Float16 h; std::memcpy(&h, &bits, 2);
    float x = (float)h;
    bool guard = (((u & 0x7FFFu) + (uint32_t)%(ADDEND)d) & 0x8000u) != 0;
    bool want;
    if (std::isnan(x))      { want = true; ++nans; }
    else if (std::isinf(x)) { want = true; ++infs; }
    else                    { want = std::fabs(x) > %(BOUND)af; }
    if (want) ++flagged;
    if (guard != want) {
      if (bad < 8) std::printf("  MISMATCH bits=0x%%04X value=%%.9g guard=%%d want=%%d\n",
                               bits, x, (int)guard, (int)want);
      ++bad;
    }
  }
  std::printf("patterns=65536 flagged=%%ld (nan=%%ld inf=%%ld) mismatches=%%ld %%s\n",
              flagged, nans, infs, bad, bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
"""

EDGES = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>
int main() {
  const uint16_t v[] = {0x5EFF,0x5F00,0x5F01,0x7BFF,0x7C00,0x7E00,0xDF00,0xDF01,0xFC00,0x0001,0x0000};
  for (uint16_t b : v) {
    _Float16 h; std::memcpy(&h, &b, 2);
    std::printf("  0x%%04X  %%-12.6g guard=%%d\n", b, (float)h,
                (int)((((uint32_t)b & 0x7FFFu) + (uint32_t)%(ADDEND)d) & 0x8000u ? 1 : 0));
  }
  return 0;
}
"""


def run(src, tmp, name, cxx):
    cpp, exe = Path(tmp) / (name + ".cpp"), Path(tmp) / name
    cpp.write_text(src)
    build = subprocess.run([cxx, "-std=c++17", "-O2", "-o", str(exe), str(cpp)],
                           capture_output=True, text=True, timeout=300)
    if build.returncode != 0:
        raise SystemExit(f"{cxx} could not build the probe (needs _Float16):\n{build.stderr}")
    got = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    return got.stdout, got.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bound", type=float, default=E4M3_BOUND, help="the bound |x| must not exceed")
    ap.add_argument("--addend", type=lambda s: int(s, 0), default=None,
                    help="the guard's addend; derived from --bound when omitted")
    ap.add_argument("--cxx", default="g++", help="the C++17 compiler to use")
    ap.add_argument("--report", action="store_true", help="print results and assert nothing")
    args = ap.parse_args()

    if shutil.which(args.cxx) is None:
        raise SystemExit(f"{args.cxx} is not on PATH; this probe needs a C++17 compiler (no GPU).")

    addend = args.addend
    if addend is None:
        # The guard carries into bit 15 when (u & 0x7FFF) > bound's pattern, so
        # addend = 0x8000 - (pattern of the bound) - 1.
        #
        # The pattern must be the LARGEST FINITE HALF <= bound, not the nearest.
        # (_Float16)447.9 rounds up to 448, whose pattern would let the guard pass
        # +-448 itself -- the two values a bound just under 448 exists to catch.
        # So walk down while the half exceeds the bound. Reported by PLUMB on #2215.
        src = ("#include <cstdio>\n#include <cstdint>\n#include <cstring>\n"
               "int main(){ double want = %a; _Float16 h=(_Float16)want; uint16_t b;"
               "std::memcpy(&b,&h,2); b &= 0x7FFFu;"
               "while (b > 0) { _Float16 t; std::memcpy(&t,&b,2);"
               "  if ((double)t <= want) break; --b; }"
               "std::printf(\"%%u\\n\",(unsigned)b);}\n") % args.bound
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = run(src, tmp, "pat", args.cxx)
        addend = 0x8000 - int(out.strip()) - 1

    subs = {"ADDEND": addend, "BOUND": args.bound}
    print(f"guard: (u & 0x7FFF) + 0x{addend:04X}, bit 15 set iff |x| > {args.bound:g}")
    with tempfile.TemporaryDirectory() as tmp:
        edges, _ = run(EDGES % subs, tmp, "edges", args.cxx)
        print(edges, end="")
        out, rc = run(SOURCE % subs, tmp, "all", args.cxx)
    print(out, end="")

    if args.report:
        return
    if args.bound != E4M3_BOUND or addend != E4M3_ADDEND:
        raise SystemExit("Nothing is asserted for a custom guard: re-run with --report.")
    if rc != 0:
        raise AssertionError(
            f"the guard (u & 0x7FFF) + 0x{addend:04X} disagrees with |x| > {args.bound:g}; "
            "if the new behaviour is right, update E4M3_BOUND/E4M3_ADDEND and the caller together.")
    print(f"\nok: the E4M3 guard holds on all 65,536 half patterns.")


if __name__ == "__main__":
    main()

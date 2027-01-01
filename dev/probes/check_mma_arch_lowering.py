#!/usr/bin/env python3
"""Check which SASS a tensor-core MMA is given on each architecture.

A `mma.sync` that `ptxas` accepts is not always the instruction you asked for. The
signed INT4 contraction is the case that prompted this: sm_86 and sm_89 each get one
native `IMMA.16864.S4.S4`, while sm_90 is given two `IMMA.16832.S8.S8` -- INT8, half
the K apiece. That is numerically right, since S4 values fit in S8 and two k=32 steps
sum to the k=64 contraction, and it is silent: no warning, no note, exit 0. A kernel
carried to an architecture that lowers its MMA produces correct output, a flat or
negative A/B, and no diagnostic naming the cause.

Run it before planning work around an MMA on a card you have not measured. It needs
`nvcc` and `cuobjdump` but no GPU, so it answers in under a minute what a build would
answer in twenty.

  check_mma_arch_lowering.py                      # the INT4 case, asserted
  check_mma_arch_lowering.py --report             # print the table, assert nothing
  check_mma_arch_lowering.py --arch 75 80 89      # other targets
  check_mma_arch_lowering.py --mma m16n8k32.row.col.s32.s8.s8.s32 --operands 4 2 --report
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# (mma shape, A registers, B registers) -> what each architecture is documented to emit.
INT4_MMA = "m16n8k64.row.col.s32.s4.s4.s32"
INT4_EXPECTED = {86: ("IMMA.16864.S4.S4", 1), 89: ("IMMA.16864.S4.S4", 1), 90: ("IMMA.16832.S8.S8", 2)}

SOURCE = """
__global__ void probe(int* out, const unsigned* a, const unsigned* b) {{
  int d[4] = {{0, 0, 0, 0}};
  asm volatile("mma.sync.aligned.{mma} "
               "{{%0,%1,%2,%3}}, {{{aregs}}}, {{{bregs}}}, {{%0,%1,%2,%3}};\\n"
               : {outs}
               : {ins});
  out[threadIdx.x] = d[0];
}}
"""


def source_for(mma, a_count, b_count):
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(4))
    aregs = ",".join(f"%{4 + i}" for i in range(a_count))
    bregs = ",".join(f"%{4 + a_count + i}" for i in range(b_count))
    ins = ", ".join([f'"r"(a[{i}])' for i in range(a_count)]
                    + [f'"r"(b[{i}])' for i in range(b_count)])
    return SOURCE.format(mma=mma, aregs=aregs, bregs=bregs, outs=outs, ins=ins)


def emitted(mma, arch, a_count, b_count, keep):
    """Compile the bare instruction at one target; return (mnemonic, count) or None."""
    with tempfile.TemporaryDirectory() as tmp:
        cu, cubin = Path(tmp) / "probe.cu", Path(tmp) / "probe.cubin"
        cu.write_text(source_for(mma, a_count, b_count))
        build = subprocess.run(["nvcc", f"-arch=sm_{arch}", "-cubin", "-o", str(cubin), str(cu)],
                               capture_output=True, text=True, timeout=300)
        if build.returncode != 0:
            return None
        dump = subprocess.run(["cuobjdump", "-sass", str(cubin)],
                              capture_output=True, text=True, timeout=300)
        found = re.findall(r"\b[IH]MMA[A-Z0-9.]*", dump.stdout)
        if keep:
            (keep / f"probe-sm_{arch}.sass").write_text(dump.stdout)
        if not found:
            return ("(no MMA in SASS)", 0)
        names = sorted(set(found))
        return (names[0] if len(names) == 1 else " + ".join(names), len(found))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mma", default=INT4_MMA, help="the mma.sync shape after 'mma.sync.aligned.'")
    ap.add_argument("--operands", nargs=2, type=int, metavar=("A", "B"), default=(4, 2),
                    help="how many 32-bit registers the A and B fragments take")
    ap.add_argument("--arch", nargs="+", type=int, default=(80, 86, 89, 90),
                    help="compute capabilities to compile for, without 'sm_'")
    ap.add_argument("--report", action="store_true", help="print the table and assert nothing")
    ap.add_argument("--keep-sass", type=Path, help="write each target's full SASS to this directory")
    args = ap.parse_args()

    for tool in ("nvcc", "cuobjdump"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is not on PATH; this probe needs the CUDA toolkit (no GPU).")
    if args.keep_sass:
        args.keep_sass.mkdir(parents=True, exist_ok=True)

    print(f"mma.sync.aligned.{args.mma}")
    print(f"{'target':<10} {'emitted':<34} per contraction")
    results = {}
    for arch in args.arch:
        got = emitted(args.mma, arch, args.operands[0], args.operands[1], args.keep_sass)
        results[arch] = got
        shown = "does not compile" if got is None else got[0]
        count = "" if got is None else str(got[1])
        print(f"sm_{arch:<7} {shown:<34} {count}")

    if args.report:
        return
    if args.mma != INT4_MMA or tuple(args.operands) != (4, 2):
        raise SystemExit("\nNothing is asserted for a custom instruction: re-run with --report.")

    for arch, want in INT4_EXPECTED.items():
        if arch not in results:
            continue
        if results[arch] != want:
            raise AssertionError(
                f"sm_{arch}: expected {want[1]}x {want[0]}, got "
                f"{'no compile' if results[arch] is None else f'{results[arch][1]}x {results[arch][0]}'}. "
                "A toolchain change may have altered how this MMA is lowered; if the new behaviour is "
                "right, update INT4_EXPECTED and dev/README.md together.")
    checked = sorted(set(INT4_EXPECTED) & set(results))
    print(f"\nok: sm_{', sm_'.join(str(a) for a in checked)} lower this MMA as documented.")


if __name__ == "__main__":
    main()

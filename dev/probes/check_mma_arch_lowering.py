#!/usr/bin/env python3
"""Inspect the SASS emitted for a single matrix instruction, without a GPU.

Compare the signed INT4 example against observations on specific toolkits.
Use --report for an unmeasured target or another mma.sync instruction.

  python3 dev/probes/check_mma_arch_lowering.py
  python3 dev/probes/check_mma_arch_lowering.py --arch 89 90a 100a 120a
  python3 dev/probes/check_mma_arch_lowering.py --arch 75 80 89 --report
  python3 dev/probes/check_mma_arch_lowering.py --mma m16n8k32.row.col.s32.s8.s8.s32 --operands 4 2 --report
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

INT4_MMA = "m16n8k64.row.col.s32.s4.s4.s32"
INT4_EXPECTED = {
    **dict.fromkeys(("80", "86", "89"), ("IMMA.16864.S4.S4", 1)),
    **dict.fromkeys(("90", "90a", "100a", "120", "120a"), ("IMMA.16832.S8.S8", 2)),
}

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


def run_tool(command, arch):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{command[0]} timed out for sm_{arch}") from None
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip() or "no diagnostic")
        hint = " Check that cuobjdump supports the nvcc toolkit used." if command[0] == "cuobjdump" else ""
        raise SystemExit(f"{command[0]} failed for sm_{arch} (exit {result.returncode}).{hint}\n{detail}")
    return result.stdout


def emitted(mma, arch, a_count, b_count, keep):
    with tempfile.TemporaryDirectory() as tmp:
        cu, cubin = Path(tmp) / "probe.cu", Path(tmp) / "probe.cubin"
        cu.write_text(source_for(mma, a_count, b_count))
        run_tool(["nvcc", f"-arch=sm_{arch}", "-cubin", "-o", str(cubin), str(cu)], arch)
        sass = run_tool(["cuobjdump", "-sass", str(cubin)], arch)
        if keep:
            (keep / f"probe-sm_{arch}.sass").write_text(sass)
        if not sass.strip():
            raise SystemExit(f"cuobjdump returned empty output for sm_{arch}")
        found = re.findall(r"\b[IH]MMA[A-Z0-9.]*", sass)
        return (" + ".join(sorted(set(found))) or "(no IMMA or HMMA found)", len(found))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mma", default=INT4_MMA, help="the mma.sync shape after 'mma.sync.aligned.'")
    ap.add_argument("--operands", nargs=2, type=int, metavar=("A", "B"), default=(4, 2),
                    help="how many 32-bit registers the A and B fragments take")
    ap.add_argument("--arch", nargs="+", default=("80", "86", "89", "90"),
                    help="compute capabilities to compile for, without 'sm_'")
    ap.add_argument("--report", action="store_true", help="print results without comparing instruction counts")
    ap.add_argument("--keep-sass", type=Path, help="write each target's full SASS to this directory")
    args = ap.parse_args()

    for arch in args.arch:
        if not re.fullmatch(r"[0-9]{2,3}[af]?", arch):
            ap.error(f"expected a target such as 89 or 90a, got {arch!r}")
    if not args.report:
        if args.mma != INT4_MMA or tuple(args.operands) != (4, 2):
            ap.error("use --report for custom instructions or register counts")
        unknown = sorted(set(args.arch) - INT4_EXPECTED.keys())
        if unknown:
            ap.error("no recorded expectation for " + ", ".join(unknown) + ". Use --report.")
    for tool in ("nvcc", "cuobjdump"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is missing from PATH. Install the CUDA toolkit. No GPU is needed.")
    if args.keep_sass:
        args.keep_sass.mkdir(parents=True, exist_ok=True)

    print(f"mma.sync.aligned.{args.mma}")
    print(f"{'target':<10} {'emitted':<34} per contraction")
    mismatches = []
    for arch in dict.fromkeys(args.arch):
        name, count = emitted(args.mma, arch, *args.operands, args.keep_sass)
        print(f"sm_{arch:<7} {name:<34} {count}")
        if not args.report and (name, count) != INT4_EXPECTED[arch]:
            want, number = INT4_EXPECTED[arch]
            mismatches.append(f"sm_{arch} expected {number}x {want}, found {count}x {name}")
    if mismatches:
        raise SystemExit("\n".join(mismatches))
    if not args.report:
        print("Matched " + ", ".join("sm_" + a for a in dict.fromkeys(args.arch)))


if __name__ == "__main__":
    main()

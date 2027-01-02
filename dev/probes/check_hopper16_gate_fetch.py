#!/usr/bin/env python3
"""Replay Hopper16 gate addresses and prefetch/fallback selection on the host."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from check_hopper16_masks import excerpt
from host_cxx import compiler_command, compiler_flags


HERE = Path(__file__).resolve().parent
READ = re.compile(r"\*reinterpret_cast<const (uint[24])\*>\(([^\n]+)\)(?=;)")
FP16_TAIL = re.compile(r"(?m)^( +)lanes4x4w\(tig, gw\);\n#pragma unroll\n\1for \(int et[^\n]+\n.*?^\1}", re.S)


def extract(common):
    prefetch = excerpt(common, "struct GPre4x4 {", "\n  return r;\n}")
    output = excerpt(common, "FL90_DEVI void writeOut4x4(", "\n}\n")
    live = excerpt(output, "  const bool live = row0 + wg", ";")
    gated = excerpt(output, "    if constexpr (GATED == 2) {", "    } else if constexpr (GATED == 1) {")
    query = excerpt(output, "\n    const int i = qOff + warp", ";")
    gate_read = gated.removeprefix("    if constexpr (GATED == 2) {\n")
    gate_read = gate_read[:gate_read.index("      lanes4x4w(tig, r);")]
    gate_read = gate_read.replace("      uint32_t r[4];\n", "", 1)
    fp8_math = excerpt(gate_read, "          gw = lanes4x4(tig", "\n        } else {")
    gate_read = gate_read.replace(fp8_math, "          return words(gw);\n        } else {", 1)
    gate_read, fp16_paths = FP16_TAIL.subn(r"\1return {gw[0], gw[1], gw[2], gw[3]};", gate_read)
    if fp16_paths != 2:
        raise ValueError(f"expected two FP16 gate paths, found {fp16_paths}")
    fallback = "\n".join((
        "template <bool APPROX, int DQK>",
        "Words demand(const Params& p, int row0, int wg, int h, int qOff, int warp, int g, int tig,",
        "             int side, const GPre4x4* gp) {",
        live, query, gate_read, "}",
    ))
    result, reads = READ.subn(r"load<\1>(p, \2)", prefetch + "\n\n" + fallback)
    if reads != 5:
        raise ValueError(f"expected five gate vector reads, found {reads}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="")
    args = parser.parse_args()
    try:
        source = args.repo / "af3/src/flash90_4x4_common.cuh"
        lifted = extract(source.read_text())
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-gate-fetch-") as directory:
        work = Path(directory)
        (work / "gate_fetch.inc").write_text(lifted)
        binary = work / "gate_fetch"
        for byte_mode, prefetch, d16 in ((1, 1, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1), (0, 1, 1)):
            subprocess.run([*compiler, *flags, "-std=c++17", "-O2", "-Wno-unknown-pragmas",
                            f"-DLF_Q16_BYTES={byte_mode}", f"-DLF_FL16_GPRE={prefetch}", f"-I{work}",
                            f"-DLF_BILINEAR_QK_D16={d16}", str(HERE / "hopper16_gate_fetch_cases.cpp"), "-o", str(binary)],
                           check=True, timeout=45)
            subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()

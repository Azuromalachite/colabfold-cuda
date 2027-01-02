#!/usr/bin/env python3
"""Check Hopper16 FP16 tail stores and lane order on the host."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import excerpt
from host_cxx import compiler_command, compiler_flags

HERE = Path(__file__).resolve().parent


def output_store(source):
    function = excerpt(source, "FL90_DEVI void writeOut4x4(", "\n}\n")
    row = excerpt(function, "  const bool live = row0 + wg", ";")
    query = excerpt(function, "\n    const int i = qOff + warp", ";")
    store = excerpt(function, "      const uint32_t s01 =", " = out4;")
    assignment = "*reinterpret_cast<uint4*>("
    if store.count(assignment) != 1 or not store.endswith(" = out4;"):
        raise ValueError("expected one ungated FP16 vector store")
    store = store.replace(assignment, "recordStore(reinterpret_cast<uint4*>(")
    store = store.removesuffix(" = out4;") + ", out4);\n      }"
    return "\n".join((row, query, store, ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined")
    args = parser.parse_args()
    src = args.repo / "af3/src"
    try:
        common = (src / "flash90_4x4_common.cuh").read_text()
        unit = (src / "flash90_4x4_16_tu.cu").read_text()
        lane = excerpt(unit, "  const int warp = (tid >>", ";")
        store = output_store(common)
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    flags = compiler_flags(compiler)
    if args.sanitize:
        flags += [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"]
    with tempfile.TemporaryDirectory(prefix="hopper16-output-tail-") as directory:
        work = Path(directory)
        (work / "output_lanes.inc").write_text(lane + "\n")
        (work / "output_store.inc").write_text(store)
        binary = work / "output_tail"
        subprocess.run([*compiler, *flags, "-std=c++17", "-O2", f"-I{work}",
                        str(HERE / "hopper16_output_tail_cases.cpp"), "-o", str(binary)],
                       check=True, timeout=45)
        subprocess.run([str(binary)], check=True, timeout=20)


if __name__ == "__main__":
    main()

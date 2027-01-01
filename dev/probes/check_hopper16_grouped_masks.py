#!/usr/bin/env python3
"""Compare the Hopper16 grouped metadata writer with the legacy mask reader."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import compiler_command, compiler_flags, excerpt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1], help="source checkout to test")
    parser.add_argument("--sanitize", default="", help="optional C++ sanitizers such as undefined or address,undefined")
    args = parser.parse_args()
    src = args.repo / "af3" / "src"
    try:
        reader = (src / "flash90_4x4_16_tu.cu").read_text()
        common = (src / "flash90_4x4_common.cuh").read_text()
        producer = (src / "flash90_seer_wide_tu.cu").read_text()
        end = "\n#else\n  (void)qkvg; (void)n; (void)rows;"
        wide = excerpt(producer, "__global__ void __launch_bounds__(256, 4) seerGated16MeanMaskK(", end)
        fragments = {
            "mask_reader.inc": excerpt(reader, "  auto getItemMask =", "\n  };") + "\n",
            "groups.inc": excerpt(common, "struct Wide16Groups {", "\n};") + "\n",
            "layout.inc": excerpt(wide, "  uint64_t* itemMask =", "\n")
                          + excerpt(wide, "  const size_t maskBase =", "\n"),
            "group_writer.inc": excerpt(wide, "#if LF_FL16_SEER_GROUPS\n  // The row pin is shared", end)[:-len(end)] + "\n",
        }
        compiler = compiler_command()
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sdk = compiler_flags(compiler)
    sanitizers = [f"-fsanitize={args.sanitize}", "-fno-sanitize-recover=all"] if args.sanitize else []
    with tempfile.TemporaryDirectory(prefix="hopper16-grouped-masks-") as temp:
        work = Path(temp)
        for name, contents in fragments.items():
            (work / name).write_text(contents)
        binary = work / "check_hopper16_grouped_masks"
        subprocess.run([*compiler, *sdk, *sanitizers, "-std=c++17", "-O2", f"-I{work}",
                        str(HERE / "hopper16_grouped_mask_cases.cpp"), "-o", str(binary)],
                       check=True, timeout=45)
        subprocess.run([str(binary)], check=True, timeout=60)


if __name__ == "__main__":
    main()

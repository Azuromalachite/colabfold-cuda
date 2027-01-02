#!/usr/bin/env python3
"""Check the sparse-attention command-line and served-job policy without CUDA.

Run from any directory with Python 3 and a C++17 compiler (`CXX`, default `c++`).
"""

from pathlib import Path
import subprocess
import tempfile

from check_hopper16_masks import compiler_command, compiler_flags


ROOT = Path(__file__).resolve().parents[2]


def section(source, start, end):
    first = source.index(start)
    return source[first:source.index(end, first)]


def check(binary, args, code, output="", diagnostic=""):
    result = subprocess.run([binary, *args], capture_output=True, text=True, timeout=10)
    if (result.returncode != code or result.stdout.strip() != output
            or (diagnostic and diagnostic not in result.stderr)):
        raise AssertionError(f"{args}: expected ({code}, {output!r}, {diagnostic!r}), "
                             f"got ({result.returncode}, {result.stdout!r}, {result.stderr!r})")


def main():
    source = (ROOT / "af3/src/common.cuh").read_text()
    settings = section(source, "struct ProcessSettings {", '#include "hacc.h"')
    parser = section(source, "#ifndef LF_HOPPER_FP8_DEFAULT", "// The named scratch")
    driver = r'''
int main(int argc, char** argv) {
  const char* job = argc >= 3 && !strcmp(argv[1], "job") ? argv[2] : nullptr;
  if (job) {
    argc -= 2;
    argv += 2;
  }
  processSettings(argc, argv);
  if (job) printf("%d ", jobPrecisionFlag(job, proc().f32));
  printf("%d %d", proc().approx, sparseAllowed());
  for (int i = 1; i < argc; ++i) printf(" %s", argv[i]);
  putchar('\n');
}
'''
    with tempfile.TemporaryDirectory(prefix="sparse-process-flags-") as tmp:
        temp = Path(tmp)
        cpp = temp / "flags.cpp"
        binary = temp / "flags"
        cpp.write_text("#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
                       + f'#include "{ROOT}/af3/src/host_once.h"\n'
                       + settings + "\n"
                       + "bool fp8Tensor() { return false; }\n"
                       + "bool fp8Asked90() { return false; }\n"
                       + "int ccOf() { return 80; }\n"
                       + "namespace lf { void canonicalWeightsArgs(int&, char**) {} }\n"
                       + parser + driver)
        compiler = compiler_command()
        subprocess.run([*compiler, *compiler_flags(compiler), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        str(cpp), "-o", str(binary)], check=True, timeout=30)

        for level in range(3):
            check(binary, [f"--approx={level}"], 0, f"{level} 0")
        for args in (["--spatt", "--approx=2"], ["--approx=2", "--spatt"]):
            check(binary, [*args, "input"], 0, "2 1 input")
        for args in (["--spatt"], ["--approx", "--spatt"], ["--spatt", "--approx=0"]):
            check(binary, args, 2, diagnostic="--spatt needs --approx=2")
        check(binary, ["--spatt", "--approx=2", "--f32"], 2, diagnostic="takes no approximation")

        for args in (["--approx=2", "--spatt", "--server=unused"],
                     ["--server=unused", "--spatt", "--approx=2"]):
            check(binary, args, 0, "0 0 " + " ".join(args))
        check(binary, ["job", "--spatt", "--approx=2"], 0, "-1 2 0",
              diagnostic="this server folds with dense attention")
        check(binary, ["job", "--spatt", "--approx=2", "--spatt"], 0, "1 2 1")

    print("Sparse-attention process flags: host checks passed")


if __name__ == "__main__":
    main()

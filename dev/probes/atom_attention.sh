#!/usr/bin/env bash
# Run from the H100A checkout. Arguments are counts of 32-query subsets per sample.
# ATOM_PAIR=1 compares ordinary and two-head attention with both bias formats.
# ATOM_WINDOW=1 compares gather and consecutive windows with FP32 and BF16 bias.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
python3 - >"$d/attention.cuh" <<'PY'
from pathlib import Path
import os, re, subprocess

src = Path("af3/src")
for name in ("mma16816", "pack2", "cpAsync16", "cpCommit", "cpWait", "ldsm4", "ldsm4t", "sigmH"):
    code = (src / ("common.cuh" if name == "sigmH" else "flash.cuh")).read_text()
    print(re.search(r"^[^\n]*__device__ __forceinline__ [^\n]* " + name + r"\(.*?\n}", code, re.M | re.S).group())

code = (src / "atom.cuh").read_text()
start = code.rindex("template <int D", 0, code.index("\natomAttentionMMA("))
base = code[start:code.index("\n}", code.index("\natomAttentionMMA(")) + 2]
if ref := os.environ.get("ATOM_REF"):
    old = subprocess.check_output(["git", "show", ref + ":af3/src/atom.cuh"], text=True)
    pos = old.index("\natomAttentionMMA(")
    print(old[old.rindex("template <int D", 0, pos):old.index("\n}", pos) + 2].replace("atomAttentionMMA", "reference"))
else:
    print(base.replace("atomAttentionMMA", "reference"))
print(base)

# Separate the shared-memory permutation from the sample grid and K/V waits.
assert "constexpr int shift = FIVE ? 1 : 0;" in base
assert "constexpr bool split = FIVE;" in base
swizzle = base.replace("constexpr int shift = FIVE ? 1 : 0;", "constexpr int shift = 1;")
print(swizzle.replace("atomAttentionMMA", "swizzleOnly"))
print(base.replace("constexpr bool split = FIVE;", "constexpr bool split = false;")
          .replace("atomAttentionMMA", "groupBias"))
if os.environ.get("ATOM_PAIR") == "1":
    print("#define CHECK_ATOM_PAIR")
    print("namespace tc5a { inline auto encoder() { return cuTensorMapEncodeTiled; }")
    code = (src / "flash_tc5.cuh").read_text()
    start = code.index("inline CUtensorMap map3(")
    print(code[start:code.index("\n}", start) + 2].replace("lfExit(1)", "exit(1)"))
    print("}")
PY
flags=(-O3)
if [[ ${ATOM_PAIR:-0} == 1 ]]; then flags=(-O1 -lcuda); fi
nvcc -arch=sm_90a --use_fast_math -std=c++17 -I"$d" dev/probes/atom_attention.cu "${flags[@]}" -o "$d/probe"
if (( !$# )); then set -- 66 98 132 198; fi
for n in "$@"; do "$d/probe" "$n"; done

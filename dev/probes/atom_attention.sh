#!/usr/bin/env bash
# Run from the H100A checkout. Arguments are counts of 32-query subsets per sample.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
python3 - >"$d/attention.cuh" <<'PY'
from pathlib import Path
import re

src = Path("af3/src")
for name in ("mma16816", "pack2", "cpAsync16", "cpCommit", "cpWait", "ldsm4", "ldsm4t", "sigmH"):
    code = (src / ("common.cuh" if name == "sigmH" else "flash.cuh")).read_text()
    print(re.search(r"^[^\n]*__device__ __forceinline__ [^\n]* " + name + r"\(.*?\n}", code, re.M | re.S).group())

code = (src / "atom.cuh").read_text()
start = code.rindex("template <int D", 0, code.index("\natomAttentionMMA("))
base = code[start:code.index("\n}", code.index("\natomAttentionMMA(")) + 2]
print(base)

def replace(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)

# Retain the original subset/sample calculation after permuting the CTA index.
grouped = replace(base, "int s = blockIdx.x,", "int s = blockIdx.x / 5 + blockIdx.x % 5 * subsets,")
for i, kernel in enumerate((base, grouped)):
    a = kernel.index("#pragma unroll")
    b = kernel.index("  int q0", a)
    loop = replace(kernel[a:b], "    cpAsync16(Ks", "    if (!pass) cpAsync16(Ks")
    loop = replace(loop, "    cpAsync16(Vs", "    else cpAsync16(Vs")
    # Wait only for K before QK. Both warps must finish staging V before PV.
    split = kernel[:a] + "#pragma unroll\n  for (int pass=0; pass<2; ++pass) {\n" + loop + "  }\n" + kernel[b:]
    split = replace(split, "cpWait<0>();", "cpWait<1>();")
    split = replace(split, "  uint32_t vb0", "  cpWait<0>();\n  __syncthreads();\n  uint32_t vb0")
    print(replace(split, "atomAttentionMMA", "groupSplit" if i else "splitKV"))
print(replace(grouped, "atomAttentionMMA", "groupBias"))
PY
nvcc -arch=sm_90a -O3 --use_fast_math -std=c++17 -I"$d" dev/probes/atom_attention.cu -o "$d/probe"
if (( !$# )); then set -- 66 98 132 198; fi
for n in "$@"; do "$d/probe" "$n"; done

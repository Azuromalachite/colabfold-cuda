#!/usr/bin/env bash
# Compile just the two atom blocks. Pass one or more atom counts to override the sweep.
# ATOM_TILE=80 or 96 forces a particular transposed kernel outside automatic dispatch.
# ATOM_SPLIT=112 runs the experimental QKV channel split at the selected width.
# ATOM_GROUP=adjacent|direct|linear|grid compares 64-row schedules with five samples.
# ATOM_GROUP=qkv2 compares one and two resident 64-row QKV blocks on PCIe.
# ATOM_GROUP=qkvfold isolates the specialization for full and half tiles after the residual add.
# ATOM_GROUP=qkv2t uses the transposed 80-row kernel as the control.
# ATOM_GROUP=partial masks the last tile of each sample independently.
# ATOM_GROUP=aligned|stripe|tail|offset|combined|transposed|bundle compares transposed 80/96-row schedules.
# ATOM_CHAIN=1 times a projected FFN followed by residual QKV, with and without a mask.
# Add ATOM_CARRY80=1 to compare the bundled residual against grouped 64-row tiles.
# Add ATOM_FINISH=1 to check final encoder and decoder updates against separate adds.
# Add ATOM_ROTATE=1 to cycle over six input and conditioning sets.
# ATOM_FFN_REF=<git revision> isolates the folded 80-row FFN against an earlier kernel.
# ATOM_CHECK=1 skips timing and compares eight paths over six input sets to the 64-row reference.
set -eu
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
{
  echo 'namespace tc5a { inline auto encoder(){return cuTensorMapEncodeTiled;}'
  sed -n '/^inline CUtensorMap map3(/,/^}/p' af3/src/flash_tc5.cuh
  echo '}'
} >"$d/helpers.cuh"
sed -e 's@../../ef2/src/atomffn90.cuh@atomffn90.cuh@' \
    -e 's/static const int tOn = .*;/const int tOn = arm ? tileMode : 0;/' \
    af3/src/atomffn90ln.cuh >"$d/ln.cuh"
test "$(grep -c 'tOn = arm' "$d/ln.cuh")" -eq 2
if [[ -n ${ATOM_FFN_REF:-} ]]; then
  [[ ${ATOM_CHECK:-0} == 0 && ${ATOM_FINISH:-0} == 0 && -z ${ATOM_TILE:-} ]] || exit 2
  export ATOM_CHAIN=1 ATOM_CARRY80=1 ATOM_ROTATE=1
  python3 - "$d" "$ATOM_FFN_REF" <<'PYREF'
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
name = "af3/src/atomffn90t.cuh"
old = subprocess.check_output(["git", "show", sys.argv[2] + ":" + name], text=True)
pos = old.index(" atomFfn90LnTK(")
kernel = old[old.rindex("template <bool HAS_TR2", 0, pos):old.index("\n}", pos) + 2]
(work / "atomffn90t.cuh").write_text(Path(name).read_text() + "\n" + kernel.replace("atomFfn90LnTK", "refFF") + "\n")
p = work / "ln.cuh"
s = p.read_text()
a = s.index("      static const bool attr80 =")
b = s.index("    } else {", a)
p.write_text(s[:a] + "      if (arm) {\n" + s[a:b] + "      } else {\n" +
             s[a:b].replace("atomFfn90LnTK", "refFF") + "      }\n" + s[b:])
PYREF
  if (( !$# )); then set -- 8000 16000 24000 32000 40000 48000 56000; fi
fi
if [[ ${ATOM_CHECK:-0} == 1 ]]; then
  [[ -z ${ATOM_GROUP:-} && -z ${ATOM_SPLIT:-} && ${ATOM_CHAIN:-0} == 0 ]] || exit 2
  if (( !$# )); then set -- 7360 8640 9120 9130 9600 10080 10560 10880 15360 15680 18240; fi
fi
if [[ ${ATOM_CHAIN:-0} == 1 ]]; then
  [[ -z ${ATOM_GROUP:-} && -z ${ATOM_SPLIT:-} && -z ${ATOM_TILE:-} ]] || exit 2
  sed -i 's/arm ? tileMode : 0/1/g' "$d/ln.cuh"
  if (( !$# )); then set -- 21120 24160 36000 42240 57440; fi
fi
if [[ -n ${ATOM_GROUP:-} ]]; then
  [[ -z ${ATOM_SPLIT:-} && -z ${ATOM_TILE:-} ]] || exit 2
  case "$ATOM_GROUP" in
  qkvfold)
    sed -i -e 's/arm ? tileMode : 0/1/g' -e 's/if (foldedQkv /if (arm \&\& foldedQkv /' "$d/ln.cuh"
    grep -q 'if (arm && foldedQkv ' "$d/ln.cuh"
    unset AF3_DISABLE_FOLDED_QKV
    export AF3_ATOM_2XQ=1 ATOM_ROTATE=1 ATOM_GROUP=qkv2
    if (( !$# )); then set -- 18560 18720 24000 24160 32000 32160 40000 40160 48000 48160 56000 56160 57440 57600; fi
    ;;
  qkv2|qkv2t)
    control=1
    if [[ $ATOM_GROUP == qkv2t ]]; then control=80; fi
    sed -i -e "s/arm ? tileMode : 0/arm ? 1 : $control/g" -e 's/if (twoQ && groupAtomTiles/if (arm \&\& twoQ \&\& groupAtomTiles/' "$d/ln.cuh"
    grep -q 'if (arm && twoQ && groupAtomTiles' "$d/ln.cuh"
    export AF3_ATOM_2XQ=1 ATOM_ROTATE=1
    if (( !$# )); then set -- 18560 24000 32000 40000 48000 56000 56480 57600; fi
    ;;
  aligned|stripe|tail|offset|combined|transposed|bundle)
    python3 dev/probes/atom_transpose.py "$d" "$ATOM_GROUP"
    if (( !$# )); then set -- 8640 9120 9280 10560 10880 15360 15680 18240; fi
    ;;
  *)
    python3 dev/probes/atom_group.py "$d" "$ATOM_GROUP"
    if (( !$# )); then set -- 21120 31680 42240; fi
    ;;
  esac
fi
if [[ -n ${ATOM_SPLIT:-} ]]; then
  python3 dev/probes/atom_split.py "$d" "$ATOM_SPLIT"
  if (( !$# )); then set -- 12480 24160; fi
fi
compile=()
if [[ -n ${ATOM_FFN_REF:-} ]] && nvcc --help | grep -q -- "--split-compile "; then
  compile+=(--split-compile=16)
fi
nvcc "${compile[@]}" -arch=sm_90a -O3 -std=c++17 --use_fast_math -I"$d" -Iaf3/src -Ief2/src dev/probes/atom_tiles.cu -lcuda -o "$d/probe"
if (( !$# )); then set -- 7297 8640 9120 9121 10560 10944 15360 15840 18240; fi
if [[ -n ${ATOM_LOCK:-} ]]; then
  exec 9>"$ATOM_LOCK"
  flock 9
fi
for atoms in "$@"; do "$d/probe" "$atoms"; done

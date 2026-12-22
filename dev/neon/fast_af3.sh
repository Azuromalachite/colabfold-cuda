#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
here="/home/shadeform/colabfold-cuda"
obj="/tmp/af3_obj"
mkdir -p "$obj"
sobj="$here/cpp/featurise/standalone.o"
archflags="-gencode arch=compute_90a,code=sm_90a"
cuda_root="$(dirname "$(dirname "$(command -v nvcc)")")"
cupti=(); [ -f "$cuda_root/extras/CUPTI/include/cupti.h" ] && cupti=(-I"$cuda_root/extras/CUPTI/include")
rpath_dir="$cuda_root/lib64"
rpath=(-Xlinker "-rpath,$rpath_dir")
cd "$here/af3"

# Pass optional list of TUs to force recompile (e.g. "flash90_4x4_tu flash90_keepkv_tu"), or "all"
targets=("$@")
want_all=0
if [ ${#targets[@]} -eq 0 ] || [ "${targets[0]}" = "all" ]; then want_all=1; fi

pids=()
for x in src/*.cu; do
  b="$(basename "$x" .cu)"
  o="$obj/$b.o"
  do_c=0
  if [ ! -f "$o" ] || [ $want_all -eq 1 ]; then do_c=1; fi
  for t in "${targets[@]}"; do [ "$t" = "$b" ] && do_c=1; done
  if [ $do_c -eq 1 ]; then
    sc=2; psc=4
    if [ "$b" = "af3" ]; then sc=0; psc=0; fi
    echo "  compiling $x (split-compile=$sc, ptxas=$psc) ..."
    nvcc -O1 -std=c++17 $archflags --split-compile $sc -Xptxas --split-compile=$psc --default-stream per-thread --use_fast_math "${cupti[@]}" -c "$x" -o "$o" &
    pids+=($!)
  fi
done
ok=0; for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || ok=1; done
[ $ok -eq 0 ] || { echo "compile failed"; exit 1; }

echo "  linking cf-af3 ..."
nvcc -gencode arch=compute_90a,code=sm_90a "$obj"/*.o "$sobj" -lcublas -lcublasLt -ldl "${rpath[@]}" -o "$here/cf-af3.fast"
mv "$here/cf-af3.fast" "$here/cf-af3"
echo "  built ./cf-af3"

#!/usr/bin/env bash
# Compare streamed half attention on the 114-SM H100 against a reference revision.
# Example: FLASH_REF=5b055f1f bash dev/probes/flash_tail.sh 799 800 801 2048 4096
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
git archive "${FLASH_REF:-5b055f1f}" af3/src | tar -x -C "$d"
# Reuse the production test's deterministic input generator and tensor sizes.
{
  echo '#define LF_AF3_RING'
  sed '/  auto old =/,$d' af3/test_flash90.cu
  cat <<'CPP'
  fl90::GATE_OUT.in = true;
  fl90::runR<4, 3, half, 1>(qkvg, bias, stride, o2, n, heads, rows, scale, nullptr, n * W, W);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(STREAM));
  if (!fl90::GATE_OUT.att) return 2;
  std::vector<half> out(rows * n * W);
  CK(cudaMemcpy(out.data(), o2, out.size() * sizeof(half), cudaMemcpyDeviceToHost));
  for (half x : out) if (!std::isfinite(__half2float(x))) return 3;
  return fwrite(out.data(), sizeof(half), out.size(), stdout) != out.size() || fflush(stdout);
}
CPP
} >"$d/check.cu"
build() {
  nvcc -std=c++17 -arch=sm_90a -O1 -I"$1" --split-compile 8 --default-stream per-thread \
    "$d/check.cu" -o "$d/$2" -lcuda -lcublas -lcublasLt -ldl >"$d/$2.log" 2>&1 || {
    tail -40 "$d/$2.log" >&2
    return 1
  }
}
build "$d/af3" before & a=$!
build "$PWD/af3" after & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if ((rc)); then exit 1; fi
if (( !$# )); then set -- 769 784 785 799 800 801 815 816 817 831 832 833 2048 4096; fi
unset D16
if [[ -n ${FLASH_LOCK:-} ]]; then
  exec 9>"$FLASH_LOCK"
  flock 9
fi
for n in "$@"; do
  [[ $n =~ ^[1-9][0-9]{0,3}$ ]] && (( n >= 641 && n <= 4224 )) || exit 2
  "$d/before" "$n" 12 >"$d/a"
  "$d/after" "$n" 12 >"$d/b"
  test "$(stat -c %s "$d/a")" -eq "$((12*n*128*2))"
  cmp "$d/a" "$d/b"
  echo "$n tokens, 12 rows matched"
done

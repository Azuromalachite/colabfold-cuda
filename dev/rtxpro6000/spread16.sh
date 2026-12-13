#!/bin/bash
# spread.sh <new binary> <label> <lengths...> : the seed-spread test of every model against the baseline 28175e1, protocol flags
. ${ENVSH:-$HOME/env.sh}
cd $CF
new=$1; label=$2; shift 2
for n in "$@"; do
for m in af3 boltz2 protenix2 openbind0 chai1 rosettafold3 mol1 opendde opendde_v2 intellifold2; do
  f="--recycles=10 --samples=5"; [ $m = chai1 ] && f="--recycles=11 --chai-second-order --samples=5"; [ $m = rosettafold3 ] && f="$f --steps=50"
  mkdir -p $S/keep/$m-$n
  out=$(python3 dev/seedspread.py --ref=$BASE/cf-af3 --new=$new --new-args="$NEWARGS" --input=$S/p$n-b.txt --seeds=1-4 --keep=$S/keep/$m-$n -- --model=$m $f 2>&1)
  echo "$m $n $label: exit $? | $(echo "$out" | tail -4 | tr '\n' ' ' | cut -c1-420)"
done
done

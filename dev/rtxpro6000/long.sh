#!/bin/bash
. ${ENVSH:-$HOME/env.sh}
cd $CF
for m in af3 boltz2 protenix2 openbind0 chai1 rosettafold3 mol1 opendde opendde_v2 intellifold2; do
  f="--recycles=10 --samples=5"; [ $m = chai1 ] && f="--recycles=11 --chai-second-order --samples=5"; [ $m = rosettafold3 ] && f="$f --steps=50"
  for c in "base $BASE/cf-af3 " "base16 $BASE/cf-af3 --no-fp8" "new $CF/cf-af3 " "new16 $CF/cf-af3 --no-fp8"; do
    set -- $c
    $S/proto.sh $1 $2 $m 783 1044 1305 -- $f $3
  done
done

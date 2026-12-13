#!/bin/bash
# table.sh <binary> <label> <lengths...>: every model's warm fold under the protocol flags, both columns
. ${ENVSH:-$HOME/env.sh}
bin=$1; label=$2; shift 2
for n in "$@"; do for m in af3 boltz2 protenix2 openbind0 chai1 rosettafold3 mol1 opendde opendde_v2 intellifold2; do
  f="--recycles=10 --samples=5"; [ $m = chai1 ] && f="--recycles=11 --chai-second-order --samples=5"; [ $m = rosettafold3 ] && f="$f --steps=50"
  for c in "" "--no-fp8"; do $S/proto.sh "$label$c" $bin $m $n -- $f $c | sed 's/([^)]*)//g; s/fold 1: //' | cut -c1-150; done
done; done

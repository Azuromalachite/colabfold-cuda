#!/bin/bash
# proto.sh <label> <binary> <model> <lengths...> -- <extra flags>   : the warm (second) fold's stage times under the protocol's flags
. ${ENVSH:-$HOME/env.sh}
label=$1; bin=$2; model=$3; shift 3; lens=(); while [ "$1" != "--" ] && [ $# -gt 0 ]; do lens+=($1); shift; done; shift
for n in "${lens[@]}"; do
  out=$($bin --model=$model --batch=$S/p$n-b.txt "$@" 2>&1)
  line=$(echo "$out" | grep "^fold " | tail -1)
  pl=$(echo "$out" | grep "^mean pLDDT" | tail -1 | grep -o "mean pLDDT [0-9.]*" | cut -d' ' -f3)
  [ -z "$line" ] && line="FAILED: $(echo "$out" | tail -1 | cut -c1-120)"
  echo "$model $n $label | $line | pLDDT $pl"
done

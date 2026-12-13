#!/bin/bash
# (bisect.sh: $S/ss-<name> are wrapper scripts that export one env switch and exec the binary - the Mol-1 bisection of 12-13; kept as a pattern)
. ${ENVSH:-$HOME/env.sh}
cd $CF
for g in "$@"; do
  out=$(python3 dev/seedspread.py --ref=$BASE/cf-af3 --new=$S/ss-$g --input=$S/p522-b.txt --seeds=1-8 --keep=$S/keep/mol1-522-8 -- --model=mol1 --recycles=10 --samples=5 2>&1)
  echo "mol1 522 $g off: exit $? | $(echo "$out" | tail -2 | tr '\n' ' ' | cut -c1-330)"
  $S/proto.sh $g $S/ss-$g mol1 522 -- --recycles=10 --samples=5 | sed 's/([^)]*)//g' | cut -c1-120
done

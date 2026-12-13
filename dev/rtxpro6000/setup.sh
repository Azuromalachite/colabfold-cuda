#!/bin/bash
# setup.sh: a fresh machine to the state the RTX PRO 6000 agent measured in. Run from the repository's top, on branch
# fable-52-opt-rtxpro6000, with the weights in ~/.cache/localfold (the binaries fetch what is missing).
#   bash dev/rtxpro6000/setup.sh [scratch dir]
set -e
CF=$(pwd); S=${1:-$HOME/scratch-rtxpro6000}; BASE=$HOME/cf-base
CUDA=$(ls -d /usr/local/cuda-1[3-9]* 2>/dev/null | tail -1); [ -z "$CUDA" ] && CUDA=/usr/local/cuda
cat > $HOME/env.sh <<EOF
export PATH=$CUDA/bin:\$PATH
export LD_LIBRARY_PATH=$CUDA/lib64:\${LD_LIBRARY_PATH:-}
export S=$S
export CF=$CF
export BASE=$BASE
EOF
. $HOME/env.sh
mkdir -p $S/kb $S/xc $S/keep
git submodule update --init
for f in proto.sh spread.sh spread16.sh table.sh long.sh bisect.sh; do cp dev/rtxpro6000/$f $S/; chmod +x $S/$f; done
python3 dev/rtxpro6000/make_batches.py $S $CF
# the baseline 28175e1 in its own worktree, built once (its binaries are $BASE/cf-af3 and $BASE/cf-ef2)
[ -d $BASE ] || git worktree add --detach $BASE 28175e1
(cd $BASE && git submodule update --init && [ -x cf-af3 ] || bash build.sh af3) ; (cd $BASE && [ -x cf-ef2 ] || bash build.sh ef2)
bash build.sh af3; bash build.sh ef2
echo "ready: . ~/env.sh; \$S/proto.sh new ./cf-af3 af3 261 522 -- --recycles=10 --samples=5"

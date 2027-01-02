# e2e_all.sh: launch to saved files, one fold per fresh process, run twice (the second has every cache warm) - CFG=a100|h100
CFG=${CFG:-a100}; OF3OWN=${OF3OWN:-cueq}; cd ~/h2h/bucket || exit 1; export E2E=1
r() { for k in 1 2; do "$@" 2>&1 | grep -E "e2e" | tail -1 | sed "s/^/[$k] /" | cut -c1-160; done; }
echo "## rf3 stock"; r python3 rf3_kit.py stock $CFG b512
echo "## rf3 kit fast"; r python3 rf3_kit.py fast $CFG b512
if [ -d ~/OpenDDE-v1.1.0 ] && [ $CFG = a100 ]; then echo "## opendde own"; r python3 opendde_fastln.py b512; fi
for m in off fast; do echo "## opendde kit $m"; for k in 1 2; do (. ~/uplift/odde-venv/bin/activate; cd ~/uplift/repo/opendde; export OPENDDE_ROOT_DIR=$HOME/uplift/oddew PYTHONHASHSEED=0; rm -rf ~/uplift/oddeout/e2e; s=$(date +%s%N); bash run.sh pred --config $CFG --mode $m -i ~/uplift/in512/odde_b512.json -o ~/uplift/oddeout/e2e --use_msa false -s 101 -c 4 -p 200 -e 1 > ~/uplift/odde_e2e.log 2>&1; echo "[$k] opendde kit $m e2e rc=$? $(( ($(date +%s%N)-s)/1000000 )) ms"); done; done
echo "## mol1 own fpf_tf32"; r python3 mol1_fast.py fpf_tf32 b512
echo "## if2 own"; r python3 if2_fast.py b512
if [ -f of3_fast.py ]; then
  echo "## of3 own $OF3OWN"; r python3 of3_fast.py --arm=$OF3OWN --py=$HOME/uplift/of3-venv/bin/python b512
  echo "## of3 kit fast"; for k in 1 2; do bash -c ". ~/uplift/of3-venv/bin/activate && cd ~/uplift/repo/openfold3_ob0 && . configs/$CFG.env && export OPENFOLD3_OB0_OPT=fast OPENFOLD3_OB0_CKPT=$HOME/of3_weights/of3-ob-2025-06-30-174k.pt E2E=1 && cd ~/h2h/bucket && python3 of3_fast.py --arm=kit_fast --py=$HOME/uplift/of3-venv/bin/python b512" 2>&1 | grep e2e | tail -1 | sed "s/^/[$k] /" | cut -c1-160; done
else
  echo "SKIP of3 own $OF3OWN and of3 kit fast (missing $PWD/of3_fast.py)"
fi
echo E2EDONE

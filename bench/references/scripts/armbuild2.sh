export CUDA_HOME=$HOME/uplift/cuda13 PATH=$HOME/uplift/cuda13/bin:$PATH CUTLASS_INC=$HOME/uplift/cutlass42/x/cutlass_library/source/include TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=32
OC=$HOME/uplift/repo/common/opt_core; K=$OC/opt_core/kernels
mkdir -p ~/uplift/shim && ln -sfn $K/apb/dit_exact ~/uplift/shim/protenix_fpf_dit_attn_exact
for v in chai1 boltz2; do
  . ~/uplift/$v-venv/bin/activate; export LD_LIBRARY_PATH=$(python -c 'import site;print(site.getsitepackages()[0])')/nvidia/cu13/lib:$CUDA_HOME/lib64
  key=$(python - <<'P'
import torch; print("torch%s-cu%s" % (torch.__version__.split("+")[0], torch.version.cuda.replace(".", "")))
P
)
  [ -n "$key" ] || { echo "FATAL: torch/cuda key empty, refusing to build into ../prebuilt/" >&2; exit 1; }
  echo "##### $v $key"
  ( cd $K/transition/flash_sm90a/csrc && python build.py --out ../prebuilt/$key > ~/uplift/arm2_${v}_flash.log 2>&1 ); echo "flash_sm90a rc=$?: $(tail -1 ~/uplift/arm2_${v}_flash.log | cut -c1-160)"
  ( cd $K/apb/dit_exact && PYTHONPATH=$HOME/uplift/shim python build_prebuilt.py > ~/uplift/arm2_${v}_dit.log 2>&1 ); echo "dit_exact rc=$?: $(tail -1 ~/uplift/arm2_${v}_dit.log | cut -c1-160)"
  pk=$(ls -d $K/triattn/triattn_native/pkg/v*/triattn_pkg | tail -1)
  ( cd $K/triattn/triattn_native && python build_prebuilt.py --out ~/uplift/tn_out --cutlass $(dirname $CUTLASS_INC)/include > ~/uplift/arm2_${v}_tn.log 2>&1 ); echo "triattn_native rc=$?: $(tail -1 ~/uplift/arm2_${v}_tn.log | cut -c1-160)"
  cp -r ~/uplift/tn_out/* $pk/prebuilt/ 2>/dev/null
  deactivate
done
. ~/uplift/chai1-venv/bin/activate; cd $OC && python tools/binary_sums.py --write | tail -15 && python tools/binary_sums.py && echo SUMS-OK

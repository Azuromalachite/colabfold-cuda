# Re-timing each model's fastest reference (December 2026)

How every "model's own code" and "+ Anthropic kit" number in the all-atom comparison was produced, so anyone can
re-run it. Scripts and inputs are in `scripts/`. Results, with every arm that was tried, are in `RESULTS.md`.

## What is compared

- **Model's own code**: each model's released code, run with every speed option its authors document (custom
  kernels, fused LayerNorm, bf16, TF32 where it is a documented switch), in an environment where those options
  actually load. Nothing from the Anthropic kit unless the model's own code itself ships it (Mol-1's
  `flashpairformer` option uses the kit's `opt_core`, which Mol-1's `requirements.txt` pins).
- **+ Anthropic kit**: the model under `anthropics/uplifting-biomolecular-modeling` at commit `f4f62fa`, installed
  by each kit's route C (a Python venv, no Docker), in mode `fast` (the kit's default) and `exact` (identical
  outputs). Only for models with a kit at a matching upstream version.
- **ESMFold2.1**: `esm` 3.5.1 already contains the kit's work and more, so it has one row.

## Settings (every model, every arm)

- 512-token protein, single sequence (`seq.txt`), no templates.
- 4 trunk passes (3 recycles), 200 diffusion steps, 1 diffusion sample.
- **Warm fold**: the second prediction in one process, timed at the model's own boundary (below), CUDA-synchronised.
- **End to end**: one fresh process, launch to saved files, with compile caches already filled.
- GPUs: NVIDIA A100-SXM4-40GB (x86-64, driver 580) and NVIDIA GH200 480GB (aarch64, driver 580). Nothing else on
  the GPU during a timing.

## Where each time is read

| model | warm-fold boundary | how it is read |
|---|---|---|
| Boltz-2 | `Boltz2.predict_step` | stock: `boltz_run.py` prints `H2H predict_step`; kit: its `PHASE … total_s` line (same boundary) |
| Chai-1 | `run_folding_on_context` | stock: `chai_fair.py`; kit: its `FORWARD … forward_s` line (same boundary) |
| RF3 | the trainer's `validation_step` | `rf3_run.py` (our older foundry checkout) and `rf3_kit_run.py` (kit pin) |
| OpenDDE v1 | OpenDDE's own `Model forward time` | second seed |
| Mol-1 | Mol-1's own `Model forward time` | second seed |
| IntelliFold-2 | `predict_and_save` | `if2_timed.py`, second seed |

## Per model

### Boltz-2 (Boltz 2.2.1)
- Own code: Boltz 2.2.1 with its cuEquivariance kernels (`boltz predict` without `--no_kernels`).
- Kit: `boltz2` kit, venv per its STOCK.md (torch 2.12.0+cu130, cuEquivariance 0.10). `b2run.sh` runs
  `fast` and `exact` with `--seeds 1,2`, and `off` over a directory of two copies of the input (its single-path arm). All 28 levers report `state=on`.

### Chai-1 (chai-lab 0.6.1)
- Own code: chai-lab 0.6.1, `low_memory=False` (`chai_fair.py`).
- Kit: `chai1` kit, venv per its STOCK.md (torch 2.13.0+cu130). Needs the CUDA 13.0 headers
  (`cuda-cudart-dev-13-0`, `cuda-crt-13-0`, unpacked from NVIDIA's apt repository into a private folder;
  `CUDA_HOME` points there).
- **The compiled denoiser step needs a package built for the sample count in use**:
  `python -m chai1_opt.warm_aoti --mode fast --crops 512 --num-diffn-samples 1` (`c1_aoti1.sh`). The kit's
  `run.sh warm` builds 5-sample packages only, which a 1-sample fold never matches. Without the 1-sample package
  the A100 runs the eager step, and the GH200 compiles in every process (about 60 s each).

### RoseTTAFold3 (foundry)
- Own code: RF3 at the kit's pinned commit `4010e3e2` with cuEquivariance 0.11.1 (the kit's stock interpreter),
  `rf3_kit.py stock`. RF3 uses cuEquivariance automatically when importable (`foundry.SHOULD_USE_CUEQUIVARIANCE`
  is checked to be `True`). Also measured on our older checkout `0d0b0ba` with cuEquivariance 0.14 (`rf3_cueq.py`):
  same time.
- Kit: `rosettafold3` kit (`rf3kit_build.sh`); timed through RF3's own CLI with `ROSETTAFOLD3_OPT=<mode>`, as
  the kit README documents (`rf3_kit.py fast|exact`).

### OpenDDE v1 (`opendde.pt`)
- Own code: OpenDDE 1.1.0 with `--trimul_kernel cuequivariance --triatt_kernel cuequivariance -d bf16` and
  `LAYERNORM_TYPE=fast_layernorm` (`opendde_fastln.py`). OpenDDE's own docs and the kit name bf16 and the fused
  LayerNorm as its two speed settings. OpenDDE-Kernel accelerates v2 checkpoints only (its docs), so v1 cannot
  use it.
- Kit: `opendde` kit 1.1.1 (`oddekit.sh`). The kit's own `off` arm (stock 1.1.1 + bf16 + fused LayerNorm) agrees
  with the own-code number.

### Mol-1
- Own code, in Mol-1's own environment (`mol1_build.sh`): torch 2.12.0+cu130, cuEquivariance 0.10, `opt_core` at
  `f4f62fa` (all from Mol-1's `requirements.txt`), `pip install -e .`. Fused LayerNorm on (`LAYERNORM_TYPE` unset;
  built with CUDA 13.0 `nvcc`). `mol doctor` must show `triangle_*=auto resolves to: cuequivariance` and
  `opt_core (FlashPairformer TMK3): importable`. Arms (`mol1_fast.py`): `default`, `fpf`
  (`--trimul_kernel flashpairformer --triatt_kernel triattention`, Mol-1's docs/kernels.md "faster") and
  `fpf_tf32` (+ `--enable_tf32 true`). The fastest arm is the row.
- No kit.

### IntelliFold-2 (PyTorch, `run_intellifold.py --model v2`)
- Own code with the two kernels its docs/kernels.md provides: `LAYERNORM_TYPE=fast_layernorm` and
  `USE_DEEPSPEED_EVO_ATTENTION=true` with `CUTLASS_PATH` at CUTLASS v3.5.1 (`if2_fast.py`). Needs `deepspeed`,
  `setuptools` and `ninja` in the environment; the log must show `fastfold_layer_norm_cuda` and the
  `evoformer_attn` extension being built and loaded.
- No kit. (IntelliFold's JAX engine is not used here; the JAX comparison is ColabFold (JAX).)

### Mol-1: FlashPairformer at Mol-1's width
- Mol-1's `--trimul_kernel flashpairformer` (its docs' "faster" setting) asserts on sm80 and sm90 (NVIDIA also saw it on the
  H100): `opt_core`'s `fit_cfg` clamps the kernel's tiles to the channel width but never makes them divide it, and Mol-1's
  pair width is 448 (7 x 64), so the tables' 128/256-wide tiles fail `C % BN == 0`. `patches/opt_core-fpf-trimul-tiles-divide-C.patch`
  halves each tile until it divides its extent - a tile shape, not an arithmetic change. Mol-1's own GPU tests
  (`TEST_FLASHPAIRFORMER_CUDA=1 pytest tests/test_flashpairformer.py`) fail without it and pass with it on both GPUs: 11 tests,
  80 subtests, FlashPairformer bit-equal to cuEquivariance at widths 64-448. Mol-1's row is its fastest working arm:
  `flashpairformer` + `triattention` + `--enable_tf32 true`.

### OpenFold3 (OpenBind-0)

The two OpenFold3 end-to-end rows used a local runner that is missing from this archive.
`e2e_all.sh` skips both rows and prints the missing path unless `~/h2h/bucket/of3_fast.py` is present.
The separate scripts for timings across lengths and for training are included.

- Own code: OpenFold3 0.5.0 with its own `settings.memory.eval` switches - `use_cueq_triangle_kernels` (Triton off; its
  config calls them exclusive) and `use_deepspeed_evo_attention` - in the `openfold3_ob0` kit's environment
  (`of3_fast.py --arm=stock|cueq|cueq_ds`); the faster of the two is the row (A100: cuEquivariance; GH200: both).
- Kit: `OPENFOLD3_OB0_OPT=<mode>` on OpenFold3's own `run_openfold predict` (its README's form), through the same harness.
- Across lengths (1,024 alignment rows, 5 samples x 200 steps): `bench_of3_infer_torch.py` with `--cueq` / `--cueq --ds`
  (`run_len.sh`), the faster at each length.
- Training (GH200): the comparison's own runs (`bench_of3_torch.py`) had measured OpenFold3 faster than the page showed -
  `--cueq --tf32-diffusion` and `--cueq --compile` as well as plain - so the row is the fastest that fits at each crop.

### ESMFold2.1
- `esm` 3.5.1's `fast` backend uses the Anthropic `opt_core` kernels only on sm_90 and only when `opt_core` is installed
  (its `set_kernel_backend` docstring), so on the GH200 the environment carries the `opt_core` wheel esm itself names and a
  flash-attn built for aarch64. `ESMFOLD2_BF16_DIT_GEMM=1` (esm's documented bf16 diffusion GEMMs) is an arm
  (`arms.py`). `apply_torch_compile()` does not stack with the fused kernels (esm refuses it) and on torch 2.11 fails in
  Inductor on the reference backend too, so it is not an arm.

## The GH200 (ARM) fixes

All of these exist only because the GH200 is an ARM machine. Without them it would run less optimised code than
an x86 machine.

1. **cuEquivariance on ARM**: the aarch64 wheels exist for every version 0.8–0.14, but `cuequivariance_ops_torch`
   fails to import unless `nvidia/cu13/lib` (holding `libnvrtc.so.13`) is on `LD_LIBRARY_PATH`. Code with an
   `import … except: use PyTorch` fallback then runs without it silently. Every venv's `activate` exports that path.
2. **Mol-1's packaging** installs cuEquivariance only for `platform_machine == 'x86_64'`. Install it from
   `requirements.txt`, which has no marker.
3. **The kit's Hopper kernels ship as x86-64 binaries only** (triangle attention and multiplication `sm90a`, flash
   transition, exact DiT attention). They were rebuilt on the GH200 from the kit's own sources and build scripts
   (`armbuild*.sh`): CUDA 13.0 toolkit (runfile, private prefix), CUTLASS 4.2.0 headers, ninja. Each new binary is
   registered with the kit's own `tools/binary_sums.py --write` (its documented step after a rebuild) and must pass
   the kit's load-time check. The exact DiT kernel's build refuses binaries that embed the home path, so it was
   built with `HOME=/tmp/h`. Its bit-exactness check against PyTorch SDPA still passes (`bit_equal_vs_sdpa True`,
   `digest_match True`).
4. **GCC 11 cannot compile torch's ARMv9 flags** (`-march=armv9-a+sve2…`), so Chai-1's compiled step failed. g++-12
   is installed alongside, with `CXX=g++-12 CC=gcc-12` in the kit venvs.
5. **The OpenDDE kit pins an x86 torch wheel**. On ARM the same torch version, 2.7.1, is used from its CUDA 12.8
   build, the only aarch64 build published.
6. **OpenDDE itself refuses cuEquivariance off x86**: `opendde/utils/environment.py` returns "supported only on Linux
   x86_64" when `platform.machine() != "x86_64"`. That is a policy check, not a missing build. On the GH200,
   `sitecustomize.py` makes that one module see `x86_64`. OpenDDE's files are unchanged, so the kit's byte check on
   the package still passes, and the rest of the process sees `aarch64`. Without it, the kit refuses to run
   (`KERNELS REFUSED … expected_cuequivariance`) and plain OpenDDE silently uses PyTorch triangle kernels. This is the
   source of the original page's "no build for this Arm host" note.

7. **OpenFold3's lock pins seven x86-only Intel packages** (`intel-cmplr-lib-ur`, `intel-openmp`, `mkl`, `onemkl-license`, `tbb`,
   `tcmlib`, `umf`: CPU maths libraries with no aarch64 build); they are left out on ARM.
8. **The IntelliFold-2 environment that was on the GH200 was an x86 copy** (`Exec format error`); rebuilt natively (torch 2.6.0
   from its CUDA 12.6 build, the same 79 packages). Its fused LayerNorm and DeepSpeed builds need the environment's own
   `ninja` on `PATH`, which the harnesses now add.
9. **Our own binaries on the GH200** are built from `main` there (`build.sh`), so both sides run the same code on both GPUs.

Two things remain refused on ARM, and neither is on the path a 512-token fold takes on Hopper:
- the kit's generic `triattn_native` package, whose self-test vectors differ on ARM;
- `fast_layernorm_ext`, which the kit release does not ship at all, on any machine.

## The A100 fixes
- Chai-1: the 1-sample compiled-step package (above).
- RF3: cuEquivariance was missing from the environment although RF3 declares it.
- OpenDDE and Mol-1: the earlier baselines forced `LAYERNORM_TYPE=torch`.
- Mol-1: it ran in another model's environment, without cuEquivariance, FlashPairformer or triattention.
- IntelliFold-2: the fused LayerNorm and DeepSpeed attention were off. The environment also lacked `setuptools`
  for its build.

## Environment traps seen on the GH200 (9 December 2026)
- Unset `CUDA_HOME` before a run that builds DeepSpeed's kernels (IntelliFold-2, OpenFold3 --ds): a `CUDA_HOME` at CUDA 13
  with PyTorch built for CUDA 12 makes DeepSpeed refuse to build. IntelliFold-2 catches the error and exits 0 without a
  structure; `if2_fast.py` now reports no number unless a structure was written.
- The OpenDDE kit's fused LayerNorm needs CUDA 13's `libcudart.so.13` on `LD_LIBRARY_PATH` (on the GH200:
  `cuda13/targets/sbsa-linux/lib`) and nvcc/ninja on `PATH`; without them its `fast` mode exits 3.
- ESMFold2.1's harness (`arms.py`) needs `gemmi` in the esm venv.
- cf-af3's `--recycles` counts passes after the first, except for chai-1, which counts total passes as chai-lab does:
  `ours_today.py` passes chai-1 `--recycles=4 --chai-second-order` to match `chai_fair.py`.

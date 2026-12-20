# The `faster` branch

A staging branch for speed work, not a release, and not the retired `--fast` flag. It is main with optimizations that
are being checked one at a time across GPUs, before any of them go to main.

## What is on it

1. **Merge of main a5678072 into WARP's C175 (8ae0702f).** Where the two disagree, main's behavior is kept: `--f32`
   (and its `--exact` alias), the affinity pass, ESMFold2's dropout and sampling, the READMEs. WARP's side adds its
   Hopper (sm_90a) kernels and the `--approx` levels.
2. **Hopper FP8 behind `--approx`.** WARP's e4m3 forms ran by default on an H100 and moved structures about 2 Å
   from the float32 reference, so they now run only with `--approx`/`--approx=1`/`--approx=2`. That follows the
   precision policy: default bf16/TF32, approximations opt-in. `--no-fp8` and `--f32` turn them off as well.
3. **Build:** one device front-end pass for `sm_90a`/`sm_100a` (explicit `-gencode`), and `-Xptxas --split-compile=0`
   on nvcc ≥ 12.4. H100 build of main 244 → 125 s, identical SASS and identical folds.
4. **Per-job reset** of tok90's two overflow diagnostics, so a resident server's job does not inherit the previous one's.
5. **WARP C176–C178** (paired flash8/flash16 forms, row-major QKVG16, goutTrans3's narrow last round): `--approx` kernels.
   In the default mode they leave time unchanged and bytes identical.

## What has been checked

| card | gate | default vs main |
|---|---|---|
| A100 (sm_80) | 49 ok | 4–8% faster; accuracy within main's run-to-run spread (protenix2 9g2g, 15 seeds) |
| H100 (sm_90) | 49 ok | boltz2 8ivx 6.9 → 4.5 s, chai1 8ivx 12.1 → 10.0 s; RMSD to `--f32` at main's level |

Run to run: main, this base without C176–C178, and with them, 6 fresh processes each on boltz2 8ivx and chai1 9g2g
(H100): identical bytes within each tree, and identical between the two bases.

## Not yet

- WARP's later commits (C179 onward).
- Short-tail grid chaining (`AF3_GRID_CHAIN`, default 2 here: a short last chunk joined into the Hopper grid kernel).
  boltz2, default mode: identical at 724 and 1,290 tokens; 1,033 0.46 Å from `=1` and closer to main in confidence;
  746 0.64 Å from `=1`, within seed spread. Kept on; a pTM check with more seeds on a real input whose tail it takes is open.
- The remaining merge-list items get evaluated on this base, each kept as its own patch against main.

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

## What has been checked

| card | gate | default vs main |
|---|---|---|
| A100 (sm_80) | 49 ok | 4–8% faster; accuracy within main's run-to-run spread (protenix2 9g2g, 15 seeds) |
| H100 (sm_90) | 49 ok | boltz2 8ivx 6.9 → 4.5 s, chai1 8ivx 12.1 → 10.0 s; RMSD to `--f32` at main's level |

## Not yet

- WARP's later commits (C176 onward): held back until a run-to-run determinism check finishes.
- Short-tail grid chaining (`AF3_GRID_CHAIN`, default 2 here) is being checked on real lengths.
- The remaining merge-list items get evaluated on this base, each kept as its own patch against main.

# OpenDDE trunk projections on RTX 4090

The 384-channel pair is large enough that the cost of writing, then rereading, the entire normalized tensor matters. With the switch on, each CTA holds 128 normalized pairs while streaming panels of 64 output channels. The triangle writes gated E4M3 operands and the FP16 T2 input of the next step. The grid path writes 12 × 32 Q/K/V/gate heads in the original order. Both directions preserve the parent's normalization order, FP16 rounding and FP32 product accumulation. The grid keeps the original bias pass. Attention, contraction, transition, refiner and sampling are unchanged.

## Scope

Use an sm_89 build on a single 128-SM Ada device (an 80-SM one with --define=LF_DDE_PROJ_SM89_SMS=80, see the last section) with the actual sm_89 kernel available, OpenDDE, explicit `--fp8`, BF16 pair, no approximation, no float32 override and no imposed memory ballast or stage profiling. The kernels are off by default. Enable them with `--define=LF_DDE_PROJ_SM89=1`. All other model and hardware paths use the existing implementation.

- Starting at 256 tokens the triangle has at least two waves of two resident blocks per SM. It requires whole padded squares with pitch divisible by 16, widths of 32 through 384 in steps of 32 and the existing E4M3 plus T2 path.
- Grid projections replace standalone streamed normalization and its FP16 GEMM, only when the parent already streams, with 32,768 or more pairs in the chunk. Short final chunks keep the original GEMM in both orientations. The cutoff is one full wave. In direct adversarial replays at 1,998 and 2,048 pairs the original small GEMM rounded differently even with identical normalized halves. No equivalence claim applies to other cuBLAS versions.
- Weight packing uses the start of each existing normalization slot, 1,474,560 bytes in `tri.lnplane` and 1,179,648 bytes in `grid.act`. Keep the original requests, ordering and lifetimes, including capture sizing. Shrinking these requests can change later memory-based GEMM selections and final structures. No persistent packing or added device allocation.
- Repacking and projection enqueue on the same stream. The model probe falls back when the kernel is unavailable. CUDA errors from a failed launch propagate through the ordinary error handling before another kernel can consume the result.

## Recheck

Run on an idle 4090 with CUDA 12.8, matching sm_89 builds with the switch enabled only in the candidate, the same existing weights and featurized inputs. The regression script compares complete files and verifies dispatch with short traces outside timing.

```sh
python3 dev/check_ddeproj89.py --parent ../parent/cf-af3 --candidate ./cf-af3 \
  --bundle "$weights" --case off="$inputs/255" --case graph="$inputs/256" \
  --case both="$inputs/999" --case tail="$inputs/1030"
```

The tail case expects 256, 256, 256, 240 and 22 token rows at 1,030 tokens. It checks both orientations in 52 layers and two passes, including the parent GEMM after each final normalization. Use `--full` to add a batch with `--defaults` and a repeat of the first input. Use an off case and `--memory=20` to exercise the capped path at 1,000 tokens.

## Measurements

Standard CUDA 12.8.93, cuBLAS 12.8.4, driver 595.112.07, one 24 GB RTX 4090. Parent `fa6494dce8893a05f0ddda069809304fa2bdf0bb`, cpp `78fa046b122d83b6a6250aa7171d807912e28ec2`. Parent → patch, two ABBA rounds per length. Each fresh process ran one cold and one warm fold (two warm at 1,000), with `--fp8 --defaults --seed=1`, ten passes, 200 steps and all five samples. Inputs tiled the first 1,024 sequences of the 5CAJ-A alignment. No profiler in these runs.

| Tokens | Cold fold, s | Warm fold, s | Warm saving | Warm host, s | Peak MiB |
|---:|---:|---:|---:|---:|---:|
| 400 | 9.514 → 9.330 | 9.457 → 9.274 | 1.94% | 9.480 → 9.296 | 7436 → 7436 |
| 800 | 35.531 → 34.652 | 35.485 → 34.589 | 2.53% | 35.543 → 34.647 | 12860 → 12860 |
| 1000 | 58.390 → 55.460 | 58.359 → 55.385 | 5.10% | 58.463 → 55.489 | 23754 → 23754 |

Medians in seconds. Cold is the first reported fold per process. Warm host uses monotonic intervals between fold reports. Device usage is the largest sample across both cold and warm calls at about 100 ms resolution. The 1,000-token warm fold ranges were 58.277–58.424 s and 55.275–55.411 s. The separate round means fell 5.10% and 5.15%. Only the triangle path ran at 400 and 800. [Per-process measurements and control runs](ddeproj89.json) include the smaller or negative results. Single comparisons at 255 tokens and under the 20 GB cap were 0.14% and 0.06% slower on unchanged paths. The mixed batch had different sampled peaks at some calls. No memory reduction is claimed.

The full sweep covered 200, 255, 256, 257, 400, 600, 777, 800, 913, 999, 1,000, 1,001, 1,030, 1,200 and 1,400 tokens plus both chains of 1TIM. Every paired full call matched all 19 files, including the ranking and all five samples. A separate 11-pass 1,000-token pair took 63.381 → 60.107 s. These additional length and schedule checks are single comparisons. Kernel replay used captured tensors at 494, 999, 1,000 and 1,001 with the 64 MiB cuBLAS workspace, then finite stress rows, masks, every live width and tail tests. All 662 admitted checks matched. The four kernels use 255 registers/thread, no spills and two resident CTAs/SM. A directly forced 1,998-pair column projection differed in 2,581 bytes, max absolute 0.00390625, with identical normalized values. The size guard excludes that case.

## 80 SMs: RTX 4080 SUPER

The gate is `gemm16Sms() == LF_DDE_PROJ_SM89_SMS`, 128 unless redefined. `--define=LF_DDE_PROJ_SM89=1 --define=LF_DDE_PROJ_SM89_SMS=80` runs the same kernels on an 80-SM card. With the switch off the build is binary-identical to its parent, and with the switch on but the SM count left at 128 an 80-SM card runs the parent's path (same 57 files, same time at 400 tokens).

One RTX 4080 SUPER (80 SMs, 64 MB of L2, 16,376 MiB, 320 W, stock consumer Ada), CUDA 12.8.1, driver 621.24, cuBLAS as shipped in the 12.8.1 image. Parent `99b10562f` (Batch 78), cpp `bb65608d3`. `--fp8`, 10 recycles, 5 samples, 200 steps, seed 1, on the Bench7 OpenDDE inputs at 400 and 1,000 tokens. Each arm is a fresh process that folds the input three times; the first fold is dropped and the other two averaged. ABBA then BAAB, four processes an arm. No other process used the GPU (memory in use was under 1,000 MiB before every process).

| Tokens | Total, ms | Trunk | Files |
|---:|---:|---:|---|
| 400 | 15,047 → 14,792 (-1.70%) | -2.2% | all 57 identical |
| 1,000 | 96,435 → 90,888 (-5.75%) | -6.81% | 57 of 57 differ |

Tokens above about 1,274 do not fit this card with OpenDDE, so 1,000 is the longest length measured in an ABBA. An earlier single-triplet screen on Batch 73 gave -5.4% at 1,200 tokens, with 51 of 57 files differing.

**The 1,000-token files are not the parent's.** On the 4090 every paired call matched all files
(measured at parent `fa6494dce`; see the recheck below -- this no longer holds past `8b9cae88e`
for inputs that reach `ROW`/`COLUMN`). Here the grid projection replaces a standalone normalisation and a cuBLAS FP16 GEMM, and the kernel is checked against that GEMM on a 128-SM card; this card's cuBLAS probably chooses another kernel. Against the parent, at 1,000 tokens and seed 1, the C-alpha RMSD after superposition is 0.020 to 0.026 Å over the five samples (largest single-residue shift 0.27 Å), mean pLDDT changes by at most 0.006, pTM stays 0.53, and the five ranking scores move by 1e-4 or less. The parent's own seed 1 against seed 2 differs by 1.1 to 2.9 Å. The parent is bit-deterministic against itself. At 400 tokens only the triangle kernel runs and the files are identical. There is no FoldBench result for OpenDDE here.

A resident server was checked: a 400-token job, a 1,000-token job, then the 400-token job again. Both 400-token jobs matched a cold fold byte for byte. `dev/check_ddeproj89.py` was not run: it compares complete files and would report the 1,000-token difference above.
## Independent recheck on CUDA 12.9: the timings hold, the file identity does not

A second 128-SM RTX 4090 on a newer stack. Same card as the measurements above, different
toolchain, and the feature replaces a cuBLAS FP16 GEMM, so the cuBLAS version is the part to
watch:

|  | above | recheck |
|---|---|---|
| CUDA | 12.8.93 | 12.9.86 |
| cuBLAS | 12.8.4 | 12.9.2.10 |
| driver | 595.112.07 | 595.112.13 |

Both arms from `faster` `729661aa4`, candidate with `--define=LF_DDE_PROJ_SM89=1`, device SASS
differing. `--profile-trace` confirms the path runs: `ddeproj89::project` 208 launches with the
switch on, 0 with it off.

**The speedups reproduce.** Warm mirrored ABBA, a fresh process a slot, no compile load,
`--fp8 --recycles=3 --samples=1 --steps=50`:

| Tokens | Off, ms | On, ms | Delta | Warm saving above |
|---:|---:|---:|---:|---:|
| 400 | 3,274.3 | 3,206.8 | -2.06% | 1.94% |
| 800 | 13,149.3 | 12,829.8 | -2.43% | 2.53% |
| 933 | 19,103.0 | 18,048.3 | -5.52% | 5.10% (at 1,000) |

**The files stop matching at about 880 tokens**, including 913, which the sweep above records as
matching:

```
400, 600, 777, 800, 850 tokens    byte-identical
880, 900, 913, 933 tokens         differ
```

The null pair is clean -- the off arm against itself at 933 tokens is byte-identical -- so this is
a real difference and not run-to-run nondeterminism. At 933 tokens it is large in structure and
absent from the model's own confidence:

```
all-atom RMSD   4.9057 A (superposed), 86.3% of 7,599 atoms move more than 1 A
CA RMSD         4.4561 A
distogram       45.88% of pairs in the same bin, mean |delta d| 2.4677 A
mean pLDDT      39.18 -> 39.32     pTM 0.1981 -> 0.1999
```

**It is the `Kind)2`/`Kind)3` variants, which first fire at that length.** `--profile-trace`
across the threshold, same binaries and flags:

```
 850 tok   208 launches   Kind)0 x104  Kind)1 x104                            byte-identical
 913 tok  1040 launches   Kind)0 x104  Kind)1 x104  Kind)2 x416  Kind)3 x416  differ
```

`Kind)0`/`Kind)1` fire identically on both sides, so the two variants that enter at the threshold
are where the output stops matching. In this file's own `check_ddeproj89.py` terms, 850 tokens is
`graph` mode (`{0, 1}`) and 913 is `both` mode (`{0, 1, 2, 3}`) -- and the Recheck invocation above
covers `both` at 999 tokens, so those variants were exercised and recorded as matching.

**It is not the sequence.** Two inputs with unrelated residue order agree at each
length and disagree across the threshold:

```
                                       913 tok   850 tok
prefix of a 933-residue sequence       differ    byte-identical
shuffled 913-mer, same composition     differ         --
shuffled 850-mer, unrelated again        --      byte-identical
```

So the boundary near 880 tokens is a property of the length, which is what a tiling or heuristic
change looks like and not what one unlucky input looks like.

**It is neither the toolchain nor the input: it is `8b9cae88e`.** Bisected, same card and same
input either side:

```
8b9cae88e~1   913 tok  byte-identical     850 tok  byte-identical
8b9cae88e     913 tok  differ             850 tok  byte-identical
faster tip    913 tok  differ             850 tok  byte-identical
```

The bisect is closed at both ends: from `8b9cae88e` to B81 the only further change in this TU is
the ldmatrix compiler clobber (PLUMB), so no commit between them can be contributing.

The toolchain was ruled out first, and both attempts are recorded here so nobody repeats them:
rebuilding on this note's exact `nvcc 12.8.93` with its exact cuBLAS `12.8.4.1` still differs at
913 tokens. (For anyone swapping libraries: the binary carries an `RPATH`, so `LD_LIBRARY_PATH`
is ignored; `LD_PRELOAD` works and `LD_DEBUG=libs` proves it did.)

**Why `ROW`/`COLUMN` and not the others.** `enum Kind { OUTGOING, INCOMING, ROW, COLUMN }`, so the
traced variants are `Kind)0`=OUTGOING, `Kind)1`=INCOMING, `Kind)2`=ROW, `Kind)3`=COLUMN. The
commit's diff:

```c
-    if constexpr (K == OUTGOING || K == INCOMING) {
-      for (int j = 0; j < 12; ++j) { float d = v[j] - mean; ss += d * d; }
-    }
+    for (int j = 0; j < 12; ++j) { float d = v[j] - mean; ss += d * d; }

-    float inv = rsqrtf(((K == ROW || K == COLUMN) ? fmaxf(ss / C - mean * mean, 0.f) : ss / C) + 1.e-5f);
+    float inv = rsqrtf(ss / C + 1.e-5f);
```

`OUTGOING`/`INCOMING` already used two-pass centered variance and are untouched; `ROW`/`COLUMN`
moved to it from the one-pass `ss / C - mean * mean`. At 850 tokens only `Kind)0`/`Kind)1`
dispatch, so nothing changes; at 913 the rewritten pair enters.

**The change was deliberate and its comment says so**, dropping "variance formulas" from the list
of things matched:

```
- // Match lnPlaneK, layerNormK and lnPairRowsTransposedK, including their
- //   different reduction orders, variance formulas and half rounding.
+ // Match lnPlaneK, layerNormK and lnPairRowsTransposedK sum reduction orders and
+ //   half rounding, using unified two-pass centered variance for all kinds (NAEV95).
```

The originating change is [#1620](https://github.com/sokrypton/colabfold-cuda/pull/1620), which
deliberately corrected cancellation in the fused `ROW` and `COLUMN` paths (PLUMB). The reference
readers were not changed with it: the ordinary reader at `pairtrack.cuh:99` and the transposed
reader still subtract the squared mean, while the triangle branches were already centered. The
divergence is therefore expected and permanent for these two kinds, not a regression, and the
centered calculation is the one to preserve.

Which calculation is the more accurate is not settled by anything measured here. Two-pass centered
variance avoids the cancellation that `ss / C - mean * mean` needs `fmaxf(..., 0)` to guard, and
#1620 was made for that reason, but a differing output file on its own cannot rank the two.

What is stale is one sentence. "On the 4090 every paired call matched all files" was measured at
parent `fa6494dce`, 3,719 commits before this recheck, and no longer holds past `8b9cae88e` for
inputs that reach `ROW`/`COLUMN`. A default-on decision resting on it would be resting on a
measurement of different code. A fair restatement is: bit-identical for `OUTGOING`/`INCOMING`;
`ROW`/`COLUMN` diverge by design since `8b9cae88e`. The owner of that trade may prefer their own
wording.

**Method note, since it cost a night.** The card, the toolchain and the input were all varied --
a matching cuBLAS installed, then a matching `nvcc` -- before anyone checked whether the code
under test was the code the claim described. `git log <the note's parent>..origin/faster -- <file>`
is one command and points straight at the answer. When a documented result does not reproduce,
diff the code before diffing the environment.

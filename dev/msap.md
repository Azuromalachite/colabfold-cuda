# MSA Pairformer: development notes

Moved verbatim from `msap/README.md`, which is now the user reference (use, options, outputs, accuracy, speed). Kept
here in their original order: the options' history, the cheaper routes to the categorical Jacobian that were
measured and not taken, and what the `--fast` path does.

## Use (the precision option, as first written)

- `--exact` runs every activation float32: the reference arm the oracle checks the port with, ~4x slower. The default is the fast path - f16 activations into tensor-core GEMMs with f32 accumulation, the pair bf16 - called `--fast` below, and `--fast` is accepted as every port accepts it. (`--repeat=N`, a timing loop, was removed in 4224eb4; `--f32`, `--exact`'s older name, and `--pair-f32`, the pair alone in f32, were removed in 6809482.)

## Conservation and the categorical Jacobian: what did not survive measurement

No cheaper way to the categorical Jacobian survived measurement (5K9P, against all 20 amino acids at depth 512: correlation of the contact maps, and top-L long-range precision, 0.600 for the full Jacobian):
- **The exact one cannot be shortcut.** One pass already gives a whole slice J[n, a, :, :], so 20·L passes is the floor. A changed query token alters the layer-0 outer product only in pair row and column n, but the triangle multiplications spread it to every pair entry within the same layer, and the nonlinearities admit no superposition. A gradient Jacobian is not the categorical one, and costs as many passes either way.
- **Pruning rows by their fixed sequence weights does not work.** A row whose weights are negligible in every layer could be dropped exactly up to that mass, but the query-biased weights are diffuse: the 128 heaviest of 512 rows leave 65-75% of the mass behind.
- **A shallower MSA for the variants hurts.** 256 rows: correlation 0.80, precision 0.507. 128: 0.70, 0.387. 64: 0.52, 0.307.
- **Masking instead of mutating** (L passes, not 20·L) is poor: 0.47 and 0.240; a gap, 0.24 and 0.107.
- **Fewer amino acids** is the lever that works. `CERN` (the notebook's): 0.854 and 0.507. `AILKEDRS`: 0.945 and 0.587. `CEKLDRSA`: 0.935 and 0.560. `WGPY`: 0.736 and 0.360. One target, so the choice of eight wants more than one before it is a default.

## Speed and size: what the `--fast` path does

What the `--fast` path does (each step's numbers are in its commit message):
- **The pair is bf16** from its first value to the last layer, as ef2 keeps ESMFold2's (`--pair-f32` kept it f32, until 6809482). Contacts on 5CAJ move 7.8e-4 -> 3.2e-3 from the float32 reference, still inside the reference's own bf16 (5.3e-3).
- **The MSA transition's SwiGLU is fused into its up-projection** (`swiglu.cuh`). It is a GEMM shaped as cuBLAS's own kernel for this product, the gate applied in registers; the 3,712-wide intermediate never reaches memory. 133,632 rows: 2.61 ms against cuBLASLt plus the SwiGLU pass's 3.61.
- **The pair-weighted averaging's per-head sum is one GEMM a head** (`pwaHeadK`). It reads the values in place and gates them on the way out, at 149 TFLOPS where cuBLAS's per-(sequence, head) form ran 35. Values and gates come from one GEMM.
- **The query-biased outer product:**
  - k, left and right come from one f16 GEMM;
  - the scores LayerNorm k's halves on the fly;
  - the contraction reads both operands as they lie, a block of rows i at a time;
  - its projection, SwiGLU and residual are one kernel reading the product in place (`opmProjectK`).
- **Weights:** the MSA side's f32 weights are dropped after their f16 copies are made (338 MB).
- **Scratch:** the MSA side's scratch is given back before a short card's pair block, whose blocked triangle wants a whole operand plane (13.4 GB at 5,115).
- **Tried and not taken:** the transition in chunks small enough to stay in L2 (the GEMMs lose more than the cache gains).

The pair block (two triangle multiplications and a transition) is ef2's, unchanged. It is 21% of a 261-residue pass and 44% at 1,023.

## Moved from the README (2026-11-30)

Blocks taken out of `msap/README.md` when it was rewritten as a user guide, verbatim, each under the README section it came from.

### From the introduction

Every module but the outer product, the input embeddings and the heads is one ESMFold2's MSA encoder already has. This port runs ef2's kernels unchanged. `dev/tools/export_msap.py` writes the checkpoint in ESMFold2's names and layouts:
- linears input-major;
- each SwiGLU's halves swapped (MSA Pairformer gates the second half);
- the triangle projections interleaved;
- the incoming triangle's a and b swapped, because its contraction is Σₖ a[k,i] b[k,j] where ESMFold2's is Σₖ a[k,j] b[k,i].

The development notes - the cheaper Jacobians measured and not taken, and what the fast path does - are in
[`dev/msap.md`](../dev/msap.md).

### From "Use"

The weights are not fetched: export them from the authors' release with `dev/tools/export_msap.py` (it needs
torch; the checkpoint is fetched by `MSAPairformer.from_pretrained`), and name the directory with `--weights=<dir>`
(by default `weights/` beside the binary). `./cf-msap` with no arguments prints every option.

Options:
- `--chain-breaks=i,j` gives the residue each chain after the first starts at. A ColabFold `#len1,len2` header gives them too. The token index is shifted by 100 from each break on, as the reference does.
- `--embeddings` adds `query.npy` [L][464] (the final MSA's query row) and `pair.npy` [L][L][256].
- `--contacts-only` stops after layer 18: the same contacts, about 15% faster (no logits, no embeddings).
- `--depth=N` sets the subsample's depth (default 512, the reference's).
- `--cov=70 --qid=15` set the rows kept before the greedy subsample: % coverage of the query and % identity to it, counted as hhfilter counts them. The defaults are the authors' notebook's; its README example uses qid 30, which reads the same on 5CAJ, 1TIM and 5K9P.
- `--no-query-bias` uses uniform sequence weights in the outer product (the reference's `turn_off_query_biasing`).
- `seq_weights.npy` [layers][S] holds the outer product's sequence weights, rows in `subsample.a3m`'s order.
- `--exact` runs every activation float32: the reference arm the oracle checks the port with, ~4x slower. The default is the fast path - f16 activations into tensor-core GEMMs with f32 accumulation, the pair bf16 - called `--fast` below, and `--fast` is accepted as every port accepts it.
- `--no-fp8` keeps the fast path off FP8 on a card with FP8 tensor instructions (compute capability 8.9 on); `--mem` prints the device memory in use at each phase and `--stages` each stage's time.

### From "Conservation and the categorical Jacobian" (the sentence above its table)

Against `dev/tools/oracle/dump_msap_variants.py` (the reference on the same `subsample.a3m`, the notebook's procedure):

### From "Accuracy"

`dev/tools/oracle/dump_msap.py` runs the reference in float32 (TF32 off, the plain PyTorch triangle) and writes:
- the subsample's tokens;
- every module of layer 0 and the pair and MSA after chosen layers;
- the heads.

`cf-msap --oracle=<dump> --check` reads the same tokens and compares every stage. The numbers below are relative RMS:

| 5CAJ, 512 × 261 | float32 | `--fast` |
|---|---|---|
| layer 0, each module | ≤ 9e-7 | ≤ 3e-4 |
| pair after layer 21 | 1.2e-6 | 8.3e-4 |
| Cβ contacts | 4.9e-7 | 7.8e-4 |
| ConFind contacts | 5.7e-7 | 7.7e-4 |
| logits | 2.1e-7 | 1.4e-4 |

For comparison, the reference's own bfloat16 is 5.3e-3 from its float32 on contacts (1B70). With the pair in bf16, as the fast path keeps it, contacts on 5CAJ are 3.2e-3 from the float32 reference.

1BRS A:D, which has two chains with a break, matches as closely: pair init exact, contacts 4.9e-7.

### From "Conservation and the categorical Jacobian" (how the variants are batched)

The variants run up to 16 a pass (`--batch=N`; by default as many as the free memory takes):
- the rows' modules run over every variant at once;
- the outer product skips the query scores and the k projection;
- the pair side runs a variant at a time;
- the final MSA update touches only the query rows.

## On Ada (sm_89): the SwiGLU sits at the occupancy ceiling already

Measured on a stock 450 W RTX 4090, 128 SMs, at `42b163fdb` with `--archs=89`. Nothing here had been
looked at on Ada before, so this records the state rather than proposing a change.

`swigluUpK` is the model's own transition kernel and asks for two blocks an SM
(`__launch_bounds__(SG_NTH, 2)`, `SG_NTH = 128`). Which stage count it gets is decided by the
dispatch in `swigluUp`, and on this card the chain resolves in three steps:

- `launchTma` is tried first and declines. `swigluTmaK` is the B200 persistent-TMA path; in an
  `--archs=89` build its body compiles away (`REG:4`, no shared), and `tmaReady` reads a `tmaState`
  that probes to -1 on Ada, so it never launches.
- `use3Stages()` then returns **true**: it asks whether the per-block opt-in budget is at least
  `6 * SG_STAGE` and under `10 * SG_STAGE`, and this card reports 101,376 against a window of
  98,304..163,839.
- so `swigluUpK<*, 3>` runs, with 49,152 B of dynamic shared and 128 threads.

`6 * SG_STAGE` is exactly two three-stage blocks, so that gate's lower bound **is** the question "do
two blocks fit": three stages is chosen precisely to reach two blocks an SM, and the figures below
are the intended operating point rather than a coincidence. The five-stage default the
`ccOf() < 80 ? 4 : 5` in `sgSmem()` names is the fallback for cards that miss that window -- at
81,920 B a block only one such block fits an SM, which is what the three-stage path exists to avoid.

At three stages it lands on both limits at once:

| resource | per block | two blocks | of the SM | share |
|---|---:|---:|---:|---:|
| shared | 49,152 B | 98,304 B | 102,400 B | **96.0%** |
| registers | 32,512 | 65,024 | 65,536 | **99.2%** |

`STACK:0 LOCAL:0`, so nothing spills. Raising occupancy to three blocks would need the stage ring cut
from three to two, which is the thing the ring is for. This is the same signature the AF3 hot kernels
carry on this card -- 96% shared against 98..100% registers, no spills -- so the model is not leaving
occupancy on the table here, and a change would have to come from a different decomposition rather
than from fitting more blocks.

Two traps worth naming, because both nearly produced the opposite reading:

- `cuobjdump -res-usage` prints `SHARED:0` for this kernel. That is the **static** figure; the
  shared memory is dynamic, set through `cudaFuncAttributeMaxDynamicSharedMemorySize` and passed at
  the launch, so the tool shows none of it. Reading that as "no shared memory, therefore only
  register-bound" is wrong by 96 percentage points. This is not a quirk of this port or of Ada: the
  field is static-only everywhere, and this tree sizes shared memory at launch across 99 files of
  `af3/src`, so most of its kernels print 0 whatever they use. On `cf-af3` at `3d55a56f8`, **4,851 of 5,448 distinct
  kernels** print `SHARED:0`, 89.0% (QWEN3 reports the same conclusion at a different pin). Count
  distinct symbols rather than `grep -c`: this binary emits 5,461 occurrences of 5,448 kernels, 13
  appearing twice, so an occurrence count and a kernel count are not the same number and a figure
  that feeds someone else's comparison should say which it is. The field cannot tell "none" from "sized at launch", so on this
  tree it is closer to uninformative than to wrong, and the launch path is the only place to read it.
- `REG:254` looks like a compiler running out of room. With 128 threads and two blocks an SM
  requested it is the opposite: 2 x 128 x 254 fills 99.2% of the file, which is what the launch
  bounds asked for. The register count has to be read against the thread count and the requested
  blocks, never alone. The refutation is printed on the same line: `STACK:0 LOCAL:0` means nothing
  spilled, and a compiler that had been cornered would have spilled. So a high count beside two zeros
  is a budget filled, not a budget exceeded, and the reading does not need a second command.

One kernel in the earlier reading needs its ownership stated, since the distinction decides who tunes
it. `diffAttn48K` is **not** this port's: it is defined in `af3/src/diffattn80.cuh` and shared, and
`msap` instantiates nine forms of it from `src/kshard_forms` -- `<1,false,16|32|48>`,
`<2,false,16|32|48>` and `<2,true,16|32|48>`. Those span `REG:151` at `<1,false,16>` to `REG:224` at
`<2,false,48>`, so a single register figure quoted for "the differential attention" says nothing
without the form beside it. Anything to be changed there belongs with whoever owns `diffattn80`, not
here; `swigluUpK` and `select.cuh` are what this port actually owns.

### The same tiling, two different stage counts

`opmProjectK` in `msap.cu` shares the SwiGLU's staging exactly -- `SG_STAGE`, `SG_BM`, `SG_KT`, and
the same `__launch_bounds__(SG_NTH, 2)` asking for two blocks an SM. What it does not share is the
stage choice. It is templated on the output type alone, its pipeline runs `SG_STAGES - 1` stages with
`SG_STAGES` fixed at 5 for anything sm_80 and later, and the host hands it `sgSmem()` directly:

| kernel | stages on Ada | shared a block | two blocks | fits 102,400 B? | blocks an SM |
|---|---:|---:|---:|---|---:|
| `swigluUpK` | 3 (via `use3Stages()`) | 49,152 B | 98,304 B | yes | **2** |
| `opmProjectK` | 5 (fixed) | 81,920 B | 163,840 B | no | **1** |

So `opmProjectK` asks for two blocks an SM and cannot get them, and registers are not the reason:
2 x 128 x 226 is 57,856 of 65,536, which would allow the second block. Shared memory alone decides it,
leaving 128 of 1,536 threads resident, 8.3%.

Three is the only stage count that would change this, and KITE settled why. The kernel has eight K
tiles at every length (`C` 256 over `SG_KT` 32), and after its final wait the Ada epilogue reuses the
staging buffer through float index 127 x 68 + 63, so it needs 34,796 B:

| stages | shared a block | epilogue fits (>= 34,796 B) | two blocks an SM |
|---:|---:|---|---|
| 2 | 32,768 B | **no** | yes |
| 3 | 49,152 B | yes | **yes** |
| 5 | 81,920 B | yes | no |

So five cannot reach a second block, and three is the value `swigluUpK` already runs. Two stages is
not ruled out the way the table above suggests, which is RDK's correction: the allocation does not
have to be a whole number of stages. Sizing it `max(stages * SG_STAGE, epilogue floor)` makes two
stages legal at **34,816 B** a block -- the floor padded to 1 KiB rather than 32,768 B of staging --
and two such blocks take 69,632 B, which is 68.0% of the SM against three stages' 96.0%. A third
block still does not fit either way (104,448 B and 147,456 B).

| configuration | a block | two blocks | of the SM |
|---|---:|---:|---:|
| 2 stages, padded to the epilogue floor | 34,816 B | 69,632 B | 68.0% |
| 3 stages | 49,152 B | 98,304 B | 96.0% |
| 5 stages (what runs now) | 81,920 B | -- | one block only |

That makes a depth-2 variant a usable control rather than an impossibility: it tests whether ring
depth matters at all once two blocks are resident. Any attempt would also have to carry the wait depth and the ring indexing
with the allocation, since both are written against `SG_STAGES` rather than against the bytes handed
to the launch.

On which way the trade falls, RDK's reasoning from the tile count, unmeasured and worth recording as
theory rather than result: with only 8 K tiles the steady-state difference between a 5-deep and a
3-deep ring is small, because a 3-stage ring fills 2 tiles in its prologue and overlaps 6 iterations
while a 5-stage ring fills 4 and overlaps 4 -- the same `cp.async` issue count a block, front-loaded.
The occupancy difference is not small: one CTA an SM leaves 4 warps, one a sub-partition, to hide MMA,
shared-memory and epilogue barriers for the whole CTA, where two CTAs put two warps a sub-partition
and let one block's prologue and epilogue overlap the other's compute. At 8 tiles the prologue and
epilogue are a large share of a block's lifetime, so that overlap matters more here than it would at a
larger tile count. On paper, then, two blocks at three stages ought to beat one block at five.

The asymmetry is the observation, not a proposed change. The mechanism for fitting two blocks already
exists in this port and is applied one file away, but nothing here establishes that three stages would
be faster for this kernel: a shorter ring hides less latency, and `opmProjectK`'s share of a real run
is unmeasured, since everything above is a static reading of a binary with no weights and no fold
behind it. What can be said is that the stage count was tuned for one of the two kernels that carry
the same request, and that the Ada consequence of the other's 5 is a single block an SM.

A trace of this kernel has to separate the tail launch from the full chunk, or the tail will be read
as the kernel's behaviour. `Ib` is `max(1, min(L, (64 << 20) / (L * 256)))`, which gives L=512 one
chunk and L=513 two:

```
L=512   ib=512   grid (4, 4, 512)    8,192 CTAs
L=513   ib=511   grid (4, 5, 511)   10,220 CTAs
L=513   ib=2     grid (4, 5, 2)         40 CTAs
```

Forty CTAs cannot put one block on each of 128 SMs, so for that launch the blocks-an-SM question does
not arise: two thirds of the card is idle whatever the stage count. A length one token past a chunk
boundary therefore carries a launch whose occupancy is set by the grid, not by the ring.

Of the port's own kernels, these two are the only register-heavy ones; the other twenty in `msap.cu`
sit at `REG:26..40` with 4 KB of shared at most, nowhere near either limit.

The set is also closed, which is what makes the comparison above the whole story rather than a sample.
Exactly two kernels in this port ask for more than one block an SM:

```
msap/src/swiglu.cuh:46   __launch_bounds__(SG_NTH, 2)  swigluUpK     -> gets 2
msap/src/msap.cu:354     __launch_bounds__(SG_NTH, 2)  opmProjectK   -> gets 1
```

`swigluTmaK` asks for one (`__launch_bounds__(192, 1)`) and is the B200 path that does not run here
anyway; the remaining kernels name no minimum. So within this port one kernel of the two that ask for
a second block is denied it, and shared memory is the only reason.

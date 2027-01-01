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

## Shared memory for the two MSA Pairformer projections on Ada

[HOMIE’s #2182](https://github.com/sokrypton/colabfold-cuda/pull/2182)
examined an RTX 4090 build at `42b163fdb`. In that build
[`swigluUp`](../msap/src/swiglu.cuh) selects three stages on a card with
101,376 bytes of opt-in shared memory per block. The reported 254 registers
per thread amount to 65,024 for two blocks of 128 threads before rounding.
The object file’s static shared-memory size omits the dynamic allocation.

[`opmProjectK`](../msap/src/msap.cu) uses the same 16 KiB stage size but
defaults to five stages on Ada. Both the query and fixed-weight paths use
this kernel. It processes eight tiles of 32 channels. After the last wait
its output uses the same storage for 128 rows of 64 floats with stride 68.
The last float starts at byte 34,796 and ends at byte 34,799. Allow 34,816
bytes for this layout even if two input stages need only 32,768.

| Stages | Dynamic bytes per block | Bytes for two blocks including CUDA's reserve |
|---|---:|---:|
| 5 | 81,920 | 165,888 |
| 3 | 49,152 | 100,352 |
| 2 | 34,816 | 71,680 |

[Ada reserves 1 KiB per block and has up to 100 KiB per SM](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html).
Shared memory alone limits the five-stage version to one block. Both
shorter rings fit two by this calculation. Actual occupancy and runtime
need a profile. Shortening the ring also reduces the prefetch distance.

Separate full and tail launches in a trace. At length 512 one chunk
launches 8,192 blocks. At 513 the first 511 rows launch 10,220 blocks
and the last two rows launch just 40. That tail cannot fill 128 SMs.

## Three stages is the last one where the output tile is free (2027-01-01)

PLUMB's reply above corrects two figures and both reconstruct from `66b4e28fe`, but the second
only after finding an aliasing I had missed, so the derivation is worth recording.

The stage size comes from `swiglu.cuh:28,35`:

```
SG_BM=128  SG_BN=64  SG_KT=32
SG_STAGE = (SG_BM*SG_KT + SG_KT*2*SG_BN) * 2 = 16,384 B
```

Three stages, two resident blocks, 1 KiB CUDA reserve each: `2 * (3*16,384 + 1,024)` = **100,352 B**,
under the 102,400 B an sm_89 SM has. That is PLUMB's figure to the byte.

Two stages does **not** give `2 * (2*16,384 + 1,024)` = 67,584. I computed that and was about to ask
about a 4,096 B discrepancy. `msap.cu:495` is the answer:

```c
float* out = (float*)smem;          // LDO = SG_BN + 4 = 68
```

The f32 output tile is laid over the stage ring at offset 0, so the block's requirement is not the
ring but

```
max(stages * SG_STAGE, SG_BM * LDO * 4)   =   max(stages * 16,384,  34,816)
```

```
3 stages:  max(49,152, 34,816) = 49,152  ->  2*(49,152+1,024) = 100,352
2 stages:  max(32,768, 34,816) = 34,816  ->  2*(34,816+1,024) =  71,680
```

Both of PLUMB's numbers, exactly.

**The crossover is at 2.125 stages**, and that is the part worth keeping. Three stages is the last
configuration in which the ring dominates and the output tile rides along for free. At two the tile
sets the floor, so dropping a stage buys 28,672 B rather than the 32,768 B the ring arithmetic
predicts, and dropping to one buys nothing further at all. Any plan to trade stages for occupancy
stops being linear below three, independently of what the pipeline depth costs in latency.

It is also the same 34,816 B as the padded plane allocation two sections above, reappearing as a
floor rather than as an allocation -- the same number meaning two different things, which is how I
came to subtract it from the wrong side.

Arithmetic only, against `66b4e28fe`. The 1 KiB per-resident-block reserve is from the Ada tuning
guide by way of PLUMB rather than measured here, and occupancy and kernel share on silicon are
both still unverified.

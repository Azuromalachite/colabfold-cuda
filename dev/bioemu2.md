# BioEmu2: development notes

Moved verbatim from `bioemu2/README.md`, which is now the user reference (use, flags, outputs, accuracy, speed). Kept
here in their original order: the int8 blob's check, how the port is made fast, the notes beside the timings, and
what is not done.

## Held to the reference (the int8 blob)

The int8 blob decodes to af3-any-model's own dequantised values (`--compare-weights=<float32 dir>`, removed in 6809482: the worst
tensor's relRMS against float32 is 9.544e-3 on both sides, to four digits), so the int8 fold's residual - trunk
5e-3 to 7e-3, distogram 2.7e-2, denoiser 2.4e-2 at sigma 160 - is the quantisation, not this port. 🔴 A denoiser
output is compared over the REAL atoms: a padding atom's coordinates are undefined on both sides (under f16 its
state saturates where the reference's grows).

## How it is made fast

Two of these run in both paths, because they leave the arithmetic unchanged - the batching of samples and the
four-lane window attention; the other two are what `--fast` adds (f16/bf16 tensor cores and ef2's fused trunk kernels).

- **The samples go through each denoiser call together (both paths)**, and everything that depends on sigma alone - the single
  conditioning and every layer's conditioning projections, the atom side's too - is computed once a call on the T
  token rows: the atom stream is conditioned on its token's row broadcast to atoms, so its `cond_2` is the same for
  every atom of a token and every sample (an atom row reads it through a map; a padding atom reads a zero row, as the
  reference conditions it). Exact: the float32 oracle is unchanged by it.
- **The trunk's pair track is ef2's** (`--fast`) fused 256-channel kernels (`triangle256` / `transition256`, the
  ESMFold2 trunk's), each block's weights re-laid once into ef2's layout (`fasttrunk.cuh`; 🔴 the incoming
  triangle's a and b swap, because ef2's incoming contraction is `sum_k a[k][j] b[k][i]` and Boltz's
  `sum_k a[k][i] b[k][j]`): 494 tokens 7.4 -> 1.6 s for four passes.
- **The denoiser's GEMMs are f16** (`--fast`) on the tensor cores, their inputs written in f16 by the norm or gate before them,
  fc1 | fc2 one GEMM - except 🔴 **fc3, whose input is a SwiGLU product reaching 1.3e5** (f16 stops at 65,504: the
  first fold came back NaN), which takes bf16. fc1 | fc2's own outputs peak at 1,059 over a whole fold.
- The windowed atom attention splits each query's 128 keys over four lanes, merged by shuffles (both paths: the
  float32 kernel is the same four-lane form).

## Timings (the notes beside the table)

The first fold of a process also derives the re-laid trunk weights and the f16 mirrors; a resident `--serve`
process pays that once (6MRR's trunk 226 -> 100 ms warm, the warm fold byte-identical to the cold one). Without
`--fast` (float32 everywhere) 494 tokens is trunk 7.4 s and 81 ms a step. At 71 tokens the denoiser keeps the GPU
~90% busy at ~12 us a kernel - short kernels, not launch gaps - so a CUDA graph would win at most ~10% there.

## Not done

- The token attention is cuBLAS (per sample, a softmax kernel between): ~10 ms of a 58 ms step at 494 tokens.
  BioEmu2's token heads are 48 wide, which none of af3's flash kernels take.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

The A100 (40 GB SXM4), int8 weights, `--fast`, 5 samples, 200 steps, a process's first fold:

| tokens (atoms) | inputs | trunk (4 passes) | static context | sampler | a step (5 samples) |
|---|---:|---:|---:|---:|---:|
| 71 (599), 6MRR | 43 ms | 226 ms | 47 ms | 3.04 s | 15 ms |
| 255 (2,058), 5CAJ | 40 ms | 569 ms | 49 ms | 6.43 s | 32 ms |
| 494 (3,740), 1TIM A:B | 41 ms | 1,612 ms | 71 ms | 11.54 s | 58 ms |

Fold accuracy, 6MRR from its sequence alone (its crystal, CA RMSD, 5 samples): this port 2.78-3.04 A (mean 2.875,
int8; 2.80-3.04 / 2.88 on the float32 blob), af3-any-model's own `run_alphafold.py --model bioemu2` 2.88-3.20 A
(mean 3.06). Bond geometry against the CCD's ideals on the same targets as colab's own samples: ligand + SEP 0.084
against 0.077 A, RNA + DNA 0.037 against 0.036, mainchain 0.034 and side chains 0.052 on both.

## Moved from the README (2026-11-30)

Blocks taken out of `bioemu2/README.md` when it was rewritten as a user guide, verbatim, each under the README section it came from.

### From the introduction

A native CUDA/cuBLAS BioEmu2 (microsoft/bioemu2, checkpoint `bioemu2-preview`, MIT), held stage by stage to
af3-any-model's port (`network/bioemu2.py` on its colab branch, itself held to the vendor at 0.000 A) on the same
input. It reads af3-any-model's own blob (`diffuser/~/bioemu2`: the vendor's PyTorch names and `(out, in)`
layouts), and its input comes from the native featuriser (`cpp/featurise`, `bioemu2-featurise`; LocalFold's page featuriser,
`shared/bioemu2/featurise.js`, byte for byte). Steering runs here too: `--sampler=edm_gd|edm_fk|edm_fkc`.

It runs:
- the input embedder: per-atom features and the windowed atom pair, three sliding-window conditioned layers
  (32 queries, 128 centred keys), the mean over each token's atoms -> `s_inputs` (455);
- `z_init` (method conditioning, relative position, token bonds, contact conditioning) and four trunk passes, each
  4 MSA layers (pair-weighted averaging, outer product mean over valid rows, the two Boltz triangle
  multiplications, transitions) then 48 PairMixer blocks (triangle out, triangle in, transition);
- the distogram (Boltz's 64 bins over 2-22 A), whose P(d < 8 A) is the contact map;
- the dual-stream denoiser: 16 layers of a windowed atom transformer and a full 768-wide token transformer, both
  adaLN-Zero on the single conditioning, coupled through every token's centre atom; EDM preconditioning, sigma_data 16;
- Boltz's realigning EDM sampler (gamma 0.8 above sigma 1, noise 1.0, step 1.5 structure / 1.0 equilibrium,
  rho 7, sigma 4e-4..160, 200 steps, a 0 appended), every sample centred on its real atoms.

There is **no confidence head** in this checkpoint: the PDB's B-factors are zero and the confidence files carry
`null` pLDDT, PAE and pTM (and say why) beside the contact probabilities.

The development notes - how it is made fast, the int8 blob's check, what is not done - are in
[`dev/bioemu2.md`](../dev/bioemu2.md).

### From "Use"

It featurises in the same process and folds (on the fast path unless `--exact`); the int8 weights (490 MB) are
fetched once into `~/.cache/localfold/af3am-bioemu2` (`cpp/featurise/fetch-weights bioemu2`, pinned in fetch.h), or
under `--weights-dir=<dir>`. `./cf-bioemu2 --help` lists every flag.

| binary flag | default | |
|---|---|---|
| `--samples=N` | 5 | samples (all through each denoiser call together) |
| `--steps=N` | 200 | sampler steps (at least 2) |
| `--seed=N` | 0 | this port's own draws (a seeded mt19937 per sample): a different sample from the reference's |
| `--step-scale=S` | the mode's | |
| `--passes=N` | 4 | trunk passes |
| `--exact` | off | float32 throughout - the oracle's arm; the default is the fast path (f16/bf16 tensor cores; `--fast` is still accepted) |
| `--fp8` | off | on a card with FP8 tensor instructions (compute capability 8.9 on), the trunk's FP8 forms (ef2's e4m3 triangle); `--no-fp8`, the default, still accepted |
| `--mem` | off | device memory in use at each phase, and the largest scratch buffers |
| `--sampler=edm\|edm_gd\|edm_fk\|edm_fkc` | edm | the vendor's samplers; the steered three read the input's steering tables, which the featuriser writes when one is chosen (not with a propagation) |
| `--potentials=<yaml>` | the vendor's | steering potentials, as the vendor's flag |
| `--weights-dir=<dir>` | `~/.cache/localfold` | where the weights are kept, and downloaded to when absent |

The binary also folds an already featurised directory, `./cf-bioemu2 <input dir> --weights=<dir>`, where `--weights=`
names a directory holding a `bioemu2*.bin.zst` (the float32 blob for the oracle) and:

| | |
|---|---|
| `--serve=<dir>` | stay resident (common.cuh's serveJobs), each `<id>.job` an input dir and flags |
| `--oracle=<dir>` | `oracle_input.py`'s conversion of a reference dump: every stage's relRMS |

### From "Held to the reference"

`python3 bioemu2/gate.py` (and `--only=oracles` / `--only=folds`, `--write` to re-record). The oracle arm runs
every fixture in `fixtures/bioemu2` that has a dump in `oracle-dumps/`, the denoiser fed a REAL sample
re-noised at sigma 160 / 16 / 1 / 0.05 plus a propagation call at a 1 ns lag, from our trunk and from the
reference's own. Worst stage relRMS on the float32 blob:

| target | float32 | `--fast` |
|---|---:|---:|
| 6MRR (71 tokens, single sequence) | 2.1e-6 | 2.2e-3 |
| 6MRR + SEP@3 + GOL | 1.6e-6 | 2.9e-3 |
| RNA + DNA | 3.6e-6 | 3.1e-3 |
| 6MRR + a SMILES glycerol | 2.5e-6 | 2.0e-3 |
| 6MRR equilibrium, two contacts | 2.1e-6 | 3.2e-3 |
| heteromer (156 tokens, 41 paired MSA rows; one pass) | 1.6e-6 | 1.7e-3 |

## 2026-11-30: the 6MRR fixture was 71 residues

`fixtures/bioemu2/6mrr.json` (and `6mrr-gol-sep.json`, `6mrr-nag-ret.json`, `smiles.json`) carried a 71-residue
sequence: K14, E43 and D64 twice, read from the crystal's alternate conformers (altlocs A and B) as residues. The gate's
CA reader took both altlocs too, so the crystal also gave 71 CAs and the two agreed with each other. Every "6MRR"
accuracy figure for BioEmu2 before this date - this port's 2.78-3.04 A and af3-any-model's 2.88-3.20 A - is that
71-mer's. The fixtures carry the real 68-residue sequence now, the gate keeps altloc A only, and the baseline was
re-recorded: 1.55-1.57 A (mean 1.56). The timings were taken on the real 68-mer and are unaffected.

## FP8 off by default (issue #19, 2026-12-14)

BioEmu2's only FP8 is its trunk's: the pair track borrows ESMFold2's fused 256-channel triangle, whose FP8 form stores
the operands a, b and the output gate in e4m3 unscaled and runs the input kernel on e4m3 MMAs (ESMFold2's FP8
transition needs a bf16 pair and BioEmu2's is float32, so it never runs). The trunk runs once a job and every sample
is conditioned on it, so its error is shared: it moves the ensemble, which a thresholded population picks up where
one structure does not. A user's L40S read a docked fraction of 97.0% with --exact and --no-fp8 and 60.0% with FP8,
76 of 200 paired samples crossing the 4 A cut.

Measured, 5CAJ (261 tokens, fixtures/5caj-a.a3m), equilibrium, 200 steps, samples paired by seed against --exact on
the same card (the L4's float32 samples are bit-identical to this A100's):

| arm | median | p90 | max | trunk | sampler |
|---|---|---|---|---|---|
| L4 --no-fp8 | 0.014 A | 0.047 | 0.052 | 4.52 s | 43.0 s |
| L4 FP8 | 0.268 A | 0.761 | 1.136 | 4.12 s | 42.9 s |
| A100, the 16-bit path | 0.013 A | 0.035 | 0.063 | | |
| A100, e4m3 round trip of a, b and gate emulated (24 samples) | 0.085 A | 0.363 | 0.634 | | |

(the float32 ensemble's own sample-to-sample spread: 1.55 A). No defect found: the e4m3 operands' range is ESMFold2's
(a third below e4m3's smallest normal, about 1e-6 of them above 448, max 1,056; round-trip relRMS 0.027), the null
pair mask and the incoming direction's transposed gate (t2Row) are handled. The emulation gives a third of the real
shift; the rest is presumably the input kernel's e4m3 MMAs, not isolated. FP8 is worth 0.5 s of a 47 s job, so it is
off unless --fp8.

### The factored s_to_q mixer at any row count where the card has room (A100, 2026-12-15)

`s2qMixerHalf` fell to the unfactored mixer (all 896 columns projected per atom row, through the 128 MB-chunked
`transitionHalf`) whenever the atom rows outgrew that chunk - 9,362 rows at I 1,792, so five samples of 5CAJ (10,560 rows)
never took the factored form. The factored form holds its widened atom rows whole (RN x 2I f16 + the gated RN x I); it is
now taken wherever `roomFor` has them. 5CAJ + alignment, 5 samples x 200 steps: sampler 3,350 -> 2,910 ms (1.15x; the
s_to_q widening was 806 ms of the profile at 252 us a call). Seed-spread, 12 seeds, against the previous build: PASS (median
0.646 both; ref-vs-new 0.003-0.041 A a seed - the sums' order). bioemu2 gate ok (its cases are under the chunk: unchanged).
Builds for sm_75/89.

### The factored s_to_q mixer's atom GEMM and SwiGLU in one kernel (A100, 2026-12-15)

`s2qAtomSwigluK`: the 128 atom columns' product (K 128, whole in shared memory) for a 128 x 128 tile of fc1|fc2's interleaved
output, the token rows' parts added in the epilogue as `swigluS2QInterleaved8K` adds them, a and b paired across the quad by
one shuffle, g written - the [RN, 2I] f16 product is never stored. 164 us a call against 102 (GEMM) + 104 (SwiGLU). 5CAJ +
alignment, 5 samples x 200 steps: sampler 2,910 -> 2,776 ms (1.05x); the gate's 6MRR 1,097 -> 1,064 ms. g against the
unfused path: relRMS 2-4e-4 (the product kept in f32 where the old path rounded it to f16). Seed-spread, 12 seeds: PASS
(median 0.647 both). 68 KB of shared memory: a T4 keeps the unfused path (fitsSmem). Builds for sm_75/89.

Tried on `s2qAtomSwigluK` and not taken (A100, all byte-identical outputs, sampler at 5CAJ x 5 samples against 2,776 ms):
ncu puts it at 25% occupancy (128 registers and 69 KB shared, two blocks an SM), L2 63% busy, long-scoreboard the top stall.
- the f32 tile staged through shared memory, 16 contiguous columns a thread with 16-byte gathers: 2,790-2,807 ms.
- each tile's token rows (V, B by token, U by sample) staged once in shared memory, ~16 tokens a tile: L2 63 -> 48% busy and
  the kernel 209 -> 239 us under ncu, 2,846 ms - the L2 volume was not what bound it.
- every epilogue gather issued before any is used: 2,875-2,885 ms (at the 128-register cap).

### The trunk's pair-weighted averaging as one GEMM a head (A100, 2026-12-15)

With an alignment (S > 1) `pairWeightedAveraging` ran, per head, a batch of S GEMMs of 32 x 261 x 261 - 4,092 of them on
5CAJ, 1.3 ms a head-call at ~14 TFLOP/s TF32. v, g and o are now held transposed, [(h, c)][(s, j)]: proj_m and proj_g write
that layout (one GEMM each, m = R), a head's averaging is one 261 x S*32 x 261 GEMM (all 8 strided-batched), and proj_o
reads it with a transposed operand. The averaging 167 -> 92 ms over a run, TF32 GEMMs 315 -> 242 ms; trunk (4 passes)
1,245 -> 1,175 ms steady (1.06x; a process's first run reads ~1,040 either way). Structures within 0.0005 A of the previous
build; seed-spread PASS (12 seeds, median 0.649 both); bioemu2 gate ok; sm_75/89 build. Still align1 (T = 261 odd, every
leading dimension T or R): padding T would want the projections to write a padded layout - not tried.

### The pair-weighted averaging in f16 on the 16-bit run (A100, 2026-12-15)

With an alignment (`FAST && S > 4`, as msa_transition beside it) the normed rows, v, g, the softmax weights and o are f16,
f32 accumulation, the residual added to m in f32; still transposed, one GEMM a head. Trunk 1,170 -> 1,068 ms steady (1.09x)
on 5CAJ (4,092 rows). Every sample shares the trunk, so: structures 0.05-0.09 A from the f32 module (CA); seed-spread,
12 seeds x 5 samples: PASS (median 0.650 against 0.649, p 0.398). The gate's cases are single-sequence (unchanged).
- a block walking several 64-column tiles with the atom tile resident, the next weight tile by cp.async (double-buffered)
  and the rows' gathers resolved once a block: byte-identical, and slower at every tile count - 2,859-2,873 ms at 2 tiles
  a block, 2,803-2,811 at 4, 2,897-2,901 at 7, against 2,767-2,777.

### The f16 averaging padded to a multiple of 8 tokens (A100, 2026-12-15)

T = 261 is odd, so every leading dimension of the transposed f16 module was too and cuBLAS took an align-1 kernel for the
averaging (4.9 ms a call). The normed rows are copied into [S][Tp][128] (Tp = 264, pad rows zero; one cudaMemcpy2DAsync),
v and g come out [(h, c)][s][Tp], the weights are padded with zeros: the averaging 78 -> 39 ms over a run. o goes back
unpadded inside the gate kernel, so proj_o stays one GEMM (batched over s it took an align-1 kernel, 22 -> 39 ms). Resident
server, third job: trunk 822 -> 790 ms (1.04x). Seed-spread PASS (12 seeds, p 0.625); gate ok; sm_75/89 build.

Timing note: a fresh process's trunk carries ~240 ms of first-use scratch cudaMalloc (1,060 against 822 ms on a resident
server), and a change that adds a buffer adds to it - time a resident server's third job (/dev/shm/a100-scratch/st/serve_time.py
on this box: one server per binary, the same featurised job N times).

### The outer product mean's contraction in f16 on the 16-bit run (A100, 2026-12-15)

With an alignment (`FAST && S > 4`) the normed rows and a, b are f16 - a and b projected straight into their [S][T*Co]
layouts (no opmPackK) - and the contraction over the S rows (8,352 x ~4,000 x 4,092 a chunk, 571 GFLOP a layer) runs on the
f16 tensor cores with f32 accumulation, where TF32 ran it at 131 of 156 TFLOP/s. Resident server, third job: trunk 789 ->
746 ms (1.06x). Structures 0.066 A (CA, first sample); seed-spread PASS (12 seeds, p 0.443); gate ok; sm_75/89 build.

### The f16 trunk modules against issue #19's paired test (A100, 2026-12-15)

The ensemble test that turned FP8 off - 5CAJ, equilibrium, 200 steps, seed 0, each sample against its --exact twin (Kabsch
CA RMSD) - for the build before today's trunk changes and c89dcf75 (pair-weighted averaging in f16, padded; outer product
mean's contraction in f16), 48 samples each: median 0.017 / 0.016 A, mean 0.030 / 0.033, p90 0.036 / 0.061, max 0.364 /
0.344; > 0.1 A: 2 / 4 of 48. Tip not farther: Mann-Whitney one-sided p 0.268, paired Wilcoxon 0.315. The 16-bit path's
class (0.013-0.014 median in the table above), not FP8's (0.268 median, 0.761 p90). At 16 samples p90 swung 0.032 -> 0.076
between two builds that differ only in summation order - read this test at 48 samples or more.

### Where a 16-bit alignment job stands on the A100 (2026-12-15, after f08a3f2d)

5CAJ + its alignment, 5 samples x 200 steps, a resident server's 3rd job: trunk **695 ms** (1,170 at the start of the
day's work, cold), sampler **2,628 ms** (3,350). Measured and not taken today, so nobody repeats them:
- pwa's gate writing o row-major through a 32 x 32 tile, so proj_o is a plain (T, N) GEMM: the GEMM 1.38 -> 1.17 ms a
  call, the transposing gate 1.81 -> 2.42 - trunk 706 -> 715 ms.
- pwaGateUnpadK flat over its output (a block a row left 251 of 256 threads idle on the second pass at T 261): 1.81 ->
  1.74 ms, ~1 ms a trunk, not worth a commit; eight padded columns a thread in 16-byte loads: 2.70 ms (the unaligned
  rows of T scatter the stores).
- glu80's PLAIN widening + SwiGLU on the sampler's transitions (1,305 and 10,560 rows): 2,752 -> 2,795 ms; it pays only
  on the trunk's 1.07 M-row MSA transition (taken, ec13f483).
- The sampler is 96.3% GPU-busy (2,499 of 2,595 ms, 78,792 kernels, 1.2 us mean gap): a CUDA graph would buy ~3% at most.

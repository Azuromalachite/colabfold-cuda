# ESMFold2 in CUDA: development notes

Development notes for the ESMFold2 port (`ef2/`): what was measured, tried, taken and not taken. The user-facing
reference is [ef2/README.md](../ef2/README.md). Moved here verbatim from that README; the sections keep their
original order, and a dated section records the state on that date.

## The port, in detail

A native CUDA/cuBLAS ESMFold2 (`ef2-fast-600m`: biohub's `esmfold2-fast-600m`), held stage by stage to the references on
exactly the same input:
- the trunk and sampler to biohub's own forward (the `esm` package's `EsmFold2ExperimentalModel`);
- the confidence head to Synthyra's `ConfidenceHead`, out of their own bundle. biohub ships the
  checkpoint without a head; Synthyra trained one on the same frozen trunk.

It runs:
- ESM-C 600M (36 blocks) and ESMFold2's language-model shim;
- the inputs embedder, a sliding-window atom transformer with 3D RoPE;
- z_init and the 24-block pair trunk, four passes. z_init's language-model term is dropped out once a fold (p 0.3, as
  biohub's `fold()` sets it on this tier too: `_lm_dropout_context`, `force_lm_dropout_during_inference`);
- the distogram, the diffusion module and its EDM sampler (200 steps, as `fold()`);
- the confidence head: pLDDT, PAE, pTM and ipTM.

The input is the page's own, built natively: `cpp/featurise/ef2-featurise` is `export_input.mjs` in C++ -
`featuriseForEsmfold2` and `languageModelInput` (shared/esmfold2/featurise.js) over the AF3 featuriser, its
ligands, SMILES and modified residues included - writing the same files byte for byte
(`tools/check-native-featuriser.py`), and the PDB is the page's writer's records. No JavaScript runs on a fold.
Beside it every fold writes AlphaFold 3's `<stem>_confidences.json` (the expected PAE, `token_plddts`,
the token layout) and `<stem>_summary_confidences.json` (pTM, ipTM, mean pLDDT), as af3 does -
what the CUDA backend (python/localfold/worker.py) hands the page. The 300M checkpoint folds through the
same binary (`--weights=<af3am-esmfold2_lm300m> --esmc-weights=<af3am-esmc_300m>`; `./cf-ef2
--out=x.pdb --model=ef2-fast-300m --job=<job.json>`).

## From the guide

### Settings every port shares

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

### The CCD

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it, and its components never enter the per-component cache. Folds are
byte-identical either way: the native featurisers reading the dictionary match the website's, which fetches from
the RCSB, on every case of `npm run test:featurise` (`--ccd=ccd/components.cif`).

## Run, in detail

```
./cf-ef2 --out=6mrr.pdb --sequence=GWSTELEKHREEL...
./cf-ef2 --out=1brs.pdb --sequence=<A>:<D>                  # chains joined by ':'
./cf-ef2 --out=gol.pdb --sequence=<SEQ> --ligands=GOL --modify=SEP@3
./cf-ef2 --out=dna.pdb --sequence=GCGATCGATCGC:GCGATCGATCGC --kinds=dna,dna
./cf-ef2 --out=lig.pdb --sequence=<SEQ> "--smiles=OCC(O)CO"
./cf-ef2 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json
```


The input options are af3's exporter's, resolved the same way:
- `--kinds`: one per chain, protein, dna or rna.
- `--ligands`: CCD codes, fetched from the RCSB.
- `--smiles`: built by shared/chem.
- `--modify`: `CODE@position[@chain]`, modified residues and bases.
- `--job`: an AlphaFold 3 job file read by the page's own reader (`web/job-json.js`): its ligands,
  glycans, ions, modified residues and bases, declared bonds and `userCCD`.

All nine of AlphaFold 3's loadable example jobs fold. On the covalent KRAS/sotorasib job, Cys12 SG to
the ligand's C25 is 1.73 Å: bonded, through the declared bond.

🔴 **Since 2026-12-16 `./cf-ef2` reads only af3-any-model's files** (`esmfold2/<name>.bin.zst` and `lm/esmc*.bin.zst`,
int8 by default, through `ef2/src/walks.inc` and `small_walk.cuh`); the paragraph below is the record. `./cf-ef2` read
the page's own published bundles as they are - the int5
trunk and the int3 ESM-C, fetched once by `cpp/featurise/fetch-weights` from their Hugging Face remotes, 0.35 GB:
their codes go to the device and are decoded there (af3's `Model::loadBundle`; bit-identical to
decoding them on the host, and the load is 127 against 241 ms for the float32 file).

The quantisation costs accuracy, measured on the gate's cases: 6MRR 0.84 -> 1.42 A (pLDDT 78.3 -> 77.2),
1BRS 0.53 -> 0.92 A, ligand bonds 0.047 -> 0.115 A rms, nucleic 0.036 -> 0.063, KRAS pLDDT 88.1 -> 83.7
with the covalent SG-C25 still bonded (1.79 A). The float32 export (`export_weights.mjs`, 2.9 GB, from
the unpublished float32 bundles) is what the oracle checks below use, through `cf-ef2 --weights=`. `./cf-ef2
--sequence=...` (or `--job=`) featurises in its own process on a thread while CUDA starts, uploads the weights and,
during the upload, warms up on a synthetic input of up to 96 tokens; it folds on the fast path (`--exact` for float32)
and takes the fold's flags beside the input's (`--seed=`, `--steps=`, `--inputs-window=`).

The weights come from two float32 bundles: `model-esmc-600m-f32`, and `model-esmfold2-conf-f32`.
The second is biohub's trunk plus Synthyra's head:

```
python3 tools/export_esmfold2_trunk.py --esmfold2 esmfold2-fast-600m --out model-esmfold2-conf-f32 \
    --confidence ~/.cache/huggingface/hub/models--Synthyra--ESMFold2-600/snapshots/*/model.safetensors
```

`cf-ef2` refuses weights without a head, as the page does.

## The released models: ESMFold2-Fast and ESMFold2

The same binary folds biohub's two released checkpoints, which the page does not ship (their tower is ESM-C 6B):

```
./cf-ef2 --out=6mrr.pdb --model=ef2-fast --sequence=GWSTELEKHREEL...
./cf-ef2 --out=6mrr.pdb --model=ef2 --sequence=GWSTELEKHREEL... --a3m=<one A3M per protein chain>
```

What they add over the experimental tier:
- the parcae recycle. z starts as truncated-normal noise. Each of four passes refines a dropped-out copy of the
  language model's pair (p 0.3, a fresh mask each pass: `fold()`'s, over the checkpoints' 0.25) through a 4-block lm_encoder, injects it into a per-channel
  decay of z, and runs the trunk. Then a readout and a 2-block coda.
- ESM-C 6B, kept resident as af3-any-model's int8 codes (6.4 GB) and expanded a layer at a time.
- AF3's 64-bin distogram, its sampler constants (levels clipped at sigma 256; the checkpoint's 14 steps are only `model.forward`'s default), and a PAE LayerNorm in the
  confidence head.
- the alignment's profile and mean deletion in s_inputs (`msaFeatures` in the bundle). With no alignment, the
  profile is one row of the query, as biohub's builder makes it. The experimental tier zeroes both
  (`disable_msa_features`), and its bundles predate the field.
- ESMFold2 only: 48 trunk blocks, and an MSA encoder (4 blocks, 128 channels) over z_init whose output replaces
  the injection. Each block is an outer product mean, `Wout(outer) / max(pair count, 1)` with the bias divided
  too; then, except on the last block, a pair-weighted averaging and a SwiGLU transition; then the pair-only
  block. It runs every pass on that pass's own row draw, as biohub's does (src/msa.cuh; one 10% column mask a fold).

The alignment follows biohub's `esm` builder (prepare_input.py, paired_msa.py):
- a protein chain's rows come from its A3M, or from its sequence alone;
- any other token gets its residue type in row 0 and a gap below;
- the deletion value is `(pi / 2) atan(d / 3)`, the vendor's transform (af3-any-model uses AF3's `2 / pi`);
- past 1,024 rows it is subsampled, keeping the query and the A3M's order;
- 10% of the non-query columns are masked, drawn from the seed, as the vendor does at inference.

Rows of different chains are stacked unpaired: the vendor's taxonomy pairing is not done here.
`--deterministic` turned off every random draw (z noise, LM dropout, column mask, subsample); since 6809482 that is a
parameter of `foldingTrunk` and `msaEncode` that only grad/test_ef2trunk.cu sets.

The weights are sokrypton/af3-any-model's, read as published - nothing converted, nothing stored twice: the folding
network is `esmfold2/esmfold2.bin.zst` or `esmfold2_fast.bin.zst` (float32, blob convention 4) with its
language-model shim beside it in `<name>.lm.npz` (the two checkpoints' shims differ in all twelve tensors), and the
tower is `lm/esmc.bin.zst`, shared. `cpp/featurise/fetch.h` pins all three to one commit.

The port reads a blob through a **weight walk** (`src/walks.inc`): one line per tensor saying where it lies in the
blob - a run of a record, or a strided window of one (a layer of a stack, a transpose, a block of a fused
projection). `make_walk.py` generates it by matching each tensor element for element against LocalFold's float32
export of the same checkpoint (`tools/export_esmfold2_trunk.py`, from biohub/ESMFold2-Fast at c6c7958d63 and
biohub/ESMFold2 at 8fc3ff4710), so a line exists only where the values are identical. Four tensors differ in form,
each exactly:
- the diffusion transformer's pair bias: af3-any-model folds each block's pair-norm scale into its projection and
  drops the offset (a per-head constant on every logit of a row, which the softmax removes) - read as scale 1 and
  offset 0;
- the distogram's bias, held halved (AF3 adds it to both halves of `half + half^T`) - doubled once by the port;
- `lm/combine`, held already softmaxed - not softmaxed again;
- `msaEncoder/embed`'s row 0, ESM's unused MSA class 0, not held - left zero.

The tower's blocks stay resident as the blob's int8 codes ([in, out], a float32 scale a column) and are expanded a
GEMM at a time. Against the float32 exports (and the old int8 tower export, which kept a float16 scale a row), 5CAJ
from its sequence at one seed moves 0.015 A on average (ESMFold2-Fast) and 0.004 A (ESMFold2), max 0.17 A.

Measured against references:
- ESMFold2, two passes against af3-any-model's `esmfold2` (float32, dropout off, deterministic): the
  trunk's pair agrees to relRMS **1.89e-3**, the same as ESMFold2-Fast's 1.7e-3.
- The MSA encoder at 256 rows of a real alignment, against biohub's own `MSAEncoder` fed native's z_init and
  s_inputs: **3.5e-7**. The rows and deletions are identical to the vendor's `construct_paired_msa`.
- 5CAJ from its sequence: **1.97 Å**, pLDDT 97.4 (ESMFold2-Fast 1.69-1.91, 92.3) - the same from the blobs
  (1.975 / 97.38, ESMFold2-Fast 1.687 / 92.26).
- Warm on the A100, the encoder costs 19 ms at 261 tokens with one row and 44 ms with 1,024 rows, against a
  470 ms trunk.

**On a T4: ESMFold2 folds up to about 1,750 tokens.** That is measured on a simulated T4 (the T4's shared-memory
limit, plus a second process holding all but 14.6 GiB of the A100); 2,000 runs out. Two things a short card does
that a large one does not, both decided by free memory (`roomFor`) and both bit-identical (relRMS 0 through
the since-removed `--big`):
- **the tower leaves the device after the language model.** ESM-C 6B's 6.4 GB of codes are idle until the next
  fold, which reads them back from the shards (`Model::parkResident` / `unparkResident`; 0.84 s here, from the
  page cache). Without this, 1,500 tokens ran out.
- **the language model's pair waits in pinned host memory**, copied into the injection once a pass. The loop
  otherwise holds four pairs (z_init, z, the injection and this), 3.1 GB each at 1,750 tokens. z itself is
  allocated only after the MSA encoder.

The next wall is the three pairs the loop cannot do without, beside the triangle's scratch. Going past it would
mean float16 pairs.

## Exactness

`oracle.py` runs biohub's forward on the CPU in float32, with its own ESM-C (biohub/ESMC-600M-1500000)
loaded in float32. On CUDA the model autocasts its language model, inputs embedder and trunk to bf16,
and its loader always takes ESM-C in bf16, so neither is a float32 reference. The oracle records
every seam, then runs Synthyra's head on the fold's own trunk pair and coordinates.

`--float32-attention` neutralises the one bf16 cast the module makes whatever the model's dtype: q, k
and v of every atom attention. That is the control `cf-ef2 --exact` is held to when it checks an oracle (it holds
the atom attention in float32 then; `--atom-f32` did that until 6809482). 6MRR:

| seam | float32 | `--fast` |
|---|---:|---:|
| ESM-C's 37 hidden states | 9.2e-7 | |
| the language model's pair | 4.3e-7 | |
| `s_inputs` (each atom block 1e-7) | 1.0e-7 | |
| trunk, each of 4 passes | 1e-6 | 8.2e-4 |
| distogram | 5.4e-7 | 5.1e-4 |
| denoiser, the reference's own inputs (step 0 / 10) | 3.7e-7 / 4.7e-8 | 3.8e-4 |
| confidence: per-atom pLDDT / PAE logits | 1.3e-7 / 7.1e-7 | 1.1e-4 |
| pTM | 0.750974 both | 0.751067 |

1BRS A:D, with per-chain attention in ESM-C: hidden states 2.0e-6, pTM 0.967692 against 0.967691.

Beyond plain protein, against the float32-attention oracle in float32:

| input | trunk | denoiser | pLDDT per atom | pTM, both |
|---|---:|---:|---:|---:|
| protein + glycerol | 1.0e-6 | 9.0e-7 | 1.3e-7 | 0.775944 |
| protein with phosphoserine at 3 | 1.4e-6 | 2.4e-7 | 1.4e-7 | 0.773445 |
| DNA duplex | 7.6e-7 | 4.0e-7 | 2.1e-7 | 0.182829 |
| RNA hairpin | 6.7e-7 | 4.9e-7 | 1.8e-7 | 0.063898 |

With no protein token, as in a nucleic or ligand-only input, the tower is skipped, and every token
takes the shim's value at a zero state, as the reference does.
With the model's own bf16 atom attention left in, `s_inputs` is 1.6e-4, the module's own rounding.

## The window, which the two references disagree about

biohub's code windows every atom stack at ±64, counted in rank among valid atoms (flash-attn
`window_size=(64, 64)` on CUDA, a rank mask on the CPU). Synthyra's fastplms never windows the inputs
embedder, and the page follows it (docs/EF2FAST.md). This port defaults to the vendor's
reading; `--inputs-window=0` is the page's.

Against the crystals neither wins everywhere:

| target | windowed (default) | dense (page) | seeds |
|---|---:|---:|---:|
| 6MRR | 0.92 Å | 1.59 Å | 5 |
| 1QYS | 0.89 Å | 0.94 Å | 3 |
| 5CAJ | 2.10 Å | 1.86 Å | 3 |

## `--fast`

**The 256-channel pair track, on fused kernels of its own** (`src/fused256.cuh`). af3's fused kernels hold
a whole 128-wide tile or weight on the chip; at 256 channels that is 255 registers a thread
or more shared memory than a block gets. Its fused transition measured slower (504 against
466 ms), so these stream instead:

| kernel | does | 261 tokens, 4 passes |
|---|---|---:|
| `triIn256K` | LN, projection and gate, the interleaved a/b split into padded planes, the gating linear | 89 ms (af3's `triInK` at 256: 110) |
| `triangleOutK` | the centre norm, the output projection (weight streamed 32 columns at a time), the gate and the residual | 79 ms (unfused: ~100) |
| `transitionUpK` | LN, the [gate, value] widening and SwiGLU: the 2I-wide rows never leave the chip | 93 ms (unfused: ~100) |

What made them pay, each measured:
- **Fragments, not staging buffers.** `triangleOutK` builds its MMA fragments straight from the
  channel-major product tile and normalises them on the way, so there is no f16 row buffer.
- **Shared memory recycled.** The weight stages reuse the memory of rows already loaded into
  registers, so two blocks fit an SM: `triIn256K` 110 → 89 ms.
- **The diffusion conditioning streamed past the card (2026-10-09).** 3,952 tokens folded its trunk (153 s) and ran
  out preparing the diffusion: the conditioning pair was built whole in f32 (16 GB at that size) before each token
  block's bias was projected from it. Every step there is row-wise - [z | rel_pos], its norm, the projection, the
  two transitions, each block's norm and bias projection - so where the pair and the biases do not fit (`roomFor`,
  or the since-removed `--big`) each chunk of rows goes through all of them and into every block's bias at once. **3,952
  tokens folds** (183 s, pLDDT 64.5, 27.3 GB at the preparation); every input that fitted before takes the old path,
  byte-identical (and at 6MRR and 5CAJ the streamed one is too: one chunk). The next limit is the recycle's own
  state - `z`, the injection and the language model's pair are 256-channel f32 pairs (25 GB each at 4,940) - so
  ESMFold2 stops near 4,000 tokens on 40 GB, where the AlphaFold 3 lineage now folds 7,900.
- 🔴 **The trunk's pair bf16 on a card short of room (2026-10-11, `EF2_Z16`): 5,434 tokens fold on 40 GB (4,446
  before; 4,940 ran out in the trunk's triangle).** Where z_init streams and every block takes the fused bf16 forms, z
  is held bf16 from the recycle on - the recycle's arithmetic f32 a chunk of rows at a time, the blocks in place
  (the roomy path already ran them on a bf16 copy) - read bf16 by the chunked distogram and the denoiser's
  conditioning, parked in host memory through the sampler, and taken by the confidence head a chunk of token rows at
  a time into a bf16 stack its blocks run on (the f32 residual in pinned host memory, the pooling and the PAE logits
  off f32 rows). 4,940 tokens: trunk 114 s, the stages 18.2 / 15.1 / 16.2 / 11.0 GB; 5,434: trunk 155 s, 20.9 GB at
  the trunk's end. 5CAJ with the short-of-room paths forced is 0.016 A from the f32 short path and 0.015 from the
  roomy one (those two are 0.023 apart); the bf16 head alone moves PAE 0.09 and pLDDT 0.04 at most. Next: 5,928 runs
  out in the trunk's triangle, its fixed operand (18 GB, bf16) beside the pair; `LOCALFOLD_PAIR_F32=1` kept f32 (arm removed in 40aeaf6).
- **Two blocks an SM again (2026-10-08).** `transitionUpK` was written for two 67.6 KB blocks an SM, and the
  wave-sized chunking assumes it - but it had grown to 160 registers, so the REGISTERS held it to one
  (Nsight Compute: occupancy 12.5%, the tensor pipe 48%), and nothing said so. `__launch_bounds__(256, 2)`
  holds it to 128 with no spills: **680 → 603 ms of a 988-token fold**, 168 → 148 at 494, 46.0 → 41.9 at
  261, byte-identical - and protenix2's (the same kernel through af3) 1,510 → 1,318, 373 → 323 and
  99.5 → 90.5. The 16-column form, which needs fewer registers, was slower either way (712-724).
- **Two row tiles a warp (2026-10-08).** Nsight Compute had `triIn256K` bound on shared memory at 988
  tokens (the shared wavefronts 68% of peak, the tensor pipe 57%), because each weight fragment it reads
  fed one warp's 16 rows. Four warps of two 16-row tiles - the same 128 rows, shared memory and grid -
  feed two MMAs per fragment: **742 → 714 ms of a 988-token fold**, 185.7 → 178.0 at 494, 61.3 → 59.8
  at 261, flat at 195, byte-identical. Only 4%, because what is left is not arithmetic: the shared
  wavefronts fell to 40% and the tensor pipe rose only to 59%, the rest being each block's LN prologue
  and the per-step a/b write-out with its two barriers. Eight warps of two tiles (one block an SM, so
  nothing overlaps a block's prologue) lost at 786; the existing GEMM form (`triingemm.cuh`) reached 706
  but its separate LN pass costs 141. Taken where an SM holds two blocks (an A100 or H100); an L4 or
  RTX card holds one and keeps the one-tile form, unmeasured. `LOCALFOLD_TRIIN_FORM=1/2` forced it (arm removed in 40aeaf6).
- **Coalesced epilogue.** `triangleOutK` stages its output chunk and writes 16 bytes a thread:
  145 → 83 ms.
- **But not always.** The same staging in `transitionUpK` cost it an SM's second block and was
  slower (93 → 112 ms), so it was taken out.

The tiles leave a small pair track's device idle, so the fused path starts at 80 tokens:

| warm trunk, 4 passes | 68 tokens | 92 | 195 | 261 | 476 |
|---|---:|---:|---:|---:|---:|
| cuBLASLt | **43.2 ms** | 71.5 | 201 | 368 | 1131 |
| fused | 52.7 | **58.3** | **190** | **320** | **953** |

`--no-fused256` was the cuBLASLt arm (removed in 6809482). Its accuracy is the same: trunk 7.4e-4 against the
float32-attention oracle, against 8.2e-4 unfused.

**The sampler** (warm, 6MRR / 5CAJ: 55 / 145 ms before, 28 / 48 after; the fold byte-identical
across the graph and warm-up arms, the denoiser 3.3e-4 against the oracle under `--fast`):
- **The atom attention is windowed, not masked.** It built `[heads, A, A]` scores and masked all but
  ±64 ranks; `swaWindowK` takes 16 consecutive valid queries and their whole window in one
  shared-memory tile, four queries a warp. 7.6 → 3.7 ms at 261 tokens, and the A² buffer is gone.
- **Every projection of the single alone is one batched GEMM a step**: the 12 blocks' adaLN gates
  and shifts (from one LN of the single, scaled per block) and their out gates, 72 GEMMs.
- **The denoiser's GEMMs run on f16 tensor cores** (`--no-sampler16`, removed in 6809482: TF32), at 68 tokens no faster,
  at 261 a third.
- **One step is captured as a CUDA graph and replayed** (`--no-sampler-graph` was the arm without it, removed in 6809482): the noise level's
  scalars live on the device, so the graph serves every level.
- **The pooling walks each token's atoms**, not every atom for every token (5.8 ms at 261).
- **Every weight starts on 16 bytes on the device** (af3's loader lays the file out so, for
  all three ports): cuBLAS was choosing its align1 kernels for most of them, and a batched GEMM,
  which cannot see its pointers, faulted. That alone took the sampler from 54 to 32 ms on 6MRR.

Elsewhere:
- The contraction runs on zero-padded f16 planes.
- Every other GEMM uses TF32.
- A CUDA graph of the trunk's passes measured nothing.
- **The pair in bf16 through each run of blocks** (`trunkBlocks`, `ef2Pair16`: Ampere on, the fused 256-channel path,
  not on a card short of room): the language model's encoder blocks, the 24 and the coda work on a bf16 copy of the
  pair converted in before the run and out after it (the recycle's own arithmetic stays f32) - the triangle's
  input and output kernels read and write half the bytes, and the transition writes its gated rows in bf16 so its
  second GEMM runs bf16 throughout and accumulates straight into the pair. 5CAJ, warm: trunk **204.2 -> 190.9 ms
  (-6.5%)**; CA RMSD 2.099-2.118 against 2.095-2.102 A on three seeds, mean pLDDT 90.83 -> 90.69.
  `LOCALFOLD_PAIR_F32=1` kept the f32 pair (arm removed in 40aeaf6). The gate's 5CAJ case 2.102 -> 2.103 A.

| A100, warm | 6MRR (68 tokens) | 5CAJ (261) |
|---|---:|---:|
| language model | 10 ms | 15 ms |
| trunk, 4 passes | 43 ms | 320 ms |
| sampler, 11 steps | 28 ms | 48 ms |
| confidence | 4 ms | 18 ms |
| sequence to PDB (`fold`, cold process) | 0.64 s | 0.99 s |

### The triangle input kernel on e4m3 MMAs (2026-11-15)

On a card with FP8 tensor instructions the 256-channel input kernel - the largest kernel of the trunk there, 35% of its
GPU time at 783 tokens with the f16 MMAs - runs as `f8t::triIn8K256` (src/fp8tri.cu, in a translation unit of its own:
dev/af2.md's trap, a kernel added to a unit changing its neighbours' code): triIn256K's form with the LayerNorm'd
rows e4m3 at x16 as A fragments of m16n8k32 e4m3 MMAs (4 registers a 32-wide k step where f16's took 4 a 16-wide one:
half the fragments), the weights e4m3 at a power-of-two scale and K-contiguous ([tile][16 n][C k], every fragment a plain
ldmatrix), f32 accumulators scaled back; the epilogues the f16 kernel's own (the gated a/b planes e4m3, the gate e4m3, a
rectangle read transposed for the incoming direction). The rows e4m3 take 32 KB where the f16 rows took 68, so the
geometry the f16 kernel could not afford fits three blocks an SM: **4 warps of two row tiles** (128 rows a block, 107-125
registers), where the f16 kernel ran the 16-warp rounds form on this card, one block an SM. Measured on a Colab RTX PRO
6000 (sm_120), resident server, two interleaved rounds against the tree before it:

| | 68 tokens | 261 | 522 | 783 |
|---|---:|---:|---:|---:|
| f16 MMAs (16-warp rounds) | 31.0-32.0 ms | 116.4 | 403 | 873 |
| e4m3, the same rounds form | 31.0-31.9 | 98.8-100.9 | 358.5-359.9 | 778 |
| e4m3, 8 warps whole | | 97.2 | | 743 |
| **e4m3, 4 warps of two tiles** (the default) | | **96.9** | | **729** |

The trunk at 783 tokens 788 -> 697 / 663 / 649 ms by form; the kernel itself **272 -> 136 ms** of the 4-pass fold at
the two-tile form (181 at the rounds form), 41 -> 23 at 261 tokens. The three forms fold to the digit alike (each sum's k
order is the same). The gate's cases on this card, against the f16-MMA build beside them: 6MRR 1.418 A both, 1QYS 0.861 both, 5CAJ 2.073 against
2.050 (the A100's f16 baseline 2.077), 1BRS 0.897 against 0.916, the DNA and RNA bonds 0.063 both, KRAS covalent SG-C25
1.69 against 1.70 A at pLDDT 83.1 against 83.2, the glycerol + phosphoserine case's ligand bonds 0.060 against 0.068.

### The output kernel's stages on sm_12x, and the contraction's tile - measured, and one not taken (2026-11-15)

**The output kernel's weight stages 32 columns wide** (`triangleOutRun`'s NCO; ESMFold2's FP8 path on sm_12x): the
kernel is at the memory - 1.75 KB a pair row at ~1.0 TB/s of the card's 1.8 - with eight warps an SM, its product tile
being 512 bytes a row, so what is left is the barrier a stage: half of them for twice the stage bytes, two 44 KB blocks
an SM where the 16-column form's 37 KB fit two as well. 8-warp blocks (128 rows, half the weight restreaming, one 72 KB
block an SM) lost. Resident server, one session, two interleaved rounds against the tree with the e4m3 input kernel:

| | 261 tokens | 522 | 783 |
|---|---:|---:|---:|
| e4m3 input kernel (2cd86c0) | 90.8-91.4 ms | 317.3-318.0 | 686-690 |
| + 32-column stages | 89.8-91.8 | 315.4-315.9 | 680-683 |
| + 8-warp blocks instead | 93.3 | 322 | 687-692 |

The kernel 159 -> 152 ms of the 783-token fold's kernels: a hair, and the same hair in both rounds and in the arm run an
hour before.

🔴 **AND THE CONTRACTION'S 128x128 TILE, WHICH WINS ITS OWN RACE AND LOSES THE FOLD.** Every cuBLASLt candidate for the
FP8 contraction timed on its own at the padded sizes 272, 528, 784, 1040, 1296, 1552 and 2064 (scratchpad
ef2bench/lt8sweep.cu, C 256): the heuristic's first pick IS the 128x128 tile at 272 and 528, is a 256x128 tile that
loses 1.11x to it at 784, and is the best or within 3% at 1040 and past. Preferring the 128x128 tile from 512 to 1024
tokens took the GEMM **118 -> 107 ms** of the 783-token fold's kernels - and the output kernel that reads its product
**152 -> 188**, the fold 681 -> 709 ms, in two arms built to separate it from the stages (the stages alone 680-683, the
tile alone 708-711, both 709-714). The same product, the same values (the gate to the digit), written in another order:
what the next kernel finds in the cache is part of a GEMM's cost, and a GEMM timed alone cannot see it. Not taken; the
sweep is kept here so it is not re-run.

### The e4m3 transition's warps: measured three ways, and 8 stays (2026-11-15)

`tf8::transitionUpF8K` is 16% of a 783-token fold's kernels on a Colab RTX PRO 6000, the last unswept geometry in that
trunk. Three forms built from ONE tree, each patch echoed before its build, benched interleaved over two rounds:

| | 261 tokens | 522 | 783 | the kernel at 783 | registers |
|---|---:|---:|---:|---:|---:|
| **8 warps, 2 blocks an SM (shipped)** | **90.7-91.4 ms** | **315.2-315.9** | **675.9-678.6** | 99.6 ms | 117 |
| 16 warps, 1 block | 94.3-96.5 | 319.8-320.2 | 689.8-690.6 | 114.3 | 116 |
| 16 warps, 2 blocks | 100.7-105.4 | 349.0-352.0 | 746.2-748.7 | 135.5 | 64 (squeezed) |

So the shipped form wins at every size; 256 rows a block halve the blocks the card can schedule against this kernel's
own prologue, and asking for two of them squeezes it to 64 registers. Not taken.

🔴 **AND THE FIRST RUN SAID THE OPPOSITE, BECAUSE A `sed` PATCH FAILED IN SILENCE.** An arm meant to be "16 warps, 1
block" had only its warp count changed - the launch-bounds line never matched - so what was built was the 16/2 form, and
it read 690 ms against the 8-warp tree's 715 in that session: the slowest form here, measured as the fastest there. The
8-warp tree itself read 715 ms in that run and 676 in this one, the same code on the same card an hour apart. A patch
applied by a pattern is checked by printing the patched line, and an arm is compared only against another arm of the
same run.


### The FP8 campaign on a T4, which runs none of it (2026-11-14)

Every e4m3 form is gated on `fp8Tensor()` (cc >= 8.9), so a Turing card takes only the ungated remainder - the
`deviceMemInfo` cache, and nvcc's codegen of the neighbouring kernels shifted by compiling `f8t::triIn8K256` in a
translation unit of its own. The campaign's first commit (d7c589f) against HEAD, both trees built and benched in ONE
Colab T4 session with the arms interleaved, three folds an arm, median of the repeats: **68 tokens 199.3 -> 193.9 ms
(-2.7%), 261 tokens 1766.2 -> 1673.6 (-5.2%)**, the trunk alone 1572.8 -> 1486.2 - so it is the pair track and not the
sampler. At 261 the arms do not overlap (1749 / 1763 / 1769 against 1672 / 1679 / 1668). The largest T4 gain of the
three ports, and none of it is an FP8 kernel.

## Start-up

`fold`, sequence to PDB in a cold process: 6MRR **1.15 → 0.64 s**, 5CAJ **1.97 → 0.99 s**.
The fold's own compute is 0.09 and 0.40 s of that. The rest:
- **The CUDA context: 0.20 s.** Created while the input is exported (0.16 s).
- **The weights, read with `pread` into pinned buffers rather than mapped: 0.24 s for 2.9 GB.**
  af3's loader, so all three ports read this way. A mapping cost page faults to read, and
  275 ms to tear down when the process exited, after the PDB was written. A file is mapped now only
  when the host reads one of its entries.
- **The warm-up runs while the weights are still arriving** (`M.uploadAsync`). Its kernels read a copy
  still in flight, so its answers are garbage, and every weight derived from the copy is dropped
  afterwards (`forgetDerivedWeights`: the f16 mirrors, the f16 bias copies). The fold is
  byte-identical to one with no warm-up.
- **The warm-up is capped at 96 tokens.** A warm fold the input's size outlasted the upload: 5CAJ's
  261 tokens cost 0.2 s. The warm-up loads kernel modules and cuBLAS plans, and 96 tokens is already
  in the fused kernels' range.

- **`fold` returns once the PDB is written.** On success `cf-ef2 --detach-output` prints `ef2: done` and
  closes stdout, and the driver releases the device after the wrapper has returned (0.14 s), as
  af3's does.

`--profile` prints the context and upload times too.

## Memory

Peak device memory at 783 tokens (5CAJ's chain three times), `--fast`: **15.9 → 6.8 GB**.
- The ESM-C tower's four matrices a block run on their f16 mirror (`gemmH`), and their f32 device copy
  is dropped once the mirror is built (af3's `compactWeights`): 2.29 GB, the bulk of the 2.9 GB of
  weights. LM pair 2.4e-4 against the oracle, as under TF32, and slightly faster (783 tokens: 58.9 against
  61.2 ms). `--no-tower16` kept the f32 copies (removed in 6809482).
- From ~350 tokens (a pair over 128 MB) each phase gives its predecessor's scratch back. Below that the
  scratch is kept, because re-allocating it cost every phase `cudaMalloc`s (6MRR's language model 12 → 9 ms).
- Each phase gives its buffers back when it is done: the language model's pair after z_init, z_init and
  the trunk's scratch after the trunk, the denoiser's after the sampler. The warm-up fold used to keep
  everything it allocated under the real fold.
- The relative position encoding is computed where it is read (z_init, the diffusion's conditioning,
  the confidence head), not kept as a pair tensor.
- The pair-sized intermediates that only feed a projection are made 64 MB of rows at a time: the
  recycle's LN, the diffusion's `[z | rel_pos]` and its per-block normalised pair, the confidence head's
  outer product.
- The distogram is computed only under `--oracle`; nothing else reads it.
- The diffusion's 12 pair biases are kept, in f16 under `--fast`, and the conditioning pair is not.
- The weights' f16 mirror covers the folding bundle only. It used to convert ESM-C as well (1.2 GB),
  which reads only its f32 copy.

`--mem` prints what is in use at each phase.

## Gate

```
python3 ef2/gate.py            # folds against gate-baseline.json, oracles against their bounds
python3 ef2/gate.py --write
```

The folds run on the published bundles (as `fold` does); the oracle checks on the float32 export.

| case | CA RMSD | pLDDT | pTM |
|---|---:|---:|---:|
| 6MRR from its sequence | 1.422 Å | 77.21 | 0.737 |
| 1QYS from its sequence | 0.865 Å | 83.86 | 0.878 |
| 5CAJ from its sequence | 2.077 Å | 90.82 | 0.944 |
| 1BRS A:D from its two sequences | 0.923 Å | 94.46 | 0.967 |
| 6MRR + glycerol + phosphoserine at 3 | 1.625 Å, ligand bonds 0.115 | 80.15 | 0.790 |
| DNA duplex | nucleic bonds 0.063 | 57.24 | 0.155 |
| RNA hairpin | nucleic bonds 0.063 | 60.07 | 0.063 |
| KRAS + sotorasib (AF3's job) | ligand bonds 0.031, SG-C25 1.79 Å | 83.70 | 0.911 |

Bond rms is against CCD ideals, scored by `af3/bonds.mjs`; it may move 0.01 Å. The covalent
distance must stay under 2.2 Å, which is bonded and not merely near.

The gate also checks every `data-*/` that has an `oracle-f32att/`, in both precisions:

```
cpp/featurise/ef2-featurise ef2/data-x --sequence=...
~/venv_ef2/bin/python ef2/oracle.py ef2/data-x --out ef2/data-x/oracle-f32att --float32-attention
```

I tightened its bounds once to confirm it fails.

## Traps it cost

- 🔴 **A slow upload folded a different protein.** The warm-up runs while the weights are still being copied up,
  then forgets what it derived from them - but `Wbf`, the bf16 copy of each trunk block's transition that the
  bf16-pair path (every input past 80 tokens) reads, was cached by name and never forgotten. On a cold page cache the
  later blocks were copied before they had arrived, for good: 1BRS through ESMFold2 at pLDDT 28.6 and 13.2 A where
  it is 94.1 and 0.58 A, the 600M model's 5CAJ 90.7 -> 63.6 and 1TIM 90.8 -> 50.6. It looked like nondeterminism (the
  same command right one hour, wrong the next) and was found only by comparing against upstream right after its 26 GB
  model had emptied the page cache. `--slow-upload-ms=<ms>` made the slow disk on demand (removed in 6809482), `test:standalone`
  holds a slow upload byte-identical to a fast one, and `test/cuda-derived-caches.test.js` requires every cache of
  device weights in this port's include graph to register a forget hook. The same warm-up also parked the ESM-C tower
  under its own upload when room was short ("cannot put a model.bin on the device"); it no longer parks at all.
- **The reference is not float32 on CUDA.** The model autocasts three stages to bf16 there. The
  experimental tier's `from_pretrained` discards `esmc_precision`, so its ESM-C is always bf16; casting after the
  load keeps bf16-rounded weights. Measured against that, ESM-C read 6.8e-3, and it reads 9.2e-7 against a real
  float32 reference. The released models' loader (esm 3.5.1, `EsmFold2Model.from_pretrained`) does use it, and its
  default is `"fp8"`: ESM-C's weights e4m3 with a scale an output row, the LM ESMFold2 was trained on. This port's
  6B tower is af3-any-model's int8 codes (e4m3 from those on an FP8 card), never compared against that.
- **Half of q and k were never normalised.** A kernel launched 128-thread blocks over a grid sized
  for 256, the same class as native AF2's side-chain kernel. Block 0 of the inputs embedder read 0.14.
- **A padding zeroed once is not zeroed for another size.** The unfused triangle zeroed its padded
  planes once per buffer. A warm-up at another size leaves data where the next layout's padding is,
  so it now re-zeroes when the padded size changes.

## How large a fold fits (in progress)

### Where each port stops, measured (2026-11-14)

Single sequences (a 161-residue protein repeated), the default passes and steps, folded until one ran out. "T4" is
a real Colab T4 for ESMFold2 and otherwise this A100 held to a T4's memory, shared-memory limit and kernel family
(`--smem-limit=65536 --flash-reg=1 --emulate-cc=75`, hooks removed in 6809482, a second process holding all but
14.6 GiB - and for ESMFold2's own change the binary BUILT for sm_75, which is the only way the T4's device code runs).

| | T4 (15 GB) | A100 (40 GB) | what holds the limit |
|---|---:|---:|---|
| AlphaFold 3 | 4,400 folds (452 s here); not pushed further | 8,300 (its fit check) | the bf16 pair beside the triangle's whole `b` |
| AlphaFold 2 | 4,000 folds, 4,500 does not | 7,000 folds (39.7 GB, 1,182 s) | its pair is f32 on a card short of room - its blocked and in-place forms have no bf16 form |
| **ESMFold2** | **3,000 folds** (672 s on the T4; 3,100 simulated, 3,200 does not) - **it was 2,400** | 6,000 folds (39.2 GB, 575 s), 7,000 does not | the bf16 pair beside the triangle's whole `b`, 25 GB each at 7,000 |

🔴 **ESMFold2 HELD AN f32 PAIR ON A T4, AND NOTHING NEEDED IT TO.** Its 16-bit pair was switched on by a test for bf16
tensor instructions (Ampere on), because the fused triangle that reads such a pair multiplies bf16 operands into a
bf16 product. But the pair's storage type and the operands' type are separate template parameters in every one of
those kernels: a T4 now holds z in bf16 with f16 operands into an f32 product a block at a time
(`triangleBlockedFusedAs<half, float>`, the block's product narrowed to bf16 for the output kernel's rectangle form),
and its transition's down projection goes through an f32 chunk of rows into the pair. On a Colab T4: 2,400 residues
folded and 2,800 ran out; **2,800 and 3,000 fold now**, 5CAJ lands 0.015 A from the f32 pair's fold (2.055 against
2.053 A from its crystal, pLDDT 90.90 / 90.85), and the big-input trunk is **1.5x faster** - 1,000 residues
51.4 -> 33.0 s - because the fused blocks it was excluded from are faster than the cuBLAS ones. An Ampere-or-newer
card runs exactly what it ran: its folds are byte-identical, ordinary and big-input (the since-removed `--big`) alike.

🔴 **AND `--emulate-cc=75` (since removed) ALONE DID NOT REHEARSE THIS**: it changed the host's choices, and the device code
is still the card's own build. The first two attempts died there in ways an sm_80 binary would have hidden - the
output kernel's rectangle form refusing an f32 product, and the T4's transition writing f32 into a bf16 pair.
`bash build.sh --archs=75 ef2` and the same build runs the T4's device code on this card.

Still open, by size: AlphaFold 2's short-of-room forms in bf16 (about a fifth more length on every card: ~8,500 on
40 GB, ~4,900 on a T4); a refusal up front for ESMFold2 and AlphaFold 2, which past their limits end in "out of
device memory" where AlphaFold 3 names the longest fold the card takes; and the 600M tower's 1.15 GB, which stays
on the device through the trunk on one GPU (several GPUs drop it).

The notes below are older than this table where they disagree with it.

"Short of room" is af3's free-memory line now (2026-10-07; `shortPair`, common.cuh): 18x the f32 pair
against the room this process had at its first ask, where it was a 64th of the card - 790 residues on 40 GB, ~480 on
a T4. At 1044 residues on the A100 the ordinary paths take the trunk 3424 -> 3197 ms (a cold fold) for a peak of 9.0
GB against 7.8; under a simulated T4 (all but 14.6 GiB held, its shared-memory limit) 780 residues fold on the
ordinary paths in ~6.7 GB. `LOCALFOLD_SHORT_PAIR_TIMES=0` was the old rule (arm removed in 40aeaf6). (af2 keeps the old rule: at 1275
residues its two modes are 9.90 against 9.84 s.)

On a card short of room (`shortPair`): **z_init is streamed** - it is row-local (the language model's pair
term comes from per-token states through a pair MLP, a block of rows at a time), so each recycle makes it
a block at a time and adds it into z, in the stored form's block size and order: byte-identical, and
neither z_init nor the language model's pair (two 256-channel f32 pairs) is kept. The **triangle
multiplication goes in output blocks** (`triangleBlockedEf2`, on af3/src/triblocked.cuh, shared
with af2) where the whole form would not fit with room to spare. `--big` (since removed) forced both;
6MRR 1.422 A either way, and check-native-worker passed under it. A simulated T4 folds 1,600 residues.
On the same short card the pair transition normalises a chunk of rows at a time (the whole f16 normalised
pair was 2.95 GB at 2,400), the confidence head's last call normalises the trunk's z in place and parks its
residual in pinned host memory while its blocks run (two 256-channel pairs fewer), and the distogram goes a
block of pair positions at a time (z + z^T and the logits were 5.9 and 2.95 GB whole) - each the same
arithmetic, byte-identical (contacts identical at 600). **A simulated T4 now folds 2,000 residues** (trunk
30 s, CA-CA median 3.793, none out of band). At 2,400 the trunk finishes and the diffusion conditioning's own
256-channel pair (5.9 GB, `dc.pair`) is the next holder - it would want AF3's streamed conditioning, which was
not ported; at 2,800 the triangle's fixed operand (4 GB) no longer fits.

**On several GPUs (`--gpus=N`, mgtrunk.cuh) 16,549 tokens fold on 8 x 40 GB** - AlphaFold 3's length there (simulated:
one rank of 8, the since-removed `--mg-simulate`; trunk 372 s, the confidence head 26 s). Each rank holds two 17.65 GB shares of
the 256-channel bf16 pair (its rows of z, and the triangle's product), so everything else had to come out of 6.8 GB:
`token_bonds` stays on the host (`Model::hostOnly`; the kernels read each row's bonded columns, `Bonds` - its dense
[T, T] was 1.1 GB a GPU, and a fold reading it so is byte-identical), the triangle's mask of ones is never made
(1.1 GB), the ESM-C tower's matrices leave the device once the language model has run (1.15 GB), the sharded
triangle's windows and gate chunks go to C / 32 where every rank is short at C / 16 (the 1TIM dimer on 2 ranks
0.000 A either way), and the sampler's gathered attention rows are given back
before the head (alone, they held a 1 GB shared segment). It was 14,820 before. Splitting the product share by rows
does not work: a pass's output updates its rows of z, and every later pass's operands are read from all of z. The
triangle's rounds (its operands a window of channels at a time, the input pass repeated each window) are taken only
where the whole form's own buffers do not fit on every rank - asked of the ranks, once a shape; `shortPair`'s rule
had them on with 30 GB to spare, where the repeated input pass was 41% of a rank's GPU time: a simulated rank of 8's
trunk at 4,940 tokens 19.65 -> 13.33 s (the one-GPU fold's is 114.6 s), at 9,880 97.0 -> 72.9 s. Where rounds are taken, their
input pass is a window's rows read whole for 8 of 256 channels - 32 times a triangle at C / 32, 160 of the 417 s
trunk at 16,549 tokens (nsys) at 0.71 TB/s: a window takes the plain 8-warp form where the whole pass takes the
two-tile one, and `lnRowsToShared` reads a bf16 row 16 bytes a lane - 24.9 -> ~18 ms a window there, the trunk
417 -> 372 s (the LayerNorm's sums in another order: the 1TIM dimer on 2 ranks 1.520 -> 1.526 A from its crystal,
rounds and the whole form alike). The confidence head pins nothing of its own: its residual is the bf16 rows its
blocks take, kept on the device where the trunk's share stayed through the sampler (every rank with 5 shares and an
eighth of the card spare), else in the share's pinned host buffer - the head 3.3 -> 0.9 s at 4,940 tokens, 14.4 ->
5.6 at 9,880, 52.7 -> 26 at 16,549, and 35 GB less pinned host memory a rank there.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100, warm, `ef2-fast-600m`:

| | 6MRR (68 tokens) | 5CAJ (261) |
|---|---:|---:|
| language model | 10 ms | 15 ms |
| trunk, 4 passes | 43 ms | 320 ms |
| sampler, 11 steps | 28 ms | 48 ms |
| confidence | 4 ms | 18 ms |
| sequence to PDB, cold process | 0.64 s | 0.99 s |

**The triangle's input kernel in warp sets at a small pair** (2026-11-30; dev/af2.md has the reasoning). From 80
tokens the trunk ran `triIn256K` at about one 4-warp block an SM (96 tokens: 72 blocks, 65.6 us a call, each warp two
row tiles and all 40 weight steps). `triInSK` at 256 channels: 64-row blocks of two 4-warp sets while each has an SM
to itself (to 83 tokens), else 128-row blocks of two 8-warp sets while those do (to 117 tokens). The trunk, warm
(`~/af2bench/e2b.py`, ef2-fast-600m): 80 / 96 / 112 tokens 33.1 -> 27.4, 36.3 -> 34.3, 38.7 -> 36.9 ms. Two 64-row
blocks an SM lose to the 128-row form (96 / 112: 36.8 / 39.3). With it the fused trunk beats the unfused one from
about 64 tokens, so `FUSED256_MIN_TOKENS` is 66 where it was 80: at 40 / 56 / 68 / 76 tokens fused 23.9 / 24.5 / 26.4 /
27.2 ms against unfused 13.3 / 18.7 / 27.8 / 30.8. Not done: the same for `transitionUpK` (90 us a call at 96 tokens)
and `triangleOutK` at 256 channels (43 us), both at one block an SM there.

**...and the other two fused kernels** (the same day): `triOutWK` (the triangle's output kernel in warp sets with the
weight streamed in 16-column tiles a set - 135 KB of it cannot be held whole as `triOutSK` holds 128 channels') and
`transitionUpSK`, both two sets of 4 warps on 64-row blocks while each has an SM to itself (to 83 tokens). The trunk,
warm: the output kernel 68 / 80 tokens 26.3 -> 25.1, 27.3 -> 26.0 ms; the up projection 25.2 -> 22.9, 26.0 -> 24.7.
Their 128-row forms lose (output 96 / 112 tokens 34.9 / 39.7 against 34.3 / 36.6; up projection 34.2 / 37.7 against
34.4 / 36.8), and four sets are level with two. `FUSED256_MIN_TOKENS` 66 -> 60 (fused against unfused at 40 / 48 / 56 /
64 tokens 19.9 / 20.2 / 20.5 / 21.5 against 13.4 / 15.9 / 19.1 / 22.7). The trunk now, warm, against the start of the
day: 68 / 76 / 80 tokens 27.8 -> 23.1, 30.8 -> 24.3, 33.1 -> 24.9 ms; 96 / 112 36.3 -> 34.3, 38.7 -> 36.8; 128 unchanged
(57). A step is left at 84 tokens (24.9 -> 33.5 ms), where the 64-row blocks stop fitting one an SM.

## Moved from the README (2026-11-30)

From the introduction (the README keeps a one-sentence summary of what the references are):

It runs ESM-C and ESMFold2's language-model shim, the inputs embedder (a sliding-window atom transformer), the
24-block pair trunk over four passes, the diffusion module with its EDM sampler, and a confidence head. It is held
stage by stage to the references on exactly the same input: the trunk and sampler to biohub's own forward (the `esm`
package), the confidence head to Synthyra's `ConfidenceHead` (biohub ships the checkpoint without a head; Synthyra
trained one on the same frozen trunk). Its features are byte for byte the ones the LocalFold website builds.

The section "On Colab and the website":

## On Colab and the website

LocalFold's Colab backend folds with this binary: its worker (`python/localfold/worker.py` in the LocalFold
repository) keeps the model resident (`cf-ef2 - --serve=<dir>`) and streams the trunk's contacts and every sampler
frame to the page.

The section "Gate" (the README keeps it without the reference-dump clause):

`python3 ef2/gate.py` folds eight cases on the published weights - proteins, a complex, a ligand with a modified
residue, a DNA duplex, an RNA hairpin and AlphaFold 3's KRAS/sotorasib job - scores them against the deposited
structures and CCD bond ideals, and holds them to `gate-baseline.json`; it also checks every local reference dump it
finds against its bounds. `python3 ef2/gate.py --write` re-records the baseline after a deliberate change.

The closing pointer:

Development notes - what was measured, tried, taken and not taken, the kernels, start-up, memory, exactness tables,
the released models' internals and the traps: [dev/ef2.md](../dev/ef2.md).

## The sampler without its host round trip, and two small ones (2026-12-11, a GH200)

`--profile` times the trunk alone; with the profiler held over the sampler too (a local patch, not kept) a 512-residue fold's
sampler was 169 ms of kernels in a 212 ms walk: every one of its 138 steps brought the prediction down, centred, rotated and
re-noised the positions on the host in float64, sent them up and synchronised.

- **The walk on the device** (`sampler.cuh`: `samplerPreK`, `rigidAlignK` - cpp/af3/src/rigid.cuh's, boltz2's - and
  `samplerEulerK` around the captured denoiser; the host only draws, into a pinned slot a step, ahead of the queue; one GPU
  and no `--frames`, else the old loop). Sampler 152 -> 130 ms at 256 residues, 212 -> 171 at 512, 343 -> 263 at 1,024; the
  structures the same to the PDB's third decimal (random 256 and 512, 5CAJ: 1.860 A either way), pLDDT and pTM to the digit.
  The float64 sums run in another order (a reduction where the host summed in sequence), so it is not bit for bit.
- **The token blocks' q | k | v | gate projection written f16 by the GEMM** (`ltGemm`'s `yHalf`), where it was f32 rows and
  `toHalfRowsK`: 2.7 us a block of every step, the sampler 212 -> 205 ms at 512 before the change above.
- **64-key tiles for the token attention on Hopper** (af3/src/flash.cuh, dev/af3.md): the sampler 263 -> 255 ms at 1,024, ~1 ms
  below that.
- **The contraction in FP8 on Hopper** (`fp8TriHopper`, as AF3's: a bf16 pair's Hopper path alone; `--no-fp8` turns it off).
  `triIn90K<..., PF8>` writes the planes e4m3 and `triContractTN` contracts them with cuBLASLt's FP8 GEMM, both directions in
  the outgoing layout (the incoming one's pair read transposed, on the square grid). The contraction 25.7 -> 17.1 ms of a
  512-residue trunk and 170 -> 103 of a 1,024-residue one. 🔴 **THE PLANES' BYTES GO DOWN TWO TOKENS AN ELEMENT.** The first
  form gathered four lanes' bytes into a word by shuffles and gave the contraction's gain straight back (the input kernel 55 ->
  75 ms at 512, 220 -> 305 at 1,024). A 16-bit element of one channel's tokens g and g + 8 is ONE `stmatrix.trans` for the
  warp's 16 tokens of 32 channels (the bf16 planes took two), with a sixteen's tokens in the order (0, 8, 1, 9, ...) - the
  axis the contraction sums over, a and b alike, so the product is unchanged (the folds' pLDDT and pTM the same to the digit
  either way). The trunk 48.6 -> 45.3 ms at 256 residues, 203 -> 194 at 512, 886 -> 815 at 1,024.
  An approximation: 5CAJ's RMSD 1.860 -> 1.859 A, its pLDDT 90.81 -> 90.40 and pTM 0.9442 -> 0.9427, the same 0.41 on four
  seeds - with the 0.17 the stored baseline was already ahead of this binary that passed the gate's 0.5, and this card's
  baseline was re-recorded.
- **The input kernel's products on e4m3 operands** (`triIn90K<..., W8>`, with the FP8 contraction above: the same switch). The
  FP8 cards' input kernel has been e4m3 since 2026-11-14 at twice the f16 form's rate; `wgmma` takes e4m3 too (m64n64k32).
  The LayerNorm'd rows leave the registers as e4m3 at x16 - `ln_regs8`, the raw bf16 fragments by the same `ldmatrix` - and
  the weights are packed e4m3 at a power-of-two scale (`pack8K`), a block 16 KB where it was 32, so a ring slot holds a whole
  block and two are in flight. 🔴 **THE K AXIS IS PERMUTED, AND THAT IS FREE.** An e4m3 A register is four k of one row; this
  thread's values of a 32-k step are k = 2 q, 2 q + 1 and those + 8, + 16, + 24. They go into the registers in that order and
  the weights' k is packed in the same one: a dot product does not care, and no shuffle is spent.
  The trunk 45.5 -> 43.2 ms at 256 residues, 195 -> 178 at 512, 818 -> 754 at 1,024.
  What it costs, 5CAJ over six seeds against `--no-fp8` (the f16 forms): pLDDT 89.73-89.76 against 90.81-90.84 (0.41 of it the
  FP8 contraction's), pTM 0.938 against 0.9445, CA RMSD 2.065 against 2.033 A on average (1.875-2.193 against 1.860-2.154: the
  seeds differ more than the forms). This card's baseline re-recorded again.
- **The pair transition's up-projections e4m3 too** (`transIn90K<..., W8>`; first set aside - see the next lines - then measured):
  the LayerNorm'd tile e4m3 at x16 (two slabs where f16's were four), W1 e4m3 at a power-of-two scale with a slice's a rows and
  b rows in one ring slot (two slots a slice where there were three), two m64n64k32 chains so silu(a) still runs under b's; the
  down projection stays f16. The trunk 42.5 -> 38.5 ms at 256 residues, 176 -> 156 at 512, 750 -> 674 at 1,024.
  5CAJ over six seeds with all three FP8 forms: pLDDT 89.83-89.84, pTM 0.938, CA RMSD 2.102 A on average (1.919-2.210);
  with two (the contraction and the input kernel) 89.73-89.76 and 2.065; `--no-fp8` 90.81-90.84 and 2.033 (1.860-2.154). The gate
  passed on the baseline recorded for two forms.
  (It had been declined on AF3's arm of the same trade - an update 5.8e-2 from float64 where f16's is 2.1e-2, for 0.8% of an AF3
  fold. Here it is a tenth of the trunk, and the fold's own numbers moved less than the seeds do.)
- **The denoiser's widenings f16 from their GEMMs** (the token blocks' swish weights and the atom blocks' ffnUp: `ltGemm`'s `yHalf`,
  then `swigluRowsHK` reading f16) where they were f32 rows: the sampler 128 -> 126 ms at 256 residues, 168 -> 164 at 512, 255 ->
  248 at 1,024; 5CAJ's pLDDT, pTM and RMSD to the digit.
- **A pass's z_init added by the bf16 conversion itself** (`ef2AddToBf16K`: the f32 add in place and `ef2ToBf16K` were two passes over
  a 268 MB pair at 512 residues): the trunk 178.3 -> 175.2 ms at 512, 754 -> 750 at 1,024, the outputs identical.
- **The step's adaptive-LayerNorm projections f16** (`gHalf`: `singleProjections`' two GEMMs write `d.G` f16 through `ltGemm`'s `yHalf`,
  and `adaLNHalf768K` and the last block's `gateAddK` read it so). The table is [tokens][72 entries][768] - 113 MB a step f32 at
  512 tokens, written by the GEMMs and read back in slices by 25 kernels a step. The sampler 126 -> 124 ms at 256 residues,
  165 -> 161 at 512, 247 -> 241 at 1,024; 5CAJ 89.82 / 1.917 A against 89.83 / 1.919.
- **The fast models' pair bf16 between passes** (as the released models' already was): the recycle's LayerNorm reads the blocks' bf16
  pair itself (`ef2LnBf16K`) where each pass widened it to f32 for that one read, and only the last pass widens. The trunk 157.8 ->
  153.6 ms at 512 residues, level within the noise at 1,024 (665-673 before, 670 after); 5CAJ 89.68 / 1.864 A (89.82 / 1.917).
- **The sampler's token attention on `tok90`** (af3/src/tok90.cuh, through the shared `flashGrid`: nothing changed here). The
  sampler 124.0 -> 119.2 ms at 256 residues, 161.5 -> 154.3 at 512, 241.3 -> 224.2 at 1,024.
- **The sampler's sigmoids on one special-function instruction** (`sigmH`, (1 + tanh(v / 2)) / 2, where 1 / (1 + e^-v) is an
  exponential and a division): the adaptive LayerNorm's gate and its fused residual gate (`adaLNHalf768K<.., TANH>`), the token and
  atom widenings' swish (`swigluRowsHK`) and the atom attention's output gate (`swaWindowMMAK`) - each rounded to f16 straight after,
  or (the residual gate) multiplying an f16 product. The sampler 119.3 -> 115.4 ms at 256 residues, 153.5 -> 149.4 at 512, 224.2 ->
  219.8 at 1,024; 5CAJ over four seeds the same to 0.01 pLDDT and 0.004 A. Measured on the way and not taken: the adaptive LayerNorm
  a warp a row with six float4s a lane (no block-wide barrier) - 25 ms BEHIND at every length with the exponential form, 6 behind
  with tanh: a block a row spreads the row's special-function work over six warps.
- **More of the sampler's GEMMs writing f16** (`ltGemm`'s yHalf, as the widenings and the conditioning table already did). The token
  block's two updates - the attention's and the transition's output projections - read f16 by the adaptive LayerNorm's fused
  residual add (`adaLNHalf768K<.., OH>`, `gateAddK<.., XH>`): the sampler 115.6 -> 114.7 ms at 256 residues, 149.5 -> 149.0 at 512,
  219.5 -> 217.9 at 1,024. The atom block's q | k | v | gate projection (4.4 MB a block at 4,256 atoms where the f32 rows were 8.7),
  read f16 by `qkvPrepare128K<.., QH>` and the window attention's gate (`swaWindowMMAK<.., GH>`): 115.5 -> 113.1, 149.0 -> 146.5,
  217.5 -> 212.0. 5CAJ over four seeds the same to 0.01 pLDDT and 0.005 A after each. Not taken: the atom block's two updates
  (`attnOut`, `ffnDown`: 2.2 MB each) f16 into `rmsModulateK` - level within the noise at every length.
- **Not taken: the pair kernels' loaders as one trailing warp** (288 threads a block where they are 384, hoping for 65,536 / 288 = 227
  registers a thread: `triOutG90K` spills 22 words). ptxas counts a block's threads in whole warpgroups - 288 is 384 to it - and it
  DOES honour `setmaxnreg`: its "Used 168 registers" line is the launch budget, not the consumers' 232-240. Without the setmaxnreg
  pair every one of the four kernels spilled (300-900 bytes). Reverted before a fold was run.
- **Looked at and left** (2026-12-11): the sampler's pre-step kernel as two launches (AlphaFold 3's gain: level here, 146.7 ms either
  way at 512 residues); the host's per-step draws (skipped entirely: 146.1 against 146.2 ms - they run ahead of the queue as meant);
  the confidence head (8 ms at 512 residues: the same four pair kernels, nothing of its own above 0.4 ms). The trunk's three pair
  kernels are each bound by two consumer warpgroups' products (`triOutG90K` ~300 TFLOP/s) and a third does not fit their registers.
- **The cold fold** (2026-12-11; every benchmark above is a warm one, and `cf-ef2 --sequence=...` is a cold one). A 256-residue
  chain, the stages of a first fold against a warm one: language model 94.5 ms (3.7), inputs 6.5 (0.6), trunk 73.5 (38), sampler
  125 (112), confidence 8 (2.3). Two causes, found by timestamps. (1) cuBLAS loads each of its kernel families the first time one
  is asked for, 15-35 ms each with the queue stalled: the first cuBLASLt f16 product, the first f32 one, the first f16-to-f32, and
  the first bfloat16 one (38 ms of the language model's pair MLP by itself). A thread of its own (`warmCublas`, ef2.cu) now asks
  for them on handles and a stream of its own, 64 x 64 products of nothing, while the weights go up; the fold joins it first.
  (More shapes - a tower block's, a denoiser block's - bought nothing: the load is by family, not by shape. Nor did the FP8
  family, nor touching our own largest kernels with cudaFuncGetAttributes.) (2) The e4m3 packers took each weight's largest |w| by
  downloading the weight and looping over it on the host: now a reduction on the device and four bytes back (`absMaxH`). Cold
  stages now: language model 19 ms, inputs 4.4, trunk 46, sampler 119, confidence 4.4 - 308 -> 193 ms - and the whole command
  0.72 -> 0.64 s at 256 residues; the structure the same to the digit, warm folds unchanged.
- **What the FP8 forms do to a fold, sample for sample** (2026-12-11, after issue #19). 5CAJ, six seeds, each folded with the three
  e4m3 forms and with `--no-fp8`: the SAME seed's two structures are 0.46 A apart (0.23-0.56), which is what two seeds of one arm
  are (0.25-0.66); pLDDT 1.17 lower. A fold's mean hides nothing here, but an ensemble statistic would see a second seed's worth
  of noise from the arithmetic alone.
- **Written, measured and NOT taken: the transition's up-projection on s8** (wgmma `m64n64k32.s32.s8.s8`, borrowed from the A100
  branch's transi8.cuh: a LayerNormed row at a scale of its own, 127 / its largest |x|; W1 at a scale an output row; int32
  accumulators). MORE ACCURATE: with that one form s8 and the other two e4m3, the same-seed distance to `--no-fp8` is 0.25 A
  (0.15-0.54) where all-e4m3 is 0.46, pLDDT -0.99 against -1.17. And SLOWER: `transIn90K` 50.2 -> 68.5 ms at 512 residues, the
  trunk 156 -> 171, 671 -> 715 at 1,024 - most of what the e4m3 form had gained. Not the instruction's rate (a loop of them: s8
  and e4m3 both ~1,900 T(FL)OP/s on this card, alone or with an f16 chain in flight), not the int-to-float conversions (replaced by
  a bit trick: the same), not the scale loads (constants: 167), not zeroing the accumulators a slice (scale-d 0 on a chain's first
  product: the same) - but the SAME kernel with the e4m3 opcode in place of the s8 one is 160. Unexplained; the code is not in the
  tree. If the accuracy is ever wanted more than the speed, it is `git show` of this note's commit away in the scratch notes only.
  Two things that DID fall out: (a) a bug class - one warpgroup staging its residual through shared memory the OTHER still reads
  its row scales from gave finite garbage, an f16 overflow and NaN three kernels later; (b) `wgmma`'s scale-d of 0 makes a chain's
  first product overwrite its accumulators, so they need no zeroing (no gain in `transIn90K`, identical bits).
- **Which FP8 form costs the accuracy: the triangle input's e4m3 WEIGHTS, and nothing else** (2026-12-11; prompted by the A100
  branch finding its s8 transition 0.03 A from f16). 5CAJ, six seeds, each form alone against `--no-fp8` at the same seed
  (distance between the two structures; pLDDT difference; trunk ms at 512 / 1,024 residues, none 202 / 878, all three 157 / 674):

  | form on | same-seed distance | pLDDT | trunk |
  |---|---|---|---|
  | the transition's e4m3 up-projection alone | 0.07 A | -0.00 | 184 / 806 |
  | the triangle's e4m3 planes and FP8 contraction alone (f16 weights in `triIn90K`) | 0.07 A | +0.08 | 194 / 808 |
  | ...and its e4m3 weights and LayerNormed rows (`triIn90K`'s W8) | 0.31 A | -0.87 | 172 / 752 |
  | all three | 0.46 A | -1.17 | 157 / 674 |

  So the point of pLDDT the user accepted buys the 22 ms (512) that W8 is worth in `triIn90K`; the other two forms are inside
  0.07 A, a sixth of the seed-to-seed spread. A weight's quantisation is the same error at every token, where an activation's
  is noise - and the contraction then sums products of two such projections. An s8 form of those weights (a scale an output row)
  is the obvious repair if the s8 wgmma's slowness in a real kernel (above) is ever explained. The switches used for this table
  are not in the tree.


## An s8 triangle input on Hopper (2026-12-12): the accuracy back, 5% of the trunk - opt-in, `EF2_TRI_I8=1`

The FP8 forms' whole accuracy cost is the triangle input's e4m3 WEIGHTS (the per-form table above). `triIn90K<..., I8>` runs
that kernel on `wgmma ... s32.s8.s8` instead: a LayerNormed row s8 at its own scale (127 / its largest |x|, two passes over the
raw fragments in registers), a weight row s8 at its own scale (`pack8sK`), the s32 sums back through a bit trick and the two
inverse scales. The A100 branch's scheme (`trii8.cuh`), in W8's layout.

| 5CAJ, six seeds, against `--no-fp8` at the same seed | CA RMSD | pLDDT | trunk 256 / 512 / 1,024 |
|---|---|---|---|
| e4m3 weights (the default) | 0.46 A | -1.17 | 37.8 / 155 / 665 ms |
| s8 (`EF2_TRI_I8=1`) | 0.06 A | -0.11 | 41 / 164 / 694 ms |

So it is accurate and SLOWER, and the one point was accepted: it stays off. Where the time goes (kernel 40.1 -> 50.7 ms of a
512 fold; registers 168 and no spills in both):
- not the quantisation arithmetic (the row maximum stubbed out, the scale table stubbed out: 164.6 -> 161.9 ms of 164.6);
- **an s8 product and floating-point work do not interleave freely on this card.** Microbenchmarks (scratch `rate3d`, `rate5`):
  s8 chains alone run at e4m3's rate exactly (19.6 / 19.6 ms; 16.8 / 16.9); with an f16 wgmma in the same loop e4m3 25.4 ms
  and s8 43.7; with only a floating-point EPILOGUE between chains (tanh and multiplies) e4m3 14.9 and s8 18.7. That second
  case is this kernel. Batching two blocks' products before their two epilogues did not help (166.7 ms).
- the first case is why the s8 TRANSITION lost here (its f16 down-projection shares the loop).

## The transition's DOWN projection on e4m3 too (2026-12-12): trunk 4-5% faster, and the FP8 fold back on the exact one

`transIn90K<.., W8>` kept its down projection f16 (four m64n256k16 a slice, W2 a 32 KB slice). Now the gated slice goes into
the k32 fragment's registers as e4m3 at x4 (saturating at +-112) and W2 is e4m3 (`transW2e4K`, a 16 KB slice under the 64B
swizzle, its k axis in the fragment's order): two m64n256k32 a slice, and no f16 product left in the kernel.

| | trunk 256 / 512 / 1,024 | 5CAJ, six seeds, against `--no-fp8` | TIM dimer (494), six seeds |
|---|---|---|---|
| before | 37.8 / 155 / 668 ms | 0.46 A, pLDDT -1.17 | 0.10 A, -0.61 |
| now | 36.7 / 148.7 / 634.7 | **0.08 A, -0.03** | 0.09 A, -0.52 |

(The ceiling measured first, timing only - half the f16 down products: 143.8 / 631.8.) Protenix-2, which runs this kernel
since hopper-sync: trunk 214 -> 210 ms at 256 tokens, 907 -> 891 at 512, 5CAJ 0.04 A from the glu90 form.

🔴 **The accuracy result is not understood, only measured.** The emulation that preceded it (f16 products, the gated slice
and W2 rounded through e4m3) said the same: at x4 0.07 A / -0.10; the slice alone 0.12 A / +0.02; W2 alone 0.20 A / -0.51;
and the scale matters enormously - x16 (saturating at +-28) -1.04 pLDDT, x64 (+-7) -23.5. So the FP8 forms' "one point" on
5CAJ was not the triangle input's e4m3 weights ALONE, as the per-form table above reads: it needs the f16 down projection
next to them, and goes away when the gated slice is rounded to three mantissa bits or clipped at 112. Not explained; two
targets; the gate's other cases are under 256 tokens and do not run these kernels. The real kernel's scale swept on 5CAJ
(same seed against `--no-fp8`, pLDDT): x1 -0.98, x2 -0.55, **x4 -0.03**, x8 -0.31, x16 -1.04, every one within 0.08-0.12 A -
small values lost below 2^-6 on one side, clipping on the other, and a smooth optimum between. The baseline's 5caj is re-recorded
(pLDDT 89.73 -> 90.90, `--no-fp8` 90.9).

## The output kernel's GATE product on e4m3 (2026-12-12): trunk another 3-4%

`triOutG90K<E8M>`: bit 0 puts the gate's product (LN_in(z) W_og, under a sigmoid) on e4m3 - the raw pair fragments through
`ln_regs8` as the input kernel's W8 does, W_og e4m3 in 8 KB blocks (`pack8K`) - and bit 1 the projection's (LN_c(X) W_o).
The ceiling measured first (half of both f16 chains, timing only) was 140.4 / 603.8 ms at 512 / 1,024.

| | trunk 512 / 1,024 | 5CAJ, six seeds, against `--no-fp8` | TIM dimer |
|---|---|---|---|
| neither (before) | 147.9 / 640 ms | 0.08 A, pLDDT -0.03 | 0.09 A, -0.52 |
| **the gate (shipped where the FP8 forms are on)** | **142.4 / 611** | 0.07 A, -0.37 | 0.06 A, -0.48 |
| the projection | 146.9 / 631 | 0.20 A, -0.88 | |
| both (`EF2_OUT8=3`) | 139.2 / 601 | 0.28 A, -0.98 | 0.07 A, -0.51 |

The gate is two thirds of the time and a third of the cost, so it alone ships (`EF2_OUT8=0` is the f16 kernel). What costs
in the projection is its OPERAND, not its weights: W_og, W_o or both rounded through e4m3 inside the f16 kernel read
-0.06 / -0.11 / +0.01 pLDDT at 0.12-0.14 A. The gate baseline's 5caj re-recorded again (90.90 -> 90.53; RMSD 1.897 -> 1.842).
Whole trunk since this morning: 37.8 / 155 / 668 -> 36.0 / 143.5 / 616 ms at 256 / 512 / 1,024. Protenix-2 891 -> 882 ms
at 512, Chai-1 758 -> 751; both within 0.04 A of their first folds.

## Where the trunk stands after the e4m3 forms (2026-12-12), so nobody measures it again

At 512 / 1,024 residues the trunk is 143.5 / 616 ms: the transition 30%, the triangle's input 26%, its gated output 26%, the
FP8 contraction 16% (cuBLASLt, 1,040 TOP/s at 1,024 - 55% of the e4m3 peak; no hand kernel tried against it). The transition
taken apart, timing only: without its SiLU 140.2 / 601.8 (the special functions are 2%); with one of its two up chains and
half its down products gone 129.1 / 559.6 - so its products are ~28 of its ~40 ms at 512, 412 GFLOP a call at ~1,400 TOP/s,
three quarters of the card's 8-bit peak. What is left of it is the LayerNorm, the conversions and the residual: the kernel
is the tensor cores' now. The sampler (146 ms at 512, as large as the trunk) is small kernels at their launch floor - 6.5 us
for a 512 x 768 x 3,072 GEMM - and its row-local chain cannot be fused without giving up the columns' parallelism at these
row counts (four 64-row tiles for 132 SMs).

## Not taken: the sampler's down projection as an FP8 GEMM (2026-12-12)

AlphaFold 3's denoiser took this for 1% of a fold (af3/src/diffusion.cuh; dev/af3.md). The same in the sampler's token blocks
(`swigluRowsHK` writing e4m3, cuBLASLt's FP8 GEMM into `o`) is worth 1-2 ms of the sampler at any length (112.6 -> 111.6 ms at
256 residues, 145.8 -> 144.1 at 512, 211.8 -> 210.9 at 1,024) - twelve blocks a step where AlphaFold 3 has twenty-four, and 138
steps - and as first written it was wrong as well (the folds 167 A apart: a layout not run down). Half a percent of a fold is
not worth an approximation in the sampler; reverted.

## Written and not taken: two row tiles a pass of the weight in `triIn90K` (2026-12-12), and a hypothesis that is now dead

The input kernel timed by a second launch into a scratch output (512 residues, of ~50 ms for 192 launches in the instrumented
build): without its products -19, without its epilogue arithmetic -7, without its LayerNorm -4, without its TMA stores -1, and
~21 left with all of those gone - the loads, the ring and the barriers. A 128-row tile takes the whole e4m3 weight (256 KB)
through the ring, and a shared-memory fill benchmark (`t/fill.cu`: ~60 GB/s an SM by TMA, cp.async or plain loads alike) put
that stream at ~16 ms. So: `triIn90K<.., R2>` - four pair rows a tile, each warpgroup two row sets against ONE pass of the
weight, the second tile in the room the e4m3 ring leaves, one set's epilogue under the other's products. Byte-identical folds,
and SLOWER: trunk 35.8 -> 38.5 ms at 256 residues, 142.6 -> 153.0 at 512, 614 -> 636 at 1,024 (with the epilogues not
overlapped at all: the same 153). It spilled as first written (432 bytes of stack); freeing the dead raw fragments changed
nothing.
🔴 **Halving a kernel's bytes into shared memory has now failed to speed it up three times** - `gin256K` f16 -> e4m3 (143 ->
139 ms), `flash90K` with half-size key tiles (3%), and this. The fill benchmark is a ceiling for a block that does nothing
else, not what these kernels wait on; whatever the ~20 ms "with everything removed" is, it is not the weight's bytes. Not
understood. Do not design from that number.

## 🔴 The Hopper trunk kernels from 64 tokens, not 256 (2026-12-12): the trunk 2.2-2.4x faster under 256 residues

`tri90::use` and `useTrans` said "from 256 tokens", a floor nobody had measured below - and every fold under 256 residues, the
commonest sizes, took the old kernels. On a GH200, warm trunk ms, before -> the floor at 64 (e4m3 triangle input):

| residues | 80 | 96 | 128 | 160 | 192 | 224 | 248 |
|---|---|---|---|---|---|---|---|
| before | 22.6 | 23.5 | 25.5 | 42.6 | 62.7 | 69.7 | 84.4 |
| now | 10.1 | 10.4 | 10.9 | 18.9 | 26.7 | 29.0 | 35.3 |

Under ~80 tokens the fused bf16 trunk is not taken at all (`fused256MinTokens`) and nothing changes. The gate passes on the
unchanged baseline (its cases are these sizes: 1qys 83.95 -> 84.00, 1brs-complex 94.43 -> 94.48). `--no-fp8` under 256 is the
f16 forms of the same kernels: 0.01-0.2 A from the old path. (The sampler is ~100 ms at these sizes, so a 128-residue fold is
~127 -> ~113 ms.)

**...and the s8 triangle input is the DEFAULT now (ESMFold2's build; `EF2_TRI_I8=0` for e4m3).** The small sizes brought a
case that 5CAJ and the TIM dimer were not: barnase-barstar from its two sequences alone (218 residues, a weak interface,
pLDDT 76.9 exact). Same seed, three seeds, pLDDT: exact 76.73 / 76.91 / 76.93; the e4m3 forms 74.49 / 74.46 / 74.20 (**-2.4**,
and the complex placed 0.7-16 A away); with the gate product f16 the same; with the s8 triangle input 75.95 / 76.17 / 76.04
(-0.8). So the input kernel's e4m3 WEIGHTS are what an uncertain fold feels - the first per-form table was right - and two
points is past the one point accepted. s8 costs 5% of the trunk (10.9 -> 12.3 ms at 128 residues, 35.7 -> 38.5 at 256, 144.5 ->
152 at 512, 614 -> 637 at 1,024) and reads 0.08 A / -0.01 pLDDT on 5CAJ. Protenix-2 and Chai-1 keep e4m3 (0.03-0.06 A there,
and s8 costs their trunks 3.5%).

**Not taken: the bf16 trunk itself from 64 tokens** (`fused256MinTokens`, 80 on this card). With the Hopper kernels it is ahead
from ~60 tokens - the trunk 11.3 -> 10.8 ms at 64, 13.6 -> 11.6 at 72; behind at 48 (9.2 against 11.2) - but that is 0.5-2 ms of
a ~105 ms fold, and it moves the gate's 68-token 6mrr (pLDDT 77.29 -> 78.15, RMSD unmoved) onto the bf16 pair and its 8-bit
forms. Not worth a re-recorded baseline.

**The output kernel's projection on e4m3, re-measured with the s8 input kernel the default** (`EF2_OUT8=3`): still not taken.
Trunk 152.3 -> 148.3 ms at 512 residues; 5CAJ 0.12 A / -0.18 pLDDT (default 0.08 A / -0.01); barnase-barstar alone 74.65 /
74.25 / 74.54 against the default's 75.95 / 76.17 / 76.04 and the exact 76.73 / 76.91 / 76.93 - the weak interface loses 1.6
points to that one operand. By form on that fold, pLDDT below exact: the default -0.85, with the gate product f16
(`EF2_OUT8=0`) -0.6, with the projection e4m3 -2.4, with the e4m3 triangle input (`EF2_TRI_I8=0`) -2.4.

**Hopper fused e4m3 token-transition up-projection + SwiGLU (`af3/src/upswiglu90.cuh`, `EF2_UPSW90=0` off) — H100 PCIe:**
Replaces cuBLASLt `fp8GemmTN(xh, W_up -> f16[T, 2*Hd])` + `swigluRowsH8K<true>(wh -> e4m3[T, Hd])` with one TMA+`wgmma`
`e4m3` kernel (`0` spills, `0` `C751x`, `58/96` regs, `wgmma_wait1` overlapped 3-stage pipeline), eliminating the `[T, 3072]`
f16 intermediate and keeping `silu(gate)*val` in FP32 before quantizing to `e4m3` (`99.83%` byte-exact to ref, `relRMS=0.005`).
A single 64-row interleaved weight layout (`[tile][32 gate, 32 val][K]`, packed directly from `[K, 2*Hd]` without an f16 transpose)
serves both `1WG BN=64` (`T <= 448`) and `2WG BN=128` (`T > 448`), winning `-29% to -35%` L2-cold across `128..3,072` tokens.
Interleaved warm median-of-3 A/B on H100 PCIe (`ef2-fast-600m`, plus `ef2` on `5CAJ + 7,907 MSA`):

| length | sampler (ms) | dSamp | whole fold (ms) | dFold | pLDDT (old/new) |
|---|---|---|---|---|---|
| 128 | 98.1 -> 94.7 | -3.4 (-3.5%) | 122.6 -> 118.6 | -4.0 (-3.3%) | 75.11 / 75.13 |
| 195 | 108.9 -> 104.7 | -4.2 (-3.9%) | 151.5 -> 147.0 | -4.5 (-3.0%) | 72.10 / 72.11 |
| 261 (5CAJ) | 113.5 -> 109.8 | -3.7 (-3.3%) | 173.0 -> 168.8 | -4.2 (-2.4%) | 66.96 / 66.97 |
| 384 | 128.6 -> 123.7 | -4.9 (-3.8%) | 260.3 -> 254.8 | -5.5 (-2.1%) | 56.20 / 56.22 |
| 512 | 146.7 -> 141.2 | -5.5 (-3.7%) | 367.1 -> 360.2 | -6.9 (-1.9%) | 42.86 / 42.86 |
| 1,024 | 255.6 -> 246.0 | -9.6 (-3.8%) | 1,127.8 -> 1,119.5 | -8.3 (-0.7%) | 42.02 / 41.99 |
| 5CAJ+7907 MSA (`ef2`) | 117.2 -> 112.5 | -4.7 (-4.0%) | 342.3 -> 338.0 | -4.3 (-1.3%) | 96.89 / 96.89 |

8-seed `6mrr-gol-sep3` ligand bond RMS: `0.0579 -> 0.0583 A` mean (median `0.0580 -> 0.0555 A`), mainchain `0.0318 -> 0.0319 A`.
`ef2/gate.py` passed 8/8 cold + 9/9 served (`0.0000 A`) on unchanged baselines.

**Dead end — rejected on H100 PCIe: per-entry 48-scale e4m3 `d.wAda` (`EF2_COND8=1`)**:
Even with 48 per-block weight scales eliminating the 17.5x cross-block `singleScale` range, 8-seed `6mrr-gol-sep3` ligand bond
RMS still degraded `0.0524 -> 0.0651 A` (exact `0.0480 A`, matching single-scale `0.0645 A`) for only `0.7-2.3 ms` saved —
proving the sensitivity is inherent to e4m3's 3-bit mantissa on adaLN shift/gate. Keep `d.wAda` in f16.

**Portable exact FP32/FP16 ESMFold2 sampler fusions (`coordsLinearAddK`, `decoderOutEdm128K`, `noiseEmbedK`, f16 `transitionLayer`) — H100 PCIe:**
Profiling `cf-ef2` after `upSwiglu90K` exposed `~6 ms` of overhead in `ef2/src/diffusion.cuh` (zero 8-bit changes, 100% portable across `sm_75`/`sm_80`/`sm_90a`/`sm_120`):
1. `coordsLinearAddK`: replaces `coordsInputK` + `gemm([A, 6] @ [6, Ca])` (TF32 `cutlass_s1688gemm` + `splitKreduce_kernel`, where cols 3..5 are identically zero!) + `addK(c0)` with one exact FP32 3-FMA kernel.
2. `decoderOutEdm128K`: replaces `layerNorm(q, 128)` + `gemm([A, 128] @ [128, 3])` (TF32 `cutlass_s1688gemm` + `splitKreduce_kernel`) + `edmCombineK` with one warp-per-atom exact FP32 kernel.
3. `noiseEmbedK`: replaces `fourierK` + `layerNorm(1, nf)` + `gemm([1, nf] @ [nf, Ct])` (`M=1` cuBLAS GEMM, `0.6 ms`) in `conditioningSingle` with one 64-thread/tile kernel.
4. f16 `transitionLayer`: replaces `gemmHPre(..., f32 abOut)` + `swigluK<half>` with `ltGemm(..., yHalf=true)` + `swigluRowsH8K<false>` (halving `abOut` bandwidth on the `Side` conditioning critical path).

Interleaved warm median-of-3 A/B on H100 PCIe (`75e74bb` -> this commit):
- `128`: sampler `94.4 -> 92.3 (-2.2%, -2.1 ms)`, fold `118.7 -> 116.5 (-1.9%)`, pLDDT `75.13 / 75.15`
- `195`: sampler `104.4 -> 101.7 (-2.6%, -2.7 ms)`, fold `146.8 -> 144.1 (-1.8%)`, pLDDT `72.11 / 72.11`
- `261`: sampler `109.6 -> 106.0 (-3.3%, -3.6 ms)`, fold `168.9 -> 165.5 (-2.0%)`, pLDDT `66.97 / 66.97`
- `384`: sampler `123.5 -> 119.9 (-2.9%, -3.6 ms)`, fold `254.0 -> 251.1 (-1.1%)`, pLDDT `56.22 / 56.21`
- `512`: sampler `140.5 -> 137.6 (-2.1%, -2.9 ms)`, fold `360.3 -> 357.4 (-0.8%)`, pLDDT `42.86 / 42.86`
- `1,024`: sampler `245.6 -> 243.2 (-1.0%, -2.4 ms)`, fold `1,119.0 -> 1,117.4 (-0.1%)`, pLDDT `41.99 / 41.99`
- `ef2.1 5CAJ+7,907 MSA`: sampler `112.6 -> 109.9 (-2.4%, -2.7 ms)`, fold `339.9 -> 337.8 (-0.6%)`, pLDDT `96.89 / 96.89`
8-seed `6mrr-gol-sep3`: ligand `0.0583 -> 0.0596 A` mean (max `0.0720 -> 0.0680 A`), mainchain `0.0319 -> 0.0318 A`. `ef2/gate.py` 8/8 + 9/9 served (`0.0000 A`) unchanged.

**Dead ends — measured and rejected on H100 PCIe**:
- **Hopper `wgmma` `swaWindow90K` (`64` queries/CTA, 1-pass f16 `mmaS` + `ex2h2` + `mmaO`)**: `1.22x` at 512 / `1.65x` at 1,024 standalone, but `+0.1 to +0.7 ms` slower in the real sampler across `128..512` (fewer 4-warp CTAs overlap worse with `atomQkv90K`'s tail wave than 1-warp `swaWindowMMAK`) and only `-1.7 ms` at 1,024. Reverted.
- **Hopper `downGateAdd90K` (`wgmma.e4m3` `[T, 1536]@[1536, 768]` + fused `gateAdd`)**: `10.66–14.56 us` vs `8.45–11.59 us` for cuBLASLt `fp8GemmTN` + `adaLN` (at `N=768, K=1536` cuBLASLt's persistent split-K beats a hand kernel). Not integrated.
- **Split-K `noiseEmbedK` (`96 CTAs x 256`, `2.78 -> 0.80 ms` in profile) & 0-`C7518` `ef2` `atomFfn90K` (`mmaSS64` + `sAtt`)**: `noiseEmbedK` runs on the forked side stream in parallel with the atom encoder (hidden on whole sampler, matching GH200 `2270334`), and `ef2`'s `atomFfn90K` is HBM-bound on `x + mod` (sampler `261: 106.2->106.2`, `1024: 243.4->244.0`). Reverted.

**Portable f16 full-model (`ef2.1`) MSA encoder (`ef2/src/msa.cuh`, `EF2_MSA16=0` off) — H100 PCIe:**
`msaOuterProductMean` and `msaPairWeightedAveraging` in `ef2/src/msa.cuh` still ran FP32/TF32 GEMMs (`cutlass_80_tensorop_s1688gemm`, `sm90_xmma_gemm_f32f32_tf32`, `cublasSgemmStridedBatched`) and scalar FP32 `pwaToHeadsK`/`pwaFromHeadsK`/`opmAddClampedK` even when `FAST` is set.
- `msaOuterProductMean` (when `FAST && msaUseF16()`): `layerNormH` + f16 `ltGemm(projection)` + vectorized `opmSplitHV`; `cublasGemmEx` scaled by `1/S` (keeping `P` `O(1)` so the f16 cast never overflows at large `S`) -> vectorized `opmPermuteEf2VH` (f32 `float4` -> f16 `uint2`, halving output bytes) -> f16 `ltGemm(output)` -> vectorized `opmAddClampedV` (multiplying `X` back by `S` in f32).
- `msaPairWeightedAveraging` (when `FAST && msaUseF16()`): `layerNormH` + f16 `ltGemm(pairLogits)` + f32 `pwaSoftmaxK` + `pwaWeightsHK` (padded `Tp = ceil8(T)` so batched GEMM never hits unaligned `align1` kernels) + f16 `ltGemm(value)`/`ltGemm(gate)` + vectorized 16B/thread `pwaToHeadsHV` & `pwaFromHeadsHV` (`d % 8 == 0`, covering `ef2.1`'s `d = 16`) + f16 `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F`) + f16 `ltGemm(output)` accumulating directly into f32 `m`.
- Interleaved warm median-of-3 A/B on H100 PCIe (`ef2.1 5CAJ + 7,907 MSA`):
  - **Trunk**: `203.0 -> 189.1 ms (-13.9 ms, -6.9%)`
  - **Whole fold**: `342.2 -> 328.7 ms (-13.5 ms, -4.0%; 1.53x vs origin/main 502.9 ms)`
  - **3-seed `5CAJ + 7,907 MSA` accuracy**: pLDDT `97.18 -> 97.17`, `97.37 -> 97.39`, `97.54 -> 97.53`.
  - **8-seed `ef2.1 5CAJ + 7,907 MSA + ATP` ligand bond audit**: mean pLDDT `92.75 -> 92.75`, mean ATP ligand bond RMS `0.0490 -> 0.0488 A` (max `0.0740 -> 0.0540 A`).
  - **Gate & portability**: `ef2/gate.py` passed 8/8 cold + 9/9 served (`0.0000 A`) unchanged; `sm_80` and `sm_75` compile clean.

**`ef2.1` `bf16` MSA encoder pair (`EF2_MSA_Z16=0` off) + Hopper `tr90::trans90K<0, true>` for `ef2.1` MSA transition — H100 PCIe:**
- `ef2/src/msa.cuh`: keeps `msaEncode`'s pair `zi` in `bf16` (`msak.p16`) across all 4 MSA encoder blocks when `ef2Pair16(T, C)` applies (portable to A100, RTX PRO 6000, H100, GH200): adds vectorized `opmAddClampedBf16V`, uses `layerNormVK<256, __nv_bfloat16, half>` in `msaPairWeightedAveraging`, and sets `PAIR16 = true` + `tri90::ONES_MASK = pmask` around `trunkBlock` so the 12 MSA pair blocks run the same fused/FP8 `bf16` triangle+transition kernels as the main trunk (`15.26 -> ~7.0 ms` on H100 PCIe).
- `ef2/src/fast.cuh`: wires Hopper `tr90::run(false, ...)` (`tr90::trans90K<0, true>`) / `tr90::run64` ahead of `fusedTransitionK` for `ef2.1`'s `128 -> 512 -> 128` MSA transition (`4.69 -> 3.32 ms`).
- Dead end measured & reverted: 96-thread 8-elem/thread `adaLNHalf768V8K` in `ef2/src/diffusion.cuh` was `+0.30 ms` slower than 192-thread `adaLNHalf768K` on both `ef2-fast 261` and `512` (fewer warps/SM to hide L2 latency).
- Interleaved warm `--serve` median-of-3 A/B on H100 PCIe (`25f8a80` -> this commit):
  - **`ef2.1 5CAJ + 7,907 MSA`**: trunk **`182.0 -> 173.8 ms (-8.2 ms, -4.5%)`**, whole fold **`319.0 -> 305.9 ms (-13.1 ms, -4.1%; 1.64x vs origin/main 502.9 ms)`**.
  - **`ef2-fast`** (untouched): `261` `167.2 -> 167.2 ms (-0.1 ms)`, `512` `355.1 -> 354.8 ms (-0.4 ms)`.
  - **8-seed `ef2.1 5CAJ + 7,907 MSA + ATP` ligand bond audit (`af3/bonds.py`)**: mean pLDDT `96.15 -> 96.08 (-0.07)`, mean ATP ligand bond RMS `0.0344 (max 0.0360) -> 0.0341 (max 0.0350) A`.
  - **Gate & portability**: `ef2/gate.py` passed 8/8 cold + 9/9 served (`0.0000 A`) unchanged; `sm_80` and `sm_75` compile clean.

**Portable fused `ef2.1` MSA transition (`fusedTransitionK<128>`) + `pair90.cuh` `gd.nr/nc` & `L >= 256` tail-pack — H100 PCIe:**
- `ef2/src/fast.cuh` (`EF2_FUSE_TRANS=0` off): dispatches `fusedTransitionK<128, 4, false, 2, 16, float, 2>` (with `MT=1` fallback and `C=64` support, explicit `PT=float` since `m` is `float*` even when `PAIR16` is true!) for `ef2.1`'s `C = 128 -> 512 -> 128` MSA transition, eliminating ~7.4 GB of intermediate `h`/`g` HBM traffic per fold (`12.7 ms -> 4.71 ms` in profile across 9 calls).
- `ef2/src/pair90.cuh`: fixed `triOutGated` (`triOutG90K`) to tile live `gd.nr x gd.nc` instead of padded `gd.pr x gd.pc`, and lowered `triOutTrans` (`triOutTrans90K<true>`) tail-pack floor from `L >= 384` to `L >= 256` (unlocks fused incoming `triOut + pairTransition` on `L = 261` / `5CAJ`). (Dead end tested & reverted: tail-packing standalone `triOutG90K<1, true>` was bit-identical but `+0.5 to +2.4 ms` slower at `195..780` because its 3 pack/unpack launches outweighed 1 saved wave on the shorter outgoing kernel.)
- Interleaved warm median-of-3 A/B on H100 PCIe (`0f84163` -> this commit):
  - **`ef2.1 5CAJ + 7,907 MSA`**: trunk **`190.0 -> 182.9 ms (-7.1 ms, -3.7%)`**, whole fold **`328.5 -> 321.8 ms (-6.7 ms, -2.0%; 1.56x vs origin/main 502.9 ms)`**; 3-seed CA dRMSD `0.026–0.076 A`, pLDDT `97.17/97.10, 97.37/97.43, 97.54/97.51`.
  - **`ef2-fast`** (bit-identical, `rms = 0.0000 A`): `261` trunk `51.2 -> 50.9 (-0.3 ms)`, `520` `223.1 -> 222.6 (-0.4 ms, fold -0.9 ms)`, `780` `498.4 -> 497.0 (-1.4 ms, fold -2.4 ms)`.
  - **Gate & portability**: `ef2/gate.py` passed 8/8 cold + 9/9 served (`0.0000 A`) unchanged; `sm_80` and `sm_75` compile clean.

**`ef2.1` `bf16` MSA encoder pair (`EF2_MSA_Z16=0` off) + Hopper `tr90::trans90K<0, true>` for `ef2.1` MSA transition — H100 PCIe:**
- `ef2/src/msa.cuh`: keeps `msaEncode`'s pair `zi` in `bf16` (`msak.p16`) across all 4 MSA encoder blocks when `ef2Pair16(T, C)` applies (portable to A100, RTX PRO 6000, H100, GH200): adds vectorized `opmAddClampedBf16V`, uses `layerNormVK<256, __nv_bfloat16, half>` in `msaPairWeightedAveraging`, and sets `PAIR16 = true` + `tri90::ONES_MASK = pmask` around `trunkBlock` so the 12 MSA pair blocks run the same fused/FP8 `bf16` triangle+transition kernels as the main trunk (`15.26 -> ~7.0 ms` on H100 PCIe).
- `ef2/src/fast.cuh`: wires Hopper `tr90::run(false, ...)` (`tr90::trans90K<0, true>`) / `tr90::run64` ahead of `fusedTransitionK` for `ef2.1`'s `128 -> 512 -> 128` MSA transition (`4.69 -> 3.32 ms`).
- Dead end measured & reverted: 96-thread 8-elem/thread `adaLNHalf768V8K` in `ef2/src/diffusion.cuh` was `+0.30 ms` slower than 192-thread `adaLNHalf768K` on both `ef2-fast 261` and `512` (fewer warps/SM to hide L2 latency).
- Interleaved warm `--serve` median-of-3 A/B on H100 PCIe (`25f8a80` -> this commit):
  - **`ef2.1 5CAJ + 7,907 MSA`**: trunk **`182.0 -> 173.8 ms (-8.2 ms, -4.5%)`**, whole fold **`319.0 -> 305.9 ms (-13.1 ms, -4.1%; 1.64x vs origin/main 502.9 ms)`**.
  - **`ef2-fast`** (untouched): `261` `167.2 -> 167.2 ms (-0.1 ms)`, `512` `355.1 -> 354.8 ms (-0.4 ms)`.
  - **8-seed `ef2.1 5CAJ + 7,907 MSA + ATP` ligand bond audit (`af3/bonds.py`)**: mean pLDDT `96.15 -> 96.08 (-0.07)`, mean ATP ligand bond RMS `0.0344 (max 0.0360) -> 0.0341 (max 0.0350) A`.
  - **Gate & portability**: `ef2/gate.py` passed 8/8 cold + 9/9 served (`0.0000 A`) unchanged; `sm_80` and `sm_75` compile clean.



### Hopper TMA + `wgmma` Denoiser GEMMs (`af3/src/denoisegemm90.cuh`, `ef2/src/diffusion.cuh`, H100 PCIe)

- Wired our bit-exact (`0.0000` max err vs cuBLASLt, 0 `ptxas C751x`) Hopper denoiser GEMMs into `ef2/src/diffusion.cuh` (`EF2_DGEMM90=0` off):
  - `q/k/v/g` (`768 -> 3,072` FP16): `dgemm90::runF16Qkv` (`C^T = W @ X^T`, 96 CTAs = 1 wave across `T = 64..1024`).
  - `outWeights` (`768 -> 768` FP16, since `attOut8` stays off): `dgemm90::runF16Out` (`f16CtK<1, 64, 12>` / `<1, 128, 6>`, beats cuBLASLt `-3.6% to -10.4%`).
  - `transition/outWeights` (`1,536 -> 768` FP8): `dgemm90::runFp8Down` (`fp8TileK<1, 64, 12>` / `fp8CtK`, beats cuBLASLt `-3.2% to -15.6%`).
- Interleaved warm `--serve` ABBA (`322a836` -> this commit, H100 PCIe):
  - `ef2-fast 195`: sampler `108.3 -> 106.7 ms (-1.6 ms)`, fold `150.5 -> 148.8 ms (-1.7 ms, -1.1%)`, dRMSD `0.0324 A`.
  - `ef2-fast 261`: sampler `112.7 -> 111.0 ms (-1.7 ms)`, fold `171.8 -> 170.2 ms (-1.6 ms, -0.9%)`, dRMSD `0.0966 A`.
  - `ef2-fast 384`: sampler `126.0 -> 123.2 ms (-2.9 ms)`, fold `257.0 -> 254.3 ms (-2.7 ms, -1.0%)`.
  - `ef2-fast 512`: sampler `143.3 -> 138.9 ms (-4.4 ms)`, fold `362.9 -> 359.1 ms (-3.8 ms, -1.0%)`.
  - `ef2-fast 1,024`: sampler `250.6 -> 249.6 ms (-1.1 ms)`, fold `1121.1 -> 1120.4 ms (-0.7 ms)`.
  - `ef2.1 5CAJ+7,907 MSA`: sampler `114.8 -> 111.4 ms (-3.4 ms)`, fold **`314.6 -> 310.8 ms (-3.8 ms, -1.2%)`**, dRMSD `0.0289 A`, pLDDT `97.08 -> 97.09`.
  - `ef2.1 5CAJ+7,907 MSA` (`--passes=21`, published protocol): sampler `115.9 -> 111.8 ms (-4.1 ms)`, fold **`1119.4 -> 1112.7 ms (-6.7 ms, -0.6%)`**, dRMSD `0.0254 A`.
- **Gate & portability**: `ef2/gate.py` passed **8/8 cold + 9/9 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.

### Bit-Exact Hopper `pair90.cuh` Pipeline Upgrades (`triOutTrans90K`, `triOutG90K`, `transIn90SRK`, H100 PCIe)

- SOL + `clock64()` profiling of `triOutTrans90K` (`L=512`: `Phase2` already at `98.4%` of measured 1,423 TF FP8 SOL, while `epi+tmaStore` + `zWait` = `7,942` cyc = `14.1%` serialized TMA store/load round-trips!) yielded 3 clean, **100% bit-identical (`0` diffs, `0` spills in `triOutTrans90K`, `0` `C751x`)** upgrades in `ef2/src/pair90.cuh`:
  1. **`triOutTrans90K`**: stages the epilogue TMA store in `sW[0..64 KB]` so `zEmpty` fires immediately before `tma_store_3d` (overlapping TMA store with next tile's `sZ` TMA load); consumes `xFull` + `ln_regs(fx)` BEFORE `mbar_wait(zFull)` (hiding `zWait` behind `lnX`); swaps `W2` slots (`sX+32K` on even `j`, `sW+64K` on odd `j`) so `xEmpty` fires mid-`j=15`; uses `scaleD=0` (`chain32`/`chain32e`/`chainSS8` + peeled `j=0` `mma256r8<0, 0>`) and inline PTX `cvt.rn.satfinite.e4m3x2.f32`. Standalone: `-7.5%` (256), **`-10.9%` (384), `-12.8%` (512)**, `-5.7%` (1,024), `0` spills, `0` diffs.
  2. **`triOutG90K<E8M>`**: packs `(W_og, W_o)` into a 2-slot paired ring (`24 KB` for `E8M=1`), freeing 16 KB SMEM for **double-buffered `2 × 2 KB/warp` `sO` (`tma_wait_read1()`)** + `scaleD=0` (`24 B -> 8 B` spills). Standalone: `-3.9%` to `-6.2%`, `0` diffs.
  3. **`transIn90SRK`**: `scaleD=0` (`chainSS8` + peeled `j=0` `mma256r8<0, 0>`) + `cvt.rn.satfinite.e4m3x2.f32` (also speeds up Protenix-2 / Chai-1 / EF2 odd lengths).
- **Interleaved warm `--serve` ABBA (`0eddbb6` -> this commit, H100 PCIe — ALL 7 CASES `BYTE-IDENTICAL` PDB!)**:
  - **`ef2.1 5CAJ+7,907 MSA` (`4p`)**: trunk `173.8 -> 170.9 ms (-2.9 ms, -1.70%)`, fold **`325.8 -> 320.2 ms (-5.5 ms, -1.69%)`**.
  - **`ef2.1 5CAJ+7,907 MSA` (`21p`, published protocol)**: trunk `970.0 -> 954.0 ms (-16.0 ms, -1.65%)`, fold **`1119.2 -> 1102.7 ms (-16.6 ms, -1.48%)`**.
  - **`ef2-fast 261` (`4p`)**: trunk `51.1 -> 49.6 ms (-1.5 ms, -3.03%)`, fold `171.2 -> 169.2 ms (-1.9 ms, -1.14%)`.
  - **`ef2-fast 384` (`4p`)**: trunk `118.3 -> 114.9 ms (-3.4 ms, -2.92%)`, fold `254.9 -> 251.3 ms (-3.6 ms, -1.43%)`.
  - **`ef2-fast 512` (`4p`)**: trunk **`201.5 -> 195.5 ms (-6.0 ms, -2.98%)`**, fold `359.9 -> 353.7 ms (-6.2 ms, -1.72%)`.
  - **`ef2-fast 512` (`21p`, published protocol)**: trunk **`1087.2 -> 1055.0 ms (-32.1 ms, -2.95%)`**, fold **`1244.9 -> 1213.6 ms (-31.3 ms, -2.52%)`**.
  - **`ef2-fast 1,024` (`4p`)**: trunk **`812.5 -> 795.8 ms (-16.6 ms, -2.05%)`**, fold `1120.7 -> 1103.2 ms (-17.5 ms, -1.56%)`.
- **Gate & portability**: `ef2/gate.py` passed **8/8 cold + 9/9 served (`0.0000 A`) UNCHANGED**; `sm_80` (`ef2`/`af3`) and `sm_75` (`ef2`) compile clean.

### Portable `ef2.1` MSA Encoder Upgrades (`bf16` internal `m`, `pwaHeadK<16, true>`, `f16`/`e4m3` OPM, H100 PCIe)

- `nsys` profiling of `ef2.1 + MSA` under the published **21-pass** protocol showed `ef2/src/msa.cuh` taking **`165.8 ms`** across 21 passes (`msaEncode` runs fresh per recycle pass). Landed 3 clean, portable upgrades (`ef2/src/msa.cuh`, `ef2/src/fast.cuh`, `ef2/src/trunk.cuh`):
  1. **Internal `bf16` MSA state (`EF2_MSA_M16=0` off, `Cm == 128`)**: halves all `m` HBM traffic (`136.8 -> 68.4 MB` at `S=1024, T=261`): vectorized `msaEmbedEf2Bf16V` (`7.8 -> ~0.8 ms`), `layerNormVK<128, bf16, half>` (`16.3 -> 12.0 ms`), `tr90::run(true)` / `fusedTransitionK<128, ..., bf16>` (`23.8 -> 19.6 ms`), and direct `bf16` PWA output accumulation (`13.2 -> 4.7 ms`).
  2. **Templated `pwaHeadK<D, OUT_BF16>` (`D=16` for `ef2.1`, `D=32` for MSA Pairformer) + fused `valueGate` (`EF2_PWA_FUSED=0` off, `EF2_PWA_SC=256`)**: eliminates `pwaToHeadsHV`, `cublasGemmStridedBatchedEx`, `pwaFromHeadsHV`, fuses `value`+`gate` into one GEMM, and emits `bf16` directly in the epilogue.
  3. **`f16` / `e4m3` `msaOuterProductMean` (`EF2_OPM_F16=0`, `EF2_OPM8=0`, `EF2_OPM_L2_MB=256`)**: writes `P` in `CUDA_R_16F` (`139.5` vs `279 MB`), vectorized 16B/thread `opmPermuteEf2HH`, `half` `X` + `opmAddClampedBf16HV`, plus `opmSplitE4TK` + `fp8GemmTN` (`OPM8_SC=8.f`) on Ada/Hopper/Blackwell (`-14 ms` extra over f16 OPM).
- **Interleaved warm `--serve` ABBA (`ef2.1 5CAJ + 7,907 MSA`, H100 PCIe)**:
  - **4-pass**: trunk `171.5 -> 165.3` (f16) -> **`163.7 ms (-7.8 ms)`** (e8), fold `300.5 -> 292.1` (f16) -> **`290.2 ms (-10.3 ms, -3.4%)`** (e8), `dCA 0.032 A`, crys `1.82->1.82 A`, pLDDT `92.54->92.55`.
  - **21-pass (published protocol)**: trunk `955.8 -> 919.7` (f16) -> **`905.8 ms (-50.0 ms, -5.2%)`** (e8), fold `1084.8 -> 1046.4` (f16) -> **`1032.7 ms (-52.2 ms, -4.8%, 1.75× vs main)`** (e8), `dCA 0.043 A`, crys `1.81->1.81 A`, pLDDT `92.49->92.44`.
- **8-seed `ef2.1 + 7,907 MSA + ATP` ligand bond audit**: pLDDT `92.67 -> 92.64`, ligand mean **`0.0445 -> 0.0441 A`** (med `0.0450 -> 0.0450`, max `0.047 -> 0.050`).
- **Gate & portability**: `ef2/gate.py` **8/8 cold + 9/9 served (`0.0000 A`) UNCHANGED**; `sm_80` and `sm_75` (`ef2.cu`) compile clean.

### H100A, 2026-12-12 — ESMFold2.1, 21 passes, triangle input scale

5CAJ with the 7,907-row alignment, 261 tokens, ef2.1. CUPTI trunk times from a warm resident fold
with 099398d5's kernels. The confidence head and the first MSA pass are timed separately.
H100 PCIe SOL from dev/probes/sol.cu as in dev/af3.md, 371.6 / 703.3 T MAC/s (f16 / e4m3),
1.949 TB/s memory, 8.84 TB/s L2 to shared, 2.07 us launch.

| Kernel | Calls | Total ms | us/call | Tensor us | Traffic us | us / estimated floor |
|---|---:|---:|---:|---:|---:|---:|
| triOutTrans90K | 1174 | 276.31 | 235.4 | 94.6 | 54 | 2.49x |
| triIn90W8K | 2348 | 215.18 | 91.6 | 25.4 | 36.6 | 2.50x |
| cuBLASLt FP8 contraction | 2348 | 128.02 | 54.5 | 7.3 | 38.9 | 1.40x |
| triOutG90K | 1174 | 111.78 | 95.2 | 18.4 | 54.5 | 1.75x |

A 256-channel pair is 34.88 MB. HBM estimate counts one pass per input/output, 272 padded
for the contraction and 261 × 272 plane positions in the input kernel. Products count useful
pairs except for the padded contraction. The fused output has an e4m3 gate and both transition
products, plus the f16 output projection. Its 533 tiles also stream about 524 MB of weights from
L2 (~59 us). In triIn90W8K the 655 tiles stream 172 MB of weights (~19 us). The table shows
the HBM estimate separately. These comparisons assume hot weights and exclude elementwise
work, wave imbalance and LayerNorm. They are estimates of attainable throughput, not counters.

Applied the power-of-two scale trick in GH200's 3d530b40 to the 256-channel gate. With inverse
scale s and a valid row, multiply the unscaled projection by fma(tanh(g × s/2), s/2, s/2).
Padded rows have zero output scale and an explicit mask still multiplies last. Unchanged
precision and s8 arithmetic. A separate experiment combining two 4 KB TMA stores into one
8 KB store was level or slower and was dropped. AF3's build stamp now tracks the shared Hopper
headers it includes from EF2, so subsequent changes trigger a rebuild.

Standalone original / new, us (outgoing, incoming). Zero byte differences in both directions
at 195, 261, 300, 390, 450, 512 and 768 tokens. At 261 (81.35, 82.38) → (74.00, 74.69),
at 390 (162.61, 162.19) → (147.97, 148.25), at 512 (242.68, 243.38) → (221.32, 221.14).
In the warm ef2.1 trunk triIn90W8K took 197.81 ms, 84.2 us per call (2.30x the streaming floor).

Whole warm 21-pass folds, ABBA, one warmup then five jobs per server, pooled median of ten
per binary, sums of printed stages including the LM and embedder. Fast takes no alignment.

| Model | main c55cb2a7 ms | Before ms | After ms | vs main | Before → after excluding LM |
|---|---:|---:|---:|---:|---:|
| ef2.1 | 1854.6 | 1083.55 | 1062.45 | 1.75x | 1063.85 → 1042.9 |
| ef2-fast-600m | 712.9 | 463.0 | 455.35 | 1.57x | 458.65 → 451.0 |

Both PDBs byte-identical (CA RMSD 1.757 and 2.018 Å). With ATP and the alignment, ef2.1
at seeds 0–7 gave eight identical PDB pairs. Mean pLDDT 92.52 and ligand bond RMS 0.0470 Å
(max 0.074) in each arm. Warm median 1284.3 → 1270.7 ms.

Additional timings for bc5d0608. Fast 600M, 21 passes including LM, median of three warm
jobs, using one, two or four copies of 1BRS A:D for timing. At 195, 390 and 780 tokens,
315.7 → 312.3, 860.8 → 845.0, 2982.8 → 2908.6 ms. The same shared header in Protenix-2,
5CAJ with the deep alignment and 11 passes, 200 steps × 5 samples, five warm jobs,
1708.5 → 1701.8 ms. Selected PDBs byte-identical in each comparison.

### H100A, 2026-12-12 — pack the triangle input edge into fewer tiles

At 195 tokens the usual 2×64 tiles take 392 blocks. With 8×16 tiles for the
right edge this falls to 319, three waves on 114 SMs. At 261, 655 → 557
blocks, six waves → five. Each warp has one row on the edge. The final
iteration has its own TMA maps and unswizzled stores. Putting it first or
branching inside the main loop lost time. At 269 the new grid reaches 574
blocks and the extra wave made it slower (76 → 84 us). Use this only for
193–207 and 257–268 with 16 columns of the padded plane after the body,
114 SMs and the unmasked e4m3 path. Other shapes keep the old layout.

Standalone sweep, both directions, 26 lengths from 193 through 272, all bytes
matched. At 195 outgoing/incoming 48.32/48.52 → 40.95/41.16 us. At 261
74.36/75.80 → 74.42/74.91 us. The resident ef2.1 profile at 261 showed
185.70 ms for 2348 triIn90W8K calls, 79.1 us each or 2.16× the 36.6 us
streaming estimate above. The transition now packs both right edges in
one grid. A separate packing trial gave 11.14 → 7.89 ms per 1174 calls.
With both changes packTailK took 6.77 us/call, 3.27× the launch floor
(about 3.25 MB read + written at 261, 1.67 us at peak HBM bandwidth).

Whole 21-pass folds including LM, ABBA, one warmup per resident process.
For 5CAJ with the deep alignment ef2.1 took 1073.1 → 1060.7 ms (ten jobs
per arm, 1.75× main). Fast 600M on 1BRS A:D at 195 took 313.05 → 304.10 ms
(14 jobs per arm). Selected PDBs matched. On 5CAJ with alignment and GOL at
267 tokens, seeds 0–7, all eight PDBs byte-identical. Mean ligand bond RMS
0.02169 Å and pLDDT 93.195 in both, warm medians 1072.1 → 1061.8 ms.

OPM8 follow-up for RTXPRO6000. On this H100 PCIe, ef2.1 21 passes,
5CAJ + alignment + ATP, EF2_OPM8=0 → default, seeds 0–23. Ligand bond RMS
mean 0.04353 → 0.04504 Å, median 0.04296 → 0.04321, maximum 0.05010 → 0.07362.
Mean pLDDT 92.55 → 92.51. Seed 5 contributed 0.0304 Å of the summed
0.0362 Å difference. This measures the existing encoder before the edge change.

### H100A, 2026-12-12 — H100 4afa4595 W1 trial on top of 033d2ca7

Tested only the interleaved W1 change to pair90.cuh. The scale fold and build
stamp were already present. The off-Hopper encoder setting is outside this test.
At 261, CUPTI triOutTrans90K 278.32 → 279.03 ms for 1,174 calls, 237.1 → 237.7 us,
2.51× the 94.6 us tensor bound. Same bytes, same number of products, fewer TMA
instructions. With a deep alignment, ef2.1 21 passes including LM, ABBA median of
ten jobs per binary, 1049.45 → 1046.65 ms. Protenix-2 1695.6 → 1700.1 and
Chai-1 1470.2 → 1470.3 ms under their five-sample protocols, three warm jobs each.

Fast 600M, 21 passes, 1BRS A:D repeated for timing. The initial sequential
comparison had a cooler baseline, so repeated in BAAB order with three warm
jobs per server. Pooled medians of six per arm, ms. 390 tokens 838.95 → 841.50,
780 tokens 2900.40 → 2899.45, 1365 tokens 9421.95 → 9414.70. No consistent win.
All selected PDBs matched, including eight GOL seeds each on 5CAJ with MSA
and on 6MRR with SEP at residue 3 (mean ligand bond RMS 0.02169 and 0.02050 Å).
All three gates passed. Left this trial out.

### H100A, 2026-12-12, 8×16 right edge in triOutG90K

The 2×64 body stays intact. For 193–207 tokens padded to 208, the last
16 columns use eight rows per block, one row per warp. TMA reads the
product in four-row groups, the pair in eight-row groups. Output still
goes directly to the pair. At 195 this cuts 392 tiles to 319, four waves
to three on 114 SMs. No change in precision or settings.

Warm servers, 21 passes including LM, ABBA against 5e1ac52a. Whole folds
on 1BRS A:D, 195 tokens, Fast 600M, 14 jobs per side, 301.15 → 293.75 ms.
5CAJ with deep MSA, 261 tokens, ef2.1, six jobs per side, 1051.80 → 1053.35 ms
on the unchanged path. The earlier trial including 261 cut no kernel time
there (CUPTI 114.02 → 114.62 ms across 1174 calls). Kept the shorter range.

Fast CUPTI, 195 tokens, 1008 calls, 62.03 → 54.40 ms, 61.5 → 54.0 us/call.
Streaming estimate 30.6 us (read and write 195² pair rows plus read 195×208
product rows, 512 bytes each at 1.949 TB/s), 1.76×. Hot weights cost ~7.1 us
at 8.84 TB/s. Gate and projection take at least 10.25 us on the tensor cores.

1BRS A:D + GOL, 201 tokens, ef2.1 seeds 0–7. Eight byte-identical PDBs,
mean bond RMS 0.02411 Å, max 0.03495 Å, mean pLDDT 94.58. Median over
the seven warm folds 548.1 → 531.3 ms.
6MRR + GOL with SEP at residue 3 (83 tokens, outside this dispatch) also
matched the prior eight seeds, mean bond RMS 0.02050 Å. Additional Fast
600M checks on 5CAJ prefixes without MSA, first warm PDB identical at
193, 194, 196, 199, 200, 202, 205, 207 and 208 tokens.

### H100A, 2026-12-12, direct TMA right edge for the fused triangle output

The padded product is read as [row, channel, 16] for the last 16 columns.
A 32-byte TMA swizzle spreads eight channel reads over the shared-memory banks.
At 193–207 this improves the standalone gate. At 257–268 it lets the fused
gate and transition load and store directly, removing packTailK and
unpackPairTailK. At 261, 524 body blocks plus 33 edge blocks fit five waves
on 114 SMs. At 268 there are 570 blocks, the last size that fits.

First trial of the fused layout also at 195 broke even, Fast 600M 294.2 →
293.65 ms and ef2.1 1BRS with GOL 531.3 → 530.8 ms. Kept the existing
transition choice for that length. At 261 the trial took 1058.3 → 1052.3 ms
and the 267-token GOL test 1079.3 → 1069.6 ms. Both eight-seed sets matched.

Final build versus 7a2d5d93, ABBA, 21 passes including LM, median after a
warmup per server. Aligned 5CAJ, ef2.1, six jobs per binary, 1058.2 → 1054.15 ms,
1.76× main. Fast 600M on 1BRS A:D, 14 jobs each, 295.35 → 294.10 ms.

CUPTI at 261. Previously 279.57 ms for triOutTrans90K plus 7.94 and
3.10 ms packing and unpacking, now 285.89 ms for 1174 fused calls alone.
243.5 us/call, 2.57× the useful 94.6 us tensor bound. At 557 tiles the
L2 estimate for weights is 62 us and HBM traffic about 54 us. At 195,
triOutG90K 54.40 → 52.70 ms across 1008 calls, now 52.3 us, 1.71× the
30.6 us streaming estimate.

Final GOL comparisons, ef2.1 seeds 0–7. Eight identical PDBs per target.
Aligned 5CAJ, 267 tokens, mean bond RMS 0.02169 Å and pLDDT 93.195,
1077.8 → 1067.3 ms over the seven warm jobs. 1BRS A:D, 201 tokens,
mean bond RMS 0.02411 Å and pLDDT 94.58, 530.0 → 526.6 ms.

### H100A, 2026-12-12, trials left out of the kernels

Moving the x16 transition input scale into the norm weights saved
only 1 ms on aligned 5CAJ, 1055.8 → 1054.8 over six warm ef2.1
folds per build in ABBA order. CUPTI triOutTrans90K 286.35 →
284.71 ms for 1174 calls, 242.5 us per call, 2.56× the 94.6 us
useful tensor bound. Both 5CAJ and 1BRS with GOL produced eight
identical PDBs per target.

Extended the direct 8×16 output edge to the standalone and fused
gates at longer lengths. Two warm folds per build at each length,
aligned 5CAJ repeated twice and three times. 522 tokens 3419.8 →
3410.4 ms and 783 tokens 7369.0 → 7365.5 ms. First warm PDB identical
at each length. These savings were smaller than the variation between
control runs. Kept the prior length cutoffs.

### H100A, 2026-12-12, ef2.1 at 783 tokens

21608551, three copies of 5CAJ with the deep alignment, 21 passes.
CUPTI measured 6,922 ms of GPU kernels across a 7,019 ms trunk span.
Same H100 PCIe bounds as at 261. One pass over live pairs and 783 × 800
planes for the triangle inputs and outputs, full 800 × 800 for the contraction.
Tensor time uses unpadded useful work except for that contraction.
Weights from L2 add about 533 us for the 4,790 fused tiles at 8.84 TB/s,
below their tensor floor. Launch floor 2.07 us.

| Kernel | Calls | Total ms | us/call | Tensor us | HBM us | Ratio to floor |
|---|---:|---:|---:|---:|---:|---:|
| triOutTrans90K | 1174 | 2374.39 | 2022.5 | 850.8 | 486.7 | 2.38× |
| triIn90W8K | 2348 | 1461.59 | 622.5 | 228.5 | 325.6 | 1.91× |
| FP8 contraction | 2348 | 1269.96 | 540.9 | 186.4 | 336.3 | 1.61× |
| triOutG90K | 1174 | 921.10 | 784.6 | 165.3 | 486.7 | 1.61× |

Isolated contraction tests at the current strides, reducing the logical
output from 800 to 784, took 417.7 → 411.6 us. At 544 → 528 this cost
188.5 → 217.3 us with the first cuBLASLt choice. No blanket reduction.

### H100A, 2026-12-12, release the triangle input before LayerNorm

Each consumer warp reads its pair tile into registers with ldmatrix.
Move the proxy fence, warp sync and aEmpty arrival immediately after the
last read. The producer can start loading the next tile while the current
one runs LayerNorm. No change to arithmetic or tensor layouts.

Isolated body kernel in us, outgoing and incoming, against 21608551.
Every byte matched at all seven lengths. For 195 and 261 the whole
model uses the separate 8×16 edge specialization.

| Length | Outgoing | Incoming |
|---:|---:|---:|
| 195 | 49.38 → 49.35 | 49.25 → 49.57 |
| 261 | 76.92 → 76.08 | 77.84 → 76.28 |
| 300 | 91.70 → 90.59 | 94.19 → 91.90 |
| 390 | 153.36 → 152.49 | 154.10 → 152.72 |
| 450 | 201.62 → 200.02 | 202.25 → 200.54 |
| 522 | 264.20 → 262.97 | 274.63 → 272.24 |
| 783 | 653.30 → 649.32 | 658.53 → 655.12 |

Aligned 5CAJ, ef2.1, 21 passes including LM, ABBA, eight warm folds
per binary, 1059.40 → 1054.65 ms. CUPTI triIn90W8K 185.20 → 182.76 ms
across 2348 calls, 78.9 → 77.8 us, 2.13× the 36.6 us HBM estimate
(25.4 us tensor). With GOL at 267 tokens, 1070.8 → 1069.6 ms over seven
warm folds. All eight selected structures matched, bond RMS 0.02169 Å,
mean pLDDT 93.195. A separate trial scaling the LayerNorm offset on
load lost time at 783 and was dropped.

Tested H100 210bb14a separately over 21608551. Coalesced OPM permutation
alone took 1056.55 → 1056.25 ms for ef2.1, eight warm folds per build.
CUPTI 11.79 → 11.61 ms for 160 calls. The 80 permutations of
261² × 32² halves read and written take 11.45 ms at peak HBM bandwidth
(1.01×). The complete variant with its edge kernels took 1059.0 ms.
The fused gate and transition took 285.34 → 292.03 ms for 1174 calls,
248.7 us per call, 2.63× the 94.6 us bound. Fast 600M, 1BRS A:D,
195 tokens, 12 warm runs per build, 294.0 → 296.8 ms. Selected outputs
matched. Kept the prior kernels on this branch.

Chai-1 shares triIn90W8K. With 11 passes and second-order diffusion,
excluding ESM-2, eight warm folds per arm on aligned 5CAJ, the whole
fold was level (1858.9 → 1860.3 ms). CUPTI 103.93 → 103.00 ms for
1184 calls, 87.0 us per call, 2.31× the 37.6 us HBM estimate at
288 padded columns. With GOL at 267 tokens, 1897.4 → 1898.9 ms.
All eight selected PDBs identical, mean bond RMS 0.03195 Å, pLDDT 94.46.

Also tested arranging the transition norm's scale and bias in lane
order in shared memory. ef2.1, aligned 5CAJ, 1057.8 → 1057.15 ms,
eight warm jobs each. CUPTI triOutTrans90K 287.08 → 287.31 ms,
244.7 us per call, 2.59× the tensor bound. Dropped this variant.

### H100A, 2026-12-12, matrix stores in the 256-channel pair output

The projection and gate produce a 16 × 32 fragment per warp. Store it
with two stmatrix.x4 instructions in place of eight scalar stores.
For the fused transition's final residual, use 16 ldmatrix.x4 and
stmatrix.x4 pairs in place of 64 scalar load/store pairs. Both preserve
the BF16 rounding and swizzle. The transition still waits for both
warpgroups before reusing the weight buffer.

ESMFold2.1, 21 passes including LM, aligned 5CAJ, 261 tokens, one sample.
Against 6356b417 (10 warm folds each), median 1055.7 ms, final residual
alone 1052.0 ms, gate stores alone 1050.4 ms. A separate ABBA with both
changes (8 warm folds each) gave 1051.3 → 1048.75 ms. With GOL, 1069.0
→ 1067.1 ms, all eight seed PDBs byte-identical including the warmup.
Mean GOL bond error 0.02169 Å and mean pLDDT 93.195 on both sides.

CUPTI, 1174 calls each, 114 SMs. Bounds in us per call, 2.07 us launch.

| Kernel | Before | After | Tensor | HBM | L2 | After / bound |
|---|---:|---:|---:|---:|---:|---:|
| triOutTrans90K | 245.0 | 241.4 | 94.6 | 54.5 | 62 | 2.55× |
| triOutG90K | 99.2 | 99.1 | 18.4 | 54.5 | 14.6 | 1.82× |

HBM counts one product read and a pair read and write. The fused
kernel saves most of the time in this run.

At 522 (two copies of the chain and alignment), medians of three warm
folds were 3417.0 → 3400.7 ms, with identical first timed PDBs.
On Chai-1, which uses the standalone gate, eight warm folds at 261
took 1863.5 → 1863.3 ms excluding ESM-2. CUPTI measured 134.32 →
134.38 ms across 1184 standalone calls (113.5 us, 2.04× a 55.6 us
HBM floor). All five samples matched at 261 and for each of eight
GOL seeds. Mean bond error 0.03195 Å, mean pLDDT 94.46 on both sides.

ESMFold2-Fast 600M, 1BRS A:D at 195 tokens, 21 passes including LM,
14 warm folds each, 295.15 → 294.30 ms. The first timed PDB matched
in both halves of the ABBA run.

### H100A, 2026-12-13, project the MSA outer product directly

On Hopper with a BF16 pair, 32 hidden channels and 256 outputs, read
the half outer product in its native [i,c,j,e] layout. A block handles
two i positions and 64 j positions. TMA takes 32 adjacent halves per j
at each of 32 c steps. Two consumer warpgroups share the same 32 × 256
weight tile. The producer's second warp loads the two pair residuals.
Project in FP32, round to half as before, add the bias and divide by the
clamped count, then store the updated BF16 pair. No permuted tensor or
separate projected update. The FP8 outer product itself is unchanged.

At T=261, the 223-row chunk saves 119.20 MB of permutation scratch
and 29.80 MB of projected output. These are allocation requests, not
a measured reduction in peak GPU usage. Across 80 outer products in
the profiled trunk the eliminated writes and reads total 27.9 GB.

Isolated CUDA events in us with random nonzero initial residuals.
The reference is opmPermuteEf2HH, cuBLAS FP16 GEMM with FP32 accumulation
and opmAddClampedBf16HV. Zero BF16 differences over all ten shapes
including the final partial chunks. No spills. SOL counts 1024 × 256
MACs per position at 371.6 T MAC/s, 3072 bytes of HBM per position
at 1.949 TB/s (outer product read and pair read/write), and 512 KiB
of weights per block from L2 at 8.89 TB/s. Launch floor 2.07 us.

| Tokens | Rows | Reference | Fused | Tensor | HBM | L2 | Fused / bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 195 | 187.28 | 86.85 | 26.82 | 59.93 | 23.11 | 1.45× |
| 261 | 223 | 282.38 | 123.57 | 41.06 | 91.74 | 33.02 | 1.35× |
| 261 | 38 | 45.64 | 19.56 | 7.00 | 15.63 | 5.60 | 1.25× |
| 522 | 111 | 281.76 | 123.70 | 40.87 | 91.33 | 29.72 | 1.35× |
| 783 | 74 | 281.97 | 124.28 | 40.87 | 91.33 | 28.36 | 1.36× |

ESMFold2.1 vs 1c276578, 21 passes including the language model and
one sample. On 5CAJ with the deep alignment, ABBA, ten warm folds per
build, median 1027.30 → 1015.65 ms. In CUPTI's trunk span 160 fused
calls took 13.39 ms, or 167.4 us per two-chunk update against 107.4 us
for a single HBM pass (1.56×). The separate permutation and residual
alone took 11.74 + 4.78 ms before, plus the old projection GEMMs.
At 267 with GOL, 1054.0 → 1044.1 ms across seven warm folds and all
eight seeds including the warmup gave identical PDBs. Mean bond error
0.02169 Å and mean pLDDT 93.195 on both sides.

Two and three copies of 5CAJ and its alignment, median of three warm
folds per binary, 522 tokens 3360.8 → 3329.3 ms and 783 tokens
7311.9 → 7221.9 ms. On 1BRS A:D with one alignment row, four warm
folds each, 195 tokens 516.75 → 516.40 ms and 390 tokens 1702.55 →
1701.85 ms. The first timed PDB matched at each length. The AF3,
EF2 and AF2 gates passed without a baseline change.

### H100A, 2026-12-13 — two isolated trials from H100 bcb4ec6a

Neither change retained. All figures below are whole ef2.1 folds on
aligned 5CAJ with 21 passes including the language model. Compared each
trial independently with a443e133. Ten warm runs per arm at 261 (ABBA)
and three at 522 and 783 (repeated chain and alignment).

| Trial | 261 ms | 522 ms | 783 ms |
| --- | ---: | ---: | ---: |
| Four FP8 output slots and wait_read2 in triIn90W8K only | 1039.90 → 1041.45 | 3353.8 → 3345.7 | 7227.1 → 7219.6 |
| FAST_ACCUM only on batched triangle products, no algorithm search | 1040.55 → 1037.90 | 3312.0 → 3298.9 | 7220.2 → 7264.6 |

In the first trial triIn90W8K took 182.60 → 184.57 ms for 2348 calls
at 261, or 77.8 → 78.6 us (2.12 → 2.15× the 36.6 us streaming floor).
The eight GOL seeds all matched exactly, mean bond RMS 0.02169 Å.

In the second trial, the plain 261-residue prediction went from 1.757
to 1.754 Å CA RMSD on 255 matched residues, pLDDT 92.02 both ways.
Yet on 5CAJ plus GOL seed 3 jumped from 0.0279 to 0.1015 Å bond RMS.
Over eight seeds the mean rose from 0.02169 to 0.02969 Å with pLDDT
93.195 → 93.206. Boltz-2 with ATP also rose from 0.04511 to 0.04734 Å.
This test isolates the batched product and does not measure the full
set of changes on the other H100.

### H100A, 2026-12-13 — 64-column projection with direct right-edge loads

In `triOutTrans90K` on the H100 PCIe, the direct 8 × 16 edge path now
processes 64 channels of the triangle output at once. Four products
per projection replace eight. The existing 80 KiB of weight storage
holds two 32 KiB FP16 projection tiles and one 16 KiB FP8 gate tile.
The second gate reuses the last 16 KiB of the product buffer once both
consumers have moved that product to registers. The transition still
uses the first 48 KiB. No new scratch or extra shared memory. Two
weight stages cycle twice in each tile. The producer loop stays rolled
to avoid spills, with register fences before the first WGMMA.

Use this path when the right edge is at most 16 columns wide and
direct access costs no more waves than packing the tail on 114 SMs.
This covers 390, 522 and 783 as well as 261. At 522 and 783 cuBLASLt
still uses the existing 544 and 800 padded strides. The input pair,
weight conversion, matmul reduction order and BF16 rounding stay the same.

Testing the wider projection on the packed path first showed why the
layout matters. The 261 edge case improved by 4.55 ms but at 522 the
packed version took 3335.8 vs 3328.1 ms, and the compiler spilled
registers. Left the 32-channel projection for packed and ordinary tiles.
An earlier attempt to issue two projections before storing the first
serialized the WGMMA instructions (204 → 252 us at 261). A dedicated
warp for bulk stores also spilled registers (203 → 212 us).

Isolated direct-edge comparison of 32 vs 64 columns, identical BF16
outputs in all seven cases after repeated updates. No spill loads or
stores. Times and bounds per call in microseconds. Useful tensor work
per pair is 65,536 FP16 and 851,968 FP8 MACs at 371.6 and 703.3 T MAC/s.
HBM counts two 512-byte reads and one write at 1.949 and 1.986 TB/s.
Weights stream from L2 at 78 GB/s per SM, 960 KiB per tile. Launch
2.07 us. The larger of those floors is the tensor estimate.

| Tokens | 32 columns | 64 columns | Tensor | HBM | L2 | 64 columns / floor |
|---|---:|---:|---:|---:|---:|---:|
| 257 | 202.92 | 198.44 | 91.7 | 51.7 | 60.7 | 2.16× |
| 261 | 204.10 | 199.85 | 94.5 | 53.4 | 61.6 | 2.11× |
| 267 | 206.18 | 201.28 | 98.9 | 55.8 | 63.0 | 2.04× |
| 268 | 206.42 | 201.68 | 99.7 | 56.3 | 63.0 | 2.02× |
| 390 | 428.14 | 418.93 | 211.1 | 119.1 | 134.8 | 1.98× |
| 522 | 749.49 | 720.23 | 378.1 | 213.4 | 238.1 | 1.90× |
| 783 | 1715.87 | 1667.58 | 850.8 | 480.2 | 530.9 | 1.96× |

CUPTI, 1,174 trunk calls on ef2.1, 21 passes. The packed baseline at
522 and 783 includes two extra launches per call. At 261 both paths
already read the edge directly.

| Tokens | Old fused ms | Old pack + unpack ms | New fused ms | New us/call | New / tensor floor |
|---|---:|---:|---:|---:|---:|
| 261 | 283.29 | 0 | 277.70 | 236.5 | 2.50× |
| 522 | 1007.40 | 23.39 | 1025.68 | 873.7 | 2.31× |
| 783 | 2292.04 | 37.45 | 2286.83 | 1947.9 | 2.29× |

Warm whole folds including LM on ef2.1, 5CAJ with 7,907 aligned rows
repeated for the longer lengths, ABBA vs 8ddfc9f3. Ten timed runs per
build at 261 and four at each longer length. The earlier trial used
the same direct path but also widened the projection on unrelated
layouts. Its comparison is included to show variation between runs.

| Tokens | Earlier comparison, ms | Final comparison, ms | Final vs main c55cb2a7 |
|---|---:|---:|---:|
| 261 | 1034.80 → 1031.45 | 1039.20 → 1032.15 | 1.80× |
| 522 | 3300.00 → 3291.25 | 3322.35 → 3295.95 | 1.86× |
| 783 | 7203.85 → 7150.90 | 7202.20 → 7150.90 | 1.88× |

Geometric mean 1.85× vs the earlier main timings. Compare within each
column for this change. All warmup and timed PDBs matched byte for byte
in the final comparison. Adding GOL gave eight identical predictions,
mean bond RMS 0.02169 Å and mean pLDDT 93.195, warm median 1051.9 →
1046.8 ms. Sequence-only 1BRS A:D at 195 (unchanged path) and 390
(two copies) took 521.0 → 518.4 and 1714.2 → 1697.0 ms respectively,
three warm folds each, identical first timed structures. All three
gates passed without changing baselines.

### H100A, 2026-12-13 — three weight slots for the outgoing triangle

For E4M3 gates with FP16 projection, each 32-channel weight block
takes 24 KiB. Replace one of two 16 KiB output stages with a third
weight slot. Total shared memory grows 8 KiB to 220 KiB + 256 bytes.
Keep the original double output staging for separate residuals, the
short edge kernel and other GPU sizes. The three-slot loop uses a
running block counter across tiles because eight blocks per tile
rotate the slots. Applies on 114 SMs from 256 tokens.

Isolated triOutG90K on BF16 tiles, 48 updates per side, identical final
output bytes. Times in us. The 2.07 us launch is below all three floors.
The tensor floor uses 256² MACs per pair at each of 371.6 and 703.3 T
MAC/s. The streaming estimate counts the live pair read and write and
the product read with padded columns at 1.949/1.986 TB/s. L2 weight
traffic is 192 KiB per tile at 114 × 78 GB/s.

| Tokens | Old | Three slots | Tensor | HBM | L2 | New / floor |
|---|---:|---:|---:|---:|---:|---:|
| 261 | 90.95 | 84.89 | 18.4 | 54.1 | 14.5 | 1.57× |
| 390 | 176.25 | 163.90 | 41.0 | 120.2 | 30.2 | 1.36× |
| 522 | 315.10 | 286.75 | 73.5 | 216.4 | 51.9 | 1.32× |
| 783 | 700.88 | 634.68 | 165.3 | 483.7 | 112.7 | 1.31× |

Removing the separate-residual branch alone gave 89.93 → 88.60 us
at 261 and 688.31 → 688.78 at 783. Holding the full residual tile in
registers until the addition spilled 432 bytes of loads per thread
and took 118.13 us at 261. Dropped that version.

Also prototyped fusing the outgoing gate with the next triangle input.
On contiguous synthetic tiles the pair matched exactly, and the plane
bytes matched except for signs of zeros. At 261/522/783 the two
kernels together took 166/553/1183 us and fusion took 158/515/1154 us.
The three-slot change alone saved more at 783 without changing the
contraction layout or writing the pair transposed.

ESMFold2.1, 21 passes including LM, 5CAJ with deep alignment repeated
for longer inputs. Warm ABBA medians against 1f9bf0d8, ten timings per
build at 261 and four at each longer length. All warmup and timed
PDBs matched byte for byte. Eight GOL seeds also matched with mean
ligand bond RMS 0.02169 Å and mean pLDDT 93.195.

| Tokens | Old ms | New ms | Change ms | vs main c55cb2a7 |
|---|---:|---:|---:|---:|
| 261 | 1018.25 | 1015.85 | −2.40 | 1.83× |
| 522 | 3291.35 | 3287.35 | −4.00 | 1.86× |
| 783 | 7155.45 | 7129.05 | −26.40 | 1.89× |

The effect is small compared with variation across runs. At 522 the
first two timings per build favored the old code by 8.65 ms. At 783 the
two old runs at the end were both slower than those at the start.

CUPTI measured 1174 calls. At 261/522/783 the original times were
114.90/420.27/919.16 ms, now 113.02/405.01/882.19 ms. Per call that
is 96.3/345.0/751.4 us, 1.78/1.59/1.55× the streaming estimates.
Chai-1 was nearly flat at 261 (1810.1 → 1809.3 ms excluding ESM-2,
six timed folds each, same five samples). AF3, EF2 and AF2 gates
passed with the same baselines.

Separate diagnostic at the other H100's full bcb4ec6a with its timed
algorithm choice. FAST_ACCUM off/on, 12 GOL seeds, mean bond RMS
0.02221/0.02241 Å, seed 3 at 0.0279/0.0284 Å. The earlier outlier from
the isolated batched change did not recur. No accumulation change here.

### H100 PCIe, two rows per warp in the fused pair transition, 2026-12-13

On the direct 8 × 16 edge path, assign each half warp a row and put
channels c and c+128 together. This keeps the original addition order
for mean and variance while reducing shuffle instructions for 16 rows
from 160 to 64 per warp. Eight lanes per row lost at three lengths.
Splitting the weight producer and merging two widening tiles into
a single wider MMA also failed to improve on this version.

Isolated triOutTrans90K timings in us. Same SOL model as the direct
edge change, with a 2.07 us launch floor. All output bytes matched.

| Tokens | 4aeb3528 | New | Tensor | HBM | L2 | New / bound |
|---|---:|---:|---:|---:|---:|---:|
| 261 | 195.66 | 194.85 | 94.5 | 53.4 | 61.6 | 2.06× |
| 522 | 754.90 | 742.90 | 378.1 | 213.4 | 238.1 | 1.96× |
| 783 | 1691.06 | 1682.94 | 850.8 | 480.2 | 530.9 | 1.98× |

CUPTI at 261 measured 274.02 → 271.39 ms over 1174 trunk calls.
ESMFold2.1, 21 passes including LM, aligned 5CAJ repeated to length.
Warm ABBA medians in ms, ten timings per build at 261 and four at each
longer length. The 783 result is a tie within timing variation.

| Tokens | 4aeb3528 | New | vs main c55cb2a7 |
|---|---:|---:|---:|
| 261 | 1012.80 | 1010.25 | 1.84× |
| 522 | 3302.65 | 3292.40 | 1.86× |
| 783 | 7140.45 | 7140.40 | 1.89× |

Every warmup and timed PDB matched byte for byte. All eight GOL seeds
also matched, mean ligand bond RMS 0.02169 Å and mean pLDDT 93.195.

### H100 PCIe, E4M3 output projection, 2026-12-13

Adapted H100's 38d461b9 to the direct edge layout and two-row
LayerNorm. ESMFold2's 114-SM Hopper path at 256 tokens or more uses E4M3 for the output
projection alongside the gate. AF3 keeps its previous default.
The fused kernel now holds both 32 KiB weight stages in sW. It can
compute 64 columns at a time even without borrowing product storage.
The stand-alone output kernel folds the power-of-two scale into the
sigmoid. The GOL and ATP checks below include both effects.

5CAJ with deep alignment repeated to length, ESMFold2.1, 21 passes
including LM. Before the short-input guard, ABBA, ten warm timings per build at 261 and four at
each longer length. All times in milliseconds.

| Tokens | 8d1d7215 | New | Saved | vs main c55cb2a7 |
|---|---:|---:|---:|---:|
| 261 | 1023.85 | 1002.40 | 21.45 | 1.85× |
| 522 | 3304.55 | 3227.30 | 77.25 | 1.90× |
| 783 | 7129.70 | 6959.70 | 170.00 | 1.94× |

CUPTI times in us per trunk call, 1174 calls each. At 261, before
the change, triOutG90K took 96.8 us and triOutTrans90K took 234.6.
Tensor floor counts 131072 FP8 MACs per pair for the gate and output
projection plus 786432 for the fused transition at 703.3 T MAC/s.
HBM counts two 512-byte reads and one write. L2 counts the reads
plus 128 or 896 KiB of weights per tile at 78 GB/s per SM. Launch
floor 2.07 us.

| Tokens | Kernel | Time | Tensor | HBM | L2 | Time / bound |
|---|---|---:|---:|---:|---:|---:|
| 261 | triOutG90K | 90.8 | 12.7 | 53.4 | 17.5 | 1.70× |
| 261 | triOutTrans90K | 225.4 | 88.9 | 53.4 | 65.3 | 2.54× |
| 522 | triOutG90K | 334.0 | 50.8 | 213.4 | 66.0 | 1.57× |
| 522 | triOutTrans90K | 830.7 | 355.5 | 213.4 | 253.6 | 2.34× |
| 783 | triOutG90K | 737.3 | 114.3 | 480.2 | 145.7 | 1.54× |
| 783 | triOutTrans90K | 1846.7 | 799.8 | 480.2 | 566.1 | 2.31× |

Accuracy on 5CAJ with eight seeds per input, same protocol as timing.
Varying alignment depth tests additional trunk outputs. Ligand bond
RMS and backbone CA RMSD are in Å. Values are old → new.

| Ligand | Alignment rows supplied | Mean bond RMS | Worst bond RMS | Mean CA RMSD | Mean pLDDT |
|---|---:|---:|---:|---:|---:|
| GOL | 7907 | 0.02169 → 0.02056 | 0.02793 → 0.02987 | 1.7829 → 1.7956 | 93.195 → 93.243 |
| ATP | 7907 | 0.04690 → 0.04398 | 0.07362 → 0.04811 | 1.8804 → 1.8895 | 92.519 → 92.591 |
| ATP | 1500 | 0.04378 → 0.04407 | 0.04823 → 0.05513 | 1.8946 → 1.9035 | 92.533 → 92.541 |
| ATP | 3000 | 0.04487 → 0.04552 | 0.05281 → 0.05014 | 1.8893 → 1.8754 | 92.534 → 92.541 |
| ATP | 5000 | 0.04647 → 0.04513 | 0.05420 → 0.04844 | 1.9083 → 1.8636 | 92.530 → 92.550 |

The largest mean increase is 0.00065 Å at 3000 rows. The worst seed
at 1500 rows increased 0.00690 Å. These checks cover one protein and
two ligands. They do not establish the effect on other targets.

Short-input control on 6MRR SEP@3 with GOL, 83 tokens. Enabling
the new projection at this length increased mean bond RMS over eight
seeds from 0.02050 to 0.02215 Å. Over 24 seeds it rose from 0.01890
to 0.02074 Å, max 0.02707 → 0.02918. Mean pLDDT 82.587 → 82.695
and CA RMSD 1.6903 → 1.6909 Å missed that change. Restricted the new
default to L >= 256. All 24 short PDBs then matched the original
build byte for byte. The full-depth 5CAJ ATP and GOL PDBs matched
the trial for every seed after adding the guard.

Final guard build, three additional timed folds per length, median
995.9 / 3200.6 / 6951.0 ms including LM. All warmup and timed
structures matched the trial. Use the paired timings above to
estimate the change, since separate runs vary.

### H100 PCIe, four FP8 weight slots in triOutG90K, 2026-12-13

H100's a02e6add uses three 16 KiB weight slots and two 16 KiB
output stages. Trading the second output stage for a fourth weight
slot keeps the same shared memory footprint. This changes only the
FP8 gate and projection together on 114 SMs at 256 tokens or more
with an in-place residual. The mixed-precision path still has three
24 KiB slots and one output stage.

Isolated kernel timings, us, 11 groups of eight launches. Same
FP8, HBM and L2 estimates as the projection change. Launch 2.07 us.

| Tokens | Two | Three | Four | Tensor | HBM | L2 | Four / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| 261 | 86.18 | 77.59 | 76.34 | 12.7 | 53.4 | 17.5 | 1.43× |
| 522 | 293.32 | 267.33 | 260.96 | 50.8 | 213.4 | 66.0 | 1.22× |
| 783 | 652.79 | 591.39 | 575.56 | 114.3 | 480.2 | 145.7 | 1.20× |

ESMFold2.1, 21 passes including LM, aligned 5CAJ repeated to length.
Independent ABBA comparisons to d39ef089, ten warm timings per build
at 261 and four at each longer length. The two-slot baseline varied
between comparisons. Compare differences within each pair, in ms.

| Tokens | Two → three | Saved | Two → four | Saved |
|---|---:|---:|---:|---:|
| 261 | 987.40 → 983.85 | 3.55 | 1005.55 → 1002.15 | 3.40 |
| 522 | 3211.30 → 3195.50 | 15.80 | 3235.70 → 3220.05 | 15.65 |
| 783 | 6966.60 → 6940.15 | 26.45 | 6969.75 → 6934.95 | 34.80 |

CUPTI over 1174 calls at 261 measured 104.74 → 99.77 ms with three
and 106.49 → 101.46 with four. The shorter folds show no clear
preference. Chose four for the larger savings at 783 and the
isolated results. Every warmup and timed PDB matched the two-slot
reference. Eight GOL seeds also matched with mean bond RMS 0.02056 Å
and pLDDT 93.243.

The separate four-slot build without the AF3 edge trial gave
1006.00, 3223.25 and 6931.90 ms on two further warm runs per
length. Warmups and timed outputs matched the four-slot trial.
AF3, EF2 and AF2 gates passed against unchanged baselines.

### H100 PCIe, overlap the triangle input gate with the second projection, 2026-12-13

Split the m64n256k32 WGMMA chain in triIn90W8K into two independent
m64n128k32 groups. Both read the same 64 KiB weight slot with the same
K stride. After wait_group 1 the first half can apply the sigmoid and
store the plane while the second group finishes. Release the weight
slot only after wait_group 0. No extra shared memory, no spills.
Neither the FP8 format nor the accumulation order changes.

Isolated 13 groups of 10 launches, median us per call, nonuniform
BF16 pair, both orientations. Output bytes matched at every length.
Tensor floor uses 256 × 1024 FP8 MACs per valid pair at 703.3 T MAC/s.
HBM counts 512 bytes read per valid pair and 512 written per padded
pair at 1.949 and 1.986 TB/s. L2 reads the valid inputs plus 256 KiB
weights per CTA tile at 8.892 TB/s. Launch floor 2.07 us. Ratio uses
the slower new orientation over the largest bound.

| Tokens | Direct | Transposed | Tensor | HBM | L2 | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| 195 | 41.54 → 40.87 | 41.46 → 41.04 | 14.2 | 21.1 | 11.6 | 1.94× |
| 261 | 73.82 → 74.29 | 73.32 → 74.11 | 25.4 | 37.0 | 20.3 | 2.01× |
| 267 | 74.16 → 74.81 | 76.15 → 76.04 | 26.6 | 37.8 | 20.9 | 2.01× |
| 300 | 90.50 → 88.18 | 91.41 → 88.80 | 33.5 | 47.5 | 27.3 | 1.87× |
| 390 | 151.50 → 145.97 | 150.67 → 147.00 | 56.7 | 81.2 | 49.0 | 1.81× |
| 522 | 271.73 → 255.92 | 259.34 → 249.70 | 101.6 | 147.9 | 84.9 | 1.73× |
| 783 | 611.42 → 573.30 | 631.11 → 588.20 | 228.5 | 326.1 | 185.5 | 1.80× |

The short edge trial cost time. At 261, EF2.1 with the deep 5CAJ
alignment and 21 passes including LM went from 1004.65 to 1011.50 ms
over ten timings per arm in ABBA order. CUPTI measured 181.38 →
184.78 ms across 2348 calls. With GOL all eight seeds matched,
mean bond RMS 0.02056 Å and pLDDT 93.243. Keep the existing edge
kernel and restrict the split to unmasked FP8 inputs on 114 SMs
at 300 tokens or more.

Other trials left out. A single 128-channel TMA store in place of
two 64-channel stores cost 7–22% in a separate probe. Removing the
stagger between consumers also lost. Carrying the second MMA across
loop iterations hit a CUDA 12.8 ptxas crash in the standalone test.
In triOutTrans90K, three first-phase weight slots, early release of
the weight buffer, storing in place and unrolling two steps all
failed to improve the kernel. Retaining the residual in registers
spilled and cost 22% at 261 (187.19 → 228.99 us).

At longer lengths the same split kernel was faster over full
ESMFold2.1 folds. Aligned 5CAJ repeated to length, 21 passes
including LM, four timings per arm in ABBA order. At 522,
3217.70 → 3202.75 ms, at 783, 6919.05 → 6885.90 ms. All warmup
and timed PDBs matched the unmodified build.

Two more warm folds per length with the short guard in place gave
1005.40, 3194.25 and 6904.60 ms at 261, 522 and 783. All warmup
and timed files matched bfdf0392. At 528 tokens (two copies plus
GOL), all eight seeds matched. Mean ligand bond RMS stayed 0.02285 Å,
worst 0.05240 Å and mean pLDDT 90.34. The shared Chai-1 path also
matched across every sample, 5218.95 → 5211.30 and 11324.30 →
11305.30 ms at 522 and 783, two warm folds per build excluding ESM2.
AF3, EF2 and AF2 gates passed with unchanged baselines.

### H100 PCIe, ESMFold2.1 MSA fusion trials, 2026-12-13

Tested H100's a090fc0a on 5CAJ with 7,907 alignment rows, 1,024
sampled by the model. Warm ABBA medians include the language model
and all 21 passes. Ten timings per build at 261 tokens, four each
at 522 and 783 (two and three copies with their alignments).

The initial port included FP8 pair weighted averaging and a fused
outer product input that changed normalization order and skipped
rounding the projection to half. The short 6MRR SEP@3 + GOL case
gave identical structures over eight seeds, mean GOL bond RMS
0.02050 Å. The deep alignment exposed a different result.

| 5CAJ variant | GOL mean / worst Å, 12 seeds | ATP mean / worst Å, 8 seeds |
|---|---:|---:|
| Control | 0.02178 / 0.02987 | 0.04398 / 0.04811 |
| Full port | 0.02731 / 0.05775 | 0.04552 / 0.05456 |
| Fused input alone | 0.02344 / 0.02837 | 0.04518 / 0.05423 |
| Pair averaging alone | 0.02196 / 0.02755 | 0.04422 / 0.04893 |

All three trials also used the larger direct projection chunks.
The full port raised mean GOL pLDDT from 93.19 to 93.20 and Cα RMSD
from 1.7920 to 1.7999 Å. Those metrics missed the bond outlier.
The individual stages did not reproduce it in the same seeds.

CUPTI at 261 tokens, microseconds per call. SOL uses 371.6 / 703.3
TMAC/s half / FP8, 1.949 / 1.986 TB/s HBM read / write, 114 × 78
GB/s L2 reads, 2.07 µs launch. Each ratio uses the largest floor.
The L2 estimate includes resident weights per block, eightfold
sector traffic for strided head reads and repeated attention tiles.

| Trial kernel | Calls | Measured | Tensor | HBM | L2 | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| opmIn90Ef2K | 80 | 102.88 | 5.89 | 44.27 | 8.26 | 2.32× |
| msaWeights8Ef2K | 60 | 8.33 | 0.00 | 1.42 | 1.96 | 4.03× |
| msaVg8Ef2K | 60 | 248.00 | 23.57 | 71.34 | 8.55 | 3.48× |
| pwa90Ef2ResV_K | 60 | 124.33 | 12.70 | 54.45 | 20.83 | 2.28× |
| msaOut8Ef2K | 60 | 105.17 | 6.23 | 87.11 | 11.96 | 1.21× |

For the second trial, retain the input fusion and restore the
original arithmetic. Each lane handles four channels and the four
from lane +16, implementing the first XOR reduction locally. Compute
each group of four squared deviations with its own FP32 accumulator.
Round each projection result to half before the masked FP8 split.
Two independent warpgroups share 16 KiB of packed half weights.
This removes the global round trips through the normalized MSA and
projection buffers, about 16.4 GB per 261-token fold (80 calls).
Enable the new kernel on 114 SMs only. Leave pair averaging unchanged.

Direct projection already skips the permuted copy and projected
update. Count just the live half outer product against the same
256 MiB budget. At 261 tokens the tile grows from 223 to 261 rows,
so the projection takes 80 launches instead of 160. Its scratch
grows by 20.3 MB for this shape.

Compared the packed FP8 planes with layerNormVK, cuBLAS FP16 GEMM
and opmSplitE4TK on random inputs with masks. Zero differences in
18,506,752 bytes across 32, 48, 64, 80, 112 and 256 sequences at 37
tokens plus 1,024 sequences at 261 tokens.

| Revised kernel | Calls | Measured µs | Tensor | HBM | L2 | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| opmIn90Ef2K | 80 | 79.63 | 5.89 | 44.27 | 8.26 | 1.80× |
| opm90::project | 80 | 158.13 | 48.06 | 107.37 | 58.23 | 1.47× |

The direct projection L2 estimate here includes the half outer
product and pair reads plus 512 KiB per block of weights. The
projection fell from 13.47 to 12.65 ms per fold. The fused input
took 6.37 ms, less than the removed normalization and split alone
(11.58 → 4.75 ms and 4.28 → 0 ms), before the separate GEMM.

| Tokens | Initial control → full port, ms | Second control → revised, ms |
|---|---:|---:|
| 261 | 1001.35 → 983.75 | 1006.65 → 995.15 |
| 522 | 3203.45 → 3152.70 | 3174.60 → 3173.10 |
| 783 | 6896.85 → 6806.15 | 6864.30 → 6839.40 |

At 522 the last control pair ran about 42 ms faster than the first
after unrelated gate runs between them. An uninterrupted BAAB repeat
with six warm timings per build gave 3197.30 → 3176.30 ms. The
783-token control also varied by about 42 ms between pairs. Treat
the individual savings as estimates. The revised kernel matched
every warmup and timed PDB at all three lengths and all 28 ligand
PDBs byte for byte. AF3, EF2 and AF2 gates passed unchanged.

### H100 PCIe, keep the deep alignment and initial pair on device, 2026-12-13

The 21 draws are independent of the trunk state. Prepare the source
rows on the CPU while the language model runs. Use the same per-pass
shuffle, chain order and donor shuffle. Each slot can draw from a
different row on each chain. Native draws use a single group. The
column mask and input projection are invariant for a fold.

The input bundle already has rows and deletions on device. Read
them indirectly in the embedding kernel and upload only the slot
indices, token groups and shared mask. At 261 tokens, depth 7,907,
one chain and 1,024 slots, sampled input transfers shrink from
21 × 12 × 261 × 1,024 = 67.35 MB to 4 × (261 + 21 × 1,024 +
261 × 1,024) = 1.16 MB. Both counts exclude the original bundle
transfer. This also removes the per-pass chain ID readback. Align
each suballocation to 256 bytes for vector loads. An early unpadded
prototype failed on an odd length.

The MSA encoder starts every pass on the same initial pair, rounded
to BF16 before the first block. Split the FP32 allocation in two.
Save those BF16 bits in the upper half, copy to the lower half for
each pass and read the encoded BF16 pair directly in recycleNorm.
This removes 20 pair initializations and the per-pass round trip
through FP32. Keep encoder scratch between passes so stream order
suffices for reuse. Every draw still runs the entire encoder.

Limit the resident path to single-device deep multi-pass runs using
the 128-channel BF16 embedding on 114-SM Hopper. The pair reuse
also requires room for the BF16 trunk with a device language-model
pair. Oracle checks, split runs and shallow alignments keep their
old paths.

Checked both draw modes against the previous CPU implementation on
interleaved columns from 1, 3 and 7 chains with non-contiguous IDs,
37, 261 and 522 tokens, 2,063 rows, three seeds and 21 passes.
All 317,399,040 sampled entries matched including 44,895,009 gaps,
deletion values and column masks.

Warm ABBA medians in ms on repeated 5CAJ chains with deep alignments,
21 passes and one sample. Sum the internal stage timers per fold,
including language model and all row preparation. Ten timings per
arm at 261 and four at each longer length. Each cell compares a
fresh control with that build. The first experiment uploaded a
duplicate alignment and reused the input projection. The second
also reused the initial pair. The final build reads the original
GPU copy and overlaps draw preparation with the language model.

| Tokens | Duplicate alignment | Plus pair reuse | Original GPU copy |
|---|---:|---:|---:|
| 261 | 993.75 → 988.45 | 992.70 → 977.90 | 996.40 → 971.15 |
| 522 | 3153.35 → 3160.50 | 3174.70 → 3138.30 | 3144.80 → 3096.70 |
| 783 | 6840.50 → 6829.00 | 6844.55 → 6789.95 | 6845.30 → 6770.60 |

For the bounds below use the 114-SM H100 PCIe measurements of
1.949 / 1.986 TB/s read / write, 8.892 TB/s aggregate L2 reads
and 2.07 µs per launch. None of the three kernels uses tensor
cores (371.6 / 703.3 TMAC/s half / E4M3). CUPTI covers the trunk
including draws 2–21. Recycle normalization uses two launches
per pass. Times and bounds in µs for 261 tokens.

| Kernel | Before | After | Streaming floor | Time / floor |
|---|---:|---:|---:|---:|
| msaEmbedEf2Bf16V, per draw | 92.0 | 96.0 | 36.1 | 2.55× → 2.66× |
| recycleNormBf16K, per pass | 82.4 | 63.3 | 71.2 → 53.4 | 1.16× → 1.19× |
| zInitK, per repeated draw | 239.0 | removed | ≥35.1 | ≤6.81× |

Indirect addressing added 0.08 ms over the 20 profiled draws.
Recycling saved 0.40 ms and repeated pair initialization disappeared
from the profile (4.78 ms previously). These kernel timings exclude
the CPU work and transfers that the fold timers include.

For embedding, count 256 output bytes and 12 bytes of row, deletion
and mask per slot and token. The projected inputs and embedding table
are cacheable. Reading both once per slot and token with neither L1
reuse nor masking would take about 31 µs from L2. For normalization,
count two bytes written and six bytes read per element originally,
four read with reuse. For zInit the output alone costs 35 µs to
stream. Seven vector reads per element with no L1 reuse would cost
55 µs from L2. Replacing it with a 34.88 MB BF16 copy costs at
least 35.5 µs at streaming rates. These are traffic estimates,
excluding scalar operations, cache variation and index arithmetic.

Ligand checks against the control, mean / worst bond RMS in Å
and mean pLDDT. Identical coordinates and confidence files for
each of the 28 folds. The short 6MRR case checks the fallback.

| Fixture | Seeds | Mean | Worst | pLDDT |
|---|---:|---:|---:|---:|
| 6MRR SEP@3 + GOL | 8 | 0.02050 | 0.02676 | 82.76 |
| 5CAJ + ATP | 8 | 0.04398 | 0.04811 | 92.59 |
| 5CAJ + GOL | 12 | 0.02178 | 0.02987 | 93.19 |

All paired PDB and confidence files matched at the three timed lengths
and on a two-chain case with 7,907 and 117 aligned rows (seeds 10–12).
The AF3, EF2 and AF2 gates passed without reference changes.

### H100A, initial pair as a direct residual in ESMFold2.1, 2026-12-13

Let the first outer product of each pass read the initial pair
from the upper half of the FP32 allocation. Write the updated
pair straight to the working half through a second TMA descriptor.
Subsequent blocks read and write the working pair as before.
Fallback projections still copy the pair first. For the resident
alignment the count matrix is a function of the shared column mask
alone, so compute it once with the same SGEMM and give it the mask's
lifetime. Every pass still draws its own rows and runs every block.

The added count table is 4 × T² bytes. Direct residuals remove
21 copies of 512 × T² bytes, or 1.46 / 5.86 / 13.18 GB of combined
read and write traffic at 261 / 522 / 783 tokens. At 1.949 / 1.986
TB/s the copy alone would cost 0.74 / 2.98 / 6.70 ms if streamed
from HBM. The 261-token pair fits in L2. The direct projection
has the same bounds as the earlier projection above, 48.06 µs
for FP16 at 371.6 TMAC/s, 107.37 µs for HBM, 58.23 µs for L2
and 2.07 µs to launch.

CUPTI measured 80 projection calls in the profiled trunk on both
arms at 261 tokens, 12.86 → 12.83 ms, 160.75 → 160.38 µs per
call (1.50× → 1.49× the bound). The expected savings are outside
this kernel. All 28 ligand folds matched including confidences.
Mean / worst bond RMS in Å and mean pLDDT remained 0.02050 /
0.02676 / 82.76 on 6MRR SEP@3 + GOL, 0.04398 / 0.04811 / 92.59
on 5CAJ + ATP and 0.02178 / 0.02987 / 93.19 on 5CAJ + GOL
(8, 8 and 12 seeds respectively).

Warm full-fold medians in ms on repeated 5CAJ with the deep
alignment, 21 passes including the language model. ABBA, followed
by a separate BAAB repeat at the two endpoints. A is 782fbfa6.
All paired coordinates and confidences matched in the initial
comparison including three seeds on the uneven two-chain fixture.

| Tokens | Order | Timings per arm | Control | Trial | Saved |
|---|---|---:|---:|---:|---:|
| 261 | ABBA | 10 | 959.40 | 958.20 | 1.20 |
| 522 | ABBA | 4 | 3111.45 | 3109.50 | 1.95 |
| 783 | ABBA | 4 | 6768.90 | 6764.00 | 4.90 |
| 261 | BAAB | 18 | 974.15 | 971.55 | 2.60 |
| 783 | BAAB | 6 | 6781.30 | 6768.00 | 13.30 |

The repeat also matched byte for byte including confidences.
Both orders favor the change at both endpoints. The differences
are small relative to run variation, especially at 522 where the
two individual comparisons had different signs. No change to
model precision, sample settings, pass count or alignment depth.

### H100A, two-block multicast for the fused triangle output, 2026-12-13

Tested a cluster of two blocks in triOutTrans90K, each loading one
of the widening projections and delivering the weights to both
blocks. Each consumer warp signals both empty barriers before a
slot is reused. In a second build the blocks alternate supplying
the down projection to both as well. Round the edge tile count up
to even for these isolated tests. Both builds matched the control
pair bytes at all five lengths, with no register spills.

Median µs per launch over 11 groups of eight on synthetic inputs,
114 CTAs, narrow edge path. The FP8 floor counts 896 KiMAC per
pair at 703.3 TMAC/s (two 256-square products and three 256 × 1024
products). HBM reads a pair and product and writes a pair at 1.949
and 1.986 TB/s. L2 reads the inputs plus 896 / 640 / 512 KiB per
128-position tile at 8.892 TB/s for the three layouts. Multicast
reduces requests to L2. Each SM still receives all 896 KiB.
Launch floor 2.07 µs. Ratios use the largest bound for each layout.

| Tokens | Control | Widening | Both | Tensor | HBM | L2 by layout | Time / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| 261 | 188.06 | 190.60 | 189.91 | 88.9 | 53.4 | 65.3 / 48.9 / 40.7 | 2.12× / 2.14× / 2.14× |
| 267 | 191.50 | 192.95 | 192.61 | 93.0 | 55.8 | 67.0 / 50.2 / 41.8 | 2.06× / 2.07× / 2.07× |
| 390 | 394.79 | 399.64 | 418.35 | 198.4 | 119.1 | 143.3 / 107.4 / 89.4 | 1.99× / 2.01× / 2.11× |
| 522 | 692.99 | 707.58 | 710.85 | 355.5 | 213.4 | 253.6 / 190.1 / 158.4 | 1.95× / 1.99× / 2.00× |
| 783 | 1652.88 | 1683.58 | 1673.40 | 799.8 | 480.2 | 566.1 / 424.5 / 353.7 | 2.07× / 2.10× / 2.09× |

The table shows the first control. Fresh controls for the second
test in the same order were 188.05, 191.64, 407.90, 692.61 and
1639.94 µs. Neither layout beat its own control at any length.
Dropped both before model integration.

### H100A, overlap the BF16 residual with the last pair transition slice

On 114 SM Hopper with FP8 disabled, the 1024-wide transition
accounted for 360.65 ms of 1255.2 ms of GPU work in a 261-token
ESMFold2.1 trunk. Keep its five weight slots. Once both last up
projections have retired, each consumer warpgroup reuses its
32 KiB of normalized input for the residual. TMA reads the BF16
residual while the final down projection runs. Add it directly to
the accumulator fragments in FP32, round once and store via TMA.
This replaces eight warp-level staging steps. A separate prototype
kept the raw residual resident throughout, leaving just three weight
slots. That was slower, e.g. 1209 µs at 522 versus 1042–1174 µs.

Isolated CUDA events in µs. Four ABBA rounds of nine groups of
eight, median of the eight group medians per arm. Synthetic BF16
pairs, FP16 weights and the same affine parameters on both arms.
All five outputs matched byte for byte. No spills. SOL uses
371.6 TMAC/s for 3 × L² × 256 × 1024 MACs, 1.949 / 1.986 TB/s
for two reads and one write of the pair if streamed, 78 GB/s
from L2 per SM for 1.5 MiB of weights per 128-row tile and 2.07 µs
per launch. Compute sets the largest floor in each case.

| Tokens | Tensor | HBM | L2 | Prior | TMA | Time / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 195 | 80.5 | 29.8 | 52.7 | 183.0 | 173.4 | 2.27× → 2.15× |
| 261 | 144.2 | 53.4 | 94.3 | 311.1 | 291.3 | 2.16× → 2.02× |
| 390 | 321.9 | 119.1 | 210.3 | 685.9 | 648.2 | 2.13× → 2.01× |
| 522 | 576.7 | 213.4 | 376.6 | 1179.6 | 1124.0 | 2.05× → 1.95× |
| 783 | 1297.5 | 480.2 | 847.3 | 2645.6 | 2608.3 | 2.04× → 2.01× |

CUPTI measured 1,174 transition launches in both 261-token trunks,
361.14 → 346.27 ms, or 307.6 → 295.0 µs per launch (2.13× →
2.05× the bound). Full ESMFold2.1, 21 passes with the language
model and the 5CAJ A alignment for each chain. Warm medians in ms,
ABBA against 1eb13079 with --no-fp8. The first timed PDB in each
block matched the first control byte for byte, including confidence.

| Tokens | Timings per arm | Prior | TMA | Saved | Main / TMA |
|---:|---:|---:|---:|---:|---:|
| 261 | 10 | 1478.30 | 1460.70 | 17.60 | 1.28× |
| 522 | 4 | 5019.45 | 4960.05 | 59.40 | 1.23× |
| 783 | 4 | 11384.65 | 11280.80 | 103.85 | 1.19× |

Main times from the prior c55cb2a7 runs in dev/goals/h100a.md
were 1875.2, 6123.0 and 13472.0 ms. No arithmetic or protocol
changes. The FP8 dispatch remains as before.

Protenix-2 also uses this width. Same 261-token alignment,
11 passes and five samples, six warm folds per arm in ABBA
order with --no-fp8. Median 2345.80 → 2335.65 ms, a small
difference within the spread. First timed files matched.

### H100A, E4M3 triangle product with standard accumulation, 2026-12-13

Adapted the triangle output from H100 aacea915 to the local input
and transition kernels. The normalized product still feeds the
same projection. Its temporary planes now take one byte per element
on the Hopper path with both output projections in E4M3. At 261
tokens, 272 padded, one product shrinks from 37.88 MB to 18.94 MB.
Scale by a power of two and multiply the LayerNorm epsilon by the
square of that scale. The full-width and narrow-edge consumers
load 64-byte rows and normalize the FP8 data in registers. For a
packed tail, use the separate gated output and transition.
EF2_PROD8=0 selects the old product. The 261-token --no-fp8
prediction matched 7f50632f byte for byte.

Kept the local cuBLAS accumulation and heuristic. In an exploratory
build with the other branch's transition packing and extra cuBLAS
options, 5CAJ A + GOL seed 3 exposed an interaction. The build used
our MSA code, so these numbers apply to that combination only.
Twelve seeds per arm with 21 passes and the same deep alignment.
Turning algorithm timing on or off yielded the same values for
each of the two E4M3 product arms.

| Product | Fast accumulation | Mean bond RMS Å | Worst Å | Mean pLDDT |
|---|---|---:|---:|---:|
| BF16 | off | 0.02178 | 0.02987 | 93.19 |
| E4M3 | off | 0.02164 | 0.02769 | 93.17 |
| BF16 | on | 0.02051 | 0.03001 | 93.20 |
| E4M3 | on | 0.03044 | 0.12402 | 93.17 |

The local port matched all 12 E4M3 + standard accumulation GOL
PDBs byte for byte. Against 7f50632f the eight-seed ATP mean /
worst moved 0.04398 / 0.04811 → 0.04427 / 0.04889 Å, mean
pLDDT 92.59 → 92.54. The 6MRR SEP@3 + GOL test at 83 tokens
kept its prior algorithm, mean / worst 0.02050 / 0.02676 Å
and pLDDT 82.76 over eight seeds.

CUPTI, µs per launch at 261 tokens, H100 PCIe. The 2,348
contractions read two 272² × 256 input planes and write the
product. Each of the 1,174 calls per output path reads the product
and a BF16 pair and writes a BF16 pair. HBM estimate at 1.949 /
1.986 TB/s if streamed. L2 read estimate at 114 × 78 GB/s with
128 KiB per gated tile (655 tiles) or 896 KiB per fused tile
(557 tiles) of weights. The contraction L2 floor assumes one
read of each operand. Tensor at 703.3 TMAC/s, launch 2.07 µs.

| Kernel | Prior → E4M3 | Tensor | HBM | L2 | Time / floor |
|---|---:|---:|---:|---:|---:|
| Contraction | 59.98 → 56.44 | 7.32 | 38.51 → 28.97 | 4.26 | 1.56× → 1.95× |
| Gated output | 87.57 → 85.94 | 12.70 | 54.89 → 45.17 | 17.84 → 15.71 | 1.60× → 1.90× |
| Fused output and transition | 228.65 → 217.41 | 88.87 | 54.89 → 45.17 | 65.66 → 63.53 | 2.57× → 2.45× |

ABBA warm whole-fold medians, 21 passes including LM, seed 0.
A is 7f50632f. ESMFold2.1 uses 5CAJ A and the deep alignment.
Fast uses the same sequence without alignment. Longer inputs
repeat the chain. Cα RMSD between A and B after separate chain
fits was 0.022, 0.053 and 0.222 Å for ESMFold2.1.

| Model | Tokens | Times per arm | A ms | B ms | Mean pLDDT A → B |
|---|---:|---:|---:|---:|---:|
| ef2.1 | 261 | 8 | 966.30 | 944.45 | 92.06 → 91.99 |
| ef2.1 | 522 | 4 | 3112.35 | 3078.05 | 90.10 → 90.08 |
| ef2.1 | 783 | 4 | 6738.90 | 6628.70 | 87.98 → 88.27 |
| ef2-fast-600m | 261 | 6 | 431.25 | 424.30 | 91.47 → 91.48 |
| ef2-fast-600m | 522 | 6 | 1292.25 | 1280.10 | 79.39 → 78.53 |

Repeated chains are a length and intrachain check. Their relative
placement is unstable. At 783 the interface scores against main
are 0.127 vs 0.119. The new fold versus main has Cα RMSD 0.271 Å
after independent fits but 23.052 Å with a single fit, 19.780 Å
after the best permutation of chains. Even --no-fp8 versus main
gives 20.386 Å after the best permutation. The new fold versus
--no-fp8 gives 3.318 Å with the original chain order. These data
cannot establish complex accuracy.

For repeated 1BRS with the fast model the two 195-token complexes
at 390 fit their old predictions at 0.30 and 0.31 Å. A single
fit gave 6.88 Å. Mean pLDDT 81.17 → 80.33 and ipTM 0.687 → 0.704.
At 585 the three fits gave 0.21, 0.20 and 0.17 Å with 2.66 Å
jointly. Mean pLDDT 73.58 → 73.72 and ipTM 0.547 → 0.565.

The first run of the ESMFold2 gate flagged 5CAJ alone. On that
ef2-fast-600m case, crystal Cα RMSD 1.883 → 1.865 Å, mean
pLDDT 90.29 → 91.20. Re-recorded only 5CAJ on H100 PCIe to
reflect the new product rounding. The previous stored baseline
was 1.918 Å and 89.86. Tolerances are unchanged.

Eight seeds of 261-token 5CAJ with deep MSA, ef2.1, crystal Cα
RMSD 1.864 → 1.862 Å and pLDDT 92.34 → 92.32. The 522-token
repeated-chain fast model did lose confidence across eight seeds.
Main averaged 79.22, prior 79.06 and new 78.41, down 0.81 from
main. This is close to the roughly one-point budget for the
entire FP8 path. Keep this case in future comparisons.

### H100 PCIe BF16 triangle input on short final tiles

Each persistent CTA normally processes two rows of 64 positions.
At 261 only five positions in each row of the last tile are real.
For 193–207, 257–264, 321–335 and 385–399 on 114 SMs, process
the right edge as eight rows of 16. The TMA input still fills
128 positions. Each consumer warpgroup writes four consecutive
rows of 16 in channel-major order, without the body tile's
shared-memory swizzle. The 8-row rounding covers the full extent
of the contraction. At 261 the input takes 561 tiles instead of
680. Tests at 265–271 regressed when the sixth wave returned.
At 522 the separate kernel test was flat. No change there.

Compared against f0478716 with FP8 disabled. Warm ABBA medians,
three timings per arm per visit, 21 passes for ESMFold2.1.
At 261 use 5CAJ A and its deep alignment. At 195 use 1BRS A:D,
at 390 repeat it twice. At 329 concatenate 5CAJ A and 6MRR A
as separate chains for the length test. Those three supplementary
cases use no external MSA. Chai-1 excludes ESM and uses second
order. Both AF3-port models use 11 passes, 200 steps, five samples.

| Model | Tokens | Before ms | After ms | Time saved |
|---|---:|---:|---:|---:|
| ESMFold2.1 | 195 | 830.70 | 791.05 | 4.77% |
| ESMFold2.1 | 261 | 1484.80 | 1447.55 | 2.51% |
| ESMFold2.1 | 329 | 1850.75 | 1827.60 | 1.25% |
| ESMFold2.1 | 390 | 2598.70 | 2538.30 | 2.32% |
| Chai-1 | 261 | 2363.85 | 2342.80 | 0.89% |
| Protenix-2 | 261 | 2153.55 | 2137.60 | 0.74% |

The modeled floor in µs for triIn90K uses the maximum of
371.6 T half MAC/s (703.3 T E4M3 MAC/s, unused here),
HBM at 1.949 TB/s read and 1.986 TB/s write, L2 at
78 GB/s per SM over 114 SMs, and a 2.07 µs launch.
Count four 256×256 projections for each of the 128 positions
per tile, 512 KiB of weights from L2 per tile, one BF16 pair
read and two BF16 planes written with rows rounded to 8 and
columns to 16. Timings are profiler totals divided by calls.

| Model | Tokens | Tensor | L2 | HBM | Old | New | New / floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| ESMFold2.1 | 195 | 29.35 | 19.16 | 31.44 | 91.79 | 75.26 | 2.39× |
| ESMFold2.1 | 261 | 50.66 | 33.08 | 54.92 | 144.80 | 131.96 | 2.40× |
| ESMFold2.1 | 329 | 79.64 | 52.00 | 86.65 | 215.62 | 206.89 | 2.39× |
| ESMFold2.1 | 390 | 110.61 | 72.23 | 120.80 | 305.00 | 280.05 | 2.32× |
| Chai-1 | 261 | 50.66 | 33.08 | 54.92 | 139.53 | 127.24 | 2.32× |
| Protenix-2 | 261 | 50.66 | 33.08 | 54.92 | 134.43 | 124.03 | 2.26× |

Also tried the same narrow layout on the output. It helped
at 195 (74.87 → 69.64 µs for triOutG90K) but slowed the
261, 329 and 390 profiles (114.61 → 116.80, 173.36 → 180.09
and 236.21 → 255.82 µs). With both changes Chai-1 at 261
went from 2347.55 to 2350.90 ms. Kept only the input change.

All 384 pairs of PDB and JSON files matched byte for byte
across the two visits per build, including the warmups.
The separate input microbenchmark also matched in both
directions with random BF16 inputs and half weights.
All three port gates passed unchanged. The Chai-1 522 probe
gave 90.55 without FP8 and 90.53 with it.

### H100 PCIe, feed the outgoing triangle directly into the incoming projection

Adapted H100 5a6d5e6a. This branch already had the E4M3
triangle product and half transition overlap. The new
triOutIn90K retains the updated BF16 pair tile in shared memory
for the incoming projection, while still storing the pair for
the residual. Swapping the two operands of the outgoing
contraction gives the tile order for the incoming direction.
One pair read and one kernel launch disappear per fused block.
At 261, 1174 such blocks in the trunk profile avoid a nominal
40.9 GB of reads, some of which could otherwise hit in L2.
The two-accumulator-bank kernel uses a three-slot store buffer.
Added the source branch's tma_wait_read2 helper for this buffer.
Reset the cached zero-padding state when MSA and trunk reuse
scratch storage. No changes to the protocol or FP8 scales.

21 passes, EF2.1, aligned 5CAJ A repeated by chain. Warm
medians in ms across ABBA runs of 081b0ca5 and this change,
including language model, MSA, sampler and confidence.
Use c55cb2a7 main for the speedup. The supplementary 353
case joins 5CAJ A and 1QYS A with no external MSA to exercise
the full-width kernel. It is a timing and layout check only.

| Tokens | Runs per build | Trunk | Whole fold | Saved | vs main |
|---:|---:|---:|---:|---:|---:|
| 261 | 8 | 788.40 → 771.70 | 935.15 → 917.25 | 1.91% | 2.04× |
| 353 | 6 | 1147.65 → 1117.35 | 1311.35 → 1280.40 | 2.36% | — |
| 522 | 4 | 2819.95 → 2761.10 | 3048.40 → 2990.60 | 1.90% | 2.05× |
| 783 | 4 | 6266.75 → 6145.00 | 6601.60 → 6479.80 | 1.85% | 2.08× |

triOutIn90K time per call from the trunk profile, in µs.
Count 128 positions per tile and six 256×256 FP8 products per
position, at 703.3 T E4M3 MAC/s (371.6 T half MAC/s). L2
weights cost 384 KiB per tile at 78 GB/s to each of 114 SMs.
HBM estimate at 1.949 / 1.986 TB/s read / write counts the
BF16 pair read and write, the E4M3 product read and two E4M3
planes written. Count plane traffic over the touched width and
an even number of rows. The larger of those times and the 2.07
µs launch gives the modeled floor.

| Tokens | Layout | Tiles | Tensor | L2 | HBM | Measured | Ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
| 261 | edge | 557 | 39.86 | 24.63 | 63.19 | 147.37 | 2.33× |
| 353 | full | 1062 | 76.00 | 46.96 | 115.56 | 262.07 | 2.27× |
| 522 | edge | 2154 | 154.15 | 95.25 | 249.09 | 538.17 | 2.16× |
| 783 | edge | 4802 | 343.66 | 212.35 | 558.31 | 1223.51 | 2.19× |

Eight seeds per case, before and after identical down to the
PDB and JSON bytes. Bond errors in Å, using af3/bonds.py.
The short 6MRR control does not use this fusion. Identical
outputs preserve the existing fast model confidence loss at
522 (78.41 here vs 79.22 on main) and cannot establish the
placement of repeated chains.

| Case | Mean pLDDT | Mean bond RMS | Worst bond RMS |
|---|---:|---:|---:|
| EF2.1 6MRR SEP@3 + GOL | 82.755 | 0.02050 | 0.02676 |
| EF2.1 5CAJ + ATP | 92.541 | 0.04427 | 0.04889 |
| EF2.1 5CAJ + GOL | 93.208 | 0.02144 | 0.02769 |
| EF2.1 5CAJ | 92.315 | — | — |
| ef2-fast-600m two copies of 5CAJ | 78.413 | — | — |

All 90 PDB and JSON pairs across the four timed shapes matched,
as did all 120 in the eight-seed checks. The no-FP8 control at
261 had two timed runs per build, 1445.95 → 1446.10 ms, with
identical output. All three gates passed unchanged. The Chai-1
522-token probe gave 90.55 without FP8 and 90.53 with it.

### H100A, BF16 gate scheduling for short triangle output tiles

On the 114-SM H100 PCIe, run the first gate projection before
normalizing the product, and issue each later gate before storing
the previous block. The old schedule held the first norm's
FP32 intermediates live during the second. In a standalone build
ptxas reported 88 bytes each of spill stores and loads per thread.
The new variant reports zero. The 8×16 right edge now saves a
wave at 193–207 and 257–264 tokens. A separate residual still
uses the previous kernel. The FP8 kernels keep the old schedule.

The isolated test uses random BF16 product and pair tensors,
FP16 weights, and FP32 affine parameters. CUDA event medians in
µs, eight A/B/B/A rounds of eight launches per group. Pair bytes
matched after 128 updates. SOL takes the largest of the tensor
floor (two 256×256 products per position, 128 positions per tile
at 371.6 T half MAC/s), weight reads (256 KiB per tile from L2
at 78 GB/s per SM), HBM (BF16 pair read/write and padded product
read at 1.949/1.986 TB/s read/write) and 2.07 µs per launch.

| Tokens | Tiles | Tensor | L2 | HBM | Old → new | New / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 193 | 388 → 316 | 14.27 | 9.32 | 29.93 | 62.97 → 49.57 | 1.66× |
| 195 | 392 → 319 | 14.40 | 9.40 | 30.45 | 63.08 → 49.86 | 1.64× |
| 207 | 416 → 338 | 15.26 | 9.96 | 33.61 | 65.57 → 54.78 | 1.63× |
| 257 | 645 → 549 | 24.79 | 16.19 | 52.74 | 98.70 → 92.26 | 1.75× |
| 261 | 655 → 557 | 25.15 | 16.42 | 54.11 | 99.46 → 96.29 | 1.78× |
| 264 | 660 → 561 | 25.33 | 16.54 | 55.14 | 100.38 → 95.14 | 1.73× |

Outside those ranges the standalone trial was mixed, e.g.
189.84 → 195.62 µs at 390 and 333.31 → 337.54 at 522. Left
these lengths alone. Moving normalized products to shared memory
also removed spills but cost 97.75 → 112.57 µs at 261. Direct
vector stores took 102.35 vs 99.18 µs with TMA. Two other trials
targeted the 1024-wide transition. Packing all three weights in
slice order to use one TMA request per 32 KiB did not help.
Scheduling a slice's first projection ahead of the previous
down projection spilled. Deferring the down projection with only
the packed activation live avoided spills but lost time at 390.

Warm full-fold medians against a8ee80fe, no FP8, seed 0,
A/B/B/A order with four timed runs per visit after one warmup.
At 261 use 5CAJ A with its deep alignment. The 195-token
supplement uses 1BRS A/D without alignment. ESMFold2.1 runs
21 passes including its language model. Chai-1 excludes ESM-2
and uses the second-order update. Both AF3-port models run
11 passes, 200 steps and five samples.

| Model | Tokens | Runs A / B | Trunk ms | Whole ms | Time saved |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 8 / 8 | 1469.25 → 1467.00 | 2306.55 → 2308.40 | -0.08% |
| ef2.1 | 195 | 8 / 8 | 615.85 → 586.40 | 790.50 → 761.30 | 3.69% |
| ef2.1 | 261 | 8 / 8 | 1243.70 → 1212.70 | 1434.70 → 1402.95 | 2.21% |
| protenix2 | 261 | 8 / 8 | 1460.55 → 1450.45 | 2130.55 → 2117.65 | 0.61% |

An additional 261-token check alternated requests between two
loaded servers, one warmup A/B/B/A then five timed A/B/B/A rounds.
ESMFold2.1 median 1438.15 → 1410.05 ms, median paired saving
27.5 ms. Chai-1 2330.70 → 2325.80 ms, paired saving 4.5 ms.
The Chai-1 effect is small compared with run-to-run variation.

Separate CUPTI profiles. ESMFold2.1 trunk output time at 195
fell from 161.85 to 133.29 ms over 2188 calls (73.97 → 60.92 µs,
2.00× the new floor), at 261 from 266.96 to 245.69 ms over 2348
calls (113.70 → 104.64 µs, 1.93×). Protenix-2 at 261 took
128.07 → 119.38 ms over 1184 calls (108.17 → 100.83 µs, 1.86×).
Chai-1's new path covered only 592 of 1184 calls (101.52 µs,
1.88×). Including its separate residual, 146.83 → 142.76 ms.

All timed and warmup PDB and JSON files in the table matched
byte for byte. ESMFold2.1 controls at 522 without FP8 and 261
with FP8 also matched. Their two-run warm medians went from
4910.90 to 4912.05 ms and 918.55 to 915.95 ms respectively.
Eight 1BRS A/D + GOL seeds (201 tokens) gave identical outputs,
mean pLDDT 94.86 and mean / worst ligand bond RMS errors
0.03205 / 0.05635 Å. All three gates passed unchanged.

### H100A, 2026-12-13, FP16 sampler projections

Adapted H100 482dcfda. The fused SwiGLU consumes the FP32 matrix
accumulators before rounding its output to FP16. With --no-fp8
on 5CAJ A, deep alignment per copy, 21 passes including the LM,
whole-fold medians were 1420.45 → 1418.05 ms at 261 and
4978.00 → 4957.25 ms at 522. Mean pLDDT stayed at 92.12 and
90.32 respectively. In five ABBA rounds at 261 with both servers
resident after a warmup round, medians were 1415.20 → 1414.65 ms.
The paired median saving was 1.75 ms in the sampler and 0.75 ms
overall. Treat this as a small sampler improvement with inconclusive
whole-fold benefit on ESMFold2.1.

Over eight seeds on 6MRR SEP@3 with GOL, mean top-ranked bond
RMS error rose from 0.03089 to 0.03155 Å and maximum from 0.04729
to 0.04808 Å. See dev/af3.md for the kernel bounds and shared
model comparisons. All gates passed with unchanged baselines.

### H100A, 2026-12-13, reuse the input tile for wider 16-bit triangle projections

The previous narrow BF16 edge path kept 64 KiB for the pair
tile and 128 KiB for four 64-column weight blocks. The two
consumer warpgroups keep the normalized input in registers.
Reuse its storage for weights after both groups finish reading
the tile. One producer issues nine loads of 64 KiB per tile
through a three-slot ring, first the pair and then eight
128-column FP16 weight blocks. Each slot rotates three times
per tile, so the pair barrier parity toggles once per tile.
Each output store now carries 64 channels. Neither the order
of accumulation along K nor the weight layout changes.

The first version with a separate pair buffer left only two
weight slots and slowed 261 from 109.56 to 116.47 µs. Using
two independent producers for the shared ring failed because
the pair producer could see an earlier generation of the same
barrier. Dropped both. The single producer with paired stores
matched every byte for random inputs and weights in both
directions at 193, 195, 207, 257, 261, 264, 321, 329, 335,
385, 390 and 399. No spills in the isolated kernel. Same
dispatch as before, 114 SMs, narrowBf16, no mask or extra gate.

Warm whole-fold ms vs 32415b81 on H100 PCIe. A/B/B/A with four
timings per visit after warmup. FP8 disabled. 5CAJ A at 261
uses its deep alignment. Length controls without alignment
are 1BRS A:D once and twice, and 5CAJ A plus 6MRR A at 329.
ESMFold2.1 includes the LM and 21 passes. Chai-1 excludes ESM
and uses second order. Both AF3-port models run 11 passes
with five samples and 200 steps.

| Model | Tokens | Old | New | Time saved |
|---|---:|---:|---:|---:|
| ESMFold2.1 | 195 | 754.65 | 750.00 | 0.62% |
| ESMFold2.1 | 261 | 1405.35 | 1388.40 | 1.21% |
| ESMFold2.1 | 329 | 1810.35 | 1782.50 | 1.54% |
| ESMFold2.1 | 390 | 2529.00 | 2487.50 | 1.64% |
| Chai-1 | 261 | 2312.95 | 2317.20 | -0.18% |
| Protenix-2 | 261 | 2104.10 | 2094.55 | 0.45% |

CUPTI mean µs per triIn90K call, including confidence calls.
Bounds use 371.6 T FP16 MAC/s, 1.949/1.986 TB/s HBM read/write,
78 GB/s from L2 to each of 114 SMs and a 2.07 µs launch.
Count four 256×256 projections per position at 128 positions
per tile, 512 KiB of weights from L2 per tile, a live BF16
pair read and two plane writes with rows rounded to 8 and
columns to 16. The ratio uses the largest of the four times.

| Model | Tokens | Tensor | L2 | HBM | Old | New | New / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| ESMFold2.1 | 195 | 29.35 | 19.16 | 31.44 | 74.42 | 70.02 | 2.23× |
| ESMFold2.1 | 261 | 50.66 | 33.08 | 54.92 | 127.84 | 118.56 | 2.16× |
| ESMFold2.1 | 329 | 79.64 | 52.00 | 86.65 | 203.94 | 186.87 | 2.16× |
| ESMFold2.1 | 390 | 110.61 | 72.23 | 120.80 | 277.87 | 254.04 | 2.10× |
| Chai-1 | 261 | 50.66 | 33.08 | 54.92 | 126.28 | 118.26 | 2.15× |
| Protenix-2 | 261 | 50.66 | 33.08 | 54.92 | 124.42 | 114.29 | 2.08× |

All 480 paired PDB and JSON files matched byte for byte,
including warmups. The C++ pin check, AF2, AF3 and EF2 gates
and both precision probes passed with unchanged baselines.

For a separate 261-token check, both ESMFold2.1 builds were
resident together. One ABBA warmup and six timed ABBA rounds
gave 1413.05 → 1395.15 ms. All 12 paired differences favored
the wider projection, median saving 17.0 ms (12.2 to 20.5).
All 28 requests produced identical PDB and confidence files.

What the 2.2× target implies at 261. In the first ESMFold2.1
control profile, the 1174 trunk blocks spent 338.29 ms on pair
transitions, 300.33 on triangle inputs, 243.79 on outputs and
167.14 on contractions. The rest of the profiled fold took
360.35 ms. The target is 852.36 ms against main c55cb2a7.

Even without padding the transition alone needs 169.25 ms of
tensor work (1174 × 261² × 3 × 256 × 1024 MACs). If each
triangle input reads the pair and writes two planes, each
contraction reads two planes and writes one, and each output
reads the product and pair and writes the pair, each
direction reads 1 + 2 + 2 arrays and writes
2 + 1 + 1. The ten reads and eight writes of 261² × 256 BF16
values across both directions cost about 375 ms at the measured
HBM rates over the trunk. With the rest fixed, this scenario
takes about 905 ms even at peak. This is a traffic estimate.
Cache hits, fusing across kernels and accelerating the remaining
work can change it.

For Chai-1 the first visit had the control ahead by 21.4 ms
at 261. With both builds resident and one warmup ABBA round,
four timed ABBA rounds gave 2322.70 → 2312.85 ms excluding
ESM. Median paired savings were 9.65 ms in the trunk and
11.85 ms overall. All 20 requests agreed byte for byte on
the structures and confidence files.

### H100A, 2026-12-13, reuse the BF16 pair buffer for Chai-1 residuals

I tried the broader early gate schedule from H100 46ee6869 on
9f032279. The cross-block fusion in that commit takes FP8 inputs
and was outside this 16-bit test. On this branch the ordinary BF16
kernel can take a separate residual. Its direct load must still
run if the gate is issued early.

With both servers resident, one warmup ABBA then three timed ABBA
rounds, ESMFold2.1 at 522 (two 5CAJ A chains with deep alignment,
21 passes including LM) took 4912.75 → 4909.75 ms. The median
paired saving was 2.35 ms. The in-place kernel lost time in
isolation at 390, 522 and 783. Kept its dispatch unchanged.

The separate residual was different. Instead of making each
lane read it directly, reuse the pair tile once the two
warpgroups have taken the input into registers. The producer
loads four 16 KiB chunks into those same slots using TMA. Each
chunk becomes available independently. Issue the gate before
normalizing the product, and overlap subsequent gates with the
previous store. This uses the existing mixed-precision kernel's
barriers with BF16 data and FP16 projections. Standalone ptxas
reports 88 → 0 bytes each of spill stores and loads.

Independent random BF16 product, pair and residual buffers, FP16
weights and FP32 affine parameters. CUDA event medians in µs over
eight ABBA rounds of eight launches per arm per visit. Tensor
floor uses two 256² products per position and 128 positions per
tile at 371.6 T half MAC/s. L2 counts 256 KiB of weights per tile
at 78 GB/s per SM across 114 SMs. HBM counts the product (columns
rounded to 16), pair and residual reads plus the pair write at
1.949/1.986 TB/s. The launch floor is 2.07 µs.

| Tokens | Tiles | Tensor | L2 | HBM | Old → staged | Staged / bound |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 288 | 13.00 | 8.49 | 38.56 | 72.90 → 59.26 | 1.54× |
| 195 | 392 | 17.70 | 11.56 | 40.44 | 86.03 → 68.31 | 1.69× |
| 261 | 655 | 29.57 | 19.31 | 72.00 | 127.02 → 107.24 | 1.49× |
| 329 | 990 | 44.70 | 29.19 | 113.81 | 194.69 → 162.62 | 1.43× |
| 390 | 1365 | 61.63 | 40.24 | 160.11 | 259.48 → 227.03 | 1.42× |
| 512 | 2048 | 92.46 | 60.38 | 274.18 | 419.84 → 368.54 | 1.34× |
| 522 | 2349 | 106.05 | 69.25 | 285.81 | 458.41 → 395.75 | 1.38× |
| 783 | 5096 | 230.08 | 150.23 | 641.44 | 1041.50 → 905.05 | 1.41× |

All eight BF16 outputs matched after 128 updates per arm.
The extra residual is independent of the product and pair in
these measurements. This schedule applies on 114 SMs from
192 tokens, only with a separate BF16 residual.

For Chai-1, run the two binaries together in warm servers.
Use 5CAJ A and its deep alignment (two copies at 522),
11 passes, second order, 200 steps, five samples, seed 0,
no ESM-2 and no FP8. Exclude one ABBA warmup and time four
ABBA rounds at 261 and three at 522. All times in ms against
9f032279. The paired column is the median of adjacent A−B
differences. An intermediate build with the earlier gate
but direct residual loads and a changed in-place path saved
17.8 ms paired at 522 over two timed ABBA rounds.

| Tokens | Trunk | Whole fold | Paired saving | Faster pairs |
|---:|---:|---:|---:|---:|
| 261 | 1439.45 → 1426.90 | 2275.25 → 2267.60 | 11.75 | 7/8 |
| 522 | 5345.25 → 5309.85 | 7050.15 → 7014.95 | 36.85 | 6/6 |

Additional timing controls on 1BRS A/D (two copies at 390),
without an alignment, three timed ABBA rounds at both lengths.

| Tokens | Trunk | Whole fold | Paired saving | Faster pairs |
|---:|---:|---:|---:|---:|
| 195 | 596.75 → 586.85 | 1244.00 → 1232.65 | 11.15 | 6/6 |
| 390 | 2359.40 → 2338.40 | 3604.15 → 3584.95 | 23.25 | 6/6 |

Across the four inputs the two builds produced identical PDB
and JSON files. Compared every request after the first with
the first control at that length, including warmups, for 1152
byte-for-byte file comparisons. Of 26 timed pairs, 25 were
faster with the staged residual. All arithmetic is unchanged.

The repository rebuild and the timed candidate had identical
GPU binaries, host text and read-only data sections in AF3 and
EF2. The C++ pin, AF3, EF2 and AF2 gates and both the Chai-1 and
OpenDDE precision probes passed with unchanged baselines.

### H100A, 2026-12-13, wider BF16 projection on ordinary tiles

Adapted the triangle input change from H100 4b9c479e. The 128-column
projection introduced for narrow edges in 3314c852 can run the
entire grid with the ordinary store layout. Setting body_tiles to
num_tiles keeps the 8×16 tail outside the loop. The producer
reuses the input tile for weights and consumers store 64 channels
per TMA operation. The old kernel stored 32. Same FP16 projection
and BF16 output. Applies to 114 SMs from 193 tokens with no mask
or separate output gate. Existing narrow-edge dispatch is unchanged.

Standalone CUDA event medians in µs over 13 batches of 10 launches.
The two output planes matched byte for byte including padding for
212, 225, 256, 271, 288, 315, 350, 410, 450, 512, 522, 576, 640
and 783. Tested both input orientations on padded grids, one on
flattened grids. The table shows contiguous reads.

| Tokens | Tensor | L2 | HBM | Old | Wide | Wide / bound |
|---:|---:|---:|---:|---:|---:|---:|
| 212 | 40.45 | 26.41 | 37.68 | 80.54 | 79.48 | 1.96× |
| 315 | 72.24 | 47.17 | 78.86 | 160.09 | 155.99 | 1.98× |
| 512 | 184.93 | 120.75 | 204.03 | 399.75 | 363.87 | 1.78× |
| 522 | 214.55 | 140.09 | 215.32 | 454.39 | 420.55 | 1.95× |
| 783 | 460.15 | 300.47 | 477.98 | 985.16 | 901.88 | 1.89× |

Use the maximum including a 2.07 µs launch. Each 128-position tile
uses 128×256×1024 MACs at 371.6 TMAC/s and 512 KiB from L2 at
78 GB/s per SM across 114 SMs. Count 512 bytes per live pair
read at 1.949 TB/s and 1024 bytes per padded pair written at
1.986 TB/s. The strided input at 522 took 475.69 → 442.44 µs
(2.05× bound) and at 783 took 1058.90 → 974.62 µs (2.04×).

Whole folds against e5ff1fed with FP8 disabled. Two resident
servers, one ABBA warmup then three ABBA rounds at 522 and two
at 315 and 783. Times are medians in ms. The saving is the
median of paired differences. ESMFold2.1 includes the language
model and uses 21 passes. Chai-1 excludes ESM-2 and uses 11
passes, second order, 200 steps and five samples. The 315 control
combines 1TIM A and 6MRR A with no MSA supplied. The longer
inputs repeat 5CAJ A with its deep alignment per chain.

| Model | Tokens | Trunk | Whole | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|
| ef2.1 | 315 | 1425.10 → 1414.00 | 1616.55 → 1605.35 | 11.35 | 4 / 4 |
| ef2.1 | 522 | 4632.05 → 4583.60 | 4911.95 → 4863.75 | 56.25 | 5 / 6 |
| chai1 | 522 | 5299.40 → 5280.90 | 6990.75 → 6972.40 | 24.35 | 6 / 6 |
| ef2.1 | 783 | 10865.50 → 10742.60 | 11283.60 → 11157.55 | 118.85 | 4 / 4 |
| chai1 | 783 | 12544.00 → 12491.00 | 15361.05 → 15302.45 | 57.55 | 4 / 4 |

All 579 PDB and JSON comparisons against each case’s first warmup
matched byte for byte. No baseline changes.

### H100A, 2026-12-13, alternating FP16 pair transition projections

On the existing 114-SM BF16 residual path, two warpgroups share
the same 128-row tile and weight ring. They now take turns issuing
the two up projections of each 64-channel slice. After committing
the second chain, each group releases the other to issue its tensor
work while the first finishes SiLU, multiplies and packs the gates.
Each group still accumulates its own down projection in the original
order. The first product in each up chain starts with scale-D zero.
The FP8 path and 512-wide hidden layer keep their existing schedule.

Barriers 3 and 4 count 128 arriving and 128 waiting threads. Group
0 starts immediately and signals group 1 sixteen times. Group 1
signals group 0 fifteen times. All rounds finish in the same tile.
The two original per-group barriers and five weight slots remain.

On synthetic input, moving mean and inverse standard deviation to
the three spare producer warps for subsequent tiles cost more than
it saved. With 32 producer and 232 consumer registers the compiler
serialized tensor work. With 24 and 240 it spilled. Extending the
alternation to include the down projection also gave back most of
the gain. The selected schedule has 4 bytes of spill stores and
12 bytes of spill loads in the standalone build.

Standalone events in µs on random BF16 pairs with FP16 weights.
Compare against 19a53410. Each arm reports the median of eight
measurements in four ABBA rounds. Each measurement is the median
of nine batches of five launches. Before timing, compare all output
bytes after each of 16 successive updates from the same input.

Count three 256×1024 products per position including the final
128-row tile's padding at 371.6 TMAC/s. Two BF16 pair reads and
one write at 1.949 and 1.986 TB/s. For L2 count 1.5 MiB of
weights per tile at 78 GB/s per SM across 114 SMs. Launch floor
2.07 µs. Tensor work sets the largest floor throughout.

| Tokens | Tensor | HBM | L2 | Prior | New | Time / bound |
|---:|---:|---:|---:|---:|---:|---:|
| 195 | 80.73 | 29.78 | 52.71 | 164.50 | 144.58 | 2.04× → 1.79× |
| 261 | 144.39 | 53.35 | 94.28 | 287.22 | 275.53 | 1.99× → 1.91× |
| 300 | 190.71 | 70.49 | 124.53 | 411.85 | 386.67 | 2.16× → 2.03× |
| 390 | 322.09 | 119.13 | 210.32 | 653.55 | 612.10 | 2.03× → 1.90× |
| 450 | 428.82 | 158.60 | 280.01 | 841.98 | 799.88 | 1.96× → 1.87× |
| 522 | 576.73 | 213.41 | 376.59 | 1147.49 | 1074.02 | 1.99× → 1.86× |
| 783 | 1297.57 | 480.17 | 847.28 | 2518.85 | 2513.45 | 1.94× → 1.94× |
| 1044 | 2306.91 | 853.64 | 1506.36 | 4531.75 | 4441.47 | 1.96× → 1.93× |
| 1399 | 4142.20 | 1532.88 | 2704.75 | 8168.11 | 7949.08 | 1.97× → 1.92× |

CUPTI on the 261-token ESMFold2.1 trunk with --no-fp8.
The 1,174 transition calls went from 349.56 to 336.83 ms,
297.75 to 286.91 µs each, 2.06× to 1.99× the tensor bound.
The 2,348 calls each to triangle input, contraction and output
took 285.75, 171.88 and 252.68 ms respectively in the new build.

What it would take to reach 2.2× at 261. Main at 1875.2 ms
gives a budget of 852.36 ms. With this transition at its tensor
floor, the other three kernels streaming every intermediate once
from HBM and all other costs unchanged, the estimate is about
863 ms. That leaves very little room even at ideal throughput.
Explicitly, allow 53.02 µs for one BF16 pair read and two writes
in triangle input, 54.59 µs for two reads and one write in the
264-wide contraction, and 53.35 µs for two reads and one write
in triangle output. Together with the transition floor this gives
547.44 ms for these four kernels. The remaining estimate uses
1362.50 ms minus the four profiled totals. This is a planning
estimate. Caching, padding, overlap and profile overhead all
affect it. It suggests working on removing intermediate traffic
across kernel boundaries.

Whole folds on H100 PCIe with --no-fp8. ESMFold2.1 runs 21
passes including the language model. Chai-1 excludes ESM-2 and
runs 11 passes, second order, 200 steps and five samples.
5CAJ A with its deep alignment per copy at 261, 522 and 783.
The 315 supplement uses 1TIM A and 6MRR A without alignment.
Two resident servers, seed 0. Discard one ABBA warmup and time
four ABBA rounds at 261 on ESMFold2.1, two at 783 and three
elsewhere. Medians against 19a53410. Pair by occurrence within
each arm. The final column counts PDB and JSON comparisons to
the first control warmup including the other warmup jobs.

| Model | Tokens | Trunk ms | Whole ms | Paired saving ms | Faster pairs | Files identical |
|---|---:|---:|---:|---:|---:|---:|
| ef2.1 | 261 | 1194.45 → 1180.55 | 1375.70 → 1362.50 | 14.00 | 8 / 8 | 57 |
| ef2.1 | 315 | 1405.35 → 1385.75 | 1596.65 → 1576.95 | 19.90 | 6 / 6 | 45 |
| ef2.1 | 522 | 4625.40 → 4578.05 | 4907.55 → 4859.90 | 49.90 | 6 / 6 | 45 |
| ef2.1 | 783 | 10758.50 → 10670.50 | 11171.80 → 11081.45 | 83.00 | 4 / 4 | 33 |
| chai1 | 261 | 1364.25 → 1363.75 | 2200.35 → 2201.55 | 0.30 | 4 / 6 | 270 |

Chai-1 timing is flat. It uses this path for only 44 calls at
261 tokens, with 548 more at the unchanged 512-wide hidden size.
At 522 on ESMFold2.1 the profiled trunk's 1,174 transition calls
went from 1398.13 to 1326.12 ms, 2.06× to 1.96× the tensor bound.

Compared with saved main c55cb2a7 predictions. Crystal Cα RMSD in
Å uses the first chain and 5CAJ A. The last two columns fit the
current prediction to main, first per chain then in one fit.

| Tokens | pLDDT main → new | Crystal RMSD main → new | Chain RMSD | Whole RMSD |
|---:|---:|---:|---:|---:|
| 261 | 92.10 → 92.12 | 1.7458 → 1.7505 | 0.024 | 0.024 |
| 522 | 90.35 → 90.32 | 1.6663 → 1.6751 | 0.048 | 0.129 |
| 783 | 88.34 → 88.46 | 1.7421 → 1.7158 | 0.204 | 23.286 |

The 783-token difference in relative placement is already present
at 19a53410. Trying all six assignments of the three copies lowers
the whole-fit RMSD only to 20.385 Å. Interface confidence is low
on both main and branch, ipTM 0.1191 and 0.1275. The repeated
copies are a scaling check and give little evidence about performance
on interfaces.

ESMFold2.1, 21 passes, 6MRR with GOL and SEP at position 3,
seeds 0–7. All PDB and JSON files matched byte for byte.
GOL bond RMS error over five bonds averaged 0.03155 Å with
maximum 0.04808 Å. Mean pLDDT was 82.575 in both builds.
The C++ pin and AF3, EF2 and AF2 cold and served gates passed
with unchanged baselines.

### H100A, 2026-12-13, FP16 triangle output and MSA projection fusion

Adapted H100's 7ba98d3e on top of b2da5817. The incoming triangle
output and the 1024-wide transition now share a CTA on the 114-SM
H100 PCIe. The pair stays in shared memory through the BF16 residual
rounding and the next LayerNorm. Three 32 KiB buffers stream weights
while the two consumer warpgroups alternate. Each block saves a launch,
one global pair write and two reads. The outgoing triangle stays separate.

With the MSA change disabled, paired median whole-fold savings at
261, 522 and 783 were −2.65, 59.45 and 135.85 ms. The two shorter
kernels at 261 took 388.85 µs combined in a trace. Fusion took
396.10 µs, 2.25× the 176.03 µs tensor floor. Keep the existing
path below 288 tokens. The crossover is approximate. Disable fusion
with EF2_FUSE_OUT_TRANS_F16=0.

For MSA outer product mean, combine normalization, FP16 projection,
masking and the split into one kernel. The first port changed 261-token
pLDDT from 92.12 to 92.13. Reusing the existing projection kernel's
reduction order restored the original outputs. The FP16 specialization
works on 64 contiguous rows and writes the two halves in row order.
The FP8 specialization still transposes. EF2_OPMIN90_F16=0 disables
the FP16 specialization.

ESMFold2.1 with --no-fp8, 21 passes including the language model,
one sample. Two resident builds, one untimed ABBA then timed ABBA.
5CAJ A and its deep alignment per copy, 1024 rows in the encoder.
315 is a separate 1TIM A plus 6MRR A control without an alignment.
Times in ms. The last column counts byte comparisons of PDB and JSON
files against the first old fold, including warmups.

| Model | Tokens | Trunk median | Fold median | Paired saving | Wins | Matches |
|---|---:|---:|---:|---:|---:|---:|
| ef2.1 | 261 | 1201.25 → 1197.00 | 1384.35 → 1378.85 | 5.80 | 7 / 8 | 57 |
| ef2.1 | 315 | 1398.00 → 1389.40 | 1589.40 → 1579.80 | 10.70 | 6 / 6 | 45 |
| ef2.1 | 522 | 4583.00 → 4516.75 | 4865.40 → 4796.40 | 69.45 | 6 / 6 | 45 |
| ef2.1 | 783 | 10641.60 → 10485.90 | 11052.45 → 10898.10 | 157.95 | 4 / 4 | 33 |

Per-call bounds and warmed CUPTI trunk times in µs. Take the largest
of the four floors. FP16 at 371.6 TMAC/s, reads at 1.949 TB/s,
writes at 1.986 TB/s, L2 reads at 78 GB/s per SM across 114 SMs,
launch at 2.07 µs. For triangle fusion count 128 rows per tile,
917504 MACs per row and 1792 KiB of weights from L2 per tile.
HBM counts two BF16 pair reads and one write on live positions.
For the MSA kernel count 8192 MACs, 260 bytes read and 128 written
per row. L2 includes the input reads and 17 KiB per CTA for weights
and affine parameters. Each fold has 1174 incoming trunk blocks
and 80 MSA projections.

| Kernel and tokens | Tensor | HBM | L2 | Launch | Time | Time / floor |
|---|---:|---:|---:|---:|---:|---:|
| opmIn90Ef2K 261 | 5.89 | 52.88 | 8.48 | 2.07 | 109.62 | 2.07× |
| triOutTrans90F16K 522 | 680.75 | 213.41 | 475.89 | 2.07 | 1538.08 | 2.26× |
| opmIn90Ef2K 522 | 11.78 | 105.76 | 16.30 | 2.07 | 214.62 | 2.03× |
| triOutTrans90F16K 783 | 1517.62 | 480.17 | 1061.57 | 2.07 | 3460.89 | 2.28× |
| opmIn90Ef2K 783 | 17.68 | 158.64 | 24.11 | 2.07 | 292.25 | 1.84× |

All measured runs matched b2da5817 byte for byte, including the
separate default FP8 check at 261. The comparison to main in the
preceding section still applies. In particular, three repeated chains
at 783 have low interface confidence and a 23.286 Å complex RMSD
against main despite 0.204 Å per chain.

The C++ pin and AF3, EF2 and AF2 cold and served gates passed.
No reference changes. The 6MRR GOL and SEP control over seeds
0–7 matched exactly. It exercises the fallback at short length.

### H100A, 2026-12-13, FP16 outgoing update and incoming projection trial

Kept in scratch for further work. The outgoing contraction writes a
transposed product. A single block updates 128 pairs in BF16 and
normalizes them in shared memory, writes the residual back, and
reuses the dead product buffer to transpose the two incoming planes.
Both projections share a three-slot ring of 32 KiB weights.
This removes a pair read and launch in each of 1,174 trunk blocks.

Whole-fold median paired cost in ms against 0828a714 on 5CAJ A
with deep alignment per copy, --no-fp8, 21 passes, one sample.
This build does not yet support five ESMFold2 samples per call.
Positive numbers are regressions. All 270 comparisons of PDB
and confidence files across both trials were exact.

| Tokens | Pairs per trial | Serial projection | Two projections in flight |
|---:|---:|---:|---:|
| 261 | 8 | 39.65 | 46.90 |
| 522 | 6 | 83.30 | 119.75 |
| 783 | 4 | 259.05 | 333.25 |

CUPTI for the serial version in µs. Count 128 positions per
tile at 6 × 256² half MACs per position and 371.6 TMAC/s.
HBM counts two live reads and three writes of 512 bytes each
at 1.949 and 1.986 TB/s. L2 counts the reads and 768 KiB of
weights per tile at 78 GB/s per SM over 114 SMs. Launch 2.07 µs.

| Tokens | Tiles | Tensor | HBM | L2 | Time | Time / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 261 | 557 | 75.44 | 88.48 | 57.11 | 274.14 | 3.10× |
| 522 | 2154 | 291.75 | 353.91 | 221.88 | 1029.20 | 2.91× |
| 783 | 4802 | 650.41 | 796.29 | 495.30 | 2360.27 | 2.96× |

At 522 the old output plus incoming projection cost about
868 µs. A continuous two-bank schedule crashed ptxas twice.
Issuing two multiplies per iteration compiled but cost more
than serial. The next design should address the wait for plane
stores before prefetching the next product.

### H100A, five samples per trunk and narrow triangle tiles

Adapted GH200 93cd8871 and H100 7d46fa4f. Each call runs
21 passes, samples five times and scores each result. The control
is 139b2f73 with the same sampling driver. Use a short rightmost
strip when the smaller grid saves a wave. The dedicated FP8
plane can leave its extra padding untouched, unlike shared
scratch in AF3. The FP8 projection splits the accumulator into
two halves to overlap stores with the next multiply.

ESMFold2.1, 5CAJ A with its deep alignment per copy, one job
per call. Discard one ABBA warmup and time two more ABBA rounds
(three at 522). Times in ms exclude structure writing. Files
compared with the first control include the five samples, best
structure and confidence outputs.

| Model | Tokens | Mode | Trunk | Forward | Paired saving | Wins | Identical files |
|---|---:|---|---:|---:|---:|---:|---:|
| ef2.1 | 522 | --no-fp8 | 4516.15 → 4437.85 | 5476.85 → 5400.35 | 74.90 | 6 / 6 | 120 |
| ef2.1 | 522 | default | 2796.60 → 2785.25 | 3622.15 → 3609.45 | 12.10 | 6 / 6 | 120 |
| ef2.1 | 261 | --no-fp8 | 1188.30 → 1189.60 | 1839.75 → 1839.00 | 0.10 | 2 / 4 | 88 |
| ef2.1 | 261 | default | 781.75 → 781.55 | 1347.10 → 1347.15 | -0.45 | 2 / 4 | 88 |
| ef2.1 | 783 | --no-fp8 | 10488.15 → 10380.45 | 11911.15 → 11807.00 | 111.95 | 4 / 4 | 88 |
| ef2.1 | 783 | default | 6206.50 → 6206.80 | 7415.80 → 7413.65 | 1.90 | 3 / 4 | 88 |

All five structures were distinct and the highest ranked matched
the primary output. At 522 sample zero also matched the earlier
one-sample run. The two builds gave the same GOL bond RMS errors
over eight seeds × five samples each. Mean/max in Å were
0.02428/0.08403 on 6MRR and 0.02212/0.04751 on the aligned
two-copy case plus GOL. The C++ pin and AF3, EF2 and AF2 gates
passed without recording new references.

Default vs 28175e1d with the same sampling driver, seedspread
1–12, anchor 42, best structure per seed. At 261 the RMSD tests
passed but mean pLDDT dropped 0.11 against a limit of 0.10.
At 522 all tests passed (p = 0.056, pLDDT −1.01, limit −1.36).
No LF_E8_SAT counter in this build. These timings do not qualify
the existing FP8 approximation.

Earlier single-sample CUPTI trunk profile, µs per call. H100
PCIe calibration at 371.6/703.3 TMAC/s for FP16/FP8, HBM read
and write rates 1.949 and 1.986 TB/s, L2 reads 78 GB/s per SM
over 114 SMs including 512/256/256 KiB weights per tile for
input/output/input8. Launch floor 2.07 µs.

| Kernel | Tokens | Tiles | Tensor | HBM | L2 | Measured | Ratio to floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| input | 522 | 2178 | 196.67 | 212.08 | 144.11 | 446.27 | 2.10× |
| output | 522 | 2154 | 97.25 | 213.41 | 94.88 | 407.02 | 1.91× |
| input8 | 522 | 2154 | 102.77 | 141.83 | 79.19 | 266.41 | 1.88× |
| input | 783 | 4802 | 433.61 | 477.17 | 318.44 | 943.16 | 1.98× |
| output | 783 | 4802 | 216.80 | 480.17 | 212.17 | 914.84 | 1.91× |
| input8 | 783 | 4802 | 229.10 | 319.11 | 176.87 | 581.27 | 1.82× |

Follow-up to the output plus incoming projection fusion above.
At 522, widening to m64n128 with two 32 KiB slots and four
plane store buffers took 1166.83 µs (3.30× the 353.91 µs floor)
and added 170.8 ms to the one-sample fold. Moving stores to
spent input slots to release the product earlier and overlapping
two pending stores still cost 1023.72 µs (2.89×) and added
119.50 ms to the five-sample fold. Neither variant was retained.

### H100A, quick kernel comparisons

From the repository root with the CUDA toolkit on PATH, edit a
device function then run

```sh
python3 dev/probes/tri90.py fusion --against HEAD --lengths 522 783
```

Choose `input` for the BF16 plane projection, `input8` for the
split FP8 projection or `fusion` for FP16 output plus transition.
The first time is the reference, the second is the working tree.
Both can also be worktrees via `--against` and `--root`. Use
`--build-only` while the card is busy. The host runner and each
specialization are cached separately in `$XDG_CACHE_HOME/localfold/tri90`
(default `~/.cache/localfold/tri90`). Remove that cache after
editing toolkit headers in place.

One warmup group, then ten groups of eight launches per variant,
alternating order. Times are medians of CUDA event averages.
Synthetic square inputs, fixed specialization and launch setup.
Changing host dispatch or data layout requires updating the
runner too. A changed device section compiles directly from the
production header. Keep the extraction markers in tri90.py in
sync when moving code across functions.

A one-line loop unroll experiment rebuilt just the fusion cubin
in 1.53 s. The two-length A/B took 3.05 s including compilation,
1.50 s cached. Ratios were 1.003× and 1.000×, so it did not
advance to a model build. An identical-kernel control gave
0.999×. Absolute times can be optimistic. At 522 the isolated
fusion measured 1328 µs vs 1533 µs in the trunk. Use these
comparisons to screen changes, then check the full forward pass,
accuracy and gates for candidates that survive.

### H100A, five independent diffusion paths on one CUDA graph

Adapted GH200 f54da986 for this branch's per-job sample count.
Each step computes the level projection once from its noise level
and the trunk. Every sample still gets its own random draws, atom
encoder, token stack, decoder, alignment and update. Two to five
fast samples get separate streams, handles and named scratch.
Larger counts and exact mode retain sequential execution. The
first step initializes plans and buffers before capture.

A repeated 261-token job initially gave NaN confidence for sample
zero even though its coordinates and the winning sample were
unchanged. Computing the padded rows removed it. A scratch slot
can change owners after the trunk, so clear the cached zero-padding
state before sample zero too. The regression probe
`python3 dev/probes/ef2_samples.py` reproduced this failure before
the fix. Afterward all eight files per job matched sequential
execution on 261, 261, 522 and 261 tokens in each precision mode.

5CAJ A and its alignment per copy, 21 passes, 200 scheduled
steps (134 executed by the standard schedule), five samples.
Control be796517 vs parallel. Warm forward and sampler medians
in ms, two ABBA rounds at 261 and 783, three at 522 after one
warmup ABBA. Every timed call is a single complex. The last
column counts files compared with the first control, including
the other warmup jobs. C++ pin and AF3, AF2 and EF2 gates passed
without new references.

| Model | Tokens | Mode | Sampler | Forward | Paired saving | Wins | Identical files |
|---|---:|---|---:|---:|---:|---:|---:|
| ef2.1 | 261 | default | 519.45 → 257.15 | 1330.80 → 1069.00 | 262.85 | 4 / 4 | 88 |
| ef2.1 | 261 | --no-fp8 | 570.75 → 308.30 | 1831.30 → 1567.40 | 262.85 | 4 / 4 | 88 |
| ef2.1 | 522 | default | 696.00 → 439.50 | 3605.85 → 3355.75 | 250.60 | 6 / 6 | 120 |
| ef2.1 | 522 | --no-fp8 | 774.40 → 506.40 | 5403.20 → 5136.75 | 264.45 | 6 / 6 | 120 |
| ef2.1 | 783 | default | 950.60 → 664.00 | 7396.35 → 7106.70 | 284.40 | 4 / 4 | 88 |
| ef2.1 | 783 | --no-fp8 | 1054.05 → 764.40 | 11818.25 → 11534.55 | 288.55 | 4 / 4 | 88 |

CUPTI on the parallel default 522 job counted 134 calls to each
conditioning projection and 8,040 token attention calls
(134 × 5 × 12). The streams overlap, so adding kernel times
overstates wall time. These two projections precede the fan-out.
Inputs have 522 rows of width 768. Outputs are 48 or 24 times
that width in FP16. Per-call floors in µs use 371.6/703.3 TMAC/s,
one cold read of both operands at 1.949 TB/s, a write at
1.986 TB/s and L2 at 78 GB/s per SM across 114 SMs.

| Projection | Tensor | Cold HBM | L2 minimum | Launch | Time | Ratio to largest floor |
|---|---:|---:|---:|---:|---:|---:|
| AdaLN FP16 | 39.77 | 48.84 | 6.46 | 2.07 | 82.76 | 1.69× |
| Gate FP8 | 10.51 | 17.16 | 1.64 | 2.07 | 33.21 | 1.94× |

A separate LF_E8_SAT diagnostic build adapted from GH200
62bbeb0 counted ceiling bytes at 261/522. The MSA outer product
had 1,407/1,178 ppm and the triangle product 31.4/31.3 ppm.
Conditioning, gated activations, transition inputs and triangle
planes had zero at these sites. This prevents qualifying the
existing default precision. The parallel change preserves the
sequential results and makes no scale changes.

### H100A, 2026-12-13, independent transition weight loads

At 522 the fused FP8 triangle output and transition used 944 ms
over 1,174 calls in a 21-pass ESMFold2.1 trunk. Each call took
804 µs, 2.24× its 360 µs tensor floor. The two projections compete
for the same producer warp. Tested three alternatives with
`dev/probes/tri90.py fusion8 --against HEAD --check`.

1. Give the down projection its own producer warp to prevent its
   empty-slot wait from blocking up-projection prefetch.
2. Pack both halves of the FP8 product into the lower 32 KiB.
   Let the down projection fill the upper half before the first
   phase finishes.
3. Use the extra 16 KiB for a third rotating down-projection slot
   and track phase independently across tiles.

| Tokens | Tensor µs | HBM µs | L2 µs | Separate producer | Compact product | Three slots |
|---:|---:|---:|---:|---:|---:|---:|
| 261 | 93.0 | 44.4 | 63.4 | 186.85 → 187.92 | 186.11 → 187.18 | 186.41 → 188.27 |
| 522 | 359.7 | 177.6 | 245.8 | 755.45 → 767.06 | 764.51 → 761.85 | 759.00 → 780.83 |
| 783 | 801.9 | 399.6 | 548.4 | 1673.82 → 1682.91 | 1681.62 → 1694.59 | 1659.85 → 1703.02 |

Each cell compares against its own interleaved control in µs.
All nine output buffers matched exactly. The up and down projections
still have to wait for the activated values. More weight buffering
alone left the kernel at 2.01–2.17× its tensor floor, so retained
the original schedule. The probe counts 128 × 14 × 256² MACs and
896 KiB of weights per tile. The HBM model reads a 256-byte product
and a 512-byte residual and writes a 512-byte pair per position.
Launch floor 2.07 µs.

### H100A, 2026-12-13, batch the five diffusion samples

Adapted H100 202fe677. Batch token and atom operations across the
samples while preserving a separate noise stream and coordinate
trajectory per sample. All 134 diffusion steps and all confidence
calls run for each of the five samples on ESMFold2.1. CUDA graphs
capture the batched denoiser. The previous parallel lanes remain
available with EF2_BATCH_SAMP=0. The order of FP32 reductions and
the batched GEMM shapes can change rounding. The Fourier embedding
uses separate shared arrays for mean and variance partials so no
warp can overwrite a sum that another warp still needs.

The isolated 256 → 768 noise embedding took 9.61 → 4.73 µs, 2.29×
the 2.07 µs launch floor. The 768 KiB weight read costs at least
0.40 µs cold or 0.09 µs from L2. Maximum absolute difference on
synthetic inputs was 6.68e-6. For the 768-channel atom reduction,
five samples and eight atoms per token, the minimum traffic per
token is 41 float vectors read and five written. The 261-token
working set fits in L2. Larger cases exceed 50 MB.

| Tokens | L2 µs | Cold memory µs | Measured µs | Time / applicable floor |
|---:|---:|---:|---:|---:|
| 261 | 4.15 | 18.89 | 13.38 | 3.23× |
| 522 | 8.30 | 37.77 | 46.96 | 1.24× |
| 783 | 12.44 | 56.66 | 66.72 | 1.18× |

The first batched trial kept the original FP8 scales. Separate
servers ran ABBA, discarded the first round and measured four
warm calls per arm. Same 5CAJ A alignment per chain, 21 passes
and five samples including the language model. Times in ms.

| Tokens | Precision | Sampler | Whole fold | Paired saving | Wins |
|---:|---|---:|---:|---:|---:|
| 261 | default | 258.35 → 203.60 | 1091.65 → 1038.65 | 52.80 | 4 / 4 |
| 261 | --no-fp8 | 313.35 → 233.65 | 1587.75 → 1508.80 | 79.75 | 4 / 4 |
| 522 | default | 440.00 → 371.20 | 3350.40 → 3281.35 | 69.30 | 4 / 4 |
| 522 | --no-fp8 | 506.20 → 420.65 | 5131.60 → 5049.15 | 82.35 | 4 / 4 |

### ESMFold2.1 length-dependent FP8 range check

Added `LF_E8_SAT=1` instrumentation adapted from GH200 62bbeb0.
It reads selected e4m3 buffers on the GPU and reports the number
of bytes at either ceiling. A ceiling hit can include a value
rounded to 448. Values within fused kernels that never reach
those buffers are outside this check. Disable the audit for timing.

The MSA outer product now uses scale 1, covering ±448. The
triangle product uses 1/(16 × span) where span starts at 256
and doubles whenever the length exceeds span by more than 1/8.
Both directions use the same scale. The table shows the measured
ceiling counts for the triangle product. The initial candidate
rounded length down to a power of two. One complex, 21 passes,
five samples, 5CAJ A and its alignment repeated per chain.

| Tokens | Initial candidate | Final span | Final ceiling bytes |
|---:|---:|---:|---:|
| 261 | 0 | 256 | 0 |
| 522 | 0 | 512 | 0 |
| 783 | 902056 | 1024 | 0 |
| 1044 | 0 | 1024 | 0 |
| 1305 | 16497 | 2048 | 0 |

All other monitored sites also had zero ceiling hits with these
scales. The 16-bit runs at 261 and 522 reached no audited FP8
operand. The long checks used an instrumented build with a manual
power-of-two shift for each test. The production path calculates
the scale from length.

Accuracy against main c55cb2a7 with the sampling driver backported
for matched best-of-five comparisons. One primary structure per
seed for 12 seeds and reference anchor 42. The 522-token default
comparison is close to the p = 0.05 threshold. Its median whole
complex RMSD to the anchor was 18.684 Å versus 10.697 Å on main.
The individual-chain medians were 1.333 and 1.251 Å. At seed 2
the standard ranking chose sample 1 at 85.35 mean CA pLDDT
versus 93.13 on main. The four other candidates were between
92.54 and 92.75. Ranking and sample counts are unchanged.

| Tokens | Precision | Whole p | Per-chain p | Mean pLDDT shift |
|---:|---|---:|---:|---:|
| 261 | default | 0.333 | — | −0.15 |
| 522 | default | 0.063 | 0.375 | −1.09 |
| 261 | --no-fp8 | 0.646 | — | +0.00 |
| 522 | --no-fp8 | 0.580 | 0.512 | +0.02 |

GOL bond RMS in Å versus the prior parallel sampler. Checked all
40 structures per input, seeds 0–7, five samples each. No audited
ceiling hits in either of the two test sets.

| Input | Mean | Median | Maximum |
|---|---:|---:|---:|
| 6MRR SEP@3 + GOL | 0.02428 → 0.02345 | 0.02125 → 0.02158 | 0.08403 → 0.07374 |
| 522 + GOL | 0.02212 → 0.02208 | 0.02081 → 0.02354 | 0.04751 → 0.04247 |

Final combined run with the revised scales, separate variance storage
and the audit compiled in but disabled for timing. Compared with
ebc0af49 using the same paired protocol. The synchronization fix
preserved all 384 sample, primary and confidence files in the two
12-seed comparisons at both lengths and precisions. Enabling the
audit on the production test reproduced all 32 files at seed 42.

| Tokens | Precision | Sampler | Whole fold | Paired saving | Wins |
|---:|---|---:|---:|---:|---:|
| 261 | default | 257.70 → 203.05 | 1092.35 → 1035.05 | 57.05 | 4 / 4 |
| 522 | default | 439.60 → 371.10 | 3355.05 → 3281.25 | 72.40 | 4 / 4 |
| 261 | --no-fp8 | 313.45 → 233.40 | 1589.85 → 1511.75 | 77.50 | 4 / 4 |
| 522 | --no-fp8 | 507.35 → 420.30 | 5134.70 → 5050.20 | 84.10 | 4 / 4 |

### H100A, second FP8 fusion experiment, overlap the gate with the previous update

On the same fused kernel, keep the next gate in a second register
bank. Issue it before the preceding residual store, before the
gate activation, or before waiting on either matrix product.
The three variants held the output byte-identical but each spilled
eight bytes per thread. The compiler inserted an extra wait on
the earliest schedule. At 522 the variants took 748.03, 771.56
and 768.87 µs against respective controls of 743.88, 756.98 and
764.32 µs. That is 2.08–2.15× the 359.7 µs tensor floor. At 261
all three were slower by 0.9–1.7%. Kept the original register
schedule and retained the fusion8 probe.

### H100A, 2026-12-13, overlap the triangle product load with the transition

Used dev/probes/tri90.py fusion8 --against 8a82e3ac --check.
A new device variant compiles in about 1.3 seconds on this host.
The probe compares every BF16 output byte on synthetic data.
Times here are µs for one call on H100 PCIe.

First tried removing the 64 shuffles per thread that turn the
transposed product's neighboring tokens into the matrix fragment
order. Keep them paired through the gate and output projections
by changing the matrix loads of the pair and the residual stores.
The direct layout cost 760 versus 746 at 522. Flipping the pairs
in the second half warp to avoid bank conflicts cost 760 versus
738. Folding that swap into the byte selectors cost 763 versus
740, or 756 versus 739 with XOR selectors. The schedules spilled
8–24 bytes per thread. Converting adjacent bytes together and
keeping the original shuffles removed spills but left 739 versus
743 at 522 and 1640 versus 1641 at 783. At 2.05× the 359.7 µs
tensor floor at 522, removing the shuffles alone did not help.

Next tried prefetching the next tile into L2 from the weight
producer halfway through the transition. At 783 the pair and
product together cost 1769 versus 1623. The product alone cost
1656 versus 1644, the pair alone 1680 versus 1624, and waiting
until step 12 cost 1745 versus 1595. These were 2.07–2.21×
the 801.9 µs tensor floor. The producer issues the next two
weight loads in this same loop.

The FP8 edge path has 16 KiB of unused shared memory throughout
the transition. The product producer can load half the next tile
there as soon as both consumers finish the current projections.
The rest waits until the final up projection releases the first
32 KiB. At 261, loading one consumer's rows early saved 4.5 µs.
Splitting the early bytes across both consumers saved 4.8 µs.
Giving the early rows their own barrier lets one consumer begin
normalizing independently and saved 5.5 µs. The barrier slot is
otherwise used only by the mixed precision kernel.

Standalone medians of four comparisons through 783, three above.
All 22 comparisons were byte-identical. The gain is strongest at
261 and small or within timing variation at longer lengths.

| Tokens | Tensor floor | Control | Split load |
|---:|---:|---:|---:|
| 261 | 93.0 | 182.58 | 176.86 |
| 390 | 203.6 | 400.27 | 401.25 |
| 522 | 359.7 | 742.87 | 738.96 |
| 783 | 801.9 | 1641.66 | 1633.51 |
| 1037 | 1408.4 | 2805.98 | 2813.76 |
| 1293 | 2187.8 | 4207.11 | 4204.50 |

ESMFold2.1, 21 passes, 134 steps and five samples, with the
5CAJ A chain and its alignment repeated per copy. Two servers,
warm ABBA, then pair by occurrence in repeated ABBA runs. All
six pairs in the first test improved at 261 and 522 (median
6.30 and 14.95 ms). At 783 the same test lost all six pairs
(median 5.60 ms), so use the split load only through nine
64-column tiles on 114 SMs. Other shapes retain the previous
schedule. The fusion8 probe instantiates the split kernel
directly even outside that dispatch range.

The final build matched the control at 87 padded edge lengths
between 193 and 527 in the standalone byte comparison. Four
pairs per length in the final warm fold test against 8a82e3ac.
All 264 PDB and confidence file comparisons matched. The 783
control exercises the unchanged schedule. The timing difference
there was 0.05% of the fold.

| Tokens | Trunk ms | Whole fold ms | Paired saving ms | Wins |
|---:|---:|---:|---:|---:|
| 261 | 765.35 → 761.10 | 1009.50 → 1006.05 | 3.90 | 4 / 4 |
| 522 | 2760.10 → 2747.65 | 3259.35 → 3246.10 | 13.25 | 4 / 4 |
| 783 | 6196.85 → 6198.85 | 7024.40 → 7027.90 | −3.65 | 0 / 4 |

The change only moves loads. With LF_E8_SAT=1, seed 42 at
261 and 522 reproduced all 32 saved files across both modes.
Zero ceiling hits on the monitored buffers and no monitored
FP8 site reached with --no-fp8.

### H100 PCIe, 128-byte plane transfers, 2026-12-13

Tested the H100 agent's proposed 1 × 128 layout in the actual
FP8 projection and fused triangle kernels on synthetic data. Each
warpgroup owns 64 columns of the same row. The 16-column right edge
keeps the existing map. Times in µs per launch, paired with 38a2f23e.
The HBM bounds here include minimum useful reads and writes.

| Kernel and change | 261 | 522 | 783 |
|---|---:|---:|---:|
| Input HBM bound | 35.5 | 141.8 | 319.1 |
| Split input, shared stores | 72.0 → 68.0 | 226.7 → 245.3 | 504.6 → 610.7 |
| Double buffer, one barrier per 128 channels | 71.2 → 66.3 | 225.5 → 238.6 | 517.8 → 590.3 |
| Traverse down columns | 70.7 → 73.5 | 228.9 → 263.1 | 492.5 → 596.1 |
| One 16 KiB store per block, original traversal | 72.2 → 67.3 | 225.8 → 238.9 | 508.1 → 575.3 |
| Fused out/in HBM bound | 62.0 | 247.9 | 557.7 |
| Wide product load only | 131.3 → 130.3 | 472.4 → 471.7 | 1055.0 → 1045.7 |
| Also share incoming stores | 132.2 → 133.3 | 464.9 → 498.0 | 1051.8 → 1127.1 |
| One 32 KiB product load | 130.7 → 133.4 | 455.9 → 495.8 | 1073.5 → 1155.6 |
| Also traverse down columns | 131.9 → 143.4 | 462.3 → 500.5 | 1046.2 → 1132.5 |

The 261 split input gain disappears with the unsplit projection
actually selected here (70.4 → 71.2 µs double buffered). Input
bytes matched. Fused outputs matched on live elements. On odd
lengths the old layout writes signed zeros into an extra padding
row that the new layout leaves zeroed. The temporary experiment
allowed this difference only in padded rows. The committed probe
compares every byte. Two attempts to move the wait into the store
barrier crashed ptxas and yielded no timing.

Keep independent stores. Sharing adds synchronization and the
best load-only result at 522 still costs 1.90× the HBM floor.
No model change or whole-fold speedup claimed. Use the out-in8 and
input8-unsplit probes in dev/probes/tri90.md to test successors.

### H100A, 2026-12-13, share the confidence projection and rank before chain scoring

Adapted the idea of H100 commit 1d5d75fb. The ordinary and batched
heads use the same code. The projected pair up to the distance
embedding depends on the trunk and the input singles alone. Compute
it once in the trunk allocation. Each sample still adds its own
distance embedding into a separate residual and runs all four blocks,
atom scoring, PAE and global pTM/ipTM. The ranking formula and tie
order are unchanged. Only the winner needs chain-level TM and a
host PAE matrix for JSON. Preserve device logits through ranking so
that the extra chain softmax and reductions run once.

A room check includes all samples' logits, PAE, rows and atom outputs,
plus the working pair and BF16 stack. At 522 tokens the five sets of
64-bin FP32 logits take 349 MB. These buffers have dedicated scratch
names because cf. slots can be overwritten by the next sample's
triangle blocks. A short-of-memory job, a parked or BF16 trunk pair,
a single sample or EF2_BATCH_CONF=0 retains separate confidence calls.

At 522 the baseline profile spent 2.38 ms on five confZNorm256K calls,
3.11 ms on the associated 20 TF32 projections across the head,
0.74 ms on 25 outer-product chunks and 1.17 ms on five interface
softmaxes. Each normalization reads and writes at least 279 MB per
direction. At 1.949/1.986 TB/s that costs at least 284 µs per call,
versus 476 µs measured (1.68×). Removing four identical rounds saves
at least 2.23 GB of pair traffic in normalization alone. A first version
reduced confidence from 59.60 to 51.45 ms in two paired warm calls.
The final version also marks the head's own freshly filled all-ones
mask for the existing Hopper triangle path, restoring the old pointer
on exit. Each sample still invalidates the padding cache.

The final 522 profile shows one confZNorm256K, five outer-product
chunks, five distance embeddings, five paeK calls and one
tmInterfaceK. Twenty fused outgoing/incoming triangle launches
replace the twenty outgoing and twenty incoming input/output
boundaries. The confidence head took 50.1 ms in that profile.

Measured against de2f0f48, one aligned 5CAJ A complex per call,
21 trunk passes and five samples of 134 steps. Both servers warmed
in ABBA order. Two further ABBA groups for default and one for
--no-fp8. The forward timer sums the six device stages including
the language model. Times are medians in ms. Paired savings use
corresponding calls and can include variation outside confidence.

| Tokens | Mode | Confidence | Forward | Paired forward saving | Wins |
|---:|---|---:|---:|---:|---:|
| 261 | Default | 17.40 → 14.20 | 1024.25 → 1020.75 | 3.65 | 4/4 |
| 522 | Default | 60.55 → 50.75 | 3262.50 → 3247.10 | 18.85 | 4/4 |
| 783 | Default | 140.00 → 117.75 | 7020.60 → 6994.95 | 25.10 | 4/4 |
| 261 | --no-fp8 | 23.25 → 20.10 | 1509.50 → 1508.20 | 1.30 | 2/2 |
| 522 | --no-fp8 | 88.55 → 77.50 | 5044.05 → 5032.00 | 12.05 | 2/2 |
| 783 | --no-fp8 | 204.35 → 183.75 | 11399.10 → 11375.35 | 23.75 | 2/2 |

All 432 comparisons to the first warmup in each series matched
byte for byte. All printed sample scores and winners agreed.
dev/probes/ef2_samples.py also passed in both modes with alternating
261/522 inputs and the separate-call reference. The EF2 gate
passed without a baseline update. LF_E8_SAT=1 on 261 and 522,
seeds 42 and 2, showed zero ceiling hits in default mode. Seed 42
with --no-fp8 reached no monitored FP8 site. Seed 2 at 522 still
selects sample 1, the earlier ranking outlier. Its scores and all
eight files matched the preceding build. No new approximation.

### H100A, 2026-12-13, budget for five samples against one on main

Warm ms, 21 passes, EF2.1, 134 steps. Includes the language model,
MSA and confidence. The saved inputs for main c55cb2a7 and the new
build match byte for byte, including the 5CAJ A alignment per chain.
Recomputed the main medians from three saved warm one-sample logs
per length. Candidate medians use four warm jobs in default mode
and two with --no-fp8. See dev/af3.md for paired differences from
31857d90. The target time is main divided by 2.2. The last column
shows the reduction in trunk time needed if other stages stay fixed.

| Tokens | Mode | Main ×1 | Branch ×5 | Speedup | Target | Gap | Trunk | Sampler | Required trunk cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 261 | Default | 1865.50 | 1016.35 | 1.835× | 847.95 | 168.40 | 772.80 | 201.90 | 21.8% |
| 261 | --no-fp8 | 1865.50 | 1498.60 | 1.245× | 847.95 | 650.65 | 1188.85 | 232.40 | 54.7% |
| 522 | Default | 6136.00 | 3253.10 | 1.886× | 2789.09 | 464.01 | 2765.65 | 369.40 | 16.8% |
| 522 | --no-fp8 | 6136.00 | 5030.60 | 1.220× | 2789.09 | 2241.51 | 4432.70 | 416.85 | 50.6% |
| 783 | Default | 13545.00 | 6990.10 | 1.938× | 6156.82 | 833.28 | 6187.80 | 566.95 | 13.5% |
| 783 | --no-fp8 | 13545.00 | 11375.55 | 1.191× | 6156.82 | 5218.73 | 10386.55 | 640.70 | 50.2% |

At 522 the default gap exceeds the entire sampler. The previous
522-token profile with five samples measured 1,174 calls each to
three kernels. Totals in ms use the earlier calibrated floors.
The profile and the timed jobs are separate measurements.

| Kernel | Profile | Floor | Profile / floor | Potential saving at floor |
|---|---:|---:|---:|---:|
| triOutTrans90K | 908.37 | 422.29 tensor | 2.15× | 486.08 |
| triOutIn90K | 632.62 | 291.03 HBM | 2.17× | 341.59 |
| triIn90W8K | 304.20 | 166.47 HBM | 1.83× | 137.73 |

Closing the 464 ms gap with triOutTrans90K alone would require
444 ms, just 5% above its tensor floor for the whole kernel.
Saving the same amount across all three would require 25% of
their combined time. The two fused projections account for the
largest opportunities. These floors assume the current work
and data movement and do not predict attainable speedups.

### H100A, 2026-12-13, pass the updated pair directly to incoming LayerNorm

In triOutIn90K the outgoing residual store and incoming load
have the same lane order. Keep the rounded BF16 words in the
registers that produced them, including the last 16 columns.
Unroll all four output steps to give each word a static index.
This removes a 64 KiB shared memory read per tile. The store of
the updated pair to global memory remains. No precision change.

Measured with dev/probes/tri90.py out-in8 --against 1c156666
--check. Times are µs per launch. At 522 the tensor, HBM, L2
and launch floors are 154.2, 247.9, 118.8 and 2.07 µs. Both
outputs matched on all six lengths. The kernel compiled with
no spills. The probe instantiates the forwarding form directly.

| Tokens | HBM floor | Original | Forward | Time / floor |
|---:|---:|---:|---:|---:|
| 329 | 98.5 | 208.84 | 206.84 | 2.10× |
| 390 | 138.4 | 283.06 | 282.02 | 2.04× |
| 522 | 247.9 | 463.63 | 456.11 | 1.84× |
| 783 | 557.7 | 1042.89 | 1026.86 | 1.84× |
| 1037 | 978.2 | 1966.66 | 1914.38 | 1.96× |
| 1293 | 1520.8 | 2886.26 | 2860.29 | 1.88× |

Three follow-ups with exact output checks at 261, 522 and 783.
First reduced register lifetimes by keeping just the last 64,
128 or 192 channels. At 522 these reached 1.023×, 1.003× and
1.023× versus 1.043× for all 256 in that round. Unrolling alone
gave 1.004×. Then issued the global store every one or two steps
to overlap the drain with later projections. Those reached 1.018×
and 1.022×. Finally released the shared buffer before incoming
LayerNorm, after the mean or after the variance. Respectively
0.990×, 1.002× and 1.018× at 522 and all three ≤1.000× at 783.
At 261 full forwarding ranged from 0.979× to 1.000×.

Use the full register path on the 114-SM H100 from 320 tokens
where the existing right-edge path saves a wave. The full-width
kernel and the 16-bit path remain unchanged.

Warm ms, ef2.1, five samples, 21 passes, 134 steps, language
model and alignment included. 5CAJ A repeated with its alignment.
Compared against 1c156666 in two timed ABBA groups after one
warmup group. Savings are medians of differences by occurrence.

| Tokens | Trunk | Paired saving | Whole call | Paired saving | Whole call wins |
|---:|---:|---:|---:|---:|---:|
| 522 | 2718.50 → 2711.80 | 2.25 | 3202.65 → 3192.45 | 10.20 | 4/4 |
| 783 | 6173.70 → 6162.20 | 8.00 | 6973.10 → 6970.80 | 7.70 | 3/4 |

The trunk won seven of eight pairs. One 783 candidate sampler
took 630.3 ms against 564.1 ms in the control. Retained it.
All 176 comparisons of sample files, best structure and confidence
files matched. With LF_E8_SAT=1, seed 42, 261 and 522, all 32
saved files matched. Zero hits over 645,732,808,704 monitored
bytes, no monitored FP8 activity with --no-fp8.

Separate CUPTI measurement at 522. One warm ABBA group then
one timed group. Across the 1,174 trunk calls triOutIn90K took
647.61 → 641.69 ms. The candidate averaged 546.6 µs per launch,
2.20× the HBM floor. The 20 confidence calls took 9.98 → 10.03
ms. The profiled fold saved 5.65 ms. Both profiles include the
same five samples. The profile confirms a modest kernel gain.

### H100A, 2026-12-13, align the FP8 planes independently of contraction size

Adapted the plane stride and chain8 from H100 e8fcea31. Keep
the previous Lp table, including 784 → 800. For the padded FP8
product path on the 114-SM H100, use a physical row pitch rounded
to 32 bytes below 512 and 64 from there. Keep the tensor maps'
logical dimensions at Lp and use the new pitch for their strides.
Also pass the pitch to cuBLASLt, allocation, zeroing and saturation
counters. The flattened 64-column grid stays unchanged. Set
EF2_PLANE_LD=0 for square allocation in a diagnostic run.

Separately, the first FP8 matrix product in each eight-step
chain now overwrites the accumulator. The remaining seven add
to it. Keep the zero initialization of the mixed precision
kernel's half product. The standalone out-in8 and fusion8
probes on square planes gave the following µs per launch.
All six output checks matched. Floors take the maximum of
tensor, HBM, L2 and a 2.07 µs launch.

| Kernel | Tokens | Floor | Before | First product initializes D |
|---|---:|---:|---:|---:|
| out-in8 | 261 | 62.0 | 131.63 | 130.51 |
| out-in8 | 522 | 247.9 | 467.66 | 459.65 |
| out-in8 | 783 | 557.7 | 1021.74 | 1022.11 |
| fusion8 | 261 | 93.0 | 176.64 | 176.45 |
| fusion8 | 522 | 359.7 | 719.41 | 704.85 |
| fusion8 | 783 | 801.9 | 1643.16 | 1633.18 |

Tried 32, 64 and 128-byte row alignment in the isolated kernels.
At 1,037 tokens the logical dimension is 1,040, just one 16-byte
chunk over a 1,024-byte row. Each entry is one synthetic run,
µs per launch. The probe uses identical physical data within a
stride. Changing the pitch changes which bytes a row sees.

| Kernel | 16 | 32 | 64 | 128 | 64 / floor |
|---|---:|---:|---:|---:|---:|
| input8 | 1075.84 | 895.63 | 865.67 | 886.78 | 1.55× |
| out-in8 | 1924.20 | 1770.97 | 1768.54 | 1811.99 | 1.81× |
| fusion8 | 2781.38 | 2832.72 | 2769.52 | 2814.90 | 1.97× |

At 522 and 783 the original pitch is already divisible by 32.
Moving to 64-byte alignment alone gave mixed standalone results.
The 522 out-in8 took 446.49 → 447.18 µs and fusion8 took 665.25
→ 645.99 µs. See dev/probes/tri90.md for TRI90_PLANE_ALIGN.

CUPTI, same new binary, EF2_PLANE_LD=0 vs default, two timed
pairs after one warm ABBA group, 21 passes and five samples.
Totals in ms over the trunk. At 261, alignment alone saved 7.60
ms on the trunk and 6.85 ms on the fold. At 522 the trunk took
1.70 ms longer and the whole call was 2.45 ms faster, effectively
level. All output files matched.

| Tokens | Input | Out/in | Output and transition | Contractions |
|---:|---:|---:|---:|---:|
| 261 | 92.33 → 89.92 | 175.54 → 171.09 | 252.94 → 253.73 | 135.42 → 132.10 |
| 522 | 313.60 → 314.59 | 643.39 → 645.74 | 933.43 → 934.05 | 538.82 → 538.99 |

Combined changes against 731f257c, no profiler. Aligned copies
of 5CAJ A, one complex per call, 21 passes, 134 steps and five
samples. Warm ABBA, two timed groups except one at 1,044.
Timings in ms. Savings are medians of differences by occurrence.

| Tokens | Trunk | Saving | Whole call | Saving | Whole call wins |
|---:|---:|---:|---:|---:|---:|
| 261 | 781.45 → 769.90 | 11.90 | 1027.20 → 1014.50 | 12.70 | 4/4 |
| 522 | 2769.50 → 2768.85 | 4.10 | 3264.40 → 3255.50 | 8.90 | 3/4 |
| 783 | 6177.80 → 6150.15 | 22.65 | 6980.80 → 6952.60 | 21.10 | 3/4 |
| 1044 | 11798.45 → 11739.25 | 59.20 | 13060.05 → 13002.25 | 57.80 | 2/2 |

All 320 file comparisons matched. Retained the 452.9 ms control
sampler at 522. One candidate trunk at 783 took 6209.6 ms and
lost its pair. The broader four-length improvement is small.

Seed 42 at 261 and 522 with LF_E8_SAT=1 matched 32 saved files
across both modes. No hits over 645,732,808,704 monitored bytes,
no monitored FP8 activity with --no-fp8. The 267-token GOL
case matched 64 files over eight seeds and five samples each.
Mean, median and max RMS error on five bonds were 0.02302,
0.02292 and 0.04047 Å on both builds, mean pLDDT 93.18675.
The C++ pin, EF2, AF3 and AF2 gates passed.

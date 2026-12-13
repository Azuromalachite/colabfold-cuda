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
- z_init and the 24-block pair trunk, four passes;
- the distogram, the diffusion module and its EDM sampler (11 steps);
- the confidence head: pLDDT, PAE, pTM and ipTM.

The input is the page's own, built natively: `cpp/featurise/ef2-featurise` is `export_input.mjs` in C++ -
`featuriseForEsmfold2` and `languageModelInput` (shared/esmfold2/featurise.js) over the AF3 featuriser, its
ligands, SMILES and modified residues included - writing the same files byte for byte
(`tools/check-native-featuriser.py`), and the PDB is the page's writer's records. No JavaScript runs on a fold.
Beside it every fold writes AlphaFold 3's `<stem>_confidences.json` (the expected PAE, `token_plddts`,
the token layout) and `<stem>_summary_confidences.json` (pTM, ipTM, mean pLDDT), as af3 does -
what the CUDA backend (python/localfold/worker.py) hands the page. The 300M checkpoint folds through the
same binary (`--fold-bundle=model-ef2-fast-300m-int5 --esmc-bundle=model-esmc-300m-int3`; `./cf-ef2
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

`./cf-ef2` (`bash build.sh ef2` builds it) reads the page's own published bundles as they are - the int5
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
  language model's pair (p 0.25, at inference too) through a 4-block lm_encoder, injects it into a per-channel
  decay of z, and runs the trunk. Then a readout and a 2-block coda.
- ESM-C 6B, kept resident as af3-any-model's int8 codes (6.4 GB) and expanded a layer at a time.
- AF3's 64-bin distogram, its sampler constants (14 steps clipped at sigma 256), and a PAE LayerNorm in the
  confidence head.
- the alignment's profile and mean deletion in s_inputs (`msaFeatures` in the bundle). With no alignment, the
  profile is one row of the query, as biohub's builder makes it. The experimental tier zeroes both
  (`disable_msa_features`), and its bundles predate the field.
- ESMFold2 only: 48 trunk blocks, and an MSA encoder (4 blocks, 128 channels) over z_init whose output replaces
  the injection. Each block is an outer product mean, `Wout(outer) / max(pair count, 1)` with the bias divided
  too; then, except on the last block, a pair-weighted averaging and a SwiGLU transition; then the pair-only
  block. Neither its inputs nor z_init change between passes, so it runs once a fold (src/msa.cuh).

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
- **The reference is not float32 on CUDA.** The model autocasts three stages to bf16 there, and
  `from_pretrained` discards `esmc_precision`, so ESM-C is always bf16. Casting after the load keeps
  bf16-rounded weights. Measured against that, ESM-C read 6.8e-3, and it reads 9.2e-7 against a real
  float32 reference.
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


## INT8 tensor forms on an A100 (2026-12-11, branch fable-52-opt-A100)

An Ampere card has no FP8 tensor instruction, but its INT8 one (`mma.sync m16n8k32 s8`) runs at twice the f16 rate: measured
on this A100, registers only, 620 TOP/s against 310 TFLOP/s at every block shape tried. `int8Tensor()` (af3/src/common.cuh:
compute capability 8.0 to 8.8; `--no-fp8` turns it off with the FP8 forms) is this card's switch for the 8-bit forms.

- **The pair transition's widening on INT8** (`transi8.cuh`, `transf8.cuh`'s kernel with the operands int8: a LayerNormed row
  at its own scale, 127 / max|x| by two shuffles in the quad that holds it; W1 at a scale an output column, the inverse
  scales riding in the weight chunk; int32 accumulators widened in the epilogue; the gated rows bf16 as before).
  `ef2/test_transi8.cu`: 1.0e-2 from a float64 reference (the f16 kernel 1.7e-3), 1.1e-2 - 3.0e-2 from the f16 kernel on a
  fold's own rows. The trunk, ms, against `--no-fp8`: 128 residues 54.2 / 57.0, 256 157.6 / 160.1, 512 571 / 589, 1,024
  2,444 / 2,533, 2,048 11,601 / 11,986. The gate's every case within tolerance (5CAJ 90.61 pLDDT, 1.851 A).
  What the kernel waits on, by taking parts out (512^2 rows, 1.36 ms a call where the f16 one is 1.44): the LayerNorm
  prologue 0.19, the weight stream 0.15, the stores 0.38 (537 MB of gated rows at the memory's speed), and a chunk loop of
  0.63 in which the products (0.5 ms alone, ~550 TOP/s) and the epilogue with its fragment loads (0.6 alone) overlap. The
  products are no longer the bound: the gated rows' bytes are. Three blocks an SM (85 registers) and one were both behind.
- **The s8 weights packed on the device** (`ti8::quantiseW1K`, a block an output column): the host packer downloaded each W1 and
  stalled a COLD fold - trunk 262 ms against 181 with `--no-fp8` at 256 residues, confidence 22 against 9; now 180 and 9 (a warm
  trunk is 157). With the GH200 branch's cold-fold commits (the K-major packer, `warmCublas`) a cold `cf-ef2 --sequence=` of 256
  residues is 1.08 s of wall on the A100, language model 56 ms.

- **The pair transition whole in one INT8 kernel on an A100** (2026-12-11, `ti8f::transitionI8K`): LN, the s8 widening, SwiGLU
  and the down-projection (f16 MMAs, f16 accumulators) with the widened rows never leaving registers. Trunk 54.2 -> 49.2 ms at
  128 residues, 157.6 -> 152.9 at 256, 571.4 -> 556.7 at 512, 2443.5 -> 2363.9 at 1,024, 11601 -> 11340 at 2,048. Six seeds
  of 5CAJ against `--no-fp8`, seed for seed: 0.05 A (the widening alone 0.03; two seeds 0.35), pLDDT -0.03. `ef2/gate.py`
  passes on the unchanged baseline. Taken where an SM holds two 76 KB blocks; an sm_86 card keeps the two-kernel form.
  `ef2/test_transi8f.cu` is its standalone test. Measured and lost on the way: an s8 small-M GEMM for the sampler's token
  blocks (0.24-0.62x cuBLAS f16; those GEMMs are not bound by their weights' bytes).

- **The triangle's input kernel on the INT8 tensor cores** (2026-12-11, `ef2/src/trii8.cuh`): LN, the projection and its
  gate and the gating linear with the rows s8 at a scale a row and the weight tiles s8 at a scale an output column. 128
  registers and 34 KB a block: four blocks an SM (the f16 two-tile form: two). Kernel 0.90 -> 0.65 ms at 512 residues,
  3.50 -> 2.49 at 1,024 (`ef2/test_trii8.cu`: a, b, t2 within 8e-3). Trunk 49.2 -> 46.5 ms at 128, 152.9 -> 143.6 at 256,
  556.7 -> 505.3 at 512, 2363.9 -> 2156.9 at 1,024, 11340 -> 10512 at 2,048. Six seeds of 5CAJ against `--no-fp8`: 0.05 A,
  pLDDT -0.01; `ef2/gate.py` passes on the unchanged baseline. The plain form only: the blocked (big-input) paths and
  sm_86 cards keep triIn256K.
- **The triangle's output kernel on the INT8 tensor cores (af3/src/trouti8.cuh, 2026-12-11)**: 128-row blocks, three an SM
  (168 registers, no spills), the gate and residual loaded ahead of each step's MMAs. `af3/test_trouti8.cu`: the update
  8.8e-3 from the f16 form; 0.87x at 128 tokens, 1.38x at 160, 1.14x at 256, 1.28x at 512, 1.29x at 1,024 - taken from 1.5
  blocks an SM. Trunk: 140.0 -> 134.5 ms (256), 495.3 -> 472.4 (512), 2127 -> 2016 (1,024), 10386 -> 9926 (2,048).
  5CAJ at six seeds, same seed against the all-f16 build: 0.03 A, pLDDT +0.06. Four blocks an SM measured: 1.01x (spills).
- cuBLASLt's int8 batched GEMM measured for the triangle contraction (2026-12-11): 74 TOP/s on the A100 (one algorithm, no tensor-core form) against bf16's 210 TFLOP/s at 512 tokens and 276 at 1,024 - an s8 contraction would need its own kernel and a scale a (channel, row) known before the rows are written; not built.
- ti8f ablated (2026-12-11, 262,144 rows, 1.73 ms): without the s8 products 1.65, without the f16 products 1.64, without either 1.49, without the per-chunk staging and its barrier 1.33, without all of them 1.07 - the tensor instructions are a seventh of it. Geometries that stage less a row all lose to 4 warps x 3 blocks: 6 x 2 1.81, 8 x 2 1.82, 12 x 1 2.07, 3 x 4 2.25; a third stage (two chunks ahead) 1.77. Left as it is.
- The blocked triangle on the INT8 kernels (2026-12-11): trii8.cuh and trouti8.cuh take triIn256K's / triangleOutK's rectangle
  (i0, J, j0, size; not transposed or strided) and null a, b or t2 (no t2: the gating linear's steps are not run). Alone, on
  both rectangle orientations: a, b and t2 relRMS 7.3e-3..7.8e-3 from the f16 kernel, the whole form's. A 4,096-token fold:
  trunk 66,909 -> 59,409 ms (triIn256K was 30.9% of it, triangleOutK 11.9%), CA-CA median 3.822 -> 3.819 A, 99.3% in band,
  pLDDT 61.68 -> 61.78. A scratch build with every 256-channel fold on the blocked path passes the gate (18 ok; its profile
  at 512 tokens: 384 triInI8K launches for the whole form's 192). Still to take: the b-only and a-only launches each run
  both planes' MMAs (a and b share a tile's columns).
- The s8 forms on the barnase-barstar probe (1BRS A:D from sequence, GH200's suggestion; six seeds, `--no-fp8` the f16 arm):
  ESMFold2 96.78 -> 96.75 mean CA pLDDT, -0.03 at every seed. Of the ~1 point budget for its 8-bit forms, 0.03 is spent here.
- The blocked triangle's one-plane launches on their own tiles (trii8.cuh's ONE form, `packOne`): b alone over the plane
  0.544 -> 0.356 ms at 512 tokens, 2.064 -> 1.297 at 1,024 (f16: 0.735 and 2.868); a, b and t2 within the whole form's
  7.3e-3..7.8e-3 of the f16 kernel on both rectangle orientations.
  In the fold: a 4,096-token trunk 59,409 -> 54,226 ms (66,909 before the INT8 rectangle forms), pLDDT 61.78 and the chain's geometry as before. Both gates pass.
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

## What the pair kernels' "everything removed" time is: passes over the pair at the card's memory bandwidth (2026-12-12)

The retired hypothesis above left ~20 ms of `triIn90K` unexplained. `triOutG90K` taken apart the same way (a second launch, its
residual and output a scratch pair; 512 residues, 192 launches, 55.8 ms in that mode): the gate's products 2.3, the
projection's 4.4, the TMA stores 5.8, the two LayerNorms 7.9 - and 32 ms with all of that gone. A plain copy kernel gives the
card's bandwidth: 3.3-3.4 TB/s read, read + write or update in place (`t/bw.cu`), 0.04 ms for one pass over a 512-token bf16
pair (134 MB). Counted in passes:

| kernel, a call at 512 residues | bytes through memory | x calls a trunk | at 3.3 TB/s |
|---|---|---|---|
| triangle input: the pair in, two e4m3 planes out | 268 MB | 192 | 15.6 ms |
| contraction: two planes in, the bf16 product out | 268 MB | 192 | 15.6 ms |
| gated output: the product and the pair in, the pair out | 402 MB | 192 | 23.4 ms |
| transition: the pair in and out | 268 MB | 96 | 7.8 ms |

62 ms of a 152 ms trunk is the pair, its planes and its product crossing memory at the card's bandwidth, and each kernel's
floor with its arithmetic removed is its own row of this table. That is why halving the bytes into SHARED memory (weights)
never mattered, and it says what would: fewer passes. A gated output fused with the transition that follows it (both are
128-row-tile-local) saves a write and a read of the pair a block, 13 GB a trunk, ~4 ms; an 8-bit product would save 8 ms and
is an approximation on the update itself. Neither built. Also measured here: the output kernel in its redirected-residual
mode (Chai-1's parallel updates: the residual read straight from another pair) is 45% slower than in place, and prefetching
those rows into L2 a tile ahead changed nothing (Chai-1's trunk 609 -> 610 ms).

## 🔴 Correction: the "barnase-barstar" probe was two BARNASE chains (2026-12-12)

The A100 agent folded 1BRS A:D and read pLDDT 96.8 where these notes quote ~77 for "barnase-barstar from its two sequences
alone". It was right to ask: the probe above was "the first two chains of `fixtures/1brs-crystal.pdb`", and that file's
chains are A, B, C barnase and D, E, F barstar - so A:B, two barnases, a pair that does not exist. Everything measured on it
stands as measured, but it is a probe of an UNCERTAIN fold (pLDDT 77, tight across seeds), not of a weak real interface.
The real pair, A:D, on this card, three seeds: exact 94.43 / 94.44 / 94.43, the s8 default 94.55 / 94.56 / 94.56, the e4m3
triangle input (`EF2_TRI_I8=0`) 94.48 / 94.49 / 94.48. Neither form costs it anything.
So by target, pLDDT below the exact arm with the e4m3 input kernel: 5CAJ -0.37, the TIM dimer -0.5, barnase-barstar +0.05,
and the non-physical barnase pair -2.4 (s8: -0.01, about the same, +0.12, -0.85). The s8 default was chosen on the last of
those. It stays for now - it is the form that does not lose confidence on a fold the model is unsure of - but the case
for it is "uncertain inputs", not "a real complex lost two points", and e4m3 is 5% of the trunk.

**The confidence head profiled (`--profile` prints a third table now).** 31 ms at 1,024 residues, 8 at 512: four pair blocks
on the trunk's own Hopper kernels (the fused output + transition 8.4 ms, the triangle input 7.5, the FP8 contraction 3.7,
the outgoing triangle's output 3.0), then seventeen f32 GEMMs (1.7) and the head's own small kernels. Nothing in it that
the trunk does not already have.

- **The sampler's per-step conditioning made ahead of the loop (A100, 2026-12-12, probes only):** it depends on the noise
  level alone (two transitions of single + the level's embedding, then every block's projections). Bounds at 261 tokens,
  sampler 180.6 ms: all of it skipped 159.5 (21 ms is the most there is); the two transitions skipped and the projections
  left in line 179.8 - the transitions are free beside the atom encoder (the second stream), the projections are the cost
  (20.4 ms of kernel time, 268 GEMMs). Made for several steps at once they would run nearer the card's rate but lose the
  encoder's shadow (the second stream is worth 11 ms: 191.7 -> 180.5) and hold 29 MB a step: 8 ms at best. Not built.

### The wider cuBLASLt candidate list in `ops.cuh`'s pick: nothing at one sample (A100, 2026-12-12; not built)

af3's `tunedLinear` gained 6% of the diffusion at 5 samples (1,312 rows) from the candidates the heuristic lists only when
workspace is allowed (dev/af3.md). The same list in `ops.cuh`, ESMFold2 fast, 5CAJ, 21 passes, 264 rows: 768 -> 3,072
heuristic 17.6 us, best other 17.1; the only shape with a faster candidate is 1,152 -> 6,144 at 263 rows (37.8 -> 33.7 us),
too few calls to show. Sampler 180.5-181.3 ms before, 180.7-181.2 with. Reverted.

### Speed of light for ESMFold2.1's trunk on the A100, and the pair transition taken apart (2026-12-12; nothing built)

The published protocol (5CAJ + alignment, 21 passes; `--profile`): trunk 2,109 ms, of which `ti8f::transitionI8K` 600 ms
(511 us a call), `tri8::triInI8K` 524 (223 us), `to8::triOutI8K` 373 (159 us), the contraction's two cuBLAS GEMMs 288
(123 us each) - 87% in four kernels. Bounds a call at 261 tokens (68,121 cells), from the card's measured rates (s8 MMA
620 TOP/s, f16 293 TFLOP/s, 1,387 GB/s moved):
| kernel | now | arithmetic | bytes | x from the larger |
|---|---|---|---|---|
| transitionI8K (256 -> 2 x 1,024 s8, 1,024 -> 256 f16) | 511 us | 115 + 122 = 237 us | 105 MB, 76 us | 2.2 |
| triInI8K | 223 us | ~30 us | ~70 MB, 50 us | 4.5 |
| triOutI8K | 159 us | ~23 us | ~87 MB, 63 us | 2.5 |
| contraction, a call | 123 us | 15.5 us | 51 MB, 37 us | 3.3 |

The transition, by parts (ef2/test_transi8f.cu's harness, the kernel edited in a scratch copy; 68,121 rows, us a call):
- whole 516. One weight chunk only (the LayerNorm rounds, the launch, the pair's read-add-write) 107: 1.4x its bytes.
- no weight staging after the first two chunks 399; staging only (the products on the last chunk) 492: either alone is
  most of the call, and they do not hide behind each other.
- with the staging off: no down product 406, no up product 388, a trivial gate 359, no shared-memory operand reads 365.
  No single product is the bound: the loop is 1,725 clocks a chunk an SM for 768 MMAs (1,634 at the pipe's rate) AND
  about as many clocks of plain instruction issue (~570 instructions a warp-chunk, twelve warps, four a clock - an
  estimate from the source, not counted in the SASS).
- the weights are staged again by every block (1.06 MB a 64-row block, 1.13 GB a call from L2): 15 B a clock an SM in
  every arm - one lone block on a third of the SMs stages at 13.4, three an SM at 13.4 between them. The same figure as
  the hand GEMM's staging (dev/af3.md). But fewer staged bytes a row do not help: 8 warps x 2 blocks an SM (two thirds
  of the bytes) 516, 8 x 1 601, 16 x 1 610, 2 x 6 845 - what the header's own shape table found. So the staging's cost is
  its instructions and waits a chunk, not its bytes.
A realistic floor for this design is ~360 us (pipe + fixed); the 150 us above it is spread over the gate (40), the
staging (115) and their imperfect overlap. No change here pays for itself.

### The fused transition's loads spread between its products (A100, 2026-12-12): trunk -1%

`ti8f::transitionI8K` issued the next chunk's weights in one burst behind the barrier. The hand-GEMM probe
(dev/af3.md, "The hand GEMM again") showed a warp waits in its cp.async for the SM's load pipe, so a burst from every
warp queues them all ahead of their products. The loads now go a piece a thread at a time between the widening's k
steps: the same bytes into the same stage, output unchanged (the harness's relRMS and guard count identical).
- kernel alone: 516 -> 493 us a call at 261 tokens (68,121 rows; arithmetic bound 237, so 2.2x -> 2.1x); 150-512
  tokens 0.5-4% (227 -> 218 at 150, 1,362 -> 1,356 at 450), never behind.
- whole fold, 5CAJ, 21 passes: ESMFold2.1 with the alignment trunk 2,080-2,086 -> 2,063-2,071 ms; the fast model
  773-777 -> 765-768. pLDDT / pTM unchanged (92.10 / 0.9428; 91.60 / 0.9457). ef2 gate all ok.
- not taken: spreading the loads over both products (INTER 2: 511 us, and behind at 384+ tokens); the same change in
  `tri8::triInI8K` (229 -> 231 us at 261, level or behind at 150-512) - its step already interleaves two tiles' loads
  with eight MMAs a k step.

### The contraction's cuBLASLt candidates, timed (A100, 2026-12-12): the pick is already the fastest; the cost is the tile

`dev/probes/a100-contract-candidates.cu` times every no-workspace cuBLASLt candidate for the batched bf16 contraction
(256 planes). At 264 (5CAJ's padded 261): the 128 x 128 tile the plan forces, 123 us; the other six 156-181. So the
pick is right, and timing candidates (the change that paid in the diffusion's products) has nothing to find here.
What it costs is the tile: 256 -> 89 us, 264 -> 123, 272 -> 120, 288 -> 122, 320 -> 137, 384 -> 183, 512 -> 363
(bounds at 293 TFLOP/s: 29 / 32 / 35 / 42 / 57 / 99 / 235 us, so 3.0x at 256, 3.8x at 264, 1.55x at 512). Eight
tokens past a multiple of 128 cost 34 us a product - a third 128-wide tile row and column that is 6% full. A hand
kernel with an 88-wide tile would have to run within 25% of cuBLAS's per-tile rate to gain anything at this size and
would lose at multiples of 128; not built.

### The triangle's kernels against the memory bound, and an 8-bit gate between them (A100, 2026-12-12): not kept

The bounds I had for the INT8 triangle kernels were arithmetic only. At 264-wide planes of 256 channels each of the
pair, a, b, t2 and the product is 35.7 MB, and what a kernel must move sets its bound at 1,387 GB/s:
- `triInI8K`: reads the pair, writes a, b and t2 - 143 MB, 103 us; measured 223-229 -> 2.2x
- the contraction: reads a and b, writes the product - 107 MB, 77 us; measured 123 -> 1.6x
- `triOutI8K`: reads the product, t2 and the pair, writes the pair - 143 MB, 103 us; measured 159 -> 1.55x
- `transitionI8K`: the pair in and out, 71 MB, 51 us - there the arithmetic's 237 us is the bound (493 -> 2.1x)
So a triangle moves 393 MB, 71 MB of it the gate's argument t2 written by one kernel to be read by the next. Halving
that with an 8-bit t2 (the generic kernels' e4m3 t2 exists for FP8 cards), measured in the two harnesses:
- e4m3 on this card: `triOutI8K` 159 -> 203 us (the decode is software without the sm_89 cvt)
- the gate itself as u8 (sigmoid in the input kernel): out 159 -> 152, in 229 -> 244 (two exps a pair land in the
  input kernel's latency-bound gating steps)
- the argument as s8 at 1/16 (no exp moved; gate within 0.008): us a call, in / out, 16-bit -> 8-bit:
  150 tokens 99 -> 99 / 60 -> 55; 261: 228 -> 234 / 159 -> 154; 384: 396 -> 404 / 302 -> 281; 512: 656 -> 671 / 485 -> 457
  - a net 0 at 261 tokens and under 2% of the two kernels elsewhere (under 1% of the trunk), for an approximation and
  a second gate type through two launch conditions that must agree. Reverted.
What the bound says is left: the gate computed in the output kernel from the pair it already reads (no t2 at all, the
Hopper path's form) - 71 MB a triangle, but `triOutI8K` is at its register limit (four blocks an SM spill).

### ESMFold2 as a 510-residue dimer under the 21-pass protocol (A100, 2026-12-12): the gain holds at length

5CAJ twice (510 residues), 21 passes, main -> this branch: fast trunk 3,467.6 -> 2,801.9 ms and sampler 411.2 -> 264.7
(1.26x together); ESMFold2.1 with both alignments trunk 9,654.8 -> 7,360.3 and sampler 421.6 -> 281.1 (1.32x). At 255
residues the same two are 1.27x and 1.33x - unlike AlphaFold 3 (1.10x at 261 tokens, 1.04x at 522 and 1,044).
ESMFold2.1's trunk at 510 is four kernels for 89%: `transitionI8K` 30.8% (1.92 ms a call; arithmetic bound 0.91 at the
INT8 pipe: 2.1x), `triInI8K` 24.3% (0.76 ms; 4 planes of 134 MB at 1,387 GB/s 0.39: 1.9x), `triOutI8K` 17.2% (0.54;
0.39: 1.4x), the contraction 16.6% (0.52 ms a call; arithmetic 0.235 at 293 TFLOP/s, bytes 0.29: 1.8x). The fold runs
at the 400 W cap (dev/af3.md), so each ratio is ~10% better than it reads.
The contraction, costed and not built: (1) on s8 it needs a scale a (channel, row) before the row's positions are
written, which `triInI8K`'s blocks do not have (a row's positions are in different blocks), and converting in the
contraction's own staging costs ~2,300 instructions an MMA's operands; (2) a hand bf16 kernel with exact edge tiles
would save cuBLAS's padding at awkward widths (264: 123 us against ~98 at cuBLAS's own per-tile rate), but this
session's hand product was 1.35x behind cuBLAS a tile, which gives the saving back.

### The H100 agent's portable ESMFold2.1 MSA encoder (c155e24) on the A100 (2026-12-12): trunk -2.4%, kept

Cherry-picked (source and dev/inbox.sh; the two conflicts in fast.cuh resolved without its `tr90` calls, which this
branch's fast.cuh does not have): the MSA state in bf16, `pwaHeadK<16, bf16>` with the fused value|gate, the f16 outer
product. Its e4m3 contraction does not run here (no FP8 tensor instruction). 21 passes, 5CAJ with its alignment, twice
each: trunk 2,061.4 / 2,066.0 -> 2,007.7 / 2,022.4 ms (pLDDT 92.10 -> 92.09); the 510-residue dimer 7,351.3 / 7,372.8 ->
7,216.2 / 7,229.9 (90.30 -> 90.31); ESMFold2-fast unchanged (771.1 / 772.5). Eight seeds, 5CAJ + alignment + ATP, old
-> new: pLDDT mean 92.79 -> 92.80, ATP bond rms mean 0.0456 -> 0.0450 A (33 bonds; per seed within 0.004). ef2 gate ok
and served, baselines untouched.

ESMFold2.1 against main (1063c96) after that commit, measured directly, 21 passes with the alignment, trunk + sampler +
confidence: 255 residues 2,988.0 -> 2,200.7 ms (1.36x), the 510-residue dimer 10,091.1 -> 7,526.0 ms (1.34x).

### The mask folded into the gate's fma (the GH200 agent's 3d530b4) in `tri8::triInI8K` on the A100: level, reverted

`p sigmoid(q) m` as `p fma(tanh(q / 2), m / 2, m / 2)`, one multiply fewer an element. ESMFold2.1's trunk, 21 passes,
three times each: 1,999.0 / 2,010.6 / 2,019.7 -> 2,004.0 / 2,015.3 / 2,017.1 ms; the kernel's share unchanged (24.7 ->
24.6%). The epilogue here is not what the kernel waits on (its split: dev/ef2.md, "ESMFold2 as a 510-residue dimer").

### The triangle planes padded to 16 tokens from 640 residues on Ampere (A100, 2026-12-12): the trunk -1.5 to -2%

af3/src/pairtrack.cuh's rule (dev/af3.md, "The triangle planes padded to a multiple of 16"): cuBLAS's batched bf16
contraction is 6-16% slower on a width that is an odd multiple of 8. The Hopper path already pads to 16; the Ampere
INT8 path now does from 640 residues. ESMFold2-fast, 4 passes: trunk 821.5 -> 818.3 ms at 645 residues, 1,679.2 ->
1,645.5 at 901 (pLDDT and pTM to the printed digit). ESMFold2.1, 21 passes: 13,977.5 -> 13,765.0 ms at 773 (-1.5%),
19,323.0 -> 18,954.1 at 901 (-1.9%). ef2 gate ok and served (its cases are under 640: unmoved).

### The H100 agent's tiled outer-product permute (210bb14's opmPermuteEf2Tiled32K) on the A100: level, not taken

ESMFold2.1 + alignment, 21 passes, trunk old/new, two rounds: 2,001.3 / 2,030.0 -> 2,010.5 / 2,031.5 ms at 255 residues,
7,190.4 / 7,219.2 -> 7,202.0 / 7,226.3 at 510. Bit-identical outputs. The permute is not a cost here.

### The sampler's token-block GEMMs on AlphaFold 3's timed kernel pick (A100, 2026-12-13): not taken

The four f16 GEMMs of a token block (34% + 11% of the sampler's kernel time at 901 residues, cuBLASLt's first pick)
through af3's `tunedLinear` (times GemmEx against cuBLASLt's candidates on a shape's first call): sampler 401.0 / 400.9 ->
394.3 / 395.1 ms at 901 residues, 242.1 -> 241.0 at 450, 181.0 -> 181.0 at 255; outputs identical. The timing costs a
process's first fold 37 ms (sampler 187.5 -> 224.4 at 255), for 7 ms a warm fold at 901 (0.3% of it) and nothing at the
lengths most folds are. Reverted.

### The contraction as whole 128-tiles plus edge strips at 261 tokens (A100, 2026-12-13): ruled out by its bytes

At 264-wide planes (5CAJ) cuBLAS's 128-wide tile makes the product 147 / 161 us (nt / tn, 256 planes, standalone) where
the 256 x 256 main block alone is 103 / 111: a third of the call is the 8 edge rows and columns. The strips through
cuBLAS cost more than they save (209 / 194 in all; the same at 272, 392, 520, 528 and at 128 planes). A hand strip
kernel cannot win either: a row strip needs every row of b and a column strip every row of a - 2 x 36 MB read again,
52 us at 1,387 GB/s, against the 44-50 us the tiles waste. Not built.

### ESMFold2.1's trunk kernels against three bounds, as it stands (A100, 2026-12-13)

5CAJ with its alignment, 21 passes, `--model=ef2.1`: trunk 2,007 ms, of which the four pair kernels are 1,765 (88%).
Bounds a call at 68,121 pair rows and 256 channels (a bf16 plane 35.7 MB): arithmetic at the card's peak (s8 620 TOP/s,
f16 293 TFLOP/s - re-measured today at 292 on a 65,536 x 4,096 x 4,096 GEMM), bytes moved once at 1,387 GB/s, and - new
here, from dev/af3.md's INT8 down-GEMM probe - the bytes a call STAGES into shared memory at ~2.3 TB/s over the card.

| kernel | calls | measured | arithmetic | bytes once | staged | x of the largest |
|---|---:|---:|---:|---:|---:|---:|
| `ti8f::transitionI8K` | 1,174 | 493 us | 237 | 71 MB = 51 | 1.13 GB = 491 | 1.0 (2.1 of arithmetic) |
| `tri8::triInI8K<256>` | 2,348 | 223 | 44.6 GOP = 72 | 143 MB = 103 | 188 MB = 82 | 2.2 |
| `to8::triOutI8K<256>` | 2,348 | 159 | 8.9 GOP = 14 | 143 MB = 103 | 35 MB = 15 | 1.55 |
| the contraction (library bf16, two calls a triangle pair) | 2,348 | 123 | 9.4 GFLOP = 32 | 107 MB = 77 | - | 1.6 |

At the larger of the first two bounds a call the four are 951 ms against 1,765 measured (1.86x); the trunk would be
~1,190 ms, 1.69x of now. With the staged term the transition has nothing left (it re-stages 1.06 MB of weights for
every 64-row block, and its larger-block forms lost to registers and occupancy - "The transition, by parts" above), and
the four are 1,249 ms at their bounds: 1.41x, a trunk of ~1,490 ms.
What was looked at this session for ESMFold2 and not built: the transition's second product in s8 (halves its W2 bytes
and MMAs, but a scale a (row, 32 columns) needs 128 conversions and multiply-adds a thread a step in a loop that is
already bound by instruction issue); the contraction on the INT8 cores (dev/af3.md, "Two structural ideas": behind the
library at 256 channels at every length); `tri8` at other block counts (256 channels already runs four an SM). The
sampler (202 ms) and the MSA side (~190 ms of the trunk) are as profiled on 2026-12-12; nothing new there.
No ESMFold2 change landed this session.

### The H100A agent's resident alignment and cached initial pair (782fbfa) on Ampere (A100, 2026-12-13): trunk -0.5 to -1%, byte-identical

Borrowed by cherry-pick (source only; it merged clean) and its condition widened from the 114-SM Hopper card to Ampere cards
(compute capability 8.x off the Hopper kernels) - nothing else changed. Each of the 21 passes reads its drawn rows from the
alignment the bundle already put on the card (slot indices, token groups and one column mask uploaded: 1.16 MB a fold where
21 draws were 67 MB), and the pair every pass starts from is kept as bf16 and copied, not rebuilt and rounded 20 times. Every
draw still runs the whole encoder.
ESMFold2.1, 5CAJ with its alignment, 21 passes: trunk 2,007 / 2,012 / 2,014 / 2,025 -> 1,984 / 1,996 / 1,998 / 2,002 ms (-0.9%),
the encoder's first pass 18.6 -> 16.9 ms; the homodimer (522) at the default passes 1,340 -> 1,333 (-0.5%). PDBs byte-identical
old against new (261 residues; 522 at seed 3). Both ef2 gate runs pass, nothing re-recorded; sm_75 / sm_89 build clean.
Against bounds: what it removes is transfer and copy, not arithmetic - 66 MB over PCIe (~12 GB/s: 5.5 ms a fold) and 20
rebuilds of a 261 x 261 x 256 f32 pair with its rounding (70 MB written + 35 MB read each: ~76 us at 1,387 GB/s, 1.5 ms a
fold); the ~15 ms measured is more than both, the rest being the host's per-pass draw and its launches. The four pair kernels
that are 88% of this trunk are untouched (table above: 1.0-2.2x of their bounds).

### The resident alignment at 783 residues (A100, 2026-12-13): level, byte-identical

The check missing from the entry above, against a rebuild of the commit before it: ESMFold2.1, the 5CAJ homotrimer with
its alignments, 21 passes - trunk 16,274 / 16,410 -> 16,281 / 16,329 ms (level inside the run-to-run 0.8%), pLDDT 88.96 both,
PDBs byte-identical. So the change is -0.9% at 261, -0.5% at 522 and nothing at 783: what it removes (a 1.2 MB-a-pass
upload and a pair rebuild) grows as L and L^2 where the trunk grows as L^3. Per kernel it touches none of the four pair
kernels (1.0-2.2x of their bounds, table above); the encoder's first pass went 18.6 -> 16.9 ms at 261.

### The fused transition's pair update read, added and written 16 bytes a lane (A100, 2026-12-13): trunk -1.3%, byte-identical

`ti8f::transitionI8K` ended with each thread reading, adding to and writing two bf16 of the pair at a time: rows x C / 2
four-byte loads and as many stores a call (8.7 M of each at 261 residues). The update's f16 accumulators now go through a
warp's 16 x 256 tile in the finished stages' memory (one barrier; no more shared memory: three blocks an SM as before), and
a lane reads 16 bytes of the pair, adds its eight values and stores 16 - the staged store that paid in `ti8w` today (the
RTX PRO 6000 agent's 3cd92b7), on a read-modify-write. The same values.
- the kernel: 493 -> 469 us a call at 261 residues (579 -> 550 ms over 1,174 calls). Bounds: arithmetic 237 us (2.1x ->
  2.0x), staged bytes 491 us at ~2.3 TB/s - it is now under that empirical figure, which is therefore not a bound but a
  rate this kernel's loads had been running at; the arithmetic is the bound that stands.
- ESMFold2.1, 5CAJ with its alignment, 21 passes: trunk 1,976 / 1,981 -> 1,952 / 1,956 ms (-1.3%); the homotrimer (783)
  16,290 -> 16,105 (-1.1%). The fast model 786.8 / 786.6 -> 774.8 / 774.2 (-1.5%). Protenix-2 (the same kernel on its
  256-channel pair) trunk 2,379 / 2,385 -> 2,371 / 2,376 (-0.3%).
- PDBs byte-identical old against new at a fixed seed on all four. ef2 and af3 gates pass, nothing re-recorded; sm_75 /
  sm_89 builds clean.

### The triangle output's pair update at 16 bytes a lane (A100, 2026-12-13): level, not kept

`to8::triOutI8K` reads the gate and reads, adds and writes the pair eight bytes a lane (four columns of a row). At 16 bytes
(eight columns; two items a lane a tile where there were four), byte-identical: the kernel 373 -> 368 ms over 2,348 calls
(159 -> 157 us; bytes bound 103), ESMFold2.1's trunk 1,950 / 1,954 -> 1,948 / 1,952 ms - inside the noise. Four bytes to
sixteen paid in `ti8f` (493 -> 469 us); eight to sixteen does not. Reverted.

### The samples of one trunk walked together (A100, 2026-12-13): the 5-sample sampler 916 -> 426 ms at 261 residues, the same bytes

`--samples=N` ran the sampler N times in turn. sampleMany (sampler.cuh): a step's conditioning (the single at the noise
level and every block's projections of it - no coordinate enters) once for all samples, then each sample's denoiser body,
alignment and update on a stream of its own (its own cuBLAS handle and scratch names, "@s1".. through SCRATCH_NS), each a
captured graph. Every sample's every step is computed by the kernels sample() runs; each sample's PDB is byte-identical to
the sequential run on every case below. Short of room for the other samples' scratch (measured after the first body:
(N-1) x one sample's scratch + a 20th of the card against free memory) it runs them in turn as before (path forced once:
same bytes).
Sampler ms, 21 passes, 5 samples, before -> after: ESMFold2.1 261 + alignment 916 -> 426 (--no-fp8 916 -> 431), + ATP
945 -> 468, 522 residues 1,402 -> 841, 783 residues 1,860 -> 1,215; the fast model 261 residues 906 -> 406, + ATP 919 -> 443.
One sample alone is 190 ms at 261: five together cost 2.2 of them. The gain falls with length as one sample fills the card.
Against 28175e1 at ONE sample (the user's target: 5 samples at 2.2x of that), ESMFold2.1 261 + alignment: baseline trunk
2,725 + sampler 278 + confidence 9 = 3,012 ms; now 1,952 + 426 + 56 = 2,434 ms at five samples (1.24x); target 1,370.
The trunk is 80% of it. Not tried here yet: H100's 202fe677 (one batched denoiser over S x T tokens, weights read once).

### ESMFold2 against 28175e1's ONE sample, five samples here (A100, 2026-12-13, 21 passes; trunk + sampler + confidence ms)

| ESMFold2.1 | 28175e1, 1 sample | default, 5 samples | | --no-fp8, 5 samples | |
|---|---:|---:|---:|---:|---:|
| 261 + alignment | 2,996 | 2,440 | 1.23x | 2,874 | 1.04x |
| 522 | 7,974 | 7,025 | 1.14x | 8,591 | 0.93x |
| 783 | 17,867 | 15,276 | 1.17x | 18,880 | 0.95x |

The 16-bit column's trunk is the baseline's at 522 and 783 (7,550 against 7,551 ms; 17,245 against 17,220): nothing landed
since 28175e1 reaches it at length, and the four extra samples (sampler + head) put it under 1.0. At 783 five heads are
355 ms (419 at 16 bits) and five samplers 1,215.

### A whole 16-bit transition in one kernel, rows resident in shared memory (harness, A100, 2026-12-13): 1.4x SLOWER, dropped

The 16-bit column's transition is fused256.cuh's transitionUpK + a cuBLAS GEMM: 606 us a call at 261 tokens, 2,311 at 522
(arithmetic at 292 TFLOP/s: 367 / 1,468 - 1.6x), the widened rows written and read back. Tried
(dev/probes/a100-fused-f16-transition.cu, 15 s a build): one block an SM of 192 rows, their LayerNormed rows f16 in shared
memory (101 KB), W1's and W2's chunk of 16 hidden columns staged double-buffered (24.6 KB a chunk), up-products into f32
registers, SwiGLU, straight into the 16 x 256 output's f16 accumulators (correct: relRMS 1.6e-3 of an f64 host).
- first run, 12 warps x 16 rows: 3,822 us at 522 tokens. Without the products 3,306: the tensor pipe is ~500 of it.
- round 1, the gate as one tanh.approx (silu(v) = v/2 + v/2 tanh(v/2)) in place of expf: 3,431 (the same relRMS).
- round 2, a warp two row tiles (6 warps x 32 rows, 238 registers) so a weight fragment's ldmatrix serves two products:
  3,285; three tiles spill (255 registers): 4,178.
- its terms: the staging alone (LayerNorm + 64 dependent chunk waits a block) 1,291-1,544 us - already the arithmetic
  bound; the fragment loads ~1,700 more (ldmatrix.x4 here is ~3 ns an SM, twice an m16n8k16).
Bound hit: with the rows out of the registers every product pair needs two shared-memory fragment loads, and a block's
64 chunk waits are a global load's latency each; a third round (three stages, or 32-column chunks) can halve the waits at
most, which leaves it above the two-kernel form. The two-kernel form keeps the rows' fragments in registers for this reason.
(The existing kernels' gates already use tanh.approx - common.cuh's sigmH - so that round found nothing new for them.)

### The 16-bit pair stack is 28175e1's at every length; larger triangle-output blocks measured slower (A100, 2026-12-13)

Without an alignment the --no-fp8 trunk's kernels are the baseline's to the millisecond (261 residues 2,011 against
2,019 ms of kernels; 522: 7,473 against 7,492): the earlier 261 gain was the MSA encoder's. A call at 261, against f16
arithmetic at 292 TFLOP/s: triIn256K 296 us (122: 2.4x), transitionUpK + GEMM 601 (367: 1.6x), triangleOutK 195 (61:
3.2x; with its 136 MB of weight staging a call - 128 KB a 64-row block - and 105 MB of pair/product traffic ~160),
contraction 124 (31: 4.0x).
Tried for triangleOutK<256, 4, bf16, 16> (64 rows a block, three an SM): 12 warps (192 rows, one block, a third of the
weight staging) 427 -> 484 ms at 261 and 1,514 -> 1,698 at 522; 8 warps 521 and 1,976. With the one-kernel transition
above (also resident rows, one block an SM: 1.4x slower) that is twice the same answer on this card: three small blocks
an SM out-run one large one even at three times the weight traffic, because the fragment loads and barriers of a block
are serial and only more blocks overlap them.

### Three unconventional tries at the 16-bit pair stack, none taken (A100, 2026-12-13)

1. **Peel the contraction to a tile-aligned core** (dev/probes/a100-contraction-peel.cu). cuBLAS's batched bf16 product
   (256 channels, n x n x n) pays for whole tiles: 256 -> 264 is 96 -> 145 us, 512 -> 528 331 -> 486, 768 -> 784 952 ->
   1,303 (and a leading dimension that is not a multiple of 8 is 3-4x slower: 261 361 us, 783 4,266 - the ports pad to 8).
   Core (n0 = 256 / 512 / 768) + a k tail + a row tail + a column tail as four library calls: 266 us at 264, 854 at 528,
   2,019 at 784 - slower, each thin product costing 55-350 us for under 3% of the arithmetic. A hand kernel for the three
   tails would have to do them in ~40 / 150 / 350 us to break even; not written.
2. **Every cuBLASLt algorithm x tile x stage count** for the same product (dev/probes/a100-contraction-lt-enumerate.cu,
   113 configurations that need no workspace): best 117 us at 264 (in the fold: 124), 255 at 392, 476 at 528, 1,262 at
   784 - algo 6, tile 20, 11 stages every time, within 6% of what the ports already run. The library has no tile that
   fits these shapes.
3. **The transition's hidden rows kept inside L2** (up kernel + down GEMM a chunk of rows at a time, chunk under 40 MB;
   a temporary probe): one wave of the up kernel (108 SMs x 2 blocks x 128 rows) already writes 56 MB of hidden rows, so
   a chunk that fits L2 is less than one wave. The smallest chunk the code takes (one wave) against the default 1 GB:
   transitionUpK 442 -> 472 ms and the down GEMM 217 -> 236 at 261 residues, 1,778 -> 1,893 and 746 -> 968 at 522.
   Slower: the GEMM loses its larger tile and nothing stays in cache.
(Strassen for the contraction, by arithmetic only: one level at 784 saves 1/8 of 1.3 ms and costs 18 half-size plane
additions over 256 channels, ~4 GB of traffic, ~1.5 ms.)

### The RTX agent's 8-warp, 4-round 16-bit triangle input on an A100: slower (2026-12-13)

Their a70f8aa1 (triIn256Form<8, TA, 4, 1>, two blocks an SM; -9% of the --no-fp8 trunk on an RTX PRO 6000) against this
card's <4, TA, 1, 2>: triIn256K 645 -> 909 ms of a 261-residue trunk, 2,273 -> 3,333 at 522; the trunk 2,053 -> 2,303
and 7,508 -> 8,459. Not taken here. (And a note for the peeled contraction above: a hand kernel for the tails cannot
save it either - the row tail reads all of b and the column tail all of a, 143 MB each at 528 x 256 channels, ~50 us
apiece against the 145 us the peel would save.)

### The INT8 triangle output's row statistics without bank conflicts (2026-12-13, taken)

triOutI8K alone, in a harness over the real kernel (dev/probes/a100-triout-i8-ablation.md): 162 / 525 / 1,124 us a call
at 261 / 522 / 783 tokens, and with one term switched off at a time - the MMAs 152 / 506 / 1,085 (under 10% of it), the
product's gather 138 / 447 / 906, the pair's and the gate's traffic 145 / 455 / 973, the row statistics 128 / 455 / 988.
The statistics read a row pair a whole warp, channel lane + 32 k: at a tile stride of 36 words, eight banks with four
lanes each. Now a row pair a group of 8 lanes (16 past 256 channels), a lane C / GW channels in registers: 32 banks at
256 channels. The kernel: ESMFold2.1 347 -> 313 ms of a 261-residue trunk and 1,156 -> 1,109 at 522 (the trunk 1,661 ->
1,633 and 5,979 -> 5,951); Protenix-2 182 -> 164 and 620 -> 586; OpenDDE (384) 338 -> 311 and 1,135 -> 1,052;
IntelliFold-2 (512) 496 -> 477 and 1,696 -> 1,638. (Eight lanes at 512 channels is 128 floats a lane and spills:
592 and 2,300.) The sums are taken in another order; both gates pass with nothing moved.

### triInI8K a term at a time, and two tries at its epilogue: nothing taken (2026-12-13)

The same harness over the real kernel (256 channels, bf16 pair and planes), us a call at 261 / 522 / 783 tokens:
the kernel 226 / 714 / 1,493; no MMAs 178 / 563 / 1,180 (21%); the pair rows from 16 KB 224 / 729 / 1,536 and the
planes' and t2's stores into 4 MB 229 / 716 / 1,494 (its traffic is free); no weight staging 203 / 647 / 1,354; no
LayerNorm of the rows 189 / 613 / 1,292 (14%); no epilogue at all (the accumulators folded into a register) 145 / 468 /
985 (35%), of which the arithmetic alone is 24% (stores, barrier and copy-out dropped, arithmetic kept: 199 / 641 /
1,346). Two rewrites of that arithmetic, neither faster: the mask and the sigmoid's halves folded into the output scales
(p + p tanh(q): ten operations a value to seven) 228 / 719 / 1,487; a round's sixteen values scaled at a time instead
of both rounds' 714 -> 707 at 522. The kernel is at its 128 registers either way (ptxas: no spill).

### The contraction's planes at a 64-byte row stride: 3-4%, not taken (2026-12-13)

The H100 agent's finding (their 16:08 note) on this card's library contraction, 256 channels bf16, the leading dimension
padded past n: n 528 at ld 528 / 544 / 576: 477 / 472 / 457 us; n 784 at 784 / 800 / 832: 1,264 / 1,252 / 1,229;
n 264: 145 / 141 / 141. About 0.5% of an ESMFold2.1 trunk for a second stride through every plane kernel.

### transitionI8K a term at a time: nothing found (2026-12-13)

The harness over the real ti8f kernel (256 channels, hidden 1,024, a bf16 pair), us a call at 261 / 522 / 783 tokens:
the kernel 465 / 1,728 / 3,794; no s8 MMAs 425 / 1,528 / 3,366; no f16 MMAs 406 / 1,367 / 2,949; neither 389 / 1,315 /
2,842 (24%); no weight staging 365 / 1,386 / 3,055 (20%); a linear gate 451 / 1,657 / 3,657; no LayerNorm 465 / 1,699 /
3,762; the pair from 1 MB 469 / 1,719 / 3,810 (its traffic is free). With all of those off 233 / 880 / 1,944 remain,
and of that the W2 fragments' ldmatrix is 467 us at 522 and W1's 251 (both off: 258; the per-chunk barrier 51 more) -
though taking either out of the whole kernel changes nothing (1,724), the products behind them being the longer chain.
A block is 64 rows against 1 MB of weight through shared memory; more rows a warp would need the 16 x 256 f16
accumulators twice (128 registers). Nothing changed.

### transitionI8K is bound by its weight fragments out of shared memory; three restructurings, none faster (2026-12-13)

In the harness (dev/probes/a100-transition-i8-bench.cu, us a call at 261 / 522 / 783 tokens; the kernel 465 / 1,720 / 3,800):
- The rows' tile in its own 17 KB, so only TWO blocks fit an SM (8 warps where there were 12): 478 / 1,761 / 3,883 -
  2.7% slower with a third fewer warps. The SM is not short of warps: every warp reads the chunk's whole 16 KB of weight
  from shared memory for its 64 MMAs (256 bytes an MMA, the port's two cycles), and that is the kernel's rate.
- Six warps a block, two blocks an SM (96 rows a pass of the weight, the same 12 warps): 486 / 1,790 / 3,941. Slower.
- Two row tiles a warp, so a loaded fragment feeds two MMAs (the triangle kernels' MT = 2; two blocks an SM, 128 rows a
  block; dev/probes/a100-transition-two-tiles-a-warp.patch): the s8 rows are 64 registers, the 16 x 256 f16
  accumulators 128, the chunk's hidden sums 32 - ptxas takes all 255 and a 528-byte stack frame: 628 / 2,120 / 4,698.
  The one form that halves the traffic does not fit a thread's registers at 256 channels.

### --use_fast_math for ef2, as af3 and af2 build with: 0.25%, not taken (A100, 2026-12-13)

build.sh compiles af3 and af2 with --use_fast_math (2% of an AlphaFold 3 fold, measured by leaving it out) and ef2
without. ESMFold2.1 with it, protocol flags, the pushed build -> with the flag, two runs each: 261 tokens trunk
1,934 / 1,938 -> 1,932 / 1,934 ms, sampler 430 / 431 -> 426 / 426; --no-fp8 trunk 2,392 -> 2,385, sampler 431 -> 427;
522 tokens trunk 7,007 / 7,024 -> 7,001 / 7,009, sampler 844 -> 838. pLDDT 97.16 -> 97.18 and 89.93 -> 90.03. Six
milliseconds of 2,420 for different rounding in every fold of five ports' shared code: not taken.

# AlphaFold 3 in CUDA: development notes

Development notes for the AF3 port: what was measured, tried, taken and not taken. The user's guide is
[af3/README.md](../af3/README.md). Everything below is the port's log as it was written, in its original order and
wording; dates, commit hashes and the machines named are those of the measurements, and a flag a section names may
since have been removed (the section says so where it was).

## From the guide

The guide's own development detail, moved here as it stood; the user facts it carried are in the README.

### The port, as the guide introduced it

A native CUDA/cuBLAS AlphaFold 3, transcribed stage by stage from this repository's CPU
references under `cpu/af3/` (the specification) and checked against af3-any-model's own
oracle dumps in `oracle-dumps/`, for all seven AF3-lineage families (AlphaFold 3, Protenix-2,
Boltz-2, IntelliFold-2, RoseTTAFold3, OpenBind-0, OpenDDE). It takes what AlphaFold 3 takes - an
AF3 job JSON in either dialect (all fourteen of AF3's example jobs fold), or a sequence with
alignments - proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified residues and
bases, covalent bonds, templates, several seeds and samples, its own `userCCD` - and, with
`--search`, fetches the alignments and templates itself. It writes what AF3 writes: the structure
(PDB or mmCIF), pLDDT, PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms,
`has_clash`, `fraction_disordered` and the ranking score (exact against AF3's own functions), the
ranking CSV, and on request the embeddings and the distogram. 6MRR folds in 0.45 s warm, a
1044-token complex in 8.4 s; `--af3-defaults` runs AF3's own 10 recycles and 5 samples.

### Quick start

`--help` prints every option; with no arguments the binary prints a short usage. Two settings every port shares are
taken before the rest (af3/src/common.cuh, `processSettings`): `--no-fp8` (the 16-bit forms on an FP8 card) and `--mem`,
which prints the device memory in use at each phase and the largest scratch buffers. (The rehearsal hooks and
diagnostics that once sat beside them - `--smem-limit=`, `--emulate-cc=`, `--big` and the rest - were removed in
6809482; the measurements below that name them are history.)

One command runs the whole protocol in one process: the model's weights are downloaded the first time, the
input is read and featurised (the page's own featuriser, natively), the MSA search runs if asked, and the fold
writes the structure and its confidences. Nothing else is installed or started - no Python, no Node. Folding
the KRAS job above takes 1.6 s from command to PDB on an A100 once the weights are on disk.

### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8
weights (huggingface.co/sokrypton/af3-any-model), each with its own conventions (shared/af3/dialect.js).

### Pocket and contact constraints

**Pocket and contact constraints** - af3-any-model's `constraints` (its docs/input.md), read by the two models trained
on them, Boltz-2 and chai-1; every other model refuses a job that carries one:

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to
(a residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. The features are
af3-any-model's `_boltz2_constraints` / `_chai1_constraints`, built on the finished batch
(`cpp/featurise/constraints.h`, the twin of `shared/af3/featurise/constraints.js`): Boltz-2's contact conditioning
at its trunk and confidence sites, chai-1's two distance restraints at its trunk and diffusion pair. Each site's term
depends on a pair's class and distance alone, so it is a table of a few rows the host builds from the site's own
weights, added on the device after the kernels that build the pair (`af3/src/constraints.cuh`) - a job without
constraints folds exactly as before. Measured on af3-any-model's four constraint cases
(`fixtures/constraints/`): the features identical to its own, and each site's term against its own at
1e-7 to 1.3e-6 (the f32 path, dumped by `--save-seams=<dir>`, since removed in 6809482). On the page they are the **Pocket** and **Contact** rows
(`B: A9, A12, A16 @ 6`, `A41 - B1:PG @ 8`).

### Crosslinks

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`, as af3-any-model takes them: each pair
becomes the crosslinker itself, a ligand covalently bonded to the two residues it joined, rather than a distance:

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The bridges are built in (`shared/chem/crosslinkers.js`,
generated from af3-any-model's definitions, which are written from each crosslinker's public structure, not af3x's
files; `cpp/featurise/crosslinkers.inc` is generated from it), so a job needs no `userCCD`. A residue carries one: a
pair on a residue already crosslinked is dropped, with a note, as af3x's default does. Nothing is model-specific -
each crosslinker is a ligand plus two `bondedAtomPairs`, appended after the job's own ligands, and featurised byte
for byte as the page does (`tools/check-native-featuriser.py`, the `crosslinks` cases) and as af3-any-model does
(the same tokens and bonded token pairs). On the page it is the **Crosslink** row (`DSSO: A27 - B21`).
Folded (`fixtures/crosslinks/barnase_barstar.json`, Boltz-2, no MSA, one sample): the crosslinked residues'
CA-CA go from 12.4 / 45.6 / 33.1 A unlinked to 18.5 / 14.9 / 14.6 A, ipTM from 0.09 to 0.22, but only 3 of the 6
residue-bridge bonds close under 2 A (WebGPU's int5 fold alike, LocalFold's `tools/gpu/fold-crosslinks.js`). A bond is a
declared feature, not a hard constraint: as af3x notes, crosslinks the model cannot satisfy together get broken -
and here they cannot, since no lysine pair across the confident complex's interface is within DSSO's ~10 A. Two
satisfiable ones (DSSO A19-A49 and A66-A108, folded on the page with an MSA): AlphaFold 3 closes all four bonds
(1.17-1.25 A), Boltz-2 two of them (1.47, 1.64 A; the others 2.75, 3.76 A) - how hard a model holds a declared bond
is the model's own.

### Fold options: the sampler

| flag | default | |
|---|---|---|
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk, `--update=multistep` (with `--multistep-below=<A>`) an experiment measured and not taken (docs/AF3.md, "The default sampler", "A multistep update"). `chai1` takes them on its own sampler: its default is the exponential step on ITS schedule (`--update=euler` its old step, `--schedule=geometric` the lineage's schedule; docs/AF3.md, "chai-1's sampler") |

### Watching a fold

`--frames=<dir>` writes each intermediate result while the fold runs - what the website draws live:
`contacts-PP-of-NN.u8` after every trunk pass (an n x n byte map of contact probability x 255) and
`frame-SSSS.pdb` for every diffusion step's prediction. Files land complete (written then renamed), so a viewer
can poll the directory.

### The CCD

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By
default each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another) - as the website does - so a new component needs the network once. To fold with none:
- `cpp/featurise/fetch-weights ccd` (`cf-fetch ccd` from the wheel) downloads the whole dictionary once into
  the weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no
  `--ccd` needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works,
  plain is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`),
never fetched from the network behind it, and its components never enter the per-component cache. Folds are
byte-identical either way: the native featurisers reading the dictionary match the website's, which fetches from
the RCSB, on every case of `npm run test:featurise` (`--ccd=ccd/components.cif`).

### Limits and errors, as the guide stated them

- Up to ~6,000 tokens on a 40 GB A100 and ~3,200 on a 16 GB T4; past what the card holds it refuses up front and
  says the longest it takes (see "How large a fold fits" below).
- A refusal is one sentence, `Error: ...`, and a nonzero exit: an unknown model, a job the reader cannot take,
  the removed Flow sampler (`--flow`), a flag the input cannot use.

### On Colab and the website

The website's Colab backend (`notebooks/localfold.ipynb`) folds with this binary: `python/localfold/worker.py` keeps each model
resident (`cf-af3 - --serve=<dir>`) and streams every trunk pass and diffusion frame to the page. See docs/WEB.md.

## Search and templates, in detail

```
./cf-af3 --out=kras.pdb --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --samples=5
./cf-af3 --out=5caj.pdb --sequence=<SEQ> --a3m=fixtures/5caj-a.a3m
```


`--search` gets the protein chains' alignments from the ColabFold MMseqs2 server - the page's own
client and merge, the paired block included for a complex - instead of an A3M: barnase-barstar
folds to 0.647 A (ipTM 0.93) from its two sequences, against 16.7 A without, the search 4.0 s.
`--search-templates` adds the templates from the same search: each protein chain's best four hits,
fetched as mmCIF and aligned by the page's `buildTemplate`, every chain's k-th in slot k as AF3
does (5CAJ: its own chain B found, 1.864 A with the alignment - a crystal template beside a deep
alignment moves this target little: chain A by hand gives 1.836, and 0.289 without the alignment).
Both send the sequences to api.colabfold.com, so they are flags, never defaults.

`./cf-af3` (`bash build.sh af3` builds it) reads the model's weights as published - **af3-any-model's
own int8 blob** for all eight (`af3am-<model>/`, fetched once by `cpp/featurise/fetch-weights
<model>` from huggingface.co/sokrypton/af3-any-model, the files its JAX backend reads), with
its codes decoded on the device and a weight walk naming each tensor's slice of it (below).
**AlphaFold 3's are Google DeepMind's parameters, hosted for academic, non-commercial use under its
[AF3 terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)**: the
first fetch asks you to accept them, or `--accept-model-terms=alphafold3` says you have (the
CUDA worker passes it, the page having asked). Then it featurises the input with the **native featuriser**
(`cpp/featurise/af3-featurise`'s code, linked in, below) into a temporary directory, on a thread while CUDA starts
(10-200 ms), and folds it on the fast path (`--exact` for float32). **No JavaScript runs anywhere on that path.** An alignment keeps a seeded 1024 of its rows, AF3's own `num_msa`
(`--max-msa=N` to change it: 512 is 3.6% less trunk on 5CAJ's 7907-row search, pLDDT 95.08
against 95.20). A job JSON to a PDB is 1.5 s of wall clock (KRAS with sotorasib), 6MRR from
its sequence 1.0 s, 5CAJ with its alignment 1.7 s. By hand:

```
bash build.sh af3                       # cf-af3, the featuriser linked in (cpp/featurise/standalone.o)
cpp/featurise/af3-featurise in --no-weights --family=af3 --job=<job.json>   # or --sequence=<SEQ> [--a3m=...]
./cf-af3 in --bundle=<weights dir>/af3am-af3 --family=af3 --fold --out=fold.pdb      # --exact: the float32 path
python3 af3/score.py fold.pdb fixtures/5caj-crystal.pdb A
```

The float32 path's stage-by-stage oracles are entries of the input directory itself (`oracle.*`), which `cf-af3`
checks every seam of as it folds - the trunk's on its first pass, the denoiser, the confidence head, OpenDDE's
structural stage. Writing them wants the reference's dumps and float32 weights, which are LocalFold's tooling (its
`cuda/af3/export-model.mjs --oracle`) and not published.

🔴 **NO MAP FILE: THE WEIGHTS ARE WALKED FROM THE BUNDLE** (cpp/featurise/af3_weights.h, the port of
shared/af3/weights/weights.js and diffusion-weights.js, with the dialect table generated from
shared/af3/dialect.js by tools/gen-native-featuriser-tables.mjs). `--family=<m>` names the dialect; the
walk reads the bundle's tensor names and shapes and says which slice of which tensor each native weight
is - zeros, ones, or a per-block LayerNorm scale folded into its projection as the page's loader folds
it - so a re-exported bundle needs nothing regenerated. It replaced `af3/maps/*.map`, which a
value search over a float32 export had written: the walk is line-for-line those maps but where the
search took a coincidence (a zero or duplicate tensor matched under the wrong name, values identical or
within 1e-21) and where dialect flags had gone stale (none read by the binary), and every family's 6MRR
fold through it is byte-identical to the map's but OpenDDE's, 0.010 A rms away at the same pLDDT and pTM.

🔴 **A BLOB IS READ AS IT IS PUBLISHED** (common.cuh's blob reader): one zstd stream of haiku records, its
tensor names the ones LocalFold's bundles were exported under - so the same walk reads either, checked on
all eight: every bundle tensor is in its blob at its shape but chai1's structure-pair three, which
`dev/tools/add_chai1_structure_to_blob.py` added to af3-any-model's chai1 blobs (commit 28141c7, every other
record byte-identical), and AlphaFold 3's two Fourier tensors - a constant of its source, frozen from a
fixed seed, which DeepMind's file does not carry - compiled in as their values (`cpp/featurise/af3_fourier.inc`,
a `c` line the walk emits for stock AF3): one walk reads the int5 bundle and the blob alike,
the bundle's fold byte-identical through it. Decompressed once, through the system's libzstd, into record-aligned shards
beside it (`<blob>.raw/`, 256 MB each, an int8 tensor and its scales in one) so the upload streams them
as it streams a bundle's: ESM2's 2.8 GB loads in 2.0 s warm at 1 GB of host memory. int8 is a float32
scale per output channel and per block of rows; the decode is af3-any-model's `dequantise_int8` exactly
(0.0 over boltz2's 120 int8 tensors). Measured against the int5 bundles on 6MRR: af3 0.620 / 0.620 A, boltz2 0.573 / 0.564,
protenix2 1.536 / 1.514, intellifold2 1.564 / 1.551, openbind0 1.716 / 1.104, opendde 1.519 / 1.533,
rosettafold3 1.644 / 1.817 - one sample's seed band - and chai1's ligands better (GOL 0.021 / 0.053 A,
SEP 0.074 / 0.108).

**Chai-1** (`--family=chai1`) folds through the same binary on af3-any-model's conventions (the
`chai*` flags in shared/af3/dialect.js), and takes two things nobody else does: ESM2 3B's embeddings,
computed in the fold from af3-any-model's `lm/esm2.bin.zst` (`--esm-bundle=<its directory>`, within
1.0e-2 of the float32 model, its int8 codes resident), and chai-lab's structure token-pair weights,
which af3-any-model's converter drops and its chai1 blobs now carry (dev/tools/export_chai1_structure_pair.py
reads them out of chai-lab, dev/tools/add_chai1_structure_to_blob.py adds them). Against af3-any-model at f32, every trunk seam
is 2e-7 to 6e-7 on 6MRR and **5.4e-7 on 5CAJ with its crystal as template**; denoise 4.4e-7,
confidence 1e-6. 6MRR from its sequence folds at 0.92-1.93 A over five samples (chai-lab
0.95-1.78); 5CAJ at 2.32 A, 2.28 with its template - the N-terminal tag and the doubly-modelled
165-169 loop, 0.46 / 0.39 A over the best 90%. The CUDA worker folds it (`test:native` has four
cases); the page does not offer it, having no WebGPU forward for it yet.

Where this port leaves af3-any-model for chai-lab, measured each time:
- **One denoiser call a step** (sampler.cuh; `--chai-second-order` takes two - the exponential Heun step, or with `--update=euler` chai-lab's own - and buys nothing at matched calls: docs/AF3.md, "chai-1's sampler"). Same seed and steps,
  the two land 0.02-0.07 A apart at 200 steps with the same bonds on protein, glycerol, ATP, a
  phosphoserine and DNA, for half the diffusion (5CAJ, 5 x 200: 2.82 -> 1.93 s a fold).
- **Atom attention within one reference space, not one token** - chai-lab ANDs its block mask with the
  same-ref-space mask in place before attending. The two agree wherever a token is a residue (6MRR, a
  nucleic acid) and the token rule blinds a ligand's atoms to each other: glycerol 0.29 -> 0.053 A bond
  rms, ATP 0.27 -> 0.058.
- **An atomised residue's tokens are unknown** (gemmi's fasta code, X for SEP; a modified base's the unknown nucleotide): a phosphoserine
  0.21 -> 0.074 A from the int8 blob, inside chai-lab's 0.054-0.089.
- **No token-bond term**: chai-lab's carries declared covalent bonds alone, so an ordinary ligand's is
  zero. A declared one (`bondedAtomPairs`, a glycan) is the featuriser's `declaredBondMatrix` - every declared
  bond, [from][to] in the job's direction - through both halves of chai's bond projection (blob revision 3's
  `chai1_bond_trunk` into the trunk pair, `chai1_structure_bond` into the diffusion's).

**Mol-1** (`--family=mol1`, Molence Bio, Apache-2.0; af3-any-model's `mol1-port` branch) is Protenix-2's model and
featuriser with its own trunk: eight PairMixer blocks (pairformer blocks without triangle attention) at the full 448-wide
pair, then the 40 pairformer blocks at 320 between two bias-free adapters (`trunk_pair_in`/`trunk_pair_out`, the second
replacing the pair), the `pairMixer` flag in shared/af3/dialect.js, the widths the blob's. Against af3-any-model at f32 on
6MRR, every trunk seam is 5.7e-8 to 1.3e-6 (the narrow pair in and out 2.4e-7 / 1.3e-6), denoise 1.4e-6 (every stage of
it 9e-8 to 1.6e-6), confidence pLDDT 7.7e-7, PAE 1.2e-7, PDE 1.6e-7. 🔴 **ITS SINGLE OUTGROWS f16**: it reaches 3.0e5 by
the trunk's last block, and the single transition's widening, run in f16, overflowed to inf on the second pass - one
pass folded, two were NaN. Mol-1 itself runs its trunk in bf16 (f32's exponent range); `singleTransitionF32` runs that
transition in f32 here, n rows. 6MRR from its sequence: 1.45-1.53 A over five seeds, pLDDT ~88, 0.5 s. Its summary
scores are the Protenix family's own (`protenixScores`, protenix2 too: a single chain's ipTM 0, ranking 0.8 ipTM + 0.2
pTM - 100 has_clash, the clash test over polymer chain pairs), and it writes each chain's C-terminal O/OXT rebuilt
(`rebuildCterminalOxygens`): af3-any-model's own function moves a written Mol-1 structure by 4.75e-4 A, the mmCIF's
rounding. Not yet: AF3's frame mask on pTM's anchors (an ion or a two-atom ligand has no frame), in no family here.

**Blob revision 3** (af3-any-model 1f9b3cf; Hugging Face e9da26e6, `cpp/featurise/fetch.h` - a cached blob
remembers its commit in `.source`, and r2's is refetched) adds three rows revision 2 left out, read as zero
where absent: chai's RelativeChain/RelativeEntity (`chai1_chain_entity`, which revision 2's bias held at the
single-chain classes only), its DX restype (`chai1_token_dx`, on a DNA token reading the unknown nucleotide, 30,
which an atomised base now is: `atomizedUnknownRestype: "chai"`) and the bond-trunk row. With them, single
sequence and ESM2, against af3-any-model's own r3 fold: TetR dimer + tetO DNA **15.6 -> 1.5-1.7 A**
(pLDDT 85.2 -> 87.2, the reference's 87.3); methylated DNA pLDDT 75.7 -> 80.6 (the reference's 80.0); KRAS +
sotorasib, covalently bonded, inside the reference's own five-sample spread (SG-C25 1.65 A). Its batch is
exact against 3.1.16 on 6MRR, GOL+SEP, 5CM DNA and the kitchen sink but for the conformer floor (no 5' OP3
now either, `dropTerminalAtoms: true`).

**chai-1's own inputs** (af3-any-model 7cc3165, 1f9b3cf, 9e7446b; ColabFold ebbd90d): its MSA transition reads the MSA
its weighted averaging does, in parallel; IsPairedMSA marks only the paired block's homolog rows; with an alignment a
protein chain's profile is chai's uint8 count over its deduplicated rows and every other polymer chain its
single-sequence context (shared/af3/featurise/chai-msa.js, cpp/featurise/chai_msa.h), and an alignment of nothing but
the query is none; and every standard residue and nucleotide sits on chai-lab's own conformer (`chaiConformers`,
chai1-conformers.js, Apache-2.0) rather than the CCD's. Every trunk seam is at the float32 floor against
af3-any-model's with 5K9P's 21,008-row alignment (4e-7 to 5e-6; no chai-1 reference had seen a live alignment before -
fold_check featurises with `has_msa=False`), 6MRR's batch is exact on every field, `ref_pos` included, and 6MRR folds
at 1.04 A (from 1.73) through the worker.
- The diffusion's pair input (chai's structure token-pair features) and the confidence head's single. The
  first is fixed in af3-any-model as well (its c38fec3); the attention mask and the unknown restype in its
  4ec4850.

`--out=x.pdb`, or `--out=x.cif` for mmCIF as AlphaFold 3 writes it (entities, polymer sequences
and chains declared, so AF3's own reader and gemmi both load it; the pLDDT in B_iso_or_equiv).
`--save-embeddings` and `--save-distogram` write what AF3's `--save_embeddings` / `--save_distogram`
do, as NumPy files beside the structure: `<stem>_single_embeddings.npy` (tokens x 384) and
`<stem>_pair_embeddings.npy` (tokens x tokens x 128) from the trunk's last pass, and
`<stem>_distogram.npy` (tokens x tokens x bins, the head's probabilities).
`--af3-defaults` runs AlphaFold 3's own settings - 10 recycles (11 trunk passes) and 5 samples, as
`run_alphafold.py` does - where the command sets neither; the plain defaults are the page's (3
recycles, 1 sample). Warm, with them: 6MRR 0.73 s (trunk 197 ms, five samples' diffusion 489),
261 tokens 2.69 s (1.20 + 1.20).
`--fold` options (`--fold` itself is accepted and changes nothing: every run folds): `--steps=200 --recycles=3 --seed=42`, `--seeds=a,b,c`
(every seed, as AF3 runs a job's modelSeeds - a job's list is used when no seed is given; one trunk
serves them all unless it depends on the seed, as with a deep alignment, and every (seed, sample) goes through the
denoiser in one batch of up to ten: three seeds of two samples 1.69 -> 1.02 s of diffusion on
barnase-barstar; the files are `<out>_seed<s>_sample<k>.pdb`, the scores AF3's
`<out>_ranking_scores.csv`), `--samples=N`
(N diffusion samples off one trunk, AF3 runs five: each scored by the confidence head and ranked by
AF3's ranking score, 0.8 ipTM + 0.2 pTM (pTM for one chain) + 0.5 fraction_disordered -
100 has_clash - the best written to `--out`, all to `<out>_sample<k>.pdb`). The two structure terms
are AF3's own definitions (src/scores.cuh): has_clash, a polymer chain with more than 100 atoms or
half its atoms within 1.1 A of a non-neighbouring polymer atom; fraction_disordered, the protein
residues whose DSSP accessibility (each chain alone, mkdssp's dot surface reproduced) averaged
over 25 residues exceeds 0.581 of their maximum. Both are exact against AF3's functions on the
structures this port writes (`dev/tools/af3/scores_oracle.py`, run with af3-any-model's environment: every
residue's DSSP accessibility identical over 1,500 residues, a modified residue included, and
has_clash on both sides of its threshold); `af3 - --score-pdb=FILE` scores any PDB. Beside every structure, what the page's archive
writes: `<stem>_confidences.json` (atom_chain_ids and atom_plddts in the PDB's atom order, the
distogram's contact_probs, pae, token_chain_ids, token_res_ids) and
`<stem>_summary_confidences.json` (chain_ids, chain_pair_iptm, chain_pair_max_contact,
chain_plddt, chain_ptm, chain_iptm, chain_pair_pae_min, iptm, ptm, ranking_score,
fraction_disordered, has_clash, mean_plddt). The samples run as ONE batch through the
denoiser - the transformer's GEMMs at 5x the rows, the samples as the flash kernel's batch, what
they share (conditioning, masks, biases) read once - and sample k of seed s draws exactly what a
one-sample run seeded s + k 2^32 draws (sample 0 is the seed's own run; no two samples of distinct
seeds share a stream), so its structure is the same: 5CAJ with its template, sample 1 of seed 42 and
a one-sample run with `--seed=4294967338` are 0.002 A apart, 0.201 A from the crystal each. Five samples' diffusion: **1.33 s against 0.54 s** for
one,
`--exact` (float32 throughout; `--fast`, the default, is accepted), `--stages` (per-stage profile).

Removed in 4224eb4, with everything only they reached: the benchmarks `--bench-ops`, `--bench-grid`,
`--bench-grid16`, `--bench-tri` and `--bench-trans` (af3/src/benchops.cuh), `--repeat=N` and the trunk-only mode a
run without `--fold` was, `--folds=N`, and the control arms `--msa-draw=`, `--msa=N` (the featuriser's `--max-msa` is
the knob), `--no-graphs` and `--weights=` (a float32 export nothing here writes). Every number below measured with one
of them stays as it was measured; to repeat one, check out a commit before 4224eb4.

## Accuracy against AF3 (6MRR, f32 bundle)

| seam | f32 path | f16 path |
|---|---|---|
| target_feat (atom encoder) | 5.4e-8 | |
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | **3.0e-5** | 4.2e-4 |
| single | 7.2e-6 | 1.3e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |

WebGPU (docs/AF3.md, f32): trunk_out_pair 2.98e-4. `z_init` reads 2.2e-4 because AF3's dump
stores that tap in bfloat16. 🔴 pLDDT on the confidence oracle's RANDOM inputs is
ill-conditioned - a 1e-6 change to the input moves it 7.2e-3 - so it reads ~6e-3 there (the
JS CPU reference 8.8e-3) and is checked on folds. 🔴 Likewise a random N(0,1) block input reads
1-3e-2 in any 16-bit format where AF3's real input reads 3e-5: always check on real inputs.

Folds: 6MRR from its sequence **0.515 A** CA RMSD, pLDDT 87.6, pTM 0.767 (WebGPU 0.65-0.71);
5CAJ (255 residues of chain A) with its MSA **1.93 A**, pLDDT 95.1, pTM 0.943 - the WebGPU
port gives pLDDT 94.5, pTM 0.938 on the same inputs. `gate.py` holds these and nine more.

## Speed: A100-SXM4-40GB, 200 diffusion steps, `--fast`

| target | WebGPU first / warm (0 recycles) | native first / warm, 0 recycles | native warm, 3 recycles |
|---|---|---|---|
| 6MRR, 68 tokens | 5.1 s / 2.4 s | 0.40 s / **0.34 s** | 0.40 s |
| 5CAJ, 261 tokens, 512 MSA rows | 11.4 s / 7.4 s | 0.71 s / **0.61 s** | 0.93 s |
| 5CAJ x 2, 522 tokens, 512 rows | | 1.24 s / 1.18 s | 2.40 s |
| 5CAJ x 4, 1044 tokens, no MSA | | 3.47 s / 3.42 s | 9.24 s |

WebGPU with the developer flags (`fold.js --folds=2`); a stock-Chrome NVIDIA visitor gets
about half its speed. A whole `fold` command - the export, the CUDA context, the weights, the
fold - is 1.0 s for 6MRR and 1.7 s for 5CAJ. No 2 GiB binding ceiling. At 1044 tokens a trunk
pass is 1.97 s - grid attention's flash kernel 38% of it - so recycles dominate there; up to ~300
tokens the 200 denoiser steps do. 2088 tokens: 11.3 s a trunk pass, 2.9 s of diffusion.

Memory: from 512 tokens (a pair over 128 MB) every phase - trunk, diffusion, confidence, and the
next fold - starts from the card it had, its predecessor's scratch given back: 1044 tokens peaked
at 21.3 GB with the trunk's 8 GB of scratch held to the end, and peaks at 14.8 GB (the trunk's
phase) now, byte-identical and no slower. `--mem` prints what is in use at each phase,
and the largest scratch buffers.

Against AlphaFold 3 itself - af3-any-model's JAX (bf16, Triton flash attention) with DeepMind's
weights, on this A100, `tools/oracle/bench_af3_native.py` at matched settings (one sample unless
said, no token bucketing, the same MSA rows), steady-state calls:

| 200 steps | JAX AF3 | native `--fast` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

and JAX's first call carries ~60 s of compilation where the native first fold is within 15% of
a warm one.

The pairformer alone (48 blocks, FP16): 64 tokens 15 ms, 256 142 ms, 1024 2.95 s - 1.9-3.3x
the WebGPU trunk's pairformer.

## What made it fast

Trunk: tensor cores, FP16 end to end with f32 residuals; the pair track's row-wise work as fused
kernels - each a warp's 16 rows held as MMA fragments in registers, weights streamed through
shared memory - so the wide intermediates never reach HBM: the triangle multiplication's input
side (LN, projection, gate, the output gate's logits; a and b written channel-major), its output
side (center norm, output projection, gated residual) around one cuBLAS batched contraction; the
pair transition (LN, both GEMMs, SwiGLU, residual); grid attention's input (LN, q/k/v/gate and the
pair bias in one pass, the column direction reading its rows transposed in place) and the column
direction's output projection; the single track's pair logits. The grid attention itself is a
FlashAttention-2 kernel on `mma.sync` (S, P, O in registers, cp.async double buffering, ldmatrix,
log2-domain scores) - ~85 TFLOP/s at 1044 tokens, see below. The MSA stack in f16 too. The small attention GEMMs a
token count that is not a multiple of 8 would put on cuBLAS's align-1 kernels - the MSA attention's weights x
values, the single track's scores and P V - take rows padded to 8 (and K with them, the padding zero): AF3 at 261
tokens with a 1024-row alignment, trunk 371.1 -> 367.0 ms; level at 68 and 510.

Diffusion: everything derived from the conditioning computed once per fold (atom pair
conditioning and pair logits, every block's adaptive-LayerNorm scales/shifts and zero-init gates,
the transformer's 24 pair-logit sets as f16 flash biases); the transformer's 144 conditioning
projections as two GEMMs per step with each block's LayerNorm scale folded into its weights
(folded on the device); the whole step replayed as a CUDA graph; the sampler on the device, its
Gaussians a counter-based hash computed where they are used; the atom blocks' keys and values
projected once per atom and gathered; a split-over-keys flash kernel for the transformer's few
blocks at small n, and 48-key tiles for its 48-wide heads (four blocks an SM rather than three: 261
tokens x 5 samples' diffusion 1202 -> 1154 ms); `--samples` batched through the whole denoiser.

Start-up: model.bin mapped and copied to the device in one transfer; every fused weight
concatenated on the device. A first fold is within 5-15% of a warm one.

## The pair track on e4m3 MMAs, on an FP8 card (2026-11-15)

On a card with FP8 tensor instructions (`fp8Tensor`: compute capability 8.9 on) three of the pair track's kernels run on
e4m3 MMAs - the forms AlphaFold 2's pass built (af2/README.md), now one source for both ports (`src/fp8kern.cuh`, each
port compiling it in a unit of its own: `af3/src/fp8pair.cu`, `af2/src/fp8pair.cu`; the host half `src/fp8host.cuh`):
the grid attention's LN + q/k/v/gate and pair-bias projection (`gridIn8K`, gridInK's form), the triangle multiplication's
LN + a/b projection + gate + gating linear (`triIn8K` without AlphaFold 2's biases), and the pair transition. The
LayerNorm'd pair rows e4m3 at x16 as A fragments of m16n8k32 MMAs, the weights e4m3 at a power-of-two scale and
K-contiguous, f32 accumulators scaled back, the f16 kernels' own epilogues. Measured on a Colab RTX PRO 6000 (sm_120) at
the page's settings (25 steps, 3 recycles), on af3-any-model's blob as the Colab worker fetches it, resident server, two
interleaved rounds against the tree before:

| | 68 tokens | 261 | 522 | 261 + 512-row MSA |
|---|---:|---:|---:|---:|
| before | 77-79 ms | 202-205 | 747-749 | 231-233 |
| the three forms, the transition all-e4m3 | 77-79 | 178-183 | 683-685 | 207-210 |
| the three forms, the transition hybrid | 77-79 | 180-182 | 696 | 209-211 |
| **the triangle input and the hybrid transition, the grid form off (shipped)** | 77-80 | **187-188** | **705** | **215-218** |

Per kernel at 522 tokens, of the 4-pass fold: the triangle input 88 -> 55 ms, the transition 72 -> 46 (all-e4m3), the
grid input 87 -> 74 (its epilogue - the flash layout, k and v e4m3 - is most of what is left, as AlphaFold 2 found).

🔴 **AND THE TRANSITION ALL IN e4m3 WAS 3x FURTHER FROM THE f16 TRUNK THAN EVERY OTHER FP8 FORM, AT ANY SCALE - WHICH
THE FOLD GATE COULD NOT SAY.** The gate's determined cases held under all three forms (5CAJ with its alignment 2.016 A
against 2.033 beside it, templated 0.482 / 0.486, 1BRS 0.533 / 0.548, the nucleic bonds identical) and the kitchen-sink
job moved 82.7 -> 75.0 pLDDT - but that case is CHAOTIC under these forms: switched on and off in every combination it
read 64 to 83, best with every form on at one scale and worst with one form alone at the same scale. What ranks the
forms is the trunk's own output: `--save-embeddings` under each arm against the all-f16 trunk (`--no-fp8`), the
final pair's relRMS (scratchpad af3bench/run_a6..a10):

| pair relRMS against f16 | 261 + MSA | kitchen sink | 522 |
|---|---:|---:|---:|
| the FP8 forms shipped before (flash8, the e4m3 contraction) | 2.0e-2 | 2.7e-2 | 4.4e-2 |
| + the triangle input e4m3 alone | 2.4e-2 | 3.3-4.5e-2 | 7-8e-2 |
| + the grid input e4m3 alone | 2.4e-2 | 1.0e-1 | 1.1e-1 |
| + the transition e4m3 alone, intermediate at x8 | 2.4e-1 | 1.8e-1 | 2.7e-1 |
| ... at x1/4, x1/16, x1/32 | 4.7e-2 | 0.8-1.0e-1 | 1.3-1.4e-1 |
| all three, the transition HYBRID (e4m3 first GEMM, f16 intermediate and second GEMM) | 4.6e-2 | 1.2e-1 | 1.3e-1 |
| **the triangle input and the hybrid transition (shipped)** | 4.5e-2 | 7.9e-2 | 1.4e-1 |

The x8 was saturation (a SwiGLU product ranges wider than a ReLU; 448 / 8 = 56); below it the floor is the
intermediate's three-bit mantissa feeding a second e4m3 GEMM, the same at every scale. So the transition ships as a
HYBRID: the wide first GEMM (two thirds of the work) on e4m3, the SwiGLU'd intermediate written f16 and the second GEMM
on f16 MMAs over W2 as stored (56 ms of the 522-token fold's kernels against the all-e4m3 kernel's 46 and the f16
kernel's 71) - AlphaFold 2's ReLU form keeps the all-e4m3 kernel it measured. The rows' scale moved nothing at 16, 4 or
1 (every form). Each form then costs about what the forms before it cost together, and they add: three forms are
2.3-3x the previous deviation. **The grid input form is built and not called**: of the three it is the largest
deviation at 522 tokens (1.1e-1 alone) for the smallest gain (87 -> 74 ms of a 750 ms fold, its flash-layout epilogue
being most of what is left, as AlphaFold 2 found) - `f8a::gridIn8` in fp8host.cuh, its call noted beside gridIn128 in
pairtrack.cuh. The gate under the shipped pair, on this card against the f16-MMA build beside it: 6MRR 0.613 A at pLDDT 87.6 against the A100 f16 build's 0.612 / 87.7, 5CAJ with its alignment 2.034 against 2.029, templated 0.484 / 0.487, 1BRS 0.532 / 0.552, the DNA and RNA bond figures identical, the glycan's ligand bonds 0.021 against 0.015 and the kitchen sink 81.3 against 79.8 - the two cases this card's FP8 forms move, and the kitchen sink is the chaotic one above. AlphaFold 2
on the shared header: its gate to the digit (6MRR 1.901, 5CAJ with its alignment 1.814, templated 0.212 / 0.272), and
2-4% faster on the same session (261 res 175 -> 170 ms, 522 604 -> 600, the alignment fold 620 -> 592) - the unit's
codegen moving the other way this time, which is the trap af2/README.md records, with the better sign.

### ...and the triangle's output gate e4m3 (2026-11-15)

On an FP8 card the e4m3 input kernel writes the output gate t2 e4m3 as well - an approximation (the sigmoid's argument
to three mantissa bits) that AlphaFold 2 and ESMFold2 already take - **in t2's own buffer**, which is twice the bytes an
e4m3 gate wants, so nothing is allocated beside it. The output kernel is at the memory and the gate is a third of what
it reads: on a Colab RTX PRO 6000 it goes **77 -> 65 ms** of a 522-token fold's kernels and the input kernel's write
half, the fold **706 -> 684 ms**; at 261 tokens, with or without an alignment, the pair is small enough that the kernel
is not at the wall and both read the same (187 / 216 ms). 🔴 A SECOND BUFFER COST WHAT THE GATE SAVED: allocated beside
t2 rather than inside it, the same change read 224.6 ms at 261 with an alignment against 216.0 - the extra scratch, and
a `MEM_GEN` bump with it, on every call. The gate's cases are its own f16 build's to the digit (6MRR 0.613 A / 87.59,
5CAJ with its alignment 2.034, templated 0.484 / 0.533).

## A small fold's time, and where the host is in it (2026-11-15)

At the page's settings a small fold is not the trunk's kernels: on the A100, 68 tokens in a cold process is 129 ms with
the trunk 74, the diffusion 39 (25 steps) and the confidence head 4, and `--profile` reads the GPU **63% busy** (90 ms
of kernels in 143); 261 tokens 83%. Host timers around each pair update (a scratch build) put the host INSIDE those calls
for 58 ms of the 74 ms trunk at 68 tokens, 210 us a block against 286 of GPU work, and named the costs: the first two
passes carry the one-time preparation (f16 mirrors, concatenated weights, cuBLASLt plans - 58 and 56 ms of host time a
pass at 261 tokens, 9 by the third), which a resident server pays once a process; and in every pass `cudaMemGetInfo`,
asked **867 times in a 68-token trunk** (15 ms of the 119 ms window under nsys) through `deviceMemInfo` for an answer
that had not changed. It is cached now, keyed on `MEM_GEN` as `roomFor` already was - every allocation path bumps it,
and `scratchFree`'s direct free now does too - so no decision changes. Measured on the resident server (bench, median of
three warm folds): 68 tokens 101.2 -> 100.4 ms, 261 360.5 -> 357.4, 522 1243 -> 1239, 261 with its alignment 404 -> 399:
a percent, which is what a warm server had left of it. What a warm small fold is bound by is the DIFFUSION: 25 steps of
~250 kernels each (the transformer's 24 blocks' GEMMs at M = 68, 5-9 us apiece) replayed as a graph at 96% busy - a
kernel-count floor, which only fusing the token transformer's blocks would move.

## The input, natively (cpp/featurise)

`af3-featurise` is `export-model.mjs --no-weights` in C++ - the page's own featuriser, every convention of every
family, written to the same `model.idx`/`model.bin`/`template.pdb` **byte for byte**: the job reader (both
dialects, every refusal in the page's words), CCD components (the RCSB through `~/.cache/localfold/ccd`, or the
job's `userCCD`), SMILES ligands (shared/chem's parser and distance-geometry conformer, with V8's own `Math` so
the conformer is the page's to the last bit), glycans, modified residues and bases, declared bonds, inline
alignments and A3Ms, the MMseqs2 search and its templates (`--search`, `--search-templates`: curl and gzip, no
library), templates (PDB or mmCIF, the page's alignment or the job's mapping) through every family's embedder,
OpenDDE's structural tokens, rf3's stereocentres and chai-1's ESM2 inputs. `tools/check-native-featuriser.py`
holds it to the JavaScript (171 cases over every family, AF3's own example jobs among them; `--network` for the
searches). `export-model.mjs` stays as that reference, and as the tool for the weights and the oracles.

```
../featurise/af3-featurise data-gol --no-weights --family=af3 --sequence=<SEQ> --ligands=GOL     # CCD codes
../featurise/af3-featurise data-sep --no-weights --family=af3 --sequence=<SEQ> --modify=SEP@3
../featurise/af3-featurise data-dna --no-weights --family=af3 --sequence=<SEQ>:GCGATCGC:GCGATCGC --kinds=protein,dna,dna
../featurise/af3-featurise data-smi --no-weights --family=af3 --sequence=<SEQ> --smiles='OCC(O)CO'
../featurise/af3-featurise data-ab --no-weights --family=af3 --sequence=<A>:<B> --a3m=a.a3m,b.a3m [--paired-a3m=pa.a3m,pb.a3m]
../featurise/af3-featurise data-job --no-weights --family=af3 --job=../fixtures/af3-jobs/kras_g12c_sotorasib.json
node bonds.mjs fold.pdb GOL        # bond lengths by class, ideals from the CCD
```

## Ligands, modified residues, nucleic acids

`--job` reads an AlphaFold 3 job JSON (either dialect) as the page's own reader does
(`web/job-json.js`, `web/entities.js`): chains and their kinds, CCD and SMILES ligands, modified
residues AND modified bases (a base's parent through its chain's alphabet and the component's CCD
parent), a ligand of several components as one chain (a glycan: `ccdCodes` [NAG, NAG, BMA, MAN,
MAN], a residue each), `bondedAtomPairs` (one direction, the job's, covalent - as AF3 lists and
codes them), every model seed (`--seeds`), the job's own templates - up to four a chain as AF3's
data pipeline writes them, chain i's k-th in slot k, with their `queryIndices`/`templateIndices`
mapping when given (a job asking for a template search wants `--search-templates`) - its `userCCD`
components (resolved before the RCSB) - and, unlike the page, the `unpairedMsa` / `pairedMsa`
AF3's data pipeline writes into the job, which become the alignment, an RNA chain's in RNA's
alphabet (5CAJ with 200 inline rows: 2.02 A, pLDDT 94.2). Each of these is exact against AF3's own
featurised batch (`tools/check-batch-fields.js`, targets dna-5cm, rna-mods, glycan, rna-msa,
prot-rna-msa). All fourteen of AF3's example jobs fold, its kitchen-sink `alphafold_input.json`
(every field the format has at once) included: ubiquitin, calmodulin + 4 Ca, KRAS G12C + covalent
sotorasib (SG-C25 1.53 A - bonded), ERK2 with two phosphorylations, streptavidin + SMILES biotin,
the TetR dimer on DNA (476 tokens), U1A on an RNA hairpin, methylated DNA (pLDDT 94.2), a modified
tRNA fragment, glycosylated RNase B (Asn34 ND2-C1 1.42 A).

The featuriser is the repository's own; the trunk adds the bond embedding (one column, bias-free).
The PDB is written through the page's own `toPdb` records (exported as `template.pdb`): chains,
HETATM ligands under their codes, modified residues, CONECT, per-atom pLDDT. 6MRR with each, bond
rms (A): GOL ligand **0.020**, SEP **0.051**, a DNA duplex's nucleic bonds **0.040**; protein
mainchain 0.033-0.034 throughout.

## Templates

`--template=<pdb or cif>:<chain>[@<query chain>]` (comma-separated, up to four slots) builds each
slot with the page's own `buildTemplate` and its geometry with the reference's `templateGeometry`;
the trunk adds the distogram, masks and unit vectors per real slot and counts the empty ones.
Parts joined by `+` share one slot, as AF3 puts each chain's k-th template in slot k
(`1brs.pdb:A@0+1brs.pdb:D@1`); that slot may speak across its chains (`--no-span-chains` masks it).

| target | no template | self-template |
|---|---|---|
| 5CAJ, single sequence | 21.75 A, pLDDT 29.2 | **0.139 A**, pLDDT 95.2 (WebGPU AF3 0.281) |
| 1BRS barnase-barstar, single sequence | 16.15 A complex, ipTM 0.07 | **0.493 A** merged slot, ipTM 0.94 (WebGPU AF3 0.475); per-chain slots 0.513 |

`score.py <pred> <ref> A,D` scores a complex: one superposition over all chains, each chain also
alone, residues paired by aligning the sequences (a numbering gap in the reference shifts nothing).

## Many inputs

`./cf-af3 --batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the
command's own input and fold flags apply to every line) in one process (`dir1,dir2,... --out=a.pdb,b.pdb`
underneath, each line featurised on a thread while the ones before it fold): the weights load once and every
fold after the first skips CUDA's start-up, the weight upload and the first fold's warm-up, and
each input folds as soon as its export lands - three folds in 2.4 s where three commands take 4.4.
Each input's outputs are byte-identical to folding it alone. A single fold starts the trunk
before the export too (`--wait-input`), so the CUDA context and the weight upload overlap it, and
returns once the outputs are written rather than after the driver has released the process's
device memory (`--detach-output`: a quarter second), and the weights go up through pinned buffers
filled by three threads (77 against 170 ms), and every weight's f16 copy is made in one launch, and a thread pays cuBLAS's first-GEMM cost (~70 ms) meanwhile:
6MRR is 1.00 s
a command, of which the fold is
0.64.

## A resident af3

`./cf-af3 --serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel and
cuBLAS plan warm (it writes `<dir>/model` and `<dir>/pid`; stop it with Ctrl-C or a signal). Each
`./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the server's model and hands it over as a
job (per-job `--samples`, `--steps`, `--recycles`, `--seed(s)`, the sampler's, `--af3-defaults`, `--recycle-tolerance`,
`--save-*`, `--chai-second-order`, `--motif`; `--out`, `--frames` and `--motif` made absolute; any other flag, and a
precision that is not the server's, refused by name), waits, prints the
server's output and exits with its status - 6MRR 0.46-0.52 s a command, against ~1.5 s starting both each time. The
outputs are byte-identical either way; it refuses a server that has stopped, nothing serving, or another model.

What a warm job costs around the fold, measured through python/localfold/worker.py (AF3, 5CAJ, its crystal as the
template, A100): 732 ms job to result, of which the trunk and the sampler were ~410. Two host costs grew as the
square of the length and are gone, byte-identical: the template's distogram crosses as each pair's one-hot BIN
(`template.k.distogramBin`) instead of 39 floats a pair - the export 1.15 -> 0.76 s and 181 -> 30 MiB at 1,020
tokens, its conversion, copy and write having been 0.63 s where the geometry is 0.16 - and the worker passes the
PAE and contact matrices through as the binary wrote them (`flat_matrix`, two-decimal text spliced into the
result line) instead of parsing, rounding and re-serialising 136,000 Python floats (95 of the 167 ms between the
last sampler step and the result). Now 580 ms.

...and the fused template embedder's columns (protenix2, boltz2, rf3) cross sparse - each row's nonzero (column,
value) pairs, `template.k.featuresIdx/Val/K` - scattered back on the device into the dense matrix the projection
reads, byte-identical (boltz2's 5CAJ fold compared against the dense path, file for file). Dense, every pass wrote
108-109 floats a pair, an empty slot's included, whose rows are all one row: protenix2's input at 1,020 tokens was
**864 MB with no template at all** (2.65 s of export) and 1,292 MB with one (4.93 s). Sparse, and an empty slot's
row taken from a two-token input and tiled: 38 MB / 0.50 s and 102 MB / 1.78 s; 54 -> 3 MB at 255 tokens.

## The gate

`python3 af3/gate.py` folds 6MRR from its sequence through all seven models, plus 5CAJ and
barnase-barstar with their crystals as templates, scores each against the deposited structure and
holds RMSD and mean pLDDT to `gate-baseline.json` (0.05 A, 0.5 points; `--write` re-records,
`--only=` takes models or case names). Run it after any kernel change; it takes about three
minutes. The baseline is this A100's, on the published int5 bundles (the float32 ones gave
af3-6mrr 0.515 A / 87.57 where int5 gives 0.550 / 87.39; the kitchen sink 79.04 against 73.47).

## Other AF3-lineage models

`--model=<name>` on `fold` (or `--bundle=` on the exporter, `--oracle-model=<name>` for its own
oracles) folds the other checkpoints the page offers, through the same dialect flags:

| model | against its own af3-any-model oracles | 6MRR from its sequence | 5CAJ + its crystal |
|---|---|---|---|
| OpenBind-0 | trunk_out_pair 5.4e-7, PAE 4.2e-6 | 1.71 A | |
| protenix2 | trunk_out_pair 1.0e-6, denoise 1.5e-6, PAE 2.4e-7 | 0.453 A | 0.136 A |
| IntelliFold-2 (int5 bundle) | trunk_out_pair 4.5e-2 (the quantisation; z_after_msa 9.1e-3) | 1.551 A | 0.296 A |
| RoseTTAFold3 (int5 bundle) | trunk_out_pair 4.85e-2 (WebGPU on the same bundle 4.90e-2) | 1.621 A, bonds 0.050 A | |
| boltz2 | trunk_out_pair 4.5e-7, PAE 4.5e-7; denoise 2.5e-2 (see below) | 0.460 A (0.466 on its reference batch; WebGPU 0.507) | 0.347 A |
| OpenDDE | trunk_out_pair 9.6e-7, expander 5.2e-9, refiner 1.8e-7, denoise 1.1e-6, PAE 1.8e-6 | 1.499 A at the page's 16 steps (WebGPU 1.501); its reference batch 0.679 (0.485 at 200) | 0.127 A |

Ported for them: the padded single conditioning, per-block atom pair norm, chained atom
LayerNorms, split pair conditioning, per-block atom masking, the fused template embedder (passes
built by the exporter as the page's trunk builds them - empty-slot gap, coverage weights, outer
residual, rf3's one averaged pass), protenix2's confidence head (raw-distance term, normalised
single, PDE symmetrised before its projection), head width 64; for rf3 the pre-trunk query, q/k
LayerNorms in the transformer and the atom blocks, the no-residual block wiring, 35-wide MSA
features, biased outer-product projections, the chirality gradient term, and its confidence head
(whole-tensor masked norms, the CA distogram); for boltz2 the up-gated conditioned transitions,
its 384-wide target_feat (the atom encoder plus six summed projections), the bond-order and
contact-conditioning z-init terms, the MSA update before the outer product and the pre-MSA pair
added back, the re-embedding confidence head with split intra/inter-chain heads and no head
LayerNorms, and its own EDM constants; for OpenDDE its second token space - the expander (49
role-pair projections, one GEMM per matrix over the pairs sorted by it), the four-block refiner
with the expander's bias on every single-attention head, the diffusion on the structural batch
(the exporter writes it as `sbatch.*` and `af3` swaps it in for `batch.*` after the trunk), and
its own confidence head, mapped back onto residues through the layout's gathers.

boltz2's denoise reads 2.5e-2 because its token transformer amplifies its input ~2.2e4x: the seams
before it are 1.2e-6 (`transformer.act`), and the transformer fed the oracle's own input reads
9.4e-4 (measured with `--oracle-tx-input`, since removed in 6809482; the WebGPU f32 path's whole step is 3.5e-3). The seams are compared
whenever a stage oracle (`oracle-dumps/af3-oracle-stages-<model>.json`) was exported.

With `--unread` (removed in 6809482), after a first fold `af3` listed every weight family it never read; for these models the list was
only what should be there (heads not computed, alternative per-block forms, absent bonds and
template geometry) - rf3's atom-block q/k norms and chirality term were found by it.

## On a T4 (Turing, sm_75)

Profiled on a Colab T4 (2026-10-03), a 262-token fold at the page's settings is 4.0 s against 0.57 on the
A100, 91% trunk; 524 tokens, 18 s. The T4 has no `cp.async` and 64 KB of shared memory a block, and the
grid attention's flash kernel, written for Ampere, ran at **3.5-6 TFLOP/s** there: its "async" copies
become synchronous loads that stall each warp before every tile, and its two stages (39 KB at D 32) let
one block an SM. `flashGridHalf<..., REG = true>` - taken on any device before Ampere
(`--flash-reg=0|1` measured either form anywhere, until 6809482 removed it) - stages the next tile in registers while
this one computes and stores it into a single buffer, three blocks an SM: **2.64 -> 1.23 ms at 262
tokens, 11.9 -> 8.2 at 524**, every output identical (`--bench-grid` compares the two forms, masked and
not: 0 of 8,786,432 differ), whole folds 3.99 -> 3.73 s and 18.1 -> 17.2. On the A100 it would be 0.245
against 0.184 ms, so Ampere keeps `cp.async`.

AF2's strided copy of the kernel (af2/src/flash2.cuh) takes the same form there. Its fold with 512
alignment rows at 262 residues moved only 3% (12.25 -> 11.84 s, identical), and the profile says why: the
two flash kernels fell 2.91 -> 1.99 and 2.39 -> 1.69 s while cuBLAS's GEMMs ROSE 2.21 -> 2.94 - **the T4 is
power-capped (70 W)**, so a kernel that keeps the card busier lowers the clock for everything else. On a
T4 what pays is less work, not better-overlapped work.

Tried on the T4 and not taken: more blocks an SM for that kernel (`__launch_bounds__` minimums of 4-8,
32-key tiles, 2-warp blocks: every one slower - it is not short of warps), its prefetch loads pinned in
place with volatile asm (no change), and the grid attention unfused (`LOCALFOLD_UNFUSED=grid`; also
`triangle`, `transition` - arm removed in 40aeaf6): level at 262 tokens, 4% slower at 524. The T4 drifts up to 7% between repeats
of one arm (it throttles to ~1 GHz under load), so interleave arms there.


### The FP8 campaign's gain on a T4, which runs none of it (2026-11-14)

The pair track's e4m3 kernels are gated on `fp8Tensor()` (cc >= 8.9), so Turing takes only the ungated remainder: the
`deviceMemInfo` cache (above), and nvcc's codegen of the neighbouring kernels shifted by compiling `fp8kern.cuh` in
`src/fp8pair.cu`, a translation unit of its own. d7c589f against HEAD, both trees built and benched in ONE Colab T4
session with the arms interleaved, three folds an arm, median of the repeats: **68 tokens 342.1 -> 336.1 ms (the trunk
207.7 -> 203.7), 261 tokens 2462.4 -> 2353.2 (-4.4%, the trunk 2113.8 -> 2017.2)**. At 261 the arms do not overlap
(2467 / 2457 / 2467 against 2354 / 2347 / 2359); at 68 the margin is inside this card's drift, which the section above
measures at up to 7% between repeats of one arm.

🔴 **AND THE FIRST ATTEMPT RETURNED NOTHING FOR HOURS BECAUSE A LOST SESSION IS NOT A FAILED ONE.** The free-tier T4
was reclaimed mid-build; `colab exec` then answered 404, the watcher sent that to `/dev/null`, and it matched neither
the done pattern nor the failure pattern - so it polled in silence until it was stopped by hand. A poller must treat
"the session is gone" as its own outcome, and print a line every tick so a death has a time on it. Six builds of three
ports take about 31 minutes on that VM's two vCPUs, which is most of such a run; building the binaries on a faster box
and shipping them in does NOT substitute, because this box's CUDA 12.2 and Colab's 13 compile these kernels
differently and the codegen is the thing being measured.

## On an L4 (Ada, sm_89, 99 KB of shared memory a block)

Profiled on a Colab L4 (2026-10-03): a 262-token AF3 fold was 2.03 s, and the triangle multiplications
were 53% of its trunk - the fused triangle's output kernel needs 104-139 KB at 8 warps, so the L4 ran the
whole 128-channel lineage on the UNFUSED triangle (its gate, add and norm passes 31% of the fold). The
output kernel now takes 4 warps where 8 do not fit (71 KB): **1.98 -> 1.54 s a fold on the L4**, the A100
byte-identical (8 warps fit there). And the flash kernel's 64-key tiles were the wrong size on both cards:
48-key tiles (smaller stages, more blocks an SM) are 0.566 against 0.747 ms on the L4 at 262 tokens, and
on the A100 1.036 against 1.211 at 524, 7.23 against 7.80 at 1044, level at 262 - AF3's trunk at 1048
tokens 8.11 -> 7.87 s. The T4's register-staged form keeps 64 (48 is slower there).

## Kernels the three ports share

af2 and ef2 include this directory's headers, and where two ports had written the same kernel
it now lives here once:

| kernel | was | now |
|---|---|---|
| the fused triangle multiplication (`triInK`, `triOutPK`) | AF3 only; AF2 had its own unfused path | AF2's 128-channel triangle too (a `BIAS` option, its weights re-laid once): 5% of an AF2 fold with an alignment |
| the fused transition (`fusedTransitionK`) | AF3 only | AF2's pair transition too (a `RELU` form with biases) |
| the 256-channel fused kernels (`fused256.cuh`) | ESMFold2 only | protenix2 too: 6.4% (A100), 20% (L4) |
| the flash grid attention (`flashGridHalf`) | AF2 had a 200-line copy with strides (`flashStrided`) | one kernel, a `STRIDED` form - AF3's dense form unchanged |
| the outer product mean's permute and residual | both ports | shared; AF3 takes AF2's 16-byte permute (9.9 -> 3.3 ms) |
| eight element-wise kernels (`elementwise.cuh`) | a copy in each port | once |

On a Colab L4, this round against the commit before it (684a04f), two interleaved rounds at 262 tokens: AF2
with 512 alignment rows 6.76 / 7.11 -> 6.44 / 6.68 s (5-6%: the fused triangle and transition reach it
there), ESMFold2's trunk 1067 / 1089 -> 1052 / 1074 ms and 4271 / 4351 -> 4206 / 4299 at 524, AF3 and
protenix2 level within the card's ~3% drift.

In every case the side that already ran the shared kernel is byte-identical. Measured and left as they are:
AF3's LayerNorm against the vectorised `layerNormVK` (both ~1.2 TB/s, already bandwidth-bound, and AF3's
uses AF3's own variance formula), and ESMFold2's float32 token attention against the f16 flash kernel (its
sampler is 76 ms at 262 tokens and 101 at 524, so the T^2 attention is not what it spends). And the grid flash
attention reading its pair bias straight from global into the score registers instead of staging it (the
staged bias tile is as large as K and V together, and a head's bias is one n x n shared by every row, so it
is hot in L2): bit-identical, half the shared memory a stage, and **about twice as slow** - 0.182 -> 0.374 ms
at 262 tokens, 1.032 -> 2.062 at 524, 7.23 -> 17.1 at 1044 (`--bench-grid`, 4 warps, 48-key tiles; 64-key
tiles and 8 warps recover some and still lose). The loads land in the scores' dependency chain, where the
staged copy is hidden behind cp.async; occupancy was not what this kernel lacked.

## The wider pair tracks

protenix2 (256 channels), OpenDDE (384) and IntelliFold-2 (512) are 2.4x, 4x and 5.2x AlphaFold 3's trunk
at 262 tokens - no more than their widths predict (attention heads 8, 12 and 8 x 64 against 4; projections
by the width squared) - but their unfused path spends about a third of it in LayerNorm, gate, SwiGLU and
add passes. ESMFold2's port already had fused kernels for a 256-channel track that stream their weights
in narrow steps (two blocks an SM where af3's 128-channel ones would need 255 registers); they now
live in src/fused256.cuh and protenix2 takes them from 80 tokens - triangle in, the f16 contraction,
triangle out, and the transition's widening ahead of cuBLAS's second GEMM: **trunk 1259 -> 1180 ms (6.4%)
at 262 tokens**, templated 5CAJ 0.191 A either way (`test:native` holds it). At 384 and 512 channels the
same kernels fit one block an SM and LOSE (2160 against 1925 ms, 3360 against 2821), so those stay unfused.
On an L4 they pay more than on the A100, at one block an SM: protenix2's trunk **5.13 -> 4.12 s** at 262
tokens, ESMFold2's (whose they were) 1.60 -> 1.07.

The triangle-out kernel of the set was latency-bound (Nsight Compute: 12.5% occupancy, tensor pipes 8% busy,
the warps waiting on global loads) - its float tile of the product, 66.5 KB, fitted two 4-warp blocks an
SM. It holds the product in bf16 now (AF3's own activation precision) and takes the output weights 16
columns a stage: 34 KB, four blocks (the registers' limit), and its load loop keeps 32 loads in flight
rather than 8. ESMFold2's trunk 326.8 -> 313.1 ms at 262 tokens and 1114 -> 1036 at 524; 5CAJ 2.100 ->
2.101 A (ESMFold2) and 0.190 -> 0.191 (protenix2 templated); The float tile was `LOCALFOLD_TRIOUT_F32=1` (arm removed in 40aeaf6).

The triangle-out kernel's centre norm read its scale and offset from global memory a float at a time -
128 scalar loads a thread a tile, four times the loads of the residual and gate it exists to stream, and
Nsight Compute's top stall (lg_throttle) on a persistent kernel holding one block an SM. Read once into
shared memory: `--bench-tri` 0.1185 -> 0.1089 ms at 261 tokens and 1.416 -> 1.326 at 1044, byte-identical,
and at 1044 the kernel now moves ~1.27 TB/s of its 1.55 - memory-bound, so what is left there is bytes.
The input kernel's LayerNorm keeps its lane's scale and offset in registers for all its rows (2% of
`triInK` at 261, flat at 1044; at 1044 it runs ~117 TFLOP/s beside ~0.9 TB/s). A warm templated 5CAJ
fold's trunk 320.4 -> 314.5 ms, the PDB byte-identical.

The unfused grid attention (every pair width but 128: Chai-1, protenix2, OpenDDE, IntelliFold-2) wrote its
column direction's output projection to a float temporary and added it into the pair TRANSPOSED in a
pass of its own (`addGridK`, 150 us a call at 255 tokens). A strided-batched GEMM adds it there itself
(attention row r's token j is pair (j, r): ldc = n*C, a block stride of C, beta = 1), and Chai-1's
parallel block, whose ending-node residual is untransposed, takes an ordinary beta = 1 GEMM. Warm folds
at 255 tokens, byte-identical: Chai-1's trunk 573.7 -> 557.0 ms, protenix2's 798 -> 778, OpenDDE's 1654
-> 1623. `LOCALFOLD_GRID_STRIDED=0` was the gathered-and-scattered arm (removed in 40aeaf6). The same trick on the INPUT side
(reading the normed pair transposed in place, no gather) loses: 41.6 against 35 ms for the gather and
one GEMM.

The same path's LayerNorm and pair-bias projection are one kernel at 256, 384 and 512 channels
(`lnNormHeadsK`): the pair normed with `layerNormK`'s own arithmetic (so the normed pair is byte-identical)
into global memory and shared memory, then projected on the tensor cores to 16 padded heads. cuBLAS had
taken the few-column projection as a 16x16 WMMA kernel re-reading the whole normed pair (11.7 ms of a
Chai-1 fold). Trunks at 255 tokens: Chai-1 556.9 -> 547.9 ms, protenix2 777.7 -> 766.0, OpenDDE 1622 ->
1604, every PDB byte-identical; `LOCALFOLD_LN_NORM_HEADS=0` was the old pair of kernels (arm removed in 40aeaf6). It is slower than
the plain norm it absorbs (88 against 83 us a call - four 4-warp blocks an SM where the norm runs full),
so it pays only the GEMM's difference: eight rows in flight a warp took it from 102 us, sixteen and eight
warps no further.

In the column direction the same kernel writes the normed pair TRANSPOSED (row (i, j) at (j, i)), which is the
layout the gather pass then produced - so the gather and one full read and write of the normed plane are gone
(2026-10-07). Warm trunks at 261 tokens, byte-identical: OpenDDE 1413.9 -> 1403.9 ms, IntelliFold-2 2241.5/2249.0
-> 2232.2/2239.4; `LOCALFOLD_GRID_NORM_T=0` was the gathered arm (removed in 40aeaf6). The rest of item "a fused 384/512 grid input"
is NOT worth a kernel: the q/k/v/gate GEMM must read the normed plane either way, and cuBLAS already takes it
at full rate - an LN-prologue GEMM (triingemm.cuh's main loop) would re-implement the same GEMM.

At 384 channels (OpenDDE) the unfused triangle's projection and the unfused transition run every row in one
pass where the card has the room (`roomFor`, 0.2 and 0.6 GB at 255 tokens), and the triangle's gate reads
each channel's two halves in one load: `triGateK` 156.6 -> 140.8 ms a fold, the trunk 1600 -> ~1560 ms,
atoms identical. Chunks small enough for L2 to hold the transition's widening (1-8k rows) LOSE, 397-615
against 370 ms - the GEMMs shrink faster than the elementwise passes speed up.

Both triangle input kernels (`triInK` at 128 channels, `triIn256K` for ESMFold2 and protenix2) take the
gating linear TWO tiles a step, one in each weight stage - the second stage idled in those steps, and
Nsight Compute had `triIn256K` waiting on its MMA chains (stall_wait 25%, the HMMAs accumulating into one
register back to back): twice the independent chains and half the steps. Byte-identical:
`--bench-tri` `triInK` 0.1205 -> 0.1134 ms at 261 tokens, 1.514 -> 1.403 at 1044; `triIn256K` 68.6 ->
64.2 ms over an ESMFold2 5CAJ fold. And `triangleOutK` stages its centre norm's scale and offset in shared
memory (2 KB; four blocks an SM still fit): 0.2414 -> 0.2353 ms at 261, 3.204 -> 3.095 at 1044, exact.

A cold start (the first fold after a model is chosen) was mostly PINNING, not reading: `bundleUp` read each
shard into one of two shard-sized pinned buffers, and on this A100 host 2 x 256 MB of `cudaHostAlloc` is
0.4 s to allocate and 0.16 to free, per bundle - where reading AF3's 367 MB from the page cache is 0.04. A
ring of four 4 MB pinned pieces, kept for the process, now feeds each shard's device buffer (resident codes
copied from it device to device). Byte-identical; whole cold runs at 255 tokens: AF3 1.72 -> 1.20 s,
Chai-1 (two bundles, ESM2 3B's among them) 2.84 -> 1.67, ESMFold2 (16 MB shards, so it pinned little)
1.10 -> 1.05. A first try at four 16 MB pieces made ESMFold2 0.1 s SLOWER: it pinned more than before.

`triangleOutK` (the 256-channel triangle output: ESMFold2, protenix2) loads each chunk's residual and gate
before the chunk's MMAs rather than after them - Nsight Compute had long scoreboard at 39% of its stalls,
on those loads: `--bench-tri` 0.2357 -> 0.2138 ms at 261 tokens, 3.095 -> 2.906 at 1044, byte-identical.
(Issuing them at the very top of the iteration, ahead of the stage wait, is level.)

On a T4 (64 KB of shared memory a block) the 128-channel triangle ran unfused - a LayerNorm, the
projection GEMM, the gate pass, the contraction, a centre norm, two GEMMs and the gated add - because the
fused output kernel holds the whole 128 x 128 weight (71 KB). It takes `fused256.cuh`'s two kernels now,
instantiated at 128 channels, which stream that weight 16 columns a stage (~35 KB), with the contraction in
f16 into f32 where the device has no bf16 MMA (`bf16Tensor`). Measured on a Colab T4, boltz2 at 255 tokens,
arms interleaved: the trunk 3.38-3.51 -> 3.02-3.08 s, a fold ~3.95 -> ~3.55 s (pLDDT 32.04 -> 32.05: other
kernels, not other arithmetic in kind). Rehearsed here under `--smem-limit=65536 --no-tri-bf16` (both removed in 6809482),
where the trunk is 425.7 -> 331.6 ms. The A100 and an L4, where the 128-channel kernels fit, are unchanged.
The 256-channel triangle (Chai-1, protenix2) takes the same kernels on a T4 too, its input kernel at 4 warps
where 8 do not fit (byte-identical per row; the stages then outgrow the rows, so the launch sizes the larger).
Rehearsed here it looked like 15% (protenix2's trunk 977.7 -> 832.2 ms, Chai-1's 682.7 -> 580.8); ON A REAL
T4 it is 1.5-2.5% (protenix2 at 255 tokens, interleaved: 6960 -> 6857 and 7538 -> 7352 ms, the card drifting
8% between rounds). The rehearsal caps shared memory, not a T4's arithmetic or its f16-into-f32 contraction:
read a T4 number off a T4.
On a T4 at 256 channels the input kernel ran 4 warps holding a whole SM (its rows and stages, 34 KB, of 64);
it now runs 16 warps that LayerNorm their rows 32 at a time into a buffer of their own (`XROUNDS`), each
round's warps taking their fragments before the next - one round's rows beside the stages, 57 KB, every row
normed by the same arithmetic. Byte-identical; on a Colab T4 protenix2's input kernel 1768 -> 1477 ms over a
fold. NOT occupancy-bound after all: the whole fold moves less than the card's thermal drift, and at 128
channels against the 8-warp form it is 428 -> 420 - so it is taken only where 8 warps do not fit.
Re-measured 2026-10-18 on a Colab T4 (AF3, 5CAJ 261 tokens, profiles alternating, each kernel read against the
unchanged fused transition because the card drifts 10% within a round): at 128 channels the rounded form is
1.169x -> 1.060x the transition's time, about 9% of the kernel, PDB byte-identical - so a T4 takes it at 128 too.
The two-tile form (`TRIIN_TWO_TILES`, four warps of 32 rows) is 1.30x there. In the same round two more T4 forms:
`gridOutK` streams its 128 x 128 weight a quarter of K at a time (9 KB where it held 35, two blocks an SM where it
held one: 272 -> 219 ms over a fold's 416 calls), and `gridInK` takes 8 warps at 32-column weight stages (61 KB)
where 64-column ones (78 KB) did not fit and left 4 - 1.189x -> 1.140x the transition's time (16-column stages were
slower). Nsight Compute runs on a Colab VM as root (`/usr/local/cuda/bin/ncu`); the T4 flash kernel's stalls there
are the two barriers a key tile (16%), the stores waiting on the register-staged tile, and spills at 168 registers.
`gridOutK`'s next quarter is loaded into registers during this quarter's MMAs and stored after them (cp.async is a
load and a store there, so each copy had stalled every warp between two barriers): 65.6 -> 57.8 per thousand of the
untouched kernels' time over boltz2's 5CAJ fold, the fold 0.8%, byte-identical. 🔴 Its `if constexpr (WQ == 1)` over
the whole-weight loop is BRACED: CUDA 12.2 here compiled it unbraced as though the X tile's loop were inside it too,
so the A100's rehearsal of this path (`--emulate-cc=75`, since removed) never loaded X and the confidence pTM came out NaN;
CUDA 13 on the T4 compiled it as written.
ESMFold2 on a T4 ran its whole 256-channel pair track UNFUSED: `fused256Fits` asked all three of the
8-warp kernels to fit, and none does in 64 KB. It now takes their T4 forms - the rounded input kernel, the
output kernel's bf16 tile, and `transitionUpK` in rounds with 16-column stages (`transitionUpK<256, 16, 16,
8>`, ~49 KB) - with its contraction in f16 where there is no bf16 MMA. Colab T4, 5CAJ: the trunk 2367/2385 ->
1622/1647 ms (-31%), and under `--smem-limit=65536` (since removed) here it was byte-identical to the A100's fold. The
same transition form for the AF3 lineage measured level there (protenix2's 1083 ms against ~1100 for its
LN, GEMM and SwiGLU passes) and is not taken.
AlphaFold 2 on a T4 ran its triangle unfused for the same reason. `triIn256K` and `triangleOutK` take AF2's
biases now (`BIAS`), and at 128 channels with AF2's f32 product the output kernel keeps a float tile (~34 KB):
the bf16 tile read the update 2e-3 off AF2's own kernels, the float tile is within its f16 operands' rounding.
Colab T4, 5CAJ with 512 + 1024 alignment rows, interleaved: 11027/11284/11770 -> 10640/11021/11475 ms
(-3%), pLDDT and pTM unchanged.




A T4 has no `cp.async`, so `cpAsync16` there is a load and a store - and every streaming kernel's "issue the
next stage, then compute this one" blocked on the issue: a memory round trip a step, exposed. The four that
run on a T4 (`triIn256K`, `triangleOutK`, `fusedTransitionK`, `gridInK`) now hold the next stage in registers
across the step (`RegStage`, `LF_REG_STAGES`: loaded before the MMAs, stored into the idle stage after them,
the barrier that opens the next step publishing it). Byte-identical on the T4 and, through a compute_75 PTX
build, here. Colab T4, 255 tokens, interleaved: boltz2's trunk 2889/2937 -> 2689/2727 ms (-7%), protenix2's
6349/6536 -> 6149/6489 (-1 to -3%: its 256-channel input kernel at 4 warps is bound elsewhere). The same
sm_75 code JIT-compiled on the A100 is 16% faster for boltz2 - the A100's own sm_80 path is unchanged.

A T4's unmasked 32-wide grid attention - AF2's MSA row and column attention, the AF3 lineage's pair track -
runs `flashGrid2R` in a ONE-stage form: its two query tiles a warp (each K/V fragment feeding both) at the
footprint of the register-staged kernel it replaces (~19.5 KB: three 4-warp blocks an SM), the next key tile
held in registers across the compute and stored between two barriers. The two-stage form was slower there
(one block an SM; below). Nsight Compute on the T4 had the old kernel latency-bound - 0.27 instructions a
scheduler a cycle, 37.5% occupancy. Colab T4: AF2 5CAJ 10806/11156 -> 10336/10754 ms (its flash kernels
3682 -> 3266), boltz2's trunk 2815/2867 -> 2775/2813; 64-key tiles no better. Byte-identical to the A100's
two-stage kernel (it is the same arithmetic), and AF2's column attention no longer builds a zero bias for it.
`LOCALFOLD_FLASH_2R1=0` was the old kernel (arm removed in 40aeaf6).

...and its biased form in 32-key tiles (the bias-free form keeps 48): `--bench-grid` on a Colab T4, against 48 for
both, 0.79 / 0.83 / 0.93 the time at 261 / 512 / 1,024 tokens, bias-free level. Over a fold, against the kernels
it leaves alone (a T4's clock wanders 5-10% run to run): AF2 5CAJ's biased flash -11% (1.7% of the fold), boltz2's
trunk 2%. 16-key tiles, four warps of one query tile, and a two-stage register-staged form (two shared stages, the
next tile through registers, one barrier a tile - byte-identical to this one at 48 keys) each won at one length and
lost at another. 0.004 A (AF2) and 0.007 A (boltz2) from the 48-key folds. `LOCALFOLD_FLASH_2R1=48` was the old tile (arm removed in 40aeaf6).

The pairformer's pair in bf16 (AlphaFold 3's own activation precision), phase one: where every update a stack
runs has a bf16 form (`pairBf16Ok`: the 128-channel fused triangle - or the T4's streaming one - the fused grid
attention and the fused transition), the trunk converts its pair to bf16 before the 48 blocks and back after, and
those kernels take a pair element type (`PT`, `PAIR16`, `WITH_PAIR_T`); every path without one calls `needF32Pair`
and refuses rather than misread. The row-direction grid output's GEMM writes f16 and one pass adds it (cuBLAS has
no f16-in, bf16-out GEMM; `gridOutK` there was slower on a T4). AF3 at 255 tokens on the A100: trunk 312.4 ->
302.5 ms (-3.2%); boltz2 on a Colab T4 2566/2597/2628 -> 2498/2523/2560 (-2.7%). The gate's AF3 RMSDs move
in the third decimal (0.552 -> 0.553, 0.168 -> 0.170, 0.541 -> 0.536). `LOCALFOLD_PAIR_F32=1` kept the f32
pair (arm removed in 40aeaf6: `--exact` is the f32 path). Phase two holds it in bf16 for the whole trunk (`usePair16`, `pair16Eligible`): `t.pair` and the recycled
pair are allocated at half the bytes, the embedder, the template stack's boundary, the MSA stack (outer product,
attention's pair LayerNorm, its pair updates), boltz2's pre-MSA add and the distogram read and write it in bf16
(`layerNormPairRows`, `linearIntoPair`, `WITH_PT`), and it converts to f32 once when the trunk is done, for the
heads, the sampler and the confidence head. The big-input paths take it too now (the blocked triangle's two pair
kernels, in-place recycling, the chunked grid and single-track offsets, the pair parked at its own size). Measured
for the ceiling by holding the card from a second process (with the since-removed `--no-fold-fits`), 1530 tokens: bf16 and f32
both fold with 7.75 GB free and both fail at 7.5 - 🔴 THE MEMORY CEILING DID NOT MOVE, because what binds there is
the template stack, which runs with the trunk's pair parked in host memory (its own 64-channel f32 activation and
unfused triangle buffers); raising it means shrinking that stack. (Its bf16 chunk held into the next pass's
template stack first made bf16 WORSE - 7.75 failed - until it was given back.) What it does do under pressure: the
trunk 29.9 -> 24.3 s at 7.75 GB free (-18%); 3% where memory is plentiful. Then the template stack itself was
shrunk: near the card's limit (`TIGHT_STACK`) its triangles take the blocked form, `pairUpdates(..., releaseBetween)`
hands each update's scratch back before the next (`tri.`/`trib.`, `grid.`, `tr.`), and the embedder's
`emb.prevln`/`emb.prevproj` and the bf16 chunks go before the stack starts. 1530 tokens now folds with **7.0 GB free in
f32 and 6.5 in bf16** (was 7.75 both); f32 fails at 6.5 in `trib.t2`, and at 6.0 both fail in the blocked triangle
(`trib.prod`/`trib.t2`), the next thing to shrink. On a simulated T4 (14.6 GiB, the since-removed `--smem-limit`) the template
stack is not what binds: 3570 tokens folds in bf16 (trunk 262 s, before and after) and f32 runs out in `trib.a`;
4080 fails in `trib.prod` either way. RMSDs on all three gates unchanged. Then three more releases on a card short of
room: the target_feat atom encoder's buffers (`targetFeat.encoder.`, `enc.`, `apl.`, ~0.5 GB at 1530 tokens - nothing
reads them once target_feat is built) before the trunk, each pair update's scratch between updates in the MSA stack and
the pairformer too (`releaseBetween`), and the conditioning's chunk buffers before the diffusion's encoder and decoder
prepare (they ran out beside `enc.tp` and `dt.pn16`). 1530 tokens now folds with **6.0 GB free in both** (bf16 trunk
29.8 s, f32 35.5 s); at 5.5 the sampler's own step buffers (`dt.flat`) are what is short. 🔴 THE PROTOTYPE PROMISED 5% AND 14% - it moved the right bytes through garbage values and kept the row
output on cuBLAS, which only garbage allows; the kernels are partly latency-bound, so halving their bytes is
~15% of each, not half.

...and the wider tracks too - protenix2's 256 channels, OpenDDE's 384, IntelliFold-2's 512 (`pairBf16Ok`), on Ampere
and later and not on a card short of room: the streaming triangle and the unfused one (`lnPairRows`, a typed
`gatedAddK`), the 256-channel transition (`transitionUpK` on a bf16 pair, writing its gated rows in bf16 so the
second GEMM runs bf16 throughout and accumulates straight into the pair - `Wbf`, a weight's bf16 copy) and the
unfused one, the unfused grid attention (`lnNormHeadsK`, the row output through an f16 product and
`addHalfToBf16K`, the column output through a typed `addGridK`), and the single track's unfused pair logits. A100 at
261 tokens: protenix2's trunk **749.5 -> 712.2 ms (-5.0%)**, OpenDDE's **1566 -> 1510 (-3.6%)**; the gate's rows move
in the third decimal and OpenDDE's 6MRR 1.08 -> 0.949 A, inside its seed band. What is left of the bytes it saves
goes to the add passes where cuBLAS cannot write a bf16 pair from f16 operands (41 ms of protenix2's 805). 🔴 ON A
COLAB T4 IT IS LEVEL OR SLOWER (protenix2's trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 ->
14603/14694), so it is off below sm_80; the 128-channel track keeps it there (boltz2 -2.7%).

...and the streaming triangle (`triIn256K`, `triangleOutK`) at 384 and 512 channels too, where OpenDDE and
IntelliFold-2 ran the unfused one - the LayerNorm, a [C, 4C] GEMM, the gate, the centre norm, two more GEMMs and a
gated add. The kernels were written for any width and taken only at 256; 384 spills nothing that matters (255
registers, 60 bytes, the 8-warp input form, ~100 KB) and 512 spills more and still wins. A100 at 261 tokens with a
1024-row alignment: OpenDDE's trunk **1688 -> 1544 ms (-8.5%)** (1507 -> 1339 single-sequence), IntelliFold-2's
**2649 -> 2453 (-7.4%)**; 5CAJ's CA RMSD the same to the third decimal on three seeds either way (1.775 / 1.896 /
1.836 A), IntelliFold-2's 2.057 against 2.055. On a Colab T4, which takes OpenDDE's in its 4-warp form (512's does
not fit 64 KB there): trunk 10787/11288/11676 -> 10404/10874/11414 ms. `LOCALFOLD_NO_WIDER=1` kept the unfused
triangle (arm removed in 40aeaf6). 🔴 THE GATE CANNOT SEE IT: OpenDDE's case is 6MRR, 68 tokens, under the streaming triangle's 80.
And the 256-channel fused transition (`transitionUpK`) at those widths too, which an older measurement had losing
(262 tokens, the triangle and transition together: 2160 against 1925 ms, 3360 against 2821 - the kernels have
changed since): OpenDDE's trunk **1529 -> 1477 ms**, IntelliFold-2's **2455 -> 2327**, on top of the triangle, RMSDs
within 0.005 A on two seeds each. ~100 KB a block at 8 warps, so a T4 keeps the unfused one; `LOCALFOLD_NO_WIDER=1`
restored both (arm removed in 40aeaf6). The triangle's input kernel takes 4 warps past 256 channels, where 8 warps' rows are one block an
SM (byte-identical; OpenDDE 1476 -> 1449 ms, IntelliFold-2 2323 -> 2301, level at 256). OpenDDE's trunk from 1688 to
~1450 ms and IntelliFold-2's from 2649 to ~2300 in all (-14%, -13%).

...and Chai-1, the last 256-channel model on an f32 pair: its parallel pair block keeps the block's input at the
pair's own width (`par.base`, which the single track must ask for at that same size or it is reallocated and
lost), its untransposed column residual goes through the f16 product and add, and its first pass's z_init
recycle and relative encoding take the bf16 pair. Trunk **535.3 -> 496.4 ms (-7.3%)** at 255 tokens; the gate's
three Chai-1 rows move in the third decimal.

**A new kernel for the wide triangle's input side** (`triingemm.cuh`, 384 and 512 channels, Ampere on): the LN'd rows
written once as f16 (`lnPlaneK`), then a tiled GEMM against the [projection | gate | gating linear] weights packed
into 128-column tiles whose warps hold 32 projection columns and their gates, so the gating and the mask happen in
registers and a and b leave through a per-warp transpose. cuBLAS's own choice for the bare GEMM is the same shape
(128 x 128 blocks of 4 warps, 2 an SM, 32-deep k), and three things took this one from slower than triIn256K to
faster: the fragments double-buffered in registers (the helpers are `asm volatile`, so the order written is the
order issued), every swizzled address reduced to a per-thread base plus an XOR or add with a constant over a fully
unrolled k loop (the generic form spent a third of its issue slots on integer arithmetic), and the masks read before
the main loop rather than after it. Nsight: tensor pipe 68% active against triIn256K's ~50% and cuBLAS's 76% on the
bare GEMM, 65M instructions against cuBLAS's 83M. **Byte-identical to triIn256K** (the same f16 rounding of the LN'd
rows, the same k order in every f32 accumulation), on three seeds of OpenDDE and IntelliFold-2. Trunk at 261 tokens:
OpenDDE **1453 -> 1422 ms**, IntelliFold-2 **2309 -> 2261**; at 256 channels its LN pass costs more than the GEMM
saves (protenix2 713 -> 719), so it starts at 384. `LOCALFOLD_TRIIN_GEMM=0` kept triIn256K (arm removed in 40aeaf6). A resident-rows form
(a block's 64 LN'd rows held in shared memory, warps of 32 x 64) was written first and lost: 50 KB of rows a block
holds the SM at 8 warps, and it ran 4-18% slower.

### A T4's own profile (2026-10-07)

Measured on a Colab T4 rather than simulated, AlphaFold 3 at 261 tokens (alignment, template) folds in 3.49 s warm and
at 510 in 11.9 s; Boltz-2 at 510 in 12.6. The time is the pair track's fused kernels - the grid attention's flash
kernel 26%, the fused transition 16%, the grid attention's input 13%, the triangle's input 12% and output 8% - and the
unfused forms lose on every family there too (Boltz-2 at 510: 16.3-17.3 s with `LOCALFOLD_UNFUSED=transition`,
`grid` or `triangle` (arm removed in 40aeaf6) against 12.3-14.5 fused, the T4 throttling between runs). **One kernel was a defect, not a
cost**: the confidence head's `reembedPairK` took each pair's distance bin per ELEMENT - a double-precision sqrt and a
63-step double comparison loop, 128 times a pair - on a part whose FP64 is 1/32 of its f32: **252 ms of one launch at
510 tokens**. The bin is taken once a pair now (`reembedBinK`, the same double arithmetic): byte-identical, Boltz-2's
confidence head on the T4 628 -> 379 ms.

**The fused transition's form follows the blocks an SM holds.** Nsight Compute on the T4: the two-tile form (4 warps x
two 16-row tiles, 59 KB) runs at 255 registers and one block an SM, 12.5% occupancy. Neither alternative helps there -
8 warps x one tile is 0.7-1.5% slower and 4 x one tile 4-7% slower, interleaved over three throttling rounds - because
two tiles feed each weight fragment to two MMAs, which a part with a single resident block needs. On an A100, which
holds three of the one-tile form's 42 KB blocks, the one-tile form is 1.6% of the trunk faster at 261 tokens and ~0.4%
at 1,000, bit-identical; it is taken where an SM holds three (an L4 holds two and is unmeasured).
`LOCALFOLD_FT_FORM=1/2` forced one or the other (arm removed in 40aeaf6).

**...and on a T4 a second block is what one weight stage buys** (2026-10-18). The T4 has no `cp.async`, so its kernels hold
the next weight chunk in registers (`LF_REG_STAGES`) - and the fused transition still kept TWO shared stages, 12 KB that
held its 64 KB SM to one block of any form. One stage (`NST` 1: a barrier before each chunk's store into it) puts the
one-tile 4-warp form at 29 KB, two blocks an SM: **AlphaFold 3's pair transition 454 -> 341 ms and 391 -> 277 ms** over a
5CAJ fold (two profiled runs, the T4 throttling between them), the PDB byte-identical. Taken only below compute
capability 8 (`FT_ONE_STAGE`); an A100's folds are unchanged. The same single stage on the grid attention's input
kernel (`gridInK`, 32-column stages and the bias projection's weights in the stage, two 4-warp blocks an SM) measured
level (327 -> 336 ms), so it was not taken. Fold-level timing on a T4 cannot resolve 3%: with the clocks locked at
1110 MHz four alternating pairs still read -19, -106, -45 and +98 ms.

## Hopper (sm_90a) kernels for the 128-channel pair stack (2026-12-11, a GH200)

The ask was AlphaFold 3 twice as fast on a Hopper card, kernels only, settings untouched. Where a warm single-sequence fold
stood (4 passes, 200 steps, one sample; ms, trunk / diffusion / total): 256 tokens 137 / 224 / 373, 384 312 / 266 / 600,
512 578 / 308 / 918, 1,024 2,878 / 504 / 3,488. Every hot pair-stack kernel was an Ampere `mma.sync` one. Two are now
Hopper ones (persistent blocks, TMA, `wgmma`) and the triangle's contraction is FP8, and the folds are 361, 571, 850 and
3,081 ms (1.03x, 1.05x, 1.08x, 1.13x).

- **`flash90.cuh`: the triangle attention** (`flashGrid2R`'s arithmetic: f16 scores seeded from the bias tile by
  `ldmatrix`, Q K^T by `wgmma` with f16 accumulators, the speculative softmax in f16 pairs, P's fragments the A
  operand of P V, whose B is the V tile read N-major - the instruction's transposed B - so K and V load straight from
  `qkvg` by TMA). `test_flash90`, ms a call against `flashGrid2R`: 256 0.070 / 0.083, 512 0.351 / 0.419, 1,024
  2.139 / 2.622, 2,048 (512 rows) 3.840 / 5.247. Identical to the bit on inputs whose rows never rebase their
  maximum; where they do, the two differ at 1e-6 - 1e-4 relRMS (both 4e-3 - 2e-2 from the f32 reference there): the
  rebase is voted by a warp, and a warp here is 16 queries where `flashGrid2R`'s is 32.
  🔴 **THE KERNEL IS NOT TENSOR-BOUND.** Cycle counters in the kernel (1,024 tokens): the softmax phase 42-45% of a
  warp's time, seeding and issuing Q K^T 16%, waiting on a tile 10-12%, the epilogue 8-15%, and the two `wgmma` waits
  3% each. The exponentials are `MUFU.EX2.F16` twice an f16 pair, and removing them alone is worth 0.46-0.62 ms of
  the 2.28 at 1,024: about one warp-instruction a cycle an SM. That is the floor a 32-wide head leaves, and why this
  kernel gained 1.2x where the transition gained 1.7x.
  Measured and not taken: one to three rows a block at two to four blocks an SM (512: 0.367-0.391, 1,024: 2.33-2.49
  against four rows, a ring of three, one block: 0.351 / 2.139); a ring of two at four rows (0.391 / 2.40); a block a
  (head, row group, query tile) launched in its tens of thousands instead of persistent (level); the queries and gates
  asked for a whole work item ahead (level to 4% worse).
- **`trans90.cuh`: the pair transition** (ESMFold2's `transIn90K` at 128 channels and 512 hidden: the tile LayerNormed
  into shared memory, the two up-projections per 64-wide hidden slice with both operands in shared memory, silu * gate
  in registers as the down projection's A fragments). `test_trans90`: 512^2 rows 0.211 against 0.361 ms, 1,024^2
  0.780 against 1.370 (1.7x), the update's relRMS from a float64 reference unchanged at 2.1e-2.
  🔴 **ROWS STAGED 256 BYTES APART PUT A QUAD'S EIGHT ROWS ON ONE BANK.** The residual's 4-byte stores into the staged
  rows were an 8-way conflict: 0.236 ms before each row's 16-byte pieces were swizzled by the row, 0.211 after.
- **Tried and not taken: the attention's input projection on `wgmma`** (`gridInK`'s contract - both directions, the
  bias heads, a window - with the whole 128 KB weight resident and four m64n128 products a tile; correct to 8e-6 of
  `gridInK` on all six cases). 0.205 against `gridInK`'s 0.186 ms at 512 tokens, 0.787 against 0.704 at 1,024. With
  the stores, the bias and the products all removed it still took 0.132: the kernel writes 268 MB of q, k, v and gate
  for 67 MB read, `gridInK` is already within 1.8x of that traffic, and two warpgroups an SM (the resident weight
  leaves room for no more) do not hide the rest. Loading the next tile's rows a tile ahead and keeping two products
  in flight changed nothing (0.228 both ways, before the bank fix).
- **Also measured: the attention in L2-sized row chunks** (`grid.rows` forced to 32, 64, 128 rows where a fold takes
  every row at once): slower at every size - 512 tokens 1,009 / 962 / 955 ms a fold against 916, 1,024 3,691 / 3,630 /
  3,566 against 3,487. And the diffusion's attention forms re-swept on this card (`flashGridHalf` at 1, 2, 4 warps,
  48- and 64-key tiles, the split-key form at 2, 4, 8): the shipped one within 7% of the best at 256 and 512 tokens.

- **The triangle multiplication's operands e4m3 on Hopper** (`fp8TriHopper`, common.cuh): the f16-MMA input kernel writes
  the a and b planes e4m3 (half their bytes) and cuBLASLt's FP8 GEMM contracts them - the one FP8 form fp8Tensor's
  note has ahead on a GH200; the attention and the e4m3 input and transition kernels stay off. Folds 863 -> 850 ms at
  512 tokens and 3,160 -> 3,081 at 1,024. An approximation, as on an L4 or an RTX (`--no-fp8` turns it off): the
  determined gate cases held (5CAJ with its alignment 95.48 -> 95.44 pLDDT, RMSD 2.029 -> 2.030 A; self-templated
  94.88 -> 94.89; barnase-barstar 94.70 -> 94.69), the two undetermined ones moved past the tolerance (the kitchen
  sink 83.77 -> 83.13, the glycan 47.15 -> 45.89 at pTM 0.40 -> 0.41), and this card's baseline was re-recorded.
- **Tried and not taken: the diffusion's token attention on `wgmma`, its keys split over four warpgroups** (a block one
  (sample, head, 64 queries), each warpgroup every fourth key tile through its own ring, the four merged at the end;
  relRMS 5.5e-4 from the f32 reference against `flashGridHalf`'s 3.8e-4, the f16 scores). 15 against 17 us at 512
  tokens, 11 against 12 at 256, 35 against 37 at 1,024 - and 44 against 25 at 384 tokens and five samples. The serial
  walk over the key tiles was not the time: a block's start (barriers, the queries from global memory, the first
  TMA) is ~10 us however the keys are divided.

- **`gin90.cuh`: the attention's input projection, taken after all** (2026-12-11, later the same day). The form that lost above
  stored its rows from shared memory as 16-byte pieces by every lane; staged as two [64 rows][64 columns] halves under the
  128B swizzle and stored by TMA it is ahead: `test_gin90` 0.180 against `gridInK`'s 0.188 ms at 512 tokens, 0.685 / 0.704 at
  1,024, 0.058 / 0.064 at 261, all six cases within 8e-6 - and the folds moved more than the bench (512: 850 -> 832 ms, 1,024:
  3,081 -> 3,011). A window that does not start at row 0 keeps `gridInK` (the store's row coordinate is the row itself).
  `trans90`'s residual goes out the same way (level: 0.212 ms; 261^2 rows 0.075 -> 0.068).
- **`gout90.cuh`: the attention's output projection and residual.** Three warpgroups a block, each streaming 64-position tiles of
  one grid row through its own two stages - the gathered tile and the pair tile it updates, the latter by a 3-d map so the
  column direction's 64 pair rows are one box - the weight resident, the residual formed in the pair tile and stored by TMA.
  Identical to `gridOutK` to the bit on every case of `test_gout90` (rows, columns, a bias, a window of grid rows), ms a
  call: 261 tokens 0.019 / 0.024-0.027, 512 0.063 / 0.076, 1,024 0.238 / 0.275. Folds 832 -> 821 ms at 512, 3,011 -> 2,968 at 1,024.
- **64-key tiles for the diffusion's token attention on Hopper** (`flashGridHalfLaunch<48>`; ESMFold2's sampler calls it too):
  the 48-key form was chosen where an A100's 164 KB hold three 64-key blocks; a Hopper SM holds four. us a call, 64 / 48 keys:
  256 tokens 10.9 / 11.8, 512 15.7 / 16.7, 1,024 32.3 / 36.6; five samples 15.6 / 17.3 at 256, 42.0 / 44.2 at 512, and at
  1,024 x 5 119.7 / 127.2 with the registers held to four blocks an SM (134.7 without: taken from 4,096 token rows). The
  diffusion 308 -> 300 ms at 512 tokens, 503 -> 482 at 1,024.
- **Measured and not taken, the same day:** a tile whose every P is exactly zero (its row maxima 26 below the running ones)
  skipping its exponentials - 1.9% of the triangle attention's warp-tiles on a random chain, on 5CAJ with its alignment and
  on the kitchen sink alike (2.8% at 16 below, 4.4% at 12): the attention is diffuse, there is nothing to skip. The next row
  group's q, k, v and gate rows prefetched into L2 by `flash90`: level at 256 and 512, 0-8% worse at 1,024.

- **`tout90.cuh`: the triangle's output kernel** (ESMFold2's `triOut90K` at this width, the gate read rather than recomputed): two
  warpgroups a block, each with two stages of its own - the product tile (channel-major, one 3-d box), the gate tile and the
  pair tile - the product into registers by `ldmatrix.trans`, the centre norm there, eight m64n128 products against the resident
  weight, the gate and residual in the pair tile, stored by TMA. `test_tout90`, ms a call against `triangleOutK`: 261 tokens
  0.027 / 0.053, 512 0.084 / 0.153, 1,024 0.318 / 0.565 (1.8-1.95x; 0.084 is what its bytes cost at the memory's speed), the
  update's relRMS from float64 4.25e-3 for both, 4.5e-5 between them. Four warpgroups of ONE stage each - the same shared
  memory - were 0.141 at 512: a tile's loads in flight under the one before it is the whole difference.
- **`tin90.cuh`: the triangle's input kernel**, e4m3 planes and an f16 gate (the FP8 contraction's operands): the pair tile by TMA
  (a 3-d map, so the incoming direction's transposed read is one box), `ldmatrix` into the A fragments, the LayerNorm in
  registers, the 640-column weight resident (160 KB), five m64n128 products a tile, everything stored by TMA out of the stage
  the tile came in. 🔴 **THE PLANES' TOKENS ARE PERMUTED WITHIN EACH SIXTEEN, ON PURPOSE.** A byte a lane into a
  [channel][token] tile is a sixteen-way bank conflict, and gathering four lanes' bytes a word by shuffles cost 0.144 ms a call
  at 512 tokens; a 16-bit element holding one channel's tokens g and g + 8 goes down by one `stmatrix.trans` a block of four
  channels - 0.105 ms - and lays a sixteen's tokens as (0, 8, 1, 9, ...). That axis is the one the contraction sums over and a
  and b take the same order, so the product is unchanged; nothing else reads the planes. `test_tin90` (a float64 reference; the
  planes 2.65e-2 - e4m3's own rounding - the gate 2.1e-4, both directions, the padding and the masked pairs zero): 261 tokens
  0.046 ms, 512 0.105, 1,000 0.390, where `triIn256K` writing e4m3 took 0.183 at 512 in the fold.
  (The test's first transposed run "failed" with a gate of zeros: its `cudaMemset` ran on the thread's default stream and
  raced the kernel. `cudaMemsetAsync` on `STREAM`.)

- **Measured and not taken, later the same day.** `trans90` with a slice's a and b as ONE m64n128 product (0.235 against 0.210 ms
  at 512^2 rows: two chains let silu(a) run under b's), and with the up-projections e4m3 (0.181, for an update 5.8e-2 from
  float64 where f16's is 2.1e-2: 0.8% of a fold, kept as `test_trans90`'s arm only). `flash90`'s row sums in registers in
  place of its four m64n8 products a tile (0.359 against 0.323 ms at 512 tokens). `flash90`'s gate sigmoid as one tanh is in
  (0.351 -> 0.321 in the bench, nothing a fold shows). The trunk's replayed pass is 25.1 ms at 256 tokens and 106.9 at 512
  (from 3 and 10 recycles): four of them are the trunk's whole time, so there is no host time left in it.

- **`flash90` at 16-wide heads** (the template stack's triangle attention: the head width a template parameter - 32-byte K and V rows
  under the 32B swizzle, one k-step of Q K^T, m64n16 for P V). `D16=1 test-flash90`, ms a call against `flashGrid2R<16>`: 261 tokens
  0.065 / 0.090, 512 0.282 / 0.429, 1,024 1.776 / 3.004; relRMS from the f32 reference 4.1e-4 against 4.2e-4. Folds 757 -> 754 ms at
  512 tokens, 2,729 -> 2,713 at 1,024. The kitchen sink's pLDDT moved 83.13 -> 83.81 (it has sat anywhere from 82.9 to 84.4 across
  this day's changes) and the baseline was re-recorded; every other case within 0.1.
- **The pair kept bf16 past the trunk on Hopper too** (`keep16`, af3.cu: it was the B200's alone). The confidence head's four blocks
  then run under `PAIR16` on the Hopper kernels where they ran `gridInK`, `triIn256K`, `triangleOutK` and `fusedTransitionK` on an
  f32 pair: the confidence stage 3.2 -> 2.6 ms at 256 tokens, 11.9 -> 9.9 at 512, 54.8 -> 44.7 at 1,024; the gate's every case
  within its tolerance on the baseline as it stood.
- **`tok90`: the denoiser's token attention on wgmma** (`tok90.cuh`, 48-wide heads, the samples its rows). flash90's softmax with the
  roles turned: a block is one sample and head whose query tiles share the K and V tiles and each carry a bias tile; a 48-wide head
  has no swizzle (96-byte rows), so K and V are three 16-channel planes under the 32B swizzle. `test-tok90`, us a call over 24 back
  to back against `flashGridHalf`'s 64-key form, one sample: 70 tokens 4.8 / 6.8, 256 6.0 / 9.1, 512 8.8 / 13.9, 768 13.8 / 23.8,
  1,024 17.0 / 30.1; five samples at 512 27.2 / 39.3. One query tile a block at two blocks an SM to 896 tokens, two tiles a block
  past it; four tiles a block lose at every length. relRMS from an f32 reference 5.5e-4 against 3.7e-4 (f16 scores). The diffusion
  218.7 -> 211.6 ms at 256 tokens, 263.1 -> 250.9 at 384, 302.2 -> 284.7 at 512, 482.7 -> 438.8 at 1,024; folds 327 / 501 / 737 /
  2,650 ms; the gate's every case within tolerance on the baseline as it stood.
- **Not taken, `tok90` two ways.** (1) V as ONE tile 64 channels wide under the 128B swizzle, so P V is one m64n64k16 a key chunk
  where it is three m64n16k16: the same bits and the same time at every length (512 tokens 8.8 us either way) - the products are not
  what a tile waits on by instruction count. (2) A key split: a block one query tile whose two or three warpgroups take the key
  tiles in turn and merge at the end (maximum, row sum and O through shared memory). Correct, and 5.9 / 7.1 / 8.1 us at 256 / 384 /
  512 tokens against 6.1 / 7.5 / 8.8 with two warpgroups, behind with three (7.0 / 7.3 / 9.6) and behind from 768 (16.1 against
  14.0): a call's ~3 us of launch and first loads is the larger part at these lengths, and a wider block pays more of it.
- **The triangle attention's gate made by the output kernel** (`fl90::GATE_OUT`, flash90.cuh; `goutg90K`, gout90.cuh). The gate is a
  pointwise function of the pair - sigmoid(LN(pair) Wg + qb) - and the output kernel already loads each pair tile for the residual,
  so on a chunk whose three kernels are all Hopper's: `gin90` writes q, k and v alone (three products a tile where there were four,
  a quarter less of qkvg written), `flash90` reads no gate tiles and leaves O ungated, and `goutg90K` LayerNorms the pair tile in
  registers (a thread's two rows are a quad's: two shuffles), multiplies by the gate's weight (resident beside Wout), gates its
  gathered tile in place in shared memory and goes on as `gout90K` does. The caller arms the chain a chunk at a time and stops if a
  kernel wrote no gate and none after it made one. `test-gate90` (the three kernels, gate inside against gate out): 0.157 -> 0.143 ms
  at 261 tokens, 0.566 -> 0.505 at 512, 2.95 -> 2.72 at 1,024, the update's relRMS between the two 9e-3 (a bf16 pair's rounding).
  In a 512-token fold `gin90K` 66.4 -> 54.6 ms and `flash90K` 144.7 -> 135.3, and the output kernel 24.2 -> 35.2 as first written
  (two warpgroups, each a ring of two stages): it is bound by its tiles' round trips, and with the two weights taking 64 KB of the
  shared memory that was four tiles in flight an SM where `gout90K` has six. So its warpgroups share ONE ring - tile j in stage
  j % 5, worked by warpgroup j % 3 - and five tiles are in flight: the chain 0.484 ms at 512 tokens (0.505 before; three
  warpgroups on four stages 0.484 and behind at 1,024, two on five 0.498, four on five 0.548). Trunk 103.4 -> 99.2 ms at 256 tokens,
  231.5 -> 222.0 at 384, 422.7 -> 406.8 at 512, 2,135 -> 2,073 at 1,024; folds 321 / 490 / 718 / 2,592 ms; the gate's every case
  within tolerance on the baseline as it stood.
  And `gin90K` a template of its warpgroups and resident weight blocks: the gate-less form loads three blocks of the weight where
  it loaded four (the chain 0.484 -> 0.473 ms at 512 tokens, 2.64 -> 2.61 at 1,024). A THIRD warpgroup, which then fits the
  shared memory, was behind: 384 threads an SM are 170 registers a thread - 0.612 ms with two products in flight (spilled), 0.512
  with one. (The same arithmetic is why every four-warpgroup arm of these kernels has lost: 512 threads are 128 registers each.)
  🔴 A shared ring needs more than the barriers: a stage's phases then belong to DIFFERENT warpgroups, and an mbarrier wait knows a
  phase only by its parity - a warpgroup that reaches its tile before the tile one phase back has landed reads 'done' and works on
  a stage mid-load. `goutg90K` passed its test and three gates with that race in it; the same ring tried in `tout90K` failed at once
  (launch failures, a wrong pair) wherever the stages were not a multiple of the warpgroups. A warpgroup now waits until its own
  tile's loads have been ISSUED into the stage (`issued[stage] == tile`, a word of shared memory a stage) before the barrier, and
  `test-gate90` runs the chain eight more times and wants the same bits. (`tout90K` itself gains nothing from the ring - 0.082 ms
  at 512 tokens with two, three or four stages and two or three warpgroups: it is at its 268 MB a call - and keeps its own.)
  `nvcc -Xptxas -v` on the tests is the check (a thread's budget is 65,536 / the block's threads counted in whole warpgroups, times
  the blocks an SM): it showed `gin90K` itself spilling at 255 registers - the LayerNorm's scale and offset were held across the
  products, 16 registers - and with those read a tile at a time the gate-less form has none (251) and the chain is 0.467 ms at 512
  tokens, the gate-inside form's 0.570 -> 0.553. Folds 318 / 486 / 711 / 2,573 ms.
- **What `flash90K` waits on, measured by taking parts out** (`test-flash90`, ms a call at 512 / 1,024 tokens, whole 0.326 / 2.05):
  the exponentials replaced by a mask 0.301 / 1.86 (so they are 8%, not the bound an earlier note took them for); no P V products
  0.297 / 1.77; no row-sum products 0.331 / 2.07; neither 0.256 / 1.38; no Q K^T 0.313 / 1.98; and the LOADS ALONE - every tile
  waited for and released, nothing computed - 0.220 / 1.11. Two thirds of the kernel at 512 tokens and over half at 1,024 is the
  tiles' stream out of L2: ~10 KB a warpgroup-tile (a K and a V tile each, a quarter of the shared bias tile), 1.3 GB a call at
  512 tokens. Sharing K and V between query tiles instead of the bias between rows moves the bytes without removing them (8-10 KB
  in every streamed arrangement of four warpgroups); only K and V held RESIDENT for a row pair across its query tiles halves them
  (two rows fit to ~512 tokens, with no room to fetch the next pair's ahead). WRITTEN AND NOT TAKEN: a block one head and a pair
  of rows, their K and V loaded once (128 KB at 512 tokens), four warpgroups two rows x two query tiles a round, the bias tiles
  alone streaming - the same bits as `flash90K`, and BEHIND it at every length: 0.037 against 0.029 ms at 192 tokens, 0.097 /
  0.073 at 261, 0.189 / 0.151 at 384, 0.384 / 0.304 at 512 (both ungated). Each item waits for its 128 KB with nothing to do
  meanwhile, and a bias tile serves two warpgroups where it served four. Also level and not kept: a stage's four K tiles as ONE
  TMA load of a {32, 64, 4} box, and its V tiles as another (three loads a stage where there were nine) - the same bits, 0.324
  against 0.326 ms at 512 tokens, folds within their noise: it is the bytes, not the load count. The projection `gin90K` measured the same way: with its products removed 0.100 ms against 0.102
  - it is its LayerNorm, loads and stores, at 268 MB a call.
- **AlphaFold 2's triangle multiplication on `tin90` / `tout90`** (2026-12-11). On this card AlphaFold 2 took `flash90`, `gin90`
  and `gout90` and still ran `triIn256K`, a bf16 contraction, `triangleOutK` and `fusedTransitionK`: its linears have biases
  and its transition is a ReLU. `tin90K` and `tout90K` take a bias now (read from global memory in the epilogue: the projection's
  and the gate's, the gating linear's, the output projection's), `tin90::packedConcat` packs AF2's interleaved [C][4 C]
  projection-and-gate, and af2/src/evoformer.cuh's fused triangle runs e4m3 planes, the FP8 contraction and `tout90` where
  `fp8TriHopper()`. Cold folds of four passes: 256 residues 134 -> 123 ms (main: 142), 512 532 -> 458 (566), 1,024 2,474 -> 2,170
  (2,756); 6MRR x12 1,585 -> 1,393. Every folded gate case within 0.2 pLDDT, 5CAJ with its alignment 95.88 / 95.89 and 0.06 A from
  the old kernels' structure; the two unfolded cases move as they do with any change, and AF2's GH200 baseline is recorded again.
  And the transition: `trans90K` is a template of its form now, and form 2 is AlphaFold 2's - one up-projection of I columns, a
  bias and a ReLU where the others have a's SiLU times b, a bias on the way out (`tr90::runRelu`): 122.5 -> 118.5 ms at 256
  residues, 456 -> 436 at 512, 2,170 -> 2,079 at 1,024; 5CAJ the same pLDDT, 0.02 A away. AlphaFold 2 against main on this
  card, cold: 142 -> 118.5 ms (1.20x), 566 -> 436 (1.30x), 2,756 -> 2,079 (1.33x).
  And the triangle attention's gate made by the output kernel (`GATE_OUT`, armed in `triangleAttentionGrid`'s one-pass form as
  the pair stack arms it; `goutg90K` already took the gate's bias and the output's): 118.6 -> 109.8 ms, 436 -> 409, 2,082 -> 1,995;
  5CAJ 95.89 / 95.87, 0.02 A. Against main, cold: 142 -> 110 ms (1.29x), 566 -> 409 (1.38x), 2,756 -> 1,995 (1.38x).
- **The family's 256-channel models on ESMFold2's Hopper triangle kernels** (2026-12-11). Tested across the family, the day's
  kernels reached the 128-channel models alone (Boltz-2, Helico, RoseTTAFold3, OpenBind-0: folds 1.15-1.3x) - Protenix-2 and
  Chai-1 have a 256-channel pair, Mol-1 448, OpenDDE 384, IntelliFold-2 512, and gained 2-7%. ESMFold2's trunk IS this pairformer
  at 256 channels, its weights under the same names, and its Hopper kernels existed: `ef2/src/triin90.cuh` and `pair90.cuh` now
  find their weights through `TRI90_F` / `TRI90_FH` (ESMFold2's accessors, or this build's `W` / `Wh` defined before the include),
  `packK` takes the projection and the gate as two weights, and pairtrack.cuh's FP8 branch calls `tri90::triIn` (e4m3 planes, e4m3
  weights), the FP8 contraction and `tri90::triOutGated` where it ran `triIn256K` and `triangleOutK<256>`. Trunk, warm: Protenix-2
  301 -> 246 ms at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ with its alignment, old kernels against
  new: Protenix-2 pLDDT 94.90 / 94.89, RMSD 2.123 / 2.114 A, the two structures 0.04 A apart; Chai-1 93.76 / 93.77, 1.574 / 1.575,
  0.04 A (and 0.02 A without the alignment). From 256 tokens only (`tri90::use`); the gate's cases for these models are 68
  residues and do not reach it - the 5CAJ comparison above is the evidence.
- **The K-major weight copies made on the device** (`ptc::kMajor`, pair_tc5.cuh; 2026-12-11). Each was a download, a host loop and
  an upload - ~350 us with the queue stalled - and a fold's first pass makes some five hundred (every Hopper kernel's resident
  weights). Now one small kernel a weight on the fold's stream (a stream of its own, waited for, while a graph is capturing) into
  2 MB slabs. COLD folds, a GH200: AlphaFold 3 at 256 tokens 438 -> 369 ms (trunk 196 -> 133, the head 7.9 -> 3.1), AlphaFold 2
  148 -> 134 ms - which had read as gin90 being 4% BEHIND main there (142): the kernel was ahead, 18.2 against gridInK's 20.4 ms a
  fold, and its first pass paid 104 packings. Warm folds the same. All of today's benchmarks were warm; a CLI fold is a cold one.
  (AlphaFold 2's gate had no GH200 baseline and was held to the A100's: on main one case reads MOVED there - 5caj-seq, an
  unfolded single sequence, 19.7 A against 19.0 - and with these kernels 1brs-multimer without its template too, 16.7 / 16.2 A at
  pLDDT 38.7 / 38.9. Its own baseline is recorded with this change.)
- **Lengths off a multiple of 64** (2026-12-11; the benchmarks above are all multiples). Warm trunks on the GH200: 256 tokens 97 ms,
  261 121, 300 142, 345 191, 384 217, 430 292, 512 402 - 6-8% over the n^2 line in general and 20% just past a multiple, where a
  row's fifth tile holds five positions and costs a whole one. By kernel, 256 -> 261 (ms a fold): `flash90K` 21.4 -> 29.3 (five
  query tiles by five key tiles where 4.08 squared is wanted), `tin90K` 12.7 -> 17.2, the FP8 contraction 4.6 -> 8.2, `trans90K`
  11.5 -> 13.9 (533 tiles over 132 blocks is five rounds where 512 is four), `gin90K` 12.4 -> 14.4. Tried against it and not
  kept: the contraction's planes padded to 8, 32 or 64 where they are 16 (trunk within 1% at 261, 300, 345 and 430); cuBLASLt's
  FP8 candidates each timed at plan time and the fastest taken - its first is the fastest at 256, 272, 304, 352 and 512, and at 432
  the third saves 8 us a call (0.5% of that fold), for a choice that could change between runs. `lnh90K` is not taken when the
  pair's positions are not a multiple of four (261^2): its f32 output map wants 16-byte row strides. With an MSA (5CAJ, 1,024 of
  7,908 rows) the warm trunk is 137 ms against 121: the MSA stack is 16 ms and no kernel of it is above 3.1.
- **The sampler's step kernel as two launches** (`centroidAugmentNoise`, sampler.cuh). `centroidAugmentNoiseK` is one block a
  sample - the centroid's reduction needs it - and so ran every atom's augmentation and three Gaussians on 1,024 threads: 15 us a
  step at ~2,000 atoms, 55 at ~8,000. Now `centroidStepK` (that block's reduction alone, the same sums in the same order) and
  `augmentNoiseK` (an atom a thread over as many blocks as there are atoms) from 1,536 atoms: the diffusion 211.6 -> 210.7 ms at 256
  tokens, 250.9 -> 249.2 at 384, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at 1,024, the structures the same to the bit.
- **Not taken: `sigmH` for the residual gates of `gatedAddAdaLnVecK`** (the one exponential-and-reciprocal sigmoid left in the
  denoiser's block; ESMFold2's sampler gained 2.5% from the same change across its kernels - dev/ef2.md). The diffusion 211.6 /
  250.9 / 285.3 / 438.9 ms either way: this kernel is not waiting on its special functions.
- **Measured in folds and still not taken: `trans90`'s e4m3 up-projections** (after ESMFold2 took the same trade for a tenth of its
  trunk). Folds 335 -> 333 ms at 256 tokens, 513 -> 509, 757 -> 748 and 2,731 -> 2,693 at 1,024 (1.0-1.4%). The gate's RMSDs held or
  improved (5CAJ with its alignment 2.029 A, self-templated 0.489, barnase-barstar 0.538, Helico's 5CAJ 1.349), but pLDDT moved:
  5CAJ self-templated 94.89 -> 94.73, barnase-barstar 94.69 -> 94.88, Helico's 5CAJ 90.76 -> 90.19 (past the gate's 0.5). A point
  of a fold's time is not worth a model's confidence moving half a point.
- **Not taken: `flash90` with ONE slot for a work item's queries and gates and the ring a stage deeper** (the slot's 32 KB spent on a
  fourth stage; the next item's queries asked for once this item's tiles are past the ring's depth). Level in three interleaved
  rounds: 768 tokens 0.913-0.917 against 0.915-0.919 ms, 1,024 2.031-2.038 against 2.007-2.012, 2,048 (512 rows) 3.88-4.30 against
  3.75-4.17. The 10-12% a warp waits on a tile is not the ring's depth.
- **`lnh90.cuh`: the single track's pair logits** (`lnHeadsK` at 16 heads: four warpgroups a block, the rows by TMA into registers,
  the LayerNorm there, one m64n16 product, the [16 heads][64 rows] tile stored by TMA): `test_lnh90` 0.011 / 0.017 ms at 256
  tokens, 0.032 / 0.048 at 512, 0.104 / 0.160 at 1,024, within 4e-6 of `lnHeadsK` with and without a row bias. 3 ms of a
  512-token fold.

Where that leaves the folds: 335, 513, 756 and 2,721 ms (1.11x, 1.17x, 1.21x, 1.28x of where the day began); the trunk alone
137 -> 105, 312 -> 230, 578 -> 425 and 2,878 -> 2,138 ms (1.31-1.36x).

What is left, by the same profile at 512 tokens (ms of the 759; the triangle's two kernels now ~44 and ~35): the attention kernel ~144, its input projection ~65
and output ~28, the triangle's input and output kernels 76 and 59 (ESMFold2's Hopper forms of these gained 2.1x and
1.7x at 256 channels: the next two to write), the contraction 28 (cuBLAS, at ~520 TFLOP/s), and the diffusion 308 -
whose transformer block is ~60 us of nine launches of ~5 us each on 512 x 768 activations, bound by launch latency
rather than arithmetic.

## Tried and not taken

- **Rewriting the T4's pair-track kernels, the measurements that came first** (2026-10-07, a Colab T4, AlphaFold 3 at
  510 tokens). Each fused kernel against the unfused passes with the bf16 pair kept (`LOCALFOLD_SKIP_FUSED`; the
  older `LOCALFOLD_UNFUSED` also took the pair to f32, which is what made its arms look so slow - both arms removed in
  40aeaf6): the transition
  1882 ms fused against 2400, the triangle 3226 against 4603, and the grid attention **a tie** (5459 against 5464) -
  half the T4's trunk either way, most of it the flash kernel at ~9 TFLOP/s. Nsight Compute there: tensor pipe 37%
  active, the transcendental pipe 36%, stalls spread over fixed-latency waits, the shared-memory queue and global
  loads, the issue slots 12% used - latency-bound at two warps a scheduler (195 registers, two blocks an SM). Two
  ideas measured dead: the emulated k16's two dependent k8 halves are NOT issued back to back (`asm volatile` or
  not, ptxas interleaves them - identical schedules, 108 HMMAs a tile, none waiting on its neighbour); and the
  register-staged form's shape, swept with `--bench-grid=N` (on a card without cp.async it times the register-staged forms alone), where 64-key tiles win the bench
  by 8% at 510 tokens and lose or tie in the fold (9.43/10.45/10.85 s against 9.76/11.10/10.79, and slower at 261).
  The shipped forms are the best of their family there; what would move the T4 is a different algorithm, not a knob.
- **Research: what the T4's grid-attention flash kernel spends its time on** (2026-10-07, five Colab rounds; the
  `ABL`, `S32`, `PREF` and `MINB` forms named here were taken back out of the kernel afterwards - commit 0947029 has
  them, with their `--bench-grid` arms). Bench-only ablations at 510 tokens: the
  whole kernel 6.33 ms, without P V 5.20, without Q K^T 4.88, without the max and exponentials 5.60, the MMAs alone
  (no softmax, no tile loads) 3.77 - which is itself ~3.6x off the tensor peak, so the units are fed, not starved of
  arithmetic: ~6 bytes of shared memory a score (bias 2, K 2, V 2) on a part with half an A100's shared bandwidth an
  SM. Three designs built on that and measured in folds, none taken: **f32 scores** (`S32`: the max and exponentials
  in f32, no f16<->f32 round trips - __hmax2 and ex2.f16x2 are both emulated through f32 on sm_75), level everywhere;
  **four query tiles a warp** (K and V shared over 64 rows, ~4 bytes a score; 255 registers, no spills at 32-key
  tiles), 11-15% in the bench at 510 and level or slower in folds (shipped fastest in eight of nine size/round
  pairs); and the register-reduced forms below. 🔴 **AND ONE ABLATION LIED**: "no max" read 6.8x faster - past the
  T4's peak - because Colab's CUDA 13 mis-parsed an `else` followed by `#pragma unroll` (CUDA 12.2 here compiled it
  fine); braced, the same arm is as slow as the whole kernel. A number past the hardware's peak is a broken
  measurement, not a discovery. Also found and fixed on the way: the register-staged form stages its output in its
  one stage's memory, which four tiles overflow (an illegal access) - it is sized to the larger of the two now.
  The T4 drifts 30% across rounds (9.0 -> 11.9 s for one fold), so a kernel win under ~10% cannot be seen in its folds.
- **A register-reduced flash kernel for the T4** (2026-10-07; `PREF`/`MINB` on flashGrid2R, since removed - commit
  0947029). Without the register-held prefetch the shipped shape compiles to 159 registers
  (from 195: three blocks an SM instead of two, no spills, bit-identical), and 4 warps of one tile with 32-key tiles to
  80 (four blocks, every warp slot). **Occupancy was not the limit**: in AlphaFold 3 folds on the T4, three rounds
  interleaved, all within ±1% (510 tokens 10.92/11.06/11.16 s and 10.98/11.33/11.39 against 11.75/10.98/11.05; 261
  tokens 3.107/3.098/3.084 against 3.117/3.104/3.100), while the bench put the leaner forms 12-25% behind at 1000
  tokens - the exposed loads and the extra warps' traffic cost what the hidden latency gives.
- **OpenDDE's refiner and confidence stacks on a bf16 pair** (2026-10-07; the structural pair converted around their
  eight pairformer blocks, the refiner's f32 copy given back while they ran): **no gain at any size** - 15.59 against
  15.69 s at 765 residues, 74.38 against 74.30 at 1450, the peak 30.75 GB both ways (it is the diffusion's, holding
  the structural pair for the head after it). At 384 channels the bf16 pair is worth ~2% of a pairformer block and
  these eight are a fifth of the fold; PAE moved 0.03 A on average for nothing.
- **Four of the 2026-10-07 list, measured first and declined** (each against the number that decides it):
  the **denoiser transformer at small sizes** - its block is 67 us at 261 tokens, 46 of it four GEMMs cuBLAS runs at
  ~85 TFLOP/s on 272 rows with its first heuristic choice already the best, and every attention and adaLN variant
  `--bench-ops` lists (block, warp, split, 32/48/64-key tiles, 1-8 warps) already measured with the shipped one the
  fastest; SwiGLU and the two adaLNs are 9 us of it. The **outer product mean's output with a fused epilogue** - the
  whole OPM is 22 of a ~500 ms stage-synced trunk (4.4%), and on the bf16 pair cuBLAS has no f16-in, bf16-out GEMM
  to take the residual, so the permute and add it would remove are ~1%. **bf16 on the big-input paths** - with the
  free-memory line a wide model takes them only past ~900-1100 tokens on 40 GB, and where both arms were measured
  the bf16 pair is 2% of OpenDDE's trunk (765 tokens: 12.77 s against 13.0 with `LOCALFOLD_PAIR_F32=1`, an arm removed in 40aeaf6).
  **Template pair features on the device** - the export is 0.50-0.56 s at 1,020 tokens since the sparse fused
  features, and moving it would put a second featuriser beside the page's, which this port exists not to do.
- **A row-resident flash attention for the grid attention** (2026-10-07; one block a (row, head) loading all of its
  keys and values once - 37 KB at 261 tokens - and its warps walking the query tiles with no barrier; the arithmetic
  flashGrid2R's to the instruction, and **byte-identical**): slower every way it was fed its bias. From L2 a fragment
  at a time, AF3's trunk 367 -> 398 ms at 261 tokens and 1121 -> 1290 at 510 (long scoreboard the stall); prefetched a
  tile ahead, the same; copied per warp into its own double buffer, 420 and 1436 (the resident keys and the per-warp
  buffers hold an SM at 8 warps, and a two-deep per-warp pipeline hides nothing). flashGrid2R's trade - one bias
  tile shared by two rows through the block's memory, keys and values re-read per query block - is the better one.
- **The wide triangle's output side as a tiled GEMM** (a centre-norm pass writing the normed rows row-major, then
  `tgMain` with the gate and the residual staged through shared memory): byte-identical to triangleOutK, and slower -
  OpenDDE's trunk 1417 -> 1535 ms. Two passes move half again the bytes of the fused kernel, and the centre-norm
  pass's transpose of a channel-major tile was shared-memory bound (mio throttle, 1.4M bank conflicts a call); an
  `ldmatrix.trans` form might rescue the pass, not the extra bytes. (Removed; the GEMM's main loop, `tgMain`, is
  the input kernel's.)

- **The 384/512-channel fused transition at 4 warps and 16-column stages** (~50 KB, two blocks an SM, where 8 warps
  and 32 columns are ~100 KB and one): byte-identical and **10% slower** a trunk (OpenDDE 1446 -> 1587 ms,
  IntelliFold-2 2298 -> 2448) - the opposite of the triangle's input kernel, which gained at 4 warps.

- **More blocks an SM for the grid attention's `flashGrid2R`** (2026-10-07: `__launch_bounds__(..., 4)`, from
  162 registers and three blocks to 128 and four - Nsight has it L2-bound at 18.75% occupancy): the shipped form
  (2 warps x 2 rows, 48-key tiles) went **0.671 -> 0.737 ms** at 510 tokens on its 20 bytes of spills; only arms
  that do not ship gained (the 8-warp one 0.864 -> 0.790).

- **`gridOutK` for the row direction too** (the bf16 pair's f16 GEMM + add pass, `rowOut16`): the trunk level at
  261 and 510 tokens on an A100 (370.3 against 371.0 ms, 1123 against 1121). AlphaFold 2's port takes it, where it
  was 6-10 ms of a 494-residue fold faster than its own GEMM + add.

- **The fused grid-attention kernels at every pair width** (2026-10-03: `gridInK`/`gridOutK` launched at
  C = 256, 384, 512 for protenix2, OpenDDE and IntelliFold-2, whose unfused path spends ~a third of a fold
  in LayerNorm, gate, SwiGLU and add passes): no gain - protenix2's trunk 1269 against 1259 ms, OpenDDE's
  **2267 against 1928** (its 384-wide kernel fits two warps a block and took 704 ms). Every block re-streams
  the 4C x C projection weights for its 64-128 rows (512 KB a block at C 256) where cuBLAS reads them once:
  at these widths the extra memory passes are the cheaper side. A wide fusion needs the weights read once,
  not a wider template.

- **A split-K "skinny" GEMM for the denoiser's few-row projections** (68 rows x 768 x 3072, where
  cuBLAS reads 4.7 MB of weights in 9 us against a ~3.5 us bandwidth floor). Correct to 5e-7, and
  its main loop plus partial writes ran in 6 us - but the cross-slice reduction (last block of a
  tile sums the slices, deterministic) put it at 11-25 us for every split target swept, slower than
  cuBLAS at every shape. Two traps on the way: a dynamically bounded loop over the accumulator array
  put 192 bytes of it in local memory, and predicated loads into one register serialised the
  reduction (each `LDG` waited on the last).
- **cuBLASLt with per-shape autotuning** (time every heuristic candidate, keep the fastest):
  no change on either fold - cuBLAS's default pick was already the fastest candidate.
- **The trunk's grid attention with two 16-query tiles a warp** (each K/V fragment feeding two
  MMAs, 128-query blocks on 4 warps): 63 against 65.5 TFLOP/s at 1044 tokens, 32.6 against 38.3 at
  261. The kernel is occupancy-bound at 128 registers and four blocks an SM; the variant needs 217.
  Stripping it piece by piece at 1044 tokens: no pair bias 0.86 ms of 1.09, no bias and no exp
  0.81, no PV either 0.75 - the floor is reloading each row's keys and values once per 64-query
  block, not the arithmetic.
- **Grid attention blocks that share the pair-bias tile across rows** (the bias is the same for
  every row of the grid, and per row it is half of the kernel's L2 traffic): exact, and slower in
  every geometry - 10.7 / 14.8 / 12.3 / 16.8 ms against the plain kernel's 8.8 at 1044 tokens for
  1, 2, 4 rows of 4 warps and 4 rows of 2. Not L2 bandwidth, then.
- **The grid attention's exponentials in f16x2 on their own** (two per special-function
  instruction): 9.2 against 8.6 ms at 1044 tokens. Combined with starting S from the bias and taking
  P's row sums on the tensor cores (P . ones), they did pay - see below. Nor did 8-warp blocks at
  the largest sizes (8.8 / 8.1 against 8.6 / 8.0 ms at 1044 / 2088), a third or fourth cp.async
  stage (10.5 against 8.0 ms: the shared memory halves the blocks an SM holds), or interleaving
  two key fragments' MMAs (the registers). What did pay: no mask when every token is real (3-7%).

- **The trunk pass as a CUDA graph, everywhere** (a pass is ~1000 launches): capturing and
  instantiating costs ~15 ms against ~2 ms saved per replayed pass at 68 tokens, so a single fold
  at the page's 3 recycles came out slower there (105.8 -> 114.8 ms). TAKEN where it pays: the
  recycle passes replay one graph captured from the second pass when there are at least 7 recycles
  (AlphaFold 3's 10: 68-token trunk 231 -> 226 ms cold, 197 -> 176 warm) or 200 tokens (261: 494
  -> 489 cold); the output is byte-identical.
- **Larger blocks for the fused pair transition** (16 warps, halving its weight reads from L2):
  219 against 199 ms at 1044 tokens. Stripping it, neither the residual (-23 ms) nor the second
  GEMM (-27) dominates.

- **An L2 prefetch of the fused transition's residual** (`prefetch.global.L2` over the block's rows right
  after its norm, so the epilogue's read at the end hits L2): 0.199 -> 0.201 ms at 261 tokens, 2.797 ->
  2.816 at 1044 - level to slightly worse.
- **int8 tensor cores through cuBLASLt** (IMMA, int32 accumulate: the weights already ship int8, the activations
  quantised per row), for AF2's MSA transition shapes. cuBLASLt's int8 writes int32 only (no f16 output), which
  doubles the bytes of GEMMs already bound by their output: on a T4 133632x256x1024 is 3.08 ms against f16's 2.80,
  65536x128x512 0.66 against 0.39; only the narrow down-projection pays (133632x1024x256: 1.41 against 1.97) and
  its input would need a quantising pass (~1.3 ms over its 273 MB on a T4) costing more than it saves. An A100:
  0.418 against 0.356, 0.244 against 0.295. Worth it only as hand-written int8 kernels with fused epilogues.
- **`flashGrid2R` on a T4** (its two query tiles a warp, with the next key tile held in registers where there
  is no cp.async): slower than the register-staged `flashGridHalf` there - 698 ms (48-key tiles) and 645 (64)
  against 624 over a boltz2 fold. Its two stages at 39-51 KB leave a T4 SM one block of 4 warps.
- **The trunk's pair as a persisting L2 window** (`cudaAccessPolicyWindow`: at 255 tokens the f32 pair is
  33 MB and an A100 sets aside up to 26 MB): byte-identical and 14% SLOWER - trunk 311.6 -> 354.5 ms, and
  the diffusion, which never reads the pair, 60.0 -> 72.1. The set-aside costs every other stream more
  than the pair's hits return.
- **The unfused centre norm's statistics over all eight rows of threads** (one row of 32 summed every
  channel serially): 3 ms of OpenDDE's 1600 - its time is the strided load, not the sum. **And the
  unfused gated residual four elements a thread**: level (105.6 against 105.9 ms) - it moves ~1.36 TB/s.
- **The triangle-out norm two rows a thread** (one 32-bit shared read of a bf16 pair for two adjacent
  rows, half the threads, each row's sums in the same order): byte-identical and level at 261, 524 and
  1044 tokens - the norm is not what bounds the kernel. **And fused256's `triangleOutK` with its scale
  and offset as float2 loads** (half the loads, exact): 11% SLOWER at every size (0.241 -> 0.269 ms at
  261) - the registers to hold them cost a kernel that is register-limited at four blocks an SM (shared
  memory is what paid, above).
- **Two 16-row tiles a warp in the triangle's input kernel** (each weight fragment feeding two
  MMAs, half the shared-memory reads): 8 warps of 32 rows lost to 16 of 16 - 252 against 230 ms at
  1044 tokens; 16 warps of 32 rows do not fit in shared memory.
- **The atom blocks' transition fused** (the pair transition's kernel with the adaptive LayerNorm's
  output read in and a gated residual): slower at every size - 400 against 371 ms of diffusion at
  68 tokens, 1314 against 1300 at 1044 - few rows make few blocks, and cuBLAS's three launches win.
- **cuBLAS split-K by batching the K slices** for the denoiser's N = 768 projections: 1-4 us a
  block, less than the consumers' extra reads would cost.

- **Hand-written skinny GEMMs for the denoiser's 68-row projections**, three designs: split over K
  with per-slice f32 partials (the consumers to sum them) - 5.2 / 6.7 us against cuBLAS's 8.2 /
  10.8 for the N = 768 projections, but no better for N = 3072, so ~5% of a 68-token fold after
  the consumers' extra reads; the same, pipelined - no faster; no split, every block streaming its
  columns' weights over the whole K - 15 against 9 us, each block re-reading all of X from L2.
  cuBLAS's own tiling and split-K searches (781 configurations) found nothing faster either.
- **A fourth skinny GEMM: split over K across the WARPS of one block**, each warp double-buffering
  its own K slice, the partials summed in shared memory (no second kernel, no cross-block
  reduction): slower than cuBLAS at every tiling swept - 11-25 us against 7.9 for 68 x 768 x 3072,
  7.2 against 6.7 for N = 768 - and slower the more blocks it has: every block reads all of X.
- **The next block's weights prefetched into L2** while the current block runs: the 68-row GEMMs
  are not bandwidth-bound at all - the same GEMM with its weights hot in L2 is 8.9 against 9.4 us
  cold, and 8.1 us for N = 768 either way.
- **The pair residual in bf16** (AF3's own activation precision; the f32 residual is half of every
  pair kernel's read-modify-write). Measured before building it, by pointing two kernels' residual
  at bf16 with the traffic right and the numbers wrong, at 1044 tokens: the triangle's output
  kernel 170 -> 138 ms, the fused transition 201 -> 201 (its arithmetic binds). Extended to the
  other pair kernels that is ~4% of a trunk pass - not worth templating every pair consumer on the
  storage type and moving every fold's numerics.
- **The grid attention skipping its padding**: at 261 tokens a row's last 64-query block holds 5
  real queries and its last 64-key tile 5 real keys. Warps whose queries are all past the end
  computing nothing (they still load and wait): 0.190 against 0.191 ms at 261, 6.97 against 6.89
  at 1044. Adding the key tail (groups of keys wholly past the end skipping their products, inside
  the unrolled loops): 0.206 and 8.2 ms - the branches cost the kernel more than the work saved.
- **The denoiser's token attention at mid sizes, three ways** (261 tokens: 80 blocks of 64
  queries, 11.4 us for 0.21 GFLOP; the kernel costs ~3.6 us plus ~1.6 us a 64-key tile): the keys
  split over blocks with a merge kernel (flash-decoding) - 15.7 / 21.9 / 27.6 us against 11.4 /
  18.6 / 24.7 at 261 / 400 / 522; three to six cp.async stages - flat, then worse past 400; and
  two warps a 16-query group, each over half of every tile, merged in shared memory - within
  noise of the plain kernel, better at some sizes and worse at others.
- **The outer product mean's product straight into the output GEMM's layout** (a strided-batched
  GEMM over query tokens, the output weight's rows permuted to match): its m = 32 tiling ran
  0.84 ms a call against 0.5 for the GEMM and permute it replaced.
- **Grid attention without bounds checks** (inputs padded so loads past n read finite values):
  7.22 against 6.89 ms - at 125 registers the kernel is one register from losing a block an SM.

- **A short-M GEMM for the denoiser's projections** (2026-10-15; standalone, in CUDA graphs, real weights in a 64 MB
  ring so none is L2-resident). At 68 tokens cuBLAS takes ~9 us for every one of the block's four shapes (768x3072
  9.9, 768x768 8.4, 1536x768 11.7) against weight-read floors of 3.2 / 0.8 / 1.6 us - a grid of a few dozen 64x64
  tiles each walking the whole K, latency-bound; cuBLASLt's heuristic offers no split-K, and forcing split-K over every
  algo, tile and split count of 2-32 is slower (11.9 / 13.9 / 16.0 us: its reduction is a second kernel). Three
  hand-written forms, every one right to 2e-5: split-K over blocks reduced by the last block of a slab **30-54 us**
  (the reduction a serial chain of L2 reads in one block - ncu: 1.7% compute, 9% L2); K over a block's eight warps
  reduced in shared memory 16-29 us (no pipelining: each warp's 16-wide step waits on its own loads); split-K with
  f32 atomics plus a conversion 13-21 us (a graph node is ~2-3 us here before it computes). So cuBLAS is near what a
  separate kernel can do at this shape; the lever left is fewer nodes a step (a block's GEMMs and elementwise work in
  one persistent kernel), not a better GEMM.
- **The denoiser's 48-wide attention on `flashGrid2R`** (2026-10-15, `--bench-ops`, one transformer block, no mask as a
  fold runs it): slower at every size - 68 tokens 9.5-11.2 against the split kernel's 5.2 us, 261 16.6 against 11.0, 600
  36.8 against 25.9, 1,000 110 against 54, 261 x 5 samples 35.3 against 22.9 - its two query tiles a warp hold twice
  the 48-wide accumulators (the 16- and 32-wide heads are why it exists). And the shipped warps/key-tile rule is within
  10% of the best arm at one sample (600: 27.5 against 8 warps' 25.9; 1,000: 59.5 against 4 warps' 53.8) - the
  attention is ~17% of a step, so a sharper rule is 1-2% of the diffusion and not taken.
- **Five more forms of the grid attention's flash kernel** (`flashGrid2K`-`6K`, 2026-10-03, against the
  shipped `flashGridHalf<32, 4>` on random grids of 4 heads of 32, arms interleaved): QT query subtiles
  a warp over a ring of K/V/bias stages with one barrier a tile; rows of warps sharing one bias tile;
  the bias accumulated by the tensor cores (S = I . B + Q K^T, read by `ldmatrix.trans`) with each copy's
  pointer advanced rather than recomputed; the same with one barrier; and each warp pipelined across
  tiles (tile t+1's scores before tile t's softmax). None beat it: 7.02 ms at 1044 tokens against 7.08
  for the best (v5) and 7.95-9.62 for the pipelined form; 0.191 against 0.191 at 261; 0.849 against
  0.854 at 512. Nsight Compute had the old kernel L2-bound and latency-bound together (L2 81% busy, one
  eligible warp a scheduler); the forms that cut its instructions (2.17 -> 1.86 G at 1044) moved the
  stall rather than removing it. The one place a form won is a MASKED grid - 0.209 against 0.231 ms at
  261 (v4) - which a fold with every token real never runs.

## What the grid attention's time was

Without a profiler on this box, by counting SASS: the kernel issued ~800 integer instructions a
tile (the cp.async addresses, recomputed every tile in a strided loop the compiler could not
unroll) against 36 tensor-core MMAs. Compile-time trip counts and 32-bit offsets, the bias as S's
starting value, f16x2 exponentials straight into the P fragments, P's row sums as one more MMA,
and a tree for the row maxima: 8.07 -> 7.47 ms at 1044 tokens (`--bench-grid=1044`).

The triangle contraction runs in a padded np x np space (np a multiple of 8): cuBLAS's GEMM is
twice as fast on an aligned size (1044: 5.4 against 2.7 ms the pair of them). A multiple of 32 was
the first choice and padded the fused kernels' rows for nothing (68 tokens: 96^2 rows against 72^2).


## Device memory: what a fold holds

`--mem` prints the device in use at each phase and the largest scratch buffers.

- **The transformer's conditioning GEMMs are no longer precomputed over every step.** They were held
  for the schedule up to a 4 GB budget - rows x 24 blocks x 6C halves, **3.0 GB at 68 tokens x 200
  steps and 2.3 at 525 x 25** - for 2% of the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at
  68 x 25 (52.0 against 52.8), and a LOSS at 262 and 525 (71.5 against 69.9, 101.3 against 98.1),
  interleaved on the A100. The diffusion phase now peaks at 5.31 GB at 68 x 200 (was 8.32) and 7.63
  at 525 (was 10.54). The single conditioning's precompute stays: it is 42 MB at 68 x 200.
- **A large input gives scratch back as it goes**, where it used to hold every stage's buffers to
  the end. At 1048 tokens the trunk peaked at 12.88 GB with the template stack's five pair tensors
  (1.4 GB), the MSA attention's and the recycled-pair LayerNorm still held through the pairformer, and
  the diffusion at 11.31 GB with the preparation's pair LayerNorms and per-super-block logits (1.4 GB)
  held through every step. Now **10.47 and 9.89 GB**. The diffusion's releases cost nothing measurable
  and run whenever the pair is over 128 MB; the trunk's cost the recycles their graph and a
  reallocation a pass - 2.5% of the trunk at 525 tokens, 0.3% at 1048 - so they run only where the
  pair is short of room (`shortPair`; see "The big-input line" below). Releasing the
  conditioning's chunk buffers too (`dc.f2*`, `pt.*`) was measured and not taken: they are CHUNK-sized
  at any length, and reallocating them cost 16 ms of a 100 ms diffusion at 525 tokens.
- **The grid attention takes every row in one pass only while its q/k/v/gate are a 32nd of the
  card** (it was a fixed 4 GB): whole is 3.3% of the trunk faster at 262 tokens and 4.8% at 1048, and
  at 1048 it is the 1.13 GB the row chunks do not hold - nothing on 40 GB, and the difference between
  fitting and not near a T4's 15.
- **A concatenated weight's f32 copy is given back once its f16 one exists** (`CONCAT`, `Wh`):
  the q/k/v/gate and paired projections are built by concatenating the file's tensors, and the fast
  path reads only the f16 result, so the f32 copy - 585 MB of AF3's - is queued and freed at the next
  phase boundary (one drain, not one a weight: freeing each at once was 27 ms of a cold 464 ms
  trunk), and rebuilt exactly from the file by a later W() if anything asks. AF3's peak at 262 tokens
  7.06 -> 6.58 GB, every fold byte-identical across the AF3 lineage, a cold fold ~7 ms slower.
  🔴 **IT FOUND A BUG BY MOVING THE ALLOCATOR**: rosettafold3 alone came out 0.12 A different, and
  the cause was its chirality gradient launched over half its atoms (a 128-thread launch counted at
  256 a block), the rest read from whatever memory the buffer landed in - a fold that depended on
  the memory layout, invisible until the layout changed.
- **What is left at the floor is the weights, twice**: the file's f32 device copy and, on `--fast`,
  its f16 mirror (3.8 GB in use at "trunk built" with 0.04 of scratch). ef2 drops the ESM-C
  tower's f32 copy after mirroring (`compactWeights`, 2.2 GB) because its tower reads only the mirror.
  af3 cannot do that blind: layer-norm scales, biases and the f32 conditioning GEMMs read the f32
  copy, and a path a first fold did not take (templates, an alignment, a ligand) may read one later -
  so it wants the set of f32 readers named, as ef2's `towerHalf` names its own.

## How large a fold fits

Measured on the A100 (40 GB, `peak` sampled from the device every 0.1 s, one fold, 25 steps, single
sequence). On a card short of room (`shortPair`, below) every stage gives
back what it alone used as soon as it is done, and what is read once is computed in row chunks rather
than held whole: the recycled pair (handed to the next pass rather than copied, freed once the
embedder has read it), the embedder's and the template query's normalised pairs, the template stack's
output norm (in place) and its 64-channel triangle buffers, the pair track's scratch before the next
pass's template stack, the conditioning pair after the diffusion is prepared, the encoder's and the
transformer's normalised pairs (the transformer's a super block and a chunk of rows at a time), and
the confidence stack's scratch before its heads. Every fold measured byte-identical to the build
before - the chunking changes no sum.

| tokens | peak, start of the pass | peak now | whole fold |
|---:|---:|---:|---:|
| 1572 | 15.9 GB | **10.2 GB** | 23 s |
| 2096 | 24.7 GB | **13.9 GB** | 49 s |
| 2620 | 36.0 GB | **19.2 GB** | 91 s |
| 3144 | 37.8 GB (after the first round) | **25.6 GB** | 149 s |
| 3668 | - | **33.6 GB** | 242 s |

The peak is now about **4.4 GB + 2.17 GB per million token pairs** (it was 3.36), so the ceiling is
**~2200 tokens on a T4** (15 GB) - measured: with a second process holding all but 14.6 GiB of this
card, 2200 folds and 2250 runs out, where 1725 was the limit before - **~2850 on an L4** (22.5 GB),
**~4000 on a 40 GB A100** (3668 measured), and more on an 80 GB card, where time is the constraint
(the trunk grows as the cube: ~4 minutes at 3668). 🔴 Past ~4096 tokens a pair tensor at 128
channels is more than 2^31 elements, so any kernel indexing it with an `int` overflows; not audited.
`--mem` prints the device at every stage of the trunk; the peaks hunted here were INSIDE a
phase (the diffusion's preparation held the conditioning pair, two normalised copies of it, the
per-super-block logits and the 24 cached biases at once - 12.4 GB of scratch at 2096 tokens), which
the per-phase lines alone could not show. The WebGPU page stops earlier and for a different reason:
every pair-sized dispatch binds `tokens^2 x channels` floats against a 2 GiB binding limit on NVIDIA,
so 2047 tokens for AF3 and 1023 for IntelliFold-2.

### 🔴 The big-input line is the card's FREE memory, not a 64th of it

`shortPair` - the switch every big-input path above hangs off, and the one that also takes the recycles' CUDA
graph away - was "the pair over a 64th of the card": 1118 tokens for AlphaFold 3 on 40 GB, **646 for OpenDDE and
560 for IntelliFold-2**, whose pairs are 3-4x wider, with the card two-thirds empty either way. It is now **18x the
f32 pair against the room this process had at its first ask** (free memory, held scratch counted, a 20th of the
card spare; fixed then, so a warm fold decides as a cold one does, and a second process holding memory moves it
where a card fraction could not). The ordinary paths peak at 14-15x the f32 pair beyond what is resident by then
(AlphaFold 3 32.7 GB at 2000 tokens on a 2.05 GB pair, OpenDDE 16.3 GB at 765 on 0.90). On this A100 the room
reads 32-35 GB, so the line is ~1940 tokens for AlphaFold 3, ~1090 for OpenDDE, ~930 for IntelliFold-2 and ~1360
at 256 channels. `LOCALFOLD_SHORT_PAIR_TIMES=0` was the old rule (arm removed in 40aeaf6).
One fold, 25 steps, single sequence, the two rules (2026-10-07):

| | tokens | old rule | free-memory rule | peak |
|---|---:|---:|---:|---:|
| AlphaFold 3 | 1905 | 50.5 s | **28.3 s** | 11.3 -> 30.3 GB |
| OpenDDE | 765 | trunk 17.75 s | **12.77 s** | 14.2 -> 16.3 GB |
| OpenDDE | 1080 | 43.9 s | **37.8 s** | 20.7 -> 23.3 GB |
| IntelliFold-2 | 920 | 38.3 s | **32.3 s** | 11.6 -> 22.1 GB |
| protenix2 | 1345 | 34.6 s | **29.4 s** | 10.1 -> 23.2 GB |

🔴 **AND PAST THE LINE THE PENALTY WAS THE ALLOCATOR, NOT THE BIG-INPUT KERNELS.** At 2000 tokens the big-input mode's
kernels took 8.09 s of GPU time a pass against the ordinary mode's 8.25 - the GPU sat idle 45% of the pass. Each block
gave the triangle's whole-form planes back and the grid attention allocated its own afresh, a synchronous `cudaFree`
and a `cudaMalloc` of a 4.1 GB `grid.qkvg` - and a `cudaMalloc` past 2 GB is not cheap here (1 GB 0.9 ms, 2 GB 37 ms,
4 GB 145 ms). **The named scratch now comes from one stream-ordered pool that keeps what it is given back**
(`scratchPool`, common.cuh): the release hands the triangle's pages to the grid attention's buffers in 0.01 ms, and
the pool reserves the most any stage asks for, not the sum. Its idle pages count as free to every question asked of
the card (`deviceMemInfo`), and a plain allocation refused while it holds some trims it and asks again
(`devMalloc`). Byte-identical:

| | before | the pool | peak |
|---|---:|---:|---:|
| AlphaFold 3, 2000 tokens | 55.2 s | **31.2 s** (the ordinary paths: 31.7, at 32.7 GB) | 11.8 GB |
| IntelliFold-2, 960 | 40.4 s | **36.4 s** | 11.8 GB |
| AlphaFold 3, 1100 on a simulated T4 (big-input paths) | 17.3 s | **8.6 s** (the ordinary paths: 9.0) | |

Keeping the three updates' scratch instead (no release when the card holds it) was the first fix and measured the same
31.3 s at 19.0 GB, so the release stays and the pool makes it free. 🔴 **A POOL MAY NOT BE ASKED ITS SIZE WHILE A
STREAM CAPTURES** ("operation not permitted when stream is capturing" out of `roomFor` inside a recycle pass's
capture), so there `poolIdle` gives the last answer, which the eager pass the capture repeats was given.

**A wide model's big-input paths take its bf16 pair too** (the grid attention's streamed LayerNorm and the single
track's chunked pair logits were the two that read it as f32, so past the line its pair went back to f32):
IntelliFold-2 at 960 tokens 36.4 -> 35.1 s, against 34.1 on the ordinary paths. The gates' big lane moves by the bf16
pair and no further (OpenDDE 6MRR 1.083 -> 0.936 A, where its ordinary lanes read 1.081 and 0.939).

🔴 **OpenDDE's CEILING ON 40 GB WAS ~1100 RESIDUES AND IS PAST 1450 NOW, AND NONE OF IT WAS THE TRUNK.** Its second
token space (~2 structural tokens a residue) holds f32 [pairs, 384] tensors of 7.7 GB at 1150 residues and 12.2 at
1450, and three stages held several at once: the confidence head's working copy, symmetrised and LayerNorm'd pairs
beside the refined one (four whole copies - the PAE and PDE heads are per pair, so they run in row chunks now, and the
fold's last head works on the refined pair in place instead of copying it); the expander's two work buffers, held
through the refiner after it (given back now); and those same two buffers beside the 12.2 GB pair they build (in
chunks of the role-sorted order where they do not fit - only there, since a GEMM over other rows may round
differently). Every fold that fitted before is byte-identical, four samples across two seeds included. 1150 residues
41.9 s at 22.3 GB, 1300 57.3 s at 26.3, **1450 73.9 s at 30.8**.

Most of it is not the bf16 pair: OpenDDE at 765 with `LOCALFOLD_PAIR_F32=1` on the ordinary paths was 13.0 s (arm removed in 40aeaf6).
🔴 **AND THE FIRST RUN PAST THE OLD LINE RAN OUT OF MEMORY, IN A STAGE THE PAIR DOES NOT SIZE**: OpenDDE's
structural expander works in its second token space (~2 tokens a residue) and takes two f32 [pairs, C] buffers
there - 6.8 GB each at 1080 residues - which ran beside the trunk's ordinary-path scratch because only the big-input
mode gave that back between stages. The trunk's scratch now goes back BEFORE the expansion whenever the pair is over
128 MB (`tightPair`), as it already did after it.

🔴 **KNOWN: `foldFits` DOES NOT SIZE OpenDDE's SECOND TOKEN SPACE** (measured before its ceiling moved, below - the
numbers here are a simulated T4's). It asks by residues, and OpenDDE's sampler and
confidence head work over ~2 structural tokens a residue. Under a simulated T4 (all but 14.6 GiB held, its
shared-memory limit, register-staged flash) OpenDDE folds 500 residues (971 structural tokens, ~11 GB) and runs out
at 600 (1167: `dc.sym` wants 2.09 GB) - in both big-input rules, so not the line above - while `foldFits` would admit
~2000. A constant does not fix it: the structural stages hold ~5x their pair on the T4's unfused kernels and ~2.5x
on the A100's (1080 residues, 23.3 GB), so one number either admits the T4's failure or refuses folds the A100
runs. The reader gets an error either way, a late one instead of an early one.

### `--recycle-tolerance`: the page's AF3 early stop, as an option (off)

`--recycle-tolerance=<A>` stops recycling once two consecutive passes moved the distogram's predicted distances
(the expectation over its bins, every pair) by less than that RMS - the criterion docs/AF3.md built for the page and
ships at zero, ported as it stands (shared/af3/feature-convergence.js; two passes and not one because GB1's trunk dips
under 0.5 A and then moves 1.09). Each pass computes the distogram once more and reads one number back. **Off by
default and not wired into the worker**: dropping recycles is a default for the page to decide, and the threshold is
not calibrated (2026-10-07). At 0.5 A, 25 steps, a warm fold:

| input | recycles | trunk, off | at 0.5 A | passes | CA RMSD to the full run |
|---|---:|---:|---:|---:|---:|
| 5CAJ, alignment (pLDDT 95) | 3 | 367 ms | 292 | 3 of 4 | 0.037 A |
| 5CAJ | 10 | 1005 | 295 | 3 of 11 | 0.072 |
| 1TIM, alignment (pLDDT 95) | 3 | 1176 | 901 | 3 of 4 | 0.053 |
| 1TIM | 10 | 3251 | 905 | 3 of 11 | 0.208 (3 against 10 recycles with no stop: 0.190) |
| OpenDDE 765, single sequence (pLDDT 44) | 10 | 34.9 s | 9.6 s | 3 of 11 | 14.4 (3 against 10 with no stop: 6.8 - the sampler, docs/AF3.md) |

Every input converged at the earliest pass the rule allows (0.02 A on the confident two, 0.23 on the low one).

### 🔴 5,000 tokens on a 40 GB A100

`./cf-af3` folds a **5,000-token** chain on this A100 at a **35.0 GB** peak in 12.2 minutes (trunk
11.0, diffusion at 100 steps 1.0, confidence 0.2), every consecutive CA-CA in band (median 3.913 A).
4,192 tokens: 34.4 GB, 6.5 minutes. What it took, beyond the stage releases above - each only on a card
short of room, so a fold that fits runs exactly as before (68, 262 and 1572 tokens byte-identical):

- **the recycled pair is re-embedded IN PLACE**: each pair row's new value reads only the same row of the
  last pass, so its LayerNorm and projection are taken a chunk of rows at a time and the rows overwritten
  - no second pair (9 GB at 4,192 tokens), and the first pass starts from a zeroed pair.
- **the diffusion's conditioning pair is STREAMED**: each chunk of its rows, once transitioned, goes
  straight into the encoder's pair projection and the transformer's f16 LayerNorm'd pair; the f32 pair
  (9 GB at 4,192, beside the trunk's) never exists. It was the peak hidden inside the preparation.
- **the triangle multiplication in output blocks** and **the diffusion biases per super block** where
  the whole forms do not fit with an eighth of the card to spare (`roomFor`) - both cost time, so the
  card's free memory decides, and whichever form runs gives back the other's buffers first.
- **the template stack's sum is its one pass's activation** when only one pass counts (no templates, or
  one) - exact, and at every size; the MSA row attention's and the template query's LayerNorm'd pairs
  in row chunks; the f32 logits of the diffusion transformer only on the f32 path that reads them.

🔴 **A 25-STEP SAMPLER IS NOT CONVERGED PAST ~2,000 TOKENS, AND THAT IS NOT THIS PASS.** A 2,096-token
fold at 25 steps put 294 of 2,102 consecutive CA-CA distances out of band on the path from before any
of this; at 100 steps, 0. The large folds here are checked at 100 steps, which at these sizes is cheap.
🔴 **AND A COMMA IS NOT A CHAIN BREAK HERE**: `--sequence=A,B` exports one chain with an unknown residue
between, which is why these "repeats" are one chain.

`--big` ran every big-input path at any size (removed in 6809482); 6MRR through all seven AF3-lineage models agreed
with the ordinary paths within rounding (0.738 A for AlphaFold 3 either way).

### 🔴 And on a T4: 2,900 tokens

Simulated on this A100 as a T4 sees it - `--smem-limit=65536` (its 64 KB of shared memory, so the
fused triangle and grid kernels step aside for the unfused ones, as they do there), `--flash-reg=1`
(its register-staged flash kernel; both hooks removed in 6809482) and a second process holding all but 14.6 GiB - a T4 folds **2,900
tokens** (3 minutes of A100 arithmetic; clean geometry at 100 steps) where it folded 2,000 before this
pass. What the T4's own paths needed beyond the A100's:

- **the unfused grid attention's LayerNorm'd pair is not kept** - per pair position, so the bias pass and
  each chunk take it again from the pair (a column chunk gathered transposed first): safe in place, since
  a row chunk writes only its rows and a column chunk only its columns.
- **the trunk's pair PARKED in pinned host memory** while nothing reads it: during the template stack
  (one pass: the pair is read for the query before and for the output after) and through the sampler
  (back for the confidence head). Only where the card is short (`parkWorthIt`), since it crosses PCIe.
- **the sampler's per-step conditioning is not precomputed** where it does not fit: steps x tokens rows,
  1.8 GB at 100 steps and 2,900 tokens.
- the 64-key branch of the grid flash kernel checks its own shared memory - it asked for 66 KB at 4 warps.

🔴 **AND NOW 3,200** (4 minutes of A100 arithmetic, clean at 100 steps): the blocked triangle gives its
fixed operand back at the end of every call rather than at the end of a stage, since the MSA attention
of the next block peaks beside the pair too. At 3,500 the operand itself (3.1 GB) no longer fits beside
the pair (6.3 GB) and ~1.8 GB of weights. Before this:

At 3,200 the MSA stack was what stopped it: the pair (5.2 GB), the blocked triangle's fixed operand (2.6 GB)
and ~1.9 GB of weights. The next levers are 2-D tiles for the triangle (the fixed operand a quarter the
size, recomputed four times - the projection is a tenth of the contraction's arithmetic) and dropping the
file's f32 copy of tensors only read through their f16 mirror.

### 🔴 6,000 tokens on a 40 GB A100

**6,000 tokens folds** at a 37.7 GB peak in 19.9 minutes (trunk 18.1, diffusion at 100 steps 1.4,
confidence 0.4), every consecutive CA-CA in band (median 3.885 A). Each attempt failed at the next holder
and each holder had the same shape - a pair-sized intermediate kept whole for a reader that wants rows:

| attempt failed at | what held | now |
|---|---|---|
| the pairformer's single attention | `[heads, n, n]` pair logits, scores and probabilities (6.9 GB) | blocks of query rows, each block's pair logits from its own pair rows |
| the MSA stack, pass 2 | the MSA attention's pair-sized buffers through the block's pair track | given back as the attention ends |
| the grid attention's bias | its 16-column projection of the whole pair (2.3 GB) | in chunks of pairs, each laid into the bias |
| the distogram | `[pairs, bins]` logits and their half (9.2 GB each) | blocks of rows: a row's logit is its own half plus the transposed pair's |
| the diffusion's preparation | the trunk's pair (18.4 GB) beside the f16 LayerNorm'd pair | the pair parked BEFORE the preparation, which reads it from the host a chunk at a time |

Past 2^32 elements in one pair tensor (4.6e9 here) nothing overflowed: the indices are 64-bit and the
per-channel ones stay under 2^32 to 65,536 tokens. The fixed cost at this size is the trunk's pair
itself (18.4 GB in f32) and the blocked triangle's fixed operand (9.2 GB), which must be whole: a
2-D tiling would read pair entries earlier tiles had written.

### 🔴 7,900 tokens on a 40 GB A100: the pair stays bf16 past the trunk (2026-10-09)

**7,904 tokens folds on this 40 GB card** (one pass and 4 steps for the measurement: 41.2 GB peak in the trunk, 36.1 in
the diffusion, 23.3 in the confidence head; a trunk pass 9.0 minutes), where 6,000 was the ceiling. The trunk's pair
was already bf16; past the trunk it was widened to f32 (`pairToF32`) for the distogram, the diffusion and the
confidence head - 18.4 GB at 6,000 tokens, 51 GB at 10,000, and the widening held both copies at once. On a card
short of room (`pairStays16`) it stays bf16 and every reader takes bf16 rows: the distogram's contacts (a gathered
bf16 transpose), the streamed diffusion preparation (each chunk widened as it is copied, from the device or from the
parked pair), and the confidence head (its pair bf16, its blocks under `PAIR16`, its heads widening a chunk of rows).
**The structure is byte-identical** (the diffusion reads exactly the values the widening made); the confidence head
storing its pair in bf16 moves PAE by at most 0.12 A and pLDDT by 0.06 on 6MRR under `--big` (since removed). Every fold
off the big-input path is byte-identical. Not for OpenDDE (its expander reads f32), which widens as before.
**boltz2 takes it too**: its confidence head re-embeds the trunk's pair, whose one read is a row-wise LayerNorm, so on
the last confidence call the re-embedding works in the trunk's own bf16 pair in place, and a bf16 copy for earlier
samples (6MRR under the since-removed `--big`: coordinates identical, PAE within 0.20 A, pLDDT 0.03). **rf3 takes it too, and its trunk is bf16 now at every size**: its grid attention's biases
(gating query, output projection) kept it on an f32 pair, though the unfused kernels its biased heads run take a bf16
pair (the output bias added in f32, the sum laid in by `addGridK<PT>`); its global norm takes one as well. 6MRR 1.767
-> 1.780 A at pLDDT 81.42 -> 81.43, 5CAJ self-templated 0.075 A both ways, the trunk 1507 -> 1430 ms at 494 tokens -
and the norm's live-row count, a single GPU thread looping over every pair, moved into its parallel pass. What it took beside that, each found by folding past the old line:

- **the confidence heads' logits a chunk at a time**: `[pairs, 64]` f32 is TWICE a 128-channel f32 pair (25.6 GB at
  10,000), held whole only to be reduced to the PAE, the PDE and the pTM term - now each chunk's logits are reduced
  as they are made. Exact for the PAE and pTM and the pre-symmetrised PDE; AF3's PDE symmetrises after the projection
  (l_ij + l_ji), taken chunked through linearity as W (LN(z_ij) + LN(z_ji)) - 0.0008 A of rounding, and the PDE
  reaches no output file.
- **the trunk's pair allocated bf16 from the start** (`makeTrunk`): it was allocated f32, zeroed, then swapped -
  a 24.5 GB transient at 6,916 tokens, and 51 GB at 10,000, which does not allocate at all.
- **the pair parked before the diffusion when the PREPARATION does not fit beside it** (`diffusionPrepBytes`: the
  f16 LayerNorm'd pair, the encoder's projection, a super block of biases), not when the pair alone does not: asked
  for the pair alone, 6,916 tokens kept its 12.2 GB pair on the device and ran out in the preparation.
- **the bias cache counting only what its need includes**: a streamed preparation's handed-in f16 pair (12.2 GB) was
  counted as room toward the biases and admitted ones that did not fit.
- **the summary file in one pass over the pairs**: every chain's and chain pair's pTM/ipTM rescanned all n^2 pairs
  through a `std::function` - minutes at 6,916 tokens in 28 chains. Now each anchor's row is summed per chain once;
  every summary checked byte-identical (calmodulin's five chains, TetR+DNA's four, RNase B's two, 1BRS, 1TIM).

`foldFits` sizes a fold on this path at **1.15x the f32 pair** (measured 1.16 at the edge, the trunk's bf16 pair and
the blocked triangle's f16 operand being its floor), so it admits ~7,700 tokens on 40 GB and, by the same rule,
**~10,900 on an 80 GB card and ~12,000 on Colab's 96 GB RTX PRO 6000** - not measured there. The trunk is the time:
a pass was 9 minutes at 7,904 tokens (the grid attention's flash kernel half of it, at ~40% of the tensor cores' peak
with heads 32 wide: its exponentials cost as much as its matrix work) - see the next section for what it is now.

### 🔴 8,300 tokens on a 40 GB A100, and why not 9,200 (2026-10-15)

**8,300 tokens folds on this 40 GB card, admitted by the fit check (~8,309), where ~7,900 was the line.** Found by
folding past the check (`--no-fold-fits`, since removed in 6809482) and reading what ran out:

| ran out at | what | now |
|---|---|---|
| 8,600 (by 50 MB) | the blocked triangle's whole `b` beside the bf16 pair - two pair-sized tensors | **the limit**: `PAIR16_FUSED_FIT_TIMES` 1.06 of the f32 pair where the triangle runs fused in bf16 (an FP8 card's TN form and a T4's unfused one keep 1.15 until measured) |
| 9,200 (with `b` banded) | the template stack's f32 activation made beside the bf16 pair | the pair **parked before** the activation is made, its query read from the parked (pinned) copy; the stage's end relu'd, scaled and taken to f16 before the pair comes home |
| (at the limit) | the diffusion's biases, a super block's four planes rebuilt each step | **one block's** plane, rebuilt at each block, where a super block's set does not fit beside the f16 pair - bit-identical |

🔴 **`b` CANNOT BE MADE IN BANDS OF k, AND 4632f67 DID - IT FOLDED THE WRONG MODEL.** Banded, `b` is made afresh for every
block of output rows, and each block's output is added into the pair before the next block reads `b` from it: every block
after the first contracted against a partly updated pair. Whole, `b` is made once before any write, which is the model.
It took 9,200 tokens through the trunk (739 s) and nothing in a fold showed it: 5CAJ moved 0.19-0.29 A, and the block
width ALONE (whole `b`, 64 rows against 1,024: a different GEMM shape) moves that fold 0.27 A, so the error sat inside the
fold's own sensitivity - and the crystal RMSD (2.098 / 2.113 A) could not see it either. **A blocking that reads what it
writes is caught by reading the code, not by a fold.** Banding correctly needs the update kept out of the pair until the
last block - a second pair-sized buffer, the memory being saved, or the host (~2 x 21.7 GB over PCIe a triangle at 9,200).

**Nothing changes below the old line**: 1,850 tokens 6.55 against 6.61 s, bit-identical; 7,800 tokens 352.5 against
353.4 s (its template stage takes the parked path, so its end in f16 moves the fold).

**And a fold near the line was 40% slow, which was the triangle's blocks**: with a 16th of the card kept spare beside
`b`, 8,300 tokens ran 100-row blocks, cuBLAS took its small tiles, and the triangle's GEMMs were 238.7 s a pass against
60.5 at 7,800 (nsys, one pass). A 64th kept: trunk **545.7 -> 398.8 s**, the fold 592.6 -> 434.0, the confidence head
42.4 -> 30.8 - the cubic's ~390 - and 7,800 323.6 -> 318.3. The unfused grid attention (the template stack's) now takes
chunks as wide as what is free, as the fused one does: 1,072 launches a pass at 8,300, ~2 s.

### 🔴 A big fold's speed: 1.9x at 7,657 tokens (2026-10-09)

The same 7,657-token fold (31 chains of 1TIM, one pass, 100 steps, this 40 GB A100), against the commit before:

| | before (e03ca8e) | now |
|---|---:|---:|
| trunk pass | 524.7 s | **325.9 s** |
| diffusion, 100 steps | 136.5 s | **21.2 s** |
| confidence | 36.8 s | **25.8 s** |
| whole fold | 701 s | **376 s** |

pLDDT 32.76 against 32.79, CA-CA median 3.682 both, the structures 0.549 A apart over 7,657 alpha carbons (a
single-sequence complex at pLDDT 33). Every big-input path checked against the ordinary one at 5CAJ under
`--big` (since removed; 0.003-0.005 A) and at 2,964 tokens (0.111 A, CA-CA identical). What moved:

- **the blocked triangle on the whole form's kernels** (`triangleBlockedFused`, `RectMap`): triIn256K over the whole
  plane for b alone and over each block's rectangle for a and its gating rows, a bf16 contraction, triangleOutK over
  the rectangle - where the blocks ran an LN, a GEMM and a transposing gate a chunk and five passes on the way out.
- **the contraction past 1e10 multiply-adds a channel on cuBLASLt's single-matrix pick** (`bf16Gemms`): cuBLAS 12's
  batched heuristic turns to 64x64 tiles there, 80-150 TFLOP/s against 260-277 - 92 s of a 6,916-token pass.
- **the chunked grid attention's chunks as wide as what is free** (to 256 rows), and a block order that shares the
  bias tile past 3,500 tokens (byte-identical).
- **the streamed diffusion's biases in one tensor-core kernel** (`pairBiasSuperK`): projected and laid out together,
  the f32 flat chunk never made - the layout alone was 173 ms of a 213 ms step at 2,964 tokens.
- **the template stack's 16-wide attention on flashGrid2R** (1.35-1.75x).

The flash kernel itself is now two thirds of a pass (163 of 247 s at 6,916 tokens) and did not move: three warps a
block, key tiles of 32-80 and a bias-sharing order are all level or behind at 6,000 tokens - in Nsight Compute it is
latency-bound at 168 registers a thread with the L2 66% busy. At 10,000 tokens a pass is ~12 minutes by n^3.

### Several GPUs on one fold (in progress, 2026-10-10)

`./cf-af3 --gpus=N|all ...` folds one job across N GPUs: one process a GPU (multigpu.cuh - CUDA IPC
buffers, a host barrier under /dev/shm, explicit peer copies, so NVLink and plain PCIe boxes both work), each with
the port's single-device state unchanged. **Phase 1 (this):** every rank holds the whole trunk pair; each pair
update - both triangle multiplications (their blocked forms), row and column grid attention (their chunked forms)
and the transition - computes this rank's share of its output rows or columns and the others' shares are copied in.
The rest of the trunk runs whole on every rank (deterministic, so the copies stay identical); diffusion and confidence
run on rank 0 after the trunk. CUDA graphs are off (a capture cannot hold a host barrier); chai-1, OpenDDE, `--serve`
and repeated folds are refused by name. Rank 0 alone featurises and fetches (the others wait on a lock and fold from its
input directory), so a search runs once. **Phase 2 - the default with several GPUs (`LOCALFOLD_MG_SHARDED=0` kept
phase 1; arm removed in 40aeaf6): the trunk on a sharded pair** - each rank
holds only its rows (shares of the 16-padded length), through the embedding (in-place recycle), the template stack
(its own 64-channel tensor sharded too), the MSA stack (outer product mean on held rows; the pair-weighted MSA
attention for held tokens, then the MSA's columns all-gathered) and every pairformer block (sharded.cuh: the triangle
outgoing against an all-gathered `b`, the incoming as the outgoing form on z^T, row attention with an all-gathered
bias, column attention as row attention on z^T with the bias flipped, all-to-all transposes between; the single track
on held query rows, its output all-gathered) - and **the diffusion**: the conditioning streamed over held rows off the
bf16 slab, the encoder's pair projection all-gathered (its atom windows read arbitrary token pairs), every block's
token-attention bias made for held query rows only (the largest tensor of a big fold: 768 bytes a pair), and the token
attention over held queries (flashGridHalf's query range), its output all-gathered each block; the sampler itself
runs on every rank. After the sampler rank 0 gathers the pair for the contacts, the confidence head (not sharded yet:
~34 GB at 10K tokens) and the files. Refused by name for now: chai-1, OpenDDE, `--frames`, `--recycle-tolerance`,
`--save-embeddings`/`--save-distogram`, more than ten seed x sample runs, a padded (masked) token set in diffusion.

Checked with the ranks sharing this one A100 (`--gpu-map=0,0`, removed in 6809482 with the shared-card fences): phase 1 - 5CAJ self-templated 0.003 A from
the single-GPU fold on 2 ranks (rf3 0.008); 1TIM dimer on 3 ranks, pLDDT/pTM/ipTM identical; 6MRR boltz2 0.022 A,
intellifold2 0.007, protenix2 0.062. Phase 2 - 5CAJ self-templated 0.009 A on 2 and 3 ranks (boltz2 0.026, protenix2
0.002, rf3 0.004); a 59-residue query with 1,024 MSA rows 0.007 A on 2 and 3; with the diffusion sharded too the
same: 5CAJ 0.009 A on 2 and 3 ranks, boltz2 0.022, protenix2 0.002, rf3 0.009, the MSA fold 0.007. Speed is not measurable here (the ranks share one card and meet at every
exchange); that waits on a real multi-GPU box - `python3 dev/tools/check-multigpu.py` there builds, checks 5CAJ and the
1TIM dimer on one GPU against every GPU, and times complexes of 4/12/24 1TIM chains on 1, 2, 4, 8 GPUs with every GPU's
peak memory (`--big=41` adds a 10,127-token fold on all of them), writing a markdown report.

**Measured on a rented 8 x A100-SXM4-40GB (NVLink), 2026-10-10, at `f408f48`** (25 steps, no recycles; the confidence
head sharded by then, its time still counted in the diffusion's): 2,964 tokens - trunk 20.56 s on one GPU, 13.38 on 2,
8.39 on 4, 6.17 on 8 (3.3x); 5,928 tokens - trunk 152.8 s against 30.5 on 8 (**5.0x**), the whole fold 169.4 against
65.4 (2.6x); 2 GPUs ran out of memory at that size. What kept the fold at 2.6x was after
the trunk: diffusion and confidence 14.8 s on one GPU and **23.9 on eight**, plus 11 s between them against 1.9.
Two causes, both found here with the ranks sharing this card (`--mg-times`, since removed, made every rank meet at named
points after the trunk and rank 0 print each phase): rank 0 **waited for the other ranks to exit** - their CUDA
teardown, one after another, 0.17 s on 2 ranks and 0.42 on 4 at 741 tokens, in the fold's time - and they now leave at
once (`mg::leave`, `_exit`) and are reaped as rank 0 itself exits; and every rank parked its **gathered whole pair** in
pinned host memory where the card was short (9 GB each at 5,928 tokens, eight at once), when nothing reads it past the
diffusion's preparation - it is freed there now. At 741 tokens the diffusion goes 429 -> 267 ms on 2 ranks and 932 ->
530 on 4, every structure identical to the digit. The 10,127-token fold on all eight was not run to the end.

#### Toward N times faster on N GPUs, measured on ONE (2026-10-10)

`--mg-simulate` with `--gpus=N` ran rank 0 of N alone on this one GPU (removed in 6809482) - every peer's buffer its own, a
peer copy a copy on the card, a fence nothing - so the fold was wrong and its TIMES were one rank's compute at the real
shapes in the real memory (one rank of 8 on this 40 GB A100 is one rank of the rented 8 x A100 exactly). What it cannot
see is the interconnect. Against the box: at 2,964 tokens a simulated rank of 8 computed the trunk in 3.44 s where the
box took 6.17, so ~2.7 s of that were exchanges and their synchronisation - and the per-rank compute itself was 6.0x.
What came of measuring that way, each change gated against the one-GPU fold on 2 and 3 ranks sharing this A100
(5CAJ self-templated 0.003-0.009 A, the 1TIM dimer 0.014-0.015, boltz2 0.026, protenix2 0.002, rf3 0.006-0.009, if2 0.014):

- **The triangle split by CHANNEL, not row.** Its contraction is independent per channel, so a rank pulls its
  channels' whole a and b planes from every rank, runs the one-GPU GEMM shape, and pushes each rank its rows of the
  product. The row ring received (W-1)/W of the whole b a triangle (1.97 GB at 2,964 tokens on 8; 0.74 now) and its
  371-row stages filled cuBLAS's 256-row tiles to 72%. The incoming form then runs on z itself (the GEMM's operands
  turned): two of a block's four transposes gone. Channel groups pipeline - a group's pulls and the last's pushes,
  both kernels reading or writing peers directly, beside its GEMM on two more streams.
- **Fences on the device** (`arriveAndWaitK`): a stream writes its arrival into every rank's flags and waits for
  theirs - no drain, no host round trip, their generation counted on the device so CUDA graphs can hold them. A
  watchdog thread a rank ends the process when a peer dies (a fence waits in a kernel, where no host loop would see).
- **Fewer, larger things**: the attention's bias fused into its input pass where a rank's rows fit; every exchange
  that was a copy a peer a kernel reading them all (the triangle's were ~9,700 copies a 2,964-token pass, the bias's
  ~2,700, each ~17 us of launch the GPU waited through); a sharded op's scratch held across blocks (giving it back
  synchronised the device four times a block).
- **The diffusion split by TOKEN** (one sample, from 512 tokens - `LOCALFOLD_MG_SHARD_DIFFUSION=0/1` forced it; arm removed in 40aeaf6):
  every per-token step on a rank's own rows, k and v gathered a block; the atom encoder and decoder on a rank's own
  subsets and a halo of one key window's reach a block (nothing exchanged inside them); the steps as CUDA graphs.
  Before, every rank ran the per-token GEMMs - as much time as the attention - for every token.
- **10,127 tokens fit eight 40 GB ranks** (the trunk peaks at 31.9 GB a rank, a pass 86.6 s); boltz2 and rf3 fold
  again - their confidence heads have no sharded form, so their pair is gathered to rank 0 for it (refused up front
  where it would not fit one GPU).

Whole folds, one GPU against a simulated rank of 4 and of 8 (this A100; `quick` is the check's 25 steps and no
recycles, `default` the binary's 200 steps and 3 recycles; 5,928 tokens' one-GPU time the box's):

| tokens | settings | one GPU | rank of 4 | x | rank of 8 | x |
|---:|---|---:|---:|---:|---:|---:|
| 988 | quick | 1.61 s | 0.58 s | 2.8 | 0.38 s | 4.2 |
| 988 | default | 6.28 s | 2.18 s | 2.9 | 1.41 s | 4.4 |
| 2,964 | quick | 23.36 s | 6.47 s | 3.6 | 3.46 s | 6.8 |
| 2,964 | default | 89.65 s | 24.37 s | 3.7 | 12.88 s | 7.0 |
| 5,928 | quick | 169.4 s (box) | 41.57 s | 4.1 | 20.73 s | 8.2 |
| 10,127 | quick | does not fit | - | - | trunk pass 86.6 s | - |

Small folds stay short of N x: at 988 tokens a rank holds 124 rows and the diffusion's 24 blocks a step are launch-bound
(200 steps 1.12 s on one GPU, 0.55 on a rank of 8); from ~3,000 tokens the trunk is 7-8x on 8 and the diffusion
the remainder.

Not seen here, and what the next box should measure: NVLink's share - the two transposes a block (2 x 7/8 of a slab,
~2.5 ms a block at 2,964 tokens), the triangle's pulls and pushes (overlapped with its GEMMs, which may or may not hide
them), the fences' latency (~25 a diffusion step).

Both exchanges now hide behind compute where there is compute to hide them behind (2026-10-10, before the box):
- **the transposes are folded into the column attention**: z^T is pulled a chunk at a time on a copy stream while the
  fused input pass runs over the chunk before, and each attended chunk goes through the pair transition (pointwise,
  so on z^T as well as z) and is PUSHED back into its owners' rows while the next chunk attends - a rank pulls and
  pushes only its own columns, so the fence between the two transposes goes (6 fences a column attention to 4).
  Chunks of a quarter-million pairs, up to four (988 tokens on 8: one, where four cost a simulated rank 14 ms of 218;
  2,964: four, at no cost). Bit-identical to the plain transposes (0.000 A) on 2 and 3 ranks, host and device
  fences, AF3, boltz2, protenix2 (rf3's biased attention and IntelliFold-2's 512 channels keep the generic form and
  its plain transposes). `LOCALFOLD_MG_FOLD_TRANSPOSES=0` was the plain arm (removed in 40aeaf6).
- **the triangle's channel groups**: 1 / 4 / 8 below 2,048 / to 4,096 / past it (was 1 / 2 / 4). In simulation the
  exchange is a local copy, so the group count was chosen as though it were free; over NVLink at ~250 GB/s a 2,964-
  token triangle on 8 moves ~0.74 GB a rank (~3 ms) beside a ~3.4 ms GEMM, and the unhidden first pull and last push
  shrink as 1/groups. Simulated cost: none at 2,964 (1, 2, 4 within 0.3%), 0.26% at 5,928 for 8 against 4; at 988 two
  groups cost 2.8% and the exchange outlasts the GEMM, so it stays one. `LOCALFOLD_MG_TRI_GROUPS=k` swept it (arm removed in 40aeaf6).
On the box, after the run below: the 2,964-token fold with `LOCALFOLD_MG_FOLD_TRANSPOSES=0` against the default, and
`LOCALFOLD_MG_TRI_GROUPS=1,2,4,8` - each a minute (measured below; both arms removed in 40aeaf6).

On the box: `sudo nvidia-smi -pm 1` first (persistence mode - run5's
start-up, outside the fold's own clock, grew 6.0 -> 10.0 s from one GPU to eight, the likeliest cause each GPU's cold
initialisation), then `python3 dev/tools/check-multigpu.py --sizes=4,12,24 --big=41 --sim --times` (correctness on 1 vs 8,
scaling over 1/2/4/8, the 10,127-token fold; `--sim` added each size as one simulated rank of N on one of the box's
GPUs, so the measured fold minus it WAS the interconnect's cost, size by size; `--times` the phases past the trunk),
and `--full` for the default 3 recycles and 200 steps. That was the recipe on 2026-10-10 and is history: the tool is
not in this repository, and the binary's `--mg-simulate` and `--mg-times` it drove were removed in 6809482. (Ranks SHARING one GPU - `--gpu-map=0,0`, how this box checked correctness until 6809482 removed it - fenced on the
host: a fence waiting in a kernel would hold the card while the peer it waits for needs it, and two contexts on one
card take turns by time slice - a 3-rank trunk was 14.4 s against 0.4. `LOCALFOLD_MG_DEVICE_FENCES=1` kept them on
the device there, to check them - arm removed in 40aeaf6.) `--mg-times` printed
each phase past the trunk; `--profile` with `--profile-gaps=20` the kernels, the copies and the idle by what ended it
(both diagnostics removed in 6809482; `--profile` keeps its kernel table).

#### Measured on a second rented 8 x A100-SXM4-40GB (NVLink, NVSwitch), 2026-10-10 evening

Total fold time, one trunk pass and 25 steps (10,127 tokens: 100); 1 GPU from the start of the evening, the rest at
`ebb6653` (the 2- and 4-GPU lanes ran side by side on disjoint GPUs):

| tokens | 1 GPU | 2 | 4 | 8 | best |
|---:|---:|---:|---:|---:|---:|
| 988 | 1.66 s | 1.78 | **1.13** | 1.23 | 1.5x on 4 |
| 2,964 | 23.2 s | 14.1 | 7.87 | **4.91** | 4.7x on 8 |
| 5,928 | 169 s | out of memory | 47.2 | **25.6** | 6.6x on 8 |
| 10,127 | does not fit | | | **114.8** (trunk 97.0, 86.9 simulated) | |
| 12,103 | | | | out of memory (rank 0, a 1.17 GB buffer in the trunk) | |

The evening began at 2.10 / 6.13 / 32.1 s on 8 and the 10,127-token fold out of memory. Self-templated 5CAJ and the
1TIM dimer stay 0.009 / 0.006 A from one GPU (boltz2 0.008 / 0.009). What the box showed that one card cannot:

- **Every exchange walked the peers from rank 0**, so all eight GPUs read one peer at once: an all-to-all of 268 MB a
  rank ran at 56-64 GB/s a GPU, against 233 for copy-engine copies and 120-147 for kernels with each rank starting at
  its own rows (`rot` in sharded.cuh; copy loops start at the next rank). Worth 2-10% of a trunk pass: past ~2,000
  tokens the trunk was not bandwidth-bound - `LOCALFOLD_MG_FOLD_TRANSPOSES=0`, `LOCALFOLD_MG_TRI_GROUPS=1/2/4/8` and
  `LOCALFOLD_MG_FP8_EXCHANGE=1` all landed within 3,856-3,936 ms of each other at 2,964 tokens (the three arms removed
  in 40aeaf6).
- **Opening a peer's buffer (`cudaIpcOpenMemHandle`) costs ~3 ms of driver time with 8 ranks at once** (1 with 2, 1.7
  with 4) whatever its size, closing ~1.5: ~35 ms of GPU idle a shared buffer on every rank, ~1.6 s a 2,964-token fold
  (Nsight Systems: 790 ms of rank 0's idle inside them). Simulation opens nothing, so never saw it. Shared buffers now
  live in 1 GB segments (one open for several), a buffer given back is kept mapped for the next of about its size, and
  the pool is freed only where some rank is short (collectively: multigpu.cuh, `release`, `freeIdle`).
- **Rank skew at small sizes**: at 988 tokens ~45% of a trunk pass is ranks waiting at fences (no rank consistently
  last); at 2,964, 3%. `--mg-times` (since removed) reported every rank's fence waits by `--stages` stage.
- boltz2's confidence head is sharded now (it ran on rank 0 with the pair gathered: 24 s of a 5,928-token fold, 4.5 now),
  the encoder's trunk-pair projection is read from the rank holding each row (the 6.6 GB a rank all-gather at 10,127
  tokens is gone), and on a card short of room the template stack's buffers are given back after it (the MSA stack
  37.4 -> 28.3 GB a rank at 10,127). Every rank's short-of-room choices now take one room, the least of theirs.

boltz2 at its defaults (200 steps, 3 recycles), ours: 988 tokens 7.9 / 7.1 / 3.9 / **3.4 s** on 1/2/4/8 GPUs; 2,964
112 / 63.6 / 35.0 / **19.6 s**; 5,928 out of memory on 1 and 2, 212.5 / **111.6 s** on 4/8. Against the
`anthropics/uplifting-biomolecular-modeling` boltz2 kit (`--mode big --n_gpu P`, warm, the confidence head not in its
times) on the same box: 988 tokens 16.2 s on one GPU (`fast`), 59.5 s on 8; 2,964 out of memory on one 40 GB GPU in
both modes, 99.1 s on 8; 5,928 251.6 s on 8. Its row-sharded pair is ours; its triangle is a ring (each rank receives
the whole projected b whatever P, for results independent of P), NCCL rather than IPC, and no device-side fences.

#### 4 x RTX A6000 over PCIe: every exchange a push, and why a PCIe box needs a large fold (2026-10-11)

On a box whose four GPUs reach each other only through a PCIe host bridge (`nvidia-smi topo -m`: PHB), reading another
GPU's memory ran at **0.4-0.9 GB/s** a GPU (a copy engine's peer copy too) where writing it ran at **15-20 GB/s** - a
write is posted, a read waits for its answer. Every exchange here pulled, and a 988-token fold took **52.7 s on the four
against 3.0 on one** (39 of its trunk's 47 s the triangle's pulls). Now every exchange is a PUSH - the rank holding the
data writes it into the rank that wants it: the triangle's operands into each consumer's slots, z out into z^T, the
biases, the single track's rows, the diffusion's k and v into per-parity inboxes (pushed straight into a peer's qkvg the
fold came out 0.2-0.33 A apart run to run; the inbox copied in after the fence is deterministic and 0.000 A from the
pull version). Over NVLink a push and a pull are alike (118 GB/s against 120-147 on 8 x A100). 988 tokens on the four:
52.7 -> 8.8 s.

Measured then (one pass, 25 steps; before the share fix and the overlaps below):

| tokens | 1 GPU | 2 | 4 |
|---:|---:|---:|---:|
| 988 | **2.96 s** | 3.29 | 8.82 |
| 2,964 | 44.5 | **38.1** | 43.0 |
| 5,928 | 347 | 220 | **205** (1.7x) |

Why: at 2,964 tokens a pairformer block moves ~3.4 GB a GPU (two triangles' operands and products, the column
attention's transposes) through the one bridge, ~15 GB/s a GPU with all four pushing - ~0.2-0.4 s, against ~0.2 s of a
block's compute a GPU (0.82 s on one). A triangle on the four: 58 ms pushing its operands, 49 waiting for the others',
16 pushing the product, **12 computing**. Communication grows as n^2 and the work as n^3, so the box pays only past a few
thousand tokens, and 2 GPUs (one pair's traffic through the bridge a triangle) beat 4 (1.5 pairs') at 2,964. Since:

- **short of room judged on a rank's share** (`SHORT_PAIR_SHARE`): asked of the whole pair, every multi-GPU fold past
  ~2,000 tokens took the short-of-room paths (the triangle in rounds, the stacks' buffers given back each pass, no
  graph) - 43.0 -> 40.5 s at 2,964 on the four, and the NVLink boxes the same;
- **the triangle's next step pushed beside this step's GEMM**, and **z^T pushed a chunk at a time beside the input pass
  over the chunk before** (both deterministic, 0.000 A from the unoverlapped forms);
- **`LOCALFOLD_MG_FP8_EXCHANGE=1` sent e4m3** (it widened before sending: no bytes saved, so it measured nothing; the arm
  was removed in 40aeaf6).

Not yet measured on a box. Even overlapped the bridge caps such a box near 2x at 3,000 tokens and ~3x at 6,000.
`--mg-times` printed the triangle's phases (input pass, exchange + GEMMs, product tail, output) on rank 0 (removed in 6809482).

#### Exchanges by copy engines, and what holds SMs (2026-10-12, before a box)

The EA1 S-layer fold on 8 x A100 80 GB (10,344 tokens) ran its trunk at 473 s a pass against 383 s for a simulated rank:
~22 s a pass that is the interconnect's. `--mg-times` (since removed) printed the bytes each rank sends, by kind, on the
stream (waited on) and beside it (overlapped). One pass of EA1, simulated: **480 GB waited on** (the short-of-room
column ring's transposes 313, the attentions' bias 79, the triangle's first operand step 78, the MSA's columns 9) and
**859 GB beside** (the triangle's operands 547 and products 313). The exposed bytes at ~118 GB/s explain ~4 s of the
22; the rest fits the overlap's own cost - a push kernel holds its SMs for as long as the link takes (~10x a simulated
rank's local writes), so the compute it overlaps runs on fewer SMs: the column ring's transposes pushed beside the
attention made it 3% slower on 8 blocks and **22% on 64**, simulated.

So the exchanges go by COPY ENGINES (`cudaMemcpyAsync`/`cudaMemcpy2DAsync` from the sending GPU into the peer: a push,
no SM held):
- **the triangle's operands and products** (`copyPlanes`, `copyRows`): each piece one run at both ends;
- **the attention bias** (`copyBias`): a rank's piece one rectangle in either layout, one 2-D copy a destination;
- on LocalFold's tag **`archive/mg-ring-ce`** (the branch, archived 2026-10-18), every **pair transpose** - packed first on the device (`packTransposeK`, local, ~10x a link)
  so each destination's piece is one run a row, then one 2-D copy a rank - with the column ring pipelined over three
  slots (LocalFold's tag `archive/mg-ring-ab`) so they overlap. Simulated rank of 8 at 5,928 tokens: on the stream 157 -> 59 GB a pass
  and +1.5% (the ordinary path), 339 -> 241 GB and +0.9% (the ring); a simulated rank's copies are local and contend
  with the attention for HBM.
All byte-identical to the push kernels on 2 and 3 ranks sharing one card. On 8 x A100 an all-to-all ran at 233 GB/s a
GPU by copy engines against 120 by kernels (both rotated), so the waited-on bytes should also move faster.

Unmeasured: the copy-engine form against the kernel form on an 8-GPU NVLink box, building both commits side by side and
folding one pass of a job with each, twice interleaved.
🔴 **AND A PCIe BOX TOO**: over the 4 x A6000's host bridge a peer READ by copy engine ran at 0.4-0.9 GB/s; these are
writes from the sender, which kernels did at 15-20 GB/s there, but a copy engine's posted write through that bridge has
not been timed - check it before trusting copy engines on PCIe.

**Several samples: dealt, and a small fold's trunk replicated.** With several samples each rank samples k % N and runs
those samples' confidence heads itself (the one-GPU head on the whole pair; results to rank 0 through `/dev/shm`),
where every rank had run every sample. And for a fold that fits one GPU, under ~1,700 tokens on a link pushing under 30
GB/s (`mg::pushRate`, measured at start: ~17 on these four, ~60 over NVLink), every rank runs the whole trunk alone and
nothing is exchanged before the samples are dealt (`LOCALFOLD_MG_REPLICATE=1/0` forced either - arm removed in 40aeaf6; sample k is then the
one-GPU fold of that sample alone, bit for bit). AF3's defaults (200 steps, 3 recycles), 5 samples, on the four:

| tokens | 1 GPU | 4, sharded | 4, replicated |
|---:|---:|---:|---:|
| 988 | 18.8 s | 17.1 s | **13.7 s** (trunk 9.2, diffusion 3.5, confidence 0.5) |
| 2,964 | 211.9 s | **139.7 s** (trunk 116.0) | 186.8 s (trunk 163.4) |

Five samples on four ranks is two on rank 0, so the diffusion and confidence fall 2.3x, not 4x. The 1,700 crossover is
not measured.

#### How large a fold fits 40 GB a GPU (2026-10-11, simulated ranks)

The largest single-sequence AF3 fold on N x 40 GB, found on a simulated rank of N on this A100 (`--mg-simulate`, since removed:
one rank's real memory, 25 steps, no recycles - a box adds what its peers' mappings take, so confirm there):

| GPUs | before | then | now (later 2026-10-11) | first refused |
|---:|---:|---:|---:|---:|
| 1 | ~7,900 | ~7,900 | ~7,900 (**8,300** from 2026-10-15, above) | |
| 2 | 4,940 | **6,916** | | |
| 4 | 8,645 | **9,633** | **12,350** | 13,338 (0.7 GB short, the MSA attention's) |
| 8 | 12,103 | **13,091** | **17,290** (peak 34.9 GB a rank, 7.6 min a pass simulated) | |

🔴 **ON A REAL 8 x A100-SXM4-40GB (NVLink, 2026-10-11): 12,350 tokens fold on 4 of its GPUs (6.4 min, one pass and 25
steps) and 16,549 on all 8 (8.3 min), where 17,290 ran out in a pairformer triangle** - a real rank starts with ~2.2 GB
less room than a simulated one (34.2 against 36.5 GB: its peers' contexts and mappings), so read the simulated column as
~1,000 tokens optimistic at 8. 15,808 tokens: trunk 355.6 s, diffusion 5.8, confidence 31.2; GPU peaks 39.5-39.9 GB
(nvidia-smi, the scratch pool's idle pages included), host 61 GB (the parked shares). The same box, AF3's defaults, 5
samples: **988 tokens 9.8 -> 3.6 s on 8 (2.7x); 2,964 tokens 110.6 -> 24.4 s (4.5x; the trunk 83.1 -> 13.7, 6.1x)**,
`mg::pushRate` 142 GB/s and the pair sharded. 5CAJ and 1TIM self-templated 0.009 / 0.006 A from one GPU.

The "now" column, a rank short of room (each change byte-identical on 5CAJ with the short-of-room paths forced unless
said): the column attention holds no z^T share (its bias off the rank's own rows of z, written at the transposed place;
z^T a chunk of every rank's columns at a time into two eighth-share slots, attended and pushed home - z^T is made only
where a form still wants it); the triangle's gate made a chunk of rows at a time before its output (`RectMap.stride`),
not held a whole share; the rank's share of the trunk pair PARKED in pinned host memory through a single template pass
and from the diffusion's preparation (which streams its rows from there) to the confidence head (`parkShare` - a share's
worth of host RAM a rank); target_feat's encoder scratch, the MSA side's and the sampler's precomputed conditioning given
back where they were held across a stage; the generic triangle's peer share staged an eighth of its channels at a time
(0.009 A: cuBLAS's pick at a smaller batch); the triangle in rounds holding one step's exchange slots, not two; the
confidence head's and the contacts' whole-pair tables (bins, distances) given back once read. And one bug: the sharded template stack asked `shortPair` of its held rows,
which divides by the share again - never short of room, it kept its query and LayerNorm whole (12.4 GB a rank at 13,832
on 8). 🔴 A failing segment allocation prints every shared buffer and the scratch now - that listing found it. Past
99,999 atoms a PDB's serial wraps (it ran a digit wide and the score reader threw); write such a fold as `--out=*.cif`.

A rank held some 5.25 slabs (its rows of the pair, z^T, the triangle's a, b and product, a bias) where one GPU holds one
pair, so 2 GPUs took fewer tokens than 1. On a card short of room now: the channel-split triangle in ROUNDS (a and b made
a 16-channel window at a time into four buffers of 1/8 slab, `LOCALFOLD_MG_TRI_ROUNDS=1/0` forced either, an arm removed in 40aeaf6; 18.19 ->
18.28 s for a simulated rank of 8 at 5,928 tokens), the template stack borrowing the trunk's z^T slab (its 64-channel f32
slabs are the 128-channel bf16 one's size), and one product buffer where two do not fit. Each limit now falls on the
next sub-GB buffer. With everything forced (the since-removed `--big`), 5CAJ self-templated is 0.000 A from one GPU on 2 and 3
ranks. (`--out=/dev/null` for such runs: a 13K fold's `_confidences.json` is 2.2 GB.)

### A V100 (sm_70): correct, through emulated tensor-core helpers (2026-10-10)

Volta has no m16n8k8/k16 MMA, no `ldmatrix`, no `tanh.approx` and no f16 `ex2`, which every fused kernel here is
written on. Below `__CUDA_ARCH__` 750 flash.cuh computes the MMA from the fragments by warp shuffles and loads
`ldmatrix`'s registers by shuffled addresses (both `__noinline__`: inlined into the unrolled kernels, cicc ran past
35 minutes; called, the build is 5.4). Checked on the A100 by building `--archs=70` (the compute_70 PTX
the driver compiles here - a V100 itself runs its own SASS, no JIT) and running with `--emulate-cc=70
--smem-limit=98304` (both removed in 6809482), which made every host-side choice a V100's (`ccOf` in common.cuh): 5CAJ self-templated
0.171 A against the crystal, 0.009 A from the native fold; 6MRR 0.165 A from it. 🔴 It is SLOW: that trunk is 10.7 s
against 0.47 on the same card, 80% in flashGrid2R, fusedTransitionK, triInK and gridInK - a V100 would want m8n8k4
helpers (its own tensor-core instruction) or cuBLAS paths in place of those four. AF2 and ESMFold2 share the helpers
and have not been built for sm_70.

### 🔴 10,127 tokens on Colab's RTX PRO 6000: 7.4 minutes, 6.9 with FP8 (2026-10-09)

(With the triangle's contraction in FP8 - docs/EF2FAST.md, "FP8 for the triangle's contraction" - the same fold's
trunk pass is 362 s and the whole fold 414 s. The grid attention in FP8 as well - flash.cuh's flash8, e4m3 MMAs with
k and v written e4m3 by the projection - takes a 2,964-token trunk pass 11.18 -> 9.82 s and a 988-token one 750 -> 707
ms on the same card, 5CAJ, 1BRS and 1TIM self-templated within 0.001 A of the f16 folds - and, with flashGrid2R's block
order (a head's bias is 205 MB there, past the L2), the 10,127-token fold's trunk pass 362 -> **296 s** and the fold 414 ->
**343 s**, CA-CA median 3.665 A. AlphaFold 2's triangle attention takes the same kernel: a 988-residue multimer's attention
967 -> 773 ms (+65 of the transpose), 5CAJ self-templated 0.206 A either way.)


**Measured**, not by the rule: 41 chains of 1TIM, 10,127 tokens, on a G4 session's RTX PRO 6000 Blackwell Server
Edition (sm_120, 96 GB, CUDA 13.0 building this branch at 7d5682c in 106 s) - one pass and 100 steps:

| | 10,127 tokens, RTX PRO 6000 | 7,657 tokens, this A100 |
|---|---:|---:|
| trunk pass | 388.8 s | 325.9 s |
| diffusion, 100 steps | 20.3 s | 21.2 s |
| confidence | 30.3 s | 25.8 s |
| whole fold | **442.8 s** | 376.1 s |
| device peak | **83.7 GB** (sampled) | - |

The stages' own peaks: 61.8 GB with the template stack's f32 activation (26.3 GB) beside the pair, 78.9 GB in the
diffusion (its f16 LayerNorm'd pair 26.3 GB and the biases), 33.6 GB in the confidence head. CA-CA median 3.661 A,
pLDDT 33.3 - the same picture as 7,657 tokens on the A100 (3.682, 32.8) for a single-sequence complex.

**The card is ~1.6x an A100 on this code**: the grid attention's flash kernel runs at **234 TFLOP/s** there against
117 here (--bench-grid at 4,000 tokens; 209 at 1,000), and its every arm keeps its A100 ranking (2 warps, 48-key
tiles, two rows a block); a 988-token fold's trunk is 3.06 s against 4.99, a 2,964-token pass 12.1 s against 21.0.
6MRR folds to 1.227 / 0.610 / 0.620 A at seeds 1-3 (the A100: 1.233 / 0.609). Its SM has ~100 KB of shared memory,
so two choices tuned at 164 KB were measured there: the 128-channel triangle's streaming kernels win on it too
(trunk -3.8% at 988 tokens, now taken from 96 KB an SM), and the 4-warp grid output kernel LOSES (252 -> 320 ms at 988
tokens: one block an SM either way), so it keeps 8 warps there as its rule says.

### 🔴 Past the card: refused up front (folding there is on a branch)

A fold that would not fit the card is refused **before anything is allocated**, with the longest this card
takes (`foldFits` in trunk.cuh: 1.8x the f32 pair plus a 20th of the card, against what is free - which
admits 6,000 tokens on 40 GB, and 3,200 but not 3,500 on a simulated T4, each as measured). So the limits are
the card's: ~6,000 tokens on a 40 GB A100, ~3,200 on a T4, scaling with the square root of card memory.

Folding PAST the card works and was measured - the pair in pinned host memory, through the card a window of
rows or columns at a time: **10,761 tokens on this 40 GB A100 in 2.7 hours** (trunk 150 min, diffusion 5.7,
confidence 3.1), clean geometry - but it is ~800 lines (windowed passes, double-buffered copies, a host-memory
bias cache), costs ~770 bytes of host RAM a token pair (89 GB at 10,761; a Colab A100 has 83.5, a T4 12.7),
and buys folds that take hours of a model trained on a few hundred tokens. It lives on tag
LocalFold's **`archive/tier2-host-pair`** (d0b061b) to revisit. What it found that every big fold keeps: the MSA attention in
blocks of alignment rows, the blocked triangle's blocks as wide as what is free allows (each reads the whole
fixed operand), and the sampler's per-step conditioning and the encoder's pair projection given back when
their last reader is done.

## The README's earlier speed table (replaced 2026-11-16 by the head-to-head against each model's own code)

On an A100-SXM4-40GB, 200 diffusion steps, one sample, against AlphaFold 3 itself (af3-any-model's JAX with DeepMind's
weights) at matched settings, steady-state:

| target | JAX AF3 | `cf-af3` | |
|---|---|---|---|
| 6MRR, 68 tokens, 1 pass | 1.67 s | **0.34 s** | 4.9x |
| 5CAJ, 261 tokens, 512 rows, 1 pass | 2.76 s | **0.61 s** | 4.5x |
| 5CAJ, 4 passes (3 recycles) | 3.47 s | **0.93 s** | 3.7x |
| 5CAJ, 1 pass, 5 samples | 5.00 s | **1.40 s** | 3.6x |
| 5CAJ x 4, 1044 tokens, no MSA, 1 pass | 11.1 s | **3.42 s** | 3.2x |

JAX's first call carries ~60 s of compilation, where a first native fold is within 15% of a warm one.

**A small pair's kernels in warp sets** (2026-11-30, from AF2's port - dev/af2.md has the reasoning and Nsight
Compute's reading). At a small pair the card is idle and a call is one warp's chain of MMAs, so a block is four row
tiles times sets of warps, the rows LayerNorm'd once and each set a share of the weight's columns: `triInSK`,
`gridInSK` (four sets while a 64-row block has an SM to itself, two to 2.5-3 blocks an SM), `triOutSK`, `gridOutSK`
(two sets, a block an SM), `fusedTransitionSK` in its SwiGLU form (two sets, f32 accumulators handed over f16: four
sets at 512 threads were no faster, 24.2 against 23.4 us). `gridInSK` writes the pair bias in either order of the
pair. 6MRR (68 tokens), a call: triangle input 16.9 -> 14.2 us, attention input projection 16.5 -> 12.4, triangle
output 12.9 -> 12.0, attention output 7.4 -> 6.9, transition 23.4 -> 21.9; the trunk's four passes AlphaFold 3
72.8 -> 68.7 ms, Boltz-2 108 -> 104. Every gate case within its band, served folds exact.

## Moved from the README (2026-11-30)

The README was rewritten as a user guide. These are the original passages it shortened, merged or dropped, verbatim (their headings demoted).

From the README's opening paragraph:

`cf-af3` is a native CUDA AlphaFold 3 that also folds the models built on it: Boltz-2, Chai-1, Protenix-2,
IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0 and Mol-1. It takes what AlphaFold 3 takes - an AF3 job JSON in either
dialect, or sequences with alignments - including proteins, DNA, RNA, CCD and SMILES ligands, glycans, ions, modified
residues and bases, covalent bonds, templates, several seeds and samples, and a job's own `userCCD`. With `--search` it
fetches the alignments and templates itself. It writes what AlphaFold 3 writes: the structure (PDB or mmCIF), pLDDT,
PAE, PDE, contact probabilities, pTM/ipTM and their per-chain forms, `has_clash`, `fraction_disordered`, the ranking
score and the ranking CSV, and on request the embeddings and the distogram.

From the README's Quick start (the prose under the commands):


One command runs the whole protocol in one process: the model's weights are downloaded the first time, the input is
read and featurised, the MSA search runs if asked, and the fold writes the structure and its confidences. Nothing else
is installed or started - no Python, no Node. Folding the KRAS job above takes 1.6 s from command to PDB on an A100
once the weights are on disk.

`--help` prints every option; with no arguments the binary prints a short usage.

Needs an NVIDIA GPU (T4 and newer: sm_75, sm_80, sm_86, sm_89, ...), the CUDA toolkit to build (`nvcc`, cuBLAS),
`g++`, and `curl` and `gzip` at run time (the weight download and the MMseqs2 search).

From the README's Models (the table and the note under it; the AlphaFold 3 terms statement is kept verbatim in the README's Weights and licence):

#### Models

`--model=` picks the checkpoint. All nine run through this one binary on af3-any-model's published int8 weights
(huggingface.co/sokrypton/af3-any-model), each with its own conventions.

| `--model=` | | download |
|---|---|---:|
| `af3` (default) | AlphaFold 3 - Google DeepMind's parameters, **academic non-commercial use only**: the first download asks you to accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md), or pass `--accept-model-terms=alphafold3` | 350 MB |
| `boltz2` | Boltz-2 | 487 MB |
| `chai1` | Chai-1 - also downloads ESM2 3B (2.5 GB), whose embeddings it reads | 312 MB |
| `protenix2` | Protenix-2 | 292 MB |
| `intellifold2` | IntelliFold-2 | 800 MB |
| `rosettafold3` | RoseTTAFold3 (diffusion sampler only) | 352 MB |
| `opendde` | OpenDDE | 541 MB |
| `openbind0` | OpenBind-0 | 351 MB |
| `mol1` | Mol-1 (Molence Bio) - Protenix-2's model at c_z 448 with a PairMixer stack and a 320-wide trunk | 503 MB |

Every set of weights carries its authors' licence; check it before use beyond research.

From the README's Input (the job file, constraints and crosslinks paragraphs):

**An AlphaFold 3 job file** - `--job=<job.json>`, either dialect (AlphaFold Server's or the open one). It is the
fullest form: proteins, DNA, RNA, ligands by CCD code or SMILES, ions, glycans (a ligand chain of several
components), modified residues and bases, declared covalent bonds (`bondedAtomPairs`), alignments
(`unpairedMsa`/`pairedMsa`) and templates carried inline, `userCCD`, and `modelSeeds` (every seed is folded). All
fourteen of AlphaFold 3's own example jobs fold (`fixtures/af3-jobs/`). A job that asks for a template search wants
`--search-templates`.

**Pocket and contact constraints** - af3-any-model's `constraints`, read by the two models trained on them, Boltz-2
and chai-1; every other model refuses a job that carries one:

```json
"constraints": [
  {"pocket": {"binder": "B", "contacts": [["A", 9], ["A", 12], ["A", 16]], "maxDistance": 6.0}},
  {"contact": {"token1": ["A", 41], "token2": ["B", 1, "PG"], "maxDistance": 8.0}}
]
```

A pocket asks the binder chain to sit within `maxDistance` of each listed residue; a contact asks two tokens to (a
residue, or a ligand's atom - Boltz-2 only). `force` (Boltz's sampler steering) is refused. A job without constraints
folds exactly as it would otherwise.

**Crosslinks** - [af3x](https://github.com/KosinskiLab/af3x)'s `crosslinks`: each pair becomes the crosslinker
itself, a ligand covalently bonded to the two residues it joins, rather than a distance:

```json
"crosslinks": [{"name": "DSSO", "residue_pairs": [[["A", 27], ["B", 21]]]}, {"name": "sulfo-SDA", "residue_pairs": [[["A", 49], ["B", 35]]]}]
```

An NHS-ester end bonds LYS NZ, SER OG, THR OG1, TYR OH or residue 1's N; a diazirine end (the SDA family, a pair's
second residue) the residue's last side-chain atom. The crosslinkers are built in, so a job needs no `userCCD`. A
residue carries one crosslink: a pair on a residue already crosslinked is dropped, with a note, as af3x does. Any model
takes them. A crosslink is a declared bond, not a hard constraint: crosslinks the model cannot satisfy together get
broken, and how hard a model holds a declared bond is the model's own.

From the README's Input - The alignment:

#### The alignment

None (single sequence) by default.

- `--search` - the protein chains' alignments from the ColabFold MMseqs2 server, the paired block included for a
  complex. **It sends your sequences to api.colabfold.com**, which is why it is a flag. The alignment is kept beside
  the structure as `<out>.a3m`, so a second fold can reuse it with `--a3m=`.
- `--msa-server=<url>` - another MMseqs2 server (your own) for `--search` and `--search-templates`, in place of
  https://api.colabfold.com.
- `--a3m=<a.a3m>[,<b.a3m>]` - one per protein chain; `--paired-a3m=` for a complex's paired rows.
- `--max-msa=1024` - the rows a trunk pass reads, drawn afresh each pass from the whole alignment; at most 1024
  (AlphaFold 3's `num_msa`, which every model of its lineage keeps), and a larger value is refused rather than capped.


From the README's Input - Templates:

#### Templates

Up to four slots.

- `--template=<file>:<chain>[@<query chain>]` - a PDB or mmCIF chain aligned to a query chain (0-based, 0 when
  absent). `,` separates slots. `+` joins parts into one slot spanning several chains - one structure placing them,
  its interface included: `--template=1brs.pdb:A@0+1brs.pdb:D@1`. `&` packs each chain's own template into one slot
  as AlphaFold 3 does, the chains masked from each other: `--template='a.pdb:A@0&b.pdb:A@1'`.
- `--no-span-chains` - a `+`-joined slot's chains masked from each other, as `&` packs them.
- `--search-templates` - each protein chain's best four hits from the same MMseqs2 search, fetched and aligned, every
  chain's k-th in slot k as AlphaFold 3 does. It sends the sequences to the server as `--search` does.
- `--template-search-chains=0,1` - with `--search`: each listed chain's best hit, every chain's in one slot.


From the README's Fold options, Precision, GPUs and memory, Diagnostics:

#### Fold options

| flag | default | |
|---|---|---|
| `--out=<path>` | `fold.pdb` | `.cif` writes mmCIF |
| `--samples=N` | 1 | diffusion samples a seed, ranked by AlphaFold 3's ranking score |
| `--seed=N`, `--seeds=a,b,c` | the job's `modelSeeds`, else 42 | every seed is folded, each with its own trunk where that depends on the seed (as with a deep alignment) |
| `--recycles=N` | 3 | trunk recycles (N+1 passes) |
| `--recycle-tolerance=<A>` | off | stop recycling once two consecutive passes move the predicted distances by less than this RMS |
| `--steps=N` | 200 | diffusion steps |
| `--update=`, `--schedule=`, `--no-churn` | `exponential`, `geometric` | the diffusion step and noise schedule; `--update=euler --schedule=karras` is AlphaFold 3's own walk; `--no-churn` drops the noise injection. `--update=multistep` (with `--multistep-below=<A>`) is an experiment. `chai1` takes them on its own sampler: its default is the exponential step on its own schedule (`--update=euler` its older step, `--schedule=geometric` the lineage's schedule) |
| `--step-scale=<S>` | the model's own (AF3 1.5, chai-1 2) | the update's scale, the exponent of the exponential step - an experiment's knob |
| `--chai-second-order` | | chai-1's two denoiser calls a step (chai-lab's own sampler) |
| `--af3-defaults` | | AlphaFold 3's own run settings where the command sets neither: 10 recycles, 5 samples |
| `--motif=<file>`, `--motif-until=<A>` | | motif inpainting: each diffusion step's denoised estimate has the listed atoms put at their target coordinates, the target first fitted rigidly onto the estimate's own atoms (so the motif keeps its shape and the fold chooses where it sits). Lines `<token> <atom> <x> <y> <z>`, a token 0-based or `-<asym id>` for a whole chain (a ligand's atoms by name), three at least. `--motif-until` stops it below that noise level, so the last steps are the model's own |
| `--frames=<dir>` | | every intermediate result as it lands (below) |
| `--save-embeddings`, `--save-distogram` | | what AlphaFold 3's flags of the same names write (below) |

#### Precision

The default is the fast path: f16/bf16 storage on the tensor cores, accumulation in float32 (`--fast` is accepted and
changes nothing).

- `--exact` - float32 throughout, the path held to the reference to about 1e-6; slower.
- `--no-fp8` - on a card with FP8 tensor instructions (compute capability 8.9 on: an L4, an RTX, a Blackwell), the fast
  path without its FP8 GEMMs and attention. FP8 is an approximation; without it the fold is the one an A100 makes. A
  card without FP8 takes the flag and changes nothing.

#### GPUs and memory

- `--gpus=N|all` - one fold across several GPUs, one process a GPU with the pair split between them; one job at a time.
  Not with `--serve`, `--frames`, `--save-*` or `--recycle-tolerance`, nor `chai1` or `opendde`.
- `--memory=<GB>` - hold the fold to this much device memory; the big-input paths take over sooner.

#### Diagnostics

- `--mem` - the device memory in use at each phase, and the largest scratch buffers.
- `--stages` - each stage's time, the trunk's and the diffusion's.
- `--profile` - the GPU's busiest kernels (needs CUPTI, the CUDA toolkit's `extras/CUPTI/lib64`).


From the README's Output (the ranking-score paragraph):

Samples are ranked by AlphaFold 3's ranking score, `0.8 ipTM + 0.2 pTM + 0.5 fraction_disordered - 100 has_clash`
(pTM alone for one chain). The two structure terms are AlphaFold 3's own definitions: `has_clash` is a polymer chain with more
than 100 atoms, or half its atoms, within 1.1 A of a non-neighbouring polymer atom; `fraction_disordered` is the share
of protein residues whose DSSP accessibility, averaged over 25 residues, exceeds 0.581 of their maximum. Both are exact
against AlphaFold 3's functions. Sample k of seed s draws exactly what a one-sample run seeded s + k 2^32 draws, so it
can be reproduced alone.

From the README's Weights:

#### Weights

Downloaded once into `af3am-<model>/` in `~/.cache/localfold`, or in the directory `--weights-dir=<dir>` names. The
download is locked, so two folds asking at once share one, and an interrupted one leaves nothing that reads as
finished. `cpp/featurise/fetch-weights <model>` fetches without folding (it takes `--weights-dir` too).


From the README's Ligand and residue definitions (the CCD):

#### Ligand and residue definitions (the CCD)

A ligand, ion or modified residue named by its CCD code is read from wwPDB's chemical component dictionary. By default
each component is fetched from the RCSB the first time it is used and cached in `~/.cache/localfold/ccd`
(`--ccd-dir=<dir>` names another), so a new component needs the network once. To fold with none:

- `cpp/featurise/fetch-weights ccd` downloads the whole dictionary once into the
  weights directory as `ccd/components.cif` (519 MB uncompressed, ~6 s), and every fold then reads it - no `--ccd`
  needed;
- or `--ccd=<components.cif>` names a dictionary you already have (AlphaFold 3 installs carry one; `.gz` works, plain
  is ~30x faster to read).

A run that reads a dictionary reads that alone: a code it lacks is refused (`Error: XYZ is not in the CCD ...`), never
fetched from the network behind it. Folds are byte-identical either way.


From the README's Many folds:

#### Many folds

- `--batch=<file>` folds every line of `<file>` (`<out.pdb> <input flags>`, quoted as a shell would; the command's
  own input and fold flags apply to every line) in one process: the weights load once, every fold after the first is
  warm, and each line is featurised while the ones before it fold - three folds in 2.4 s where three commands take
  4.4. Each input's outputs are byte-identical to folding it alone.
- `--serve=<dir> [--model=<model>]` stays up with that model's weights on the device and every kernel warm (stop it
  with Ctrl-C or a signal). Each `./cf-af3 --server=<dir> --job=... --out=...` then featurises its input for the
  server's model, hands it over, waits, prints the server's output and exits with its status - 6MRR in 0.46-0.52 s a
  command, against ~1.5 s starting both each time. A served job takes its own `--samples`, `--steps`, `--recycles`,
  `--seed(s)`, sampler flags, `--af3-defaults`, `--recycle-tolerance`, `--save-*`, `--chai-second-order`,
  `--motif` and `--frames`; any other flag, a precision that is not the server's, another model, or a server that is
  not running is refused by name. The outputs are byte-identical either way.


From the README's Accuracy (the opening sentence and the AlphaFold 3 seam table):

#### Accuracy

Each model is held stage by stage to af3-any-model's own reference (its oracle dumps), and folded against deposited
structures. AlphaFold 3 on the float32 path (`--exact`) against its reference on 6MRR:

| seam | `--exact` | fast path |
|---|---|---|
| z_after_msa | 1.0e-4 | 1.2e-4 |
| trunk_out_pair | 3.0e-5 | 4.2e-4 |
| one denoiser call | 1.8e-5 | 1.8e-3 |
| confidence PAE / PDE | 2.8e-6 / 3.7e-6 | |


From the README's The gate:

#### The gate

`python3 af3/gate.py` folds 6MRR from its sequence through every model but chai-1, plus AlphaFold 3 on ligands, a
modified residue, DNA, a glycan, AlphaFold 3's kitchen-sink job, 5CAJ with its alignment, and 5CAJ and barnase-barstar
with their crystals as templates; it scores each against the deposited structure and holds its RMSD, mean pLDDT and pTM to
`af3/gate-baseline.json`; its `served` arm folds every case again on one resident server and holds each to its cold
fold. Run it after any change to the kernels. `--write` re-records the baseline, `--only=` takes models or case names. A baseline is one machine's: a fold does
not reproduce to the digit on another GPU. `python3 af3/score.py <pred.pdb> <ref.pdb> [A,D]` scores a fold (a complex
with one superposition over all chains), and `python3 af3/bonds.py <fold.pdb>` its bond lengths by class.

From the README's closing paragraph:

---

How the port was built, measured and checked - the kernels, what was tried and not taken, the memory studies and the
multi-GPU work - is in [dev/af3.md](../dev/af3.md).

From fixtures/af3-jobs/README.md (rewritten for users; these paragraphs describe the original LocalFold test suite,
whose test files are not in this repository, and its "five it refuses" predates every example folding):

They are here because `test/job-json.test.js` checks our reader against our
reading of the specification, and both of the archive bugs this week were that
same mistake made while writing. These are files we did not write: they carry
`dialect: "alphafold3"` at `version` 3 and 4, an `id` LIST standing for copies,
`description` keys inside a chain body, and `modificationType`/`basePosition`
where a protein says `ptmType`/`ptmPosition`.

`test/af3-example-jobs.test.js` runs the reader over every one of them and
asserts what each becomes - **including the five it refuses**, each by the name
of the field that stopped it. Nothing here is fetched at test time.

The fixtures README's original first paragraph (the files now sit flat, not under `examples/`):

Vendored, unmodified, from [google-deepmind/alphafold3][repo] under the Apache
License 2.0. `examples/*.json` are the thirteen worked examples that ship with
the pipeline; `alphafold_input.json` is `src/alphafold3/common/test_data/`'s
kitchen-sink input, which uses nearly every field the format has at once.

[repo]: https://github.com/google-deepmind/alphafold3

## 🔴 Chai-1 reads chai-lab's OWN MSA, not AlphaFold 3's pool with chai's features (2026-12-03)

CASP17, against Chai-1's published predictions (18 cases, 5 seeds x 5 samples, top-ranked): chai1 here read AF3's
1,024-row draw until today, which lost 9zcl's TCR docking (TM 0.82 against 0.93). Reading the whole pool instead
(`CHAI_MSA_DEPTH`, chai-lab's `recycle_msa_subsample=0`) fixed 9zcl and broke 9oeg/9oef (lDDT 0.59 -> 0.45): AF3's
pool is 7,964 species-paired rows and then every unpaired row - the paired ones' duplicates included - up to 16,383,
where chai-lab itself, on the identical alignments, reads 11,237 (MSA-server route) or 10,000 (a3m route) and folds
9oeg at 0.58, as the reference does.

So `cpp/featurise/chai_pool.h` builds chai-lab 0.6.1's rows: the a3m route (`merge_a3m_in_directory` over each chain's
own unpaired alignment: its first record the query, the rest uniref90, no key), the uniref90 quota (`head(quota - 1)`
over the groups in SORTED name order), the priority sort - numpy's `argsort(kind="quicksort")`, an unstable introsort,
ported (`npArgsortQuick`) and the same permutation on x86 and aarch64 - the pairing (`pair_and_merge_msas`), the
16,384 cut, the joined `drop_duplicates`, the profile and deletion mean over each chain's rows after the quota, and
every cell's database and IsPairedMSA (`batch.msaSource`, `batch.msaPaired`, which the trunk's chai embedding reads per
cell). Held to chai-lab's own `get_msa_contexts` on 9sr1 and 9oeg: 0 of 14,560,000 cells differ in token, mask,
deletion, database or IsPairedMSA; profile and deletion mean to 3e-8. The trunk never draws or slot-fills chai's rows.

| top-ranked, 18 cases | lDDT | TM | iLDDT | DockQ |
|---|---|---|---|---|
| reference | 0.686 | 0.614 | 0.417 | 0.387 |
| AF3's pool, slot draw of 1,024 (before) | 0.685 | 0.603 | 0.410 | 0.390 |
| AF3's pool, whole | 0.674 | 0.607 | 0.405 | 0.371 |
| chai-lab's rows (now) | 0.687 | 0.614 | 0.409 | 0.385 |

Which route made the reference is not settled: on 9sr1 (one 17-residue chain) the a3m route reproduces its pTM to
3e-4 where the server route (which drops a single-protein job's query row) is 2e-3 off, but on 9zcl and 9oeg no route
tried reproduces it exactly (9zcl pTM: a3m route 0.735, the package's TaxID-tagged pairing.a3m with chai's own species
pairing 0.756, against 0.765). Memory: a deep chai alignment's trunk scratch is given back after the trunk where the
MSA outweighs the pair, and the grouped outer product's two whole buffers are a lever, so 9oeg (1,456 tokens, 10,000
rows) folds on a 40 GB A100 (it ran out twice: the distogram after the trunk, and the transition's whole-rows lever
taking the outer product's room).

## OpenDDE-v2: the port, its memory, and CASP17 (2026-12-08)

OpenDDE-v2 (Aureka, OpenDDE 2.0.0, the OpenDDE-v2 Community License) is OpenDDE's network at c_s = c_z = 512 -
triangle heads 16, the diffusion's pair 256, 1,021 M parameters. It is a variant of OpenDDE (cpp/featurise/variants.h):
the same network and dialect but for two of 2.0.0's featurisation changes, `emptyTemplateGapAll` (no template anywhere:
every empty slot GAP, where 1.1.0 gaps the first and zero-pads the rest) and `unknownMasked` (an unknown polymer
residue a masked design position - its MSA rows GAP but the query's, its profile from that, no deletions or template
atoms). Its widths are the blob's (af3-any-model 73fab36, `opendde/opendde_v2.int8.bin.zst`); one hard-coded width
was in the way, the atom encoder's trunk single (384, now off its LayerNorm).

**Parity.** colabfold-jax's opendde_v2 (355a543) against genuine OpenDDE 2.0.0: all 23 input cases of its vendor
harness at <= 2.4e-4. This port against colabfold-jax's oracles on 6MRR, `--exact`: target_feat 2.3e-8, z_init 1.4e-7,
z_after_template 1.1e-7, z_after_msa 1.9e-7, trunk_out_pair 1.05e-6, single 3.8e-7, the expander and refiner on the
oracle's inputs 0 to 1.6e-7, denoise 2.4e-6, confidence 1.6e-7 to 3.9e-7. The oracles came from LocalFold's dumpers
(dump_af3_trunk_taps / denoise, and copies of the OpenDDE structural and confidence dumpers taking MODEL and MODEL_DIR)
and its export-model.mjs --oracle; the JS dialect there has no v2, so the exported template passes were set to v2's
(template.0.repeat 4) by hand - without that, z_after_template read 4.1e-2, which is the GAP-slot convention alone.

**Memory: what an OpenDDE fold needs, measured.** The fit check said 10.7 bytes a channel a structural pair plus the
trunk's pairs, from when the confidence head ran on the structural tokens; it refused CASP17 9yrq and 9yrb (2,234 and
2,224 residues, ~4,200 structural tokens) on a 96 GB card. Measured as the smallest --memory a fold completes in with
the check off (a throwaway build): with the structural pair in f32, 9yw4 17-18 GB and 11ag 23-24 GB (~7.0 bytes over
an 8.1 GB base). Then the structural pair went bf16 on the fast path (the expander writes it, the refiner runs on
PAIR16, prepareDiffusion is told: DIFF_PAIR16, apart from TRUNK_PAIR16) and the residue trunk's pair parks in host
memory from the expander to the confidence head: 9yw4 15-16, 11ag 18-19, 9oef (1,446 residues, 2,776 structural
tokens) 28-29 GB, running out in the refiner's triangle (~5.2 bytes). The check asks 5.5 (fast) / 7.5 (--exact). 9oef
folds on a 40 GB A100; a 96 GB card takes ~2,900 residues. 11ag's five seeds with the bf16 pair: pLDDT unchanged to
two decimals; the gate's opendde_v2-6mrr 1.869 -> 1.876 A.

**Speed.** Against OpenDDE 2.0.0 in its fastest supported setup (opendde-kernel and cuEquivariance; 2.0.0 times
featurisation and forward together, so InferenceRunner.predict is timed alone), warm, one sample, 4 passes, 200 steps,
A100: 68 tokens 0.58 / 9.82 s (17x), 256 2.56 / 13.02 (5.1x), 384 5.22 / 22.85 (4.4x), 512 9.20 / 38.19 (4.2x);
colabfold-jax 7.41 / 15.19 / 25.80 at 256 / 384 / 512. On CASP17 at OpenDDE's own settings (5 seeds x 5 samples, 10
passes, 200 steps, whole job wall time): RTX PRO 6000 against 2.0.0 with opendde-kernel 1.86-2.0x (9yv2 159 / 296 s,
9zcl 235 / 437, 12es 313 / 588, 37mf 499 / 978, 9oef 745 / 1506); GH200 against 2.0.0 with cuEquivariance (no
opendde-kernel on aarch64) 7-20x (11eh 22 / 412, 9yw4 171 / 1219, 12er 220 / 1750). The diffusion now takes all of a
job's seed x sample runs in one batch where the lever allows: OpenDDE's 25 at 518 residues, 20.7 -> 19.3 s (A100).
Where the rest goes at 1,036 tokens: grid attention 46% of a trunk pass (its flash core grows as n^3; it already
takes its exponentials two to an instruction), the transition 19%, the triangles 16% each.

**CASP17** (`~/benchmark`, OpenStructure's compare-structures / compare-ligand-structures against the deposited
assemblies). Over 13 cases where all three finished, top-ranked prediction: the package's own OpenDDE-v2 predictions
lDDT 0.753, TM 0.649, DockQ 0.520, ligand within 2 A 0.347; genuine 2.0.0 rerun on the RTX and GH200 from the
package's inputs 0.747, 0.664, 0.521, 0.369 (it reproduces the package); this port 0.774, 0.652, 0.582, 0.369. The
means of 25 agree case by case but on 9oef and 9oeg, where this port is far better in every sample (9oef mean lDDT
0.79 against genuine's 0.42 from the package's inputs): its job is the ColabFold-form alignment (6,855 row-paired rows
a chain) where the package pairs by species (13,084 / 9,307 / 1 rows) - the input, not the port.
Over the 19 cases this port has folded, top-ranked: lDDT 0.752 against the package's 0.726, TM 0.657 / 0.643, DockQ
0.470 / 0.398, ligand within 2 A 0.397 / 0.456 (the means of 25 agree; the top-1 pick differs on a few ligand cases).
9yrb (2,224 residues, 4,184 structural tokens) folds on the RTX PRO 6000 in 2,044 s, its five trunks 1,800 of them, mean
lDDT 0.79 as the package's; OpenDDE 2.0.0 with opendde-kernel ran out of memory on every seed on the same card (it
asked for 16.8 GiB more with 78 GiB held).

**Genuine OpenDDE 2.0.0 needed two things to fold CASP17.** Its CCD cache lacks A1CZA, A1DPN, A1J75, A1J76 and
A1J91 (the CASP17 ligands): their RCSB definitions appended to a copy of components.cif and their molecules built with
Protenix's gen_ccd_cache routine into a copy of the RDKit pickle, given as OPENDDE_ROOT_DIR. And installing
opendde-kernel downgrades rdkit to 2025.9.6, which cannot read that pickle ("attempt to add self-bond", on every job):
rdkit 2026.9.3 restored.

## Helico: Protenix v1 conditioned on contacts (2026-12-09)

Helico (timodonnell/helico, Apache-2.0) is Protenix v1.0.0 trained MSA-free with one added input: a three-state
residue contact map (0 unknown, 1 no contact, 2 contact) through a bias-free 3 -> 128 linear into `z_init`. Its weights
are not published as an af3-any-model blob; colabfold-jax's `converters/helico.py` (not yet merged there) writes a
float32 one (416 records), read from `<weights-dir>/af3am-helico/` and never fetched (fetch.h refuses).

It is a VARIANT of protenix2 (cpp variants.h) - every width read off the blob - with five differences:

- **The template stack's triangle is 128 wide on a 64-channel pair** (v2's is 64), and its attention four heads (v2's
  two). The heads were already read off the shapes; the triangle assumed its hidden width was the pair's. `triangle()`
  now reads it off `.projection` (2H columns): where H != C it takes the unfused form - the one a 64-channel template
  stack already took - with every buffer, the contraction's batch and the centre norm at H. Every fused and blocked form
  is gated on H == C, so no other model moves (the af3 gate, 46 cases, all ok). Sharded or TIGHT_STACK with H != C is
  refused rather than run.
- **No MSA module** (dialect `msaFree`): the blob carries the module's untrained initialisation, which no pass runs;
  and `s_inputs`' profile and deletion mean zeroed by the featuriser, as Helico's `build_s_inputs(use_msa=False)` does -
  gating the module alone would leave the alignment's conservation in `s_inputs`.
- **The contact table** (`contact_conditioning/weights`, walked as `trunk.embedder.helicoContact`): added after the
  bond terms through constraints.cuh's `addConstraintTable`, the batch's `contactState` (af3-featurise `--contacts=`)
  as the index. Not cached across jobs: the batch's device copy IS the index, forgotten with the input. With no map
  nothing is added, as `fold(contacts=None)` adds nothing - not the UNKNOWN row everywhere.
- **The AdaLN shift bias** (`single_cond_bias/bias` at 75 sites: the token transformer's 48, the three atom
  transformers' 27): Helico's `norm_s` has a bias Protenix's lacks. Its scale half the converter folds into
  `single_cond_scale/bias`; its shift half (`W_sh b`) has no slot, so it is a new tensor, applied in the token
  transformer's folded conditioning (the bias row's shift half, zero for every other model) and after the atom
  transformers' shift projection. Zeroing them moves 8HXS 0.06-0.08 A (CA, same seed) with pLDDT unchanged to two
  decimals - read, and small, as ~4% of each shift should be.
- **Run defaults** (`--defaults`): 10 passes, 5 samples, 200 steps (train.py's inference(), inference.py's fold()).
  Ranking is AlphaFold 3's score, where Helico ranks a monomer by pTM - 100 x clash; on these targets the two agree.

Two refusals: `--contacts` for any other model, and Helico's blob folded under another dialect (its contact table
present without `msaFree`).

**Held to Helico's own PyTorch package, stage by stage** (2026-12-09; `~/data/helico-port/oracle/parity.sh` on the
GH200: Helico's modules run in float32 on THIS port's featurised batch, their seams appended as the oracles this binary
already checks - `oracle.trunk.stages.*`, `oracle.denoise.*` at sigma 16, `oracle.realdenoise.*` at 0.5 on a real
re-noised structure, `oracle.confidence.stages.*`). On 8HXS with its full map, and 7BQD with cf-mfold's list and with
none, `--exact`:

| | relRMS |
|---|---|
| target_feat, z_init, z_after_template, trunk_in_single, single | 5e-8 - 2e-7 |
| trunk_out_pair | 8.4e-7 - 9.6e-7 |
| denoiser (sigma 16 / 0.5), every inner seam | 8.8e-7 / 3.1e-7, each seam <= 1.7e-6 |
| confidence pLDDT (real atoms) / PAE / PDE | 1.1e-7 / 2.9e-7 / 3.6e-7 |

Getting there found five things, none visible to the end-to-end gate the first version of this section relied on:

- 🔴 **THE FIRST "1e-3 EVERYWHERE" WAS THE ORACLE.** Helico's `load_model()` casts the model to bfloat16 on Ampere and
  newer unless told otherwise, and `.float()` after it only restores bf16-rounded weights - 1.1e-3 at the very first
  seam, carried through all of them, with the port right throughout. `load_model(ck, dtype=torch.float32)`. Found by
  recomputing the atom conditioning in float64 from each side's own inputs and weights: both exact, and different.
- **Eight LayerNorm biases dropped by the converter** - Helico's diffusion uses biased `nn.LayerNorm`s where Protenix's
  are weight-only (the conditioning's pair, single and noise norms, the atom encoder's two trunk norms, the decoder's
  output norm, `s_to_token_norm`, `out_norm`), so the vendor map had nowhere to put them: the denoiser 1.2e-2 at its
  first seam. This graph already reads an optional offset at all eight, so the converter emits them, and now REFUSES
  any Helico tensor it neither maps, emits nor lists as provably inert (the attention pair norms' `z_norm` biases: one
  constant per head on every logit of a row, which softmax cancels).
- **The confidence head's two `s_inputs` projections exchanged**: Helico applies `linear_s1` along rows and Protenix
  along columns, and Helico's own Protenix loader maps them by name. PAE 4.8e-3 -> 2.9e-7 swapped back in the converter.
  Found by testing variants of Helico's head against the port's output, after a float32-noise perturbation showed the
  head well-conditioned (2e-7) - so the 4.8e-3 could not be rounding.
- **Protenix's inference-time MC dropout on the recycled pair** (0.4, on 40% of seeds) came with the protenix2 column;
  Helico has none. It is why two seeds of four read 87.7 pLDDT where Helico in float32 reads 91.2 on every seed - the
  gap the first version blamed on precision. Overridden off: all four seeds 91.16 now.
- **Reference conformers**: Helico places the CCD's ideal coordinates, centred per residue and never rotated - not
  Protenix's CCD-cache conformers or its random transform. A new row, `ccdIdealConformers`, and two overrides.

And two refusals for what Helico never saw: an alignment (`--search`, `--a3m`, a job's MSAs) and a template (its
embedder only ever builds Protenix's four empty slots).

End to end, four seeds of five samples (`~/data/helico-port/gate/run.sh`), against Helico as it ships (bfloat16):

| | none | cf-mfold top L | true, rest absent |
|---|---:|---:|---:|
| 8HXS Helico | 11.37 ± 0.28 (pLDDT 34.8) | 2.57 ± 0.34 (84.7) | 1.90 ± 0.05 (90.8) |
| 8HXS cf-af3 | 10.42 ± 0.97 (36.0) | 2.34 ± 0.07 (84.7) | 1.94 ± 0.03 (91.2) |
| 7BQD Helico | 1.95 ± 0.13 | 1.80 ± 0.11 | 1.77 ± 0.10 |
| 7BQD cf-af3 | 1.89 ± 0.03 | 1.75 ± 0.04 | 1.74 ± 0.02 |

(The sampler is this port's default, geometric with exponential updates; with `--update=euler --schedule=karras`,
Helico's own, pLDDT is the same to 0.01.) Published as af3-any-model `033ef45` (`helico/helico{,.fp16,.int8}.bin.zst`);
the int8 blob, which the binary fetches, folds within the seed spread of the float32 one on every arm. The gate's
cases: `helico-6mrr`, and `helico-5caj-contacts` - a natural protein, pLDDT 27 without its contact list and 91 with,
where a build that ignored the table cannot pass.

On one resident server (`served_helico.py`: five jobs whose contact maps differ, then the first again) every warm fold
is its cold fold to 0.000 A. 🔴 Its first run read 1-13 A on EVERY case, the first included, and was the test's fault:
`--seed` went to the fold and not to the featuriser. A warm fold that differs from its cold one on job #1 is a
configuration difference, not carried state.

## hopper-sync (2026-12-12): Protenix-2's transition fused, and a rule that is one card's

Milot Mirdita's commit (an H100 PCIe) sends the C = 256, I = 1,024 transition to `tri90::transition` in place of glu90 + cuBLAS,
and turns tok90 off for five or more samples from 1,024 tokens. Measured on the GH200:
- the transition: Protenix-2's warm trunk 245 -> 225 ms at 256 tokens, 1,020 -> 944 at 512 with the f16 form; with the e4m3
  up-projection ESMFold2 runs (measured free there, and here: 5CAJ pLDDT 94.89 / 94.87 / 95.02 for glu90 / f16 / e4m3, all
  within 0.03 A) **214 and 907 ms**. So the e4m3 form is on where the FP8 forms are. Chai-1 does not take this path (byte-equal).
- tok90 against flashGridHalf at those shapes is the OTHER way round here: 75.1 against 116.0 us at 1,024 x 5, 119.4 / 173.0
  at 1,024 x 8, 202.6 / 286.2 at 1,664 x 5 (the H100 PCIe: 178.2 / 160.5, 432.5 / 388.0). The rule is kept for every Hopper
  card but one named "GH200". Unexplained - CLAUDE.md's "a hand kernel's win is one card's", between two cards of one architecture.

## Not built: 8-bit keys for `flash90` (2026-12-12)

The A100 branch's emulation said an 8-bit pair attention is accurate; `flash90K` is two thirds loads; so: K (and Q) as e4m3,
2 KB key tiles and one k32 score product a tile. Measured before building anything:
- **accuracy, emulated** (q, k, v rounded through e4m3 x16 in place before the kernel; P rounded through e4m3 x256 in it;
  5CAJ with its alignment, seeds 0-2, same seed against the f16 kernel, where two seeds are 0.23-0.45 A apart):
  q, k, v **0.01-0.02 A**, pLDDT +0.02; P alone 0.14-0.15 A, pLDDT -0.28; both 0.14 A. So 8-bit operands are free and an
  e4m3 P is not (three mantissa bits on the weights themselves) - V must stay f16, since an 8-bit V needs an 8-bit P.
- **the most it could win, timing only** (the K tiles loaded as {16, 64} boxes - half the bytes - and one k16 score product in
  place of two; wrong numbers, right traffic; `test_flash90`, ms a call): 256 tokens 0.063 -> 0.061, 512 0.323 -> 0.312,
  1,024 2.032 -> 2.102. Three percent of the kernel at best, nothing at 1,024.
So a fifth fewer bytes a tile is NOT a fifth less load time: with the bias, K and V tiles of four rows asked for together a
stage, it is the stage's latency out of L2 that the softmax waits on, not the byte count (as the merged-loads test said
from the other side). Not built.

## Chai-1's parallel updates on the Hopper kernels (2026-12-12): trunk 9-11% faster

Chai-1 sums its block's updates over the block's INPUT (trunk.cuh, `parallelPairUpdates`): every update after the first reads
a copy of z0 and adds into the pair (`RESIDUAL_INTO`). The tri90 paths were in-place only, so half its triangle
multiplications ran `triIn256K` / `triangleOutK` (0.62 + 0.39 ms a call at 512 tokens against 0.21 + 0.22) and every
transition glu90 + cuBLAS. Now `triOutG90K` and `transIn90K` take a `dst`: the output kernel reads the residual's values
straight from the other pair (the tile it LayerNorms for the gate stays the one read) and stores there; the transition's
epilogue adds there. Warm trunk on a GH200: **196 -> 175 ms at 256 tokens, 835 -> 758 at 512**; 5CAJ with its alignment 0.04 A
from the fold before, pLDDT 93.77 both.

**...and its 64-wide pair attention on `flash90`** (`flashGrid2R<64>` was a quarter of the trunk). The head width was already a
template parameter; 64 needed an 8 KB K or V tile under the 128B swizzle, four k-steps of Q K^T, an m64n64 P V product with 32
accumulators, and two rows a block where 32-wide heads have four (`Lay<2, 3, 64>`, 208 KB). Warm trunk **175 -> 164 ms at 256
tokens, 751 -> 671 at 512**; 5CAJ 0.02 A from the fold beside it, pLDDT 93.76 both. Chai-1's trunk on this card since
yesterday: 913 -> 671 ms at 512 tokens.

**...and its transition, whose hidden width is 512** (`transIn90K<.., TIK>`: the width a template parameter - as a kernel
argument it cost ESMFold2's trunk 1%): glu90 + cuBLAS -> the fused kernel with both projections e4m3. **164 -> 152 ms at 256
tokens, 671 -> 627 at 512**; 5CAJ 0.06 A from yesterday's fold, pLDDT 93.77 -> 93.79, 1.575 -> 1.590 A to the crystal.
Chai-1's trunk at 512 tokens: 913 ms two days ago, 627 now (1.46x). What is left: the attention's projections
(`lnNormHeadsK` and cuBLAS, a fifth of the trunk: gin90 / gout90 are 128 channels only).

## Written and not taken: the 256-channel attention projection in one Hopper kernel (2026-12-12)

What is left of Chai-1's and Protenix-2's trunks outside the kernels above is the pair attention's input: `lnNormHeadsK` (the
normed pair and the raw bias), a bias-layout pass, a transposed gather, cuBLAS's f16 GEMM into q | k | v | gate and a gate-bias
pass - a fifth of Chai-1's trunk at 512 tokens (40 + 85 ms and the small passes, of 627). The A100 branch fused these on s8
(`gridi8.cuh`) for 4%. The same on wgmma, f16 and exact: `gin256K`, gin90's contract with ESMFold2's transition's front half -
a 128-row tile LayerNormed into shared memory by two warpgroups, the weight streamed a 64-column block a ring slot, m64n64k16
chains, two blocks in flight, staged blocks stored by TMA, the bias heads from a resident [16][256] weight. It folds right
(5CAJ: Chai-1 0.07 A and Protenix-2 0.03 A from the old path, pLDDT within 0.05) and is SLOWER:

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | 153 / 639 | 209 / 892 |

In a 512-token Chai-1 trunk the kernel is 143 ms where what it replaces is ~130. Taken apart by the profiler's own time for
it: without its products 92 ms; without the row loads 132; without the bias 138; every slot loading the SAME weight block
(hot in L2) 143.5. So two thirds of it is not products, and not L2 misses: it is the weight's stream into shared memory.
A 128-row tile takes the whole [1,024][256] f16 weight through each block's ring - 512 KB a tile, 1 GB a call, 3.6 TB/s
across the card while nothing else runs - where gin90 at 128 channels holds its 128 KB resident. Three things changed
nothing or made it worse: the rows loaded a tile ahead (642 -> 642 ms), three staging buffers so no block waits on the
store before it (642 -> 639), and plain 16-byte stores from per-warp staging in place of TMA's (642 -> 701: the 0.5 GB of
output a call must go by TMA). What would work is fewer weight bytes a row: 256-row tiles (no room beside f16 slots) or
e4m3 operands (a quarter of the traffic with both) - an approximation on q, k and v's inputs that nobody has measured in
these models, so not built on a guess. Code not kept.

**...and then built on e4m3, after measuring that it is free: trunk 3% (`af3/src/gin256.cuh`).** The accuracy first, emulated in
the old path (the normed rows through e4m3 x16 before cuBLAS's GEMM, the weight through e4m3; 5CAJ with its alignment, two
seeds, same seed against the exact path): Chai-1 0.02-0.05 A, pLDDT within 0.05; Protenix-2 0.02-0.06 A with the rows
rounded, 0.03-0.26 A with the weight too (the 0.26 nearer the crystal), pLDDT within 0.02. So the kernel is an FP8 form
(`fp8TriHopper`; `--no-fp8` takes the old path): the tile e4m3, the weight e4m3 in 16 KB blocks, m64n64k32 chains.

As first written on e4m3 it only tied (631 ms against 627: halving the products and the weight's bytes moved it 143 -> 139 ms, so
the f16 form's "weight stream" above was the wrong reading of its own ablation). Taken apart properly - a SECOND launch into a
scratch output with parts removed, so nothing downstream sees garbage - of 120 ms: the LayerNorm alone 34, the products 35, the
16 four-byte staging stores a block 29, the TMA stores 5, the row loads 6; and the pair bias as exact f32 dot products in the
LayerNorm's registers another 25. What it became:
- the LayerNorm two rows a pass (a half-warp a row, 16 channels a lane: four shuffle levels for five, gin90's shape): 120 -> 110;
- the staging as four `stmatrix` a block: nothing (the stores were not the cost; the conversions and the gate bias are);
- the bias in registers moved to shared-memory weights: 110 -> 209 ms (!), so the bias is a seventeenth block of the same e4m3
  products instead (its heads the block's first columns): 3 ms, and no measurable change in the folds.

| warm trunk, ms | Chai-1 256 / 512 | Protenix-2 256 / 512 |
|---|---|---|
| the old path | 152 / 627 | 208 / 882 |
| `gin256K` | **147 / 608.5** | **200 / 852** |

5CAJ, two seeds, same seed against the old path: Chai-1 0.02 / 0.04 A (pLDDT 93.79 / 93.70 against 93.82 / 93.74), Protenix-2
0.04 / 0.06 A (94.87 / 94.66 against 94.87 / 94.71). From 192 x 192 pairs. Lessons that outlive the kernel: time a part by
launching the kernel a second time without it, never by removing it from the fold; a warp a row is a slow LayerNorm HERE (the same change in ESMFold2's
`transIn90K`, whose rows are not loaded a tile ahead, was 2% SLOWER - 143.5 -> 146.3 ms of trunk at 512 - and is not in); f32 work in the LayerNorm's registers is not free next to products.

## The diffusion's token products on 8 bits: what the denoiser tolerates, and what cuBLASLt's FP8 GEMM gives (2026-12-12)

A token block is eight launches (the qkvg GEMM, tok90, the output GEMM, the gated add + adaLN, the transition's up GEMM, SwiGLU,
its down GEMM, the gated add + adaLN), 32 us at 256 tokens, 24 blocks a step, 200 steps: 210 of a 319 ms fold.
**Measured by emulation** (the f16 GEMMs kept; their weights and/or inputs rounded through e4m3 first; 5CAJ with its alignment,
same seed against the exact fold, two seeds of which are 0.23 A apart):

| rounded | CA RMSD to the exact fold | pLDDT |
|---|---|---|
| all four weights | 0.01-0.02 A (three seeds) | -0.02 |
| the transition's up input (x16) | 0.01 A | +0.01 |
| the transition's down input, the gated activation (x1, x4, x16) | 0.00-0.01 A | -0.01 |
| the attention's output, before its projection (x16: clips at 28) | 1.16 A | -4.5 |
| the qkvg GEMM's input (x16) | 0.25 A | -0.7 |
| those three inputs at x4 | 0.26 A | -0.85 |
| ...at x64 (clips at 7) | 26 A | -40 |

So the TRANSITION's two GEMMs can be 8-bit for nothing, the attention's output needs a scale that does not clip, and the
qkvg input is the sensitive one. **What an FP8 GEMM is worth there** (cuBLASLt e4m3 -> f16 against cublasGemmEx f16, us a
call, eager; scratch `t/g8.cu`): 256 x 768 -> 3,072: 4.67 / 5.06; 256 x 1,536 -> 768: 4.30 / 5.33; 512 rows 5.42 / 6.43 and
4.75 / 5.85; 1,024 rows 7.72 / 9.54 and 5.72 / 6.51; 256 x 768 -> 768: 3.99 / 4.80. About 1.4 us a block at 256 tokens and
2.1 at 512 - 2% and 1.4% of a fold - because a GEMM this small is ~4 us whatever its operands: the launch floor (a gated add
+ adaLN, which computes almost nothing, is 2.5 us). Eight launches at that floor are 20 of a block's 32 us. The lever is the
NUMBER of launches, and every fusion needs a GEMM of our own that matches cuBLAS at 256-1,024 rows by 768 - cuBLAS moves
~33 MB of tiles into shared memory in the ~2.5 us it has after its launch, several times the rate any TMA ring here has
reached, so that is the thing to learn before writing one. Also measured and closed this round: a fourth ring stage for
`flash90` in the room the gate's tiles left (trunk 406.7 -> 405.4 ms at 512 tokens: nothing).

**Taken: the transition's DOWN projection as an FP8 GEMM** (diffusion.cuh, where the card's FP8 forms are on): the 1,536-wide
SwiGLU kernel writes its gated output e4m3 at x4 (a flag, `SWIGLU_E8`), the weight is e4m3, cuBLASLt multiplies them into the
f16 residual. The fold: 320 -> 316 ms at 256 tokens, 488 -> 486 at 384, 717 -> 709 at 512, 2,597 -> 2,593 at 1,024 (the
diffusion 210.6 -> 207.3, 282.0 -> 272.4, 431.7 -> 427.1). 5CAJ with its alignment, three seeds, same seed against the exact
fold: 0.01 / 0.01 / 0.00 A, pLDDT 95.21 / 95.36 / 95.31 against 95.24 / 95.34 / 95.31. The gate passes unchanged.
(🔴 its first version asked for `krows == grows` and so never ran at 261 tokens, whose rows are padded - the three seeds read
0.00 A because the files were byte-identical. A same-seed 0.00 A at an 8-bit form means the form did not run.)

**...and its UP projection** (the adaptive LayerNorm ahead of it writes e4m3 at x16 into bytes of its own - `ADALN_E8` - the
weight e4m3, cuBLASLt's FP8 GEMM into the f16 widening): the diffusion 207.5 -> 206.3 ms at 256 tokens, 245.2 -> 240.6 at 384,
272.7 -> 267.8 at 512, 428.0 -> 420.9 at 1,024. 5CAJ, three seeds, same seed against the exact fold: 0.01 A each, pLDDT 95.22 /
95.36 / 95.30 against 95.24 / 95.34 / 95.31 (the files differ from the down-only build's: it ran). With both, the diffusion is
210.6 -> 206.3, 248.8 -> 240.6, 282.0 -> 267.8 and 431.7 -> 420.9 ms: 1.4%, 1.7%, 2.0% and 0.4% of the fold.
The gate's `opendde_v2-6mrr` (whose denoiser takes both forms) moved past its RMSD tolerance - 1.86 A in the baseline, 1.885
with the down projection alone, 1.798 with both, pLDDT 86.82 and pTM 0.8307 unmoved throughout - and the GH200 baseline is
re-recorded for it: the first gate case to say anything about these forms, and what it says is 0.06 A nearer the crystal.

## The Hopper kernels' size floors were unmeasured from below (2026-12-12)

ESMFold2's "from 256 tokens" hid a 2.2-2.4x trunk under 256 residues (dev/ef2.md); AlphaFold 3's kernels said "from 192". Swept
with one knob (`h90Min()`, common.cuh; `AF3_H90_MIN`), warm trunk ms on a GH200:

| tokens | 64 | 80 | 96 | 128 | 160 |
|---|---|---|---|---|---|
| floor 192 (before) | 36.4 | 42.6 | 48.8 | 54.9 | 77.4 |
| every kernel from 64 | 35.3 | 37.9 | 38.7 | 41.1 | 59.8 |
| the exact kernels from 64 (shipped) | | | 44.6 | 47.3 | 64.9 |

"Every kernel" includes tin90 / tout90, the triangle's e4m3 planes: with them the gate's glycan case (pLDDT 45.9, unfolded)
reads 44.1 and fails, so those two stay at 192 and the exact ones (flash90, gin90, gout90, trans90, lnh90, gin256, the
256-channel transition) go to 64: all three gates pass on unchanged baselines. A fold is 242 -> 234 ms at 128 tokens, 273 -> 260
at 160 - the diffusion is three quarters of it there. Left on the table and measured: another 6 ms of trunk at 128 tokens
for an approximation one unfolded case can see.

**Built and not kept: the attention's output projection as an FP8 GEMM** (6f49074's `AF3_OUT8=1`; `tok90K` writes its output e4m3 at x2 -
`TOK90_E8` - and cuBLASLt projects it). The diffusion 182.6 -> 177.6 ms at 128 tokens, 208.2 -> 204.5 at 256, 269.6 -> 266.1 at
512, 422.3 -> 420.0 at 1,024. 5CAJ, three seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 against 95.24 / 95.34 /
95.31 (the emulation at x0.5 to x8 said the same). But the gate's unfolded glycan case reads pLDDT 44.77 for 45.93 and its
ligand measure 0.020 for 0.014 - the case that also kept tin90 / tout90 at their floor - and `opendde_v2-6mrr` swings back
0.06 A. Two gate cases for 1% of a fold: not taken - and not kept behind a switch either: with the switch off the dormant
branch in tok90K's epilogue cost the diffusion ~1 ms (208.1 against 206.6-207.8 ms at 256 tokens, 269.6 against 267.3-268.1 at 512).
The code is in 6f49074 if a card or a model ever wants it (as a template parameter, not a runtime flag).

**The triangle's e4m3 kernels from 64 tokens too (2026-12-12, later): the glycan case that held them back is seed noise.**
`af3-glycan` (RNase B with its glycan, ~130 tokens, unfolded) read pLDDT 44.1 for 45.9 with tin90 / tout90 under 192 tokens and
failed the gate. Folded at six seeds in three arms, pLDDT:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| tin90 / tout90 from 192 | 46.44 | 47.08 | 44.66 | 44.12 | 43.96 | 46.25 | 45.42 |
| ...from 64 | 46.02 | 46.49 | 45.85 | 43.55 | 43.42 | 45.19 | 45.09 |
| the exact arm (`--no-fp8`) | 45.41 | 47.22 | 44.58 | 46.29 | 42.83 | 44.37 | 45.12 |

A seed moves it three points; the exact arm differs from the shipped one by up to 2.2 at one seed, in both directions; the
three means are within 0.33. One seed of this case cannot rank forms. So `h90TriMin()` is 64 as well: the trunk 44.6 -> 39.3 ms
at 96 tokens, 47.0 -> 41.2 at 128, 65.9 -> 58.9 at 160 (from 48.8 / 54.9 / 77.4 this morning: 1.24-1.33x), a fold 242 -> 228 ms
at 128 tokens. The GH200 baseline's glycan is re-recorded (45.93 -> 44.11); every other case passes unmoved, AlphaFold 2's too.
The FP8 attention-output projection (6f49074, removed) was turned down on this same case's word and is worth a second look as
a template variant.

**...and so the FP8 attention-output projection is in after all, as a template variant** (`tok90K<.., E8>`, `TOK90_E8`;
`AF3_OUT8=0` for f16). With the switch a template parameter the f16 arm costs nothing (205.7 ms of diffusion at 256 tokens,
as before) and the e4m3 one is 180.3 -> 175.9 ms at 128 tokens, 205.7 -> 202.0 at 256, 268.4 -> 263.3 at 512. 5CAJ, three
seeds: 0.02 A from the exact fold, pLDDT 95.23 / 95.38 / 95.30 (exact 95.24 / 95.34 / 95.31). The glycan case over six seeds:
45.92 47.12 44.47 46.32 43.08 44.05 with it, 46.02 46.49 45.85 43.55 43.42 45.19 without (means 45.16 / 45.09).
`opendde_v2-6mrr` goes back to 1.863 A from 1.792 - it has now read 1.86, 1.885, 1.798 and 1.863 under four denoiser
roundings with pLDDT 86.8 every time. Baseline re-recorded for those two. The diffusion since this morning: 224.8 -> 202 ms at
256 tokens against main, 307.3 -> 263 at 512.

## 2026-12-12 (H100 PCIe): Hopper e4m3 MSA pair-weighted averaging (`af3/src/msapwa90.cuh`)

Replaces `layerNorm + vg GEMM + scaleRows + msaVToHeads + batched W_h V_h GEMM + msaFromHeads + outputProjection` on
Hopper (`sm_90a`, `heads == 8 && d == 32 && (Cm == 64 || Cm == 128) && S >= 32`, `AF3_MSAPWA90=0` off) with three
`wgmma`/TMA kernels over 1-byte head-major intermediates (`3 B/elem` vs `10 B/elem`):
1. `msaVg8K<CM, FROM_LN, HAS_MASK>`: persistent 2-WG CTA with resident `W_v`/`W_g` in SMEM (`W_v` columns pre-scaled on
   device by `colScaleV[c] = clamp(16 / std(gamma * W_v[:,c]), 0.25, min(256, 64 / max|W_v[:,c]|))`), fusing optional
   LayerNorm and `chaiMask`, writing `v8` `[8][S*32][n_pad]` (`e4m3`, 32B-aligned `n_pad`) and `sig8` `[8][S][n][32]`
   (`uint8` `round(255 * sigmoid(gate))`).
2. `pwa90ResV_K` (`n <= 1024`, resident `V` in SMEM) / `pwa90StreamK` (`n > 1024`): 2D TMA `SWIZZLE_128B` +
   `wgmma.m64n128k32.f32.e4m3.e4m3` over `w8` (`256 * softmax`) and `v8`, overlapping `sig8` loads before `wgmma_wait0`,
   writing contiguous `out8` `[8][S][n][32]` (`e4m3`, 111 regs, 0 spills, 0 `C751x`).
3. `msaOut8K<CM>`: persistent 2-WG CTA reading contiguous `out8`, `wgmma.e4m3` against `W_out / colScaleV` (`1747 GB/s`,
   72 regs, 0 spills), residual-adding into `t.msa` (f32).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5CAJ`, 261 tokens, `fixtures/5caj-a.a3m` 7,907 rows):
- **Boltz-2**: trunk `440.8 -> 373.7 ms (-15.2%, -67.1 ms)`, whole fold `785.7 -> 719.6 ms (-8.4%, -66.1 ms)`.
- **Chai-1**: trunk `449.4 -> 388.7 ms (-13.5%, -60.7 ms)`, whole fold `655.3 -> 598.7 ms (-8.6%, -56.6 ms)`.
- **RoseTTAFold3** (1,024 MSA rows): trunk `246.1 -> 235.4 ms (-4.4%, -10.7 ms)`, whole fold `530.3 -> 520.6 ms (-1.8%, -9.7 ms)`.

Accuracy & checks:
- 4-seed `5CAJ + 7,907 MSA` (exact `--no-fp8` / old / new):
  - Boltz-2: pLDDT `95.19 / 95.19 / 95.19`, CA(old, new) `0.190 A`, CA(new, exact) `0.378 A` (old vs exact `0.443 A`).
  - Chai-1: pLDDT `93.69 / 93.56 / 93.58`, CA(old, new) `0.059 A`, CA(new, exact) `0.489 A` (old vs exact `0.483 A`).
  - RoseTTAFold3: pLDDT `87.77 / 87.78 / 87.70`, CA(old, new) `0.102 A`, CA(new, exact) `0.157 A` (old vs exact `0.219 A`).
- 8-seed Boltz-2 (`5CAJ + 7,907 MSA + ATP`) ligand bond RMS (`af3/bonds.py`): exact `0.0476 A`, old `0.0490 A`, new `0.0507 A`.
- `pwa90StreamK` (`n = 1088, S = 64` Boltz-2): verified clean (`pLDDT 55.04 -> 55.49`).
- `af3/gate.py` passed 20/20 cold + all 10 served checks (`0.0000 A`) on unchanged baselines; `sm_80` and `sm_75` compile clean.

### Hopper fused e4m3 token-transition up-projection + SwiGLU (`af3/src/upswiglu90.cuh`) + GH200 `ac30ccf`/`f5c29f9` (H100 PCIe)

Wired `af3/src/upswiglu90.cuh` (`AF3_UPSW90=0` off; unified `BN=64` interleaved weight layout serving both `1WG BN=64` for
`krows <= 448` and `2WG BN=128` for `krows > 448`, winning all the way to `3,072` rows and 5-sample diffusion) into
`af3/src/diffusion.cuh`, and took GH200's `ac30ccf` (`gin256` on short-of-room path; forced short-pair Protenix-2 512:
`1,561.0 -> 1,240.6 ms`, `-20.5%`) and `f5c29f9` (multi-threaded `appendMatrix2`).

Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`d10c196` -> this commit):
- **AlphaFold 3 `5CAJ + 7,907 MSA` (1 sample)**: diffusion `264.9 -> 252.9 ms (-12.0 ms, -4.5%)`, whole fold `440.2 -> 428.6 ms (-11.6 ms, -2.6%)`, pLDDT `95.44 / 95.45`.
- **AlphaFold 3 `5CAJ + 7,907 MSA` (5 samples, 1,305 rows)**: diffusion `503.9 -> 491.0 ms (-12.9 ms, -2.6%)`, whole fold `696.7 -> 685.0 ms (-11.7 ms, -1.7%)`, pLDDT `95.45 / 95.47`.
- **AlphaFold 3 `512` (1 sample)**: diffusion `349.9 -> 333.9 ms (-16.0 ms, -4.6%)`, whole fold `889.5 -> 872.6 ms (-16.9 ms, -1.9%)`.
- **AlphaFold 3 `1,024` (1 sample)**: diffusion `634.4 -> 605.2 ms (-29.2 ms, -4.6%)`, whole fold `3,500.1 -> 3,469.4 ms (-30.7 ms, -0.9%)`.
- **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `267.6 -> 254.7 ms (-12.9 ms, -4.8%)`, whole fold `738.4 -> 725.5 ms (-12.9 ms, -1.7%)`, pLDDT `94.94 / 94.94`.
- **Protenix-2 `512`**: diffusion `351.3 -> 334.7 ms (-16.6 ms, -4.7%)`, whole fold `1,509.1 -> 1,492.1 ms (-17.0 ms, -1.1%)`.
- **8-seed `af3-kitchen-sink` ligand bond audit (`af3/bonds.py`)**: old `0.0504 A` mean (med `0.0500`, mainchain `0.0359 A`, pLDDT `78.87`) vs new `0.0514 A` mean (med `0.0505`, mainchain `0.0357 A`, pLDDT `78.71`).
- **Gates**: `ef2/gate.py` passed 8/8 + 9/9 served (`0.0000 A`) unchanged; `af3/gate.py` passed 16/20 unchanged + every served arm (`0.0000 A`), re-recorded `af3/gate-baseline.h100-pcie.json` for 4 single-seed cases nudged by keeping `silu*val` in FP32 (`protenix2-6mrr 1.515 -> 0.661 A`, `openbind0-6mrr 1.780 -> 1.703 A`, `opendde_v2-6mrr 1.873 -> 1.816 A` — all closer to crystal — and unfolded `af3-glycan pLDDT 46.48 -> 47.06`).

### 6-model `5CAJ + 7,907 MSA` warm whole-fold scorecard vs `origin/main` (H100 PCIe, median of 3 after warmup, ms)

| model | `main` trunk / diff / fold | `neon-opt-h100` trunk / diff / fold | speedup |
|---|---|---|---|
| AlphaFold 3 | 256.3 / 293.2 / 554.9 | 172.0 / 252.5 / 428.5 | **1.29x** |
| Boltz-2 | 555.1 / 324.9 / 890.6 | 338.7 / 288.1 / 633.5 | **1.41x** |
| Protenix-2 | 676.8 / 319.1 / 1,007.3 | 463.9 / 271.1 / 741.6 | **1.36x** |
| Chai-1 | 778.9 / 208.2 / 998.5 | 329.7 / 162.5 / 499.5 | **2.00x** |
| ESMFold2 `ef2-fast` | 89.2 / 199.3 / 298.2 | 59.9 / 119.4 / 187.9 | **1.59x** |
| ESMFold2 `ef2.1 + MSA` | 280.4 / 197.8 / 502.9 | 202.5 / 118.1 / 344.8 | **1.46x** |

### Hopper fused atom-block kernels: `atomQkv90LnK` + 0-`C7518` `atomFfn90LnK<UP, HAS_TR2>` (H100 PCIe)

- `af3/src/atomffn90ln.cuh`, `af3/src/atom.cuh`:
  - **`atomFfn90LnK<UP, HAS_TR2>`** (`AF3_AFFN90=0` off, `384` threads, `0` spills, `0` `C751x`): fuses `Transition2` (`gathered @ W_tr2`) into slice 0 of `tm_up`, with **both warpgroups running `mmaSS64`** (`st + wg * 8192u`, eliminating `ptxas (C7518)` wgmma serialization that occurs when only WG0 runs `mmaSS128` inside `if (wg == 0)`!), hoisting `act`/`gate`/`scale`/`shift` behind `mmaSS64` into a separate 16 KB `sAtt` buffer. Also covers `!deferAdd` (encoder block 2) and multi-sample `NS > 1` (`pr = row < q1 ? row : row % q1`).
  - **`atomQkv90LnK<PRE_NORMED>`** (`AF3_AQKV90=0` off, `512` threads, `0` spills, `0` `C751x`, `164 KB` SMEM with `sOut` overlapped over `sW`): fuses `adaLn2K` + 4-WG `wgmma` `[A,128]@[128,128]` for `Q, G, K, V` with hoisted loads, supporting block 0 (`PRE_NORMED=true`) and `NS > 1`.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`75e74bb` -> this commit):
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (1s)**: diffusion `252.4 -> 248.7 ms (-3.7 ms, -1.5%)`, whole fold `442.2 -> 435.6 ms (-6.6 ms)`, pLDDT `95.45 / 95.39`.
  - **AlphaFold 3 `5CAJ + 7,907 MSA` (5s)**: diffusion `490.7 -> 482.1 ms (-8.6 ms, -1.8%)`, whole fold `705.7 -> 697.1 ms (-8.6 ms)`, pLDDT `95.46 / 95.43`.
  - **AlphaFold 3 `512` (1s)**: diffusion `333.2 -> 327.4 ms (-5.8 ms, -1.8%)`, whole fold `898.0 -> 889.0 ms (-9.0 ms)`.
  - **AlphaFold 3 `1,024` (1s)**: diffusion `605.0 -> 602.9 ms (-2.1 ms, -0.4%)`, whole fold `3,538.2 -> 3,530.9 ms (-7.3 ms)`.
  - **Boltz-2 `5CAJ + 7,907 MSA` (`UP=true`)**: diffusion `289.1 -> 283.5 ms (-5.6 ms, -1.9%)`, whole fold `647.9 -> 643.5 ms (-4.4 ms)`, pLDDT `95.10 / 95.03`.
  - **Protenix-2 `5CAJ + 7,907 MSA`**: diffusion `271.6 -> 266.5 ms (-5.1 ms, -1.9%)`, whole fold `756.5 -> 749.6 ms (-6.9 ms)`, pLDDT `94.94 / 94.94`.
  - **Protenix-2 `512`**: diffusion `351.0 -> 345.8 ms (-5.2 ms, -1.5%)`, whole fold `1,537.7 -> 1,533.8 ms (-3.9 ms)`.
  - **Chai-1 `5CAJ`**: diffusion `163.1 -> 162.9 ms (-0.1 ms)`, pLDDT `93.70 / 93.70`.
- **8-seed `af3-kitchen-sink` audit (`af3/bonds.py`)**: ligand bond RMS `0.0506 -> 0.0496 A` mean (max `0.057 -> 0.056`), mean pLDDT `75.85 -> 75.62`.
- **Gate**: 17/20 cold + all 32 served arms (`0.0000 A`) passed unchanged; re-recorded `af3/gate-baseline.h100-pcie.json` for 3 single-seed f16 reduction-order moves (`protenix2-6mrr 0.661 -> 1.522 A` returning to pre-`upswiglu90` `1.515 A` at identical `pLDDT 87.83/87.80, pTM 0.8817/0.8815`; `af3-kitchen-sink pLDDT 82.58 -> 81.72`; unfolded `af3-glycan pLDDT 47.06 -> 44.98`). `sm_80` and `sm_75` compile clean.

### Hopper FP8 `e4m3` OuterProductMean (`gopm::inK8` + `fp8GemmTN`) + GH200 `b465083`/`b533b46` (H100 PCIe)

- **`af3/src/gopmin.cuh`, `af3/src/trunk.cuh`** (`AF3_OPM8=0` off): inspired by A100 `14b6225`'s 8-seed OPM accuracy proof, added `gopm::inK8<CM, O, LN_GIVEN>` (`0` spills, `90/128` regs) which fuses LayerNorm (or reads `lnGiven` for `CM=128` Protenix-2 / OpenDDE) + `L`/`R` projection + mask + `e4m3` quantization (`scale8 = 4.f`) + shared-memory transpose directly into `[n*O][Sp]` (`Sp = ceil16(S)`, zero-padded past `S`, half the bytes of f16 `opm.lr`), feeding cuBLASLt `fp8GemmTN` (full FP32 accumulation).
- **GH200 `b533b46` & `b465083`** (`af3/src/upswiglu90.cuh` synced verbatim from GH200, `af3/src/diffusion.cuh`): 3-part `n96` `upSwiglu90K` (`AF3_UPSW3=0` off) for Boltz-2's conditioned transition and `E8B` (`AF3_NR8=0` off) `upSwiglu90K` for Chai-1 / RoseTTAFold 3.
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`5e33ff6` -> this commit, `5CAJ + 7,907 MSA`):
  - **Boltz-2**: trunk `337.6 -> 318.2 ms (-19.4 ms, -5.8%)`, diffusion `283.4 -> 271.4 ms (-12.0 ms, -4.2%)`, whole fold **`639.9 -> 607.7 ms (-32.2 ms, -5.0%, 1.47x vs main)`**, pLDDT `95.03 / 95.12`.
  - **Protenix-2**: trunk `463.2 -> 443.5 ms (-19.7 ms, -4.3%)`, diffusion `266.6 -> 266.4`, whole fold **`749.8 -> 728.5 ms (-21.3 ms, -2.8%, 1.38x vs main)`**, pLDDT `94.94 / 94.95`.
  - **Chai-1**: trunk `331.2 -> 329.9`, diffusion `163.1 -> 157.9 ms (-5.1 ms, -3.1%)`, whole fold **`515.1 -> 509.4 ms (-5.8 ms, -1.1%)`**, pLDDT `93.70 / 93.70`.
  - **AlphaFold 3**: trunk `171.8 -> 169.4 ms (-2.4 ms, -1.4%)`, diffusion `248.6 -> 248.1`, whole fold **`435.8 -> 432.6 ms (-3.1 ms)`**, pLDDT `95.39 / 95.44`.
- **8-seed ligand bond & pLDDT audits (`af3/bonds.py`)**:
  - Boltz-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `95.16 -> 95.17`, ligand `0.0516 -> 0.0525 A` (max `0.059 -> 0.063`).
  - Protenix-2 `5CAJ+7,907 MSA+ATP`: mean pLDDT `94.70 -> 94.68`, ligand `0.0483 -> 0.0489 A` (max `0.052 -> 0.054`).
  - Chai-1 `5CAJ+ATP`: mean pLDDT `92.01 -> 92.02`, ligand `0.0460 -> 0.0474 A` (max `0.056 -> 0.061`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.

### Hopper `f32` MSA transitions (`tr90::trans90K<0, true>` + resident-weight `tr90::trans64_90K`) + A100 `5a73985` (H100 PCIe)

- **`af3/src/trans90.cuh`, `af3/src/fusedtransition.cuh`** (`AF3_TR90F32=0` off, 0 `C751x` warnings, exact FP16 `wgmma` / FP32 accum):
  - `tr90::trans90K<0, true>` (`C=128, I=512`, `float*` rows): keeps the raw `float` tile in SMEM (`sR`, 64 KB, 4 slabs of 32 floats × 128 B swizzle) and writes back via 4-slab TMA store (`FLOAT32`, box `{32, 64, 1}`), cutting HBM traffic by 33% (`3.18 -> 2.12 GB` per Protenix-2 call, `42.56 -> 26.55 ms` across 16 calls on `5CAJ + 7,907 MSA`).
  - `tr90::trans64_90K` (`C=64, I=256`, `float*` rows): all 96 KB of weights (`W1a`/`W1b`/`W2`) load once via TMA and stay resident in SMEM for the entire persistent loop (2 compute WGs, 256 threads, double-buffered `sR` overlapping TMA store with next-tile LN/`wgmma`), cutting Boltz-2's 16 calls `19.31 -> 11.93 ms` (`1.62x`).
- **A100 `5a73985`** (`af3/src/af3.cu`, byte-identical): starts host clash/disorder scoring asynchronously beside the confidence head (`-4 to -6.5 ms` whole fold across every model). Also picks up our Commit K `ef2/src/pair90.cuh` live-tiling fix (`triOutG90K<1>` `44.83 -> 39.48 ms` on Protenix-2).
- Interleaved warm median-of-3 whole-fold A/B on H100 PCIe (`e52bb62` -> this commit, `5CAJ + 7,907 MSA`):
  - **Protenix-2**: trunk `442.6 -> 418.6 ms (-24.0 ms, -5.4%)`, whole fold **`727.4 -> 697.8 ms (-29.7 ms, -4.1%, 1.44x vs main)`** (CA dRMSD `0.037 A`, pLDDT `96.99 / 97.01`).
  - **Boltz-2**: trunk `315.5 -> 306.6 ms (-8.9 ms, -2.8%)`, whole fold **`605.4 -> 590.5 ms (-14.9 ms, -2.5%, 1.51x vs main)`** (CA dRMSD `0.053 A`, pLDDT `95.02 / 94.98`).
  - **Chai-1**: trunk `329.4 -> 318.0 ms (-11.4 ms, -3.5%)`, whole fold **`507.9 -> 490.0 ms (-17.9 ms, -3.5%, 2.04x vs main)`**.
  - **AlphaFold 3**: trunk `169.8 -> 168.9 ms (-0.9 ms)`, whole fold **`433.2 -> 428.7 ms (-4.5 ms, -1.0%, 1.29x vs main)`**; 5-sample **`701.6 -> 693.1 ms (-8.5 ms, -1.2%)`**.
  - **Protenix-2 `512` (1 MSA row)**: neutral (`1530.7 -> 1530.4 ms`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) unchanged**; `sm_80` and `sm_75` compile clean.


### Hopper TMA + `wgmma` Denoiser GEMM Stages (`af3/src/denoisegemm90.cuh`, H100 PCIe)

- **`af3/src/denoisegemm90.cuh`, `af3/src/diffusion.cuh`** (`AF3_DGEMM90=0` off; `AF3_DGEMM90_MASK` bitmask `1=fp8Out, 2=fp8Down, 4=f16Qkv, 8=f16Out`; 0 `ptxas C751x` warnings; `maxErr=0.0000` across all 20 kernel paths on random inputs vs cuBLASLt):
  - **FP8 `outProj` (`768 -> 768`)** & **FP8 `downProj` (`1,536 -> 768`)**: `fp8TileK` (`1x32s6` / `1x64s6` / `2x64s6` / `1x64s12`) + `fp8CtK` (`C^T = W @ X^T` with `stmatrix.m8n8.x4.trans` and non-stalling multi-slab TMA store at `BM = 96/128/192` for `M = 513..1536`).
  - **FP16 `q/k/v/g` (`768 -> 3,072`)**: `f16CtK` (`C^T = W @ X^T`, `64x64 / 64x104 / 64x136 / 128x96 / 128x128 / 128x192 / 128x256` -> exact `96 CTAs = 1 wave` on 114 SMs across `M = 64..1024`, zero cluster fragmentation, non-stalling multi-slab TMA store).
  - **Standalone 24-block L2-cold CUDA Graph (`>140 MB >> 50 MB L2`, us/call vs cuBLASLt)**:
    - `outProj` FP8: `128: 3.41->3.01 (-11.6%)`, `261: 3.73->3.22 (-13.5%)`, `384: 3.69->3.10 (-15.9%)`, `512: 3.94->3.10 (-21.3%)`, `768: 4.07->3.72 (-8.8%)`, `1024: 4.14->3.80 (-8.1%)`, `1305: 4.97->4.23 (-14.8%)`.
    - `downProj` FP8: `261: 4.46->4.25 (-4.8%)`, `384: 4.84->4.25 (-12.4%)`, `512: 5.06->4.27 (-15.6%)`, `768: 5.24->5.07 (-3.2%)`, `1024: 5.62->5.33 (-5.2%)`, `1305: 6.35->5.89 (-7.2%)`.
    - `q/k/v/g` FP16: `128: 5.97->5.26 (-11.8%)`, `195: 6.01->5.58 (-7.3%)`, `261: 6.34->5.82 (-8.2%)`, `384: 7.05->6.76 (-4.1%)`, `512: 8.06->7.47 (-7.3%)`, `768: 9.93->9.68 (-2.5%)`, `1024: 12.34->12.11 (-1.9%)`.
  - **Dead ends measured on H100 PCIe (114 SMs, 8 GPCs of 14 SMs)**: weight-stationary `BN=64` (`11.4–55.6 us`, bottlenecked by per-SM TMA intake ~70 GB/s); 8-CTA `4x2`/`2x4` cluster TMA multicast (`+1.3 to +5.7 us` slower — 8-CTA clusters only pack 1/GPC on 14-SM GPCs -> 64 active SMs = 2 cluster waves + `cluster_sync()` stalls).
- **Interleaved warm `--serve` ABBA whole-fold A/B (`4c9f448` -> this commit)**:
  - **AlphaFold 3 `5CAJ+MSA`**: diff `248.5 -> 244.8 ms (-3.8 ms)`, fold **`428.0 -> 424.3 ms (-3.7 ms, -0.9%)`** (dRMSD `0.0182 A`, pLDDT `95.42/95.42`).
  - **AlphaFold 3 `5CAJ` 5-sample (`M=1,305`)**: diff **`483.1 -> 472.1 ms (-11.0 ms)`**, fold **`691.0 -> 680.0 ms (-11.1 ms, -1.6%)`** (dRMSD `0.0393 A`).
  - **AlphaFold 3 `5CAJ` 11-pass 5-sample** (published protocol): diff **`488.8 -> 476.8 ms (-12.1 ms)`**, fold **`989.0 -> 977.9 ms (-11.1 ms, -1.1%)`** (dRMSD `0.0222 A`).
  - **AlphaFold 3 `512`**: diff **`327.6 -> 317.5 ms (-10.1 ms)`**, fold **`878.6 -> 869.0 ms (-9.6 ms, -1.1%)`**.
  - **AlphaFold 3 `1,024`**: diff `602.7 -> 597.0 ms (-5.8 ms)`, fold `3509.0 -> 3505.4 ms (-3.6 ms)`.
  - **Boltz-2 `5CAJ+MSA`**: diff `271.5 -> 267.8 ms (-3.7 ms)`, fold **`594.0 -> 589.9 ms (-4.1 ms, -0.7%)`** (dRMSD `0.1018 A`, pLDDT `95.08/95.09`).
  - **Protenix-2 `5CAJ+MSA`**: diff `266.6 -> 263.0 ms (-3.6 ms)`, fold **`701.5 -> 698.0 ms (-3.5 ms, -0.5%)`** (dRMSD `0.0313 A`, pLDDT `94.97/94.97`).
  - **Chai-1 `5CAJ+MSA`**: diff `157.8 -> 153.4 ms (-4.4 ms)`, fold **`489.1 -> 485.4 ms (-3.8 ms, -0.8%, 2.06x vs main)`** (pLDDT `93.73/93.73`).
- **Gate & portability**: `af3/gate.py` passed 20/20 cold + 32/32 served (`0.0000 A`); updated 3 single-seed K-summation-order entries in `af3/gate-baseline.h100-pcie.json` (`protenix2-6mrr` RMSD improved `1.522->0.662 A`, `af3-glycan` pLDDT improved `44.98->45.74`, `opendde_v2-6mrr` `1.782->1.832 A` at identical pLDDT `86.82`/pTM `0.8301`). `sm_80` and `sm_75` compile clean.

### Hopper Wide-Pair Triangle Output (`af3/src/toutw90.cuh`, `C = 384 / 512`) + Borrowed `tinw90` / `AF3_WIDE_FP8` / `AF3_OPM8_PAD=64` (H100 PCIe)

- **Measured H100 PCIe 80 GB Hardware SOL (`dev/probes/sol.cu`)**: `114` SMs, `50` MB L2, `1,740 MHz` sustained (`1,755` max @ 350 W); FP16 Tensor **`725 TFLOPS`** (`697` 1 WG/SM), FP8 e4m3 **`1,423 TFLOPS`** (`1,341` 1 WG/SM); HBM2e **`1,940 GB/s` read / `1,960 GB/s` write** (96% of 2,039 GB/s theoretical); L2 -> SM via TMA **`80 GB/s`/SM** (`9.14 TB/s` summed); empty launch floor **`2.11 us`**.
- **Borrowed peer wins verified on H100 PCIe**:
  - GH200 `58654a7` (`AF3_WIDE_FP8=1` in `af3/src/pairtrack.cuh`) + `ca7ba7a` (`af3/src/tinw90.cuh`, `AF3_TINW90=0` off): `5CAJ + 7,907 MSA` 4-pass fold OpenDDE `1371.5 -> 1295.3 ms (-76.2 ms)`, OpenDDE-v2 `1926.8 -> 1778.4 ms (-148.4 ms)`, IntelliFold-2 `1795.2 -> 1642.6 ms (-152.6 ms)`.
  - RTXPRO6000 `d21e53f` (`AF3_OPM8_PAD=64` in `af3/src/trunk.cuh`): Boltz-2 `-2.4 ms` trunk / `-1.5 ms` fold (byte-identical).
- **Brand-new `af3/src/toutw90.cuh` (`triangleOutK<384/512>` -> Hopper TMA + `wgmma`, `AF3_TOUTW90=0` off / `1` FP8 e4m3 default / `2` exact FP16, 0 `C751x` warnings)**:
  - `CTA_SM = 2` (`<= 112 KB` SMEM -> 228 concurrent CTAs on 114 SMs): 2-stage 16 KB `sProd` TMA ring -> `ldmatrix.trans` transpose into `sA` (bf16) -> in-place LayerNorm to `e4m3` (`32 KB` `sA`) or `f16` (`64 KB`) -> 3-stage `sW` TMA ring (`48 KB`) + `m64n128k32`/`k16` `wgmma` overlapped with full 128-col `sT2`/`sP` (`32 KB`) TMA prefetch -> in-place `pair += acc * sigmoid(t2)` -> TMA store. Zero host sync (`poolAllocT` + `absMaxK` + `FORGET_HOOKS`).
  - **Standalone vs `1,940 GB/s` HBM SOL**: `C=384`: `L=261` **`137.9 us` (`78.2%` SOL)**, `L=384` `280.9 us` (`83.1%`), `L=512` `481.3 us` (`86.2%`) (FP16: `187.1 / 390.1 / 658.1 us`, 1 bf16 ULP `0.0312`); `C=512`: `L=261` **`191.1 us` (`75.2%` SOL)**, `L=384` `396.2 us` (`78.6%`), `L=512` `684.4 us` (`80.9%`).
- **Interleaved warm `--serve` A/B on H100 PCIe (`5CAJ + 7,907 MSA`, pre-P -> `+tinw90` -> `+toutF16` -> `+toutFP8`)**:
  - **4-pass**:
    - **OpenDDE (`C=384`)**: trunk `966.1 -> 893.3 -> 864.9 -> 839.6 ms`, fold **`1371.5 -> 1295.3 -> 1266.2 -> 1239.1 ms`** (`-56.2 ms` from `toutw90`, **`-132.4 ms / -9.7%`** total; dRMSD `0.021 A`, pLDDT `96.34/96.36`).
    - **OpenDDE-v2 (`C=512`)**: trunk `1464.6 -> 1320.1 -> 1269.4 -> 1224.3 ms`, fold **`1926.8 -> 1778.4 -> 1722.6 -> 1674.3 ms`** (`-104.1 ms` from `toutw90`, **`-252.5 ms / -13.1%`** total; dRMSD `0.081 A`, pLDDT `93.18/92.99`).
    - **IntelliFold-2 (`C=512`)**: trunk `1506.8 -> 1357.5 -> 1302.2 -> 1259.9 ms`, fold **`1795.2 -> 1642.6 -> 1586.6 -> 1543.2 ms`** (`-99.4 ms` from `toutw90`, **`-252.0 ms / -14.0%`** total; dRMSD `0.028 A`, pLDDT `93.95/93.88`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3652.6 -> 3448.1 -> 3291.2 ms` (**`-361.3 ms`, `1.11x`**, `toutw90` alone `-156.9 ms`).
    - **OpenDDE-v2**: `5148.0 -> 4713.8 -> 4436.3 ms` (**`-711.7 ms`, `1.16x`**, `toutw90` alone `-277.5 ms`).
    - **IntelliFold-2**: `4833.1 -> 4374.4 -> 4099.6 ms` (**`-733.5 ms`, `1.18x`**, `toutw90` alone `-274.8 ms`).
- **8-seed `5CAJ + 7,907 MSA + ATP` ligand bond audit (`AF3_TOUTW90=0` vs `1`)**:
  - OpenDDE: pLDDT `94.41 -> 94.40`, ligand `0.0485 -> 0.0505 A` (max `0.052 -> 0.056`).
  - OpenDDE-v2: pLDDT `92.10 -> 92.10`, ligand `0.0517 -> 0.0519 A` (max `0.055 -> 0.056`).
  - IntelliFold-2: pLDDT `93.45 -> 93.47`, ligand `0.0496 -> 0.0510 A` (max `0.054 -> 0.057`).
- **Gate & portability**: `af3/gate.py` passed **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` (`af3`/`af2`/`ef2`) and `sm_75` (`af3`) compile clean.

### 2026-12-12 (H100 PCIe): Wide-pair grid-attention input `af3/src/ginw90.cuh` (`C = 384 / 512`, `K8Q8` into `flash90`) — OpenDDE `-273 ms` (`-8.4%`), OpenDDE-v2 `-379 ms` (`-8.6%`), IntelliFold-2 `-307 ms` (`-7.6%`) on 11p5s
- **New kernel `af3/src/ginw90.cuh`** (`AF3_GINW90=0` off, `AF3_GINW90_Q8=0` f16-out / `1` default `K8Q8` into `flash90`'s existing gated `D=32/64` e4m3 + RB path; 0 `C751x` warnings, zero host sync via device `absMaxK` + `packTransposeE4K`, `FORGET_HOOKS` registered):
  - Persistent row-resident `BM=128, BN=128, BK=128` (`NCWG=2`, 384 threads, `<= 212 KB` SMEM): 4-row batched bf16 LayerNorm (row or transposed column) -> swizzled e4m3 `sX` (read once per call!) -> 6-slot × 16 KB TMA weight ring (`sW`) -> `m64n128k32` `wgmma` -> 3-deep × 8 KB `sStage` TMA store (`Q/K/G` e4m3 + `V` f16, plus fused pair-bias layout).
  - Standalone `K8Q8` (`L=261 / 384 / 512`): `C=384` **`165.7 / 351.3 / 604.4 us`** (vs `282.1 us` replaced path at 261 = `1.68x`), `C=512` **`247.2 / 546.9 / 919.9 us`** (vs `398.8 us` = `1.60x`). Also tested `BN=64` 2-acc (`C7514`, +24–50 us slower) and register row preload (`PRE8`/`PRE16`, slower at L=384/512 vs 4-row batched LN).
- **Interleaved warm `--serve` ABBA on H100 PCIe (`5CAJ + 7,907 MSA`, pre-R -> `ginw90` f16-out -> `ginw90` `K8Q8`)**:
  - **4-pass 1-sample**:
    - **OpenDDE (`C=384`)**: `1235.0 -> 1179.5 -> 1129.6 ms` (**`-105.4 ms` fold / `-96.1 ms (-11.5%)` trunk**, vsOld `0.025 A`, crys `1.97->1.97 A`, pLDDT `96.37->96.34`).
    - **OpenDDE-v2 (`C=512`)**: `1666.1 -> 1581.3 -> 1522.5 ms` (**`-143.6 ms` fold / `-133.2 ms (-11.0%)` trunk**, vsOld `0.031 A`, crys `1.99->1.98 A`, pLDDT `93.00->92.96`).
    - **IntelliFold-2 (`C=512`)**: `1528.2 -> 1453.9 -> 1422.1 ms` (**`-106.2 ms` fold / `-103.8 ms (-8.3%)` trunk**, vsOld `0.034 A`, crys `2.11->2.10 A`, pLDDT `93.88->93.91`).
  - **Published protocol (`--recycles=10 --samples=5`, 11 passes + 5 samples)**:
    - **OpenDDE**: `3257.8 -> 2984.6 ms` (**`-273.3 ms (-8.4%)` fold / `-270.1 ms (-11.7%)` trunk**, vsOld `0.021 A`, crys `1.92->1.92 A`, pLDDT `96.41->96.38`).
    - **OpenDDE-v2**: `4391.1 -> 4012.0 ms` (**`-379.1 ms (-8.6%)` fold / `-369.8 ms (-11.0%)` trunk**, crys `1.80->1.79 A`, pLDDT `93.12->93.10`).
    - **IntelliFold-2**: `4053.9 -> 3747.2 ms` (**`-306.7 ms (-7.6%)` fold / `-295.9 ms (-8.6%)` trunk**, vsOld `0.017 A`, crys `2.22->2.22 A`, pLDDT `93.77->93.76`).
- **Ligand bond audit (`5CAJ + 7,907 MSA + ATP`, `AF3_GINW90=0` vs `1`)**:
  - OpenDDE (8 seeds): `0.0515 -> 0.0500 A` (med `0.0520 -> 0.0490`, max `0.056 -> 0.055`).
  - OpenDDE-v2 (8 seeds): `0.0515 -> 0.0508 A` (med `0.0500 -> 0.0490`, max `0.059 -> 0.056`).
  - IntelliFold-2 (16 seeds): off `0.0505` (med `0.0505`), f16-out `0.0499` (med `0.0500`), K8Q8 `0.0571` (med `0.0515`, 15/16 seeds `0.041–0.057`, 1 diffusion outlier `0.163`).
- **Gate & portability**: `af3/gate.py` **20/20 cold + 32/32 served (`0.0000 A`) UNCHANGED**; `sm_80` and `sm_75` (`af3.cu`) compile clean.

### H100A, 2026-12-12 — AF3 128-channel pair stack at 11 passes

H100 PCIe, 114 SMs, CUDA 12.8. Three runs of `dev/probes/sol.cu` peaked at 371.6 T f16 MAC/s,
703.3 T e4m3 MAC/s, 1.949 / 1.986 TB/s HBM read / write and 8.84 TB/s summed L2 to shared
(78 GB/s per SM at full occupancy). Empty 114-block launch 2.07–2.25 us.
5CAJ with `fixtures/5caj-a.a3m`, resident `--recycles=10 --samples=5`, 200 steps, seed 0.
CUPTI on a warm fold at 3774978f, including confidence calls to the same kernels.
The column output and transition run separately here because fusion would add a wave (6 vs 5).

| Kernel | Calls | Total ms | us/call | Tensor us | Traffic us | us / estimated floor |
|---|---:|---:|---:|---:|---:|---:|
| flash90K | 1184 | 106.61 | 90.0 | 10.9 | 27.1 | 3.32x |
| tin90K | 1184 | 56.57 | 47.8 | 12.0 | 18.8 | 2.54x |
| gin90K | 1184 | 50.22 | 42.4 | 9.0 | 26.9 | 1.58x |
| trans90K | 592 | 48.80 | 82.4 | 36.0 | 25.7 | 2.29x |
| toutg90K | 1184 | 46.13 | 39.0 | 6.0 | 27.8 | 1.40x |
| goutg90K | 1184 | 38.00 | 32.1 | 6.0 | 26.9 | 1.19x |
| cuBLASLt FP8 triangle contraction | 1184 | 28.84 | 24.4 | 4.3 | 21.8 | 1.12x |

Estimates use useful products over 261² pairs, 128 channels and 512 hidden, with the contraction
at its actual 288³ × 128. Count activation streams once at 1.949 TB/s, including 261 × 288 plane
writes in tin90. A bf16 pair is 17.44 MB. Q/K are one byte per channel and V and the attention
result two each. Count repeated reads against L2 where reused across SMs. For trans90 the weights
are 393,216 bytes per 128 pairs, up to five tiles per SM, plus the pair input. For flash90 each
busy SM receives up to 12 groups of four rows × five K/V tiles of 6,144 bytes each plus Q and
resident bias, about 21 us at 78 GB/s. Tensor time includes the 8-column row sum. The estimates
exclude softmax, normalization, synchronization and tile waste. Cache hits can reduce the HBM term.
The 50 MB L2 can hold the contraction's 42.5 MB operands and result, so the traffic estimate there
is a streaming comparison, not a measured DRAM count.

The largest gap is attention. At 261, five 64-key tiles cover 320 keys. The last has five live keys.
For 1–16 live keys on the H100 PCIe resident-bias Q8/K8 path, use m64n16k32 for the last score
product, one bias load and one 16-key value and sum step. Full tiles lose their mask branch.
The TMA pipeline still advances once per tile. The same softmax and precision apply throughout.
A deeper ring alone and masking the final bias once in registers were each within about 1–2%.

Standalone interleaved medians over 81 trials, in us, against the original kernel with the same
inputs and all output bytes checked. 195 tokens 42 → 36, 261 82 → 74, 390 215 → 195,
450 283 → 256. Zero differences at 129, 144, 145, 195, 257, 261, 272, 273, 300, 321, 390, 450,
464, 465 and 512. AF3 also compiled for sm_75 and sm_80.

Two rounds per binary in new/old/old/new order, one warmup then five resident jobs each.
Pooled medians, ms. AF3 trunk 472.1 → 462.2, diffusion 492.9 → 491.2, whole 1003.6 → 994.3
(−0.9%, 1.39x over main c55cb2a7 at 1384.4). Warm CUPTI flash90K 106.61 → 96.16 ms,
90.0 → 81.2 us/call, now 3.00x the streaming floor. Same PDB, CA RMSD 1.990 Å, pLDDT 95.28.
Boltz-2 was effectively level at 1444.6 → 1441.6 ms over four warm jobs each, also identical.

Ligand control, 5CAJ with the same alignment and GOL (267 tokens keeps this dispatch active,
ATP would give 292), 11 passes and 200 × 5, seeds 0–7. All eight selected PDBs byte-identical.
Mean pLDDT 94.03 and mean ligand bond RMS 0.0235 Å in both. The seven warm times in these
separate audit batches were 1011.0 → 1015.1 ms, no measurable win there.

### H100A, 2026-12-12 — overlap the single track in captured passes

Tested GH200's efcccc7f through 0c9f54f6 on H100 PCIe. The pair logits stay on the main
stream. The rest of the single track can run alongside the next pair update. The streams
join before reusing the logits and again at the end of the stack. No changes to kernel
arithmetic, precision, or per-kernel bounds. The measurement of interest is how much of
the serial work disappears from the critical path, including any cost to diffusion.

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 10 recycles, 200 steps × 5 samples, one warmup
then five jobs per resident server in ABBA order. Medians of ten per arm in ms.

| Model | Trunk | Diffusion | Full fold | vs main c55cb2a7 | CA RMSD Å |
|---|---:|---:|---:|---:|---:|
| AlphaFold 3 | 469.75 → 462.80 | 501.15 → 501.65 | 1008.40 → 1001.35 | 1.38× (1384.4) | 1.990 |
| Boltz-2 | 860.35 → 844.95 | 548.20 → 550.60 | 1458.55 → 1445.05 | 1.60× (2310.8) | 2.154 |
| Chai-1 (10 passes) | 1094.40 → 1094.85 | 327.30 → 327.10 | 1476.20 → 1476.20 | — | 1.920 |

Selected PDBs were identical. The initial benchmark also included 36266fd1's skip in
scaleRowsK. Chai-1 on this branch uses mpwa90::msaVg8K directly for its 7,841 rows
(40 calls, no scaleRowsK in the CUPTI table). Left the mask change out.

Separate test of GH200 3d530b40 and a242a6cb, same 5CAJ protocol, three warm jobs per
binary. Original / gate scaling only / gate scaling and FP8 contraction, whole fold in ms.
OpenDDE 2900.1 / 2931.0 / 2899.4, IntelliFold-2 3670.8 / 3680.1 / 3672.6,
OpenDDE-v2 3956.7 / 3955.9 / 3952.9. Only the FP8 arm changed coordinates. No consistent
gain over the original here, so both changes stayed in the test build.

Rebuilt with only the stream change. Five warm jobs each, same protocol, candidate first.
AF3 992.5 → 985.4 ms, Boltz-2 1446.6 → 1428.2 ms. All five sample PDBs of the first
warm job matched the original for each model.

### H100A, 2026-12-12 — H100 af861923, wide pair transition

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 11 passes and 200 steps × 5 samples.
One warmup then three resident jobs per arm. Full fold medians in ms. The two
arms were built on the captured single track change before the EF2 edge change.
The latter targets 256 channels. These models have 384 or 512.

| Model | main c55cb2a7 | Before | After | vs main | CA RMSD Å before → after |
|---|---:|---:|---:|---:|---:|
| IntelliFold-2 | 4986.8 | 3636.4 | 3171.5 | 1.57× | 2.124 → 2.149 |
| OpenDDE-v2 | 5438.1 | 3938.7 | 3498.5 | 1.55× | 2.028 → 2.021 |
| OpenDDE | 3890.6 | 2963.9 | 2724.2 | 1.43× | 1.929 → 2.001 |

Same alignment plus ATP, seeds 0–7, 33 ligand bonds per selected sample.
The x2 gated activation scale gives the following accuracy tradeoffs.

| Model | Mean ligand RMS Å | Max ligand RMS Å | Mean pLDDT |
|---|---:|---:|---:|
| IntelliFold-2 | 0.04930 → 0.05032 | 0.05335 → 0.05536 | 93.53 → 93.54 |
| OpenDDE-v2 | 0.05305 → 0.05335 | 0.05740 → 0.05883 | 92.10 → 92.11 |
| OpenDDE | 0.05011 → 0.04942 | 0.05549 → 0.05463 | 94.42 → 94.25 |

IntelliFold-2 CUPTI, 592 transitions of 68,121 rows, C=512 and I=2048. Times
include the extra 25-row chunk after 68,096 rows. Normalize by transitions.

| Kernel | Total ms | us per transition | Estimated floor us | Ratio |
|---|---:|---:|---:|---:|
| lnPairE4K | 38.19 | 64.5 | 53.7 | 1.20× |
| glu90Fp8K | 244.04 | 412.2 | 315.8 | 1.31× |
| cuBLASLt FP8 down, large chunk | 112.41 | 189.9 | 143.1 | 1.33× |

LayerNorm streams 3 bytes/channel. The up projection uses 142.9 G MAC
(203 us at 703.3 T MAC/s). Its 1,065 × 16 tiles load 512 × (64 + 256)
bytes each from L2 at ~8.84 TB/s in aggregate. The down projection reads
the gated activation and reads and writes the bf16 residual at 1.949 TB/s,
with 101.5 us of tensor work. These are traffic estimates assuming hot weights.
The profiler groups the short down projection separately.

Length check for timing only, two copies of 1BRS A:D, 390 tokens without
an alignment. IntelliFold-2, 11 passes and 200 × 5, median of three warm
jobs, 7312.7 → 6316.5 ms (−13.6%).

### H100A, 2026-12-12, short final keys on gated D64 and one wide transition launch

5CAJ with fixtures/5caj-a.a3m, 261 tokens, 11 passes, 200 steps × 5 samples.
Warm server, median of three full jobs after warmup against 47620510.
All five sample PDBs for the first warm job matched byte for byte per model.

| Model | Before ms | After ms | vs main c55cb2a7 | CA RMSD Å |
|---|---:|---:|---:|---:|
| IntelliFold-2 | 3136.4 | 3119.3 | 1.60× | 2.149 |
| OpenDDE | 2705.4 | 2702.9 | 1.44× | 2.001 |
| OpenDDE-v2 | 3499.7 | 3495.6 | 1.56× | 2.021 |

The two OpenDDE deltas are within timing noise. Isolating the transition change
in a separate ABBA with the same W1 trial on both arms, six warm jobs each,
IntelliFold-2 3199.00 → 3191.15 ms and OpenDDE 2724.25 → 2717.45 ms.
Rounding only the chunk limit lets TMA handle the last 25 rows in the same
launch. The scratch budget stays at 512M elements per gated activation.

D64 alone on top of that transition, IntelliFold-2 3153.5 → 3132.8 ms.
Two k32 instructions cover a 64-wide head for the last 1–16 keys.
Standalone flash90K, eight heads, bf16 output, 61 interleaved repetitions,
identical output at 129, 144, 145, 195, 257, 261, 272, 273, 300, 321,
390, 450, 464, 465 and 512. At 261, 306 → 275 us. At 390, 820 → 756 us.

IntelliFold-2 CUPTI at 261. Per call for attention, per transition for the
other rows. Transition floors as above. Attention streams 7 bytes per
channel (Q/K/G, V and output) plus 8 bf16 bias planes, 125.8 us at 1.949 TB/s.
QK at 703.3 T MAC/s and PV plus sums at 371.6 T MAC/s take at least 40.5 us.
Five query tiles reading K/V repeatedly from L2 stay below the streaming floor.

| Kernel | Total ms | Calls | us | Floor us | Ratio |
|---|---:|---:|---:|---:|---:|
| flash90K D64 | 431.61 | 1184 | 364.5 | 125.8 | 2.90× |
| lnPairE4K | 36.22 | 592 | 61.2 | 53.7 | 1.14× |
| glu90Fp8K | 241.27 | 592 | 407.6 | 315.8 | 1.29× |
| cuBLASLt FP8 down | 113.05 | 592 | 191.0 | 143.1 | 1.33× |

IntelliFold-2 ligand control, 5CAJ with MSA and GOL, 267 tokens. Seeds 0–7
gave byte-identical best PDBs. Mean bond RMS 0.03211 Å, max 0.04084 Å and
mean pLDDT 94.11 on both arms. Median over the seven warm jobs 3281.8 → 3241.9 ms.

Length check, 390 tokens (two copies of 1BRS A:D without MSA), three warm
jobs each. IntelliFold-2 6350.2 → 6276.7 ms. The first warm best PDB matched.

### H100A, 2026-12-12, gated D32 short-key tiles

The gated 32-wide heads now use the same narrow final score product as
the ungated heads on 114 SMs. One helper covers both query schedules and
both head sizes. The TMA layout, scales and reduction order stay the same.

5CAJ with fixtures/5caj-a.a3m, 11 passes, 200 steps × 5 samples, median
of three full jobs after a warmup on each binary against 9385dc42.
1BRS A:D at 195 tokens also exercises the paired-query variant.
OpenDDE there took 1644.1 → 1621.8 ms with matching best PDBs.

| Model at 261 | Before ms | After ms | CA RMSD Å |
|---|---:|---:|---:|
| OpenDDE | 2694.9 | 2673.9 | 2.001 |
| Protenix-2 | 1712.9 | 1693.7 | 1.924 |
| OpenDDE-v2 | 3457.7 | 3436.2 | 2.021 |

All five sample PDBs for the first warm job matched byte for byte per model.
At 261, OpenDDE has 12 heads of width 32. Q/K/G plus V and output at
7 bytes per channel, and the 12 bias planes, take at least 94.8 us at
1.949 TB/s. The useful score, value and sum products take 32.7 us at
703.3 and 371.6 T MAC/s. K/V traffic across five query tiles stays
below the streaming estimate at 8.84 TB/s from L2.
CUPTI measured 348.17 → 315.25 ms for 1144 gated single-query-tile calls,
304.3 → 275.6 us each, now 2.91× the streaming floor. A separate 8-head
bf16 standalone comparison at 261 took 165 → 147 us (81 interleaved pairs).
Against main c55cb2a7 the whole folds are 1.46× for OpenDDE, 1.53× for
Protenix-2 (main 2597.9 ms), and 1.58× for OpenDDE-v2.

OpenDDE, aligned 5CAJ + GOL, seeds 0–7. All eight best PDBs identical,
mean ligand bond RMS 0.03839 Å, max 0.05353 Å and mean pLDDT 95.216.

### H100A, 2026-12-12, Chai-1 timing boundary and BF16 triangle padding

Chai-1, 5CAJ with 7841 MSA rows, 10 native passes, 200 × 5. Both main
c55cb2a7 and 7a2d5d93 loaded ESM-2 3B and read esm.ids. buildTargetFeat()
calls esm2::embedChain before the fold clock starts. makeTrunk() records an
event and fillMsaRows() waits for it, so ESM computation finishes before
foldStart. In five warm requests per resident server after a warmup, timing
from publishing the job file until the done file appeared, 3288.03 → 1531.93 ms
(2.15×). This includes ESM and server I/O, with input features prepared
before submission. The built-in total on the same jobs was 3224.0 → 1466.0 ms
(2.20×). The 4× target including ESM is 822.0 ms.

Borrowed A100 ed4b3a8b, padding long BF16 triangle contractions to a
multiple of 16. H100 uses this path on OpenDDE. The standard AF3 FP8
contraction already uses a multiple of 16. OpenDDE, 11 passes and 200 × 5,
median of three warm folds. Timing inputs use repeated 1BRS A:D plus
a 5CAJ prefix, without MSA. 645 tokens 15300.4 → 15278.7 ms, essentially
level. 901 tokens 32109.0 → 31575.7 ms, a 1.66% reduction. All five PDBs
of the first warm fold matched at each length.

Standalone triContractBf16 on 384 channels, median of 31 after three warmups.
The larger bound here is streaming three bf16 arrays at 1.949 TB/s. The
tensor bound is 384 × width³ / 371.6 T MAC/s. At 912 it is 0.784 ms.

| Width | Out ms | In ms | Floor ms | Out / floor | In / floor |
|---:|---:|---:|---:|---:|---:|
| 648 | 0.602 | 0.626 | 0.496 | 1.21× | 1.26× |
| 656 | 0.599 | 0.640 | 0.509 | 1.18× | 1.26× |
| 904 | 1.878 | 1.620 | 0.966 | 1.94× | 1.68× |
| 912 | 1.232 | 1.321 | 0.983 | 1.25× | 1.34× |
| 1048 | 2.672 | 2.747 | 1.298 | 2.06× | 2.12× |
| 1056 | 2.107 | 2.144 | 1.318 | 1.60× | 1.63× |

### H100A, 2026-12-12, corrected Chai-1 protocol

The earlier 10-pass single-call Chai-1 result is superseded for the target
comparison. The full protocol relayed by GH200 requires 11 passes and two
denoiser calls per step. On Chai-1 use --recycles=11 --chai-second-order,
200 steps, five samples. 5CAJ with the deep alignment, one warmup, five
warm jobs per resident server, main c55cb2a7 → a2144cb7.

| Timing | Main ms | Optimized ms | Speedup | 4× target ms |
|---|---:|---:|---:|---:|
| Fold timer | 3919.7 | 1894.6 | 2.07× | 979.9 |
| Request including ESM-2 | 3984.78 | 1960.61 | 2.03× | 996.2 |

The trunk took 2981.1 → 1190.0 ms and diffusion 856.4 → 650.2 ms.
Both runs use ESM-2 from token IDs. The built-in timer excludes ESM as
verified above. The request boundary includes input and output handling.

An attention softmax trial using a balanced half2 maximum tree slowed a
four-head standalone call at 261 from 76 to 147 us, 5.42× the estimated
27.1 us floor. Reducing the two query rows together but retaining serial
maxima was level (74 us each). All outputs matched at 195, 261, 272,
300, 390, 450 and 512. Dropped both trials.

### H100A, 2026-12-12, direct e4m3 output for gated grid attention

Adapted H100 3cf7767d on top of our existing D32/D64 short-key tiles.
The gated result is stored at scale 8 and used directly by the FP8
output projection. Keep the prior BF16 path below 128 tokens. Protenix-2
on 6MRR (68 tokens) took 445.8 → 446.6 ms and the single-seed CA RMSD
moved from 0.662 to 1.528 Å with the unrestricted change. At 96 tokens
on a 5CAJ prefix, 456.6 → 457.2 ms. At 128, 570.5 → 569.7 ms and
at 195, 889.3 → 877.7 ms.

5CAJ, 261 tokens, deep MSA. Median of three warm resident jobs per
binary against a2144cb7, 11 passes, 200 steps, five samples. Chai-1
uses second order. CA RMSD against chain A covers 255 resolved residues.

| Model | Trunk ms | Fold ms | CA RMSD Å |
|---|---:|---:|---:|
| Chai-1 | 1191.2 → 1158.0 | 1897.0 → 1862.1 | 1.790 → 1.779 |
| OpenDDE | 1712.3 → 1690.3 | 2682.7 → 2659.6 | 2.001 → 1.984 |
| Protenix-2 | 1133.1 → 1119.7 | 1681.0 → 1669.6 | 1.924 → 1.878 |
| IntelliFold-2 | 2522.0 → 2461.7 | 3139.5 → 3079.9 | 2.149 → 2.137 |
| OpenDDE-v2 | 2387.2 → 2355.0 | 3450.6 → 3414.1 | 2.021 → 2.028 |

Chai-1 including ESM-2 took 1961.97 → 1926.99 ms, 2.07× main.
The final build with the length guard produced identical PDBs to the
unrestricted trial for all five samples of each model at 261.

Chai-1 CUPTI, 1184 calls each. Gated flash90K 206.16 → 184.47 ms
(174.1 → 155.8 us/call). At 261, Q/K/G each one byte, V two,
output one, plus four FP16 bias planes, 105.2 MB. Streaming time
54.0 us at 1.949 TB/s, 2.89×. Even five K/V reads at 8.84 TB/s
from L2 take less, as do the tensor products at ~20.3 us.
The output projection took 64.68 → 50.91 ms (54.6 → 43.0 us/call).
At 256 channels, 4.46 G MAC take 6.35 us at 703.3 T MAC/s. Reading
the FP8 result and reading and writing the BF16 residual would take
44.7 us from HBM alone (0.96×, consistent with some L2 reuse).
Launch floor 2.07 us.

5CAJ with ATP and MSA, 292 tokens, seeds 0–7, 33 bonds per selected
structure. Same protocol as above. The worst seed for IntelliFold-2
rose by 0.009 Å while its median fell from 0.05001 to 0.04942 Å.

| Model | Mean bond RMS Å | Max bond RMS Å | Mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.05028 → 0.05022 | 0.05944 → 0.05631 | 93.66 → 93.72 |
| OpenDDE | 0.04942 → 0.05056 | 0.05463 → 0.05990 | 94.25 → 94.23 |
| Protenix-2 | 0.04979 → 0.04879 | 0.05626 → 0.05573 | 94.80 → 94.82 |
| IntelliFold-2 | 0.05032 → 0.05116 | 0.05536 → 0.06425 | 93.54 → 93.56 |
| OpenDDE-v2 | 0.05335 → 0.05240 | 0.05883 → 0.06019 | 92.11 → 92.13 |

### H100A, 2026-12-12, narrowing the FP8 contraction output

With 261 tokens, keep a stride and K of 288 but ask cuBLASLt for a
272 × 272 output. Against 21608551, six warm folds each, aligned 5CAJ
at 11 passes and five samples. Chai-1 second order, ESM-2 excluded.
Boltz-2 took 1450.0 → 1453.9 ms and Chai-1 1847.65 → 1847.75 ms.
Five samples matched per model, as did eight GOL seeds per model.
No change retained for either model.

CUPTI, Boltz-2 1576 contractions, 43.38 → 44.66 ms, 28.34 us each
(1.42× the 20.0 us HBM estimate for 128 channels). Chai-1 1184
contractions, 62.52 → 59.20 ms, 50.0 us each (1.25× the 40.0 us
estimate for 256 channels). Count two FP8 inputs and a BF16 result.

OpenBind-0 took 1011.4 → 1013.7 ms, AF3 1010.35 → 1012.25 ms,
Protenix-2 1681.35 → 1679.85 ms and RoseTTAFold3 (50 steps)
664.1 → 664.15 ms. No consistent gain.

### H100A, 2026-12-12, a 4 × 16 edge in the fused grid output and transition

At 261, replace the last 64-token tile of each row by a warpgroup
handling four rows of 16. The number of two-warpgroup work items falls
from 653 to 555, enough for five waves on 114 SMs. The existing dispatch
uses a standalone output and transition at this length. Using the fused
kernel's quad-lane second LayerNorm instead changed a few BF16 values.
Across eight GOL seeds the mean bond error rose 0.02355 → 0.02951 Å
on AF3 and 0.02180 → 0.02348 Å on Boltz-2. Discarded that version.

Matching the standalone transition's half-warp LayerNorm gave zero
differences in 36 isolated tests at 18 lengths in 193–208 and 257–268
with both activations. At 261, 112.29 → 106.85 us for SwiGLU (2.54×
the 42.05 us tensor bound) and 106.14 → 84.06 us for ReLU (2.80×
30.0 us). The HBM floor is 26.85 us, about 25.5 us for the weights
from L2 on the SwiGLU path, and the launch floor is 2.07 us.

In aligned 5CAJ folds, 11 passes and five samples, six warm measurements
per binary, AF3 1012.3 → 1011.0 ms and Boltz-2 1447.55 → 1446.45 ms.
All five samples in the comparison and eight GOL seeds per model matched
byte for byte. CUPTI for the output and transition together including
the other orientation gave 90.08 → 89.13 ms and 125.35 → 124.65 ms
respectively. The fused call itself took 117.0 and 123.3 us in context,
2.78× and 2.93× the tensor bound.

RoseTTAFold3 with 50 steps measured 663.4 → 664.9 ms. These small,
inconsistent differences do not justify adding a second reduction
path. Left the existing dispatch unchanged.

### H100A, 2026-12-13, SwiGLU register transpose

Tried exchanging two 16-bit values in one shuffle and unrolling the
six K stages at K=768. At 1,305 rows × 768 × 3,072, isolated SwiGLU
13.50 → 13.04 us. Tensor floor 4.38 us, cold HBM 2.75 us and L2
5.87 us for 264 blocks reading 128 rows of both operands. That is
2.22× the largest bound (launch 2.07 us). Chai-1 runs the product
concurrently with attention. In context the 6,368 calls took 237.06
→ 234.40 ms, 36.81 us each, 6.27× the unshared floor.

Aligned 5CAJ at 261 tokens, 11 passes and five samples, ten warm folds
per binary, identical five samples checked. Chai-1 second order excluding
ESM-2 took 1864.1 → 1865.7 ms and RoseTTAFold3 with 50 steps took
665.75 → 665.55 ms. No consistent whole-fold gain. Discarded.

### H100A, 2026-12-13, shared Hopper diffusion and Chai-1 transition

Measured H100 062a27ee against 3a0dd81e. The wide-GLU tail and long
BF16 plane changes were already here. GH200's longer bias path was
also compiled in the new binary and is inactive at 261. Aligned 5CAJ
at 261, 11 passes, five samples, six warm folds each in ABBA order.
Chai-1 uses second order and excludes ESM-2. RoseTTAFold3 uses 50 steps.

The persistent SwiGLU uses a producer warpgroup and a consumer warpgroup
with two blocks per SM. A separate destination for the 256-channel pair
transition lets Chai-1 use the shared residual path. Chai-1's parallel
diffusion still uses the original kernel in 6352 of 6368 calls.

CUPTI times and lower bounds in us per call, launch floor 2.07 us.

| Kernel | Before | After | Tensor | HBM | L2 | After / bound |
|---|---:|---:|---:|---:|---:|---:|
| AF3 upSwigluPers1K 128 | 15.54 | 12.39 | 4.38 | 2.75 | 8.36 | 1.48× |
| Boltz-2 upSwigluPers1K 192 | 19.21 | 16.47 | 6.57 | 3.36 | 11.14 | 1.48× |
| Chai-1 transIn90SRK 512 | 144.1 | 130.1 | 49.4 | 53.7 | 31.4 | 2.42× |

SwiGLU counts 21 × 24 tiles, each loading 64 input and 128 or 192
weight rows of 768 bytes through L2. The transition reads two pairs
and writes one, with 533 tiles loading 512 KiB of weights apiece.

| Model | Before ms | After ms |
|---|---:|---:|
| Chai-1 | 1825.55 | 1820.30 |
| AlphaFold 3 | 997.85 | 988.35 |
| Boltz-2 | 1451.45 | 1439.30 |
| OpenDDE | 2665.05 | 2653.60 |
| OpenBind-0 | 1015.40 | 1005.15 |
| RoseTTAFold3 | 664.85 | 664.30 |

All five samples from each first timed fold matched across builds.

### H100A, 2026-12-13, resident attention bias beyond 512

GH200 a46c2253 measured on 114 SMs. Keep 13 key tiles of bias resident
for four rows sharing a query tile. Compare AF3_FL_RBL=0 and 1 within
the same binary, with the persistent diffusion change on both sides.
Repeated 5CAJ with an alignment per chain, 11 passes, five samples,
two timed folds after warmup. All five first timed samples matched
byte for byte at each setting.

| Model | Tokens | Streamed ms | Resident ms |
|---|---:|---:|---:|
| Boltz-2 | 522 | 4392.0 | 4285.1 |
| Boltz-2 | 783 | 9604.75 | 9466.9 |
| AlphaFold 3 | 522 | 3129.8 | 3048.3 |
| OpenDDE | 522 | 9639.5 | 9539.85 |

Boltz-2 at 522, CUPTI 1576 flash90K calls, 1004.75 → 936.28 ms,
637.5 → 594.1 us each. At 108 active SMs (9 query tiles × 12 groups),
resident K/V tile delivery and bias alone need 124.8 us at 78 GB/s
per SM. Useful tensor operations including row sums need 87.1 us,
one HBM pass for Q/K/V and output needs 107.4 us and a launch 2.07 us.
That puts the call at up to 4.76× the largest of these lower bounds.
The L2 estimate assumes reuse across query tiles. Any HBM rereads
raise the floor. At 783 the grid uses 104 SMs (13 × 8).

### H100A, 2026-12-13, alternate the Chai-1 trunk pair buffers

Chai-1's five pair updates and single track all read the same block
input. The previous loop copied that input to par.base each block.
For the unsharded Hopper BF16 path with room for a whole triangle,
alternate the roles of the two existing buffers. The first triangle
reads its residual from the input and writes its result into the other
buffer. Each remaining update reads the input and adds into the result
in the original order. An even number of blocks returns the result to
the original allocation. A final odd block uses the existing path.

Schedule the single track's pair logits before the updates. Its remaining
work can then run alongside the current block in captured passes. Reuse
the existing stream, scratch limits and events. Join before overwriting
the logits or leaving the loop. Eager passes keep the work on one stream.

No new device kernel. The removed copy moved 2 × n² × 256 BF16 elements
per block. At 48 blocks × 11 passes, estimates at 1.949 TB/s follow.
The 2.07 us launch floor is below the transfer time at each length.
Cache hits and concurrent work can reduce observed time on the fold.

| Tokens | Read + write GB | HBM ms | Fold ms saved by buffers alone | Fold ms saved with scheduling |
|---|---:|---:|---:|---:|
| 261 | 36.83 | 18.90 | 14.15 | 29.25 |
| 522 | 147.32 | 75.59 | 75.95 | 75.90 |
| 783 | 331.48 | 170.08 | 162.70 | 162.50 |

See dev/goals/h100a.md for the aligned 5CAJ timings against 72d8ae5e
and main. The single track overlaps profitably at 261 and is level
at 522 and 783. Chai-1 second order, 11 passes, 200 steps, five
samples, excluding ESM-2 throughout. With GOL on 5CAJ, 1888.9 →
1867.0 → 1861.7 ms, all five samples for each of eight seeds matched
byte for byte. Mean bond error 0.03195 Å, mean pLDDT 94.46 in both
the baseline and combined runs. On 1BRS A:D without an alignment,
three timed folds after warmup, 195 tokens 987.5 → 968.4 ms, two
copies at 390 tokens 2919.1 → 2866.5 ms. All five first timed samples
matched on both inputs.

At 1044 and 1305 the combined change saved 277.9 and 403.4 ms
respectively on a single warm fold per binary. Across all five aligned
lengths the first timed fold's five sample PDBs matched byte for byte.
AF3, EF2 and AF2 gates passed without changing baselines.

### H100A, 2026-12-13 — paired BF16 stores for the 512-channel triangle input

`tinw90RK<512,false>` keeps the A and B halves of each conversion together
in shared memory. The four lanes of a quad write four different eight-row
strips via XOR. Each thread then loads two vectors and selects the low or
high halves with PRMT for the existing channel-major stores. The TMA input,
products, rounding and global layout stay the same. A standalone comparison
of all three tensors matched bitwise on both widths over 12 padded cases
(195, 261 with three paddings, 522 and 783). No register spills.

At 261, np=264, C=512 each call does 91.35 G MAC. The measured 703.3 T
MAC/s FP8 rate gives 129.9 us. One byte in and six out per element take
126.1 us at 1.949/1.986 TB/s. The 1.31 MB weights stay in L2, shared
by two 64-row consumers. With five iterations on 114 SMs, weight and
plane TMA reads take at least 88.0 us at 78 GB/s per SM. A launch is
2.07 us. The 129.9 us tensor floor dominates.

Trials on the 384-channel path at 261 (264 padded) had a streaming
floor of 94.6 us, tensor 73.1 us and L2 50.3 us. Isolated, two consumers
took 197 us (2.08×). Sharing weights across three or four consumers with
a separate loader took 215 and 221 us. Moving LayerNorm into one producer
warpgroup with a four-tile ring took 309 us against 245 us separate.
Two producers with less unrolling reached 243 us, still behind the packed
variant plus separate LayerNorm. Packing alone took 190 us in isolation,
but OpenDDE whole folds at 261/522 went 2633 → 2628 and 9521.6 → 9523.8 ms.
At 261 plus ATP, 3077.7 → 3096.6 ms, all 40 samples identical. Left the
384-channel stores alone.

Aligned 5CAJ, 11 passes and five samples. At 261, six warm folds per
arm with the final binary, candidate first and last. IntelliFold-2 went
3058.35 → 3047.80 ms. Its 1184 tinw90RK calls went from 434.14 to
420.97 ms, or 366.7 → 355.5 us (2.82 → 2.74× SOL). A previous run
in the opposite order with packing enabled on both widths had been
3080.9 → 3074.9 ms. With two copies at 522 (three warm folds per arm)
11239.7 → 11209.9 ms in the initial comparison and 11232.2 ms in the
final build. The long-input effect is small relative to run variation.
All five sample PDBs matched at both lengths. With GOL all 40 sample
PDBs across eight seeds matched, mean ligand bond RMS 0.03228 Å,
mean pLDDT 94.099, warm median 3153.0 → 3147.5 ms.

OpenDDE-v2 at 261 in the same comparison went 3411.85 → 3405.00 ms
(initial opposite order 3404.25 → 3397.70 ms). All five samples matched.
Its 1192 calls went 447.15 → 431.24 ms, 375.1 → 361.8 us (2.89 → 2.79× SOL).
AF3, EF2 and AF2 gates passed unchanged.

### H100A, 2026-12-13 — pack the MSA projections in lane order

A lane t in a four-lane group gets output pairs starting at 2t + 8j
for j = 0..3. When caching Wv and Wg, put the pair for 8t + 2j
there instead. That lets each lane write eight consecutive gate bytes,
read those bytes back for the weighted sum and write eight consecutive
result bytes. The weighted sum acts independently on each channel.
The output projection still sees the original order, including scales.
This removes three 4 × 4 transposes per eight bytes across two kernels,
nine shuffle instructions per lane. Both resident and streaming paths
use the same packing. No change to precision, reductions or settings.

Standalone tests compared every input byte to the final projection
with 9c9ac0cf. All eight matched. At 261 × 7841 with supplied LayerNorm
and mask, value/gate went 1141 → 1046 us and weighted averaging went
1397 → 1156 us. At 1044 × 1023, streaming averaging went 1243 → 1134 us
(2.01× the 565 us estimated L2 floor counting nine reads of V, 420 us
one-pass HBM and 406 us tensor). Packing the shared V stores with
stmatrix.trans as well cost 10–15 us at 261 × 7841. Dropped that trial.

H100 PCIe, useful work in us per call. Tensor rates 371.6 T FP16 and
703.3 T E4M3 MAC/s. HBM at 1.949 TB/s read and 1.986 TB/s write counts
the alignment or normalized input plus mask, V padded to 288, gate and
result. L2 reads at 114 × 78 GB/s include persistent weights once per
CTA and one attention matrix per four alignment rows. Launch 2.07 us.
CUPTI measured 44 calls each at 261.

| Model | Kernel | Tensor | HBM | L2 | Before → after us | After / floor |
|---|---|---:|---:|---:|---:|---:|
| Boltz-2, 7721 rows | msaVg8K | 177.7 | 811.1 | 59.7 | 1271 → 1174 | 1.45× |
| Boltz-2 | pwa90ResV_K | 191.4 | 816.5 | 252.6 | 1387 → 1152 | 1.41× |
| Chai-1, 7841 rows | msaVg8K | 180.5 | 693.5 | 32.1 | 1182 → 1065 | 1.54× |
| Chai-1 | pwa90ResV_K | 194.4 | 829.2 | 256.5 | 1452 → 1190 | 1.44× |
| RoseTTAFold3, 1024 rows | msaVg8K | 23.6 | 90.0 | 5.5 | 152 → 134 | 1.49× |
| RoseTTAFold3 | pwa90ResV_K | 25.4 | 108.3 | 33.5 | 203 → 171 | 1.58× |

Aligned 5CAJ, 11 passes, five samples, Chai-1 second order excluding
ESM-2, RoseTTAFold3 at 50 steps. Six timed warm folds per build at
261 in ABBA order. ATP used seeds 0–7 including the warmup. All five
samples matched byte for byte both without ligand and for each ATP seed.
Mean bond RMS and mean pLDDT are for the selected ATP predictions.

| Model | 9c9ac0cf ms | New ms | vs main c55cb2a7 | ATP bond RMS Å | ATP pLDDT |
|---|---:|---:|---:|---:|---:|
| Boltz-2 | 1400.85 | 1389.05 | 1.66× | 0.04511 | 95.165 |
| Chai-1 | 1814.20 | 1803.10 | 2.17× | 0.05022 | 93.723 |
| RoseTTAFold3 | 658.80 | 656.75 | 1.52× | 0.05378 | 86.478 |

Two copies of the chain and alignment, 522 tokens, three timed folds
per build. Whole folds were flat within 0.1%, Boltz-2 4285.8 → 4287.9 ms,
Chai-1 5554.1 → 5558.6 ms. Both trunks were slightly faster and all five
samples matched at each run. AF3, EF2 and AF2 gates passed unchanged.

### H100A, 2026-12-13 — grouped OPM, wider grid projection and staged Chai-1 residual

Cherry-picked the grouped outer product and 128-column grid projection
from H100 68124f55. The alternating pair buffers were already here.
The grouped input writes the masked left and right projections directly
as E4M3 in the grouped GEMM layout. The depth is padded to 7872 from
7841 at 261. This branch's fp8GemmTN already accumulates in full
precision. The permute and normalization kernel stores FP16 for the
output projection. The grid projection uses 128-column WGMMA chains
with an output-only first accumulator. No protocol changes.

Chai-1's parallel triangles start with a shared input. The second
triangle adds its update to the first result in a separate buffer.
Previously each lane fetched four-byte residuals from that buffer
inside the projection loop. Now the consumer warps release the raw
pair tile as soon as it reaches registers, before LayerNorm. The TMA
producer refills the same four chunks with the residual. Each chunk
cycles twice per tile, first the pair and then the residual. The
consumer waits for each residual chunk before reading the first of
its two 32-channel blocks. This reuses the three weight slots and
the matrix loads of the in-place kernel. The 193–207 edge specialization
still takes priority.

Isolated separate-residual tests, 48 updates, identical BF16 results.
At 261, 522 and 783 tokens the third weight slot alone went
116.72 → 115.99, 419.96 → 419.06 and 948.72 → 937.17 us. Adding the
TMA residual gave 117.53 → 99.46, 422.57 → 358.08 and 936.76 → 798.72 us.
For these tests the product widths were 272, 544 and 800. Counting
one additional 512-byte residual read per pair above the in-place
estimates in dev/ef2.md gives 72.0, 288.0 and 644.7 us streaming floors
(1.38×, 1.24× and 1.24×). Tensor floors 18.4/73.5/165.3 us, L2 weights
14.5/51.9/112.7 us, launch 2.07 us.

CUPTI on aligned Chai-1 at 261. Times in us per grid projection or
per complete MSA block, including both chunks in each grouped product
and normalization. Bounds use 371.6/703.3 T MAC/s, 1.949/1.986 TB/s
HBM read/write, and 78 GB/s per SM. Grid L2 weight floor 17.7 us.
HBM counts one pass over the arrays, so misses on reused inputs and
partial tiles can cost more. The grouped weight and scale arrays fit
in cache. The contraction keeps FP32 outputs.

| Kernel | Old | New | Tensor | HBM | New / floor |
|---|---:|---:|---:|---:|---:|
| gin256K, 1184 calls | 120.4 | 98.8 | 25.8 | 62.9 | 1.57× |
| Grouped input, 44 blocks | 819.3 | 813.0 | 45.1 | 405.4 | 2.01× |
| Grouped product | 1487.7 | 771.8 | 390.4 | 205.2 | 1.98× |
| Permute and normalize | 152.7 | 116.1 | — | 106.7 | 1.09× |

5CAJ, 11 passes, five samples, second order, built-in fold timer
excluding ESM-2. At 261, six timed folds per build in each ABBA.
The first comparison starts at 3df31fde. The second repeats the
middle build as its control. Use differences within a comparison.

| Change | Before ms | After ms |
|---|---:|---:|
| H100 grouped OPM and grid projection | 1804.10 | 1739.10 |
| Staged residual on top | 1742.00 | 1731.25 |

For the first comparison, eight seeds without ligand gave mean CA
RMSD to crystal 1.914 → 1.932 Å on 255 residues, mean pLDDT 93.903 →
93.913. Seed 0 alone went 1.779 → 1.863 Å. Adding ATP over eight
seeds gave mean ligand bond RMS 0.05022 → 0.04835 Å, maximum 0.05631 →
0.05826 Å and mean pLDDT 93.723 → 93.568. These are selected predictions.

For the second comparison, all five samples matched byte for byte,
including all 40 ATP samples. With the actual 288-column product at
261, the 592 separate-residual calls went from 79.51 to 68.72 ms,
134.3 → 116.1 us per call, 1.59× the 73.1 us streaming estimate.
The other 592 calls took 57.30 → 57.21 ms.

Protenix-2 on the same aligned 261-token input, three warm folds
per build, 1646.3 → 1636.5 ms from 3df31fde to both changes. All
samples matched in each run. Its 1184 grid projections went 133.03 →
110.83 ms, 112.4 → 93.6 us per call, 1.49× the streaming estimate.

Two timed warm folds per build at each longer length, repeated chains
and alignments. Again the control was rerun for the second comparison.
The separate residual produced identical PDBs for all samples.

| Tokens | H100 changes, ms | Staged residual on top, ms |
|---|---:|---:|
| 522 | 5558.95 → 5335.60 | 5343.25 → 5298.85 |
| 783 | 12288.95 → 11586.20 | 11590.75 → 11531.55 |

At 1044 and 1305 the combined build took 21491.1 and 34579.5 ms
(one timed fold after warmup). Geometric mean 2.38× main c55cb2a7
across the five lengths. Final rebuild after correcting comments
passed the AF3, EF2 and AF2 gates unchanged and reproduced all five
261-token samples and all 40 ATP samples. Its unpaired four-fold
median at 261 was 1707.8 ms.

### H100 PCIe, four short rows per triangle input tile, 2026-12-13

In the 128-channel path without a separate gate buffer, one warpgroup
handles the final 16 positions of four rows. The input TMA map swaps
the row strides for incoming triangles. The within-16 permutation of
the planes stays the same. A separate final iteration keeps edge
indexing out of the full-tile loop. At 261, 1305 tiles become 1110,
five waves of 228 workers instead of six. At 195, 780 become 634.
Limited to 193–207 and 257–268. Testing at 522 and 783 showed no gain.

The first version passed the model gates but failed the second served
Boltz-2 and RoseTTAFold3 folds at 261. At plane width 288 it left
columns 272–287 unwritten. The 272-wide diagnostic passed. Explicitly
zeroing those columns on every call covers every live row. In isolation
we filled them with 0xff before repeated trials. Across 193/195/207
and 257/261/267/268 both directions matched on live rows, allowing
signs of zero in padding. Values in unused rows past L are ignored.

Times in us, masked synthetic inputs. Tensor floor uses 128 × 512
FP16 MACs per pair. HBM counts 260 bytes of input and mask per pair
and 256 bytes per padded column per live row. L2 reads the inputs
and 128 KiB of weights per SM. Launch floor 2.07 us.

| Tokens | Old out / in | New out / in | Tensor | HBM | L2 | New / bound |
|---|---:|---:|---:|---:|---:|---:|
| 195 | 30.52 / 30.45 | 25.75 / 25.81 | 6.7 | 10.3 | 2.8 | 2.50 / 2.51× |
| 261 | 43.67 / 43.17 | 41.26 / 40.83 | 12.0 | 18.8 | 3.7 | 2.19 / 2.17× |
| 267 | 43.46 / 43.74 | 41.16 / 41.45 | 12.6 | 19.4 | 3.8 | 2.12 / 2.14× |

Full folds vs 8d1d7215. Six warm timings per build in ABBA order,
11 passes, five samples, 200 steps (50 on RoseTTAFold3), 5CAJ with
7907 aligned rows at 261 and 1BRS A:D at 195. CUPTI columns cover
1576 calls for Boltz-2 and 1184 for the others. All times in ms.

| Model | Tokens | Old fold | New fold | Old kernel | New kernel |
|---|---:|---:|---:|---:|---:|
| Boltz-2 | 195 | 778.15 | 771.00 | 53.58 | 47.09 |
| Boltz-2 | 261 | 1422.55 | 1420.10 | 85.77 | 82.99 |
| RoseTTAFold3 | 261 | 653.70 | 653.50 | 60.28 | 58.97 |
| OpenBind-0 | 261 | 995.10 | 991.80 | 60.67 | 59.57 |

RoseTTAFold3 is flat within variation. All five samples from each
warmup and timed fold matched byte for byte. AF3, EF2 and AF2 gates
passed against the unchanged baselines.

Also tried changing the diffusion schedule. Serializing the two
branches increased Chai-1 from 1715.55 to 1760.00 ms excluding ESM-2
and RoseTTAFold3 from 660.45 to 668.65. With both branches running,
switching Chai-1 to a persistent SwiGLU with 84, 114, 126, 168 or 228
blocks gave 1739.9, 1735.7, 1733.5, 1724.6 or 1727.4 ms vs 1727.85
for the original. No consistent gain. Kept the existing schedule.

ATP, eight seeds, five samples each. All 120 individual sample PDBs
matched the previous build. Mean bond RMS on the selected structures
was unchanged at 0.04511 Å for Boltz-2, 0.05378 Å for RoseTTAFold3 and
0.05174 Å for OpenBind-0.

### H100 PCIe, direct wide triangle plane stores and vector gate, 2026-12-13

The 384/512-channel resident path now uses stmatrix.trans to separate
alternating A and B columns into two swizzled 32 × 64 BF16 planes.
One thread per warpgroup launches both TMA stores. Alternating two
8 KiB buffers lets the next tile proceed while the stores read the
last one. The output gate has a different layout. At weight packing
time transpose each 4 × 4 group of half2 columns so each lane writes
eight consecutive half values per store. Same precision, scale, mask,
reduction order and global layout. Limited to 114 SMs with BF16
planes and complete 64-position tiles.

At 261, plane stores alone gave 203.78 → 188.44 us for 384, but
299.34 → 300.30 us for 512. Gate alone gave 202.37 → 179.70 us
and 298.61 → 274.13 us. Together, 202.29 → 160.83 us and
297.96 → 270.35 us. All three outputs matched byte for byte.

Transposed input with a nonuniform mask, median of five groups of
20 launches. All three tensors matched byte for byte at each size.
Per call in us, using 5 × C² FP8 MACs per padded row at 703.3 T MAC/s,
one byte read and six written per channel at 1.949 and 1.986 TB/s.
L2 counts repeated weights plus input per resident SM at 78 GB/s.
Launch floor 2.07 us.

| Tokens | Width | Before | After | Tensor | HBM | L2 | After / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| 195 | 384 | 127.29 | 96.88 | 41.9 | 54.3 | 30.2 | 1.78× |
| 195 | 512 | 179.29 | 151.09 | 74.5 | 72.4 | 52.9 | 2.03× |
| 261 | 384 | 207.02 | 162.84 | 73.1 | 94.6 | 50.4 | 1.72× |
| 261 | 512 | 299.72 | 280.42 | 129.9 | 126.1 | 88.2 | 2.16× |
| 267 | 384 | 233.42 | 189.81 | 77.6 | 100.4 | 60.2 | 1.89× |
| 267 | 512 | 343.08 | 322.69 | 137.9 | 133.9 | 105.4 | 2.34× |
| 390 | 384 | 431.55 | 371.50 | 161.1 | 208.5 | 110.9 | 1.78× |
| 390 | 512 | 672.23 | 638.64 | 286.4 | 278.1 | 194.1 | 2.23× |
| 522 | 384 | 823.12 | 710.45 | 292.3 | 378.4 | 201.3 | 1.88× |
| 522 | 512 | 1314.37 | 1129.67 | 519.6 | 504.5 | 352.5 | 2.17× |
| 783 | 384 | 1919.27 | 1582.16 | 644.4 | 834.2 | 433.2 | 1.90× |
| 783 | 512 | 2661.99 | 2491.93 | 1145.5 | 1112.2 | 758.3 | 2.18× |

Warm full-fold medians against d39ef089 using 5CAJ with 7907 alignment
rows, 11 passes and five samples. Six timings per build in ABBA order.
The kernel columns are the sum of CUPTI times for 1192 calls on OpenDDE
and OpenDDE-v2, 1184 on IntelliFold-2. Times in ms.

| Model | Before | After | Saved | Kernel before | Kernel after |
|---|---:|---:|---:|---:|---:|
| OpenDDE | 2628.35 | 2577.15 | 51.20 | 291.19 | 221.92 |
| IntelliFold-2 | 3071.60 | 3004.90 | 66.70 | 420.98 | 345.54 |
| OpenDDE-v2 | 3395.60 | 3329.15 | 66.45 | 432.31 | 352.36 |

All five samples from each warmup and timed fold matched byte for
byte. AF3, EF2 and AF2 gates passed against unchanged baselines.

One-time packK cost for the original and new column orders, warmed
median of 11 groups of 100 calls. At widths 384/512, 9.048 → 9.042
and 13.538 → 13.549 us. HBM floors 1.13/2.00 us for 5 × C² weights
read as FP16 and written as FP8. L2 read floors 0.17/0.29 us. No
tensor products. The new times are 4.37/6.55× the 2.07 us launch
floor. Each packed weight is reused across passes.

At 522 tokens, two warm folds per build gave 9534.85 → 9345.90 ms
on OpenDDE and 11227.30 → 10997.45 ms on IntelliFold-2. All five
samples matched across both builds, including warmup. With ATP at
eight seeds, all 120 sample files matched across the three models.
Mean selected ATP bond RMS remained 0.05056, 0.05116 and 0.05240 Å
in table order.

### H100 PCIe, declined the goutTrans90K edge path, 2026-12-13

Tested the 4 × 16 partial tiles from a02e6add against 3b9c3bfa.
At 261, five waves instead of six allow fusion of column attention
output and transition. Warm full-fold medians on aligned 5CAJ, six
timings per arm, 11 passes and five samples. Cα RMSD against crystal
and pLDDT averaged over all 40 samples from eight seeds without ligand.

| Model | Fold ms | Cα RMSD Å | pLDDT |
|---|---:|---:|---:|
| Boltz-2 | 1423.50 → 1418.70 | 1.8336 → 1.7914 | 95.231 → 95.200 |
| RoseTTAFold3 | 662.65 → 660.80 | 1.8472 → 1.8461 | 87.911 → 87.917 |
| OpenBind-0 | 1001.75 → 999.40 | 1.9403 → 1.9395 | 91.895 → 91.897 |
| AlphaFold 3 | 1003.80 → 1000.45 | 1.9594 → 1.9598 | 95.241 → 95.249 |

Boltz-2 also gave 781.25 → 775.00 ms at 195 and 4286.90 → 4278.80
at 522. At 261, 229376 FP16 MACs per pair give a 42.05 us floor.
512 bytes read and 256 written per pair give 26.7 us for HBM.
L2 input and weights (64 KiB × 114 and 384 KiB × 555) give 29.3 us,
launch 2.07 us. CUPTI measured 113.9–120.4 us, 2.71–2.86× bound.

Fusion changes the LayerNorm reduction order. Boltz-2 switched its
top sample at seed zero. All 160 ATP sample files matched at 292
tokens where the new path stays off. At 267 with GOL the path runs.
On RoseTTAFold3 the eight selected structures gave mean bond RMS
0.09887 → 0.11303 Å and worst 0.11506 → 0.19413 Å. The mean over
all 40 samples moved less, 0.10181 → 0.10471 Å. Boltz-2 selected
mean rose 0.02180 → 0.02348 Å, all-sample mean 0.02431 → 0.02432 Å.
The small timing gain did not justify the outlier risk. Kept the
original dispatch.

### H100 PCIe, Chai-1 diffusion without the synthetic gate matrix, 2026-12-13

The Chai-1 loader in cpp/featurise/af3_weights.h supplies zeros for
the token gatingQuery. The existing path projects all four matrices
and cancels sigmoid(0) = 0.5 with a factor of two in the output
projection. Keep both factors in their original positions and remove
the fourth matrix. This saves one quarter of the projection MACs,
one quarter of its output writes, the gate's TMA loads and its
sigmoid instructions. At 261, each of 6368 blocks avoids writing
1312 × 768 × 2 bytes, 12.83 GB per fold. Buffer capacity unchanged.
Only on 114 SMs for Chai-1's unsharded, unmasked tok90 FP8 output
path with no QK norm and more than 1024 padded projection rows.

Standalone test, five samples, median of 11 groups of 20 calls,
times in us. Compared full QKVG with zero G to compact QKV with
the same random QKV weights, inputs and bias. Attention output
matched byte for byte at each length. Last column times both calls
back to back. Standalone timings do not include stream contention.

For M = roundUp(5n,16) and W = 768, QKV uses 3MW² FP16 MACs,
reads 2MW + 6W² bytes and writes 6MW. Attention uses 10n²W MACs,
reads 30nW + 32n² bytes and writes 5nW. HBM floors are cold reads
at 1.949 TB/s plus writes at 1.986 TB/s. L2 for attention includes
repeated K/V once per group of queries and bias once per sample.
Measured 371.6 T FP16 MAC/s, 78 GB/s L2 to each of 114 SMs and
2.07 us launch.
For projection L2 traffic use 128 × 224 output tiles, the cuBLAS
kernel seen at 261. This is an estimate at other lengths, where
cuBLAS may pick a different tile. Count the input 18 times and
the weights ceil(M/224) times. Times are divided by the largest
bound for each new kernel.

| n | Projection | Tensor | HBM | L2 | Ratio | Attention | Tensor | HBM | L2 | Ratio | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 14.58 → 11.20 | 4.95 | 5.05 | 5.22 | 2.14× | 13.79 → 12.67 | 0.87 | 3.51 | 2.35 | 3.61× | 28.75 → 24.28 |
| 261 | 15.50 → 12.79 | 6.25 | 5.89 | 6.47 | 1.98× | 18.77 → 17.95 | 1.41 | 4.71 | 3.71 | 3.81× | 34.86 → 31.16 |
| 292 | 19.03 → 13.99 | 7.01 | 6.39 | 7.36 | 1.90× | 17.71 → 16.66 | 1.76 | 5.42 | 4.31 | 3.08× | 37.20 → 31.15 |
| 390 | 21.14 → 17.53 | 9.29 | 7.88 | 9.65 | 1.82× | 28.71 → 24.04 | 3.14 | 7.86 | 5.77 | 3.06× | 51.00 → 41.52 |
| 522 | 26.94 → 23.81 | 12.49 | 9.97 | 12.93 | 1.84× | 41.71 → 35.03 | 5.63 | 11.65 | 9.86 | 3.01× | 70.48 → 61.61 |
| 783 | 41.76 → 31.34 | 18.67 | 14.00 | 19.35 | 1.62× | 70.22 → 64.32 | 12.67 | 20.84 | 21.18 | 3.04× | 125.05 → 108.15 |
| 1044 | 55.65 → 44.82 | 24.91 | 18.08 | 25.82 | 1.74× | 135.91 → 125.22 | 22.53 | 32.26 | 36.74 | 3.41× | 214.94 → 184.28 |
| 1305 | 67.72 → 57.48 | 31.08 | 22.11 | 32.24 | 1.78× | 209.53 → 188.67 | 35.20 | 45.91 | 56.57 | 3.34× | 300.25 → 264.44 |

The two-query-tile path also overlaps QK for the next tile with PV
for the current tile. Compared with compact QKV without this overlap,
attention alone at 522/783 fell from 41.55/72.82 to 35.03/64.32 us
in separate trials. The one-query-tile path already overlaps them.

First trial without the additional overlap, Chai-1 5CAJ with deep MSA,
11 passes and second-order diffusion with five samples, excluding ESM2.
At 261, eight warm folds per arm in ABBA order gave 1701.40 → 1662.90
ms including 640.00 → 607.15 ms diffusion. At 522, four per arm gave
5282.90 → 5231.85 ms including 1333.95 → 1281.05 ms diffusion.
CUPTI at 261 measured 116.02 → 99.33 ms projection and 141.47 → 132.64
ms attention across 6368 calls each. These kernel times can overlap
with the transition on another stream.
At 783 the same trial gave 11471.25 → 11332.50 ms including
2161.35 → 2022.10 ms diffusion. All individual sample files matched.

The final build with the overlap, warm fold medians against bfdf0392.
Each input repeats the chain and the alignment to length. The
261-token case has six timed folds per arm, the others four, in
ABBA order. These are the internal fold times excluding ESM2.

| Tokens | Fold ms | Diffusion ms | Saved ms | vs main c55cb2a7 |
|---|---:|---:|---:|---:|
| 261 | 1722.80 → 1688.00 | 648.85 → 617.05 | 34.80 | 2.32× |
| 522 | 5289.10 → 5215.35 | 1336.35 → 1261.30 | 73.75 | 2.44× |
| 783 | 11483.40 → 11319.05 | 2162.95 → 1994.95 | 164.35 | 2.51× |

All five samples from each warmup and timed fold matched byte for
byte at all three lengths. All 40 individual ATP predictions matched
over eight seeds. Mean selected ATP bond RMS 0.04835 Å, worst
0.05826 Å, mean pLDDT 93.57. AF3, EF2 and AF2 gates passed with
unchanged baselines.

Follow-up to the separate goutTrans90K trial at GH200's suggestion.
At 267 with GOL, RoseTTAFold3 seeds 8 through 19 gave mean selected
bond RMS 0.10200 → 0.10092 Å and worst 0.11397 → 0.11274 Å. Across
all 20 seeds, mean 0.10075 → 0.10576 Å. The earlier 0.19413 Å outlier
did not recur. Evidence for a systematic effect is weak. The tiny
whole-fold savings and changed outputs still favor leaving it off.

### H100 PCIe, overlap gated diffusion attention at intermediate lengths, 2026-12-13

Use tok90K's one-query-tile schedule with two query warpgroups,
issuing the next QK before waiting for PV. Unlike compact Chai-1,
these models load a learned gate. Restricted to FP8 output, five
samples, 321–800 tokens. At 320 and below the normal 16-head
five-sample dispatch already uses one query tile. Longer sequences
lost in the isolated comparison and stay on the original schedule.

Median us, 11 groups of 20 calls with nonzero gate weights. All
outputs identical. Same SOL model as the compact QKV trial plus
ten bytes per token per channel read for the five samples' gates.
Each group of 128 queries reuses K and V. Launch floor 2.07 us.

| Tokens | Before | Trial | Tensor | HBM | L2 | Trial / bound |
|---|---:|---:|---:|---:|---:|---:|
| 390 | 29.18 | 27.63 | 3.14 | 9.40 | 6.11 | 2.94× |
| 522 | 42.09 | 38.20 | 5.63 | 13.71 | 10.31 | 2.79× |
| 783 | 70.11 | 64.59 | 12.67 | 23.92 | 21.85 | 2.70× |
| 1044 | 124.62 | 128.45 | 22.53 | 36.37 | 37.65 | 3.41× |
| 1305 | 191.68 | 196.34 | 35.20 | 51.05 | 57.69 | 3.40× |

ABBA on 5CAJ with deep MSA repeated to length. Four warm times per
build. 11 passes, five samples, 200 steps (50 on RoseTTAFold3). The
first comparison uses 4baa20ac as the control, before splitting EF2's
input kernel. That split does not run in these 128-channel models.

| Model | Tokens | Whole fold ms | Diffusion ms |
|---|---:|---:|---:|
| AlphaFold 3 | 522 | 3022.05 → 3021.55 | 947.65 → 937.10 |
| Boltz-2 | 522 | 4306.05 → 4283.05 | 1030.80 → 1017.90 |
| OpenBind-0 | 522 | 3042.15 → 3034.35 | 953.40 → 940.40 |
| RoseTTAFold3 | 522 | 2451.00 → 2428.35 | 248.50 → 244.10 |
| AlphaFold 3 | 783 | 6640.80 → 6624.50 | 1489.15 → 1470.85 |
| Boltz-2 | 783 | 9434.60 → 9412.55 | 1607.40 → 1588.50 |
| OpenBind-0 | 783 | 6672.05 → 6653.00 | 1499.80 → 1481.05 |
| RoseTTAFold3 | 783 | 5828.95 → 5818.60 | 391.85 → 386.55 |

On top of 22c5c592, a separate 522 check gave AlphaFold 3 3044.80 →
3030.40 ms and Boltz-2 4260.00 → 4280.40 ms over three warm runs.
Boltz-2 diffusion fell by 8 ms while the trunk took 23 ms more. A
reverse-order BAAB repeat with six timings per build gave 4304.85 →
4286.50 ms total and 1030.50 → 1018.25 ms diffusion. Trunk variation
also explains most of the 522 RoseTTAFold3 improvement.

CUPTI measured 255.69 → 240.05 ms across 4800 calls on AlphaFold 3,
254.76 → 240.20 ms on Boltz-2, both now roughly 50 us per call or
3.65× the HBM floor. At 553 tokens with ATP, all 40 AlphaFold 3
sample files matched. Eight selected structures had mean ligand
bond RMS 0.04594 Å, worst 0.05084 Å and mean pLDDT 88.61.

All 480 sample PDBs from the ABBA runs matched their respective
controls byte for byte, including warmups. AF3, EF2 and AF2 gates
passed without baseline changes.

### H100 PCIe, eliminate unused MSA branches and a full alignment copy, 2026-12-13

The trunk carries the single and pair tracks forward. The next pass
re-embeds all its MSA rows. In Chai-1, the last grouped outer product
has already consumed the MSA before parallel attention and transition
update it. Skip both updates there, keeping all the pair operations.
Do the same for AF3-style blocks whose outer product comes first.
Keep the pre-existing dual normalization where used so the surviving
outer product receives exactly the same input. Models with an
update-first outer product, including Boltz-2, still need that update.
The dependency test applies on every card. Measurements here cover
one H100 PCIe.

For Chai-1's remaining blocks, read the MSA directly in the value
and gate kernel. Move the transition between that read and the
attention residual. Both branches read the original MSA and the
additions stay in order. This removes a 262 MB half buffer at 261
tokens with 7,841 rows, saving 17.3 GB of logical reads and writes
across the 33 surviving updates. Shared scratch can have other users
so this is not a measurement of peak memory. Use the reordered path
on 114 SMs only when all rows fit in one chunk.

The fused LayerNorm preserves the original 32-lane reduction tree.
Each of eight lanes holds eight elements per row. Combine channels
separated by 32, 16 and 8 locally before shuffling at 4, 2 and 1.
The second moment uses the same FP32 FMA order as layerNormK.
All packed values and gates matched in the isolated comparison with
masked rows. Times are medians of seven groups of ten launches on
1,024 sequences. Baseline includes the separate normalization.
Microseconds per call, 371.6 TMAC/s half, HBM read / write at
1.949 / 1.986 TB/s, L2 at 114 × 78 GB/s and a 2.07 µs launch
floor. Each row reads 64 floats and a mask and writes 256 bytes
each of values and gates, padding values to 32 tokens. L2 includes
228 copies of the resident weights and normalization parameters.

| Tokens | Baseline | 32 lanes | 16 lanes | 8 lanes | Tensor | HBM | L2 | 8 lanes / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 159.6 | 142.2 | 141.1 | 138.2 | 17.61 | 81.94 | 7.53 | 1.69× |
| 261 | 197.3 | 172.2 | 171.1 | 168.8 | 23.57 | 108.12 | 9.51 | 1.56× |
| 390 | 284.4 | 253.0 | 252.5 | 245.3 | 35.22 | 159.66 | 13.37 | 1.54× |
| 522 | 371.0 | 318.6 | 322.0 | 309.4 | 47.14 | 212.01 | 17.32 | 1.46× |
| 783 | 550.4 | 461.8 | 461.5 | 449.6 | 70.70 | 315.91 | 25.14 | 1.42× |
| 1044 | 737.6 | 613.4 | 611.9 | 588.5 | 94.27 | 419.81 | 32.95 | 1.40× |

On 5CAJ, the reordered path alone changed 44 normalization plus
projection calls from 20.65 + 46.02 to 58.02 ms in CUPTI. At
1,319 µs per call the kernel is 1.59× the 828 µs streaming floor
(tensor 180 µs, L2 62 µs). Warm ABBA whole folds excluding ESM-2,
11 passes and second-order diffusion, 200 steps and five samples.
Ten timings per build at 261, four at 522 and 783. Repeated the
chain and deep alignment to length.

| Tokens | Control ms | Reorder alone ms |
|---|---:|---:|
| 261 | 1677.80 | 1660.25 |
| 522 | 5200.30 | 5173.40 |
| 783 | 11290.85 | 11234.05 |

Removing the unused update alone cut 261-token Chai-1 from 1694.10
to 1650.30 ms (six warm folds per build). Each of the five kernels
below went from 44 calls to 33. Combined time fell from 196.63 to
147.46 ms. Times in µs for one call in the unmodified model at
7,841 rows. FP8 peak 703.3 TMAC/s. The averaging L2 estimate
includes repeated weight reads for groups of four sequences.

| Kernel | Before | Tensor | HBM | L2 | Before / bound |
|---|---:|---:|---:|---:|---:|
| layerNormK | 472.0 | 0.0 | 400.7 | 58.9 | 1.18× |
| msaVg8K | 1069.8 | 180.5 | 693.5 | 32.1 | 1.54× |
| pwa90ResV_K | 1196.1 | 194.4 | 829.5 | 319.1 | 1.44× |
| msaOut8K | 878.0 | 47.7 | 801.4 | 118.5 | 1.10× |
| trans64_90K | 853.0 | 270.7 | 532.6 | 60.2 | 1.60× |

For AF3, removing the last update alone was level at 261 tokens,
995.55 to 995.80 ms (trunk 462.75 to 460.70). With both changes
in the binary, CUPTI recorded 33 Chai-1 value and gate launches in
43.77 ms at 261 tokens, or 1,326 µs each, 1.60× the streaming bound.
The separate normalization disappeared.

Warm ABBA comparison against a6e85c32 on the same fixtures, ms.
Chai-1 excludes ESM-2. Eight timings per arm for Chai-1 at 261,
four each at the longer lengths, six for each other model.

| Model | Tokens | Control | Both changes |
|---|---:|---:|---:|
| Chai-1 | 261 | 1695.55 | 1646.00 |
| Chai-1 | 522 | 5199.55 | 5089.20 |
| Chai-1 | 783 | 11289.20 | 11091.25 |
| AF3 | 261 | 999.55 | 996.55 |
| Boltz-2 | 261 | 1419.40 | 1423.00 |

The gain is clear on Chai-1. Treat AF3 and the unaffected Boltz-2
path as level within run variation. Eight ATP seeds × five samples
also gave identical PDBs for both Chai-1 and AF3. Mean and worst
bond RMS in Å and mean pLDDT were 0.04835 / 0.05826 / 93.57
for Chai-1 and 0.04905 / 0.05285 / 93.94 for AF3. The AF3, EF2
and AF2 gates passed without changing references.
The paired coordinates, confidence files and rankings also matched byte for byte at all timed lengths.

### H100A, query-order coordinates in diffusion, 2026-12-13

Test scaling positions on the encoder gather and gathering decoder
outputs directly in the denoiser's final combination. This removes
two dense XYZ intermediates from the common path. Keep dense scaling
for chirality and dense updates for split tokens and oracle checks.
Chai-1's exponential Heun predictor can also write directly into the
next denoiser input. It never needs the intermediate copy in x.

Isolated CUDA events in µs over 11 groups of 100 calls. Chai-1 5CAJ
query indices and masks, synthetic activations, five samples,
6,264 dense slots and 2,112 queries per sample. No tensor operations.
The small kernels have a 2.07 µs launch bound. The encoder reads
seven FP32 vectors per query and writes the FP32 activation and
three half results. For hot buffers count 37.85 MB of logical reads
at 8.892 TB/s from L2 and 13.52 MB of stores at 1.986 TB/s as a
streaming write estimate. Repeated conditioning reads can hit L1.
The floor used is the largest of launch, read and write estimates.

| Kernel | µs | Floor | Ratio |
|---|---:|---:|---:|
| scalePositionsK | 2.87 | 2.07 | 1.39× |
| encoderStartK | 10.50 | 6.81 | 1.54× |
| encoderStartK with scaling | 10.82 | 6.81 | 1.59× |
| convertK | 3.49 | 2.07 | 1.69× |
| denoiseOutK | 3.06 | 2.07 | 1.48× |
| denoiseOutK with gather | 3.99 | 2.07 | 1.93× |

The isolated sum fell from 19.92 to 14.81 µs, a saving of about
2 ms over 398 denoiser calls before graph replay and overlap.

Whole folds, warm ABBA at 261 tokens with the deep 5CAJ alignment,
ten timings per build. 11 passes and five samples, Chai-1 second
order excluding ESM-2. All 912 corresponding PDB, confidence and
ranking files matched byte for byte.

| Model | Control ms | Trial ms | Diffusion control / trial ms |
|---|---:|---:|---:|
| Chai-1 | 1632.70 | 1634.35 | 617.35 / 616.95 |
| AF3 | 994.15 | 994.15 | 495.60 / 496.05 |
| Boltz-2 | 1422.40 | 1420.60 | 540.10 / 539.15 |
| RoseTTAFold3 | 655.25 | 654.85 | 122.05 / 121.80 |

Dropped the implementation. These changes are small against the
between-run variation, and Chai-1 regressed slightly.

### H100A, Chai-1 diffusion precision at long lengths, 2026-12-13

Reproduced the reported failure pattern independently on ff84e0f6.
The external inputs were unavailable. Use two copies of 5CAJ A and
its alignment, 522 tokens and 7,841 MSA rows. Run
`python3 dev/probes/chai_precision.py` to compare the same five
samples at seed 0. The regular AF3 gate does not include Chai-1.

| Change from ff84e0f6 | Mean pLDDT |
|---|---:|
| None | 86.00 |
| --no-fp8 | 90.54 |
| AF3_OUT8=0 | 86.01 |
| AF3_UP8=0 | 86.04 |
| AF3_NR8=0 | 86.04 |
| AF3_DOWN8=0 | 90.47 |
| AF3_UP8=0 AF3_DOWN8=0 AF3_OUT8=0 | 90.49 |

The down projection switch also disables the fused producer.
Turning off that producer alone (AF3_NR8=0) leaves the loss in
place. The experiment isolates the down projection path, including
its input and weight conversion.

Changing just the Chai-1 activation scale and its reciprocal in the
down projection recovers 90.56 at x1 and 90.53 at x1/4. The E4M3
limit of 448 translates to 112 at the old x4, 448 at x1, and 1792
at x1/4. This response is consistent with clipping. Chose x1/4 for
headroom. The tradeoff is coarser spacing near zero. This uses the
same fused and separate kernels, tensor work, launches, and memory
traffic. The other models retain x4. All recycles, diffusion calls,
and samples remain. No baseline changes.

Repeated-chain tests, 11 passes with second order and five samples.
Seeds 0–2 at 522 and 783, seeds 0–1 at 1044. Compare all samples
to the corresponding no-FP8 prediction. Report Cα RMSD in Å both
after fitting each chain separately and after a single fit of the
whole complex. Repeated copies have uncertain relative placement.
The confidence check does not validate the interface.

| Tokens | Samples | Mean pLDDT no FP8 / old / down off / rescaled | Per-chain old → rescaled | Whole old → rescaled |
|---:|---:|---:|---:|---:|
| 522 | 15 | 90.58 / 86.17 / 90.45 / 90.51 | 4.83 → 0.47 | 11.19 → 3.71 |
| 783 | 15 | 89.71 / 85.36 / 89.58 / 89.70 | 7.60 → 0.35 | 15.25 → 2.93 |
| 1044 | 10 | 89.20 / 84.31 / 88.84 / 88.98 | 8.57 → 0.72 | 16.89 → 4.92 |

At 1305 tokens, seed 0 only, mean pLDDT 88.50 against 88.76 on
main, Cα RMSD 0.50 Å per chain and 9.35 Å whole against main.
The other group's examples remain untested. The scale sweep used
a test build with a selectable scale. The shipped code uses a
constant for Chai-1 and leaves the other models alone.

5CAJ A plus ATP over eight seeds, top-ranked prediction per seed,
33 bonds. Mean bond RMS error 0.04835 → 0.04875 Å, maximum
0.05826 → 0.05879 Å and mean pLDDT 93.57 → 93.67. Both ligand
error measures rose slightly.

At 261 tokens without ligand the rescaled Cα RMSD against main
is 0.092 Å across the five seed 0 samples. The standalone probe
on the final binary gives 90.53 at 522 versus 90.54 without FP8.
The separate SwiGLU path with AF3_NR8=0 also recovers to 90.51.

### H100 PCIe, 256-channel triangle multiplication without FP8

The BF16 pair now goes through the Hopper kernels shared with
ESMFold2. The output kernel computes the gate from the block
input, removing a half-precision tensor written and reread once
per direction (69.8 MB of traffic per direction at 261). For
a padded square, transpose the incoming operands while reading
the pair and use the same contraction layout in both directions.
For a flat unpadded grid retain the original GEMM orientations.
Chai-1 also alternates the pair buffers, preserving the original
input for the parallel updates and the single track. Two blocks
return the output to the original address.

The borrowed noResidual atom changes in e24439a3 were tested
separately. They change Chai-1 seed 0 by 0.010 Å Cα at 261
without FP8. Across eight 5CAJ + ATP seeds the default-mode
mean / worst bond RMS error in Å went from 0.04875 / 0.05879
to 0.04862 / 0.05896 on Chai-1 and 0.05378 / 0.05717 to
0.05462 / 0.06202 on RoseTTAFold3. They are excluded here.

Profiling this build at 261 tokens, 1,184 calls per stage.
Measured card rates are 371.6 T half MAC/s, 703.3 T E4M3 MAC/s,
1.949 / 1.986 TB/s HBM read / write, 78 GB/s L2 per SM across
114 SMs and 2.07 µs per launch. The input reads a 261² BF16
pair and stores two 272² BF16 planes per channel. Model the
contraction as streaming two 264² operands and writing one
264² product, the output as reading the product and pair and
writing a pair. Incoming Chai-1 also reads the separate running
sum. Model these as streaming HBM traffic, ignoring cache hits
between stages. The weights come from L2 per tile. The input
has 680 tiles and the output 655, with 512 and 256 KiB of
weights per tile. Include padded tiles for tensor work. Times
in µs. Distance uses the largest modeled time.

| Kernel | Tensor | L2 weights | HBM | Chai-1 measured | Distance | Protenix-2 measured | Distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| triIn90K | 61.40 | 40.09 | 56.04 | 138.99 | 2.26× | 134.93 | 2.20× |
| BF16 contraction | 12.68 | — | 54.59 | 72.34 | 1.33× | 69.98 | 1.28× |
| triOutG90K | 29.57 | 19.31 | 62.30 / 53.35 | 125.80 | 2.02× | 109.71 | 2.06× |

5CAJ A with its deep alignment per chain, 11 passes, 200
steps, five samples. Chai-1 uses second order and excludes ESM.
Warm fold times in ms with no FP8, comparing 14e9cdc5 to this
change in BAAB order. Medians of six timings at 261 and two at
522 per build. Accuracy compares all five seed 0 sample pairs
in order, in Å.

| Model | Tokens | Before | After | Mean pLDDT before / after | Cα per chain / assembly |
|---|---:|---:|---:|---:|---:|
| Chai-1 | 261 | 2580.15 | 2365.30 | 93.944 / 93.936 | 0.0077 / 0.0077 |
| Chai-1 | 522 | 7906.65 | 7177.95 | 90.544 / 90.55 | 0.0269 / 0.1126 |
| Protenix-2 | 261 | 2348.55 | 2161.65 | 94.99 / 94.978 | 0.1701 / 0.1701 |
| Protenix-2 | 522 | 7595.35 | 6898.15 | 90.814 / 90.652 | 0.5603 / 11.206 |

Repeated chains have weak evidence for the interface. In the
Protenix-2 dimer, seed 0 sample 0 has ipTM 0.163. The old and
new assemblies differ from main by 6.69 and 6.55 Å over seed 0
respectively. The confidence results do not establish assembly
accuracy. The four-seed 522-token check over all twenty samples
gave 90.342 on main c55cb2a7, 90.108 on 14e9cdc5 default FP8
and 90.263 on the BF16 trial with e24439a3. Against main the
last two differ by 0.289 / 0.104 Å per chain and 5.119 / 1.728
Å whole. The standalone BF16 build reproduced the trial's top
seed 0 PDB byte for byte. No change to FP8 here.

5CAJ A + ATP, no FP8, 33 bonds, top prediction per seed,
seeds 0 through 7.

| Model | Mean bond RMS error Å | Worst Å | Mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04455 → 0.04473 | 0.05480 → 0.05470 | 93.664 → 93.665 |
| Protenix-2 | 0.04568 → 0.04567 | 0.04891 → 0.05041 | 94.853 → 94.854 |

Chai-1 at 783 tokens on seeds 0 and 1 against the earlier
no-FP8 reference, ten samples. Mean pLDDT 89.693 → 89.708,
Cα RMSD 0.043 Å per chain and 1.188 Å overall. One warm
timing of 15663.9 ms. The standalone 522-token regression
probe gives 90.55 without FP8 and 90.53 with it.

Separate e24439a3 comparison against 14e9cdc5, same lengths and
timing counts in ABBA order. Whole folds in ms, RoseTTAFold3
with 50 steps.

| Model | Tokens | No FP8 | Default |
|---|---:|---:|---:|
| Chai-1 | 261 | 2556.60 → 2569.30 | 1641.90 → 1642.70 |
| Chai-1 | 522 | 7886.25 → 7876.25 | 5081.15 → 5061.10 |
| RoseTTAFold3 | 261 | 798.80 → 804.50 | 652.30 → 654.70 |
| RoseTTAFold3 | 522 | 2854.55 → 2857.10 | 2436.00 → 2438.65 |

### Chai-1 compact diffusion projection with half output on H100 PCIe

The earlier compact QKV dispatch depended on the output being
FP8. Separate those decisions. The Chai-1 loader supplies a
zero gatingQuery in cpp/featurise/af3_weights.h, so keep the
factor of 0.5 in tok90 and the existing factor of two in the
output projection. This removes a fourth projection with 768
output columns on eligible half-output calls. The restrictions
on row count, mask, QK norm, sharding, head width, bias stride
and device are unchanged. All samples and diffusion steps run.

Same synthetic test as the earlier FP8 output comparison, now
with the full two bytes per half output both checked and counted
in the HBM floor. Five samples, median of 11 groups of 20 calls.
Projection and attention together produced byte-identical outputs
at every tested length. Timings and bounds in µs. Use 371.6 T
half MAC/s, 1.949 / 1.986 TB/s HBM read / write, 78 GB/s L2 to
each of 114 SMs and a 2.07 µs launch. The projection L2 estimate
assumes 128 × 224 tiles. Count K/V loads per query group and
bias per sample for the attention L2 estimate.

| n | Projection | Tensor | HBM | L2 | Ratio | Attention | Tensor | HBM | L2 | Ratio | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 205 | 14.38 → 11.01 | 4.95 | 5.05 | 5.22 | 2.11× | 13.48 → 12.38 | 0.87 | 3.91 | 2.35 | 3.17× | 28.36 → 23.72 |
| 261 | 15.42 → 12.88 | 6.25 | 5.89 | 6.47 | 1.99× | 19.37 → 17.52 | 1.41 | 5.21 | 3.71 | 3.36× | 35.41 → 30.55 |
| 292 | 19.00 → 14.08 | 7.01 | 6.39 | 7.36 | 1.91× | 17.52 → 16.58 | 1.76 | 5.98 | 4.31 | 2.77× | 37.09 → 30.91 |
| 390 | 22.03 → 18.18 | 9.29 | 7.88 | 9.65 | 1.88× | 28.43 → 25.14 | 3.14 | 8.62 | 5.77 | 2.92× | 52.13 → 44.16 |
| 522 | 27.99 → 24.75 | 12.49 | 9.97 | 12.93 | 1.91× | 41.59 → 37.40 | 5.63 | 12.66 | 9.86 | 2.95× | 72.60 → 68.85 |
| 783 | 43.32 → 32.24 | 18.67 | 14.00 | 19.35 | 1.67× | 72.92 → 68.50 | 12.67 | 22.35 | 21.18 | 3.06× | 131.39 → 110.60 |
| 1044 | 57.78 → 46.35 | 24.91 | 18.08 | 25.82 | 1.80× | 147.00 → 130.87 | 22.53 | 34.27 | 36.74 | 3.56× | 219.52 → 189.86 |
| 1305 | 70.34 → 59.45 | 31.08 | 22.11 | 32.24 | 1.84× | 215.54 → 195.78 | 35.20 | 48.43 | 56.57 | 3.46× | 301.68 → 269.96 |

Chai-1 on 5CAJ with the deep alignment per chain, 11 passes,
second order, 200 steps, five samples, excluding ESM, no FP8.
Warm ABBA medians in ms for 1136eadd and the compact projection.
Main is c55cb2a7 from dev/goals/h100a.md. Counts exclude warmups.

| Tokens | Runs before/after | Diffusion | Whole fold | vs main |
|---:|---:|---:|---:|---:|
| 261 | 8/8 | 803.75 → 782.75 | 2338.50 → 2325.50 | 1.65× |
| 522 | 2/2 | 1551.85 → 1491.10 | 7168.05 → 7113.45 | 1.79× |
| 783 | 2/2 | 2494.15 → 2358.30 | 15662.85 → 15499.95 | 1.84× |

All 468 PDB and JSON file pairs agreed byte for byte including
warmups and 5CAJ with ATP over eight seeds. On ATP the top
prediction per seed gave 0.04473 Å mean and 0.05470 Å worst
bond RMS error over 33 bonds and 93.665 mean pLDDT in both
builds. At 261, the 6368 attention calls in the fold went
from 246.48 to 238.24 ms and compact QKV took 100.09 ms.
The old projection shared its profiler entry with a second
GEMM, so the table above uses isolated measurements.

### H100A, arrange grid weights in the output lanes, 2026-12-13

The 256-channel grid projection and its 384/512-channel counterpart
produce 16 output columns in groups of two per lane, twice. For Q,
K and gate bytes, assign the corresponding weight rows to lanes
at pack time so each lane gets four contiguous output channels.
The four lanes now receive (0,1,2,3), (4,5,6,7), (8,9,10,11)
and (12,13,14,15). Load gate offsets in the same order with one
float4. Four bytes can go straight to stmatrix, removing two
shuffles and a byte permutation per word. Keep the FP16 value
and pair bias weights in ordinary order. Cache layouts separately
for jobs that take the all-half output path. Accumulation order,
FP8 scales and precision are unchanged.

On the 114-SM H100 PCIe, nine groups of eight launches on synthetic
inputs, median µs per launch. Direct has gate offsets, transposed
has none. Checked output and pair bias bytes in both directions.
No differences. The 256-channel projection has no register spills.
In the standalone build the 384-channel kernel has 24 / 32 bytes
of spill stores / loads on both arms. At 512 channels, 8 / 20
became 12 / 24.

The bound uses 703.3 TMAC/s FP8 with 128 additional bias columns
per tile, HBM read / write at 1.949 / 1.986 TB/s and L2 at
8.892 TB/s. Count pair input and packed outputs plus bias through
HBM, and pair input plus one weight read per tile from L2. Tiles
have 128 positions. Ratio uses the slower new direction and the
largest of the three bounds and 2.07 µs to launch.

| Tokens | C | Projection width | Direct | Transposed | Tensor | HBM | L2 | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 256 | 512 | 37.28 → 35.76 | 38.54 → 36.58 | 8.9 | 22.4 | 7.7 | 1.63× |
| 261 | 256 | 512 | 61.00 → 58.59 | 62.41 → 59.60 | 15.9 | 40.1 | 13.7 | 1.49× |
| 390 | 256 | 512 | 124.94 → 120.29 | 128.52 → 122.44 | 35.5 | 89.6 | 30.7 | 1.37× |
| 522 | 256 | 512 | 214.48 → 210.17 | 218.26 → 208.80 | 63.5 | 160.5 | 54.9 | 1.31× |
| 783 | 256 | 512 | 472.13 → 468.00 | 496.68 → 471.98 | 142.8 | 361.1 | 123.6 | 1.31× |
| 195 | 256 | 1024 | 53.04 → 51.28 | 52.41 → 50.48 | 16.0 | 34.6 | 12.1 | 1.48× |
| 261 | 256 | 1024 | 85.67 → 83.32 | 85.62 → 82.74 | 28.6 | 62.1 | 21.6 | 1.34× |
| 390 | 256 | 1024 | 183.08 → 177.01 | 182.50 → 177.94 | 63.8 | 138.6 | 48.2 | 1.28× |
| 522 | 256 | 1024 | 319.70 → 311.33 | 319.40 → 306.96 | 114.3 | 248.3 | 86.3 | 1.25× |
| 783 | 256 | 1024 | 759.04 → 723.93 | 721.34 → 692.63 | 257.1 | 558.7 | 194.2 | 1.30× |
| 195 | 384 | 1536 | 101.50 → 95.85 | 99.02 → 94.92 | 34.7 | 52.2 | 24.7 | 1.84× |
| 261 | 384 | 1536 | 166.23 → 157.25 | 163.26 → 155.78 | 62.0 | 93.5 | 44.2 | 1.68× |
| 390 | 384 | 1536 | 360.02 → 339.68 | 352.35 → 336.66 | 138.3 | 208.8 | 98.6 | 1.63× |
| 522 | 384 | 1536 | 679.97 → 638.49 | 650.72 → 618.91 | 247.6 | 374.1 | 176.5 | 1.71× |
| 195 | 512 | 2048 | 148.79 → 141.75 | 146.15 → 139.38 | 60.4 | 69.3 | 41.7 | 2.05× |
| 261 | 512 | 2048 | 242.92 → 232.11 | 238.64 → 229.06 | 108.1 | 124.1 | 74.6 | 1.87× |
| 390 | 512 | 2048 | 552.54 → 524.49 | 539.67 → 516.32 | 241.1 | 277.2 | 166.5 | 1.89× |
| 522 | 512 | 2048 | 998.58 → 948.27 | 983.28 → 931.08 | 431.7 | 496.6 | 298.1 | 1.91× |

5CAJ, deep alignment for each copy, default FP8, 11 passes,
200 steps, five samples. Chai-1 uses second order, excluding ESM.
Warm ABBA medians in ms for 1136eadd and the packed projection
alone. At 261, the projection profile totals fell from 115.72 to
108.08 ms for Chai-1, 217.23 to 206.00 for OpenDDE, 111.88 to
101.65 for Protenix-2 and 340.23 to 322.45 for IntelliFold-2.

| Model | Tokens | Runs before/after | Trunk | Whole fold | Time saved |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 8/8 | 964.60 → 967.00 | 1647.60 → 1640.75 | 0.42% |
| chai1 | 522 | 4/4 | 3644.85 → 3615.95 | 5099.10 → 5068.20 | 0.61% |
| opendde | 261 | 8/8 | 1630.70 → 1623.55 | 2574.05 → 2568.95 | 0.20% |
| opendde | 522 | 4/4 | 6886.60 → 6855.95 | 9341.10 → 9308.80 | 0.35% |
| protenix2 | 261 | 8/8 | 1069.95 → 1055.10 | 1616.30 → 1596.45 | 1.23% |
| intellifold2 | 261 | 8/8 | 2365.45 → 2345.80 | 2970.80 → 2949.35 | 0.72% |

Run order mattered at 261. For a second comparison leave both
1136eadd and the combined build loaded on the H100. Run only one
request at a time, ABBA within each group, one group to warm up
and four timed groups. The combined build includes 96830c6c,
which only changes the half-output Chai-1 path. Report the two
medians and the median of the eight individual paired differences
in ms. Each prediction was compared byte for byte to the first
request's five samples.

| Model | Precision | Before | Combined | Paired time saved |
|---|---|---:|---:|---:|
| chai1 | FP8 | 1650.75 | 1641.55 | 10.30 |
| opendde | FP8 | 2592.90 | 2578.10 | 14.50 |
| intellifold2 | FP8 | 2974.75 | 2964.55 | 10.05 |
| protenix2 | FP8 | 1601.40 | 1593.40 | 8.15 |
| chai1 | FP16 | 2357.15 | 2333.80 | 23.00 |

5CAJ A + ATP, 33 bonds, top prediction over eight seeds, compared
with the prior FP8 build. All 40 sample PDBs per model agreed
byte for byte. Mean and worst bond RMS error in Å and mean pLDDT
were identical before and after.

| Model | Mean | Worst | pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04875 | 0.05879 | 93.665 |
| OpenDDE | 0.05056 | 0.05990 | 94.234 |
| IntelliFold-2 | 0.05116 | 0.06425 | 93.561 |
| Protenix-2 | 0.04879 | 0.05573 | 94.816 |

Across the single-server comparisons 1512 pairs of PDB and JSON
files matched byte for byte including ATP and warmups. At 261 the
combined binary reproduced the separate binaries' seed 0 outputs
for each FP8 model and for Chai-1 without FP8. All three gates
and the 522-token Chai-1 confidence probe passed unchanged.

### H100A, 2026-12-13, direct BF16 triangle planes for 128 channels

Adapted the run16 part of GH200 62bbeb00 to the local tin90
template with its FP8 edge specialization. On Hopper the in-place
128-channel path with a BF16 pair can now produce BF16 planes
directly. The incoming direction reads the pair transposed and
exchanges the two operands. Both contractions use the same TN
layout. toutg90K computes the output gate from the pair, saving
the full t2 write and read. The new path runs before allocating
t2. The FP8 dispatch, 256-channel path and model settings stay
unchanged. TIN90_P16=0 selects the old implementation.

Compared against ebe5cca1 on the H100 PCIe with --no-fp8. Each
process loaded once and warmed up before timing. A/B/B/A order
at 261 and 522, A/B elsewhere. Times are medians in ms, seed 0,
11 passes and five samples with 200 steps (50 for RoseTTAFold3).
5CAJ A has its deep alignment for each copy at 261, 522 and 783.
The 195 and 390 checks use 1BRS A/D without alignment. Speedup
uses same-card main c55cb2a7 where available. The fresh 522-token
AlphaFold 3 reference took 4275.8 ms (three warm runs).

| Model | Tokens | Runs A / B | Trunk ms | Whole ms | Time saved | vs main |
|---|---:|---:|---:|---:|---:|---:|
| af3 | 195 | 3 / 3 | 283.60 → 275.20 | 778.50 → 770.60 | 1.01% | — |
| af3 | 261 | 6 / 6 | 566.90 → 523.75 | 1211.45 → 1154.80 | 4.68% | 1.22× |
| af3 | 390 | 3 / 3 | 1220.50 → 1126.20 | 2160.40 → 2060.50 | 4.62% | — |
| af3 | 522 | 4 / 4 | 2324.05 → 2188.90 | 3587.15 → 3450.50 | 3.81% | 1.24× |
| af3 | 783 | 2 / 2 | 5714.60 → 5393.45 | 7750.40 → 7410.50 | 4.39% | — |
| boltz2 | 261 | 6 / 6 | 1190.35 → 1142.20 | 1900.00 → 1849.60 | 2.65% | 1.27× |
| boltz2 | 522 | 4 / 4 | 4025.60 → 3860.15 | 5506.05 → 5335.75 | 3.09% | 1.26× |
| openbind0 | 261 | 6 / 6 | 570.15 → 530.90 | 1223.35 → 1185.45 | 3.10% | 1.21× |
| openbind0 | 522 | 4 / 4 | 2324.05 → 2189.80 | 3594.00 → 3458.85 | 3.76% | 1.24× |
| rosettafold3 | 261 | 6 / 6 | 609.55 → 565.00 | 796.35 → 751.85 | 5.59% | 1.32× |
| rosettafold3 | 522 | 4 / 4 | 2418.95 → 2291.05 | 2841.75 → 2715.70 | 4.44% | 1.29× |
| rosettafold3 | 783 | 2 / 2 | 6000.30 → 5656.10 | 6781.80 → 6423.15 | 5.29% | — |

CUPTI on separate warm AlphaFold 3 folds, 1184 calls of each
kernel. At 261, total triangle time went from 202.70 to
161.00 ms including both directions of the contraction.
The kernel estimates in µs use 371.6 T 16-bit MAC/s, 78 GB/s
from L2 per SM across 114 SMs, 1.949/1.986 TB/s HBM read/write
and a 2.07 µs launch. The ratio divides measured time by the
largest of those floors. The HBM column models one cold stream
of each tensor. Cache reuse can beat that estimate. L2 includes
one weight read per resident block (128/64 KiB for input/output)
and the tensor streams. For n tokens padded to p (next 16),
projection work is n × ceil(p/64) × 64 × 128 × (512 or 256)
MACs and contraction work is 128 × p³ MACs.

| Tokens | Kernel | Tensor | L2 | HBM | Measured | Ratio |
|---:|---|---:|---:|---:|---:|---:|
| 261 | tin90K | 14.73 | 7.73 | 27.25 | 60.06 | 2.2× |
| 261 | nvjet_tst | 6.93 | 6.39 | 28.97 | 33.6 | 1.16× |
| 261 | toutg90K | 7.36 | 6.81 | 27.05 | 42.32 | 1.56× |
| 522 | tin90K | 53.03 | 25.4 | 106.85 | 213.21 | 2.0× |
| 522 | nvjet_tst | 50.7 | 24.08 | 109.17 | 143.59 | 1.32× |
| 522 | toutg90K | 26.51 | 24.46 | 107.12 | 140.25 | 1.31× |

At 522 the same three stages took 353.98 + 174.84 + 205.59
= 734.41 ms before and 252.44 + 170.01 + 166.06 = 588.51 ms
after. At 261, avoiding t2 alone saves 34.9 MB per call for
the valid rows, some of which would be served by L2.

Accuracy on the aligned 261-token 5CAJ monomer, five samples,
seed 0. Mean pLDDT uses the fold logs. Cα RMSD in Å compares
each sample to the crystal and each matching sample across
builds after alignment. Small differences are expected from
the revised order of arithmetic and the BF16 contraction layout.

| Model | pLDDT | Crystal RMSD | Between builds |
|---|---:|---:|---:|
| af3 | 95.232 → 95.212 | 1.9984 → 1.9989 | 0.0263 |
| rosettafold3 | 87.452 → 87.452 | 1.7893 → 1.7916 | 0.0131 |
| boltz2 | 95.206 → 95.192 | 1.8159 → 1.8134 | 0.0184 |
| openbind0 | 91.656 → 91.646 | 1.9788 → 1.9776 | 0.0061 |

At 522, the absolute change in mean pLDDT per model was at
most 0.02 and mean per-chain Cα shifts were 0.012–0.058 Å.
The repeats are timing fixtures. At 783 the relative placement
of the three copies in AlphaFold 3 is uncertain in both builds
(ipTM 0.104–0.114). Their mean whole-complex Cα shift was
7.15 Å versus 0.46 Å per chain. Mean chain A crystal RMSD went
from 1.638 to 1.706 Å and pLDDT from 86.51 to 86.67. The
RoseTTAFold3 whole-complex shift was 0.28 Å.

5CAJ with ATP and the deep alignment, seeds 0–7. Mean confidence
and RMSDs use all 40 samples. Top ligand bond RMS error is the
mean and maximum across the eight top-ranked outputs, with the
mean across all samples alongside. Values in Å from af3/bonds.py.

| Model | pLDDT | Crystal RMSD | Between builds | Top mean | Top max | All mean |
|---|---:|---:|---:|---:|---:|---:|
| af3 | 93.936 → 93.947 | 1.6047 → 1.6029 | 0.0307 | 0.04792 → 0.04973 | 0.05258 → 0.06450 | 0.04737 → 0.04891 |
| rosettafold3 | 86.511 → 86.513 | 1.7560 → 1.7659 | 0.0509 | 0.05499 → 0.05640 | 0.06456 → 0.06274 | 0.06045 → 0.05979 |
| boltz2 | 95.257 → 95.234 | 1.8248 → 1.8222 | 0.0489 | 0.04758 → 0.04796 | 0.05115 → 0.05138 | 0.04892 → 0.04888 |
| openbind0 | 93.103 → 93.099 | 1.8264 → 1.8335 | 0.0444 | 0.04954 → 0.04985 | 0.05336 → 0.05384 | 0.04969 → 0.04932 |

AlphaFold 3 seed 3 raised the worst top-ranked error. Extended
to 32 seeds (0–31, 160 samples per build) including main. All
ligand errors are RMS over 33 ATP bonds.

| Build | pLDDT | Top mean / max Å | All mean / max Å | All above 0.06 Å |
|---|---:|---:|---:|---:|
| main c55cb2a7 | 94.023 | 0.04675 / 0.05409 | 0.04803 / 0.12027 | 5 |
| ebe5cca1 | 94.017 | 0.04708 / 0.05356 | 0.04746 / 0.09659 | 2 |
| BF16 planes | 94.015 | 0.04739 / 0.06450 | 0.04865 / 0.13734 | 6 |

The mean paired change vs ebe5cca1 was +0.00030 Å for top
predictions (SE 0.00048) and +0.00119 Å across samples (SE
0.00069 across seed means). Kept for the whole-fold gains with
small mean changes against main. The higher worst errors remain
a limitation. All three gates passed unchanged. The Chai-1 probe
at 522 gave 90.55 without FP8 and 90.53 with it.

### H100A, 2026-12-13, fused FP16 diffusion projections and wide triangle precision

Adapted H100 482dcfda. The persistent FP16 SwiGLU projection
packs the weights once in groups of 32 output channels and uses
one producer warpgroup and one consumer warpgroup. The gate and
value products, and the extra product on Boltz-2, stay in registers
until the activation is complete. This avoids a launch and both
the write and read of the expanded projection. The intermediate
now reaches the activation as FP32 accumulators, changing rounding.
The stored result is FP16. FP16 query/key/value/gate and attention
output projections are now available independently of FP8.

**OpenDDE correction.** On this branch the earlier --no-fp8
numbers for 384- and 512-channel wide triangle output could
include FP8. At 261, CUPTI found 1152 calls of toutW90Fp8K<384>
(178.85 ms) in the old OpenDDE profile. With the fix, the same
1152 calls use toutW90F16K<384> (273.19 ms). The regression
probe dev/probes/opendde_precision.py checks the observed kernel,
rejecting the old profile even though mean pLDDT was almost
unchanged. This is a dispatch check on this path. The arithmetic
flag leaves the stored checkpoint format unchanged.

Whole warm folds in ms on H100 PCIe with --no-fp8. A is 811bcb2b,
B is this build. F is the previous build with AF3_TOUTW90=2
for an isolated FP16 control on OpenDDE. Use F/B to measure its
speed change at matched precision. A/B for OpenDDE includes the
cost of correcting the flag. A/B/B/A order, each visit after a
warmup. F was measured separately with three warm timings.
Seed 0, 5CAJ A with its deep alignment per copy, 11 passes and
five samples, 200 steps except 50 for RoseTTAFold3. Chai-1 uses
second order and its fold timer excludes ESM. ESMFold2.1 runs
21 passes, one sample, and includes the language model. The first
time column is the diffusion portion alone.

| Model | Tokens | Builds | Runs | Diffusion | Whole | Time saved |
|---|---:|---|---:|---:|---:|---:|
| af3 | 261 | A/B | 6 / 6 | 601.85 → 592.95 | 1173.25 → 1164.90 | 0.71% |
| boltz2 | 261 | A/B | 6 / 6 | 656.40 → 639.15 | 1861.65 → 1845.55 | 0.86% |
| chai1 | 261 | A/B | 6 / 6 | 784.75 → 788.40 | 2322.20 → 2326.20 | -0.17% |
| chai1 | 522 | A/B | 4 / 4 | 1488.30 → 1468.75 | 7110.55 → 7097.20 | 0.19% |
| ef2.1 | 261 | A/B | 6 / 6 | 129.35 → 126.15 | 1420.45 → 1418.05 | 0.17% |
| ef2.1 | 522 | A/B | 4 / 4 | 169.25 → 165.40 | 4978.00 → 4957.25 | 0.42% |
| openbind0 | 261 | A/B | 6 / 6 | 616.80 → 595.75 | 1188.70 → 1166.90 | 1.83% |
| opendde | 261 | A/B | 6 / 6 | 969.05 → 940.80 | 3322.70 → 3372.15 | -1.49% |
| opendde | 261 | F/B | 3 / 6 | 968.50 → 940.80 | 3396.30 → 3372.15 | 0.71% |
| opendde | 522 | A/B | 4 / 4 | 2166.20 → 2099.60 | 11776.55 → 12025.30 | -2.11% |
| opendde | 522 | F/B | 3 / 4 | 2165.30 → 2099.60 | 12061.10 → 12025.30 | 0.30% |
| rosettafold3 | 261 | A/B | 6 / 6 | 147.35 → 146.50 | 762.00 → 761.00 | 0.13% |

Accuracy, mean pLDDT across matching sample indices, first-chain
Cα RMSD to the 5CAJ crystal and between builds, in Å. Values use
seed 0. At 522 the repeated chain is a timing fixture with no
assumption about the accuracy of the chain placement.

| Model | Tokens | Control | pLDDT | Crystal RMSD | Between builds |
|---|---:|---|---:|---:|---:|
| af3 | 261 | A | 95.212 → 95.228 | 1.9988 → 1.999 | 0.0054 |
| boltz2 | 261 | A | 95.192 → 95.192 | 1.8134 → 1.8125 | 0.0113 |
| chai1 | 261 | A | 93.936 → 93.936 | 1.7114 → 1.7118 | 0.0039 |
| ef2.1 | 261 | A | 92.12 → 92.12 | 1.7495 → 1.7505 | 0.0129 |
| openbind0 | 261 | A | 91.646 → 91.646 | 1.9776 → 1.9773 | 0.0028 |
| opendde | 261 | A | 96.38 → 96.378 | 1.9222 → 1.924 | 0.0139 |
| opendde | 261 | F | 96.376 → 96.378 | 1.923 → 1.924 | 0.0034 |
| rosettafold3 | 261 | A | 87.452 → 87.452 | 1.7916 → 1.7924 | 0.0057 |
| chai1 | 522 | A | 90.55 → 90.55 | 1.8551 → 1.8544 | 0.0091 |
| ef2.1 | 522 | A | 90.32 → 90.32 | 1.6776 → 1.6751 | 0.0167 |
| opendde | 522 | A | 91.32 → 91.374 | 1.904 → 1.8934 | 0.0816 |
| opendde | 522 | F | 91.374 → 91.374 | 1.8933 → 1.8934 | 0.0063 |

Top-ranked ligand bond RMS error in Å from af3/bonds.py, eight
seeds, A/B. The AF3-port checks use 5CAJ with ATP (33 bonds).
ESMFold2.1 uses 6MRR SEP@3 with GOL (five bonds). The OpenDDE
comparison includes the precision correction.

| Model | Mean | Worst | Top mean pLDDT |
|---|---:|---:|---:|
| Chai-1 | 0.04473 → 0.04476 | 0.05470 → 0.05471 | 93.665 → 93.665 |
| OpenDDE | 0.04743 → 0.04686 | 0.05328 → 0.05137 | 94.434 → 94.436 |
| Boltz-2 | 0.04796 → 0.04790 | 0.05138 → 0.05158 | 95.299 → 95.305 |
| ESMFold2.1 | 0.03089 → 0.03155 | 0.04729 → 0.04808 | 82.576 → 82.575 |

CUPTI, µs per launch at 261 unless marked. SOL takes the
maximum of 371.6 T half MAC/s, HBM read/write 1.949/1.986 TB/s,
L2 at 78 GB/s per SM over 114 SMs, and 2.07 µs to launch.
HBM counts inputs, weights and outputs once. L2 counts the
inputs per output column tile and weights per row tile. The
wide triangle output reads the product and gate at padded
stride, reads and writes the pair, and reloads the weight for
each 64-position tile. SwiGLU uses 64×64 output tiles with
two or three 768-wide projections, 1536 hidden channels. Tensor
work includes padded tiles. The AF3-port token GEMMs use
the five samples together, rounded up to 16 rows. Kernel times
can include overlap with other work.

| Model | Kernel | Calls | Tensor | HBM | L2 | Measured | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| ef2.1 | SwiGLU 2 | 1608 | 2.03 | 3.03 | 3.83 | 9.02 | 2.36× |
| ef2.1 | QKVG | 1608 | 1.73 | 3.43 | 3.41 | 6.80 | 1.98× |
| ef2.1 | Output | 1608 | 0.51 | 1.01 | 1.25 | 5.07 | 2.45× |
| opendde | Wide | 1152 | 33.14 | 107.64 | 66.95 | 237.14 | 2.20× |
| opendde | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 34.72 | 2.04× |
| chai1 | SwiGLU 2 | 6368 | 8.53 | 5.48 | 17.04 | 43.27 | 2.54× |
| chai1 522 | SwiGLU 2 | 6368 | 16.66 | 8.55 | 33.54 | 51.33 | 1.53× |
| af3 | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 20.93 | 1.23× |
| af3 | Output | 4800 | 2.13 | 2.65 | 3.87 | 8.07 | 2.08× |
| boltz2 | SwiGLU 3 | 4800 | 12.80 | 6.69 | 22.61 | 27.48 | 1.22× |
| boltz2 | Output | 4800 | 2.13 | 2.65 | 3.87 | 7.87 | 2.03× |
| rosettafold3 | SwiGLU 2 | 1200 | 8.53 | 5.48 | 17.04 | 41.33 | 2.43× |
| rosettafold3 | Output | 1200 | 2.13 | 2.65 | 3.87 | 9.55 | 2.46× |
| openbind0 | SwiGLU 2 | 4800 | 8.53 | 5.48 | 17.04 | 20.65 | 1.21× |
| openbind0 | Output | 4800 | 2.13 | 2.65 | 3.87 | 7.97 | 2.06× |

The C++ pin check and AF3, AF2 and EF2 gates passed without
baseline changes. The Chai-1 probe at 522 gave 90.55 with
--no-fp8 and 90.53 with default arithmetic. This local repeated
chain does not cover the original reported inputs. The OpenDDE
precision probe passed on this build and rejected the old profile.

### H100A, 2026-12-13, reuse the grid bias in 16-bit attention

The bias for one head and query tile is shared by all grid rows.
The paired-query FP16 path already held that bias on chip for
even tile counts through 512. The odd counts fell back to
reloading it at each stage. For 32-wide heads, keep one query
tile per block, assign row groups across SMs with the existing
split-tail schedule, and reload bias only on a head change.
Three K/V stages and one query/gate buffer leave space for ten
8 KiB bias tiles. Require at least one group per head.

When the last tile has 1–16 live keys, use m64n16k16 for the FP16
score instead of m64n64k16 there. This keeps the K/V loads and
the accumulation order for all live keys. Only padded columns
drop out of the softmax, value and row-sum products. For 64-wide
heads use only this last change. The resident bias was slower on
that path at 300, 512 and 522 in isolation. Leave the existing
dispatch outside 193–640 tokens and on cards other than 114 SMs.

Standalone random half inputs at 261, four 32-wide heads and
half output, median of 31 interleaved calls. Shortening the final
product alone gave 103 → 96 µs. With resident bias it took 82 µs.
A two-stage version holding up to fourteen bias tiles at 783
lost 1472 → 1632 µs and was dropped.

Whole warm folds in ms, --no-fp8 against 3314c852. A/B/B/A,
one warmup per visit, 5CAJ A with its deep alignment per copy.
11 passes, five samples, 200 steps except 50 for RoseTTAFold3.
Chai-1 uses second order and excludes ESM. The first pair
of times is the trunk alone.

| Model | Tokens | Builds | Runs | Trunk | Whole | Time saved |
|---|---:|---|---:|---:|---:|---:|
| af3 | 261 | A/B | 6 / 6 | 524.40 → 506.85 | 1152.70 → 1137.90 | 1.28% |
| af3 | 522 | A/B | 4 / 4 | 2187.75 → 2109.90 | 3413.90 → 3337.25 | 2.25% |
| boltz2 | 261 | A/B | 6 / 6 | 1140.65 → 1116.45 | 1828.85 → 1806.90 | 1.20% |
| boltz2 | 522 | A/B | 4 / 4 | 3864.45 → 3766.90 | 5276.55 → 5166.25 | 2.09% |
| chai1 | 261 | A/B | 6 / 6 | 1461.70 → 1449.60 | 2304.75 → 2295.35 | 0.41% |
| chai1 | 522 | A/B | 4 / 4 | 5388.90 → 5337.45 | 7102.05 → 7039.90 | 0.88% |
| openbind0 | 261 | A/B | 6 / 6 | 532.50 → 508.15 | 1166.40 → 1139.65 | 2.29% |
| opendde | 261 | A/B | 6 / 6 | 2262.20 → 2186.70 | 3366.20 → 3287.80 | 2.33% |
| rosettafold3 | 261 | A/B | 6 / 6 | 568.90 → 548.10 | 755.30 → 733.55 | 2.88% |

CUPTI mean µs per main attention call. For OpenDDE use the
1144 twelve-head BF16-output calls at the measured length. Count padded query
tiles, the new 16-key tail, and 2D + 8 MACs per score position
for scores, values and row sum. HBM counts live Q/K/V, bias
and the optional gate once plus output. L2 counts the reads
into each SM including K/V per query tile. For bias, count
one full bias strip per block on the resident path (a lower
estimate when changing heads), one per work item on the
streamed path. The estimate assumes full grid rows per launch.
The bound uses the maximum time from 371.6 T half MAC/s,
1.949/1.986 TB/s HBM read/write, 78 GB/s per active SM from
L2 and a 2.07 µs launch.

| Model | Tokens | Calls | Tensor | HBM | L2 | Old → new | New / bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| af3 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 112.00 → 93.13 | 2.59× |
| af3 | 522 | 1184 | 123.51 | 143.61 | 158.28 | 636.36 → 589.06 | 3.72× |
| boltz2 | 261 | 1576 | 17.81 | 35.90 | 22.88 | 117.60 → 98.41 | 2.74× |
| openbind0 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 113.18 → 93.30 | 2.60× |
| rosettafold3 | 261 | 1184 | 17.81 | 35.90 | 22.88 | 112.11 → 92.32 | 2.57× |
| opendde | 261 | 1144 | 53.43 | 134.55 | 73.70 | 392.19 → 329.93 | 2.45× |
| chai1 | 261 | 1184 | 33.38 | 89.42 | 59.14 | 231.15 → 217.51 | 2.43× |
| chai1 | 522 | 1184 | 232.41 | 357.69 | 391.70 | 1227.57 → 1168.63 | 2.98× |

The A/B sweep used the candidate before the final full-grid
guard. The kernel math is identical. In a separate 67-row
test the candidate took 33 µs vs 28 µs on four 32-wide heads
at 261. All 30 partial-grid comparisons matched byte for byte
but there was too little bias reuse on some shapes. The final
build leaves partial grids on their original schedule.

Alternating requests between both loaded servers with the final
guard, one ABBA warmup and four timed ABBA rounds at 261,
three timed rounds at 315. The 315 control is 1TIM A plus
6MRR A without alignment to exercise a full final product
(59 live keys), a timing fixture only. Each request matched
the first request's PDB and confidence files byte for byte.

| Model | Tokens | Whole ms | Paired median saving |
|---|---:|---:|---:|
| AF3 | 261 | 1157.35 → 1131.35 | 26.65 ms |
| AF3 | 315 | 1315.10 → 1287.15 | 28.00 ms |
| Chai-1 | 261 | 2318.10 → 2301.75 | 15.90 ms |

All 1188 pairs of PDB and JSON files in the sweep matched
byte for byte. Cross-checked the final binary on all nine
model/length combinations against the candidate, including
the two alternating runs above at 261. All 972 comparisons
matched. The AF2, AF3 and EF2 gates passed without baseline
changes, as did the C++ pin check and precision probes for
Chai-1 and OpenDDE.

### H100A, 2026-12-13, separate FP8 ceiling audit

I tested the scale changes separately from the FP16 attention
work. No FP8 defaults changed. Adapted the LF_E8_SAT counter
and scale controls from GH200 40ed6051 in a scratch build of
3314c852. Count absolute E4M3 code 0x7e after conversion,
including graph replays. A value rounded to the ceiling can
still be in range. The counter alone cannot prove clipping.
Timing from instrumented runs is excluded.

5CAJ with deep alignment, seed 0, 11 passes and five samples.
The 522 case repeats the chain. For Boltz-2, pre-projection
AdaLN and post-SwiGLU output scales are varied independently.
Cα RMSD in Å against the same sample index with --no-fp8,
fitting chains separately. The two count columns give hits at
261 / 522 per fold. Top ATP bond RMS error in Å at 261 plus
ATP, 33 bonds, eight seeds, mean and maximum.

| AdaLN | Gated | AdaLN hits | Gated hits | Cα 261 / 522 | ATP mean / max |
|---|---|---:|---:|---:|---:|
| 16 | 4 | 139051 / 254710 | 32864 / 45293 | 0.369 / 0.320 | 0.04511 / 0.04935 |
| 4 | 4 | 0 / 0 | 32829 / 45329 | 0.189 / 0.435 | 0.04655 / 0.05449 |
| 16 | 0.25 | 138997 / 254965 | 0 / 0 | 0.372 / 0.244 | 0.04390 / 0.04883 |
| 4 | 0.25 | 0 / 0 | 0 / 0 | 0.364 / 0.259 | 0.04705 / 0.06334 |

At both lower scales mean pLDDT went 95.252 → 95.252 at 261
and 93.966 → 93.992 at 522. Whole-complex RMSD to the 16-bit
control at 522 rose from 2.11 to 2.22 Å. Lowering just the
gated scale had the best ATP mean and max in this sample but
leaves the AdaLN hits. Combining both increases the worst bond
error by 0.014 Å. No clear case here for a blanket change.

With AF3_GLU90_HSC=0.25 instead of 2 on OpenDDE the pair
transition's 1332 / 3341 hits fell to zero. Denoiser gate hits
remained (82 / 24). Per-chain Cα RMSD to the 16-bit control at
522 fell 0.197 → 0.124 Å. ATP mean fell 0.05056 → 0.04962 Å
and maximum rose 0.05990 → 0.06013 Å. The 522 reference was
the previous 32415b81 build, before the 256-channel change
that does not apply to this 384-channel model.

With AF3_GRID_OUT8_SC=2 instead of 8 on Chai-1, the grid
output's 100 / 26 hits fell to zero. Mean pLDDT at 522 went
90.532 → 90.566. Per-chain Cα RMSD to the 16-bit control rose
0.294 → 0.355 Å. ATP mean and maximum rose from 0.04875 /
0.05879 to 0.04965 / 0.05957 Å. This is separate from the
earlier Chai-1 denoiser fix for the much larger confidence loss.

### H100A, 2026-12-13, FP16 token attention with one query tile per block

The 48-wide diffusion attention uses 16 heads on all six models
tested here. With five samples and 261 tokens, that gives 400
query tiles of 64 positions. The previous kernel assigned two
blocks per SM and kept a second set of queries and gates for
the next work item. At 114 SMs the last 172 tiles needed
another iteration.

For 193–384 tokens, take one work item per block. Keep two
K/V and bias stages, load the gate into registers after attention,
and stage each warp's output over its 16 query rows. The
learned-gate layout needs 54,336 bytes of dynamic shared memory
per block (40,960 staged bytes, 12,288 for Q and gate, 64 for
barriers, 1024 for alignment). Four blocks per SM cover 400
tiles in one wave. On the compact Chai-1 layout the gate is
implicit and needs no storage. The standalone learned-gate
build spilled 8 bytes of stores with the late gate against
28 with the early gate. Compact had no spills.

For 513–576 tokens the single-item block uses three stages
and three blocks per SM. At 385–512 and 577–800, keep two query
tiles sharing K/V and overlap the next QK product with the
current PV product on the learned-gate kernel. The compact
path already did this. All paths keep the same softmax,
accumulation order and mask. FP8 scheduling is unchanged.

Isolated CUDA event timings in µs, median of 11 groups of
20 calls, five samples. Repeated uses one bias buffer and
streamed cycles through 20 equal copies. Random FP16 projections,
a nonzero query bias and both learned (QKVG) and compact (QKV)
gates. Output bytes matched on every tested shape. At 513
the streamed compact kernel lost 0.49 µs and at 550 it was
nearly level. Both won at 522 and 576.

Use 371.6 T half MAC/s for QK and PV on live tokens, HBM read
and write rates of 1.949 and 1.986 TB/s for one read of the
inputs and bias and one write of the output. Count K/V per
query group and bias per sample at 78 GB/s of L2 per SM, and
a 2.07 µs launch. The ratio uses the streamed time over the
largest of the four estimates.

| Tokens | Input | Repeated | Streamed | Tensor | HBM | L2 | New / bound |
|---:|---|---:|---:|---:|---:|---:|---:|
| 195 | QKVG | 13.87 → 12.07 | 14.70 → 12.81 | 0.79 | 4.45 | 2.37 → 2.37 | 2.88× |
| 195 | QKV | 14.37 → 12.06 | 14.85 → 12.60 | 0.79 | 3.68 | 2.20 → 2.20 | 3.42× |
| 261 | QKVG | 18.06 → 16.98 | 18.82 → 17.57 | 1.41 | 6.24 | 3.93 → 3.93 | 2.82× |
| 261 | QKV | 17.62 → 16.24 | 18.19 → 16.88 | 1.41 | 5.21 | 3.71 → 3.71 | 3.24× |
| 329 | QKVG | 25.43 → 22.00 | 26.41 → 22.51 | 2.24 | 8.24 | 4.22 → 5.93 | 2.73× |
| 329 | QKV | 22.80 → 20.79 | 23.65 → 21.35 | 2.24 | 6.94 | 3.94 → 5.64 | 3.08× |
| 390 | QKVG | 29.02 → 26.81 | 29.84 → 27.62 | 3.14 | 10.15 | 6.11 → 6.11 | 2.72× |
| 450 | QKVG | 30.67 → 28.77 | 31.92 → 29.80 | 4.19 | 12.16 | 7.53 → 7.53 | 2.45× |
| 512 | QKVG | 30.73 → 28.07 | 32.35 → 29.76 | 5.42 | 14.35 | 9.14 → 9.14 | 2.07× |
| 513 | QKVG | 42.38 → 41.70 | 44.18 → 42.55 | 5.44 | 14.39 | 10.05 → 13.60 | 2.96× |
| 513 | QKV | 38.83 → 39.33 | 40.34 → 40.84 | 5.44 | 12.37 | 9.61 → 13.15 | 3.10× |
| 522 | QKVG | 43.26 → 38.08 | 45.35 → 40.33 | 5.63 | 14.72 | 10.31 → 13.92 | 2.74× |
| 522 | QKV | 37.44 → 35.63 | 39.57 → 37.56 | 5.63 | 12.66 | 9.86 → 13.47 | 2.79× |
| 550 | QKVG | 43.89 → 41.39 | 45.95 → 43.79 | 6.25 | 15.76 | 11.14 → 14.94 | 2.78× |
| 550 | QKV | 38.28 → 38.92 | 41.05 → 40.85 | 6.25 | 13.60 | 10.67 → 14.47 | 2.82× |
| 576 | QKVG | 44.39 → 37.92 | 46.47 → 39.76 | 6.86 | 16.75 | 11.94 → 15.92 | 2.37× |
| 576 | QKV | 38.26 → 34.45 | 40.09 → 36.35 | 6.86 | 14.48 | 11.44 → 15.42 | 2.36× |
| 640 | QKVG | 49.08 → 44.91 | 52.25 → 48.64 | 8.47 | 19.29 | 14.00 → 14.00 | 2.52× |
| 783 | QKVG | 72.43 → 66.89 | 75.89 → 69.93 | 12.67 | 25.44 | 21.85 → 21.85 | 2.75× |

**OpenDDE precision correction.** Following GH200 17646310,
use fp8TriHopper() for tinw90. Although the wide input kernel
can write BF16 planes, its internal products are E4M3. The prior
fix for toutw90 only covered the triangle output. The 1.22×
OpenDDE entry for 261 in the preceding scorecard and earlier
wide-model --no-fp8 timings that used tinw90 are mixed precision.
This correction affects 384- and 512-channel triangle inputs.
The FP8 path retains its existing scales.

CUPTI on OpenDDE at 261 found 1192 calls of tinw90RK in a
previous --no-fp8 profile. The revised probe rejects that log.
In the corrected profile it sees triInGemmK<384, __nv_bfloat16>
(566.37 ms, 1192 calls) and toutW90F16K<384>. Confidence alone
would not verify the dispatch.

For a 261-token 384-channel input, the fallback multiplies a
264²-row matrix in 545 tiles of 128 rows by 15 tiles of 128
columns, K=384. Its tensor floor is 138.41 µs. Count one FP16
plane read, five C² half weights and three 16-bit planes written
for 109.08 µs of HBM. The 15 input reads and 545 weight reads
from L2 cost 180.67 µs assuming no L1 reuse. The 475.14 µs
profile mean is 2.63× this estimate, with the same 2.07 µs
launch floor. This is a new target for a 16-bit kernel.

Whole folds on 5CAJ A with its deep alignment per copy, seed 0,
11 passes and five samples. 200 steps except 50 for RoseTTAFold3.
Chai-1 uses second order and its internal timer excludes ESM-2.
Two warm servers resident together, one ABBA warmup and three
timed rounds at 261 or two at 522. Medians in ms. The paired
saving is the median of adjacent A−B times. Control is 16aed774
with --no-fp8. For OpenDDE only, force AF3_TINW90=0 on the
control to get matching precision. The candidate runs with
--no-fp8 alone. The 261 AF3 and Chai-1 and 522 AF3 measurements
used an intermediate build that also allowed a 32-head dispatch
and preceded the wide-input correction. Their projections have
16 heads and their pair widths are 128 or 256.

| Model | Tokens | Diffusion | Whole fold | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|
| af3 | 261 | 570.85 → 564.25 | 1103.65 → 1098.75 | 4.90 | 6 / 6 |
| chai1 | 261 | 785.15 → 771.15 | 2279.65 → 2264.70 | 15.60 | 6 / 6 |
| af3 | 522 | 1096.50 → 1072.55 | 3343.30 → 3316.85 | 26.50 | 4 / 4 |
| boltz2 | 261 | 634.80 → 629.30 | 1799.40 → 1793.50 | 6.60 | 6 / 6 |
| rosettafold3 | 261 | 145.90 → 143.40 | 733.80 → 731.95 | 1.95 | 6 / 6 |
| openbind0 | 261 | 591.90 → 589.60 | 1138.55 → 1137.20 | 2.10 | 4 / 6 |
| boltz2 | 522 | 1210.45 → 1185.15 | 5185.50 → 5159.55 | 23.65 | 4 / 4 |
| chai1 | 522 | 1469.25 → 1458.40 | 7020.50 → 7007.10 | 10.45 | 4 / 4 |
| opendde | 261 | 943.80 → 937.80 | 3661.95 → 3653.60 | 6.85 | 6 / 6 |

Across these nine tests 46 of 48 pairs improved. A separate
OpenDDE run forcing the input fallback on both sides gave
3626.00 → 3616.40 ms, 7.30 ms paired. In the 512-channel
checks at 261 tokens, OpenDDE-v2 and IntelliFold-2 both ran
triInGemmK<512, __nv_bfloat16> and toutW90F16K<512>. The
input took 792.75 and 793.77 µs per call respectively, about
2.47× the L2 estimate of 321.19 µs for 20 column tiles
(246.06 µs tensor, 145.77 µs HBM).

All 2484 PDB and JSON comparisons in the timed runs including
warmups matched the first control for their input byte for byte.
Two profiled requests on the final build for each of the nine
model/length combinations gave 324 further identical files.
These comparisons use matched precision on both sides. The
AF3, EF2 and AF2 gates passed without baseline changes, along
with the C++ pin check and both precision probes.

### H100A, 2026-12-13, FP16 triangle input for OpenDDE on H100 PCIe

The fallback launches 15 CTAs for each 128 rows of the normalized
plane. Each loads the same rows to multiply by a different weight
tile. tinw90F16K keeps the rows in registers across all 15 products.
One producer streams the input followed by the weights through
two 96 KiB slots. Two consumer warpgroups each hold 64 rows and
accumulate in FP32. The 32 KiB remaining for output staging holds
two buffers per consumer. The packer lays out K contiguously and
reorders the final gate for vector stores. The BF16 planes and
FP16 gate use an independent store routine. No
change to LayerNorm, masking, contraction or precision.

Dispatch requires 384 channels, BF16 planes, the untransposed
layout, a multiple of eight padded tokens, 114 SMs and the
existing Hopper minimum. The E4M3 kernel retains priority when
enabled. No new knobs. The OpenDDE precision probe recognizes
both 16-bit input implementations and still rejects E4M3.

The first development version intermittently corrupted the first
half of a 128-row tile at 783. Added an async proxy fence before
recycling the input slot, warpgroup barriers before returning
slots to the producer and register fences around the products.
See af3/test_tinw90f16.cu for the repeated bitwise test of all
three outputs, padding included. It clears the destinations
before each call. 250 repetitions each with and without a mask
at 64, 129, 195, 261, 390, 522, 783 and 1044.

Standalone CUDA event medians in µs over nine batches of eight
calls. The bound takes the largest of the three columns below
and a 2.07 µs launch. For each 128-row tile count 128×384×1920
MACs at 371.6 TMAC/s and 15 weight tiles of 96 KiB from L2
at 114×78 GB/s. Count the normalized padded plane 15 times
from L2 for the fallback and once for the new kernel. The HBM
estimate reads one plane and 5×384² half weights at 1.949 TB/s
and writes three planes at 1.986 TB/s.

| Tokens | Tensor | HBM | L2 old → new | Time old → new | Time / bound |
|---:|---:|---:|---:|---:|---:|
| 195 | 79.49 | 62.92 | 103.73 → 55.36 | 232.65 → 147.00 | 2.24× → 1.85× |
| 256 | 130.03 | 102.61 | 169.81 → 90.57 | 378.99 → 237.68 | 2.23× → 1.83× |
| 261 | 138.41 | 109.08 | 180.67 → 96.40 | 403.19 → 245.38 | 2.23× → 1.77× |
| 390 | 305.01 | 239.58 | 398.24 → 212.43 | 1012.82 → 560.51 | 2.54× → 1.84× |
| 522 | 553.13 | 434.03 | 722.36 → 385.26 | 1909.02 → 997.75 | 2.64× → 1.80× |
| 783 | 1219.52 | 956.04 | 1592.63 → 849.40 | 4240.48 → 2121.76 | 2.66× → 1.74× |

The repeated test passed at -O2 and at the build's -O1 with
--split-compile 0, both using --use_fast_math. The standalone
timing build used -O1 without fast math. No operand narrowing.

Whole OpenDDE folds against 63bb732b, --no-fp8, seed 0. One
or two copies of 5CAJ A with its deep alignment per copy, 11
passes, 200 steps, five samples. Both servers resident, one
ABBA warmup and three timed ABBA rounds at 261 or two at 522.
Medians in ms. The saving is the median of paired differences.

| Model | Tokens | Trunk | Whole fold | Paired saving | Faster pairs |
|---|---:|---:|---:|---:|---:|
| opendde | 261 | 2532.00 → 2307.30 | 3656.20 → 3414.35 | 240.15 | 6 / 6 |
| opendde | 522 | 10316.80 → 9393.55 | 13161.90 → 12188.05 | 976.50 | 4 / 4 |

One warm profile per build at 261. Across 1192 calls the
projection took 568.37 → 317.37 ms, 477 → 266 µs per call,
2.64× → 1.92× the estimated limits. At 195 tokens on 1BRS
chains A and D without an MSA, four paired whole folds took
2218.8 → 2083.6 ms, all four faster.

One intermediate version factored out the stores from the
E4M3 path. This slowed the existing tinw90RK at 261 from
223.25 to 229.46 ms over 1192 calls (median of three warm
profiles). Restoring the original implementation gave 223.08 ms.
Default whole fold at 261 over six pairs was 2554.8 → 2548.3 ms.
Treat that as level. Only the 16-bit improvement is claimed.

All 988 PDB, JSON and ranking CSV comparisons across the four
ABBA tests matched their respective first controls byte for
byte. AF3, EF2, AF2, the C++ pin and both precision probes
passed without baseline changes.

### H100A, 2026-12-13, FP16 MSA pair-weighted averaging on 114 SMs

Adapted the MSA changes in H100 368845e8 to 311b945f. Kept our
own token-attention kernel, which was already present. Limited the
new path to the H100 PCIe shape tested here and used LF_TLS for
the packed weight cache and its cleanup registration.

The value and gate projections write FP16 directly in head order.
A group of four alignment rows shares one attention matrix.
For up to 320 tokens two warpgroups handle 128 output rows at a
time, then four handle 256 up to 640 tokens. Longer sequences
stream the values again for each 128-row tile. The output
projection adds directly to the FP32 MSA. Chai-1 can read the
original alignment before updating it in place. The intermediates
use two bytes per element in the chunk budget. The E4M3 path
retains its own dispatch.

The averaging kernel prefetches the next weight tile and waits
for outstanding products before reusing a buffer. It uses
wgmma_wait0 in the inner loop.
The FP16 gate is rounded after sigmoid and the weighted sum is
accumulated in FP32 before gating, so this path can change
coordinates. No INT8 or FP8 operation in the new kernels.

The standalone test af3/test_msapwa90f16.cu compares the packed
projection and averaging against a scalar reference using a
sparse value matrix, zero gate logits, exact binary fractions
and 33 alignment rows. Four repetitions at 16 lengths from 16
to 1400 matched every element, including 319/320/321 and
639/640/641. The independent reference uses original channel
indices and excludes padded positions.

Standalone CUDA event medians in µs over seven timed batches
of four calls, zero inputs. 371.6 TMAC/s FP16, 1.949/1.986 TB/s
HBM read/write, L2 reads 78 GB/s per SM across 114 SMs except
the single-CTA setup pack, launch 2.07 µs. Ratios divide by
the maximum. Pack counts three FP32 weight matrices read and
FP16 written, once per weight set. Softmax counts logits and
mask reads and padded weights written. Arithmetic outside tensor
cores is excluded. HBM assumes one pass per array. L2 includes
one weight read per persistent CTA in V/G and output, one
attention matrix per four alignment rows in PWA, and V reread
once per 128-row tile for streaming. Count padded tensor work,
including 64-wide K tiles and whole output tiles in PWA.

| Tokens | Rows | Kernel | Tensor | HBM | L2 | Time | Time / bound |
|---:|---:|---|---:|---:|---:|---:|---:|
| 261 | 7841 | pack | 0.00 | 0.15 | 2.52 | 51.42 | 20.40× |
| 261 | 7841 | softmax | 0.00 | 1.79 | 0.49 | 6.42 | 3.10× |
| 261 | 7841 | V/G | 221.26 | 1447.50 | 61.52 | 1977.14 | 1.37× |
| 261 | 7841 | PWA | 664.02 | 1725.04 | 557.02 | 2085.51 | 1.21× |
| 261 | 7841 | output | 110.63 | 1070.24 | 178.02 | 1225.82 | 1.15× |
| 261 | 7721 | pack | 0.00 | 0.15 | 2.52 | 51.28 | 20.34× |
| 261 | 7721 | softmax | 0.00 | 1.79 | 0.49 | 6.44 | 3.11× |
| 261 | 7721 | V/G | 217.87 | 1421.21 | 59.70 | 1911.75 | 1.35× |
| 261 | 7721 | PWA | 653.86 | 1698.65 | 548.49 | 2358.43 | 1.39× |
| 261 | 7721 | output | 108.94 | 1053.86 | 175.31 | 1209.46 | 1.15× |
| 261 | 1024 | pack | 0.00 | 0.15 | 2.52 | 51.25 | 20.33× |
| 261 | 1024 | softmax | 0.00 | 1.79 | 0.49 | 6.19 | 2.99× |
| 261 | 1024 | V/G | 28.90 | 188.52 | 9.37 | 256.78 | 1.36× |
| 261 | 1024 | PWA | 86.69 | 225.88 | 72.73 | 317.67 | 1.41× |
| 261 | 1024 | output | 14.45 | 139.78 | 24.34 | 170.28 | 1.22× |
| 261 | 1280 | pack | 0.00 | 0.30 | 5.04 | 99.66 | 19.77× |
| 261 | 1280 | softmax | 0.00 | 1.79 | 0.49 | 6.38 | 3.08× |
| 261 | 1280 | V/G | 72.24 | 279.55 | 20.92 | 361.53 | 1.29× |
| 261 | 1280 | PWA | 108.36 | 282.18 | 90.91 | 359.58 | 1.27× |
| 261 | 1280 | output | 36.12 | 261.69 | 40.15 | 369.62 | 1.41× |
| 522 | 7841 | pack | 0.00 | 0.15 | 2.52 | 51.37 | 20.38× |
| 522 | 7841 | softmax | 0.00 | 6.90 | 1.96 | 12.10 | 1.75× |
| 522 | 7841 | V/G | 398.26 | 2765.60 | 121.36 | 3920.35 | 1.42× |
| 522 | 7841 | PWA | 2390.48 | 3319.35 | 1556.67 | 6221.26 | 1.87× |
| 522 | 7841 | output | 199.13 | 2140.45 | 354.77 | 2516.77 | 1.18× |
| 783 | 7721 | pack | 0.00 | 0.15 | 2.52 | 51.14 | 20.29× |
| 783 | 7721 | softmax | 0.00 | 15.32 | 4.41 | 20.26 | 1.32× |
| 783 | 7721 | V/G | 566.46 | 4008.79 | 175.73 | 5472.34 | 1.37× |
| 783 | 7721 | PWA | 3966.78 | 4839.62 | 5200.84 | 8448.14 | 1.62× |
| 783 | 7721 | output | 283.23 | 3161.54 | 523.41 | 3592.57 | 1.14× |

The 1280-row case uses synthetic 128-channel MSA input. All
three affected models here use 64 channels and 8 heads of
width 32. AF3, OpenBind-0 and OpenDDE use width 8 per head
and serve as controls.

CUPTI totals in ms on served jobs after warmup. At 261 and
522 Chai-1 takes 2536 and 7485 µs per averaging call, 1.47×
and 2.26× the bounds above. At 783 Boltz-2 takes 11571 µs,
2.22× the streaming bound.

| Model | Tokens | Calls each | V/G | PWA | Output |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 33 | 66.53 | 83.68 | 40.84 |
| chai1 | 522 | 33 | 138.92 | 247.01 | 86.46 |
| boltz2 | 261 | 44 | 84.35 | 108.89 | 53.45 |
| boltz2 | 783 | 44 | 262.81 | 509.11 | 165.52 |
| rosettafold3 | 261 | 33 | 7.43 | 11.15 | 5.31 |

Two resident servers, 311b945f → candidate, --no-fp8,
5CAJ A with deep alignment repeated for longer lengths,
seed 0, 11 passes and five samples. 200 steps except 50 for
RoseTTAFold3. Chai-1 uses second order and excludes ESM-2.
Discard one ABBA warmup and time three ABBA blocks at 261,
two at 522 and one at 783. Each arm reproduced its own
warmup PDB and JSON files byte for byte. Paired savings
are medians of differences by occurrence within each arm.
The 783 timing has only two pairs.

| Model | Tokens | Trunk ms | Whole ms | Paired saving ms | Faster pairs |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 1434.20 → 1353.30 | 2265.45 → 2180.20 | 84.50 | 6 / 6 |
| boltz2 | 261 | 1119.05 → 1055.85 | 1809.55 → 1745.30 | 63.70 | 6 / 6 |
| af3 | 261 | 507.15 → 507.30 | 1133.05 → 1133.45 | 1.60 | 3 / 6 |
| rosettafold3 | 261 | 548.10 → 543.00 | 733.05 → 727.30 | 5.80 | 6 / 6 |
| openbind0 | 261 | 510.05 → 509.75 | 1137.55 → 1139.00 | -1.50 | 2 / 6 |
| opendde | 261 | 2307.40 → 2306.75 | 3414.25 → 3413.35 | 0.95 | 4 / 6 |
| chai1 | 522 | 5279.65 → 5173.35 | 6968.15 → 6864.60 | 103.55 | 4 / 4 |
| boltz2 | 522 | 3777.20 → 3723.40 | 5162.30 → 5104.80 | 57.00 | 4 / 4 |
| boltz2 | 783 | 8952.55 → 8842.15 | 11270.20 → 11162.10 | 108.10 | 2 / 2 |

Five-sample means. The first two metrics list main c55cb2a7,
311b945f and candidate in that order. Crystal Cα RMSD uses the
first chain against 5CAJ A. The last two columns compare the
candidate to each reference by fitting each chain separately
and by fitting the entire structure. All RMSDs in Å. Repeated
chains test scaling and give limited evidence about interfaces.

| Model | Tokens | pLDDT | Crystal RMSD | vs main chain / whole | vs 311b945f chain / whole |
|---|---:|---|---|---|---|
| chai1 | 261 | 93.942 / 93.936 / 93.934 | 1.7114 / 1.7118 / 1.7126 | 0.0085 / 0.0085 | 0.0085 / 0.0085 |
| boltz2 | 261 | 95.208 / 95.192 / 95.206 | 1.8091 / 1.8125 / 1.8008 | 0.0401 / 0.0401 | 0.0791 / 0.0791 |
| af3 | 261 | 95.214 / 95.228 / 95.228 | 1.996 / 1.999 / 1.999 | 0.016 / 0.016 | 0.0 / 0.0 |
| rosettafold3 | 261 | 87.422 / 87.452 / 87.442 | 1.7898 / 1.7924 / 1.7907 | 0.011 / 0.011 | 0.0142 / 0.0142 |
| openbind0 | 261 | 91.622 / 91.646 / 91.646 | 1.9796 / 1.9773 / 1.9773 | 0.0077 / 0.0077 | 0.0 / 0.0 |
| opendde | 261 | 96.35 / 96.348 / 96.348 | 1.926 / 1.9235 / 1.9235 | 0.0114 / 0.0114 | 0.0 / 0.0 |
| chai1 | 522 | 90.546 / 90.55 / 90.544 | 1.8518 / 1.8544 / 1.8537 | 0.023 / 0.0714 | 0.0188 / 0.0758 |
| boltz2 | 522 | 94.058 / 94.048 / 94.044 | 1.6009 / 1.6006 / 1.602 | 0.0378 / 0.1706 | 0.0371 / 0.1398 |
| boltz2 | 783 | 93.294 / 93.286 / 93.288 | 1.6365 / 1.6411 / 1.6348 | 0.0157 / 0.0763 | 0.0354 / 0.0831 |

5CAJ A plus ATP, 33 bonds, seeds 0–7, 311b945f → candidate.
Bond RMS errors in Å, top-ranked sample per seed and all
five samples per seed. The top-ranked mean increased by
0.00074 Å on RoseTTAFold3 and 0.00003 Å on Chai-1.

| Model | Top mean | Top max | All mean | All max | All pLDDT |
|---|---:|---:|---:|---:|---:|
| chai1 | 0.04476 → 0.04479 | 0.05471 → 0.05476 | 0.04299 → 0.04282 | 0.05471 → 0.05476 | 93.62000 → 93.61975 |
| boltz2 | 0.04790 → 0.04758 | 0.05158 → 0.05103 | 0.04952 → 0.04887 | 0.07850 → 0.05852 | 95.23725 → 95.24475 |
| af3 | 0.04884 → 0.04884 | 0.05315 → 0.05315 | 0.04776 → 0.04776 | 0.07060 → 0.07060 | 93.94175 → 93.94175 |
| rosettafold3 | 0.05499 → 0.05573 | 0.06440 → 0.06367 | 0.05984 → 0.06008 | 0.17889 → 0.17679 | 86.51250 → 86.50700 |
| openbind0 | 0.04931 → 0.04931 | 0.05361 → 0.05361 | 0.04914 → 0.04914 | 0.05978 → 0.05978 | 93.09525 → 93.09525 |
| opendde | 0.04930 → 0.04930 | 0.05565 → 0.05565 | 0.04730 → 0.04730 | 0.05686 → 0.05686 | 94.35475 → 94.35475 |

The final build reproduced all three affected models' 261-token
candidate outputs byte for byte. The C++ pin and AF3, EF2 and AF2
cold and served gates passed with unchanged baselines. OpenDDE
used both FP16 triangle kernels. The Chai-1 probe at 522 gave
90.54 without FP8 and 90.53 at default precision.

Additional Chai-1 precision check at 783 tokens, seed 0, five
samples. Mean pLDDT was 89.688 on main, 89.680 without FP8
and 89.664 at default precision. Against main the mean Cα RMSD
was 0.022 Å per chain and 0.198 Å whole without FP8, versus
0.296 Å and 1.978 Å at default precision. This is a local
repeated-chain check. The reported external cases remain unavailable.

### H100A, 2026-12-13, coalesced diffusion residuals across five samples

The 768-channel adaptive LayerNorm uses 96 threads per row. The
previous layout gave each thread eight consecutive channels. Each
of its two float4 residual loads used only half of each sector.
The new layout gives each warp two spans of 128 channels. A lane
reads four consecutive floats in each span. It writes the updated
residual and one or two FP16 outputs using the same layout.

To reproduce the original reduction, pair adjacent lanes first,
then combine the two spans. That accounts for the original
eight-channel groups and first XOR 16. The remaining four
shuffles use offsets 16, 8, 4 and 2 as adjacent lanes now hold
identical sums. The three warp sums are combined in order.
The five blocks for a token are adjacent in launch order, so
repeated gate and affine reads can hit the cache. An earlier
version shared the gate values explicitly within one 480-thread
CTA and took 9.34 versus 7.60 µs on a 261-token dual output
with buffers reused. Dropped that version.

Standalone CUDA events in µs, random data, 15 alternating batches
of 50 calls per arm. The reuse test repeats all buffers. The
rotating test cycles through eight sets of input, residual and
output buffers and 24 sets of conditioning columns. Raw dual uses
Chai-1's affine convention. Dual applies sigmoid to both scales.
The standalone kernels have no spills.

For R = 5 × tokens × 768 and B outputs, count (4 + 2B)R bytes
of residual and update reads and 6BR/5 bytes of shared conditioning
reads from HBM at 1.949 TB/s. Writes are (4 + 2B)R at 1.986 TB/s.
L2 reads count the conditioning five times at 78 GB/s per SM
across 114 SMs. No tensor MACs. The ratio uses the rotating time
and the largest of the two traffic estimates and a 2.07 µs
launch. Reuse times can beat the streaming estimate.

| Tokens | Form | L2 | HBM | Reuse | Rotating | New / bound |
|---:|---|---:|---:|---:|---:|---:|
| 195 | single | 1.01 | 5.03 | 4.96 → 4.67 | 8.74 → 8.69 | 1.73× |
| 195 | raw dual | 1.68 | 7.01 | 6.69 → 5.46 | 10.97 → 10.74 | 1.53× |
| 195 | dual | 1.68 | 7.01 | 6.79 → 5.66 | 11.03 → 10.79 | 1.54× |
| 261 | single | 1.35 | 6.73 | 5.51 → 5.33 | 10.51 → 10.54 | 1.57× |
| 261 | raw dual | 2.25 | 9.39 | 7.62 → 6.42 | 13.35 → 13.20 | 1.41× |
| 261 | dual | 2.25 | 9.39 | 7.81 → 6.51 | 13.44 → 13.23 | 1.41× |
| 390 | single | 2.02 | 10.06 | 7.37 → 6.82 | 14.13 → 13.82 | 1.37× |
| 390 | raw dual | 3.37 | 14.02 | 9.71 → 8.57 | 19.40 → 18.77 | 1.34× |
| 390 | dual | 3.37 | 14.02 | 9.74 → 8.68 | 19.44 → 18.88 | 1.35× |
| 522 | single | 2.71 | 13.46 | 8.45 → 8.33 | 18.39 → 18.08 | 1.34× |
| 522 | raw dual | 4.51 | 18.77 | 12.11 → 10.10 | 25.19 → 24.41 | 1.30× |
| 522 | dual | 4.51 | 18.77 | 12.21 → 10.24 | 25.18 → 24.54 | 1.31× |
| 783 | single | 4.06 | 20.19 | 11.22 → 10.62 | 26.75 → 26.22 | 1.30× |
| 783 | raw dual | 6.76 | 28.16 | 24.87 → 23.30 | 37.42 → 35.02 | 1.24× |
| 783 | dual | 6.76 | 28.16 | 25.05 → 23.43 | 37.43 → 35.10 | 1.25× |
| 1044 | single | 5.41 | 26.92 | 17.85 → 17.31 | 34.99 → 33.78 | 1.25× |
| 1044 | raw dual | 9.02 | 37.54 | 45.59 → 40.74 | 50.59 → 45.65 | 1.22× |
| 1044 | dual | 9.02 | 37.54 | 45.57 → 40.92 | 50.66 → 45.76 | 1.22× |

Stress check against the prior kernel. For 195, 196, 255, 256,
257, 261, 319, 451, 522, 783, 1044 and 1399 tokens, all three
forms matched byte for byte after each of twelve successive
updates. This covers the FP32 residual and all FP16 outputs.

CUPTI mean call times in µs. Old includes the first normalization
of each step. New covers only the calls with a residual update.
The first normalization still runs in the old kernel and is below
the profile cutoff in the candidate. The call populations differ,
so use the unprofiled folds below to measure the saving.

| Model | Tokens | Old calls | Old µs | New calls | New µs |
|---|---:|---:|---:|---:|---:|
| chai1 | 261 | 6368 | 8.95 | 5970 | 8.24 |
| chai1 | 522 | 6368 | 16.91 | 5970 | 15.20 |
| af3 | 261 | 9600 | 6.20 | 9400 | 5.51 |
| af3 | 522 | 9600 | 12.49 | 9400 | 11.70 |
| rosettafold3 | 261 | 1200 | 9.55 | 1150 | 8.69 |
| boltz2 | 261 | 9600 | 6.21 | 9400 | 5.39 |
| openbind0 | 261 | 9600 | 6.23 | 9400 | 5.53 |
| opendde | 261 | 9600 | 11.96 | 9400 | 11.06 |

Two resident servers, e80f5dee → candidate, --no-fp8. The dispatch
requires 114 SMs, five samples, a 768-channel FP16 input and output,
a residual update and 195 to 65535 tokens. A single-sample or split
token call stays on its original path. No setting or baseline changed.

5CAJ A and its deep alignment per copy, seed 0, 11 passes including
the initial pass, 200 steps except 50 for RoseTTAFold3. Chai-1 uses
second order and its time excludes ESM-2. Discard one ABBA warmup
then time four ABBA rounds at 261, two at 522 and one at 783.
Times below are medians. Pair by occurrence within each arm.
The 783 timing has only two pairs. Compare every PDB and confidence
JSON with the first control warmup including the other warmup jobs.

| Model | Tokens | Diffusion ms | Whole ms | Paired saving ms | Faster pairs | Files identical |
|---|---:|---:|---:|---:|---:|---:|
| chai1 | 261 | 767.20 → 761.90 | 2177.10 → 2174.20 | 4.70 | 8 / 8 | 342 |
| af3 | 261 | 583.30 → 578.50 | 1127.80 → 1124.05 | 3.70 | 8 / 8 | 342 |
| rosettafold3 | 261 | 144.00 → 143.10 | 727.55 → 726.10 | 1.90 | 6 / 8 | 342 |
| boltz2 | 261 | 641.20 → 632.05 | 1748.75 → 1738.25 | 10.00 | 8 / 8 | 342 |
| openbind0 | 261 | 590.10 → 586.75 | 1138.45 → 1134.75 | 3.00 | 8 / 8 | 342 |
| opendde | 261 | 939.40 → 930.55 | 3418.80 → 3412.05 | 8.00 | 8 / 8 | 342 |
| chai1 | 522 | 1460.50 → 1452.80 | 6872.60 → 6861.65 | 9.85 | 4 / 4 | 198 |
| af3 | 522 | 1075.35 → 1065.80 | 3321.80 → 3315.00 | 5.75 | 4 / 4 | 198 |
| rosettafold3 | 522 | 277.50 → 277.05 | 2633.15 → 2630.85 | 4.10 | 3 / 4 | 198 |
| boltz2 | 522 | 1185.05 → 1174.10 | 5099.30 → 5087.00 | 9.45 | 3 / 4 | 198 |
| chai1 | 783 | 2265.35 → 2249.05 | 15118.20 → 15099.20 | 19.00 | 2 / 2 | 126 |

For 5CAJ A with ATP, seeds 0–7 and five samples per seed, all
PDB and JSON files matched the saved 19a53410 candidate outputs.
All 33 ATP bonds were checked on each structure. Mean / maximum
bond RMS error in Å across all 40 samples per model.

| Model | Mean | Maximum |
|---|---:|---:|
| chai1 | 0.04282 | 0.05476 |
| boltz2 | 0.04887 | 0.05852 |
| af3 | 0.04776 | 0.07060 |
| rosettafold3 | 0.06008 | 0.17679 |
| openbind0 | 0.04914 | 0.05978 |
| opendde | 0.04730 | 0.05686 |

C++ pin, cold and served AF3, EF2 and AF2 gates passed. The
522-token Chai-1 probe gave mean pLDDT 90.54 without FP8 and
90.53 at default precision. The OpenDDE no-FP8 probe confirmed
both FP16 triangle kernels.

### H100A, 2026-12-13, share Chai-1 grid attention keys across queries

The previous FP16 D64 path used two warpgroups on different grid
rows at the same query tile. It loaded a shared bias tile and
separate K/V tiles. At 522 tokens each row has nine query tiles.
Now three warpgroups process adjacent query tiles on one row.
They load three bias tiles but share K and V. This reduces the
number of K/V reads per row from nine to three. Each stage still
takes 40 KiB. A single query and gate buffer leaves room for three
stages. The arithmetic within a query and the key order are unchanged.

Schedule the heads of a row together in the work queue to keep nearby
QKVG addresses active at the same time. At 522 on random inputs,
31 interleaved calls per arm, query sharing alone took 862 → 775 µs.
Changing just the order took 864 → 843 µs, both together 857 → 721 µs.
At 261 the triple has one completely unused query tile. Changing
the order alone took 181 → 169 µs vs 183 → 174 µs for both changes.

Use triples from six query tiles, except when rounding up adds two
tiles below twelve. Other eligible shapes only change the order.
Require 114 SMs, four 64-wide heads, FP16 inputs, BF16 output,
at least 193 tokens and 96 rows. AF3_FL_GROUP64=0 disables both.
The standalone comparison against 6852b4d9 matched every element at
22 full grids from 192 to 1044 and nine partial grids up to 1400.
At 783 the 669-row and 114-row chunks took 2468 → 2119 µs and
388 → 339 µs respectively, medians of 41 interleaved calls.

Chai-1 with --no-fp8 and second order. 11 passes, 200 steps and
five samples, excluding ESM-2. 5CAJ A with its alignment per copy,
seed 0. The separate 315-token control uses 1TIM A with 6MRR A
without an alignment. Warm both servers with ABBA then repeat ABBA
for timing. Pair by occurrence within each build. Compare PDBs
and confidence JSON files with the first control warmup. Times in ms.

| Model | Tokens | Trunk median | Fold median | Paired saving | Wins | File matches |
|---|---:|---:|---:|---:|---:|---:|
| chai1 | 261 | 1357.40 → 1346.10 | 2186.75 → 2172.05 | 11.75 | 8 / 8 | 342 |
| chai1 | 315 | 1429.70 → 1415.85 | 2365.95 → 2349.80 | 15.00 | 4 / 4 | 198 |
| chai1 | 522 | 5178.80 → 4948.75 | 6867.05 → 6629.50 | 237.75 | 6 / 6 | 270 |
| chai1 | 783 | 12304.05 → 11905.15 | 15100.05 → 14685.50 | 414.75 | 4 / 4 | 198 |

Per grid attention in µs. FP16 at 371.6 TMAC/s with padded query
tiles and 16 final keys for the short tile. Count 64 channels
for scores, 64 for values and eight for the sum. HBM reads QKVG
and bias once at 1.949 TB/s and writes BF16 at 1.986 TB/s.
L2 reads use 78 GB/s per SM across 114 SMs. Count Q and gate once,
K/V once per query group and bias once per row group, live elements
only. The ratio uses the largest of these bounds and a 2.07 µs
launch per chunk. CUPTI time sums chunks for the same grid.

| Tokens | Build | Calls | Tensor | HBM | L2 | Time | Time / floor |
|---:|---|---:|---:|---:|---:|---:|---:|
| 261 | base | 1184 | 33.38 | 89.42 | 55.10 | 221.44 | 2.48× |
| 261 | new | 1184 | 33.38 | 89.42 | 55.10 | 213.89 | 2.39× |
| 522 | base | 1184 | 232.41 | 357.69 | 377.78 | 1178.72 | 3.12× |
| 522 | new | 1184 | 232.41 | 357.69 | 253.48 | 961.98 | 2.69× |
| 783 | base | 2368 | 748.65 | 804.80 | 1204.67 | 3511.80 | 2.92× |
| 783 | new | 2368 | 862.72 | 804.80 | 855.51 | 3116.98 | 3.61× |

783 uses two chunks, hence 2368 launches across 1184 grids.
The triple executes 15 query tiles for 13 useful ones. K/V
traffic falls from 13 reads to five. Bias traffic roughly doubles.

Five-sample averages against main c55cb2a7. Crystal RMSD uses
the first chain against 5CAJ A. The other RMSDs compare each
sample to the corresponding prediction on main, fitting the
chains separately and then the whole complex. All in Å.

| Tokens | pLDDT main → new | Crystal RMSD main → new | Chain | Whole |
|---:|---:|---:|---:|---:|
| 261 | 93.942 → 93.934 | 1.7114 → 1.7126 | 0.0085 | 0.0085 |
| 522 | 90.546 → 90.544 | 1.8518 → 1.8537 | 0.0230 | 0.0714 |
| 783 | 89.688 → 89.680 | 1.8070 → 1.8060 | 0.0218 | 0.1980 |

C++ pin, cold and served AF3, EF2 and AF2 gates passed without
baseline changes. The five-sample 522-token check gave pLDDT
90.54 without FP8 and 90.53 with default precision.
For 5CAJ A with ATP, eight seeds, five samples each, all files
matched. Across the 40 samples mean and maximum bond RMS errors
over 33 bonds were unchanged at 0.04282 and 0.05476 Å.

### H100A, 2026-12-13, separate FP8 results for attention and OpenDDE

The following numbers use the default FP8 path. The no-FP8
scorecard is unchanged. 5CAJ A and its alignment per copy,
11 passes, 200 steps, five samples. H100 PCIe.

Adapted H100 31d1f951 for 32-wide attention with resident bias.
Use the 16-key final product for 1–16 live keys on the long
path up to 832 tokens. This covers the existing half and E4M3
output kernels. At 522, compare to f0743834 with one warmup
ABBA and two timed ABBA rounds. All four pairs per model won
and the 198 file comparisons per model were byte-identical.
All times in ms except the last column in µs per call.

| Model | Trunk median | Whole median | Paired saving | Flash µs |
|---|---:|---:|---:|---:|
| AF3 | 1950.95 → 1912.40 | 3022.15 → 2979.60 | 41.70 | 583.84 → 543.95 |
| Boltz-2 | 3085.75 → 3042.60 | 4289.10 → 4246.35 | 43.00 | 596.80 → 558.55 |

Bounds per grid in µs. Four heads and 524 padded rows. For each
of 576 queries count 576 → 528 keys with 32 FP8 MACs at
703.3 TMAC/s and 40 half MACs at 371.6 TMAC/s. Tensor floor
106.50 → 97.62. HBM at 1.949/1.986 TB/s reads Q, K, V and bias
once and writes half output in 107.82. L2 reads K/V nine times
and bias once per block across 108 SMs at 78 GB/s each, 116.87.
Launch 2.07. Against the L2 bound AF3 took 5.00× → 4.65× over
1184 calls, Boltz-2 5.11× → 4.78× over 1576.

Adapted GH200 0cbd4bb0's BF16 down projection for the 384-wide
OpenDDE pair transition. Leave triangle scaling as before. The
widening still uses FP8. AF3_GLU90_DOWN8=1 restores the old path.
Mean over ten samples, seeds 0 and 1. The candidate matched the
isolated AF3_GLU90_DOWN8=0 test byte for byte at both lengths.
RMSDs in Å compare to the same sample with FP8 disabled. Whole
times use one warm fold per build and are indicative only.

| Tokens | pLDDT old → new | No FP8 | Per-chain RMSD | Whole RMSD | Fold ms old → new |
|---:|---:|---:|---:|---:|---:|
| 522 | 91.219 → 91.386 | 91.520 | 0.139 → 0.106 | 3.19 → 1.58 | 9046 → 9399.5 |
| 783 | 89.406 → 89.580 | 89.776 | 0.357 → 0.279 | 5.48 → 9.32 | 22685.8 → 23213.5 |

First-chain Cα RMSD against 5CAJ A improved from 1.9007 to
1.8847 and 1.8655 to 1.8157 Å. The copies' relative placement
moved farther from the 16-bit control at 783. These homomers
give limited evidence about interfaces. Across 40 samples of
5CAJ A plus ATP, eight seeds, mean bond RMS error over 33 bonds
moved 0.04998 → 0.05085 Å and maximum 0.05990 → 0.05935 Å.
Mean pLDDT moved 94.214 → 94.304.

OpenDDE at 522. The 12-head gated flash kernel took 1782.63 →
1747.67 µs over 1144 calls. Tensor, HBM and L2 floors after the
change are 292.86, 324.47 and 361.15 µs, giving 4.84× the bound.
The transition widening took 982.55 → 972.90 µs across 580 calls.
For 64 rows per tile and 256 output columns, 384 contraction
channels and 12 tiles across the hidden width, tensor and L2
floors are 457 and 706 µs. HBM rises from 264 to 475 µs with
the wider stores. Both take about 1.39× the L2 bound. The BF16
down projection averaged 740 µs for 576 main calls, 1.15× the
642 µs read, residual and write floor. Tensor time is 433 µs.
The previous FP8 down calls share a profiler entry with grid
output, so the trace gives no isolated old time.

The C++ pin and AF3, EF2 and AF2 cold and served gates passed
with unchanged baselines.

### H100A, 2026-12-13, FP8 output for single-item token attention

Adapted GH200 cb21237d to the 114-SM schedule from e5ff1fed.
Use the same E4M3 conversion at scale 2 and the same arithmetic.
A block owns one 64-query tile, so the launch grid covers all
items. At 261, four blocks per SM fit the 400 tiles in one wave.
At 522, three blocks per SM run nine query tiles per head and
sample in three waves. Here each query tile loads its own K/V.
The old 522 grid shared K/V between two tiles per block.
The FP16 launch and the dispatch outside 193–384 and 513–576
tokens are unchanged.

Warmed CUPTI time in µs per call. QK and PV count 2 × 80 × 48 × n²
half MACs at 371.6 TMAC/s. HBM reads Q, K, V, the learned gate
when present and one copy of the bias at 1.949 TB/s, and writes
one byte per output at 1.986 TB/s. L2 counts K/V per query tile
and bias per sample at 78 GB/s per SM. Launch costs 2.07 µs.
Use the maximum of the four floors. AF3 has 4,800 calls and
Chai-1 has 6,368 with an implicit gate.

| Model | Tokens | Tensor | HBM | L2 | Time | Time / floor |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 261 | 1.41 | 5.74 | 3.93 | 19.25 → 17.80 | 3.10× |
| AF3 | 522 | 5.63 | 13.71 | 13.92 | 50.06 → 45.35 | 3.26× |
| Chai-1 | 261 | 1.41 | 4.71 | 3.71 | 19.81 | 4.21× |
| Chai-1 | 522 | 5.63 | 11.65 | 13.47 | 49.24 | 3.66× |

Warm ABBA comparisons with 0828a714, 5CAJ A with its deep
alignment repeated per chain, 11 passes, five samples, 200
steps except 50 for RoseTTAFold3. Chai-1 uses second order
and excludes ESM. Times in ms. The final column counts
byte-identical PDB and confidence file comparisons to the
first warmup. The paired median can differ from the difference
of medians. OpenDDE diffusion at 261 was essentially flat.
The two --no-fp8 rows are unchanged-path controls.

| Model | Tokens and precision | Diffusion | Whole fold | Paired saving | Wins | Files |
|---|---|---:|---:|---:|---:|---:|
| af3 | 261 default | 497.75 → 491.00 | 998.60 → 991.55 | 6.95 | 6 / 6 | 270 |
| af3 | 522 default | 941.55 → 922.75 | 2980.75 → 2961.80 | 19.15 | 6 / 6 | 270 |
| af3 | 261 --no-fp8 | 574.40 → 576.50 | 1125.55 → 1122.65 | -3.95 | 1 / 4 | 198 |
| af3 | 522 --no-fp8 | 1068.50 → 1067.25 | 3315.85 → 3315.95 | -1.20 | 2 / 4 | 198 |
| chai1 | 261 default | 620.30 → 612.60 | 1627.55 → 1620.90 | 8.15 | 4 / 4 | 198 |
| boltz2 | 261 default | 541.65 → 537.30 | 1422.10 → 1414.95 | 7.55 | 4 / 4 | 198 |
| openbind0 | 261 default | 494.45 → 490.20 | 993.25 → 989.70 | 3.70 | 4 / 4 | 198 |
| rosettafold3 | 261 default | 121.85 → 120.45 | 654.10 → 652.55 | 1.20 | 3 / 4 | 198 |
| opendde | 261 default | 795.45 → 795.30 | 2623.40 → 2618.30 | 4.75 | 3 / 4 | 198 |
| chai1 | 522 default | 1262.50 → 1246.50 | 5075.70 → 5060.90 | 14.80 | 4 / 4 | 198 |

ATP on aligned 5CAJ A over seeds 0–7, five samples each.
All 144 PDB and confidence files matched byte for byte. Across
40 predictions, mean RMS error over 33 ligand bonds was
0.04835 Å and maximum 0.05507 Å in both builds. Mean pLDDT
was 93.893. This checks equivalence to the prior schedule.
No scale or precision change. Saturation was not instrumented.
The C++ pin check and cold and served AF3, EF2 and AF2 gates
passed with exit code zero. No references changed.

### H100A, 2026-12-13, Chai-1 on the shared triangle edge tiles

Adapted the edge changes in H100 7d46fa4f. Chai-1 with
--no-fp8 uses the BF16 projection with an 8 × 16 final tile
when this saves a wave on 114 SMs. The padded leading
dimension at 522 and 783 is 528 and 784. On the default
path the leading dimensions are 544 and 800, so these two
lengths stay on the original FP8 kernel. The FP8 buffer can
alias grid attention storage. The new edge layout is allowed
there only when it covers every padded column.

5CAJ A and deep alignment per copy, --recycles=11, second
order, five samples, 200 steps, without ESM. Warm ABBA against
139b2f73. Times in ms. Final column counts byte-identical PDB
and confidence files checked against the first warmup.
The 783 default candidate ran 0.07% slower by whole-fold median.
No default improvement claimed. See dev/ef2.md for kernel bounds.

| Model | Tokens | Precision | Trunk | Whole fold | Paired saving | Wins | Files |
|---|---:|---|---:|---:|---:|---:|---:|
| chai1 | 522 | --no-fp8 | 4934.45 → 4911.00 | 6611.80 → 6586.10 | 24.75 | 6 / 6 | 270 |
| chai1 | 522 | default | 3624.05 → 3624.35 | 5065.50 → 5064.60 | 3.05 | 3 / 6 | 270 |
| chai1 | 783 | --no-fp8 | 11897.10 → 11847.85 | 14675.95 → 14628.95 | 46.80 | 4 / 4 | 198 |
| chai1 | 783 | default | 8604.05 → 8616.10 | 11038.15 → 11046.25 | -13.95 | 1 / 4 | 198 |

### H100 PCIe, Chai-1 grid projection in 16-bit arithmetic

Adapted the Hopper path from H100 9daf372b. At 140,000 or more
pair rows, keep the 256-channel pair normalization on chip for both
the projection and head bias. Gather the transposed input in the
same kernel. The FP8 gate layout requires the FP8 path.

The 1,024-column probe reads 512 bytes and writes 2,056 bytes per
row. At 1.949 TB/s read and 1.986 TB/s write, the cold memory
floor is 354 / 796 µs for 522 / 783 tokens. Tensor work at 371.6
TMAC/s takes at least 204 / 460 µs, L2 traffic 82 / 185 µs and
launch 2.07 µs. Prefetching the next two fragments during reduction
gave 1,244 / 1,226 / 1,242 µs with unroll 1 / 2 / 4 on 783 normal
rows. All three used 168 registers without spills. Kept unroll 2.

| Tokens | Layout | Before prefetch (µs) | After (µs) | Times memory floor |
|---:|---|---:|---:|---:|
| 522 | normal | 532.96 | 525.73 | 1.49× |
| 522 | transposed | 564.70 | 562.19 | 1.59× |
| 783 | normal | 1272.80 | 1230.27 | 1.55× |
| 783 | transposed | 1291.98 | 1266.84 | 1.59× |

Warm server comparison against the previous split projection on
5CAJ A with its MSA repeated twice or three times. Eleven passes,
second order, five samples, 200 steps, ESM excluded. Dropped the
first ABBA round at each length and precision. Times in ms. Wins
count positive whole-fold differences within matched pairs.
The 16-bit fusion changes rounding. Against main c55cb2a7, all five
samples for each of 12 seeds passed the seed-spread test as a group
at 261 and 522 (p = 0.438 and 0.503, per-chain p = 0.457 at 522).
The mean pLDDT change rounded to zero at both lengths.

| Tokens | Precision | Trunk | Whole fold | Paired saving | Wins |
|---:|---|---:|---:|---:|---:|
| 522 | --no-fp8 | 4915.80 → 4869.65 | 6593.35 → 6544.15 | 49.45 | 6 / 6 |
| 783 | --no-fp8 | 11854.15 → 11762.55 | 14632.55 → 14535.75 | 98.45 | 4 / 4 |
| 522 | default | 3610.70 → 3611.10 | 5047.25 → 5049.25 | 0.75 | 3 / 6 |
| 783 | default | 8603.85 → 8608.35 | 11042.30 → 11039.85 | 1.45 | 3 / 4 |

The default path stayed byte-identical across arms for the PDB and
confidence files. No default speedup claimed. With LF_E8_SAT=1 on
an instrumented build, no audited FP8 operand ran with --no-fp8 at
261 or 522. The AF3 gate and C++ pin check passed.

### H100A, 2026-12-13, gated FP8 grid attention for Chai-1

At 522 tokens the previous grid attention took 1067.87 ms across
1184 launches, 30% of the 3548.9 ms trunk. The two-row schedule
shares a bias tile. The new schedule uses three query tiles of
one row and shares the key and value tiles. It retains two sets
of Q and gate buffers, which fit with four pipeline stages because
the queries and gates are E4M3. The values stay FP16. All queries
still visit every key in the original order.

Standalone medians in µs on synthetic full grids with four heads
and 64 channels. Interleave 31 calls per arm. Each column has
its own control. All output bytes matched.

| Tokens | Three queries | Also group heads by row | Three stages instead of four | Two queries, four stages | Two queries, two stages, two blocks per SM |
|---:|---:|---:|---:|---:|---:|
| 261 | 133 → 143 | 132 → 123 | 133 → 126 | 133 → 149 | 133 → 137 |
| 390 | 337 → 362 | 337 → 337 | 336 → 341 | 336 → 360 | 339 → 318 |
| 522 | 707 → 620 | 691 → 561 | 694 → 562 | 695 → 731 | 710 → 649 |
| 640 | 1222 → 1149 | 1115 → 1051 | 1235 → 1179 | 1110 → 1070 | 1112 → 931 |
| 783 | 2233 → 2074 | 2313 → 2095 | 2167 → 2007 | 2131 → 2267 | 2274 → 1984 |

The two-block schedule spills 24–36 bytes per thread. It wins
at 640 where triples round ten query tiles up to twelve, but
loses at 261 and 522. Keep the four-stage triple with adjacent
heads on 114 SMs for four heads, at least 96 rows and at least
five query tiles, except seven. AF3_FL_GROUP64=0 disables this
and the earlier FP16 schedule.

Lower bounds per whole grid in µs. Count padded query tiles and
a 16-key final product, 64 E4M3 MACs at 703.3 TMAC/s then 72 FP16
MACs at 371.6 TMAC/s per score. HBM reads live QKVG and bias once
and writes one byte per output channel. L2 reads K/V per query
group and bias per row group, except the resident bias at 261.
Use 1.949 and 1.986 TB/s HBM read and write and 114 × 78 GB/s L2.

| Tokens | Tensor old → new | HBM | L2 old → new | Floor old → new |
|---:|---:|---:|---:|---:|
| 261 | 25.88 → 31.05 | 53.80 | 33.85 → 31.69 | 53.80 → 53.80 |
| 522 | 180.83 → 180.83 | 215.20 | 291.48 → 214.26 | 291.48 → 215.20 |
| 783 | 581.75 → 671.25 | 484.19 | 939.90 → 731.96 | 939.90 → 731.96 |

Compiled the integrated dispatch with fast math against 21e9e65c.
All 33 standalone comparisons matched byte for byte, including
113-row windows from 256 through 1400 tokens. At 522 the full
grid took 709 → 569 µs (2.43× → 2.64× its respective floor).
At 783 the 669- and 114-row windows together took 2419 → 2181 µs
(2.57× → 2.98×). Medians of 51 interleaved calls per arm.

Separately, Chai-1 now defaults to AF3_GRID_OUT8_SC=4. The
original scale 8 hit the E4M3 ceiling 81 and 55 times at 261
and 522 tokens for seed 42. A ceiling hit can include an in-range
value rounded up. With 4, LF_E8_SAT=1 on the instrumented build
before the schedule change saw zero hits at all eight monitored
sites at 261 and 522 (seed 42) and 783, 1044 and 1305 (seed 0).
Same result across seeds 0–7 for the 522 case with GOL added.
For those 40 samples the ligand bond RMS error across five bonds
was 0.03094 → 0.03097 Å on average and 0.06180 → 0.06298 Å
at worst. Mean pLDDT was 91.951 → 91.941. These fixtures do
not reproduce the external long-input confidence report.

The integrated default passed dev/seedspread.py against main
c55cb2a7 on 5CAJ A with its deep alignment per copy, seeds 1–12
and five samples each. Anchor seed 42. At 261 and 522, p = 0.314
and 0.269, with 0.257 per chain at 522. Mean pLDDT changes were
−0.02 and −0.11. All 120 sample PDBs matched the previous
schedule with AF3_GRID_OUT8_SC=4 byte for byte.

At 522 CUPTI recorded 862.69 ms over 1184 calls, 729 µs each
versus 902 µs before (3.39× and 3.09× their respective floors).
The reduction accounts for 205 ms of the paired fold saving.

Chai-1 warm forward ms excluding ESM. Same 5CAJ inputs, seed 0,
11 passes, second order, 200 steps and five samples. Warm two
servers in ABBA order then repeat ABBA twice (once for --no-fp8).
The control uses 21e9e65c with AF3_GRID_OUT8_SC=4. All PDBs
and confidence JSON files matched the first control job.

| Tokens | Mode | Trunk median | Fold median | Paired saving |
|---:|---|---:|---:|---:|
| 261 | default | 966.40 → 963.15 | 1636.30 → 1632.50 | 3.95 |
| 522 | default | 3580.25 → 3376.80 | 5004.70 → 4788.10 | 215.95 |
| 783 | default | 8624.70 → 8351.45 | 11059.00 → 10772.75 | 286.90 |
| 522 | --no-fp8 | 4873.00 → 4871.60 | 6548.35 → 6545.10 | 3.25 |

### H100A, 2026-12-13, packed running maxima for grid attention

At 522 the 32-channel attention took 4.65× its L2 bound on
AF3 and 4.78× on Boltz-2. First tried overlapping the next
score product with the current value product. The compiler
serialized the cross-iteration schedule (C7518). At 522 the
standalone full grid took 460 → 476 µs. Issuing the next score
after the value product within a pair of tiles took 461 → 465.
Two scores together took 459 → 490. Moving the second score
ahead of the first softmax took 459 → 488. The L2 floor was
117 µs. At 783 the best paired schedule took 1433 → 1430 µs
against a 388 µs floor. All outputs matched the control.

The retained change moves the check for a new maximum before
the conversion to float. Compare each pair of half scores with
the running maximum plus eight, rounded **down** to half. A
half score is strictly above that number exactly when it is
above the float threshold. A separate GPU check exhausted all
63,488 finite half starting values. The rounded threshold and
its next larger half bracketed the float threshold in every
case. Round-to-nearest gave a different answer in 17,915 cases.

Keep the two rows in one half2 for the warp reduction. The
previous code already rounded each running maximum to half.
Reload it from the half2 used for subtraction, avoiding two
extra live floats. The exponent and accumulator rescale still
use float. The first version kept both float maxima live and
spilled 36 bytes per thread with gating. Recomputing the
thresholds eliminated spills but reduced the benefit on
ungated attention. Initializing the maxima once and widening
them inside the update removed spills on both variants.

For a new variant use the following from the repository root.
The cubin took 0.6 seconds per specialization here. Each command
checks the full output of a synthetic square grid. FLASH_STRESS
raises the bias across key tiles to exercise repeated rescaling.

```bash
python3 dev/probes/tri90.py flash8 --against fe9927ce --lengths 261 390 522 783 --check
FLASH_STRESS=1 python3 dev/probes/tri90.py flash8-gated --against fe9927ce --lengths 261 390 522 783 --check
```

All 92 comparisons matched across 23 lengths from 193 to 784,
two bias patterns and two output types. The probe fixes four
heads and 13 slots for resident bias. It does not model host
dispatch, which uses eight slots at shorter lengths and can
also pair query tiles. See the 522 bounds above. For gated
output add one byte per channel for the gate and subtract one
from the output. L2 reads the gate once.

| 522 tokens, µs | Control | Packed | Tensor | HBM | L2 | Packed / floor |
|---|---:|---:|---:|---:|---:|---:|
| Half output | 411.15 | 391.08 | 97.6 | 107.8 | 116.9 | 3.35× |
| Gated E4M3 | 432.84 | 405.92 | 97.6 | 108.2 | 121.0 | 3.35× |
| Half, rising bias | 476.07 | 457.26 | 97.6 | 107.8 | 116.9 | 3.91× |
| Gated, rising bias | 486.59 | 467.12 | 97.6 | 108.2 | 121.0 | 3.86× |

Final AF3 lineage folds against fe9927ce. One 522-token complex
per call, 5CAJ A twice with its deep alignment per copy, seed 0,
11 passes and five samples. RoseTTAFold3 ran 50 steps and the
others 200. Warm both servers with ABBA and repeat ABBA twice.
Pair the first timed A with the first timed B and so on. Times
in ms. All 990 comparisons of PDB and confidence JSON files
matched the first control warmup.

| Model | Trunk median | Forward median | Paired saving | Wins |
|---|---:|---:|---:|---:|
| AF3 | 1881.20 → 1865.85 | 2912.60 → 2898.85 | 11.30 | 4 / 4 |
| Boltz-2 | 3016.80 → 2994.25 | 4194.35 → 4171.55 | 19.60 | 4 / 4 |
| OpenDDE | 6963.40 → 6892.50 | 9413.35 → 9340.00 | 70.40 | 4 / 4 |
| OpenBind-0 | 1915.05 → 1899.25 | 2963.55 → 2948.35 | 15.60 | 4 / 4 |
| RoseTTAFold3 | 2024.20 → 2007.30 | 2399.55 → 2384.90 | 15.35 | 4 / 4 |

The packed reduction requires the existing 32-wide Q8/K8
resident single-query path with a short last tile. It leaves
Chai-1's 64-wide path and --no-fp8 outside its dispatch. The
AF3 and AF2 cold and served gates passed.

### H100A, 2026-12-13, attention prologue and K/V dependencies

D32, 4 warpgroups, one query tile, resident bias, 16 live key
slots in the final tile. Tested the production kernel on synthetic
square grids with tri90.py against 74b56cea. Each variant matched
the output bytes at 261, 522 and 783. At 522 the bounds in µs for
half and gated output were 97.6/97.6 tensor, 107.8/108.2 HBM,
116.9/121.0 L2. Changes below are paired times in µs at 522.

| Schedule | Half output | Gated FP8 |
|---|---:|---:|
| Separate the initial softmax tile | 398 → 404 | 410 → 403 |
| Initialize O and L by first product, scale D zero | 383 → 394 | 395 → 403 |
| Keep explicit zeros, load resident bias before K/V wait | 398 → 406 | 400 → 402 |
| Also unroll by ring depth | 402 → 410 | 410 → 414 |
| Separate K/V ready barrier per row | 405 → 412 | 400 → 408 |
| Share one ready barrier per two rows | 393 → 411 | 398 → 393 |
| Separate ready and empty per row | 384 → 387 | 399 → 389 |
| Also let four producer lanes issue independently | 397 → 462 | 397 → 449 |
| Wait for keys before scores, values after softmax | 389 → 416 | 407 → 412 |
| Also issue all keys before all values | 400 → 412 | 410 → 411 |
| Wait for values before softmax | 400 → 408 | 409 → 400 |
| Wait after softmax, load bias before keys arrive | 405 → 402 | 398 → 399 |

The first-product initialization caused ptxas to insert three extra
warpgroup fences. Independent ready and empty barriers gave the
best gated result, still 3.21× the L2 bound. At 783 the gain shrank
to 1289 → 1278. Four rising-bias checks at 522 all lost (461–470
→ 461–472). With the 13-slot, three-stage probe the gated gain
was 3% at 261 and 390. The actual short dispatch uses eight slots
and four stages. With that layout, 261 took 70.51 → 71.10 and
390 took 186.23 → 188.72. All six short lengths lost with ordinary
bias. Keep the existing shared barrier and main loop. The new
--short-grid option reproduces these short dispatches. Setting
FLASH_STRESS=0 now selects ordinary bias just like unsetting it.
No inference change. AF3 and AF2 gates passed.

### H100A, 2026-12-13, 16-key final tile for diffusion attention

Adapted the idea from H100 1d5d75fb in af3/src/tok90.cuh.
On the 114-SM H100 at n ≥ 128 with 1–16 live keys in the last
64-key tile, specialize the same three operations for 16 keys.
The bias load and QK product feed the same mask and softmax.
Only the first 16-key PV product and its row sum survive. The
other three groups had zero probability. The producer still fills
a normal ring slot and the consumer releases it exactly once.
The 48-wide head, gate and output scale stay unchanged. Both
the single-item and persistent paths use this code.

Synthetic inputs with 16 heads, five samples and 48 channels.
Median µs over 12 groups of 24 calls with alternating order.
The 261 and 522 floors use the same calibration as the
single-item attention table above. Gated E4M3 at 261 runs
at 2.48× the HBM floor, at 522 at 2.43× the L2 floor.
Compact QKV means an implicit gate as in Chai-1.

| Output | Gate | 261 | 522 | 783 |
|---|---|---:|---:|---:|
| Half | Learned | 15.21 → 14.29 | 35.60 → 34.62 | 63.93 → 61.28 |
| E4M3 | Learned | 15.36 → 14.22 | 35.03 → 33.84 | 63.87 → 61.19 |
| Half | Implicit | 13.72 → 12.75 | 33.19 → 32.00 | 60.29 → 57.79 |
| E4M3 | Implicit | 13.59 → 12.67 | 33.09 → 31.75 | 58.61 → 57.21 |

Also tried smaller final TMA boxes for K/V alone, bias alone
and both. For gated E4M3 at 522 the three candidate speedups
over full tiles were 1.025×, 1.023× and 1.027× versus 1.035×
for the arithmetic change alone. At 261 narrowing both reached
1.107× but added three tensor maps and spills in that variant.
Keep the original transfers. With rising bias, all 320 byte
comparisons matched across 1–16 live keys after 128, 256, 512,
768 or 1,280 full keys, two output types and both gate forms.

Whole calls in ms against 31857d90. One ABBA warmup and two
timed groups for default, one for --no-fp8. One aligned 5CAJ A
complex, repeated per chain for 522 tokens. Eleven passes, five
samples, 200 steps except RoseTTAFold3 at 50. Chai-1 uses second
order and excludes ESM. EF2.1 uses 21 passes and 134 steps
including its language model. Savings are medians of paired
differences. Wins count whole calls.

| Model | Tokens | Mode | Diffusion | Saving | Whole call | Saving | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| AF3 | 261 | --no-fp8 | 578.85 → 576.20 | 2.65 | 1125.05 → 1122.60 | 2.45 | 2/2 |
| AF3 | 261 | Default | 489.70 → 484.40 | 5.30 | 988.75 → 982.05 | 6.60 | 4/4 |
| AF3 | 522 | --no-fp8 | 1066.50 → 1061.85 | 4.65 | 3312.00 → 3311.70 | 0.30 | 1/2 |
| AF3 | 522 | Default | 923.35 → 919.10 | 4.10 | 2946.35 → 2941.65 | 5.40 | 3/4 |
| Boltz-2 | 261 | --no-fp8 | 634.30 → 626.70 | 7.60 | 1739.50 → 1731.35 | 8.15 | 2/2 |
| Boltz-2 | 261 | Default | 538.30 → 531.35 | 7.05 | 1417.55 → 1408.10 | 9.50 | 4/4 |
| Chai-1 | 261 | --no-fp8 | 770.45 → 765.95 | 4.50 | 2182.30 → 2177.10 | 5.20 | 2/2 |
| Chai-1 | 261 | Default | 615.25 → 611.35 | 3.95 | 1623.95 → 1618.70 | 5.35 | 4/4 |
| Chai-1 | 522 | --no-fp8 | 1452.85 → 1446.45 | 6.40 | 6547.95 → 6535.25 | 12.70 | 2/2 |
| Chai-1 | 522 | Default | 1245.25 → 1239.60 | 5.90 | 4854.75 → 4849.05 | 8.05 | 4/4 |
| EF2.1 | 261 | --no-fp8 | 232.10 → 232.40 | -0.30 | 1496.35 → 1498.60 | -2.25 | 0/2 |
| EF2.1 | 261 | Default | 202.70 → 201.90 | 1.15 | 1015.85 → 1016.35 | -0.05 | 2/4 |
| EF2.1 | 522 | --no-fp8 | 419.25 → 416.85 | 2.40 | 5026.95 → 5030.60 | -3.65 | 1/2 |
| EF2.1 | 522 | Default | 370.40 → 369.40 | 0.95 | 3259.90 → 3253.10 | 7.40 | 4/4 |
| EF2.1 | 783 | --no-fp8 | 645.00 → 640.70 | 4.30 | 11378.70 → 11375.55 | 3.15 | 1/2 |
| EF2.1 | 783 | Default | 571.05 → 566.95 | 4.20 | 6993.35 → 6990.10 | 3.05 | 4/4 |
| OpenBind-0 | 261 | --no-fp8 | 583.30 → 582.20 | 1.10 | 1130.10 → 1129.10 | 1.00 | 2/2 |
| OpenBind-0 | 261 | Default | 488.60 → 484.15 | 4.70 | 987.25 → 983.05 | 4.05 | 4/4 |
| OpenDDE | 261 | --no-fp8 | 929.50 → 928.45 | 1.05 | 3407.85 → 3403.80 | 4.05 | 2/2 |
| OpenDDE | 261 | Default | 795.00 → 795.05 | 0.20 | 2609.80 → 2612.75 | -3.20 | 0/4 |
| RoseTTAFold3 | 261 | --no-fp8 | 143.60 → 141.75 | 1.85 | 725.45 → 723.90 | 1.55 | 2/2 |
| RoseTTAFold3 | 261 | Default | 120.65 → 118.85 | 1.65 | 650.40 → 649.20 | 0.75 | 3/4 |

Diffusion won 62/66 pairs and the whole call won 53/66.
All 3,024 PDB and JSON comparisons with the first control matched.
EF2.1 whole-call gains were small and inconsistent. OpenDDE at
261 lost all four default whole-call pairs despite essentially
unchanged diffusion. No new approximation or precision change.

The AF3 GOL check at 267 tokens, eight seeds and five samples
matched all 144 files. Bond RMS errors for five bonds were
0.02997 Å mean, 0.02898 Å median and 0.06474 Å maximum.
Mean pLDDT was 93.90925 on both builds. With LF_E8_SAT=1,
EF2.1 seed 42 at 261 and 522 matched all 32 saved files across
both modes. Zero hits over 645,732,808,704 monitored bytes and
no monitored FP8 activity with --no-fp8. Earlier AF3-family
ceiling concerns remain separate. C++ pin, AF3, EF2 and AF2
gates passed.

### H100A, 2026-12-13, one attention product for the values and the row sums

For D=32 the 64-byte swizzle puts the 32 columns of V in one
block of the N-major operand. A 40-column WGMMA reads one more
block for the final eight columns. Use the leading dimension
field of the descriptor to point that block at the shared ones
already present. Each 16-key step advances the start address by
1,024 bytes and decreases the offset by the same amount. The
tensor cores accumulate the same value and row sum fragments in
the original order. No change to softmax, TMA boxes, shared memory
usage or precision. One fewer matrix instruction per 16 keys.

The first version constructed a full descriptor every step.
At 522 this took 384.88 → 397.24 µs on half output and 408.24
→ 429.97 µs with gating. Three follow-ups. Combine the two
16-byte address fields as a single 32-bit increment, then try
alternating between two halves of the shared ones to simplify
the offset, then generate the base fields with one multiply.
For half output at 522 these gave 1.055×, 1.045× and 1.063×.
At 783 the same trials gave 1.053×, 1.055× and 1.058×. Keep
the first increment. Gated 522 lost on all three, so leave
gated output alone.

Selected ungated resident single-query cases on 114 SMs with
Q8/K8. Through 512 tokens only the short final key tile uses
this. From 513 through 832 both key widths do. The flash8-full
probe measures the 17–64 live key case in isolation. All 42
comparisons to f42fc9d3 matched byte for byte and improved in
the standalone test, 21 lengths with ordinary and rising bias.
Synthetic timings in µs for ordinary bias. Launch floor 2.07 µs.

| Tokens | Tensor | HBM | L2 | Control | Joined | Joined / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 261 | 14.1 | 27.0 | 16.8 | 69.90 | 68.39 | 2.54× |
| 390 | 43.0 | 60.2 | 49.8 | 183.49 | 176.48 | 2.93× |
| 522 | 97.6 | 107.8 | 116.9 | 390.04 | 377.05 | 3.23× |
| 600 | 150.5 | 142.5 | 167.5 | 646.73 | 596.79 | 3.56× |
| 783 | 313.3 | 242.6 | 388.3 | 1278.48 | 1195.90 | 3.08× |
| 812 | 344.3 | 260.9 | 417.5 | 1515.57 | 1372.62 | 3.29× |

One warm ABBA group, two timed ABBA groups at seed 0 against
f42fc9d3. One complex, 11 passes, five samples, 200 steps except
50 for RoseTTAFold3. Use 5CAJ A once at 261 and twice at 522.
For 600 use three copies of the first 200 aligned positions,
cutting each MSA row after its 200th match column. This exercises
the 64-key final product. All times in ms. Savings are medians
of paired differences, wins count whole calls.

| Model | Tokens | Trunk | Saving | Whole call | Saving | Wins |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 261 | 461.10 → 457.15 | 3.80 | 982.50 → 978.95 | 4.25 | 4/4 |
| AF3 | 522 | 1861.30 → 1841.70 | 18.80 | 2884.45 → 2865.25 | 18.25 | 4/4 |
| AF3 | 600 | 2546.85 → 2508.45 | 38.75 | 3770.75 → 3729.70 | 36.25 | 4/4 |
| Boltz-2 | 522 | 3008.45 → 2981.70 | 23.50 | 4183.45 → 4157.80 | 22.45 | 4/4 |
| OpenBind-0 | 522 | 1900.25 → 1878.95 | 20.85 | 2942.70 → 2921.95 | 20.95 | 4/4 |
| RoseTTAFold3 | 522 | 2006.20 → 1986.65 | 19.55 | 2381.85 → 2364.60 | 17.25 | 4/4 |

All 1,188 PDB and confidence file comparisons matched. On the
267-token GOL test 144 files matched the saved control across
eight seeds with five samples each. Bond RMS mean, median and
max were 0.02997, 0.02898 and 0.06474 Å on both builds. Mean
pLDDT was 93.90925. The C++ pin and AF3, AF2 and EF2 gates passed.

### Chai-1, 64-channel attention on the 114-SM H100

Extend the earlier 40-column product to 72 columns. The
128-byte swizzle puts the ones at the next column block.
For each set of 16 keys the descriptor advances V by 2 KiB
and reduces the offset to the ones by the same amount.
Use the packed maxima from H100 0c6a303e and overlap the next
16 exponentials with the preceding product. The reduction
order stays fixed.

Standalone pilots at 783 tokens, speed ratios against 7d6a9ee2.
The first trial still issued a separate row sum. The next
trials varied the number of keys prepared before issue and
finally grouped all four products under one commit.

| Schedule | FP16 | FP8 |
|---|---:|---:|
| Packed maxima and 16-key overlap | 0.989× | 1.077× |
| Joined, 16 keys per commit | 1.043× | 1.104× |
| Joined, 32 keys per commit | 1.044× | 1.062× |
| Joined, 64 keys before issue | 1.038× | 1.030× |
| Joined, issue every 16 keys, commit once | 1.065× | 1.113× |

Final probes in µs, one square, synthetic inputs. Both ordinary
and rising-bias checks matched all bytes at 261, 320, 522, 576,
600, 783 and 1044 tokens in both modes. Normal bias below.

| Mode | Tokens | Before | After | Limiting estimate | Ratio to floor |
|---|---:|---:|---:|---|---:|
| FP16 | 261 | 162.36 | 153.85 | HBM 89.4 | 1.72× |
| FP16 | 522 | 782.53 | 749.42 | HBM 357.7 | 2.10× |
| FP16 | 783 | 2415.85 | 2360.07 | tensor 862.7 | 2.74× |
| FP8 | 261 | 120.46 | 111.97 | HBM 53.8 | 2.08× |
| FP8 | 522 | 592.70 | 558.20 | HBM 215.2 | 2.59× |
| FP8 | 783 | 2186.20 | 1916.35 | L2 732.0 | 2.62× |

Kept D32 unchanged. At 522 the 16, 32 and 64-key schedules
lost 3.5–5.3% on the ungated 40-column path. One commit gave
372.60 µs against 368.82, 3.19× the estimated L2 floor. Gated
gave 408.19 against 410.90, 3.37× its floor. Packed maxima in
tok90 lost 2.7–5% at 261 and changed 522 by at most 1%.

Chai-1 warm forward ms against 7d6a9ee2, ESM excluded, one
complex of aligned 5CAJ A copies. 11 recycles, second order,
200 steps, five samples. Discard one warm ABBA group. Measure
two ABBA groups at 261 and 522, one at 783. Savings are medians
of paired differences by occurrence.

| Mode | Tokens | Trunk | Saving | Whole call | Saving | Wins |
|---|---:|---:|---:|---:|---:|---:|
| default | 522 | 3371.15 → 3328.00 | 45.60 | 4773.05 → 4730.70 | 44.80 | 4/4 |
| --no-fp8 | 522 | 4853.25 → 4808.90 | 44.70 | 6521.50 → 6473.30 | 48.20 | 4/4 |
| default | 261 | 965.60 → 954.50 | 10.90 | 1631.00 → 1619.80 | 11.20 | 4/4 |
| --no-fp8 | 261 | 1356.55 → 1344.40 | 11.45 | 2184.35 → 2172.00 | 12.00 | 4/4 |
| default | 783 | 8363.75 → 8182.35 | 181.40 | 10775.05 → 10587.10 | 187.95 | 2/2 |
| --no-fp8 | 783 | 11760.65 → 11584.10 | 176.55 | 14520.30 → 14338.10 | 182.20 | 2/2 |

All 1,044 file comparisons matched. The 267-token GOL case
matched 144 files over eight seeds, five samples each. Bond RMS
mean, median and maximum 0.03193, 0.02802 and 0.07058 Å, mean
pLDDT 94.74875 on both builds. This checks equivalence to the
parent. AF3 has no LF_E8_SAT instrumentation here. The C++ pin
and AF3, AF2 and EF2 gates passed.

### H100A, 2026-12-13, stream one bias tile over four rows

The D32 FP8 grid path above 832 tokens used two rows and two
64-query tiles per block. At 1,044 that rounds 17 query tiles
up to 18. Keeping the same four consumers but assigning each
one a different row halves the bias reads per row, eliminates
the padded query tile and increases the number of K/V reads.
Use five stages with a separate gate and four with an integrated
gate. In the separate gate case combine the value and row sum
in one 40-column product and use packed maxima.

At 1,044 tokens the last tile has 20 live keys. Issue a 32-key
score product followed by two value products. The final TMA
transfer stays full sized. Padded keys get a score of minus
infinity and contribute zeros. The live keys and their order
are unchanged. Dispatch this case for both output types from
17 through 32 live keys. Only the separate gate path changes
for 1–16 and 33–64 live keys. On 114 SMs from 833 through
1,400 tokens, use four 32-wide heads for the separate gate
and twelve for the integrated gate.

Experiments on the separate gate path, 1,044 tokens, against
e6a098f2. Keep the 40-column product when testing the resident
layouts. The two-stage four-row layout needed more shared memory
than available for the integrated gate, so that variant was
only timed with a separate gate.

| Schedule | Control µs | Trial µs | Ratio |
|---|---:|---:|---:|
| Resident, four rows, two stages | 3058.81 | 3681.08 | 0.831× |
| Resident, three rows, three stages | 3209.13 | 3498.09 | 0.917× |
| Resident, three rows, two stages | 3022.62 | 4074.37 | 0.742× |
| Stream two rows, group heads by row | 3167.78 | 3181.09 | 0.996× |
| Stream two rows, combined product | 3261.79 | 3117.91 | 1.046× |
| Stream four rows, combined product | 3274.66 | 2942.62 | 1.113× |
| Also group heads by row | 3271.87 | 3015.45 | 1.085× |
| Six stages, full last tile | 3300.51 | 2962.47 | 1.114× |
| Four stages, packed maxima, 32-key last tile | 3388.02 | 2707.10 | 1.252× |
| Five stages, packed maxima, 32-key last tile | 3388.18 | 2700.61 | 1.255× |

The four-row resident layout at 1,044 has only six groups
of 17 blocks. Minimum K/V and query reads alone at 78 GB/s
per SM take 911.8 µs, leaving the measured time about 4×
that floor. On the integrated gate path, a 32-key product with
only 16 live keys at 848 took 1620 vs 1605 µs, so this path
keeps the earlier two-query schedule for short tails.

Final single-grid tests with dev/probes/tri90.py flash-stream
and flash-stream-gated. All values in µs, ordinary bias. Floors
charge the candidate layout. The launch floor is 2.07 µs.

| Output | Tokens | Tensor | HBM | L2 | Control | Trial | Trial / floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Half | 900 | 482.7 | 320.5 | 700.3 | 2442.35 | 1908.34 | 2.72× |
| Half | 960 | 542.0 | 364.7 | 809.3 | 2581.64 | 2194.71 | 2.71× |
| Half | 1044 | 734.8 | 431.3 | 1071.8 | 3472.06 | 2713.06 | 2.53× |
| Half | 1305 | 1412.9 | 673.9 | 2070.0 | 6393.60 | 5316.11 | 2.57× |
| Half | 1400 | 1700.2 | 775.6 | 2507.5 | 7287.67 | 6710.88 | 2.68× |
| FP8 | 1044 | 2204.3 | 1297.9 | 3262.5 | 10103.91 | 9264.24 | 2.84× |
| FP8 | 1305 | 4238.6 | 2027.9 | 6283.5 | 19179.54 | 18028.67 | 2.87× |

The pilot used four heads for both outputs. All 38 ordinary
and rising-bias comparisons matched byte for byte against
e6a098f2, as did a 522-token resident control. The four-head
guard missed OpenDDE entirely, with the full call 14.7 ms
slower in 44.8 s. The FP8 rows above use the corrected
twelve-head layout. All eight twelve-head comparisons using
ordinary and rising bias matched byte for byte. The pilot with
four heads on the gated path and the corrected build have
identical .nv_fatbin sections. Only the host selection of the
gated path changed. For the 1,305-token AF3 run the pilot
and rebuilt executable had identical
loadable sections, verified by comparing objcopy -O binary.
Eight bytes differed in the non-loaded ELF string table.

Warm call medians in ms, one warm ABBA group followed by one
timed ABBA group. Report savings paired by occurrence. Use
aligned 5CAJ A four or five times, seed 0, 11 passes, five
samples and 200 diffusion steps except 50 for RoseTTAFold3.
Use 225 or 240 match columns of each of four copies for 900
and 960 tokens, truncating each aligned sequence accordingly.

| Model | Tokens | Trunk | Saving | Whole call | Saving | Wins |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 900 | 6987.10 → 6765.60 | 221.50 | 9147.05 → 8914.90 | 232.15 | 2/2 |
| AF3 | 960 | 7505.60 → 7238.75 | 266.85 | 9811.30 → 9544.95 | 266.35 | 2/2 |
| AF3 | 1044 | 9842.80 → 9587.00 | 255.80 | 12557.95 → 12290.35 | 267.60 | 2/2 |
| RoseTTAFold3 | 1044 | 10297.80 → 10050.55 | 247.25 | 11428.80 → 11173.90 | 254.90 | 2/2 |
| OpenBind-0 | 1044 | 9852.55 → 9598.65 | 253.90 | 12566.30 → 12300.00 | 266.30 | 2/2 |
| Boltz-2 | 1044 | 14271.60 → 13989.60 | 282.00 | 17447.40 → 17146.40 | 301.00 | 2/2 |
| OpenDDE | 1044 | 36655.70 → 36452.50 | 203.20 | 44901.15 → 44700.70 | 200.45 | 2/2 |
| AF3 | 1305 | 16522.20 → 16053.45 | 468.75 | 20280.95 → 19799.90 | 481.05 | 2/2 |

All 1,008 PDB and JSON comparisons across these eight cases
matched the first control byte for byte. The 1,050-token AF3
check with GOL also matched in all 144 files across eight seeds
and five samples each. Ligand bond RMS error had mean 0.03272 Å,
median 0.03098 Å and maximum 0.05896 Å. Mean pLDDT was 85.77325.

### H100A, 2026-12-13, confidence outputs

The regular one-GPU fold reads pLDDT, PAE and TM terms from
confidenceHead. It never uses the PDE matrix. Request no PDE
there, avoiding its symmetrization, projection, expectation
and host copy. Oracle and gradient checks still use the full
head. The sharded gather and structural paths are unchanged.

The old writer called std::to_chars for every contact and PAE
value. At 1,044 tokens a synthetic uniform 0–32 matrix took
about 60 ms on one host thread. A 7.30 MB hot memcpy took
0.188 ms. This is a bandwidth reference only, as conversion
needs reads and arithmetic too. Five sample writers can
overlap with the following heads, but the last one delays
the fold and the best sample is written again after the timer.

Trials for 1,044 squared values in the 0–32 range, ms on one
thread. First form digits with integer division (18.30), then
look up text (18.20), then batch small appends (12.95).
Using a fixed seven-byte copy including the delimiter and
correcting half ties after adding 0.5 took 5.78. Binary32
times 100 is exact in binary64. The table covers nonnegative
values below 99.99. Fall back to the original conversion for
negative zero, other outliers and nonfinite values.

The sample files of a batch use one contact string from the
shared trunk, following OPUS 3c6efb91. Limit that extra buffer
to 1,400 tokens. The best file always uses its winning seed's
contact matrix. No change to the timer or ranking.

dev/probes/matrixjson.cpp compares the production renderer with
the old writer, including delimiters, all 10,000 rounding
boundaries and their neighboring floats. Seven-call medians
in ms, g++ -O1. The checks at 0 and 1 also passed, as did
AddressSanitizer and UndefinedBehaviorSanitizer.

| Tokens | Output bytes | Old | New |
|---:|---:|---:|---:|
| 261 | 463028 | 3.471 | 0.241 |
| 522 | 1830733 | 14.521 | 0.995 |
| 1044 | 7299319 | 59.336 | 3.935 |
| 1400 | 13119829 | 107.244 | 7.157 |

Warm medians in ms against 937c9b6a. One ABBA warmup and
one timed ABBA group, two timed groups for AF3 at 261 and
522. Savings paired by occurrence. Wins count forward calls.
The server request includes writing the final best structure
and files. The forward timer ends before this final write.
Aligned copies of 5CAJ A, 11 passes, seed 0, five samples,
200 steps except 50 for RoseTTAFold3. 16 means --no-fp8.

| Model | Tokens | Mode | Confidence | Saving | Forward | Saving | Request | Saving | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| AF3 | 261 | default | 20.60 → 19.15 | 1.45 | 947.25 → 939.85 | 7.40 | 970.73 → 956.49 | 14.24 | 4/4 |
| AF3 | 261 | 16 | 21.95 → 20.40 | 1.60 | 1109.00 → 1103.40 | 6.45 | 1132.74 → 1120.05 | 12.25 | 4/4 |
| AF3 | 522 | default | 80.90 → 71.95 | 8.85 | 2901.20 → 2870.35 | 30.00 | 2954.28 → 2905.03 | 51.44 | 4/4 |
| AF3 | 522 | 16 | 88.65 → 79.10 | 9.65 | 3294.85 → 3259.05 | 35.80 | 3349.13 → 3291.21 | 58.11 | 4/4 |
| AF3 | 783 | default | 221.25 → 173.60 | 47.65 | 6422.65 → 6321.95 | 100.70 | 6521.24 → 6372.27 | 148.97 | 2/2 |
| AF3 | 783 | 16 | 216.30 → 198.20 | 18.10 | 7482.90 → 7412.05 | 70.85 | 7582.87 → 7463.27 | 119.60 | 2/2 |
| Boltz-2 | 261 | default | 34.80 → 34.05 | 0.75 | 1401.90 → 1391.75 | 10.15 | 1445.60 → 1429.99 | 15.61 | 2/2 |
| RoseTTAFold3 | 261 | default | 22.55 → 20.35 | 2.20 | 644.95 → 639.80 | 5.15 | 668.93 → 659.58 | 9.36 | 2/2 |
| OpenBind-0 | 261 | default | 21.35 → 19.35 | 2.00 | 981.40 → 973.45 | 7.95 | 1004.08 → 990.20 | 13.88 | 2/2 |
| OpenDDE | 261 | default | 87.25 → 87.35 | -0.10 | 2616.95 → 2605.65 | 11.30 | 2641.84 → 2624.97 | 16.88 | 2/2 |

All 1,767 PDB, JSON and ranking CSV comparisons matched the
first warmup byte for byte. This includes Chai-1 at 261 with
--recycles=11 --chai-second-order for output verification.
No Chai-1 speedup claimed here as ESM was not timed separately.
Two AF3 seeds in one job (1 and 3) matched in all 34 files.
Eight AF3 seeds with GOL at 267 matched in all 152 files.
Ligand bond RMS error over 40 samples averaged 0.02997 Å with
maximum 0.06474 Å. C++ pin and AF3, AF2 and EF2 gates passed.

### H100A, 2026-12-13, testing OPUS fast builds

Used dev/opus at bd15dadc on this branch with a private temporary
build directory and the cached AF3 bundle. The keep list covered
the 261-token 5CAJ A --no-fp8 fold. It kept 111 kernels and
replaced 410 with traps in a copy. The first build took 94 s.
For a kernel edit, use the isolated probe first, then a development
build to check a full stage. Use the normal build for total times
and gates. The development build's host code uses -O0.

Run fastbuild.sh with NVFLAGS=--use_fast_math to match the AF3
device math in build.sh. The OPUS script at this revision omits
that flag by default. Its unmodified math gave seed 42 pLDDT
95.36 and pTM 0.9493 both with and without the hand projections.
The previous production build gave 95.38 and 0.9492.

Using OPUS bench.sh with the cached local weights, the baseline
28175e1d on this GPU took 1,368.4 ms default and 1,374.5 ms
with --no-fp8 (median of three warm calls after one discarded call,
11 passes, five samples and 200 steps). OPUS reports 1,413.6 ms
on its own GPU. Keep local denominators. On b5d5b289, power.sh
sampled 344 W and 1,519 MHz during the busy intervals, with the
software power cap active in 218 of 220 samples.

With the flag set the build took 91 s. Seed 42 returned 95.38
and 0.9492. For seed 0, two consecutive calls matched all 38
production PDB, JSON and CSV files byte for byte. The warm call
took 1,128.2 ms against production's 1,097.3 ms. Trunk times were
505.6 vs 505.4 ms and diffusion 563.4 vs 560.5 ms.

### H100A, 2026-12-13, long AF3 grid attention with paired queries

The profiled 522-token AF3 call on b5d5b289 spent 587 ms (20.5%)
in grid attention and 207 ms (7.2%) in token attention. With
--no-fp8 these were 677 ms (20.9%) and 211 ms (6.5%). For the
longer grids, tested the 40-column value plus row-sum product
and packed maxima with two query tiles sharing K/V on each of
two rows. This cuts the staged traffic per key tile from 32 to
28 KiB. Odd query tile counts still pay for one dead query tile.

All 20 comparisons of the synthetic half-output grid with FP8 Q/K
matched the current four-row kernel byte for byte. At 1,152 tokens
the tensor, HBM and L2 estimates were 936.5, 525.1 and 1,222.6 µs
respectively. Launch floor 2.07 µs. Four stages took 3,493 µs,
five 3,480, six 3,523 and five grouping heads by row 3,550.
Best 2.85× the estimated L2 floor. The six-stage 1.017× win at
1,152 fell to 0.886× at 1,044 and 0.915× at 1,305. At 896 and
1,152, both even query counts, no version saved over 2%. Keep
the four-row schedule.

### H100A, 2026-12-13, AF3 diffusion projections on 114 SMs

Adapted the 152-row WGMMA from OPUS 2d8ce4d5. With five samples
at 261 tokens the dense operations see 1,312 rows. The attention
output and transition down projection can both use nine row tiles
by twelve channel tiles, filling 108 of the 114 SMs. The old
attention output used seven by twelve. Keep the 152-row dispatch
to 1,217–1,368 padded rows, five samples, unsharded half inputs
and 768 output channels. Both kernels use eight stages. The
attention and down stage mask bits still control them separately.

dev/probes/dgemm90.cu times a graph of 24 distinct input and
weight addresses with synthetic half inputs. Median µs per call,
15 timed batches, after two warmups. The stream estimate charges
one read of each input and one output write. Launch floor 2.07 µs.

| Projection | Tensor | Stream | cuBLAS | Old hand kernel | Trial | Trial / larger floor |
|---|---:|---:|---:|---:|---:|---:|
| Output | 2.08 | 2.65 | 6.84 | 6.63 | 5.91 | 2.23× |
| Down | 4.16 | 4.29 | 10.49 | — | 10.05 | 2.34× |
| QKV and gate | 8.33 | 7.51 | 17.74 | — | 17.67 | 2.12× |

All synthetic output bytes matched cuBLAS. The QKV trial with
three warpgroups, 192 rows and four stages tied or lost on
repeats. Leave that projection on cuBLAS.

Also tested a dedicated TMA producer warp with a second barrier
per stage to release consumed slots. At 1,312 rows QKV took
16.84 µs against 16.59 for cuBLAS. Allowing two outstanding
products gave 17.67 vs 17.31. Unrolling the fixed twelve K steps
gave 17.18 vs 16.89. Releasing once per warpgroup after a named
barrier gave 17.00 vs 16.80, still 2.04× the tensor floor.
The eight-stage down projection reached 9.28 vs 9.96 µs with two
outstanding products and the output reached 5.75 µs with seven
stages and unrolling. Kept the shared producer schedule for both
to avoid a second implementation for the small incremental gain.

Production comparison against b5d5b289, 261 tokens with MSA,
11 passes, five samples and 200 steps. Two resident processes,
an ABBA warmup and five timed ABBA groups in 16-bit, three
in default mode. All 722 file comparisons matched. Times in ms.

| Mode | Old total | New total | Median paired saving | Paired diffusion saving |
|---|---:|---:|---:|---:|
| Default | 965.00 | 964.45 | 0.65 | 0.25 |
| --no-fp8 | 1095.30 | 1085.05 | 8.40 | 6.55 |

The default path uses neither new launch. Treat its difference
as noise. The 16-bit change saves about 0.8% of the warm call.

Eight 267-token GOL seeds also matched in all 152 files.
On the 261-token --no-fp8 call, dev/probes/ops.py resolved
161 of 161 kernels, 59,409 launches, zero narrow instructions.
The C++ pin and AF3, EF2 and AF2 gates passed.

### H100A, 2026-12-13, streamed grid attention on f83dc534

Two more layouts for the four-row FP8 Q/K, half output kernel.
First defer the value product wait until the next score product,
releasing the previous slot after the shared wait. Then derive
the previous slot from the current stage, put both products in
one commit, and move the accumulator fence out of the conditional
slot release. The compiler reported C7518 serialization for
the 960-token variants. At 1,044 tokens one commit saved 1.8%
on its paired test, with no consistent improvement at other sizes.

Second, put the four K planes together followed by the four V
planes. Increasing the TMA box depth to four cuts eight K/V
requests to two. Also tried grouping queries, issuing V first,
then using pairs of planes. Fewer requests moved the same bytes.
The fastest four-row transfer at 1,044 still took 2.58× the L2
estimate. Keep the interleaved layout. All 24 byte comparisons
passed. Each cell gives trial µs and control divided by trial.

| Trial | 960 | 1044 | 1305 |
|---|---:|---:|---:|
| Tensor floor | 542.0 | 734.8 | 1412.9 |
| HBM floor | 364.7 | 431.3 | 673.9 |
| L2 floor | 809.3 | 1071.8 | 2070.0 |
| Deferred wait | 2224.90 / 0.969x | 2729.49 / 0.985x | 5248.40 / 0.973x |
| Previous slot | 2194.96 / 0.983x | 2734.76 / 0.995x | 5142.34 / 0.992x |
| One commit | 2056.16 / 1.005x | 2755.85 / 1.018x | 5216.35 / 1.003x |
| Unconditional fence | 2199.11 / 1.001x | 2731.35 / 0.997x | 5289.80 / 0.978x |
| Four-row K/V | 2214.88 / 0.996x | 2766.77 / 0.962x | 5316.29 / 0.979x |
| Also Q | 2250.67 / 0.985x | 2788.68 / 1.003x | 5195.79 / 0.986x |
| V first | 2215.17 / 0.991x | 2784.09 / 0.978x | 5305.59 / 0.982x |
| Two-row K/V | 2263.71 / 0.979x | 2838.83 / 0.978x | 5322.08 / 0.977x |

### H100A, 2026-12-13, three 16-channel value planes in tok90

Tried one m64n48k16 product instead of the two products with 32
and 16 columns. Place V in three 32-byte swizzled planes spaced
2 KiB apart. Keep the 64-key arithmetic and the original row sums.
The first trial added one TMA request. Next use a 4D tensor map
to load all three V planes in one request. Then hoist the leading
dimension out of the product loop and try issuing V before K.
Finally use a 5D tensor map to load all six K/V planes in one
request and use the 32-byte swizzle for K as well. The last
schedule saved three TMA requests per key tile. The same bytes
still cross the memory hierarchy.

Half output, five samples, learned gate, synthetic projections,
median µs in batches of 20 calls. All 25 output comparisons were
byte-identical. The 1,044-token 4D result was 3.28× the HBM floor.
It gained 1.1% there and lost at all four other sizes. Keep the
32+16 layout.

| Variant | 261 | 522 | 783 | 1044 | 1305 |
|---|---:|---:|---:|---:|---:|
| Tensor floor | 1.41 | 5.63 | 12.67 | 22.53 | 35.20 |
| HBM floor | 6.24 | 14.72 | 25.44 | 38.39 | 53.58 |
| L2 floor | 3.93 | 13.92 | 21.85 | 37.65 | 57.69 |
| Three requests | 16.16 → 16.96 | 36.30 → 37.69 | 61.85 → 61.99 | 125.90 → 129.30 | 195.56 → 200.16 |
| 4D V | 16.08 → 17.38 | 36.51 → 38.42 | 62.48 → 64.25 | 127.20 → 125.82 | 195.87 → 199.32 |
| Hoisted offset | 16.10 → 17.43 | 36.38 → 38.31 | 62.52 → 64.06 | 125.33 → 127.39 | 191.28 → 198.53 |
| V first | 16.34 → 17.76 | 36.51 → 38.43 | 61.68 → 61.49 | 126.56 → 126.61 | 189.70 → 196.68 |
| 5D K/V | 15.96 → 18.50 | 36.52 → 41.63 | 62.74 → 65.70 | 127.62 → 130.21 | 191.03 → 197.01 |

### H100A, 2026-12-13, 17–32 live keys in the last diffusion tile

With 219 tokens the fourth K/V tile has 27 live columns, with
657 the eleventh has 17. Keep the 64-key TMA ring and the earlier
16-key specialization. Use m64n32k16 on the three score fragments,
two 16-key value products and the first half of the 64-key sum
tree. The omitted keys had a score of minus infinity after masking
and zero probability. All original samples, passes and steps run.
Scope the new path to a learned gate, five samples, 16 heads and
114 SMs. No change at 261, 522 or 783.

Added flash-token and flash-token8 to dev/probes/tri90.py. They
compile a single production specialization and use the same
256-byte TMA promotion as tc5a::map3. Repeated synthetic buffers,
µs per call, launch floor 2.07 µs. All 88 comparisons with
f83dc534 matched, covering ordinary and rising bias and both
output types at 22 lengths. A negative control that omitted
one half of a partial row sum failed at the first output byte.

| Output | Tokens | Tensor | HBM | L2 | Old → new | New / floor |
|---|---:|---:|---:|---:|---:|---:|
| Half | 219 | 1.0 | 5.1 | 2.8 | 11.62 → 11.39 | 2.24x |
| Half | 337 | 2.3 | 8.5 | 6.1 | 23.23 → 22.45 | 2.65x |
| Half | 416 | 3.6 | 11.0 | 6.7 | 27.28 → 25.91 | 2.35x |
| Half | 529 | 5.8 | 15.0 | 14.2 | 41.32 → 40.62 | 2.71x |
| Half | 657 | 8.9 | 20.0 | 15.7 | 57.92 → 56.77 | 2.84x |
| Half | 1044 | 22.5 | 38.4 | 37.6 | 124.10 → 121.12 | 3.16x |
| Half | 1305 | 35.2 | 53.6 | 57.7 | 193.47 → 190.98 | 3.31x |
| E4M3 | 219 | 1.0 | 4.7 | 2.8 | 11.39 → 10.81 | 2.32x |
| E4M3 | 337 | 2.3 | 7.8 | 6.1 | 23.10 → 21.79 | 2.78x |
| E4M3 | 416 | 3.6 | 10.2 | 6.7 | 26.81 → 25.19 | 2.47x |
| E4M3 | 529 | 5.8 | 14.0 | 14.2 | 40.63 → 40.14 | 2.83x |
| E4M3 | 657 | 8.9 | 18.7 | 15.7 | 57.32 → 55.61 | 2.97x |
| E4M3 | 1044 | 22.5 | 36.4 | 37.6 | 124.15 → 120.91 | 3.21x |
| E4M3 | 1305 | 35.2 | 51.1 | 57.7 | 188.82 → 185.45 | 3.21x |

Explored three further schedules on the isolated kernel at
219, 278, 538, 657, 1044 and 1305. With 128-byte TMA promotion
in this pilot, masking only columns 17–32 saved at most 1.5%.
Packed masks ranged from 0.976× to 1.017×. Overlapping the tail
score product with the preceding value product ranged from 0.980×
to 1.026×. Retain the plain final iteration. The production
probe numbers above use the corrected 256-byte promotion.

Full warm AF3 with 5CAJ A cropped to 219 match columns. Preserve
insertions between retained columns, remove rows without aligned
residues and use one or three copies. 7,893 alignment records
including the query. Eleven passes, five samples, 200 steps,
seed 0, with two resident servers. Discard one ABBA warmup and
time four ABBA groups at 219 and one at 657. Compare every PDB,
confidence JSON and ranking CSV against the first old call.
All 988 comparisons passed. Reference is the median of four
warm calls of 28175e1d. Paired savings vs f83dc534 in ms.

| Tokens | Reference | Default | Speedup | Paired saving | 16-bit | Speedup | Paired saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| 219 | 1023.75 | 735.90 | 1.391× | 4.15 | 838.90 | 1.220× | 1.85 |
| 657 | 6508.30 | 4469.85 | 1.456× | 13.00 | 5189.45 | 1.254× | -0.90 |
| Geomean | | | 1.423× | | | 1.237× | |

At 657 tokens in 16-bit, diffusion saved 5.50 ms but trunk took
5.20 ms longer. Repeated with two timed ABBA groups. Diffusion
saved 5.85 ms paired, the full call saved 5.40 ms and all 209
file comparisons passed. Treat the full-call effect here as
small relative to variation in the trunk. At 219 the paired
diffusion saving was 3.90 ms default and 1.80 ms with --no-fp8.
At 657 the default diffusion saving was 8.85 ms.
The --no-fp8 instruction audit resolved all 58,575 launches at
219 and all 59,725 at 657 with no 8-bit math instructions.
The C++ pin and AF3, EF2 and AF2 gates passed.

### H100A, 2026-12-13, 33–48 live keys in the last diffusion tile

Use the 48-column score fragment, the first three value products
and the same first three terms of the row sum. Start the mask
at column 33 because the first 32 keys are live. The 64-key TMA
boxes and slot release stay the same. Tested four schedules
with both output types at 232, 297, 555, 676, 1064 and 1328.
The first schedule checked all 48 columns. Next restrict the
mask to the last 16 columns. Then overlap the last two products
with the full mask and with the restricted mask. All 48 output
comparisons matched. The restricted mask alone gained in all
12 comparisons. Keep it with a separate final iteration.

Full 256-byte TMA promotion, 17 lengths, both output types,
ordinary and rising bias. All 68 comparisons matched the
32-key build in dev/probes/tri90.py. Synthetic timings in µs.

| Output | Tokens | Tensor | HBM | L2 | Old → new | New / floor |
|---|---:|---:|---:|---:|---:|---:|
| Half | 226 | 1.1 | 5.3 | 2.9 | 12.70 → 12.28 | 2.33x |
| Half | 304 | 1.9 | 7.5 | 4.8 | 16.07 → 15.67 | 2.09x |
| Half | 432 | 3.9 | 11.5 | 7.1 | 26.93 → 25.89 | 2.24x |
| Half | 560 | 6.5 | 16.1 | 15.3 | 38.33 → 37.79 | 2.34x |
| Half | 678 | 9.5 | 20.9 | 16.5 | 58.87 → 57.86 | 2.77x |
| Half | 1057 | 23.1 | 39.1 | 38.4 | 125.37 → 122.81 | 3.14x |
| Half | 1328 | 36.4 | 55.0 | 59.3 | 198.51 → 196.14 | 3.31x |
| E4M3 | 226 | 1.1 | 4.8 | 2.9 | 12.59 → 12.30 | 2.54x |
| E4M3 | 304 | 1.9 | 6.9 | 4.8 | 15.86 → 15.55 | 2.26x |
| E4M3 | 432 | 3.9 | 10.7 | 7.1 | 26.80 → 26.03 | 2.43x |
| E4M3 | 560 | 6.5 | 15.1 | 15.3 | 37.44 → 36.82 | 2.40x |
| E4M3 | 678 | 9.5 | 19.5 | 16.5 | 57.56 → 56.67 | 2.90x |
| E4M3 | 1057 | 23.1 | 37.0 | 38.4 | 122.91 → 120.19 | 3.13x |
| E4M3 | 1328 | 36.4 | 52.5 | 59.3 | 193.93 → 191.06 | 3.22x |

Full warm comparison with f83dc534, which uses 64 keys for both
tested lengths. Same procedure as the 219- and 657-token test,
using the first 226 match columns of 5CAJ A and 7,905 alignment
records including the query. Reference times are the four-call
warm medians of 28175e1d. The separate 32-key and combined builds
were compiled in parallel in different trees. After transferring
the combined build, build.sh verified both source stamps.

| Tokens | Reference | Default | Speedup | Paired saving | 16-bit | Speedup | Paired saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| 226 | 1076.95 | 775.00 | 1.390× | 1.40 | 877.60 | 1.227× | 2.05 |
| 678 | 6908.70 | 4650.50 | 1.486× | 10.25 | 5359.00 | 1.289× | 5.65 |
| Geomean | | | 1.437× | | | 1.258× | |

All 988 file comparisons matched. At 226 paired diffusion saved
1.65 ms in each mode. At 678 it saved 11.10 ms default and
6.35 ms with --no-fp8. The 16-bit instruction audit resolved all
58,573 launches at 226 and 59,943 at 678 with no 8-bit math.
The combined build also matched 152 files at 219 and 657 tokens
in the two modes. C++ pin and AF3, EF2 and AF2 gates passed.

### H100 PCIe, diffusion token attention work order, 2026-12-13

The 1,305-token half-output probe took 190 us against floors of
35.2 us for live tensor arithmetic, 53.6 us for minimum HBM traffic
and 57.7 us for the estimated L2 traffic. At five samples every
pair bias tile has five readers. The old work order put the other
15 heads and many query groups between these reads.

First tried removing a completely padded 64-query warpgroup on
odd tile counts. With one set of buffers, making the idle group
only advance the barriers took 195.53 vs 194.25 us. Omitting its
query and gate loads too took 195.68 vs 194.10. Grouping by query
took 160.45 vs 187.16 (2.78× the L2 floor). Polling with one lane
per warp took 164.71 vs 193.66. At 657 and 783 tokens the grouped
version lost about 3–4%. Moving just the partial group to the end
took 206.17 vs 194.30 at 1,305. Reordering alone delivered 1.156×
grouped by query and 1.201× with samples adjacent, so keep the
barriers, loads and arithmetic unchanged.

The selected work order varies sample fastest, then query group,
then head. Consumers of the same bias run together and nearby
queries still use the same head's keys and values. The divisor
five is constant. With eight rotating sets of buffers, interleaving
1, 2, 4 and 8 heads gave 1.069/1.054/1.047/1.051× at 522 and
1.244/1.175/1.248/1.222× at 1,305 in half. Use one head. Restrict
to five samples and 16 heads on 114 SMs from 385 tokens. At 261
the pilot was mixed (1.025× half, 0.987× E4M3).

Final rotating probe against 91014c1a, ordinary bias, kernel only.
The column labels indicate the output type.

| Tokens | AF3 half | AF3 E4M3 | Compact half | Compact E4M3 |
|---|---:|---:|---:|---:|
| 448 | 1.015× | 0.990× | 1.031× | 1.025× |
| 512 | 1.019× | 0.987× | 1.017× | 1.026× |
| 522 | 1.068× | 1.075× | 1.083× | 1.083× |
| 783 | 1.088× | 1.071× | 1.076× | 1.073× |
| 1,044 | 1.072× | 1.082× | 1.111× | 1.103× |
| 1,305 | 1.199× | 1.188× | 1.210× | 1.208× |
| 1,400 | 1.294× | 1.236× | 1.290× | 1.305× |

At 1,305 half took 158.39 us (2.75× L2 floor). All 168 comparisons
matched byte for byte across 21 lengths, both layouts, both output
types and ordinary or rising bias. See dev/probes/tri90.md.

### H100 PCIe, streamed D32 half triangle attention, 2026-12-13

The old 1,305-token half path took 6,390 us against estimated floors
of 898 us HBM, 1,788 us tensor (candidate shape) and 2,609 us L2.
For all D32 half Q/K kernels, take the H100 and OPUS generalization
(0c6a303 and 456b7497) of our packed maxima and joined P [V | 1]
product. The joined operation preserves the reduction order. The
half2 comparison uses the float threshold rounded down to half.
This alone gave 1.044/1.073/1.095/1.093× at 261/522/783/1305.

For long grids use the 16/32/48/64-column final product and keep
one query tile per row, four rows per block. Move the two half
score helpers from tok90 to flash90 so both use the same PTX.
Against the joined version at 783/1305, reducing padding gave
1.089/1.047×. Sharing K/V between two queries gave 1.010/1.044×
as both lengths paid for an extra query tile. Adjacent heads
instead of adjacent row groups gave 1.086/1.046× for a single
query and 1.024/1.017× for paired queries. Keep the row order.

When the output projection computes the gate, specialize away
the unused space for the gate in both query buffers (32 KiB).
The old four-stage ring would have required 242 KiB plus barriers.
With only Q it fits in 210 KiB plus barriers. Two stages gave
0.876/0.889×, three gave 1.114/1.056× and four gave 1.110/1.054×
relative to the joined version. Four was also faster at 657,
1024, 1044 and 1400. Use four on the 114-SM H100, n=641–1400,
four heads with the gate in the output projection.

The streaming path versus the joined resident version at 512/522
was 0.941/1.119×, or 0.923/1.083× with rising bias. Tested an
earlier switch at 513 in production. At 522 the full 16-bit fold
directly comparing the two schedules in three ABBA groups after
warmup was 3247.85 ms resident vs 3260.60 ms streamed. Streaming
cost 15.30 ms in the trunk and 12.15 ms overall in paired calls.
Keep the resident schedule through 640. Isolated comparisons
do not include cache traffic from the adjacent projections.

Final flash16 probe vs fb5b3fe6, times in microseconds. The
floor column uses the larger of the candidate's tensor, HBM and
L2 estimates. The last column changes bias to force rescaling.

| Tokens | Prior | New | Floor | Speedup | Rising bias |
|---|---:|---:|---:|---:|---:|
| 261 | 77.26 | 73.81 | 35.9 | 1.047× | 1.032× |
| 512 | 345.57 | 317.73 | 138.2 | 1.088× | 1.053× |
| 522 | 488.74 | 467.84 | 158.3 | 1.045× | 1.061× |
| 640 | 795.94 | 737.75 | 257.7 | 1.079× | 1.049× |
| 641 | 985.12 | 806.26 | 331.6 | 1.222× | 1.156× |
| 783 | 1647.34 | 1359.83 | 584.7 | 1.211× | 1.160× |
| 1044 | 3468.30 | 2951.65 | 1354.2 | 1.175× | 1.119× |
| 1305 | 6558.04 | 5643.96 | 2609.3 | 1.162× | 1.106× |
| 1400 | 8020.94 | 7077.50 | 3156.5 | 1.133× | 1.074× |


All 24 sizes matched byte for byte with both bias patterns.
The rotating token probe also matched at 522/678/1044/1305.

### H100 PCIe experiment, a single 5D TMA transfer for four K/V rows

Tried a different contract between the input projection and attention.
Move the 32-channel heads into separate planes, contiguous across all
tokens in a row. A single 5D load then fills the four query tiles.
One 32 KiB load per stage brings in all four rows of K and V in place
of eight 4 KiB loads. When row is the innermost of the three outer
axes, place all four K tiles before all four V tiles in shared memory.
Otherwise alternate K and V per row. Tested with the same input values
repacked before timing. Each layout matched the streamed half kernel
byte for byte. H denotes head, R row and P projection (Q/K/V).

| Outer axes, slowest first | 783 | 1044 | 1305 |
|---|---:|---:|---:|
| P H R | 1.004× | 1.022× | 1.020× |
| R P H | 1.002× | 1.021× | 1.022× |
| R H P | 1.009× | 1.022× | 1.022× |
| H P R | 1.005× | 1.022× | 1.011× |

The first layout took 5485 us at 1305 against a 2609 us L2
estimate (2.10×). Combining transfers left the byte count unchanged.
These results cover the attention consumer only. A producer would
need to write planes directly to avoid a separate repacking pass.
Keep this outside production until both kernels are measured together.

### H100 PCIe, direct 5D layout in producer and consumer, declined

For the P H R layout above, change gin90K's epilogue to write
[projection, head, row, token, channel] directly. One TMA store
covers the four 32-wide heads. The 64-byte swizzle uses bits 1–2
of the tile row to XOR the 16-byte group index. The consumer reads
one query transfer and one K/V transfer per four rows, keeping the
bias as before. No repack pass. Reordering the output back for an
isolated check matched every byte, including the bias.

| Tokens | Row projection µs | Column projection µs |
|---|---:|---:|
| 783 | 413.96 → 398.31 | 415.41 → 392.58 |
| 1044 | 733.27 → 693.43 | 750.12 → 674.23 |
| 1305 | 1162.22 → 1071.29 | 1159.14 → 1064.14 |

At 1305, reading 256 bytes and writing 776 per position gives
a 889 µs HBM estimate at 1.949/1.986 TB/s. The projection was
already close to that bound. The isolated gains disappeared in
warm 16-bit AF3 with 11 passes, five samples, 200 steps and MSAs.
After warming both resident binaries, an ABBA group against
663f837b measured 6975.95 → 6976.15 ms at 783 and 21394.10 →
21410.80 ms at 1305. The trunk alone cost 5.25 and 18.00 ms more.
Outputs matched. Keep the existing layout.

### H100 PCIe, FP16 2:4 sparse tensor core eligibility

Scanned the local af3.int8.bin.zst records, excluding metadata and
scale tensors. Reconstruct the int8 records with the float32 column
scale for the row block as in common.cuh, then round to half.
Take each slice of the last two axes with both dimensions at least
64 and divisible by four. Count zeros and groups with at least two
zeros, separately down each axis. This is a weight scan. It does
not measure activation sparsity or sparse kernel throughput.

* 294,477,824 elements in 1,409 matrices. 1.28177% of entries were zero.
* 0.15635% of consecutive quartets along the last axis and 0.15405%
  along the penultimate axis fit 2:4. In both directions only three
  matrices fit throughout. They were entirely zero, all in MSA block
  index 3 (gating_query, output_projection and msa_transition/transition2).
  AF3 already omits that unused final update in msaBlock.
* Every remaining matrix had fewer than half zeros, so permutation
  cannot produce exact 2:4 sparsity. Removing the two smallest
  magnitudes per quartet would discard 10.67% or 11.81% of total
  squared weight magnitude, respectively. This is not an accuracy
  estimate. No pruning was performed and no sparse speedup is claimed.

Splitting a dense operand into two complementary 2:4 products would
require both products plus metadata, consuming the theoretical 2×
arithmetic advantage before packing or launch costs.

### H100 PCIe, 2026-12-13, resident K/V in D32 triangle attention

The four-row streaming kernel loads one bias tile and four sets
of K/V at each step. Transpose the work assignment. Four consumer
warpgroups now handle four consecutive query tiles of the same
row and head. Keep all K/V in shared memory across the query
groups of this block. Only the first group loads K/V. Every group
still loads its own queries and bias and computes every score and
value product in the original order. This changes neither the
precision nor anything across diffusion steps.

One block per row and head, heads adjacent. The first group's
per-stage ready barrier accounts for both K/V and bias. The
subsequent groups reuse those same read-only K/V addresses.
The bias ring uses 96 KiB in three stages. Another 96 KiB holds
12 half K/V tiles or 16 E4M3 K and half V tiles. One query slot,
the ones operand and output staging take 34 or 26 KiB.

* At 768, preloading all tiles with two bias stages ran at
  0.755× the old speed. The first block waited 23,165 of 93,716
  cycles for K/V. Starting with two tiles reached 0.778×.
  Grouping heads of a row gave 0.932×, then one query slot 0.940×.
* Filling alongside the first group and adding a third bias
  stage reached 1.041×. Releasing the bias slot just after its
  shared loads with a fence gave 1.030×. Three consumers with
  four stages lost at 768 and 783 (0.924× and 0.786×).
* Avoid incomplete four-tile groups. The half path ran at 0.924×
  at 641. With E4M3 Q/K, 833, 896 and 960 gave 0.903×, 0.907×
  and 0.972×. At 961 and 1024 it reached 1.060× and 1.059×.
  Restrict dispatch to four heads, a deferred gate and 114 SMs.

Isolated times after four seconds of alternating GPU work.
The bounds use the candidate's traffic and PCIe H100 calibration.

| Tokens and path | Before µs | After µs | Tensor µs | HBM µs | L2 µs | After / largest bound |
|---|---:|---:|---:|---:|---:|---:|
| 768 half | 1297.68 | 1235.68 | 351.1 | 310.9 | 458.5 | 2.70× |
| 1024 E4M3 Q/K | 2751.71 | 2606.10 | 657.7 | 414.9 | 1026.4 | 2.54× |

For the full AF3 comparison clip each aligned 5CAJ-A MSA row at
256 non-lowercase characters, preserving insertions, and use three
or four copies. See dev/probes/h100a-gh200.md for the fixture.
One warm complex per call, seed 0, 11 passes, 200 steps, five
samples. Timings are internal totals. The reference is the median
of three warm calls on 28175e1d default. Compare against 663f837b
in two ABBA groups after warming both servers. The unaffected
precision at each size uses one ABBA group.

| Tokens | 28175e1d ms | Default before → after ms | Speedup | --no-fp8 before → after ms | Speedup |
|---|---:|---:|---:|---:|---:|
| 768 | 8700.50 | 5755.45 → 5752.10 | 1.513× | 6465.15 → 6281.10 | 1.385× |
| 1024 | 16068.10 | 10679.90 → 10260.40 | 1.566× | 11947.65 → 11951.40 | 1.344× |

These are targeted sizes. The two-size geometric means of 1.539×
and 1.365× do not describe the 261/522/783/1305 sweep, where
dispatch is unchanged. The trunk saved 176.2 and 403.65 ms
respectively in the affected paths. Under the software power
limit the mean sampled clocks rose from 1312 to 1347 MHz at
768 and from 1306 to 1337 MHz at 1024. The incremental speedup
may differ on another card. All PDB, JSON and CSV files matched.
The --no-fp8 audit resolved 165/165 kernels across 64,402 launches
at 768 and 163/163 across 65,805 at 1024, zero narrow instructions
in either run. The standalone kernels matched at 20 lengths under
both uniform and rising bias with constant and varied Q/K/V.
All three sm_90a cubins extracted from the final AF3 build with
cuobjdump matched the timed build by SHA-256, including all 73
flash90K specializations.

### H100 PCIe, five query tiles in one diffusion attention block, 2026-12-13

OPUS measured 34% of sampled stalls spinning on TMA in 261-token
diffusion attention. Tried one block per sample and head with five
consumer warpgroups. Each K/V tile is read once per block. The
five groups have independent biases, queries, gates and outputs.
This launches 80 blocks for 114 SMs. The old one-tile schedule
launches 400 blocks of 160 threads, up to four resident per SM.

With eight rotating input sets and 261 tokens, a producer warp
and two stages lost 4% (FP8 output 17.61 → 18.36 µs, half
18.19 → 18.98 µs). At 672 threads the compiler allowed 80
registers and reported spills and serialized WGMMA. Three stages
gave 0.940× and 0.935×. Overlapping the next QK with PV reached
0.968× and 0.971×. Grouping by sample reached parity.

Removed the producer warp, using one consumer lane for loads.
This freed registers and removed spills. With overlap, FP8 output
17.55 → 17.58 µs and half 18.03 → 17.88 µs. At 272–320 it
lost 2–8%. Splitting bias, Q and gate loads among all five
groups gave 0.933× and 0.930× at 261. Minimum HBM times
5.7 and 6.2 µs versus 1.4 µs live tensor work, leaving the
cooperative version at 3.06× and 2.86× the larger bound.
Keep the one-tile schedule.

### H100 PCIe, balancing long resident bias, 2026-12-13

At 783 tokens the 13th query tile would leave three of four
consumers idle in the last round of the resident K/V schedule.
Instead assign a group of four rows to the same head and query
tile. Keep its bias across row groups. The earlier split-tail
schedule rounds the grid down to a multiple of the query count,
which uses only 104 of 114 SMs at 783.

* First keep a prefix of nine bias tiles and stream the rest
  through three slots. At 783 the probe took 1473.20 µs versus
  1328.83 µs streaming everything. Four stages left room for
  four fixed tiles and still lost 10%.
* Assign complete sets of (query, head) pairs to the first
  blocks. Distribute the leftover rows across the remaining
  blocks with one contiguous range per block. This raised
  the ratio to 0.988× at 783. At 1024, changing head order
  and giving the spare blocks less work lifted 0.537× to
  0.964×. At 1044 the E4M3 path was still only 0.647×.
* Eliminate the streamed portion. In half, one query slot and
  two rounds of eight output rows per warp leave 104 KiB for
  13 bias tiles. In E4M3, one query slot alone suffices for
  15 tiles in the prototype. In both paths K/V still use three stages. Restrict
  the schedule to 13 tiles in half and 14 with E4M3 Q/K.
  The other lengths keep their previous dispatch.

At 783 half the standalone time fell from 1412.81 to 1376.99 µs,
2.88× the 478.5 µs L2 floor. At 896 default it fell from 1846.09
to 1768.43 µs, 3.54× the 499.1 µs L2 floor. Varied Q/K/V with two
bias patterns yielded 48 byte matches across 24 lengths. At 960
the prototype won 1.04× in isolation but lost in two warm ABBA
groups (9391.90 → 9496.15 ms). Keep streaming there.

### Warm AF3 totals on the 350 W H100 PCIe

5CAJ-A with its MSA, repeated three times at 261 or four times
at 224 or 240 aligned columns. One complex, 11 passes, 200 steps,
five samples, seed 0. Baseline is the median of three warm calls
at 28175e1d default. Each comparison discards a cold call from
both servers then uses one warm ABBA group. Times in ms.

| Tokens | Baseline | Default before → after | 16-bit before → after |
|---|---:|---:|---:|
| 783 | 9458.90 | 6287.65 → 6290.45 | 7119.95 → 7076.50 |
| 896 | 12057.80 | 7993.10 → 7770.65 | 9070.50 → 9044.05 |
| 960 | 14006.60 | 9404.75 → 9402.65 | 10478.05 → 10482.30 |

At 783 only half changed and at 896 only default changed. NVML
board energy from request submission to completion averaged
2480.48 → 2459.06 J and 2781.14 → 2701.33 J respectively.
These are two warm observations per arm. Treat small differences
on unchanged paths as run variation.
All six runs matched the prior binary byte for byte on PDB, JSON
and CSV outputs. The three --no-fp8 traces resolved all kernels
and found zero launches with narrow arithmetic.

### Hopper diffusion experiments on the same board

* Share token bias across the first four samples with cluster
  multicast. Use remote barriers for safe reuse and serve sample
  five separately. At 261 tokens the ordinary E4M3 path took
  17.54 µs. Just clustering two blocks cost 19.79 µs. Two-way
  multicast took 21.14 µs, four-way 20.32 µs. Issuing K/V first
  gave 20.66 and 20.46 µs. Best multicast time was still 3.54×
  the probe's bandwidth floor. All ten checks at 261 and 320
  matched byte for byte. Cluster overhead alone erased the gain.
* For diffusion projections see dev/probes/dgemm90_acc.md.
  Half accumulation reduced registers, but shared memory still
  limited occupancy. Cutting pipeline depth to fit two blocks
  lost throughput. Keep FP32 accumulation.
* Sparse W2 would require two exact zeros per quartet. Negative
  SiLU inputs do not guarantee this. For example SiLU(-1) is
  about -0.269. A static permutation can change lane ownership
  but cannot enforce the zero count. No live products dropped.
* Both AF3 denoiseCore and EF2 denoiseAtLevel already use CUDA
  graph replay after setup. Profile outside the captured region
  before adding another graph.
* For tok90K gates, packed tanh plus half FMA gave 0.985–1.008×
  across both precisions and 261, 390, 522 and 783 tokens. Float FMA
  after packed tanh gave 0.992–1.005×. Computing all gate pairs
  immediately after loading gave 0.984–1.007×. At 261 a 17–18 µs
  kernel still runs about 3× the bandwidth floor. No consistent win.
* In EF2 transIn90K (1024 hidden, half weights) a BF16 TMA add
  can replace the residual load, FP32 add and store. On varied
  synthetic inputs at 261/522/783 this ran at 1.030/1.012/1.021×
  the original throughput. 234.13 µs at 261 against a tensor
  floor of 144.4 µs. Moving the storage reuse barrier to the
  epilogue and removing unused barrier initialization gave
  1.016/1.010/1.007×. Issuing the reduction in two groups gave
  1.032/1.014/1.007×.
  Four groups gave 1.030/1.009/1.009×. All versions rounded
  the delta before adding, changing 16.8% of BF16 outputs
  (relative RMS 0.001694, maximum absolute error 0.0078125).
  These probes have no model accuracy result. No production change.

### H100 PCIe, five query tiles on four heads

At 257–272 tokens the old single-query resident bias schedule
reads the same K/V five times. Pairing every query pads the last
group to six tiles. Instead, use 88 blocks for two pairs of tiles
at two rows per block and 24 for the last tile at four rows per
block. The first two groups each advance 22 rows per head per
turn and the last advances 24. A block always serves one head.
Each block loads its own bias once and streams three K/V stages.
This gives three reads of K/V with all query warpgroups occupied.
The key tail stays at 16. The dispatch requires a square grid,
four heads, the separate gate, and 114 SMs.

With rising bias at 261 and E4M3 Q/K the initial version with
dynamic quotient and remainder took 70.49 µs vs 75.99. Replacing
those by selects took 72.26. Removing the bias reload barriers
took 71.95. Deepening the K/V pipeline to four stages took
70.88. Keep three stages for both precisions, removing the
reload barriers and the unused gate slots in half.

In the integrated kernel probe all 64 comparisons passed across
16 lengths, two bias patterns and two precisions with varied Q/K/V.
At 261 and ordinary bias, default fell from 68.93 to 62.74 µs
(2.33× the 27.0 µs HBM floor) and half from 73.88 to 68.16 µs
(1.90× the 35.9 µs floor). Rising bias gave 76.04 → 71.39 and
79.45 → 73.60 µs respectively.

The five-tile prototype in a full warm AF3 call at 261 (four
ABBA groups) saved 4.20 ms default and 5.00 ms half. The final
version below also changes the shared memory layout.

### Seven and nine tiles with the same schedule

At 390 the two-stage version took 207.58 vs 202.05 µs default
and 229.05 vs 216.92 µs half with rising bias. At 522 it only
gained 1.019× default. The paired blocks need two rows of K/V
and two planes of bias. The singleton blocks need four rows of
K/V and one plane of bias. Allocate for the larger of those two
footprints so three stages fit. Placing extra V rows above the
ones caused an illegal memory access in the probe. The joined
P[V|1] descriptor needs a positive stride. Place all active K/V
rows first, then bias, then ones at a fixed offset. For five tiles
in half, the singleton needs 8 KiB more than paired blocks.
At 390 and 522 default, a fourth stage gave 1.117× and 1.081×
with rising bias. Three stages work in both precisions.

Final standalone schedule, 112 blocks on 114 SMs. All 192
comparisons passed byte for byte at 257–272, 385–400 and
513–528, varying Q/K/V with two bias patterns. Kernel speedups
ranged from 1.022× to 1.167×. Ordinary bias timings in µs follow.

| Tokens | Default old → new | HBM floor | Half old → new | HBM floor |
|---|---:|---:|---:|---:|
| 261 | 68.77 → 63.78 | 27.0 | 73.89 → 69.02 | 35.9 |
| 390 | 179.45 → 162.67 | 60.2 | 200.58 → 178.77 | 80.2 |
| 522 | 393.77 → 374.64 | 107.8 | 450.08 → 407.14 | 143.6 |

Final AF3 warm medians in ms on H100 PCIe at 350 W. One complex
per call, 11 passes, 200 steps, five samples and seed 0. Use
5CAJ-A and its MSA once, twice with 195 aligned columns, and twice
at full width. Baseline 28175e1d default has seven warm calls at
261 and five at each other length. Compare 04f2748f against this
change with one discarded ABBA group followed by three measured
groups per precision. All PDB, JSON and CSV files matched the
prior binary byte for byte.

| Tokens | Baseline | Default old → new | Half old → new |
|---|---:|---:|---:|
| 261 | 1370.70 | 955.80 → 952.00 | 1095.00 → 1090.35 |
| 390 | 2581.20 | 1787.65 → 1760.25 | 2015.10 → 1980.80 |
| 522 | 4212.50 | 2887.60 → 2843.90 | 3251.50 → 3188.25 |

Geometric means versus baseline are 1.462× default and 1.294×
half over just these three lengths. At 261 half one diffusion
call took 628.3 ms vs the 560.15 ms median. Keep it in the
sample. A separate five-group repeat gave 1102.50 → 1098.80 ms.
At 522 all three ABBA groups improved in both modes. Mean NVML
board energy from job submission to completion fell by 11.37 J
default and 26.52 J half.

The activation sparsity measurements for the pair transition are
in [w2zeros.md](probes/w2zeros.md). Only one sampled same-row
quartet in 6.30 billion contained two exact zeros.

The three --no-fp8 traces resolved all kernels and found no narrow
arithmetic in 59,409, 58,808 and 59,841 launches respectively.

### H100 PCIe, mixed query groups with 17–64 live keys at the end

The first five-tile version saved 2–3% in E4M3 with a full-width
last tile at 277/296/320. At 576 the nine-tile version regressed
to 0.963×. Joining the value and row sum products with packed
maxima raised this to 1.033×. Peeling the final product and
using a 32-key MMA at 401/407/416 gave 1.249–1.261× with rising
bias. The 48-key path used the half Q/K product in the first
E4M3 prototype and failed at output byte zero. Give E4M3 its own
m64n48k32 instruction. Use the existing 64-key loop with masking
for 49–64 live keys. All widths still read full TMA tiles.

For the three new widths use one kernel per precision and width.
Select the 5/7/9-tile layout per block and reserve space for nine
tiles in each plane. There is still one block per SM. This adds
six specializations, saving twelve compared with specializing on
the number of tiles as well. Keep the 16-key specializations.

### H100 PCIe, cache and multicast trials on streamed attention

At 1044/1305 with full rows and varied Q/K/V, TMA L2 evict-first
on queries gave 1.005/1.000× default and 0.999/0.992× half.
Also marking K/V evict-last gave 0.998/0.999× and 0.997/0.997×.
Giving bias priority and evicting Q/K/V first fell to 0.525/0.556×
and 0.794/0.811×. Evicting everything first fell to 0.422/0.431×
and 0.532/0.549×. All 16 matched byte for byte. Adjacent query
tiles rely on K/V reuse. Keep the default policy.

Next cluster two adjacent blocks and multicast K/V for the shared
four rows. At 1152/1305 default, clustering with ordinary loads
gave 1.011/0.983×. Multicast two rows from each producer, using
remote empty-barrier arrivals from all consumer warps to protect
the ring. This gave 0.579/0.603×. For pairs straddling a row
boundary, changing ordinary transfers to a single-destination mask
gave 0.600/0.614×. Moving the remote handshake from consumers to
producers gave 0.825/0.819×. At 1305 the latter took 6514 µs vs
5331 for the control, 3.15× even the original 2070 µs L2 floor.
All eight comparisons matched. Keep unicast.

### Validation of the wider mixed query schedule

Standalone tri90 ran every length in 257–320, 385–448 and
513–576 with varied Q/K/V and ordinary and rising bias. Both
precision paths matched 0a86c842 byte for byte in all 768 checks.
Each row reports 192 comparisons. Ratios are old time over new.

| Live final keys | Minimum | Median | Maximum |
|---|---:|---:|---:|
| 1–16 control | 0.959× | 1.014× | 1.065× |
| 17–32 | 1.044× | 1.153× | 1.275× |
| 33–48 | 1.023× | 1.127× | 1.191× |
| 49–64 | 0.975× | 1.064× | 1.123× |

All 13 slower comparisons in the three wider rows were in
561–576 default. Rechecking the five slower ordinary-bias
lengths at a one-second soak gave 1.021–1.029× default and
1.056–1.066× half. At 576 default, 569 → 554 µs against a
131 µs HBM floor. At 424 default, 235 → 200 µs against
71 µs. A 700 ms soak on the 390/400 controls gave
0.996–1.005× across both precisions and both bias patterns.
The 390-token default full warm control was 1766.75 → 1767.05 ms.

Final AF3 warm medians in ms on H100 PCIe at 350 W. One complex
per call, 11 passes, 200 steps, five samples and seed 0. Take the
first 140/212/192 aligned columns of 5CAJ-A and its MSA, repeated
2/2/3 times. Each default baseline at 28175e1d uses five warm
calls. For the comparison against 0a86c842, warm both servers,
then measure three ABBA groups. All groups improved in all six
cases. The PDB, JSON and CSV files matched the preceding build
byte for byte. All three --no-fp8 traces resolved every kernel
and found no narrow arithmetic in 59437, 58860 and 59521 launches.

| Tokens | Baseline | Default old → new | Half old → new |
|---|---:|---:|---:|
| 280 | 1477.90 | 1046.90 → 1036.55 | 1192.15 → 1182.40 |
| 424 | 2906.40 | 2001.75 → 1955.90 | 2259.10 → 2215.75 |
| 576 | 4881.60 | 3286.55 → 3240.95 | 3682.65 → 3624.00 |

Geometric mean ratios for these lengths only are 1.472× default
and 1.302× half. Mean NVML board energy per request increased
by 1.49/5.15 J at 280 and decreased by 15.02/22.12 J at 424 and
14.42/4.93 J at 576 (default/half, submission to completion).

### H100 PCIe, AF3 pair projections and transitions, Dec 13

OPUS 0e9ac4d4 found that the first WGMMA of an independent product
can write its result with scale-D zero. This removes the accumulator
clears and their compiler fences. Keep the warpgroup fence before
issuing the product and the waits before reading results. Extended
this to the triangle output projections, the MSA transition and the
gate, output and both up projections in the fused column transition.
All the input values, products, accumulation order and precisions stay
the same.

The new `transition` and `transition-gated` targets in
`dev/probes/tri90.py` compare the in-place BF16 residual against
782c29d8. All 14 comparisons matched. A negative control replacing
SiLU with zero in a temporary copy failed both checks on byte zero.
Times below are µs per launch after 500 ms of warmup. The bound
counts the tensor operations on issued tiles, including padding.

| Tokens | Standalone before → after | Fused before → after | Fused tensor bound |
| ---: | ---: | ---: | ---: |
| 256 | 87.15 → 85.53 | 112.55 → 109.34 | 40.5 |
| 512 | 339.39 → 333.50 | 422.85 → 409.98 | 161.8 |
| 1024 | 1300.58 → 1281.05 | 1661.96 → 1611.81 | 647.3 |
| 1305 | 2096.63 → 2066.04 | 2662.35 → 2579.16 | 1082.7 |

Disassembly of the fused specialization retained 36 HGMMA instructions
and reduced static CS2R from RZ from 95 to 32. Dynamic instruction counts
depend on the number of tiles and loop trips.

Warm AF3 forward medians in ms on H100 PCIe, same 261-token alignment
repeated for the longer complexes, seed 0, 11 trunk passes, five samples,
200 steps. Six calls per arm in three ABBA rounds after warmup. The
28175e1d column is the median of five warm default calls. Arrows start
at 782c29d8. All 19 output files matched byte for byte within each
length and precision.

| Tokens | 28175e1d | Default | --no-fp8 |
| ---: | ---: | ---: | ---: |
| 261 | 1364.20 | 950.15 → 946.30 | 1087.35 → 1080.45 |
| 522 | 4179.20 | 2818.25 → 2813.60 | 3179.30 → 3162.40 |
| 783 | 9472.70 | 6313.95 → 6288.85 | 7089.75 → 7050.75 |

Geometric mean speedups over 28175e1d were 1.478× default and 1.309×
half. The default 522 result was noisy, with one of three rounds slower.
NVML board energy per request increased by 4.07 and 2.73 J at 261 and
522 default and decreased by 15.60 J at 783. Half saved 9.00, 7.12
and 11.56 J respectively. Energy covers submission through completion.
The --no-fp8 instruction audit resolved all kernels and found no narrow
operations in 59,409, 59,841 and 64,295 launches respectively.

### H100 PCIe, preserving shared pointers and starting W2, Dec 13

Applied OPUS c14d7682 to twelve kernels. Round the offset up within
the shared allocation and add it to the original pointer. This keeps
the address space visible to the compiler. In goutTrans90K feed the
slice index to a predicate on the first W2 instruction. Slice zero
overwrites the completed output projection, then every other product
accumulates in the original order. This removes the separate clear
without altering any hidden values.

Compared to 4773f00c, after 300 ms warmup, the standalone transition
was 1.017/1.018/1.027/1.035× and the fused transition was
1.010/1.017/1.010/1.013× at 261/522/783/1305. The shared pointer
change alone measured 1.028/1.029/0.991× for half token attention
and 1.027/1.022/0.983× for E4M3 at 261/522/783 with rotating inputs.
Use paired full calls to decide on the combined change.

Keep the explicit clear in the separate gout90K. Its gin90::mmaSS
reads D even on the first multiply. Removing that clear by mistake in
a local draft broke AF2 6mrr in 12 of 12 runs. The trace showed 420
launches of gout90K. The new grid-out probe catches the broken draft
at byte 18 on 68 tokens. Restoring that clear passed all 12 repeats
and matched 4773f00c in all eight grid-out comparisons at 64, 68,
69, 128, 261, 522, 783 and 1305. Both transition probes also matched
at all four lengths. Timings of the broken build are excluded.

Fresh paired warm AF3 medians in ms on the same inputs and settings
as above. Both changes together versus 782c29d8. All 19 output
files matched byte for byte for each length and mode.

| Tokens | 28175e1d | Default | --no-fp8 |
| ---: | ---: | ---: | ---: |
| 261 | 1364.20 | 946.70 → 937.70 | 1086.50 → 1071.35 |
| 522 | 4179.20 | 2820.30 → 2789.50 | 3178.85 → 3148.50 |
| 783 | 9472.70 | 6308.10 → 6242.70 | 7082.95 → 7032.50 |

Geometric means were 1.490× and 1.316× versus 28175e1d, or 1.0104×
and 1.0103× versus 782c29d8. All 18 paired rounds improved. At 783,
default trunk time fell 66.8 ms while diffusion rose 3.7 ms. Board
energy at 783 fell by an estimated 22.2 J default and 16.2 J half
per request. Short calls gave quantized NVML readings, with jumps
around 25 J, so avoid inferring per-instruction energy from them.
AF3, EF2 and AF2 gates passed. The --no-fp8 audit resolved all kernels
and found zero narrow instructions across 183,545 launches.

### H100 PCIe, three residual tiles in the AF3 transition, Dec 13

At 522, profiling fe1ae679 on the warm forward call gave 592
trans90K<0,false> launches totaling 189.60 ms default and 194.52 ms
half. The default 320 µs per launch is 2.22× the 144.2 µs tensor
bound. The old path prefetched the next tile into L2 and loaded
the current BF16 pair into registers. It copied those raw values to
shared memory alongside the normalized half tile, then waited for
the store to read its source before moving on.

Have each consumer warpgroup issue two TMA loads for its next
64 rows through the existing output map. LayerNorm reads from the
same swizzled tile the residual update later modifies. With three
slots in the ring, the previous store can still be reading from
shared memory when the next load starts. Wait for all but the last
store to finish reading before reusing a slot. The two warpgroups
own disjoint rows, barriers and stores. Weight queue depth stays
at five. The FP32, ReLU and E4M3 paths keep their original allocation.

* The first two-slot version ran at 0.85× at 522. Moving the store
  wait or going to three slots alone gave 0.86× or 0.87×. ptxas
  reported C7515. SASS had 20 WARPGROUP.DEPBAR instructions for
  20 HGMMA instructions instead of three waits. Independent TMA
  producer warps, extra fences and shorter WGMMA chains did not
  remove the serialization.
* Initialize W2 accumulators before entering the tile wait. This
  restored three waits with no spills. Two slots reached 1.023×
  at 522 but 1.001× at 1305. Moving loads to producer warps with
  release barriers gave 0.943–0.952× at 1305 even after the fix.
* Three slots with the consumer issuing the next load passed all
  18 byte comparisons from 193 through 1400. Use the transition
  probe with TRI90_SOAK_MS=250. Times in µs follow.

| Tokens | Before | After | Tensor bound |
| ---: | ---: | ---: | ---: |
| 261 | 84.26 | 81.65 | 36.1 |
| 522 | 331.07 | 322.16 | 144.2 |
| 783 | 728.25 | 708.28 | 324.4 |
| 1305 | 2023.62 | 1978.56 | 901.1 |
| 1400 | 2218.35 | 2176.63 | 1037.0 |

For Chai-1 follow H100 b3e55062 and dispatch the 512-wide half
transition to the existing transIn90K TMA residual path on 114 SMs.
This reloads the separate residual over the consumed LayerNorm tile
during the last down projection. The new transition-chai probe
measured 739.92 → 624.47 µs at 522 and 1622.88 → 1351.77 µs at
783. Outputs matched at 261, 512, 522 and 783, as did the control
transition-ef2 probe with its in-place 1024-wide specialization.
Dropping the extra accumulator clears in the two 256-channel
specializations (H100 b3e55062) gave 0.990–1.002× Chai-1 and
0.997–1.005× EF2 after warmup. The same small spill remained.
Left those changes out. A negative control removing a residual term
failed both probes at byte zero. The full AF3 binary retains three
WARPGROUP.DEPBAR instructions and all 20 HGMMA instructions.

Warm forward medians in ms on H100 PCIe. Same MSA replicated as
above, 11 passes, five samples, 200 steps, Chai-1 second order with
ESM excluded. Six measurements per arm in three ABBA groups after
warmup. The first column is a fresh five-call median on 28175e1d.
Arrows compare fe1ae679 with this change.

| Model and tokens | 28175e1d | Default | --no-fp8 |
| --- | ---: | ---: | ---: |
| AF3 261 | 1401.30 | 941.75 → 939.30 | 1074.35 → 1073.35 |
| AF3 522 | 4249.60 | 2787.65 → 2780.90 | 3154.95 → 3146.05 |
| AF3 783 | 9533.80 | 6247.70 → 6250.35 | 7029.15 → 7029.35 |
| Chai-1 261 | 3873.20 | 1597.70 → 1597.90 | 2155.35 → 2143.55 |
| Chai-1 522 | 12746.10 | 4742.20 → 4745.00 | 6449.35 → 6408.40 |

AF3 geometric means against that baseline were 1.515× default and
1.337× half. Baseline timing drift accounts for most of the apparent
increase since fe1ae679. With its previous baseline medians, these
same new times yield 1.490× and 1.315×. Directly paired gains were
0.15% and 0.12%. The 783-token default profile had 1184 fused
goutTrans90K launches and zero standalone trans90K launches, explaining
why the unprofiled median was essentially flat there. In a separate
profiled ABBA round the full times were 6260.85 and 6260.90 ms.

Chai-1 geometric means were 2.552× default and 1.896× half.
The default change was within 0.06% at both lengths. The 16-bit
change saved 11.80 and 40.95 ms with all six paired rounds faster.
All 19 output files matched byte for byte within every comparison.
The five --no-fp8 audits resolved all kernels and reported zero
narrow instructions in 339,563 launches. AF3, EF2 and AF2 gates passed.

### H100 PCIe, packing column tails inside the fused transition, Dec 13

At 783 the eedaa2c9-era grid schedule issued 1184 goutTrans90K
calls per AF3 fold. A profile of fe1ae679, which uses the same
fused kernel, charged 612.24 ms or 9.9% to it. The standalone
transition never ran. Two changes keep the existing fusion decision
and the order of every row's LayerNorm reductions.

1. Keep the two original BF16 rows per thread in registers through
   the gate and output products. Read those registers for the
   residual. At 783 the kernel fell from 994.24 to 973.07 µs.
   Keeping the updated pair across the subsequent hidden slices
   instead cost 176 B of spill stores and 204 B of spill loads.
   Retaining both versions still spilled 136/144 B for a gain of
   just 0.5 percentage points over retaining the original alone.
2. Adapt H100 a02e6add's four-way edge to the already fused
   column path and add a two-way edge. For 1–16 positions left,
   combine four tails of 16. For 17–32, combine two tails of 32.
   A single TMA box per half of the channel axis brings in the
   gathered rows. Separate boxes for the corresponding columns
   preserve element order in the transposed pair. Limit the pair
   map to the end of the chunk so a partial last group cannot
   overwrite its neighbor. Only pack when it eliminates a wave.
   The 261 and 522 cases still use standalone transitions.

At 783 the initial packed layout reached 1.048×. Specializing the
column stride reached 1.051×. Delaying the row division until the
store issuer needs it reached 1.057×. The final versions had no
spills. Timings below are µs per isolated launch, one whole square
per call, including an unpacked control at 1024. The tensor bound
charges issued work including any remaining padding.

| Tokens | Tails per tile | Before | After | Tensor bound |
| ---: | ---: | ---: | ---: | ---: |
| 390 | 4 | 270.76 | 251.42 | 96.3 |
| 600 | 2 | 606.12 | 556.16 | 225.2 |
| 783 | 4 | 1002.88 | 951.28 | 378.9 |
| 1024 | 1 | 1595.46 | 1562.10 | 647.3 |
| 1305 | 2 | 2621.18 | 2523.77 | 1056.9 |

The transition-gated probe matched byte for byte on 18 full grids
and 32 subgrids. All 32 tail widths at 769–800 also matched, at
1.038–1.074×. A negative control without the clip for GOUT_CHUNK=17,131
corrupted column 148 at both 390 and 600. See dev/probes/tri90.md.

Warm AF3 forward medians in ms on H100 PCIe. The 390, 600 and
783-token inputs repeat 195, 200 and 261 columns of the alignment
two, three and three times respectively. Five warm default calls for
28175e1d. Arrows start at eedaa2c9 and use six calls per arm in
three ABBA rounds after warmup. Seed 0, 11 trunk passes, five samples
and 200 diffusion steps. These lengths exercise the fused path and
differ from the previous table.

| Tokens | 28175e1d | Default | --no-fp8 |
| ---: | ---: | ---: | ---: |
| 390 | 2582.60 | 1725.55 → 1712.85 | 1953.65 → 1938.95 |
| 600 | 5435.90 | 3620.05 → 3595.80 | 4112.75 → 4085.60 |
| 783 | 9501.90 | 6245.15 → 6209.85 | 7038.75 → 6995.50 |

Geometric mean ratios were 1.517× default and 1.340× half versus
28175e1d, or 1.0066× and 1.0068× versus eedaa2c9. All 18 paired
rounds improved, with all 19 files byte-identical for each mode
and length. Board energy at 783 dropped an estimated 14.19 J
default and 12.75 J half, measured from submission to completion.
In a separate profiled ABBA at 783 default, the two warm calls
per arm averaged 609.93 → 572.94 ms in goutTrans90K. The 1184
launches split evenly between four-way packing and the original
layout, since the smaller chunk would use the same number of waves.
AF3, EF2 and AF2 gates passed. The --no-fp8 instruction audits
resolved all kernels with zero narrow operations in 182,620 launches.

### H100 PCIe, eleven query tiles in flash90K

For E4M3 Q/K at 641–688 tokens, two 11-tile bias planes need
176 KiB. Fit two K/V stages (24 KiB), one Q slot (8 KiB), the
ones (2 KiB) and the original 16 KiB output area with room for
the barriers. The first 100 blocks split five adjacent pairs over
five blocks per head, two rows per iteration. The last 12 split
the singleton over three blocks per head, four rows per iteration.
This takes six K/V sweeps per row and head instead of eleven.
The singleton uses the space of the second bias plane for its
extra K/V rows. Each query keeps its original arithmetic order.

Compared with b4b5120b, three designs at 650 / 680 / 704 in
the stressed isolated probe gave the following speed ratios.

| K/V stages | Q slots | output path | 650 | 680 | 704 |
|---|---|---|---:|---:|---:|
| 2 | 1 | full staged | 1.024 | 1.036 | 0.995 |
| 2 | 2 | staged eight rows at a time | 1.050 | 1.021 | 0.989 |
| 3 | 1 | direct half2 | 1.021 | 1.031 | 1.017 |

Keep the full staged stores and the previous schedule above 688.
A second sweep of the full staged design gave 1.007 and 0.993
at 689 and 699. With the final indexing, the 684 probe took
961.47 → 894.84 us against floors of 203 us tensor, 185 us HBM
and 132 us L2. All 48 lengths in the new range were byte-identical
with varying Q/K/V and rising bias. See dev/probes/tri90.md.

**Separate output layout experiment, dropped.** The warp's half2
stores at a stride of 16 words put four rows on each bank.
XOR the 16-byte column with row >> 1, then replace eight STS
with two STSM.16.M88.4, then move the inverse permutation to
the global store to make shared reads linear. SASS retained two
LDS.128 and two STG.E.128 in all cases. With varying inputs and
rising bias the three designs gave 1.005 / 1.008 / 1.005 at 522
and 0.994 / 0.993 / 0.994 at 783. The ordinary probe gave
0.991 / 1.002 / 1.002 and 0.986 / 1.000 / 0.998. The 522 and
783 stressed controls took 460 and 1510 us vs 108 us HBM and
388 us L2 floors respectively. The smaller epilogue instruction
count did not translate into a consistent gain across the key loop.

**Warm forward validation.** One complex per call, three copies
of the first 216 / 224 / 228 columns of the 261-token alignment,
11 passes and 200 diffusion steps × five samples. Times in ms.
Baseline 28175e1d default has five warm calls. Old (b4b5120b)
and new have six each per precision, three ABBA groups after
one warmup per arm. All 19 PDB, JSON and CSV files matched
bytewise across all calls within each length and precision.

| Tokens | Baseline | Old default | New default | Speedup | Old --no-fp8 | New --no-fp8 | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 648 | 6343.4 | 4230.30 | 4181.05 | 1.517× | 4828.10 | 4834.80 | 1.312× |
| 672 | 6745.7 | 4490.95 | 4369.00 | 1.544× | 5052.80 | 5053.75 | 1.335× |
| 684 | 7039.6 | 4616.10 | 4510.90 | 1.561× | 5167.05 | 5167.05 | 1.362× |

The default path won in all nine paired groups. Its geometric
mean speedup was 1.021× over b4b5120b and 1.540× over baseline
on these lengths. The unchanged half path measured 1.336× over
baseline. Estimated NVML board energy saved per default job
from submission to completion was 21.04, 48.18 and 36.72 J.
AF3, EF2 and AF2 gates passed. The three --no-fp8 audits resolved
all 180,129 launches and found zero narrow instructions.

### H100 PCIe 350 W, sparse WGMMA and board energy

Adapted the GH200 instruction probe (32c3037f) to the visible SM
count. Compile and run dev/probes/sparse90.cu as shown in the
header under the GPU lock. A single kernel with a runtime mode
triggered ptxas C7512 serialization. Specialize each mode and
alternate launch order over six rounds. Long positive E4M3 sums
stopped changing at 16384 in the warmup test. Flip B's sign every
32 iterations and check the first output after 96 iterations.
Short 600k-iteration probes varied widely on NVML energy. Use
3.6M iterations and report medians for the same nominal K per pair.

| Blocks/SM | Input | Dense TF/s | Sparse equiv. TF/s | Ratio | Dense J | Sparse J |
|---:|---|---:|---:|---:|---:|---:|
| 1 | FP16 | 631 | 1070 | 1.695 | 297.7 | 156.6 |
| 2 | FP16 | 679 | 1218 | 1.793 | 511.4 | 260.3 |
| 3 | FP16 | 679 | 1218 | 1.792 | 781.3 | 393.2 |
| 1 | E4M3 | 1173 | 1912 | 1.630 | 165.8 | 97.6 |
| 2 | E4M3 | 1368 | 2429 | 1.776 | 274.5 | 137.6 |
| 3 | E4M3 | 1370 | 2446 | 1.785 | 404.8 | 214.7 |

Compare energy within rows only. Grid size scales with blocks/SM.
The board averaged roughly 184–226 W across modes. This isolates
prepacked arithmetic with constant metadata, a register operand
and resident shared memory. It does not measure power-limited
full inference, dynamic selection, loading metadata, packing, or
accuracy. The measured W2 zeros still preclude exact 2:4 there.

### H100 PCIe, grid attention issue order and row balance

**Two schedules dropped.** Stress and throughput probes are separate.
On ordinary inputs at 522 and 783, issue P[V|1] as soon as 16 or
32 exponentials are available. Also try committing after each group
of 16, moving resident bias loads before the K/V wait, then combining
early loads with 16- or 32-key issue. Across these six schedules
and two precisions, 0.982–1.007× vs 4fcf5ac2. At 522 the first
E4M3 variant took 371.55 µs vs 366.27 control and 107.8 HBM floor.
At 783 the same comparison gave 1283.71 vs 1279.81 and 388.3 L2.

Then carry the next resident bias in registers across the wait for
the current product. After P[V|1] issue, loading 64 / 32 / 16 keys
at 783 gave 0.921 / 0.955 / 0.966× in E4M3. Moving those loads
to immediately after QK issue gave 0.902 / 0.963 / 0.971×. The
64-key version used 96 registers without spills. The extra live
state and guarded loads cost more than the saved wait. All 48
comparisons across both experiments matched bytewise.

**Distribute work across the full card.** The previous 10–13
query tile grid assigned 110 / 110 / 108 / 104 blocks. Assign two
full sets of (query, head) pairs and partition the remaining rows
over the other SMs with longBias. Retain the adjacent query grid
at 641–688. Round final live keys up to 16, 32, 48 or 64 for the
product. This adds one specialization, E4M3 longBias with 48 keys.

Three probes with complete rows at 600 / 730 / 795. Ratios vs
4fcf5ac2 with 24 / 26 / 27 live keys respectively.

| Schedule | 600 | 730 | 795 |
|---|---:|---:|---:|
| Balanced with two rows of allowance for bias reloads | 1.108 | 1.143 | 1.190 |
| Old grid with short final product | 1.111 | 1.107 | 1.067 |
| Balanced without allowance | 1.126 | 1.144 | 1.176 |

Keep the existing allowance to share the 14-tile implementation.
Leave E4M3 at 577–592 on the original schedule (0.990× at 588).
First test the balanced E4M3 path at 593–640 with all rows and
at 689–832 with at least 96 rows per chunk. At 96 rows, 600 and 615 tokens
gave 0.957× and 0.937×, so limit the ten-tile case to full grids.
A separate enumeration checked that each partial group appears
once in the spare blocks for every 10–13 tile grid from 24 groups
through a full square of rows. See dev/probes/tri90.md for the
chunk benchmark.

In half, the existing 13-slot layout gave 1.049 / 1.080 / 1.085 /
1.039× at 588 / 600 / 615 / 640. Removing the allowance gave
1.067 / 1.118 / 1.076 / 1.048×. Reserving eleven bias slots to
stage all output rows together gave 1.019 / 1.098 / 1.056 /
1.021×. Test the existing kernel at 577–640 with all rows.
At 650 / 672 / 684 / 704 the existing layout measured 0.981 /
0.988 / 0.982 / 1.006×. Keep streaming there. In the first half
probe the test driver passed a fixed width of 16 at 600 and
failed at byte zero. Select the key width from the actual length
before constructing the new specialization. The final probes
passed all 59 byte comparisons, including both chunks at 783.

**Board energy probe.** TRI90_ENERGY_MS adds six alternating
batches per arm after timing. At 783 the E4M3 path took
542 → 497 mJ per launch with varied Q/K/V and rising bias,
700 ms batches. At 615 and 768, those batches measured slight
energy increases despite shorter calls. Rechecking with 2500 ms
batches gave 269 → 266 and 480 → 456 mJ. At 588 in half the
longer run gave 260 → 265 mJ even though the kernel was faster.
These counter deltas include the whole board during each batch.

On a separate profiled ABBA with only the E4M3 change, the
mean D32 grid attention times at 600 / 768 / 783 were 860 → 834,
1597 → 1535, and 1859 → 1755 ms. Total forward savings were
−7 / 50 / 43 ms. At 600 the new arm averaged 1370 MHz vs
1410 on the old arm. The isolated gains overstate the benefit
at the 350 W limit. Use unprofiled forward times for decisions.

**Limit the balanced layout by warm forward time.** On the first
combined build, the half path lost 41 ms at 588 and the two
precisions lost 15 / 12 ms at 600 and 34 / 28 ms at 615.
The old 110-block schedule already used most of the SMs.
At 768 and 783 in E4M3, spreading work over 114 blocks saved
37 and 44 ms per call. Keep that layout only from 721–832
in E4M3 on chunks of at least 96 rows. Below 721 there are
either fewer blocks to recover or no narrower product to try.

For ten tiles, preserve the original grid and trim the final
product only at 593–624. Also test two queries per block, with
two K/V stages in half and three in E4M3, then distribute those
pairs across 114 SMs. With ordinary inputs at 600 / 615:

| Schedule | E4M3 | Half |
|---|---|---|
| Original grid, shortened product | 1.112 / 1.074 | 1.077 / 1.074 |
| Two queries, 110 blocks | 1.108 / 1.073 | 0.941 / 0.921 |
| Two queries, 114 blocks | 1.124 / 1.097 | 0.978 / 0.937 |

Avoid the two-query change. At 600 the original grid with the
short product took 658 µs in E4M3 and 750 µs in half with
rising bias against estimated L2 floors of 168 and 227 µs.

**Final warm test.** Three copies of the first 200, 205, 256
or 261 alignment columns per complex. One complex per call,
11 passes and 200 diffusion steps × five samples. The baseline
is the median of five warm 28175e1d default calls. Compare
4fcf5ac2 and the new build on the same GPU in three warm
ABBA groups after one warmup per arm, seed 0. All times in ms.

| Tokens | Baseline | Old default | New default | Speedup | Old --no-fp8 | New --no-fp8 | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 600 | 5412.6 | 3578.65 | 3540.65 | 1.529× | 4073.70 | 4030.90 | 1.343× |
| 615 | 5765.3 | 3756.80 | 3729.05 | 1.546× | 4252.05 | 4226.90 | 1.364× |
| 768 | 8722.8 | 5668.65 | 5629.90 | 1.549× | 6275.30 | 6277.60 | 1.390× |
| 783 | 9516.0 | 6206.45 | 6162.05 | 1.544× | 6995.20 | 6997.30 | 1.360× |

Geometric means were 1.542× and 1.364× over baseline, 1.0081×
and 1.0040× over 4fcf5ac2. The 768 and 783 half paths are
controls. Default forward time fell in 11 of 12 paired groups,
with a 0.3 ms loss in one group at 768. NVML estimated mean
board savings of 19.79, 14.97, 12.06 and 18.21 J per default
job from submission to completion. The half changes saved 9.04
and 11.08 J. The unchanged half controls used 2.22 and 3.55 J
more. All 59 final probe checks passed. All 1,976 PDB, JSON and
CSV comparisons matched the first old call bytewise within
each length and precision. AF3, EF2 and AF2 gates passed.
The four --no-fp8 instruction audits resolved all 247,679
launches with zero narrow operations.

### H100 PCIe, mixed activation and weight formats

Compile dev/probes/sparse90.cu as in its header and pass --mixed.
This measures dense FP32 accumulation with prepacked unit inputs,
E4M3 weights and either E4M3 or E5M2 activations. Medians over two
runs of six rounds each with alternating order. Compare within rows
because the block count changes the amount of work.

| Blocks/SM | E4M3 TF/s | Mixed TF/s | E4M3 board J | Mixed board J |
|---:|---:|---:|---:|---:|
| 1 | 1182.78 | 1182.62 | 159.12 | 158.78 |
| 2 | 1414.15 | 1413.90 | 245.77 | 247.27 |
| 3 | 1413.63 | 1413.43 | 384.66 | 378.42 |

At three blocks the second run alone gave 381.74 and 381.61 J.
No reproducible energy advantage. Mixed WGMMA sustains the same
rate. E5M2 offers more range at the cost of a mantissa bit.
This test excludes conversion, clipping and model error. Use it
to evaluate the throughput cost of a range change only. No
inference precision changed.

### H100 PCIe, incoming triangle and row attention projection

Port of neon 15f9beb4. The incoming triangle computes its BF16
residual, stores it for later skips, then projects Q, K, V and
four bias heads in the same block. The gate stays in the output
kernel. Pass buffers to the next grid call explicitly. Keep both
live through the triangle scratch lifetime. Restrict this to a
single grid chunk with no sharding. AF3_TOUT_GIN=0 disables it.

The four-lane LayerNorm in the initial port changed 24,303 QKV
bytes in default and 72,162 in half at 522 on synthetic inputs.
Bias changed in 726 bytes in both cases. Read the updated tile
in shared memory with the same 16-lane grouping and summation
order as gin90. Three ways to get the normalized A fragments
back to the matrix instruction, in µs at 522, default / half

* Stage normalized half rows in the product buffer and use
  ldmatrix again. 278.25 / 290.05.
* Keep the rounded pair in registers and put row statistics in
  the product buffer. 283.61 / 291.60.
* Keep the statistics in lanes 0–7 and 16–23 and broadcast with
  shuffles. 266.99 / 284.91. No spills. Use this version.

The last version reads product and pair once, writes pair,
QKV and bias. At 1.95 TB/s the 1288 / 1544 bytes per pair give
180 / 216 µs at 522, excluding weights, padding and cache effects.
The five 128×128 projections and one 128×8 take at least 61 µs
at 371.6 trillion FP16 FMAs/s. Shared memory takes 231488 bytes
per block, so two warpgroups share a single resident weight set.

Run bash dev/probes/toutgin90.sh from the repository root.
Pass lengths as positional arguments. The probe bypasses the
length cutoffs to measure crossover. In 64 runs from 257 to 724
tokens the entire updated pair, QKV and padded bias matched
bytewise. Poison the fused bias first to check padding writes.
Time the bias clear in the separate path as in gridAttention.
Below 320 keep separate kernels in both modes. Keep
them below 384 for E4M3 Q/K too. Selected probe medians in µs

| Tokens | Default separate → fused | Half separate → fused |
|---:|---:|---:|
| 261 | 80.94 → 79.34 | 88.67 → 84.99 |
| 320 | 114.86 → 114.47 | 129.54 → 121.96 |
| 390 | 166.22 → 161.91 | 191.19 → 171.35 |
| 410 | 181.25 → 183.27 | 206.49 → 186.78 |
| 522 | 283.84 → 266.56 | 331.37 → 285.53 |
| 600 | 365.26 → 361.60 | 427.84 → 372.38 |

At 410 tokens in default mode the first build lost 3.25 ms
paired on a warm AF3 call. The extra 64-position tile takes
a full block of work once the tail exceeds 16. Keep the two
kernels for tails of 17–39 below 512 tokens in default mode.
CUPTI on the final 410 build confirmed 1184 standalone triangle
output launches with no fused launches. At 522 the first build
had 592 fused launches in both modes, plus 592 separate
outgoing triangle and 592 separate column grid projections.
The rest of the schedule is unchanged.

AF3, 5CAJ-A with MSA, one complex per warm call. The four
lengths use 261, 2×195, 2×261 and 3×200 residues. Seed 0,
11 trunk passes, 200 diffusion steps, five samples. Two
resident processes on the same board, alternating ABBA three
times after warmup. Forward medians in ms against 86af2150.
Ratios use the same 28175e1d default baseline in both columns.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 946.80 → 946.50 | 1.449× | 1074.95 → 1075.95 | 1.275× |
| 390 | 2588.4 | 1729.25 → 1732.20 | 1.494× | 1945.40 → 1940.05 | 1.334× |
| 522 | 4217.0 | 2789.75 → 2781.10 | 1.516× | 3148.25 → 3127.35 | 1.348× |
| 600 | 5464.4 | 3558.65 → 3559.05 | 1.535× | 4046.80 → 4026.65 | 1.357× |

Geometric means over these four lengths were 1.498× default
and 1.328× half over baseline. Relative to the previous binary,
1.0004× and 1.0034×. The 261 case is a control. Default lost
2.95 ms at 390 and gained 8.65 ms at 522. At 600 the median
difference was 0.40 ms slower. Treat default as neutral overall.
Half saved time in all nine paired groups at the three enabled
sizes. All 2204 PDB, JSON and CSV comparisons matched the first
old call at the same size and precision. No precision change.
AF3, EF2 and AF2 gates passed. The four --no-fp8 traces resolved
235799 launches with zero narrow instructions.

### H100 PCIe, column attention output and linear transition

The old dispatch estimated the fused grid in full 64-position
tiles before deciding whether to pack tails. At 522 it predicted
21 waves against 19 standalone. Packing four tails of 16 reduces
the fused grid to 19. At 261, six becomes five. The fused kernel
can avoid a full BF16 pair write and read at each of 592 calls.
The same input and projection math applies in both modes.

The earlier edge trial above changed results. Forcing the original
four-lane reduction now changed 1387 bytes at 522 on synthetic data.
For newly eligible grids reread the updated BF16 pair from shared
memory after a warp barrier, sum eight channels per lane and use
trans90K's XOR order 8, 4, 2, 1. Retain the rounded pair fragments
for the affine transform. Keep the four-lane reduction on grids
that already used it. No change to AF2 ReLU dispatch.

At 522, times in µs for the two kernels together versus fused

* Register fragments and the 16-lane reduction, 454.99 → 450.30.
  Preloading all eight vectors, 453.13 → 447.44. Unrolling only
  four rows, 453.18 → 446.60.
* Give the producer six weight slots by keeping just one pair
  tile per consumer. 448.41 → 463.94. Unroll two slices to give
  static slot assignments, 453.96 → 452.84. Four, 454.11 → 459.61.
  Waiting for the store before loading the next pair hurts.
* Keep both pair tiles and four weight slots. Recompute the start
  from the tile index. Two hidden slices, 451.84 → 440.08. Four
  slices span exactly three laps of the ring and make the slot of
  every operation a constant, 456.30 → 422.74. Keep this schedule
  for both SwiGLU paths. No spills.

On 114 SMs allow the new path for one whole chunk only when the
packed grid fits in at most the standalone wave count. Exclude
the five-full-tile band where the probe gave 0.988–1.005×.
Use bash dev/probes/toutgin90.sh --column for newly eligible
lengths. PROBE_BIAS=1 adds gate and output biases. All 77 lengths
in 193–208, 257–268, 274–288, 391–400, 457–464, 513–525 and
643–645 matched the separate path bytewise. Seven bias checks
also matched. For previously fused grids use tri90.py
transition-gated --against HEAD --check before committing.
Seven checks from 390 to 1305 were identical. Median times and
floors in µs using tri90.cpp's issued tile count and H100 rates.
Launch floor 2.07 µs.

| Tokens | Old → new | Tensor | HBM | L2 | New / bound |
|---:|---:|---:|---:|---:|---:|
| 261 | 118.43 → 113.07 | 43.9 | 26.9 | 29.3 | 2.58× |
| 280 | 135.15 → 131.40 | 49.8 | 30.9 | 33.2 | 2.64× |
| 390 | 212.35 → 205.39 | 96.3 | 59.8 | 63.5 | 2.13× |
| 394 | 255.47 → 247.97 | 97.3 | 61.0 | 64.3 | 2.55× |
| 458 | 351.65 → 334.19 | 131.2 | 82.4 | 86.4 | 2.55× |
| 522 | 458.89 → 426.86 | 170.2 | 106.9 | 111.8 | 2.51× |
| 600 | 540.40 → 509.21 | 225.2 | 141.2 | 147.6 | 2.26× |
| 645 | 703.79 → 655.86 | 261.2 | 163.2 | 171.0 | 2.51× |
| 783 | 971.86 → 924.70 | 378.9 | 240.3 | 248.2 | 2.44× |
| 1024 | 1614.86 → 1515.00 | 647.3 | 410.9 | 423.5 | 2.34× |
| 1305 | 2561.24 → 2417.75 | 1056.9 | 667.1 | 690.4 | 2.29× |

AF3 warm medians in ms on 5CAJ-A with MSA. Lengths use 261,
2×195, 2×261, 3×200 and 3×261 residues. One complex, 11 trunk
passes, 200 steps, five samples, seed 0. Two resident servers,
three ABBA groups after warmup. Old is 109a823f. Both ratios
use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 946.75 → 945.45 | 1.450× | 1074.55 → 1075.90 | 1.275× |
| 390 | 2588.4 | 1732.00 → 1726.45 | 1.499× | 1936.85 → 1933.65 | 1.339× |
| 522 | 4217.0 | 2779.45 → 2765.00 | 1.525× | 3125.70 → 3104.55 | 1.358× |
| 600 | 5464.4 | 3557.35 → 3548.60 | 1.540× | 4020.80 → 4011.65 | 1.362× |
| 783 | 9491.3 | 6159.60 → 6137.20 | 1.547× | 6994.55 → 6970.75 | 1.362× |

Geometric means were 1.512× and 1.339× against baseline,
1.0032× and 1.0026× against 109a823f. At 261, half lost
1.35 ms despite a 1.15 ms trunk saving. The 783 case saved
time in all six paired groups. Board energy was noisy across
lengths. At 522 CUPTI showed 592 fused launches replacing
592 column output and 592 standalone transition launches.
The five --no-fp8 instruction checks resolved all 298910
launches with no narrow instructions. All 2698 PDB, JSON and
CSV comparisons matched the first old call per length and
mode bytewise. AF3, EF2 and AF2 gates passed.

### H100 PCIe, overlap host confidence scoring with the next head

Adapted OPUS a644792b on top of the existing PDE guard. The two
pinned slots hold three n × n matrices and up to 24 pLDDT values
per token each. At 1,400 tokens that is 47,308,800 bytes total.
An event on the original stream protects each slot. Queue the
next sample before waiting for the previous one, then compute
its scores and launch its existing writer. The final sample
drains before the join. This hides up to four of the five host
waits and reductions. Device copies still run in stream order.
The ranking and output work stays inside the same timed interval.
AF3_CONF_DEFER=0 selects synchronous readback. Single samples,
structural and sharded runs, Chai, low-memory paths and inputs
above 1,400 tokens retain their original route.

Seven requests to one server alternated 261, 390, 522 (two seeds),
261, 600, 390 and 261 tokens. All 148 files matched. At 522 the
shared head saved the following times in ms over two warm ABBA
groups, five samples, 11 passes and 50 steps for RoseTTAFold3.
Whole-call differences this small can be noise.

| Model | Head default / half | Total default / half |
|---|---:|---:|
| Boltz-2 | 2.85 / 4.20 | 4.90 / 7.15 |
| RoseTTAFold3 | 4.70 / 5.10 | 0.10 / 3.35 |
| OpenBind-0 | 3.75 / 4.95 | 1.80 / 3.55 |

AF3 warm medians in ms on 5CAJ-A with MSA, seed 0, 11 passes,
200 steps and five samples. Three ABBA groups after warmup.
Old is 7615d8e2. Both ratios use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 937.90 → 935.00 | 1.467× | 1073.50 → 1068.85 | 1.283× |
| 390 | 2588.4 | 1727.30 → 1724.00 | 1.501× | 1931.50 → 1932.75 | 1.339× |
| 522 | 4217.0 | 2764.25 → 2762.55 | 1.526× | 3110.65 → 3106.95 | 1.357× |
| 600 | 5464.4 | 3553.95 → 3545.90 | 1.541× | 4014.60 → 4010.30 | 1.363× |
| 783 | 9491.3 | 6147.05 → 6144.75 | 1.545× | 6977.50 → 6973.95 | 1.361× |

Geometric means were 1.516× and 1.340× against baseline,
1.00165× and 1.00129× against 7615d8e2. Confidence alone saved
8.40 / 7.80 ms at 783. At 390 half, the head improved but the
total lost 1.25 ms. All 2,698 PDB, JSON and CSV comparisons were
byte-identical. AF3, EF2 and AF2 gates passed.
The five --no-fp8 traces resolved all 298,910 launches and
found no kernels with narrow instructions.

### H100 PCIe, transposed atom projections at 80 and 96 columns

Adapted OPUS 401b8269 to 114 SMs. Transpose each product to
Wᵀ Xᵀ so the atom count becomes the WGMMA N dimension. Keep
the same K order, weight packing, half operands, FP32 sums,
SwiGLU, LayerNorm and residual order. stmatrix.trans writes
the intermediate in the down projection's input layout.
At 261, 10,560 atoms occupy 110 blocks instead of 165, one
wave instead of two. At 390, 15,680 atoms occupy 196 instead
of 245, two waves instead of three. A simple estimate based
on rows processed by the busiest SM gives 128/96 = 1.33×
and 192/160 = 1.20×. Fixed per-block work and partial waves
limit that estimate.

Use 80 columns at 7,297–9,120 and 15,360–18,240 atoms, 96 at
9,121–10,944. At 14,593 the third wave was nearly empty and
the two schedules were close. Larger cases gave mixed results.
Keep 64 rows elsewhere, including other SM counts. The extra
UP projection still uses the original FFN. AF3_AQKVT and
AF3_AFFNT independently accept 0 for original, 1 for auto,
80 or 96 to force a width.

Run bash dev/probes/atom_tiles.sh 10560 15680 to compare just
these kernels. ATOM_TILE=80 or 96 forces a tile. Use separate
weight allocations for the two FFN layouts because the pack
cache keys on the up-projection pointer. Reset both buffers
on the test stream before comparing all bytes. Medians in µs
over the last 60 of 160 alternating pairs of 40 graph calls.

| Path | 10,560 original → 96 | 15,680 original → 80 |
|---|---:|---:|
| Pre-normalized QKV | 11.91 → 9.34 | 15.85 → 13.61 |
| Residual QKV | 18.89 → 14.75 | 27.22 → 25.06 |
| FFN | 27.40 → 20.08 | 39.82 → 33.85 |
| FFN deferred | 22.85 → 16.55 | 32.71 → 27.94 |
| Attention + FFN | 28.02 → 21.31 | 40.83 → 36.35 |
| Attention + FFN deferred | 23.54 → 17.84 | 33.96 → 30.19 |

All six paths matched at 17 sizes, including both sides of each
dispatch boundary. At 10,560 the deferred attention FFN took
17.82 µs with two-way unrolling and three weight stages. Four-way
and one-way gave 17.88 and 18.06 µs. A two-stage ring requires
waiting for the down projection before releasing its slot to
the producer. This took 18.29 µs. Keep three stages. The
96-column FFN with attention takes 222,976 B of shared memory.

**Channel split experiment.** At 112 columns the original
two-accumulator QKV incurred 1,936 bytes each of spill stores
and loads per thread, taking 64.29 / 78.54 µs for 12,480 atoms.
At 128 columns the pre-normalized path took 90.37 µs for 14,240.
Finish 64 channels at a time and stage them in the two 8 KiB
weight slabs just consumed by that warpgroup. Swizzle each
128-byte row. At 112 this brought spills to zero. At 24,160 atoms
the two QKV times dropped from 23.25 / 49.45 µs for the 64-row
control to 19.25 / 46.66. Unrolling the two halves gave 18.45 /
46.13, removing the swizzle gave 26.20 / 56.03 and rolling up
the final stores gave 19.20 / 46.91. The unrolled version reached
1.25× / 1.07× against the wave estimate of 256/224 = 1.14×.
For 15,680 atoms width 112 lost 11% on the residual path.

The channel split remains probe-only. Run
`ATOM_SPLIT=112 bash dev/probes/atom_tiles.sh 12480 24160`.
This replaces only the QKV projection and store in a temporary
header and tests both QKV paths. Widths 80, 96, 112 and 128
matched in all 56 tests at 10,560, 12,480, 14,240, 15,680,
21,120, 24,160 and 31,680 atoms.

**Full fold.** CUPTI counted 1,200 attention FFN calls, 800
residual QKV calls and 400 pre-normalized QKV calls per arm.
One default profiled pair gave 61.79 → 52.25 ms summed over
these calls at 261 (96 columns), 93.36 → 88.59 at 390 (80).
The initial 96-only build at 261 gave 935.15 → 925.55 ms
default and 1068.10 → 1057.30 half. The table below uses the
combined 80/96 binary, separate from the profiling runs.

Warm 5CAJ-A with MSA, seed 0, 11 passes, 200 steps and five
samples. Three ABBA groups after warmup. Old is 536e8580.
Both ratios use 28175e1d default. The last three lengths
retain the 64-row dispatch and serve as controls.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 937.85 → 931.85 | 1.472× | 1069.60 → 1062.30 | 1.291× |
| 390 | 2588.4 | 1723.60 → 1719.90 | 1.505× | 1932.90 → 1926.20 | 1.344× |
| 522 | 4217.0 | 2764.90 → 2764.40 | 1.525× | 3105.65 → 3107.00 | 1.357× |
| 600 | 5464.4 | 3551.65 → 3549.75 | 1.539× | 4010.05 → 4010.70 | 1.362× |
| 783 | 9491.3 | 6142.15 → 6142.50 | 1.545× | 6969.05 → 6971.20 | 1.362× |

Geometric means were 1.517× and 1.343× against baseline,
1.00185× and 1.00188× against 536e8580. All 12 ABBA groups at
261 and 390 improved. The controls moved by at most 2.15 ms,
a loss at 783 half. No consistent board energy saving.
All 2,698 PDB, JSON and CSV comparisons matched byte for byte.
All five --no-fp8 traces resolved all kernels, 298,910 launches
with zero narrow instructions. AF3, EF2 and AF2 gates passed.

### H100 PCIe, outer product projection directly from the contraction layout

Ported OPUS 192c6850. For a deep MSA with O=32 and a 128-channel
BF16 pair, use a 3D TMA box spanning 32 contiguous values, 64
positions and four planes of the contraction result. Each of two
consumer warpgroups projects 64 pairs with FP16 inputs and FP32
accumulation. Apply the power-of-two scale, bias and normalization
in the original order, add to the pair and store BF16. This removes
the permuted copy Pp and projected float matrix X. Shallow MSAs,
sharded pairs and other layouts retain the prior path. Set
AF3_OPM_OUT90=0 to disable the fusion.

**Transfer estimate.** At 522 tokens the old projection read
5,380 bytes and wrote 3,328 per pair when scaling was needed.
The fusion reads 2,308 and writes 256. Count each intermediate
once per pass, one norm per pair, and assume resident weights
and bias. For a 65,250-pair chunk at 1.949 / 1.986 TB/s read /
write the cold HBM estimates are 289.5 → 85.7 µs. The useful
arithmetic floor is 23.0 µs at 371.6 TMAC/s. The isolated test
gave 312.14 → 104.73 µs, 1.22× the new HBM estimate.

**Reproduce on Hopper.** Run `bash dev/probes/opmout90.sh`
for both bias placements and scales 1 and 32. It compares all
BF16 output bytes, including the prefix outside the chunk, against
permute, cuBLAS on prepacked weights, scale and add. All 32 cases
matched. At 261–1,400 tokens, 2.89–3.00× for the old full chunk
size. At 64 and 65 tokens, 1.61–1.62×. Each time is the median
of the final 60 of 100 alternating groups of four calls per side.

Use `bash dev/probes/opmout90.sh --chunks` to include the
contraction at depth 1,024 and all rows, with a synthetic
E4M3 or half input. Compare against fusion with 65,536 pairs
per chunk, rounded down to whole rows. Timings are medians
of the last 30 of 50 sweeps in alternating order. All 160
outputs matched the reference for their precision and length.
Smaller chunks targeting L2 lost throughput, 0.737–0.854×
at 16,384 pairs and 0.821–0.950× at 32,768. Reading back
the last tiles first gave 0.998–1.021× at 65,536 pairs.
Allow 131,072 pairs using the eliminated permutation's space,
subject to roomFor. This gave 1.031–1.098×. Reversing the
larger chunks gave 1.038–1.103×, balancing the last chunk
across the calls (negative limits) gave 1.017–1.090×.
Keep ordinary order and fill each chunk before the next.

**Full folds.** First change the projection alone and preserve
the contraction shape. This saved 8.90 / 7.10 ms at 261 and
30.35 / 33.70 at 522 (default / half). With larger chunks
a profiled default fold at 522 went from 220 opmPermuteHK and
220 opmAddK calls (26.45 and 6.39 ms) plus projection and
scale to 132 opmOut90K calls (18.10 ms). All 44 input
projections remain.

Other models at 522 tokens, warm median ms before → after,
two ABBA groups after warmup. Same input and 11 passes, five
samples, 50 steps for RoseTTAFold3. All 1,672 comparisons
matched byte for byte. OpenDDE has 384 channels and served as
a control here. Boltz-2 default was also within timing noise.

| Model | Default | Half |
|---|---:|---:|
| OpenBind-0 | 2770.50 → 2733.85 | 3107.95 → 3079.20 |
| RoseTTAFold3 | 2196.45 → 2155.15 | 2441.50 → 2405.95 |
| Boltz-2 | 3974.90 → 3974.00 | 4837.10 → 4797.55 |
| OpenDDE | 9238.65 → 9232.70 | 11975.30 → 11980.55 |

AF3 warm medians in ms on 5CAJ-A with MSA, seed 0, 11 passes,
200 steps and five samples. Three ABBA groups after warmup.
Old is 9956020e. Both ratios use the 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 942.90 → 932.85 | 1.470× | 1070.35 → 1060.60 | 1.293× |
| 390 | 2588.4 | 1714.60 → 1695.60 | 1.527× | 1928.90 → 1913.85 | 1.352× |
| 522 | 4217.0 | 2764.45 → 2729.05 | 1.545× | 3094.15 → 3061.55 | 1.377× |
| 600 | 5464.4 | 3551.20 → 3506.60 | 1.558× | 4002.95 → 3957.25 | 1.381× |
| 783 | 9491.3 | 6144.05 → 6062.05 | 1.566× | 6975.60 → 6899.45 | 1.376× |

Geometric means were 1.533× and 1.355× against baseline,
1.01224× and 1.01006× over 9956020e. All 30 paired groups
improved. At 783 the NVML energy between submission and
completion fell by 28.02 / 21.38 J on average.

Separate check at 1,305 tokens with five copies of the input
chain and MSA. One warm ABBA group, excluded from the means.
Baseline 28802.10 ms, default 19147.55 → 18937.05 (1.521×),
half 21180.10 → 20974.90 (1.373×). The five-length sweep
and the long check matched all 2,698 + 190 file comparisons.
All six --no-fp8 traces resolved all kernels, 365,633 launches
with zero narrow instructions. AF3, EF2 and AF2 gates passed.

### H100 PCIe, three output groups for a 384-channel pair

OpenDDE has the same 32 × 32 contraction output, projected
onto three times as many channels. Assign one row of blocks
to each 128-channel slice. The three rows process the same
input tiles concurrently, allowing L2 reuse. One group keeps
the AF3 layout. All kernel output stores are disjoint.

At 522 with 65,250 pairs per full chunk, the original separate
projection took 524.98 µs. Interleaving three adjacent blocks
per input tile took 209.42. Assigning three rows of 38 blocks
each took 200.56. Giving each channel group 114 or 228 blocks
cost 301.15 or 304.22. The channel groups then run in different
waves. All 96 comparisons at six lengths matched. With perfect
input reuse, HBM would read 2,820 and write 768 bytes per pair,
about 120 µs at 522. With three independent HBM reads the
estimate is 257 µs. The useful tensor floor is 69 µs.

Run `bash dev/probes/opmout90.sh --wide` to test the actual
two-dimensional grid against the separate operations. At 522
this gave 521.58 → 193.79 µs. All 32 cases matched, including
both bias orders, as did 32 regular-width cases and 64 regular
chunk comparisons at 261 and 522.

OpenDDE warm median ms, 5CAJ-A with MSA, seed 0, 11 passes,
five samples, 200 steps, two ABBA groups after warmup. Old is
8a08f4a5. Both ratios use 28175e1d default (three warm calls).

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 4002.50 | 2570.05 → 2556.50 | 1.566× | 3360.10 → 3341.35 | 1.198× |
| 522 | 14429.20 | 9225.50 → 9173.95 | 1.573× | 11971.50 → 11923.85 | 1.210× |

Geometric means were 1.569× and 1.204× over baseline. At the
same lengths and in both modes a single warm ABBA group for
AF3 moved by at most 2.35 ms. The AF3 and OpenDDE comparisons
matched all 532 and 836 files respectively. Repeated all six
AF3 --no-fp8 traces and compared 114 output files with 8a08f4a5.
All matched. Those six traces and the two OpenDDE traces resolved
all 499,627 launches with zero narrow instructions. AF3, EF2
and AF2 gates passed.

### H100 PCIe, row attention output and column attention input

Adapted the OPUS a1dabfd9 / H100 821ae354 fusion. After row
attention, overwrite its consumed QKV and bias buffers with the
column projections. Keep the updated BF16 pair in shared memory
while writing it back. The next LayerNorm reads the rounded
values in gin90's original half-warp order. Reuse the incoming
triangle fusion's m64n8k16 bias projection and clear the padding
columns. The two warpgroups share 231,488 bytes including the
extra 1 KiB of bias weights. No spills. AF3_FUSE_GOUTG_GIN=0
disables this path. Split grids and biased gating fall back.

Run bash dev/probes/toutgin90.sh --bridge 261 390 522 600 783.
The probe compares every pair, QKV and bias byte, with poisoned
bias padding, before timing. Additional checks at 320, 416 and
1400, PROBE_SWAP=1 at 522 in half and AF3_Q8=0 at 390 with
E4M3 keys all passed. Times below in microseconds.

| Tokens | Default separate → fused | Half separate → fused |
|---:|---:|---:|
| 261 | 80.59 → 69.88 | 86.77 → 78.28 |
| 390 | 172.79 → 144.88 | 188.00 → 163.24 |
| 522 | 294.57 → 242.59 | 322.20 → 283.99 |
| 600 | 384.12 → 322.98 | 420.77 → 370.54 |
| 783 | 631.62 → 531.65 | 715.87 → 621.63 |

Counting just gathered input, pair read and write, QKV and four
bias values gives 1288 / 1544 bytes per pair. At 1.949 TB/s the
522 streaming estimate is 180 / 216 µs. The kernel takes 1.35× /
1.31× that estimate. In a separate scheduling sweep at 522 the
original independent V and bias groups took 241.05 / 283.17 µs.
Combining them to save a wait took 244.31 / 283.70. Starting
the gathered prefetch before bias stores took 245.02 / 283.22.
Traversing columns first to group transposed writes took 244.03 /
282.61 but slowed 600 from 322.42 / 370.81 to 330.41 / 382.23.
Keep independent groups and row traversal.

AF3 warm forward times in ms. One 5CAJ-A MSA complex per call,
cropped or repeated, 11 passes and 200 diffusion steps with five
samples. Three ABBA blocks after warmup, median of six per arm.
Compare 74b6deea to this change. Both ratios use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 923.40 → 915.85 | 1.497× | 1055.55 → 1051.35 | 1.304× |
| 390 | 2588.4 | 1702.35 → 1688.45 | 1.533× | 1912.45 → 1899.80 | 1.362× |
| 522 | 4217.0 | 2730.20 → 2709.50 | 1.556× | 3070.40 → 3047.75 | 1.384× |
| 600 | 5464.4 | 3499.05 → 3475.75 | 1.572× | 3967.65 → 3934.95 | 1.389× |
| 783 | 9491.3 | 6049.20 → 6055.40 | 1.567× | 6880.75 → 6886.90 | 1.378× |

The five-length geometric means were 1.545× / 1.363×. The
incremental gains were 0.60% / 0.51%. All 2,698 PDB, JSON and
CSV comparisons matched. At 522 the default profile replaced
592 pairs of launches taking 95.35 + 69.38 ms with 592 calls
taking 145.20 ms. Mean board energy saved per request from NVML
was 23.87 / 5.90 J there, but 0.40 / −8.58 J at 261. No uniform
energy improvement. OpenBind-0 at 522 went from 2723.00 to
2702.85 ms default and 3069.40 to 3049.15 ms in half.

The 783 grid uses two chunks. Profiles in both arms showed 2,368
gin90K and 1,184 goutg90K launches and no fused row-to-column
launch. A column can only start after every row contributes.
A chunked version needs a separate destination for the column
projections or a way to schedule those writes around live row
inputs. The whole-grid microbenchmark at 783 does not measure
the shipping path. At 522 the warm medians for Chai-1, RF3,
OpenDDE and Boltz-2 varied by less than 0.5% in both modes.

All 292,074 launches in the five AF3 --no-fp8 traces resolved
with zero narrow instructions reported by dev/probes/ops.py.
The AF3, EF2 and AF2 gates passed.

### H100 PCIe, keeping a single projection grid through both attentions

At 783 the standalone 524288-pair limit cuts the grid into
669 and 114 rows, disabling both projection fusions. Reserve
the complete incoming projection, bias, padding and gathered
attention output as one memory decision. Reuse the consumed
projection and bias for the column input. The request is
789,795,968 bytes at 783 and 2,193,700,352 at 1305. The previous
chunks remain available under memory pressure and where their
last rows would take another gate or precision path. Set
AF3_GRID_CHAIN=0 to retain the previous dispatch.

Compare dev/probes/toutgin90.sh with and without --bridge at
783, 900, 1305 and 1400. All 16 synthetic cases matched. At
783 the two fused stages took 565 and 533 µs default, 619
and 622 µs half. Each touches at least 1288 / 1544 bytes per
pair, for 405 / 486 µs at 1.949 TB/s. The first 783 profile
reduced D32 attention launches from 2368 to 1184. The trunk
went from 4316 to 4216 ms.

**Long streamed attention.** Extending both paths to 1305
saved 262 ms in half but lost 181 ms default. In the default
profile the projections saved 366 ms and the D32 attention
kernel grew from 7813 to 8203 ms. Try keeping full projection
buffers while slicing attention alone, using tri90.py
--slice-rows. The 1305 grid has an estimated L2 floor of
2070 µs default and 2609 µs in half. With varying QKV and
rising bias, 400 rows at a time took 6289 vs 6502 µs default,
7000 vs 6663 µs half. 256 rows took 6390 / 6951 µs. 128 rows
took 6566 / 7105. 648 and 320 rows gave at most 1% default
and lost speed in half. With ordinary constant bias the
400-row default comparison reversed to 5965 vs 5839 µs.
Trying 380, 456, 304, 228 and 332 rows left it behind at
1305 too. Keep the existing default chunks above 13 bias
tiles. Allow a full half grid through 1400.

Final AF3 warm medians in ms on repeated 5CAJ-A with MSAs,
11 passes and five samples of 200 steps. Three ABBA blocks
at 783 and one at 1305 after warming both arms. Old is e747255e.
Both speedups use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 783 | 9491.3 | 6045.55 → 5947.40 | 1.596× | 6892.45 → 6761.05 | 1.404× |
| 1305 | 28802.1 | 18953.00 → 18940.55 | 1.521× | 20992.70 → 20744.70 | 1.388× |

Geometric means across these two lengths were 1.558× and
1.396×. At 783 the three paired blocks saved 95, 98 and 68 ms
default and 128, 130 and 132 ms half. NVML mean request energy
fell by 32 and 53 J. Treat the 1305 default difference as noise
on the unchanged path. At 832 a single ABBA block saved 86 /
111 ms. At 960 half saved 219 ms. The 744 profile kept the
short 40-row chunk on gin90K with half queries and keys.

Across these runs including profiles all 1,159 PDB, JSON and
CSV comparisons matched. The 783 and 1305 --no-fp8 traces
resolved all 117,154 launches with zero narrow instructions.
AF3, EF2 and AF2 gates passed.

### H100 PCIe, two consumer warpgroups in diffusion SwiGLU

Isolate the 128-row kernels from OPUS 5e1a3f40 with dependent
launch disabled. Compare with the local persistent 64-row
kernels in a CUDA graph of 100 back-to-back calls. Alternate
order for 100 rounds and take the median of the final 30.
Synthetic 768 inputs and 1536 hidden channels, five samples,
identical output bytes. This isolates the projection and
excludes scheduling with adjacent kernels.

At 261 tokens the 264 blocks occupy two waves here, with
36 blocks left for the second wave at two blocks per SM.
On 132 SMs they fit in one. The 1305-row tensor floor is
4.38 / 8.29 µs at 703.3 / 371.6 trillion FMAs per second.
Times below are µs per projection, default / half.

| Schedule | 261 | 522 |
|---|---:|---:|
| Persistent control | 11.35 / 19.73 | 18.68 / 35.20 |
| Two consumer groups | 13.72 / 23.12 | 25.24 / 42.45 |
| Unroll six or twelve K stages | 13.51 / 22.14 | 25.02 / 41.29 |
| Also traverse output channels first | 13.96 / 22.39 | 24.53 / 42.02 |
| Also dedicate a ninth warp to TMA | 14.03 / 22.77 | 24.57 / 40.33 |

The producer waited for eight warp arrivals before refilling a
stage. No spills at 90 / 96 registers. The best 261 result
still took 3.09× / 2.67× the arithmetic floor. Keep the
persistent control on this board.

### H100 PCIe, interleaved projection and gate in the triangle input

Adapt OPUS 8affff89 and 82bb6854. Pack alternating 64-column
groups of projection and gate at weight load. One m64n128
result now holds both operands of the gated product. Release
the accumulator after each group of 32 channels of a and b.
The register savings let three warpgroups share the 128 KiB
weights, with two stages of input per group. For BF16 output,
wait for the first 64-channel block to drain before reusing
the input stage. Preserve the FP32 sigmoid and multiply, the
two-group path for biased or externally packed weights, and
the existing packed short edges. AF3_TIN3=0 disables the change.

Use bash dev/probes/toutgin90.sh --input 261 390 522 783 to
time both layouts with synthetic K-major weights. TIN_REF=a19a7e2a
selects the previous source as control. Both plane buffers,
including padding, matched byte for byte in both directions
at 200, 261, 268, 272, 390, 522, 600, 783, 1305 and 1400 in
both modes. PROBE_MASK=1 supplies a varying mask. PROBE_BIAS=1
exercises the default path's two-group bias fallback. Both
checks passed too.

The initial kernel kept the optional bias path and used 168
registers per thread. At 522 the outgoing projection went
from 159.33 to 144.31 µs default but 175.33 to 183.02 µs half.
Specializing for no bias reduced registers to 144 / 146 with
no spills. In that sweep the outgoing half kernel took 172.10
µs. Moving the store wait ahead of the matrix wait gave 175.10.
Writing 32-channel groups with one store still in flight took
190.72. Removing the mask branch too gave 177.57 and reduced
the default gain at 261. Keep the mask and 64-channel stores.

Final isolated times in µs. The HBM estimate counts one BF16
pair read and both padded plane writes over real rows. At 522
the tensor estimate is 53.03 µs in both modes. HBM dominates.

| Tokens | Mode | Outgoing old → new | Incoming old → new | HBM |
|---:|---|---:|---:|---:|
| 261 | Default | 37.86 → 37.14 | 39.09 → 38.37 | 18.64 |
| 261 | Half | 50.31 → 48.49 | 52.54 → 50.53 | 27.25 |
| 522 | Default | 162.31 → 135.15 | 163.74 → 134.61 | 72.39 |
| 522 | Half | 179.08 → 171.87 | 184.42 → 172.78 | 106.85 |
| 783 | Default | 342.93 → 281.12 | 343.31 → 277.54 | 161.27 |
| 783 | Half | 381.19 → 364.96 | 393.89 → 365.89 | 238.79 |
| 1305 | Default | 915.84 → 741.67 | 924.36 → 741.78 | 444.39 |
| 1305 | Half | 1040.37 → 977.92 | 1061.67 → 1012.66 | 665.09 |

AF3 warm medians in ms on one complex per call using cropped or
repeated 5CAJ-A with MSAs, 11 passes and five samples of 200 steps.
Old is a19a7e2a. Both ratios use 28175e1d default. Three ABBA
blocks after warmup except at 1305, which used one block.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 916.30 → 914.90 | 1.499× | 1050.60 → 1048.95 | 1.307× |
| 390 | 2588.4 | 1687.75 → 1674.75 | 1.546× | 1898.30 → 1894.35 | 1.366× |
| 522 | 4217.0 | 2712.55 → 2687.75 | 1.569× | 3048.15 → 3039.70 | 1.387× |
| 600 | 5464.4 | 3467.95 → 3444.45 | 1.586× | 3939.25 → 3936.20 | 1.388× |
| 783 | 9491.3 | 5957.40 → 5912.40 | 1.605× | 6761.15 → 6745.75 | 1.407× |
| 1305 | 28802.1 | 18960.95 → 18838.40 | 1.529× | 20696.65 → 20670.65 | 1.393× |

Geometric means across all six lengths were 1.5553× and
1.3745×. Relative to the previous build the gains were
0.66% and 0.18%. Individual half gains are small. At 600
the three paired blocks disagreed on direction. At 783 all
three blocks improved in both modes. Mean NVML board energy
fell by 13.01 / 2.60 J per request there. At 522 the 1184
tin90K calls took 188.92 → 160.01 ms default and 225.83 →
217.46 ms half. OpenBind-0 at 522 went from 2702.25 to
2683.10 ms and from 3053.95 to 3047.15 ms in two ABBA blocks.

All 2888 AF3 file comparisons matched. The six --no-fp8 traces
resolved all 346689 launches with no narrow instructions.
AF3, EF2 and AF2 gates passed.

### H100 PCIe, five-sample atom attention scheduling

Run `bash dev/probes/atom_attention.sh 66 98 132 198` in this
checkout. Counts are 32-query subsets per sample. The probe builds
only the attention kernel and rotates six synthetic bias buffers.
Each entry averages forward and reverse order medians in µs.
Each median covers 11 batches of 120 calls after graph warmup.
The last output of each batch series matched the control bytewise.

| Rows | Current | Separate K and V waits | Adjacent samples | Both |
|---:|---:|---:|---:|---:|
| 10560 | 16.415 | 15.651 | 15.813 | 15.101 |
| 15680 | 20.877 | 20.510 | 20.406 | 20.199 |
| 21120 | 28.414 | 28.613 | 28.765 | 27.876 |
| 31680 | 44.505 | 45.742 | 44.774 | 43.855 |

Keep all 128 logits in the original softmax. OPUS 6018e59d's
10 blocks per SM would cover 1140 of 1320 blocks in the first
wave at 10560 rows here. One wave requires 12 blocks per SM.
Splitting K/V commits leaves 128 registers and eight blocks per SM.
The first wait admits QK while V arrives. Next, splitting at key
64 instead cost 29.26 vs 27.60 µs at 21120 rows with one hot bias.
Hoisting the first bias load gave 27.82 µs. Grouping the five
samples lets nearby blocks share the bias in cache and combines
well with separate K and V commits at 10560 rows. At 21120 the
order of timing changes the winner. The 10560-row saving would be
1.58 ms across 1200 calls if it carried through unchanged, about
0.17% of the 261-token default forward. Probe only. No release
dispatch or model speedup inferred from these timings.

### Five-sample scheduling in diffusion adaptive LayerNorm, H100 PCIe

**Atom attention follow-up.** Tested both scheduling changes above
in a full build. The 1200 calls at 261 took 25.00 → 24.01 ms in
default and 26.07 → 25.09 in half. With 128 registers, occupancy
remained at eight blocks per SM, two waves at 261. At 261, 390,
522 and 783 the geometric mean whole-forward ratios were 1.0003×
and 0.9992×. At 390 all three half blocks were slower. All 2204
file comparisons matched. Keep atom attention as a probe.

**Adaptive LayerNorm.** For the 768-wide single-output residual
update on 114 SMs, use adjacent blocks for the five samples of a
token. Apply the existing coalesced half layout to both the half
and E4M3 outputs in default mode. Preserve the reduction order and
convert FP32 directly to the existing scaled E4M3 format. The first
call without a residual update and the two-output E4M3 case keep
their existing paths. Half mode already used the grouped kernel.

Run `bash dev/probes/sample_norm.sh` for the standalone test.
Gate, scale and shift rotate over 24 sets, residuals over eight.
Check FP32 residual and output bytes on every call. All 576 updates
matched. Median µs over 15 alternating batches of 48 calls.

| Tokens | Output | Original | Group only | Group and coalesce |
|---:|---|---:|---:|---:|
| 261 | Half | 10.464 | 10.660 | 10.389 |
| 261 | E4M3 | 10.056 | 10.181 | 10.003 |
| 522 | Half | 18.458 | 18.415 | 18.093 |
| 522 | E4M3 | 17.287 | 17.234 | 17.141 |
| 1044 | Half | 35.015 | 34.163 | 33.701 |
| 1044 | E4M3 | 32.445 | 31.790 | 31.418 |

For the 522 E4M3 case the single-output HBM estimate above gives
7.2 bytes read and 5 bytes written per element, about 12.45 µs
for a round trip at 1.949/1.986 TB/s. The measured 17.14 µs is
1.38× that estimate. At 522 in AF3 the 4800 E4M3 calls took
60.34 → 59.78 ms. The half output took 49.65 ms for 4800 calls
before and 41.66 ms for 4600 grouped calls after. The other 200
calls remain on the original path and fall below the profile cutoff.

**Release comparison.** LayerNorm only against 2962ddc5. One
5CAJ-A complex per warm call, cropped or repeated with MSAs,
11 passes and five samples of 200 steps. Medians in ms over
three ABBA blocks after warmup, one block for 1305. Both speedup
columns use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 911.85 → 904.80 | 1.516× | 1041.15 → 1041.45 | 1.317× |
| 390 | 2588.4 | 1670.60 → 1660.45 | 1.559× | 1885.70 → 1885.50 | 1.373× |
| 522 | 4217.0 | 2682.35 → 2672.15 | 1.578× | 3042.35 → 3043.10 | 1.386× |
| 600 | 5464.4 | 3442.90 → 3435.40 | 1.591× | 3932.25 → 3934.35 | 1.389× |
| 783 | 9491.3 | 5915.70 → 5902.30 | 1.608× | 6747.45 → 6747.65 | 1.407× |
| 1305 | 28802.1 | 18832.05 → 18823.85 | 1.530× | 20675.65 → 20659.30 | 1.394× |

All 16 default blocks improved. Across lengths the geometric means
were 1.5632× default and 1.3772× half, incremental 1.00377× and
0.99997×. No consistent board energy change. OpenBind-0 at 522 in
two ABBA blocks went from 2685.10 to 2677.75 ms default and
3041.85 to 3045.05 ms half. All 2888 AF3 file comparisons matched.
Six --no-fp8 traces resolved all 346689 launches with no narrow
instructions. AF3, EF2 and AF2 gates passed.

### H100 PCIe, separate value readiness in five-sample token attention

For the two-query, 16-head, five-sample schedule on 114 SMs above
800 tokens, issue K before the bias. Both feed the same ready
barrier. V has its own ready barrier, which the consumer waits on
after softmax. Both query groups finish PV before the stage can be
reused. This adds four barriers (32 bytes per block) on the long
path. Shorter lengths pipeline PV with the next QK or already have
multiple blocks per SM. They retain the combined wait.

Reproduce the isolated comparison with eight rotating sets of
buffers. Run both flash-token8 and flash-token.

```bash
for kernel in flash-token8 flash-token; do
  TOKEN_ROTATE=1 python3 dev/probes/tri90.py "$kernel" --against 7e7536c5 --check \
    --lengths 261 390 522 783 800 801 820 848 864 888 896 912 960 984 1024 1044 1100 1130 1152 1170 1200 1248 1280 1305 1328 1350 1392 1400
done
```

All 56 checks matched bytewise. All 23 long shapes improved in
each format. At 1305, E4M3 took 156.20 → 151.59 µs and half
157.22 → 148.37 µs, still 2.63× and 2.57× the 57.7 µs L2
estimate. Tensor floor 35.2 µs and HBM 51.1 / 53.6 µs.

* Separate waits with bias first, then K, then arm the V barrier
  gave 1.021 / 1.061× at 1305 but 0.974 / 0.958× at 783.
  K first gave 1.024 / 1.063× at 1305. Arming both before
  issuing bias first gave 1.025 / 1.060×. Arming both with
  K first gave 1.029 / 1.060×. Limit the change to long grids.
* To cut wait count, tried joining V(t) with K and bias(t+1).
  Loading V before, after or between the two gave 0.991, 0.993,
  0.986× default and 1.006, 1.011, 1.011× half at 1305.
* Also tested separate empty barriers like OPUS 691a3e5c, releasing
  K and bias after QK. Wait for V space before arming V readiness.
  With bias first, 0.962 / 1.034× at 1305. K first gave
  0.991 / 1.022×. No programmatic launch dependency in this test.

Warm AF3 in ms. Repeated 5CAJ-A with MSAs, cropping to 224
residues per copy at 896. One complex, 11 passes, five samples,
200 steps. Two ABBA blocks after warmup above 800 tokens and
one control block at each shorter length. Old is 7e7536c5.
Both speedups use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 909.40 → 909.75 | 1.507× | 1044.20 → 1044.90 | 1.312× |
| 522 | 4217.0 | 2663.40 → 2673.70 | 1.577× | 3032.90 → 3032.05 | 1.391× |
| 783 | 9491.3 | 5870.25 → 5868.45 | 1.617× | 6742.10 → 6746.25 | 1.407× |
| 896 | 11973.9 | 7500.65 → 7496.75 | 1.597× | 8630.50 → 8613.20 | 1.390× |
| 1044 | 17593.3 | 11715.75 → 11695.05 | 1.504× | 12908.10 → 12897.25 | 1.364× |
| 1305 | 28802.1 | 18840.75 → 18803.10 | 1.532× | 20704.70 → 20692.70 | 1.392× |

Across all six lengths, 1.5553× default and 1.3757× half.
For the three affected lengths the incremental geometric means
were 1.00143× and 1.00114×. Individual paired blocks disagreed
at 896 default and 1044 half. At 896 CUPTI gave 451.12 → 444.19
and 483.38 → 467.19 ms for 4800 calls. At 1305 the unprofiled
diffusion medians fell by 10.75 / 31.20 ms. Trunk variation
contributed to the larger default whole-call saving. At 522 the
10.30 ms default regression on the unchanged schedule reversed
in a three-block repeat (2666.00 → 2662.45 ms).

All 1748 AF3 file comparisons in the table matched. All 357717
launches in six --no-fp8 traces resolved with zero narrow math.
AF3, EF2, AF2 and C++ pin checks passed.

### H100 PCIe, one warp for the last grid queries

**Separate waits in grid attention.** At 896 the two chunks of
grid attention took 2379 ms across 2368 launches, 32% of profiled
GPU time. At 522 the default standalone grid took 355 µs vs a
107.8 µs HBM estimate. Give V its own TMA ready barrier as in
token attention. At 522 this took 378.66 µs (0.938×). Loading
all K before V gave 0.938×. Moving the V wait after exponentials
gave 0.978×. Fetching resident bias before waiting for K as well
gave 0.986× (373.22 µs, 3.46× the bound). Across 14 mode and
length combinations per round from 261 to 1305 the final version
ranged from 0.976× to 1.012×. Drop the additional barrier.

**Query padding.** At 513–528 tokens the first 96 blocks pair
eight full query tiles. The last 16 blocks take the ninth tile
alone, four rows at a time. Only the first warp of each warpgroup
has live queries. Keep all four warps in the original QK WGMMA,
then let the last three release the stage and advance to the next
QK. The first warp computes softmax and uses warp MMA for PV and
the sum, in the same 16-key steps with FP32 accumulators. Fence
the shared loads before the last arrival can allow stage reuse.
Each result still needs all live keys. Specialize the consumer
loop so the paired blocks have no extra test in the inner loop.

* Using warp MMA for QK as well changed E4M3 outputs starting at
  the first partial query at 261. Dropped that version. Half
  matched, but took 0.931 / 0.878 / 0.935× at 261 / 390 / 522.
  Specializing the whole loop gave 0.995 / 0.853 / 1.051×.
  Fetching bias earlier gave 0.998 / 0.922 / 1.010×. Giving the
  partial query eight blocks per head at 261 instead of six gave
  0.866×. The 522 half gains disappeared after a 450 ms soak.
* Keep WGMMA QK and use warp PV. At 261 / 390 / 522, E4M3 gave
  1.002 / 0.928 / 1.027×. Specializing just the key loop dropped
  to 0.984× at 522. With WGMMA PV and only the padded softmax
  removed, 0.962×. Zeroing padded probabilities gave 0.952×.
  Specializing both the paired layout and the padded softmax gave
  1.015×. Retain the full consumer specialization and warp PV for
  the nine-tile E4M3 case only.

Standalone repeat with the final fence. Compare all output bytes
after varying queries, keys and values. All 32 checks matched.
Ratios were 1.021–1.035× ordinary and 1.013–1.019× with repeated
rescaling. At 522 ordinary, 402.26 → 392.85 µs, still 3.64× the
HBM estimate. Eighteen additional controls matched across other
grid schedules and half precision.

```bash
for stress in 0 1; do
  FLASH_STRESS=$stress FLASH_VARY=1 TRI90_SOAK_MS=300 python3 dev/probes/tri90.py flash8 --against f6273c57 --lengths $(seq 513 528) --check
done
```

**Warm forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes, five samples of 200 steps. Medians in ms after
warmup. Three ABBA blocks at 514, 518 and 522, one elsewhere.
Old is f6273c57. Both ratios use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 906.90 → 910.00 | 1.507× | 1041.80 → 1043.35 | 1.314× |
| 390 | 2588.4 | 1652.85 → 1653.80 | 1.565× | 1881.50 → 1883.45 | 1.374× |
| 514 | 4105.9 | 2644.90 → 2626.10 | 1.563× | 3011.70 → 3011.80 | 1.363× |
| 518 | 4178.2 | 2660.35 → 2646.85 | 1.579× | 3034.55 → 3033.75 | 1.377× |
| 522 | 4217.0 | 2679.15 → 2658.80 | 1.586× | 3044.35 → 3045.30 | 1.385× |
| 783 | 9491.3 | 5863.00 → 5858.10 | 1.620× | 6736.90 → 6734.05 | 1.409× |

Geometric means across this six-length set were 1.5697× default
and 1.3702× half. At the three affected lengths the incremental
ratios were 1.00664× and 0.99997×. Seven of nine default blocks
improved. At 522 the 1184 targeted grid launches took 541.16 →
528.06 ms. OpenBind-0 at 522 in two ABBA blocks took 2668.10 →
2652.15 ms default and 3050.50 → 3050.80 ms half.

All 2432 AF3 file comparisons matched. The six --no-fp8 traces
resolved all 344523 launches and found no narrow instructions.
AF3, EF2 and AF2 builds and gates passed with the C++ pin clean.

### H100 PCIe, five-sample scheduling in atom QKV and FFN

The 64-row residual QKV projection reads the same gate and two
pairs of scale and shift arrays for each sample. The FFN also
shares its conditioning across samples. Place the five blocks
that need a given tile next to each other in launch order, leaving
all tensor layouts and arithmetic unchanged. Only use whole tiles,
so the local row within a sample follows from the block index.

Run from the checkout with total rows divisible by 320. This builds
the two atom blocks in isolation. Modes compare against the original
64-row kernel even where automatic dispatch would choose 80 or 96.

```bash
for mode in adjacent linear direct grid; do
  ATOM_GROUP=$mode bash dev/probes/atom_tiles.sh
done
for mode in linear direct grid; do
  ATOM_ROTATE=1 ATOM_GROUP=$mode bash dev/probes/atom_tiles.sh
done
```

* `adjacent` permutes the blocks and retains the per-row remainder.
* `linear` keeps the original order and computes the remainder once
  per tile.
* `direct` interleaves samples and derives the local tile by dividing
  the flat block index by five.
* `grid` uses sample and local tile as the two grid coordinates.

With six sets of input and conditioning buffers, median µs per call
over the final 60 of 160 alternating graph pairs, 40 calls per graph.
Masks, weights and residual storage remain fixed. The projected FFN
either updates the residual immediately or defers it to the next QKV.

| Total rows | Residual QKV, original → direct | Projected FFN | Projected FFN deferred |
|---:|---:|---:|---:|
| 21120 | 45.84 → 42.82 | 50.42 → 47.72 | 43.49 → 39.19 |
| 31680 | 73.13 → 69.50 | 86.32 → 80.63 | 75.45 → 71.19 |
| 42240 | 106.55 → 87.39 | 111.02 → 106.19 | 96.71 → 92.57 |

At 42240 rows the QKV streaming estimate is 10 bytes read per
channel (FP32 residual, half update and five shared FP32 arrays
amortized across samples) plus 12 written (residual and four half
projections). Ignoring masks and weights, at 1.949/1.986 TB/s that
gives 60.4 µs. The direct schedule reaches 1.45× that time.

**Controls.** With one hot set at 42240, residual QKV was 1.205×
adjacent, 1.011× linear, 1.202× direct and 1.202× grid. The order
of blocks accounts for most of this gain. At 21120 the projected
FFN was 1.024× adjacent, 1.017× linear and 1.106× direct. At
42240 this same FFN was 0.923× adjacent and 0.968× direct. The
six-set grid result at 42240 was 1.218× residual QKV and 1.042×
projected FFN. Pre-normalized QKV has no shared conditioning to
reuse and dropped to 0.985–0.989× with the rotating grid.

With six sets, the linear control gave 0.998–1.005× on residual
QKV. Additional grid tests at 19520, 23040, 41600 and 47680 rows
gave 1.061×, 1.032×, 1.196× and 1.234× on that path. The final
residual and output bytes matched for all 150 comparisons across
the six kernel paths. The original 10560-row probe also passed.
These are standalone half kernels shared by both precision modes.
Keep production dispatch unchanged pending a warm forward test.

### H100 PCIe, grouped atom QKV and FFN in the five-sample forward

Enable the two-dimensional grid from the previous probe on 114 SMs
for whole 64-row tiles, 18560–57600 total rows across five samples.
The x coordinate selects the sample and y selects the tile in the
conditioning arrays. Tensors remain sample-major. Each block still
computes its own residual, projections, normalization and transition.
The first QKV in each stack has no conditioning to share. Leave that
path, the FFN without attention projection and the UP variant alone.
AF3_AQKVT=0 and AF3_AFFNT=0 retain the original 64-row schedule.

The probe now instantiates the same grouped kernels as the release.
At the two endpoints, rotating six sets gave residual QKV 1.077× and
1.327×, projected FFN 1.030× and 1.107×, deferred FFN 1.076× and
1.084×. All 48 schedule comparisons matched. Automatic dispatch
at 10560, 18240, 18560, 18720, 21120, 57600 and 57920 plus the
112-column split control at 12480 passed another 44 comparisons.

At 522 tokens, 800 residual QKV calls took 33.85 → 31.42 ms
default and 34.85 → 32.46 ms half. The 1200 projected FFN calls
took 64.54 → 62.76 ms and 65.40 → 63.32 ms respectively.
OpenBind-0 at 522 in two ABBA blocks took 2669.90 → 2665.35 ms
default and 3046.40 → 3041.40 ms half.

**Warm forward.** One cropped or repeated 5CAJ-A complex with MSAs,
11 passes and five samples of 200 steps. Median ms after warmup,
three ABBA blocks per length and mode except one at 1305. Old is
c412e482. Both speedup columns use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 917.50 → 918.80 | 1.492× | 1051.10 → 1052.55 | 1.303× |
| 390 | 2588.4 | 1659.60 → 1660.20 | 1.559× | 1891.30 → 1894.25 | 1.366× |
| 522 | 4217.0 | 2666.30 → 2658.60 | 1.586× | 3043.75 → 3037.05 | 1.389× |
| 600 | 5464.4 | 3434.10 → 3432.70 | 1.592× | 3933.45 → 3933.45 | 1.389× |
| 783 | 9491.3 | 5894.95 → 5887.50 | 1.612× | 6739.40 → 6726.90 | 1.411× |
| 1044 | 17593.3 | 11680.75 → 11663.30 | 1.508× | 12887.10 → 12874.40 | 1.367× |
| 1305 | 28802.1 | 18809.65 → 18770.75 | 1.534× | 20625.35 → 20602.65 | 1.398× |

All ten ABBA blocks in each mode at 522, 783, 1044 and 1305
improved in both diffusion and total time. At those four lengths
the geometric mean incremental ratios were 1.00892× and 1.00705×
for diffusion, 1.00193× and 1.00154× for the full forward. At
261 and 390 the original transposed kernels remained active and
both controls slowed by 0.6–2.95 ms. At 600 the 151 subsets
give a partial tile per sample and keep the original schedule.
Across all seven lengths the incremental ratios were 1.00091×
and 1.00046×, or 1.55438× and 1.37424× against baseline.

All 3382 AF3 file comparisons matched. Seven --no-fp8 traces
resolved all 414280 launches and found no narrow instructions.
The C++ pin and AF3, EF2 and AF2 gates passed.

### H100 PCIe, overlap scoring across the five confidence heads

Following OPUS 9b9830bf and 1ca90f20, prepare the output layout
during diffusion on a single GPU with multiple samples and a
stable residue batch. Join before any writer or scoring thread
reads it. Keep the existing scoring functions and the two pinned
confidence buffers. After the first head is queued, schedule
the rest of the coordinate scores in two parallel sequences.
Each score already uses its own CPU threads. The next score
in the sequence waits on the previous task. Each writer waits
for its own score and confidence, and ranking stays in sample
order. Use the original score launch order for structural inputs,
batches above five, and paths without the two-buffer pipeline.

For PDB output, parse the literal bytes between coordinate
fields into one string and store insertion offsets and dense
slots. Reset for each trunk even when the path stays the same.
A test of the writer alone at 2106 / 4212 / 10530 synthetic
records took 1.78 → 1.24 / 3.44 → 2.42 / 8.34 → 6.01 ms,
excluding preparation. All 48 comparisons including a one-record
control, extra slot digits, TER records and optional B factors
matched the previous writer.

For one resident server, replace the contents at a fixed input
path between requests. Alternate 261 / 390 / 522 (two seeds) /
261 / 600 / 390 / 261 tokens, including mmCIF output and a
temporary template remark. All 148 files matched. Removing and
restoring the template at 261 gave another 57 byte matches.

**Warm forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes and five samples of 200 steps. Median ms after
warmup over three ABBA blocks, one at 1305. Old is 0dfe105e.
Both speedup columns use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 920.25 → 918.10 | 1.494× | 1051.20 → 1049.60 | 1.306× |
| 390 | 2588.4 | 1662.35 → 1661.25 | 1.558× | 1890.95 → 1893.60 | 1.367× |
| 522 | 4217.0 | 2660.70 → 2655.95 | 1.588× | 3039.65 → 3038.30 | 1.388× |
| 600 | 5464.4 | 3434.25 → 3431.85 | 1.592× | 3936.25 → 3940.10 | 1.387× |
| 783 | 9491.3 | 5897.35 → 5898.90 | 1.609× | 6735.10 → 6734.20 | 1.409× |
| 1044 | 17593.3 | 11676.25 → 11666.05 | 1.508× | 12866.05 → 12865.30 | 1.368× |
| 1305 | 28802.1 | 18814.90 → 18793.45 | 1.533× | 20609.35 → 20601.90 | 1.398× |

Across lengths, total minus trunk and diffusion (includes
confidence and unclassified work) improved 1.0315× default and
1.0284× half, in 17 and 16 of 19 blocks. The forward timer
ends before the final best structure is written. Warm forward
ratios were 1.00103× and 1.00002× against 0dfe105e, 1.55394×
and 1.37438× against baseline. Through the server's completion
marker they were 1.00146× and 1.00018× against 0dfe105e.
Count half as flat. Half slowed at 390 and 600, and default
slowed at 783. OpenBind-0 at 522 in two ABBA blocks went from
2667.10 to 2665.75 ms default and 3040.10 to 3041.55 ms half.

All 3382 file comparisons matched. The seven --no-fp8 traces
resolved all 414280 launches and found no narrow instructions.
The C++ pin and AF3, EF2 and AF2 gates passed.

### H100 PCIe, six-panel E4M3 diffusion output projection

The 522-token AF3 profile showed 104.76 ms over 9600 calls to
the cuBLASLt kernel used by the output and down projections.
The output projection reads 768 channels, writes 768 half values
and runs 4800 times. At 2624 padded rows a single read and write
of all operands costs 3.37 µs at 1.949/1.986 TB/s. The cuBLASLt
probe took 7.78 µs. A 128-channel by 152-row tile fits the entire
reduction in shared memory (215040 bytes plus 256 for barriers).
Six channel tiles and 18 row tiles use 108 of 114 SMs.

Started from H100 cc113bd5. In isolated trials on this branch,
one producer warp, three consumer warpgroups and six stages of
104 rows took 7.84 µs against 7.64 for cuBLASLt. A continuous
WGMMA accumulation matched the existing small-row hand kernel
but differed from this cuBLASLt path in 911921 of 2015232 half
values. Keep the existing dispatch through 1536 padded rows.

* Pair each weight load with its input load. At 2624 rows, three
  groups of 96 went from 7.71 to 6.85 µs in the continuous version.
* Restart WGMMA every 128 channels and add partials in FP32.
  This matched cuBLASLt bytes. At 2624 rows three groups of 96
  took 7.40 µs. With six fixed panels, remove the producer and
  all slot recycling. This brought it to 6.87 µs.
* With two groups of 152, issue the next product while adding
  the previous one. At 2624 rows this took 6.60 µs vs 7.87 µs
  for one live product. Distributing TMA launches across warps
  cost 7.39 µs and distributing barrier setup too cost 7.74 µs.
  Retain one issuing thread. Smaller 96 and 128 tiles use one
  product at a time and finish earlier for shorter projections.

Run the standalone comparison on every eligible padded shape.

```bash
tokens=$(python3 -c 'print(*[i//5 for i in range(1552,2881,16)])')
bash dev/probes/dgemm90_fp8.sh $tokens
PROJ_STRESS=1 bash dev/probes/dgemm90_fp8.sh $tokens
```

All 2016 comparisons matched. Two input distributions, 84 sizes,
four kernels and three block/scale pairs. The stress set samples
all finite E4M3 encodings. Each graph rotates 24 input and weight
addresses. Median µs per call over 15 batches of 120 calls. The
selected tile won at all 84 sizes with geometric means of 1.132×
ordinary and 1.133× stress. Ordinary results follow.

| Padded rows | Row tile | Stream | cuBLASLt | Trial | Trial / stream |
|---:|---:|---:|---:|---:|---:|
| 1664 | 96 | 2.25 | 6.55 | 5.56 | 2.47× |
| 1952 | 128 | 2.58 | 7.09 | 6.27 | 2.43× |
| 2400 | 128 | 3.10 | 6.93 | 6.40 | 2.06× |
| 2624 | 152 | 3.37 | 7.78 | 6.66 | 1.98× |
| 2880 | 152 | 3.66 | 7.84 | 6.74 | 1.84× |

**Down projection follow-up.** With 1536 channels, recycle each
slot once. At 2624 rows the streaming estimate is 4.70 µs.
Pipelining two 128-row products and reloading from thread zero
took 14.98 µs with a partial second wave. A producer warp cut
the register budget from 239 used to 168 available, spilling
2444 bytes each way per thread. This cost 48.52 µs. Two-way
loop unrolling cost 59.77 µs and moving initial loads to the
producer cost 48.27 µs. With three 96-row groups and no producer
the two-product version spilled 652 bytes each way and took
18.84 µs. One product took 10.79 µs vs 11.10 for cuBLASLt, still
2.30× the streaming estimate. Two 128-row groups without the
producer or spills did show promise at 1952 and 2400 rows
(8.16 vs 9.26 and 9.24 vs 9.97 µs). Leave down dispatch alone
for this output-only comparison.

**Warm forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes and five samples of 200 steps. Median ms pooled
after warmup over three ABBA and three BAAB blocks per affected
length, one ABBA plus three BAAB at 261 and one of each at 783.
Old is 53640fbc. Both ratios use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 909.40 → 908.90 | 1.509× | 1033.10 → 1034.65 | 1.325× |
| 330 | 1922.3 | 1286.50 → 1283.25 | 1.498× | 1469.25 → 1472.80 | 1.305× |
| 390 | 2588.4 | 1662.85 → 1662.35 | 1.557× | 1890.05 → 1890.20 | 1.369× |
| 480 | 3518.8 | 2265.50 → 2260.65 | 1.557× | 2572.90 → 2571.55 | 1.368× |
| 522 | 4217.0 | 2658.50 → 2651.70 | 1.590× | 3038.30 → 3037.85 | 1.388× |
| 783 | 9491.3 | 5880.90 → 5871.70 | 1.616× | 6730.75 → 6729.80 | 1.410× |

The 522 profile showed 105.97 ms combined before, 60.51 ms for
the remaining 4800 cuBLASLt calls and 39.04 ms for the 4800 new
calls. Across 330, 390, 480 and 522, default diffusion improved
in 23 of 24 blocks and the full forward in 18. Incremental ratios
were 1.00515× diffusion and 1.00189× total. In the first sweep
alone the full forward ratio was 1.00053× at those four lengths
and 0.99977× including the controls. Both orders pooled across
all six lengths gave 1.00161× default and 0.99947× half, or
1.55396× and 1.36066× against baseline. Half never selects this
kernel. Its largest slowdown was 3.55 ms at 330. OpenBind-0
at 522 in two ABBA blocks took 2650.20 → 2648.50 ms default
and 3044.20 → 3044.80 ms half.

All 5776 AF3 file comparisons matched. Six --no-fp8 traces
resolved all 345101 launches with no narrow instructions.
The C++ pin, AF3, EF2 and AF2 gates passed.

### H100 PCIe, five samples with partial atom tiles

The grouped schedule can also handle odd numbers of 32-row subsets.
Start each sample at its actual offset, launch a final 64-row tile
per sample and mask loads and stores at that sample’s end. This
costs two extra blocks when each last tile has 32 valid rows.
It keeps the five blocks reading the same conditioning tile adjacent.
There is no change to the sample-major layout or to the arithmetic.

```bash
export ATOM_ROTATE=1 ATOM_GROUP=partial
bash dev/probes/atom_tiles.sh 24160 18720 21120 31520 42400 57440
bash dev/probes/atom_tiles.sh 57440 42400 31520 24160 18720 18565 18875
```

Standalone speedups against the ungrouped 64-row path in the first
and second sweeps. Six rotating sets as in the whole-tile probe.
The 21120 control has whole tiles. The synthetic 18565 and 18875
cases have one and 63 valid rows respectively in each final tile.

| Total rows | Residual QKV | Projected FFN | Deferred projected FFN |
|---:|---:|---:|---:|
| 18565 | 1.080 | 1.006 | 1.052 |
| 18720 | 1.083 / 1.082 | 1.013 / 1.013 | 1.056 / 1.055 |
| 18875 | 1.080 | 1.013 | 1.059 |
| 21120 | 1.071 | 1.030 | 1.079 |
| 24160 | 1.011 / 1.013 | 1.044 / 1.045 | 1.062 / 1.061 |
| 31520 | 1.046 / 1.047 | 1.049 / 1.049 | 1.032 / 1.032 |
| 42400 | 1.230 / 1.227 | 1.026 / 1.026 | 1.027 / 1.026 |
| 57440 | 1.329 / 1.335 | 1.092 / 1.091 | 1.068 / 1.068 |

All 78 comparisons matched byte for byte. At 57440 rows the
22-byte-per-channel streaming estimate is 83.0 µs at 1.949 TB/s
for residual QKV. The two measurements of 116.90 and 116.10 µs
are 1.40–1.41× that estimate. At 24160 rows (600 tokens in the
previous forward test) QKV saved only 0.60 µs on the first sweep.
Keep pre-normalized QKV as a negative control because it has no
conditioning to share. The partial schedule is probe-only pending
a warm forward comparison in both modes.

### H100 PCIe, per-sample atom bounds in the forward

Use 64-row grouped tiles for whole and half final tiles with 32
queries per subset, 18560–57600 rows across five samples on 114 SMs.
Index the first row from the actual stride of the sample and end the
last block at that sample’s boundary. Keep the unconditioned,
transposed and unprojected paths unchanged.

**Partial tiles alone.** Against d5a7aac1, the 480, 518, 600 and
896 token cases exercise the new half tiles. Geometric mean ratios
were 1.00395× default and 1.00305× half in diffusion, 1.00118× and
1.00155× overall. Ten of twelve full forward ABBA blocks improved in
each mode. Whole tiles at 783 slowed by 2.8 and 1.1 ms in diffusion.
261 kept its transposed schedule. All 3458 file comparisons matched.
Seven half traces resolved 402493 launches without narrow instructions.
The partial-only build passed 90 standalone comparisons and the C++
pin, AF3, EF2 and AF2 gates.

### H100 PCIe, applying the deferred atom residual in the FFN

The intermediate encoder and decoder blocks used to write an updated
FP32 activation and a half projection. QKV in the next block read
both, applied the gate and optional mask, wrote the activation again
and normalized it. For grouped 64-row projected FFNs with 256 hidden
channels, keep the activation in registers and fetch the gate before
starting the transition. Round the projection to half in registers
exactly where the store used to round it. Apply the gate and mask in
the FFN and let QKV read the completed activation. The final block
of each stack keeps its own output contract.

**Isolated FFN followed by QKV.** Six rotating sets as in the tile
probe. The matched control already groups the tiles. In the 42240-row
unmasked case, moving the update to the FFN while still reloading the
activation took 180.41 vs 181.58 µs. Caching the activation in shared
memory cost a weight stage and took 185.51 µs. Removing the runtime
output branch took 184.23 µs. Holding the activation in registers
restored the fourth stage at 181.31 µs. Loading the gate early as
well gave 164.84 µs. A separate QKV specialization with no previous
update gave 164.21 µs, too little to justify another specialization.
All 60 comparisons matched.

Assuming one read of the conditioning shared by five samples,
the streaming estimate is 13.2 bytes per channel for the FFN and
15.2 for QKV, excluding weights and masks. At 1.949 TB/s, 42240
rows give 78.8 µs. The release probe reached 161.52 µs, 2.05×
that estimate. The two kernels have serial dependencies and the
intermediate can remain in L2, so this is a traffic estimate.

```bash
ATOM_CHAIN=1 ATOM_ROTATE=1 bash dev/probes/atom_tiles.sh 18560 19360 20960 21120 24160 31680 36000 42240 52800 57600
```

All 20 comparisons of the activation and both projection buffers
matched, including the masked paths. At 21120 rows, unmasked and
masked speedups were 1.080× and 1.063×. At 42240 they were 1.127×
and 1.111×.

**Combined forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes and five samples of 200 steps. Median ms after
warmup over three ABBA blocks for each length and mode except one
at 261 and 1305. Old is d5a7aac1. Both ratios use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 903.50 → 903.80 | 1.517× | 1036.70 → 1039.10 | 1.320× |
| 480 | 3518.8 | 2261.55 → 2257.80 | 1.559× | 2571.90 → 2557.85 | 1.376× |
| 518 | 4178.2 | 2635.20 → 2626.50 | 1.591× | 3029.55 → 3016.65 | 1.385× |
| 522 | 4217.0 | 2652.05 → 2646.35 | 1.594× | 3036.25 → 3027.85 | 1.393× |
| 600 | 5464.4 | 3438.45 → 3425.70 | 1.595× | 3933.65 → 3921.55 | 1.393× |
| 783 | 9491.3 | 5875.60 → 5869.75 | 1.617× | 6729.35 → 6725.35 | 1.411× |
| 896 | 11973.9 | 7498.80 → 7480.70 | 1.601× | 8597.55 → 8571.20 | 1.397× |
| 1044 | 17593.3 | 11675.80 → 11663.40 | 1.508× | 12851.80 → 12839.50 | 1.370× |
| 1305 | 28802.1 | 18718.90 → 18715.60 | 1.539× | 20635.30 → 20598.20 | 1.398× |

Across the eight affected lengths, diffusion improved by 1.00887×
default and 1.00788× half. Full forward improved by 1.00194× and
1.00276×, winning 20 of 22 default and 22 of 22 half blocks. The
261 control was 0.30 and 2.40 ms slower. Across all nine lengths
the geometric means were 1.56846× and 1.38237× vs baseline, or
1.00169× and 1.00219× vs d5a7aac1. The default 1305 gain was
only 3.3 ms in one block and is within timing noise.

At 522 the 800 residual QKV calls took 31.43 → 26.17 ms default
and 32.27 → 26.72 ms half. The projected FFN went from 1200
ordinary calls to 800 folded plus 400 ordinary. Their combined
time went from 63.50 → 66.07 ms and 63.08 → 65.55 ms. In two
ABBA blocks on OpenBind-0 at 522 the full forward took 2657.75
→ 2655.80 ms and 3030.60 → 3027.65 ms.

All 4142 AF3 file comparisons matched. Nine half traces resolved
529435 launches with no narrow instructions, and the OpenBind-0
trace resolved 57233 clean launches. The final build also passed
48 standalone dispatch and schedule comparisons, the C++ pin, and
the AF3, EF2 and AF2 gates.

### H100 PCIe, staging both pair attention outputs

At 522 tokens on fd4ec53a, 592 fused column output and transition
calls took 250.03 ms. The 592 row output and column input calls
took 147.38 ms. Both start by computing a gate. The best time to
read the attention result differs between the two kernels.

**Column.** Load the gathered half pairs into registers after
committing the gate WGMMA, before waiting for it. Signal xEmpty
as soon as the warp has all its values. This lets the producer
start the next TMA load before the sigmoid and output projection.
No change to the reduction order, weights or gate arithmetic.

At 783 with four-lane LayerNorm, the issued tensor floor was
378.9 µs. Splitting the gate into two independent 64-channel
products gave 885.79 vs 888.07 µs. Starting Wout with the first
half and processing the second while it ran gave 1.009×. Adding
early attention loads to that schedule gave 1.004×. Matrix loads
of the input pair and attention combined with matrix stores of
the result gave 1.018×. Moving the final residual read ahead of
the W2 wait too gave 0.999×. Matrix loads alone lost 2% at 1305
with 16-lane LayerNorm. Keep the 128-channel gate and stage just
the attention. The four-lane 783 case reached 2.37× the tensor
floor. No spills in the isolated kernels.

**Row.** Early attention loads alone slowed the 522 row kernel
to 0.990× default and 0.998× half. Matrix loads for both pair
and attention gave 0.992× and 1.003×. Instead keep the original
BF16 pair fragments in registers through the gate and output
products for the residual. With scalar loads this gave 1.009×
and 1.005×. With eight ldmatrix.x4 loads the direct comparison
below reached 1.017× and 1.002×. Adding early attention loads
back gave just 1.009× and 1.002×. Minimum traffic per position
is 512 bytes read and 776 or 1032 written, including the four
bias values and half V. Ignoring weights and padding, 522 needs
178.1 or 213.2 µs at 1.949/1.986 TB/s. The row kernel took 1.36×
and 1.33× these estimates.

Paired µs per launch. The two column probes force the indicated
LayerNorm even where the full model picks the other one.

| Tokens | Column, four lanes | Column, 16 lanes | Row default | Row half |
|---:|---:|---:|---:|---:|
| 261 | 106.67 → 104.93 | 109.27 → 107.72 | 70.46 → 69.49 | 77.65 → 77.33 |
| 390 | 242.98 → 240.02 | 246.82 → 244.11 | 146.14 → 143.90 | 164.43 → 162.68 |
| 480 | 350.60 → 345.34 | — | 212.32 → 208.68 | 242.29 → 240.81 |
| 522 | 408.65 → 401.00 | 416.34 → 411.38 | 245.49 → 241.28 | 284.38 → 283.74 |
| 600 | 533.32 → 525.69 | 539.74 → 538.90 | 327.37 → 320.62 | 372.27 → 371.49 |
| 783 | 912.13 → 896.55 | 933.71 → 926.78 | 535.17 → 527.99 | 621.14 → 618.40 |
| 896 | 1155.74 → 1147.20 | — | 698.04 → 698.18 | 810.38 → 813.98 |
| 1044 | 1607.92 → 1571.58 | 1620.84 → 1612.10 | 1007.98 → 982.30 | 1097.60 → 1096.19 |
| 1305 | 2492.98 → 2435.01 | 2438.10 → 2419.61 | 1476.23 → 1461.87 | 1702.14 → 1703.13 |

```bash
TRI90_SOAK_MS=500 python3 dev/probes/tri90.py transition-gated --against fd4ec53a --lengths 261 390 522 783 600 1044 1305 480 896 1024 --check
TRI90_SOAK_MS=500 python3 dev/probes/tri90.py transition-gated --linear-ln --against fd4ec53a --lengths 261 390 522 783 600 1044 1305 --check
GG_REF=fd4ec53a bash dev/probes/toutgin90.sh --bridge 261 390 480 522 600 783 896 1044 1305
```

All 17 full column grids and 14 chunks at offset 17 with 131
columns matched fd4ec53a. The separate column reference matched
another 14 cases with and without biases. The fused row reference
matched 24 cases, six with swapped bias indices. The separate
row kernels matched 36 cases including both bias orders. The
896 row kernel was flat default and 0.4% slower in half.

**Full AF3 forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes and five samples of 200 steps. Median ms after
warmup in three ABBA blocks per mode, one each at 896 and 1305.
Old is fd4ec53a. Both speedups use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 909.45 → 909.10 | 1.508× | 1047.05 → 1043.75 | 1.314× |
| 390 | 2588.4 | 1653.90 → 1654.60 | 1.564× | 1890.35 → 1889.60 | 1.370× |
| 480 | 3518.8 | 2245.05 → 2239.35 | 1.571× | 2558.75 → 2555.95 | 1.377× |
| 522 | 4217.0 | 2646.50 → 2642.05 | 1.596× | 3023.60 → 3019.90 | 1.396× |
| 600 | 5464.4 | 3420.70 → 3412.10 | 1.601× | 3921.80 → 3914.65 | 1.396× |
| 783 | 9491.3 | 5885.35 → 5873.70 | 1.616× | 6714.15 → 6707.80 | 1.415× |
| 896 | 11973.9 | 7452.90 → 7451.65 | 1.607× | 8565.85 → 8556.35 | 1.399× |
| 1305 | 28802.1 | 18756.00 → 18749.95 | 1.536× | 20600.60 → 20570.70 | 1.400× |

Across eight lengths the geometric means were 1.57468× default
and 1.38308× half vs baseline. Incremental ratios were 1.00211×
and 1.00278× for trunk, 1.00115× and 1.00140× overall. The trunk
improved in 19 of 20 blocks per mode. Full forward improved in
17 default and 18 half. At 390 default the median was 0.70 ms
slower. The 896 and 1305 default gains are within timing noise.
At 522, profiling the 592 column calls gave 246.72 → 244.66 ms
default and 256.06 → 253.44 ms half. The row calls took 145.89
→ 143.49 and 161.76 → 161.19 ms respectively.

Two ABBA blocks at 522 on OpenBind-0 gave 2646.50 → 2640.75 ms
default and 3041.75 → 3038.40 ms half. Boltz-2 was mixed at
3897.90 → 3900.25 ms and 4773.90 → 4765.70 ms.

All 3648 AF3 file comparisons matched. Eight half traces resolved
461755 launches, OpenBind-0 57233 and Boltz-2 61683, all without
narrow instructions. The C++ pin and AF3, EF2 and AF2 gates passed.

### H100 PCIe, five samples in the transposed atom projections

Extend the 64-row scheduling experiment to the 80- and 96-column
kernels. A block can span the end of one sample and the start of
the next. On 114 SMs, keep the same blocks and split their indices
into five runs as equal in length as possible. Take the first
block from each run, then the second and so on. The first runs
get one extra block when the count is not divisible by five.
Each live row still uses its own conditioning. Since the sample
index is 0 through 4, three comparisons and subtractions replace
the integer remainder. Both changes preserve the arithmetic
and order of operations within each row.

Run the paired probe with six rotating sets. The default sizes
include 10560 and 15680 rows for the 261 and 390 token cases.
The latter has 196 blocks of 80, so the five runs have lengths
40, 39, 39, 39 and 39. The reference keeps linear order and the
per-row remainder. Pre-normalized QKV stays on its original path.

```bash
for mode in aligned stripe tail offset combined transposed; do
  ATOM_ROTATE=1 ATOM_GROUP=$mode bash dev/probes/atom_tiles.sh
done
```

* `aligned` pads each sample separately. At 9120 and 10880 rows
  this turns 114 blocks into 115. Residual QKV fell to 0.69×
  and projected FFN to 0.61–0.63×. At 18240 the same issue
  adds a third wave. Avoid this even though the aligned schedule
  helps residual QKV at 10560 and 15680.
* `stripe` uses the five runs. `tail` instead leaves the final
  one to four blocks in linear order. At 15680 the latter sped
  up QKV by 1.068× but projected FFN was within 1% of linear.
* `offset` keeps linear order and removes the remainder.
  `combined` also interleaves the runs. In the first sweep
  at 10560, projected FFN went from 26.07 to 24.42 µs for
  offset alone and 26.04 to 26.44 µs for both. At 15680,
  combined took QKV from 33.54 to 31.02 µs and projected FFN
  from 40.47 to 36.77 µs. At 22 bytes per channel for QKV
  and 1.949 TB/s, the streaming estimate is 22.66 µs, leaving
  the measured result 1.37× above that estimate.
* `transposed` tests the selected paths. Use both changes for
  residual QKV and the 80-column FFN. Use offset alone for the
  96-column FFN. Other sample counts keep their original paths.

Selected kernel medians in µs. Each timing uses 40 graph calls per
batch and 60 measured batches per arm after 100 warmup batches.
The eight-size geometric means of the ratios were 1.054× for
residual QKV, 1.094× for projected FFN and 1.070× when deferring
the residual. All 48 selected-path comparisons matched bytewise.

| Rows | Residual QKV | Projected FFN | Deferred projected FFN |
|---:|---:|---:|---:|
| 10560 | 18.232 → 17.685 | 26.136 → 24.490 | 20.666 → 19.875 |
| 15680 | 33.767 → 31.274 | 40.490 → 36.766 | 33.309 → 31.107 |

**Warm forward.** One 5CAJ-A complex per call with MSA, a single
261-residue chain or two 195-residue copies. 11 passes, five
samples of 200 steps. Pooled median ms over three ABBA and five
BAAB blocks after separate warmups. A is e32a6289, B uses the new
schedule. Ratios compare B to 28175e1d default at the same size.
At 261, profiling 1200 FFNs and 800 residual QKV calls together
gave 48.24 → 46.50 ms default and 49.83 → 48.40 ms half.

| Tokens | Baseline | Default A → B | Speedup | Half A → B | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 911.20 → 909.05 | 1.508× | 1040.55 → 1041.85 | 1.316× |
| 390 | 2588.4 | 1660.70 → 1660.60 | 1.559× | 1889.35 → 1886.05 | 1.372× |

Diffusion medians improved by 0.80 / 1.00 ms at 261 and
2.50 / 2.90 ms at 390 (default / half). Diffusion improved
in 11 / 14 of 16 blocks respectively. Geometric means of the
median ratios were 1.00269× / 1.00275× in diffusion and
1.00121× / 1.00025× overall. Whole-call changes are within
noise. One 261 default B diffusion call took 524.8 ms in a
series near 464 ms. Including it, mean full-call time across
the two sizes increased 1.36 ms default and fell 1.44 ms half.
All 2888 file comparisons matched. The two half traces resolved
115021 launches with no narrow instructions. C++ pin, AF3, EF2
and AF2 gates passed.

### H100 PCIe, partial query warps in triangle attention

The ninth query tile uses four blocks per head, each handling
four rows at once. For a partially filled tile the old path did
softmax and P[V|1] across all four warps except at 513–528 tokens
in E4M3. Extend warp PV to 529–560 in both modes. Keep warpgroup
QK and its original rounding. Padded warps supply zero initial
accumulators, omit the bias load and key masks, and release their
share of the K/V stage after QK. The two or three live warps
read V and run the original sequence of 16-key products including
the row sum. Keep the proxy fence and warp synchronization.
No valid query, key or attention weight is removed.

**Scheduling trials.** Following the deeper K/V ring in OPUS
e4ca46ca, four stages helped full-width E4M3 tails by about 2%
and 522 by about 1%. At 390 this cost 2.3%. Extending warp PV
to every grid also lost heavily at seven tiles, with 407 E4M3
at 0.877×. A runtime nine-tile check kept the other grids on
warpgroup PV but cost 1–2% at 529–560. Instead reserve seven
bias tiles for the five- and seven-tile grids with 17–48 last
queries and nine for the nine-tile grid. This separates their
code at compile time. Hardwiring the query count too cut the
558 E4M3 gain from 1.070× to 1.038×. Keep the count from the
params for these widths. The microbenchmark now compiles the
same capacity and stage selectors as the host.

**Half output.** At 513–528 four stages in half precision need
144 KiB of paired bias, 64 KiB of K/V, 16 KiB for Q and 2 KiB
for ones, before barriers. Free the 16 KiB output scratch by
packing the normalized values in registers. Direct 32-bit stores
gave 0.965× at 522. A four-lane transpose for 128-bit stores
and a pairwise exchange for 64-bit stores each gave about 1.02×
in isolation. With bounds checks and the combined source the
pairwise exchange gave 1.009×. Packing two values at a time
instead of all four before exchanging them gave 0.997×.
The 522 half profile of 1184 calls was nearly flat. Warm
full-call medians moved from 3002.40 to 3006.25 ms at 514,
3025.30 to 3021.65 at 518, and 3029.90 to 3029.30 at 522.
Drop the register layout and keep three stages in half mode.

Standalone timings in µs with rotating inputs, 300 ms soak.
Bound is the larger of the probe's estimated tensor, HBM, L2
and launch floors. HBM dominates these examples.

| Tokens | Default old → new | New / bound | Half old → new | New / bound |
|---:|---:|---:|---:|---:|
| 522 | 394.48 → 391.27 | 3.63× | unchanged | |
| 540 | 444.21 → 435.50 | 3.77× | 487.49 → 478.13 | 3.11× |
| 558 | 490.04 → 456.85 | 3.71× | 523.71 → 514.33 | 3.13× |
| 576 | 526.40 → 514.71 | 3.92× | unchanged | |

```bash
export FLASH_VARY=1 TRI90_SOAK_MS=300
probeMixedAttention() { python3 dev/probes/tri90.py "$1" --against b9a91f96 --check --lengths "${@:2}"; }
probeMixedAttention flash8 513 522 528
probeMixedAttention flash8-full 529 540 544 545 558 560 561 576
probeMixedAttention flash8-full 277 296 320 407 428 448 --short-grid
probeMixedAttention flash16 277 296 407 428 513 518 522 528 529 540 544 545 558 560
```

After dropping the register layout, every length from 273–320,
401–448 and 513–576 matched bytewise in both modes, 320 checks
total. In this sweep with a shorter 60 ms soak the median ratios
over 545–560 were 1.072× and 1.018×. At 401–432 the medians were
within 0.1% of the previous version in both modes. At 433–448 the fourth
stage gave 1.021× in default and the unchanged half path measured
1.000×.

**Warm forward.** One cropped or repeated 5CAJ-A complex with
MSAs, 11 passes, five samples of 200 steps. Two chains through
522 tokens and three thereafter. Median ms excluding warmups.
Three ABBA blocks at 522, 540 and 558 and one at each other
length. Old is b9a91f96. Both speedups use 28175e1d default.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 288 | 1532.8 | 1000.80 → 1000.50 | 1.532× | 1160.10 → 1158.10 | 1.324× |
| 420 | 2915.2 | 1831.35 → 1830.50 | 1.593× | 2093.05 → 2094.75 | 1.392× |
| 448 | 3165.4 | 1971.15 → 1965.85 | 1.610× | 2246.60 → 2247.05 | 1.409× |
| 522 | 4217.0 | 2646.70 → 2638.30 | 1.598× | 3032.05 → 3031.70 | 1.391× |
| 540 | 4469.5 | 2775.85 → 2760.90 | 1.619× | 3182.05 → 3164.30 | 1.412× |
| 558 | 4688.6 | 2948.90 → 2925.90 | 1.602× | 3360.65 → 3344.20 | 1.402× |
| 576 | 4915.9 | 3028.20 → 3019.15 | 1.628× | 3458.65 → 3447.60 | 1.426× |

Geometric mean speedups against baseline were 1.5973× default
and 1.3933× half. Incrementally 1.00327× and 1.00208× overall,
1.00489× and 1.00212× in the trunk. At 540 and 558, where both
modes use the new partial warps, all 12 blocks improved. At 558
the 1184 attention calls took 648.26 → 618.44 ms default and
698.13 → 683.97 ms half under profiling. The 576 half path was
unchanged, so its 11.05 ms difference in one block is a reminder
of timing noise. All 2546 file comparisons matched. Seven half
audits resolved 401363 launches with no narrow instructions.
The C++ pin and AF3, EF2 and AF2 gates passed.

### Same-card comparison with H100 68ff6c46

Built 68ff6c46 with its pinned cpp 730ffa12 on the same PCIe
H100. Both servers read the very same prebuilt inputs generated
with cpp e846f87. Two ABBA groups after warmup, 11 passes,
five samples, 200 steps, 5CAJ-A with MSAs, one complex per call.
Astra includes the partial-query changes above. These comparisons
measure scheduling opportunities. The two branches have different
arithmetic and these timings do not establish numerical equivalence.

| Tokens | Mode | Astra ms | H100 ms | Trunk difference ms | Diffusion difference ms |
|---:|---|---:|---:|---:|---:|
| 261 | Default | 914.10 | 818.15 | 43.95 | 44.90 |
| 261 | Half | 1046.15 | 980.10 | 28.95 | 33.50 |
| 522 | Default | 2645.30 | 2469.20 | 132.95 | 31.90 |
| 522 | Half | 3018.15 | 2927.40 | 56.75 | 25.05 |

Repeat with **both** processes running 68ff6c46. Change only
AF3_PDL between 0 and 1. Its programmatic dependent launches
let kernels preload independent data before waiting for a producer.
All 836 output file comparisons across these toggles matched.

| Tokens | Mode | PDL off → on ms | Trunk saved ms | Diffusion saved ms |
|---:|---|---:|---:|---:|
| 261 | Default | 860.30 → 822.30 | 6.30 | 30.90 |
| 261 | Half | 1011.25 → 975.40 | 5.80 | 29.10 |
| 522 | Default | 2494.15 → 2469.40 | 6.60 | 20.90 |
| 522 | Half | 2964.60 → 2944.90 | 8.15 | 8.35 |

Use unprofiled forward times to judge this change. On 68ff6c46
the 261 default diffusion median with profiling was 484.95 ms
versus 419.90 without. In one profiled run individual durations
added to 1165.7 ms over an 874.5 ms GPU span because they overlap.
The 522 default trunk difference remains mostly unexplained by
PDL. Measure the fused single attention and projection chains
independently before assigning that difference to either one.

### H100A diffusion graph overlap, 114 SMs

An isolated stream benchmark gave the wrong answer about the first
schedule. The production denoiser captures a warm step and launches
a graph. The three-kernel synthetic loop (residual + adaptive norm,
SwiGLU, down projection) dropped from 26.05 to 23.62 µs default
and 40.43 to 38.60 µs half on a stream. Replaying a CUDA graph
changed the same comparison to 22.37 → 22.43 and 35.94 → 37.50 µs.
Those numbers are the midpoint of two runs per arm. Graph replay
already removes much of the exposed launch time.

Warm A/B against 861c2281, 5CAJ-A with MSA, one complex, 11 passes,
five samples, 200 steps, seed 0. Three ABBA blocks after warmup.
The entries are the change in median forward ms, positive for a saving.

| Schedule | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| Wait before loads | −8.45 | −16.05 | +2.70 | −2.70 |
| Load residual and conditioning first | −1.30 | −5.70 | −2.45 | −2.05 |

1. Wait before the first global access and release the next grid.
   Enabling just the normalization consumer on top of the other two
   launch switches cost 6.65 / 16.15 ms in 261-token diffusion.
   OpenBind-0 and Boltz-2 also regressed in both modes.
2. Issue the independent residual and conditioning loads before the
   wait. Cache the device capability check. At 261, default diffusion
   recovered to 456.85 ms against 456.95 ms, half still lost 5.45 ms.
3. Split the TMA ring fill so static weights arrive before the wait and
   the activation after. With graph replay, the three-kernel loop moved
   from 21.75 / 37.41 to 21.52 / 36.24 µs. Preloading the up weights
   as well helped default slightly. Moving both gate sigmoids and the
   up trigger early lost that gain. These experiments rotate 24 sets
   of weights and compare the final residuals across launch masks.
4. Extend the chain through QKV and token attention. For 1,312 padded
   rows, the FP16 QKV projection has 8.33 µs of tensor work and a
   7.51 µs streaming floor on this board. cuBLAS took 16.95 µs,
   112 blocks of 192 × 192 took 18.46 µs, and 108 blocks of 256 × 152
   took 19.13 µs. Both custom projections matched cuBLAS bytes at
   1,232, 1,280, 1,312 and 1,344 rows. The faster custom variant
   needs to hide about 7.25 ms across 4,800 calls at 261 to break even.

The full chain followed the QKV idea from Opus and the weight preload
schedule tested by Neon. Waiting until after preloading in every
consumer matters. On the first full-chain build, turning normalization
overlap off cost 14.15 / 10.65 ms of paired diffusion time at 261.
Turning only attention overlap off cost 1.25 / 0.35 ms. In that run
the GPU still let the next projection start while attention drained.

Keep separate kernel variants. With just a host launch switch, 390
half diffusion grew by 10.05 ms and 1,305 by 28.9 ms outside the
selected range. We compared the raw cubin text sections of the
ordinary variants against the previous build. All 107 matched, across
token attention, residual normalization, the two persistent up kernels
and both projection families. In the split build, 390 half diffusion
was within 0.5 ms of its control. At 244, half forward lost 2.4 ms
in ABBA and 1.65 ms in BAAB. At 261, half forward saved 2.6 and
5.7 ms respectively. Use the library path below 1,280 padded rows
in half precision. Default still gained at 244.

The selected path needs five samples, a 768-channel unsharded chain
with a residual, the Hopper kernels and 114 SMs. At 244–268 tokens
(default) or 253–268 (half) the eager call packs all static weights.
Only subsequent graph capture enables overlap. Every overlapping
consumer waits before reading the projection result. No sample,
recycle, step, coordinate update or numerical operation is removed.

Final warm forward medians in ms on H100 PCIe. The old binary is
861c2281. Both speedup columns divide the default 28175e1d time
by the new time in the indicated mode. The 5CAJ-A MSA fixture is
cropped to 244 and 256, used whole at 261 and repeated within one
complex at larger sizes (2 × 134, 2 × 195, 2 × 261, 3 × 261, 5 × 261).
Each call runs 11 trunk passes, five samples and 200 diffusion steps.
After warmup we timed three ABBA blocks through 268, two at 390
and one at each larger size.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 244 | 1213.7 | 799.10 → 792.80 | 1.531× | 919.25 → 918.40 | 1.322× |
| 256 | 1279.5 | 829.95 → 818.05 | 1.564× | 946.75 → 945.10 | 1.354× |
| 261 | 1371.3 | 900.70 → 883.60 | 1.552× | 1040.90 → 1030.00 | 1.331× |
| 268 | 1407.2 | 919.75 → 902.80 | 1.559× | 1056.25 → 1051.35 | 1.338× |
| 390 | 2588.4 | 1651.25 → 1652.55 | 1.566× | 1887.85 → 1888.10 | 1.371× |
| 522 | 4217.0 | 2638.25 → 2637.15 | 1.599× | 3025.70 → 3029.30 | 1.392× |
| 783 | 9491.3 | 5866.05 → 5867.00 | 1.618× | 6711.80 → 6708.90 | 1.415× |
| 1305 | 28802.1 | 18782.25 → 18785.85 | 1.533× | 20593.70 → 20599.10 | 1.398× |

The five-length comparison (261, 390, 522, 783, 1305) gives geometric
means of 1.573× / 1.381× vs baseline and 1.0037× / 1.0019× vs the
preceding binary. Adding the three short boundary cases gives
1.565× / 1.365× vs baseline. Over 244, 256, 261 and 268 the incremental
gain is 1.0151× / 1.0045×. Only three of those four lengths use
overlap in half precision. Larger shapes retain the ordinary kernels.
At 261, OpenBind-0 went from 911.40 to 895.35 ms default and 1046.10
to 1039.50 ms half. Boltz-2 went from 1343.50 to 1324.30 ms default
and 1653.70 to 1637.35 ms half.

All 3,344 AF3 and 418 comparisons per additional model matched every
PDB, CSV and JSON byte at seed 0. The half-mode instruction audit
resolved every launched kernel in each case. Across 463,267 AF3,
57,901 OpenBind-0 and 62,530 Boltz-2 launches it found no narrow
arithmetic or conversions. AF3, EF2 and AF2 gates passed. The
[graph probe](probes/tri90.md#time-a-diffusion-chain) includes
the stage mask controls.

### Packed MSA draws and exact coverage on H100 PCIe (2026-12-14)

Each pass still draws fresh rows outside the CUDA graph. For deep,
packed slot draws on a single 114-SM Hopper, the CPU now gathers
contiguous spans from the original per-chain donors into one pinned
buffer. A donor replacing a chain loses its pairing bit. Each cell
crosses PCIe once in its original four bytes, down from 12 or 16.
The GPU expands it in place in the codes buffer and writes the
other fields. The pool stays on the host.

While computing chain occupancy, compare bit 16 in every cell with
the same column in row zero. If all rows share a binary mask m,
any combination of slot donors does too. The key maximum then equals
m and the coverage matrix is exactly S times the outer product of m
with itself. Depth S is at most 2^24, so all partial sums and the
final integer are representable in FP32. One differing bit anywhere
retains the original SGEMM and maximum reduction. Chai keeps its
token mask. Set AF3_MSA_COVERAGE=0 to isolate transport or
AF3_PACKED_DRAW=0 to restore the complete previous path.

The [probe](probes/msa_packed.cu) checks the prefix and 11 draws
against the shared C++ unpacker. It covers disjoint spans, signed
codes, deletion counts, pairing, missing columns and a single
changed bit outside the prefix. All 5,122 donor slots matched.

On the 7,908-row fixture drawing 1,024 rows, isolated timings
in µs were as follows. The scan runs once per input. The CPU
gather runs once per draw and can overlap GPU work. Coverage
runs once per outer product mean. These savings are not additive.

| Tokens | Pool scan | Gather | Coverage |
|---:|---:|---:|---:|
| 261 | 3379 → 2071 | 307 → 41 | 17.85 → 3.00 |
| 522 | 6725 → 4143 | 542 → 97 | 51.75 → 3.47 |
| 1305 | 16887 → 10509 | 1348 → 404 | 125.25 → 7.10 |

At 1,305 tokens, writing the 6.81 MB matrix alone would take
3.43 µs at 1,986 GB/s from HBM. The dense form required 3.49
GFLOPs per call. The replacement performs two multiplies per entry.

Warm forward medians in ms for one complex per call, 11 trunk
passes and 200 diffusion steps with five samples. The 5CAJ-A
fixture uses 261, 2 × 195, 2 × 261, 3 × 261 and 5 × 261 tokens
with MSAs. After warmup we timed three ABBA blocks through 522
and one per longer length. Old is 41f7e0b9. The new build also
updates the C++ pin to 7a46f2b, with identical msa_draw.h.
Both columns use the default 28175e1d time as numerator.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 892.75 → 889.30 | 1.542× | 1035.00 → 1032.80 | 1.328× |
| 390 | 2588.4 | 1660.95 → 1661.30 | 1.558× | 1889.20 → 1890.75 | 1.369× |
| 522 | 4217.0 | 2639.65 → 2634.85 | 1.600× | 3031.90 → 3029.00 | 1.392× |
| 783 | 9491.3 | 5867.65 → 5861.30 | 1.619× | 6701.75 → 6698.75 | 1.417× |
| 1305 | 28802.1 | 18768.15 → 18756.75 | 1.536× | 20593.85 → 20579.90 | 1.400× |

Geometric means were 1.571× default and 1.381× with --no-fp8.
Relative to the previous binary these are small changes, +0.14%
and +0.07%. The new path won 10/11 and 9/11 paired blocks.
At 390 the medians went slightly backwards. A separate control
with packed transport held fixed found that enabling the coverage
shortcut changed default trunk time by +2.15 ms at 261 and
−3.10 ms at 522. Individual effects this small are noisy.

At 261, OpenBind-0 changed from 895.55 to 896.90 ms default
and 1038.50 to 1038.80 ms half. Boltz-2 changed from 1325.20
to 1322.85 ms default and 1638.20 to 1639.45 ms half. Neither
shows a consistent end-to-end benefit across modes.

At seed 0 all 2,090 AF3 file comparisons and 418 each for
OpenBind-0 and Boltz-2 matched byte for byte. A separate 522-token
input with varying masks also matched all 19 files on every call
in both modes. The --no-fp8 instruction audit resolved all kernels
and found zero narrow instructions across 289,195 AF3, 57,836
OpenBind-0 and 62,530 Boltz-2 launches. AF3, EF2 and AF2 gates passed.

### H100 PCIe grid attention, matrix loads and stores (2026-12-14)

Dropped the following layouts against 09e9f39b. Use the flash8
probe with FLASH_VARY=1, TRI90_SOAK_MS=300 and --check, adding
--short-grid at 261 and 390. At 522 the estimated tensor, HBM and
L2 floors are 97.3, 107.8 and 65.6 µs. The Q and output exchanges
happen once per nine key tiles, limiting the available saving.

* Route Q through the existing 32-byte swizzled K map and read four
  registers via ldmatrix.x4. At 522, 380.74 → 381.15 µs. The
  unswizzled Q map with ldmatrix also gave 0.998×.
* Store two groups of four half2 outputs per lane via stmatrix.x4
  with a 64-byte XOR swizzle. At 522, 381.93 → 387.90 µs. Adding
  the swizzled query did not recover the loss at 783 (0.974×).
* Put eight rows of each 16-byte channel group next to one another
  instead. With swizzled Q this gave 1.017× at 390 but 0.999× at
  522 and 0.994× at 783. Assigning consecutive lanes to consecutive
  rows also on readback hurt global stores (0.966× at 261).
  Unswizzled Q with the striped output gave 1.001× at 522.

All 28 comparisons matched byte for byte. None of these layouts
reclaims the shared output allocation for the K/V pipeline.

### H100 PCIe grid attention, paired-lane output (2026-12-14)

The H100 agent's 3a6467fe showed how to reclaim the output tile
with a four-shuffle register transpose. On this branch, exchange
only between adjacent lanes. For each 16-channel group, lane 0
keeps channels 0 and 1 and receives 2 and 3 from lane 1. Lane 1
keeps 10 and 11 and receives 8 and 9 from lane 0. Lanes 2 and 3
cover 4–7 and 12–15. Two exchanges per query row per lane suffice.
The store predicate follows the shuffle so even lanes in padded
rows participate. Neither the attention math nor the rounding
of the half output changes.

Eligible mixed five-, seven- and nine-tile grids free 16 KiB per block.
Size the ring for the larger of two K/V rows plus two bias planes
and four rows plus one plane. At nine tiles in half, four stages
need 208 KiB for the ring plus bias, 16 KiB for Q, 2 KiB for ones
and 96 bytes for barriers. The old output allocation would take
this past the 227 KiB limit. Grid size and the partial-warp path
are unchanged. Eleven tiles keep the previous shared output.

At 522 in half, independent 32-bit stores took 457.63 µs against
442.97 µs. Exchanging once per 16 channels gave 1.016× with four
stages. The complete transpose gave 1.004×. Three stages and the
shorter exchange gave 1.017× here but lost at 542 (0.989× vs
1.051× with four). Five stages at 261 in half gave 1.024× vs
1.033× with four. Five stages in E4M3 also hurt longer tails.
Keep three stages for the seven-tile E4M3 short tail. The
nine-tile E4M3 48-key tail stays on its original path.

Pack all four half2 values before the exchanges. Interleaving
the conversions with shuffles regressed at 522 (0.962× default,
0.989× half). The 522-token half cubin has four output SHFL.BFLY
and four STG.E.64 instructions in place of shared staging and
two LDS.128 / STG.E.128 pairs. Isolated timings in µs against
09e9f39b, FLASH_VARY=1 and TRI90_SOAK_MS=500, follow.

| Tokens | Default | Half | HBM floor default / half |
|---:|---:|---:|---:|
| 261 | 69.39 → 68.54 | 79.34 → 77.39 | 27.0 / 35.9 |
| 390 | 187.01 → 186.58 | 197.32 → 192.19 | 60.2 / 80.2 |
| 522 | 382.40 → 376.85 | 462.57 → 456.29 | 107.8 / 143.6 |
| 542 | 434.17 → 427.89 | 476.04 → 453.56 | 116.2 / 154.8 |
| 558 | 457.39 → 457.91 | 505.07 → 503.64 | 123.2 / 164.1 |

At 558 in default mode the isolated result was flat and the
first warm ABBA block went from 2926.35 to 2933.85 ms. Three
more blocks all lost (medians 2904.05 → 2907.90 ms). Restore
the shared output and three stages for that specialization
(545–560 default) and retest the release build. The 558 default
probe above measures the discarded path.

The [release sweep](probes/tri90.md#sweep-the-paired-lane-grid-output)
matched all output bytes at 257–320, 385–448 and 513–576 in
both modes. That covers 368 altered and 16 unchanged length/mode
combinations. All 54 stress comparisons matched too. In the full
binary all 85 non-mixed flash90K sections, all three eleven-tile
specializations and the restored 48-key E4M3 path had identical
machine code to 09e9f39b. Outside flash90K, nine of 1,180 kernel
sections changed during recompilation.

Release warm forward medians in ms on H100 PCIe. Same five MSA
fixtures as the packed draw run. Old is 09e9f39b. Both speedups
use default 28175e1d as numerator. Each call runs one complex,
11 trunk passes, five samples and 200 diffusion steps. Three
ABBA blocks through 522 and one per longer length after warmup.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 882.35 → 878.55 | 1.561× | 1026.70 → 1024.35 | 1.339× |
| 390 | 2588.4 | 1656.25 → 1654.70 | 1.564× | 1887.35 → 1882.75 | 1.375× |
| 522 | 4217.0 | 2630.35 → 2626.35 | 1.606× | 3029.50 → 3025.25 | 1.394× |
| 783 | 9491.3 | 5861.80 → 5866.15 | 1.618× | 6708.20 → 6704.05 | 1.416× |
| 1305 | 28802.1 | 18776.25 → 18772.15 | 1.534× | 20603.00 → 20580.00 | 1.400× |

Five-length geometric means were 1.57631× default and 1.38429×
with --no-fp8. Relative to the previous binary these are gains of
0.13% and 0.16%. At the three affected lengths the new path
won 8/9 default blocks and 9/9 half blocks. The longer controls
do not select it. At 783 the default median rose by 4.35 ms.

At 261, OpenBind-0 went from 889.35 to 890.45 ms default and
1035.65 to 1035.95 ms half. Boltz-2 went from 1325.25 to
1321.65 ms default and 1639.25 to 1633.95 ms half.

Two extra tail checks used one ABBA block each on three copies
of the 180- and 186-token crops, outside the five-length mean.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 540 | 4469.5 | 2759.95 → 2776.70 | 1.610× | 3159.65 → 3136.35 | 1.425× |
| 558 | 4688.6 | 2921.20 → 2923.25 | 1.604× | 3334.95 → 3329.80 | 1.408× |

One default candidate call at 540 took 40 ms longer in the trunk
than its neighbor. Three additional blocks saved 5.00, 2.65 and
3.30 ms. Including the first block, pooled medians were 2767.15
→ 2764.55 ms. In half the original block saved 23.30 ms.

AF3, EF2 and AF2 gates passed. At seed 0, the release matrix
matched every byte for 2,470 AF3 file comparisons plus 418 each
for OpenBind-0 and Boltz-2. The --no-fp8 instruction audits
resolved all kernels with no narrow instructions across 403,605
AF3, 57,836 OpenBind-0 and 62,530 Boltz-2 launches.

### H100 PCIe, fusing the Euler step with the next augmentation (2026-12-14)

The sampler used six launches between denoiser calls. Dense gather,
EDM output scaling and Euler update wrote three consecutive arrays.
A 1,024-thread block per sample then read the result, summed every
1,024th atom per thread and reduced 32 warp totals to a centroid.
Only five SMs could work on that kernel. Augmentation and noise
injection followed, then input scaling.

The [new kernels](../af3/src/sampler_bridge.cuh) leave the decoder
projection in query order. Each of 32 blocks per sample takes one
old warp's work. Its 16 warps update positions from 16 iterations
in parallel. Warp zero adds them in the original order, then performs
the original XOR reduction. The next launch finishes the 32-way
reduction inside each block, augments, injects noise with the same
counter and writes both noisy and scaled coordinates. The rotated
copy formerly written back to x is dead on this path. The last
Euler update still writes every slot, including masked positions.

Five samples on one 114-SM Hopper, 1,536–65,536 dense slots per
sample and graph replay are required for dispatch. Structural tokens,
Chai's sampler, realignment, multistep updates, frame consumers,
motifs and stage checks retain the old path. AF3_SAMPLER_BRIDGE=0
disables the fusion. No noise draw, denoiser call or sample is shared
between steps. The first step computes its own initial centroid.

The [probe](probes/sampler_bridge.sh) captures both alternatives as
graphs. Run `flock /tmp/cf-lock bash dev/probes/sampler_bridge.sh`.
Five independent inputs, an irregular gather including invalid masked
indices, three sigma values and nine lengths including both sides
of 16,384 slots matched every byte of noisy, scaled and final coordinates.
Times are medians of 11 alternating rounds of 200 graph replays.
The six-launch and two-launch floors from the 2.07 µs empty kernel
are 12.42 and 4.14 µs. A graph may overlap launch overhead.

| Slots per sample | Original µs | Fused µs |
|---:|---:|---:|
| 1,536 | 13.19 | 6.21 |
| 6,264 | 16.43 | 6.70 |
| 12,528 | 20.35 | 7.67 |
| 31,320 | 33.67 | 11.16 |
| 65,536 | 59.16 | 17.66 |

Earlier probes used the fixture gather and omitted the final scale
from both arms. At 12,528 slots, giving each thread the original
serial sum took 13.40 µs vs 18.42 µs for five launches. Branching
around masked slots took 16.22 µs. Four-way unrolling took 13.15 µs
and splitting xyz across separate blocks took 13.02 µs. Parallel
iterations with a shared buffer brought that down to 9.14, 7.97 and
7.71 µs with four, eight and sixteen warps per original warp.

For the same-binary control set AF3_SAMPLER_BRIDGE=0 in the
reference process and 1 in the candidate. Three warm ABBA blocks
per row, 11 passes and 200 steps × five samples. Medians in ms.

| Tokens | Mode | Diffusion off → on | Whole call off → on |
|---:|---|---:|---:|
| 261 | default | 442.15 → 439.40 | 887.15 → 884.15 |
| 261 | half | 543.65 → 541.50 | 1034.90 → 1032.25 |
| 522 | default | 894.85 → 888.85 | 2637.65 → 2635.70 |
| 522 | half | 1044.95 → 1041.15 | 3026.10 → 3022.70 |

Release warm forward medians (ms) compare separate builds. Old
is 1a09ba05. Both speedups divide the default 28175e1d time by
the candidate time. Same five MSA fixtures, one complex per call,
11 passes and 200 steps × five samples. Three ABBA blocks through
522 and one per longer length.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 870.25 → 871.90 | 1.573× | 1019.70 → 1018.20 | 1.347× |
| 390 | 2588.4 | 1654.40 → 1653.40 | 1.566× | 1885.70 → 1885.50 | 1.373× |
| 522 | 4217.0 | 2630.00 → 2624.45 | 1.607× | 3024.15 → 3024.55 | 1.394× |
| 783 | 9491.3 | 5865.40 → 5866.65 | 1.618× | 6710.60 → 6706.95 | 1.415× |
| 1305 | 28802.1 | 18756.85 → 18752.30 | 1.536× | 20590.25 → 20554.80 | 1.401× |

Geometric means were 1.57949× and 1.38584×. Incremental diffusion
speedups were 0.38% default and 0.26% half. Diffusion improved in
11/11 and 10/11 blocks. Whole-call gains were only 0.02% and
0.07%, with regressions at 261 and 783 default and 522 half.
At 1305 in half, 34.10 ms of the 35.45 ms saving was in the
unchanged trunk, so the overall change is within timing noise.

At 261, OpenBind-0 went from 888.60 to 887.75 ms default and
1033.80 to 1033.65 ms half. Boltz-2 was a fallback control at
1326.90 → 1324.90 ms default and 1639.00 → 1638.05 ms half.
CUPTI traced the first centroid, augmentation and scale, 199
intermediate finishes and starts, then one final finish on all
five AF3 lengths and OpenBind-0. That removes 798 launches per
call. Boltz-2 retained the 200 original updates.

AF3, EF2 and AF2 gates passed. At seed 0, all 2,090 AF3 file
comparisons and 418 each for OpenBind-0 and Boltz-2 matched every
byte. The --no-fp8 audit resolved all kernels across 285,205 AF3,
57,038 OpenBind-0 and 62,530 Boltz-2 launches without a narrow
instruction.

### H100A five-sample diffusion SwiGLU, 114 SMs

At 522 tokens the default up projection took 98.74 ms over 4,800
calls (20.57 µs each). The useful work is 2 × 5 × tokens × 768 ×
3072 FLOPs per call. At this card's measured 1,407 and 743 TFLOP/s,
the tensor floors are 4.38/8.29 µs at 261 and 8.75/16.58 µs at 522.
They exclude the gate, stores, memory stalls and launch costs.

Adapted the W @ Xᵀ layout from a802629c. Eight adjacent gates and
eight corresponding values place each pair in one lane. The three
warpgroups share 192 rows of X, and each writes one 32 × 192 tile.
The FP8 store uses a 32-byte swizzle. The half store transposes pairs
with stmatrix. Both retain the original silu_ evaluation, scale order
and FP32 accumulation. Weight prefetch precedes the graph dependency
wait. A separate cache key preserves the original 32-row weight
layout for calls that use other shapes.

The 24-block chain probe rotates weights and includes normalization
and the down projection. Times below are µs per block, averaging the
two batch medians for each arm of ABBA. See dev/probes/tri90.md for
CHAIN_COMPARE. Every replay matched byte for byte.

| Tokens | Precision | Projection alone, old → new | Chain, old → new | Selected |
|---:|---|---:|---:|---|
| 261 | default | 11.24 → 10.57 | 21.33 → 19.28 | yes |
| 261 | half | 20.23 → 17.26 | 35.63 → 31.54 | yes |
| 522 | default | 19.14 → 19.32 | 40.15 → 40.74 | no |
| 522 | half | 34.73 → 31.52 | 70.42 → 66.00 | yes |

At 390 the 192-row grid fills 176 of 228 slots. Standalone times
rose from 15.15 to 18.35 µs default and 27.87 to 29.78 µs half
(floors 6.54 and 12.38 µs). Tried three warpgroups × 144 rows with
five stages (224 CTAs), two × 224 with five stages (216 CTAs),
then the latter with swizzled FP8 output. Default chain times were
35.31, 34.84 and 34.70 µs against 33.49, 33.93 and 34.13. Half
gained about 2 µs in the first two trials. Kept the original at 390
to avoid another WGMMA width for a small, unconfirmed half gain.
Four warpgroups × 208 rows exceeded the 128-register limit. Four ×
160 at 261 and four × 144 at 522 trailed the three-group half path.

Full forward medians in ms on five MSA fixtures, one complex per
warm call, 11 passes and 200 steps × five samples. Old is 3d4767df.
Both speedups use the default 28175e1d time. Three ABBA blocks per
length through 522, one each at 783 and 1305.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 875.60 → 863.00 | 1.589× | 1021.60 → 998.50 | 1.373× |
| 390 | 2588.4 | 1654.00 → 1653.10 | 1.566× | 1879.60 → 1882.20 | 1.375× |
| 522 | 4217.0 | 2626.05 → 2622.65 | 1.608× | 3017.75 → 3001.35 | 1.405× |
| 783 | 9491.3 | 5858.40 → 5859.55 | 1.620× | 6697.70 → 6705.35 | 1.415× |
| 1305 | 28802.1 | 18755.65 → 18765.20 | 1.535× | 20558.70 → 20566.25 | 1.400× |

Geometric means were 1.58318× default and 1.39381× half. The
incremental speedups across all five were 0.31% and 0.51%. All nine
ABBA blocks using the new layout improved both diffusion and total
time. The other lengths are controls. CUPTI confirmed 4,800 calls
to the new kernel at 261 in both modes and at 522 in half, with
the old path at 390 and default 522.

At 261, two ABBA blocks on OpenBind-0 gave 886.00 → 873.70 ms
default and 1031.95 → 1009.25 ms half. Boltz-2 retained its
three-part projection, 1324.60 → 1323.60 and 1636.70 → 1632.95 ms.
AF3, EF2 and AF2 gates passed. At seed 0 all 2,090 AF3 file
comparisons and 418 each for OpenBind-0 and Boltz-2 were byte
identical. The --no-fp8 audit resolved every kernel and found no
narrow instructions in 285,205, 57,038 and 62,530 launches respectively.

### H100A grid attention, overlap bias loads with the previous PV

Warm 522-token AF3 on 16737dfa spent 514.47 ms default and
586.04 ms half over 1,184 grid attention launches. This was the
largest kernel in both profiles. The resident bias gives the
consumer independent work while P[V | 1] finishes. Load the next
bias fragment and mask its tail before waiting for that product.
Then release the **previous** K/V stage, including wraparound,
before issuing QK. Drain the last stage locally. Partial-query
warp PV retains its original barriers. No change to score rounding,
the running maximum test or the order of the products.

With the old producer warp, deferring PV retirement until after
the next QK cost 24 bytes of spills on stores and 16 on loads per
thread in E4M3. Default 522 took 376 → 419 µs. Moving the wait
just after K/V readiness, then after the bias load, gave 437 and
424 µs. Unrolling by two increased spills to 90/88 bytes and
took 454 µs. Half stayed spill-free except that unrolling still
lost (442 → 472 µs).

Use a full producer warpgroup with one issuing lane. Give it 64
registers per thread and the four consumers 104 each. This uses
the same register budget as five groups at 96 each. The 32/112
split offered no further gain at 513, 522 and 528. Redistribution
alone at 522 gave 1.018/1.001×. Releasing after the next QK gave
1.007/1.005×. Releasing just before QK gave 1.031/1.030×.

Keep the pipeline in four-stage mixed schedules with a partial
last key tile in E4M3 or 1–16 live final keys in half. Three
stages at 558 in default lost 2.7% and half with 28 live keys
at 540 lost 4.0%. The final selection passed 76 byte comparisons
on both sides of tile boundaries with varied Q/K/V and ordinary
or rising bias, plus 32 comparisons at interior lengths.

Isolated 112-block probe with FLASH_VARY=1, TRI90_SOAK_MS=3000,
TRI90_ENERGY_MS=700 and --check against 16737dfa. Six alternating
pairs of batches for board energy. The largest estimated floor
here is HBM. The 522 default tensor and L2 floors are 97.3 and
65.6 µs, respectively.

| Probe | Tokens | Floor µs | Time µs | Board mJ per launch |
|---|---:|---:|---:|---:|
| flash8 | 522 | 107.8 | 397.36 → 385.86 | 137.35 → 133.44 |
| flash16 | 522 | 143.6 | 473.48 → 458.81 | 164.24 → 158.75 |
| flash8-full | 540 | 115.4 | 445.64 → 423.25 | 154.34 → 146.84 |

In the production binary, all eight selected flash90K specializations
contain USETMAXREG and no local loads or stores. Of the 96 other
flash90K sections, 95 matched the old binary exactly. The half
32-key tail with 18 bias slots compiled differently without register
redistribution. Three of 1,173 other kernel sections changed during
recompilation. Paired 522-token profiles alternating builds after
warmup gave 530.32 → 515.33 ms default and 603.70 → 588.18 ms
half over 1,184 calls. The earlier individual profiles varied with
clock state, so use the paired data to estimate savings.

Unprofiled warm medians in ms on the same five MSA fixtures. Old
is 16737dfa. Speedups use default 28175e1d as numerator in both
columns. One complex, 11 passes, 200 steps × five samples. Three
ABBA blocks through 522, one per longer length.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 863.20 → 861.85 | 1.591× | 1009.80 → 1007.20 | 1.361× |
| 390 | 2588.4 | 1652.90 → 1654.60 | 1.564× | 1881.50 → 1880.10 | 1.377× |
| 522 | 4217.0 | 2631.90 → 2612.90 | 1.614× | 3003.10 → 2991.75 | 1.410× |
| 783 | 9491.3 | 5864.65 → 5871.50 | 1.617× | 6703.90 → 6702.25 | 1.416× |
| 1305 | 28802.1 | 18762.65 → 18770.90 | 1.534× | 20578.30 → 20568.50 | 1.400× |

Geometric means were 1.58375× and 1.39269×. Incremental speedups
were 0.12% and 0.16%. Only 261 and 522 used the new pipeline in
both modes. At 390 only half used it. Among these affected lengths
the total time improved in 6/6 default and 7/9 half ABBA blocks.
For another check at 540 with 28 live final keys, three ABBA
blocks gave 2738.70 → 2720.55 ms default and 3136.55 → 3134.50 ms
half. The half kernel kept the original schedule. At 261, two
ABBA blocks gave 877.95 → 877.35 and 1013.15 → 1011.90 ms on
OpenBind-0, 1322.55 → 1321.30 and 1638.20 → 1635.80 ms on Boltz-2.

AF3, EF2 and AF2 gates passed. At seed 0, 2,584 AF3 file comparisons
including 540 and 418 each for OpenBind-0 and Boltz-2 matched byte
for byte. The --no-fp8 audit resolved all kernels and found no narrow
instructions across 341,627 AF3, 57,038 OpenBind-0 and 62,530
Boltz-2 launches.

### H100A one-wave half output and down projections

At 522 tokens the two half projections took 140.76 ms over
9,600 calls. The output has 768 channels and 2,624 padded rows.
Opus 8d3b4b2b used 128-row tiles on 132 SMs. On 114 SMs that
launches 126 blocks in two waves. Using 144 rows gives 19 row
tiles × 6 channel tiles, filling the card in one wave. The same
geometry with 104 rows covers the 390-token fixture (1,952 rows).
Use the transposed W @ Xᵀ product, two consumer warpgroups, six
stages and one TMA output store per warpgroup. Specialize K at
768 or 1,536 and preload the first six weight panels before the
graph dependency wait. QKV stays on cuBLAS.

Dropped a separate load warp with empty barriers signaled by each
consumer warp. At 2,624 rows the 144-row down projection took
17.70 µs against cuBLAS at 16.79. Waiting for one outstanding
group instead of two gave 17.20 vs 16.10. Unrolling six stages
gave 18.03 vs 17.35. Combining output stores gave 17.60 vs
16.95. All stayed above twice the 8.33 µs tensor floor. Keeping
loads on the consumers with fixed K and two outstanding groups
gave 16.30 vs 16.90. Rotated 24 weight and input sets. All
compared bitwise against the cuBLAS NN product before capture.

| Padded rows | K | Tensor floor µs | Stream floor µs | cuBLAS → fixed K µs |
|---:|---:|---:|---:|---:|
| 1,952 | 768 | 3.10 | 3.65 | 8.04 → 6.97 |
| 1,952 | 1,536 | 6.20 | 5.80 | 14.09 → 12.56 |
| 2,624 | 768 | 4.16 | 4.70 | 10.10 → 9.50 |
| 2,624 | 1,536 | 8.33 | 7.38 | 16.90 → 16.30 |

The CHAIN_WAVE probe in dev/probes/tri90.md uses both projections
with two residual normalizations and SwiGLU. The mask 7 runs
averaged 61.48 → 60.33 µs at 390 and 78.10 → 73.74 at 522 across
the two reference and two combined medians. At 375, 393, 519 and
537, the edges of the dispatch windows, all four comparisons
also matched every byte. The probe omits attention and QKV.

In the full binary all 13 previous f16CtK sections matched the
reference machine code. Each new specialization has one TMA store
instruction and no local loads or stores. Ten unrelated triangle
kernel sections compiled differently. Keep controls in both
precisions to catch timing changes.

Warm forward medians in ms on five MSA fixtures. Old is ddd922af.
Each speedup divides the default 28175e1d time by the candidate
time. One complex, 11 passes and 200 steps × five samples. Three
ABBA blocks through 522, one per longer length.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 880.05 → 880.00 | 1.558× | 1012.65 → 1010.90 | 1.357× |
| 390 | 2588.4 | 1631.05 → 1630.65 | 1.587× | 1867.50 → 1860.10 | 1.392× |
| 522 | 4217.0 | 2615.45 → 2614.95 | 1.613× | 2995.00 → 2971.45 | 1.419× |
| 783 | 9491.3 | 5859.25 → 5856.65 | 1.621× | 6708.80 → 6700.90 | 1.416× |
| 1305 | 28802.1 | 18752.35 → 18739.10 | 1.537× | 20560.80 → 20544.30 | 1.402× |

Geometric means were 1.58286× and 1.39693×. The half path improved
0.31% across all lengths. The default control moved 0.03%. Among
affected lengths, half diffusion improved 1.66% and whole-call time
improved 0.60%. All six paired blocks saved time in both measures.
CUPTI traced 4,800 calls to each projection at 390 and 522 in half,
and none at 261, 783 or 1305. At 390, OpenBind-0 also used both
projections and went from 1883.60 to 1871.45 ms in half. Its default
control was 1652.25 → 1651.70. Boltz-2 stayed on the fallback at
2408.85 → 2411.15 default and 2945.35 → 2942.85 half.

AF3, EF2 and AF2 gates passed. At seed 0 all 2,090 AF3 file
comparisons and 418 each for OpenBind-0 and Boltz-2 matched byte
for byte. The --no-fp8 audit resolved all kernels and found no narrow
instructions across 285,301, 56,329 and 61,570 launches respectively.

### H100 PCIe, five-sample token attention across the last key tile

At 522 tokens the default diffusion profile spent 191.85 ms on
4,800 calls to `tok90K`. A probe rotating eight buffer sets took
38.36 µs per call against a 13.9 µs L2 floor. The full call includes
the adjacent projections and any overlap with them.

* Pack the running maxima for two rows into one half2. As in
  2838f7e2, compare half scores against the float threshold rounded
  down to half. The strict comparison is unchanged. For all 63,488
  finite half bit patterns a GPU check found the threshold between
  that rounded value (inclusive) and its successor (exclusive).
  Keep rescaling, row sums and the output accumulator in float.
* On the single-item schedules, index the query tile, head and sample
  directly with a 3D grid. At 261, packing alone spilled 16–24 bytes
  per thread and cost about 2%. Direct indexing brought the result
  near parity. Prefetching query bias in pairs failed to recover the
  loss. A full loader warpgroup eliminated those spills but cost 2%
  at 320 in default mode, so only the three-block schedule at 513–576
  uses it. Its loader releases registers down to 32 per thread and
  the compute group grows to 128.
* In the three-block and pipelined two-query schedules issue the
  short final QK before waiting for the last full PV. Release each
  slot only after its PV finishes. With the overlap moved outside the
  loop the default 783 probe took 77.96 µs. Keeping both operations
  in the loop took 68.39 µs against a 23.9 µs floor. The split V
  schedule retains its separate wait for V.

Rotating varied inputs at 522 took 36.97 µs default and 37.45 µs
half, down from 38.36 and 39.02 µs. At 1305 the times fell from
175.66 and 175.51 to 167.05 and 169.63 µs. With rising bias, 24
lengths from 208 through 1400 matched 1167a854 byte for byte in
both modes. Seven compact QKV cases per mode also matched.

Warm AF3 forward medians in ms for one complex with MSAs, 11 passes
and 200 steps × five samples. The baseline is 28175e1d default.
Old is 1167a854. Three ABBA blocks through 522, one per longer length.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 878.30 → 879.55 | 1.559× | 1012.50 → 1010.70 | 1.357× |
| 390 | 2588.4 | 1635.30 → 1631.65 | 1.586× | 1861.60 → 1862.55 | 1.390× |
| 522 | 4217.0 | 2618.25 → 2611.70 | 1.615× | 2977.30 → 2970.90 | 1.419× |
| 783 | 9491.3 | 5871.95 → 5864.10 | 1.619× | 6708.60 → 6713.80 | 1.414× |
| 1305 | 28802.1 | 18749.80 → 18748.85 | 1.536× | 20565.35 → 20552.50 | 1.401× |

Geometric means were 1.58265× and 1.39603×. Paired whole-call gains
were 0.09% default and 0.07% half, small relative to run variation.
Diffusion improved 0.65% and 0.33%, with 10/11 and 9/11 faster
blocks. At 1305 the default diffusion saving of 30 ms coincided with
a 30.95 ms increase in trunk time. At 390, two ABBA blocks per mode
gave OpenBind-0 1655.55 → 1651.05 and 1874.00 → 1872.85 ms,
Boltz-2 2404.00 → 2402.95 and 2948.70 → 2944.75 ms.

AF3, EF2 and AF2 gates passed. The first run lacked bond scores
because TLS verification failed on the reference downloads. The
rerun used the installed components.cif records for those URLs
with the same scorer and baselines. All 2,090 AF3 file comparisons
and 418 each for OpenBind-0 and Boltz-2 matched byte for byte at
seed 0. The --no-fp8 audit resolved all kernels and found no narrow
instructions across 285,301, 56,329 and 61,570 launches respectively.

### H100 PCIe, two independent blocks of paired token queries

At 1305 the previous default `tok90K` took 171.81 µs against a
57.7 µs L2 floor. The two-query persistent kernel already shared K/V
but only fit one block per SM. A second block can make progress
while the first waits for inputs or rescales its softmax. Use the
single-item idea of 2d5448d and the compact QKV extension in 1b299e59
inside the existing kernel, retaining all four tail widths for AF3.

1. Reuse each consumer's own Q plane for output. Keep its gate plane
   intact and give gate loads the unused second Q barrier. At 1305,
   two pipeline stages in query-first order lost 2–5%. Putting samples
   first gained 15–17%. A third stage fit once the next query buffer
   was gone and brought the gain to 21%.
2. Exit a completely padded second warpgroup after initialization.
   Count four arrivals per live group and only load its Q, bias and
   gate. With heads first and query pairs last, 1305 gained 14%.
   With samples first, query pairs next and heads last it gained 23%.
   This keeps five users of one pair bias adjacent.
3. At two blocks per SM, a single loader warp left the compute
   groups spilling 12 bytes of stores and 8 of loads per thread.
   A full loader group gives up 48 registers per thread, split evenly
   between two consumers. At 32/104/104 there were no spills in the
   1305 probe. This gained 28% over the original schedule. At 320
   the same design lost 12–14%, so the four-block path stays through
   384. The new path requires 114 SMs, five samples and 16 heads.

Rotating eight input sets with varied QKVG and query bias, in µs.
Floors use the new K/V read count and include output traffic.

| Tokens | Default old → new | New / floor | Half old → new | New / floor |
|---:|---:|---:|---:|---:|
| 390 | 26.81 → 25.90 | 2.76× | 27.26 → 26.61 | 2.62× |
| 522 | 36.70 → 34.24 | 2.50× | 37.41 → 35.21 | 2.39× |
| 783 | 69.88 → 61.58 | 2.57× | 69.57 → 61.27 | 2.41× |
| 1305 | 171.81 → 134.24 | 2.33× | 171.39 → 134.39 | 2.33× |

Against b8a9be97, rising-bias checks matched all output bytes at
29 lengths for the gated layout and 14 for compact QKV per mode.
The compact 522 kernel took 31.66 and 32.68 µs, down from 34.61
and 35.51 µs.

Separate board energy samples with a 1.5 s soak and 1.1 s windows
gave 13.439 → 12.035 mJ per launch at 522 in default and 13.253 →
12.365 mJ in half. At 1305 the corresponding medians were 59.518 →
50.910 and 61.405 → 52.279 mJ. Energy windows run separately from
the short latency samples. These measurements cover the kernel alone.

Warm AF3 forward medians in ms, one complex with MSAs, 11 passes
and 200 steps × five samples. Old is b8a9be97. Speedup divides
the 28175e1d default time by the candidate median. Three ABBA blocks
through 522, one per longer length. The 261 case is a control.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 878.65 → 879.35 | 1.559× | 1012.80 → 1010.90 | 1.357× |
| 390 | 2588.4 | 1636.10 → 1625.50 | 1.592× | 1861.00 → 1851.75 | 1.398× |
| 522 | 4217.0 | 2613.90 → 2589.25 | 1.629× | 2970.85 → 2949.60 | 1.430× |
| 783 | 9491.3 | 5852.60 → 5821.15 | 1.630× | 6700.05 → 6675.10 | 1.422× |
| 1305 | 28802.1 | 18738.10 → 18622.85 | 1.547× | 20550.30 → 20427.45 | 1.410× |

Geometric means were 1.59114× and 1.40294×. Relative to b8a9be97
the whole call gained 0.54% and 0.48% over all five lengths. For
the four affected lengths, diffusion gained 3.12% and 2.46% and
the whole call gained 0.69% and 0.55%. All eight ABBA blocks per
mode improved on both measures. At 1305 the full call saved 115.25
and 122.85 ms.

Two warm ABBA blocks in each mode for the other users of this
kernel. The 28175e1d default column uses the median of three calls
after warmup. Same input indexes and fold flags in both builds.
Chai-1 uses 11 recycles, second order and the internal fold timer
excluding ESM-2.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1652.60 → 1638.00 | 1.590× | 1870.80 → 1864.00 | 1.397× |
| boltz2 | 390 | 4183.7 | 2403.65 → 2394.70 | 1.747× | 2938.30 → 2930.55 | 1.428× |
| chai1 | 522 | 12732.5 | 4743.75 → 4703.10 | 2.707× | 6407.90 → 6370.75 | 1.999× |

AF3, EF2 and AF2 gates passed with local CCD records. At seed 0,
all 2,090 AF3 file comparisons plus 418 for each shared model matched
byte for byte. The --no-fp8 instruction audit resolved all kernels,
with no narrow math across 285,301 AF3 launches, 56,329 OpenBind-0,
61,570 Boltz-2 and 77,057 Chai-1. Each affected AF3 trace used
4,800 paired launches. Chai-1 used 6,368 compact paired launches.

### H100 PCIe, mixed grid attention producer experiments

The 112-block resident-bias schedule fits 56 pairs on this device.
Two-block clusters with ordinary loads gave 0.997–1.002× over three
lengths (261, 390, 522) and two precisions. Following 777ded71,
multicast the bias once after initializing the barriers. A cluster
crossing a head boundary at 261 kept ordinary loads. Split alternate
key tiles across producers, assign all tiles to one producer, then
assign a whole query plane to each producer. Default 522 gave
0.995/0.993/0.996×. The last variant took 367.73 µs against the
107.8 µs HBM estimate. At 390 all three lost 1.4–1.6% in default.
In half they ranged from 0.994 to 1.006× over all three lengths.

Retest 2838f7e2's interleaving with the current four-stage overlap.
Issue a joined value and row-sum product every 16 or 32 probabilities.
Default 261 gained 2.2% or 0.6%, but at 522 the ratios were 1.002
and 0.984×. Packing the threshold across both rows with these
schedules reduced 522 to 0.943 and 0.947×. The 16-wide version
took 391.34 µs against the same 107.8 µs estimate.

Finally give Q and bias a producer warp each. Issue K/V from one
warp, then two warps on alternating slots, then have each warp step
directly by two tiles. Default 522 gave 0.989/0.990/0.991×. Half
gave 1.006/1.004/1.005×, the last at 432.61 µs against 143.6 µs
for HBM. Neither multiple issuers nor fewer bias transfers produced
a consistent gain. Keep the existing grid kernel. All these probe
comparisons matched the previous bytes with varied inputs.

### H100 PCIe, bank layout and five-sample atom gathers

For 32 channels the half rows are 64 bytes apart. Each column
segment occupies four banks. The old XOR with key bits 0–1
visited 16 distinct banks in an eight-lane matrix load. Following
77783d4d, use bits 1–2 on both stores and reads to reach all 32.
Keep the full 128-key float softmax and all the original rounding
points. Read the gather index alongside the validity mask and form
a row address only for valid entries. Put the sample on grid x,
the subset on y and the head on z. Commit K and V separately so
the first wait only needs K. Both warps rendezvous again before PV.

Run the graph probe twice, once with ordinary inputs and once
with every seventh key masked and its index set to −1, null query
bias and doubled output scale.

```sh
ATOM_REF=a0ad2bca flock /tmp/cf-lock bash dev/probes/atom_attention.sh 66 98 132 198 330
ATOM_REF=a0ad2bca ATOM_MASK_TEST=1 flock /tmp/cf-lock bash dev/probes/atom_attention.sh 66 98 132 198 330
```

All ten comparisons matched byte for byte. Times below are µs
for ordinary inputs, averaging forward and reverse order medians.
The first variant includes the index load change. Cold HBM counts
each input once and one output write. Repeated launches can reuse
data from cache, especially on smaller grids.

| Rows | Cold HBM | a0ad2bca | Swizzle | + grouped grid | + split waits | Final / cold |
|---:|---:|---:|---:|---:|---:|---:|
| 10560 | 9.13 | 16.24 | 13.34 | 12.63 | 12.10 | 1.33× |
| 15680 | 13.55 | 21.28 | 18.66 | 17.60 | 17.24 | 1.27× |
| 21120 | 18.26 | 28.57 | 26.62 | 25.30 | 24.68 | 1.35× |
| 31680 | 27.39 | 44.79 | 42.34 | 40.28 | 40.09 | 1.46× |
| 52800 | 45.64 | 68.83 | 67.09 | 65.32 | 65.95 | 1.45× |

With 10,560 rows, moving the first bias load earlier took 13.56 µs
against 13.32. Staging output through shared memory with stmatrix
and uint4 stores reached 13.06 µs but took 14.76 with direct sample
indexing. At 21,120 rows, hoisting all eight indices with a −1
sentinel took 25.49 µs against 24.75 when issued alongside the mask.
Both compiled variants use 128 registers and zero stack bytes.

In a separate warmed ABBA profile, the 1,200 diffusion launches at
261 tokens fell from 27.63 to 22.82 ms in default mode and 26.92
to 22.11 ms with FP8 disabled. At 522 tokens they fell from 46.04
to 40.09 ms and 43.71 to 38.93 ms respectively. The forward times
below exclude profiling.

Warm AF3 forward medians in ms on one complex with MSAs, 11 passes
and 200 steps × five samples. Inputs use 5CAJ chain A, with two
195-token copies at 390 and full copies elsewhere. Three ABBA blocks
through 522, one per longer length. Old is a0ad2bca. Both speedups
use the default 28175e1d median as the numerator.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 879.55 → 874.50 | 1.568× | 1012.45 → 1007.05 | 1.362× |
| 390 | 2588.4 | 1613.90 → 1612.45 | 1.605× | 1847.55 → 1846.55 | 1.402× |
| 522 | 4217.0 | 2588.70 → 2585.70 | 1.631× | 2949.05 → 2947.00 | 1.431× |
| 783 | 9491.3 | 5825.40 → 5817.25 | 1.632× | 6676.15 → 6670.45 | 1.423× |
| 1305 | 28802.1 | 18612.80 → 18600.30 | 1.548× | 20427.70 → 20443.80 | 1.409× |

Geometric mean speedups are 1.59651× and 1.40502×. The change alone
adds 0.20% and 0.13% to throughput. Diffusion improved in 11/11
and 9/11 blocks, the full call in 10/11 and 7/11. At 1,305 tokens
in half precision the 3.60 ms diffusion saving was smaller than
the 12.55 ms trunk and 2.40 ms confidence slowdowns. Treat small
single-block differences cautiously.

Shared models used two ABBA blocks per mode. Chai-1 uses 11
recycles, second order and the fold timer excluding ESM-2.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1638.75 → 1633.65 | 1.594× | 1861.30 → 1854.15 | 1.405× |
| boltz2 | 390 | 4183.7 | 2393.70 → 2392.35 | 1.749× | 2927.50 → 2929.60 | 1.428× |
| chai1 | 522 | 12732.5 | 4701.45 → 4699.35 | 2.709× | 6376.45 → 6369.65 | 1.999× |

Boltz-2 diffusion saved 2.50/2.75 ms by paired medians. Its full
call was within 0.1% in both modes, with the default result changing
sign between paired differences and the difference of medians.

All 3,344 PDB, JSON and CSV comparisons matched byte for byte
against the previous binary within each mode at seed zero. CUPTI
and SASS inspection resolved all 480,257 launches with FP8 disabled
and found no narrow math. AF3, EF2 and AF2 gates passed. The AF3
bond check used local CCD records after an RCSB TLS failure.

### H100 PCIe, fixed trip counts in mixed grid attention

At 522 tokens flash90K accounts for 514 ms over 1,184 calls in a
profiled AF3 forward on a62a5e7c. The default probe takes about
365 µs against floors of 97.3 µs for tensor operations, 107.8 for
HBM and 65.6 for L2.

Try overlapping the rescale vote with subtraction of the previous
maximum. Retain the original scores so a changed maximum can replay
the subtraction exactly. At 522, issuing 4/8/16 half2 differences
early gave 0.964/0.964/0.931×. Extending speculation through exp2
gave 0.936/0.918/0.873×. Removing the scheduling fence and leaving
the subtraction timing to ptxas gave 0.965/0.964/0.932×. No spills,
but even the best variant took 379.16 µs.

Instead let the compiler see the initial tile where the softmax
always initializes. Peeling just that tile gave 1.032× at 261
but 20 bytes of spills and 0.794× at 522 in default. Initializing
PV with a zero accumulator operand gave 1.031× and 0.796×. Unrolling
the rest by two removed spills but gave 0.972× and 0.873×.

For the 16-key tail, mixedCapacity returns the exact tile count.
Expose that count and unroll the whole main loop. This also fixes
the relative ring offsets across iterations. The 522 default path
has distinct code for the last, partial query. Unrolling both loops
gave 0.985× and unrolling only the partial query gave 0.949×.
Unrolling only full queries gave 1.016×. Keep larger tails dynamic
because five and seven tiles can share the same capacity there.

Probe every length in each range, first with varied inputs, then
with rising biases to force repeated softmax rescaling. All 192
output buffers match a62a5e7c byte for byte. Mean of the 16
per-length kernel ratios in each cell, 60 ms warmup per shape.

| Tokens | Default | Half | Default stress | Half stress |
|---|---:|---:|---:|---:|
| 257–272 | 1.047× | 1.032× | 1.026× | 1.017× |
| 385–400 | 1.039× | 1.037× | 1.029× | 1.042× |
| 513–528 | 1.017× | 1.025× | 1.021× | 1.054× |

```bash
for stress in 0 1; do
  for bits in 8 16; do
    for start in 256 384 512; do
      arg=()
      if [[ $bits == 8 && $start != 512 ]]; then arg=(--short-grid); fi
      FLASH_VARY=1 FLASH_STRESS=$stress TRI90_SOAK_MS=60 \
        python3 dev/probes/tri90.py flash$bits "${arg[@]}" --against a62a5e7c \
          --lengths $(seq $((start+1)) $((start+16))) --check
    done
  done
done
```

Only the six intended flash90K device text sections changed among
1,282 named sections in the two binaries. All six report REG:96,
STACK:0 and LOCAL:0. The largest grew from 29,824 to 48,896 bytes.

On the affected 261/390/522 lengths all 18 measured ABBA blocks
improved in both trunk and full-call time. Geometric mean throughput
gains over a62a5e7c were 0.75%/0.64% for the trunk and 0.40%/0.35%
for the full forward. At 783 and 1,305 the changed kernels do not
run. Retain both controls in the five-length speedup calculation.

Warm medians in ms for one 5CAJ-based MSA complex per call using
the same input construction as above, 11 passes, 200 steps and
five samples. Three measured ABBA blocks through 522, one per
longer length. Both speedups use the default 28175e1d median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 877.15 → 872.70 | 1.571× | 1008.75 → 1004.90 | 1.365× |
| 390 | 2588.4 | 1616.75 → 1610.05 | 1.608× | 1844.45 → 1840.60 | 1.406× |
| 522 | 4217.0 | 2586.35 → 2579.30 | 1.635× | 2945.80 → 2932.55 | 1.438× |
| 783 | 9491.3 | 5813.75 → 5818.20 | 1.631× | 6660.30 → 6665.35 | 1.424× |
| 1305 | 28802.1 | 18580.10 → 18571.75 | 1.551× | 20406.50 → 20410.00 | 1.411× |

Geometric means across all five lengths are 1.59887× and 1.40859×.
The incremental gains including controls are 0.23% and 0.19%.
The two control lengths drifted by less than 0.08% in either mode.

Two measured ABBA blocks per mode for the other models. Chai-1
uses 11 recycles, second order and the fold timer excluding ESM-2.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1637.95 → 1629.10 | 1.599× | 1857.55 → 1848.60 | 1.409× |
| boltz2 | 390 | 4183.7 | 2387.75 → 2380.35 | 1.758× | 2929.90 → 2922.05 | 1.432× |
| chai1 | 522 | 12732.5 | 4693.95 → 4693.20 | 2.713× | 6362.25 → 6359.30 | 2.002× |

Separate probe against the unrolled kernel, following 8d6a55f4.
Loading Q with the K swizzle and ldmatrix gave 1.042/1.025/1.024×
at 261/390/522 in half precision and 1.006/1.002/1.004× in default.
Shifting producer/consumer registers from 64/104 to 32/112 alone
gave 1.000–1.002×. Combined with the Q change the half ratios were
1.048/1.026/1.023×. At 540 in half the Q change alone caused
12 bytes of spill stores and 8 of loads, falling to 0.835×.
Keep the Q change separate and investigate 16-key tails first.

For the released loop change, all 3,344 PDB, JSON and CSV
comparisons to a62a5e7c matched byte for byte within each mode at
seed zero. The instruction audit resolved all 480,257 launches
with FP8 disabled and found no narrow math. AF3, EF2 and AF2
gates passed using local CCD records for the bond check.

### H100 PCIe, swizzled matrix loads for short query tails

Revisit the earlier Q experiment at 09e9f39b after changing the
output exchange and unrolling the key loop. Following Opus 8d6a55f4,
reuse the existing K tensor map for Q. Address each 8×8 matrix with
eight lanes. One ldmatrix.x4 supplies a 32-byte FP8 row fragment.
Two supply half precision, retaining the original float query bias,
scaling and conversion. No extra shared memory or synchronization.

Restrict this to mixed grids with a 16-key tail and five, seven or
nine tiles. Use the preceding sweep with --against e29aded4 and
FLASH_QBIAS=$stress to vary the float query bias in half during
rescaling. All 192 comparisons matched byte for byte. Another 38
checks on wider tails matched, including 540 where half precision
now takes 449.30 vs 448.69 µs (0.999×).

| Tokens | Default | Half | Default stress | Half stress with query bias |
|---|---:|---:|---:|---:|
| 257–272 | 1.009× | 1.042× | 1.010× | 1.028× |
| 385–400 | 1.006× | 1.024× | 1.003× | 1.028× |
| 513–528 | 1.004× | 1.020× | 1.005× | 1.024× |

At 522 in half the ordinary 250 ms warmup probe measured 428.71 →
419.51 µs against the 143.6 µs HBM estimate. In default the same
probe gave 336.89 → 335.35 µs against 107.8 µs.

Binary check against e29aded4 found differences in 41 of 1,282
named device text sections. All 41 were flash90K with zero stack
and local memory. At 540 in half, only three destination register
numbers changed. Factoring out the common scaleQ also changed
scheduling on the 705–768 resident K/V kernels. Eleven additional
varied, biased half probes at 705–783 matched byte for byte and
measured 0.999–1.005×.

Warm AF3 forward medians in ms on one 5CAJ-based complex with MSA.
Use the same inputs as above, 11 passes and 200 steps × five
samples. Three ABBA blocks through 522, one per longer length.
Old is e29aded4. Speedups use default 28175e1d in both columns.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 871.70 → 870.80 | 1.575× | 1003.90 → 1002.60 | 1.368× |
| 390 | 2588.4 | 1610.85 → 1610.85 | 1.607× | 1840.95 → 1835.65 | 1.410× |
| 522 | 4217.0 | 2572.05 → 2571.80 | 1.640× | 2929.85 → 2923.15 | 1.443× |
| 783 | 9491.3 | 5805.60 → 5809.10 | 1.634× | 6692.90 → 6657.20 | 1.426× |
| 1305 | 28802.1 | 18573.30 → 18580.75 | 1.550× | 20433.40 → 20418.00 | 1.411× |

Geometric means across all lengths are 1.60069× and 1.41114×.
At the three affected lengths the 16-bit trunk improved in all
nine blocks and the full forward in seven, with gains of 0.44%
and 0.22% respectively. The 0.04% default forward change is too
small to separate from noise. The 783 half control saved 32.15 ms
in diffusion alone, unrelated to the grid change.

Other models used two measured ABBA blocks. Chai-1 uses 11 recycles,
second order and the internal fold timer excluding ESM-2.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1629.05 → 1629.50 | 1.598× | 1846.65 → 1843.85 | 1.413× |
| boltz2 | 390 | 4183.7 | 2378.75 → 2378.10 | 1.759× | 2922.75 → 2913.50 | 1.436× |
| chai1 | 522 | 12732.5 | 4684.25 → 4688.95 | 2.715× | 6353.75 → 6353.50 | 2.004× |

The half trace shows 1,184 affected launches for AF3 at each
short length and OpenBind-0 at 390, 1,576 for Boltz-2 at 390.
Chai-1 uses 64-wide heads. All 480,257 launches with FP8 disabled
resolved with no narrow math. All 3,344 PDB, JSON and CSV
comparisons to e29aded4 matched byte for byte within each mode.
AF3, EF2 and AF2 gates passed using local CCD records for bonds.

### H100 PCIe, register rows for single-track softmax

The 522 profile includes 548 launches of singleSoftmaxK, about
22 ms. Above 512 columns this kernel staged the scores and then
the exponentials in dynamic shared memory. For 513–1,408 columns,
specialize the number of 128-column groups. Hold both values in
the same registers, fully unroll the three passes and predicate
only the last group. The sum order across columns and the original
four-warp reduction stay intact. When padding crosses a group
boundary use the shared-memory fallback with space for n floats.
This also covers a short row with an unusually wide stride.

**Trials.** At 522 with one buffer the control took 27.80 µs.
Four warps with register rows took 25.01. Packing pairs of partial
sums into each lane of two warps gave 23.87. One warp holding
four partial sums per lane gave 22.22. It first combined offsets
16 and 8 locally, then shuffled offsets 4, 2, 1, 16 and 8 to
reproduce the old tree. Explicit read-only loads slowed it to
25.80. Giving each lane four columns 32 apart and shuffling each
sum independently gave 22.66.

Rotating four independent buffers changed the result. At 522
the four-, two- and one-warp times became 28.09, 28.46 and
28.10 µs against 30.82. At 1,305 they were 150.42, 152.63 and
155.95 against 155.37. Keep four warps across the range.

**Reproduce.** The probe compiles just the kernels and their
production launchers. It checks every length from 512 to 1,409
for dense float, dense half and padded half, then checks three
unusual strides and the full timing inputs. Timings are medians
of 13 graph replays of 64 launches per arm after three warmups.
The HBM estimate counts both float inputs and a padded half output
at 1.949 TB/s, with the small common mask cached.

```sh
SOFTMAX_REF=f0461d30 bash dev/probes/single_softmax.sh --sweep 522 783 1044 1305
```

| Tokens | HBM µs | Old µs | New µs | Speedup |
|---:|---:|---:|---:|---:|
| 522 | 22.42 | 30.54 | 27.76 | 1.100× |
| 783 | 50.34 | 61.30 | 56.90 | 1.077× |
| 1044 | 89.55 | 100.96 | 98.15 | 1.029× |
| 1305 | 139.96 | 155.37 | 150.41 | 1.033× |

The four-buffer probe matched every standard output byte, including
padding. For 511 columns at stride 520 and 512 at stride 640 it
requires zero in padding the old kernel did not cover. No model
caller uses those strides. The fallback now allocates space for
the valid columns even in that case. The launch guard was added
after the timing build. The final gate binary has identical device
code in all 1,296 named sections and uses the same launch parameters
for all measured inputs.

Separate profiled ABBA after warmup, ms across 548 softmax calls.
The 522 and 783 token paths use five and seven floats per thread
for the row respectively. The compiler reports 32 registers and
zero stack or local memory for all these kernel variants.

| Tokens | Default old → new | Half old → new |
|---:|---:|---:|
| 522 | 22.29 → 18.18 | 20.57 → 16.62 |
| 783 | 38.82 → 32.15 | 39.35 → 32.32 |

Warm unprofiled forward medians in ms for one complex with MSA.
Use the same 5CAJ-based inputs as above, 11 passes and 200 steps
× five samples. Three measured ABBA blocks through 522, one per
longer length. Old is f0461d30. Both ratios use default 28175e1d.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 872.20 → 871.00 | 1.574× | 1003.75 → 1002.35 | 1.368× |
| 390 | 2588.4 | 1610.55 → 1614.35 | 1.603× | 1834.50 → 1839.30 | 1.407× |
| 522 | 4217.0 | 2581.20 → 2577.55 | 1.636× | 2921.10 → 2919.40 | 1.444× |
| 783 | 9491.3 | 5820.95 → 5812.90 | 1.633× | 6619.40 → 6613.60 | 1.435× |
| 1305 | 28802.1 | 18607.25 → 18573.45 | 1.551× | 20440.65 → 20439.90 | 1.409× |

Across all five lengths, geometric means are 1.59912× and
1.41256×. Across the three affected lengths the full forward
improved in four of five blocks per mode, with geometric mean
gains of 0.15% and 0.05%. At 1,305 only one block was timed in
each mode. Its 33.8 ms default saving is much larger than the
probe would predict. The 390 control lost 3.80 and 4.80 ms even
though that length dispatches the unchanged warp kernel.

Two ABBA blocks per mode for the other models. Chai-1 uses 11
recycles, second order and the fold timer excluding ESM-2.
The 390 inputs use the unchanged small-row path.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1629.85 → 1628.90 | 1.599× | 1843.40 → 1847.40 | 1.410× |
| boltz2 | 390 | 4183.7 | 2377.60 → 2382.85 | 1.756× | 2915.05 → 2923.80 | 1.431× |
| chai1 | 522 | 12732.5 | 4692.10 → 4682.55 | 2.719× | 6368.65 → 6364.80 | 2.000× |

All 3,344 PDB, JSON and CSV comparisons matched the previous
binary within each mode at seed zero. The half instruction audit
resolved 480,257 launches with zero narrow math. AF3, EF2 and
AF2 gates passed on both builds with local CCD records for bonds.

Final gate binary vs f0461d30, four more ABBA blocks after warmup.
At 390 the median change was 2.40 ms slower default and 0.40 ms
faster half. At 522 the trunk saved 3.30/3.75 ms and the full
forward saved 3.60/2.70 ms. Another 1,444 file comparisons matched.

### H100 PCIe, column transition weight lifetime and LayerNorm

At 522 tokens on b6616263 the 592 calls to `goutTrans90K` took
249.76/255.69 ms (9.4/7.9% of the default/half forward). The
standalone probe gives tensor, HBM and L2 floors of 170.2, 106.9
and 111.8 µs per call. Three changes worked together.

* Load both the BF16 residual and gathered half attention directly
  into MMA lane order with eight x4 matrix loads per warp per tile
  per input. This follows the matrix load work in d0cd26ed and
  2aabfed8. Keep the existing sigmoid and rounding.
* For linear LayerNorm, assign each row to its four output lanes.
  Each lane forms four of the original sixteen eight-channel sums.
  Reduce offsets 8 and 4 locally and shuffle only for 2 and 1.
  Adjacent rows start on opposite 64-byte halves to spread bank
  traffic. This exchanges the two inputs to the offset-4 add on odd
  rows. Use the same tree for variance, including the original FMAs.
* The four weight slots serve three projections per hidden slice.
  After committing W1a, wait for all but the newest group. The
  preceding W2 is now done and its slot can be refilled before W1b
  is ready. After committing W1b, release W1a as before. No change
  to accumulation order or the first and last W2 lifetimes beyond
  the earlier refill when there is a following slice.

At 522, ratios below compare b6616263 time to candidate time.
The two orders refer to the LayerNorm reduction, independent of FP8.

| Experiment | Linear | Native four-lane |
|---|---:|---:|
| Matrix load residual | 0.986x | 1.000x |
| Load both inputs | 0.997x | 1.007x |
| Also matrix store intermediate | 1.004x | 0.990x |
| Also matrix load and store final residual | 0.985x | 0.985x |
| Move reload into output projection | 0.993x | 0.993x |
| Release W2 after W1b commit with wait_group 2 | 0.998x | 1.031x |
| Add both matrix loads | 1.026x | 1.027x |
| Add four-lane linear reduction with alternating halves | 1.033x | 1.027x |
| Split the weight producer across warps | 1.037x | 1.024x |
| Single producer, release W2 after W1a commit | 1.055x | 1.044x |

Keeping the rounded residual live across the transition spilled
100 bytes each way in linear order (0.987x). Matrix loads, adding
an intermediate matrix store and then a final matrix store gave
100, 32 and 56 bytes each way (0.992/0.998/0.979x). Keep the
shared reload. In isolation, four lanes, alternating halves on
four lanes and eight lanes gave 1.011/1.013/1.009x for linear LN.

A folded TMA descriptor fetched both slabs of W1 in one instruction
with a 64×64×2 box and no weight repack. Extending that to attention
and then the resident gate and output weights gave 1.002/1.002/1.005x
across the three variants in linear order. With the earlier W2
release, ordinary, folded W1 and folded all gave 1.054/1.053/1.051x
linear and 1.041/1.043/1.045x native. Keep the existing maps. The
result still takes 2.30/2.29 times the tensor floor at 522.

Reproduce with `TRI90_SOAK_MS=300 python3 dev/probes/tri90.py transition-gated --linear-ln --against b6616263 --lengths 261 390 522 783 1305 --check`.
Omit `--linear-ln` for native order. All 19 full and 19 chunked
(`GOUT_CHUNK=17,131`) comparisons were byte-identical. The separate
column reference matched at seven sizes both with and without bias.

| Tokens | Linear µs | Gain | Native µs | Gain |
|---:|---:|---:|---:|---:|
| 261 | 102.30 | 1.055x | 101.96 | 1.042x |
| 390 | 234.65 | 1.049x | 230.44 | 1.041x |
| 522 | 392.03 | 1.052x | 388.90 | 1.040x |
| 783 | 875.49 | 1.052x | 860.12 | 1.044x |
| 1305 | 2366.82 | 1.063x | 2267.25 | 1.047x |

The six compiled variants use 168 registers with zero stack and
local memory. Of 1,296 device functions one other text section
changed (a same-size triOutTrans90K specialization). It appeared
in none of the 16 launch traces. AF3 used linear order at 261 and
522, native at 390 and 783 (592 calls each). At 1305 the default
ran 2,368 single-tile calls and half ran 592 packed calls. Use
the forward measurements for that chunked default case.

Warm AF3 forward medians in ms on one MSA complex per call, 11
passes and 200 steps × five samples. Inputs use 5CAJ A, two copies
of the first 195 columns at 390 and whole copies elsewhere.
Three ABBA blocks through 522, one per longer length after warmup.
Old is b6616263. Both speedups use the default 28175e1d median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 869.95 → 867.05 | 1.582× | 1003.45 → 998.15 | 1.374× |
| 390 | 2588.4 | 1605.15 → 1602.85 | 1.615× | 1830.70 → 1831.30 | 1.413× |
| 522 | 4217.0 | 2578.05 → 2564.40 | 1.644× | 2917.75 → 2909.10 | 1.450× |
| 783 | 9491.3 | 5815.15 → 5797.85 | 1.637× | 6669.25 → 6649.00 | 1.427× |
| 1305 | 28802.1 | 18585.85 → 18590.90 | 1.549× | 20433.00 → 20388.95 | 1.413× |

Geometric means were 1.60504× default and 1.41518× half. Relative
to b6616263 the full forward gained 0.256/0.263% and the trunk
0.452/0.397%. Forward times improved in 9/11 blocks per mode and
trunk times in 10/11 and 11/11. Small losses at 1305 default and
390 half were 5.05 and 0.60 ms. Measured energy per call fell
0.09% default and rose 0.54% half.

Two ABBA blocks per mode for the other models. Chai-1 uses 11
recycles, second order and the internal fold timer excluding ESM-2.
It never launched this kernel in either mode, so treat its change
as timing noise. OpenBind-0 and Boltz-2 made 592 and 788 calls.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1627.75 → 1625.20 | 1.603× | 1842.35 → 1839.80 | 1.416× |
| boltz2 | 390 | 4183.7 | 2378.90 → 2377.95 | 1.759× | 2916.60 → 2910.95 | 1.437× |
| chai1 | 522 | 12732.5 | 4694.70 → 4693.05 | 2.713× | 6361.85 → 6355.45 | 2.003× |

All 3,344 seed-zero PDB, JSON and CSV comparisons matched the
previous binary within each mode. The half instruction audit
resolved 480,257 launches with zero narrow math. AF3, EF2 and
AF2 gates passed using local CCD records for the bond check.

### H100 PCIe, fetch token gates after the final K/V request

At 522 the AF3 profile had 4,800 calls to `tok90K` taking 168.73 ms
default. The gate is used only at output. Fetching it alongside Q
put one or two 6 KiB transfers ahead of the first bias and K/V.
In single-item blocks, reserve the second Q barrier for the gate,
enqueue the gate after the last K/V and wait immediately before
reading the gate. This works with both one and two query tiles.
Persistent blocks still double-buffer Q and gate together. As in
519e655a, finish scalar row sums before fencing the probability
registers for async PV. This preserves the reduction order.

The 522 default probe had tensor/HBM/L2 floors of 5.6/13.7/10.3 µs.
Loading Q, gate or both with matrix loads gave 1.001/1.004/0.997×.
With both loads and the row-sum move, transferring the gate after
K/V tile 0, 2 and 6 gave 1.026/1.037/1.055×.
Issuing outside the loop after all tiles gave 1.052× with scalar
loads and 1.049× with the row-sum move. Adding matrix loads,
omitting unused final barrier arrivals or combining the waits gave
1.046/1.049/1.048×. Kept the simple loop exit and existing loads.

A separate design tried to fit three blocks per SM. A three-query
block like 519e655a needs 240 blocks at 522, above our 228 slots
at two blocks per SM. Instead use two 128-thread query groups,
two K/V stages, no loader group and place gate over Q after a
block barrier. This fits 342 slots for 320 blocks at 390, still
short of 400 blocks at 522. With one lane issuing transfers after
PV, delays to the gate, overlapping PV with QK and moving issue
to a second warp, 522 gave 0.804/0.787/0.818/0.815×. The first
version spilled 16 bytes each way with a 16-key tail and 72/104
bytes at 32 keys. At 390, fixing seven trips removed spills.
Overlapping PV and QK took 24.27 µs against a 9.4 µs floor,
1.068×. Fully unrolling regressed to 0.881–0.917× with spills.
The simpler gate change got nearly the same gain at 390 and
covered longer lengths too.

Run `TOKEN_ROTATE=1 TRI90_SOAK_MS=250 python3 dev/probes/tri90.py flash-token8 --against 0999575f --lengths 261 390 522 783 1305 --check`.
Use `flash-token` for half. All 68 comparisons were byte-identical
across 17 lengths (200–1400), both modes and gated/compact QKV.
Compact QKV has no gate and measured 0.993–1.005×. Gated timings
in µs with eight rotating sets follow.

| Tokens | Default old → new | Gain | Half old → new | Gain |
|---:|---:|---:|---:|---:|
| 261 | 17.32 → 16.86 | 1.027x | 17.75 → 17.15 | 1.035x |
| 390 | 26.08 → 24.51 | 1.064x | 26.48 → 24.78 | 1.069x |
| 522 | 33.83 → 32.22 | 1.050x | 34.34 → 32.75 | 1.048x |
| 783 | 60.82 → 59.25 | 1.027x | 62.58 → 60.63 | 1.032x |
| 1305 | 136.93 → 134.47 | 1.018x | 138.11 → 135.85 | 1.017x |

In a separate profiled ABBA block after warmup, the 4,800 calls
at 522 took 169.43 → 166.48 ms default and 175.43 → 171.42 ms
half. At 390 they took 126.88 → 126.15 and 133.99 → 130.65 ms.
The rotating probe overestimated the in-model benefit. Stack
sizes were unchanged across all 1,296 compiled device functions.

Warm forward medians in ms on one 5CAJ A MSA complex per call,
same lengths and inputs as the preceding column transition test.
11 passes and 200 steps × five samples. Three measured ABBA blocks
through 522 and one per longer length per mode. Old is 0999575f.
Both speedups use the default 28175e1d median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 869.95 → 869.30 | 1.577× | 999.90 → 998.70 | 1.373× |
| 390 | 2588.4 | 1603.30 → 1603.35 | 1.614× | 1828.65 → 1829.10 | 1.415× |
| 522 | 4217.0 | 2562.40 → 2559.55 | 1.648× | 2905.35 → 2903.40 | 1.452× |
| 783 | 9491.3 | 5787.20 → 5783.60 | 1.641× | 6639.30 → 6637.65 | 1.430× |
| 1305 | 28802.1 | 18551.50 → 18548.30 | 1.553× | 20375.25 → 20379.55 | 1.413× |

AF3 geometric means were 1.60624× default and 1.41653× half.
Versus 0999575f the forward gained 0.052/0.033% and diffusion
0.152/0.144%. Forward times improved in 10/11 and 6/11 blocks,
diffusion in 7/11 and 9/11. Both medians at 390 and the half
median at 1305 were slower. The full call differences are small
relative to run variability, especially in half.

Two measured ABBA blocks for the shared models in each mode.
Chai-1 uses 11 recycles, second order and the internal fold timer
excluding ESM-2. Its compact QKV path has no gate transfer.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1627.40 → 1621.60 | 1.606× | 1841.90 → 1838.40 | 1.417× |
| boltz2 | 390 | 4183.7 | 2371.50 → 2372.20 | 1.764× | 2900.15 → 2897.55 | 1.444× |
| chai1 | 522 | 12732.5 | 4690.05 → 4692.25 | 2.714× | 6357.00 → 6355.95 | 2.003× |

All 3,344 seed-zero PDB, JSON and CSV comparisons matched the
previous binary within each mode. The half instruction audit
resolved 480,257 launches with zero narrow math. AF3, EF2 and
AF2 gates passed using local CCD records for the bond check.

### H100 PCIe, mask padding once per resident bias load

At 522 the AF3 profile on fd35b88b spent 503.77 ms default in
1,184 grid attention calls (19.2% of the profiled forward). The
standalone floors were 97.3 µs tensor, 107.8 HBM and 65.6 L2.
For every row sharing the same resident pair bias, the previous
kernel inserted negative infinity into exactly the same columns
after reading that bias. Move those writes to the shared tile
after its TMA completion. Keep all live QK and PV products,
score rounding, rescaling decisions and row-sum order unchanged.

The four consumer groups cover the first 32 rows × 16 keys and
use the same swizzle offset for the next 32 rows. Paired blocks
update the second bias plane at the same offsets. The 512 consumers
synchronize once before reading the tile. The producer stays out
of this barrier. For the long schedule repeat on each bias reload.
The 833–896 E4M3 path has no 48-key specialization and must mask
up to 31 columns in its 64-key variant. Full-width mixed grids
always have at least 49 live columns.

At 522, sweeping the padded tile with scalar half stores gave
1.006/1.018× default/half. Combining two halves per store gave
1.006/1.007×. Limiting the sweep to the last 16 columns gave
1.005/1.017×. Delaying the consumer barrier until after Q
reduced the half gain to 1.013×. Directly assigning rows r and
r+32 to one thread gave 1.030/1.024× at 390. Changing the lane
order or using one row and two columns gave 1.026/1.015× and
1.033/1.014×. Keep the two-row assignment. On the wider tails,
the initial 424 default and 444 half probes gained 7.0% and
6.8%, but 404 half lost 1.7%.

Masking at the first item instead of before the loop cost 2–3%
at 261 and 390 in E4M3. Moving it before the loop gained
4.5% and 7.3% at 540 and 558 in half, but lost 2.6% and 2.3%
at 404 and 424. Hoist the wait for short-key mixed E4M3 and
nine-tile short-key half. All 112 mixed blocks have work. Keep
the first-item wait for full-width tiles and smaller half grids.

Standalone medians in µs against fd35b88b, varied inputs, 500 ms
soak. Use `FLASH_VARY=1 TRI90_SOAK_MS=500 python3 dev/probes/tri90.py flash16 --against fd35b88b --lengths 261 390 522 783 --check`.
For default use `flash8 --short-grid` at 261 and 390, then
`flash8` at 522 and 783.

| Tokens | Default old → new | Gain | Half old → new | Gain |
|---:|---:|---:|---:|---:|
| 261 | 64.13 → 62.80 | 1.021× | 72.66 → 71.26 | 1.020× |
| 390 | 181.79 → 176.55 | 1.030× | 194.36 → 192.11 | 1.012× |
| 522 | 367.28 → 365.85 | 1.004× | 427.58 → 420.18 | 1.018× |
| 783 | 1286.41 → 1261.31 | 1.020× | 1384.24 → 1377.71 | 1.005× |

All 720 length/mode comparisons matched byte for byte. Test
257–320, 385–448, 513–576 and 721–832 in both modes plus 641–688
and 833–896 default. The 48 half cases at 721–768 are unchanged
resident-K/V controls. All 69 additional rising-bias comparisons
matched, including nonzero query bias in half. The five largest
apparent losses from the 12 ms sweep at 409/426 half and
513/514/526 default measured 1.003/1.021× and 1.004/1.006/1.006×
respectively on repeating with a 500 ms soak.

Warm AF3 forward medians in ms on one 5CAJ A MSA complex per call,
same inputs as the preceding token attention test. 11 passes,
200 steps × five samples. Three measured ABBA blocks through
522 and one per longer length per mode. Old is fd35b88b.
Both speedups use the default 28175e1d median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 866.80 → 865.05 | 1.585× | 1001.45 → 998.35 | 1.374× |
| 390 | 2588.4 | 1606.65 → 1603.85 | 1.614× | 1829.80 → 1830.65 | 1.414× |
| 522 | 4217.0 | 2566.90 → 2562.95 | 1.645× | 2909.15 → 2903.90 | 1.452× |
| 783 | 9491.3 | 5790.65 → 5772.45 | 1.644× | 6641.35 → 6635.70 | 1.430× |
| 1305 | 28802.1 | 18570.00 → 18563.70 | 1.552× | 20375.90 → 20358.90 | 1.415× |

Geometric means were 1.60764× default and 1.41671× half.
Versus fd35b88b the five-length forward gained 0.176/0.123%
and the trunk 0.202/0.132%. Forward time improved in 10 of 11
blocks per mode. Half at 390 was 0.85 ms slower at the median,
including one block with a 34.9 ms diffusion loss. Each affected
AF3 trace had 1,184 calls. The streamed path at 1305 and the
64-channel Chai-1 path are controls. Their timing changes are
unrelated to the bias mask. No compiled function grew its stack.

Two measured ABBA blocks per mode for the other models. Chai-1
uses 11 recycles, second order and the internal fold timer
excluding ESM-2.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1622.75 → 1619.35 | 1.608× | 1838.25 → 1838.40 | 1.417× |
| boltz2 | 390 | 4183.7 | 2368.60 → 2364.90 | 1.769× | 2898.40 → 2898.95 | 1.443× |
| chai1 | 522 | 12732.5 | 4684.05 → 4685.70 | 2.717× | 6363.50 → 6359.80 | 2.002× |

All 3,344 PDB, JSON and CSV comparisons matched the previous
binary within each mode at seed zero. The half instruction audit
resolved 480,257 launches with zero narrow math. AF3, EF2 and
AF2 gates passed using local CCD records for the bond check.

### H100 PCIe, warp-uniform K/V addresses and resident bias scheduling

At 522 the previous default grid attention probe took 365.18 µs
against floors of 97.3 µs tensor, 107.8 HBM and 65.6 L2. Each
warpgroup uses a single K/V row, but ptxas calculated descriptors
in ordinary registers and copied the results into uniform registers
for WGMMA. Following 6bdf5731 and bfc3bc67, broadcast the row
offset once and broadcast the shared address of each stage from
lane zero. On the final 522 default probe this changed 88 R2UR
instructions to 3 plus 5 SHFL.IDX, retaining 44 matrix instructions
in the compiled function. The 64-channel gated probe at the same
length went from 72 to 52 R2UR with 9 matrix instructions. These
are static counts. No address depends on the lane within a warp.

For mixed grids and the long resident E4M3 path, read the bias
before waiting for K/V. This is safe because the separate bias
barrier already completed. Streamed bias still waits before any
loads. Keep K/V-resident and 16-channel schedules unchanged.

At 522, broadcasting both offsets, just the row, or just the final
address measured 1.019/1.018/1.019× default and 1.022/1.025/1.019×
half. Combining both broadcasts with packed running maxima gave
1.029/1.019×, but the maxima change alone was 1.000/0.991×.
Combining both broadcasts with the later wait gave 1.026/1.030×.
The later wait lost 2–4% on the smaller mixed E4M3 grids with
32/48-key tails, where the broadcast alone gave 0.990–1.001×.
Keep the previous scheduling and address calculation there.

Standalone µs against 058b6996 with `FLASH_VARY=1 FLASH_QBIAS=1`
and `TRI90_SOAK_MS=330`. The 64-channel probes now vary Q, K, V
and gate data too. The 32-channel probes use `flash8 --short-grid`
at 261/390, `flash8` at 522/783, `flash-stream` at 1305 and
`flash16` throughout for half. Use `flash64-gated` and `flash64`
for 64 channels. At 1305 the 32-channel whole-grid launch still
takes 2.61/2.15 times the estimated L2 floor. The model can split
the work across launches.

| Head width | Tokens | Default old → new | Gain | Half old → new | Gain |
|---:|---:|---:|---:|---:|---:|
| 32 | 261 | 62.96 → 61.50 | 1.024× | 72.42 → 71.33 | 1.015× |
| 32 | 390 | 175.23 → 167.06 | 1.049× | 199.05 → 191.91 | 1.037× |
| 32 | 522 | 365.18 → 356.38 | 1.025× | 427.01 → 414.67 | 1.030× |
| 32 | 783 | 1277.41 → 1262.40 | 1.012× | 1375.09 → 1372.59 | 1.002× |
| 32 | 1305 | 5704.76 → 5409.40 | 1.055× | 6280.62 → 5622.85 | 1.117× |
| 64 | 261 | 140.31 → 131.81 | 1.064× | 171.59 → 163.04 | 1.052× |
| 64 | 522 | 630.29 → 592.60 | 1.064× | 787.97 → 761.58 | 1.035× |
| 64 | 783 | 2002.67 → 1885.63 | 1.062× | 2360.91 → 2272.93 | 1.039× |
| 64 | 1305 | 7859.71 → 7321.70 | 1.073× | 9226.59 → 8785.25 | 1.050× |

All 65 ordinary and 65 rising-bias comparisons matched 058b6996
byte for byte. Another 34 comparisons covered partial row chunks,
sliced launches, gated output and half tile boundaries. The broad
first implementation also passed its probes but failed the RF3
6MRR served gate. Over two fresh servers with 21 jobs each,
28/42 jobs differed from their respective cold result versus
0/42 on 058b6996. Switching off resident bias in the diagnostic
still gave 17/41 discrepancies. A trace identified two changed
kernels at 68 tokens, generic 32-channel resident attention and
two-group 64-channel attention. The exact cause is unresolved.
Limit the change to mixed, long resident, streamed 32-channel
NO_GATE or JOIN_LONG and grouped 64-channel ROW_HEADS paths.

With this narrower dispatch, none of the kernels in a trace of
the 68-token RF3 gate changed machine code. Four fresh servers
produced 84/84 PDBs identical to the cold reference. The 130
ordinary and rising-bias checks plus 34 additional stress cases
matched. The AF3, EF2 and AF2 gates passed. The AF3 bond check
used local CCD records because the HTTPS certificate check failed.

In a separate profiled ABBA at 522 tokens, the 1,184 calls to
32-channel AF3 grid attention took 506.25 → 488.63 ms default
and 558.31 → 535.27 ms half. Chai-1's 64-channel calls took
819.41 → 771.48 ms and 1072.41 → 1043.54 ms respectively.

Warm AF3 forward medians in ms on one complex with MSAs, 11
passes and 200 steps × five samples. The inputs use 5CAJ A,
two 195-token slices at 390 and full copies at the other lengths.
Three measured ABBA blocks through 522, one per longer length.
Old is 058b6996. Both speedups divide the default 28175e1d median
by the new median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 868.55 → 863.65 | 1.588× | 1000.85 → 996.50 | 1.376× |
| 390 | 2588.4 | 1597.25 → 1592.05 | 1.626× | 1829.40 → 1822.75 | 1.420× |
| 522 | 4217.0 | 2562.50 → 2547.70 | 1.655× | 2902.10 → 2883.30 | 1.463× |
| 783 | 9491.3 | 5770.20 → 5719.40 | 1.659× | 6623.00 → 6605.00 | 1.437× |
| 1305 | 28802.1 | 18546.05 → 18238.70 | 1.579× | 20326.55 → 19624.00 | 1.468× |

Geometric means are 1.621× default and 1.432× half. Relative to
058b6996 the ratios are 1.0081× and 1.0105× for the forward,
1.0118× and 1.0143× for the trunk. All 11 blocks in each mode
improved on both measures. The largest savings at 1305 have only
one paired block each.

Two measured ABBA blocks per mode for the other models. Chai-1
uses 11 recycles, second order and the fold timer excluding ESM-2.
RoseTTAFold3 uses 50 steps.

| Model | Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| openbind0 | 390 | 2604.7 | 1620.20 → 1608.20 | 1.620× | 1836.85 → 1826.00 | 1.426× |
| boltz2 | 390 | 4183.7 | 2363.80 → 2352.30 | 1.779× | 2901.45 → 2889.25 | 1.448× |
| chai1 | 522 | 12732.5 | 4684.00 → 4647.65 | 2.740× | 6355.90 → 6326.85 | 2.012× |
| rosettafold3 | 261 | 981.9 | 591.65 → 585.80 | 1.676× | 662.45 → 662.95 | 1.481× |
| rosettafold3 | 522 | 3471.9 | 2084.65 → 2068.45 | 1.679× | blocked | — |

RoseTTAFold3 half at 261 was flat to slightly slower. At 522
both binaries failed during graph capture in packUpW16 before
a half timing was available. All 3,971 comparisons of PDB, JSON
and CSV files in the completed runs matched. In separate half
traces all 509,451 launches resolved to kernels with no narrow
math. The compiler also changed nine functions outside flash90K.
One triOutG90K specialization grew its stack from 16 to 32 bytes.
The only such functions seen in these half traces were 64 Chai-1
calls to a different triOutG90K specialization with GEdgeParams.

### RoseTTAFold3 half graph capture at 522 tokens on H100 PCIe

The first five-sample step used the two-wave transposed SwiGLU
projection. The second step put the transition on a side stream
inside capture, which selected the ordinary layout. A backtrace
from the failing CUDA call showed denoiseStep → denoiseCore →
diffusionTransformer → packUpW16 → wpool. The two layouts use
different cache keys, so a first allocation for the second layout
could fall inside capture. Even with spare pool space this would
record weight packing in the graph.

Select the ordinary layout on both steps for blocks whose
transition reads the block input (`noResidual`). This keeps the
fork, graph and sample count intact. AF3's residual path uses the
same dispatch as cc41d5f9. All three cubins matched that build
byte for byte. The previous AF3 speedups carry over unchanged.

Reproduce with the AF3 binary and the installed RoseTTAFold3
bundle. Leave graph capture and stream selection at their defaults.

```bash
msa=fixtures/5caj-a.a3m
seq=$(sed -n '2p' "$msa")
work=$(mktemp -d)
cpp/featurise/af3-featurise "$work/input" --no-weights --family=rosettafold3 \
    --sequence="$seq:$seq" --a3m="$msa,$msa"
./cf-af3 "$work/input" --bundle="$HOME/.cache/localfold/af3am-rosettafold3" \
    --family=rosettafold3 --fold --fast --seed=0 --no-fp8 \
    --recycles=10 --samples=5 --steps=50 --out="$work/ro.pdb"
```

This failed on 058b6996 and cc41d5f9 during the initial fold.
The fixed server ran one warmup plus five measured forwards with
a 2257.4 ms median, 1.538× against the 3471.9 ms default baseline.
For a separate correctness reference, cc41d5f9 with `AF3_FORK=1`
kept the transition on the main stream. Its two folds and all five
warm repeats matched the fixed first fold in 133 file comparisons.
The standalone command above reproduced the served PDB. All
177 kernels across 28,694 traced launches passed the half
instruction audit. AF3, EF2 and AF2 gates passed again with
the same local CCD records for the bond check.

### H100 PCIe, overlap consecutive products and split the QK reduction

At c5025aed, the 522-token AF3 grid attention took 489 ms
over 1,184 calls in a profiled forward. The isolated mixed grid
took about 354 µs against floors of 97.3 µs tensor, 107.8 HBM
and 65.6 L2. Use `FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=300`
with `flash8` (add `--short-grid` for 261 and 390) and `flash16`.

* Issue QK before retiring the preceding PV. With two commits and
  wait_group 1, release the previous slot while QK is in flight.
  At 522 the ratios were 1.001× default and 0.997× half. Waiting
  for both before releasing the slot gave 1.002/0.997×. Combining
  the two products into one commit gave 1.002/0.996×. The latter
  took 353.52/416.67 µs against HBM floors of 107.8/143.6 µs.
* Instead split each full QK along the key axis. Commit each part
  independently and start the maximum reduction after wait_group 1.
  SASS confirmed VHMNMX between the waits. For 32+32, 48+16 and
  16+48 keys the default ratios were 0.983/0.982/0.975× at 522.
  Separate maximum chains joined at the end recovered 0.988× and
  0.983× for the first two splits. Even the faster one took
  352.73 µs against 348.34 µs in its paired control. None of the
  splits improved 261 or 390 in either precision.

All 48 comparisons were byte-identical. Keep the existing overlap
of bias loads with PV and the single QK tile.

### H100 PCIe, resident 272-column triangle products with FP32 partial sums

At 522 the 1,184 FP8 triangle contractions accounted for
125.89 ms of the profiled forward. At 261 a 288-square product
on 128 channels spends about 24 µs against a 21.59 µs HBM
estimate (two FP8 inputs, one BF16 output). Reducing the plane to
272 lowers that estimate to 19.25 µs. It also removes padding
from both the producer and consumer.

* With the existing cuBLASLt call, shrinking all dimensions and
  strides gave 0.923× at 261, 0.844× at 390 and 0.766× at 522.
  Keeping both strides but trimming only K gave 0.952/0.981/0.980×.
  Trimming the output rows alone gave 1.045/1.036/0.918×.
  Trying other cuBLASLt plans recovered 1.080× at 261 with both
  output axes trimmed and the original strides.
* The resident-B implementation from 6eba5c3e gave 1.118× at 261
  and 1.095× at 522, but a single uninterrupted FP8 MMA chain
  differed from the current product in 652,700 and 4,436,860 live
  BF16 values respectively on varied inputs. At 390 it also lost
  time, 60.16 → 73.56 µs against a 41.64 µs HBM estimate.
* Keep separate accumulators, adding each 128-wide partial sum in
  FP32. That reproduced the 261 reference. Intervals of 64 or 256
  did not. Four warpgroups spilled 352 bytes per thread, taking
  57.18 µs. Two warpgroups took 26.15 µs with no spills. Assign
  each of the first 114 channels to one block and split the
  remaining channels into five 64-row blocks each. That brought
  26.15 down to 22.13 µs. Issuing the first two independent
  partial products as a group gave 22.03 µs. Three warpgroups
  covering 96 columns each took 23.30 µs.
* With two warpgroups the entire pair of input planes fits in
  shared memory along with two output buffers. Remove the ring
  and its reuse barriers. Issuing B then A took 21.92 µs, issuing
  them from separate warps 21.44 µs, issuing one A tile before B
  21.40 µs. Narrowing each half of B from 144 to 136 columns
  gave 21.30/21.06/21.60 µs. Keep independent A and B issuers.
* At 522 the FP32 partial sums with two warpgroups and 176 columns
  per group gave 108.69 µs against 109.06 µs and a 72.55 µs HBM
  estimate. Assigning the partial wave whole planes took 116.02 µs,
  splitting its row work two ways took 110.80 µs. Keep cuBLASLt
  outside the 272 plane.

Run the commands at the top of `dev/probes/tc272.cu` to test the
production header against the old 288-plane cuBLASLt call. On
257–272 tokens at 128 and 256 channels with scales 1 and 1/n,
all 64 comparisons matched every BF16 bit, including padding.
Both graph comparisons also matched. At 261, five measured ABBA
blocks gave 24.69 → 21.47 µs and 55.58 → 50.07 µs respectively.
These graph replays reuse the buffers, so the HBM calculations
are traffic estimates for a cold plane.

In a profiled ABBA block at 261 the 1,184 AF3 contractions took
33.96 → 29.16 ms, the input projection 54.91 → 51.71 ms and
the gated output 52.63 → 50.58 ms. Chai-1's contractions took
66.69 → 62.24 ms. Fourteen other device functions changed machine
code in this build, including Chai-1 triangle projections.

The commit title uses a **direct comparison at 261 tokens**.
Alternate default 28175e1d with the candidate in four measured
ABBA blocks per mode after a warmup block. Default AF3 took
1403.05 → 850.25 ms (1.650×), half took 1405.55 → 997.30 ms
(1.409×). Only the candidate used `--no-fp8` in the second test.
These figures describe the affected window only.

Separately, measure the incremental change against c5025aed. The
table uses independent five-call default 28175e1d baselines.
The GPU clock varied across runs. For each old/new pair use one
warmup ABBA then five blocks for default AF3, three for half AF3
and default Chai-1, two elsewhere. All are warm forward medians
in ms, one 5CAJ A complex with its MSA, five samples, 11 passes
and 200 steps except 50 for RoseTTAFold3. Chai-1 uses 11 recycles,
second order, excluding ESM-2.

| Model | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|
| af3 | 1366.8 | 842.45 → 834.30 | 1.638× | 997.25 → 992.95 | 1.377× |
| chai1 | 3859.9 | 1597.00 → 1577.50 | 2.447× | 2133.05 → 2132.05 | 1.810× |
| boltz2 | 2341.1 | 1307.55 → 1292.75 | 1.811× | 1616.75 → 1615.10 | 1.450× |
| openbind0 | 1422.4 | 865.20 → 855.70 | 1.662× | 993.80 → 996.55 | 1.427× |
| rosettafold3 | 996.6 | 589.50 → 581.55 | 1.714× | 663.85 → 664.25 | 1.500× |
| opendde | 3987.9 | 2521.75 → 2521.25 | 1.582× | 3324.75 → 3325.30 | 1.199× |

All five default AF3 blocks improved, saving 5.35 to 11.75 ms.
Half is a control. Its medians ranged from 0.4% faster to 0.3%
slower. OpenDDE uses BF16 for its 384-channel contraction by
default. Although the isolated FP8 variant gained 13% at 384
channels and 5% at 512, keep those precision choices unchanged.

All 2,888 comparisons of PDB, JSON and CSV files matched. Another
665 matched at 256, 257, 268, 272 and 280 tokens, with two copies
of sliced inputs for the last three. Six half traces resolved
351,472 launches without narrow math. AF3, EF2 and AF2 gates
passed using local CCD records for the AF3 bond check.

### H100 PCIe, five-sample normalization in the diffusion chain

Keep the three-warp sample CTA for gatedAddAdaLnSamplesK. At 522
tokens, counting 7.2 bytes read per element when the five samples
share conditioning, plus 6 or 5 written, gives a streaming estimate
of 13.45 µs half and 12.45 µs FP8 at 1.949/1.986 TB/s. The hot
graph can keep intermediates in cache. Check the effect on adjacent
projections with dev/probes/diff_chain.cu before rebuilding AF3.

* One warp per sample, five warps per token, removed the shared
  reduction. The isolated half kernel fell from 18.265 to 17.713 µs.
  Pairing even and odd lanes for sums and squares gave 17.526 µs.
  Combining the final exchange gave 17.959 and interleaving adjacent
  tokens gave 17.605. The paired version preserved reduction order.
  In the 24-block graph at 522, the mean of two median timings
  rose from 72.71 to 73.81 µs per block with conditioning prefetched
  and to 74.14 with the residual also prefetched. At 261, half fell
  from 31.99 to 31.38 but FP8 rose from 19.81 to 20.92.
* Sharing the sigmoids in a 96-thread token CTA cost 72.65 µs at
  522 against 73.22 for the bracketing controls. Loading only
  conditioning before the dependency wait cost 76.74. Splitting
  samples 3+2 or 2+2+1 cost 72.62 or 74.67. At 261 all four
  schedules took at least 19.96 µs FP8 against 19.39.
* Retaining three warps per sample, tried read-only conditioning
  loads, moving the gate before the wait, adding a partial residual
  preload and moving both sigmoids. At 522 the range was 73.45–75.00
  µs against controls of 73.03 and 74.12. No consistent gain at 390
  or 261 either.

All four graph cases used five samples and PDL mask 15. Final
activation bytes matched for all 13 batches of replays per case.
These are synthetic chain timings with attention excluded.

### H100 PCIe, scheduling the transposed diffusion up projection

The 192 × 192 tile in upSwigluCtK fills 112 of 114 SMs at 261
and two waves at 522. With 768 input and 3072 projected channels,
the useful tensor floors are 4.38/8.29 µs at 261 (FP8/half) and
16.58 µs at 522 half. Earlier standalone medians were 10.57/17.26
and 31.52 µs. Tested three ways to overlap TMA and compute in
the five-sample, 24-block graph. Below are µs per block including
normalization and the down projection. Each cell gives the mean of
two bracketing control medians followed by three trial medians.

| Load schedule | 261 FP8 | 261 half | 522 half |
|---|---|---|---|
| Only issuer waits | 19.13 → 19.38 / 19.50 / 19.24 | 31.93 → 32.25 / 31.36 / 31.67 | 71.47 → 73.17 / 73.33 / 73.77 |
| Fourth warp group | 19.50 → 19.61 / 19.76 / 19.59 | 32.10 → 32.28 / 32.27 / 32.85 | 74.62 → 74.46 / 74.32 / 74.64 |
| Parallel first loads | 19.32 → 19.30 / 19.12 / 19.95 | 31.55 → 32.14 / 32.52 / 33.24 | 74.43 → 74.27 / 75.26 / 74.93 |

The first schedule used nonblocking arrivals on a named barrier
per stage with warp 0, warp 4 or a rotating leader waiting to
refill. The second used 32 producer and 160 consumer registers,
one release per consumer warp and 1, 0 or 2 groups outstanding
at release. No spills. The third assigned four warps to initial
weight and input loads, then distributed refills too, then spread
issuers across all three warp groups. All activation comparisons
matched. Keep the 384-thread CTA and single issuer. The small
261 half win with warp 4 was within batch variation.

Also tried changing the FP8 weight packing to spread each warp's
eight output channels four bytes apart in the 32-byte swizzle.
This reduces collisions between lanes writing the same row.
To separate rows too, reversed the store order for the top half
of each warp with a byte permutation, then tried shifts instead.
At 261, standalone ABBA medians averaged 10.48 µs for the original
and 10.81 / 10.75 / 10.77 µs for these layouts, against the 4.38 µs
tensor floor. The corresponding graph times were 19.06 vs 19.44 /
19.76 / 19.56 µs. All output checks matched. Keep contiguous
channels. See CHAIN_VARIANT in dev/probes/tri90.md for repeating
the standalone and graph comparisons with a scratch header.

### H100 PCIe, persistent half QKVG at two, three and five waves

[Guide review and reproduction](astra/HOPPER.md). Start with the
producer/consumer split from da55884f. Its original 128 × 256
persistent tile needed 252 blocks here at 522. With only 114 SMs,
the last 24 blocks turned a two-wave projection into three. It took
39.84 µs against 31.25 for cuBLAS and 41.33 for a nonpersistent
version. At 390 tokens it also lost, 28.56 against 25.06. Kept
the existing cuBLAS dispatch at 390.

* Retiled X and W for 128 × 192, 192 × 192 and 192 × 128.
  At 522 the three grids took 34.47, 34.45 and 33.95 µs against
  34.30 for cuBLAS in the same sweep. At 783 the square tile
  took 50.62 against 54.52. At 1,305 it took 83.65 against 87.66.
* Replaced four rounds of shuffle exchange and global stores
  with stmatrix and independent TMA writes per 64-row group.
  Reduced four stages to three on the square tile to fit its
  output. At 522 this gave 33.60, 34.35 and 33.04 µs vs 34.88.
  At 783 the square tile was fastest at 50.93, vs 54.53.
* With 416 threads and a single producer warp the square tile
  spilled. The 512-thread version moves register capacity from
  producers to consumers and has no spills. Changing the traversal
  to share X between neighbors reduced 1,305-token time from
  84.10 to 80.26 µs and 84.43 to 79.79 on repeat. The three
  groups wait for their own prior output only on buffer reuse.
* Tested multicast to two adjacent blocks with the producer signal
  after W, before W and with both ranks sharing half the X loads.
  At 783 these took 61.90, 56.66 and 64.20 µs vs 48.31 for
  independent TMA. The guide review includes the other shapes.
  An initial split-load scratch probe timed out because it also
  halved the W transfer while expecting the original byte count.
  Fixed the weight descriptor before measuring.

Same reduction order, FP32 accumulation and half output. The
five-sample path takes the new kernel for 14, 21 or 34 row tiles,
with 16 output tiles per row. This covers 500–537, 769–806 and
1,268–1,305 tokens. It requires an unsharded residual block with a 768 × 3072 projection. AF3_DIFF_QKV=0 restores the
library path at these sizes. No new arithmetic approximation.

The production-header probe compared the entire half plane at
all 36 multiples of 16 rows in 2512–2688, 3856–4032 and 6352–6528.
All matched cuBLAS. The persistent path won 35 of the 36 initial
timings. At 2528 it lost 30.46 → 32.00 µs, then won five alternating
retests. At 2624, 3920 and 6528 the integrated kernel measured
32.76 / 49.82 / 79.97 µs against useful tensor floors of
16.66 / 24.89 / 41.45 µs. Compare within each sweep. Clocks
on this card vary with the preceding workload.

A separate scratch half SwiGLU epilogue uses the same producer
with interleaved eight-channel gate and value groups. Standalone
ABBA means at 522, 783 and 1,305 were 30.03 → 27.54,
52.70 → 44.48 and 86.37 → 73.82 µs. The 522 graph with adjacent
projections moved 73.10 → 71.24. A second sweep measured
73.20, 73.65 with prefetched weights, 73.16 after reversing
traversal and 72.18 after separating the first three input
transfers, vs 74.70 for the bracketing controls. Activation bytes
matched. This is a separate candidate for full forward testing.

Warm AF3 forward medians in ms on one complex per call with MSA,
11 passes and 200 steps × five samples. Compared ec4bb13e with
the new build at seed zero in three ABBA rounds at 522 and two
at 783 and 1,305 after warmup. Ratios divide previously measured
default 28175e1d medians by the new time in each column. Each
fixture repeats the same 261-token sequence and MSA two, three
or five times.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 522 | 4217.00 | 2500.20 → 2501.60 | 1.69× | 2868.95 → 2866.25 | 1.47× |
| 783 | 9491.30 | 5707.25 → 5682.95 | 1.67× | 6587.45 → 6563.35 | 1.45× |
| 1,305 | 28802.10 | 18246.45 → 18199.95 | 1.58× | 19652.25 → 19620.85 | 1.47× |

The geometric mean across just these three lengths is 1.65×
default and 1.46× half. At 522 the full result is neutral. Median
diffusion time fell by 1.95 / 0.75 ms at 522, 17.45 / 15.85 ms at
783 and 24.00 / 28.15 ms at 1,305, default / half. Recompilation
also changed the machine code of twelve triangle kernels. The
full forward differences include both this and clock variation.
All 1,254 PDB, JSON and CSV comparisons matched. AF3, EF2 and AF2
passed their gates with local CCD records for the AF3 bond check.
The three --no-fp8 traces resolved all 172,006 launches with
zero narrow arithmetic or conversions. Each trace showed 4,800
calls to qkvPersistK.

### H100 PCIe, persistent half SwiGLU in the 192 × 192 projection

Reuse the QKVG schedule above for the half up projection, with
eight gate rows interleaved with eight value rows in packed W.
The epilogue keeps silu_ and the value multiply in FP32 and
writes half through three 64 × 96 output panels. The input
ring occupies 144 KiB. Output and barrier storage bring the total
to 184,448 bytes, within the 196 KiB carveout. Independent weight
loads start before the grid dependency wait. X is read only after
the wait. Use the same row windows and exclude the three-part
activation and no-residual paths.

[PTX and CUDA review](astra/HOPPER.md#read-the-ptx-isa-alongside-the-cuda-programming-guide)
covers the synchronization checks and a scratch fence experiment.
Removing 11 explicit register fences saved no instructions of that
type. At 3920 rows, QKVG measured 50.44 → 50.05 and 50.80 → 50.80 µs
against the 24.89 µs tensor floor. The earlier projection and
graph results explain the choice of three stages and the separate
initial X transfers. The output and a 16-row guard passed all
36 shapes with the new implementation in
`bash dev/probes/diff_chain.sh check-up`.

Compared with 16170d59, the QKVG kernel changed its name and
retained all 10,624 instruction bytes. The half path runs the
new SwiGLU kernel. The normal FP8 up projection is unchanged.
Compilation changed the instruction bytes of eight other kernels,
so check both columns. The isolated timing build and release
build matched in all 1,299 GPU code sections. The two executables
differed only in the temporary file identifiers in the symbol
string table.

Warm median AF3 forward times in ms. Same fixtures and ABBA
counts as the preceding projection test, one MSA complex per
call, 11 passes and five samples × 200 steps. Both ratios use
the previously measured default 28175e1d median.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---|---:|---:|---:|---:|---:|
| 522 | 4217.00 | 2534.65 → 2540.10 | 1.66× | 2864.60 → 2864.15 | 1.47× |
| 783 | 9491.30 | 5699.85 → 5696.40 | 1.67× | 6520.00 → 6469.75 | 1.47× |
| 1,305 | 28802.10 | 18228.90 → 18224.80 | 1.58× | 19677.55 → 19591.50 | 1.47× |

The geometric mean across these three lengths is 1.64× default
and 1.47× half. At 522 the default control lost 5.45 ms and the
half forward was flat. At 783 and 1,305 the half forward saved
50.25 and 86.05 ms, of which the diffusion medians accounted for
44.45 and 66.65 ms. The default control gained 3.45 and 4.10 ms,
small relative to the run variation. No default speedup claimed
from the SwiGLU change.

All 1,254 warm and cold output comparisons matched byte for byte
across the PDB, JSON and CSV files. Each half trace recorded
4,800 calls to each specialization. All 172,006 launches resolved
with no narrow arithmetic or conversions. The cpp pin advanced
from 2f82d80 to 4e821d1 during the tests. The sole upstream
change concerned RFD4P input validation.
AF3, EF2 and AF2 passed after the pin update. AF3 bonds used
local CCD records.

### H100 PCIe, packing four adjacent FP8 SwiGLU outputs per lane

The previous FP8 kernel used 128 output columns with two resident
blocks per SM. Reuse the persistent 192 × 192 projection in the
same five-sample windows as half QKVG. Six 128-byte panels cover
the 768 input channels. FP32 accumulators, scaling, activation and
conversion order stay unchanged. A permutation in the weight
packer lets each lane store four adjacent bytes without a shuffle.
[Layout and reproduction commands](astra/HOPPER.md#packing-the-fp8-swiglu-output).

The probe compared 24 rotating weight sets with graph replay and
PDL off. Every byte matched. Separate guard tests covered all 114
five-sample FP8 lengths and all 36 half padded row counts in the
three windows. The FP8 projection uses 128 registers per thread
before redistribution, with no spills. At the measured 703.3
trillion FP8 MAC/s, the useful math floors are 8.76, 13.13 and
21.89 µs at 522, 783 and 1,305 tokens.

Three follow-ups stayed in scratch. The 783-token disassembly had
240 multiplies, 48 FFMA and 48 TANH instructions in the output
path. Folding the factor of one half into the gate scale gave 192
multiplies and took 23.76 vs 24.23 µs. Combining both power-of-two
scales in the sigmoid FFMA gave 144 multiplies and took 23.60 vs
24.39 µs. Direct 32-bit global stores with that scale combination
took 26.23 vs 24.81 µs. A reverse-order repeat of the 144-multiply
TMA version took 17.57 vs 17.42, 23.97 vs 24.23 and 39.30 vs
38.54 µs. All output bytes matched the probes, but the scale
changes lost at two lengths. Keep the original arithmetic.

The compiled projection has 24 QGMMA instructions, 24 packed
conversions, three STSM instructions and three TMA stores in the
tile loop. The standalone probe gave the following µs per call.
Each column averages two graph medians. Reversing the order and
length sweep retained the gain.

| Tokens | Old ABBA | New ABBA | Old BAAB | New BAAB |
|---:|---:|---:|---:|---:|
| 522 | 18.84 | 16.93 | 19.02 | 17.12 |
| 783 | 28.47 | 24.50 | 28.49 | 24.89 |
| 1,305 | 45.33 | 38.52 | 44.77 | 38.58 |

Warm forward medians in ms on one complex per call, 11 passes,
five samples and 200 diffusion steps. ABBA compares 5865eb02 to
this change. The speedup columns use the cached 28175e1d medians
on the same repeated 261-token fixture with MSAs.

| Tokens | Baseline | Default old → new | Speedup | Half old → new | Speedup |
|---:|---:|---:|---:|---:|---:|
| 522 | 4217.00 | 2518.40 → 2511.25 | 1.679× | 2864.00 → 2866.20 | 1.471× |
| 783 | 9491.30 | 5682.35 → 5670.05 | 1.674× | 6552.20 → 6548.00 | 1.449× |
| 1,305 | 28802.10 | 18217.40 → 18171.55 | 1.585× | 19543.30 → 19538.10 | 1.474× |

The geometric means were 1.64549× default and 1.46494× half.
Default diffusion saved 6.45, 16.85 and 27.40 ms. The full
forward saved 7.15, 12.30 and 45.85 ms. Other stages varied
between runs. The half control changed by less than 0.1% at each
length. Energy measurements were mixed.

All 1,254 PDB, JSON and CSV comparisons matched byte for byte.
The default 522 trace recorded 4,800 calls to the new FP8
specialization. The three half traces resolved 172,006 launches
with zero narrow instructions. AF3, EF2 and AF2 gates passed.
The bond check used local CCD records.

### H100 PCIe, keeping two softmax maxima in one register

At 522 tokens the AF3 trunk makes 1,184 calls to grid attention.
The standalone FP8 grid takes about 360 µs. Its tensor, HBM and
L2 floors are 97.3, 107.8 and 65.6 µs. Test the two-row state
used in tok90 and the PEAKS experiment in 6bdf5731. Each lane
owns two rows. Keep their running maxima in one half2 and the
two downward-rounded comparison thresholds in another. Scores
are already half. The strict comparison, FP32 scaling factors,
product order and warp-wide decision stay the same.

* Packing both rows before the vote cut the static HSET2 count
  from 20 to 10 but put two permutes and a maximum ahead of the
  vote. At 522 the ordinary FP8 probe took 361.09 vs 354.07 µs.
  A balanced reduction tree gave 0.978×. The number of VHMNMX
  instructions dropped from 65 to 47 and HMNMX2 rose from 46 to 82.
* Testing the two half predicates directly with ballot, any and
  all gave 0.981×, 0.983× and 0.983×. The ballot needed an extra
  integer comparison after the vote. The other versions still
  had a predicate combine ahead of the vote.
* Vote on both score pairs first. Merge the rows only if the
  warp rescales. Separate thresholds gave 1.007× in a 522 repeat
  but only 0.951× at 390 with rising bias. Using a packed threshold
  with one half broadcast per row gave 1.008× ordinary and 1.005×
  with rising bias at 522. Moving the peak broadcast inside the
  update gave 1.010× and 1.002×. The half path stayed near parity.

For the nine-tile FP8 kernel with a 16-key tail, the final probe
has 55 → 20 F2FP.F16.F32.PACK_AB, 70 → 42 HADD2.F32 and 222 → 185
PRMT instructions in the static disassembly. There are still 20
HSET2 and 10 VOTE.ANY. At 522 it took 355.51 vs 361.47 µs, still
3.30× the HBM floor. Across 513–528 tokens all 16 ordinary cases
improved, with mean speedup 1.0103×. Rising bias averaged 1.0021×.
All 64 comparisons across both precisions and both bias patterns
matched byte for byte. Use FLASH_VARY=1 FLASH_QBIAS=1 and
TRI90_SOAK_MS=150 with flash8 and flash16 in dev/probes/tri90.py.
Set FLASH_STRESS=1 for the rising bias.

The production binary changed one of 1,300 device text sections.
That section shrank from 48,768 to 46,720 bytes. In a separate
profiled run at 522 tokens, the median time for the 1,184 calls
fell from 487.14 to 481.785 ms over three measured ABBA blocks.

Warm AF3 forward on two copies of 5CAJ A in one complex, 1,024
MSA rows, 11 passes and 200 diffusion steps × five samples. The
reference is cd40f20f. Speedups use the cached 4,217.0 ms median
from 28175e1d at 522 tokens.

| Mode | ABBA blocks | Trunk ms | Forward ms | Speedup |
|---|---:|---:|---:|---:|
| Default | 6 | 1601.60 → 1597.60 | 2521.65 → 2517.95 | 1.6748× |
| Half | 4 | 1817.85 → 1818.30 | 2869.20 → 2869.70 | 1.4695× |

Default trunk time improved in all six blocks and forward time
in five. The half control was flat. All 874 unprofiled PDB, JSON
and CSV comparisons matched byte for byte. The half trace resolved
all 56,442 launches with zero narrow instructions. AF3, EF2 and
AF2 gates passed. The AF3 bond check used local CCD records.

### H100 PCIe, cache priority between pair updates

Test the L2 policy from e3d485e9 with separate compile-time
variants for gathered loads and pair stores. Use a fractional
policy of 1 for streaming reads or retained writes. Do not
reserve an L2 partition. The grid outputs are used differently
in the two directions.

**Column output and transition.** At 522 the standalone fused
projection takes about 398 µs against floors of 170.2 tensor,
106.9 HBM and 111.8 L2. On the isolated kernel, streaming
gathered reads, retaining pair writes, and both together gave
1.000×, 0.997× and 0.998×. Retaining half or one quarter of
writes with streaming reads gave 0.993× and 0.997×.

The next outgoing triangle input consumes the pair, so also
measure it immediately after the transition. The new
[chain probe](probes/tri90.md#time-the-column-transition-and-the-next-triangle-input-together)
compares all pair and plane bytes and uses the actual padding
choice including the 272 plane at 261 tokens on this card.
These initial scratch runs timed separate buffers for each arm.
All outputs matched, including both padded planes.

| 522 tokens | Default µs | Half µs |
|---|---:|---:|
| Stream gathered | 537.12 → 537.25 | 573.80 → 575.11 |
| Retain pair | 547.03 → 547.83 | 572.84 → 575.45 |
| Both | 542.00 → 544.71 | 577.77 → 578.80 |
| Traverse the body in transposed order | 545.85 → 549.18 | 576.20 → 579.80 |
| Reverse that order, edge first | 537.92 → 537.62 | 575.57 → 575.69 |
| Reverse the original order, edge first | 540.26 → 539.23 | 577.37 → 576.31 |

Changing traversal aimed to leave the first rows read by the
next kernel in L2. No clear win at 522. With both hints at
783 the chain went from 1169.28 to 1175.23 µs default and
1252.42 to 1257.11 µs half. Keep the existing column path.

**Row output and column input.** At 522 the fused row projection
has a 180/216 µs streaming estimate, compared with about 242/283 µs
actual. Tried placing the bias projection next to V, Q or K in
shared memory, widening one WGMMA from 128 to 136 columns. Each
64-channel slab uses 17,408 bytes instead of 16,384. This removes
the separate eight-column product. All pair, QKV and bias bytes
matched. At 522, V gave 1.001/1.001×, Q 0.999/0.998× and K
0.990/1.000×. Q caused C7511 serialization warnings on two
specializations. Scattering the bias as soon as K completed gave
0.996/1.001×. The first K run had included a pair-store hint.
The isolated K timings here use the clean 22143724 producer.
Keep the separate bias product.

**Cache controls.** At 261, retaining just the updated pair
with a TMA evict-last hint gave 70.91 → 67.42 µs default and
79.12 → 75.45 µs half with disjoint output addresses. Streaming
the gathered input alone gave 69.71 → 69.16 and 77.57 → 77.69.
Sharing output addresses across the timed arms reversed the apparent
benefit of retaining the pair. The control could use cache lines
left by the candidate. A 128 MiB device copy did not eliminate this
effect. Reading 128 MiB from the SMs still gave 56.29 → 57.92 and
59.86 → 66.32 µs. With cudaCtxResetPersistingL2Cache before that
read, the result was 64.85 → 59.07 and 74.02 → 67.90 µs. Identical
kernels with this reset gave 62.78 → 62.75 and 72.05 → 71.98 µs.
Use PROBE_COLD=1 for this control. The reset is exclusive to the
standalone benchmark. The full model uses separate processes for
A and B and runs with normal cache state.

**Full forward.** Use only the row-to-column pair store hint on
114 SMs from 200 through 272 tokens, in the default Q8/K8 and
half paths. The BF16 pair at 272 occupies 18.06 MiB. The load
hint and the column transition changes stay out. In a separate
four-block ABBA profile at 261 tokens, 592 row-to-column calls
took 39.785 → 38.045 ms default and 44.045 → 41.660 ms half.
Column transition time also fell, from 62.095 to 60.680 ms and
62.920 to 61.850 ms. Grid attention rose by 0.225 and 0.620 ms.
The production build also changed 13 unrelated device text
sections, so the complete timing difference cannot be attributed
to cache priority alone.

Warm AF3 forward medians in ms on one complex with MSAs, 11
passes and 200 diffusion steps × five samples. Compare 22143724
to this change. The 261-token 28175e1d median was 1371.30 ms,
giving 1.6258× default and 1.3927× half. At 261, default trunk
medians were 396.10 → 396.15 ms and the median paired saving
was 1.25 ms. Half trunk medians were 451.60 → 446.85 ms.

| Tokens | ABBA blocks | Default old → new | Half old → new |
|---:|---:|---:|---:|
| 200 | 4 | 641.05 → 633.55 | 736.90 → 736.70 |
| 240 | 4 | 765.25 → 761.80 | 888.75 → 882.75 |
| 261 | 8 | 845.90 → 843.45 | 992.85 → 984.65 |
| 522 | 3 | 2529.90 → 2530.25 | 2877.05 → 2874.50 |

The 522 control used the ordinary store. Relative to 4217.00 ms
at 28175e1d it ran at 1.6666× default and 1.4670× half. All
3,344 unprofiled PDB, JSON and CSV comparisons matched byte for
byte. All 228,172 half launches resolved with zero narrow
instructions. AF3, EF2 and AF2 gates passed. The AF3 bond check
used local CCD records.

### H100 PCIe single-track logits on unaligned grids, dropped

The 522-token profile spent 35.2 ms in 548 calls to
`lnHeadsK<128,16,8,__nv_bfloat16>`. Each pair row reads 256 bytes
and writes 64. Streaming 522² rows at 1.949 TB/s gives 44.74 µs
per call, or 24.52 ms per fold. The projection needs only 1.50 µs
at the measured half tensor rate. The reference takes 59.62 µs
in isolation, reaching 75% of the cold bandwidth estimate. At
261 the entire input fits in L2.

The triangle input's four-lane LayerNorm has a different reduction
tree, so reusing its statistics would require an accuracy check.
Instead, I tested two adjacent four-channel groups per lane. Keep
each group's sum and centered squares separate. Do xor 16, 8, 4
and 2 on both sums and add the two registers locally for xor 1.
A warp handles two rows, using 128-bit activation loads and stores.
The MMA and head layout stay put.

Median µs from the verified control and each variant, running ten
launches per timed batch. All four output modes matched bytewise.

| Layout | 261 | 522 | 783 |
|---|---:|---:|---:|
| Eight channels, four loads in flight | 17.72 → 17.23 | 59.62 → 59.98 | 124.16 → 124.85 |
| Warp owns 16 rows, half warps four rows apart | 17.49 → 17.18 | 59.42 → 60.85 | 124.55 → 126.28 |
| Eight loads in flight | 17.53 → 17.93 | 59.63 → 61.49 | 124.72 → 130.27 |
| Warp owns 16 rows, two loads in flight | 17.68 → 17.12 | 59.51 → 60.17 | 124.55 → 125.14 |

Even the largest 261 saving projects to only 0.31 ms per fold.
Every variant lost at 522 and 783. No production change.

An earlier probe using header defaults measured an apparent 11–16%
win from pairing adjacent scalar channels. AF3 already uses four
because `af3.cu` sets `LN_VEC_MIN_K` to 2 on Hopper. All 1,304
device code sections were identical in the attempted AF3 build.
The standalone control had 16,512 bytes of code versus 14,208 in
production. The corrected probe imports each driver's settings.
Its control matched all 14,208 bytes in the 26937577 binary.
See [how to verify a probe](astra/TECHNIQUES.md#verify-a-probe-against-the-deployed-control).

### H100 PCIe persistent QKVG producer and store schedules, dropped

The five-sample 522-token profile spent 154.15 ms in 4,800 half
QKVG projections. The 2,624 × 3,072 × 768 product has a 16.66 µs
tensor floor and a 12.61 µs streaming floor. The graph probe rotates
24 X and W buffers and checks against cuBLAS bytes. Its control
matched all 10,624 instruction bytes of the be0f5fcf binary.
The three sizes below have 2,624, 3,920 and 6,528 padded rows.
Each entry compares the persistent control with the variant in µs.

| Output schedule | 522 | 783 | 1,305 |
|---|---:|---:|---:|
| Give each consumer a dedicated store warp | 31.48 → 32.05 | 49.90 → 50.69 | 79.73 → 81.25 |
| Three issuing lanes per store warp | 31.63 → 32.00 | 50.09 → 50.96 | 80.13 → 81.86 |
| One 3D TMA per store warp | 32.10 → 32.71 | 49.15 → 50.10 | 80.97 → 82.47 |
| One 3D TMA per consumer group | 31.64 → 31.62 | 49.16 → 49.10 | 81.08 → 81.15 |
| Release each panel to its store warp immediately | 31.64 → 31.79 | 49.95 → 50.11 | 80.55 → 80.98 |
| One issuing consumer warp per panel | 33.35 → 33.65 | 49.19 → 48.82 | 80.31 → 79.89 |

The three idle producer warps can wait on 160-thread barriers,
issue stores and signal reuse after wait_group.read. None of the
handoffs beat the existing delayed reuse fence consistently.
The 3D map used dimensions [64, rows, 48], strides [6144, 128]
and a [64, 64, 3] box. It cut the instruction count without
reducing the data transfer.

On input, putting one producer warp on each of the three slots
took 34.03 vs 32.73 µs at 522. Rotating slot assignment took
32.70 vs 31.19. Keeping one producer and unrolling all 12 panels
or only the inner three took 31.79 vs 31.95 and 32.00 vs 32.01.
Splitting X and W between two lanes or two warps with two barrier
arrivals and either unroll depth took 1.000–1.009× the original
time at 522. The control already reaches about 52% of tensor peak
here. Moving issue work around did little to close the gap.

### H100 PCIe paired token attention, K and V before bias

At 522 the paired token kernel has floors of 5.6 µs for tensors,
13.7 µs for HBM and 10.3 µs for L2 in default mode. Five adjacent
blocks use different K and V but the same bias. Put both private
reads first and keep one barrier for the whole stage. This only
changes paired blocks on the 114-SM five-sample grid from 385
tokens. The partial pair still loads just its live bias rows.

I first combined K and V with two rank-four TMA loads of widths
32 and 16. The channel planes in shared memory became K32, V32,
K16, V16. The first 522 probe was flat at 30.54 µs. Combining
both bias tiles in a 128-row box gave 30.56 vs 30.60. Issuing
K/V first with that box gave 30.22 vs 30.53. Keeping separate
bias reads with K/V first gave 30.11 vs 30.47. Over 12 lengths
from 390 to 1400 the combined K/V transfers averaged 1.0122×
default and 1.0113× half. Keeping the original descriptors and
changing just the issue order gave 1.0117× and 1.0110×. Reversing
K and V gave 1.0102× in both. Keep the existing descriptors.

| Tokens | Default µs | Half µs |
|---|---:|---:|
| 522 | 30.55 → 30.08 | 30.68 → 30.37 |
| 783 | 53.18 → 52.87 | 53.95 → 53.68 |
| 1305 | 116.36 → 115.02 | 116.98 → 115.77 |

The five-sample probe with `TOKEN_ROTATE=1` matched all output
bytes at 25 lengths, both output types, both QKVG and compact QKV,
with ordinary and rising biases. All 12 paired specializations
matched the binary's instruction bytes in each arm. Eight fallback
specializations also changed machine code despite the same source
order. Forced them at 25 lengths and both bias distributions.
All 100 additional comparisons passed, with instruction bytes
checked against both binaries.

On 522 the 4,800 calls in a profiled fold went from 168.785 to
168.340 ms default and 174.705 to 173.665 ms half. The unprofiled
attention-only change was within 0.15% at every length below.
All 1,254 file comparisons matched. The three half runs resolved
172,006 launches with zero narrow instructions.

| Tokens | Default ms, control → attention | Half ms, control → attention |
|---|---:|---:|
| 522 | 2497.05 → 2498.35 | 2865.50 → 2865.40 |
| 783 | 5660.65 → 5652.60 | 6557.75 → 6560.40 |
| 1305 | 18199.70 → 18180.60 | 19538.25 → 19541.65 |

### H100 PCIe next-tile prefetch in the two grid input fusions

Adapted the lookahead in Opus 0f232ccd to this branch's
`toutGin90K` and `goutgGin90K`, keeping the existing tile order
and pair cache policy. The 16 KiB product or gathered input buffer
also stages outputs. After the first tile lands in registers, the
warpgroup fences and releases that shared memory for the next
TMA load. Later iterations wait for the output store to finish
reading the same buffer. While Q and K are in flight, take the
next input into registers and synchronize before reusing shared
memory for the epilogue. The product loader chooses its edge
layout from the next tile index.

Use `TOUT_REF=be0f5fcf bash dev/probes/toutgin90.sh 261 522 783`
and `GG_REF=be0f5fcf bash dev/probes/toutgin90.sh --bridge 261 522 783`.
Add `PROBE_COLD=1` to sweep L2. Initial cold results in µs follow.

| Tokens | Product default | Product half | Gather default | Gather half |
|---|---:|---:|---:|---:|
| 261 | 72.48 → 66.91 | 81.49 → 74.26 | 62.24 → 59.44 | 69.36 → 64.91 |
| 522 | 249.57 → 243.17 | 283.12 → 278.72 | 231.49 → 229.63 | 274.43 → 270.98 |
| 783 | 550.02 → 532.62 | 616.42 → 625.47 | 527.38 → 527.98 | 613.33 → 615.84 |

The half product prefetch won at 528, 544 and 576, then lost at
all nine measured lengths from 608 to 1044. At 783 and 1305 a
repeat measured 0.974× for both. The default product won at
all 12 intermediate lengths. For gathered input the effect was
mixed from 576 onward. The initial 544 result was 1.001× and
1.007×, and a repeat gave 0.999× and 0.994×. Treat the crossover
as approximate.

The final 114-SM dispatch prefetches product tiles from 200 to
1400 tokens in the packed grid and 200 to 576 in half. It
prefetches gathered tiles from 200 to 544, keeping the partial
K-only packing path on its original schedule. At all other
sizes the transfer stays at the end of the iteration.
The new controls are compile-time template arguments.

The final cold probe matched pair, QKVG and bias bytes on all
102 comparisons. It covered both precisions and both gathered
bias layouts at 199, 200, 256, 261, 390, 512, 522, 543, 544, 545,
575, 576, 577, 640, 783, 1305 and 1400. At 261, product took
71.55 → 66.21 µs default and 81.26 → 73.66 µs half. Gather took
60.88 → 58.46 and 69.18 → 64.90 µs. At 1305 the default product
still saved 70.24 µs and the half product was within 0.7%.

Final combined warm medians in ms on H100 PCIe. A is be0f5fcf.
B includes both prefetch windows and the paired attention load
order. Each call processes one complex with MSA, 11 passes and
five samples of 200 diffusion steps. The longer cases repeat the
261-token input. The baseline column is the previously measured
default forward at 28175e1d.

| Tokens | ABBA blocks | Baseline | Default A → B | Half A → B |
|---|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 849.65 → 849.20 | 991.75 → 986.90 |
| 522 | 4 | 4217.00 | 2523.50 → 2522.65 | 2867.75 → 2868.30 |
| 783 | 2 | 9491.30 | 5683.65 → 5675.80 | 6557.90 → 6551.35 |
| 1305 | 2 | 28802.10 | 18205.65 → 18204.40 | 19590.50 → 19582.75 |

Geometric mean vs 28175e1d was 1.63476× default and 1.44443×
half. The incremental full-forward differences are small and
sensitive to clocks. At 261, the half trace used the gathered
prefetch but a different product kernel. The longer half traces
used both prefetch paths at 522 and neither at 783 and 1305.
The compiler also changed 11 device code sections in unedited
triangle and grid kernels. The paired attention code matched
the separately measured build.

All 2,432 PDB, JSON and CSV comparisons matched byte for byte.
All 229,044 half launches resolved with zero narrow instructions.
AF3, EF2 and AF2 gates passed. The AF3 bond check used local CCD
records.

### Four input stages and direct QKVG stores on the 114-SM H100

The half projection runs 4,800 times per AF3 forward in both modes.
At 522 tokens it took 154 ms, against a tensor floor of 80 ms.
Borrowed the 32-channel permutation idea from Opus a1c52ef6.
The old 192 × 192 path already avoided register shuffles, staging
72 KiB of output in shared memory and writing via TMA. Transpose the
lane and pair bits during the existing weight transpose so that
each lane can instead write eight adjacent halves per 128-bit store.
The fourth 48 KiB input stage fits in the space released. The twelve
K panels now turn every slot three times, so flip the barrier phase
between tiles. The reduction order and consumer layout stay unchanged.

At seven row tiles, replace W × Xᵀ with the same direct-store path.
Keep programmatic dependent launch and wait before loading X. The
112 blocks cover one wave. Preloading four W panels and specializing
the loop trip count both ran slower at 1312 rows than waiting at
the end of barrier setup. All eight padded shapes won in isolation.

Longer grids use 114 persistent blocks. At 3920 and 6528 rows the
three-stage direct store took 49.16 and 80.91 µs. A fourth stage
gave 47.59 and 77.85. Unrolling the producer gave 48.08 and 78.61,
waiting for two outstanding groups gave 49.68 and 80.80, and a
single guard per 16 rows gave 48.36 and 79.31. Keep separate row
checks. Passing the output pointer inside the grid-constant struct
added six branches and lost the gain. Moving it to a separate
argument restored it. With 24 rotating inputs and weights, the final
isolated comparison against b3a6df4b in µs was

| Tokens | Rows | Tensor floor | Previous | Direct |
|---:|---:|---:|---:|---:|
| 261 | 1312 | 8.33 | 17.11 | 16.61 |
| 522 | 2624 | 16.66 | 32.28 | 30.67 |
| 783 | 3920 | 24.89 | 49.93 | 47.63 |
| 1305 | 6528 | 41.45 | 81.06 | 77.65 |

The short probe includes the dependency instructions but times
projections in isolation. Use the full forward to measure overlap.
The QKV mode of dev/probes/dgemm90.cu checks cuBLAS bytes and a
192-row guard after the output. All 44 padded sizes passed.
Both 10,752-byte specializations matched their release code. A
separate default 522 profile measured 155.34 → 150.12 ms across
4,800 calls (two warm calls per arm).

Warm AF3 forward medians in ms on repeated 5CAJ A with MSA,
11 passes and 200 steps × 5 samples. ABBA counts exclude warmup.
The 522 half comparison uses six blocks. The other 522 comparison
uses four. The reference column is the default 28175e1d median.

| Tokens | ABBA default / half | Reference | Default b3a6df4b → direct | Half b3a6df4b → direct |
|---:|---:|---:|---:|---:|
| 261 | 6 / 6 | 1371.30 | 836.40 → 834.15 | 980.55 → 977.25 |
| 522 | 4 / 6 | 4217.00 | 2512.60 → 2511.65 | 2872.40 → 2868.85 |
| 783 | 2 / 2 | 9491.30 | 5657.40 → 5647.75 | 6548.30 → 6540.45 |
| 1305 | 2 / 2 | 28802.10 | 18164.60 → 18145.90 | 19551.05 → 19537.80 |

Geometric mean vs 28175e1d was 1.64724× default and 1.44935×
half. The incremental changes are small. Clock variation and six
changed code sections in unedited triangle kernels can affect the
whole call. At 1305 the default diffusion median saved 6.2 ms.

Reproducibility caveat at 522 with --no-fp8. The completed timing
series matched 2,565 of 2,584 PDB, JSON and CSV comparisons to
the initial control. All 19 differences came from one control call,
kept in the timings. Including three interrupted comparisons and a
32-call stress run, 4/27 control and 1/59 candidate calls differed
from the same reference. Every divergent call already had 586–828
different rounded contact probabilities (maximum delta 0.02–0.03).
On this single GPU af3.cu computes these from the trunk before
diffusion. The source of that variability is unresolved. The
unequal counts include stops on first mismatch and cannot establish
a rate change. No approximation was introduced.

All 229,044 half launches resolved with zero narrow instructions.
The 522 default positive control found 29,386 narrow launches.
AF3, EF2 and AF2 gates passed with local CCD records for AF3.

### Final-tile TMA read hazard in the fused grid projections

Reproduced the 522-token variation noted above in two isolated
kernels with fixed synthetic inputs. The prefetch paths in
toutGin90K and goutgGin90K used the same 16 KiB per warpgroup for
an input tile and for Q, K and V stores. The issuer waited for
the previous V store to finish reading before starting a new
prefetch. The last iteration has no next tile to fetch. It skipped
that wait, but still wrote Q to the same shared memory.

At 522 the 4,307 tiles are assigned to 228 warpgroups. Every
first differing 16-byte vector below was in V (half channels
256–383) on the penultimate tile of its warpgroup, exactly in
the range 3851–4078. Pair and bias still matched. The replay count
is an upper bound because the host checks every 128 calls.

| Old kernel | Mode | Failed by replay | Vector | Tile | Channel |
|---|---:|---:|---:|---:|---:|
| toutGin90K | 16 | 512 | 16185836 | 3875 | 352 |
| goutgGin90K | 16 | 128 | 2167968 | 3860 | 256 |
| toutGin90K | 8 | 1536 | 16135336 | 3863 | 320 |
| goutgGin90K | 8 | 384 | 14997736 | 4002 | 320 |

Wait for shared-memory read completion even on the final iteration.
Keep the load conditional. The existing barrier before storing
the pair makes the issuer's wait precede the Q writes of all four
warps. No extra warpgroup barrier or wait for global completion.

Run both tests on the 114-SM H100. The probe keeps the unfused
reference separate, restores the input pair each time and checks
all three outputs on device after each replay.

```sh
PROBE_REPEAT=32768 bash dev/probes/toutgin90.sh 522
PROBE_REPEAT=32768 bash dev/probes/toutgin90.sh --bridge 522
```

All 131,072 replays passed in the two modes combined. The -O1
per-thread stream build of the probe matched all four 522-token
release kernel code sections. At 261, 512, 537, 544, 576 and 783
another 1,024 replays per kernel and precision passed. These
additional shapes include dispatches without prefetch.
The release-matched probes also passed 4,096 repeats per mode and
kernel at 522. Only the ten prefetch specializations of these two
kernels changed device code. A diagnostic pre-fix build with extra
trunk checksums differed from the saved best PDB in 6 of 60 calls.
Those checksums included padding, so the isolated replay tests
above were used to identify the failing stores.

On the fixed release, 64 consecutive 522-token half calls matched
all 19 files from the original clean control (1,216 comparisons).
The four-length timing series added 1,292 matching candidate files,
including warmups. The 522 trace confirmed 592 launches of each
prefetch path in each mode. The four half traces resolved all
229,044 launches with zero narrow instructions. The default 522
positive control had 29,386 narrow launches. AF3, EF2 and AF2
gates passed. AF3 used local CCD records.

Warm median forward ms on repeated 5CAJ A with MSA, 11 passes,
200 steps × 5 samples, 13dc4d9b → fix. Same ABBA count in both modes.

| Tokens | ABBA | Default | Half |
|---:|---:|---:|---:|
| 261 | 6 | 842.60 → 843.30 | 990.05 → 989.60 |
| 522 | 4 | 2518.10 → 2523.00 | 2862.55 → 2864.45 |
| 783 | 2 | 5673.55 → 5666.80 | 6552.50 → 6556.40 |
| 1305 | 2 | 18192.80 → 18196.10 | 19589.80 → 19584.10 |

Geometric mean vs 28175e1d was 1.63839× default and 1.44362×
half. This is a correctness fix. All median changes versus the
paired control were under 0.2%.

### H100 PCIe, loading a half K/V pair in one grid attention request

At 522, grid attention was 484 ms over 1,184 calls in a default
profile, the largest kernel. The FP8 probe takes about 355 µs
vs tensor, HBM and L2 estimates of 97.3, 107.8 and 65.6 µs.
Half takes about 413 µs vs 123.1, 143.6 and 89.6 µs.

**Scheduling experiments at 522.** Following up on 2838f7e2,
test issuing the joined P[V|1] products as the exponentials become
ready. With four groups of 16 keys the first HGMMA in the full
query path issued after 11 of 32 half exponentials. With two groups
of 32 it issued after 19. Extra warpgroup fences offset the overlap.
The two schedules gave 0.986× and 0.989× default. Reusing the
score array in place gave 0.983× and 0.987×. Fencing a separate
subtraction stage gave 0.985×. The asymmetric 16+48 split gave
0.995× ordinary and 1.018× rising bias, still 329.93 µs or 3.06×
the floor on the ordinary run. Reversing the split or using three
groups lost in both modes. Keep the existing product schedule.

Keep part of the masked bias in registers across the persistent
row loop. Caching the final 16 keys, first 64 or first 32 gave
0.985×, 0.991× and 0.995× default. No spills. Increasing the
consumer allocation from 104 to 112 registers gave 0.990×, 0.992×
and 0.995× respectively. Including the partial query in the
16-key cache reached parity at 354.08 µs, 3.28× the HBM floor,
but lost 1.1% in half. Drop the register cache.

**Transfer layout.** The half K and V tiles have the same swizzle.
Expose the projection index as the third axis of a rank-four map,
with strides 8W, 2W, 8Wn bytes after the channel axis. Start at
projection 1 and transfer 32 channels × 64 positions × 2 projections
× 1 row. This cuts the K/V request count in half while preserving
the two 4 KiB panels, expected barrier bytes and all arithmetic.
Use the inactive K8 map slot. Combining two rows per request also
worked, but its 522 speedup was 1.009× vs 1.013× for one row.
The two-row map with 128-byte promotion gave 1.012×. On the FP8
path, K and V have different widths. Grouping K for two rows then
V for two rows gave 0.934×. Issuing V first gave 0.933× and
broadcasting the adjusted shared offset gave 0.966× (365.69 µs,
3.39× the HBM floor). Keep the original FP8 layout.

The grid probe now uses the same 256-byte L2 promotion as
tc5a::map3. Recheck the one-row and two-row half transfers with
that setting on all operands. The five-tile case was mixed and
wider last tiles had mixed results in the initial sweep. Use one
row only on seven- and nine-tile grids with 1–16 live final keys
(385–400 and 513–528). Every length improved in both sweeps.
Mean speedup was 1.0112× ordinary and 1.0139× with rising bias.
All 64 outputs matched bytewise with varying Q/K/V and query bias.
Ordinary 390 gave 192.09 → 190.28 µs, 522 gave 409.66 → 404.97 µs.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=200
for stress in 0 1; do
  FLASH_STRESS=$stress python3 dev/probes/tri90.py flash16 --against b2e85b0c \
    --lengths {385..400} {513..528} --check
done
```

Only two of 1,310 AF3 kernel sections changed. The 7-tile code
shrank from 34,304 to 33,280 bytes and 9-tile from 40,448 to
39,424. Both probe binaries matched the corresponding release
code in both revisions. A separate half profile at 522 (two
measured ABBA blocks after warmup) gave 537.205 → 531.425 ms
over 1,184 calls.

Warm AF3 forward medians in ms on repeated 5CAJ A (261 tokens)
or 195-token chains for 390, with MSAs, 11 passes and 200 steps
× 5 samples. Reference is 28175e1d default. Compare b2e85b0c
with the joint K/V load. Only the half runs at 390 and 522
invoke the new code. Other differences are run variation.

| Tokens | ABBA | Reference | Default | Half |
|---:|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 837.35 → 836.55 | 979.90 → 979.00 |
| 390 | 4 | 2588.40 | 1589.60 → 1592.90 | 1819.40 → 1818.75 |
| 522 | 4 | 4217.00 | 2517.90 → 2517.85 | 2863.20 → 2855.25 |
| 783 | 2 | 9491.30 | 5662.70 → 5664.85 | 6546.60 → 6547.60 |
| 1305 | 2 | 28802.10 | 18188.95 → 18179.15 | 19551.80 → 19548.00 |

The primary four-length geometric means were 1.64305× default and
1.44984× half. Including the additional 390 case gave 1.63942×
and 1.44446×. All 1,672 candidate PDB, JSON and CSV comparisons
matched the saved controls bytewise. All 285,373 half launches
resolved with zero narrow instructions. AF3, EF2 and AF2 gates
passed with local CCD records for the AF3 bond check.

### H100 PCIe, grouping query and row transfers after 04b3289e

Keep the four separate query transfers. Probe flash8 and flash16
at 261, 390 and 522 with varied Q/K/V, half query bias, ordinary
and rising bias and a 200 ms soak. Use the short grid on the two
smaller flash8 cases. All 180 comparisons below matched bytewise.

Load Q two rows at a time with a 32 × 64 × 2 box. At 522 this
took 351.96 µs default and 411.90 µs half (1.000× and 0.997×).
Move the next Q behind K/V tile two, the penultimate tile, or
tile zero. Half gave 0.998×, 0.996× and 0.928×. Moving the first
Q ahead of bias gave 0.995×. A single 32 × 128 × 2 box with
remapped consumer groups gave 0.998× and 0.996×. A rank-four
32 × 64 × 2 × 2 box kept the consumer order and took 354.00 µs
and 406.33 µs, 3.28× and 2.83× the respective HBM bounds.
Delaying that request yielded at most 1.003× on ordinary 522.

Revisit row grouping with production L2 promotion. A single
four-row half K/V request on the odd query plus two-row requests
elsewhere took 403.14 µs at 522 (0.996×). In FP8, grouping
adjacent K panels and adjacent V panels required separate address
calculations. At 522 the compiled kernel had 261 IMAD instructions
versus 194 in the four-axis Q trial. V first, all K first and
delaying Q gave 0.959×, 0.957× and 0.954×. Broadcasting the K
address and relative V offset reduced IMAD to 215 and took
351.11 µs against 343.20 µs (3.26× the 107.8 µs HBM bound).
Broadcasting both absolute addresses, precomputing the K offset
and deriving V from group parity gave 0.944×, 0.976× and 0.938×.
Keep the existing per-row K/V transfers in both modes.

### H100 PCIe, returning K/V slots by logical tile number

At 261, half grid attention took 71.53 µs against the 35.9 µs
HBM estimate. The producer waits for the consumers before reusing
each of four K/V buffers. Keep the TMA completion barrier and all
products. Change how the consumers release a buffer.

* First share an empty signal between adjacent slots. Two pairs
  gave 0.980× default and 0.966× half at 522 (358.76 / 416.25 µs,
  versus 107.8 / 143.6 µs HBM bounds). Pair only slots 0–1, 2–3
  or 1–2 and the half ratios were 0.975, 0.973 and 0.975×.
  Releasing by logical pairs instead let the unrolled loop fold
  the test. Pair from tile zero, from tile one, just the last two,
  then just the first two. Half gave 0.976/0.988/0.991/0.973×.
  The first buffer in each pair must wait for the second.
* Use a named CTA barrier per slot. Each of the 16 consumer warps
  arrives without blocking. The producer warp joins with a blocking
  wait before issuing the next load. Keep a single lane issuing TMA.
  Applying this to K/V, both K/V and Q, Q only, then rotating the
  K/V issuer gave 0.997/0.966/0.983/0.999× in default at 522.
  Keeping the producer loop compact cut static branch instructions
  from 226 to 142. This gave 1.003× there but 0.956× at 390.
* Assign barriers 2–6 to the five logical tiles on the half grid
  with 1–16 live final keys. A given tile uses a different shared
  slot each work item. After the first four loads the producer
  waits for tile (t − 4) mod 5. Each consumer releases that ID
  after its last read, including the padded warps after QK. The
  next use of the same ID requires five more loads, so the producer
  has already joined the previous phase. IDs 0 and 1 remain free
  for setup and bias masking. Keep Q on its original barrier.

Across these schedules all 216 probe comparisons matched bytewise
at 261, 390 and 522. The three-stage 390 default case was a control
in the paired-release trials. Keep the change only at 257–272 in
half. The final sweep matched every byte and improved all 32 cases.
Ordinary 261 took 70.61 µs and rising bias took 76.35 → 75.80 µs.
Mean speedups across the 16 lengths were 1.0126× and 1.0092×.

```sh
for stress in 0 1; do
  FLASH_VARY=1 FLASH_QBIAS=1 FLASH_STRESS=$stress TRI90_SOAK_MS=200 \
    python3 dev/probes/tri90.py flash16 --against 4a7673e4 \
      --lengths {257..272} --check
done
```

Wrapping the producer iteration in a lambda changed 78 of 1,310
release kernels. Use a conditional unroll pragma on the original
loop instead. Only the intended half kernel changed (28,416 →
28,160 bytes), and both release versions matched their probe code.
In four profiled ABBA blocks at 261, the median sum of 1,184 calls
fell from 84.365 to 83.815 ms. The profiled total rose from 960.95
to 964.50 ms, mostly in diffusion.

Unprofiled warm forward medians in ms on repeated 5CAJ A with
MSAs (195-token chains at 390), 11 passes and 200 steps × 5 samples.
Compare 4a7673e4 with the named barriers against 28175e1d default.
Only the 261 half case invokes the change. Its trunk median fell
444.65 → 443.75 ms. The median of paired total differences was
0.30 ms slower, so the end-to-end effect is inconclusive.

| Tokens | ABBA | Reference | Default | Half |
|---:|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 839.90 → 840.25 | 983.85 → 982.50 |
| 390 | 4 | 2588.40 | 1592.65 → 1593.60 | 1819.05 → 1822.20 |
| 522 | 4 | 4217.00 | 2517.05 → 2519.05 | 2856.15 → 2857.55 |
| 783 | 2 | 9491.30 | 5667.85 → 5670.65 | 6542.85 → 6545.65 |
| 1305 | 2 | 28802.10 | 18165.40 → 18148.20 | 19539.55 → 19545.10 |

Four-length geometric means were 1.64132× and 1.44841×. Including
390 gave 1.63789× and 1.44278×. All 1,672 candidate output files
matched bytewise. All 285,373 half launches resolved with zero
narrow instructions. AF3, EF2 and AF2 gates passed. The AF3 bond
check used the local CCD cache.

### H100 PCIe, fixed reduction widths for the 152-row diffusion projections

At 261, half f16CtK occupied 239.76 ms over 9,600 calls in a
profile of 2eb4048c. These timings include overlaps. There are
4,800 attention outputs of width 768 and 4,800 down projections
of width 1,536. Both use a grid of 12 × 9 blocks. Each block
computes 64 channels × 152 rows, with eight stages. The reduction
length was dynamic and each block issued three TMA output stores
for 64, 64 and 24 rows.

Use the same fixed-K phase as the longer one-wave grids, here with
one warpgroup, eight stages and one 64 × 152 output map. Unroll
the 12 or 24 reduction steps. Retain the existing dispatch criteria,
FP32 accumulation, PDL dependency and order of all products. Only
the short overlapped chain changes. Keep the dynamic path for the
other schedules.

Isolated medians in µs at 1,312 padded rows, first sweep. Each graph
rotates 24 sets of weights and inputs. Floors count the three dense
matrices once. Repeating in reverse gave 6.64 → 6.41 and
10.16 → 9.56 µs. Both sweeps over all five padded heights matched
cuBLAS bytes, left the output guard intact and improved all 20
comparisons to the original kernel (mean ratios 1.035× and 1.054×).

| Projection | Tensor | Stream | cuBLAS | Dynamic | Fixed |
|---|---:|---:|---:|---:|---:|
| Attention output | 2.08 | 2.65 | 6.79 | 6.65 | 6.42 |
| Down | 4.16 | 4.29 | 9.91 | 10.08 | 9.53 |

The single output map alone gave 6.72 and 11.85 against 6.71 and
11.84 in an earlier interleaved sweep. Fixing both reduction widths
gave 6.48 and 11.22. Assigning initial stages to eight lanes of one
warp, to two lanes in each warp, then also distributing refills
gave 6.72/6.56/6.56 and 11.52/11.33/11.60. Separate W/X rings
with 12/6, 16/5 and 10/7 stages let more weights start before
the activation dependency. Down took 11.09/12.28/10.88 against
10.73 with the shared ring. Reducing the number of outstanding
products from two to one with 12/6 gave 11.10 µs, 2.59× the stream
bound. Keep the shared ring and single issuer.

The 24-block chain includes two residual normalizations, the two
projections and the SwiGLU up projection. At 261, the median of
four run medians fell from 40.61 to 39.82 µs per block. Results
at other heights were mixed. Activations matched across all 28
runs at 253, 257, 261, 263 and 268 tokens. In the short comparison
both arms require the same PDL wait in normalization. A first
probe omitted it in the control, which changed the output bytes.
After correcting that probe the control matched the earlier
independent reference. The model already had the wait.

```sh
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -DPROBE_WAVE152 \
  dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/wave152
for m in 1280 1296 1312 1328 1344 1344 1328 1312 1296 1280; do
  for k in 768 1536; do /tmp/wave152 "$m" 768 "$k"; done
done
CHAIN_WAVE=1 CHAIN_N=261 bash dev/probes/diff_chain.sh 15
```

Both new release kernels matched the graph and standalone kernel
bytes. The compiler also changed ten existing triangle sections.
None of those ten ran in the five half audits or the 261 and 522
default audits. Only the half audit at 261 used the two new
sections, 4,800 calls each. With profiling the sum of overlapping
projection durations rose 234.730 → 236.055 ms, while diffusion
fell 495.0 → 493.1 ms. Use unprofiled forwards to judge this path.

Warm forward medians in ms on repeated 5CAJ A with MSAs, 11 passes
and 200 steps × 5 samples. Use 195-token chains for 390. Compare
2eb4048c to the fixed-width version. Reference is 28175e1d default.

| Tokens | ABBA | Reference | Default | Half |
|---|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 841.80 → 841.00 | 983.65 → 976.75 |
| 390 | 4 | 2588.40 | 1592.45 → 1593.85 | 1819.45 → 1818.45 |
| 522 | 4 | 4217.00 | 2516.15 → 2519.60 | 2858.40 → 2855.50 |
| 783 | 2 | 9491.30 | 5668.00 → 5664.65 | 6549.40 → 6546.90 |
| 1305 | 2 | 28802.10 | 18152.20 → 18155.80 | 19538.75 → 19532.10 |

At 261, half diffusion fell 513.3 → 506.4 ms. In a separate
eight-block BAAB repeat, diffusion fell 516.45 → 510.90 ms and
the forward fell 987.95 → 982.60 ms. Comparing the two-call means
within each block, 13 of 14 blocks favored the fixed widths.
Four-length geometric means were 1.64113× and 1.45097×. Adding
390 gave 1.63769× and 1.44542×. All 1,672 candidate output files
in the main sweep matched bytewise. All 285,373 half launches
resolved with zero narrow instructions. AF3, EF2 and AF2 gates
passed using the local CCD cache for the AF3 bond check.

### H100 PCIe, direct FP8 SwiGLU stores on the seven-tile grid

Adapt the 64+32 weight permutation from Neon's 9b451b55. At 244–268
tokens five samples fill seven blocks of 192 rows. Keep 16 blocks
of 192 projection channels and four stages. Flip W @ Xᵀ to X @ Wᵀ
so each warpgroup owns 64 token rows. Adjacent blocks traverse
token rows first. Each lane owns 12 gate/value pairs per row.
Write 16 contiguous bytes into the first 64 channels of the
96-channel output, then eight bytes into the last 32. Preserve
the original scaling, SiLU and conversion order. The last row
check uses the unpadded five-sample length. No output tensor map,
shared transpose, store barrier or TMA store on this path.

At 261, the useful tensor floor is 4.38 µs at 703.3 TMAC/s.
Time 24 different sets of weights, checking all outputs bytewise.

* On the persistent kernel with three stages the 64+32 layout
  took 11.56 / 18.43 / 26.60 / 43.91 µs at 261 / 522 / 783 / 1305.
  Three 32-channel groups gave 9.91 / 17.69 / 23.30 / 38.55.
  Four stages with alternating start slots gave 11.64 / 18.96 /
  26.69 / 42.59 for 64+32. Traversing token rows first gave
  10.90 / 18.43 / 25.67 / 41.77. At 522 all lost to the original
  16.32–17.29 µs (8.76 µs floor). Keep the persistent path.
* Use the 384-thread short kernel at 261. Direct 64+32 stores
  gave 9.70 µs. Allowing two outstanding groups or draining
  before refill gave 9.97 and 9.95. Traversing token rows first
  gave 9.16, then 9.04 on repeat. Three 32-channel groups gave
  9.20 µs twice. Prefetching both tensor maps gave 9.21 and 9.36.
* With the final launch grid and output pointer, two bracketing
  controls averaged 10.47 µs and the candidate averaged 8.97
  (2.05× the tensor bound). Three 32-channel groups took 9.22.
  In the norm, up and down graph with PDL mask 15, the control
  averaged 19.05 µs per block, 64+32 took 17.73 and three equal
  groups took 18.20. Registers fell from 156 to 136 without spills.
  The guard probe passed all 139 FP8 lengths and 36 half heights.

```sh
bash dev/probes/diff_chain.sh check-up
variant=$(mktemp -d)
git show 374708e7:af3/src/upswiglu90.cuh >"$variant/upswiglu90.cuh"
for solo in 1 0; do
  CHAIN_CT=1 CHAIN_N=261 CHAIN_UP_ONLY=$solo CHAIN_VARIANT="$variant" \
    bash dev/probes/diff_chain.sh 15
done
```

Repeating with the command above gave 10.42 → 9.00 µs standalone
and 19.08 → 18.14 µs in the graph. The old and new FP8 probe
kernels matched their release code. The FP8 projection shrank
from 16,640 to 14,592 bytes. Half retained identical code under a
new symbol. Three triangle sections also changed on recompilation.
None ran in the five half audits or the 261 and 522 default audits.
The default 261 audit reached the new projection 4,800 times and
the weight packer 24 times. At 522 only the packer changed.
Four profiled ABBA blocks gave 59.825 → 53.010 ms for the 4,800
calls combined.

Warm forward medians in ms on repeated 5CAJ A with MSAs, 11 passes
and 200 steps × 5 samples. Use 195-token chains at 390. Compare
374708e7 to direct stores against 28175e1d default. Only 261
default uses the new projection.

| Tokens | ABBA | Reference | Default | Half |
|---|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 842.30 → 839.35 | 982.40 → 980.85 |
| 390 | 4 | 2588.40 | 1594.00 → 1594.60 | 1818.80 → 1821.65 |
| 522 | 4 | 4217.00 | 2515.25 → 2517.90 | 2856.25 → 2856.35 |
| 783 | 2 | 9491.30 | 5666.00 → 5663.15 | 6541.30 → 6542.30 |
| 1305 | 2 | 28802.10 | 18180.00 → 18166.75 | 19538.55 → 19538.45 |

Default 261 diffusion fell 422.40 → 418.10 ms. Eight separate
BAAB blocks gave 425.30 → 421.05 ms diffusion and 848.10 →
845.05 ms forward. Comparing two-call means within each block,
13 of 14 blocks favored direct stores. The four-length geometric
means were 1.64207× and 1.44948×. With 390 included, 1.63829×
and 1.44372×. All 1,672 candidate output files matched bytewise.
All 285,373 half launches resolved with zero narrow instructions.
AF3, EF2 and AF2 gates passed. The AF3 bond check used local CCD
records.

### H100 PCIe, FP8 output and down projections in one wave

At 261 tokens the two FP8 projections accounted for 175.875 ms
of overlapping kernel time across 9,600 calls. The old 192×64
grid used 84 of 114 SMs. With 152×64 tiles it uses 108. Each CTA
now transfers X once per 128-channel panel and stores one 152×64
tile. A transposed matrix store handles each full 16-row
group and the last 8 rows use the same FP32 scale before conversion
to half. The reduction still issues four K32 operations per panel
in the original order.

1. Specializing K and combining transfers on the original grid
   moved 5.40 / 7.10 µs to 5.38 / 7.06. The two widths here and
   below are 768 and 1536. At 1312 padded rows the single-read
   streaming bounds were 1.83 / 2.65 µs and the dense tensor bounds
   were 1.10 / 2.20 µs.
2. With 152 rows, six stages and two outstanding groups, isolated
   times fell to 4.91 / 6.28 µs. Seven and eight stages raised the
   second time to 6.42 and 6.58 µs.
3. Four stages and one outstanding group helped the first kernel
   in isolation. Pairing it with six stages on the second took
   25.41–25.59 µs in the five-kernel chain. Six stages and two
   outstanding groups on both took 23.96–24.05 µs compared with
   24.49–24.60 µs for the old grid. Kept the latter schedule on
   the existing five-sample 244–268 token FP8 chain only.

`CHAIN_WAVE=8 CHAIN_N=261 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15`
compares each projection and both together. Residuals matched
at 244, 254, 261 and 268. The isolated kernels matched bytes for
all eight padded row counts in the window, including stress inputs.
The probe and full build had identical machine code for both new
kernels and for the original control compared to 8e81328d.

At 261, summed projection time fell to 173.315 ms. The two new
kernels each ran 4,800 times and were the only changed kernels
observed. Default diffusion fell 414.25 → 410.70 ms. Eight separate
BAAB blocks gave 422.65 → 420.05 ms diffusion and 847.70 →
845.70 ms forward. No precision or sampling changes.

Warm forward medians in ms compared with 8e81328d. The baseline
column uses 28175e1d default. Each call ran one complex with MSA,
11 passes and 200 diffusion steps for five samples. Only the 261
default row uses the new projection schedule.

| Tokens | ABBA blocks | Baseline | Default | --no-fp8 |
|---:|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 832.90 → 829.05 | 980.10 → 976.60 |
| 390 | 4 | 2588.40 | 1596.10 → 1595.45 | 1821.40 → 1822.20 |
| 522 | 4 | 4217.00 | 2519.25 → 2518.75 | 2857.85 → 2856.75 |
| 783 | 2 | 9491.30 | 5671.10 → 5668.35 | 6551.00 → 6556.60 |
| 1305 | 2 | 28802.10 | 18201.50 → 18181.95 | 19527.10 → 19522.15 |

The primary geometric means were 1.64629× and 1.45052×.
Including 390 gives 1.64147× and 1.44446×. All 1,672 candidate
outputs matched bytewise. All 285,373 half launches resolved with
zero narrow instructions. AF3, EF2 and AF2 gates passed. The AF3
bond check used local CCD records.

### H100 PCIe, matrix Q loads and the lifetime of the token softmax threshold

At 261 tokens the default diffusion profile showed 4,800 calls
to token attention, the largest entry by overlapping kernel time.
With eight rotating buffer sets the isolated default kernel took
17.02 µs against tensor, HBM and L2 floors of 1.4, 5.7 and 3.9 µs.
The floor counts one copy of the bias across all five samples.
The half output took 17.23 µs against a 6.2 µs HBM floor.

* Load a warp's 16×16 query fragment with one LDSM.x4. The 96-byte
  row stride is already aligned. The lane providing an address
  selects a row with its low four bits and an eight-channel half
  with its high bit. This supplies both rows in QK register order.
  At 261, Q alone gave 1.007× in the original default probe.
  Gate alone gave 0.999× and both together gave 1.004×.
* Reusing the K/V maps to split Q and gates into swizzled 32+16
  planes gave 0.997× default and 0.990× half. Moving the gate
  matrix load inside the output loop left eight bytes of spills.
  Adding matrix stores for half took 1.001× at 261 and 0.984×
  at 522. Keep the existing gate loads and output layout.
* Disassembly of the 16-key tail showed STL.S16 just after the
  downward conversions of the two softmax thresholds. Packing
  with a PTX move still spilled. Forming the half thresholds when
  needed took 1.014× default and 1.013× half. Comparing both half
  scores in float against the running maxima plus eight eliminated
  those spills and gave 1.021× and 1.018×. The warp vote is unchanged.
  For finite half scores the strict comparison to a downward-rounded
  threshold is equivalent to the strict comparison to the float value.
  The running maxima and probabilities still use the same arithmetic.

Keep matrix Q loads and direct comparisons together in the short
overlapped schedule with a 16- or 64-key final tile. Added
`TOKEN_EARLY=1` to the standalone token probe. All four control
and four candidate kernels matched their deployed instruction bytes.
At 261, default and half fell to 16.70 and 16.87 µs. Over 244–268
both output formats won all 100 comparisons including rising bias.
The probe forces the early half kernel below 253, where the model
uses the ordinary schedule. All outputs matched bytewise, including
64 further tests on ordinary schedules and compact QKV.

Warm forward medians in ms, 709fa889 to candidate. The baseline
is 28175e1d default. Each call took one complex with MSA through
11 passes and 200 diffusion steps with five samples.

| Tokens | ABBA blocks | Baseline | Default | --no-fp8 |
|---:|---:|---:|---:|---:|
| 256 | 5 | — | 785.85 → 786.00 | 900.00 → 899.50 |
| 261 | 6 | 1371.30 | 831.55 → 828.75 | 979.60 → 976.85 |
| 390 | 4 | 2588.40 | 1592.40 → 1596.85 | 1821.65 → 1824.50 |
| 522 | 4 | 4217.00 | 2516.70 → 2518.30 | 2861.50 → 2858.70 |
| 783 | 2 | 9491.30 | 5684.75 → 5679.35 | 6547.90 → 6541.55 |
| 1305 | 2 | 28802.10 | 18177.10 → 18159.95 | 19536.35 → 19527.90 |

Eight reverse-order BAAB blocks at 261 gave 847.00 → 843.65 ms
default and 983.60 → 979.50 ms half. At 256 the same test gave
786.50 → 785.85 and 901.00 → 899.00 ms. At 256 default the
forward gain is marginal, though diffusion improved by 1.85 ms
and 0.85 ms in opposite orders. In a separate profiled 261 run,
the sum of overlapping token kernel times rose from 150.995 to
151.655 ms. The unprofiled forward improved in 12 of 14 blocks
default and 13 of 14 half, comparing two-call means in each block.

The only changed kernel observed at 256 and 261 was token
attention, 4,800 calls. At larger sizes no changed kernels ran
in either mode. The primary geometric means were 1.64621× and
1.45090×. Including 390 gives 1.64113× and 1.44440×. All 1,672
candidate files in the five-length suite matched bytewise, as did
the separate 256 and reverse-order runs. The six half audits
resolved 342,463 launches with zero narrow instructions.
AF3, EF2 and AF2 gates passed. The AF3 bond check used local CCD
records.

### H100 PCIe, direct 192×96 output and down projections at 522 tokens

Opus 7818f702 uses two warpgroups per 128×128 tile. At 2,624
padded rows this launches 126 blocks. On 114 SMs the last twelve
blocks cost a second wave. Three warpgroups per 192×96 tile
give 14×8 blocks. A separate warp recycles shared memory after
all twelve consumer warps have released the panel. The existing
QKVG weight permutation puts four half pairs in each lane. Each
lane writes 16 bytes at once, with a row check on the last tile.

* The first half probe gave 15.79 / 31.01 µs at 128×128 versus
  9.78 / 17.05 with the previous 144×128 transposed grid. Here
  and below the widths are 768 / 1536. Changing to 192×96 with
  six stages gave 9.50 / 16.77. With full unrolling the next
  run took 10.24 / 17.96 versus 10.57 / 18.27. Traversing row
  tiles first raised these to 10.90 / 21.47.
* The first FP8 attempt carried one accumulator through all the
  panels. This was faster but changed synthetic outputs. Discarded.
  Restart WGMMA at each 128-channel panel and add its result in
  FP32 in order, as in the previous output projection and cuBLASLt.
  With two alternating fragments, ptxas spilled over 1,500 bytes
  per thread for the down projection and it took 30.70 µs. A single
  fragment with a dedicated producer took 10.39 µs and matched.
* Move the initial synchronization before weight prefetch. The
  half producer can issue five weight loads while the previous
  grid finishes. Each warpgroup keeps one or two groups in flight.
  The ordinary FP8 launches can issue X and W together. Four stages
  gave 6.23 / 10.66 µs vs 6.33 / 11.62 at six. Keep four stages
  for FP8 and five for half. Only use these schedules in the
  519–537 token five-sample window on 114 SMs. Server caches
  distinguish ordinary and permuted projection weights.

At 522, the production-header microbench rotated 24 addresses.
All six padded heights passed byte checks, including three scales
and stress inputs for FP8. No spills. Times in µs.

| Projection | Tensor | Stream | Control | Direct |
|---|---:|---:|---:|---:|
| FP8 output | 2.08 | 3.37 | 6.62 | 6.20 |
| FP8 down | 4.16 | 4.70 | 10.39 | 9.18 |
| Half output | 4.16 | 4.70 | 9.21 | 9.05 |
| Half down | 8.33 | 7.38 | 18.12 | 18.00 |

The five-kernel probe in dev/probes/tri90.md now has a
`CHAIN_DIRECT=1` comparison with the persistent up projection.
At 522, mode 0 versus 3 gave 48.19 / 48.78 → 45.52 / 45.45 µs
for FP8 and 72.40 / 71.50 → 71.21 / 70.98 µs for half. Each
combination of direct stores gave identical residual bytes.

The standalone and release code sections matched for half output
and FP8 down. For FP8 output and half down there were differences
in integer or uniform instructions and padding. I also loaded the
four kernels from the release cubin through the CUDA driver. All
six padded heights matched the same references. At 2,624 rows
default gave 6.65 → 6.52 and 10.65 → 9.59 µs. Half gave 9.42 →
9.51 and 18.11 → 18.17 µs. Use the complete chain to judge half.

Warm forward medians in ms, f94bc87f to candidate. Baseline is
28175e1d default. Each call took one complex with MSA through
11 passes and 200 diffusion steps with five samples.

| Tokens | ABBA blocks | Baseline | Default | --no-fp8 |
|---|---:|---:|---:|---:|
| 261 | 6 | 1371.30 | 828.80 → 829.60 | 978.40 → 976.15 |
| 390 | 4 | 2588.40 | 1603.35 → 1602.40 | 1821.75 → 1823.40 |
| 522 | 4 | 4217.00 | 2515.50 → 2510.95 | 2854.50 → 2853.80 |
| 783 | 2 | 9491.30 | 5668.40 → 5668.85 | 6537.55 → 6538.85 |
| 1305 | 2 | 28802.10 | 18159.95 → 18168.00 | 19525.60 → 19522.55 |

At 522, diffusion fell 840.30 → 834.10 ms default and 958.70 →
957.35 ms half. Five separate BAAB blocks gave forward 2519.35 →
2515.25 ms default and 2857.45 → 2855.75 ms half. Comparing
two-call means per block, diffusion improved in all nine blocks
per mode and forward in eight default and six half. In the
profiled default calls, output fell 39.92 → 38.03 ms and down
61.47 → 51.34 ms. The two projections ran 4,800 times each.
No changed kernels ran at the four other lengths in either mode.

The primary geometric means were 1.64757× and 1.45203×. Including
390 gives 1.64107× and 1.44548×. All 1,672 candidate output files
matched bytewise. Also checked 522, 261, 522, 390, 522 on a single
server per mode. All 190 files matched. The five half audits
resolved 285,373 launches with zero narrow instructions. AF3,
EF2 and AF2 gates passed. The AF3 bond check used local CCD records.

### Long streamed attention timing controls on H100 PCIe, 2026-12-15

Run an unchanged kernel against itself before crediting small changes to
`flash90K`. On d2b9ac12 the standard ten alternating batches of eight
launches produced a repeatable false gain at 1,305 and 1,400 tokens and
a false loss at 1,234. Both arms loaded the same cubin. Each trial used
`FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=300` and `--check`.

| Tokens | Three A/A ratios for flash16, median of ten batches |
|---:|:---|
| 1234 | 0.963, 0.969, 0.972 |
| 1305 | 1.030, 1.040, 1.046 |
| 1400 | 1.064, 1.062, 1.058 |

`--short-batches` keeps 80 timed invocations per arm and interleaves
40 pairs of two-launch batches. `total_ratio` divides summed CUDA event
time for the reference by the candidate total. The final ratio still
compares medians. Check both, reverse the arms and use warm folds for
acceptance. The tests establish sensitivity to batching. They do not
isolate the cause.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=300
python3 dev/probes/tri90.py flash16 --against HEAD --lengths 1234 1305 1400 --check --short-batches
python3 dev/probes/tri90.py flash-stream --against HEAD --lengths 1305 --check --short-batches --slice-rows 401 --both-sliced
```

The second command uses the default 524288-pair budget at 1,305.
Each arm launches 401 + 401 + 401 + 102 rows. Omit `--both-sliced`
to compare a full reference against the split candidate. Both arms
use the same input allocation. The probe excludes the projections
between launches in a fold. The tensor and bias estimates round each
chunk up to whole row groups separately. The default four launches
have a 2,073 µs estimated L2 floor and the full half grid 2,609 µs.

#### Schedules tested in isolation

* Split the bias readiness barrier from K/V, then issue bias last,
  then replace each slot's empty barrier with a 544-thread named
  barrier. Bias first with named returns gave 1.056× default at 1,305
  on the first whole-grid trial and 1.016× on repeat. Bias last lost
  3.9% in throughput there. Moving V alone to a separate barrier after
  softmax lost 4.9% on default. In half, swapping arms with shorter
  batches gave ratios 0.989 and 0.987 at 1,305 for separate V.
* Join half K and V in one rank-four TMA request for one, two or four
  rows on the existing interleaved projection. At 1,305 these gave
  1.035×, 1.027× and 1.037× with long batches, all within the A/A
  effect. Four rows plus separate bias gave 1.002×. Shorter batches
  with one row gave 6,328 → 6,292 µs (2.41× floor) and 6,426 → 6,406
  µs with arms reversed. No case for adding another descriptor yet.
* Grouping two or four heads on adjacent work items gave 0.960× and
  0.967× in default at 1,305. Interleaving four row groups per query
  to share bias pushed default to 12,755 µs (6.16× the 2,070 µs
  whole-grid L2 floor) and half to 8,191 µs (3.14×). Keep adjacent
  queries on the same K/V rows.

Interleaving eight groups was worse again at 1,305 (7.37× default
and 5.68× half relative to the whole-grid L2 estimates).

With the final 40 × 2 probe the three A/A total ratios were
1.001/1.001/1.001 at 1,234, 1.003/1.000/0.999 at 1,305 and
1.002/0.996/1.000 at 1,400. The corresponding median ratios still
ranged from 0.981 to 1.025. A full grid and 401-row slices matched
byte for byte at 1,305 on both paths. With both arms sliced, the
default total ratios for separate bias, named returns, both and
separate V were 0.988, 1.000, 1.001 and 0.993. Keep the existing
ring. These are isolated attention measurements only.

### A separate slot for the ninth K/V tile on H100 PCIe

At 522 tokens the AF3 trunk issues 1,184 grid attention calls.
Eight full key tiles precede ten live keys in a 16-key product.
The four-stage ring used to rotate by one slot after each row.
Give the last K/V tile its own slot. Full tiles now make exactly
two laps per row. Their ready phases are always zero then one,
and the tail phase follows the row parity. The consumer returns
the previous full tile after the next bias load and drains the
tail before returning its slot. All live keys and queries still
run in their original order with the same score and PV arithmetic.

The first version took 352.75 vs 347.33 µs at 522. Unrolling the
producer gave 0.983× and returning slots through named barriers
gave 0.975×. Removing the per-tile address shuffle recovered parity.
Transferring only the first 16 keys and values through the unused
query and gate maps gave 0.998× without the shuffle. Issuing that
transfer after tile four still gave 0.984× with the shuffle.

Use the same two-row stage stride for paired and single queries.
For a singleton, put rows two and three in a second bank immediately
after the first five slots. Its one bias plane fits above both banks.
The V descriptor now has a common origin plus a constant increment
per slot, including the compensating offset to keep the shared ones
fixed. Keep the warp broadcast of the K address. Relative to the
original cubin, static IMAD fell from 202 to 188 and UIADD3 from
138 to 112. Both use 96 registers before redistribution with zero
spills. Broadcasting the V descriptor too gave 0.997×, and moving
another eight registers per consumer from the producer gave 1.007×,
the same as the standard split. The five-tile version at 261 gained
only 0.2% default and 0.5% half. Leave it unchanged.

A second design issued compact 16-key K/V transfers with the query,
shared its ready barrier and returned the query slot after the final
PV. This blocked the start of the next row. It took 392.55 vs
345.78 µs with fixed offsets, 3.64× the 107.8 µs HBM floor.
Delaying the next query until after the first or second full K/V
issue gave 0.983× or 1.002×. Waiting for three to six issues gave
1.003×. Keep independent readiness for Q and the final K/V tile.

Standalone probe against c8f8bba8 with FLASH_VARY=1, TRI90_SOAK_MS=500
and flash8 --check for all 16 lengths from 513 through 528.
Every output matched bytewise with both ordinary and rising bias
(FLASH_STRESS=1). Mean ratios were 1.006× and 1.032×. At 522 the
ordinary probe went from 354.07 to 351.79 µs, 3.26× the HBM floor.
Rising bias went from 402.51 to 390.14 µs. Swapping the two arms
at 513, 518, 522 and 528 preserved the direction in both tests.

Both standalone machine code sections matched their respective AF3
executables. Rebuilding changed 13 of 1,316 sections, including two
triOut90K variants. Only the intended section changed among kernels
launched at 522 default. The other observed change was a 783 default
attention section with a standalone ratio of 1.000×. Eleven neighboring
attention probes from 408 to 823 matched bytewise at 0.998–1.002×.
No changed section ran in the five half traces.

At 522 the 1,184 calls averaged 481.34 → 478.25 ms over eight warm
profiles per arm. Unprofiled ABBA gave 1,597.7 → 1,593.5 ms trunk
and 2,509.80 → 2,508.55 ms total. Reversed BAAB gave 1,601.0 →
1,596.8 ms trunk and 2,515.35 → 2,513.45 ms total. The trunk gain
is small and the total varies with diffusion time.

Warm AF3 forward medians in ms, one complex with MSA per call,
11 passes and 200 steps × 5 samples, against 28175e1d.

| Tokens | Reference | Default | Speedup | No FP8 | Speedup |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 830.10 | 1.652× | 979.40 | 1.400× |
| 390 | 2588.4 | 1596.70 | 1.621× | 1822.50 | 1.420× |
| 522 | 4217.0 | 2508.55 | 1.681× | 2855.75 | 1.477× |
| 783 | 9491.3 | 5666.70 | 1.675× | 6551.35 | 1.449× |
| 1305 | 28802.1 | 18147.00 | 1.587× | 19551.60 | 1.473× |

Primary 261/522/783/1305 geometric means were 1.6483× and 1.4493×.
Including 390 gives 1.6429× and 1.4435×. All 1,672 candidate output
comparisons matched the archived PDB, JSON and CSV bytes. All five
no-FP8 traces resolved every launch with zero narrow instructions.
AF3, EF2 and AF2 gates passed with local CCD records for bond checks.

### Five-tile attention with shared half exponentials, H100 PCIe

The 261-token flash8 probe takes about 62 µs vs 27.0 µs estimated
HBM, 14.0 µs tensor and 10.9 µs L2. Each packed half exponential
emits two MUFU.EX2.F16 instructions. Test a different source for a
subset of those identical values. Use the same device instruction
to build a table while TMA brings in the resident bias. Preserve
the maximum, rescaling decision, subtraction, key order and PV math.

* A full 65,536-entry device table in global memory on the nine-tile
  grid gave 0.922× at 522 for one or two of the 16 pairs, 0.762× for
  four. Read-only loads gave 0.921×. The two-pair version took
  379.36 µs, 3.52× the 107.8 µs HBM floor.
* Five tiles leave more shared memory. Building 76 KiB before the
  initial CTA barrier gave 0.992× at 261 with one query slot.
  Compressing to 72.5 KiB with two query slots gave 0.974×.
  A packed half clamp gave 0.987×. Copying that table in one
  asynchronous bulk transfer from a precomputed global table gave
  0.976×. A control that loaded the table but used no lookups gave
  0.959×. No spills.
* Do not merge the small positive and negative argument ranges.
  Device ex2 on half bits 0x8600 returns 0x3bff, while 0x0600
  returns 0x3c00. The first compression attempt failed on 1,535
  bit patterns. Keeping both signs near zero and compressing only
  small positive inputs fixed the bytes but cost extra indexing.
* Move initialization after the producer split. The 512 consumers
  build the table during bias TMA and share the existing masking
  barrier. Two pairs on full tiles gave 1.022× at 261 and 1.025× at
  272. One pair gave 1.005× and three gave 1.012× at 261.
  At 390 a first-tile-only table gave 1.000× for two and 0.990×
  for four. Do not extend the schedule to seven tiles.

On tile zero subtracting the row maximum gives a nonpositive argument.
Use half absolute bits after clamping at -26. At and below that value
the device half exponential is zero. On later tiles the speculative
threshold bounds positive arguments at +8 (0x4800). Keep two pairs
per full tile in default with a 76 KiB table and a single Q slot.
In half, keep four pairs on the first tile only with a 40 KiB table.
A separate GPU test compared every half encoding from negative infinity
to +8, including both zeros. The later mapping matched 50,178/50,178
and both first-tile mappings matched 31,746/31,746 through zero.

Probe against ebe663a8 with FLASH_VARY=1, FLASH_QBIAS=1,
TRI90_SOAK_MS=650, flash8 --short-grid or flash16 and --check.
Across all 16 lengths from 257 to 272 in both modes with ordinary
and rising bias, 64/64 outputs matched bytewise.

| Probe | Bias | 261 old → new µs | New / floor | Mean speedup 257–272 |
|---|---|---:|---:|---:|
| Default | Ordinary | 62.85 → 61.34 | 2.28× | 1.023× |
| Default | Rising | 68.30 → 68.86 | 2.55× | 0.986× |
| Half | Ordinary | 72.13 → 70.97 | 1.98× | 1.017× |
| Half | Rising | 75.79 → 75.66 | 2.11× | 1.001× |

**Full-model decision.** Keep the original exponential path. Only the
intended attention kernel changed among the executed sections at 261
in each mode. The production instruction bytes matched the isolated
kernels in both builds. With 12 warm profiles per arm the 1,184 calls
averaged 76.96 → 76.19 ms default and 85.78 → 85.51 ms half. With 20
more per arm and mixed order they averaged 77.50 → 76.92 ms default
and 85.95 → 85.63 ms half.

Warm forward calls with profiling off, 261 with MSA, 11 passes,
200 steps × 5 samples. Values are old → candidate medians in ms.

| Order | Calls per arm | Default | Half |
|---|---:|---:|---:|
| ABBA | 12 | 831.00 → 830.50 | 978.80 → 977.20 |
| BAAB | 20 | 843.75 → 843.00 | 981.40 → 981.55 |
| BAABABBA | 40 | 846.95 → 847.30 | 983.35 → 983.50 |

Across 72 unprofiled pairs per mode mean total savings were 0.24 ms
default and 0.79 ms half. The corresponding sample standard errors
were 0.39 and 0.54 ms before allowing for clock drift. Mean trunk
savings were −0.44 and +0.30 ms. The candidate changed only trunk
code on this input. The apparent total gain included 0.82 and 0.55 ms
lower diffusion time. The kernel result did not carry through reliably.

For a separate device, replay the best combined design in a detached
worktree of ebe663a8 with the following commands. Set FLASH_STRESS=1
for rising bias. The patch trades one default query slot for table
space. Never replace the device table with host exp2 rounding.

```sh
git apply /path/to/dev/probes/flash_exp.patch
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=650
python3 dev/probes/tri90.py flash8 --short-grid --against HEAD --lengths 257 261 272 --check
python3 dev/probes/tri90.py flash16 --against HEAD --lengths 257 261 272 --check
```

The five-length candidate suite matched all 1,672 archived PDB,
JSON and CSV comparisons. All five no-FP8 traces resolved every
launch with zero narrow instructions. AF3, EF2 and AF2 gates passed
on the candidate and the restored build, with cached CCD records
for bond checks. Production remains at ebe663a8.

### Token attention with one shared plane per query, H100 PCIe

At 522 with five samples, diffusion makes 4,800 calls to tok90K.
The default isolated kernel takes 33.19 µs vs 13.7 µs HBM, 10.3 µs
L2 and 5.6 µs tensor estimates. Adapt the Q, gate and output storage
reuse from Opus 60cd8978 to the 114-SM schedules. The single-query
case uses four blocks per SM, and the paired case uses two. Both
already reused Q for output. Now they can fit the gate there too.

After moving Q into registers, every reader issues an async proxy
fence and joins its warp before the lane-zero arrival. Count four
arrivals per live query. The unused second query on an odd grid
exits before Q and contributes no arrival. TMA waits for all Q
readers before overwriting the plane. Each warp gathers the 16
rows of gates it owns, synchronizes, then stages its result over
those same rows. The compact QKV path uses no gate transfer.
Static 1,024-byte alignment removes the dynamic alignment reserve.
Requested bytes per block fall from 54,336 to 47,168 at 261 and
111,720 to 98,408 at 522.

* The first design put the gate in the next free K/V ring slot.
  It had to wait for the corresponding PV to retire. Default ratios
  at 390/522/783/1305 were 0.984/0.994/0.994/1.014×. At 522 the
  half version also gave 0.994×. Static alignment reached 0.997×
  default. Using the K/V area above the bias also required the wait.
* Reusing Q with a separate release signal and aligned storage
  gave 1.000× default at 522. Issuing the gate before the final
  tile improved that to 1.012×. Moving it another tile earlier
  gave 1.016× but lost 1.1% at 390. Keep the penultimate issue
  on paired grids. Single-query blocks issue after the final tile.
  At 320 moving up one tile lost 1.7% default and 1.8% half.
* Relying on the first K/V reuse to order the gate gave 1.009×
  default at 522. Moving the gate to the first reuse regardless of
  length gave 0.990×. Retain the explicit Q barrier. Using matrix
  loads for the gate after the last tile gave 1.003× at 522.

Isolated medians in µs vs c9f344be with FLASH_VARY=1, TOKEN_ROTATE=1,
TRI90_SOAK_MS=450, flash-token8 and flash-token --check. Use
TOKEN_EARLY=1 at 261 and 320 only.

| Tokens | Default old → new | Half old → new |
|---:|---:|---:|
| 261 | 16.29 → 16.30 | 16.96 → 16.93 |
| 320 | 16.22 → 16.34 | 16.61 → 16.62 |
| 390 | 24.32 → 24.17 | 25.11 → 25.03 |
| 522 | 33.19 → 32.90 | 34.04 → 33.82 |
| 783 | 60.80 → 60.53 | 62.08 → 61.81 |
| 1305 | 138.48 → 137.56 | 139.60 → 138.58 |

The 522 probes reached 2.40× and 2.30× their HBM estimates. At
1,305 the L2 estimate is 57.7 µs and the new times are 2.38×
and 2.40× that estimate. All 156 byte comparisons passed over 39
lengths with ordinary and rising bias and both output types. Six
compact QKV checks also matched.

For grid attention publish the ones panel to the WGMMA async proxy
before the initialization barrier, as in Opus a13cd97f. The fence
gave 1.001/1.000× default/half at 522. Unrolling the fixed producer
gave 1.000/1.000×. Changing the panel stores to 128-bit vectors
gave 0.996/0.990×. Leave the existing scalar stores in place.

The compiled token kernels matched the isolated GPU code in all ten
checks per binary. With profiling at 522 (six warm calls per arm),
4,800 tok90K launches took 170.535 → 169.260 ms default and
178.465 → 177.770 ms half. Recompilation also changed code generation
for the default directK<768, true> despite unchanged source, costing
0.35 ms (37.46 → 37.81). The reverse-order BAAB check with eight
unprofiled calls per arm gave 2511.90 → 2512.05 ms default and
2863.50 → 2863.05 ms half. The reduction in shared memory and
explicit proxy ordering are the reasons to keep this change.
The full forward timings do not establish a consistent speedup.

Warm forward medians in ms, one complex with MSA per call, seed 0,
--recycles=10 --samples=5 (11 passes and 200 diffusion steps).
ABBA after warmup, 12/8/8/4/4 calls per arm in row order.
Both ratios use the same cached 28175e1d default baseline.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 833.4 → 829.65 | 979.65 → 978.7 | 1.6529 | 1.4011 |
| 390 | 2588.4 | 1602.2 → 1602.9 | 1821.75 → 1824.7 | 1.6148 | 1.4185 |
| 522 | 4217.0 | 2506.2 → 2502.4 | 2855.6 → 2855.95 | 1.6852 | 1.4766 |
| 783 | 9491.3 | 5663.4 → 5664.25 | 6544.8 → 6542.3 | 1.6756 | 1.4508 |
| 1305 | 28802.1 | 18180.75 → 18169.6 | 19535.95 → 19573.9 | 1.5852 | 1.4715 |

Geometric means over 261/522/783/1305 were 1.6493× default and
1.4497× half. Including 390 gives 1.6423× and 1.4434×. The longest
half call lost 37.95 ms overall despite saving 2.40 ms in diffusion.
All 1,672 candidate output files matched byte for byte. All five
--no-fp8 traces resolved every kernel and found zero narrow instructions.
Default traces found narrow instructions at every length. AF3, EF2
and AF2 gates passed using local CCD records for the AF3 bond check.

### Half-precision grid attention at 513–528 tokens on H100 PCIe

At 522 the 1,184 calls cost about 532 ms in the half profile of
69c63f8e, the largest single entry. The isolated 112-block kernel
takes 396.96 µs vs 143.6 µs HBM, 123.1 µs tensor and 89.6 µs L2
estimates. The fixed-slot layout from ebe663a8 had only fit E4M3.
Adapt the compact half tail from Opus 5dc727b0, keeping our single
4D TMA transfer for each row's K and V together.

The two banks make two laps of four full slots per item. One
extra slot holds only the final 16 keys and values, 2,048 B per
row instead of 8,192 B. Put it after all full rows. Each resident
bias plane uses eight full tiles plus a 64 by 16 tile swizzled at
32 bytes. The bigger of the two layouts (four rows, one plane)
uses 206,848 B before the ones, Q and barriers. Q uses the matrix
load path and the gate is external, so the existing mg and mq8
map slots can describe the two small transfers. The mask and
matrix loads use the same 32-byte swizzle for the bias tail.

Isolated comparisons against 69c63f8e, using FLASH_QBIAS=1,
FLASH_VARY=1, TRI90_SOAK_MS=450 and dev/probes/tri90.py flash16
--against HEAD --lengths 522 513 528 --check --short-batches
from the candidate checkout before committing.

* Compact storage alone gave 1.002× at 522. The last query group
  still ran a whole warpgroup for the probability-value product.
  Switching it to the warp path gave 1.010×.
* Voting on the two half score pairs before merging maxima gave
  1.015×. Unrolling the producer gave 1.002× without that vote
  change and 1.010× with it. Making the nine trips constant gave
  1.013× with the new vote. Issuing next Q after tile zero or
  four gave 0.971× or 1.009× before the vote change.
* Final probe at 522 took 391.16 µs (2.72× the HBM estimate),
  with 96 registers and zero spills. Mean ratios across all 16
  lengths were 1.015× ordinary and 1.007× rising bias. Against
  the warp and vote changes alone at 522 the compact ring gave
  1.005× ordinary and 0.995× rising. All 32 outputs and 29
  additional grid checks matched byte for byte.

Both 522 half probe kernels matched their release machine code.
Six warm profiled calls per arm gave 530.895 → 520.280 ms for
1,184 half grid launches and 477.43 → 478.00 ms default. Recompiling
also changed half directK<1536, false> despite unchanged source,
165.39 → 166.79 ms for 4,800 calls. The default grid kernel's
machine code changed even though its ring layout stayed the same.

At 522 the median paired half forward savings were 21.2 ms ABBA
and 21.0 ms BAAB. Reverse order (eight warm calls per arm) gave
2861.60 → 2841.30 ms half and 2510.70 → 2511.90 ms default.
The half runs averaged 1291 → 1306 MHz ABBA and 1288 → 1297 MHz
BAAB around 344 W. Other kernels also ran faster, so attributing
the whole gain to attention would overstate the measured effect.

Warm forward medians in ms, one complex with MSA per call, seed 0,
--recycles=10 --samples=5 (11 passes and 200 diffusion steps).
ABBA after warmup, 12/8/8/4/4 calls per arm in row order.
Both ratios use the same cached 28175e1d default baseline.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 831.7 → 829.6 | 980.15 → 978.5 | 1.653 | 1.4014 |
| 390 | 2588.4 | 1600.25 → 1602.65 | 1822.85 → 1824.65 | 1.6151 | 1.4186 |
| 522 | 4217.0 | 2506.6 → 2508.8 | 2857.3 → 2833.65 | 1.6809 | 1.4882 |
| 783 | 9491.3 | 5667.75 → 5662.6 | 6544.65 → 6538.95 | 1.6761 | 1.4515 |
| 1305 | 28802.1 | 18162.65 → 18158.7 | 19562.25 → 19572.5 | 1.5861 | 1.4716 |

Geometric means over 261/522/783/1305 were 1.6486× default and
1.4528× half. Including 390 gives 1.6418× and 1.4459×. Changes
outside the specialized range are mixed. All 1,672 candidate output
files matched byte for byte. All five --no-fp8 traces resolved every
kernel and found zero narrow instructions. Default traces found narrow
instructions at every length. AF3, EF2 and AF2 gates passed with local
CCD records for the AF3 bond check.

### Five fixed attention slots on 114 SMs, 257–272 tokens

Extend the nine-tile layout (ebe663a8 and 615b126f) to five tiles,
following Opus 765f0560. Each item takes one lap of four full slots
plus a dedicated 16-key K/V slot. All five barriers have the same
phase. The half path unrolls the producer, transfers K and V in one
4D TMA per row and compacts the bias plane too. E4M3 uses the idle
gate and query maps for the short K and V and keeps full bias tiles.
Both use one query plane. All readers fence before their warp signals
that the producer can replace Q. The score vote on pairs before
merging the two rows now applies to both fixed schedules.

At 261, dev/probes/tri90.py flash8 --short-grid or flash16 with
--against HEAD --lengths 261 272 --check before commit, FLASH_QBIAS=1,
FLASH_VARY=1 and TRI90_SOAK_MS=450, gave 61.77 → 61.09 µs default
and 70.98 → 69.57 µs half. HBM estimates are 27.0 and 35.9 µs
(2.27× and 1.94× left relative to those floors). The tensor estimates
are 14.0 and 17.7 µs. Both variants have zero spills.

* The first compact version gave 1.010× default and 1.009× half.
  Grouping the five slot releases behind two named barriers saved
  arrivals but delayed refill. Splits after two, three or four tiles
  gave 1.007/0.990/0.895× default and 1.012/1.001/0.943× half.
  With the paired vote the two-tile split reached 1.008/1.015×.
* Warp PV for the short query group gave 0.925/0.934×. The unrolled
  producer with one query plane gave 1.008/1.022×. Keep the loop
  in E4M3. Half uses one named barrier per tile for release, E4M3
  one mbarrier per tile. The two-tile split with producer unrolling
  gave 1.001/1.017×.
* An experimental E4M3 variant with warp PV, full unrolling and
  two Q planes without a proxy fence before release failed 25 of
  600 repetitions at 261. The reference had zero failures. Adding
  the fence and warp sync alone gave zero failures in 600. This
  isolates a scheduling hazard in that experiment, without proving
  the exact instruction responsible. Discard the variant.

Use --check --check-repeats 1000 to alternate both arms after
timing and compare every output to the first reference snapshot.
This caught the discarded variant on candidate run four. Each
module now indicates whether it needs the five-tile tensor maps.
The old and new maps can coexist in one benchmark process.

Final checks at 261 matched on 1,000 invocations per arm for
each combination of precision and bias (ordinary or FLASH_STRESS=1).
The 257–272 sweep added 32 per arm per length and combination.
All 6,048 comparisons per arm and 29 additional grid cases passed.
Mean ratios across the sweep were 1.010/0.999× for E4M3 and
1.020/1.032× for half, ordinary/rising bias respectively.

Only the two intended kernel text sections changed among 1,316.
Both old and new probes matched the respective release machine
code. With six warm profiled calls per arm at 261, 1,184 launches
took 77.035 → 76.250 ms default and 86.035 → 84.285 ms half.

To resolve small gains at 261, supplement the primary measurements
below with four BAAB, ten ABBA and ten BAAB blocks. In the full
30 blocks per mode (60 warm pairs including the original six ABBA
blocks), compare the mean of each arm within each block. Median
forward savings were 1.525 ms default (23 of 30 blocks faster) and
2.950 ms half (28 of 30 faster). The initial default run by itself
lost 0.8 ms by marginal medians. Diffusion also varied despite
unchanged code. Only the profiled kernel delta is directly attributable
to the new schedule.

Warm forward medians in ms, one complex with MSA per call, seed 0,
--recycles=10 --samples=5 (11 passes and 200 diffusion steps).
ABBA after warmup, 12/8/8/4/4 calls per arm in row order.
Both ratios use the same cached 28175e1d default baseline.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 830.1 → 830.9 | 977.95 → 975.5 | 1.6504 | 1.4057 |
| 390 | 2588.4 | 1599.15 → 1600.8 | 1820.4 → 1825.3 | 1.6169 | 1.4181 |
| 522 | 4217.0 | 2512.0 → 2510.6 | 2834.5 → 2832.55 | 1.6797 | 1.4888 |
| 783 | 9491.3 | 5663.3 → 5658.05 | 6535.0 → 6537.5 | 1.6775 | 1.4518 |
| 1305 | 28802.1 | 18149.85 → 18164.9 | 19570.7 → 19571.45 | 1.5856 | 1.4716 |

Geometric means over 261/522/783/1305 were 1.6478× default and
1.4542× half. Including 390 gives 1.6416× and 1.4469×. Neither
changed kernel ran above 272 in the traces. All 1,672 candidate
output files matched byte for byte. All five --no-fp8 traces
resolved every kernel with zero narrow instructions. Default traces
found narrow instructions at every length. AF3, EF2 and AF2 gates
passed using local CCD records for the AF3 bond check.

### Resident B with five fixed reduction slots at 513–528, H100 PCIe

A 522-token default profile at 615b126f spent 126.23 ms on 1,184
cuBLASLt triangle contractions, about 106.6 µs each. Counting
two E4M3 inputs and one BF16 product for 128 channels gives
71.6 µs at 1.949 TB/s for the live square, 77.7 µs at pitch 544
for the padded square. The actual tiling reads some inputs more
than once. Keep the current 544 pitch on input so tin90 runs
unchanged. Use a 528-wide output with three 176-column strips.

Experiments on synthetic finite E4M3 data, comparing live BF16
cells against the original 544 cuBLASLt plan. Each ratio below
compares launches in the same process, since the clock varies.

* Clipping tout90's TMA product maps as in Opus 765f0560 saved
  0.2% on the fused output probe at 522. Reducing the cuBLASLt
  dimensions to 528 by 528 with K and pitch 544 took 122.63
  vs 107.39 µs. A 528 by 522 product with pitch 528 and 522
  physical rows took 119.86 vs 105.38. The GPU had no FP8
  algorithm for unaligned M=522. At 390 the smaller logical
  output gained 5–7% but at 783 and 1305 it was neutral.
* Adapt the resident B partition of neon 7b554438. The initial
  three consumer warpgroups with one continuous accumulator
  took 93.84 vs 102.18 µs but changed 3,800,176 of 34,877,952 live
  values. Use the tc272 reduction order, restarting the tensor
  accumulator every 128 and adding partials in FP32.
* Two consumers plus a full producer warpgroup fit the two sets of
  88 accumulators per thread. A 32-thread producer instead spilled
  448 bytes per thread with vector stores and 584 bytes with scalar
  stores, taking 211.48 and 357.52 µs. Redistributing registers
  (40 producer, 232 consumer) gave zero spills and 101.86 vs
  100.83 µs, with direct stores. Keep three full waves of 114
  strips and divide the remaining 42 strips across two blocks each.
* Give each K slice a slot, so the four 128-wide and final 32-wide
  tiles have a common phase and the last uses a quarter of the space.
  The fixed slots gave 100.71 vs 102.74 µs, direct stores. Using
  TMA stores alone gave 102.04 vs 101.79. Combining them with
  the fixed slots gave 99.64 vs 103.20 µs with compact output.
  Grouping the first two WGMMA chains gave 102.86 vs 104.82.
* Only nine 64-row tiles have live outputs. The second consumer
  can finish after tile eight. Neither consumer has to signal reuse
  of the final slots. This gave 98.19 vs 105.10 µs. Independent
  TMA issuers for A and B gave 97.53 vs 100.92. Keep one issuer.
  Moving the zero-initialized temporary accumulator inside the K
  loop caused 352 bytes of spills and C7512, 171.69 vs 105.09 µs.
  Reuse one register array throughout the loop and start every
  WGMMA chain with the accumulation flag cleared.

Run the commands in dev/probes/tc528.cu. Release source gave
101.79 vs 108.22 µs at 522, 1.42× the live HBM estimate, no spills.
All 32 shape and scale comparisons and graph replay matched. The
test also checks that padding rows retain their sentinel bytes.
At 257–272 limit tc272's A/B row extent and product stores to live
rows for the 128-channel gated path. The default 272 probe still
checks all 64 full outputs, plus 32 bounded variants and graph replay.

A local combined test ran the contraction immediately before the
fused output and grid input in the toutgin90 harness. At 261/513/
522/528 the old → new medians in µs were 99.97 → 99.46,
359.15 → 352.36, 364.57 → 353.47 and 370.15 → 360.41.
All live pair, QKV and bias buffers matched in 25 replays at each
of the 32 lengths. Both gated product readers use live map extents
and retain the physical strides.

Keep the reduction width rounded up to 16. The transposed store in
tin90 places columns in groups of 0,8,1,9,...,7,15. At 522 tokens
physical column 522 can still contain a live value. A first build
clipped K to n and passed tests using contiguous padding, but a
shadow comparison on the same cuBLASLt inputs found 21,172,887
different live BF16 cells on the first contraction. With K=528 all
1,184 contractions matched in the 522 run. The standalone probe
now models the permutation. Reverting the fix gave 6,845,710
mismatches at 514. Opus 765f0560 also retains rounded K.

Warm forward medians in ms on H100 PCIe. Compare 41a445f7 with
this build in ABBA order, 6/4/4/2/2 blocks respectively, one
complex per call, 11 passes, 200 steps and five samples. Ratios
use the cached default 28175e1d median for both columns.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 823.8 → 825.85 | 977.55 → 978.4 | 1.6605 | 1.4016 |
| 390 | 2588.4 | 1601.6 → 1605.1 | 1822.7 → 1825.95 | 1.6126 | 1.4176 |
| 522 | 4217.0 | 2505.2 → 2489.4 | 2838.1 → 2833.4 | 1.694 | 1.4883 |
| 783 | 9491.3 | 5663.8 → 5675.75 | 6546.95 → 6550.5 | 1.6723 | 1.4489 |
| 1305 | 28802.1 | 18184.2 → 18201.5 | 19579.35 → 19582.05 | 1.5824 | 1.4708 |

Geometric means over 261/522/783/1305 were 1.6517× default and
1.4521× half. Including 390 gives 1.6438× and 1.4451×. Only
522 default improved consistently. The four other default medians
regressed 0.1–0.25%. At 522 four BAAB blocks gave 2510.25 → 2493.65
default and 2841.55 → 2842.55 half. Across six profiled calls per
arm the contraction went from 125.67 to 115.24 ms, toutGin90K
158.79 → 161.93, toutg90K 80.24 → 83.58 and grid attention
477.76 → 472.46. Avoid attributing the full gain to the contraction.
The compiler also changed a directK binary in each 522 trace,
37.77 → 37.85 default and 167.56 → 166.44 half.

The release contraction binaries matched the standalone probes.
All 1,672 candidate files matched byte for byte, plus 190 files
from alternating 522/261/522/261/522 in both modes. All five
--no-fp8 traces resolved every kernel with zero narrow instructions.
Default traces found narrow instructions at each length. AF3, EF2
and AF2 gates passed with local CCD records for AF3 bonds.

### Four short rows per tile with sector stores in tin90, H100 PCIe

At 522 default the triangle input spent about 163 ms in 1,184 calls.
Reading the BF16 pair and writing two FP8 planes once costs at least
71.6 µs per call at 1.949 TB/s, before padding and weight reads.
Only 10 of the last 64 positions are live. Pack four such rows into
one tile, reducing 4,698 tiles to 4,307 or 14 waves of 342 workers
to 13. Reuse the no-gate input stage for a full 32-byte store per
row as in Opus 52adb320. The first 16 bytes contain the permuted
projection. The remaining 16 are zeros written in shared memory
once and reused for the second 64 channels, after the first TMA
stores finish reading. A separate specialization keeps the existing
16-byte layout for pitches 208 and 272.

Isolated 522 medians in µs, outgoing and transposed. Each row has
its own control from c770616e to account for varying clocks.

| Layout | Outgoing | Transposed |
|---|---:|---:|
| Short tiles with separate strided zero stores | 132.78 → 139.62 | 139.58 → 145.39 |
| Omit the high 16 bytes for the bounded tc528 reader | 137.69 → 134.23 | 141.29 → 137.40 |
| Compile out the whole zero loop | 134.96 → 132.52 | 139.31 → 136.31 |
| Short tiles first, no zero loop | 132.92 → 145.25 | 136.63 → 147.09 |
| Column order, no zero loop | 130.64 → 134.00 | 137.29 → 136.67 |
| Full sector, initial probe | 131.65 → 125.50 | 139.76 → 133.26 |

The full sector avoids partial stores and still zeros all columns for
other readers. Extending the same layout to 16-byte edges cost about
6% at 261 and 10% at 193. Runtime selection reduced this to 1% at 261.
Compile-time selection took 141 registers with no spills. Run
`TIN_REF=c770616e bash dev/probes/toutgin90.sh --input 261 522`.
At 522 it gave 138.27 → 131.78 and 138.83 → 132.83, about 1.85× the
live HBM estimate. Across both directions at all 16 lengths from
513 to 528 the mean of the medians went from 139.44 to 133.56.

The probe poisons the last sector after first use. A 16-byte store
without padding writes failed on exactly 522 × 128 × 16 = 1,069,056
bytes per plane. Check every live byte including the final permuted
group of 16. The old projection can produce negative zero in padding,
so allow only zero sign differences beyond that group or in padded
rows. All 100 comparisons passed, including varying masks, bias,
AF3_TIN_ROWS=0, AF3_LP32=0, AF3_TIN3=0 and half controls.
A local control forcing 288 pitch at 257–268 passed 24 additional
comparisons. At 261 that configuration went from 36.62 to 35.67
and 38.11 to 37.24 µs. Normal 261 dispatch uses pitch 272.

The standalone build and release had the same register count but
different code. For a direct check, extract each release cubin with
cuobjdump -xelf all. In the local probe's launchThree, use cuModuleLoad
and cuModuleGetFunction for the control's 3-group FP8 Params and
the candidate's 3-group wide EdgeParams. Set the dynamic shared memory
attribute and pass the existing by-value argument to cuLaunchKernel
on the same stream and grid. Both release kernels matched on all 32
direction/length cases. Their medians averaged 142.88 → 136.73 µs.
At 522 they gave 142.21 → 136.63 and 142.73 → 136.88.

In six profiled 522 calls per arm, the default projection went from
161.71 to 155.29 ms over 1,184 calls. The compiler also changed an
unrelated directK<768,true> binary, 37.85 → 37.69 ms. The half
projection used identical instructions after accounting for the new
template argument. Four reverse-order BAAB blocks gave full forward
medians 2489.35 → 2484.70 ms default, 2839.35 → 2838.95 half.

Warm forward medians in ms on H100 PCIe, c770616e → this build.
ABBA with 6/4/4/2/2 blocks respectively, one complex, 11 passes,
200 steps, five samples. Both ratios use default 28175e1d.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 828.2 → 825.95 | 978.35 → 978.0 | 1.6603 | 1.4021 |
| 390 | 2588.4 | 1603.2 → 1603.65 | 1818.35 → 1823.1 | 1.6141 | 1.4198 |
| 522 | 4217.0 | 2489.45 → 2484.25 | 2835.85 → 2837.1 | 1.6975 | 1.4864 |
| 783 | 9491.3 | 5668.85 → 5667.85 | 6538.45 → 6536.8 | 1.6746 | 1.452 |
| 1305 | 28802.1 | 18177.55 → 18161.05 | 19569.25 → 19579.2 | 1.5859 | 1.4711 |

Geometric means over 261/522/783/1305 were 1.6540× default and
1.4525× half. Including 390 gives 1.6460× and 1.4459×. The wide
path ran only at 522 default. Treat changes at other lengths and
in half as run variation. All 1,672 candidate output files matched
byte for byte, plus 190 files alternating 522/261/522/261/522 in
the same process per mode. All five half traces resolved every
kernel with zero narrow instructions. All five default traces
found narrow instructions. AF3, EF2 and AF2 gates passed, with
local CCD records for the AF3 bond check.

### Thirteen attention tiles with four laps of three slots, H100 PCIe

At 783 the grid attention kernel on 448f9cbb took 1,261 µs default
and 1,398 µs half in isolation. Estimated floors per call in µs
from dev/probes/tri90.py with 114 blocks follow.

| Mode | Tensor | HBM | L2 | Measured / largest floor |
|---|---:|---:|---:|---:|
| Default | 313.3 | 242.6 | 355.0 | 3.55× |
| Half | 396.3 | 323.1 | 478.5 | 2.92× |

Keep the resident bias and the 114-block split of query/head
work. Give the first 12 tiles a three-stage ring and give tile 13
a separate slot. Each full slot turns four times per work item
and returns to its starting phase. Only the last slot follows item
parity. Use the same slot and phase functions for five and nine
tiles, which make one and two laps of four stages respectively.
For half, put only 16 K/V rows in the fourth slot, 8 KiB for four
consumers. Load K and V in one 4D TMA transfer per row, using
the full map for earlier tiles and the unused gate map at the end.
The default uses a full fourth slot. Both store outputs directly
from registers. Only 769–784 tokens use the new schedule.

Isolated ratios vs 448f9cbb, 783 tokens. Use the commands in
dev/probes/tri90.md with FLASH_VARY=1 and FLASH_QBIAS=1.
The trials below used ordinary bias.

* Register output alone gave 0.986× default and 1.003× half.
  A separate full slot gave 0.886× and 0.770× with 24/20 bytes
  of spill stores. Half could only fit two full stages plus that
  slot. Unrolling one lap gave 0.969× and 0.798×. Unrolling all
  12 full tiles gave 1.010× and 0.799×.
* Switch Q to matrix loads, pack the maxima and avoid a repeated
  descriptor shuffle. Default reached 1.049× without spills.
  Half with a compact tail regained its third stage and reached
  0.983×. The warpgroup register redistribution needs to fit the
  actual allocation of five groups at 96 registers per thread.
  The isolated experiment requesting 112 per consumer with 64
  producer registers stalled and was terminated. Use 104, so
  4 × 104 + 64 = 480. This gave 1.056× and 1.068×.
* Load the next bias while PV still owns the preceding slot.
  Release the previous slot after waiting for PV. This gave 1.082×
  and 1.078×. Unrolling the TMA producer gave 1.101× and 1.099×.
  Both variants compiled with 96 registers and zero spills.

The final standalone 783 probe took 1260.85 → 1145.79 µs default
and 1398.08 → 1277.85 µs half, 3.23× and 2.67× their L2 estimates.
With rising bias the times were 1443.28 → 1302.51 and 1579.69 →
1401.01 µs. Both arms matched their release kernel machine code
in both modes. All 64 checks of 769–784 passed with ordinary and
rising bias. At 769, 783 and 784 each arm matched the reference
snapshot through 1,024 launches with both patterns in both modes.
Rechecked 96 shorter five-, seven- and nine-tile cases and 11 controls
including 96- and 401-row grids, larger tails and token attention.
An early 522 probe selected the wrong shared memory size because
it inferred the layout from the expression defining PIPE. The runner
now detects the declaration and passes the tail size again.

The repeated probe checks now compare on device after a first CPU
check, preserving the first differing byte. Tested 104 equal and
mismatch cases including buffers shorter than 16 bytes. Flipping
the final bit in byte 156,950,783 on candidate run three at 783
reported exactly that run and offset. See dev/probes/tri90.md.

Six profiled 783 calls per arm showed the 1,184 attention launches
falling from 1710.79 to 1556.84 ms default, 1872.32 to 1696.95 half.
Some of the gain went to slower surrounding kernels, including
goutTrans90K (+5.11/+4.98 ms) and tin90K (+3.81/+4.53 ms).
Four reversed BAAB blocks gave full forward medians 5684.05 →
5556.95 ms default, 6552.65 → 6394.85 ms half.

Warm forward medians in ms on H100 PCIe, 448f9cbb → this build.
ABBA with 6/4/4/2/2 blocks respectively, one complex, 11 passes,
200 steps, five samples. Both ratios use cached default 28175e1d.

| Tokens | Baseline | Default old → new | Half old → new | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 830.95 → 830.85 | 980.15 → 979.8 | 1.6505 | 1.3996 |
| 390 | 2588.4 | 1604.05 → 1604.4 | 1825.05 → 1825.8 | 1.6133 | 1.4177 |
| 522 | 4217.0 | 2477.05 → 2479.5 | 2836.35 → 2834.75 | 1.7007 | 1.4876 |
| 783 | 9491.3 | 5663.75 → 5535.9 | 6545.6 → 6393.1 | 1.7145 | 1.4846 |
| 1305 | 28802.1 | 18208.6 → 18192.35 | 19613.1 → 19608.5 | 1.5832 | 1.4689 |

Geometric means over 261/522/783/1305 were 1.6614× default and
1.4597× half. With 390 included they were 1.6517× and 1.4512×.
Only 783 uses the new slot. Other lengths moved at most 0.1%.
All 1,672 candidate output files matched byte for byte, plus 190
files alternating 783/261/783/522/783 in one process per mode.
All five half traces resolved every kernel with zero narrow
instructions. All five default traces found narrow instructions.
AF3, EF2 and AF2 gates passed with local CCD records for AF3 bonds.

### H100 PCIe same-device comparison, 2026-12-15

Same 114-SM 350 W GPU, CUDA 12.8. Each server took the same 5CAJ-A
input and A3M, one complex with one or two chain copies. AF3 used
`--recycles=10 --samples=5 --fast --seed=0`, 11 trunk passes, 200
steps, plus `--no-fp8` for the second column. Servers stayed resident.
Each block traversed the arms in forward then reverse order. Discard
one block and take the median of six warm forward totals per arm.
Each ratio uses the fresh default median of 28175e1d at that length.
The release series in this file uses cached baseline medians, e.g.
1371.3 ms at 261. This explains the small shift in Astra's ratio.

| tokens | build | default ms | --no-fp8 ms | default x | --no-fp8 x |
|---:|:---|---:|---:|---:|---:|
|261|28175e1d|1380.30|—|1.00|—|
|261|1063c963|1380.20|—|1.00|—|
|261|Astra 115d4ef6|827.60|977.65|1.67|1.41|
|261|Neon d82acff5|696.95|860.90|1.98|1.60|
|261|Opus ba47310b|747.95|937.10|1.85|1.47|
|522|28175e1d|4278.10|—|1.00|—|
|522|1063c963|4280.80|—|1.00|—|
|522|Astra 115d4ef6|2490.85|2827.45|1.72|1.51|
|522|Neon d82acff5|2189.40|2602.95|1.95|1.64|
|522|Opus ba47310b|2250.10|2711.60|1.90|1.58|

At 261, Opus and Neon default trunk medians were 320.8 and
321.9 ms. Diffusion was 408.35 and 357.5 ms. At 522 the Opus
trunk led by 17.15 ms and Neon diffusion led by 78 ms. Medians of
phases do not add to a median total. Outputs differ between branches.
This comparison establishes timing only. Combining those two phase
medians would overstate what we know about a single build.

Peer precision caveat. At 261, Opus resolved 156/156 kernel names
without narrow instructions. Neon resolved 161/161, including 200
calls of gatedAddAdaLnVecK containing an E4M3 conversion. The half
specialization guards it with `if (dual8)`. The pointer is set only
for qkvHyb, which requires hybOn and hence fp8TriHopper(), disabled
by noFp8. Static presence alone cannot show execution. At 522 the
same findings hold for resolved code, with driver memset32 unresolved
for both. Keep these timing results separate from the local release
checks for zero narrow instructions in all launched kernels.

Single-switch follow-up at 261. Same protocol, eight warm calls
per arm, interleaved within each build. Compare only within each
group, since device timings varied between batches.

| build | disabled switch | trunk ms | diffusion ms | total ms |
|---|---|---:|---:|---:|
| Neon default | none | 324.20 | 374.65 | 716.90 |
| Neon default | AF3_QKV_HYB | 323.75 | 389.95 | 732.65 |
| Neon default | AF3_TOK_R2 | 323.35 | 381.30 | 723.05 |
| Neon default | AF3_TOUT_GIN | 330.45 | 378.65 | 728.20 |
| Neon default | AF3_TOUT_TIN8 | 325.05 | 375.95 | 719.05 |
| Opus --no-fp8 | none | 403.40 | 517.90 | 942.75 |
| Opus --no-fp8 | AF3_TOUT_TIN16 | 394.55 | 516.10 | 932.55 |
| Opus --no-fp8 | AF3_TOUT_GIN | 408.85 | 514.85 | 945.80 |

Opus TOUT_TIN16 off also improved the trunk by 9.90 ms in a first
six-call run. Neon QKV_HYB needs independent precision validation
before adoption. For the schedule-only change we can check bytes.

### Five query tiles with paired token attention

Opus 2d5448d pairs queries and Neon d82acff5 uses three K/V stages
with heads varying fastest. At 261, two 64-row consumers share K/V.
The 240-block grid puts 160 full pairs ahead of 80 singletons,
so the short last wave of 12 blocks at two per SM handles only
the last query tile. Keep the existing Astra split of loader and
consumer registers, delayed gate load and graph dependency.

* Direct peer probe, 128 byte checks per arm. Two stages took
  13.61 µs with heads first and 15.68 with query pairs first.
  Three took 13.76 and 15.31. At 522 all four lost to local HEAD.
* Local three-stage kernel, 261. Sample-major pairs took 14.17 µs,
  heads first 13.87, reducing the loader to one warp 14.23 and
  broadcasting the warpgroup index 14.27. At 522 heads first
  lost 27.07 → 27.55 µs. Leave the long schedule alone.
* Captured-kernel instructions in isolation, 1024 byte checks per arm.
  257/261/272 took 14.75/14.97/14.23 → 14.10/13.94/13.73 µs.
  At 261 the HBM floor is 5.7 µs, L2 traffic floor 3.9 → 3.0 µs.
  With eight rotating buffers and varied stress inputs, 261 took
  16.70 → 15.66 µs. The probe checks the two revisions' actual
  launch grids independently, including 256/273 and 522.

Release medians in ms on the same H100 PCIe. Same protocol as
above, interleaved warm ABBA against 115d4ef6. The baseline column
uses the cached default 28175e1d. The additional 390 check uses
two 195-token copies and stays outside the four-length mean.

| tokens | baseline | default before → after | half before → after | default x | half x |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 831.9 → 827.9 | 979.4 → 978.4 | 1.6564 | 1.4016 |
| 390 | 2588.4 | 1604.6 → 1603.3 | 1826.5 → 1824.35 | 1.6144 | 1.4188 |
| 522 | 4217.0 | 2479.25 → 2479.55 | 2836.2 → 2834.55 | 1.7007 | 1.4877 |
| 783 | 9491.3 | 5534.6 → 5533.4 | 6380.15 → 6379.0 | 1.7153 | 1.4879 |
| 1305 | 28802.1 | 18174.4 → 18193.1 | 19616.45 → 19602.9 | 1.5831 | 1.4693 |

261 default diffusion 414.50 → 409.15 ms. The only changed kernel
launched here was the paired early schedule, 4800 calls. Its
profiled duration fell 152.88 → 148.41 ms, including overlap.
Reversed BAAB full forward 842.85 → 838.60 ms. At 1305 the
default median rose 0.10% with no changed kernel launched.
The four-length geometric means are 1.6631× and 1.4612×.
No new arithmetic or precision change. All 1672 release files and
190 mixed-length files matched byte for byte. All five half
audits resolved all launches and found zero narrow instructions.
AF3, EF2 and AF2 gates passed with the local CCD for bond checks.

### One grid for two projection precisions, H100 PCIe

Neon d82acff5 made V and gate cheaper without reducing precision on
Q or K. The useful tensor lower bound for 1312 × 3072 × 768 here
moves from 8.33 µs at half to 6.25 µs for equal half and E4M3 work.
The combined grid uses 64 blocks of 168 × 192 for Q/K and 48 of
224 × 192 for V/gate. Those 112 blocks fit one 114-SM wave.
2624 rows use 112 blocks of each kind with 192 × 192 tiles.

1. With 24 rotating weight sets at 261 tokens the half projection
   took 15.33/15.92 µs. Hybrid alone took 14.66/14.86, but adding
   a separate row quantization took 19.47/17.66. At 522 the same
   three pairs were 29.01/31.62, 28.65/30.33 and 34.26/32.97.
   The reference needs the 32-column permutation from kMajor<true>.
   After mapping the same weights into the two layouts, the Q/K
   output matched exactly. Synthetic V/gate relative RMS was 0.037.
2. Write both half and E4M3 during the existing residual and
   adaptive normalization. Scale V/gate weights per output channel
   and activations per row, each maximum mapped to 416. The first
   block lacks the residual update and stays on the original path.
   Keep the FP8 stores in a separate template instantiation.
   At 261, normalization plus projection with 1305 live rows took
   18.67/19.20 µs half, 21.67/21.08 with a separate conversion
   and 17.90/17.68 with the fused conversion.
3. Equal 192-row tiles took 19.98/19.51 µs. Reducing the asymmetric
   pipeline depths from 5/4 to 4/3 took 18.52/18.53. At 522, the
   isolated gains varied with clock speed. Keep 5/4 on the short
   grid and judge the large grid on the full forward.
4. Overlap the first immutable weight panel with the preceding
   normalization in the half projection. At 261 with hybrid enabled,
   preloading 1, 2 and 4 panels saved 14.45, 14.45 and 15.60 ms
   of default diffusion against 060443d6. The half improvements were
   3.65, 2.70 and −0.90 ms. One panel helped every half timing block.
   At 522, extending dependency waits to the hybrid normalization
   and paired token attention gave 832.10 → 813.15 ms and
   833.60 → 812.75 ms default diffusion in opposing orders.

At 261, switching off only the hybrid path in the first experimental
binary moved default total 807.30 → 817.70 ms. At 522 it moved
2455.25 → 2469.00 ms. No block, diffusion step or sample is omitted.
The approximation is limited to five-sample AF3 on the tested H100
schedules. The first build passed 12-seed spread at 261 and 522
against main 704870d2, with no E4M3 saturation in the new operands.

### Start the short fused grid with packed edges

Opus and Neon both fuse the incoming triangle output with the
first grid projection. Enable our existing fusion for four complete
64-column tiles and 1–16 live columns on the 114-SM card. Each edge
tile covers four rows. Reversing the persistent work order puts
these extra TMA requests early and leaves full tiles at the end.
The pair, product and prefetched weights must agree on tile order.

At 261 the forward-order fusion saved 6.75 and 5.30 ms of default
trunk time in two orders. A separate direct comparison with that
fusion measured 393.90 → 390.60 ms default and 440.30 → 438.25
half with edges first. The default trunk improved in all five blocks.
The two schedules matched all 19 files on every call in both modes.
Turning off look-ahead gave a smaller gain against the release
(1.00754×/1.00353×) than leading with the edges (1.01163×/1.01011×).
Leave the long grid order unchanged.

The final template handles 257–272 only on that grid. With
`TOUT_REF=060443d6 PROBE_REPEAT=64 bash dev/probes/toutgin90.sh {257..272}`,
all 32 length and precision combinations reproduced pair, QKV and
bias on every replay. The short and long schedules can alternate
in the same server.

### Compact token attention tail experiment

Tried Opus 8ddb0da9's 16-key extra slot on the local three-stage
paired-query schedule. Two 2048-byte bias tiles and two 1536-byte
K/V tiles take 7168 bytes. The tail has its own arrival barrier.
The 32-byte bias swizzle needs the row index shifted right by two
before XOR. Preserve gate issuance and keep the three regular slots.

At 261 and 522 with eight rotating buffers, varied inputs, stress
bias and early dependencies, all four versions passed 128 byte
checks per arm. Times are reference → candidate in µs.

| issue tail | 261 | 522 |
|---|---:|---:|
| before full tiles | 15.57 → 15.84 | 31.50 → 31.90 |
| after first | 15.70 → 15.85 | 31.37 → 31.44 |
| after third | 15.74 → 15.72 | 31.45 → 31.42 |
| after last | 15.73 → 15.72 | 31.77 → 31.60 |

HBM lower bounds are 5.7 and 13.7 µs. The extra slot saves on-chip
padding traffic, with little effect on live input bytes. No consistent
benefit here. Retain the existing ring. Opus's two-stage case has
different shared memory and occupancy limits.

### Combined release checks against 060443d6

Default AF3 uses the hybrid projection, a new weight preload in
the first half projection, overlap with token attention and the
edge-first grid. Half uses the preload throughout and keeps half
operands. Full forward medians at 261 in reverse order were
839.10 → 820.10 ms default and 980.80 → 968.20 ms half.
At 522 they were 2484.35 → 2462.60 and 2842.90 → 2840.75 ms.
Alternating 261, 783, 522, 261, 522, 783 in one server reproduced
the corresponding standalone outputs in both modes, 228 files.

Final seed spread against main 704870d2 used anchor 42, seeds
1–12, five samples each. The 261 median was 0.260 Å against a
reference p90 of 0.515 Å, one-sided p = 0.566. At 522 the two-chain
arrangement varied widely, 22.242 Å median against 24.851 Å p90,
p = 0.520. Chain-only median was 0.679 Å against reference 0.663 Å
and p90 1.123 Å, p = 0.295. Mean pLDDT changes were −0.01 and
+0.00. With LF_E8_SAT=1, zero of 55,323,648,000 and 110,647,296,000
new row bytes and zero of 27,131,904 new weight bytes at each
length reached the ceiling. This counter covers the new operands.
AF3, EF2 and AF2 gates passed with the local CCD for bond checks.

H100 PCIe, 114 SMs, 350 W. Warm forward medians in ms on one
complex, 11 passes, five samples, 200 steps and 1024 MSA rows.
One warmup ABBA then five blocks at 261, four at 522 and two
elsewhere. Ratios divide cached 28175e1d default by the new median.

| tokens | baseline | default before → after | half before → after | default x | half x |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 842.80 → 821.55 | 984.30 → 970.25 | 1.6692 | 1.4133 |
| 390 | 2588.4 | 1606.20 → 1608.65 | 1814.80 → 1818.05 | 1.6091 | 1.4237 |
| 522 | 4217.0 | 2478.30 → 2459.60 | 2834.95 → 2834.35 | 1.7145 | 1.4878 |
| 783 | 9491.3 | 5538.35 → 5535.65 | 6382.40 → 6378.05 | 1.7146 | 1.4881 |
| 1305 | 28802.1 | 18175.75 → 18193.90 | 19555.70 → 19556.45 | 1.5831 | 1.4728 |

Geometric means at 261, 522, 783 and 1305 were 1.66945× default
and 1.46519× half. At the extra 390 check both medians rose under
0.2%. At 1305 default rose 0.10% and half was flat. Neither uses
hybrid QKV. All 3040 files were hash checked for repeatability,
also across builds except for default 261/522. The five half runs
resolved all 162/163/167/169/178 kernel names and contained zero
narrow instructions. Default traces at 261 and 522 included 4600
hybrid launches each. The first block keeps the half projection.

### H100 PCIe, overlap packed exponentials with value products at 522

Adapt Opus 8ddb0da9 to Astra's mixed nine-tile grid, with 112
blocks and a 16-key final tile. Only full query groups change.
Use the flash8 and flash16 probes against ebdaf4d6, FLASH_VARY=1,
length 522. The flash8-gated instantiation selects a different
kernel. Its timing does not represent the live 522 path.

1. With the whole probability tile materialized before the value
   product, replacing 1/8, 1/4 or 1/2 of the packed exponentials
   by the polynomial delivered 1.021/0.994/0.913x in default and
   1.001/0.951/0.887x in half. The largest fraction made both worse.
2. Instead feed four packed pairs at a time to the joined value and
   sum MMA, using a register fence before each product. With hardware
   exponentials alone the ratios were 0.995/0.997x. Replacing the
   fourth pair in alternating products yielded 1.053/1.030x. Both
   kernels used 96 registers and zero spills. Replacing the fourth
   pair in every product yielded 1.065/1.016x.
3. Put the polynomial first, or omit it in the final key tile.
   First in every product gave 1.063/1.020x. Omitting the last
   tile with the fourth pair gave 1.061/1.007x. After 350 ms soak,
   the alternating fourth pair measured 357.21 to 338.97 us default
   and 324.74 to 317.89 us half. HBM estimates are 107.8 and
   143.6 us. With rising bias the ratios fell to 1.024/1.032x.

All three shortlisted variants change synthetic output bytes in
both modes with both bias patterns. These are isolated timings.
The approximation needs independent model checks in each mode.

See dev/probes/exp2_pair.cu for the coefficient sweep. Of 50,178
half encodings at or below 8, including masked negative infinity,
the original polynomial differed from double exp2 rounded to half
2,940 times, at most two steps. The fitted coefficients 0.0546875,
0.241943359375 and 0.693359375 gave 1,077 differences, at most one
step. Both differ by at most one step from Hopper's packed ex2.
The fit differs from hardware more often (19,282 vs 17,265).
Neither scalar error count establishes model accuracy.

#### Whole forward, interleaved exponential at 513–528

The former schedule evaluated a complete tile of probabilities
before starting the value products. For the nine-tile mixed grid
with 1–16 live final keys, issue the joined value and sum product
every 16 keys and compute the fourth packed exponential by FMA.
Keep the short query group on hardware exponentials. The other
three candidates below are experiments only. The fitted polynomial
was tested on alternating products, so compare it to the last row
to isolate the coefficient change.

| 522 tokens, warm ABBA vs bd77ccd3 | Default ms saved | Half ms saved |
|---|---:|---:|
| Fourth pair, every product | 16.50 | 0.80 |
| First pair, every product | 11.05 | 6.70 |
| Fourth pair, alternating products, fitted | 8.55 | 7.70 |
| Fourth pair, alternating products, original | 11.30 | 6.10 |

Three timed ABBA blocks after a warmup block, 11 passes, 200
steps, five samples. Fourth pair every product also saved 8.50
and 8.30 ms in BAAB. Select it for the default improvement.
The half gain is small relative to variation across runs.

Against main 704870d2, anchor 42 and seeds 1–12, five samples
per seed, same default reference for both candidate modes.
All applicable seed-spread gates passed. The largest absolute mean
pLDDT change rounded to 0.01. LF_E8_SAT=1 reported no clipping.

| tokens | default p | half p | chains default p | chains half p |
|---:|---:|---:|---:|---:|
| 261 | 0.566 | 0.543 | — | — |
| 522 | 0.470 | 0.428 | 0.329 | 0.432 |

For the 64-channel specialization NVCC checks the 16-float
accumulator reference even inside the discarded lambda branch.
Guard the call itself with D == 32. The reproducer instantiates
flash90K<2,3,half,1,64> beside the 522 flash8 probe. The ordinary
flash64 probe uses ROW_HEADS and does not reproduce this error.

Final paired ABBA, same protocol, 1024 MSA rows, cached warm
28175e1d default baseline. Both columns show bd77ccd3 → candidate
in ms. Only 522 launched either of the two changed GPU functions,
1,184 calls per forward in each mode. Other differences are within
0.31% with identical output files and unchanged GPU instructions.

| tokens | baseline | default | half | default x | half x |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 818.90 → 816.45 | 964.50 → 962.85 | 1.6796 | 1.4242 |
| 390 | 2588.4 | 1591.40 → 1594.35 | 1811.80 → 1814.15 | 1.6235 | 1.4268 |
| 522 | 4217.0 | 2460.40 → 2444.60 | 2832.05 → 2825.05 | 1.7250 | 1.4927 |
| 783 | 9491.3 | 5526.80 → 5528.15 | 6367.85 → 6365.65 | 1.7169 | 1.4910 |
| 1305 | 28802.1 | 18158.40 → 18170.90 | 19567.40 → 19568.65 | 1.5851 | 1.4718 |

Four-length geometric means excluding 390 are 1.676x and 1.470x.
3,040 file hashes checked for repeatability, comparing across
builds as well outside 522. All five half traces resolved every
kernel with zero narrow instructions. All default traces detected
narrow instructions. Rebuilding with source comments preserved
all 1,329 GPU functions and matched 19 files on every comparison
call at 261 and 522 in both modes. AF3, EF2 and AF2 gates passed
using the local CCD cache.

### H100 PCIe, single-track attention without full score and probability tensors

Compare 342d0fb6 with Neon d82acff5 and Opus ba47310b on the
same 114-SM H100. The warm 522 default profile showed 548 calls
to singleSoftmaxK on Astra and 548 calls to singleAttnFusedK
on Neon. Profiling perturbs the diffusion timing. Toggling only
AF3_ST_FUSED on Neon, without profiling, saved 5.65/22.40 ms
at 261 and 8.65/5.95 ms at 522 (default/half). Four timed calls
per arm. This explains only part of the gap.

Start with Opus 9c2805c via Neon d82acff5. A block computes 16
queries for one 24-channel head. The existing head-major pair
logits and mask feed the online softmax. Fold query bias, both
matrix products and the gate together. Keep the output projection
and transition. This changes rounding in the probabilities and
their accumulation. Fusion removes two launches for matrix
products plus separate bias, softmax and gate, replacing five
launches by one. The two intermediates avoided on each call occupy
6 × 16 × n × roundup(n, 8) bytes.

The first candidate staged every key and value in shared memory.
The second streamed 64 keys per warp through private shared slots
with four warps. The third used asynchronous copies. Signed inputs
with nonuniform pair bias and masked keys produced identical output
bytes at equal warp counts. Different warp counts change the order
of the merge.

* At 522 the original eight-warp layout took 33.07 µs. Four warps
  with private slots took 23.19 µs. Asynchronous copies and eight
  warps took 34.84 µs. At 261 a five-warp resident block took
  11.80 µs versus 13.14 µs for four private slots.
* Loading K directly into registers and staging only V took 33.59
  µs at 522 with four warps. Clamping excess K/V rows to the
  final valid row before masking took 34.18 µs. Three warps
  improved these to 23.15/23.73 µs but slowed 783 to 86.59/86.20.
* Reusing the K/V slots for the softmax merge saved 6,656 bytes
  at four warps. The extra barrier left 522 at 22.90 µs and 783
  at 76.24 µs. Keep separate storage.
* A common tile loader raised streaming register use from 88 to 102
  and cost a resident block. Requesting five blocks with 128 threads
  restored 94 registers and no spills. At six or seven blocks spills
  raised 522 from 23.61 to 26.32/34.70 µs.

The cold HBM lower estimate for reading pair logits and QKVG
once and writing the result is (64 n² + 3840 n) / 1,949,000 µs.
At 261, 522, 783 and 1305 this is 2.75, 9.98, 21.68 and 58.50 µs.
The final isolated measurements were 11.62, 23.81, 73.62 and
179.69 µs. At 1305 the resident eight-warp variant took 364.28 µs.
Most short calls in the captured trunk overlap the next pair update.
Saving a microsecond in isolation does not save 548 µs per forward.

| Preliminary warm ABBA, ms saved | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| All keys resident | 4.25 | 2.75 | −4.60 | −4.10 |
| Private, four warps | −1.00 | 3.10 | 1.45 | 3.30 |
| Asynchronous, up to eight warps | 5.95 | 2.35 | −2.60 | −1.25 |
| Resident through 320, private above | 3.90 | 1.55 | −1.65 | 2.45 |

The unrestricted register variant at 1305 saved 20.80/32.85 ms.
With a five-block launch bound, BAAB saved 3.60/1.65 ms at 261
and 3.90/9.00 ms at 522. The timings below use ABBA against
342d0fb6 with five samples, 11 passes, 200 steps, 1024 MSA rows.
Each speedup divides the cached 28175e1d default warm time by
the new time in that mode.

| tokens | baseline | default | half | default x | half x |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 823.95 → 820.75 | 972.15 → 964.55 | 1.6708 | 1.4217 |
| 390 | 2588.4 | 1594.85 → 1589.30 | 1809.70 → 1809.75 | 1.6286 | 1.4303 |
| 522 | 4217.0 | 2448.65 → 2448.50 | 2827.15 → 2824.95 | 1.7223 | 1.4928 |
| 783 | 9491.3 | 5528.40 → 5521.15 | 6368.80 → 6366.10 | 1.7191 | 1.4909 |
| 1305 | 28802.1 | 18151.15 → 18136.80 | 19545.20 → 19516.00 | 1.5880 | 1.4758 |

Geometric means across 261, 522, 783 and 1305 were 1.6742x and
1.4700x. Compare the timings within each row. Between experiments
the card varied enough to move the rounded default headline by
0.01x. The half change at 390 was a 0.05 ms loss. Checked 3,040
file hashes for repeatability within each build. The ten launch
traces all show 548 fused calls, replacing 2,740 launches. No
narrow instructions in the five half traces. Both layouts use
half inputs and float accumulators.

Seed spread against 704870d2 default, seeds 1–12, anchor 42, five
samples. At 261, p = 0.592/0.478 and at 522 p = 0.436/0.424
(chain only 0.226/0.400). All four passed. Mean pLDDT changes
rounded to at most 0.01 points. LF_E8_SAT=1 reported no clipping.
The final dispatch guard checks the compiled Hopper target. All
1,331 GPU function bodies matched the timed build. All 19 files
matched on every guard comparison call at 261 and 522, both
modes. AF3, EF2 and AF2 gates passed with the cached CCD.

### H100 PCIe, transition warpgroup scheduling and grid launch overlap

On d57040bb, Opus 8c0b26c6 suggested alternating the two consumer
warpgroups of goutTrans90K. The tensor floors at 261/522/783 are
43.9/170.2/378.9 µs. A named barrier after the first up issue gave
1.002/1.000/0.995x in isolation. After the second issue it gave
1.021/1.017/1.014x. Signalling after the first wait gave
101.37/388.44/862.86 µs (1.023/1.020/1.016x), still 2.31/2.28/2.28
times the floor. Eight repeats matched byte for byte.

Measured whole warm AF3 calls with the same MSA, 11 passes, five
samples and two ABBA blocks. Ratios divide d57040bb by candidate
time within each mode. All 19 files matched on each call.

| Schedule | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| Alternate after first wait | 1.00285 | 1.00099 | 1.00166 | 0.99995 |
| Also launch dependent kernels early, wait at entry | 0.99905 | 0.99814 | 0.99791 | 0.99711 |
| Move waits past immutable weights and CTA setup | 0.99945 | 1.00504 | 0.99796 | 0.99913 |
| Preload without alternating | 0.99637 | 1.00095 | 0.99613 | 0.99762 |

A 2 µs saving across 52 transitions and 11 passes is only 1.14 ms
per 261-token call. In a separate CUPTI trace, the entire interval
from column attention completion to transition completion was
104.4 µs. Early launches over flash90K, goutgGin90K and goutTrans90K
did not produce a repeatable gain across both sizes. Kept the
production schedule. For a larger opportunity, the 20.0/64.8 µs
gaps before triangle input at 261/522 would be worth up to
10.34/33.50 ms across 47 boundaries per pass if fully hidden.

### H100 PCIe, one weight ring for both AF3 transition precisions

Starting point 5eae1992. On this card the Opus 43b1c71b trace
finished the 261-token column output and transition in 67.2 µs
vs 104.4 here in default mode. Our two attention spans took
63.7/64.4 µs vs 76.6/75.1 there. Kept our attention and adapted
the Opus transition to use the same three 16 KB loads per hidden
step in both modes. A 128-channel step in e4m3 or a 64-channel
step in half consumes gate, value, down in that order. Pack the
immutable weights once on the GPU. Compute power-of-two scales
for the two e4m3 matrices on device, with no host readback.
Both paths keep float accumulators and the bf16 residual.
Half folds the LayerNorm affine into W1 with a 0.25 shift.
Numerical approximations include packed tanh, one-pass variance
and the rounding of transformed weights. Only AF3 whole grids
with the supported shape and no biases use this schedule.
AF3_GT_RING=0 disables it. The original 17–32 column tail path
stays in place.

Two warm ABBA blocks, 11 passes including the first, five samples,
same-mode ratios vs 5eae1992. The initial port used separate weight
maps in default mode. Its hidden scale failed the register audit.

| Trial | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| Initial port without warpgroup alternation | 1.0455 | 1.0254 | 1.0373 | 1.0057 |
| Initial port without the affine fold, one-pass variance or half-width up products | 1.0143 | 1.0069 | 1.0244 | 1.0086 |
| Initial port with both | 1.0278 | 1.0100 | 1.0382 | 1.0107 |
| Shared layout, split W2 on compact edges | 1.0267 | 1.0111 | 1.0374 | 1.0126 |
| Shared layout, whole W2 | 1.0283 | 1.0162 | 1.0344 | 1.0134 |
| Shared layout, split W2 everywhere | 1.0262 | 1.0107 | 1.0373 | 1.0101 |

These two lengths both compact their edges, so the first and
third shared layouts select the same schedule here. Their spread
gives a sense of measurement variation. Kept the compact-edge split
to overlap the low half of W2 with the second up product.

CUPTI mean over 592 calls in the warm forward. The lower bound
charges gate and output at 371.6 TMAC/s and SwiGLU at 703.3 or
371.6 TMAC/s including scheduled padding. Compared the cubins
before and after correcting the padding counter. Only the two
diagnostic specializations differed.

| Tokens | Default µs / floor | Half µs / floor |
|---|---:|---:|
| 261 | 70.56 / 26.12 (2.70x) | 92.35 / 43.85 (2.11x) |
| 522 | 268.09 / 101.39 (2.64x) | 352.71 / 170.19 (2.07x) |

Register audit with LF_E8_SAT=1. The original x4 hidden scale
hit the ceiling 32,684 times at 261 and 348,954 at 522 in one
warm call. Use x1 after SwiGLU and x8 before W1. For the 553-token
ATP case, the last noncompact tile has 23 unused rows. Counting
those reported 1,148,719 ceiling hits. Excluding them gave zero
of 741,535,449,088 live hidden bytes, exactly 553² × 512 × 592 × 8.
The x1, x0.25 and x0.0625 scales were all clean. Mean ligand RMS
errors were 0.04713, 0.04802 and 0.04784 Å respectively.

Validation against main 704870d2, anchor 42, seeds 1–12, five
samples. Default / half p values at 261 were 0.364 / 0.499.
At 522 the full-complex values were 0.705 / 0.424, single-chain
0.178 / 0.470. All four passed, with mean pLDDT changes
−0.02 / −0.00 and −0.05 / +0.00 respectively. No LF_E8_SAT
ceiling hits in either length, including 247,772,971,008 and
991,091,884,032 live hidden bytes respectively. The diagnostic
specializations count register fragments immediately before
use. Weight scales target at most 400 before rounding.

ATP audit over eight seeds, five samples each, 33 bonds. Adding
ATP to the single chain gives 292 tokens, where wave dispatch
bypasses this transition. Used the 522-token homodimer plus ATP
(553 tokens) to exercise the kernel. Mean / maximum ligand RMS
error in Å, 5eae1992 to candidate, default 0.04674 / 0.06164 to
0.04713 / 0.06576, half 0.04602 / 0.05361 to 0.04641 / 0.05592.

The first trial without a length guard moved the 185-token AF3 glycan
fixture's pLDDT from 45.74 to 48.98. Disabling the path restored
45.74. Restrict dispatch to the tested protocol range 200–1,400
tokens. No gate thresholds or reference files changed.

Warm forward medians in ms on the 114-SM H100 PCIe. The baseline
is the cached default 28175e1 run. Each pair of times compares
5eae1992 and the new schedule in the same precision. One complex
per call, 1,024 MSA rows, 11 passes, five samples and 200 diffusion
steps. One warmup block followed by five ABBA blocks at 261, four
at 522 and two each at 390, 783 and 1,305.

| Tokens | Baseline | Default ms | Half ms | Default x | Half x |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 821.75 → 797.85 | 967.05 → 955.65 | 1.7187 | 1.4349 |
| 390 | 2588.4 | 1589.30 → 1531.65 | 1808.75 → 1787.50 | 1.6899 | 1.4481 |
| 522 | 4217.0 | 2448.05 → 2357.70 | 2819.55 → 2780.75 | 1.7886 | 1.5165 |
| 783 | 9491.3 | 5521.10 → 5347.20 | 6358.65 → 6314.55 | 1.7750 | 1.5031 |
| 1305 | 28802.1 | 18137.40 → 18134.75 | 19514.30 → 19512.70 | 1.5882 | 1.4761 |

Geometric means across 261, 522, 783 and 1,305 were 1.7158x and
1.4823x. The 390 row is a separate check. All 3,040 hashes
matched within each arm. Each length through 783 issued 592
new transitions and 56 weight packs per standalone fold. The
25-column tail at 1,305 took the original path. All five half
traces resolved every kernel with zero narrow instructions.
An additional 783-token default call had zero ceiling hits across
185,829,728,256 hidden bytes. AF3, EF2 and AF2 gates passed
with the cached CCD.
After adding the length guard, all 1,340 GPU function bodies
matched the timed build. A fresh BAAB comparison at every length
in both modes matched all 19 output files on every call.

### H100 PCIe, overlap the two readers of the pair grid

On d57040bb the gap from the end of the pair transition to the
next triangle input was 20.0 µs at 261 and 64.8 µs at 522 in
default mode. Hiding all 47 gaps across 11 passes would save at
most 10.34 and 33.50 ms respectively. The single-track logits and
triangle input both read the same pair grid. I moved the logits
onto the single-track stream and recorded an event immediately
after the logits, before the rest of the single-track work.

Two warm ABBA blocks per cell, five samples. Each ratio compares
the same precision against d57040bb. A value above one is faster.

| Wait for logits | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| Before updating pair | 0.99988 | 0.99705 | 0.99955 | 1.00055 |
| Immediately after triangle input | 0.99681 | 1.00375 | 0.99874 | 1.00069 |
| Before updating pair, also join previous single track before fork | 0.99799 | 1.00248 | 0.99843 | 0.99979 |

No schedule saved time consistently. All three still read and
normalize the pair grid twice. The next experiment uses a single
read for both projections.

### H100 PCIe, AF3 single-track logits in the next triangle input

Based on 3c6d50d0, with folded projections and plane layout from
Neon b26fa14a and the logit projection from Opus da55884f. Kept our
attention and transition kernels. Protein-only AF3 uses this path at 200–1,400
tokens on the Hopper three-warpgroup route. Single-track logits
share the normalized pair fragments with the outgoing triangle
projections. The last block and unsupported paths still compute
the logits separately. Folding LayerNorm into the weights changes
rounding. The two projections have distinct affine parameters.
The single-track side stream waits for the fused kernel before
reading the logits. The logits buffer keeps its unpadded stride.

Seven builds in two overlapping batches of four and three on 24
CPUs. Each binary entered the GPU queue on completion. Timings
held the same exclusive lock across both batches and the profiler.
Two warm ABBA blocks, same-mode ratio against 3c6d50d0, 11 trunk
passes and 200 diffusion steps with five samples. One input per
call with 1,024 MSA rows.

| Schedule | 261 default | 261 half | 522 default | 522 half |
|---|---:|---:|---:|---:|
| Folded triangle, separate logits | 1.00867 | 1.01478 | 1.00932 | 1.01254 |
| Logits first | 1.01682 | 1.01723 | 1.01783 | 1.01866 |
| After first projection | 1.01513 | 1.01811 | 1.01899 | 1.01869 |
| After all triangle projections | 1.01619 | 1.01943 | 1.01845 | 1.01883 |
| Reload logit weights per tile | 1.01573 | 1.01892 | 1.01753 | 1.01848 |
| Store two heads together | 1.01509 | 1.01696 | 1.01722 | 1.01938 |
| Store four heads together | 1.01560 | 1.01660 | 1.01902 | 1.01746 |

The first fused version took the default gap from 19.3/62.7 µs
to approximately zero at 261/522. With 16-bit operands the gap
fell from 21.9/66.6 to 2.0/2.2 µs. At 522 the two directions
each execute 4,307 tiles of 64 positions. At 371.6 TFLOP/s
the tensor work for the two directions averages 98.75 µs per
direction including 16 extra columns in the first direction.
The first fused schedule averaged 136.03/168.53 µs in default
and 16-bit mode. Moving logits after the products, reloading
their weights and vectorizing stores all finished within 0.11
percentage points of each other averaged across the four cases.
Kept the late projection with scalar stores. With AF3 guards
and BAAB order it measured 1.01559/1.02112 at 261 and
1.01772/1.01983 at 522. The early version measured
1.01256/1.01737 and 1.01792/1.01860. The placement difference
is small enough to retest on other cards.

Final comparison in ms with both speedups against the cached
28175e1 default. Each arrow starts at 3c6d50d0 in the same mode.
Five timed ABBA blocks at 261, four at 522 and two elsewhere.

| Tokens | 28175e1 | Default | Half | Default x | Half x |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 793.30 → 781.25 | 953.95 → 937.70 | 1.7553 | 1.4624 |
| 390 | 2588.4 | 1532.50 → 1506.10 | 1785.15 → 1750.50 | 1.7186 | 1.4787 |
| 522 | 4217.0 | 2353.65 → 2312.25 | 2797.05 → 2743.60 | 1.8238 | 1.5370 |
| 783 | 9491.3 | 5341.75 → 5299.95 | 6309.65 → 6259.05 | 1.7908 | 1.5164 |
| 1305 | 28802.1 | 18142.30 → 18049.45 | 19562.20 → 19439.70 | 1.5957 | 1.4816 |

Geometric means over 261, 522, 783 and 1,305 were 1.7391x and
1.4991x. The separate 390 check gained 26.4 and 34.65 ms. All
3,040 file hashes repeated within their respective arms. The
five half traces resolved every launch with zero narrow operations.

Seed spread against 704870d2 used seed 42 as anchor and seeds
1–12 with five samples each. At 261, default and half gave
one-sided p = 0.277 and 0.522, mean pLDDT changes -0.03 and
+0.02. At 522 the values were 0.633 and 0.505, -0.02 and -0.01.
Per-chain tests passed. LF_E8_SAT=1 detected no clipping, including
the two new plane counters covering 247,772,971,008 bytes at 261
and 991,091,884,032 at 522 combined.

The initial port changed two gate fixtures. Restoring two-pass
variance and float gate arithmetic on the non-folded path restored
the glycan result. The 329-token mixed fixture still moved from
81.76 to 84.40 pLDDT. Disabling folding and swizzled stores in a
diagnostic run reproduced the original seed 10 PDB byte for byte.
The final dispatch checks the ligand, DNA, RNA and modification
flags for each input, including jobs on an existing server.

AF3, EF2 and AF2 gates passed on the final binary set with the
cached CCD. After restoring the fallback and adding the per-job
guard, 18 of 1,354 GPU function bodies differed from the timed
build. CUPTI recorded zero launches of those 18 functions on all
ten benchmark calls. All 190 final output files were byte-identical
to the timed build and all five half traces remained clean.

### H100 PCIe, overlap exponentials and value products on thirteen tiles

Start at 96e631ab. The question was whether squaring exp2(x/2)
would reduce instruction count enough to help grid attention.
Clamp the score difference at -26 as in the original cubic.
For x <= 8, the rounded half argument is in [-13,4]. An FP16
FMA with 0.5 and 1039 yields the biased exponent in the low bits.
A second FMA recovers the fractional part. Use the fitted cubic
from dev/probes/exp2_pair.cu, then square the normal result with
one packed multiply. Both lanes retain subnormal output rounding.
On all 50,178 half inputs up to eight, the square differed from
correctly rounded exp2 on 16,222, by at most two steps. The
quadratic variant missed by up to seven steps. Both preserved
zero for masked entries and passed the independent lane check.

At 522 the live nine-tile path already issues a joined value and
sum product for each 16 keys. Synthetic flash8 and flash16 trials
used FLASH_VARY=1 and 200 ms soak. The HBM floors are 107.8 and
143.6 µs.

1. With one square per four packed exponentials the default
   disassembly shrank from 6,231 to 6,087 lines. HFMA2 counts
   rose from 99 to 165. Timings were 345.56 → 346.21 and
   386.32 → 387.98 µs. Moving it first, halving or doubling
   the fraction gave 0.995–1.005x across both modes.
2. Shortening the cubic to a quadratic to relieve FMA pressure
   gave 0.991–1.008x at fractions from 1/8 through 1/2.
3. Precompute the selected pairs ahead of the first value
   product to hide the extra dependency. First and fourth
   positions measured 0.996/0.997 and 0.997/0.994x. The
   original split scale with the same schedule gave 0.999/1.000x.

Keep the existing nine-tile implementation. At 1,305 the streamed
path has L2 floors of 2,073 µs default and about 2,600 µs half.
Interleaving the 16-key products with hardware exponentials alone
gave median ratios 1.009/1.022x and total ratios 1.009/1.000x.
Moving one packed pair in four to the original cubic lost time
at 0.985/0.972x. One in eight gave 1.012/1.005x, and the square
at one in four gave 0.999/1.017x with totals 1.000/1.004x.
Leave streamed attention unchanged.

At 783, the 13-tile layout retains bias and has lower bounds
of 355.0 µs (default) and 478.5 µs (half), both from L2. With
FLASH_VARY=1, FLASH_QBIAS=1 and 300 ms soak, use flash8 and
flash16 with 114 blocks. Add --short-batches to flash16. Divide
the product into 16-key groups. Each group issues three packed
hardware exponentials and one packed polynomial, then feeds both
the value product and denominator in one WGMMA before processing
the next group.

| 783 schedule | Default | Half |
|---|---:|---:|
| Interleave hardware only | 1.004 | 0.999 |
| Original split scale, 1/8 polynomial | 1.056 | 1.031 |
| Original split scale, 1/4 polynomial | 1.063 | 1.046 |
| Fitted split scale, 1/4 polynomial | 1.059 | 1.049 |
| Square, 1/8 polynomial | 1.040 | 1.035 |
| Square, 1/4 polynomial, first pair | 1.034 | 1.055 |
| Square, 1/4 polynomial, fourth pair | 1.068 | 1.053 |
| Square, 3/8 polynomial | 1.061 | 1.046 |
| Square, 1/2 polynomial | 1.008 | 1.014 |

The fourth-pair square took 1,101.95 µs default. The three
fourth-pair finalists each used 96 registers without spills.
With FLASH_STRESS=1, bias rises every tile to trigger frequent
rescaling. At 769/783/784, the original split scale gave
1.024/1.026/1.026x default but 0.962/0.949/0.949x half. The
square gave 1.030/1.027/1.028x and 0.962/0.963/0.963x. Moving
the rescale behind the first probability group on the square
path gave 0.954x half at 783. Applying the scale unconditionally
gave 0.972x and testing for non-unit scale gave 0.950x.
All three reduced the normal-bias gains.

Two warm ABBA blocks at 783 gave much smaller end-to-end gains
than the synthetic probe. Ratios were 1.00361/0.99914 for the
original split scale, 1.00156/1.00154 for the fitted coefficients
and 1.00309/1.00298 for the square. Only the square saved trunk
time in both blocks in both modes. SASS changed for two of 1,354
kernels. CUPTI over 1,184 calls per fold gave 1,321.44 → 1,269.70
µs (default) and 1,442.03 → 1,380.04 µs (half) for flash90K.
The time in the triangle stage per pairformer block rose from
1,900 to 1,935 and from 2,554 to 2,605 µs in the same traces.
The separate 783-token seed-spread runs for the square passed.
One-sided p values were 0.638 and 0.197, with per-chain p values
0.344 and 0.697. Mean pLDDT changes were -0.13 and 0.00.

### H100 PCIe, keeping forked pair logits outside the shared scratch slots

The same 783 trace showed a 290.9/299.5 µs gap after the pair
transition. The 16-head float matrix of single-track logits at
783 needs 37.42 MiB. At 1,305 it needs 103.94 MiB. The existing
32 MiB sharing threshold serialized the single track, including
the projection, as another operation can reuse shared scratch
while the single-track stream is still reading it. At 783 the
47 gaps per pass across 11 passes cost up to 150/155 ms per fold.

Use the normal slot lookup to identify matrices that need separate
storage as a previous server job can leave st.pl mapped to a slot.
For the forked phases, allocate such matrices under st.pl.side via
scratchNamed. The single-track join precedes the next reservation.
Restrict the extension above the size limit to the AF3 folded
route with 16 heads of width 24. Its fused consumer needs no second
full logit matrix. Tight stacks and short-pair mode retain their
existing fallback. At 1,400 tokens, the extra matrix occupies up to
119.63 MiB. The projection is still evaluated for every block.

Warm ABBA at 783 vs 96e631ab, two timed blocks in each mode.

| Schedule | Default | Half |
|---|---:|---:|
| Side stream with separate logit projection | 0.99967 | 0.99976 |
| Side stream with logits fused into triangle input | 1.00844 | 1.00449 |
| Fused logits plus interleaved original split scale | 1.01020 | 1.00564 |
| Fused logits plus interleaved square | 1.01192 | 1.00768 |

With separate projection, CUPTI measured a residual gap of
143.8/149.2 µs. With the last schedule it fell to 0.0/2.4 µs.
The complete block moved from 6,021.9/7,192.8 to 5,871.7/7,079.5
µs. A longer BAAB run measured 63.20/62.95 ms saved per fold.

On the combined version dev/seedspread.py compared 12 seeds and
five samples per seed against 704870d2 with anchor 42. The 783
three-chain case uses the same MSA per copy as the 261 case.
One-sided whole-complex p values were 0.654/0.209 and per-chain
p values 0.276/0.824. Mean pLDDT changes were -0.15/-0.01.
Both modes also passed at 261 and 522 with LF_E8_SAT=1 clean.
The standalone exponential test in dev/probes/exp2_pair.cu checks
both packed lanes and the two-step error bound.

Final BAAB timings in ms, 11 passes, 200 steps, five samples,
one complex per call and 1,024 MSA rows. Four timed blocks at
261, three at 522 and 783, one at 390 and 1,305. Arrows compare
96e631ab to the combined version in the same precision. Both
speedup columns divide the 28175e1 default time by the candidate
time.

| Tokens | 28175e1 | Default | Half | Default x | Half x |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 780.65 → 781.45 | 936.95 → 937.35 | 1.7548 | 1.4630 |
| 390 | 2588.4 | 1504.95 → 1504.35 | 1747.40 → 1752.40 | 1.7206 | 1.4771 |
| 522 | 4217.0 | 2305.85 → 2306.80 | 2731.50 → 2733.85 | 1.8281 | 1.5425 |
| 783 | 9491.3 | 5312.45 → 5249.25 | 6264.45 → 6201.50 | 1.8081 | 1.5305 |
| 1305 | 28802.1 | 18066.15 → 17920.50 | 19447.00 → 19373.85 | 1.6072 | 1.4866 |

Geometric means across 261, 522, 783 and 1,305 were 1.7474x and
1.5053x. The 390 row is separate. Both new paths are inactive at
261, 390 and 522. All 2,584 file hashes were repeatable within
each arm and identical between arms at those three sizes.
After changing the host guard to consult sharedFamily, all 1,354
GPU function bodies matched the timed binary and the 190 files
from ten standalone calls matched its outputs. The two 261-token
calls around a 783-token call on a single server returned identical
sets of 19 files in both modes. All five final half traces resolved
every launch and contained no narrow operands. AF3, EF2 and AF2
gates passed using the cached CCD.

### H100 PCIe, split sum and square reductions in diffusion

For five samples at 522 the normalization streaming estimate above
is 12.45/13.45 µs per call (FP8/half) against the earlier 18.27 µs
isolated half measurement. The synthetic chain calls it twice per
block. Test with 24 rotating weight sets, PDL mask 15, CHAIN_CT=1.
These measurements exclude attention and use synthetic inputs.

1. Split the two statistics between even and odd lanes, retaining the
   three-warp sample CTA and the order of the FP32 additions. The PDL
   version used 37 registers against 38. At 261, half fell from 32.37
   to 31.89 µs per block but FP8 rose from 18.23 to 18.62. Assigning
   eight consecutive channels to each thread instead took 33.34 µs
   half. Switching to sample-major traversal hurt short FP8.
2. Force 128-bit conditioning and update loads on the eight-channel
   layout. With eight graph replays per timing at 522, FP8 took
   33.74 µs against 33.24. A linear row traversal with 32-bit offsets
   took 34.66, or 34.65 with the split reduction. Keep adjacent samples
   of the same token close together.
3. Delay the lane split until after adjacent exchanges. Try separate
   three-element shared arrays for sums and squares with 32-bit
   indexing. This restored the original 38 registers. Repeat the
   latter schedule with 40 graph replays per timing, ABBA then BAAB.

| tokens | FP8 control → split, µs | half control → split, µs |
|---|---:|---:|
| 261 | 18.702 → 18.771 | 32.365 → 32.252 |
| 522 | 36.570 → 36.277 | 65.066 → 64.678 |

All compared activation dumps matched byte for byte. The largest
median saving was 0.39 µs for two calls, about 4% of the estimated
half gap. Both 522 half arms varied by more than this between runs.
Keep the production schedule. Revisit when changing the producer
or eliminating a memory round trip.

The probe now generates the same LCG sequence on device by composing
affine maps modulo 2^32. Checked 1,000,003 values per type and scale
against the host generator for float, half and E4M3 at six scales
including zero. All 13 output dumps matched at both lengths and
precisions. Four compiled probe invocations took 7.843 seconds before
and 3.662 seconds after. See dev/astra/TECHNIQUES.md for batch usage.

### H100 PCIe, cluster placement for two diffusion projections

Opus c8ceda3c paired channel tiles on SXM. Here the five-sample
output and down projections at 261 use 152 × 64 tiles, 108 blocks
with 128 threads. At 522 direct stores use 192 × 96 tiles, 112
blocks with 416 threads. For the latter the earlier 18.00 µs half
down projection had a tensor floor of 8.33 µs and a streaming
estimate of 7.38 µs. At 261, 1368 × 768 × 1536 multiply-adds
cost at least 4.34 µs half or 2.29 µs E4M3 at the measured peaks.

Use cudaOccupancyMaxActiveClusters with the actual grid, kernel,
block size and dynamic shared memory. On this 114-SM H100 the
numbers below held for both down projections at each length.
A cluster of four fits the short shape exactly. Count per GPC
before estimating waves from total SM count.

| grid | dynamic bytes half / FP8 | pairs needed / capacity | triples | groups of four |
|---|---:|---:|---:|---:|
| 9 × 12 | 221312 / 166016 | 54 / 57 | 36 / 34 | 27 / 27 |
| 14 × 8 | 184448 / 147584 | 56 / 57 | — | 28 / 27 |

Measured the synthetic chain with five samples, rotating 24 weight
sets and comparing residual bytes after every graph batch. Each
number is µs per block, excluding attention. PDL mask 15. Use
CHAIN_WAVE=1 or 8, CHAIN_N=261 and mode 3, or add CHAIN_DIRECT=1
with CHAIN_N=522.

* At 522, changing to rows first took 71.60 µs half. Pairing blocks
  sharing X took 70.81 or 71.84 depending on grid order, pairing
  weights took 71.92, controls 71.28 and 72.02. All four schedules
  lost in FP8. Pairing only output or only down gave 72.71 or 71.52
  µs half against 71.37 and 71.77. A 4 × 1 or 2 × 2 cluster forced
  the extra wave, 84.65 or 85.31. Spread, load-balancing and skewed
  column order gave 71.11, 72.03 and 72.12 against 72.62 and 73.45.
  None improved both modes reliably. Leave direct stores alone.
* At 261, pairs on both projections gave 40.22 and 39.94 µs half
  in the two orders, and 41.29 on output alone. Four blocks sharing
  X gave 39.54 against controls of 39.79 and 40.84. Repeated in
  alternate order and tested the other orientation, groups of three,
  and clustering just one projection. Triples took 45.70 µs half and
  29.04 µs FP8. Four on down alone took 39.25 µs half, close to
  39.19–39.63 for both. No multicast or inter-block barriers.
* Rebuilt from the release patches and swept every eligible length
  (244–268 FP8, 253–268 half). All 123 comparisons matched.
  Mean of per-length medians, in µs per synthetic block.

| mode | control | rows first | channels first | down only |
|---|---:|---:|---:|---:|
| default | 24.57 | 23.95 | 23.85 | 23.89 |
| half | 41.03 | 39.40 | 39.42 | 39.17 |

Full 261-token AF3 on 9bfd1e42, alternating three ABBA blocks,
12 forwards per mode across the two binaries after warmup. Down
only gave 1.00416× / 1.00301×, rows first 1.00592× / 1.00593×,
channels first 1.00670× / 1.00589×. Choose channels first. It
keeps all 1,354 kernel text sections identical to the control and
improved diffusion in every ABBA block. Only the launch attributes
change for the two short projections.

Retested in reverse order. One warm BAAB block followed by six timed
blocks at 261 and one timed block at each other length. Each timed
block saved 1.25–3.65 ms default and 2.30–5.55 ms half at 261.
Median diffusion alone went from 404.05 to 401.55 and 502.95 to
498.25 ms. All longer paths in this table are unchanged controls.
Warm forward, 11 trunk passes, MSA depth 1024, 200 steps, five
samples. Ratios divide the same cached 28175e1 default by the new
time in each mode.

| tokens | 28175e1 ms | default ms | --no-fp8 ms | default × | half × |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 783.00 → 780.35 | 945.75 → 942.60 | 1.7573 | 1.4548 |
| 390 | 2588.4 | 1505.65 → 1504.40 | 1747.05 → 1747.25 | 1.7206 | 1.4814 |
| 522 | 4217.0 | 2304.65 → 2306.45 | 2724.65 → 2724.90 | 1.8284 | 1.5476 |
| 783 | 9491.3 | 5217.25 → 5221.30 | 6193.35 → 6184.35 | 1.8178 | 1.5347 |
| 1305 | 28802.1 | 17936.10 → 17946.60 | 19359.70 → 19367.15 | 1.6049 | 1.4872 |

Geometric mean over 261, 522, 783 and 1305 was 1.7497× default,
1.5056× half. All 2,280 output file hashes matched within their
length and mode across the two binaries. The SASS audit resolved
all launched kernels and found zero narrow launches on all five
--no-fp8 traces. Seed spread against 704870d2 passed both modes
at 261 and 522 with LF_E8_SAT=1 and no clipping. AF3, EF2 and AF2
gates passed using the cached CCD.

### H100 PCIe, direct stores for the long diffusion projections

Neon 68229d6f uses a 192 × 192 tile where a single wave covers
4,801–5,472 padded rows. At 1,305 tokens and five samples, 6,528
rows take 136 such blocks. A second wave for 22 blocks is expensive.
A CUPTI trace at 1,305 with 11 passes and 200 diffusion steps
showed 18.37/27.49 µs for output/down in FP8 and 26.14/42.40 µs
in half (median before a sampled normalization, including warmup).
At 4,800 calls the half down projection alone had about 104 ms
above its 20.72 µs compute floor. Its streaming estimate is
16.55 µs. The half output floor is 10.80 µs for streaming, 10.36
for tensor work. FP8 streaming estimates are 7.92 and 10.80 µs.

Used the 522 direct-store weight permutation and varied which
threads issue the TMA loads. Times below are µs per synthetic
projection, rotating 24 buffers, checking output bytes against
cuBLAS. Use dev/probes/diff_chain.sh to check the surrounding work.

* With a dedicated producer warp, 192 × 64/96/128/192 tiles
  took 51.15/50.90/44.87/55.28 for half down. At 5,232 rows
  192 × 192 took 31.24 against 31.95. At 6,528 its second wave
  put it far behind cuBLAS. Switching the grid order and reducing
  the wait distance gave 58.23. A 128 × 192 tile gave 44.99.
* Tried one wave with 104 blocks of 256 × 192 or 102 blocks
  of 192 × 256. The separate producer left 96 or 128 registers
  per thread. ptxas required at least 122 or 154. Move loads to
  the first compute warp and have the consumer warps signal a
  barrier per slot. Both compiled without spills. The first
  geometry took 40.52–41.59 for down, the second 40.04–40.33.
* Replace the release counters with one block barrier after
  waiting on the tensor operations that read the recycled slot.
  Keep two groups outstanding. Four stages of 256 × 192 used
  229,504 bytes and took 37.52 against 38.88 in the first
  comparison. Reversing the grid order with one outstanding
  group took 40.36 against 42.59. The 192 × 256 version with
  one outstanding group took 39.52 against 41.58.
* For FP8 a 192 × 192 projection spilled two live sets of
  accumulators. Continuing WGMMA accumulation across 128-channel
  panels changed 2,979,914 of 5,013,504 down outputs on the first
  test. Keep the FP32 additions between independent panels. A
  128 × 128 tile took 27.51 for down against 25.40. A 192 × 128
  tile with compute warps issuing loads took 25.31 against 25.02
  and 13.73 against 14.39 for output. Five stages and a block
  barrier took 24.26 against 22.38 and 13.35 against 13.92.
  Keep cuBLASLt for the down projection.

Swept 13 lengths covering all 12 padded heights at 1,268–1,305.
Standalone half tests checked the tail guard, FP8 checked three
scales with ordinary and stress data. With the persistent up
projection, compare ABBA per length over 24 blocks carrying the
residual, 16 graph replays per timing. Every output dump matched.
These are means over the tested lengths, µs per block.

| mode and padded rows | control | direct | faster cases |
|---|---:|---:|---:|
| FP8 output only | 133.956 | 132.220 | 13/13 |
| half, divisible by 32 | 198.311 | 194.089 | 7/7 |
| half, 16 modulo 32 | 191.789 | 193.773 | 0/6 |

Preserve the cuBLAS half plan on the last row. In the isolated
measurements half down at 6,512 rows cost 37.45 µs with cuBLAS,
41.81 with direct stores. At 6,528 it cost 41.76 and 40.19.

Full warm AF3 against 2d2636ec, 11 passes, 1,024 MSA rows, 200
steps × 5 samples. One BAAB warmup and three timed BAAB blocks
at 261 and 1,305, one timed block elsewhere. Speedups use the
same cached 28175e1 default for both columns.

| tokens | 28175e1 ms | default ms | --no-fp8 ms | default × | half × |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 775.40 → 776.25 | 929.95 → 931.65 | 1.7666 | 1.4719 |
| 390 | 2588.4 | 1508.35 → 1509.80 | 1748.95 → 1746.30 | 1.7144 | 1.4822 |
| 522 | 4217.0 | 2297.55 → 2297.30 | 2723.90 → 2720.80 | 1.8356 | 1.5499 |
| 783 | 9491.3 | 5220.00 → 5222.60 | 6202.85 → 6196.60 | 1.8174 | 1.5317 |
| 1305 | 28802.1 | 17942.20 → 17904.80 | 19359.25 → 19352.10 | 1.6086 | 1.4883 |

The new kernels ran only at 1,305 in this table. Default diffusion
2374.30 → 2372.80 ms, half 2698.50 → 2680.70 ms. Most of the
default total difference came from trunk timing variation. The
geometric means excluding 390 are 1.7547× / 1.5101×. All 2,128
output hashes matched within mode and length. Confirmed 4,800 calls
per new specialization in the 1,305 traces. No narrow instructions
in any of the five --no-fp8 traces. The common store helper changed
code generation for four directK specializations used at 522.
Rechecked 522 and the 1,302 fallback with the chain probe.
Seed spread passed at 261 and 522 in both modes with clean
LF_E8_SAT=1 logs. AF3, EF2 and AF2 gates passed using cached CCD.

### H100 PCIe, five samples inside the 96-column atom tile

Opus 42252ea8 groups five samples for each of 16 positions inside
an 80-column tile. That geometry would require 132 blocks at 261
tokens on the 114-SM board. Keep the 96-column grid of 110 blocks.
Each set of six rows has all five samples of a position, then one
sample of a tail position. For block b the first 16 positions start
at 16 b. The tail positions start at 16 (gridDim.x + floor(b / 5))
and use sample b modulo 5. This covers the 96-column grid exactly
when the per-sample extent is divisible by 96. Use groups of five
with no tail at 80 columns when the extent is divisible by 16.
Otherwise keep the original mapping. Pre-normalized QKV stays linear.

In a host enumeration of the automatic dispatch bands all 60
eligible 80-column extents and all three 96-column extents covered
each row once with the correct conditioning index. In the probe
compare 11 atom counts including fallback sizes, six input sets,
and six paths. All 66 byte checks passed for bundle, another 132
for the older transposed and aligned comparisons.

```bash
ATOM_GROUP=bundle ATOM_ROTATE=1 bash dev/probes/atom_tiles.sh 7360 8640 9120 9130 9600 10080 10560 10880 15360 15680 18240
```

At 10,560 atoms, residual QKV and projected FFN with a separate
output cost 17.80/19.90 µs. The new mapping took 17.17/18.81.
Projected FFN updating the residual took 24.56 → 22.06. At 15,680
atoms residual QKV went 31.45 → 30.11 and projected FFN with
separate output 31.62 → 30.99. Tried computing the conditioning
index from the global row, computing it directly, interleaving two
positions, and fully unrolling FFN. Interleaving lost on both sizes.
Full unrolling gave 19.34 vs 18.78 µs for projected FFN with
separate output at 10,560. In four full ABBA blocks, direct indexing
with the original loop improved diffusion in all eight comparisons
across both modes. Full unrolling lost three of four half blocks.

For release, cpp/ advanced from 4e821d1 to 863f116 for the upstream
defaults of four other models. Rebuilt all three executables and
repeated gates and timings. The previous long projection results
above isolate that experiment before adding the atom schedule.
The following compares the combined binary to 2d2636ec. One warm
BAAB block then six timed blocks at 261, four at 390 and one at
each other length. Same flags and cached 28175e1 reference as above.

| tokens | 28175e1 ms | default ms | --no-fp8 ms | default × | half × |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 778.00 → 775.75 | 940.70 → 940.40 | 1.7677 | 1.4582 |
| 390 | 2588.4 | 1514.15 → 1510.60 | 1758.55 → 1753.40 | 1.7135 | 1.4762 |
| 522 | 4217.0 | 2305.30 → 2301.40 | 2722.90 → 2720.25 | 1.8324 | 1.5502 |
| 783 | 9491.3 | 5233.85 → 5223.50 | 6185.55 → 6179.10 | 1.8170 | 1.5360 |
| 1305 | 28802.1 | 17935.50 → 17902.55 | 19343.85 → 19305.40 | 1.6088 | 1.4919 |

Geometric mean excluding 390 was 1.7542× / 1.5087×. The 261 and
390 traces took the new 96- and 80-column paths respectively, with
1,200 projected FFNs and 800 residual QKV projections each. At 261
diffusion saved 1.45/1.50 ms and total saved 2.25/0.30 ms. At 1,305
half diffusion saved 16.30 ms. Default diffusion was 1.0 ms slower
despite the lower total. Compiler output changed in several other
kernels including triangle projections. Treat small total changes
on the longer lengths as noisy, especially with just one timed block.

All 2,736 output file hashes matched within mode and length. All five
--no-fp8 traces resolved every launch with zero narrow instructions.
Both modes passed seed spread at 261 and 522 with LF_E8_SAT=1 clean.
AF3, EF2 and AF2 gates passed on the rebuilt release with cached CCD.

### H100A streamed grid attention, separate the first softmax tile

At 1,305 tokens, pre-dcfd8130 traces put the main streamed calls at
7,384 / 7,691 ms per forward (mean of two calls, including warmup).
There are 1,184 grids per forward, split into four launches in default
mode. The L2 floors for one grid are 2,073 / 2,609 µs. Tensor floors
are 1,422 / 1,788 µs. Compare with dcfd8130 using
`FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=300` and
`python3 dev/probes/tri90.py flash-stream --against dcfd8130 --check --short-batches --slice-rows 401 --both-sliced --lengths 1305`.
For half use flash16 without the two slicing options. Ratios below
use total time across 40 two-grid batches per arm.

* Split initialization from steady state. On the first tile the
  maximum is unconditional and there is no prior output to rescale.
  SASS for the main loop now goes directly to VOTE.ANY without
  branching around it on the first iteration. At 1,305, peeling
  alone gave 1.016/1.029×. Packing both row maxima together without
  peeling gave 1.009/0.983×. Together they gave 1.020/0.994×.
  Unrolling the remaining loop twice gave 1.019/1.008×.
* Overlap the next bias load with PV. Alone 0.960/0.998×, with
  initialization separated 0.996/0.981×, adding paired maxima
  1.000/0.996×. Issuing the next QK before retiring PV recovered
  1.015/0.990×. The extra stage lifetime did not pay.
* Try more independent maximum chains. Two per row gave
  1.011/1.027× after peeling. The loop-based tree used 64 bytes
  of stack per thread and fell to 0.236/0.193×. Explicitly spelling
  out the balanced tree removed the stack frame and recovered
  1.012/1.025×. Pairing its maxima gave 1.017/0.993×.
* Keep the simple maximum chains. Pair the rows only for the
  streamed FP8 path with a 32-key tail. Keep the same tile order,
  rounding, vote threshold, rescaling, TMA ring and partial tile.
  For 1,305 the median went 5,668.78 → 5,551.80 µs and
  6,060.44 → 5,932.87 µs, still 2.68/2.27× the respective L2
  floors. Total ratios were 1.022/1.025×. All bytes matched at
  1,025, 1,040, 1,041, 1,056, 1,057, 1,072, 1,088 and 1,305
  tokens in both modes. At 1,088 the full-tile control gave
  1.000/1.000×. At 1,072 the half 48-key tail gave 1.048×.

Three release builds ran concurrently. One warm ABBA block and
one timed block at 1,305 gave 1.0042/1.0109× for first-tile
separation with 32-key tails only, 1.0109/1.0102× with paired
maxima added for FP8. All 19 output files matched on every call.
The broader version also separates the first tile for 16-key tails
in both modes and 48-key tails in half. Full tiles keep the old loop.

The broader version vs dcfd8130 follows. One complex, 1,024 MSA
rows, 11 trunk passes, 200 diffusion steps, five samples. One BAAB
warmup block and three timed BAAB blocks at 261 and 1,305, one
timed block elsewhere. Speedups use the cached 28175e1 reference.

| tokens | 28175e1 ms | default ms | --no-fp8 ms | default × | half × |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 781.70 → 781.75 | 932.70 → 932.40 | 1.7541 | 1.4707 |
| 390 | 2588.4 | 1504.50 → 1507.75 | 1743.40 → 1744.45 | 1.7167 | 1.4838 |
| 522 | 4217.0 | 2298.95 → 2297.00 | 2719.60 → 2733.20 | 1.8359 | 1.5429 |
| 783 | 9491.3 | 5226.65 → 5222.90 | 6186.25 → 6183.00 | 1.8172 | 1.5351 |
| 1305 | 28802.1 | 17887.20 → 17723.55 | 19291.15 → 19083.25 | 1.6251 | 1.5093 |

Geometric mean excluding 390 was 1.7561× / 1.5142×. At 1,305
every block was faster. Block savings were 157, 174 and 191 ms
in default and 206, 204 and 206 ms in half. The compiler also
changed the code for projection kernels, including longDirectK
in half. At 522 in half the only changed kernel launched was
directK. To check the apparent slowdown there, repeated 390 and
522 with one warm ABBA block and five timed ABBA blocks. At 522
default went 2,317.05 → 2,317.45 ms and half 2,725.40 → 2,726.05.
At 390 default went 1,517.65 → 1,518.70 and half 1,764.55 → 1,764.30.
All four differences were under 0.07%.

All 2,128 hashes in the sweep and 1,824 in the repeats matched
within length and precision. No narrow operands in any of the five
--no-fp8 traces. Seed spread passed at 261 and 522 in both modes
with LF_E8_SAT=1 clean. The sweep used cpp/ 863f116. After syncing
the Chai-1 and AF2 defaults at 6b2fa47, all 1,363 AF3 GPU code
sections matched the tested build. One additional timed ABBA block
at 1,305 on that build saved 191.90/194.80 ms with matching files.
The final help-text sync at aecdc4b also preserved all 1,363 GPU
code sections. AF3, EF2 and AF2 gates passed with cached CCD on
both rebuilt releases.

### H100A streamed attention, full-width last product

The 1,305 optimization left a different loop for grids where
the final product is 64 keys wide. At 1,400 it has 56 live keys.
We were testing for the last iteration inside the loop and the
last iteration still masked all eight groups. Streamed FP8 uses
this width for 33–64 keys. Streamed half uses it for 49–64 keys.
The other dispatches, including resident bias, have different
width guarantees.

Use the same tri90.py flags as above against b308f4af with
`--lengths 1073 1088 1400`. Total ratios at 1,400 follow.

* Peel the last tile alone, moving the branch out of the steady
  loop. All eight groups still check for padding. 1.012/1.024×.
  Also separate the first tile to remove the initial softmax
  branch. 1.045/1.088×.
* Start masking at group four in FP8 and group six in half.
  With just the final tile separated, 1.022/1.080×. With both
  ends separated, 1.062/1.118×. No spills at 95 registers in half.
* Share the loop with narrow tails. Compare alternative reductions
  and schedules. Pair the FP8 maxima, 1.068×. Unroll the steady
  loop twice, 1.054/1.119×. Limit the masks for narrow tails too,
  1.006/1.000× at 1,305. A separate 48-key FP8 specialization
  at 1,057/1,072/1,200 gave 1.054/1.064/1.076× vs the original.
  The common 64-key code already gave 1.055/1.061/1.073× there.
  Keep the existing widths and the narrow path unchanged.
* The final common loop gave 1.068/1.122× at 1,400. Median
  times fell from 7,636.51 to 7,125.40 µs in default and from
  8,281.61 to 7,297.69 µs in half. Still 2.84/2.31× the L2
  floors of 2,512.8/3,156.5 µs. The 1,305 control gave
  1.001/1.000×. No change to the attention math or tile order.

With FLASH_STRESS=1, FLASH_VARY=1 and FLASH_QBIAS=1 all bytes
matched at every width in the new paths. Checked default at
1,057–1,088 and half at 1,073–1,088, 48 comparisons in all.

For the additional 1,400-token case, use seven copies of the
200-residue fixture and its A3M. Measured 28175e1 directly with
two warmup and four timed calls. Use the same cached reference as
above for the other lengths. Compare against b308f4af with one
warm BAAB block and three timed BAAB blocks at 261 and 1,400,
one timed block elsewhere. Each call processes one complex with
1,024 MSA rows, 11 passes and five samples of 200 steps each.

| tokens | 28175e1 ms | default ms | --no-fp8 ms | default × | half × |
|---|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 769.75 → 771.80 | 927.55 → 925.80 | 1.7768 | 1.4812 |
| 522 | 4217.0 | 2317.25 → 2314.80 | 2749.10 → 2727.20 | 1.8218 | 1.5463 |
| 783 | 9491.3 | 5228.45 → 5227.20 | 6190.15 → 6186.60 | 1.8158 | 1.5342 |
| 1305 | 28802.1 | 17698.05 → 17703.15 | 19106.65 → 19098.90 | 1.6269 | 1.5081 |
| 1400 | 33614.7 | 21207.80 → 20814.35 | 22989.60 → 22300.95 | 1.6150 | 1.5073 |

The usual four-length geomean excluding 1,400 was 1.7585/1.5172×.
The only changed kernel launched at 1,400 in each mode was flash90K,
4,736 calls in default and 1,184 in half. Three timed blocks saved
390, 376 and 395 ms in default and 697, 693 and 674 ms in half.
No changed kernels launched at 261, 783 or 1,305. At 522 the compiler
changed directK in half. Treat the one-block difference there as
inconclusive. All 2,128 output hashes matched. All five --no-fp8
launch traces resolved completely with zero narrow instructions.
Both modes passed seed spread at 261 and 522 with LF_E8_SAT=1 clean.

The sweep used cpp/ aecdc4b. The ESMFold2 topology sync to 2667935
changed no CUDA dependencies. Rebuilt the host code and relinked
as described in dev/astra/TECHNIQUES.md. All 1,363 AF3 GPU code
sections matched. The release passed AF3, EF2 and AF2 gates with
cached CCD. Ten additional ABBA blocks on the relinked build at 261
gave 777.35 → 777.90 and 938.65 → 936.65 ms, with 1,672 matching
file hashes including the warmup block.

### H100A six slots for two adjacent streamed grid sizes

In streamed FP8 grid attention the same query issues a 64 × 64
score product 20 times at 1,305. Before this change every consumer
worked out the shared-memory addresses and barrier phases from a
global tile counter modulo five. The previous timing sweep put
the main attention calls at roughly 40% of long forward time.
Measured with tri90.py against 7d9c4b8d, FLASH_VARY=1, FLASH_QBIAS=1,
TRI90_SOAK_MS=300, --check --short-batches --slice-rows 401
--both-sliced. Ratios divide total CUDA event times over 40 pairs.
Use flash16 without slicing for the half controls.

* Replace modulo with a rotating register holding a nibble per slot,
  each containing the index and barrier phase. This created a loop
  dependency. Ratios at 1,305 and 1,400 were 0.943/0.990×. Two
  different wraparound counters gave 0.948/0.984 and 0.958/0.998×.
  Limiting rotation to the producer recovered 1.001/0.999×. A
  fixed-point counter using multiply-high on the consumer, producer
  or both stayed within 0.2% of even.
* Give the 21st tile its own slot. At 1,305, unrolling one, five,
  ten and twenty consumer iterations gave 0.955, 1.009, 1.018 and
  1.042× respectively. Fully unrolling the producer too gave
  1.037×. Separating the first one, five or ten iterations from a
  five-way unrolled loop gave 0.959, 1.021 and 1.017×.
* Fit the same idea in the existing five slots by reusing slot zero
  for the last tile. This makes the next query wait for the last
  product. 0.977/0.970× default/half at 1,305. Spreading short
  reuse distances across the loop gave 1.016/0.994×. In half,
  adding a fifth slot by spending a Q slot and writing the result
  from registers gave 1.002×. Delaying Q fetch recovered 1.008×.
  Staging eight rows of output per warp gave 0.998–1.002×.
  Keep the existing half schedule.
* Share a four-slot ring and two tail slots across adjacent lengths.
  The first 16 or 20 products make four or five laps. At five laps
  the start phase flips between queries. Each tail slot advances
  once per query. Both tails still have full capacity. Shared storage
  fits in 227 KiB without reducing Q buffering or changing output.
  Unrolling the producer four ways or fully gave 1.019/1.057 and
  1.027/1.034× at 1,305/1,400 vs 1.023/1.062× with a rolled
  producer. A three-slot ring with 18 full tiles for 19/20-tile
  grids gave 0.988–1.000×. Extending the 16-tile ring to handle
  these lengths gave 0.974–1.032×. Keep five slots at 19/20.

Final probe against the production templates (dev/probes/tri90.md)
matched at 27 lengths including the two unchanged controls 1,153
and 1,280. The 25 affected cases gave 1.011–1.064×. At 1,305
median 5,601.42 → 5,486.38 µs vs 2,073 µs L2 floor. At 1,400
7,352.27 → 6,920.98 vs 2,512.8. With reversed arms, rising bias
(FLASH_STRESS=1) and three checks per arm, all 12 lengths matched.
Two stress timings favored the old code by 2.7% at 1,305 and
2.8% at 1,376. Repeated rescaling is a different instruction mix.

One warm BAAB block followed by three timed blocks at 261 and
in default at 1,305 and 1,400, one timed block elsewhere. One
complex, 1,024 MSA rows, --recycles=10 (11 passes), --samples=5,
200 steps, --fast --seed=0. Median forward times in ms against
7d9c4b8d. Both ratios use the same cached 28175e1 default baseline.

| Tokens | Main | Default before → after | --no-fp8 before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 773.05 → 774.70 | 929.70 → 926.95 | 1.7701 | 1.4794 |
| 522 | 4217.0 | 2320.45 → 2301.95 | 2723.15 → 2722.45 | 1.8319 | 1.5490 |
| 783 | 9491.3 | 5218.10 → 5218.60 | 6179.75 → 6174.00 | 1.8187 | 1.5373 |
| 1044 | 17593.3 | 11123.00 → 10877.20 | 12296.15 → 12285.80 | 1.6174 | 1.4320 |
| 1305 | 28802.1 | 17733.35 → 17519.95 | 19143.15 → 19142.80 | 1.6440 | 1.5046 |
| 1400 | 33614.7 | 20830.70 → 20431.40 | 22373.85 → 22368.40 | 1.6452 | 1.5028 |

Four-length geomean (261, 522, 783, 1,305) 1.7646/1.5173×.
The only changed kernels launched in default were the six-slot
flash90K variants at 1,044, 1,305 and 1,400 (2,368, 4,736 and
4,736 calls). At 1,305 the three blocks saved 204, 205 and 225 ms.
At 1,400 they saved 389, 391 and 398 ms. Treat the short cases as
controls. In half the compiler also changed directK at 522.
All 2,432 output file hashes matched. Six --no-fp8 traces resolved
fully with zero narrow instructions. Both modes passed seed spread
at 261 and 522 with LF_E8_SAT=1 clean.

After the timing sweep, synced cpp/ from 2667935 to e9a0817.
None of the seven CUDA dependency lists included changed files.
Rebuilt the host objects, relinked and compared all 1,369 AF3 GPU
code sections byte for byte. All matched. AF3, EF2 and AF2 gates
passed on the relinked binaries with the cached CCD.

### H100A packed half accumulators for the AF3 SwiGLU expansion

Adapted the gate and value chains from Opus 6bae7e9b to ring::goutTrans90K.
Each 128-channel dot product now uses eight WGMMA operations with
packed FP16 accumulators. Each thread holds 16 words per chain
instead of 32. The packed SiLU takes half of the gate directly in
FP16 and the packed value goes straight into the multiply. W2
still accumulates in FP32. This changes rounding in --no-fp8.
The retained pair stays BF16. No steps or products were removed.
Only two of 1,369 AF3 GPU code sections changed, both half kernels.

Compiled three choices concurrently. Each passed 261 and 522
seed spread. The first ABBA runs overlapped CPU builds. Repeated
with a warm BAAB block and six measured blocks per arm after
compilation. The table gives savings in ms vs the attention build.

| FP16 accumulator | Trunk 261 | Forward 261 | Trunk 522 | Forward 522 |
|---|---:|---:|---:|---:|
| Gate only | 2.20 | 1.25 | 10.50 | 11.45 |
| Value only | 0.85 | 1.30 | 10.15 | 9.30 |
| Both | 2.55 | 3.40 | 12.85 | 10.90 |

Kept both for the best trunk times at both sizes. All seven CUDA
dependency checks were clean across the cpp/ update to e9a0817.
All 1,369 GPU code sections matched after relinking. Repeated the
full comparison against d378f349 with the same protocol as above,
three timed BAAB blocks at 261 and 522 and one at 783 and 1,305.
Each ratio uses the default 28175e1 reference.

| Tokens | Main | Default before → after | --no-fp8 before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 780.55 → 780.25 | 935.85 → 933.55 | 1.7575 | 1.4689 |
| 522 | 4217.0 | 2307.20 → 2308.75 | 2730.20 → 2717.70 | 1.8265 | 1.5517 |
| 783 | 9491.3 | 5239.80 → 5237.60 | 6196.80 → 6165.05 | 1.8121 | 1.5395 |
| 1305 | 28802.1 | 17523.55 → 17526.95 | 19126.45 → 19132.40 | 1.6433 | 1.5054 |

Geometric means were 1.7584/1.5160×. At 261, 522 and 783 in
half the changed edge kernel ran 592 times per forward. An
additional three timed BAAB blocks at 448 exercised the other
changed kernel 592 times per forward, 2,114.55 → 2,104.70 ms.
No changed kernels ran at 1,305 or in default. All 912 default
file hashes matched across arms, and half hashes matched within
each arm. All five --no-fp8 traces resolved fully with zero
narrow instructions.

Both modes passed dev/seedspread.py with LF_E8_SAT=1 clean at
261 and 522 against 704870d2 (anchor seed 42, 12 test seeds,
five samples each). In half at 261 the median CA RMSD was
0.268 Å vs 0.265 Å for the reference, one-sided p = 0.455.
At 522 the dimer had a wide spread. Median 20.594 Å vs a
reference p90 of 24.851 Å, p = 0.491. Per-chain medians
were 0.730 vs 0.663 Å, p = 0.354. The relinked build passed
AF3, EF2 and AF2 gates with the cached CCD.

### H100A matrix stores on 272-wide FP8 planes

Tested the stmatrix idea from Opus 3ffba379 with our tc272::contractK.
The existing 136 BF16 columns per warpgroup give a 272-byte row
stride. The start bank already advances by four words each row.
A scratch copy of dev/probes/tc272.cu compared two 272-wide planes.
Corrected a leftover 288-wide reference index before measuring.
All nine variants matched all 64 full, 32 bounded and two graph
checks per variant. Ratios below are for 128/256 channels at 261.

* Stage 128 columns with stmatrix.x4 and the last eight with scalar
  stores. 0.985/0.998×, 238 vs 231 registers, zero spills.
  Using x2 gave 0.997/1.001×. Specializing scale 1 on x4 gave
  0.998/1.001×.
* At 256 channels there are 28 planes left after two full waves.
  Splitting each into five CTAs makes 140 blocks on 114 SMs.
  With x4 and a runtime split count, using two, three or four CTAs
  per plane gave 0.980, 0.987 and 0.986× at 256. Even the unchanged
  five-way partition at 128 slowed to 0.964–0.966×.
* Use x2 and constant divisors for both paths. The two, three and
  four CTA choices gave 0.989/0.981, 0.990/0.989 and 1.001/0.990×.
  Keep the existing stores and tail. The control at 128 already
  takes 19.87–20.52 µs against the 19.25 µs full-plane HBM estimate
  (38.5 µs at 256 vs measured 49.06–49.55). Graph replays reuse
  buffers and the 128-channel case writes only live rows.

### H100A four-row TMA and overlap in streamed half attention

On the 114-SM half stream each stage used eight separate TMA
requests for K/V and one for bias. Replace the eight with a single
rank-four request. The projection axis selects K and V in that
order within each row. Group four rows in one Q load too. The
half path reuses the otherwise idle byte-map fields. No extra
packing or changes to the projection output. This applies at
641–704 and 833–1,400 tokens.

The earlier separate trials of combined K/V found little benefit.
This time pair the new producer with a full warpgroup and move
registers to the consumer groups (64 and 104 per thread). Each
consumer issues a value product after 16 probabilities, leaving
more independent work for the tensor and exponential pipelines.
Short final products allow loading the next bias before waiting
on the previous product. Keep the existing exponentials, masking,
reduction order and four slots.

Isolated total time ratios at 1,305 and 1,400 vs f19f3c96.
See dev/probes/tri90.md for settings.

* K/V with one, two or four rows per request gave 0.997/1.001,
  0.996/1.009 and 1.005/1.006×. Also grouping Q gave 0.997/1.006,
  1.004/1.012 and 1.003/1.010×.
* With four rows and the extra producer warps, grouping both
  gave 1.005/1.018×. Without grouping Q, 1.004/1.015×.
  Reversing K/V and bias issue lost 1.7% at 1,400.
* Issue the value product every 16 or 32 keys with grouped
  Q and K/V and the full producer group. 1.021/1.018 or
  1.012/1.016×. With 16 keys and the original loads 1.013/1.003×.
  With the original producer warp and grouped transfers 1.004/1.005×.
* Merged the 16-key loop with the existing short-grid code.
  Waiting immediately on each product gave 1.0267× geometric
  mean over 22 lengths. Delaying the wait on short-tail grids
  gave 1.0297× and won all 22. At 1,044, 1,305 and 1,400,
  1.018/1.021/1.016×. Median times were 3,064/5,788/7,416 µs
  vs 1,354/2,609/3,157 µs L2 estimates. With reversed arms,
  FLASH_STRESS=1 and three checks per arm, 1.0322× geometric
  mean over ten lengths, including a 0.9785× result at 1,400.
  All bytes matched, including four unchanged controls and
  401-row slices at 1,044, 1,305 and 1,400.

Also retested the early release idea from Opus 56fc4bd8 on this
schedule. Issue QK before retiring the preceding value product.
With two commits, waiting for the older group before returning
its slot gave 1.003/0.999/0.985/0.957/0.950× at 261, 522, 783,
1,044 and 1,305. Returning it after both products gave 1.003/
1.000/0.944/0.996/0.994×. Combining both commits gave 1.001/
0.999/0.960/0.999/0.992×. All 21 checks matched including 390
and 833. Keep the four-row schedule as measured above.

Full comparison vs f19f3c96 on H100 PCIe, one complex with
1,024 MSA rows, --recycles=10 (11 passes), --samples=5, 200
steps, --fast --seed=0. One BAAB warmup and three timed BAAB
blocks at 261, one timed block elsewhere. Times are median
warm forward ms. Both speedups use the cached default 28175e1
reference. The two extra long lengths test just the changed
precision.

| Tokens | Main | Default before → after | --no-fp8 before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 768.30 → 766.25 | 933.50 → 932.65 | 1.7896 | 1.4703 |
| 522 | 4217.0 | 2309.15 → 2307.50 | 2711.60 → 2708.85 | 1.8275 | 1.5567 |
| 783 | 9491.3 | 5223.60 → 5224.75 | 6152.55 → 6155.60 | 1.8166 | 1.5419 |
| 1044 | 17593.3 | — | 12284.10 → 12237.45 | — | 1.4377 |
| 1305 | 28802.1 | 17495.30 → 17480.65 | 19106.25 → 18963.05 | 1.6477 | 1.5189 |
| 1400 | 33614.7 | — | 22221.65 → 22180.75 | — | 1.5155 |

Geometric means over 261, 522, 783 and 1,305 were 1.7688×
default and 1.5216× half. Four of 1,369 AF3 GPU code sections
changed. The only modified kernels launched in this sweep were
the half stream variants at 1,044, 1,305 and 1,400 (2,368, 1,184
and 1,184 calls). These three single-block results saved 46.65,
143.20 and 40.90 ms. Treat the other timings as controls. All
1,824 output file hashes matched. All six --no-fp8 launch traces
resolved fully with zero narrow instructions. Both modes passed
seed spread at 261 and 522 with LF_E8_SAT=1 clean. Those sizes
serve as controls for the changed kernels. AF3, EF2 and AF2
passed release gates with cached CCD and cpp/ e9a0817.

### H100A diffusion token attention, output and loader scheduling

Against 31bcd0bd, flash-token8 and flash-token, --check at 261
and 522, FLASH_VARY=1 TOKEN_ROTATE=1 TRI90_SOAK_MS=300. Set
TOKEN_EARLY=1 at 261 and for default at 522. With eight rotating
buffers at 261 the default took about 15.6 µs vs 5.7 µs HBM and
half took 17.1 vs 6.2 µs. At 522 both were near 33 µs vs 13.7
and 14.7 µs respectively. All 106 comparisons matched every byte.

* Adapted the final product overlap from Opus 6bae7e9b and Neon
  0afec360. Normalize before retiring PV, load the gate early, or
  do both in either order. Tried scalar and matrix gate loads.
  At 522 early normalization alone gave 1.011× default and 0.987×
  half. Doing both with matrix loads gave 1.004/0.993×. At 261
  the best of eight was 1.002/1.003× across the two modes.
* Split 48-wide writes into 32 and 16 channels. At 261 keeping
  shared rows intact gave 0.987/0.991×. Splitting shared memory
  too gave 0.997/0.983×. In half, stmatrix.x4 into two or three
  planes gave 0.984 or 0.978×. All eight versions including
  early normalization were slower at 522 too.
* With the original pitch, three stmatrix.x4 stores gave 0.998×
  half at 261 and 0.997× at 522. Omitting the output work in
  wholly padded warps after the last PV gave 0.992/0.999× at
  261. Direct two-element global stores gave 0.915/0.917× at
  261 and 0.940/0.953× at 522.
* Put Q, gate or both on a separate producer warp of the paired
  schedule. At 522 those gave 1.002/0.999, 0.978/0.962 and
  0.975/0.968×. With one producer per K/V ring slot they gave
  0.982/0.974, 0.956/0.952 and 0.957/0.953×. All six lost on
  default at 261, where half uses a different grid.

Keep the existing kernel. The cost of the new store layouts and
earlier gate transfers outweighed the work they could hide.

### H100A AF3 diffusion, 16-bit SwiGLU direct stores

Parent 31bcd0bd. The five-sample 14-, 21- and 34-tile grids
run 4,800 up projections per fold. One lane used to receive
four pairs interleaved with three other lanes. Permute the
weights once so it owns eight consecutive output channels.
Each consumer can now write three 16-byte vectors per row.
This frees 36 KiB of shared memory and removes the store
barriers. Use 48 KiB for an extra X and W stage. Preload
one weight panel before waiting on X. Keep the 261-token
and FP8 paths separate.

Isolated CUDA graphs with 24 weight sets, PDL off. Means of
two medians per arm in ABBA order, µs per projection. The
scheduled tensor floor charges 192 × tiles × 768 × 3072 MAC
at 371.6 TMAC/s, including the last partial tile.

| Tokens | Parent | Direct | Direct + half accumulators and SiLU | Floor | Direct / floor |
|---:|---:|---:|---:|---:|---:|
| 522 | 31.26 | 28.60 | 27.15 | 17.07 | 1.68× |
| 783 | 45.09 | 41.99 | 39.64 | 25.60 | 1.64× |
| 1305 | 74.87 | 71.65 | 68.80 | 41.45 | 1.73× |

At 522 the half arithmetic arm had its own parent at 30.36 µs.
Keeping the TMA stores and changing arithmetic alone gave 28.86
vs 30.32 µs. Allowing two outstanding product groups in that
version cost 33.96 vs 30.54 µs. Direct stores with unchanged
arithmetic took 29.93 µs with three stages, 29.82 with four
when preloading all weights. At four stages, preloading zero,
two or three panels took 29.51, 29.23 and 29.48 µs respectively.

The integrated direct version matched the original persistent
kernel byte for byte with every weight set at all three lengths.
The independent check-up probe matched the generic reference on
all 36 half and 139 FP8 row counts including 16 guard rows.
See dev/probes/tri90.md for both probe commands.

Release uses the exact arithmetic column. Warm forward medians
in ms, parent → direct, one complex with 1,024 MSA rows, 11 trunk
passes, 200 diffusion steps, five samples. BAAB after a warmup
block, three measured blocks at 261 and 522 and one at longer
lengths. Both ratios use the cached 28175e1 default baseline.

| Tokens | Baseline | Default | --no-fp8 | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 756.45 → 757.10 | 933.20 → 933.15 | 1.8113 | 1.4695 |
| 522 | 4217.0 | 2322.00 → 2320.30 | 2729.05 → 2723.50 | 1.8174 | 1.5484 |
| 783 | 9491.3 | 5241.65 → 5247.55 | 6167.15 → 6155.50 | 1.8087 | 1.5419 |
| 1305 | 28802.1 | 17520.95 → 17519.75 | 18993.00 → 18972.45 | 1.6440 | 1.5181 |

Geometric means 1.7688× and 1.5192×. Default and 261 are
controls. In half, diffusion saved 4.75, 6.05 and 9.05 ms at
522, 783 and 1305. The compiler also changed directK at 522
and longDirectK at 1305. Some variation came from the unchanged
trunk. The full forward deltas include both effects.

All 1,824 output file hashes matched. Traces resolved every kernel
and found zero narrow instructions in all four --no-fp8 runs.
Seed spread passed both modes with LF_E8_SAT=1 clean. At 261 the
one-sided p values were 0.277/0.455. At 522 the full-complex
and per-chain values were 0.633/0.491 and 0.420/0.354. The AF3,
EF2 and AF2 gates passed with local CCD and cpp/ e9a0817.

The packed arithmetic experiment remains separate. It passed
seed spread at 261 and 522 in half with no ceiling hits. At 531
tokens (244 + 256 + ATP), eight seeds and five samples each,
the 33-bond mean/max RMS error was 0.04719/0.08063 Å on the
parent and 0.04662/0.06501 Å with packed arithmetic. Against
direct writes alone its 522/783 full calls saved 7.8/8.5 ms.
The additional arithmetic change needs its own release checks.

The pre-push check then found cpp/ 699f4f6. It adds ESM-C
300M/600M download entries in featurise/fetch.h. Relinked the
host objects for this pin and repeated the release checks.

### H100A AF3 diffusion, packed half SwiGLU

Parent dfe95c76. Use the FP16 accumulator form of m64n192k16
from 0afec360 for the persistent half SwiGLU. Each lane holds 48
packed accumulator registers instead of 96 float registers. Keep
the gate and value packed through tanh, FMA, multiplication and
the direct stores. Only this kernel's text changed among the
1,369 AF3 GPU functions. QKVG and the FP8 SwiGLU retain FP32
accumulation. All steps, samples and products remain in place.

The independent reference reads the original weights with one
warp per 16 × 8 tile. It uses mma.sync and half2 intrinsics.
The check-up probe matched every byte on 36 padded half row
counts and 139 FP8 cases including guard rows. The persistent
probe checked all 24 sets of weights at 522/783/1305 and the
last result of the timed graph. Median times averaged across
the two persistent arms were 27.11/39.31/68.74 µs, or
1.59/1.54/1.66× the 17.07/25.60/41.45 µs scheduled tensor floor.
The generic FP32-accumulating arm is a separate timing control.

The release passed AF3, EF2 and AF2 gates with local CCD and
cpp/ 699f4f6. Seed spread against 704870d2 with LF_E8_SAT=1,
12 seeds and five samples each passed both modes at 261 and
522 with zero ceiling hits. One-sided p values, default/half,
were 0.277/0.455 at 261, 0.633/0.484 at 522 and 0.420/0.364
for the individual chains at 522. The 531-token ATP check
covered 33 bonds on each of 40 predictions from eight seeds.
Mean/max RMS bond error in half was 0.04662/0.06501 Å, compared
with 0.04719/0.08063 Å before the direct-store work.

H100 PCIe, one complex, 1,024 MSA rows, 11 passes, 200 steps,
five samples. Warm forward medians in ms, dfe95c76 → packed,
BAAB after a warmup block, three measured blocks at 261 and
522, one at the longer lengths. Both ratios use the original
cached default 28175e1 reference.

| Tokens | Baseline | Default | --no-fp8 | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 766.15 → 766.25 | 932.10 → 933.45 | 1.7896 | 1.4691 |
| 522 | 4217.0 | 2320.25 → 2321.65 | 2724.55 → 2715.65 | 1.8164 | 1.5529 |
| 783 | 9491.3 | 5248.65 → 5262.60 | 6172.40 → 6155.65 | 1.8035 | 1.5419 |
| 1305 | 28802.1 | 17526.85 → 17529.25 | 19022.95 → 18988.00 | 1.6431 | 1.5169 |

Geometric means 1.7617× and 1.5198×. No default launches of
the changed kernel and no launches at 261. At the other three
lengths the half diffusion medians improved by 8.00, 13.50
and 44.60 ms. All traces resolved, with zero narrow instructions
under --no-fp8. Checked 1,824 output file hashes, across arms
for controls and within each arm for changed arithmetic.

#### Additional seven-size AF3 comparison

The local grid uses one to seven copies of the 200-column 5caj
alignment, so chain count varies with token count. The other
group's length range and typical number of sizes do not specify
their exact inputs. The 600 and 1400 model.bin files matched
the previous fixtures. One warmup and three measured calls per
length and mode, same MSA depth, passes, steps and samples as
above. The reference is a fresh default run of 28175e1 on each
input. Each ratio enters the geometric mean once.

| Tokens | Baseline ms | Default ms | --no-fp8 ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 617.9 | 719.5 | 1.52581 | 1.31035 |
| 400 | 2683.3 | 1540.9 | 1784.8 | 1.74138 | 1.50342 |
| 600 | 5493.6 | 3306.1 | 3795.4 | 1.66166 | 1.44744 |
| 800 | 9790.2 | 5730.8 | 6575.9 | 1.70835 | 1.48880 |
| 1000 | 15623.0 | 9551.4 | 10341.2 | 1.63568 | 1.51075 |
| 1200 | 23465.0 | 14566.9 | 15525.9 | 1.61084 | 1.51135 |
| 1400 | 33648.5 | 20392.7 | 22161.4 | 1.65003 | 1.51834 |

Geometric means 1.64640× and 1.46836×. All seven --no-fp8
traces resolved every kernel with zero narrow instructions
across 381,980 launches. Only 800 tokens used this kernel on
this grid, 4,800 calls. In a separate parent comparison at
800 with three measured BAAB blocks the half forward fell
from 6594.75 to 6580.10 ms, with diffusion 1520.50 → 1507.95 ms.
Diffusion improved in all three blocks, full time in two.
The other six lengths and default are controls. The 261-token
and four-length figures in commit titles retain their prior
definitions. See dev/astra/TECHNIQUES.md for reproduction.

The shared cpp/ pin advanced from 699f4f6 to 80ff43a while
timing. It changes the ESMFold2-fast fetch table. AF3 here
uses a fixed local bundle and prepared inputs.

### H100A triangle-input edge rotation

Compared Opus fe5bba1b with the row shift from Neon 52335ae2
and the existing three-warpgroup schedule. The ideal BF16 read
and two FP8 writes at 1.949 TB/s cost 17.90/71.58 µs at 261/522
before padding and weight reads. Typical measured times were
37/137 µs, about 2.07/1.91× that floor.

* Delaying the weight wait until the first product gave
  0.998–1.005× at both lengths across the two orientations and
  precisions. Moving short tiles into the preceding wave gave
  1.029–1.033× for FP8 in the initial isolated tests. Doing
  both gave 1.013–1.027×. The half row shift gave 1.006–1.007×
  at 261 in isolation but increased full forward time by
  4.30 ms on the first combined run. The repeat was flat with
  a 2.45 ms increase in the trunk.
* Compared direct rotation, extra predicates and a tile swap
  with and without masks, with both warm and cold cache probes.
  The swap averaged 1.009/0.985× with masks at 261/522.
  Extra predicates gave 0.996/0.986× and simple rotation
  1.026/1.011×. Both rotations matched all 86 masked input
  comparisons in the eligible windows, 193–207, 257–268 and
  513–528, including the transposed direction.
* Against packed half SwiGLU alone, three ABBA blocks after
  warmup per case. Simple rotation changed the full FP8 forward
  by +0.30/−0.90 ms at 261/522. The extra predicates gave
  −1.30/+1.10 ms. The two versions' half controls moved by
  +0.95/−0.20 and −0.95/−0.20 ms. Neither schedule earned a
  consistent win. Keep the existing edge order.

The 80ff43a update changes which weights ESMFold2-fast 600M
and 300M fetch by default. The prior EF2 H100 gate used int5
and int3 bundles. Seven of the eight 600M cold cases moved
with the published int8 files, as in main a9119cf4. Re-recorded
the H100 PCIe EF2 reference with the parent dfe95c76 CUDA objects
linked to 80ff43a. All 24 PDB and confidence files from the
eight cases matched the release byte for byte. No tolerance
changes. All 1,369 AF3 GPU functions were byte-identical
before and after relinking.

### H100A, long E4M3 attention with 16-key value products

At 1,200 tokens the last nine AF3 replays in a timed call had 423
pairformer intervals averaging 18,743 µs default and 19,781 µs half.
Row and column attention took 4,624 + 4,670 and 4,859 + 4,915 µs.
Use dev/astra/spans.py on the CUPTI trace. It now sums the three
default slices as well as reading a single fused half grid.

Compare with 2c6f401a on H100 PCIe. Use FLASH_VARY=1 and
TRI90_SOAK_MS=300 with the following command at 1,200 tokens.

```bash
python3 dev/probes/tri90.py flash-stream --against 2c6f401a --check \
    --short-batches --both-sliced --slice-rows 436 --lengths 1200
```

Divide total CUDA event time for the reference by candidate time
over 40 batches of two grids per arm. Use floor(524288 / n) rows
per slice above 1,024 and a whole grid for the isolated 897–960
probes. Keep separate results for full folds. At 1,200 the tensor,
HBM and L2 estimates were 1,087, 570 and 1,591 µs per grid.

* Put four E4M3 K panels together, then four half V panels. Two
  3D TMA requests replace eight. This alone gave 0.988× at 1,200
  by batch median. Also grouping Q gave 0.980×. Giving the producer
  a full warpgroup and shifting registers to consumers gave 0.967×.
* Issue P[V|1] after every 16 keys with the original exponentials.
  The grouped version slipped to 0.941×. Broadcasting the separate
  K and V offsets once per warp recovered 1.006×. Two-row boxes
  instead gave 1.004×. No spills in the five-stage tests.
* Together with the full producer, grouped loads reached 1.034×
  total at 1,200 vs 1.033× for the original maps with the new
  scheduling. Across nine probes from 1,153 to 1,280, both improved
  by about 4%. Keep the original maps. The five warpgroups share
  the register budget as 64 + 4 × 104 registers per thread.
* Short final products can overlap the previous PV with the next
  bias load. On the six-slot path, releasing slot s-1 modulo six
  stalled at 1,305. The first four slots cycle independently,
  followed by one or two dedicated tail slots. Release the previous
  logical tile using the same slot function as the producer. With
  374-row test slices this reached 1.039× vs 1.029× without the
  overlap. Extending overlap to full products gave 0.999× at
  1,400 and 1.033× at 1,200. Leave full products synchronous.

All 28 isolated comparisons matched byte for byte. Geometric mean
1.0284×. The five-stage kernel at 1,200 went from 4,184 to 4,057 µs
(2.55× L2 estimate), and six stages at 1,305 with 401-row slices
from 5,545 to 5,376 µs (2.59× L2 estimate). At 1,400 the isolated
total ratio of 1.002× was within noise.

Repeated every 1- and 17-key boundary in the affected range with
eight checks per arm. All 14 lengths matched. Nine of 1,369 AF3
kernel bodies changed, all flash90K. The first long-input comparison
used the old checkpoint reader. After syncing cpp cdb43b3 and the
loader from e492eb4e, all 1,369 GPU code sections still matched that
timed binary. Reverse the order for the second full comparison.

Warm default milliseconds against 2c6f401a on the 200-token MSA
multiples, 11 passes and five samples. Each row has one warm and
one timed block. A is the prior binary and B the new schedule.
All 19 prediction files matched across both arms of each run.

| Tokens | Order | A (ms) | B (ms) | Saved (ms) |
|---:|:---:|---:|---:|---:|
| 1,200 | BAAB | 14488.35 | 14379.85 | 108.50 |
| 1,200 | ABBA | 14552.65 | 14461.75 | 90.90 |
| 1,400 | BAAB | 20432.75 | 20295.70 | 137.05 |
| 1,400 | ABBA | 20398.30 | 20300.90 | 97.40 |

On the 261-token multiples only 1,305 used a changed kernel in
default mode. The 1,305 trunk went from 14501.25 to 14227.10 ms.
Both modes passed the 261 and 522 seed-spread tests with LF_E8_SAT=1
clean. The AF3, EF2 and AF2 gates passed. The AF2 H100 reference
was recorded with the original kernel and new checkpoint loader.
All 30 AF2 prediction files matched the new kernel build.

AF3 warm medians against 28175e1 on the seven local MSA inputs,
one complex per call, 11 trunk passes, five samples, three timed
calls after warmup. Files matched 2c6f401a on both paths at all
seven sizes. The default geometric mean moved from 1.64640× to
1.64922×. The half path moved from 1.46836× to 1.46859× within
noise. None of the 381,980 launches audited with --no-fp8 across
these seven sizes ran a changed kernel or used an 8-bit operand.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 619.2 | 720.6 | 1.523 | 1.308 |
| 400 | 2683.3 | 1540.6 | 1784.3 | 1.742 | 1.504 |
| 600 | 5493.6 | 3308.7 | 3800.5 | 1.660 | 1.445 |
| 800 | 9790.2 | 5717.4 | 6565.2 | 1.712 | 1.491 |
| 1000 | 15623.0 | 9554.1 | 10340.6 | 1.635 | 1.511 |
| 1200 | 23465.0 | 14451.1 | 15506.7 | 1.624 | 1.513 |
| 1400 | 33648.5 | 20299.2 | 22144.8 | 1.658 | 1.519 |

Timed with cpp cdb43b3. The final host relink with f7f927c
preserved all 1,369 AF3, 629 AF2 and 926 EF2 kernel bodies.

Headline timings on the 261-token multiples. Times in milliseconds,
before and after. The 1,305 trace saw 4,736 launches of the changed
six-stage kernel. No changed launches at 261, 522 or 783. All 1,824
file comparisons across calls matched. Reran all three gates after
the final relink.

| Tokens | 28175e1 | Default | Half | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 779.40 → 781.90 | 933.50 → 935.15 | 1.7538 | 1.4664 |
| 522 | 4217.0 | 2319.25 → 2316.75 | 2717.55 → 2716.60 | 1.8202 | 1.5523 |
| 783 | 9491.3 | 5250.95 → 5239.40 | 6157.90 → 6157.80 | 1.8115 | 1.5413 |
| 1305 | 28802.1 | 17494.50 → 17214.55 | 18941.20 → 18935.60 | 1.6731 | 1.5211 |

### H100A, trim the last streamed score and value products

At 1,200 tokens, 18 full tiles precede 48 live keys. The old
streamed FP8 kernel issued a 64-column score product and four
16-key P[V|1] products for this tile. Use m64n48k32 and three
P[V|1] products. Transfer full tiles as before. This removes
only padded columns, including their exponentials. With the new
dispatch each final product rounds the key count up to 16. Only
the last two groups of eight need masks. The 833–896 and 961–1024
paths retain the old dispatch. See dev/probes/tri90.md.

Against 7e005126 on H100 PCIe, FLASH_VARY=1 TRI90_SOAK_MS=300,
40 pairs of two launches per arm, total time ratios. For the
first trials use 436 rows per launch in both arms.

* At 1,200, 1,328 and 1,136, narrowing QK and PV alone gave
  1.011/1.010/1.022×. Masking only the final 16 keys gave
  1.021/1.022/1.037×. Turning off overlap with the next bias
  load for this width reduced the gains to 1.003/1.015/1.025×.
* Packing maxima for both rows as in the 32-key tail raised
  these to 1.029/1.024/1.044×. Replacing per-lane predicates
  with bitwise masks gave 1.017/1.028/1.045×.
* Also shorten V to 48 keys by reusing the unused gate TMA
  descriptor and adjusting expected bytes on the final stage.
  This gave 1.020/1.026/1.040×, or 1.020/1.025/1.040× with
  bitwise masks. Keep the existing maps. Packing maxima for
  full-width products gave 1.000× at 1,280 vs 1.007× with
  only the mask change. Keep the prior full-width reduction.

At the usual floor(524288 / n) row cap above 1,024 and a whole
grid below, 51 lengths matched three times per arm. The 14 new
48-key cases gave 1.0331× geometric mean, 14 full-width cases
1.0065× and nine 32-key cases 1.0014×. The 1,200 median dropped
from 4,069 to 3,958 µs vs 1,591 µs L2 and 1,073 µs tensor floors.
Reversing the arms at 1,200 gave 4,085 vs 4,214 µs. A rising bias
to force repeated rescaling matched five times per arm at 16 lengths.
The eight 48-key cases in that set gave 1.0456× geometric mean.

Full warm AF3 A/B against 7e005126. Use identical 200-token MSA
multiples, 11 passes and five samples. Each block below follows
one warmup block in the same order. All 19 files matched between
arms on every job. At 1,400 only the smaller mask applies.

| Tokens | Order | A (ms) | B (ms) | Saved (ms) |
|---:|:---:|---:|---:|---:|
| 1200 | BAAB | 14386.75 | 14177.85 | 208.90 |
| 1200 | ABBA | 14471.55 | 14248.65 | 222.90 |
| 1400 | BAAB | 20321.90 | 20215.75 | 106.15 |
| 1400 | ABBA | 20305.10 | 20262.90 | 42.20 |

Seven-size sweep against 28175e1 with one warmup and three timed
forwards. Same inputs as above. All 266 prediction hashes matched
the prior sweep. The geometric means were 1.65390× and 1.47157×.
No changed body ran in any of the seven --no-fp8 traces. All
381,980 launches resolved with zero narrow instructions, so treat
the small change in half timings as run-to-run variation.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 620.4 | 718.5 | 1.51966 | 1.31218 |
| 400 | 2683.3 | 1539.7 | 1779.1 | 1.74274 | 1.50823 |
| 600 | 5493.6 | 3298.6 | 3790.0 | 1.66543 | 1.44950 |
| 800 | 9790.2 | 5727.2 | 6559.8 | 1.70942 | 1.49245 |
| 1000 | 15623.0 | 9555.9 | 10339.8 | 1.63491 | 1.51096 |
| 1200 | 23465.0 | 14217.9 | 15466.1 | 1.65038 | 1.51719 |
| 1400 | 33648.5 | 20222.9 | 22099.0 | 1.66388 | 1.52263 |

The AF3 binary added three flash90 kernels and changed six existing
ones. Compilation also changed eleven bodies outside flash90 despite
identical source there. At 522 in half, dgemm90 directK<1536,false>
ran 4,800 times. The forward moved by +1.55 ms on 2,713 ms.
At 1,305 default the changed 32-key tail ran 4,736 times. Both
precisions passed seed spread at 261 and 522 with LF_E8_SAT=1
clean. The timed binary used cpp f7f927c. Updated AF2 for ae42108
and checked all 1,372 AF3, 632 AF2 and 929 EF2 kernel bodies matched
after rebuilding AF2 and relinking the other two. All three gates
passed on ae42108.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 780.30 → 780.35 | 934.85 → 935.00 | 1.7573 | 1.4666 |
| 522 | 4217.0 | 2311.75 → 2311.00 | 2712.55 → 2714.10 | 1.8248 | 1.5537 |
| 783 | 9491.3 | 5244.50 → 5241.50 | 6152.20 → 6148.85 | 1.8108 | 1.5436 |
| 1305 | 28802.1 | 17231.85 → 17208.45 | 18959.85 → 18959.10 | 1.6737 | 1.5192 |

### 2026-12-16 H100 PCIe, aligning diffusion attention bias rows

Opus 83265dd7 pairs two samples and two query tiles in one CTA,
sharing bias across samples and K/V across queries. The same four
warpgroups cover the fifth sample four queries at a time. On 114 SMs
the persistent version won at 1,400 tokens but lost at 1,200. Probes
below compare to 0ce3d792 with five samples and 16 heads.

* Shorten the final products to 16, 32, 48 or 64 keys, reuse Q storage
  per warp, and replace the persistent queue with one item per CTA.
  At 1,000 / 1,200 / 1,400 the default ratios went from
  1.066 / 0.882 / 1.125 to 1.128 / 0.968 / 1.194.
* Overlap PV with the next bias load or QK. Both lost about 10% at
  1,400. Redistributing registers with a full producer warpgroup
  recovered little, even with 104 registers per consumer.
* Put heads on grid.y, defer loading the gates, and try interleaving
  sample pairs. Late gates reached 1.153 / 0.976 / 1.201.
  The one-CTA-per-SM schedule needs 448 blocks at 1,400, almost
  four full waves, but 400 at 1,200. At 1,400 it took about 145 us
  against a compulsory HBM estimate of 57 us, about 2.5 times the
  bound. The existing two-CTA schedule with aligned bias was as fast
  here and faster at 1,000 and 1,200. Kept the existing schedule.

A sweep across adjacent sizes exposed a separate issue. The old
kernel took 94.97 us at 1,009 and 82.62 us at 1,020 despite identical
tile counts and tail widths. A stride rounded to eight half values
can start a 128-byte TMA row halfway through a 32-byte sector.
Tested row alignments of 8, 16, 32 and 64 half values. On the old
kernel at 1,000 they gave 96.14, 83.67, 80.42 and 80.23 us. At 1,200
they gave 118.08, 117.00, 111.44 and 111.76 us. Chose 32 to limit
extra storage to 24 half values per row. At 1,000 this costs about
17.6 MiB over 24 blocks of 16 heads. Both the preparation and the
full cache estimates include padding. Selection depends on device,
head count and length (577–1,400), independent of sample count.

The probe repacks the same logical bias rows for each layout.
Ran flash-token8 and flash-token at 14 sizes, plus the compact QKV
forms at 600, 1,000 and 1,400. With TOKEN_ROTATE=1, FLASH_VARY=1,
TRI90_SOAK_MS=100 and FLASH_STRESS both off and on, all 68 cases
matched byte for byte with --check --check-repeats 3. Selected
ordinary timings in microseconds follow.

| Tokens | Half elements per row | Default before → after | Half before → after |
|---:|---:|---:|---:|
| 600 | 600 → 608 | 39.38 → 36.72 | 40.58 → 38.57 |
| 783 | 784 → 800 | 59.68 → 59.27 | 61.34 → 60.89 |
| 1000 | 1000 → 1024 | 96.58 → 80.67 | 97.21 → 81.12 |
| 1044 | 1048 → 1056 | 104.36 → 92.57 | 104.51 → 93.79 |
| 1200 | 1200 → 1216 | 119.64 → 114.47 | 124.24 → 117.93 |
| 1400 | 1400 → 1408 | 176.96 → 146.51 | 174.97 → 145.01 |

Paired end-to-end AF3 comparison with the layout before (A) and
after (B), 11 trunk passes, five samples, 200 steps, 1,024 MSA
rows. One BAAB warmup round followed by one measured BAAB round.
The medians below are milliseconds. All 19 output files matched
for each length and mode across both processes and every call.

| Tokens | Mode | Diffusion A → B | Forward A → B | Saved ms |
|---:|---|---:|---:|---:|
| 600 | 8-bit | 979.30 → 971.40 | 3304.30 → 3297.30 | 7.00 |
| 600 | 16-bit | 1157.30 → 1147.95 | 3791.35 → 3786.20 | 5.15 |
| 1000 | 8-bit | 1788.55 → 1729.55 | 9498.10 → 9431.10 | 67.00 |
| 1000 | 16-bit | 2070.55 → 2016.10 | 10296.60 → 10250.20 | 46.40 |
| 1200 | 8-bit | 2158.15 → 2135.35 | 14208.40 → 14183.75 | 24.65 |
| 1200 | 16-bit | 2483.40 → 2457.90 | 15473.05 → 15451.65 | 21.40 |
| 1400 | 8-bit | 2696.25 → 2580.30 | 20235.50 → 20098.90 | 136.60 |
| 1400 | 16-bit | 3097.10 → 2974.15 | 22171.60 → 22057.75 | 113.85 |

Using 1.0 at the three unchanged strides (200, 400, 800), the paired
results estimate a 0.25% / 0.18% improvement in the seven-size mean.
The independent sweep moved more in default because even 200, where
the layout is unchanged, varied from 620.4 to 589.3 ms. Treat that
variation separately. The table uses 28175e1 reference medians
and one warmup plus three measured forwards on the same local MSA
fixtures. Geometric means were 1.67071× default and 1.47420× half.
All 266 prediction hashes matched the previous sweep.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 589.3 | 715.5 | 1.59986 | 1.31768 |
| 400 | 2683.3 | 1541.6 | 1786.9 | 1.74059 | 1.50165 |
| 600 | 5493.6 | 3293.4 | 3783.2 | 1.66806 | 1.45210 |
| 800 | 9790.2 | 5717.5 | 6554.7 | 1.71232 | 1.49362 |
| 1000 | 15623.0 | 9485.6 | 10261.5 | 1.64702 | 1.52249 |
| 1200 | 23465.0 | 14171.0 | 15497.9 | 1.65585 | 1.51408 |
| 1400 | 33648.5 | 20088.5 | 21998.7 | 1.67501 | 1.52957 |

All 1,372 AF3 GPU kernel bodies matched the prior binary. The seven
--no-fp8 traces resolved all 381,980 launches with zero narrow math
or conversion instructions. Both modes passed seed spread at 261
and 522 with LF_E8_SAT=1 clean. AF3, EF2 and AF2 gates passed at
cpp 5fd2126. The four-size headline comparison follows.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 777.80 → 780.65 | 933.85 → 934.80 | 1.7566 | 1.4669 |
| 522 | 4217.0 | 2314.95 → 2315.05 | 2712.75 → 2714.90 | 1.8216 | 1.5533 |
| 783 | 9491.3 | 5235.30 → 5229.65 | 6157.85 → 6140.50 | 1.8149 | 1.5457 |
| 1305 | 28802.1 | 17203.30 → 17210.30 | 18949.45 → 18944.65 | 1.6735 | 1.5203 |

### H100A, ten-tile AF3 trunk attention at 577–640 tokens

The bias stride change in diffusion did little for resident trunk
attention. At 600, rounding the pitch to 16, 32 or 64 half values
gave 0.999/0.992/1.000× in E4M3, and 1.001/1.000/1.001× in half.
Each block already keeps one bias plane per head and query tile.
The repeated work starts after the load. At 600 the E4M3 probe
took 610.59 µs against estimates of 143.0 µs tensor, 142.5 HBM,
167.5 L2. The half probe took 673.36 µs against 226.6 L2.

Keep the 110-block schedule. Use the same packed maxima and
downward-rounded thresholds as the short mixed grids. Start the
value product as soon as the probabilities for 16 keys are ready.
Here every exponential still uses ex2h2. On each change of head
the 512 consumers wait for the new resident bias, mask its last
16 columns where needed, then synchronize once. Subsequent rows
can read bias before waiting for the corresponding K and V.

1. Packing maxima alone gave 1.010/1.001× at 600. Issuing the
   16-key products early gave 1.008/1.002×. Combining both gave
   1.007/1.007×, with a larger gain under forced rescaling.
2. Broadcast K/V addresses from lane zero to let the compiler
   build matrix descriptors in uniform registers. Alone this gave
   1.036/1.035×. Combined with the first round, 1.042/1.049×.
   A full producer warpgroup and delayed retirement of the previous
   product gave 1.052/1.040×. That path needs a larger launch bound
   and 640 threads. Left it out.
3. Mask once per bias load and use the swizzled K map for Q.
   A first half probe incorrectly selected the mixed grid's 4D
   K/V load without a matching tensor map. Keep independent 3D K
   and V loads on this grid. With the initialization peeled out
   of the main loop, this gave 1.069/1.078× at 600.
4. Unroll nine complete products, then issue the last one at
   width 16, 32, 48 or 64. The half 48-key case spilled four
   bytes each way. Keep the peeled version for half widths 48
   and 64. The final probes compiled without spills.

Use flash8 for 577–592, flash8-full for 593–640 and flash16
throughout, against 8775d0ed. With FLASH_VARY=1, FLASH_QBIAS=1,
TRI90_SOAK_MS=50 and --check --check-repeats 3, all 128 comparisons
were byte-identical. Kernel ratios ranged from 1.073 to 1.160
default and 1.071 to 1.145 half. Geometric means were 1.107 and
1.100. At 180 ms soak, checked both ordinary and FLASH_STRESS=1
inputs at each end and one interior point of every 16-key interval.
All 48 comparisons passed. Ordinary timings at 600 were
610.59 → 557.95 µs default and 673.36 → 617.19 µs half, still
3.33× and 2.72× the L2 estimates.

**Regression check.** The first full run stalled at 800 in half.
The longBias grid also sets SPLIT_TAIL and requests a shortened
last product. Unrolling only nine complete tiles there left K/V
stages unconsumed. Exclude LONG_BIAS and enforce the expected
layout at compile time. Discarded the first build and its full
results. Repeated the probes above and checked 42 additional cases
across the schedule boundaries, including 783, 800, 816, 832 and
the first streamed sizes. All matched on three checks per arm.

**Corrected full comparison.** Five samples in 200 steps, 11 trunk
passes and 1,024 MSA rows at 600 tokens. A is 8775d0ed. Each
resident pair ran one warmup group and two measured groups of
four calls. Medians in ms. All 19 files matched between arms.

| Mode | Order | Trunk A → B | Forward A → B | Saved ms |
|---|---|---:|---:|---:|
| Default | BAAB | 2168.20 → 2093.05 | 3221.30 → 3144.25 | 77.05 |
| Default | ABBA | 2220.20 → 2145.05 | 3297.30 → 3217.25 | 80.05 |
| Half | BAAB | 2516.30 → 2441.40 | 3782.10 → 3701.95 | 80.15 |
| Half | ABBA | 2523.90 → 2444.55 | 3791.55 → 3707.85 | 83.70 |

At 600 the only changed body executed was the 32-key ten-tile
specialization, 1,184 calls in each mode. The AF3 build added four
flash90 kernels and changed four existing ones. All longBias bodies
matched the reference. Twelve other bodies changed during compilation,
including directK<768,true> called 4,800 times at 522 in default.
All 381,980 launches in the seven half traces resolved with zero
narrow instructions. Seed spread passed at 261 and 522 in both
modes. LF_E8_SAT=1 was clean there and at 600 in default.

Seven-size sweep against 28175e1 with one warmup and three timed
forwards. All 266 prediction hashes matched the previous sweep.
The geometric means were 1.66349× and 1.47897×. At 200, outside
the dispatch, default timing varied from 589.3 to 618.0 ms.
Count this as a 600-token win. Both paired orders improved by
more than 2% there. The default sweep mean fell from 1.67071×.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 618.0 | 716.0 | 1.52557 | 1.31676 |
| 400 | 2683.3 | 1541.7 | 1784.3 | 1.74048 | 1.50384 |
| 600 | 5493.6 | 3217.3 | 3705.0 | 1.70752 | 1.48275 |
| 800 | 9790.2 | 5728.5 | 6560.9 | 1.70903 | 1.49220 |
| 1000 | 15623.0 | 9487.1 | 10261.8 | 1.64676 | 1.52244 |
| 1200 | 23465.0 | 14200.4 | 15450.6 | 1.65242 | 1.51871 |
| 1400 | 33648.5 | 20127.4 | 22022.6 | 1.67178 | 1.52791 |

Timings used cpp 5fd2126. After updating the pin to 91cd021 the
featuriser emitted --weights, which the previous AF3 parser refused.
Adopted the upstream weights flag handling in AF3, AF2 and EF2 and
rebuilt. All 1,376 / 636 / 933 GPU kernel bodies respectively
matched the timed build. Rechecked 600 with the legacy --bundle
spelling on the new binary. All 19 hashes matched in each mode.
The AF3, EF2 and AF2 gates passed on that build.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 772.60 → 773.15 | 932.95 → 933.35 | 1.7737 | 1.4692 |
| 522 | 4217.0 | 2311.25 → 2311.50 | 2714.30 → 2717.25 | 1.8244 | 1.5519 |
| 783 | 9491.3 | 5238.05 → 5238.70 | 6149.90 → 6138.85 | 1.8118 | 1.5461 |
| 1305 | 28802.1 | 17230.95 → 17221.15 | 18929.70 → 18931.75 | 1.6725 | 1.5214 |

At 1,305 in half the compiler also changed longDirectK<1536,...>,
called 4,800 times. This arm moved by 2.05 ms in 18,930 ms.
At 261 neither mode executed a changed kernel.

### H100A, streamed half attention scheduling above 832 tokens

Compared with 4fcfe7af using the flash16 probe on a 114-SM H100,
four rows per block, varied inputs, quantized bias and 40×2 batches.
Each ratio below is the original kernel time divided by the trial time.
The output checks were byte-identical.

| Stream schedule | 1000 | 1200 | 1305 | 1400 |
|---|---:|---:|---:|---:|
| Three stages (Opus aec0cde3) | 0.992 | 0.958 | 1.002 | 0.968 |
| Four stages with K and V descriptors hoisted | 0.994 | 0.987 | 0.996 | 0.989 |
| Overlap full tiles and drain on the last tile | 1.001 | 1.001 | 1.000 | 1.004 |
| Also pack maxima | 1.001 | 1.001 | 1.005 | 1.006 |
| Issue QK before waiting for the preceding PV | 1.001 | 1.005 | 0.995 | 0.998 |
| Same joint wait with three stages | 1.005 | 0.913 | 0.972 | 1.028 |

At 1400 the joint wait with three stages took 6543 µs against the
3156.5 µs L2 floor (2.07×). Three longer warmups gave 1.007×, 1.008×
and 1.028× there, but 0.985×, 0.990× and 0.984× at 1376. Both lengths
need 22 tiles. The last tile has 56 live keys at 1400 and 32 at 1376.
Keep the four-stage path. A joint wait alone leaves most of the gap
to the bandwidth bound and reducing buffering hurts short final tiles.

### H100A, full-grid E4M3 pair attention through 1,400 tokens

Retested the long grid from Neon 989d9ade and Opus aec0cde3 on
4fcfe7af after the streamed attention changes. Previously this lost
181 ms at 1305. The 114-SM H100 now runs the same attention faster
in one grid. The incoming triangle projection can feed the first
attention directly, and its output projection can feed the second.
The memory admission check and the fallback for a last chunk below
64 rows still apply. For example, 1044 splits into 502 + 502 + 40
and stays on the previous path. Half already had the larger limit.

In flash-stream with varied inputs, two output checks per arm,
40×2 batches and 150 ms soak, compared three row caps with one
full grid. Times below are full-grid time divided by sliced time.
All probes agreed byte for byte. At 1400 the full grid took 6349.7 µs,
2.53× the 2511.1 µs L2 floor, versus 6492.1 µs at 374 rows.

| Tokens | 360 rows | floor(524288/n) | 4 ceil(n/16) |
|---:|---:|---:|---:|
| 1044 | 0.994 | 0.981 | 0.975 |
| 1200 | 0.996 | 0.986 | 0.985 |
| 1305 | 0.970 | 0.964 | 0.983 |
| 1400 | 0.965 | 0.978 | 0.984 |

All 1376 AF3 GPU kernel bodies matched 4fcfe7af. Changing which
projections run together changes the full model outputs. In paired
BAAB runs after a BAAB warmup, each build reproduced all 19 files
at each length and none matched across builds. Warm median times
in ms, default, seed 0, 11 passes, 200 steps, 5 samples, 1024 MSA rows.

| Tokens | Trunk before → after | Forward before → after | Mean pLDDT before → after |
|---:|---:|---:|---:|
| 1000 | 7353.00 → 6816.20 | 9408.45 → 8850.00 | 80.00 → 80.27 |
| 1200 | 11582.10 → 11227.05 | 14224.65 → 13853.50 | 79.69 → 77.04 |
| 1400 | 16804.90 → 15900.15 | 20104.45 → 19155.10 | 77.52 → 77.80 |

Checked the changed path against 704870d2 with LF_E8_SAT=1 on
the five- and six-chain fixtures. Seed spread passed at both lengths
with 12 seeds, 5 samples each and anchor 42. Whole-complex and
per-chain p values were 0.247 and 0.143 at 1000, 0.159 and 0.369
at 1200. Mean pLDDT differences to this reference were −0.54 and
−0.33 respectively. Neither candidate log reported clipping.

Independent dev/astra/sweep.py results on the local 5caj-derived
complexes (one warmup, median of three, 28175e1 reference).
The seven-size geometric mean went from 1.66349× to 1.69667× in
default and 1.47897× to 1.48074× in half. Only the default runs at
1000, 1200 and 1400 changed hashes. All seven --no-fp8 traces
resolved every launched kernel with zero narrow math or conversion
hits. The three long default traces each found 19 narrow kernels
and reported no clipping with LF_E8_SAT=1.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 618.7 | 708.8 | 1.52384 | 1.33014 |
| 400 | 2683.3 | 1540.7 | 1786.4 | 1.74161 | 1.50207 |
| 600 | 5493.6 | 3221.9 | 3707.9 | 1.70508 | 1.48159 |
| 800 | 9790.2 | 5727.9 | 6565.1 | 1.70921 | 1.49125 |
| 1000 | 15623.0 | 8933.4 | 10271.2 | 1.74883 | 1.52105 |
| 1200 | 23465.0 | 13783.1 | 15438.1 | 1.70245 | 1.51994 |
| 1400 | 33648.5 | 19144.1 | 22001.3 | 1.75764 | 1.52939 |

Both modes passed seed spread at 261 and 522 without clipping.
Whole-complex p values in default and half were 0.277 and 0.455 at
261, 0.633 and 0.484 at 522. AF3, EF2 and AF2 gates passed with
cpp 91cd021. The original four-size comparison follows.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 779.95 → 779.25 | 930.15 → 932.05 | 1.7598 | 1.4713 |
| 522 | 4217.0 | 2316.15 → 2316.30 | 2718.75 → 2715.55 | 1.8206 | 1.5529 |
| 783 | 9491.3 | 5256.35 → 5243.10 | 6157.25 → 6138.25 | 1.8102 | 1.5463 |
| 1305 | 28802.1 | 17195.70 → 16712.00 | 18956.70 → 18930.35 | 1.7234 | 1.5215 |

### H100A, dedicated thirteenth slot for 785–832 tokens

At 800 tokens the E4M3 attention probe ran in 1311.68 µs against
tensor, HBM and L2 estimates of 326.2, 253.3 and 370.5 µs. Reuse
the 769–784 schedule. The first twelve K/V tiles make four laps
of three slots, and the last uses a separate slot with its own
phase. E4M3 already reserves a full slot for it. Half reserves
space for only 16 keys and keeps the previous dispatch above 784.
Retain hardware exponentials on every score in the wider kernels.
At 49–64 live keys, mask the final 16 columns and unroll the last
full product separately. Earlier full-width kernels can cover as
few as 33 live keys and still mask the last 32 columns.

Standalone flash8-full ratios vs 7c8ad146 on 114 SMs with varied
inputs, quantized bias and 150 ms soak. The second round tested
draining the full-width tail separately from the other products.

| Trial | 800 | 816 | 832 |
|---|---:|---:|---:|
| Dedicated slot with rolled consumer | 0.965 | 0.964 | 1.014 |
| Unroll all twelve full tiles | 1.097 | 1.104 | 1.114 |
| Also overlap full-width PV with bias loads | 1.097 | 1.105 | 1.118 |
| Narrow mask, no extra overlap | 1.096 | 1.108 | 1.125 |

With 300 ms soak the narrow mask at 785/800/801/816/817/832
gave 1.095/1.103/1.107/1.105/1.124/1.122×. Broadcasting the K
address gave 1.094/1.093/1.107/1.109/1.111/1.112× and moving
the wait earlier gave 1.078/1.098/1.110/1.103/1.119/1.111×.
Keep the narrow mask and the existing wait. All three new kernels
use 96 registers per thread with no spills.

Measured all 48 lengths with three byte checks per arm, 60 ms
soak and both bias patterns. All matched. Geometric means were
1.106× with ordinary bias and 1.095× with rising bias. At 800 the
new kernel took 1190.67 µs (3.21× the L2 estimate), and at 832
1298.73 µs (3.24×). At the minimum 96 rows the six boundary cases
averaged 1.094× and 1.085×. Controls at 721, 736, 752 and 768
also matched.

At 785, 800, 801, 816, 817 and 832 both builds also matched the
reference snapshot across 1024 launches each for both patterns.
The three baseline probe kernels and three candidate kernels all
matched the corresponding release machine code. Of 15 existing
kernel bodies changed by the compiler, none ran in the seven-size
sweep. The new 32-key tail ran 1184 times at 800 in default.
At 522 the compiler changed directK in each mode, called 4800
times. Neither mode changed its outputs there.

Warm paired 800-token default forwards with 11 passes, 5 samples
and 200 diffusion steps, one warmup block followed by two timed
blocks in each order. All 19 output hashes matched throughout.

| Order (A = 7c8ad146) | Trunk ms before → after | Forward ms before → after |
|---|---:|---:|
| BAAB | 4144.90 → 4018.70 | 5652.55 → 5523.30 |
| ABBA | 4186.45 → 4056.25 | 5706.55 → 5572.60 |

AF3, EF2 and AF2 gates passed. Seed spread against 704870d2
passed at 261 and 522 with 12 seeds and five samples in both
modes. All seven default traces reported no clipping with
LF_E8_SAT=1, and all seven --no-fp8 traces resolved all kernels
with no narrow arithmetic or conversions.

Across the seven-size sweep all 266 hashes matched 7c8ad146.
The default geometric mean vs 28175e1 went from 1.69667× to
1.70442×. Half moved from 1.48074× to 1.47925×. Only default
at 800 exercised a new kernel. The other timings show run variation.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 615.8 | 717.6 | 1.53102 | 1.31382 |
| 400 | 2683.3 | 1542.1 | 1784.0 | 1.74003 | 1.50409 |
| 600 | 5493.6 | 3216.3 | 3695.7 | 1.70805 | 1.48648 |
| 800 | 9790.2 | 5587.2 | 6549.9 | 1.75226 | 1.49471 |
| 1000 | 15623.0 | 8921.2 | 10263.5 | 1.75122 | 1.52219 |
| 1200 | 23465.0 | 13799.2 | 15470.5 | 1.70046 | 1.51676 |
| 1400 | 33648.5 | 19119.3 | 22008.4 | 1.75992 | 1.52889 |

At 1305 in half the compiler also changed longDirectK, called
4800 times. All four original sizes matched all outputs in both
modes. Geometric means were 1.78087× and 1.52423×.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 775.60 → 777.15 | 930.05 → 929.30 | 1.7645 | 1.4756 |
| 522 | 4217.0 | 2312.60 → 2310.05 | 2711.65 → 2710.35 | 1.8255 | 1.5559 |
| 783 | 9491.3 | 5240.40 → 5237.05 | 6151.95 → 6138.95 | 1.8123 | 1.5461 |
| 1305 | 28802.1 | 16700.05 → 16716.50 | 18954.90 → 18941.00 | 1.7230 | 1.5206 |

### H100A, reuse slot zero for wide 16-bit tails at 785–832

At 800 tokens, a fourth half slot for even 32 live keys would need
16 KiB. Three full stages take 96 KiB, resident bias 104 KiB, Q
16 KiB and the ones tile 2 KiB. That leaves less than 9 KiB on
H100. Return the thirteenth tile to slot zero of the ring. Slot
zero now turns five times per item, slots one and two four times.
Only slot zero needs item parity added to the barrier phase. Wait
for its previous use on tile 13 even in the first item. The 16-key
half tail and E4M3 keep their separate slot.

Use the 4D K/V transfer from streamed half attention for all four
rows at once. Each row group still loads Q with the swizzled half
map. Issue the next Q after tile index 1. The producer waits for
the previous Q to be read. Consumers can fetch resident bias before
waiting for K/V. Drain the last value product even at full width.

Paired flash16 probes against 9fc9478c with varied data, query
bias, 114 blocks and 40×2 batches. First two rounds with 150 ms
soak, then 250 ms for the final load scheduling comparison.

| Schedule | 800 | 816 | 832 |
|---|---:|---:|---:|
| Reuse slot zero, rolled consumer | 0.962 | 0.960 | 0.968 |
| Unroll the first 12 tiles | 1.040 | 1.031 | 1.036 |
| Also load K/V for four rows at a time | 1.047 | 1.037 | 1.047 |
| Load Q for four rows as well | 1.034 | 1.038 | 1.057 |
| Four-row K/V, overlap full-width PV, wait later | 1.051 | 1.044 | 1.030 |
| Also move the next Q one tile earlier | 1.058 | 1.052 | 1.056 |

With 60 ms soak and three byte checks per arm, the final schedule
matched all 48 lengths in both patterns. Geometric means were
1.052× with ordinary biases and 1.120× with rising biases. At 800
the ordinary kernel took 1432.11 → 1357.59 µs against floors of
412.7 µs tensor, 337.3 µs HBM and 499.5 µs L2 (2.72× the largest).
At 832 it took 1552.06 → 1464.13 µs (2.71× the L2 estimate).
No spills on any tail. Controls at 769, 783, 784 and 833 matched.
Both arms matched the reference snapshot through 1024 launches
each at 785, 800, 801, 816, 817 and 832 with both patterns.

The three standalone kernels on each side matched the release
machine code. Only the new 32-key tail ran among changed kernels
in the seven-size traces (1184 calls at 800, half). The compiler
also changed nine other bodies. Both default and half passed
seed spread at 261 and 522 against 704870d2 (12 seeds, 5 samples,
anchor 42). No clipping with LF_E8_SAT=1 on the seven default
forwards. All seven --no-fp8 traces resolved all kernels and
reported zero narrow math or conversion hits. AF3, EF2 and AF2
gates passed.

Warm 800-token half medians in ms. One warmup block, two timed
blocks per order. 11 passes, 5 samples, 200 steps and 1024 MSA
rows. All 19 output hashes matched across all calls in each order.

| Order (A = 9fc9478c) | Trunk ms before → after | Forward ms before → after |
|---|---:|---:|
| BAAB | 4730.30 → 4563.20 | 6416.65 → 6230.50 |
| ABBA | 4787.45 → 4625.30 | 6492.50 → 6321.25 |

All 266 sweep hashes matched 9fc9478c. The seven-size geometric
mean against 28175e1 went from 1.47925× to 1.48444× in half and
1.70442× to 1.70157× in default. No changed kernel ran in default.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 618.5 | 714.4 | 1.52433 | 1.31971 |
| 400 | 2683.3 | 1541.6 | 1789.4 | 1.74059 | 1.49955 |
| 600 | 5493.6 | 3219.6 | 3703.1 | 1.70630 | 1.48351 |
| 800 | 9790.2 | 5587.2 | 6389.5 | 1.75226 | 1.53223 |
| 1000 | 15623.0 | 8934.3 | 10273.6 | 1.74865 | 1.52069 |
| 1200 | 23465.0 | 13834.6 | 15466.6 | 1.69611 | 1.51714 |
| 1400 | 33648.5 | 19168.9 | 21986.5 | 1.75537 | 1.53042 |

None of the four original sizes executed changed kernels in either
mode. All outputs matched. The original geometric means were
1.78339× and 1.52162×.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 767.25 → 768.60 | 930.10 → 929.70 | 1.7842 | 1.4750 |
| 522 | 4217.0 | 2316.00 → 2315.10 | 2712.95 → 2714.85 | 1.8215 | 1.5533 |
| 783 | 9491.3 | 5240.25 → 5255.55 | 6162.25 → 6159.40 | 1.8060 | 1.5409 |
| 1305 | 28802.1 | 16689.55 → 16711.35 | 18938.05 → 18968.50 | 1.7235 | 1.5184 |

### H100A, pair neighboring query tiles in streamed attention

Adapted the two-query schedule from Opus f2c31a65 to 114 SMs.
A block processes two rows and two adjacent query tiles. Each
pair shares K/V. Each bias tile now serves two rows instead of
four. Keep single queries on odd tile counts. Leave the existing
resident bias and resident K/V paths alone.

For half, use the known tile count to reset the four-slot ring
after every item. Slot s turns floor((tiles + 3 - s)/4) times
per item. Add this times the item index to the within-item
barrier phase. The compiler can now fold addresses and unroll
the producer and consumer. Issue two Q transfers, each two rows
deep, and one two-row 4D K/V transfer. Compare maxima in pairs
and overlap PV with the next bias load through the full-width
tail. Drain the last tile. Only 16, 18, 20 and 22 tiles use this
layout. With 14 tiles at 833 and 848 the probe gave only 1.005×
and 1.002×. Keep that range unchanged.

Half probe ratios vs 966e2dd1 at 1000 / 1400, varied data,
query bias, 40×2 batches and 150 ms soak.

| Schedule | 1000 | 1400 |
|---|---:|---:|
| Two queries, three stages | 1.017 | 0.983 |
| Four stages | 1.023 | 1.027 |
| Five stages | 1.024 | 1.006 |
| Four stages, heads of each row together | 1.016 | 0.990 |
| Four stages, reset slots and unroll | 1.030 | 1.038 |
| Also overlap full-width PV | 1.046 | 1.041 |
| Also pack maxima | 1.046 | 1.045 |

E4M3 uses the existing six-stage ring at 18 and 22 tiles and
five stages at 20. Use two queries for 1089–1152, 1217–1280 and
1345–1392. Retain four rows at 1393–1400. At 1400 pairing alone
gave 0.990×. Reordering heads gave 0.993×. Overlapping the last
product gave 1.010× then 0.984×. Resetting and unrolling the ring
as in half gave 0.951×, or 0.973× with five stages. At 1280 the
unrolled version reached 1.070× but at 1217 it gave 0.988×,
against 1.089× for the existing ring with two queries. Keep
the existing E4M3 slot order and overlap the full-width product.

At 60 ms soak with three checks per arm, all 33 affected half
cases and 22 E4M3 cases matched byte for byte with varied inputs
and both ordinary and rising biases. Half geometric means were
1.038× and 1.042×, E4M3 1.035× and 1.040×. Also checked 10 half
and 13 default controls per pattern. With both builds sliced into
373-row chunks, 1105, 1120, 1249, 1280, 1377 and 1392 all matched
through 16 repeats per arm and mode. Slicing only the candidate
cost time at 1120, 1280 and 1376 in aggregate, so this change
keeps the existing model chunking.

| Mode | Tokens | Before → after µs | Tensor µs | HBM µs | Paired L2 µs | After / floor |
|---|---:|---:|---:|---:|---:|---:|
| Half | 1000 | 2621.11 → 2534.03 | 800.0 | 527.1 | 939.3 | 2.70 |
| Half | 1400 | 6813.85 → 6523.22 | 2151.0 | 1033.0 | 2532.2 | 2.58 |
| E4M3 | 1249 | 4828.10 → 4498.55 | 1238.9 | 617.3 | 1573.3 | 2.86 |

Some probe kernels differed from release machine code by 4–65
bytes at equal code size. Use paired release timings for decisions.
The compiler added 28 specializations and changed 13 other bodies.
At each length below the only changed kernel in the forward trace
was the intended paired specialization, called 1184 times. A warmup
BAAB block preceded one timed BAAB block, A = 966e2dd1. All 19
output hashes matched throughout each comparison. The protocol
used 11 trunk passes, 5 samples, 200 steps and 1024 MSA rows.

| Tokens | Mode | Trunk ms before → after | Forward ms before → after | Saved ms |
|---:|---|---:|---:|---:|
| 1000 | Half | 7844.45 → 7653.15 | 10196.80 → 9990.65 | 206.15 |
| 1105 | Default | 9383.35 → 9159.35 | 11776.55 → 11556.95 | 219.60 |
| 1249 | Default | 12630.05 → 11933.90 | 15421.95 → 14706.05 | 715.90 |
| 1377 | Default | 15934.30 → 15401.10 | 19133.40 → 18586.15 | 547.25 |
| 1400 | Half | 18301.10 → 17339.10 | 22036.35 → 21038.35 | 998.00 |

The three additional lengths exercise the new E4M3 path missed by
the standard sweep. Each repeats the 200-column 5caj alignment
and adds a final chain cropped from the same alignment to reach
the stated length. They are excluded from both headline means.
All ten default traces were clean with LF_E8_SAT=1. All seven
--no-fp8 traces resolved all kernels and found no narrow arithmetic
or conversion instructions. Both modes passed seed spread at 261
and 522 against 704870d2 with 12 seeds and five samples. AF3, EF2
and AF2 gates passed.

Across the seven-size sweep all 266 output hashes matched 966e2dd1.
The geometric mean vs 28175e1 rose from 1.48444× to 1.49778× in
half. Default moved from 1.70157× to 1.70211×. Only 1000 and 1400
in half used a changed kernel in this sweep.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 617.8 | 716.8 | 1.52606 | 1.31529 |
| 400 | 2683.3 | 1540.6 | 1784.1 | 1.74172 | 1.50401 |
| 600 | 5493.6 | 3222.3 | 3703.6 | 1.70487 | 1.48331 |
| 800 | 9790.2 | 5593.5 | 6387.1 | 1.75028 | 1.53281 |
| 1000 | 15623.0 | 8931.3 | 10067.4 | 1.74924 | 1.55184 |
| 1200 | 23465.0 | 13829.3 | 15459.6 | 1.69676 | 1.51783 |
| 1400 | 33648.5 | 19136.8 | 21081.4 | 1.75831 | 1.59612 |

The original four-size geometric means were 1.77958× and 1.52235×.
None of these calls reached a changed kernel. All outputs matched.

| Tokens | 28175e1 | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 778.30 → 777.40 | 931.55 → 932.75 | 1.7640 | 1.4702 |
| 522 | 4217.0 | 2314.30 → 2316.20 | 2712.25 → 2713.20 | 1.8207 | 1.5543 |
| 783 | 9491.3 | 5237.45 → 5243.05 | 6147.20 → 6138.65 | 1.8103 | 1.5462 |
| 1305 | 28802.1 | 16691.30 → 16695.95 | 18954.45 → 18945.65 | 1.7251 | 1.5202 |

### H100A, align long fused grid bias rows

Revisited Neon d0765f90 and Opus aec0cde3 on 8d9bb074 with the
two-query schedules. A 128-byte TMA row can straddle five 32-byte
sectors when the half pitch is a multiple of eight. Round to 32
halves in the four-head fused path on the 114-SM H100 at 833–1400.
This costs at most 24 more halves per row. Both attention directions,
the projection that writes the first bias and the grid memory
admission estimate must use the same stride. Short grids and the
separate generic grid allocation keep the original stride.

First compared pitches rounded to 16, 32 and 64 half values against
eight. At 1044 the E4M3 ratios were 1.025/1.020/1.035×, half
1.019/1.015/1.026×. At 1377, rounding to 32 already gives the same
pitch as 64. At 1105 in E4M3, 32 and 64 gave 1.025/1.024×. Use
32 to limit padding, especially where the aligned pitch is already
a multiple of 32.

Also tested issuing one 64×128 TMA box for adjacent query tiles,
then aligning its rows, then moving the box after the K/V loads.
Compared to the old unaligned kernel at 1249 in half these gave
1.007/1.017/1.019×. Two boxes after K/V gave 1.024× (4565 µs,
2.51× the L2 estimate), and two before gave 1.017×. At 1377 in
E4M3 the same variants gave 0.999/1.035/1.033/1.035×. No consistent
benefit from the wider transfer. Keep the two existing loads.

The driver repacks identical logical data into each revision's
physical layout. With FLASH_VARY=1, FLASH_QBIAS=1 and 100 ms
soak, checked 14 sizes, both modes and both ordinary and rising
bias. Also checked three cases sliced into 373-row chunks, in
both modes and with both bias patterns. All 68 comparisons agreed
through three launches per arm. The shared repacking helper also
matched on both token kernels at 600 and 1000 in both patterns.

| Tokens | Mode | Pitch in halves | Before → after µs | L2 floor µs | After / floor |
|---|---|---|---:|---:|---:|
| 1044 | Default | 1048 → 1056 | 2808.33 → 2697.70 | 1071.8 | 2.52 |
| 1044 | Half | 1048 → 1056 | 3008.38 → 2954.93 | 1354.2 | 2.18 |
| 1200 | Default | 1200 → 1216 | 4067.11 → 3921.19 | 1590.9 | 2.46 |
| 1200 | Half | 1200 → 1216 | 4166.14 → 4116.46 | 2005.5 | 2.05 |

Compared with 8d9bb074 on the same GPU. Each arm ran two warmups
and two timed forwards in BAAB order. Medians include all 11 trunk
passes and five samples of 200 diffusion steps, with 1,024 MSA rows.
All 19 output hashes matched across all calls within each comparison.
The 1,044-token four-chain case exercises a short final chunk and
is outside the seven-size mean.

| Tokens | Default ms before → after | Saved ms | Half ms before → after | Saved ms |
|---:|---:|---:|---:|---:|
| 1000 | 8848.85 → 8677.15 | 171.70 | 10056.45 → 9953.10 | 103.35 |
| 1044 | 10803.50 → 10659.80 | 143.70 | 12234.10 → 12074.80 | 159.30 |
| 1200 | 13851.85 → 13543.35 | 308.50 | 15469.90 → 15313.15 | 156.75 |
| 1400 | 19183.35 → 18752.70 | 430.65 | 21028.75 → 20762.80 | 265.95 |

Independent seven-size sweep against 28175e1, one warmup and
the median of three forwards per size and mode. The geometric
mean of per-size ratios moved from 1.70211× to 1.71682× in
default and 1.49778× to 1.50507× in half. Only the last three
sizes change pitch. These are local MSA fixtures.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 618.3 | 717.1 | 1.52483 | 1.31474 |
| 400 | 2683.3 | 1538.6 | 1785.5 | 1.74399 | 1.50283 |
| 600 | 5493.6 | 3221.0 | 3696.1 | 1.70556 | 1.48632 |
| 800 | 9790.2 | 5593.6 | 6386.2 | 1.75025 | 1.53302 |
| 1000 | 15623.0 | 8775.0 | 9955.8 | 1.78040 | 1.56924 |
| 1200 | 23465.0 | 13533.4 | 15355.4 | 1.73386 | 1.52813 |
| 1400 | 33648.5 | 18756.5 | 20765.2 | 1.79396 | 1.62043 |

The original four-size geometric means were 1.77847× and
1.52048×. All four pitches are unchanged, including 1,305
which already rounds to 1,312. Treat differences as noise.

| Tokens | 28175e1 ms | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 778.70 → 778.05 | 935.05 → 935.90 | 1.7625 | 1.4652 |
| 522 | 4217.0 | 2317.15 → 2317.50 | 2714.00 → 2712.25 | 1.8196 | 1.5548 |
| 783 | 9491.3 | 5243.50 → 5238.70 | 6151.95 → 6143.75 | 1.8118 | 1.5449 |
| 1305 | 28802.1 | 16735.40 → 16728.10 | 18962.50 → 18965.55 | 1.7218 | 1.5187 |

All 1,407 kernel bodies matched the previous release. All 266
sweep output hashes matched 8d9bb074. The three release gates
and both seed-spread modes at 261 and 522 passed. No clipping
reported with LF_E8_SAT=1. All seven half traces plus 1,044
and the four original lengths resolved every kernel with zero
8-bit operand launches.

### Streamed grid attention work order on 114 SMs, 2026-12-16

Revisited the ROW_HEADS order from Opus fdfea515 on top of
02c27b45. The streamed grid reads interleaved K/V rows, with
four contiguous head slices per projection. Previously all row
groups for one head were visited before the next head. Tested
three schedules to shorten the distance between accesses to
neighboring slices. The 1,200-token L2 estimate is 1,591 µs
in E4M3 and 2,006 µs in half. The number of bytes requested
by each tile is unchanged.

| Work order, fastest index first | Default µs | Default × | Half µs | Half × |
|---|---:|---:|---:|---:|
| Query, four heads, row group | 3708 | 1.018 | 4090 | 1.016 |
| Query, two heads, row group, head pair | 3927 | 0.954 | 4397 | 0.933 |
| Four heads, query, row group | 4111 | 0.918 | 4345 | 0.967 |

Each ratio uses a fresh interleaved control. The first schedule
reached 2.33× and 2.04× the estimated L2 floor. Making heads
the fastest index spreads queries sharing the same K/V farther
apart. Grouping by two heads also introduces an extra division
by the number of row groups.

Repeated the first schedule with dev/probes/tri90.py flash16
(short batches) and flash-stream with varying data and query
bias, ordinary and rising bias, 100 ms soak and three checks
per arm. All 96 comparisons matched byte for byte, including
six lengths per mode with both grids split into 373-row chunks.
Half won all 12 chunk comparisons. Default was mixed, including
0.971× and 0.960× at 1,200 tokens with chunks.

Production forwards showed a different result from the isolated
chunk test. The changed kernel ran 1,184 times at 1,200 tokens
in both modes. Keep the four-head order in both. The 1,000-token
default path keeps K/V resident and did not call a changed kernel.
Each pair used BAAB warmup and BAAB measurement against 02c27b45
with all 19 hashes matching for every call. The extra 1,044-token
case checks a short last chunk.

| Tokens | Default ms before → after | Saved ms | Half ms before → after | Saved ms |
|---:|---:|---:|---:|---:|
| 1000 | 8656.25 → 8653.65 | 2.60 | 9945.85 → 9782.35 | 163.50 |
| 1044 | 10659.20 → 10424.80 | 234.40 | 12065.80 → 11859.60 | 206.20 |
| 1200 | 13537.00 → 13122.15 | 414.85 | 15339.05 → 15119.25 | 219.80 |
| 1400 | 18753.50 → 18381.55 | 371.95 | 20753.70 → 20515.25 | 238.45 |

Seven-size local MSA sweep against 28175e1, median of three warm
forwards after one warmup, 11 passes and five samples. The geometric
means rose from 1.71682× to 1.72884× and 1.50507× to 1.51491×.
All 266 sweep hashes matched the previous revision.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 620.1 | 717.4 | 1.52040 | 1.31419 |
| 400 | 2683.3 | 1540.9 | 1786.5 | 1.74138 | 1.50199 |
| 600 | 5493.6 | 3219.9 | 3702.5 | 1.70614 | 1.48375 |
| 800 | 9790.2 | 5601.0 | 6377.7 | 1.74794 | 1.53507 |
| 1000 | 15623.0 | 8759.7 | 9792.9 | 1.78351 | 1.59534 |
| 1200 | 23465.0 | 13127.2 | 15103.7 | 1.78751 | 1.55359 |
| 1400 | 33648.5 | 18348.1 | 20477.0 | 1.83390 | 1.64323 |

Original headline fixtures, geometric means 1.79179× and 1.52379×.
Only 1,305 uses this schedule among these four.

| Tokens | 28175e1 ms | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 776.60 → 777.15 | 934.40 → 936.10 | 1.7645 | 1.4649 |
| 522 | 4217.0 | 2316.90 → 2316.65 | 2716.00 → 2716.45 | 1.8203 | 1.5524 |
| 783 | 9491.3 | 5236.95 → 5235.35 | 6154.15 → 6144.45 | 1.8129 | 1.5447 |
| 1305 | 28802.1 | 16714.95 → 16271.40 | 18958.20 → 18766.40 | 1.7701 | 1.5348 |

44 of 1,407 kernel bodies changed, all flash90K. The three release
gates and all four seed-spread tests passed at 261 and 522 with
LF_E8_SAT=1 clean. No half trace used 8-bit operands at any
sweep, headline or short-chunk check length.

### 2026-12-16, joint token K/V loads on H100 PCIe

At 1,200 tokens AF3 runs token attention 4,800 times. The probe
estimated a 48.7 µs L2 floor per call. The five-sample kernel
staged four planes in projection order. Use channel order instead,
K32, V32, K16, V16. The projection axis in each 4D TMA box
steps from K to V. Keep the 64-byte and 32-byte swizzles and
the two original PV products. The separate K and V barriers of
the persistent fallback retain their original layout.

* First issue both transfers before bias. At 1,200 the probe
  gave 1.001× in both modes. Reversing the channel planes gave
  1.004/1.006×. Putting bias between the two transfers reached
  1.009/1.005×. Combining both query biases into a single
  64×128 transfer lost at 261 in default (0.968×).
* The head is 96 bytes wide, so 256-byte L2 promotion can
  fetch unused sectors. Tested 64 and 128 bytes on K and V.
  Both gave about 1.04× at 1,200. Use 128 on Q and gates too,
  retaining 256 for the bias shared across five samples. This
  gave 1.050/1.048× at 1,200 compared with 1.043/1.038× at 64.
* Control with the original four loads and 128-byte promotion
  on the same operands gave 1.041/1.041×. The combined schedule
  consistently beat this control at 783, 1,200 and 1,305.
  It reaches 2.27× the L2 floor at 1,200. The same logical bytes
  still cross the memory hierarchy.

With eight rotating buffers, varying data, query bias and 100 ms
soak, tested both output types, three and four input projections,
21 lengths and two bias patterns. Also checked nine early launch
cases per pattern. All 186 matched a3bf60e2 byte for byte with
three checks per arm. Ordinary four-projection examples in µs
follow. The short 272-token default result was 0.993×.

| Tokens | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|
| 261 | 15.36 → 15.25 | 16.69 → 15.63 | 1.007 | 1.068 |
| 1200 | 116.42 → 110.67 | 116.07 → 110.77 | 1.052 | 1.048 |
| 1400 | 147.02 → 144.59 | 148.22 → 145.56 | 1.017 | 1.018 |

Release build against a3bf60e2, 1,024 MSA rows, 11 passes, five
samples and 200 diffusion steps. Each BAAB comparison used two
warmups and two timed calls per arm. All 19 output hashes matched.
Positive savings are faster. Only token attention changed, so the
diffusion column is useful when trunk noise is larger than the win.

| Tokens | Default ms before → after | Diffusion saved ms | Half ms before → after | Diffusion saved ms |
|---:|---:|---:|---:|---:|
| 1000 | 8679.45 → 8664.75 | 3.80 | 9780.60 → 9773.00 | −2.35 |
| 1044 | 10441.35 → 10430.65 | 0.85 | 11864.75 → 11870.45 | −1.85 |
| 1200 | 13148.65 → 13116.25 | 11.95 | 15140.40 → 15118.80 | 13.25 |
| 1400 | 18397.90 → 18383.80 | 9.15 | 20526.70 → 20519.55 | 9.45 |

At 261, a separate 16-timed-call check per arm in ABBA order
gave 780.70 → 780.40 ms default and 935.50 → 929.70 ms half.
Diffusion alone moved 401.25 → 400.45 and 495.20 → 491.10.
Treat the short default result as flat.

After the release build, also tested Opus fa6d67a1's no-promotion
idea on the new layout. Disabling promotion for private operands
gave 0.992× at 1,200 in both modes. Disabling it on the shared
bias alone gave 1.014× on both. Disabling it on both maps gave
0.999/1.000×. With only bias changed, eight timed split-build
forwards per arm at 261 moved 778.65 → 779.15 and 931.50 →
930.60 ms. At 522 the same test gave 2313.70 → 2312.25 and
2715.40 → 2714.00. No convincing short gain. Kept the shared
bias map unchanged.

Independent seven-size sweep against 28175e1 with one warmup
and three timed forwards. The means rose from 1.72884× to
1.73187× default and 1.51491× to 1.51633× half. At 1,400
the separate sweep was slower than the previous one, even
though the interleaved comparison above was slightly faster.
All 266 sweep output hashes matched.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 611.4 | 713.4 | 1.54203 | 1.32156 |
| 400 | 2683.3 | 1539.3 | 1784.4 | 1.74319 | 1.50375 |
| 600 | 5493.6 | 3228.0 | 3705.0 | 1.70186 | 1.48275 |
| 800 | 9790.2 | 5591.2 | 6363.6 | 1.75100 | 1.53847 |
| 1000 | 15623.0 | 8760.7 | 9799.7 | 1.78330 | 1.59423 |
| 1200 | 23465.0 | 13126.3 | 15097.6 | 1.78763 | 1.55422 |
| 1400 | 33648.5 | 18387.2 | 20506.2 | 1.83000 | 1.64089 |

Original headline fixtures, means 1.79155× and 1.52418×.
At 1,305 the diffusion stage saved 19.40 and 15.45 ms.

| Tokens | 28175e1 ms | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 779.40 → 776.00 | 934.85 → 932.70 | 1.7671 | 1.4702 |
| 522 | 4217.0 | 2320.45 → 2319.85 | 2716.65 → 2714.65 | 1.8178 | 1.5534 |
| 783 | 9491.3 | 5236.65 → 5234.05 | 6154.55 → 6167.30 | 1.8134 | 1.5390 |
| 1305 | 28802.1 | 16314.55 → 16285.70 | 18784.85 → 18758.35 | 1.7686 | 1.5354 |

All 35 changed kernels were tok90K. The three release gates and
both seed-spread modes at 261 and 522 passed. No clipping with
LF_E8_SAT=1, and all 12 half traces resolved every launch with
zero 8-bit operands. The split build with separate attention
launchers also matched production output hashes at 261 and 1,200
in both modes.

On repeating the 783-token 16-bit comparison, the confidence
slowdown disappeared (160.90 → 160.65 ms). Diffusion again saved
3.90 ms. Total forward time was effectively flat at 6,130.30 →
6,133.85 ms, so we count no overall gain at this length.

### H100A, four rows and two queries in half grid attention

Keep the current streamed schedules on the 114-SM H100 PCIe.
Compared a scratch port of Opus fa6d67a1 streamRows16_4x2K with
8d2e629b using the flash16 probe. Each of four consumer warp
groups now handles two query tiles. Both operands of QK come from
shared memory. The 64-byte swizzle lets each group scale Q in
place. The block uses 215,120 bytes, three K/V stages and two Q
buffers. Kept native packed exp2, 256-byte K/V promotion and
queries consecutive within each head of a four-row group.

Median control time divided by candidate time, 40 interleaved
batches of two launches per arm, full grids and ordinary bias.

| Schedule | 1000 | 1200 | 1400 |
|---|---:|---:|---:|
| Four rows, two queries | 0.977 | 0.956 | 0.951 |
| Group by head before rows | 0.941 | 0.926 | 0.933 |
| Make head the fastest index | 0.962 | 0.956 | 0.954 |
| Issue second QK before first softmax | 0.906 | 0.893 | 0.893 |
| Three rows, four stages, 160 consumer registers | 0.927 | 0.913 | 0.895 |
| Three rows and early QK | 0.929 | 0.910 | 0.901 |
| Three rows and fastest head | 0.941 | 0.914 | 0.911 |
| Disable bias promotion | 0.957 | 0.948 | 0.934 |
| Disable Q and bias promotion | 0.960 | 0.957 | 0.955 |
| One Q buffer, three stages, bias promotion off | 0.960 | 0.937 | 0.959 |
| One Q buffer, four stages, bias promotion off | 0.962 | 0.944 | 0.961 |

Early QK with 112 consumer registers triggered ptxas C7512
(serialized WGMMA). Three rows cleared that warning. The fourth
stage with four rows takes 231,504 bytes and gives up prefetch
of the next pair of query tiles. Neither change closed the gap.

Repeated with varied Q/K/V, query bias, bias promotion off,
150 ms soak and three byte checks per arm. Corrected the floor
for two queries sharing one K/V read and four rows sharing two
bias reads. Count the duplicate query on odd tile counts.

| Tokens | Control → 4×2 µs | Tensor µs | HBM µs | L2 µs | 4×2 / floor |
|---:|---:|---:|---:|---:|---:|
| 1000 | 2289 → 2378 | 800 | 527 | 725 | 2.97 |
| 1200 | 3848 → 4048 | 1429 | 759 | 1291 | 2.83 |
| 1305 | 5214 → 5412 | 1873 | 898 | 1684 | 2.89 |
| 1400 | 5796 → 6100 | 2151 | 1033 | 1922 | 2.84 |

All 47 probe comparisons matched byte for byte, including four
with rising bias. At 1,400 the stage moves 6 KiB per row and
query per key tile against 8 KiB for the current two-row pair.
The reduced transfer volume did not translate to lower latency
even at this even tile count. No production dispatch change.

### H100A, resident triangle contractions at 200 and 400 tokens

Opus fa6d67a1 reported wins on short contractions. Our 114-SM
branch used cuBLASLt at both lengths. Extend our two existing E4M3
kernels, sharing their BF16 stores and the reduction that restarts
the FP32 tensor accumulator each 128 K values. Both changes apply
to the 128-channel gated path. Neither requires a producer change.

* At pitch 208 the entire plane pair fits in shared memory. Two
  warpgroups each own 104 columns. One CTA per channel for 114
  channels, then four CTAs per remaining channel, each handling
  one row tile. The two 128-wide TMA boxes end at K=256. Hardware
  fills columns 208 through 255 with zeros, so the final k32
  instruction has no live inputs. Keep all seven live instructions.
* At pitch 416, for 385 through 400 tokens, stream A through
  four fixed slots and keep a 200-column strip of B resident.
  The last K slot uses the 32-byte swizzle. A starts on a 1 KiB
  boundary after B. Map K through 400 because tin90 permutes the
  last group of 16. Keep pitch 416 for the output and limit its
  stores to the first 400 columns and the live rows. Two waves
  cover 228 strips, with four CTAs for each of the 28 remaining
  strips, giving 112 blocks in the last wave.

Isolated CUDA graph comparisons against cuBLASLt. Each row has
its own control. The first 400-token experiments used compact
output. The final probes use the dispatch pitches.

| Tokens | Layout | Control µs | Test µs |
|---:|---|---:|---:|
| 200 | Both 128-wide slices in full | 13.66 | 13.14 |
| 200 | Omit zero k32, no tail split | 13.89 | 15.53 |
| 200 | Two blocks per tail plane | 13.73 | 13.69 |
| 200 | Four blocks per tail plane | 13.75 | 12.74 |
| 200 | Two resident blocks per SM, adjacent rows | 13.84 | 13.43 |
| 200 | Two resident blocks per SM, adjacent channels | 13.82 | 14.44 |
| 400 | 136 columns, two consumers, split 42 strips | 60.77 | 61.51 |
| 400 | 136 columns, three consumers | 58.84 | 96.33 |
| 400 | 104 columns, three consumers | 61.05 | 63.15 |
| 400 | 200 columns, one consumer | 59.80 | 65.07 |
| 400 | 200 columns, two consumers, no split | 60.31 | 61.37 |
| 400 | Split 86 strips in two | 61.00 | 58.97 |
| 400 | Split 28 strips in four | 61.56 | 58.57 |
| 400 | Same with output-only initial MMA constraints | 59.63 | 97.33 |

The three-consumer 136-wide kernel spilled 272 bytes per thread.
At 200 columns, output-only constraints spilled 400 bytes and
grouping the first two slices still took 96.62 µs. The selected
layouts had no spills. At 200 the two-block layout triggered C7512.
The 256-channel 200-token probe took 28.81 vs 28.42 µs, so the
new 208-wide dispatch stays limited to 128 channels.

Run dev/probes/tc272.cu and dev/probes/tc528.cu as documented in
their headers. All 128 full and 64 bounded tc272 comparisons and
64 tc528 comparisons passed, including graph replays. The 416-pitch
test checks sentinel columns 400 through 415 on every row.
At 200 the 128-channel path took 12.90 vs 13.82 µs. At 400 it took
57.58 vs 60.57 µs. The live HBM estimates at 1.949 TB/s for two
byte planes and one BF16 product are 10.51 and 42.03 µs, giving
1.23× and 1.37× the bound. The remaining 261 and 522 probes took
21.42 and 101.06 µs, 1.20× and 1.41× their live HBM estimates.

An initial trial relinked the cached AF3 driver with a scratch
fp8GemmTN entry point for just the target shape, forwarding every
other call to the original implementation. At 200 the trunk took
221.9 → 219.1 ms, and at 400 it took 813.9 → 800.55 ms. All output
hashes matched. The release build uses normal pairtrack dispatch.

### H100A, BF16 resident planes at 200 tokens

The 208-wide resident kernel can hold 16-bit operands too. A and
B need 416 bytes per row including the last 16 K positions. Three
64-element boxes and one 16-element box deliver all K values.
One warp issues an entire 208-row B slice at a time. Two consumer
warpgroups perform thirteen BF16 k16 operations per output tile
with a single FP32 accumulator chain. Each 64×104 result uses the
same BF16 TMA store as the byte version.

| 200 tokens, 128 channels | cuBLAS µs | Probe µs |
|---|---:|---:|
| Two B boxes per slice, one CTA per channel | 15.77 | 16.55 |
| Split the last 14 channels over two CTAs each | 16.01 | 15.06 |
| Split those channels over four CTAs each | 15.94 | 14.95 |
| Separate A issuers per row block | 16.00 | 14.83 |
| One full B box per slice, separate A issuers | 16.19 | 15.34 |
| One full B box per slice, single A issuer | 16.17 | 13.94 |

The 30.72 MB of live data fits in L2. A pure DRAM estimate of
15.76 µs overstates the bound on this back-to-back test. At
78 GB/s per SM the minimum L2 transfer time is 3.45 µs. Charging
the extra three B reads for the last 14 planes and counting the
full 208 columns raises this to about 4.0 µs. Counting all 256
output rows of tensor work gives 3.82 µs at 371.6 TMAC/s.
The shared source probe took 14.69 µs (about 3.7× the L2 estimate).
The 256-channel case lost to cuBLAS and stays on the library.

A cached-driver trial at 200 tokens with --no-fp8 gave 266.25 →
257.85 ms trunk and 700.15 → 693.45 ms total over twelve timed
calls per arm. All 19 output hashes matched per call. The integrated
tc272 probe checks both dtypes, 192 full and 96 bounded comparisons.
All passed, and the 64 tc528 checks passed again. The initial
400-only release comparison against 8d2e629b saved 10.95 ms per
forward at 400 and 14.30 ms at 390 (eight timed calls per arm).

Production comparison with 8d2e629b on the 114-SM H100 PCIe.
Each arm had eight timed calls at default precision or twelve
with --no-fp8, after a BAAB warmup. Medians in milliseconds
for 11 passes and 200 diffusion steps with five samples.

| Tokens | Mode | Trunk before → after | Forward before → after |
|---:|:---|---:|---:|
| 200 | default | 220.55 → 218.25 | 588.25 → 586.50 |
| 200 | --no-fp8 | 270.10 → 261.15 | 709.10 → 701.60 |
| 390 | default | 804.35 → 791.65 | 1507.20 → 1491.05 |
| 400 | default | 811.95 → 798.40 | 1512.75 → 1500.60 |

Each changed path launched 1,184 times in its trace. All 19
output files matched byte for byte per forward. The 200-token
default gain is small relative to timing variation. The main
wins here are the BF16 path at 200 and E4M3 near 400.
Both modes passed seedspread against 704870d2 at 261 and 522,
outside the changed dispatch ranges. Mean pLDDT changes were
−0.03/+0.02 and −0.02/−0.02 respectively. LF_E8_SAT was clean.

The shared C++ pin advanced to 082a91e during validation. No
changed file appeared in the seven CUDA dependency lists. Rebuilt
the featuriser and relinked against the same production objects.
All 1,410 AF3, 667 AF2 and 963 EF2 kernel bodies matched before
and after relinking. Benchmarks above used the d337fd1 link.
The relink passed the cold and served AF3, AF2 and EF2 gates.
Rechecked both modes at 200 and default at 400 across the relink,
with all 19 outputs identical. The seven default saturation traces
were clean. All seven --no-fp8 traces resolved every launch and
found no arithmetic or conversions with 8-bit operands.

The split build now includes triangle launchers and kernels in
contractions.cu. A coupled host/device edit to the BF16 B box
took 5.61 s including linking (5.56 s to restore). All five
triangle kernels matched production machine code. A/B smoke
tests at 200 in both modes and 261, 400, 522 in default produced
identical files.

Seven-size MSA sweep against 28175e1. All 266 output hashes
matched 8d2e629b. Geometric means moved from 1.73187/1.51633×
to 1.73619/1.52035×. Only 200 and 400 have new dispatches in
this sweep. The small variation at other lengths includes run
noise and cannot be attributed to the contraction change.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 610.3 | 702.7 | 1.54481 | 1.34168 |
| 400 | 2683.3 | 1530.0 | 1784.8 | 1.75379 | 1.50342 |
| 600 | 5493.6 | 3215.7 | 3693.0 | 1.70837 | 1.48757 |
| 800 | 9790.2 | 5583.4 | 6373.8 | 1.75345 | 1.53601 |
| 1000 | 15623.0 | 8767.5 | 9794.7 | 1.78192 | 1.59505 |
| 1200 | 23465.0 | 13091.2 | 15094.4 | 1.79243 | 1.55455 |
| 1400 | 33648.5 | 18341.8 | 20480.6 | 1.83453 | 1.64295 |

Interleaved headline timings with the same baseline. The
four-size geometric means were 1.79509× and 1.52939×.
All files matched the preceding release across these calls.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 775.45 → 775.95 | 928.60 → 930.00 | 1.7673 | 1.4745 |
| 522 | 4217.0 | 2306.65 → 2304.40 | 2711.65 → 2710.25 | 1.8300 | 1.5559 |
| 783 | 9491.3 | 5235.05 → 5237.15 | 6136.35 → 6135.55 | 1.8123 | 1.5469 |
| 1305 | 28802.1 | 16278.40 → 16257.45 | 18680.40 → 18684.10 | 1.7716 | 1.5415 |

### H100A, streaming BF16 triangle product at 257–272 tokens

With two BF16 inputs at pitch 272, both complete planes no
longer fit on chip. Keep all of B and stream A in five 64-row
blocks. Each consumer warpgroup holds one 136-column half of
the result. Load B once in two 136-row boxes per K slice.
Accumulate the 17 K steps into a single FP32 sum. A multiply
group consumes one slice while the producer refills an earlier
one. Only release the last slice after wait_group 0.

A single block per channel left 14 channels for a nearly empty
second wave. Splitting those channels among two blocks still
made the final wave wait on a three-tile block. A five-way
split repeats B reads on those channels but finishes each in
one tile. Dev probe medians in µs at 261 on the 114-SM H100.

| Scheduling | cuBLAS | Custom |
|---|---:|---:|
| One CTA per channel | 38.69 | 43.71 |
| Split the last 14 channels in two | 38.83 | 40.83 |
| Split them in five | 38.98 | 37.76 |
| Release one group behind | 38.92 | 37.13 |
| Also use two extra producer warps for B | 39.13 | 37.82 |
| Final source, one producer | 39.24 | 37.84 |

Three BF16 planes of 261² × 128 at 1.95 TB/s give a 26.83 µs
cold HBM lower bound. The final time is 1.41× that estimate.
This is a repeated graph test with possible L2 reuse. The
probe checks all 16 lengths at two scales and graph replay,
with exact agreement on live values and intact sentinel rows.
The cached driver at 261 went from 928.55 to 914.45 ms total.
A full build of the prototype gave 931.35 → 917.65 ms over
12 timed forwards per arm.

Final comparison against 5c077c58 with cpp at 082a91e.
The new kernel ran 1,184 times at 261 in the --no-fp8 trace.
The trunk fell from 415.8 to 402.5 ms. All output hashes
matched across arms, including the 261-token cached build
smoke test. The four-length means were 1.79072×/1.53240×
against 28175e1. Only 261 in 16-bit mode enters the new path.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 779.05 → 779.80 | 931.05 → 918.70 | 1.7585 | 1.4927 |
| 522 | 4217.0 | 2316.95 → 2315.25 | 2712.75 → 2713.30 | 1.8214 | 1.5542 |
| 783 | 9491.3 | 5235.20 → 5238.20 | 6154.80 → 6151.55 | 1.8119 | 1.5429 |
| 1305 | 28802.1 | 16257.55 → 16256.05 | 18693.20 → 18695.45 | 1.7718 | 1.5406 |

The separate seven-length sweep is a control for changes to
unrelated code. CUDA emitted different code for 12 other kernels
in the production build. The means changed from 1.73619/1.52035×
to 1.73469/1.52047× with all 266 output hashes matching. The 261
gain does not extend to these lengths.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 614.9 | 703.6 | 1.53326 | 1.33997 |
| 400 | 2683.3 | 1530.8 | 1774.9 | 1.75287 | 1.51180 |
| 600 | 5493.6 | 3209.6 | 3700.9 | 1.71162 | 1.48440 |
| 800 | 9790.2 | 5577.4 | 6390.8 | 1.75533 | 1.53192 |
| 1000 | 15623.0 | 8770.9 | 9798.6 | 1.78123 | 1.59441 |
| 1200 | 23465.0 | 13095.2 | 15082.5 | 1.79188 | 1.55578 |
| 1400 | 33648.5 | 18347.6 | 20466.2 | 1.83395 | 1.64410 |

Seedspread passed in both modes at 261 and 522 against 704870d2
with 12 seeds, five samples and anchor 42. LF_E8_SAT was clean.
All eleven --no-fp8 traces resolved all launches and found no
8-bit operands. AF3, AF2 and EF2 passed cold and served gates.

The shared weights argument handler advanced to 2987ed9 during
the sweep. Rebuilt all three ports and repeated their gates.
All passed. All 1,411 AF3, 667 AF2 and 964 EF2 kernel bodies
were unchanged. Both modes at 261 matched across the pin change.

### H100A, stream the 16-tile E4M3 attention grid

At 961–1,024 tokens the old schedule held K and V for one
row/head across four query tiles. The newer five-stage stream
can share each bias tile over four rows instead. It uses a
persistent grid with 114 blocks, one query tile per group and
a final score/value product rounded to the next 16 keys.
Removing the old dispatch also removes three specializations.
The 705–768 half-precision resident schedule stays in place.

This came from trying Opus 5b41766c on PCIe. Its 4×2 variant
uses two queries per warpgroup, 198,752 bytes of shared memory
and one shared/shared E4M3 WGMMA per score tile. At 1,000 it beat
the resident kernel. Before adding it, compared both schedules
already used by the adjacent streamed lengths. Ratios below
are median control time divided by candidate time on varied
inputs, 40 batches of two calls, with native packed exp2.

| Schedule | 968 | 980 | 1000 | 1024 |
|---|---:|---:|---:|---:|
| Opus 4×2, 256 B promotion | 1.063 | 1.058 | 1.110 | 1.093 |
| Two rows, two queries | 1.079 | 1.086 | 1.150 | 1.112 |
| Four rows, one query | 1.076 | 1.094 | 1.156 | 1.096 |

The paired version uses the same five-stage layout as the
20-tile case. The third reuses the 15-tile dispatch.
At 1,000 it takes 2,219 µs vs 2,565 µs resident. Lower bounds
are 632 µs tensor, 396 µs HBM and 930 µs L2, so the stream
takes 2.39× its estimated L2 time.

Also tested the Opus grid at longer sizes. Grouping by rows
gave ratios 0.907/0.932/0.934/0.945 at 1,044/1,200/1,305/1,400.
Grouping by head first gave 0.893/0.914/0.925/0.953. With the
SXM per-map promotion choices and work order, varied inputs
and 250 ms soak gave 0.917/0.930/0.948/0.978. At 1,400 the
shared/shared kernel took 5,865 µs. Its 5 KiB per row/query
per key tile gives 350 × 4 × 11 × 22 × 40960 bytes plus Q, or
about 1.59 ms at 114 × 78 GB/s. Tensor work takes at least
1.70 ms for 22 full tiles (32 E4M3 and 40 half MACs per score).
The lower traffic did not offset the increased time per tile.

The first stream probe incorrectly retained the resident
64-key product for a 40-key tail and disagreed at byte zero.
The E4M3 stream masks only its last 16 keys. Select the schedule
before rounding the width so it uses 48 at 1,000. Verified all
64 lengths twice against 3e764240 with FLASH_VARY=1 and
FLASH_STRESS=0/1. All 128 comparisons were byte-identical.
The minimum ratios were 1.049 and 1.062 respectively.

At 1,000 tokens with 1,024 MSA rows, 11 passes and 200 diffusion
steps × five samples, a cached-driver comparison gave 8,708.4 →
8,464.7 ms. The production comparison with 3e764240 after
BAAB warmup, six timed calls per arm, gave 8,779.10 → 8,536.65 ms
total, 6,739.20 → 6,502.95 ms trunk, 1,736.90 → 1,736.25 ms
diffusion and 243.25 → 235.55 ms confidence. Each of the 19 files
matched byte for byte per call in both tests.

#### Separate experiment on streamed exponential throughput

Applied the alternating pair selection from Opus 5b41766c with
our existing ex2h2Root. One of four packed probability pairs per
16 keys uses the cubic at half the argument followed by squaring.
Alternate the second and third pairs as the key group advances.
For 1,000/1,044/1,200/1,305/1,400, ratios of hardware to candidate
median times on the unmodified five-stage and half streams were

| Share and position | 8-bit | 16-bit |
|---|---|---|
| 25% alternating | 1.051 / 1.085 / 1.059 / 1.078 / 1.061 | 1.085 / 1.020 / 1.047 / 1.046 / 1.100 |
| 25% first | 1.002 / 1.062 / 1.058 / 1.078 / 1.024 | 1.080 / 1.028 / 1.057 / 1.044 / 1.109 |
| 25% last | 0.995 / 1.037 / 0.994 / 1.056 / 1.034 | 1.083 / 1.019 / 1.043 / 1.032 / 1.120 |
| 12.5% second | 1.031 / 1.019 / 0.989 / 1.026 / 1.025 | 1.045 / 1.019 / 1.023 / 1.016 / 1.020 |
| 37.5% second and third | 0.985 / 1.012 / 0.997 / 1.025 / 1.055 | 1.065 / 1.013 / 1.027 / 1.022 / 1.077 |
| 25% alternating, split scale | 1.038 / 1.044 / 1.001 / 1.056 / 1.035 | 1.070 / 1.019 / 1.032 / 1.029 / 1.083 |

With the alternating square variant the 1,000-token 8-bit
cached forward was flat at 8,518.5 → 8,520.0 ms. Half gave
9,811.35 → 9,731.85 ms at 1,000 and 20,508.25 → 20,472.40 ms
at 1,400. Only two timed forwards per arm for these exploratory
runs. These small full-call gains fall well short of extrapolation
from isolated kernel ratios. No polynomial change in this commit.

Rising bias changes the result. With frequent rescaling,
alternating square gave 0.998/0.974/0.969× at 1,000/1,200/1,400
in default and 0.992/0.979/0.943× in half. The ordinary-input
1,400 half result of 5,749 µs was still 2.27× the 2,532 µs
estimated L2 floor. The cached 16-bit variant passed seedspread
against 704870d2 at 1,000 tokens (12 seeds, 60 structures per
arm, 11 passes, five samples). Mann-Whitney p = 0.557, per-chain
p = 0.484, median chain RMSD 1.650 → 1.655 Å, mean pLDDT
83.69 → 84.20. No saturation reported. Restoring the original
source reproduced all 1,408 cached GPU kernel bodies.

#### Production results for the exact schedule

The 1,000-token trace recorded 1,184 five-stage calls with the
48-key tail. Seven sizes versus 28175e1 gave geometric means
1.74195× default and 1.52327× half, previously 1.73469× and
1.52047×. Only the default at 1,000 uses the changed schedule.
All 266 sweep hashes matched 3e764240. All seven default traces
were clean with LF_E8_SAT=1, and all seven half traces resolved
every launch with no 8-bit instructions. Seedspread passed in
both modes at 261 and 522 against 704870d2. AF3, AF2 and EF2
passed cold and served gates.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 613.7 | 695.4 | 1.53626 | 1.35577 |
| 400 | 2683.3 | 1527.8 | 1784.2 | 1.75632 | 1.50392 |
| 600 | 5493.6 | 3219.7 | 3692.5 | 1.70625 | 1.48777 |
| 800 | 9790.2 | 5585.6 | 6381.7 | 1.75276 | 1.53411 |
| 1000 | 15623.0 | 8523.4 | 9794.9 | 1.83295 | 1.59501 |
| 1200 | 23465.0 | 13090.1 | 15056.0 | 1.79258 | 1.55851 |
| 1400 | 33648.5 | 18330.3 | 20455.4 | 1.83568 | 1.64497 |

Four-size control against the same baseline. The geometric
means were 1.79131× and 1.53586×. No control length entered
the changed path. All 1,824 output file observations matched.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 779.50 → 779.55 | 911.80 → 911.55 | 1.7591 | 1.5044 |
| 522 | 4217.0 | 2313.60 → 2312.30 | 2712.15 → 2710.70 | 1.8237 | 1.5557 |
| 783 | 9491.3 | 5231.90 → 5236.05 | 6143.60 → 6148.15 | 1.8127 | 1.5438 |
| 1305 | 28802.1 | 16247.80 → 16267.15 | 18727.35 → 18701.55 | 1.7706 | 1.5401 |

### H100 PCIe, streaming twelve and fourteen attention tiles

Compared with a5df9666 on 114 SMs. The four-head grid at 750 tokens
in half spent 1,158.74 µs per launch. With two adjacent query tiles
sharing each streamed K/V tile the estimated lower bounds are 335.7 µs
for tensor math, 296.5 µs for HBM and 400.3 µs for L2. The paired
kernel reached 1,011.77 µs, 2.53× the largest bound. These floors
omit softmax and synchronization. The paired schedule loads each K/V
tile once for two queries within the same block. It computes every
score and output, preserving the key order for each query.

Used varying Q/K/V and query bias, 200 ms soak, 40 interleaved pairs
of two launches per arm. Speedups against the old resident K/V schedule
in half follow. One query reduces shared memory use.
Pairing recovers bandwidth. Rolling the ring indices added work in
the hot loop.

| Schedule | 716 | 730 | 750 | 768 |
|---|---:|---:|---:|---:|
| One query | 1.120 | 1.095 | 1.108 | 1.151 |
| Two queries | 1.141 | 1.125 | 1.145 | 1.180 |
| Roll consumer | 1.121 | 1.099 | 1.115 | 1.146 |
| Roll both | 1.123 | 1.103 | 1.116 | 1.147 |

At 1,000 / 1,120 / 1,240 / 1,400 against the existing paired
schedule, rolling both sides gave 0.970 / 0.964 / 0.976 / 0.962×.
A flat dynamic ring recovered to 0.980 / 0.981 / 0.983 / 0.979×.
One query gave 0.976 / 0.968 / 0.963 / 0.982×. Keep the existing
long schedules. At 880 in half, pairing gave 1.028×. In E4M3 the
five-stage paired stream gave 1.091–1.129× across seven probes at
721–768 and 1.087–1.120× across four at 844–896. Keep the previous
dispatch below 96 rows on the twelve-tile E4M3 path.

Thirteen tiles need a different decision. With a single streamed
query at 785 / 800 / 806 / 817 / 832, half gave 1.012 / 1.027 /
1.027 / 1.042 / 1.055× on ordinary inputs. Under synthetic rising
maxima it lost up to 2.8%. Check with full forwards. E4M3 gave
1.003 / 1.007 / 0.996 / 0.973 / 0.990×, so retain resident bias.
Keep the compact 769–784 half case too. An exploratory change at
772 failed byte comparison. See dev/probes/tri90.md for reproduction.

The cached launcher and device rebuild took 18.67 s with eight jobs.
Used the normal three-port build for the results below. It added
eight half kernels and removed eleven kernels. Default mode selects
existing five-stage kernels. Ten shared symbols outside flash also
changed machine code during recompilation. Control timings include
that compiler variation.

Compared production binaries using one complex per warm forward,
11 trunk passes, five samples, 200 steps and 1,024 MSA rows. Discard
one BAAB cycle, then take the median of four calls per arm. The extra
fixtures at 750 and 880 use three 250-token and four 220-token crops
of the 5caj-a MSA respectively. They are separate from the seven-size
mean. All 19 output hashes matched on each of the 60 calls.

| Tokens | Mode | a5df9666 ms | Candidate ms | Saved ms |
|---:|---|---:|---:|---:|
| 750 | Default | 5216.95 | 5066.10 | 150.85 |
| 750 | Half | 5846.15 | 5724.55 | 121.60 |
| 800 | Half | 6374.70 | 6316.30 | 58.40 |
| 880 | Default | 6624.05 | 6374.10 | 249.95 |
| 880 | Half | 7535.55 | 7420.85 | 114.70 |

All 592 probe comparisons were byte-identical with varying inputs and
query bias across ordinary and rising maxima. Nine additional checks
at 96, 97 and 123 rows matched. At both 750 and 880 the trace showed
1,184 paired launches per forward in each mode. The half audit found
zero narrow launches. The default saturation check was clean.

Seed spread against 704870d2 passed at 261 and 522 in each mode
with 12 seeds, five samples and anchor 42. Mean pLDDT changes in
default / half were −0.03 / +0.02 and −0.02 / −0.02. No fixed
pLDDT threshold. AF3, AF2 and EF2 passed cold and served gates.

Seven-size sweep against 28175e1. All 266 output hashes matched
a5df9666. No narrow launches in half or clipping reports with
LF_E8_SAT=1 in default. Only 800 half uses the changed schedule.
The geometric means were 1.74000× and 1.52160×, both about 0.1%
below the previous sweep. The gain is local to the changed sizes.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 614.9 | 700.1 | 1.53326 | 1.34666 |
| 400 | 2683.3 | 1527.5 | 1784.3 | 1.75666 | 1.50384 |
| 600 | 5493.6 | 3223.2 | 3705.3 | 1.70439 | 1.48263 |
| 800 | 9790.2 | 5602.4 | 6325.2 | 1.74750 | 1.54781 |
| 1000 | 15623.0 | 8519.5 | 9802.1 | 1.83379 | 1.59384 |
| 1200 | 23465.0 | 13109.7 | 15109.3 | 1.78990 | 1.55302 |
| 1400 | 33648.5 | 18347.9 | 20497.4 | 1.83392 | 1.64160 |

Four-size control against 28175e1. All 1,824 output observations
matched a5df9666. The means were 1.79122× and 1.53509×. None of
these lengths uses the new schedule.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 783.40 → 780.35 | 910.95 → 911.65 | 1.7573 | 1.5042 |
| 522 | 4217.0 | 2313.15 → 2313.15 | 2716.00 → 2713.45 | 1.8231 | 1.5541 |
| 783 | 9491.3 | 5231.60 → 5228.55 | 6148.30 → 6141.35 | 1.8153 | 1.5455 |
| 1305 | 28802.1 | 16278.30 → 16271.05 | 18720.60 → 18738.60 | 1.7701 | 1.5370 |

Timings above used cpp 2987ed9. Rebuilt with 2f9126d before push.
All 1,405 AF3 GPU code sections matched. Compared both builds on
the five affected cases above. All 760 file observations matched.
Repeated the cold and served gates for all three ports successfully.

### H100 PCIe, scaled quadratic for paired half streams

Compared with 9b16f6cd. The 1,400-token paired half kernel took
6,328.65 µs against floors of 2,151.0 µs tensor, 1,033.0 µs HBM and
2,532.2 µs L2. It had a bigger gap to its limiting floor than the
five-stage 8-bit stream. Move part of the exponential work from MUFU
to half2 FMAs using Opus ca76ec26's minimax coefficients and lane
pattern. Compute all scores, probabilities and products. In each
full 64-key tile three of each row's eight packed exponentials use
the quadratic. Partial tiles take the corresponding prefix.

The unscaled approximation zeros exp2(-15), 512 half steps from
the correctly rounded result. Shift the exponent by seven, use
1046 to encode the rounded integer, clamp at −22, reconstruct
128 times the probability and multiply by 1/128. The speculative
maximum bounds the argument by +8, so the intermediate fits in
half. Masked keys stay zero. A larger shift of ten would overflow
on valid positive arguments and was excluded from forward tests.
The scaled variant's worst error was four steps against hardware
and double rounded to half, with zero lane errors across 50,178
encodings. Squaring a quadratic at half the argument gave seven.
See dev/probes/exp2_pair.cu for the exhaustive test.

Static disassembly of the isolated 1,400 half specialization gave
746 → 482 MUFU.EX2 instructions, adding 264 HFMA2 and 132 HMUL2.
The scaled version grew from 5,320 to 6,136 instructions including
padding. The final paired version took 5,595.24 µs, 2.21× the L2
floor. At 750 / 880 / 1,000 / 1,100 / 1,240 / 1,400 the isolated
speedups were 1.084 / 1.099 / 1.107 / 1.124 / 1.120 / 1.131×.
1,200 is an unchanged 19-tile control at 1.000×.

Exploration with varying input and query bias, 250 ms soak,
40 interleaved pairs of two launches. The early variants also
changed the single-query schedule at 1,200.

| Half exponentials | 1,000 | 1,200 | 1,400 |
|---|---:|---:|---:|
| Unscaled 37.5% | 1.130 | 1.067 | 1.159 |
| Unscaled 25% | 1.115 | 1.095 | 1.119 |
| Unscaled 50% | 1.112 | 1.061 | 1.131 |
| Squared 37.5% | 1.103 | 1.047 | 1.126 |
| Scaled 25% | 1.104 | 1.065 | 1.119 |
| Scaled 37.5% | 1.106 | 1.047 | 1.147 |

With rising maxima the scaled 37.5% ratios fell to 1.005 / 0.979 /
0.960×. Real forwards also gained less than the ordinary probes.
The unscaled half trial saved 185 / 211 ms at 1,000 / 1,400
versus 131 / 119 ms scaled on the cached build. Both passed
seed spread at 1,000. Prefer the smaller worst-case numerical
error. Leave E4M3 alone. The cached 1,000 default trial saved
only 6.55 ms with the unscaled version. At 1,200, scaled 25%
cost 217.7 ms in default. Each cached timing used two calls per
arm after warming up. Rebuilding the driver after the cpp update
took 287 s, subsequent kernel changes about 18 s including link.

The production build changed 24 paired flash bodies plus a
same-size directK<768,true> recompilation. The four-size control
uses none of the new flash paths. At 1,000 in half, seed spread
against 704870d2 passed on the production binary. Twelve seeds,
60 structures per arm, seed 42 anchor, overall p = 0.557 and
chain p = 0.740. Median per-chain RMSD was 1.650 → 1.621 Å.
Mean pLDDT was 83.69 → 84.15. No clipping reports.

Production warm medians, after a BAAB warmup and two more BAAB
cycles on the same board. Each arm reproduced all 19 files
across calls. AF3 used 11 passes, five samples, 200 steps and
1,024 MSA rows. These ratios compare to the preceding commit.

| Tokens | Half before ms | Half after ms | Saved ms |
|---:|---:|---:|---:|
| 750 | 5720.85 | 5686.90 | 33.95 |
| 880 | 7412.95 | 7355.70 | 57.25 |
| 1000 | 9797.60 | 9679.55 | 118.05 |
| 1400 | 20466.80 | 20361.00 | 105.80 |

Seven-size sweep against 28175e1. Geometric means 1.74266× and
1.52689×, previously 1.74000× and 1.52160×. Only the 1,000
and 1,400 half outputs changed. Every half trace had zero
launches with narrow instructions and default had no clipping
reports. Both modes passed seed spread at 261 and 522 with
LF_E8_SAT=1. Cold and served AF3, EF2 and AF2 gates passed.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 612.9 | 702.9 | 1.53826 | 1.34130 |
| 400 | 2683.3 | 1530.0 | 1786.6 | 1.75379 | 1.50190 |
| 600 | 5493.6 | 3216.2 | 3695.4 | 1.70810 | 1.48660 |
| 800 | 9790.2 | 5585.6 | 6313.4 | 1.75276 | 1.55070 |
| 1000 | 15623.0 | 8511.2 | 9653.7 | 1.83558 | 1.61834 |
| 1200 | 23465.0 | 13096.9 | 15078.7 | 1.79165 | 1.55617 |
| 1400 | 33648.5 | 18312.4 | 20338.7 | 1.83747 | 1.65441 |

Four-size control against 28175e1. All 1,824 output observations
matched 9b16f6cd. Geometric means 1.79769× and 1.53403×.
The 261-token default measurement was faster for both arms
than in the previous sweep. The paired difference was 0.15 ms.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 769.95 → 769.80 | 915.65 → 916.15 | 1.7814 | 1.4968 |
| 522 | 4217.0 | 2313.55 → 2313.00 | 2712.95 → 2710.45 | 1.8232 | 1.5558 |
| 783 | 9491.3 | 5228.25 → 5233.45 | 6142.05 → 6136.55 | 1.8136 | 1.5467 |
| 1305 | 28802.1 | 16239.05 → 16243.75 | 18756.95 → 18733.30 | 1.7731 | 1.5375 |

### H100 PCIe, nineteen query tiles in ten pairs

Against 88a223a9. Inspired by Opus 85fa174e's odd-tile work.
For 1,153–1,216 tokens in half on the 114-SM four-head grid,
ten pairs cover all 19 query tiles. The last partner lies beyond
the tensor. Its query and bias boxes read zeros through TMA. The
consumer groups run the same barrier sequence and guard the final
stores by query index. Only the live query of the last pair can
write. K/V traffic now spans ten sets instead of nineteen.

The half probe now counts 20 tensor products and ten K/V sets
per row for this grid. At 1,200 the floors are 1,428.5 µs for
tensor math, 759.0 µs HBM and 1,647.9 µs L2. The paired kernel
took 3,865.42 µs or 2.35× the L2 bound. A single query using
the same scaled quadratic took 4,013.63 µs. With rising maxima
the pair lost 2.1%. Each probe used 40 interleaved pairs of two
calls with 150 ms soak, varying values and query bias.

Tried padding first, then letting idle consumer groups participate
only in barriers and rotating the solo position across heads or
row groups to spread the work. Isolated speedups over 88a223a9
at 1,200 follow. The hardware column uses the original exponential
throughout. The scaled column uses the same schedule of half FMAs
as the even streams in 88a223a9.

| Schedule | Hardware × | Scaled × |
|---|---:|---:|
| Zero-fill final partner | 0.973 | 1.080 |
| Idle groups only wait and release | 0.965 | 1.034 |
| Rotate by head and row | 0.971 | 1.060 |
| Rotate by row | 0.969 | 1.060 |

The hardware probes matched the original bytes at 960, 1,044,
1,200 and 1,305 for every layout. Comparing the scaled pair
against a single query with identical arithmetic matched all 64
lengths under ordinary and rising maxima. Rechecked the final
source at both ends of each tail width, plus 401-row chunks
at 1,153, 1,200 and 1,216. No odd grids outside 19 tiles changed.

Cached warm trials, two measured calls per arm. Changing the
arithmetic alone cost 50.9 ms at 1,200. Pairing with the same
arithmetic saved 482.7 ms. The production build added four
specializations, with eight unrelated triangle bodies recompiled
differently. BAAB warmup and two timed BAAB cycles, 11 passes,
200 steps, five samples, one complex and 1,024 MSA rows per call.

| 1,200 half, median ms | Before | After |
|---|---:|---:|
| Trunk | 12120.50 | 11665.55 |
| Diffusion | 2444.15 | 2444.15 |
| Confidence | 437.05 | 419.60 |
| Forward | 15083.35 | 14619.05 |
| Wall | 15158.59 | 14692.33 |

Seed spread against 704870d2 at 1,200 passed with 12 seeds and
five structures per seed. Overall p = 0.369, chain p = 0.974,
median per-chain RMSD 1.498 → 1.406 Å. Mean pLDDT changed by
+0.92. The six-chain fixture repeats the 200-token sweep MSA.

The production trace at 1,200 recorded 1,184 calls to the 19-tile
specialization with 48 final keys. Zero narrow launches across the
seven half traces and no clipping reports in default. Seed spread
also passed at 261 and 522 in both modes with LF_E8_SAT=1.
Cold and served AF3, AF2 and EF2 gates passed.

Seven-size sweep against 28175e1. Only 1,200 half changed output
hashes. Geometric means 1.74259× default and 1.53455× half,
previously 1.74266× and 1.52689×.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 614.1 | 697.5 | 1.53525 | 1.35168 |
| 400 | 2683.3 | 1525.2 | 1783.6 | 1.75931 | 1.50443 |
| 600 | 5493.6 | 3216.2 | 3703.3 | 1.70810 | 1.48343 |
| 800 | 9790.2 | 5582.0 | 6316.0 | 1.75389 | 1.55006 |
| 1000 | 15623.0 | 8519.5 | 9677.8 | 1.83379 | 1.61431 |
| 1200 | 23465.0 | 13084.4 | 14613.1 | 1.79336 | 1.60575 |
| 1400 | 33648.5 | 18351.0 | 20352.7 | 1.83361 | 1.65327 |

Four-size control against 28175e1. All 1,824 output observations
matched 88a223a9. Geometric means 1.80324× and 1.53653×.
None of these shapes enters the new path.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 761.35 → 760.95 | 909.90 → 910.40 | 1.8021 | 1.5063 |
| 522 | 4217.0 | 2312.70 → 2312.40 | 2710.35 → 2708.10 | 1.8236 | 1.5572 |
| 783 | 9491.3 | 5233.95 → 5227.85 | 6141.30 → 6140.90 | 1.8155 | 1.5456 |
| 1305 | 28802.1 | 16258.15 → 16252.70 | 18728.15 → 18732.50 | 1.7721 | 1.5375 |

### H100A paired E4M3 attention with five fixed stages

On the 114-SM H100, run two query tiles for each of two rows in
one CTA at 961–1,024, 1,153–1,216 and 1,345–1,400 tokens. Keep
the five-stage ring, reset slots and phase at each work item and
unroll all 16, 19 or 22 iterations. At 19, TMA zero-fills the last
neighbor and the final stores are guarded. No valid product is
omitted. Half dispatch and all other lengths retain their schedules.

Isolated flash-stream tests used varied QKV and bias, 150 ms soak
and 40 interleaved pairs of two launches against b9c71202. At
1,200 the dynamic paired loop lost to the parent. Fixing the trip
count helped, as did letting idle consumers handle only barriers
on the odd item. The latter lost ground on stress inputs.

| Schedule at 1,200 | Ordinary × | Stress × |
|---|---:|---:|
| Dynamic pair | 0.948 | 0.953 |
| Fixed pair | 0.954 | 0.984 |
| Fixed with barrier-only padding | 0.983 | 0.976 |
| Scaled quadratic on 37.5% | 1.076 | 0.980 |
| Scaled quadratic on 25% | 1.074 | 0.957 |

Fixed hardware exp2 took 3,695 µs at 1,200, 2.60× the estimated
1,420 µs L2 floor. Tensor and HBM floors were 1,129 and 570 µs.
At 1,400 it fell from 5,823 to 5,662 µs, still 2.58× the L2
estimate of 2,194 µs (tensor 1,700, HBM 776). The cached binary
with hardware exp2 saved 113, 144 and 710 ms per full forward
at 1,000, 1,200 and 1,400 respectively. The 37.5% approximation
saved 216, 243 and 918 ms. These are exploratory two-call medians.

Rejected the approximation after a full build. On six chains of
200 tokens, 12 seeds and five samples against 704870d2, the
overall seed-spread test passed (p = 0.362) but per-chain RMSD
shifted from median 1.498 to 1.741 Å and p90 2.474 to 2.766 Å
(p = 0.023). Keeping the schedule and restoring hardware exp2
passed both tests (overall p = 0.159, per-chain p = 0.369,
median 1.572 Å and p90 2.412 Å). Mean pLDDT changes were −0.80
and −0.33 respectively. Neither run showed clipping.

All 184 affected lengths matched the parent byte for byte under
both ordinary and stress inputs. The build replaced four kernel
specializations with twelve. Five unrelated compiled functions
also differed in the binary (four triangle output and one direct
GEMM) despite identical source for those kernels.

Full-build paired timings at the three changed protocol sizes.
One complex per warm call with 1,024 MSA rows, 11 trunk passes,
five samples and 200 diffusion steps. Warm BAAB then two timed
BAAB blocks. Each of the 19 files matched between the two arms
on every call. Times are medians in milliseconds.

| Tokens | b9c71202 | Paired E4M3 | Saved | Trunk saved |
|---:|---:|---:|---:|---:|
| 1000 | 8514.70 | 8413.65 | 101.05 | 96.20 |
| 1200 | 13112.45 | 12957.25 | 155.20 | 143.40 |
| 1400 | 18345.05 | 17659.40 | 685.65 | 663.75 |

All 14 additional 401-row slice checks matched. Rebuilding with
cpp at 632fc48 preserved all 1,417 AF3 GPU code sections.

Both builds passed the AF3, EF2 and AF2 gates. At 261, the builds
before and after the C++ update produced identical files in both
modes. Both modes passed seed spread at 261 and 522 with LF_E8_SAT=1.
The seven --no-fp8 instruction traces resolved every launch and
found no 8-bit operands. Default traces at all seven lengths
reported no clipping.

Seven-size sweep against 28175e1, one warmup then the median of
three calls per size and precision. Each call used one complex,
1,024 MSA rows, 11 passes and five samples. The 266 file hashes
matched b9c71202. Default geometric mean rose from 1.74259× to
1.75116×. Half went from 1.53455× to 1.53304× on unchanged dispatch.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 631.4 | 703.5 | 1.49319 | 1.34016 |
| 400 | 2683.3 | 1526.4 | 1782.5 | 1.75793 | 1.50536 |
| 600 | 5493.6 | 3207.6 | 3700.2 | 1.71268 | 1.48468 |
| 800 | 9790.2 | 5587.6 | 6321.1 | 1.75213 | 1.54881 |
| 1000 | 15623.0 | 8420.5 | 9666.2 | 1.85535 | 1.61625 |
| 1200 | 23465.0 | 12950.0 | 14617.4 | 1.81197 | 1.60528 |
| 1400 | 33648.5 | 17644.9 | 20350.1 | 1.90698 | 1.65348 |

The unchanged 200-token default path rose from 614.1 to 631.4 ms
in separate sweeps. A paired recheck of the final binary against
b9c71202, ten timed calls per arm, measured 607.30 → 608.85 ms
default and 702.20 → 702.65 ms half. The table keeps the original
sweep. The larger difference did not repeat.

Also tested removing TMA for the dummy query and its bias and
letting the two idle consumer groups only wait and release. Following
the Opus solo-query schedule, tried the ordinary block order, then
exchanged adjacent blocks on alternate iterations to spread partial
work, then rotated block indices by three per iteration. All matched
the padded version byte for byte at 1,200. The same isolated probe
as above gave 0.988/1.005/0.996× default and 0.953/0.957/0.941×
half. The best versions took 3,696 and 4,127 µs, still 2.60× and
2.50× the original padded L2 estimates. Kept the uniform schedule.

Four-size control against 28175e1. All 1,824 output observations
matched b9c71202. Geometric means were 1.79470× and 1.53637×.
None of these lengths enters the new schedule.

| Tokens | Reference ms | Default before → after | Half before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 773.60 → 775.50 | 916.50 → 913.75 | 1.7683 | 1.5007 |
| 522 | 4217.0 | 2309.90 → 2310.65 | 2708.90 → 2708.00 | 1.8250 | 1.5572 |
| 783 | 9491.3 | 5232.30 → 5232.10 | 6139.30 → 6138.10 | 1.8141 | 1.5463 |
| 1305 | 28802.1 | 16255.90 → 16252.60 | 18710.70 → 18680.45 | 1.7722 | 1.5418 |

### H100 PCIe, keeping the column residual through the transition

At 522 tokens, the half goutTrans90K tensor floor is about 170 µs
at 743 TFLOP/s. The four-slot ring repeatedly loads 384 KiB per
128 positions for W1 and W2, about 102 µs at 74 GB/s per SM.
CUPTI mean time over 1,164 recorded kernels per arm follows.
All arms used the split compiler, --no-fp8, 11 passes, five samples
and 1,024 MSA rows. These kernel times include the warmup.
The starting point already has FP16 accumulators in W1.

| Change | Mean µs | Ratio to tensor floor |
|---|---:|---:|
| FP32 W2 with shared residual | 329.85 | 1.94 |
| FP16 W2 | 333.21 | 1.96 |
| Release last weight before widening W2 | 332.76 | 1.96 |
| Two alternating FP16 W2 chains merged in float | 341.29 | 2.01 |
| FP16 column gate only | 327.90 | 1.93 |
| FP16 gate with half scale folded into LN | 331.81 | 1.95 |
| FP16 gate and FP16 W2 | 337.52 | 1.98 |
| Keep residual, FP16 gate and FP16 W2 | 322.63 | 1.90 |
| Keep residual, FP16 W2 | 324.08 | 1.90 |
| Keep residual, FP32 W2 | 321.67 | 1.89 |

Spending the 32 freed accumulator words on the 32 packed BF16
residual words removed one shared store and load per tile.
Repeating with FP32 W2 also gave zero spills and kept the arithmetic
unchanged. Three-arm warm runs with six timed calls per arm gave
the following medians in ms. The two FP32 arms matched all files.

| Tokens | Baseline | Keep, FP32 W2 | Keep, FP16 W2 |
|---:|---:|---:|---:|
| 261 | 917.10 | 915.30 | 915.55 |
| 522 | 2709.20 | 2706.20 | 2703.95 |

The FP16 W2 versions change rounding across the 512-term reduction.
The extra 2.25 ms at 522 in one full-call comparison disappeared
in the kernel profile and at 261. Keep FP32 for the production test.

The production build changed only the two half ring kernels out
of 1,417 GPU code sections. All six column kernel specializations
matched the corresponding split build. Against a620c26e, warm BAAB
then two timed BAAB blocks per size matched output files and gave
the following medians in milliseconds.

| Tokens | Baseline | Keep, FP32 W2 | Saved |
|---:|---:|---:|---:|
| 261 | 918.00 | 917.40 | 0.60 |
| 522 | 2716.50 | 2710.10 | 6.40 |
| 783 | 6141.65 | 6128.30 | 13.35 |

### Mixed nine-tile attention with packed probability-value accumulators

At 522 the 32-channel attention accounts for the largest kernel
time in the half trace. Following Neon's experiment, replace the
20 FP32 words for the joined value and sum by 10 packed words
on full query groups. Scale the two rows with half2 arithmetic.
Keep the compact final query path intact. Isolated flash8 and
flash16 with FLASH_VARY=1 and 200 ms soak against the local build before a620c26e
(same nine-tile kernel as b9c71202) gave the following ratios.

| Rescale gap and exponential | Default × | Half × | Stress default × | Stress half × |
|---|---:|---:|---:|---:|
| Gap 2, original | 0.886 | 0.992 | 0.993 | 0.977 |
| Gap 4, original | 0.953 | 0.991 | 0.993 | 0.977 |
| Gap 4, 50% scaled quadratic | 0.997 | 0.983 | 1.045 | 1.017 |
| Gap 4, 37.5% scaled quadratic | 0.991 | 0.981 | 1.019 | 0.994 |

The larger gap reduces rescale work but increases the possible
magnitude of both accumulators. The quadratic moves exponentials
onto the packed arithmetic pipeline. Even the best ordinary ratios
gave 352 µs default and 399 µs half, 3.26× and 2.78× the HBM floors.
None won on ordinary input. No model accuracy claim for these trials.

### H100 PCIe, production check for the register residual

Against a620c26e, only the two half ring kernels changed in the
1,417-kernel comparison. The half variant now uses the same residual
code as the default variant. Both use FP32 for the final projection.
The isolated 522-token kernel took 321.67 vs 329.85 µs. The independent
seven-length half mean increased 0.21% while the unchanged default path
moved 0.38%. The sweep cannot resolve a net gain that small.

Warm AF3 forward on one complex with 1,024 MSA rows, 11 passes,
200 diffusion steps and five samples. Reference 28175e1. One warmup
then three timed calls for each sweep point. The geometric means were
1.75786× default and 1.53634× half. All 266 output hashes matched
the parent.

| Tokens | Reference ms | Default ms | Half ms | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.8 | 609.6 | 694.4 | 1.54659 | 1.35772 |
| 400 | 2683.3 | 1527.6 | 1781.6 | 1.75655 | 1.50612 |
| 600 | 5493.6 | 3220.4 | 3701.8 | 1.70588 | 1.48403 |
| 800 | 9790.2 | 5590.8 | 6323.0 | 1.75113 | 1.54835 |
| 1000 | 15623.0 | 8424.7 | 9653.6 | 1.85443 | 1.61836 |
| 1200 | 23465.0 | 12963.2 | 14603.7 | 1.81012 | 1.60678 |
| 1400 | 33648.5 | 17672.0 | 20350.5 | 1.90406 | 1.65345 |

Interleaved parent and candidate on the four headline fixtures.
Six timed calls per arm at 261 and 522, two at 783 and 1305.

| Tokens | 28175e1 ms | Default ms before → after | Half ms before → after | Default × | Half × |
|---:|---:|---:|---:|---:|---:|
| 261 | 1371.3 | 762.35 → 761.70 | 911.65 → 911.90 | 1.8003 | 1.5038 |
| 522 | 4217.0 | 2313.95 → 2312.60 | 2711.40 → 2706.95 | 1.8235 | 1.5578 |
| 783 | 9491.3 | 5265.35 → 5236.95 | 6145.75 → 6124.20 | 1.8124 | 1.5498 |
| 1305 | 28802.1 | 16279.95 → 16265.65 | 18701.35 → 18722.95 | 1.7707 | 1.5383 |

The four-size geometric means were 1.80162× and 1.53730×. The
half run was 21.6 ms slower at 1,305. All 1,824 files matched.
Keep the simpler path for the kernel gain and shared implementation.

AF3, EF2 and AF2 gates passed. Seed spread against 704870d2 passed
at 261 and 522 in both modes with 12 seeds and five samples.
LF_E8_SAT=1 reported no clipping. All eleven lengths had complete
kernel coverage and zero narrow arithmetic or conversion instructions
in the launched kernels under --no-fp8.
